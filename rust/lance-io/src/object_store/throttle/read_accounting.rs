// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::object_store::copy_diagnostics::{
    CopyDiagnostics, CopyOperation, CopyOperationEvent as Event,
};
use object_store::{BackoffConfig, RetryConfig, aws::AmazonS3Builder};
use std::sync::Mutex as SyncMutex;
use std::time::Duration;

#[derive(Clone, Debug)]
struct ScriptedRead {
    first_fails: bool,
    calls: Arc<SyncMutex<Vec<(String, bool, u16)>>>,
}

impl HttpConnector for ScriptedRead {
    fn connect(&self, _: &ClientOptions) -> OSResult<HttpClient> {
        Ok(HttpClient::new(self.clone()))
    }
}

#[async_trait]
impl HttpService for ScriptedRead {
    async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        assert_eq!(req.uri().host(), Some("accounting.invalid"));
        let list = req.uri().query().is_some_and(|q| {
            url::form_urlencoded::parse(q.as_bytes()).any(|(k, v)| k == "list-type" && v == "2")
        });
        let mut calls = self.calls.lock().unwrap();
        let status = if calls.is_empty() && self.first_fails {
            503
        } else {
            200
        };
        calls.push((req.method().to_string(), list, status));
        let body = if status == 503 {
            "<Error><Code>SlowDown</Code></Error>"
        } else if list {
            "<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>"
        } else if req.method() == ::http::Method::HEAD {
            ""
        } else {
            "x"
        };
        let len = if req.method() == ::http::Method::HEAD && status == 200 {
            1
        } else {
            body.len()
        };
        Ok(::http::Response::builder()
            .status(status)
            .header("content-length", len)
            .header("etag", "\"fixed\"")
            .header("last-modified", "Tue, 01 Jan 2030 00:00:00 GMT")
            .body(HttpResponseBody::from(body.to_string()))
            .unwrap())
    }
}

#[tokio::test]
async fn native_read_accounting() {
    for op in ["GET", "HEAD", "LIST"] {
        for (retry_owner, first_fails, sdk_retries) in
            [("none", false, 0), ("sdk", true, 1), ("lance", true, 0)]
        {
            let transport = ScriptedRead {
                first_fails,
                calls: Default::default(),
            };
            let state = AimdThrottleState::new(AimdThrottleConfig {
                max_retries: 1,
                min_backoff_ms: 1,
                max_backoff_ms: 1,
                ..Default::default()
            })
            .unwrap();
            #[cfg(feature = "experimental-s3-read-attempts")]
            let state = AimdThrottleState {
                s3_read_attempts: true,
                ..state
            };
            let target = AmazonS3Builder::new()
                .with_bucket_name("fixture")
                .with_region("us-east-1")
                .with_endpoint("https://accounting.invalid")
                .with_skip_signature(true)
                .with_retry(RetryConfig {
                    max_retries: sdk_retries,
                    backoff: BackoffConfig {
                        init_backoff: Duration::from_millis(1),
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .with_http_connector(AimdHttpConnector::new(transport.clone(), Some(&state)))
                .build()
                .unwrap();
            let store = AimdThrottledStore::new_with_state(Arc::new(target), state.clone(), true);
            let (diag, events) = CopyDiagnostics::recording();
            diag.run(CopyOperation::SourceMetadata, async {
                let key = Path::from("fixture");
                match op {
                    "GET" => assert_eq!(
                        store.get(&key).await?.bytes().await?,
                        Bytes::from_static(b"x")
                    ),
                    "HEAD" => assert_eq!(store.head(&key).await?.size, 1),
                    _ => assert!(store.list_with_delimiter(None).await?.objects.is_empty()),
                }
                Ok::<(), object_store::Error>(())
            })
            .await
            .unwrap();
            let mut counts = Vec::new();
            let mut outcomes = Vec::new();
            for cat in [&state.read, &state.list, &state.write, &state.delete] {
                counts.push(cat.bucket.lock().await.accounting_reservations);
                outcomes.push(cat.accounting_outcomes.lock().unwrap().clone());
            }
            let trace = events.lock().unwrap();
            let permits = trace
                .iter()
                .filter(|o| o.event == Event::PermitAcquired)
                .count();
            let dispatched: Vec<_> = trace
                .iter()
                .filter_map(|o| match &o.event {
                    Event::HttpDispatch { attempt } => Some(*attempt),
                    _ => None,
                })
                .collect();
            let returned: Vec<_> = trace
                .iter()
                .filter_map(|o| match &o.event {
                    Event::HttpResponse {
                        attempt, status, ..
                    } => Some((*attempt, *status)),
                    _ => None,
                })
                .collect();
            let calls = transport.calls.lock().unwrap();
            println!(
                "READ_ACCOUNT op={op} retry={retry_owner} permits={permits} category_read_list_write_delete={counts:?} dispatch={dispatched:?} response={returned:?} transport={calls:?} observed={outcomes:?}"
            );
            assert_eq!(dispatched.len(), if first_fails { 2 } else { 1 });
            assert_eq!(calls.len(), dispatched.len());
            assert_eq!(returned.len(), dispatched.len());
            assert!(dispatched.windows(2).all(|w| w[0] < w[1]));
            for ((id, (method, list, status)), response) in
                dispatched.iter().zip(calls.iter()).zip(returned)
            {
                assert_eq!(method, if op == "HEAD" { "HEAD" } else { "GET" });
                assert_eq!(*list, op == "LIST");
                assert_eq!(response, (*id, *status));
            }
            assert_eq!(permits, counts.iter().sum::<usize>());
            let category = usize::from(op == "LIST");
            assert_eq!(counts[category], permits);
            let physical_read = cfg!(feature = "experimental-s3-read-attempts") && op != "LIST";
            let both = retry_owner == "lance" || (physical_read && first_fails);
            assert_eq!(permits, if both { 2 } else { 1 });
            let expected_outcomes = if both {
                vec![RequestOutcome::Throttled, RequestOutcome::Success]
            } else {
                vec![RequestOutcome::Success]
            };
            assert_eq!(outcomes[category], expected_outcomes);
            assert!(
                outcomes
                    .iter()
                    .enumerate()
                    .all(|(i, v)| i == category || v.is_empty())
            );
        }
    }
}

#[cfg(feature = "experimental-s3-read-attempts")]
mod edges {
    use super::*;
    use futures::FutureExt;
    use std::io::Error;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone, Debug)]
    struct TransportFixture {
        scenario: &'static str,
        dispatched: Arc<AtomicUsize>,
    }

    impl HttpConnector for TransportFixture {
        fn connect(&self, _: &ClientOptions) -> OSResult<HttpClient> {
            Ok(HttpClient::new(self.clone()))
        }
    }

    #[async_trait]
    impl HttpService for TransportFixture {
        async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
            assert!(req.extensions().get::<S3ObjectRead>().is_none());
            let n = self.dispatched.fetch_add(1, Ordering::SeqCst);
            let mut response = ::http::Response::builder().header("etag", "\"v1\"");
            if self.scenario == "pending" {
                return futures::future::pending().await;
            }
            if self.scenario == "connect" && n == 0 {
                return Err(HttpError::new(
                    HttpErrorKind::Connect,
                    Error::other("fixture connection"),
                ));
            }
            if self.scenario == "timeout" {
                return Err(HttpError::new(
                    HttpErrorKind::Timeout,
                    Error::other("fixture timeout"),
                ));
            }
            let (status, body) = if self.scenario == "always503" {
                (503, "<Error><Code>SlowDown</Code></Error>".to_owned())
            } else if self.scenario == "ranges" {
                let value = req.headers()[::http::header::RANGE].to_str().unwrap();
                let (first, last) = value
                    .strip_prefix("bytes=")
                    .unwrap()
                    .split_once('-')
                    .unwrap();
                let (first, last): (usize, usize) = (first.parse().unwrap(), last.parse().unwrap());
                response =
                    response.header("content-range", format!("bytes {first}-{last}/2097152"));
                (
                    206,
                    (first..=last)
                        .map(|i| (b'a' + (i % 26) as u8) as char)
                        .collect(),
                )
            } else {
                (200, "x".to_owned())
            };
            Ok(response
                .status(status)
                .header("content-length", body.len())
                .body(HttpResponseBody::from(body))
                .unwrap())
        }
    }

    fn fixture(
        scenario: &'static str,
        sdk: usize,
        burst: u32,
    ) -> (AimdThrottledStore, AimdThrottleState, TransportFixture) {
        let mut state = AimdThrottleState::new(AimdThrottleConfig {
            burst_capacity: burst,
            max_retries: 1,
            min_backoff_ms: 1,
            max_backoff_ms: 1,
            read: AimdConfig::default()
                .with_initial_rate(1.0)
                .with_min_rate(1.0),
            ..Default::default()
        })
        .unwrap();
        state.s3_read_attempts = true;
        let transport = TransportFixture {
            scenario,
            dispatched: Default::default(),
        };
        let target = AmazonS3Builder::new()
            .with_bucket_name("fixture")
            .with_region("us-east-1")
            .with_endpoint("https://accounting.invalid")
            .with_skip_signature(true)
            .with_retry(RetryConfig {
                max_retries: sdk,
                backoff: BackoffConfig {
                    init_backoff: Duration::from_millis(1),
                    ..Default::default()
                },
                ..Default::default()
            })
            .with_http_connector(AimdHttpConnector::new(transport.clone(), Some(&state)))
            .build()
            .unwrap();
        (
            AimdThrottledStore::new_with_state(Arc::new(target), state.clone(), true),
            state,
            transport,
        )
    }

    #[tokio::test]
    async fn native_read_attempt_error_and_retry_boundaries() {
        for (case, sdk, expected, successes, throttles) in [
            ("connect", 1, 2, 1, 0),
            ("timeout", 0, 1, 0, 0),
            ("always503", 1, 4, 0, 4),
        ] {
            let (store, state, transport) = fixture(case, sdk, 100);
            let r = store.get(&Path::from("file")).await;
            assert_eq!(r.is_ok(), case == "connect");
            let calls = transport.dispatched.load(Ordering::SeqCst);
            let permits = state.read.bucket.lock().await.accounting_reservations;
            let outcomes = state.read.accounting_outcomes.lock().unwrap();
            println!("READ_EDGE {case} calls={calls} permits={permits} outcomes={outcomes:?}");
            assert_eq!((calls, permits), (expected, expected));
            assert_eq!(
                outcomes
                    .iter()
                    .filter(|&&v| v == RequestOutcome::Success)
                    .count(),
                successes
            );
            assert_eq!(
                outcomes
                    .iter()
                    .filter(|&&v| v == RequestOutcome::Throttled)
                    .count(),
                throttles
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn native_read_attempt_cancel_before_and_after_dispatch() {
        for (burst, expected) in [(0, 0), (1, 1)] {
            let (store, state, transport) = fixture("pending", 0, burst);
            let path = Path::from("file");
            let future = Box::pin(store.get(&path));
            assert!(future.now_or_never().is_none());
            tokio::time::advance(Duration::from_secs(2)).await;
            let calls = transport.dispatched.load(Ordering::SeqCst);
            let reservations = state.read.bucket.lock().await.accounting_reservations;
            println!(
                "READ_EDGE cancellation burst={burst} reservations={reservations} calls={calls}"
            );
            assert_eq!(calls, expected);
            assert_eq!(reservations, 1);
            assert!(state.read.accounting_outcomes.lock().unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn native_read_attempt_coalesced_ranges() {
        let (store, state, transport) = fixture("ranges", 0, 100);
        let far = object_store::OBJECT_STORE_COALESCE_DEFAULT as u64 + 100;
        let ranges = [far..far + 3, 0..3, 2..5];
        let result = store
            .get_ranges(&Path::from("file"), &ranges)
            .await
            .unwrap();
        for (r, v) in ranges.iter().zip(result) {
            assert_eq!(
                v.to_vec(),
                r.clone().map(|i| b'a' + (i % 26) as u8).collect::<Vec<_>>()
            );
        }
        let calls = transport.dispatched.load(Ordering::SeqCst);
        let reservations = state.read.bucket.lock().await.accounting_reservations;
        println!("READ_EDGE three_ranges calls={calls} reservations={reservations}");
        assert_eq!((calls, reservations), (2, 2));
        assert_eq!(
            *state.read.accounting_outcomes.lock().unwrap(),
            vec![RequestOutcome::Success; 2]
        );
        assert!(
            store
                .get_ranges(&Path::from("file"), &[])
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(state.read.bucket.lock().await.accounting_reservations, 2);
    }

    #[tokio::test]
    async fn native_read_attempt_unmarked_control_request() {
        let (_, state, transport) = fixture("ordinary", 0, 100);
        let http = AimdHttpConnector::new(transport.clone(), Some(&state))
            .connect(&ClientOptions::default())
            .unwrap();
        let req = ::http::Request::builder()
            .method("GET")
            .uri("https://accounting.invalid/metadata")
            .body(object_store::client::HttpRequestBody::empty())
            .unwrap();
        assert!(http.execute(req).await.unwrap().status().is_success());
        assert_eq!(transport.dispatched.load(Ordering::SeqCst), 1);
        for cat in [&state.read, &state.list, &state.write, &state.delete] {
            assert_eq!(cat.bucket.lock().await.accounting_reservations, 0);
        }
    }
}
