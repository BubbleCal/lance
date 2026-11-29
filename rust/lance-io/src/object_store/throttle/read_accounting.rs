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
    initial_failures: usize,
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
        let status = if calls.len() < self.initial_failures {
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
                initial_failures: usize::from(first_fails),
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
            if self.scenario == "body" {
                if n == 0 {
                    let frames = futures::stream::iter([
                        Ok(http_body::Frame::data(Bytes::from_static(b"x"))),
                        Err(HttpError::new(
                            HttpErrorKind::Interrupted,
                            Error::other("fixture body"),
                        )),
                    ]);
                    return Ok(response
                        .status(200)
                        .header("content-length", 2)
                        .body(HttpResponseBody::new(http_body_util::StreamBody::new(
                            frames,
                        )))
                        .unwrap());
                }
                assert_eq!(req.headers()[::http::header::RANGE], "bytes=1-1");
                return Ok(response
                    .status(206)
                    .header("content-length", 1)
                    .header("content-range", "bytes 1-1/2")
                    .body(HttpResponseBody::from(Bytes::from_static(b"y")))
                    .unwrap());
            }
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
            let (status, body) = if matches!(self.scenario, "always503" | "deadline")
                || (self.scenario == "one503" && n == 0)
            {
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
                retry_timeout: if scenario == "deadline" {
                    Duration::ZERO
                } else {
                    Duration::from_secs(20)
                },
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
            ("deadline", 1, 2, 0, 2),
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
    #[tokio::test]
    async fn native_read_attempt_body_retry_after_headers() {
        let (store, state, transport) = fixture("body", 1, 100);
        let body = store.get(&Path::from("file")).await.unwrap();
        assert_eq!(transport.dispatched.load(Ordering::SeqCst), 1);
        // The resumed request runs while consuming the body, after get() returned.
        assert_eq!(body.bytes().await.unwrap(), Bytes::from_static(b"xy"));
        assert_eq!(transport.dispatched.load(Ordering::SeqCst), 2);
        assert_eq!(state.read.bucket.lock().await.accounting_reservations, 2);
        assert_eq!(
            *state.read.accounting_outcomes.lock().unwrap(),
            vec![RequestOutcome::Success; 2]
        );
        println!("READ_EDGE resumed_body dispatch=2 permits=2 result=xy");
    }

    #[tokio::test]
    async fn native_read_attempt_provider_selects_only_standard_s3() {
        use crate::object_store::{
            ObjectStoreProvider, StorageOptionsAccessor, providers::aws::AwsStoreProvider,
        };
        for custom in [false, true] {
            let transport = TransportFixture {
                scenario: "one503",
                dispatched: Default::default(),
            };
            let mut opts = HashMap::from([
                ("region".to_owned(), "us-east-1".to_owned()),
                ("aws_access_key_id".to_owned(), "test".to_owned()),
                ("aws_secret_access_key".to_owned(), "test".to_owned()),
                ("client_max_retries".to_owned(), "1".to_owned()),
            ]);
            if custom {
                opts.insert(
                    "aws_endpoint".to_owned(),
                    "https://accounting.invalid".to_owned(),
                );
            }
            let params = ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(opts),
                )),
                http_connector: Some(Arc::new(transport.clone())),
                ..Default::default()
            };
            let store = AwsStoreProvider
                .new_store(url::Url::parse("s3://fixture/file").unwrap(), &params)
                .await
                .unwrap();
            let (diag, events) = CopyDiagnostics::recording();
            let key = Path::from("file");
            diag.run(CopyOperation::SourceMetadata, store.inner.head(&key))
                .await
                .unwrap();
            let permits = events
                .lock()
                .unwrap()
                .iter()
                .filter(|e| e.event == Event::PermitAcquired)
                .count();
            assert_eq!(transport.dispatched.load(Ordering::SeqCst), 2);
            assert_eq!(permits, if custom { 1 } else { 2 });
            println!("READ_EDGE provider custom={custom} dispatch=2 permits={permits}");
        }
    }
}

#[derive(Clone, Debug)]
struct TraceService {
    calls: Arc<SyncMutex<Vec<usize>>>,
    throttle_every: usize,
}

impl HttpConnector for TraceService {
    fn connect(&self, _: &ClientOptions) -> OSResult<HttpClient> {
        Ok(HttpClient::new(self.clone()))
    }
}

#[async_trait]
impl HttpService for TraceService {
    async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        assert_eq!(req.uri().host(), Some("accounting.invalid"));
        let id: usize = req
            .uri()
            .path()
            .rsplit('/')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let limited = {
            let mut calls = self.calls.lock().unwrap();
            calls[id] += 1;
            self.throttle_every > 0 && id.is_multiple_of(self.throttle_every) && calls[id] == 1
        };
        tokio::time::sleep(Duration::from_millis(1)).await;
        let (status, body) = if limited {
            (503, "<Error><Code>SlowDown</Code></Error>")
        } else {
            (200, "x")
        };
        Ok(::http::Response::builder()
            .status(status)
            .header("etag", "\"obj\"")
            .header("content-length", body.len())
            .body(HttpResponseBody::from(body.to_owned()))
            .unwrap())
    }
}

#[tokio::test]
#[ignore = "bounded synthetic timing on a managed VM"]
async fn offline_attempt_trace() {
    const OPERATIONS: usize = 192;
    let interval: usize = std::env::var("B4_SYNTHETIC_503_INTERVAL")
        .unwrap()
        .parse()
        .unwrap();
    assert!(matches!(interval, 0 | 4));
    let fake = TraceService {
        calls: Arc::new(SyncMutex::new(vec![0; OPERATIONS])),
        throttle_every: interval,
    };
    let state = AimdThrottleState::new(AimdThrottleConfig {
        burst_capacity: 4,
        max_retries: 1,
        min_backoff_ms: 1,
        max_backoff_ms: 1,
        read: AimdConfig::default()
            .with_initial_rate(96.0)
            .with_min_rate(32.0)
            .with_additive_increment(16.0)
            .with_max_rate(160.0)
            .with_window_duration(Duration::from_millis(250)),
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
            max_retries: 1,
            backoff: BackoffConfig {
                init_backoff: Duration::from_millis(1),
                ..Default::default()
            },
            ..Default::default()
        })
        .with_http_connector(AimdHttpConnector::new(fake.clone(), Some(&state)))
        .build()
        .unwrap();
    let store = AimdThrottledStore::new_with_state(Arc::new(target), state.clone(), true);
    let start = std::time::Instant::now();
    let mut latencies = futures::stream::iter(0..OPERATIONS)
        .map(|id| {
            let store = &store;
            async move {
                let began = std::time::Instant::now();
                assert_eq!(
                    store
                        .get(&Path::from(format!("{id}")))
                        .await
                        .unwrap()
                        .bytes()
                        .await
                        .unwrap(),
                    Bytes::from_static(b"x")
                );
                began.elapsed().as_nanos() as u64
            }
        })
        .buffer_unordered(8)
        .collect::<Vec<_>>()
        .await;
    let elapsed = start.elapsed().as_secs_f64();
    let permits = state.read.bucket.lock().await.accounting_reservations;
    let calls = fake.calls.lock().unwrap();
    let reached = calls.iter().filter(|&&v| v > 0).count();
    let physical = calls.iter().sum::<usize>();
    let expected = OPERATIONS
        + if interval == 0 {
            0
        } else {
            OPERATIONS.div_ceil(interval)
        };
    assert_eq!((reached, physical), (OPERATIONS, expected));
    let on = cfg!(feature = "experimental-s3-read-attempts");
    assert_eq!(permits, if on { physical } else { OPERATIONS });
    let throttled = state
        .read
        .accounting_outcomes
        .lock()
        .unwrap()
        .iter()
        .filter(|&&v| v == RequestOutcome::Throttled)
        .count();
    assert_eq!(throttled, if on { physical - OPERATIONS } else { 0 });
    latencies.sort_unstable();
    println!(
        "READ_OFFLINE on={on} every={interval} completed={OPERATIONS} seconds={elapsed:.6} ops_s={:.3} p99_ns={} physical={physical} permits={permits} throttled={throttled} final_rate={:.1}",
        OPERATIONS as f64 / elapsed,
        latencies[(OPERATIONS * 99).div_ceil(100) - 1],
        state.read.controller.current_rate()
    );
}

mod deadline_observation {
    use super::*;
    use futures::FutureExt;
    use std::time::Instant;
    use tokio::time::Instant as TokioInstant;

    const PHYSICAL: bool = cfg!(feature = "experimental-s3-read-attempts");

    fn fixture(
        failures: usize,
        sdk_ms: u64,
        credentials: Option<object_store::aws::AwsCredentialProvider>,
    ) -> (AimdThrottledStore, AimdThrottleState, ScriptedRead) {
        let state = AimdThrottleState::new(AimdThrottleConfig {
            read: AimdConfig::default()
                .with_initial_rate(2.0)
                .with_min_rate(2.0)
                .with_max_rate(2.0),
            burst_capacity: 0,
            max_retries: 0,
            ..Default::default()
        })
        .unwrap();
        #[cfg(feature = "experimental-s3-read-attempts")]
        let state = AimdThrottleState {
            s3_read_attempts: true,
            ..state
        };
        let transport = ScriptedRead {
            initial_failures: failures,
            calls: Default::default(),
        };
        let builder = AmazonS3Builder::new()
            .with_bucket_name("fixture")
            .with_region("us-east-1")
            .with_endpoint("https://accounting.invalid")
            .with_skip_signature(credentials.is_none())
            .with_retry(RetryConfig {
                max_retries: failures.max(1),
                retry_timeout: Duration::from_millis(sdk_ms),
                backoff: BackoffConfig {
                    init_backoff: Duration::from_millis(1),
                    max_backoff: Duration::from_millis(1),
                    ..Default::default()
                },
            })
            .with_http_connector(AimdHttpConnector::new(transport.clone(), Some(&state)));
        let target = match credentials {
            Some(provider) => builder.with_credentials(provider),
            None => builder,
        }
        .build()
        .unwrap();
        (
            AimdThrottledStore::new_with_state(Arc::new(target), state.clone(), true),
            state,
            transport,
        )
    }

    // Use both time sources in the same callback. Real time is never obtained from a virtual clock.
    type Trace = Arc<SyncMutex<Vec<(Event, u128, u128)>>>;

    fn observe() -> (CopyDiagnostics, Trace) {
        let actual = Instant::now();
        let virtual_time = TokioInstant::now();
        let trace: Trace = Default::default();
        let observed = trace.clone();
        let diag = CopyDiagnostics(Some(Arc::new(move |item| {
            if !matches!(item.event, Event::Wake | Event::Poll) {
                observed.lock().unwrap().push((
                    item.event,
                    item.at.duration_since(actual).as_micros(),
                    virtual_time.elapsed().as_micros(),
                ));
            }
        })));
        (diag, trace)
    }

    #[tokio::test]
    async fn finite_sdk_retry_with_actual_time() {
        let frozen = std::env::var_os("B4_FROZEN_PROTOTYPE").is_some();
        for (sdk_ms, failures) in [(250, 1), (3000, 1), (250, 2), (3000, 2)] {
            let (store, state, transport) = fixture(failures, sdk_ms, None);
            let (diag, events) = observe();
            let result = diag
                .run(CopyOperation::OpenStream, async {
                    store.get(&Path::from("file")).await?.bytes().await
                })
                .await;
            let reservations = state.read.bucket.lock().await.accounting_reservations;
            let events = events.lock().unwrap();
            let calls = transport.calls.lock().unwrap();
            let statuses: Vec<_> = calls.iter().map(|(_, _, status)| *status).collect();
            let sdk_retries = calls.len().checked_sub(1).unwrap();
            let outcome = result
                .as_ref()
                .map(|b| b.as_ref())
                .map_err(|e| e.to_string());
            println!(
                "READ_DEADLINE actual physical={PHYSICAL} sdk_ms={sdk_ms} failures={failures} frozen={frozen} rate=2 burst=0 reservations={reservations} sdk_retries={sdk_retries} result={outcome:?} transport_status={statuses:?} trace_event_real_us_tokio_us={events:?}"
            );
            let elapsed = |target: Event| events.iter().find(|(e, _, _)| *e == target).unwrap().1;
            assert!(elapsed(Event::PermitAcquired) - elapsed(Event::PermitWaiting) >= 495_000);
            assert!(
                !events
                    .iter()
                    .any(|(e, _, _)| matches!(e, Event::Backoff { .. }))
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|(e, _, _)| matches!(e, Event::HttpDispatch { .. }))
                    .count(),
                calls.len()
            );
            assert_eq!(reservations, if PHYSICAL { calls.len() } else { 1 });
            // A later failed dispatch can exhaust the SDK budget while waiting
            // for its own token, even after the first permit moves outside.
            let exhausted = PHYSICAL && sdk_ms == 250 && (frozen || failures > 1);
            let mut expected = vec![503; if frozen && exhausted { 1 } else { failures }];
            if exhausted {
                assert!(result.is_err());
            } else {
                expected.push(200);
                assert_eq!(result.unwrap(), Bytes::from_static(b"x"));
            }
            assert_eq!(statuses, expected);
        }
    }

    #[derive(Debug)]
    struct FailedCredentials;

    #[async_trait]
    impl object_store::client::CredentialProvider for FailedCredentials {
        type Credential = object_store::aws::AwsCredential;

        async fn get_credential(&self) -> OSResult<Arc<Self::Credential>> {
            Err(object_store::Error::Generic {
                store: "fixture",
                source: "fixture credential failure".into(),
            })
        }
    }

    #[tokio::test(start_paused = true)]
    async fn requests_rejected_before_native_dispatch() {
        let frozen = std::env::var_os("B4_FROZEN_PROTOTYPE").is_some();
        for invalid_range in [false, true] {
            let (store, state, transport) = fixture(0, 3000, Some(Arc::new(FailedCredentials)));
            let mut options = GetOptions::default();
            if invalid_range {
                options = options.with_range(Some(3..3));
            }
            let result = store.get_opts(&Path::from("file"), options).await;
            let error = result.unwrap_err().to_string();
            assert_eq!(error.contains("fixture credential failure"), !invalid_range);
            let permits = state.read.bucket.lock().await.accounting_reservations;
            let expected = if !PHYSICAL || (!frozen && !invalid_range) {
                1
            } else {
                0
            };
            assert_eq!(permits, expected);
            assert!(transport.calls.lock().unwrap().is_empty());
            let feedback = state.read.accounting_outcomes.lock().unwrap();
            if PHYSICAL {
                assert!(feedback.is_empty());
            }
            println!(
                "READ_FIRST predispatch physical={PHYSICAL} frozen={frozen} invalid_range={invalid_range} permits={permits} dispatch=0 feedback={feedback:?} error={error}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn canceled_a_followed_by_b() {
        for cancel_a in [false, true] {
            let (store, state, transport) = fixture(0, 3000, None);
            let a = Path::from("a");
            let b = Path::from("b");
            if cancel_a {
                let (diag, events) = observe();
                let mut pending = Box::pin(diag.run(CopyOperation::OpenStream, store.get(&a)));
                assert!(pending.as_mut().now_or_never().is_none());
                drop(pending);
                let reservations = state.read.bucket.lock().await.accounting_reservations;
                let events = events.lock().unwrap();
                println!(
                    "READ_DEADLINE cancel_a physical={PHYSICAL} reservations={reservations} trace_event_real_us_tokio_us={events:?}"
                );
                assert_eq!(reservations, 1);
                assert_eq!(
                    events
                        .iter()
                        .filter(|(e, _, _)| *e == Event::PermitWaiting)
                        .count(),
                    1
                );
                assert!(!events.iter().any(|(e, _, _)| matches!(
                    e,
                    Event::PermitAcquired | Event::HttpDispatch { .. }
                )));
                assert!(transport.calls.lock().unwrap().is_empty());
            }
            let (diag, events) = observe();
            let mut pending = Box::pin(diag.run(CopyOperation::OpenStream, store.get(&b)));
            assert!(pending.as_mut().now_or_never().is_none());
            let expected_ms = if cancel_a { 1000 } else { 500 };
            tokio::time::advance(Duration::from_millis(expected_ms - 1)).await;
            assert!(pending.as_mut().now_or_never().is_none());
            assert!(transport.calls.lock().unwrap().is_empty());
            // Auto advance to the timer's real expiration in Tokio time.
            assert_eq!(
                pending.await.unwrap().bytes().await.unwrap(),
                Bytes::from_static(b"x")
            );
            let reservations = state.read.bucket.lock().await.accounting_reservations;
            let events = events.lock().unwrap();
            let submit = events
                .iter()
                .find(|(e, _, _)| *e == Event::Submitted)
                .unwrap()
                .2;
            let dispatch = events
                .iter()
                .find(|(e, _, _)| matches!(e, Event::HttpDispatch { .. }))
                .unwrap()
                .2;
            let b_us = dispatch - submit;
            println!(
                "READ_DEADLINE b physical={PHYSICAL} canceled_a={cancel_a} reservations={reservations} b_virtual_dispatch_us={b_us} sdk_retries=0 transport_status=[200] result=x trace_event_real_us_tokio_us={events:?}"
            );
            let expected_us = u128::from(expected_ms) * 1000;
            assert!((expected_us..=expected_us + 1000).contains(&b_us));
            assert_eq!(reservations, 1 + usize::from(cancel_a));
            assert_eq!(transport.calls.lock().unwrap().len(), 1);
        }
    }
}
