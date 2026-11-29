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
            assert_eq!(permits, if retry_owner == "lance" { 2 } else { 1 });
            let expected_outcomes = if retry_owner == "lance" {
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
