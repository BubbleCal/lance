// In-process S3 transport with observed deletion effects; no external connection.
use async_trait::async_trait;
use bytes::Bytes;
use futures::{FutureExt, StreamExt, stream};
use lance_core::utils::aimd::AimdConfig;
use lance_io::object_store::throttle::{AimdThrottleConfig, AimdThrottledStore};
use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};
use object_store::client::{
    ClientOptions, HttpClient, HttpConnector, HttpError, HttpRequest, HttpResponse,
    HttpResponseBody, HttpService,
};
use object_store::{ObjectStore, RetryConfig, path::Path};
use serde_json::{Value, json};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
#[derive(Debug)]
struct Ledger {
    start: Instant,
    events: Mutex<Vec<(String, String, u64)>>,
}
impl Ledger {
    fn log(&self, key: &str, kind: &str) {
        self.events.lock().unwrap().push((
            key.to_owned(),
            kind.to_owned(),
            self.start.elapsed().as_micros() as u64,
        ));
    }
}
#[derive(Debug, Clone)]
struct Hook(Arc<Ledger>);
impl HttpConnector for Hook {
    fn connect(&self, _: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(self.clone()))
    }
}
#[async_trait]
impl HttpService for Hook {
    async fn call(&self, r: HttpRequest) -> Result<HttpResponse, HttpError> {
        assert_eq!(r.method(), http::Method::DELETE);
        let key = r.uri().path().rsplit('/').next().unwrap().to_owned();
        let fail = {
            let rows = self.0.events.lock().unwrap();
            (key == "retry" || key == "step")
                && !rows.iter().any(|(k, t, _)| k == &key && t == "sent")
        };
        self.0.log(&key, "sent");
        if fail {
            if key == "step" {
                tokio::time::sleep(Duration::from_millis(130)).await;
            }
            self.0.log(&key, "synthetic_503");
            return Ok(http::Response::builder()
                .status(503)
                .body(HttpResponseBody::from(Bytes::from_static(
                    b"<Error><Code>SlowDown</Code></Error>",
                )))
                .unwrap());
        }
        self.0.log(&key, "applied");
        if key == "hold" || key == "head" {
            futures::future::pending::<()>().await
        }
        self.0.log(&key, "ack");
        Ok(http::Response::builder()
            .status(204)
            .body(HttpResponseBody::from(Bytes::new()))
            .unwrap())
    }
}
fn store(rate: f64, burst: u32) -> (AimdThrottledStore, Arc<Ledger>) {
    let l = Arc::new(Ledger {
        start: Instant::now(),
        events: Default::default(),
    });
    let source = AmazonS3Builder::new()
        .with_bucket_name("fixture")
        .with_region("us-east-1")
        .with_skip_signature(true)
        .with_config(AmazonS3ConfigKey::DisableBulkDelete, "true")
        .with_retry(RetryConfig {
            max_retries: 0,
            ..Default::default()
        })
        .with_http_connector(Hook(l.clone()))
        .build()
        .unwrap();
    let config = AimdThrottleConfig {
        max_retries: 1,
        min_backoff_ms: 120,
        max_backoff_ms: 120,
        ..Default::default()
    }
    .with_burst_capacity(burst)
    .with_delete_aimd(
        AimdConfig::default()
            .with_initial_rate(rate)
            .with_max_rate(rate)
            .with_additive_increment(1.0)
            .with_window_duration(Duration::from_millis(40)),
    );
    (
        AimdThrottledStore::new(Arc::new(source), config).unwrap(),
        l,
    )
}
fn now(l: &Ledger) -> u64 {
    l.start.elapsed().as_micros() as u64
}
async fn cancel(stage: &str) -> Value {
    let wait = stage == "unpolled" || stage == "token";
    let (store, l) = store(10., if wait { 0 } else { 8 });
    let keys = match stage {
        "retry" => vec!["retry"],
        "issued" => vec!["hold"],
        "undelivered" => vec!["head", "late"],
        _ => vec!["a"],
    };
    let pulled = Arc::new(AtomicUsize::new(0));
    let counter = pulled.clone();
    let mut a = store.delete_stream(
        stream::iter(keys)
            .map(move |k| {
                counter.fetch_add(1, Ordering::Relaxed);
                Ok(Path::from(k))
            })
            .boxed(),
    );
    if stage != "unpolled" {
        assert!(a.next().now_or_never().is_none());
    }
    let cancel_us = now(&l);
    drop(a);
    let bkeys = ["b-first", "b-next"];
    let mut b = store.delete_stream(stream::iter(bkeys.map(|k| Ok(Path::from(k)))).boxed());
    let mut times = Vec::new();
    while let Some(v) = b.next().await {
        let _ = v.unwrap();
        times.push(now(&l));
    }
    tokio::time::sleep(Duration::from_millis(150)).await;
    let events = l.events.lock().unwrap().clone();
    let count = |k: &str, t: &str| {
        events
            .iter()
            .filter(|(key, event, _)| key == k && event == t)
            .count()
    };
    for key in bkeys {
        assert_eq!(count(key, "applied"), 1);
    }
    match stage {
        "unpolled" => {
            assert_eq!(pulled.load(Ordering::Relaxed), 0);
            assert_eq!(count("a", "sent"), 0);
        }
        "token" => {
            assert_eq!(pulled.load(Ordering::Relaxed), 1);
            assert_eq!(count("a", "sent"), 0);
        }
        "retry" => {
            assert_eq!(count("retry", "sent"), 1);
            assert_eq!(count("retry", "synthetic_503"), 1);
            assert_eq!(count("retry", "applied"), 0);
        }
        "issued" => {
            assert_eq!(count("hold", "sent"), 1);
            assert_eq!(count("hold", "applied"), 1);
            assert_eq!(count("hold", "ack"), 0);
        }
        "undelivered" => {
            assert_eq!(count("head", "sent"), 1);
            assert_eq!(count("head", "ack"), 0);
            assert_eq!(count("late", "ack"), 1);
            assert_eq!(count("late", "applied"), 1);
        }
        _ => unreachable!(),
    }
    json!({"stage":stage,"drop_us":cancel_us,"pulled":pulled.load(Ordering::Relaxed),"other_first_us":times[0]-cancel_us,"other_second_us":times[1]-cancel_us,"events":events})
}
async fn feedback() -> Value {
    let (store, l) = store(24., 0);
    let a = std::iter::once("step".to_string()).chain((0..16).map(|i| format!("a{i}")));
    let b = (0..16).map(|i| format!("b{i}"));
    let stream_a = store.delete_stream(stream::iter(a.map(|n| Ok(Path::from(n)))).boxed());
    let stream_b = store.delete_stream(stream::iter(b.map(|n| Ok(Path::from(n)))).boxed());
    let (a, b) = tokio::join!(stream_a.collect::<Vec<_>>(), stream_b.collect::<Vec<_>>());
    assert!(a.iter().chain(&b).all(|r| r.is_ok()));
    assert_eq!(a.len() + b.len(), 33);
    let events = l.events.lock().unwrap().clone();
    assert_eq!(
        events
            .iter()
            .filter(|(k, v, _)| k == "step" && v == "sent")
            .count(),
        2
    );
    assert_eq!(events.iter().filter(|(_, v, _)| v == "applied").count(), 33);
    json!({"stage":"rate_step","events":events})
}
#[tokio::main]
async fn main() {
    for stage in ["unpolled", "token", "retry", "issued", "undelivered"] {
        println!("{}", cancel(stage).await)
    }
    println!("{}", feedback().await);
}

#[tokio::test]
async fn ordered_head_limits_undelivered_successes_without_blocking_another_stream() {
    let (store, ledger) = store(1000.0, 128);
    let keys = std::iter::once("head".to_owned()).chain((1..64).map(|i| format!("queued-{i}")));
    let mut blocked =
        store.delete_stream(stream::iter(keys.map(|key| Ok(Path::from(key)))).boxed());
    for _ in 0..16 {
        assert!(blocked.next().now_or_never().is_none());
        tokio::task::yield_now().await;
    }
    let mut peer = store.delete_stream(stream::iter([Ok(Path::from("peer"))]).boxed());
    assert_eq!(peer.next().await.unwrap().unwrap(), Path::from("peer"));
    let events = ledger.events.lock().unwrap().clone();
    assert_eq!(
        events
            .iter()
            .filter(|(k, e, _)| k == "head" && e == "sent")
            .count(),
        1
    );
    let acknowledged = events
        .iter()
        .filter(|(k, e, _)| k.starts_with("queued-") && e == "ack")
        .count();
    assert_eq!(acknowledged, 9);
    drop(blocked);
}
