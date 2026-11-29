//! Generic DELETE experiment. HTTP traffic terminates at the in-process service.
use async_trait::async_trait;
use bytes::Bytes;
use futures::{StreamExt, future::join_all, stream};
use http_body_util::BodyExt;
use lance_core::utils::aimd::AimdConfig;
use lance_io::object_store::throttle::{AimdThrottleConfig, AimdThrottledStore};
use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};
use object_store::client::{
    ClientOptions, HttpClient, HttpConnector, HttpError, HttpRequest, HttpResponse,
    HttpResponseBody, HttpService,
};
use object_store::{ObjectStore, ObjectStoreExt, RetryConfig, path::Path};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;

const READ_BYTES: &[u8] = b"read fixture, distinct from every foreground write";
type Objects = BTreeMap<String, Bytes>;
type Trace = Vec<(u64, String, String, &'static str, u16)>;

struct Profile {
    name: String,
    a: usize,
    b: usize,
    b_ms: u64,
    constrained: bool,
    feedback: bool,
    historical: bool,
}

fn profile(name: String) -> Profile {
    let (a, b, b_ms, constrained, feedback, historical) = match name.as_str() {
        "solo" => (320, 0, 0, false, false, false),
        "plain" => (160, 160, 0, false, false, false),
        "limited" => (160, 160, 0, true, false, false),
        "pressure" => (160, 160, 0, true, true, false),
        "asymmetric" => (288, 8, 160, true, true, false),
        "historical" => (160, 160, 0, true, true, true),
        _ => panic!("unknown profile {name}"),
    };
    Profile {
        name,
        a,
        b,
        b_ms,
        constrained,
        feedback,
        historical,
    }
}

#[derive(Debug)]
struct Fixture {
    start: OnceLock<Instant>,
    objects: Mutex<Objects>,
    trace: Mutex<Trace>,
    capacity: Semaphore,
    injected: AtomicBool,
    feedback: bool,
    pulled: AtomicUsize,
    delivered: AtomicUsize,
    pending_peak: AtomicUsize,
}
impl Fixture {
    fn us(&self) -> u64 {
        self.start.get().unwrap().elapsed().as_micros() as u64
    }
    fn event(&self, method: &str, key: &str, phase: &'static str, status: u16) {
        self.trace
            .lock()
            .unwrap()
            .push((self.us(), method.into(), key.into(), phase, status));
    }
}
#[derive(Debug, Clone)]
struct Transport(Arc<Fixture>);
impl HttpConnector for Transport {
    fn connect(&self, _: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(self.clone()))
    }
}
#[async_trait]
impl HttpService for Transport {
    async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        let f = &self.0;
        let method = req.method().as_str().to_owned();
        let key = req.uri().path().rsplit('/').next().unwrap().to_owned();
        let data = req.into_body().collect().await.unwrap().to_bytes();
        f.event(&method, &key, "issue", 0);
        let _slot = f.capacity.acquire().await.unwrap();
        f.event(&method, &key, "start", 0);
        let fail = f.feedback
            && method == "DELETE"
            && key == "a-0002"
            && !f.injected.swap(true, Ordering::Relaxed);
        let latency = if fail {
            180
        } else if f.feedback && key == "a-0000" {
            250
        } else {
            18
        };
        tokio::time::sleep(Duration::from_millis(latency)).await;
        let (status, body) = if fail {
            (
                503,
                Bytes::from_static(
                    b"<Error><Code>SlowDown</Code><Message>synthetic fixture</Message></Error>",
                ),
            )
        } else {
            let mut objects = f.objects.lock().unwrap();
            match method.as_str() {
                "DELETE" => {
                    assert!(objects.remove(&key).is_some());
                    (204, Bytes::new())
                }
                "PUT" => {
                    assert!(objects.insert(key.clone(), data).is_none());
                    (200, Bytes::new())
                }
                "GET" => (200, objects.get(&key).unwrap().clone()),
                _ => panic!("unexpected method {method}"),
            }
        };
        f.event(&method, &key, "finish", status);
        Ok(http::Response::builder()
            .status(status)
            .header("Content-Length", body.len())
            .header("ETag", "\"fixture\"")
            .header("Last-Modified", "Wed, 21 Oct 2015 07:28:00 GMT")
            .body(HttpResponseBody::from(body))
            .unwrap())
    }
}
fn write_body(i: usize) -> Bytes {
    Bytes::from(format!("distinct content for write {i:04}"))
}
fn paths(prefix: &str, n: usize) -> Vec<Path> {
    (0..n)
        .map(|i| Path::from(format!("{prefix}-{i:04}")))
        .collect()
}
async fn at(f: &Fixture, ms: u64) {
    tokio::time::sleep_until((*f.start.get().unwrap() + Duration::from_millis(ms)).into()).await
}
// Same public ordered delete_stream and first/EOF boundaries as the AWS V1 adapter.
async fn run_stream(
    store: Arc<AimdThrottledStore>,
    f: Arc<Fixture>,
    label: &str,
    keys: Vec<Path>,
    due: u64,
) -> Value {
    at(&f, due).await;
    let submit = f.us();
    let input = f.clone();
    let mut results = store.delete_stream(
        stream::iter(keys.clone())
            .map(move |p| {
                let n = input.pulled.fetch_add(1, Ordering::Relaxed) + 1;
                input.pending_peak.fetch_max(
                    n.saturating_sub(input.delivered.load(Ordering::Relaxed)),
                    Ordering::Relaxed,
                );
                Ok(p)
            })
            .boxed(),
    );
    let mut ends = Vec::new();
    while let Some(path) = results.next().await {
        assert_eq!(path.unwrap(), keys[ends.len()]);
        ends.push(f.us());
        f.delivered.fetch_add(1, Ordering::Relaxed);
    }
    assert_eq!(keys.len(), ends.len());
    json!({"stream":label,"scheduled_us":due*1000,"submit_us":submit,"first_us":ends[0],"eof_us":f.us(),"keys":keys.len(),"delivered_us":ends})
}
const OFFERS: &[u64] = &[
    0, 60, 120, 180, 240, 300, 360, 420, 480, 540, 600, 780, 980, 1180, 1380, 1580, 1780, 2180,
    2680, 3080, 3580, 4080,
];
async fn foreground(
    store: Arc<AimdThrottledStore>,
    f: Arc<Fixture>,
    id: usize,
    read: bool,
    ms: u64,
) -> Value {
    at(&f, ms).await;
    let submitted = f.us();
    if read {
        let bytes = store
            .get(&Path::from("read"))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(bytes.as_ref(), READ_BYTES);
    } else {
        store
            .put(&Path::from(format!("write-{id:04}")), write_body(id).into())
            .await
            .unwrap();
    }
    json!({"kind":if read{"GET"}else{"PUT"},"id":id,"scheduled_us":ms*1000,"submit_us":submitted,"end_us":f.us()})
}
#[tokio::main(flavor = "multi_thread", worker_threads = 8)]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert_eq!(args.len(), 4);
    let p = profile(args[0].clone());
    let driver = args[1].as_str();
    assert!(matches!(driver, "independent" | "shared"));
    let fg = args[2].as_str();
    assert!(matches!(fg, "early" | "late" | "none"));
    let slots: usize = args[3].parse().unwrap();
    assert!(matches!(slots, 32 | 128));
    let mut objects = Objects::new();
    for k in paths("a", p.a).into_iter().chain(paths("b", p.b)) {
        objects.insert(k.to_string(), Bytes::from_static(b"delete fixture"));
    }
    objects.insert("read".into(), Bytes::from_static(READ_BYTES));
    let fixture = Arc::new(Fixture {
        start: OnceLock::new(),
        objects: Mutex::new(objects),
        trace: Default::default(),
        capacity: Semaphore::new(slots),
        injected: false.into(),
        feedback: p.feedback,
        pulled: 0.into(),
        delivered: 0.into(),
        pending_peak: 0.into(),
    });
    let raw = AmazonS3Builder::new()
        .with_bucket_name("fixture")
        .with_region("us-east-1")
        .with_skip_signature(true)
        .with_config(AmazonS3ConfigKey::DisableBulkDelete, "true")
        .with_retry(RetryConfig {
            max_retries: 0,
            ..Default::default()
        })
        .with_http_connector(Transport(fixture.clone()))
        .build()
        .unwrap();
    let mut cfg = AimdThrottleConfig {
        max_retries: 1,
        min_backoff_ms: 120,
        max_backoff_ms: 120,
        ..Default::default()
    };
    if p.constrained {
        cfg = cfg.with_burst_capacity(0).with_delete_aimd(
            AimdConfig::default()
                .with_initial_rate(110.)
                .with_max_rate(110.)
                .with_additive_increment(if p.historical { 300. } else { 5. })
                .with_window_duration(Duration::from_millis(100)),
        );
    }
    let store = Arc::new(AimdThrottledStore::new(Arc::new(raw), cfg).unwrap());
    fixture.start.set(Instant::now()).unwrap();
    let mut deletes = vec![run_stream(
        store.clone(),
        fixture.clone(),
        "a",
        paths("a", p.a),
        0,
    )];
    if p.b > 0 {
        deletes.push(run_stream(
            store.clone(),
            fixture.clone(),
            "b",
            paths("b", p.b),
            p.b_ms,
        ));
    }
    let mut offers = Vec::new();
    let planned: &[u64] = if fg == "none" { &[] } else { OFFERS };
    for (id, &ms) in planned.iter().enumerate() {
        let due = ms + if fg == "late" { 25 } else { 0 };
        offers.push(foreground(store.clone(), fixture.clone(), id, true, due));
        offers.push(foreground(
            store.clone(),
            fixture.clone(),
            id,
            false,
            due + 7,
        ));
    }
    let done = AtomicBool::new(false);
    let sample = async {
        let mut rates = Vec::new();
        loop {
            rates.push((fixture.us(), store.b4_delete_rate()));
            if done.load(Ordering::Acquire) {
                return rates;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    let work = async {
        let res = if driver == "shared" {
            tokio::join!(join_all(deletes), join_all(offers))
        } else {
            let ds = deletes.into_iter().map(tokio::spawn).collect::<Vec<_>>();
            let fs = offers.into_iter().map(tokio::spawn).collect::<Vec<_>>();
            let (ds, fs) = tokio::join!(join_all(ds), join_all(fs));
            (
                ds.into_iter().collect::<Result<Vec<_>, _>>().unwrap(),
                fs.into_iter().collect::<Result<Vec<_>, _>>().unwrap(),
            )
        };
        done.store(true, Ordering::Release);
        res
    };
    let ((streams, mixed), rates) = tokio::join!(work, sample);
    let trace = fixture.trace.lock().unwrap().clone();
    assert_eq!(fixture.injected.load(Ordering::Relaxed), p.feedback);
    let get_count = planned.len();
    // Read back all acknowledged writes through the same public GET and check final membership.
    for i in 0..get_count {
        let body = store
            .get(&Path::from(format!("write-{i:04}")))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(body, write_body(i));
    }
    {
        let remaining = fixture.objects.lock().unwrap();
        assert_eq!(remaining.len(), get_count + 1);
        assert_eq!(remaining["read"].as_ref(), READ_BYTES);
    }
    let rss = fs::read_to_string("/proc/self/status").unwrap();
    let highwater = rss
        .lines()
        .find(|l| l.starts_with("VmHWM:"))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()
        .unwrap();
    println!(
        "{}",
        json!({"profile":p.name,"driver":driver,"service_slots":slots,"offer":fg,"streams":streams,"foreground":mixed,"physical":trace,"rates":rates,
       "put_readback":get_count,"read_body_checks":get_count,"max_pending":fixture.pending_peak.load(Ordering::Relaxed),
       "peak_rss_kib":highwater,"verified":true})
    );
}
