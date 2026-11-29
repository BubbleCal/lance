//! Benchmark entry point for the two frozen source revisions. All timings use one process clock.
use async_trait::async_trait;
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, future::join_all, stream};
use lance_core::utils::aimd::AimdConfig;
use lance_io::object_store::throttle::{AimdThrottleConfig, AimdThrottledStore};
use lance_io::object_store::{
    ObjectStore, ObjectStoreParams, ObjectStoreRegistry, StorageOptionsAccessor,
};
use object_store::client::{
    ClientOptions, HttpClient, HttpConnector, HttpError, HttpRequest, HttpResponse,
    HttpResponseBody, ReqwestConnector,
};
use object_store::{ObjectStoreExt, PutMode, path::Path};
use serde_json::{Value, json};
use std::{
    collections::{BTreeSet, HashMap},
    fs,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

type Store = Arc<dyn object_store::ObjectStore>;
const DATA: &[u8] = b"delete-ordered-v1-fixture";
const OFFERS: [u64; 22] = [
    0, 60, 120, 180, 240, 300, 360, 420, 480, 540, 600, 780, 980, 1180, 1380, 1580, 1780, 2180,
    2680, 3080, 3580, 4080,
];
const SHA: &str = env!("B4_PRODUCT_SHA");
tokio::task_local! {static OP: String;}
#[derive(Default, Debug)]
struct Trace {
    start: OnceLock<Instant>,
    rows: Mutex<Vec<Value>>,
    injected: AtomicBool,
    late: bool,
    bucket: String,
    loopback: bool,
    active: std::sync::atomic::AtomicUsize,
}
impl Trace {
    fn us(&self) -> u64 {
        self.start.get().unwrap().elapsed().as_micros() as u64
    }
    fn record(&self, v: Value) {
        self.rows.lock().unwrap().push(v);
    }
}
#[derive(Debug)]
struct Connector(Arc<Trace>);
#[derive(Debug)]
struct Service(HttpClient, Arc<Trace>);
impl HttpConnector for Connector {
    fn connect(&self, c: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(Service(
            ReqwestConnector::default().connect(c)?,
            self.0.clone(),
        )))
    }
}
#[async_trait]
impl object_store::client::HttpService for Service {
    async fn call(&self, r: HttpRequest) -> Result<HttpResponse, HttpError> {
        let Ok(op) = OP.try_with(Clone::clone) else {
            return self.0.execute(r).await;
        };
        let t = &self.1;
        let method = r.method().to_string();
        let host = r.uri().host().unwrap().to_owned();
        let real_host = host == "s3.us-east-1.amazonaws.com"
            || host == "s3.amazonaws.com"
            || host == format!("{}.s3.us-east-1.amazonaws.com", t.bucket)
            || host == format!("{}.s3.amazonaws.com", t.bucket);
        let aws_endpoint = if t.loopback {
            host == "127.0.0.1"
        } else {
            real_host
        };
        let signed = r
            .headers()
            .get(http::header::AUTHORIZATION)
            .and_then(|h| h.to_str().ok())
            .is_some_and(|h| h.starts_with("AWS4-HMAC-SHA256 "));
        assert!(
            aws_endpoint && signed,
            "unexpected S3 endpoint or unsigned timed attempt"
        );
        let key = r.uri().path().rsplit('/').next().unwrap().to_owned();
        let bulk = r.method() == http::Method::POST
            && r.uri()
                .query()
                .is_some_and(|q| q.split('&').any(|x| x == "delete" || x == "delete="));
        let local = t.late
            && method == "DELETE"
            && key == "a-0002"
            && !t.injected.swap(true, Ordering::Relaxed);
        let issue = t.us();
        let depth = t.active.fetch_add(1, Ordering::Relaxed) + 1;
        if t.late && method == "DELETE" && (key == "a-0000" || local) {
            tokio::time::sleep(Duration::from_millis(if local { 180 } else { 250 })).await;
        }
        let send = t.us();
        let res = if local {
            Ok(http::Response::builder()
                .status(503)
                .body(HttpResponseBody::from(Bytes::from_static(
                    b"<Error><Code>SlowDown</Code><Message>controlled connector</Message></Error>",
                )))
                .unwrap())
        } else {
            self.0.execute(r).await
        };
        let status = res.as_ref().map_or(0, |r| r.status().as_u16());
        t.record(json!({"event":"http","host":host,"signed":signed,"op":op,"method":method,"key":key,"bulk":bulk,"issue_us":issue,"dispatch_us":if local{None}else{Some(send)},"header_us":t.us(),"status":status,"synthetic":local,"depth":depth}));
        t.active.fetch_sub(1, Ordering::Relaxed);
        res
    }
}
fn write(path: &str, value: Value) {
    let tmp = format!("{path}.tmp");
    fs::write(&tmp, serde_json::to_vec(&value).unwrap()).unwrap();
    fs::rename(tmp, path).unwrap();
}
async fn wait(file: &str) {
    while !std::path::Path::new(file).exists() {
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}
async fn at(t: &Trace, ms: u64) {
    tokio::time::sleep_until((*t.start.get().unwrap() + Duration::from_millis(ms)).into()).await;
}
fn key(root: &Path, label: &str, i: usize) -> Path {
    root.clone().join(format!("{label}-{i:04}"))
}
fn write_value(id: usize) -> Bytes {
    Bytes::from(format!("ordered write {id:04}"))
}
async fn run_stream(
    store: Store,
    t: Arc<Trace>,
    paths: Vec<Path>,
    label: &'static str,
    ms: u64,
) -> Value {
    at(&t, ms).await;
    let submit = t.us();
    let input = t.clone();
    let mut deleted = store.delete_stream(
        stream::iter(paths.clone())
            .map(move |p| {
                input.record(json!({"event":"pull","op":label,"key":p.filename(),"us":input.us()}));
                Ok(p)
            })
            .boxed(),
    );
    let mut ends = Vec::with_capacity(paths.len());
    while let Some(item) = deleted.next().await {
        let seen = item.unwrap();
        assert_eq!(seen, paths[ends.len()]);
        let us = t.us();
        ends.push(us);
        t.record(json!({"event":"deliver","op":label,"key":seen.filename(),"us":us}));
    }
    assert_eq!(ends.len(), paths.len());
    json!({"op":label,"scheduled_us":ms*1000,"submit_us":submit,"first_us":ends[0],"eof_us":t.us(),"keys":ends.len()})
}
async fn foreground(
    store: Store,
    root: Path,
    t: Arc<Trace>,
    id: usize,
    get: bool,
    ms: u64,
) -> Value {
    at(&t, ms).await;
    let submit = t.us();
    if get {
        assert_eq!(
            store
                .get(&root.join("read"))
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap()
                .as_ref(),
            DATA
        );
    } else {
        store
            .put_opts(
                &key(&root, "write", id),
                write_value(id).into(),
                PutMode::Create.into(),
            )
            .await
            .unwrap();
    }
    json!({"id":format!("{}-{id}",if get{"get"}else{"put"}),"kind":if get{"read"}else{"write"},"scheduled_us":ms*1000,"submit_us":submit,"end_us":t.us()})
}
#[tokio::main(flavor = "multi_thread", worker_threads = 8)]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.as_slice() == ["linked-throttle"] {
        use std::io::Write;
        std::io::stdout()
            .lock()
            .write_all(lance_io::object_store::throttle::b4_linked_throttle_source())
            .unwrap();
        return;
    }
    assert_eq!(args.len(), 5);
    let (phase, mode, cell, state, prefix) = (
        &args[0],
        args[1].as_str(),
        &args[2],
        args[3].as_str(),
        &args[4],
    );
    assert!(
        prefix.starts_with("yang-agent-b4-delord-")
            && prefix.len() <= 60
            && prefix
                .bytes()
                .all(|v| v.is_ascii_lowercase() || v.is_ascii_digit() || v == b'-')
    );
    assert!(["cold", "hot"].contains(&state));
    assert!((1..=2).any(|p| {
        ["baseline", "candidate"]
            .into_iter()
            .any(|arm| cell == &format!("p{p:03}-{state}-{arm}"))
    }));
    let (a, b, b_due, native) = match mode {
        "equal" => (160, 160, 0, false),
        "late" => (288, 8, 160, false),
        "native" => (1001, 8, 0, true),
        _ => panic!(),
    };
    let loopback = std::env::var("B4_SEMANTIC_LOOPBACK").as_deref() == Ok("1");
    let bucket = std::env::var("B4_S3_BUCKET").unwrap();
    if loopback {
        assert_eq!(bucket, "preflight");
        assert_eq!(prefix, "yang-agent-b4-delord-offline");
    }
    let t = Arc::new(Trace {
        bucket: bucket.clone(),
        loopback,
        late: mode == "late",
        ..Default::default()
    });
    let failed_trace = t.clone();
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if failed_trace.start.get().is_some() {
            if let Ok(rows) = failed_trace.rows.try_lock() {
                if let Ok(contents) = serde_json::to_vec(&*rows) {
                    let _ = fs::write("failed-trace.json", contents);
                }
            }
        }
        previous(info);
    }));
    let mut options = HashMap::<String, String>::from([
        ("region".into(), "us-east-1".into()),
        ("client_max_retries".into(), "0".into()),
        ("aws_disable_bulk_delete".into(), (!native).to_string()),
        (
            "lance_aimd_max_retries".into(),
            if native { "1" } else { "0" }.into(),
        ),
    ]);
    if loopback {
        options.extend([
            ("endpoint".into(), "http://127.0.0.1:28743".into()),
            ("allow_http".into(), "true".into()),
            ("aws_virtual_hosted_style_request".into(), "false".into()),
            ("aws_access_key_id".into(), "preflight".into()),
            ("aws_secret_access_key".into(), "preflight".into()),
        ]);
    }
    let params = ObjectStoreParams {
        http_connector: Some(Arc::new(Connector(t.clone()))),
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            options,
        ))),
        ..Default::default()
    };
    let (inner, root) = ObjectStore::from_uri_and_params(
        Arc::new(ObjectStoreRegistry::default()),
        &format!("s3://{bucket}/{prefix}/{mode}/{cell}"),
        &params,
    )
    .await
    .unwrap();
    let raw = inner.inner.clone();
    let a_keys: Vec<_> = (0..a).map(|i| key(&root, "a", i)).collect();
    let b_keys: Vec<_> = (0..b).map(|i| key(&root, "b", i)).collect();
    let read = root.clone().join("read");
    if phase == "seed" {
        let paths = a_keys.into_iter().chain(b_keys).chain([read]);
        stream::iter(paths)
            .for_each_concurrent(16, |p| {
                let raw = raw.clone();
                async move {
                    raw.put_opts(&p, Bytes::from_static(DATA).into(), PutMode::Create.into())
                        .await
                        .unwrap();
                }
            })
            .await;
        return;
    }
    assert_eq!(phase, "serve");
    let target: Store = if native {
        raw.clone()
    } else {
        let cfg = AimdThrottleConfig {
            max_retries: 1,
            min_backoff_ms: 120,
            max_backoff_ms: 120,
            ..Default::default()
        }
        .with_burst_capacity(0)
        .with_delete_aimd(
            AimdConfig::default()
                .with_initial_rate(110.)
                .with_max_rate(110.)
                .with_additive_increment(5.)
                .with_window_duration(Duration::from_millis(100)),
        );
        Arc::new(AimdThrottledStore::new(raw.clone(), cfg).unwrap())
    };
    if state == "hot" {
        assert_eq!(
            raw.get(&read)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap()
                .as_ref(),
            DATA
        );
    }
    write(
        "ready",
        json!({"sha":SHA,"pid":std::process::id(),"route":if native{"provider-native"}else{"public-generic-wrapper"},"hot":state=="hot"}),
    );
    wait("go").await;
    let wall = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    t.start.set(Instant::now()).unwrap();
    let streams = vec![
        OP.scope(
            "a".into(),
            run_stream(target.clone(), t.clone(), a_keys, "a", 0),
        ),
        OP.scope(
            "b".into(),
            run_stream(target.clone(), t.clone(), b_keys, "b", b_due),
        ),
    ];
    let mut offers = Vec::new();
    for (id, ms) in OFFERS.into_iter().enumerate() {
        for get in [true, false] {
            let label = format!("{}-{id}", if get { "get" } else { "put" });
            offers.push(OP.scope(
                label,
                foreground(
                    target.clone(),
                    root.clone(),
                    t.clone(),
                    id,
                    get,
                    ms + if get { 0 } else { 7 },
                ),
            ));
        }
    }
    let (streams, mixed) = if mode == "late" {
        let sd: Vec<_> = streams.into_iter().map(tokio::spawn).collect();
        let fg: Vec<_> = offers.into_iter().map(tokio::spawn).collect();
        let (s, f) = tokio::join!(join_all(sd), join_all(fg));
        (
            s.into_iter().map(Result::unwrap).collect(),
            f.into_iter().map(Result::unwrap).collect(),
        )
    } else {
        tokio::join!(join_all(streams), join_all(offers))
    };
    write(
        "load-done",
        json!({"wall_ns":wall,"route_counts":lance_io::object_store::throttle::b4_measured_delete_route_counts(),"streams":streams,"mixed":mixed,"trace":*t.rows.lock().unwrap()}),
    );
    wait("verify").await;
    let expected: BTreeSet<_> = (0..OFFERS.len())
        .map(|id| key(&root, "write", id))
        .chain([read])
        .collect();
    let visible: BTreeSet<_> = raw
        .list(Some(&root))
        .map_ok(|m| m.location)
        .try_collect()
        .await
        .unwrap();
    assert_eq!(visible, expected);
    for i in 0..OFFERS.len() {
        assert_eq!(
            raw.get(&key(&root, "write", i))
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap(),
            write_value(i)
        );
    }
    write(
        "verified",
        json!({"semantic":true,"active":t.active.load(Ordering::Relaxed),"visible":visible.len(),"write_readbacks":OFFERS.len()}),
    );
    wait("stop").await;
}
