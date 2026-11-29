// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
use arrow_array::{Float32Array, Int64Array};
use futures::TryStreamExt;
use lance::dataset::builder::DatasetBuilder;
use lance::session::Session;
use lance_core::cache::{CacheKey, CacheSnapshotMode, LanceCache, QuickCacheBackend};
use serde_json::{Value, json};
use std::{
    borrow::Cow,
    fs,
    path::Path,
    sync::{
        Arc, Barrier, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

fn ordinary_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
}

async fn residency(manifest: &Path) -> Value {
    let fixture: Value = serde_json::from_slice(&fs::read(manifest).unwrap()).unwrap();
    let graph = &fixture["hnsw"];
    let samples = graph["sample"].as_array().unwrap();
    assert_eq!(samples.len(), 100);
    let session = Arc::new(Session::new(6 << 30, 1 << 30, Default::default()));
    let dataset = DatasetBuilder::from_uri(graph["path"].as_str().unwrap())
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), graph["version"].as_u64().unwrap());
    let object_store = dataset.object_store(None).await.unwrap();
    let mut phases = serde_json::Map::new();
    for phase in ["warm", "measured"] {
        let io = object_store.io_stats_snapshot();
        let mut records = Vec::new();
        for sample in samples {
            let vector: Vec<f32> = serde_json::from_value(sample.clone()).unwrap();
            let before = lance::index::vector::ivf::v2::b4_partition_reads();
            let start = Instant::now();
            let mut scan = dataset.scan();
            scan.project(&["id"])
                .unwrap()
                .nearest("vector", &Float32Array::from(vector), 10)
                .unwrap()
                .nprobes(9)
                .ef(320);
            let mut stream = scan.try_into_stream().await.unwrap();
            let mut batches = Vec::new();
            let mut first = None;
            while let Some(batch) = stream.try_next().await.unwrap() {
                if batch.num_rows() > 0 && first.is_none() {
                    first = Some(start.elapsed());
                }
                batches.push(batch);
            }
            let elapsed = start.elapsed();
            let mut ids = Vec::<i64>::new();
            let mut bits = Vec::<u32>::new();
            for batch in batches {
                let column = batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                ids.extend_from_slice(column.values().as_ref());
                let scores = batch
                    .column_by_name("_distance")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .unwrap();
                bits.extend(scores.values().iter().map(|v| v.to_bits()));
            }
            assert_eq!(ids.len(), 10);
            records.push(json!({
                "ids": ids, "bits": bits, "first_ns": first.unwrap().as_nanos() as u64,
                "eof_ns": elapsed.as_nanos() as u64,
                "loads": lance::index::vector::ivf::v2::b4_partition_reads() - before
            }));
        }
        let end = object_store.io_stats_snapshot();
        let cache = session
            .cache_diagnostics_by_type(CacheSnapshotMode::Refreshed)
            .await
            .index;
        let occupancy = cache.by_type.unwrap().occupancy.unwrap();
        let partitions = occupancy
            .types
            .iter()
            .find(|row| row.type_name == "IVFPartition");
        phases.insert(
            phase.to_owned(),
            json!({
                "records": records, "read_bytes": end.read_bytes - io.read_bytes,
                "read_iops": end.read_iops - io.read_iops, "cache_bytes": cache.backend.size_bytes,
                "partition_count": partitions.map_or(0, |p| p.num_entries),
                "partition_bytes": partitions.map_or(0, |p| p.size_bytes),
            }),
        );
    }
    Value::Object(phases)
}

const KEYS: usize = 128;
const PAYLOAD: usize = 128 << 10;
struct Page(usize);
impl CacheKey for Page {
    type ValueType = Vec<u8>;
    fn key(&self) -> Cow<'_, str> {
        self.0.to_string().into()
    }
    fn type_name() -> &'static str {
        "WL020Page"
    }
}

async fn fetch(cache: &LanceCache, key: usize, loads: &AtomicU64) {
    let value = cache
        .get_or_insert_with_key(Page(key), || async {
            loads.fetch_add(1, Ordering::Relaxed);
            Ok(vec![key as u8; PAYLOAD])
        })
        .await
        .unwrap();
    assert_eq!(value[16], key as u8);
}

fn ordinary(shape: &str) -> Value {
    let capacity = match shape {
        "plain-pressure" => 10 << 20,
        "plain-fit" => 32 << 20,
        _ => unreachable!(),
    };
    let cache =
        LanceCache::with_backend(Arc::new(QuickCacheBackend::with_shared_capacity(capacity)));
    let rt = ordinary_runtime();
    let loads = AtomicU64::new(0);
    rt.block_on(async {
        for key in 0..KEYS {
            fetch(&cache, key, &loads).await;
        }
    });
    let before = rt.block_on(cache.size_bytes());
    loads.store(0, Ordering::Relaxed);
    let readers = 64;
    let ready = Barrier::new(readers + 1);
    let clock = OnceLock::<Instant>::new();
    let (mut samples, calls, elapsed) = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for worker in 0..readers {
            let (ready, clock, cache, loads) = (&ready, &clock, &cache, &loads);
            handles.push(scope.spawn(move || {
                let rt = ordinary_runtime();
                let mut rng = 65537 * (worker as u64 + 1);
                let mut calls = 0u64;
                let mut samples = Vec::new();
                ready.wait();
                while clock.get().is_none() {
                    std::hint::spin_loop();
                }
                let deadline = *clock.get().unwrap() + Duration::from_secs(4);
                rt.block_on(async {
                    while Instant::now() < deadline {
                        for _ in 0..64 {
                            rng ^= rng << 13;
                            rng ^= rng >> 7;
                            rng ^= rng << 17;
                            let start = ((rng >> 32) & 255 == 0).then(Instant::now);
                            fetch(cache, rng as usize % KEYS, loads).await;
                            if let Some(now) = start {
                                samples.push(now.elapsed().as_nanos() as u64);
                            }
                            calls += 1;
                        }
                    }
                });
                (samples, calls, Instant::now())
            }));
        }
        ready.wait();
        let start = *clock.get_or_init(Instant::now);
        let mut all = Vec::new();
        let mut total = 0;
        let mut elapsed = Duration::ZERO;
        for thread in handles {
            let (samples, calls, end) = thread.join().unwrap();
            all.extend(samples);
            total += calls;
            elapsed = elapsed.max(end.duration_since(start));
        }
        (all, total, elapsed)
    });
    samples.sort_unstable();
    let p99 = samples[(99 * samples.len()).div_ceil(100) - 1];
    json!({"calls":calls, "elapsed_ns":elapsed.as_nanos() as u64, "qps":calls as f64/elapsed.as_secs_f64(), "samples":samples.len(),
           "p99_ns":p99, "loads":loads.load(Ordering::Relaxed), "weighted_before":before, "weighted_after":rt.block_on(cache.size_bytes()), "capacity":capacity})
}

fn memory() -> Value {
    let cgroup = fs::read_to_string("/proc/self/cgroup").unwrap();
    let path = cgroup.lines().find_map(|s| s.strip_prefix("0::")).unwrap();
    let cgroup = Path::new("/sys/fs/cgroup").join(path.trim_start_matches('/'));
    let field = |name: &str| {
        fs::read_to_string(cgroup.join(name))
            .unwrap()
            .trim()
            .to_owned()
    };
    let status = fs::read_to_string("/proc/self/status").unwrap();
    let rss_kib = status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse::<u64>()
        .unwrap();
    json!({"peak_bytes":field("memory.peak").parse::<u64>().unwrap(), "rss_peak_bytes":rss_kib * 1024,
           "cpus":field("cpuset.cpus.effective"), "limit":field("memory.max"), "swap":field("memory.swap.max"),
           "events":field("memory.events")})
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let identity = QuickCacheBackend::b4_single_victim_identity();
    let shape = args[1].as_str();
    if shape == "identity" {
        println!("{identity}");
        return;
    }
    let value = match shape {
        "real-6g" => tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(residency(Path::new(&args[2]))),
        "plain-fit" | "plain-pressure" => ordinary(shape),
        _ => panic!("unknown shape"),
    };
    println!(
        "{}",
        json!({"source": identity, "shape":shape, "memory":memory(), "result":value})
    );
}
