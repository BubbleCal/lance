// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{Arc, Mutex};

use super::{
    BackendCounters, ESTIMATED_AVG_ENTRY_BYTES, EntryLifecycle, EntryWeighter, InternalCacheKey,
    QuickEntry, RemovalSummary,
};

pub(super) type Store = quick_cache::sync::Cache<
    InternalCacheKey,
    QuickEntry,
    EntryWeighter,
    quick_cache::DefaultHashBuilder,
    EntryLifecycle,
>;

pub(super) type LoadGuard<'a> = quick_cache::sync::PlaceholderGuard<
    'a,
    InternalCacheKey,
    QuickEntry,
    EntryWeighter,
    quick_cache::DefaultHashBuilder,
    EntryLifecycle,
>;

struct Share {
    capacity: u64,
    // True only after a donor search found no idle bytes left in this shard.
    // A publication, removal, or capacity change can make space again.
    full: bool,
}

/// A regular Quick cache, or a set of independent one-shard caches that can
/// lend capacity. Only admissions and resizes touch the shared budget.
pub(super) struct Stores {
    stores: Box<[Store]>,
    shares: Option<Mutex<Vec<Share>>>,
    resized: Option<Arc<Mutex<Vec<QuickEntry>>>>,
}

impl Stores {
    pub(super) fn new(
        capacity: usize,
        shards: usize,
        shared: bool,
        metrics: &Arc<BackendCounters>,
    ) -> Self {
        let count = if shared { shards } else { 1 };
        let shares: Vec<u64> = (0..count)
            .map(|i| (capacity / count + usize::from(i < capacity % count)) as u64)
            .collect();
        let inner_shards = if shared { 1 } else { shards };
        let resized = shared.then(|| Arc::new(Mutex::new(Vec::new())));
        let stores = shares
            .iter()
            .map(|&share| {
                let estimated_items = (share as usize / ESTIMATED_AVG_ENTRY_BYTES)
                    .clamp(inner_shards * 32, 1_000_000 / count);
                let mut options = quick_cache::OptionsBuilder::new();
                options
                    .estimated_items_capacity(estimated_items)
                    .shards(inner_shards);
                if shared {
                    // A single partition can fill its entire borrowed share. Keep
                    // the physical minimum at one byte: no key fits in one byte,
                    // and resizing Quick from zero resets its hot fraction to 97%.
                    options.weight_capacity(share.max(1)).hot_allocation(1.0);
                } else {
                    options.weight_capacity(share);
                }
                Store::with_options(
                    options
                        .build()
                        .expect("weight and item capacities are configured"),
                    EntryWeighter,
                    Default::default(),
                    EntryLifecycle {
                        metrics: metrics.clone(),
                        resized: resized.clone(),
                    },
                )
            })
            .collect();
        Self {
            stores,
            resized,
            shares: shared.then(|| {
                Mutex::new(
                    shares
                        .into_iter()
                        .map(|capacity| Share {
                            capacity,
                            full: false,
                        })
                        .collect(),
                )
            }),
        }
    }

    fn index(&self, key: &InternalCacheKey) -> usize {
        // This byte is part of an already uniformly distributed BLAKE3 digest.
        usize::from(key.as_bytes()[0]) & (self.stores.len() - 1)
    }

    pub(super) fn store(&self, key: &InternalCacheKey) -> &Store {
        &self.stores[self.index(key)]
    }

    pub(super) fn remove(
        &self,
        key: &InternalCacheKey,
        expected_submission: Option<u64>,
    ) -> Option<(InternalCacheKey, QuickEntry)> {
        let mut shares = self
            .shares
            .as_ref()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
        let store = self.store(key);
        let removed = match expected_submission {
            Some(id) => store.remove_if(key, |v| v.submission_id == id),
            None => store.remove(key),
        };
        if removed.is_some()
            && let Some(shares) = &mut shares
        {
            shares[self.index(key)].full = false;
        }
        removed
    }

    // A large guarded load can briefly release its oversized placeholder before
    // publishing at the borrowed capacity. Synchronize new loaders across that
    // interval. Ordinary resident hits never enter this path.
    pub(super) fn published_while_joining(&self, key: &InternalCacheKey) -> Option<QuickEntry> {
        let shares = self.shares.as_ref()?;
        let _admission = shares.lock().unwrap_or_else(|e| e.into_inner());
        self.store(key).get(key)
    }

    pub(super) fn admit(
        &self,
        key: &InternalCacheKey,
        item: QuickEntry,
        mut guard: Option<LoadGuard<'_>>,
    ) -> Result<RemovalSummary, QuickEntry> {
        let store = self.store(key);
        let publish = |item, guard: Option<LoadGuard<'_>>| match guard {
            Some(guard) => guard.insert_with_lifecycle(item),
            None => Ok(store.insert_with_lifecycle(*key, item)),
        };
        let Some(shares) = &self.shares else {
            return publish(item, guard);
        };
        let mut shares = shares.lock().unwrap_or_else(|e| e.into_inner());
        let weight = quick_cache::Weighter::weight(&EntryWeighter, key, &item);
        let target = self.index(key);
        shares[target].full = false;
        let resident = store.weight();
        let available = shares[target].capacity - resident;
        let mut reclaimed = false;
        // Quick adds a candidate to the live weight before eviction. A
        // synthetic declared size can exceed what its u64 accumulator can
        // represent even though the returned payload is small.
        if resident.checked_add(weight).is_none() {
            return Ok(RemovalSummary {
                count: 1,
                bytes: u128::from(weight),
                first: None,
                retained: Vec::new(),
            });
        }
        if weight > available {
            let old = store.peek(key).map_or(0, |v| {
                quick_cache::Weighter::weight(&EntryWeighter, key, &v)
            });
            let needed = weight.saturating_sub(available + old);
            if needed > 0 && weight <= shares.iter().map(|share| share.capacity).sum::<u64>() {
                if weight > shares[target].capacity
                    && let Some(owner) = guard.take()
                {
                    // Quick checks placeholder identity before checking weight.
                    // Here the candidate is too heavy for this store. A live
                    // guard delivers it to waiters and releases the placeholder
                    // without retaining it. A superseded guard returns Err
                    // before we reclaim any other shard's residents.
                    owner.insert_with_lifecycle(item.clone())?;
                }
                // First use idle capacity. A fitting working set is admitted
                // regardless of its distribution, including after replacements.
                let mut borrowed = 0;
                for offset in 1..shares.len() {
                    let donor = (target + offset) % shares.len();
                    if shares[donor].full {
                        continue;
                    }
                    let spare = shares[donor].capacity - self.stores[donor].weight();
                    let take = spare.min(needed - borrowed);
                    shares[donor].full = take == spare;
                    if take > 0 {
                        shares[donor].capacity -= take;
                        self.stores[donor].set_capacity(shares[donor].capacity.max(1));
                        borrowed += take;
                    }
                    if borrowed == needed {
                        break;
                    }
                }
                // At capacity, evict locally. Displace another shard's
                // residents only for an object that cannot fit even by itself.
                for offset in 1..shares.len() {
                    let remaining = weight.saturating_sub(shares[target].capacity + borrowed);
                    if remaining == 0 {
                        break;
                    }
                    let donor = (target + offset) % shares.len();
                    let take = shares[donor].capacity.min(remaining);
                    if take > 0 {
                        shares[donor].capacity -= take;
                        self.stores[donor].set_capacity(shares[donor].capacity.max(1));
                        borrowed += take;
                        shares[donor].full = false;
                        reclaimed = true;
                    }
                }
                if borrowed > 0 {
                    shares[target].capacity += borrowed;
                    store.set_capacity(shares[target].capacity);
                }
            }
        }
        let mut result = publish(item, guard);
        if reclaimed && let Ok(summary) = &mut result {
            // An occupied donor is touched only after a successful guard
            // check. All remaining publications are direct writes.
            self.take_resized(&mut summary.retained);
        }
        result
    }

    fn take_resized(&self, keep: &mut Vec<QuickEntry>) {
        if let Some(resized) = &self.resized {
            keep.append(&mut resized.lock().unwrap_or_else(|e| e.into_inner()));
        }
    }

    pub(super) fn set_capacity(&self, capacity: u64, keep: &mut Vec<QuickEntry>) {
        let Some(shares) = &self.shares else {
            self.stores[0].set_capacity(capacity);
            return;
        };
        let mut shares = shares.lock().unwrap_or_else(|e| e.into_inner());
        let resident = self.weight();
        let count = shares.len() as u64;
        let free = capacity.saturating_sub(resident);
        let mut remaining = capacity;
        for (i, (share, store)) in shares.iter_mut().zip(&self.stores).enumerate() {
            share.full = false;
            share.capacity = if i as u64 + 1 == count {
                remaining
            } else if resident > capacity {
                (u128::from(store.weight()) * u128::from(capacity) / u128::from(resident)) as u64
            } else {
                store.weight() + free / count
            };
            remaining -= share.capacity;
            store.set_capacity(share.capacity.max(1));
        }
        self.take_resized(keep);
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (InternalCacheKey, QuickEntry)> + '_ {
        self.stores.iter().flat_map(|s| s.iter())
    }

    pub(super) fn clear(&self, keep: &mut Vec<QuickEntry>) {
        let mut shares = self
            .shares
            .as_ref()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(shares) = &mut shares {
            for share in shares.iter_mut() {
                share.full = false;
            }
        }
        for store in &self.stores {
            keep.extend(store.drain().map(|(_, entry)| entry));
            // drain removes residents. clear also invalidates loader placeholders.
            store.clear();
        }
    }

    pub(super) fn len(&self) -> usize {
        self.stores.iter().map(|s| s.len()).sum()
    }

    pub(super) fn weight(&self) -> u64 {
        self.stores
            .iter()
            .map(|s| s.weight())
            .fold(0, u64::saturating_add)
    }

    #[cfg(test)]
    pub(super) fn num_shards(&self) -> usize {
        self.stores.len() * self.stores[0].num_shards()
    }

    #[cfg(test)]
    pub(super) fn shard_index(&self, key: &InternalCacheKey) -> usize {
        self.index(key) * self.stores[0].num_shards() + self.store(key).shard_index(key)
    }

    /// For explicit static sharding, each internal shard is a hard bound.
    /// The stores using shared admission each have one internal shard.
    pub(super) fn max_entry_bytes(&self, capacity: usize) -> u64 {
        (capacity / self.stores[0].num_shards()) as u64
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Weak,
        atomic::{AtomicBool, Ordering},
    };

    use super::*;
    use crate::cache::{CacheBackend, QuickCacheBackend};

    #[tokio::test]
    async fn a_full_donor_lends_again_after_removal_or_replacement() {
        for release in ["replace", "remove", "conditional"] {
            let backend = QuickCacheBackend::build(1024, 2, true);
            let key = |byte| InternalCacheKey::from_bytes([byte; 16]);
            let target = key(0);
            let donor = key(1);
            let next = key(2);
            let value = Arc::new(99u64);
            backend.insert(&donor, value.clone(), 496, None).await;
            backend.insert(&target, value.clone(), 496, None).await;
            // A competing admission at full capacity must evict locally.
            backend.insert(&key(4), value.clone(), 496, None).await;
            assert!(backend.peek_resident(&donor).await);
            let resident = if backend.peek_resident(&key(4)).await {
                key(4)
            } else {
                target
            };
            match release {
                "replace" => backend.insert(&donor, value.clone(), 112, None).await,
                "conditional" => {
                    let item = backend.cache.store(&donor).peek(&donor).unwrap();
                    assert!(
                        backend
                            .cache
                            .remove(&donor, Some(item.submission_id + 1))
                            .is_none()
                    );
                    assert!(
                        backend
                            .cache
                            .remove(&donor, Some(item.submission_id))
                            .is_some()
                    );
                }
                _ => {
                    assert!(backend.cache.remove(&donor, None).is_some());
                }
            }
            backend.insert(&next, value, 368, None).await;
            assert!(backend.peek_resident(&resident).await, "{release}");
            assert!(backend.peek_resident(&next).await, "{release}");
            assert_eq!(
                backend.size_bytes().await,
                if release == "replace" { 1024 } else { 896 }
            );
        }
    }

    #[tokio::test]
    async fn oversized_borrow_leaves_eviction_slack_available() {
        let backend = QuickCacheBackend::build(1024, 4, true);
        let key = |byte| InternalCacheKey::from_bytes([byte; 16]);
        let value = Arc::new(42u64);
        for i in 0..4 {
            backend.insert(&key(i), value.clone(), 240, None).await;
        }
        // Borrow 368 bytes for the replacement. Two 256-byte donor entries
        // are evicted, leaving 144 bytes of spare capacity on the second donor.
        backend.insert(&key(0), value.clone(), 608, None).await;
        assert!(backend.peek_resident(&key(0)).await);
        assert!(backend.peek_resident(&key(3)).await);
        backend.insert(&key(7), value, 112, None).await;
        for i in [0, 3, 7] {
            assert!(backend.peek_resident(&key(i)).await);
        }
        assert_eq!(backend.size_bytes().await, 1008);
    }

    #[tokio::test]
    async fn donor_payload_is_dropped_after_admission_and_shard_unlock() {
        struct Probe {
            backend: Weak<QuickCacheBackend>,
            dropped: Arc<AtomicBool>,
            donor: InternalCacheKey,
        }
        impl Drop for Probe {
            fn drop(&mut self) {
                let backend = self.backend.upgrade().unwrap();
                assert!(backend.cache.shares.as_ref().unwrap().try_lock().is_ok());
                assert_eq!(
                    backend
                        .cache
                        .store(&self.donor)
                        .try_contains_key(&self.donor),
                    Ok(false)
                );
                self.dropped.store(true, Ordering::Relaxed);
            }
        }

        let backend = Arc::new(QuickCacheBackend::build(1024, 2, true));
        let donor = InternalCacheKey::from_bytes([1; 16]);
        let target = InternalCacheKey::from_bytes([0; 16]);
        let dropped = Arc::new(AtomicBool::new(false));
        let probe = Probe {
            backend: Arc::downgrade(&backend),
            dropped: dropped.clone(),
            donor,
        };
        backend.insert(&donor, Arc::new(probe), 480, None).await;
        backend.insert(&target, Arc::new(1u64), 900, None).await;
        assert!(dropped.load(Ordering::Relaxed));
        assert!(backend.peek_resident(&target).await);
    }
}
