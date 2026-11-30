// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Experimental per-reader feedback for the fragment-window comparison.
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug)]
pub struct ConsumerDemand {
    state: AtomicU8,
    pub id: u64,
    pub trace: bool,
}

impl ConsumerDemand {
    pub fn new() -> Arc<Self> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Arc::new(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            state: AtomicU8::new(0),
            trace: std::env::var_os("B4_DEMAND_TRACE").is_some(),
        })
    }

    pub fn window(&self, initial: usize, eager: usize) -> usize {
        match self.state.load(Ordering::Relaxed) {
            1 => eager,
            2 => 1,
            _ => initial,
        }
    }
}

pub struct ConsumerPulls {
    pub demand: Arc<ConsumerDemand>,
    last_return: Option<Instant>,
    slow: u8,
    fast: u8,
    samples: u64,
}

impl ConsumerPulls {
    pub fn new(demand: Arc<ConsumerDemand>) -> Self {
        Self {
            demand,
            last_return: None,
            slow: 0,
            fast: 0,
            samples: 0,
        }
    }

    /// Start only after delivering a successful, nonempty batch.
    pub fn delivered(&mut self, returned: Instant) {
        self.last_return = Some(returned);
    }

    /// Called before waiting for data, so the interval excludes upstream IO.
    pub fn requested(&mut self, now: Instant) {
        if let Some(last) = self.last_return.take() {
            let interval = now.saturating_duration_since(last);
            self.samples += 1;
            self.slow = if interval >= Duration::from_millis(1) {
                self.slow.saturating_add(1)
            } else {
                0
            };
            self.fast = if interval <= Duration::from_micros(500) {
                self.fast.saturating_add(1)
            } else {
                0
            };
            let next = if self.slow >= 2 {
                2
            } else if self.fast >= 4 {
                1
            } else {
                return;
            };
            let previous = self.demand.state.swap(next, Ordering::Relaxed);
            if previous != next && self.demand.trace {
                eprintln!(
                    "B4_DEMAND id={} state={} sample={} pull_us={}",
                    self.demand.id,
                    next,
                    self.samples,
                    interval.as_micros()
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consumer_demand_excludes_wait_and_recovers() {
        let demand = ConsumerDemand::new();
        let mut pulls = ConsumerPulls::new(demand.clone());
        let mut at = Instant::now();
        pulls.requested(at);
        let mut sample = |gap: Duration| {
            at += Duration::from_secs(8);
            pulls.delivered(at);
            at += gap;
            pulls.requested(at);
        };
        assert_eq!(demand.window(4, 32), 4);
        for _ in 0..4 {
            sample(Duration::ZERO);
        }
        assert_eq!(demand.window(4, 32), 32);
        sample(Duration::from_millis(3));
        assert_eq!(demand.window(4, 32), 32);
        sample(Duration::from_millis(3));
        assert_eq!(demand.window(4, 32), 1);
        for _ in 0..4 {
            sample(Duration::ZERO);
        }
        assert_eq!(demand.window(4, 32), 32);
    }
}
