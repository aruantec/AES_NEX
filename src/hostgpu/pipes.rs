//! A pipeline set compiled on worker threads: the draw thread never waits
//! for a compile beyond the budget it asks with.

use super::{KeyLog, PipeKey, below_normal_priority, compile_threads};
use std::collections::{HashMap, HashSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};
use std::time::{Duration, Instant};

/// Compile order: a draw waiting first, then the running title's recorded
/// keys, then everything else.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Prio {
    Urgent = 0,
    Title = 1,
    Background = 2,
}

/// What a draw gets for its key.
pub enum Lookup<K, V> {
    /// The key's own pipeline.
    Ready(V),
    /// Still compiling: the closest ready pipeline (`PipeKey::distance`)
    /// that can stand in, and its key.
    Substitute(K, V),
    /// Still compiling and nothing can stand in.
    Missing,
}

/// Counters (cumulative).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipeStats {
    /// Pipelines compiled, and the time they took (worker threads).
    pub made: u64,
    pub make_ns: u64,
    pub make_max_ns: u64,
    /// Lookups that found no ready pipeline.
    pub misses: u64,
    /// Misses whose pipeline got ready within the budget.
    pub waited_ready: u64,
    /// Time draw threads spent waiting for pipelines.
    pub wait_ns: u64,
    pub wait_max_ns: u64,
    /// Misses drawn with a stand-in / not drawn.
    pub substituted: u64,
    pub missing: u64,
    /// Factories that panicked.
    pub failed: u64,
}

/// How a set compiles.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Most compile threads (started on demand, gone after a second idle).
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        // `HOSTGPU_THREADS` overrides the count (measurements).
        let threads = std::env::var("HOSTGPU_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| compile_threads(cores));
        Options { threads }
    }
}

struct Entry<V> {
    v: V,
    /// Title generation the key was last recorded in.
    gen_: u32,
}

struct State<K, V> {
    ready: HashMap<K, Entry<V>>,
    failed: HashSet<K>,
    queues: [VecDeque<K>; 3],
    queued: HashMap<K, Prio>,
    building: HashMap<K, Prio>,
    workers: usize,
    idle: usize,
    /// Keys used since the log last took them.
    records: Vec<K>,
    /// Pipelines made since the idle hook last ran.
    unsaved: bool,
    persisting: bool,
    title_gen: u32,
    stats: PipeStats,
    shutdown: bool,
}

type Hook = Arc<dyn Fn() + Send + Sync>;

struct Inner<K: PipeKey, V> {
    st: Mutex<State<K, V>>,
    /// Workers wait here for keys.
    work: Condvar,
    /// Draw threads wait here for pipelines (and `wait_idle` for quiet).
    done: Condvar,
    make: Box<dyn Fn(&K) -> V + Send + Sync>,
    log: Mutex<KeyLog<K>>,
    hook: Mutex<Option<Hook>>,
    /// Compiles hold it shared, the idle hook exclusively (a driver cache
    /// is read while nothing compiles into it).
    gate: RwLock<()>,
    threads: usize,
}

/// Pipelines (`V`, usually `wgpu::RenderPipeline`) by key, made by
/// `make` on worker threads.
pub struct Pipelines<K: PipeKey, V: Clone + Send + 'static> {
    inner: Arc<Inner<K, V>>,
}

/// Waits shorter than this poll (see `Pipelines::lookup`).
const COARSE: Duration = Duration::from_millis(20);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl<K: PipeKey, V: Clone + Send + 'static> Pipelines<K, V> {
    /// A set recording the keys it serves in `log`.
    pub fn new(
        log: KeyLog<K>,
        opts: Options,
        make: impl Fn(&K) -> V + Send + Sync + 'static,
    ) -> Self {
        Pipelines {
            inner: Arc::new(Inner {
                st: Mutex::new(State {
                    ready: HashMap::new(),
                    failed: HashSet::new(),
                    queues: Default::default(),
                    queued: HashMap::new(),
                    building: HashMap::new(),
                    workers: 0,
                    idle: 0,
                    records: Vec::new(),
                    unsaved: false,
                    persisting: false,
                    title_gen: 1,
                    stats: PipeStats::default(),
                    shutdown: false,
                }),
                work: Condvar::new(),
                done: Condvar::new(),
                make: Box::new(make),
                log: Mutex::new(log),
                hook: Mutex::new(None),
                gate: RwLock::new(()),
                threads: opts.threads.max(1),
            }),
        }
    }

    /// Runs `f` on a worker whenever compiles stopped after new
    /// pipelines were made (e.g. `DiskCache::save`).
    pub fn set_idle_hook(&self, f: impl Fn() + Send + Sync + 'static) {
        *lock(&self.inner.hook) = Some(Arc::new(f));
    }

    /// The pipeline of `key` for a draw. Not ready: its compile goes to
    /// the front of the queue and the caller waits at most `budget`, then
    /// gets a stand-in or nothing. Every key its own pipeline serves is
    /// recorded (`KeyLog`, written by a worker).
    pub fn lookup(&self, key: K, budget: Duration) -> Lookup<K, V> {
        let inner = &self.inner;
        let mut st = lock(&inner.st);
        if let Some(v) = Self::take_ready(inner, &mut st, &key) {
            return Lookup::Ready(v);
        }
        st.stats.misses += 1;
        if !st.failed.contains(&key) {
            Self::enqueue(inner, &mut st, key, Prio::Urgent);
            if !budget.is_zero() {
                let t0 = Instant::now();
                let end = t0 + budget;
                loop {
                    let now = Instant::now();
                    if now >= end || st.ready.contains_key(&key) || st.failed.contains(&key) {
                        break;
                    }
                    let left = end - now;
                    if left > COARSE {
                        st = inner
                            .done
                            .wait_timeout(st, left - COARSE)
                            .unwrap_or_else(|p| p.into_inner())
                            .0;
                    } else {
                        // Condition-variable timeouts round up to the OS
                        // timer tick (~16 ms on Windows): the last stretch
                        // polls with short precise sleeps instead.
                        drop(st);
                        std::thread::sleep(left.min(Duration::from_micros(200)));
                        st = lock(&inner.st);
                    }
                }
                let w = t0.elapsed().as_nanos() as u64;
                st.stats.wait_ns += w;
                st.stats.wait_max_ns = st.stats.wait_max_ns.max(w);
                if let Some(v) = Self::take_ready(inner, &mut st, &key) {
                    st.stats.waited_ready += 1;
                    return Lookup::Ready(v);
                }
            }
        }
        // The key is recorded once its own pipeline serves a draw.
        let best = st
            .ready
            .iter()
            .filter_map(|(k, e)| Some((key.distance(k)?, k, e)))
            .min_by_key(|(d, _, _)| *d)
            .map(|(_, k, e)| (*k, e.v.clone()));
        match best {
            Some((k, v)) => {
                st.stats.substituted += 1;
                Lookup::Substitute(k, v)
            }
            None => {
                st.stats.missing += 1;
                Lookup::Missing
            }
        }
    }

    fn take_ready(inner: &Arc<Inner<K, V>>, st: &mut State<K, V>, key: &K) -> Option<V> {
        let g = st.title_gen;
        let e = st.ready.get_mut(key)?;
        let v = e.v.clone();
        if e.gen_ != g {
            e.gen_ = g;
            st.records.push(*key);
            Self::wake(inner, st, false);
        }
        Some(v)
    }

    /// The pipeline of `key`, waiting as long as its compile takes (None
    /// when the factory failed). For start-up and tests, not draws.
    pub fn wait(&self, key: K) -> Option<V> {
        let inner = &self.inner;
        let mut st = lock(&inner.st);
        if let Some(v) = Self::take_ready(inner, &mut st, &key) {
            return Some(v);
        }
        Self::enqueue(inner, &mut st, key, Prio::Urgent);
        loop {
            if let Some(v) = Self::take_ready(inner, &mut st, &key) {
                return Some(v);
            }
            if st.failed.contains(&key) {
                return None;
            }
            st = inner.done.wait(st).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// Queues `keys` for compiling (already made or queued ones keep
    /// their place unless `prio` is more urgent).
    pub fn prebuild(&self, keys: impl IntoIterator<Item = K>, prio: Prio) {
        let inner = &self.inner;
        let mut st = lock(&inner.st);
        for k in keys {
            Self::enqueue(inner, &mut st, k, prio);
        }
    }

    /// Switches the key record to `title` (None: the union only) and
    /// queues its recorded keys, then the union of all titles' keys.
    pub fn begin_title(&self, title: Option<&str>) {
        let inner = &self.inner;
        let recs = std::mem::take(&mut lock(&inner.st).records);
        let (tk, gk) = {
            let mut log = lock(&inner.log);
            for k in recs {
                log.record(k);
            }
            log.set_title(title);
            (log.title_keys().to_vec(), log.global_keys().to_vec())
        };
        let mut st = lock(&inner.st);
        st.title_gen = st.title_gen.wrapping_add(1).max(1);
        for k in tk {
            Self::enqueue(inner, &mut st, k, Prio::Title);
        }
        for k in gk {
            Self::enqueue(inner, &mut st, k, Prio::Background);
        }
    }

    /// The title keys are recorded for (`begin_title`).
    pub fn title(&self) -> Option<String> {
        lock(&self.inner.log).title().map(Into::into)
    }

    /// The keys recorded so far: the title's, then the union.
    pub fn recorded(&self) -> (Vec<K>, Vec<K>) {
        let log = lock(&self.inner.log);
        (log.title_keys().to_vec(), log.global_keys().to_vec())
    }

    /// Whether `key`'s pipeline is made.
    pub fn is_ready(&self, key: &K) -> bool {
        lock(&self.inner.st).ready.contains_key(key)
    }

    /// Pipelines made.
    pub fn len(&self) -> usize {
        lock(&self.inner.st).ready.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn stats(&self) -> PipeStats {
        lock(&self.inner.st).stats
    }

    /// Waits until no key of priority `prio` or more urgent is queued or
    /// compiling (false on timeout) — e.g. `Prio::Title` before a game's
    /// first frame, so a cold driver cache costs load time instead of
    /// draws left out.
    pub fn wait_for(&self, prio: Prio, timeout: Duration) -> bool {
        let inner = &self.inner;
        let end = Instant::now() + timeout;
        let mut st = lock(&inner.st);
        loop {
            let busy = st
                .queued
                .values()
                .chain(st.building.values())
                .any(|&p| p <= prio);
            if !busy {
                return true;
            }
            let now = Instant::now();
            if now >= end {
                return false;
            }
            st = inner
                .done
                .wait_timeout(st, end - now)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    /// Waits until nothing is queued, compiling or unsaved (false on
    /// timeout). For start-up, probes and tests.
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let inner = &self.inner;
        let end = Instant::now() + timeout;
        let mut st = lock(&inner.st);
        loop {
            let busy = !st.queued.is_empty()
                || !st.building.is_empty()
                || st.persisting
                || st.unsaved
                || !st.records.is_empty();
            if !busy {
                return true;
            }
            let now = Instant::now();
            if now >= end {
                return false;
            }
            // A worker is needed to save what is unsaved.
            Self::wake(inner, &mut st, false);
            st = inner
                .done
                .wait_timeout(st, (end - now).min(Duration::from_millis(50)))
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    fn enqueue(inner: &Arc<Inner<K, V>>, st: &mut State<K, V>, key: K, prio: Prio) {
        if st.ready.contains_key(&key) || st.building.contains_key(&key) || st.failed.contains(&key)
        {
            return;
        }
        match st.queued.get(&key) {
            Some(&p) if p <= prio => return,
            _ => {}
        }
        st.queued.insert(key, prio);
        st.queues[prio as usize].push_back(key);
        Self::wake(inner, st, true);
    }

    /// Gets a worker going: an idle one, or a new one while under the
    /// thread limit (`more`: one per queued key).
    fn wake(inner: &Arc<Inner<K, V>>, st: &mut State<K, V>, more: bool) {
        if st.idle > 0 {
            inner.work.notify_one();
            if !more || st.queued.len() <= st.idle {
                return;
            }
        }
        if st.workers >= inner.threads || (st.workers > 0 && !more) {
            return;
        }
        let w = inner.clone();
        if std::thread::Builder::new()
            .name("gpu-pipelines".into())
            .spawn(move || worker(w))
            .is_ok()
        {
            st.workers += 1;
        }
    }
}

impl<K: PipeKey, V: Clone + Send + 'static> Drop for Pipelines<K, V> {
    fn drop(&mut self) {
        let mut st = lock(&self.inner.st);
        st.shutdown = true;
        self.inner.work.notify_all();
    }
}

fn pop<K: PipeKey, V>(st: &mut State<K, V>) -> Option<(K, Prio)> {
    for p in 0..3 {
        while let Some(k) = st.queues[p].pop_front() {
            // Promoted keys leave a stale copy in their old queue.
            if st.queued.get(&k).is_some_and(|&q| q as usize == p) {
                return st.queued.remove(&k).map(|q| (k, q));
            }
        }
    }
    None
}

fn worker<K: PipeKey, V: Clone + Send + 'static>(inner: Arc<Inner<K, V>>) {
    below_normal_priority();
    let mut st = lock(&inner.st);
    loop {
        if st.shutdown {
            break;
        }
        if let Some((key, prio)) = pop(&mut st) {
            st.building.insert(key, prio);
            drop(st);
            let t = Instant::now();
            let r = {
                let _g = inner.gate.read().unwrap_or_else(|p| p.into_inner());
                catch_unwind(AssertUnwindSafe(|| (inner.make)(&key)))
            };
            let ns = t.elapsed().as_nanos() as u64;
            st = lock(&inner.st);
            st.building.remove(&key);
            match r {
                Ok(v) => {
                    st.ready.insert(key, Entry { v, gen_: 0 });
                    st.stats.made += 1;
                    st.stats.make_ns += ns;
                    st.stats.make_max_ns = st.stats.make_max_ns.max(ns);
                    st.unsaved = true;
                }
                Err(_) => {
                    st.failed.insert(key);
                    st.stats.failed += 1;
                }
            }
            inner.done.notify_all();
            continue;
        }
        if st.building.is_empty() && !st.persisting && (st.unsaved || !st.records.is_empty()) {
            st.persisting = true;
            let recs = std::mem::take(&mut st.records);
            let made = std::mem::take(&mut st.unsaved);
            drop(st);
            {
                let mut log = lock(&inner.log);
                for k in recs {
                    log.record(k);
                }
                let _ = log.save();
            }
            if made {
                let hook = lock(&inner.hook).clone();
                if let Some(h) = hook {
                    let _g = inner.gate.write().unwrap_or_else(|p| p.into_inner());
                    let _ = catch_unwind(AssertUnwindSafe(|| h()));
                }
            }
            st = lock(&inner.st);
            st.persisting = false;
            inner.done.notify_all();
            continue;
        }
        st.idle += 1;
        let (g, to) = inner
            .work
            .wait_timeout(st, Duration::from_secs(1))
            .unwrap_or_else(|p| p.into_inner());
        st = g;
        st.idle -= 1;
        if to.timed_out() && st.queued.is_empty() && st.records.is_empty() && !st.unsaved {
            break;
        }
    }
    st.workers -= 1;
    inner.done.notify_all();
}

#[cfg(test)]
mod tests {
    use super::super::keylog::tests::{K2, temp_dir};
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    fn slow_set(dir: Option<std::path::PathBuf>, ms: u64, threads: usize) -> Pipelines<K2, u32> {
        Pipelines::new(KeyLog::new(dir, "t"), Options { threads }, move |k: &K2| {
            std::thread::sleep(Duration::from_millis(ms));
            k.1 as u32
        })
    }

    #[test]
    fn a_missing_pipeline_never_blocks_beyond_the_budget() {
        let p = slow_set(None, 300, 2);
        // Within ~a millisecond of the budget (no OS timer tick rounding).
        for _ in 0..20 {
            let t = Instant::now();
            assert!(matches!(
                p.lookup(K2(0, 1), Duration::from_millis(3)),
                Lookup::Missing
            ));
            let dt = t.elapsed();
            assert!(dt < Duration::from_millis(5), "{dt:?}");
        }
        // Zero budget: no wait at all.
        let t = Instant::now();
        assert!(matches!(
            p.lookup(K2(0, 2), Duration::ZERO),
            Lookup::Missing
        ));
        assert!(t.elapsed() < Duration::from_millis(50));
        // Once made, it is served at once.
        assert_eq!(p.wait(K2(0, 1)), Some(1));
        assert!(matches!(
            p.lookup(K2(0, 1), Duration::ZERO),
            Lookup::Ready(1)
        ));
        let s = p.stats();
        assert_eq!(s.misses, 21);
        assert_eq!(s.missing, 21);
    }

    #[test]
    fn a_fast_compile_within_the_budget_is_waited_for() {
        let p = slow_set(None, 5, 1);
        match p.lookup(K2(0, 3), Duration::from_secs(5)) {
            Lookup::Ready(v) => assert_eq!(v, 3),
            _ => panic!("not ready within the budget"),
        }
        assert_eq!(p.stats().waited_ready, 1);
    }

    #[test]
    fn a_miss_takes_the_closest_compatible_stand_in() {
        let p = slow_set(None, 400, 2);
        p.wait(K2(1, 0b1111));
        p.wait(K2(1, 0b0001));
        p.wait(K2(2, 0b0011));
        match p.lookup(K2(1, 0b0011), Duration::ZERO) {
            Lookup::Substitute(k, v) => {
                assert_eq!(k, K2(1, 0b0001));
                assert_eq!(v, 1);
            }
            _ => panic!("no stand-in"),
        }
        // Another attachment kind has nothing that fits.
        assert!(matches!(
            p.lookup(K2(3, 1), Duration::ZERO),
            Lookup::Missing
        ));
    }

    #[test]
    fn misses_jump_ahead_of_prebuilds() {
        let order = Arc::new(Mutex::new(Vec::new()));
        let o = order.clone();
        let p = Pipelines::new(
            KeyLog::new(None, "t"),
            Options { threads: 1 },
            move |k: &K2| {
                std::thread::sleep(Duration::from_millis(10));
                lock(&o).push(k.1);
                k.1 as u32
            },
        );
        p.prebuild((0..20).map(|i| K2(0, i)), Prio::Background);
        let _ = p.lookup(K2(0, 100), Duration::ZERO);
        assert!(p.wait_idle(Duration::from_secs(10)));
        let order = lock(&order).clone();
        let at = order.iter().position(|&x| x == 100).unwrap();
        assert!(at <= 2, "urgent key built at {at}: {order:?}");
        assert_eq!(order.len(), 21);
    }

    #[test]
    fn waiting_for_the_title_keys_skips_the_background_ones() {
        let p = slow_set(None, 30, 1);
        p.prebuild((0..20).map(|i| K2(0, i)), Prio::Background);
        p.prebuild([K2(1, 1), K2(1, 2)], Prio::Title);
        let t = Instant::now();
        assert!(p.wait_for(Prio::Title, Duration::from_secs(10)));
        assert!(p.is_ready(&K2(1, 1)) && p.is_ready(&K2(1, 2)));
        // One background key may have started first; most still wait.
        assert!(
            t.elapsed() < Duration::from_millis(300),
            "{:?}",
            t.elapsed()
        );
        assert!(p.len() < 10);
        assert!(!p.wait_for(Prio::Background, Duration::from_millis(1)));
    }

    #[test]
    fn prebuilds_run_in_parallel_and_build_each_key_once() {
        let calls = Arc::new(AtomicU32::new(0));
        let c = calls.clone();
        let p = Pipelines::new(
            KeyLog::new(None, "t"),
            Options { threads: 4 },
            move |k: &K2| {
                c.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(50));
                k.1 as u32
            },
        );
        let keys: Vec<K2> = (0..16).map(|i| K2(0, i)).collect();
        let t = Instant::now();
        p.prebuild(keys.iter().copied(), Prio::Title);
        p.prebuild(keys.iter().copied(), Prio::Urgent);
        assert!(p.wait_idle(Duration::from_secs(10)));
        let dt = t.elapsed();
        assert_eq!(calls.load(Ordering::Relaxed), 16);
        assert_eq!(p.len(), 16);
        // 16 x 50 ms on 4 threads: well under the serial 800 ms.
        assert!(dt < Duration::from_millis(600), "{dt:?}");
    }

    #[test]
    fn used_keys_are_recorded_and_prebuilt_next_time() {
        let d = temp_dir("pipes");
        {
            let p = slow_set(Some(d.clone()), 1, 2);
            p.begin_title(Some("game-a"));
            for i in [3, 4, 3] {
                let _ = p.wait(K2(0, i));
                let _ = p.lookup(K2(0, i), Duration::ZERO);
            }
            assert!(p.wait_idle(Duration::from_secs(10)));
            p.begin_title(Some("game-b"));
            let _ = p.lookup(K2(1, 7), Duration::from_secs(5));
            // Ready from game a's session but first used by game b.
            let _ = p.lookup(K2(0, 4), Duration::ZERO);
            assert!(p.wait_idle(Duration::from_secs(10)));
        }
        let p = slow_set(Some(d.clone()), 1, 2);
        p.begin_title(Some("game-b"));
        let (tk, gk) = p.recorded();
        assert_eq!(tk, vec![K2(1, 7), K2(0, 4)]);
        assert_eq!(gk, vec![K2(0, 3), K2(0, 4), K2(1, 7)]);
        assert!(p.wait_idle(Duration::from_secs(10)));
        for k in gk {
            assert!(p.is_ready(&k), "{k:?} prebuilt");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_idle_hook_runs_after_a_burst_and_a_panic_fails_the_key() {
        let runs = Arc::new(AtomicU32::new(0));
        let r = runs.clone();
        let p = Pipelines::new(KeyLog::new(None, "t"), Options { threads: 2 }, |k: &K2| {
            if k.1 == 13 {
                panic!("factory failure");
            }
            k.1 as u32
        });
        p.set_idle_hook(move || {
            r.fetch_add(1, Ordering::Relaxed);
        });
        p.prebuild((0..8).map(|i| K2(0, i)), Prio::Background);
        assert!(p.wait_idle(Duration::from_secs(10)));
        assert!(runs.load(Ordering::Relaxed) >= 1);
        assert_eq!(p.wait(K2(0, 13)), None);
        assert!(matches!(
            p.lookup(K2(0, 13), Duration::from_secs(1)),
            Lookup::Substitute(..)
        ));
        assert_eq!(p.stats().failed, 1);
    }
}
