//! K242 (run 2026-12-25-fixcheck-1): since #134 a read takes the read lock of every
//! `StorageRwLock` in its tree, one at a time in tree (DFS) order, and holds all of them until the
//! read ends; `assign_array` takes the source's read locks before the target's write lock. There
//! is no global lock order, and std's RwLock makes a new reader wait while a writer is queued, so
//! ordinary reads plus plain writers on two shared arrays deadlock.
//!
//! These tests assert the CORRECT behavior (every thread finishes), so they fail while the bug
//! exists. A deadlocked thread is never joined: the test reports the deadlock after a timeout and
//! the blocked threads die with the process.
//!
//! The `*_deterministic` tests force the interleaving: a third shared array `d` is write-locked by
//! a writer whose source blocks in a `map` closure until a gate opens, so a reader that reaches
//! `d` in its tree stops there while holding the read locks it already took. When the gate opens
//! that writer finishes, so the final deadlock involves no user code at all. The `*_stress` tests
//! use exactly two arrays and only race.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use jix::Array;
use jix::storage::{Compact, StorageRwLock};
use ndarray::{Array1, Ix1};

type Shared = Array<Arc<StorageRwLock<Compact<f64>>>>;

fn shared(n: usize) -> Shared {
    let c = Array::compact_ndarray(&Array1::<f64>::zeros(n)).unwrap();
    Array::from_storage(Arc::new(StorageRwLock::new(c.into_storage())))
}

const SETTLE: Duration = Duration::from_millis(300);

/// Holds the write lock of `d` until `open` is set: writes into `d` from a source whose `map`
/// closure blocks. Returns once the closure runs, i.e. once the write lock is held.
fn hold_write_lock(d: &Shared, open: &Arc<AtomicBool>, done: &mpsc::Sender<&'static str>) {
    let n = d.shape()[0] as usize;
    let src = Array::compact_ndarray(&Array1::<f64>::zeros(n)).unwrap();
    let entered = Arc::new(AtomicBool::new(false));
    let gated = {
        let (entered, open) = (entered.clone(), open.clone());
        src.map(move |x: f64| {
            entered.store(true, Ordering::SeqCst);
            while !open.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(1));
            }
            x
        })
    };
    let mut d = d.clone();
    let done = done.clone();
    thread::spawn(move || {
        d.assign_array(&[0], &gated, None).unwrap();
        done.send("gate holder: d.assign_array(map)").unwrap();
    });
    while !entered.load(Ordering::SeqCst) {
        thread::sleep(Duration::from_millis(1));
    }
}

fn spawn(
    name: &'static str,
    done: &mpsc::Sender<&'static str>,
    f: impl FnOnce() + Send + 'static,
) {
    let done = done.clone();
    thread::spawn(move || {
        f();
        done.send(name).unwrap();
    });
}

/// Wait for `n` threads to report, and fail naming the ones that are stuck.
fn expect_all_finish(rx: mpsc::Receiver<&'static str>, mut names: Vec<&'static str>) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !names.is_empty() {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(name) => names.retain(|&n| n != name),
            Err(_) => panic!("deadlock: still blocked after 10 s: {names:?}"),
        }
    }
}

/// Two readers taking the locks of a and b in opposite order, plus one plain writer per array.
#[test]
fn opposite_order_readers_with_writers_deterministic() {
    let (a, b, d) = (shared(16), shared(16), shared(16));
    let (tx, rx) = mpsc::channel();
    let open = Arc::new(AtomicBool::new(false));

    // d is write-locked until the gate opens
    hold_write_lock(&d, &open, &tx);

    // R1 takes a.read, then waits for d.read
    let r1 = a.clone() + d.clone() + b.clone();
    spawn("R1: (a + d + b).to_ndarray()", &tx, move || {
        r1.to_ndarray::<Ix1>().unwrap();
    });
    // R2 takes b.read, then waits for d.read
    let r2 = b.clone() + d.clone() + a.clone();
    spawn("R2: (b + d + a).to_ndarray()", &tx, move || {
        r2.to_ndarray::<Ix1>().unwrap();
    });
    thread::sleep(SETTLE);

    // Writers queue on a.write (R1 holds a.read) and b.write (R2 holds b.read)
    let mut wa = a.clone();
    spawn("Wa: a.set([0], 1)", &tx, move || wa.set(&[0], 1.0).unwrap());
    let mut wb = b.clone();
    spawn("Wb: b.set([0], 1)", &tx, move || wb.set(&[0], 1.0).unwrap());
    thread::sleep(SETTLE);

    // The gate holder finishes and releases d: R1 now asks for b.read, R2 for a.read
    open.store(true, Ordering::SeqCst);

    expect_all_finish(
        rx,
        vec![
            "gate holder: d.assign_array(map)",
            "R1: (a + d + b).to_ndarray()",
            "R2: (b + d + a).to_ndarray()",
            "Wa: a.set([0], 1)",
            "Wb: b.set([0], 1)",
        ],
    );
}

/// A reader of a and b, `a.assign_array(b)` (b read-locked before the write lock of a is taken),
/// and a plain writer of b.
#[test]
fn read_vs_assign_from_other_vs_write_deterministic() {
    let (a, b, d) = (shared(16), shared(16), shared(16));
    let (tx, rx) = mpsc::channel();
    let open = Arc::new(AtomicBool::new(false));

    hold_write_lock(&d, &open, &tx);

    // R1 takes a.read, then waits for d.read
    let r1 = a.clone() + d.clone() + b.clone();
    spawn("R1: (a + d + b).to_ndarray()", &tx, move || {
        r1.to_ndarray::<Ix1>().unwrap();
    });
    thread::sleep(SETTLE);

    // T2 takes b.read (the source's lock scope), then waits for a.write (R1 holds a.read)
    let (mut t2, src) = (a.clone(), b.clone());
    spawn("T2: a.assign_array([0], b)", &tx, move || {
        t2.assign_array(&[0], &src, None).unwrap();
    });
    thread::sleep(SETTLE);

    // T3 queues on b.write (T2 holds b.read)
    let mut t3 = b.clone();
    spawn("T3: b.set([0], 1)", &tx, move || t3.set(&[0], 1.0).unwrap());
    thread::sleep(SETTLE);

    // R1 gets d.read and asks for b.read, which waits behind T3
    open.store(true, Ordering::SeqCst);

    expect_all_finish(
        rx,
        vec![
            "gate holder: d.assign_array(map)",
            "R1: (a + d + b).to_ndarray()",
            "T2: a.assign_array([0], b)",
            "T3: b.set([0], 1)",
        ],
    );
}

/// Run `jobs` in loops for up to `total`, and fail if no job makes progress for 3 s.
fn stress(total: Duration, jobs: Vec<(&'static str, Box<dyn FnMut(u64) + Send>)>) {
    let stop = Arc::new(AtomicBool::new(false));
    let mut counters = Vec::new();
    let mut handles = Vec::new();
    for (name, mut job) in jobs {
        let count = Arc::new(AtomicU64::new(0));
        counters.push((name, count.clone()));
        let stop = stop.clone();
        handles.push(thread::spawn(move || {
            let mut k = 0;
            while !stop.load(Ordering::Relaxed) {
                job(k);
                k += 1;
                count.store(k, Ordering::Relaxed);
            }
        }));
    }
    let snapshot = || counters.iter().map(|(_, c)| c.load(Ordering::Relaxed)).collect::<Vec<_>>();
    let start = Instant::now();
    let (mut last, mut last_change) = (snapshot(), Instant::now());
    while start.elapsed() < total {
        thread::sleep(Duration::from_millis(100));
        let now = snapshot();
        if now != last {
            (last, last_change) = (now, Instant::now());
        } else if last_change.elapsed() > Duration::from_secs(3) {
            let names = counters.iter().map(|(n, _)| *n).collect::<Vec<_>>();
            panic!(
                "deadlock after {:.1} s: no thread progressed for 3 s; {names:?} iterations {last:?}",
                start.elapsed().as_secs_f64()
            );
        }
    }
    stop.store(true, Ordering::Relaxed);
    for h in handles {
        h.join().unwrap();
    }
    println!("no deadlock in {total:?}, iterations {:?}", snapshot());
}

/// Exactly two arrays: `a + b` and `b + a` readers, plus `a[0] = k` and `b[0] = k` writers.
#[test]
fn opposite_order_readers_with_writers_stress() {
    let (a, b) = (shared(16), shared(16));
    let (r1, r2) = (a.clone() + b.clone(), b.clone() + a.clone());
    let (mut wa, mut wb) = (a.clone(), b.clone());
    stress(
        Duration::from_secs(30),
        vec![
            ("(a + b).to_ndarray()", Box::new(move |_| drop(r1.to_ndarray::<Ix1>().unwrap()))),
            ("(b + a).to_ndarray()", Box::new(move |_| drop(r2.to_ndarray::<Ix1>().unwrap()))),
            ("a.set([0], k)", Box::new(move |k| wa.set(&[0], k as f64).unwrap())),
            ("b.set([0], k)", Box::new(move |k| wb.set(&[0], k as f64).unwrap())),
        ],
    );
}

/// Exactly two arrays: an `a + b` reader, `a.assign_array(b)`, and a `b[0] = k` writer.
#[test]
fn read_vs_assign_from_other_vs_write_stress() {
    let (a, b) = (shared(16), shared(16));
    let r1 = a.clone() + b.clone();
    let (mut t2, src) = (a.clone(), b.clone());
    let mut t3 = b.clone();
    stress(
        Duration::from_secs(30),
        vec![
            ("(a + b).to_ndarray()", Box::new(move |_| drop(r1.to_ndarray::<Ix1>().unwrap()))),
            ("a.assign_array([0], b)", Box::new(move |_| t2.assign_array(&[0], &src, None).unwrap())),
            ("b.set([0], k)", Box::new(move |k| t3.set(&[0], k as f64).unwrap())),
        ],
    );
}
