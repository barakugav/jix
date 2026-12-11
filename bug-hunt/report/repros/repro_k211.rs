// Repro for K211 (run 2026-12-10-scan-129-1): StorageRwLock::read_data takes the read lock per
// call, so ONE top-level read of a tiled lazy view over a mutable array takes the lock once per
// tile (and once per operand), and can mix data from before and after a concurrent write.
//
// The tests assert the behavior a reader would expect if one read were a snapshot (as a plain
// `a.to_ndarray()` of the lock is), so they FAIL while the per-call locking exists.
//
// cargo test --manifest-path jix/Cargo.toml --all-features \
//     --test repro_k211 -- --nocapture --test-threads 1
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use jix::storage::StorageRwLock;
use jix::{Array, StorageBase};
use ndarray::{Array1, Ix1};

const N: usize = 1 << 20;

/// Deterministic: the map closure only synchronizes the timing. After the first tile has been
/// read (under the read lock, which is then released), another thread overwrites the whole
/// array with ones; the later tiles of the SAME `to_ndarray()` read the ones.
#[test]
fn tiled_view_read_is_not_a_snapshot() {
    let zeros = Array1::<i32>::zeros(N);
    let ones = Array1::<i32>::ones(N);
    let c = Array::compact_ndarray(&zeros).unwrap().into_storage();
    let a = Array::from_storage(Arc::new(StorageRwLock::new(c)));

    let (start_tx, start_rx) = mpsc::channel::<()>();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let writer = {
        let mut w = a.clone();
        std::thread::spawn(move || {
            start_rx.recv().unwrap();
            // the reader holds no lock here: it is between two tiles of one read
            w.assign_ndarray(&[0], &ones).unwrap();
            done_tx.send(()).unwrap();
        })
    };

    let fired = Cell::new(false);
    let view = a.clone().map(move |x: i32| {
        if !fired.replace(true) {
            start_tx.send(()).unwrap();
            done_rx.recv().unwrap();
        }
        x
    });
    println!("read tiling of a.map(..): {:?}", view.storage().spec().flags().read_tiling());
    let got = view.to_ndarray::<Ix1>().unwrap();
    writer.join().unwrap();

    let nzeros = got.iter().filter(|&&x| x == 0).count();
    let nones = got.iter().filter(|&&x| x == 1).count();
    println!("one read of a.map(identity): {nzeros} zeros, {nones} ones");
    // a plain read of the lock right after is uniform
    let plain = a.to_ndarray::<Ix1>().unwrap();
    assert!(plain.iter().all(|&x| x == 1));
    assert!(
        nzeros == N || nones == N,
        "one read of a lazy view mixed {nzeros} pre-write and {nones} post-write elements"
    );
}

/// The exact reported trigger, with a writer that pauses between writes (so the reader is not
/// starved): `a + 0` comes back mixed and `a - a` non-zero, while a plain read never mixes.
#[test]
fn concurrent_write_tears_add_and_sub() {
    let zeros = Array1::<i32>::zeros(N);
    let ones = Array1::<i32>::ones(N);
    let c = Array::compact_ndarray(&zeros).unwrap().into_storage();
    let a = Array::from_storage(Arc::new(StorageRwLock::new(c)));
    println!(
        "read tiling: a {:?}, a + 0 {:?}, a - a {:?}",
        a.storage().spec().flags().read_tiling(),
        (a.clone() + 0).storage().spec().flags().read_tiling(),
        (a.clone() - a.clone()).storage().spec().flags().read_tiling(),
    );

    let stop = Arc::new(AtomicBool::new(false));
    let writes = Arc::new(AtomicUsize::new(0));
    let writer = {
        let mut w = a.clone();
        let (stop, writes) = (stop.clone(), writes.clone());
        let src = Mutex::new((zeros.clone(), ones.clone()));
        std::thread::spawn(move || {
            let mut i = 0usize;
            while !stop.load(Ordering::Relaxed) {
                {
                    let src = src.lock().unwrap();
                    w.assign_ndarray(&[0], if i % 2 == 0 { &src.1 } else { &src.0 }).unwrap();
                }
                i += 1;
                writes.store(i, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(2));
            }
        })
    };

    let (mut add_mixed, mut sub_nonzero, mut plain_mixed, mut reads) = (0, 0, 0, 0);
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(20) && (add_mixed == 0 || sub_nonzero == 0) {
        let s = (a.clone() + 0).to_ndarray::<Ix1>().unwrap();
        if s.iter().any(|&x| x != s[0]) {
            add_mixed += 1;
        }
        let d = (a.clone() - a.clone()).to_ndarray::<Ix1>().unwrap();
        if d.iter().any(|&x| x != 0) {
            sub_nonzero += 1;
        }
        let p = a.to_ndarray::<Ix1>().unwrap();
        if p.iter().any(|&x| x != p[0]) {
            plain_mixed += 1;
        }
        reads += 1;
    }
    stop.store(true, Ordering::Relaxed);
    writer.join().unwrap();
    println!(
        "{reads} read rounds in {:.1?}, {} writes: (a + 0) mixed {add_mixed}, (a - a) nonzero \
         {sub_nonzero}, a mixed {plain_mixed}",
        t0.elapsed(),
        writes.load(Ordering::Relaxed)
    );
    assert_eq!(plain_mixed, 0);
    assert_eq!(
        (add_mixed, sub_nonzero),
        (0, 0),
        "single reads of lazy views were torn by concurrent writes"
    );
}

/// Even a read small enough to be one tile takes the lock once per operand: with a writer that
/// keeps the lock busy (std's RwLock blocks new readers while a writer waits), `a - a` sees the two
/// operands on both sides of a write and comes back non-zero.
#[test]
fn sub_of_same_array_is_nonzero_under_concurrent_writes() {
    const M: usize = 4096;
    let zeros = Array1::<i32>::zeros(M);
    let ones = Array1::<i32>::ones(M);
    let c = Array::compact_ndarray(&zeros).unwrap().into_storage();
    let a = Array::from_storage(Arc::new(StorageRwLock::new(c)));

    let stop = Arc::new(AtomicBool::new(false));
    let writer = {
        let mut w = a.clone();
        let stop = stop.clone();
        let (zeros, ones) = (zeros.clone(), ones.clone());
        std::thread::spawn(move || {
            let mut i = 0usize;
            while !stop.load(Ordering::Relaxed) {
                w.assign_ndarray(&[0], if i % 2 == 0 { &ones } else { &zeros }).unwrap();
                i += 1;
            }
            i
        })
    };

    let (mut nonzero, mut reads) = (0, 0);
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(10) && nonzero == 0 {
        let d = (a.clone() - a.clone()).to_ndarray::<Ix1>().unwrap();
        if d.iter().any(|&x| x != 0) {
            nonzero += 1;
        }
        reads += 1;
    }
    stop.store(true, Ordering::Relaxed);
    let writes = writer.join().unwrap();
    println!("{reads} reads of a - a in {:.1?}, {writes} writes: {nonzero} non-zero", t0.elapsed());
    assert_eq!(nonzero, 0, "a - a was non-zero");
}

/// Starvation (measurement, ignored by default: it can take minutes): with a writer that writes in
/// a tight loop, one read of `a + 0` waits behind a write for every tile, while a plain read of
/// `a` waits once. Run with `-- --ignored starvation`.
#[test]
#[ignore]
fn starvation_of_tiled_reads() {
    let zeros = Array1::<i32>::zeros(N);
    let ones = Array1::<i32>::ones(N);
    let c = Array::compact_ndarray(&zeros).unwrap().into_storage();
    let a = Array::from_storage(Arc::new(StorageRwLock::new(c)));

    let t = Instant::now();
    (a.clone() + 0).to_ndarray::<Ix1>().unwrap();
    let solo = t.elapsed();

    let stop = Arc::new(AtomicBool::new(false));
    let writer = {
        let mut w = a.clone();
        let stop = stop.clone();
        std::thread::spawn(move || {
            let mut i = 0usize;
            while !stop.load(Ordering::Relaxed) {
                w.assign_ndarray(&[0], if i % 2 == 0 { &ones } else { &zeros }).unwrap();
                i += 1;
            }
            i
        })
    };
    std::thread::sleep(Duration::from_millis(100));
    let t = Instant::now();
    a.to_ndarray::<Ix1>().unwrap();
    let plain = t.elapsed();
    let t = Instant::now();
    (a.clone() + 0).to_ndarray::<Ix1>().unwrap();
    let tiled = t.elapsed();
    stop.store(true, Ordering::Relaxed);
    let writes = writer.join().unwrap();
    println!(
        "a + 0 alone {solo:.1?}; under a busy writer: a {plain:.1?}, a + 0 {tiled:.1?} ({writes} writes)"
    );
}
