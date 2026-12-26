// K269 (run 2026-12-25-scan-135-1): since #134 a read takes (and waits for, and fails on) the read
// lock of EVERY StorageRwLock in its tree, not only of those its region reads.
//
// The tests assert the correct (pre-#134) behavior, so they fail while the bug exists:
// - a single-element read costs the same whatever the number of untouched mutable leaves;
// - a poisoned leaf the region does not read does not fail the read;
// - a read whose region does not touch `b` does not wait for a writer of `b`.
//
// cargo test --manifest-path jix/Cargo.toml --all-features --test repro_k269 -- --nocapture
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use jix::Array;
use jix::storage::{Compact, StorageRwLock};
use ndarray::{Array1, Ix1, array};

type Locked = Array<Arc<StorageRwLock<Compact<i32>>>>;

fn locked(nd: &Array1<i32>) -> Locked {
    Array::from_storage(Arc::new(StorageRwLock::new(
        Array::compact_ndarray(nd).unwrap().into_storage(),
    )))
}

/// Per-read time of `reads` single-element reads `s.get([i, 0])` of a stack of `n` mutable arrays.
fn per_read(n: usize, reads: usize) -> Duration {
    let nd = Array1::<i32>::zeros(4);
    let arrays: Vec<Locked> = (0..n).map(|_| locked(&nd)).collect();
    let s = jix::ops::stack(arrays, 0);
    // warm up
    for i in 0..reads.min(n) as u64 {
        s.get(&[i % n as u64, 0]).unwrap();
    }
    let t = Instant::now();
    for i in 0..reads as u64 {
        assert_eq!(s.get(&[i % n as u64, 0]).unwrap(), 0);
    }
    t.elapsed() / reads as u32
}

#[test]
fn single_element_read_cost_does_not_grow_with_untouched_mutable_leaves() {
    let reads = 400;
    let small = per_read(16, reads);
    let large = per_read(4096, reads);
    let ratio = large.as_secs_f64() / small.as_secs_f64();
    println!(
        "get([i, 0]) of stack of 16 mutable arrays: {small:?}/read; of 4096: {large:?}/read; ratio {ratio:.1}"
    );
    // One read touches one leaf: its cost must not scale with the 4096 / 16 = 256x more leaves
    assert!(
        ratio < 8.0,
        "a single-element read of a stack of 4096 mutable arrays is {ratio:.1}x slower than of 16"
    );
}

fn poison(a: &Locked) {
    let mut w = a.clone();
    let n = a.shape()[0] as usize;
    let src = Array::compact_ndarray(&Array1::<i32>::zeros(n))
        .unwrap()
        .map(|_x: i32| -> i32 { panic!("boom in a write source") });
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| w.assign_array(&[0], &src, None)));
    assert!(r.is_err(), "the write should have panicked");
    assert!(a.to_ndarray::<Ix1>().is_err(), "b should be poisoned");
}

#[test]
fn poisoned_leaf_outside_the_region_does_not_fail_the_read() {
    let a = locked(&array![1, 2, 3]);
    let b = locked(&array![4, 5, 6]);
    poison(&b);
    let c = jix::ops::concatenate((a.clone(), b.clone()), 0);
    // Only a's part of c: b is never read
    let sub = c.to_ndarray_sub::<Ix1>(&[0..3]).map_err(|e| e.to_string());
    let sliced = c.view().slice((0..3,)).to_ndarray::<Ix1>().map_err(|e| e.to_string());
    let elem = c.get(&[1]).map_err(|e| e.to_string());
    println!("concatenate((a, poisoned b)): [0..3] {sub:?}, slice(0..3) {sliced:?}, get([1]) {elem:?}");
    assert_eq!(sub, Ok(array![1, 2, 3]));
    assert_eq!(sliced, Ok(array![1, 2, 3]));
    assert_eq!(elem, Ok(2));
}

#[test]
fn read_outside_a_written_leaf_does_not_wait_for_its_writer() {
    let a = locked(&array![1, 2, 3, 4]);
    let b = locked(&array![5, 6, 7, 8]);
    let c = jix::ops::concatenate((a.clone(), b.clone()), 0);

    // A write into b that holds b's write lock until `gate` opens: its source blocks in a map
    let gate = Arc::new(AtomicBool::new(false));
    let (started_tx, started_rx) = mpsc::channel();
    let mut bw = b.clone();
    let writer = {
        let gate = gate.clone();
        std::thread::spawn(move || {
            let started = AtomicBool::new(false);
            let src = Array::compact_ndarray(&array![0i32, 0, 0, 0]).unwrap().map(move |x: i32| {
                if !started.swap(true, Ordering::Relaxed) {
                    started_tx.send(()).unwrap();
                    while !gate.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
                x
            });
            bw.assign_array(&[0], &src, None).unwrap();
        })
    };
    started_rx.recv().unwrap(); // b's write lock is held from here until the gate opens

    // Read only a's part of c, on another thread
    let (done_tx, done_rx) = mpsc::channel();
    let reader = {

        std::thread::spawn(move || {
            let r = c.to_ndarray_sub::<Ix1>(&[0..4]).map_err(|e| e.to_string());
            done_tx.send(r).unwrap();
        })
    };
    let t = Instant::now();
    let early = done_rx.recv_timeout(Duration::from_secs(2));
    println!(
        "read of a's part of concatenate((a, b)) while b is being written: {}",
        match &early {
            Ok(r) => format!("finished in {:?}: {r:?}", t.elapsed()),
            Err(_) => "still blocked after 2 s".to_string(),
        }
    );
    // Release the writer (and so the reader) in any case, so the test never hangs
    let blocked = early.is_err();
    gate.store(true, Ordering::Release);
    writer.join().unwrap();
    let r = match early {
        Ok(r) => r,
        Err(_) => done_rx.recv().unwrap(),
    };
    reader.join().unwrap();
    assert_eq!(r, Ok(array![1, 2, 3, 4]));
    assert!(
        !blocked,
        "a read of a's part of concatenate((a, b)) waited for a writer of b"
    );
}
