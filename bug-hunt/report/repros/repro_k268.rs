// Verifier repro for K268 (run 2026-12-25-scan-135-1).
//
// LockScope::drop (jix/src/storage/lock.rs:332) releases the read guards a read holds with
// `HashMap::clear`, i.e. in hash-bucket order, not inner-before-outer. With one StorageRwLock
// nested by value in another, the outer guard can be dropped first: a writer of the outer lock
// then runs `<StorageRwLock<S> as StorageMut>::write_data_fn(&mut self)` (lock.rs:191) with a
// protected `&mut` over the inner lock while this thread still holds, and then releases, the
// inner lock's read guard - an aliasing violation (UB under Tree Borrows).
//
// Natively this test passes (the colliding accesses are atomics and the writer just waits on the
// inner lock). It fails under Miri:
//   MIRIFLAGS=-Zmiri-preemption-rate=1 python jix/run_miri.py --all-features \
//     --test repro_k268
//
// The drop order depends on the lock ids, which come from a process-wide counter: keep this the
// only test in the file. Ids: 1-2 burned, inner 3, fillers 4-29, 30-31 burned, outer 32. The read
// holds 28 guards, so the context's map has 32 buckets, and the FxHash of id `i` puts it in bucket
// (i * 0x517cc1b727220a95) & 31 = 21 * i mod 32 (all distinct): the outer lock (bucket 0) is
// released first and the inner lock (bucket 31) last, with the 26 filler guards in between.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use jix::storage::{Plain, StorageRwLock};
use jix::{Array, ops};
use ndarray::{Ix1, array};

fn plain(v: i32) -> Plain<i32> {
    Array::plain_ndarray(array![v]).unwrap().into_storage()
}

#[test]
fn nested_lock_guard_released_before_its_outer_guard() {
    drop((StorageRwLock::new(plain(0)), StorageRwLock::new(plain(0)))); // ids 1, 2
    let inner = StorageRwLock::new(plain(1)); // id 3
    let fillers: Vec<_> = (4..=29)
        .map(|v| Array::from_storage(Arc::new(StorageRwLock::new(plain(v)))))
        .collect();
    drop((StorageRwLock::new(plain(0)), StorageRwLock::new(plain(0)))); // ids 30, 31
    let outer = Arc::new(StorageRwLock::new(inner)); // id 32

    let (tx, rx) = mpsc::channel::<()>();
    let started = AtomicBool::new(false);
    let nested = Array::from_storage(outer.clone()).map(move |x: i32| {
        if !started.swap(true, Ordering::Relaxed) {
            tx.send(()).unwrap();
            // let the writer queue on the outer write lock, while this read holds the read locks
            std::thread::sleep(Duration::from_millis(20));
        }
        x
    });
    let expr = ops::concatenate((nested, ops::concatenate(fillers, 0)), 0);

    let mut w = Array::from_storage(outer.clone());
    let writer = std::thread::spawn(move || {
        rx.recv().unwrap();
        w.assign_ndarray(&[0], &array![9i32]).unwrap();
    });
    let got = expr.to_ndarray::<Ix1>().unwrap();
    writer.join().unwrap();

    let expected: Vec<i32> = std::iter::once(1).chain(4..=29).collect();
    assert_eq!(got.to_vec(), expected);
    assert_eq!(
        Array::from_storage(outer).to_ndarray::<Ix1>().unwrap(),
        array![9i32]
    );
}
