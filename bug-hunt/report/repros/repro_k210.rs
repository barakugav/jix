// Repro for K210 (run 2026-12-10-scan-129-1): StorageRwLock::write() has no same-thread check.
//
// A write issued from the source of a write to the same StorageRwLock (here, through a `map`
// closure) blocks forever in std's RwLock, while the same closure doing a READ gets a clean
// InvalidArgument "same thread" error (lock.rs:63-71). The tests assert the correct behavior (an
// Err, no hang), so `nested_write_in_write_source_errors` fails while the bug exists. The hung
// thread is detached; the 2 s timeout turns the deadlock into a test failure.
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use jix::error::ErrorKind;
use jix::storage::{Compact, StorageRwLock};
use jix::Array;
use ndarray::{Ix1, array};

type Shared = Arc<StorageRwLock<Compact<i32>>>;

fn shared() -> Array<Shared> {
    let c = Array::compact_ndarray(&array![1i32, 2, 3, 4])
        .unwrap()
        .into_storage();
    Array::from_storage(Arc::new(StorageRwLock::new(c)))
}

/// Runs `f` on its own thread; `None` if it did not finish within 2 s (deadlock).
fn with_timeout<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> Option<R> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(2)).ok()
}

/// Control (passes): reading the target from the source of a write is a clean Err.
#[test]
fn nested_read_in_write_source_errors() {
    let r = with_timeout(|| {
        let a = shared();
        let lock = a.storage().clone();
        let inner = Arc::new(Mutex::new(None));
        let inner2 = inner.clone();
        let src = Array::compact_ndarray(&array![10i32]).unwrap().map(move |x| {
            let r = Array::from_storage(&*lock).to_ndarray::<Ix1>();
            *inner2.lock().unwrap() = Some(r.map(|_| ()).map_err(|e| e.kind()));
            x
        });
        let outer = a.clone().assign_array(&[0], &src, None);
        let inner = inner.lock().unwrap().take();
        (outer.is_ok(), inner)
    });
    let (_, inner) = r.expect("nested read deadlocked");
    assert_eq!(inner, Some(Err(ErrorKind::InvalidArgument)));
}

/// Bug: writing the target from the source of a write deadlocks instead of returning an Err.
#[test]
fn nested_write_in_write_source_errors() {
    let r = with_timeout(|| {
        let a = shared();
        let lock = a.storage().clone();
        let inner = Arc::new(Mutex::new(None));
        let inner2 = inner.clone();
        let src = Array::compact_ndarray(&array![10i32]).unwrap().map(move |x| {
            // `&StorageRwLock` is StorageMut (lock.rs:215)
            let r = Array::from_storage(&*lock).set(&[3], 40);
            *inner2.lock().unwrap() = Some(r.map_err(|e| e.kind()));
            x
        });
        let outer = a.clone().assign_array(&[0], &src, None);
        let inner = inner.lock().unwrap().take();
        (outer.is_ok(), inner, a.to_ndarray::<Ix1>().unwrap())
    });
    let (_, inner, _) = r.expect("nested write on the same thread deadlocked (2 s timeout)");
    assert_eq!(inner, Some(Err(ErrorKind::InvalidArgument)));
}
