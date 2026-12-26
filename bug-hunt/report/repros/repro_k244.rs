//! K244 (run 2026-12-25-fixcheck-1): since #134 (c42b5a3) a read holds the read locks of every
//! `StorageRwLock` in its tree for the whole read, so user code that runs DURING the read (a `map`
//! closure, the `Write` sink of `write_to` of a non-compact source) runs under that read lock. If
//! it writes the mutable array (or reads it while another thread is queued to write it), it
//! waits for its own read lock forever. Before #134 the lock was taken per `read_data` call and
//! released before the closure / sink ran, so all three cases finished.
//!
//! Each case runs on its own thread with a timeout; a deadlock fails the test (the stuck thread
//! is left behind and dies with the process). The tests assert the CORRECT behavior (the call
//! finishes), so they fail while the bug exists.

use std::io::{Cursor, Seek, SeekFrom, Write};
use std::sync::mpsc;
use std::sync::{Arc, Barrier};
use std::time::Duration;

use jix::Array;
use jix::storage::{Compact, CompactParams, StorageRwLock};
use ndarray::{Array1, Ix1};

type Shared = Arc<StorageRwLock<Compact<f64>>>;

const TIMEOUT: Duration = Duration::from_secs(5);

fn shared(n: usize) -> Shared {
    let nd = Array1::from_iter((0..n).map(|i| i as f64));
    Arc::new(StorageRwLock::new(
        Array::compact_ndarray(&nd).unwrap().into_storage(),
    ))
}

/// Run `f` on a new thread and fail if it does not finish within `TIMEOUT`.
fn finishes(name: &str, f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    match rx.recv_timeout(TIMEOUT) {
        Ok(()) => {}
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("{name}: still running after {TIMEOUT:?} (deadlock)")
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("{name}: the thread panicked"),
    }
}

#[test]
fn map_closure_writing_its_source_finishes() {
    finishes("map closure that writes its source", || {
        let lock = shared(16);
        let a = Array::from_storage(lock.clone());
        let lock2 = lock.clone();
        let view = a.map(move |x: f64| {
            if x == 3.0 {
                // writes element 0 of the array being read
                Array::from_storage(&*lock2).set(&[0], 100.0).unwrap();
            }
            x
        });
        let _ = view.to_ndarray::<Ix1>().unwrap();
        // the write went through
        assert_eq!(Array::from_storage(lock).get(&[0]).unwrap(), 100.0);
    });
}

#[test]
fn map_closure_reading_its_source_with_a_queued_writer_finishes() {
    finishes("map closure that reads its source while a writer waits", || {
        let lock = shared(16);
        let a = Array::from_storage(lock.clone());
        let lock2 = lock.clone();
        let lock_w = lock.clone();
        let barrier = Arc::new(Barrier::new(2));
        let barrier2 = barrier.clone();
        let writer = std::thread::spawn(move || {
            barrier2.wait();
            Array::from_storage(&*lock_w).set(&[15], -1.0).unwrap();
        });
        let view = a.map(move |x: f64| {
            if x == 3.0 {
                barrier.wait();
                // let the writer queue on the lock
                std::thread::sleep(Duration::from_millis(200));
                // an ordinary read of the same array, e.g. a lookup
                let _ = Array::from_storage(&*lock2).to_ndarray::<Ix1>().unwrap();
            }
            x
        });
        let _ = view.to_ndarray::<Ix1>().unwrap();
        writer.join().unwrap();
    });
}

/// A `Write + Seek` sink whose every `write` mutates the given mutable array (e.g. a sink that
/// records progress in it). The first writes (the archive header) come before the read and pass;
/// the ones made while blocks are compressed come during it.
struct WritesTheSource {
    inner: Cursor<Vec<u8>>,
    lock: Shared,
    nwrites: u32,
}
impl Write for WritesTheSource {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.nwrites += 1;
        Array::from_storage(&*self.lock)
            .set(&[0], 100.0 + self.nwrites as f64)
            .unwrap();
        self.inner.write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}
impl Seek for WritesTheSource {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

#[test]
fn write_to_of_lazy_view_whose_writer_writes_the_source_finishes() {
    finishes("write_to of a + 1 whose Write writes a", || {
        let lock = shared(1000);
        let view = Array::from_storage(lock.clone()) + 1.0;
        let mut w = WritesTheSource {
            inner: Cursor::new(Vec::new()),
            lock: lock.clone(),
            nwrites: 0,
        };
        view.write_to(&mut w, CompactParams::default()).unwrap();
        let last = 100.0 + w.nwrites as f64;
        assert_eq!(Array::from_storage(lock).get(&[0]).unwrap(), last);
    });
}

#[test]
fn write_to_of_slice_whose_writer_writes_the_source_finishes() {
    finishes("write_to of a[2..] whose Write writes a", || {
        let lock = shared(1000);
        let view = Array::from_storage(lock.clone()).slice((2..,));
        let mut w = WritesTheSource {
            inner: Cursor::new(Vec::new()),
            lock: lock.clone(),
            nwrites: 0,
        };
        view.write_to(&mut w, CompactParams::default()).unwrap();
        let last = 100.0 + w.nwrites as f64;
        assert_eq!(Array::from_storage(lock).get(&[0]).unwrap(), last);
    });
}
