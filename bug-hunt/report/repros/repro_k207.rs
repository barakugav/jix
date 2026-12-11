//! K207 (Rust side): `Array::write_to` keeps the read lock of a `StorageRwLock` over a Compact
//! storage while it calls the user's `Write` impl, and `StorageRwLock::write()` has no same-thread
//! check. A writer whose `write()` assigns into the same array (through an `Arc` clone) then waits
//! forever for a write lock that its own thread blocks.
//!
//! Correct behavior asserted here: the write_to call finishes, and each inner `set` either succeeds
//! or returns an Err (like a same-thread read during a write does). While the bug exists the
//! test FAILS on a timeout (the deadlocked thread is leaked).

use std::io::{Cursor, Seek, SeekFrom, Write};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

use jix::storage::{CompactParams, StorageRwLock};
use jix::{Array, Storage, StorageMut};
use ndarray::array;

struct ReentrantWriter<S: StorageMut + Storage<Item = i32>> {
    buf: Cursor<Vec<u8>>,
    arr: Array<S>,
    // One result per `write()` call: the archive header is written before the lock is taken, the
    // block table and blocks after
    inner_results: Vec<bool>,
}

impl<S: StorageMut + Storage<Item = i32>> Write for ReentrantWriter<S> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        let n = self.inner_results.len() as i32;
        let r = self.arr.set(&[0], 10 + n);
        println!(
            "write() call {n}: inner set -> {:?}",
            r.as_ref().map_err(|e| e.message().to_owned())
        );
        self.inner_results.push(r.is_ok());
        self.buf.write(b)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.buf.flush()
    }
}
impl<S: StorageMut + Storage<Item = i32>> Seek for ReentrantWriter<S> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.buf.seek(pos)
    }
}

#[test]
fn write_to_writer_that_writes_the_same_array() {
    let compact = Array::compact_ndarray(&array![1i32, 2, 3, 4]).unwrap();
    let a = Array::from_storage(Arc::new(StorageRwLock::new(compact.into_storage())));

    let (tx, rx) = mpsc::channel();
    let a2 = a.clone();
    std::thread::spawn(move || {
        let mut w = ReentrantWriter {
            buf: Cursor::new(Vec::new()),
            arr: a2.clone(),
            inner_results: Vec::new(),
        };
        let outer = a2.write_to(&mut w, CompactParams::default());
        tx.send((outer.is_ok(), w.inner_results)).unwrap();
    });

    match rx.recv_timeout(Duration::from_secs(5)) {
        Ok((outer_ok, inner)) => {
            println!("write_to ok: {outer_ok}, inner set ok: {inner:?}");
            assert!(outer_ok);
            assert!(inner.len() > 2, "no write() call after the lock was taken");
        }
        Err(_) => panic!(
            "deadlock: write_to holds the array's read lock while calling Write::write, and the \
             set() inside it waits for the write lock on the same thread"
        ),
    }
}
