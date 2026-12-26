//! K245 (K207 residual, Rust side): `Array::write_to` keeps the read lock(s) of a
//! `StorageRwLock` while it calls the user's `Write` impl:
//! - a compact source through the `StorageVariantRef` guard (archive/array.rs:363-378);
//! - since #134 any other source (a lazy view of the locked array) through the lock scope of
//!   `compact_into_builder_dyn` (array/compact.rs:183), which also streams the blocks to the writer.
//!
//! A `Write` impl that only READS the array then hangs once another thread is queued to write it:
//! std's RwLock is writer-preferring on Linux, so the nested read waits behind the queued writer,
//! and the writer waits for the outer read guard held by this same thread.
//!
//! Correct behavior asserted here: `write_to` finishes (the nested read may succeed or return an
//! Err). While the bug exists each test FAILS on a timeout (the deadlocked threads are leaked).

use std::io::{Cursor, Seek, SeekFrom, Write};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

use jix::Array;
use jix::storage::{Compact, CompactParams, StorageRwLock};
use ndarray::{Array1, Ix1};

type Locked = Array<Arc<StorageRwLock<Compact<f64>>>>;

/// A writer that, on its third `write()` call (the first one after the lock is taken), queues a
/// write of `arr` on another thread and then reads `arr`, e.g. for logging.
struct ReadingWriter {
    buf: Cursor<Vec<u8>>,
    arr: Locked,
    calls: usize,
    nested_read: Option<bool>,
}

impl Write for ReadingWriter {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if self.calls == 2 {
            let mut other = self.arr.clone();
            std::thread::spawn(move || {
                let _ = other.set(&[1], 5.0);
            });
            std::thread::sleep(Duration::from_millis(300)); // the setter is now queued
            let r = self.arr.to_ndarray::<Ix1>();
            println!("write() call 2: nested read -> ok: {}", r.is_ok());
            self.nested_read = Some(r.is_ok());
        }
        self.calls += 1;
        self.buf.write(b)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.buf.flush()
    }
}
impl Seek for ReadingWriter {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.buf.seek(pos)
    }
}

fn locked_array() -> Locked {
    let data = Array1::from_iter((0..4096).map(|i| (i as f64).sin()));
    let compact = Array::compact_ndarray(&data).unwrap();
    Array::from_storage(Arc::new(StorageRwLock::new(compact.into_storage())))
}

fn run(lazy: bool) {
    let a = locked_array();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut w = ReadingWriter {
            buf: Cursor::new(Vec::new()),
            arr: a.clone(),
            calls: 0,
            nested_read: None,
        };
        let outer = if lazy {
            (a.clone() * 2.0).write_to(&mut w, CompactParams::default())
        } else {
            a.write_to(&mut w, CompactParams::default())
        };
        tx.send((outer.is_ok(), w.calls, w.nested_read)).unwrap();
    });

    match rx.recv_timeout(Duration::from_secs(5)) {
        Ok((outer_ok, calls, nested)) => {
            println!("write_to ok: {outer_ok}, write() calls: {calls}, nested read: {nested:?}");
            assert!(outer_ok);
            assert!(nested.is_some(), "the nested read never ran");
        }
        Err(_) => panic!(
            "deadlock: write_to holds the array's read lock while calling Write::write; a read of \
             the array inside write() waits behind another thread's queued set(), which waits for \
             that read lock"
        ),
    }
}

#[test]
fn compact_write_to_writer_that_reads_the_array_with_a_queued_writer() {
    run(false);
}

/// New since #134: before it, a lazy view locked per `read_data` call and released the lock
/// before the block was written.
#[test]
fn lazy_write_to_writer_that_reads_the_array_with_a_queued_writer() {
    run(true);
}

/// Control: with no queued writer the nested read succeeds.
#[test]
fn control_nested_read_without_queued_writer() {
    struct W(Cursor<Vec<u8>>, Locked, usize);
    impl Write for W {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            if self.2 == 2 {
                self.1.to_ndarray::<Ix1>().unwrap();
            }
            self.2 += 1;
            self.0.write(b)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl Seek for W {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.0.seek(pos)
        }
    }
    let a = locked_array();
    let mut w = W(Cursor::new(Vec::new()), a.clone(), 0);
    (a.clone() * 2.0)
        .write_to(&mut w, CompactParams::default())
        .unwrap();
    a.write_to(&mut w, CompactParams::default()).unwrap();
}
