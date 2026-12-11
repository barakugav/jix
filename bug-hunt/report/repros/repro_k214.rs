// K214: compact(), write_to() of a Plain, and a write into a Compact target from a DIRECT (not
// lazy) mutable array (Array<Arc<StorageRwLock<_>>>) read the source chunk by chunk, with one
// read_data call - and so one read-lock acquisition - per chunk. A writer on another thread can
// commit between two chunks, so the copy mixes data from before and after that write. A single
// to_ndarray of the same array is one read_data call under one lock, so it is a snapshot.
//
// Every write below replaces the whole array with one constant under the write lock, so any
// snapshot of the array holds exactly one distinct value. The tests assert the CORRECT
// (snapshot) behavior, so they fail while the bug exists. Each one is time-bounded: it stops at
// the first torn copy (fail) or after ~2 s without one (pass).
//
// Run: cargo test --manifest-path jix/Cargo.toml --all-features \
//        --test repro_k214 -- --nocapture --test-threads 1
use std::io::Cursor;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use jix::Array;
use jix::storage::{ArchiveValidation, CompactParams, StorageMut, StorageRwLock};
use ndarray::{Array1, ArrayD, IxDyn};

const N: usize = 1 << 16;
const BLOCK: u32 = 1024;
// 4 KiB reads: with 8-byte items and 1024-item blocks, every chunk is one block (64 chunks)
const READ_SIZE: (u64, u64) = (4096, 4096);
const BUDGET: Duration = Duration::from_secs(2);

fn distinct(v: &ArrayD<i64>) -> Vec<i64> {
    let mut x: Vec<i64> = v.iter().copied().collect();
    x.sort_unstable();
    x.dedup();
    x
}

/// Runs `copy` on the main thread while another thread keeps rewriting all of `a` to 1, 2, 3...
/// Returns (copies made, first torn copy's distinct values if any, writes done).
fn race<S>(
    a: Array<Arc<StorageRwLock<S>>>,
    mut copy: impl FnMut(&Array<Arc<StorageRwLock<S>>>) -> ArrayD<i64>,
) -> (usize, Option<Vec<i64>>, u64)
where
    S: StorageMut<ElementType = i64> + Send + Sync + 'static,
{
    let mut writer_handle = a.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let writes = Arc::new(AtomicU64::new(0));
    let writer = {
        let (stop, writes) = (stop.clone(), writes.clone());
        std::thread::spawn(move || {
            let mut k = 1i64;
            while !stop.load(Ordering::Relaxed) {
                let src = Array1::<i64>::from_elem(N, k);
                writer_handle.assign_ndarray(&[0], &src).unwrap();
                writes.fetch_add(1, Ordering::Relaxed);
                k += 1;
            }
        })
    };
    // Let the writer start
    while writes.load(Ordering::Relaxed) == 0 {
        std::thread::yield_now();
    }

    let start = Instant::now();
    let (mut copies, mut torn) = (0, None);
    while start.elapsed() < BUDGET {
        let v = copy(&a);
        copies += 1;
        let d = distinct(&v);
        if d.len() != 1 {
            torn = Some(d);
            break;
        }
    }
    stop.store(true, Ordering::Relaxed);
    writer.join().unwrap();
    (copies, torn, writes.load(Ordering::Relaxed))
}

fn locked_plain() -> Array<Arc<StorageRwLock<jix::storage::Plain<i64>>>> {
    let mut plain = Array::plain_ndarray(Array1::<i64>::zeros(N)).unwrap();
    plain.read_params_mut().set_read_size(READ_SIZE);
    Array::from_storage(Arc::new(StorageRwLock::new(plain.into_storage())))
}

fn locked_compact() -> Array<Arc<StorageRwLock<jix::storage::Compact<i64>>>> {
    let params = CompactParams::default().block_shape(&[BLOCK]).unwrap();
    let mut c = Array::compact_ndarray_with(&Array1::<i64>::zeros(N), params).unwrap();
    c.read_params_mut().set_read_size(READ_SIZE);
    Array::from_storage(Arc::new(StorageRwLock::new(c.into_storage())))
}

fn report(what: &str, (copies, torn, writes): &(usize, Option<Vec<i64>>, u64)) {
    match torn {
        Some(d) => println!(
            "{what}: torn copy #{copies} ({writes} writes): {} distinct values, first {:?}",
            d.len(),
            &d[..d.len().min(6)]
        ),
        None => println!("{what}: {copies} copies, none torn ({writes} writes)"),
    }
}

// Control: one direct read of the locked array is one read_data call, so it is a snapshot.
#[test]
fn control_to_ndarray_is_a_snapshot() {
    let r = race(locked_plain(), |a| a.to_ndarray::<IxDyn>().unwrap());
    report("plain to_ndarray", &r);
    assert!(r.1.is_none());
    let r = race(locked_compact(), |a| a.to_ndarray::<IxDyn>().unwrap());
    report("compact to_ndarray", &r);
    assert!(r.1.is_none());
}

#[test]
fn compact_of_mutable_plain_is_a_snapshot() {
    let r = race(locked_plain(), |a| {
        a.compact_with(CompactParams::default().block_shape(&[BLOCK]).unwrap())
            .unwrap()
            .to_ndarray::<IxDyn>()
            .unwrap()
    });
    report("plain compact()", &r);
    assert!(r.1.is_none(), "compact() of a mutable array is not a snapshot");
}

#[test]
fn compact_of_mutable_compact_is_a_snapshot() {
    let r = race(locked_compact(), |a| {
        a.compact().unwrap().to_ndarray::<IxDyn>().unwrap()
    });
    report("compact compact()", &r);
    assert!(r.1.is_none(), "compact() of a mutable array is not a snapshot");
}

#[test]
fn write_to_of_mutable_plain_is_a_snapshot() {
    let r = race(locked_plain(), |a| {
        let mut buf = Cursor::new(Vec::new());
        a.write_to(&mut buf, CompactParams::default().block_shape(&[BLOCK]).unwrap())
            .unwrap();
        Array::read_from(Cursor::new(buf.into_inner()), None, ArchiveValidation::default())
            .unwrap()
            .into_typed::<i64>()
            .unwrap()
            .to_ndarray::<IxDyn>()
            .unwrap()
    });
    report("plain write_to", &r);
    assert!(r.1.is_none(), "write_to of a mutable plain array is not a snapshot");
}

// Control: write_to of a mutable COMPACT array copies its blocks under one read guard.
#[test]
fn control_write_to_of_mutable_compact_is_a_snapshot() {
    let r = race(locked_compact(), |a| {
        let mut buf = Cursor::new(Vec::new());
        a.write_to(&mut buf, CompactParams::default()).unwrap();
        Array::read_from(Cursor::new(buf.into_inner()), None, ArchiveValidation::default())
            .unwrap()
            .into_typed::<i64>()
            .unwrap()
            .to_ndarray::<IxDyn>()
            .unwrap()
    });
    report("compact write_to", &r);
    assert!(r.1.is_none());
}

#[test]
fn assign_array_into_compact_from_mutable_source_is_a_snapshot() {
    let params = CompactParams::default().block_shape(&[BLOCK]).unwrap();
    let mut b = Array::compact_ndarray_with(&Array1::<i64>::zeros(N), params).unwrap();
    let r = race(locked_plain(), |a| {
        b.assign_array(&[0], a, None).unwrap();
        b.to_ndarray::<IxDyn>().unwrap()
    });
    report("compact_b.assign_array(a)", &r);
    assert!(r.1.is_none(), "a write from a mutable array is not a snapshot of it");
}

// Control: a Plain target pulls the whole source region in one read before copying it.
#[test]
fn control_assign_array_into_plain_from_mutable_source_is_a_snapshot() {
    let mut b = Array::plain_ndarray(Array1::<i64>::zeros(N)).unwrap();
    let r = race(locked_plain(), |a| {
        b.assign_array(&[0], a, None).unwrap();
        b.to_ndarray::<IxDyn>().unwrap()
    });
    report("plain_b.assign_array(a)", &r);
    assert!(r.1.is_none());
}
