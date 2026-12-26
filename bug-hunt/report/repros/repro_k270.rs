//! Repro for K270 (run 2026-12-25-scan-135-1).
//!
//! WARNING: while the bug exists this test ABORTS the test process (SIGABRT, "memory allocation of
//! N bytes failed"), which counts as a failure.
//!
//! `BlockTable::to_owned` (jix/src/storage/compact/construct.rs:98) reserves the copy of the
//! block-location table with an infallible `Vec::with_capacity`, right after reserving the block
//! data with a fallible `try_reserve_exact`. For a memory-mapped array the table lives only in the
//! mapping, so nothing proves a heap copy fits. A global allocator refuses every single allocation
//! above a limit chosen between the data size (10 bytes per block here) and the table size
//! (12 bytes per block), which models "the memory left fits the data but not the table".
//! The file is an ordinary jix archive, validated with ArchiveValidation::Strict.
//!
//! Correct behavior: clone_compact returns Err (as the data reservation and as write_to's
//! BlockLocation::alloc_table do). Actual: the process aborts.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use jix::Array;
use jix::storage::{ArchiveValidation, CompactParams};
use ndarray::{Array1, Ix1};

/// 0 = no limit; otherwise every single allocation larger than this many bytes fails.
static LIMIT: AtomicUsize = AtomicUsize::new(0);

struct LimitAlloc;

unsafe impl GlobalAlloc for LimitAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let limit = LIMIT.load(Ordering::Relaxed);
        if limit != 0 && layout.size() > limit {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let limit = LIMIT.load(Ordering::Relaxed);
        if limit != 0 && layout.size() > limit {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let limit = LIMIT.load(Ordering::Relaxed);
        if limit != 0 && new_size > limit {
            return std::ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: LimitAlloc = LimitAlloc;

#[test]
fn clone_compact_of_mmap_errs_when_location_table_does_not_fit() {
    const N: usize = 1 << 16;
    let data = Array1::<u8>::zeros(N);
    let params = CompactParams::new().block_shape(&[1]).unwrap();
    let a = Array::compact_ndarray_with(&data, params).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.jix");
    a.write_to_file(&path).unwrap();
    let file_len = std::fs::metadata(&path).unwrap().len();
    // Safety: the file is not modified while it is mapped.
    let mmap =
        unsafe { Array::read_from_file_mmap(&path, 0, file_len, ArchiveValidation::Strict) }
            .unwrap();
    let typed = mmap.view().into_typed::<u8>().unwrap();
    assert_eq!(typed.to_ndarray::<Ix1>().unwrap(), data);

    let table_bytes = N * 12;
    let data_bytes = file_len as usize - table_bytes;
    eprintln!(
        "file {file_len} bytes, {N} blocks: data section ~{data_bytes} bytes, \
         location table {table_bytes} bytes"
    );
    // Between the two: the data copy fits, the table copy does not.
    let limit = (data_bytes + table_bytes) / 2;
    assert!(data_bytes < limit && limit < table_bytes);

    // Sibling: write_to reserves the same table through BlockLocation::alloc_table and returns Err.
    let out_path = dir.path().join("b.jix");
    LIMIT.store(limit, Ordering::Relaxed);
    let write_res = mmap.write_to_file(&out_path);
    LIMIT.store(0, Ordering::Relaxed);
    eprintln!("write_to_file under the limit -> {write_res:?}");
    assert!(write_res.is_err());

    // clone_compact: the data reservation (fallible) fits, the table reservation (infallible)
    // aborts the process while the bug exists.
    eprintln!("clone_compact under a {limit}-byte single-allocation limit ...");
    LIMIT.store(limit, Ordering::Relaxed);
    let clone_res = mmap.clone_compact();
    LIMIT.store(0, Ordering::Relaxed);
    eprintln!("clone_compact under the limit -> {:?}", clone_res.as_ref().map(|_| ()));
    assert!(clone_res.is_err(), "the copy cannot fit, so clone_compact must return Err");
}
