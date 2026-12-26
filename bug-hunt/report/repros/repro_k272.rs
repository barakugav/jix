//! K272 (run 2026-12-25-scan-135-2): `Array::to_plain` aborts the process through
//! `handle_alloc_error` (jix/src/storage/plain/data.rs:60) when the dense copy is below
//! isize::MAX but the allocator returns null, instead of returning the `InvalidShapeOperation`
//! that its `# Errors` section documents ("the result does not fit in memory").
//!
//! A global allocator refuses any single allocation above 1 GiB, standing in for a machine (or an
//! RLIMIT_AS / strict-overcommit process) with less memory than the copy. The array is a lazy
//! broadcast of one element (8 bytes of real memory) to 2^28 elements: a 2 GiB dense copy, far
//! below isize::MAX, so `check_alloc_size` passes.
//!
//! While the bug exists the `to_plain` test ABORTS the process (SIGABRT, "memory allocation of
//! 2147483648 bytes failed"); once fixed it returns Err and passes.
//!
//! `to_ndarray_comparison` (ignored, run with `--ignored to_ndarray_comparison`) shows that
//! `to_ndarray`, whose doc has the same sentence, also aborts: it allocates through
//! `ndarray::Array::uninit`.
use std::alloc::{GlobalAlloc, Layout, System};

use jix::Array;
use jix::error::ErrorKind;
use ndarray::{Ix1, array};

const LIMIT: usize = 1 << 30;

struct Limited;
unsafe impl GlobalAlloc for Limited {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() > LIMIT {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() > LIMIT {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > LIMIT {
            return std::ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static A: Limited = Limited;

#[test]
fn to_plain_of_a_too_big_broadcast_returns_err() {
    let a = Array::compact_ndarray(&array![1.0f64]).unwrap();
    // Sanity: a small to_plain works under the limited allocator.
    let small = a.view().broadcast(&[4]).to_plain().unwrap();
    assert_eq!(small.to_ndarray::<Ix1>().unwrap(), array![1.0f64, 1.0, 1.0, 1.0]);

    let big = a.broadcast(&[1 << 28]); // 2 GiB dense, far below isize::MAX
    eprintln!("calling to_plain on shape {:?} (2 GiB dense)", big.shape());
    let res = big.to_plain();
    assert_eq!(res.err().map(|e| e.kind()), Some(ErrorKind::InvalidShapeOperation));
}

#[test]
#[ignore = "comparison only: to_ndarray aborts the same way"]
fn to_ndarray_comparison() {
    let a = Array::compact_ndarray(&array![1.0f64]).unwrap();
    let big = a.broadcast(&[1 << 28]);
    eprintln!("calling to_ndarray on shape {:?} (2 GiB dense)", big.shape());
    let res = big.to_ndarray::<Ix1>();
    assert_eq!(res.err().map(|e| e.kind()), Some(ErrorKind::InvalidShapeOperation));
}
