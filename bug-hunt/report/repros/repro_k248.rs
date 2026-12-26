//! K248 (run 2026-12-25-fixcheck-1): a SubDtype over a ZeroCopy parent is classed
//! ReadTiling::ZeroCopy (ops/sub_dtype.rs:77-80), but since the K194 fix its read materializes the
//! whole requested region (storage_read_data_tiled -> out.materialize, array/read.rs:566) when the
//! region does not fit in memory at the PARENT itemsize (ops/sub_dtype.rs:117-128). A stepped
//! Slice trusts the inner's ZeroCopy flag (slice.rs:170) and pulls its whole bounding box from it,
//! so a pull of 2 elements allocates and fills O(step) elements.
//!
//! Asserts the CORRECT behavior (no step-sized allocation for a 2-element read), so it fails
//! while the defect exists.
//!
//! - `a_*` / `b_*`: 32-bit (i686) triggers at step 2^27 (a 128 MiB box). On 64-bit they pass
//!   (check_region_size never fails at this size there).
//!     bug-hunt/tools/cargo-i686 test --manifest-path jix/Cargo.toml --all-features \
//!         --test repro_k248 -- --nocapture --test-threads=1
//! - On 64-bit there is no analogue: check_region_size is a no-op there (error/mod.rs:440-445),
//!   so the SubDtype never takes the materializing path (checked with a lazy broadcast to
//!   2^59 + 2 elements of the 16-byte struct, step 2^59: max alloc 2 B).
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use jix::Array;
use jix::dtype::Dtyped;
use jix::ops::SliceItem;
use ndarray::{Ix1, array};

struct Tracking;
static MAX_ALLOC: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        MAX_ALLOC.fetch_max(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        MAX_ALLOC.fetch_max(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        MAX_ALLOC.fetch_max(new_size, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}
#[global_allocator]
static GLOBAL: Tracking = Tracking;
static SERIAL: Mutex<()> = Mutex::new(());

fn max_alloc_of<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    MAX_ALLOC.store(0, Ordering::Relaxed);
    let r = f();
    (r, MAX_ALLOC.load(Ordering::Relaxed))
}

/// A read of 2 one-byte elements needs no allocation anywhere near the step size.
const ALLOC_BOUND: usize = 1 << 20;

#[derive(Copy, Clone, Dtyped, Debug, PartialEq)]
#[repr(C)]
struct S16 {
    a: u8,
    rest: [u8; 15],
}

/// `len` copies of one S16 (a lazy broadcast), field `a` (u8), every `step`-th element.
fn stepped_field(len: u64, step: i64) -> Array<impl jix::Storage<Item = u8>> {
    Array::plain_ndarray(array![S16 { a: 7, rest: [0; 15] }])
        .unwrap()
        .broadcast(&[len])
        .dtype_sub_field::<u8>("a")
        .slice((SliceItem::new(None, None, step),))
}

fn pull_two(s: &Array<impl jix::Storage<Item = u8>>) -> Vec<u8> {
    let buf = s.to_buf_strided(&[0..2], None).unwrap();
    let stride = buf.strides()[0];
    (0..2).map(|i| unsafe { *buf.data_ptr().add(i * stride) }).collect()
}

// --- 32-bit: box of 2^27 + 1 field elements = 128 MiB at itemsize 1 (fits in isize), but
// 2 GiB + 16 B at the parent itemsize 16 (does not fit on 32-bit) ---

const STEP32: i64 = 1 << 27;
const LEN32: u64 = (1 << 27) + 2;

#[test]
fn a_32bit_pull_of_two_elements_of_stepped_field() {
    let s = stepped_field(LEN32, STEP32);
    assert_eq!(s.shape(), &[2]);
    let (vals, alloc) = max_alloc_of(|| pull_two(&s));
    eprintln!("[{}-bit] pull of 2: {vals:?}, max alloc {alloc} B", usize::BITS);
    assert_eq!(vals, vec![7u8, 7]);
    assert!(alloc <= ALLOC_BOUND, "a pull of 2 u8 elements allocated {alloc} B");
}

#[test]
fn b_32bit_elementwise_over_stepped_field() {
    let s = stepped_field(LEN32, STEP32);
    let ones = Array::plain_ndarray(array![1u8, 1]).unwrap();
    let (got, alloc) = max_alloc_of(|| (s + ones).to_ndarray::<Ix1>().unwrap());
    eprintln!("[{}-bit] (field + 1) of 2: {got:?}, max alloc {alloc} B", usize::BITS);
    assert_eq!(got, array![8u8, 8]);
    assert!(alloc <= ALLOC_BOUND, "an op over 2 u8 elements allocated {alloc} B");
}

#[test]
fn e_control_push_read_and_stepped_parent() {
    // Controls: the same stepped field read by push (to_ndarray), and the same stepped slice
    // over the 16-byte parent, make no big allocation.
    let (got, alloc) = max_alloc_of(|| stepped_field(LEN32, STEP32).to_ndarray::<Ix1>().unwrap());
    eprintln!("[{}-bit] control push read: {got:?}, max alloc {alloc} B", usize::BITS);
    assert_eq!(got, array![7u8, 7]);
    assert!(alloc <= ALLOC_BOUND);
    let p = Array::plain_ndarray(array![S16 { a: 7, rest: [0; 15] }])
        .unwrap()
        .broadcast(&[LEN32])
        .slice((SliceItem::new(None, None, STEP32),));
    let (r, alloc) = max_alloc_of(|| p.to_buf_strided(&[0..2], None).map(|b| b.strides().to_vec()));
    eprintln!("[{}-bit] control stepped parent pull: {r:?}, max alloc {alloc} B", usize::BITS);
    assert!(r.is_ok());
    assert!(alloc <= ALLOC_BOUND);
}
