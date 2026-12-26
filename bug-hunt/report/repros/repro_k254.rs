// K254 (run 2026-12-25-fixcheck-1): the K238 fix (#132) exempts a wide (> 32 B) broadcast input
// only from the strided staging rule. The alignment staging rule (REQUIRE_ALIGNED targets: every
// arch except x86 / x86_64 / aarch64, e.g. the shipped armv7 and ppc64le wheels) still stages a
// misaligned 0-stride input of any itemsize and fills its scratch buffer with chunk_len_max (up to
// 8192) copies of the one element.
//
// The test asserts the CORRECT behavior (no allocation much larger than the output / the element),
// so on a REQUIRE_ALIGNED target it fails while the bug exists. On x86_64 (REQUIRE_ALIGNED = false)
// it passes: run it in a scratch copy of the crate with REQUIRE_ALIGNED forced to true
// (jix/src/util/mod.rs:691) to see the failure.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use jix::Array;
use jix::dtype::Dtyped;
use ndarray::{Array1, Ix1};

struct Counting;
static MAX_ALLOC: AtomicUsize = AtomicUsize::new(0);
static TRACK: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) != 0 {
            MAX_ALLOC.fetch_max(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) != 0 {
            MAX_ALLOC.fetch_max(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) != 0 {
            MAX_ALLOC.fetch_max(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}
#[global_allocator]
static GLOBAL: Counting = Counting;

const W: usize = 4096; // [u32; 4096] -> a 16 KiB element, alignment 4
const N: usize = 1 << 16;
const ELEM: usize = W * 4;

/// A packed struct: the `lut` field sits at byte offset 1, so a `dtype_sub_field` view of it is
/// misaligned for its alignment of 4 (SubDtype re-strides the parent buffer, sub_dtype.rs:137).
#[derive(Clone, Copy, Dtyped)]
#[repr(C, packed)]
struct P {
    tag: u8,
    lut: [u32; W],
}

fn lut() -> [u32; W] {
    std::array::from_fn(|i| (i * 7 + 3) as u32)
}

fn wide_misaligned_broadcast() -> Array<impl jix::Storage<Item = [u32; W]>> {
    let p = Array::compact_ndarray(&Array1::from_elem(1, P { tag: 1, lut: lut() })).unwrap();
    p.dtype_sub_field::<[u32; W]>("lut").broadcast(&[N as u64])
}

/// The allocation counter is global: run one test at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn run_big_stack(f: impl FnOnce() + Send + 'static) {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
}

fn check_max_alloc(what: &str) {
    let max = MAX_ALLOC.load(Ordering::Relaxed);
    println!("{what}: largest single allocation during the read: {max} B");
    // Correct: nothing near 8192 copies of the element. The output is N bytes, the element 16 KiB.
    assert!(
        max <= 4 * N.max(ELEM),
        "{what}: largest single allocation {max} B = {} x the {ELEM}-byte broadcast element",
        max / ELEM
    );
}

/// Two leaves: a contiguous u8 index array and the wide misaligned broadcast.
#[test]
fn two_leaf_map_multiple_does_not_stage_8192_copies() {
    run_big_stack(|| {
        let lut = lut();
        let field = wide_misaligned_broadcast();
        let ia: Vec<u8> = (0..N).map(|i| (i as u8).wrapping_mul(3)).collect();
        let a = Array::compact_ndarray(&Array1::from(ia.clone())).unwrap();

        MAX_ALLOC.store(0, Ordering::Relaxed);
        TRACK.store(1, Ordering::Relaxed);
        let out = jix::ops::map_multiple((a, field), |(a, lut): (u8, [u32; W])| {
            lut[a as usize] as u8
        })
        .to_ndarray::<Ix1>()
        .unwrap();
        TRACK.store(0, Ordering::Relaxed);

        let want: Vec<u8> = ia.iter().map(|&x| lut[x as usize] as u8).collect();
        assert_eq!(out.to_vec(), want);
        check_max_alloc("map_multiple((a, field))");
    });
}

/// One leaf: a plain `map` of the wide misaligned broadcast, read into a packed destination.
#[test]
fn one_leaf_map_does_not_stage_8192_copies() {
    run_big_stack(|| {
        let lut = lut();
        let field = wide_misaligned_broadcast();

        MAX_ALLOC.store(0, Ordering::Relaxed);
        TRACK.store(1, Ordering::Relaxed);
        let out = field
            .map(|lut: [u32; W]| lut[5] as u8)
            .to_ndarray::<Ix1>()
            .unwrap();
        TRACK.store(0, Ordering::Relaxed);

        assert_eq!(out.to_vec(), vec![lut[5] as u8; N]);
        check_max_alloc("field.map(..)");
    });
}
