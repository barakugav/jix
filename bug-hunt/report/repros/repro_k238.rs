//! K238 (run 2026-12-11-scan-129-8): the element-wise pipeline's strided-input staging rule
//! (`stage_strided_inputs`, jix/src/ops/elementwise/pipeline.rs:461-476, :497) also stages a
//! broadcast input (inner stride 0) whatever its itemsize, so `Staging::new` (:528-534) allocates
//! `chunk_len_max * itemsize` = `8192 * itemsize` bytes and `fill_from` (:556-559) fills it with
//! 8192 copies of the one broadcast element. The dedicated broadcast staging rule (:506-513) only
//! stages broadcasts of itemsize <= 32.
//!
//! Map over 4 contiguous u8 arrays + 1 broadcast `[u8; 16384]` element: the largest single
//! allocation of the read should stay in the range of the 3-contiguous-input map (64 KiB, the
//! output); it is 128 MiB instead. Values are correct either way.
//!
//! Asserts the correct behavior, so it FAILS while the bug exists.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use jix::Array;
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

/// Itemsize of the broadcast element.
const W: usize = 16384;
/// Array length.
const N: usize = 1 << 16;

fn table() -> [u8; W] {
    std::array::from_fn(|i| (i * 7 + 3) as u8)
}

fn input(k: u8) -> Vec<u8> {
    (0..N).map(|i| (i as u8).wrapping_mul(k)).collect()
}

/// Runs the map with `n_contiguous` (3 or 4) contiguous inputs plus the broadcast table and returns
/// (largest single allocation during the read, result).
fn run(n_contiguous: usize) -> (usize, Vec<u8>) {
    let mk = |k: u8| Array::compact_ndarray(&Array1::from(input(k))).unwrap();
    let lut = Array::compact_ndarray(&Array1::from_elem(1, table()))
        .unwrap()
        .broadcast(&[N as u64]);
    let (a, b, c, d) = (mk(1), mk(3), mk(5), mk(7));

    MAX_ALLOC.store(0, Ordering::Relaxed);
    TRACK.store(1, Ordering::Relaxed);
    let out = if n_contiguous == 4 {
        jix::ops::map_multiple(
            (a, b, c, d, lut),
            |(a, b, c, d, lut): (u8, u8, u8, u8, [u8; W])| lut[(a ^ b ^ c ^ d) as usize],
        )
        .to_ndarray::<Ix1>()
        .unwrap()
    } else {
        drop(d);
        jix::ops::map_multiple(
            (a, b, c, lut),
            |(a, b, c, lut): (u8, u8, u8, [u8; W])| lut[(a ^ b ^ c) as usize],
        )
        .to_ndarray::<Ix1>()
        .unwrap()
    };
    TRACK.store(0, Ordering::Relaxed);
    (MAX_ALLOC.load(Ordering::Relaxed), out.to_vec())
}

#[test]
fn broadcast_wide_input_is_not_staged_8192_times() {
    // `[u8; W]` values travel through the pipeline by value, a few lanes at a time.
    let child = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let t = table();
            let (ia, ib, ic, id) = (input(1), input(3), input(5), input(7));
            let want4: Vec<u8> = (0..N).map(|i| t[(ia[i] ^ ib[i] ^ ic[i] ^ id[i]) as usize]).collect();
            let want3: Vec<u8> = (0..N).map(|i| t[(ia[i] ^ ib[i] ^ ic[i]) as usize]).collect();

            let (max4, got4) = run(4);
            let (max3, got3) = run(3);
            println!("3 contiguous + broadcast [u8; {W}]: largest single alloc {max3} B");
            println!("4 contiguous + broadcast [u8; {W}]: largest single alloc {max4} B");
            assert_eq!(got3, want3);
            assert_eq!(got4, want4);
            // One more contiguous input must not make the read allocate thousands of copies of
            // the broadcast element: 8192 * W = 128 MiB to produce a 64 KiB output.
            assert!(
                max4 <= 2 * max3.max(W),
                "4 contiguous + 1 broadcast input: largest single allocation {max4} B \
                 (= {} x the {W}-byte broadcast element), vs {max3} B with 3 contiguous inputs",
                max4 / W
            );
        })
        .unwrap();
    child.join().unwrap();
}
