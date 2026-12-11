// Repro K218 (run 2026-12-10-scan-129-3): a read of a narrow struct field of a wide compact
// parent is cut into read passes sized at the FIELD (output) itemsize (array/read.rs:468-473,
// 533-537; array/compact.rs:221-225 for compaction), but SubDtype answers every read by pulling
// the same region from its parent at the PARENT itemsize (ops/sub_dtype.rs:108), and a compact
// parent materializes that pull in one buffer. So each pass allocates
// (read_size / field_itemsize) * parent_itemsize bytes: the read size times the itemsize ratio.
//
// The tests assert the CORRECT behavior (peak heap bounded by a small multiple of the read size,
// far below the parent region), so they fail while the bug exists.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use jix::Array;
use jix::dtype::Dtyped;
use ndarray::Ix1;

struct Tracking;
static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let c = CUR.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
            PEAK.fetch_max(c, Ordering::SeqCst);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            let c = CUR.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
            PEAK.fetch_max(c, Ordering::SeqCst);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        CUR.fetch_sub(layout.size(), Ordering::SeqCst);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size > layout.size() {
                let c = CUR.fetch_add(new_size - layout.size(), Ordering::SeqCst) + new_size
                    - layout.size();
                PEAK.fetch_max(c, Ordering::SeqCst);
            } else {
                CUR.fetch_sub(layout.size() - new_size, Ordering::SeqCst);
            }
        }
        p
    }
}
#[global_allocator]
static A: Tracking = Tracking;

// The allocator counters are global: run the measured sections one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn measure<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let base = CUR.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    let r = f();
    (r, PEAK.load(Ordering::SeqCst).saturating_sub(base))
}

/// A 4096-byte record: a 4 KiB payload (e.g. a 64x64 image) and a 1-byte label.
#[derive(Copy, Clone, Dtyped)]
#[repr(C)]
struct Rec4096 {
    data: [u8; 4095],
    label: u8,
}

/// A 1024-byte record.
#[derive(Copy, Clone, Dtyped)]
#[repr(C)]
struct Rec1024 {
    data: [u8; 1023],
    label: u8,
}

const MIB: usize = 1 << 20;

/// A region of the field smaller than read_size.min / 1 byte is read in ONE pass
/// (array/read.rs:468-473), so the whole parent region is pulled at once.
#[test]
fn field_read_single_pass_pulls_whole_parent_region() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    const N: usize = 4096; // 16 MiB of records
    let recs = ndarray::Array1::from_elem(N, Rec4096 { data: [3; 4095], label: 7 });
    let mut a = Array::compact_ndarray(&recs).unwrap();
    drop(recs);
    // Read passes of 64..256 KiB.
    a.read_params_mut().set_read_size((64 << 10, 256 << 10));
    println!("parent block shape {:?}, read size {:?}", a.block_shape(), a.read_params());

    let (labels, peak) = measure(|| {
        a.view()
            .dtype_sub_field::<u8>("label")
            .to_ndarray::<Ix1>()
            .unwrap()
    });
    assert!(labels.iter().all(|&l| l == 7));
    let parent_bytes = N * 4096;
    println!(
        "single pass: output {N} B, parent region {parent_bytes} B, peak heap {peak} B"
    );
    assert!(
        peak < 4 * MIB,
        "reading {N} B of 1-byte labels with a 256 KiB read size used {peak} B of heap \
         (the whole {parent_bytes} B parent region was pulled in one pass)"
    );
}

/// A larger region goes through to_buf_strided_slow, whose tiles are sized at
/// read_size.min / 1 byte items (array/read.rs:533-537): each tile pulls
/// tile_items * 1024 bytes from the parent.
#[test]
fn field_read_tiled_pulls_itemsize_ratio_times_read_size() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    const N: usize = 16384; // 16 MiB of records
    let recs = ndarray::Array1::from_elem(N, Rec1024 { data: [3; 1023], label: 7 });
    let mut a = Array::compact_ndarray(&recs).unwrap();
    drop(recs);
    // Read passes of 4..16 KiB: min_nitems = 4096 one-byte labels < N, so the read is tiled.
    a.read_params_mut().set_read_size((4 << 10, 16 << 10));
    println!("parent block shape {:?}, read size {:?}", a.block_shape(), a.read_params());

    let (labels, peak) = measure(|| {
        a.view()
            .dtype_sub_field::<u8>("label")
            .to_ndarray::<Ix1>()
            .unwrap()
    });
    assert!(labels.iter().all(|&l| l == 7));
    println!(
        "tiled: output {N} B, read size max 16384 B, parent region {} B, peak heap {peak} B",
        N * 1024
    );
    assert!(
        peak < MIB,
        "reading {N} B of 1-byte labels in tiles with a 16 KiB read size used {peak} B of heap \
         (each tile is read_size.min / 1 B = 4096 items, pulled at 1024 B each)"
    );
}

/// Compacting the field view sizes its chunks at the field itemsize too
/// (array/compact.rs:221-225), and pulls each chunk from the parent at the parent itemsize.
#[test]
fn field_compact_pulls_itemsize_ratio_times_chunk() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    const N: usize = 16384; // 16 MiB of records
    let recs = ndarray::Array1::from_elem(N, Rec1024 { data: [3; 1023], label: 7 });
    let mut a = Array::compact_ndarray(&recs).unwrap();
    drop(recs);
    a.read_params_mut().set_read_size((4 << 10, 16 << 10));

    let (labels, peak) = measure(|| a.view().dtype_sub_field::<u8>("label").compact().unwrap());
    println!(
        "compact: field block shape {:?}, parent region {} B, peak heap {peak} B",
        labels.block_shape(),
        N * 1024
    );
    assert!(labels.to_ndarray::<Ix1>().unwrap().iter().all(|&l| l == 7));
    assert!(
        peak < 4 * MIB,
        "compacting {N} B of 1-byte labels with a 16 KiB read size used {peak} B of heap"
    );
}
