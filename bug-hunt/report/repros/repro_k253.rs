//! K253 (run 2026-12-25-fixcheck-1): `impl Clone for Compact` documents (construct.rs:313-320,
//! the K217 doc fix) that it panics only "on a corrupt storage whose block locations lie outside
//! the data section". Since the K206 fix, `BlockTable::to_owned` also returns Err when its
//! `try_reserve_exact` of the summed block lengths fails, and Clone `expect`s that Err too.
//! A Minimal-validated archive whose block locations all lie INSIDE the data section but overlap
//! (the K206 shape, rejected by Strict since #132) takes that path.
//!
//! This test asserts the documented contract (no panic when every location is in bounds), so it
//! fails while the undocumented panic exists.
//!
//! Safety net: the global allocator refuses any single request over 16 GiB, so the 400 GB
//! reservation fails deterministically and the test never tries to touch that much memory, even
//! on a host with `vm.overcommit_memory = 1`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Cursor;

use jix::Array;
use jix::storage::{ArchiveValidation, CompactParams};
use ndarray::{ArrayD, IxDyn};

struct CappedAlloc;

const REFUSE_ABOVE: usize = if (usize::MAX as u64) > (1u64 << 34) {
    (1u64 << 34) as usize
} else {
    usize::MAX
};

unsafe impl GlobalAlloc for CappedAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() > REFUSE_ABOVE {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > REFUSE_ABOVE {
            return std::ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CappedAlloc = CappedAlloc;

/// An archive of `n` u8 zeros, block_shape [1], whose `n` block locations are all
/// (0, data_len): every location lies inside the data section. The data section is
/// [zstd frame of block 0][skippable frame over the rest], so every block decodes to 0.
fn craft(n: usize) -> (Vec<u8>, u64) {
    let data = ArrayD::<u8>::zeros(IxDyn(&[n]));
    let a = Array::compact_ndarray_with(&data, CompactParams::new().block_shape(&[1]).unwrap())
        .unwrap();
    let mut buf = Cursor::new(Vec::new());
    a.write_to(&mut buf, CompactParams::default()).unwrap();
    let mut bytes = buf.into_inner();

    // Locate the location table: n entries of 12 bytes (u64 offset = i * f, u32 len = f),
    // immediately followed by the data section (starting with the zstd magic).
    let entry = |bytes: &[u8], p: usize, i: usize| {
        let e = p + 12 * i;
        let off = u64::from_le_bytes(bytes[e..e + 8].try_into().unwrap());
        let len = u32::from_le_bytes(bytes[e + 8..e + 12].try_into().unwrap()) as u64;
        (off, len)
    };
    let (p, f) = (0..bytes.len().saturating_sub(12 * n))
        .find_map(|p| {
            let (off0, f) = entry(&bytes, p, 0);
            if off0 != 0 || f == 0 || f > 64 {
                return None;
            }
            let ok = (0..n).all(|i| entry(&bytes, p, i) == (i as u64 * f, f))
                && bytes[p + 12 * n..].starts_with(&[0x28, 0xB5, 0x2F, 0xFD]);
            ok.then_some((p, f))
        })
        .expect("location table not found");
    let data_start = p + 12 * n;
    let data_len = n as u64 * f;

    // Turn everything after block 0's frame into one zstd skippable frame.
    let skip_len = u32::try_from(data_len - f - 8).unwrap();
    let s = data_start + f as usize;
    bytes[s..s + 4].copy_from_slice(&0x184D2A50u32.to_le_bytes());
    bytes[s + 4..s + 8].copy_from_slice(&skip_len.to_le_bytes());

    // Every location covers the whole data section (in bounds, overlapping).
    for i in 0..n {
        let e = p + 12 * i;
        bytes[e..e + 8].copy_from_slice(&0u64.to_le_bytes());
        bytes[e + 8..e + 12].copy_from_slice(&(data_len as u32).to_le_bytes());
    }
    (bytes, data_len)
}

#[test]
fn clone_of_minimal_archive_with_in_bounds_locations_does_not_panic() {
    let n = 200_000;
    let (bytes, data_len) = craft(n);
    println!("file: {} bytes, data section: {data_len} bytes, {n} blocks", bytes.len());

    // Strict rejects the overlap (K206 fix); Minimal accepts it.
    let strict = Array::read_from(Cursor::new(bytes.clone()), None, ArchiveValidation::Strict);
    println!("Strict: {:?}", strict.as_ref().err());
    let b = Array::read_from(Cursor::new(bytes), None, ArchiveValidation::Minimal).unwrap();

    // Every location is inside the data section, and the original reads fine.
    let head = b.view().into_typed::<u8>().unwrap().slice((0..16,));
    let head = head.to_ndarray::<IxDyn>().unwrap();
    println!("original head read: {:?}", head.as_slice().unwrap());
    assert!(head.iter().all(|&x| x == 0));

    println!("clone_compact: {:?}", b.clone_compact().err());

    // Documented contract: Clone panics only when a location lies outside the data section.
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.clone()));
    match &caught {
        Ok(_) => println!("Clone: ok"),
        Err(e) => println!(
            "Clone panicked: {:?}",
            e.downcast_ref::<String>().map(String::as_str).unwrap_or("<non-string payload>")
        ),
    }
    let c = caught.expect(
        "Clone of a Compact panicked although every block location lies inside the data section \
         (undocumented panic; the doc lists only out-of-bounds locations)",
    );
    let c = c.into_typed::<u8>().unwrap().slice((0..16,));
    assert_eq!(c.to_ndarray::<IxDyn>().unwrap(), head);
}
