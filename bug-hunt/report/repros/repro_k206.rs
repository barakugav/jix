// K206 repro: BlockTable::to_owned (jix/src/storage/block.rs:226-249) reserves the SUM of all block
// lengths, and Strict validation (jix/src/archive/block.rs:355-371) accepts duplicate/overlapping
// block locations. A small archive whose locations all cover the whole data section makes
// clone_compact / Compact::clone / write_to copy nblocks * data_len bytes.
//
// The crafted archive is fully readable: the data section starts with the zstd frame of one
// block (a single 0u8) followed by a zstd SKIPPABLE frame that covers the rest, and every block
// location is (0, data_len). zstd decodes "frame + skippable frame" to the one byte, so every
// read returns the right values.
//
// The repros assert the CORRECT behavior (bounded memory / output, or a clean Err), so they FAIL
// while the bug exists:
// - `clone_compact_memory_is_bounded` and `write_to_output_is_bounded`: assertion failures.
// - `clone_compact_of_4mb_file_does_not_abort` (#[ignore], run with `-- --ignored`): CRASHES THE
//   PROCESS (allocation failure abort, SIGABRT). The test allocator refuses requests over 16 GiB
//   so the abort does not depend on the host's overcommit settings. On i686 it panics instead
//   (`usize::try_from(data_len).unwrap()` at block.rs:232).
use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use jix::Array;
use jix::storage::{ArchiveValidation, CompactParams};
use ndarray::{ArrayD, IxDyn};

struct TrackingAlloc;

static ARMED: AtomicBool = AtomicBool::new(false);
static MAX_REQ: AtomicUsize = AtomicUsize::new(0);
// 16 GiB on 64-bit; no cap on 32-bit (where usize::MAX is smaller)
const REFUSE_ABOVE: usize = if (usize::MAX as u64) > (1u64 << 34) {
    (1u64 << 34) as usize
} else {
    usize::MAX
};

unsafe impl GlobalAlloc for TrackingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() > REFUSE_ABOVE {
            return std::ptr::null_mut();
        }
        if ARMED.load(Ordering::Relaxed) {
            MAX_REQ.fetch_max(layout.size(), Ordering::Relaxed);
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
        if ARMED.load(Ordering::Relaxed) {
            MAX_REQ.fetch_max(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: TrackingAlloc = TrackingAlloc;

/// Build a Strict-valid, fully readable archive of `n` zero bytes (block_shape [1]) whose `n`
/// block locations all point at the whole data section. Returns (file bytes, data section length).
fn craft(n: usize) -> (Vec<u8>, u64) {
    let data = ArrayD::<u8>::zeros(IxDyn(&[n]));
    let a = Array::compact_ndarray_with(&data, CompactParams::new().block_shape(&[1]).unwrap())
        .unwrap();
    let mut buf = Cursor::new(Vec::new());
    a.write_to(&mut buf, CompactParams::default()).unwrap();
    let mut bytes = buf.into_inner();

    // Find the location table: n entries (offset = i * f, len = f), followed by the data section.
    let (p, f) = (0..bytes.len().saturating_sub(12 * n))
        .find_map(|p| {
            let entry = |i: usize| {
                let e = p + 12 * i;
                let off = u64::from_le_bytes(bytes[e..e + 8].try_into().unwrap());
                let len = u32::from_le_bytes(bytes[e + 8..e + 12].try_into().unwrap()) as u64;
                (off, len)
            };
            let (off0, f) = entry(0);
            if off0 != 0 || f == 0 || f > 64 {
                return None;
            }
            let ok = (0..n).all(|i| entry(i) == (i as u64 * f, f))
                && bytes[p + 12 * n..].starts_with(&[0x28, 0xB5, 0x2F, 0xFD]);
            ok.then_some((p, f))
        })
        .expect("location table not found");
    let data_start = p + 12 * n;
    let data_len = n as u64 * f;

    // Data section: [frame of block 0][skippable frame covering the rest of the section].
    let skip_len = u32::try_from(data_len - f - 8).unwrap();
    let s = data_start + f as usize;
    bytes[s..s + 4].copy_from_slice(&0x184D2A50u32.to_le_bytes());
    bytes[s + 4..s + 8].copy_from_slice(&skip_len.to_le_bytes());

    // Every block location covers the whole data section.
    for i in 0..n {
        let e = p + 12 * i;
        bytes[e..e + 8].copy_from_slice(&0u64.to_le_bytes());
        bytes[e + 8..e + 12].copy_from_slice(&(data_len as u32).to_le_bytes());
    }
    (bytes, data_len)
}

#[test]
fn clone_compact_memory_is_bounded() {
    let n = 2048;
    let (bytes, data_len) = craft(n);
    let file_len = bytes.len();
    println!("file {file_len} bytes, data section {data_len} bytes, {n} blocks");

    let b = match Array::read_from(Cursor::new(bytes), None, ArchiveValidation::Strict) {
        Ok(b) => b,
        Err(e) => {
            println!("Strict validation rejected the archive: {e}");
            return;
        }
    };
    println!("Strict validation accepted it");
    let read = b
        .view()
        .into_typed::<u8>()
        .and_then(|t| t.to_ndarray::<IxDyn>());
    match &read {
        Ok(v) => println!(
            "read: shape {:?}, all zero: {}",
            v.shape(),
            v.iter().all(|&x| x == 0)
        ),
        Err(e) => println!("read: Err({e})"),
    }

    MAX_REQ.store(0, Ordering::Relaxed);
    ARMED.store(true, Ordering::Relaxed);
    let res = b.clone_compact();
    ARMED.store(false, Ordering::Relaxed);
    let max_req = MAX_REQ.load(Ordering::Relaxed);
    println!(
        "clone_compact -> {}, largest single allocation {max_req} bytes ({}x the file)",
        if res.is_ok() { "Ok" } else { "Err" },
        max_req / file_len
    );
    if let Ok(c) = &res {
        let copy = c
            .view()
            .into_typed::<u8>()
            .and_then(|t| t.to_ndarray::<IxDyn>());
        assert_eq!(copy.ok(), read.ok(), "the copy must read like the original");
    }
    assert!(
        max_req <= 4 * file_len,
        "clone_compact of a {file_len}-byte Strict-valid archive allocated {max_req} bytes at once"
    );
}

#[test]
fn write_to_output_is_bounded() {
    let n = 2048;
    let (bytes, data_len) = craft(n);
    let file_len = bytes.len();
    let b = match Array::read_from(Cursor::new(bytes), None, ArchiveValidation::Strict) {
        Ok(b) => b,
        Err(e) => {
            println!("Strict validation rejected the archive: {e}");
            return;
        }
    };
    let mut out = Cursor::new(Vec::new());
    let res = b.write_to(&mut out, CompactParams::default());
    let out_len = out.get_ref().len();
    println!(
        "file {file_len} bytes (data section {data_len}); write_to -> {}, wrote {out_len} bytes",
        if res.is_ok() { "Ok" } else { "Err" },
    );
    assert!(
        out_len <= 4 * file_len,
        "write_to of a {file_len}-byte Strict-valid archive wrote {out_len} bytes"
    );
}

#[test]
#[ignore = "crashes the process (allocation failure abort) while the bug exists"]
fn clone_compact_of_4mb_file_does_not_abort() {
    let n = 200_000;
    let (bytes, data_len) = craft(n);
    println!(
        "file {} bytes, data section {data_len} bytes, {n} blocks",
        bytes.len()
    );
    let b = match Array::read_from(Cursor::new(bytes), None, ArchiveValidation::Strict) {
        Ok(b) => b,
        Err(e) => {
            println!("Strict validation rejected the archive: {e}");
            return;
        }
    };
    println!("Strict validation accepted it; cloning");
    // Correct: Ok (a bounded copy) or a clean Err. Today: process abort.
    match b.clone_compact() {
        Ok(_) => println!("clone_compact -> Ok"),
        Err(e) => println!("clone_compact -> Err({e})"),
    }
}
