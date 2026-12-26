//! K265 (run 2026-12-25-fixcheck-2): 32-bit only. `tune` accepts blocks of up to
//! BLOCK_SIZE_BYTES_MAX = 1 GiB on every target, but compacting into a 1 GiB block holds four
//! ~1 GiB buffers at once: the chunk (array/compact.rs:253), the block gather buffer
//! (compact.rs:254, allocated even when, as in 1-d, every block is encoded in place from the
//! chunk), the compress bound (compact.rs:255) and the encoder's filter tmp (codec/mod.rs:194; the
//! default ByteShuffle filter allocates it even for 1-byte items). That is the whole 32-bit
//! address space, so the 4th allocation fails and the infallible pool allocation aborts the
//! process ("memory allocation of 1073741824 bytes failed", SIGABRT) instead of returning an Err.
//!
//! THE FAILING TESTS CRASH THE PROCESS (SIGABRT) while the bug exists: run each one alone
//! (`--exact <name>`). Each asserts the CORRECT behavior: an Ok with the right data, or a clean
//! Err (e.g. "block too large for this target"), both pass.
//!
//! Run (i686):
//!   bug-hunt/tools/cargo-i686 test --manifest-path jix/Cargo.toml --all-features \
//!     --test repro_k265 -- --nocapture --exact <test name>
#![cfg(target_pointer_width = "32")]

use jix::Array;
use jix::storage::CompactParams;
use ndarray::array;

fn compact_ones(n: u64, params: CompactParams) {
    let src = Array::compact_ndarray(&array![1u8]).unwrap().broadcast(&[n]);
    let res = src.compact_with(params);
    println!("compact_with -> {:?}", res.as_ref().map(|c| c.block_shape().to_vec()));
    if let Ok(c) = res {
        assert_eq!(c.shape(), &[n]);
        assert_eq!(c.get(&[n - 1]).unwrap(), 1);
    }
}

/// Smallest trigger: a 1 GiB u8 array compacted into one 1 GiB block, default codec params. The
/// chunk is one block whatever the read size (the array is one block), so this does not depend on
/// the K185 chunk cap.
#[test]
fn compact_into_one_1_gib_block_does_not_abort() {
    compact_ones(1 << 30, CompactParams::new().block_shape(&[1 << 30]).unwrap());
}

/// The K185 repro test `compact_with_default_read_size_1_gib_blocks_does_not_panic`: 2^31 elements
/// into two 1 GiB blocks. Before the K185 fix (e8989fa) the chunk was doubled to 2 blocks and
/// rejected with a clean InvalidShapeOperation; now it is (correctly) one block and aborts here.
#[test]
fn k185_compact_2_gib_into_1_gib_blocks_does_not_abort() {
    compact_ones(1 << 31, CompactParams::new().block_shape(&[1 << 30]).unwrap());
}

/// Control (passes today): no filters, so the encoder allocates no filter tmp: three ~1 GiB
/// buffers fit in the 32-bit address space and the same compaction completes. Shows that the
/// abort is the total footprint (about 4x the block bytes), not one oversized request.
#[test]
#[ignore = "control"]
fn control_compact_into_one_1_gib_block_without_filters_completes() {
    let params = CompactParams::new()
        .block_shape(&[1 << 30])
        .unwrap()
        .filters(&[])
        .unwrap();
    compact_ones(1 << 30, params);
}
