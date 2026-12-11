// K239 (run 2026-12-11-scan-129-8): Repeat::new scales a fixed block dim by the repeat count and
// keeps it fixed (jix/src/ops/shape_ops/repeat.rs:67-74), so compacting a repeat view of an array
// whose block shape is fixed (set explicitly, or loaded from an archive) makes blocks `repeats`
// times larger than the source's. Tile and Broadcast clear the fixed flag instead.
//
// These tests assert the correct behavior (the compacted block is no larger than the source's
// block or than what tile of the same source compacts to) and so FAIL while the bug exists.
use std::io::Cursor;
use std::time::Instant;

use jix::Array;
use jix::storage::{ArchiveValidation, CompactParams};
use ndarray::{Array2, Ix2};

fn block_bytes(block_shape: &[u32], itemsize: u64) -> u64 {
    block_shape.iter().map(|&b| b as u64).product::<u64>() * itemsize
}

/// Explicit block shape [64, 64] (16 KiB f32 blocks), repeated 256 times along dim 0.
#[test]
fn repeat_of_explicit_block_shape_keeps_block_size() {
    let nd = Array2::<f32>::from_shape_fn((128, 64), |(i, j)| (i * 64 + j) as f32);
    let a = Array::compact_ndarray_with(&nd, CompactParams::new().block_shape(&[64, 64]).unwrap())
        .unwrap();
    let src_bytes = block_bytes(a.block_shape(), 4);

    let reps = 256u64;
    let r = a.view().repeat(reps, 0).compact().unwrap();
    let t = a.view().tile(reps, 0).compact().unwrap();

    let start = Instant::now();
    let one = r.to_ndarray_sub::<Ix2>(&[5..6, 3..4]).unwrap();
    let dt = start.elapsed();
    assert_eq!(one[[0, 0]], nd[[5 / reps as usize, 3]]); // values are right

    let r_bytes = block_bytes(r.block_shape(), 4);
    let t_bytes = block_bytes(t.block_shape(), 4);
    println!(
        "source block {:?} ({src_bytes} B); repeat {reps}: block {:?} ({r_bytes} B), \
         one-element read {dt:?}; tile {reps}: block {:?} ({} B)",
        a.block_shape(),
        r.block_shape(),
        t.block_shape(),
        t_bytes,
    );
    assert!(
        r_bytes <= src_bytes.max(t_bytes),
        "compacted repeat view has {r_bytes}-byte blocks {:?}, {}x the source's {src_bytes}-byte \
         block {:?} (tile gives {:?})",
        r.block_shape(),
        r_bytes / src_bytes,
        a.block_shape(),
        t.block_shape(),
    );
}

/// No block shape set anywhere: the array is written with the default (auto) block shape and read
/// back, which makes every block dim fixed; a repeat view of it then compacts to huge blocks, while
/// the same repeat of the in-memory original does not.
#[test]
fn repeat_of_archive_loaded_array_keeps_block_size() {
    let nd = Array2::<f32>::from_shape_fn((256, 64), |(i, j)| (i * 64 + j) as f32);
    let a = Array::compact_ndarray(&nd).unwrap();
    let mut file = Cursor::new(Vec::new());
    a.write_to(&mut file, CompactParams::default()).unwrap();
    file.set_position(0);
    let b = Array::read_from(file, None, ArchiveValidation::default())
        .unwrap()
        .into_typed::<f32>()
        .unwrap();
    assert_eq!(a.block_shape(), b.block_shape());
    let src_bytes = block_bytes(b.block_shape(), 4);

    let reps = 64u64;
    let from_mem = a.view().repeat(reps, 0).compact().unwrap();
    let from_archive = b.view().repeat(reps, 0).compact().unwrap();
    let tile_archive = b.view().tile(reps, 0).compact().unwrap();
    assert_eq!(
        from_archive.to_ndarray_sub::<Ix2>(&[7..8, 1..2]).unwrap()[[0, 0]],
        nd[[7 / reps as usize, 1]]
    );

    let mem_bytes = block_bytes(from_mem.block_shape(), 4);
    let arc_bytes = block_bytes(from_archive.block_shape(), 4);
    let tile_bytes = block_bytes(tile_archive.block_shape(), 4);
    println!(
        "source block {:?} ({src_bytes} B); repeat {reps} of in-memory: {:?} ({mem_bytes} B); \
         of archive-loaded: {:?} ({arc_bytes} B); tile {reps} of archive-loaded: {:?} \
         ({tile_bytes} B)",
        b.block_shape(),
        from_mem.block_shape(),
        from_archive.block_shape(),
        tile_archive.block_shape(),
    );
    assert!(
        arc_bytes <= src_bytes.max(mem_bytes).max(tile_bytes),
        "repeat of an archive-loaded array compacts to {arc_bytes}-byte blocks {:?}, {}x the \
         source's {src_bytes}-byte block {:?} (the in-memory original gives {:?})",
        from_archive.block_shape(),
        arc_bytes / src_bytes,
        b.block_shape(),
        from_mem.block_shape(),
    );
}
