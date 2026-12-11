// K213: a compact array read back from an archive (also what a Python pickle round trip does) gets
// the byte size of its own stored block as the target block size of later compactions, so
// compacting a broadcast of a small one makes one-element blocks, while the in-memory original and
// its clone use the cache-derived target. compact_ndarray_with (tunes before compact_with) and
// plain_ndarray(..).compact_with disagree the same way for the same explicit params.
//
// Asserts the CORRECT behavior (same block shape on every path), so it fails while the bug exists.
use std::io::Cursor;

use jix::Array;
use jix::storage::{ArchiveValidation, CompactParams};

const N: u64 = 100_000;

#[test]
fn file_read_array_recompacts_like_the_original() {
    let a = Array::plain_ndarray(ndarray::arr1(&[1.5f32]))
        .unwrap()
        .compact()
        .unwrap();
    let mut buf = Cursor::new(Vec::new());
    a.write_to(&mut buf, CompactParams::default()).unwrap();
    let r = Array::read_from(Cursor::new(buf.into_inner()), None, ArchiveValidation::Strict)
        .unwrap()
        .into_typed::<f32>()
        .unwrap();
    // Same stored block shape: the two arrays hold the same blocks
    assert_eq!(a.block_shape(), r.block_shape());

    let from_orig = a.view().broadcast(&[N]).compact().unwrap();
    let from_clone = a.clone().broadcast(&[N]).compact().unwrap();
    let from_file = r.view().broadcast(&[N]).compact().unwrap();
    println!(
        "broadcast to [{N}] then compact: original {:?}, clone {:?}, read back {:?}",
        from_orig.block_shape(),
        from_clone.block_shape(),
        from_file.block_shape()
    );
    assert_eq!(from_clone.block_shape(), from_orig.block_shape());
    assert_eq!(from_file.block_shape(), from_orig.block_shape());
}

#[test]
fn compact_ndarray_with_agrees_with_compact_with() {
    let data = ndarray::arr1(&[1.5f32]);
    let params = || CompactParams::new().block_shape(&[1]).unwrap();
    let x = Array::compact_ndarray_with(&data, params()).unwrap();
    let y = Array::plain_ndarray(data.clone())
        .unwrap()
        .compact_with(params())
        .unwrap();
    assert_eq!(x.block_shape(), y.block_shape());

    let bx = x.broadcast(&[N]).compact().unwrap();
    let by = y.broadcast(&[N]).compact().unwrap();
    println!(
        "broadcast to [{N}] then compact: compact_ndarray_with {:?}, plain.compact_with {:?}",
        bx.block_shape(),
        by.block_shape()
    );
    assert_eq!(bx.block_shape(), by.block_shape());
}
