// K205: a Compact read with ArchiveValidation::Minimal from an archive whose last block location is
// out of the data bounds. Writes to block 0 (valid) leave garbage; once it passes half the used
// bytes, `shrink_data` (run AFTER the new block locations are committed, compact.rs:911) fails in
// `to_owned` on block 7 and the write returns Err although it was applied - and so does every
// later write.
//
// Correct behavior asserted here: a write that returns Err leaves the array unchanged (the
// "a failed write changes nothing" contract of compact.rs:906-909 / test 2294). Fails while the
// bug exists.
use std::io::Cursor;

use jix::Array;
use jix::storage::{ArchiveValidation, CompactParams};
use ndarray::{Array1, Ix1};

/// Offset of the 12-byte (u64 offset, u32 len) block location table of `nblocks` blocks.
fn find_loc_table(bytes: &[u8], nblocks: usize) -> usize {
    'outer: for p in 0..bytes.len().saturating_sub(12 * nblocks) {
        let mut expected = 0u64;
        for i in 0..nblocks {
            let e = p + 12 * i;
            let off = u64::from_le_bytes(bytes[e..e + 8].try_into().unwrap());
            let len = u32::from_le_bytes(bytes[e + 8..e + 12].try_into().unwrap());
            if off != expected || len == 0 || len > 10_000 {
                continue 'outer;
            }
            expected += len as u64;
        }
        return p;
    }
    panic!("location table not found");
}

#[test]
fn failed_write_leaves_array_unchanged() {
    // 64 i32 items, 8 blocks of 8
    let data = Array1::from_iter((0..64).map(|i| i * 7 + 3)).into_dyn();
    let a = Array::compact_ndarray_with(&data, CompactParams::new().block_shape(&[8]).unwrap())
        .unwrap();
    let mut buf = Cursor::new(Vec::new());
    a.write_to(&mut buf, CompactParams::default()).unwrap();
    let mut bytes = buf.into_inner();
    let p = find_loc_table(&bytes, 8);
    // Block 7's offset -> out of the data bounds
    bytes[p + 12 * 7..p + 12 * 7 + 8].copy_from_slice(&(1u64 << 40).to_le_bytes());

    let mut b = Array::read_from(Cursor::new(bytes), None, ArchiveValidation::Minimal)
        .unwrap()
        .into_typed::<i32>()
        .unwrap();
    // Blocks 0..7 read fine, block 7 is an Err
    assert_eq!(b.to_ndarray_sub::<Ix1>(&[0..56]).unwrap()[0], 3);
    assert!(b.to_ndarray_sub::<Ix1>(&[56..64]).is_err());

    for k in 1..8 {
        let before = b.to_ndarray_sub::<Ix1>(&[0..8]).unwrap();
        let res = b.set(&[0], 1000 + k);
        let after = b.to_ndarray_sub::<Ix1>(&[0..8]).unwrap();
        println!("write {k} to block 0: {res:?}, element 0: {} -> {}", before[0], after[0]);
        if res.is_err() {
            assert_eq!(
                after, before,
                "write {k} returned {res:?} but element 0 changed {} -> {}",
                before[0], after[0]
            );
        }
    }
}
