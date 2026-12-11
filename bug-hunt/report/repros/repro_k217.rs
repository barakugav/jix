// K217: `impl Clone for Compact` (jix/src/storage/compact.rs:615-619) is
// `to_owned().expect("Failed to clone Compact storage")`. An archive read with
// ArchiveValidation::Minimal may hold a block location outside the data section (Minimal skips
// the location scan, archive/block.rs:355-371). Reads of that block and `clone_compact` return
// Err(InvalidArchive), but `Array::clone` (Array derives Clone) panics.
//
// Correct behavior asserted here: cloning such an array does not panic; the clone reads the good
// blocks like the original and reports the bad block as an Err, like the original. Fails (panics
// inside clone) while the bug exists.
use std::io::Cursor;

use jix::Array;
use jix::storage::{ArchiveValidation, CompactParams};
use ndarray::{Array1, Ix1};

/// Offset of the 12-byte (u64 offset, u32 len) block location table of `nblocks` packed blocks.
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

/// 64 i32 items in 8 blocks of 8, written to an archive whose block 7 offset is 2^40.
fn bad_archive() -> Vec<u8> {
    let data = Array1::from_iter((0..64).map(|i| i * 7 + 3)).into_dyn();
    let a = Array::compact_ndarray_with(&data, CompactParams::new().block_shape(&[8]).unwrap())
        .unwrap();
    let mut buf = Cursor::new(Vec::new());
    a.write_to(&mut buf, CompactParams::default()).unwrap();
    let mut bytes = buf.into_inner();
    let p = find_loc_table(&bytes, 8);
    bytes[p + 12 * 7..p + 12 * 7 + 8].copy_from_slice(&(1u64 << 40).to_le_bytes());
    bytes
}

#[test]
fn clone_of_minimal_archive_with_out_of_bounds_block_does_not_panic() {
    let b = Array::read_from(Cursor::new(bad_archive()), None, ArchiveValidation::Minimal)
        .unwrap()
        .into_typed::<i32>()
        .unwrap();
    // The original: good blocks read, the bad one is an Err, clone_compact is an Err
    let good = b.to_ndarray_sub::<Ix1>(&[0..56]).unwrap();
    assert_eq!(good[0], 3);
    let bad = b.to_ndarray_sub::<Ix1>(&[56..64]);
    println!("original read of block 7: {bad:?}");
    assert!(bad.is_err());
    let cc = b.clone_compact();
    println!("clone_compact: {:?}", cc.as_ref().map(|_| ()));
    assert!(cc.is_err());

    // Clone must not panic; the clone must behave like the original
    let c = b.clone();
    assert_eq!(c.to_ndarray_sub::<Ix1>(&[0..56]).unwrap(), good);
    assert!(c.to_ndarray_sub::<Ix1>(&[56..64]).is_err());
}

#[test]
fn clone_of_untyped_minimal_archive_with_out_of_bounds_block_does_not_panic() {
    // Same, straight on the Array<Compact<TypeDyn>> that read_from returns
    let b = Array::read_from(Cursor::new(bad_archive()), None, ArchiveValidation::Minimal).unwrap();
    let c = b.clone();
    let c = c.into_typed::<i32>().unwrap();
    assert_eq!(c.to_ndarray_sub::<Ix1>(&[0..8]).unwrap()[0], 3);
    assert!(c.to_ndarray_sub::<Ix1>(&[56..64]).is_err());
}
