// Repro of K284 (run 2026-12-25-scan-135-5).
//
// WARNING: while the bug exists this test corrupts the heap; natively it may abort the whole test
// process (glibc "munmap_chunk(): invalid pointer", SIGABRT) instead of failing its assertion.
//
// `StorageMut::write_data_fn` hands its source closure an `OutBuf` for a sub-region. The Safety
// section only asks the source to fill the whole sub-region; it does not forbid writing more. A
// source that passes the `OutBuf` to the safe `read_data` with a larger (but in-bounds for the
// source) `Index` was rejected before #133 ("out buffer of N bytes is too small for the region"),
// and now writes past the end of Compact's pooled chunk buffer.
//
// The test asserts the pre-#133 behavior: an InvalidArgument error and an unchanged array. If the
// fix is instead to tighten the Safety section (forbidding a source to write outside its
// sub-region), this call becomes a contract violation and the test should be dropped.
use jix::error::ErrorKind;
use jix::storage::{CompactParams, Index, StorageBase, StorageMut};
use jix::{Array, Context};
use ndarray::{Array2, Ix2};

#[test]
fn write_data_fn_source_reading_past_its_sub_region_is_rejected() {
    // 4x4 i32 in one 4x4 block: the chunk buffer is 64 bytes.
    let dst = Array::compact_ndarray_with(
        &Array2::<i32>::zeros((4, 4)),
        CompactParams::default().block_shape(&[4, 4]).unwrap(),
    )
    .unwrap();
    let src =
        Array::compact_ndarray(&Array2::<i32>::from_shape_fn((8, 4), |(i, j)| (i * 4 + j) as i32))
            .unwrap();
    let ctx = Context::new().unwrap();
    let mut storage = dst.into_storage();

    // Write the single element [0, 0].
    let index = Index::new(&[0, 0], &[1, 1]).unwrap();
    let mut given = Vec::new();
    let res = unsafe {
        storage.write_data_fn(&index, &ctx, None, |sub, ctx, out| {
            given.push((sub.start().to_vec(), sub.size().to_vec()));
            // The source fills the whole sub-region it is given (as the Safety section asks), but
            // reads an 8x4 region (128 bytes) into it: 64 bytes past the end of the chunk buffer.
            src.storage().read_data(&Index::new(&[0, 0], &[8, 4]).unwrap(), ctx, out)
        })
    };
    println!("sub-regions given: {given:?}");
    println!("write_data_fn result: {res:?}");
    assert_eq!(given, vec![(vec![0u64, 0], vec![1usize, 1])]);

    let after = Array::from_storage(storage).to_ndarray::<Ix2>().unwrap();
    println!("array after:\n{after}");
    let err = res.expect_err("a source writing past its sub-region must be rejected");
    assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    assert_eq!(after, Array2::<i32>::zeros((4, 4)), "a failed mutation leaves the array unchanged");
}
