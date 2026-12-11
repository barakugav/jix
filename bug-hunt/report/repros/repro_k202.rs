//! K202 (run 2026-12-10-scan-129-1): `Array::assign_ndarray` (safe) wraps its ndarray source in
//! `StridedBuf::from_raw_parts` (array/write.rs:135 -> buf.rs:75-76), i.e. a `&[u8]` over the
//! source's whole strided span, gap bytes included. ndarray lets safe code hand those gap bytes to
//! another `ArrayViewMut` (`split_at` on an inner axis, `multi_slice_mut`), which another thread
//! may write while `assign_ndarray` runs: a data race on the bytes of a live shared reference.
//!
//! Values are correct natively (the copy only touches the source's items), so this test passes
//! with `cargo test`; it fails under Miri (data race / retag UB), which is the bug:
//! `python jix/run_miri.py --all-features --test repro_k202`
use jix::Array;
use ndarray::{Array2, Axis, array};

#[test]
fn assign_ndarray_from_left_half_while_right_half_is_written() {
    // Row-major 2x4 i32: the left half (cols 0..2) spans bytes [0, 24), which contains the
    // right half's elements at bytes [8, 16). The two halves share no element.
    let mut nd = Array2::<i32>::from_shape_fn((2, 4), |(i, j)| (i * 4 + j) as i32);
    let (left, mut right) = nd.view_mut().split_at(Axis(1), 2);
    let mut a = Array::plain_ndarray(Array2::<i32>::zeros((2, 2))).unwrap();
    std::thread::scope(|scope| {
        // Safe: `right` is an element-disjoint ArrayViewMut, moved to another thread.
        scope.spawn(move || right.fill(-1));
        // Only reads `left`'s four items.
        a.assign_ndarray(&[0, 0], &left).unwrap();
    });
    assert_eq!(a.to_ndarray::<ndarray::Ix2>().unwrap(), array![[0, 1], [4, 5]]);
    assert_eq!(nd, array![[0, 1, -1, -1], [4, 5, -1, -1]]);
}
