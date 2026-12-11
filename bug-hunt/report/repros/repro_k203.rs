//! K203 (run 2026-12-10-scan-129-1). 32-bit only: `Array::to_plain` (jix/src/array/read.rs:693)
//! casts the u64 shape to usize before any check, so a dim that is a non-zero multiple of 2^32
//! becomes 0 in `shape_usize`; `is_empty` is taken from the u64 shape, so a read runs over an
//! `Index` with a zero size. Debug builds panic in `Index::new_unchecked`'s debug_assert; release
//! builds panic in the element-wise pipeline ('step != 0'). Expected: a clean
//! InvalidShapeOperation (the shape has more than isize::MAX elements).
//!
//! The dim is 2^59 (a multiple of 2^32, so it truncates to 0 on 32-bit) rather than 2^32 so that
//! the shape is too large on 64-bit targets as well: there the same calls return the Err, and a
//! dim of 2^32 would instead attempt a legitimate 80 GiB allocation (an OOM abort here). The byte
//! size, 5 * 2^61, still fits u64, which `broadcast` requires.
//!
//! Passes on x86_64 (u64 -> usize is lossless); fails on i686:
//!   bug-hunt/tools/cargo-i686 test --manifest-path jix/Cargo.toml --all-features \
//!     --test repro_k203 -- --nocapture
//!   (add --release for the release-build panic of the second test)

use jix::Array;
use jix::error::ErrorKind;
use ndarray::array;

#[test]
fn to_plain_of_a_broadcast_with_a_dim_of_2_pow_59_is_an_err() {
    let a = Array::plain_ndarray(array![[1i32, 2, 3, 4, 5]]).unwrap();
    let res = a.view().broadcast(&[1u64 << 59, 5]).to_plain();
    assert_eq!(res.unwrap_err().kind(), ErrorKind::InvalidShapeOperation);
}

#[test]
fn to_plain_of_an_op_over_a_broadcast_with_a_dim_of_2_pow_59_is_an_err() {
    let a = Array::plain_ndarray(array![[1i32, 2, 3, 4, 5]]).unwrap();
    let res = (a.view().broadcast(&[1u64 << 59, 5]) + 1i32).to_plain();
    assert_eq!(res.unwrap_err().kind(), ErrorKind::InvalidShapeOperation);
}
