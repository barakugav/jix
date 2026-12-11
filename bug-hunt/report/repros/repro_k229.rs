//! K229 (run 2026-12-11-scan-129-5): typed `&mut [T]` slices over uninitialized memory.
//!
//! - `storage/compact.rs:985-988` (`write_data_fn_impl`): `cast_slice_mut::<u8, NewLoc>` over a
//!   fresh pool buffer (`Context::allocate_buf` on a new pool is a plain `alloc`).
//! - `storage/scalar.rs:100-104` (`Scalar::read_data` push fast path): `cast_slice_mut::<u8, T>`
//!   over the push destination, which is the `ndarray::Array::uninit` buffer of `to_ndarray`, or a
//!   fresh pool buffer that `Select` materialized for `x`.
//!
//! The defect is a latent one (K124 class): no uninitialized byte is ever read, so these tests
//! assert the correct values and PASS natively. They reach exactly the two sites through the
//! public API, so they are the regression tests for a fix. Miri with default flags accepts both
//! sites. `-Zmiri-recursive-validation` would reject them, but it stops first at the `&mut [u8]`
//! over the same bytes that each typed slice is cast from (`PoolBuf::as_mut_slice`,
//! `StridedBuf::data_mut`, `to_ndarray`'s `cast_slice_mut::<MaybeUninit<T>, u8>`), the accepted
//! F016 pattern, so it cannot isolate the typed slice.

use jix::Array;
use jix::__private::Scalar;
use jix::storage::CompactParams;
use ndarray::{Ix1, Ix2, array};

/// Site 1: every Compact mutation goes through `write_data_fn_impl`, which builds
/// `&mut [NewLoc]` over `nblocks * size_of::<NewLoc>()` freshly allocated pool bytes before it
/// writes the first entry (each call without a context gets a new, empty pool).
#[test]
fn compact_write_new_locs_table() {
    // 1-D, block 2: the region [1, 6) touches blocks 0..3 (two partial, one full).
    let params = CompactParams::new().block_shape(&[2]).unwrap();
    let mut a = Array::compact_ndarray_with(&array![1i32, 2, 3, 4, 5, 6, 7], params).unwrap();
    a.assign_ndarray(&[1], &array![20, 30, 40, 50, 60]).unwrap();
    assert_eq!(a.to_ndarray::<Ix1>().unwrap(), array![1, 20, 30, 40, 50, 60, 7]);

    // Single-element `set`: one touched block, one NewLoc.
    a.set(&[6], 70).unwrap();
    assert_eq!(a.to_ndarray::<Ix1>().unwrap(), array![1, 20, 30, 40, 50, 60, 70]);

    // 2-D with edge blocks.
    let params = CompactParams::new().block_shape(&[2, 2]).unwrap();
    let mut b =
        Array::compact_ndarray_with(&array![[1i32, 2, 3], [4, 5, 6], [7, 8, 9]], params).unwrap();
    b.assign_ndarray(&[1, 1], &array![[50, 60], [80, 90]]).unwrap();
    assert_eq!(
        b.to_ndarray::<Ix2>().unwrap(),
        array![[1, 2, 3], [4, 50, 60], [7, 80, 90]]
    );
}

/// Site 2a: `to_ndarray` pushes into an `ndarray::Array::uninit` buffer, which is contiguous and
/// aligned, so `Scalar::read_data` takes the fast path and builds `&mut [f32]` over it.
#[test]
fn scalar_push_fast_path_into_uninit_ndarray() {
    let s = Array::from_storage(Scalar::new(5.0f32, &[2, 3]).unwrap());
    assert_eq!(s.to_ndarray::<Ix2>().unwrap(), array![[5.0f32, 5.0, 5.0], [5.0, 5.0, 5.0]]);
}

/// Site 2b: `Select` materializes a fresh pool buffer as its `out` and pushes `x` into it; a
/// Scalar `x` builds `&mut [i64]` over those bytes (the Python `jix.where(cond, 1, 2)` path).
#[test]
fn scalar_push_fast_path_into_select_out() {
    let cond = Array::compact_ndarray(&array![
        jix::scalar::bool8::TRUE,
        jix::scalar::bool8::FALSE,
        jix::scalar::bool8::TRUE
    ])
    .unwrap();
    let x = Array::from_storage(Scalar::new(1i64, &[3]).unwrap());
    let y = Array::from_storage(Scalar::new(2i64, &[3]).unwrap());
    assert_eq!(cond.select(x, y).to_ndarray::<Ix1>().unwrap(), array![1i64, 2, 1]);
}
