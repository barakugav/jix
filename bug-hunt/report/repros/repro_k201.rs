//! K201: `Array::plain_ndarray_ref_mut` reads the ndarray strides before `as_mut_ptr()`.
//! For an ArcArray / CowArray `as_mut_ptr` may un-share the data into a fresh C-layout
//! allocation with different strides; the PlainViewMut keeps the old (larger) strides.
//!
//! The first two tests stay inside the new allocation (no UB, deterministic wrong values).
//! The third reads the whole array and goes out of bounds (UB; Miri reports it).
//! All assert the CORRECT behavior, so they fail while the bug exists.

use jix::Array;
use ndarray::{ArcArray, CowArray, Ix1, array, s};

/// Shared ArcArray, view of 4 of 12 elements (<= half): `as_mut_ptr` copies the 4 visible
/// elements to a new 16-byte allocation at element stride 1; the Plain keeps 12-byte strides.
/// Reading elements 0..2 touches bytes 0..16 of the new allocation: in bounds, wrong values.
#[test]
fn arcarray_partial_read_wrong_values() {
    let base = ArcArray::from_shape_vec(12, (0..12i32).collect()).unwrap();
    let _keep = base.clone();
    let mut v = base.slice_move(s![..;3]); // [0, 3, 6, 9], element stride 3, shared
    let got = {
        // SAFETY (per the docs): `v` owns its data, and nothing else touches it while `a` lives.
        let a = unsafe { Array::plain_ndarray_ref_mut(&mut v) }.unwrap();
        a.to_ndarray_sub::<Ix1>(&[0..2]).unwrap()
    };
    println!("ArcArray: read [0..2] -> {got}, ndarray strides now {:?}", v.strides());
    assert_eq!(got, array![0, 3]);
}

/// CowArray over a non-contiguous view: `as_mut_ptr` turns it into an owned C-layout copy.
/// Writing 2 elements at offset 0 touches bytes 0..12 of the 16-byte copy (old 8-byte stride):
/// in bounds, but the second element lands on element 2 instead of element 1.
#[test]
fn cow_partial_write_lands_on_wrong_element() {
    let nd = ndarray::Array1::from_iter(0..8i32);
    let mut cow = CowArray::from(nd.slice(s![..;2])); // [0, 2, 4, 6], element stride 2
    {
        // SAFETY (per the docs): `cow` is not accessed by anything else while `a` lives.
        let mut a = unsafe { Array::plain_ndarray_ref_mut(&mut cow) }.unwrap();
        a.assign_ndarray(&[0], &array![20i32, 30]).unwrap();
    }
    println!("CowArray after write: {cow}, strides {:?}", cow.strides());
    assert_eq!(cow, array![20, 30, 4, 6]);
}

/// Full read of the shared ArcArray view: span = 4 + 3 * 12 = 40 bytes over a 16-byte
/// allocation (out-of-bounds read; Miri: dangling reference beyond its allocation).
#[test]
fn arcarray_full_read_out_of_bounds() {
    let base = ArcArray::from_shape_vec(12, (0..12i32).collect()).unwrap();
    let _keep = base.clone();
    let mut v = base.slice_move(s![..;3]);
    let (plain_strides, got) = {
        let a = unsafe { Array::plain_ndarray_ref_mut(&mut v) }.unwrap();
        (a.strides().to_vec(), a.to_ndarray::<Ix1>().unwrap())
    };
    println!("ArcArray full read: plain strides {plain_strides:?} bytes, ndarray strides now {:?}, read {got}", v.strides());
    assert_eq!(got, array![0, 3, 6, 9]);
}
