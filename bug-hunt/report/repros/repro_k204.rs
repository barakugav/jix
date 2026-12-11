//! K204: `as_ndarray` / `as_ndarray_mut` turn the byte stride of a length-1 dim into an
//! element stride verbatim. For a 1-byte element type every stride is a multiple of the
//! itemsize, so a stride >= 2^63 (allowed: "the stride of a dim of length 1 is never used and may
//! be anything") reaches ndarray's `from_shape_ptr` as a negative isize stride, breaking its
//! "Strides must be non-negative" precondition. Debug builds panic in ndarray.
//!
//! These tests assert the CORRECT behavior, so they fail while the bug exists.

use jix::dtype::Dtyped;
use jix::storage::{PlainView, PlainViewMut};
use jix::Array;
use ndarray::{array, Ix2};

#[test]
fn as_ndarray_len1_huge_stride_u8() {
    let data = [1u8, 2, 3];
    // SAFETY: shape [1, 3]: only data[0..3] is addressed; the len-1 dim's stride is never used.
    let a = unsafe {
        Array::<PlainView<'_, u8>>::plain_ndarray_ptr(
            data.as_ptr(),
            &[1, 3],
            &[usize::MAX, 1],
            u8::DTYPE,
        )
    }
    .unwrap();
    // The other accessors agree that the stride does not matter.
    assert!(a.is_standard_layout());
    assert_eq!(a.as_data_slice(), Some(&data[..]));
    assert_eq!(a.to_ndarray::<Ix2>().unwrap(), array![[1u8, 2, 3]]);

    let view = a.as_ndarray::<Ix2>().unwrap();
    assert_eq!(view, array![[1u8, 2, 3]]);
    assert!(view.strides().iter().all(|&s| s >= 0), "strides {:?}", view.strides());
}

#[test]
fn as_ndarray_mut_len1_huge_stride_u8() {
    let mut data = [1u8, 2, 3];
    // SAFETY: shape [1, 3]: only data[0..3] is addressed, the elements do not overlap, and
    // `data` is only accessed through `a` while it lives.
    let mut a = unsafe {
        Array::<PlainViewMut<'_, u8>>::plain_ndarray_ptr_mut(
            data.as_mut_ptr(),
            &[1, 3],
            &[1 << 63, 1],
            u8::DTYPE,
        )
    }
    .unwrap();
    {
        let mut view = a.as_ndarray_mut::<Ix2>().unwrap();
        assert!(view.strides().iter().all(|&s| s >= 0), "strides {:?}", view.strides());
        view[[0, 1]] = 20;
    }
    assert_eq!(a.to_ndarray::<Ix2>().unwrap(), array![[1u8, 20, 3]]);
    drop(a);
    assert_eq!(data, [1, 20, 3]);
}
