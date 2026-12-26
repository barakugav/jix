// Repro for K243 (run 2026-12-25-fixcheck-1): the K209 fix is incomplete. Clone of an owned
// `Plain` still panics ("Failed to clone Plain storage") for an EMPTY array whose non-zero dims
// times the itemsize exceed isize::MAX bytes, and such a `Plain` comes from the SAFE
// `Array::plain_ndarray`.
//
// `PlainBase::new` caps the element count at isize::MAX counting a 0 dim as 1
// (construct.rs:83-93); `check_no_overlap` returns Ok for any empty shape (construct.rs:154-156).
// `Clone for Plain` calls `to_plain(..).expect(..)` (methods.rs:570-575), and `to_plain` runs
// `check_alloc_size` (array/read.rs:737), which also counts a 0 dim as 1 but multiplies by the
// itemsize and fails above isize::MAX BYTES (error/mod.rs:425-436).
//
// The tests assert the CORRECT behavior: either the constructor rejects the shape (then a Plain
// that exists can always be cloned), or `clone()` returns an empty Plain of the same shape.
// Today `clone()` panics at methods.rs:573, so the tests fail.
use std::alloc::Layout;
use std::ptr::NonNull;

use jix::dtype::Dtyped;
use jix::storage::{PlainBase, PlainDataOwned};
use jix::{Array, TypeDyn};

// Non-zero extent: element count <= isize::MAX, bytes (itemsize >= 2) > isize::MAX.
#[cfg(target_pointer_width = "64")]
const BIG: usize = 1 << 62;
#[cfg(target_pointer_width = "32")]
const BIG: usize = 1 << 30;

#[test]
fn clone_of_empty_plain_from_plain_ndarray_does_not_panic() {
    let nd = ndarray::Array2::<i16>::zeros((0, BIG));
    let a = match Array::plain_ndarray(nd) {
        Err(e) => {
            println!("plain_ndarray rejected the shape: {e}");
            return;
        }
        Ok(a) => a,
    };
    println!("shape {:?}", a.shape());
    println!("to_plain = {:?}", a.to_plain().map(|p| p.shape().to_vec()));
    let c = a.clone();
    assert_eq!(c.shape(), a.shape());
}

#[test]
fn clone_of_empty_plain_from_plain_base_new_does_not_panic() {
    // Within `PlainBase::new`'s Safety contract: no elements, so nothing to read, write or
    // overlap; a null pointer is accepted for an empty shape; a zero-size owner is never freed.
    let layout = Layout::from_size_align(0, 8).unwrap();
    let owned = unsafe { PlainDataOwned::from_raw_parts(NonNull::<f64>::dangling().cast(), layout) };
    let s = unsafe {
        PlainBase::<_, TypeDyn>::new(
            owned,
            std::ptr::null(),
            &[BIG as u64 / 4, 0],
            &[8, 8],
            f64::DTYPE,
        )
    };
    let a = match s.and_then(|s| Array::from_storage(s).into_typed::<f64>()) {
        Err(e) => {
            println!("PlainBase::new rejected the shape: {e}");
            return;
        }
        Ok(a) => a,
    };
    println!("shape {:?}", a.shape());
    println!("to_plain = {:?}", a.to_plain().map(|p| p.shape().to_vec()));
    let c = a.clone();
    assert_eq!(c.shape(), a.shape());
}
