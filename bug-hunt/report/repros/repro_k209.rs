// Repro for K209 (run 2026-12-10-scan-129-1): Clone of an owned `Plain` panics when its dense
// copy does not fit in memory, while `to_plain` on the same array returns an Err.
//
// The storage is built within `PlainBase::new`'s documented Safety contract: a 4-byte
// `PlainDataOwned` heap allocation (valid, writable, not accessed elsewhere) viewed as shape
// [2^61, 2] of i16 with a broadcast (0-stride) outer dim. `new` accepts it (2^62 elements <=
// isize::MAX). Its dense copy would be 2^63 bytes.
//
// The test asserts the CORRECT behavior: either the constructor refuses such an owner (e.g. by
// requiring non-overlapping elements for `PlainDataOwned`, as data.rs:94-96 suggests), or
// `clone()` returns a usable copy. Today it panics at methods.rs:591 ("Failed to clone Plain
// storage"), so the test fails.
use std::alloc::Layout;
use std::ptr::NonNull;

use jix::dtype::Dtyped;
use jix::storage::{PlainBase, PlainDataOwned};
use jix::{Array, TypeDyn};

#[test]
fn clone_of_broadcast_owned_plain_does_not_panic() {
    let layout = Layout::from_size_align(4, 2).unwrap();
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    let owned = unsafe { PlainDataOwned::from_raw_parts(NonNull::new(ptr).unwrap(), layout) };
    let storage =
        unsafe { PlainBase::<_, TypeDyn>::new(owned, ptr, &[1u64 << 61, 2], &[0, 2], i16::DTYPE) };
    let storage = match storage {
        // A constructor that rejects overlapping elements for an owned, writable Plain is a fix.
        Err(e) => {
            println!("PlainBase::new rejected the storage: {e}");
            return;
        }
        Ok(s) => s,
    };
    let a = Array::from_storage(storage).into_typed::<i16>().unwrap();

    // The fallible path reports the problem as an Err.
    let to_plain = a.to_plain().map(|_| ()).map_err(|e| e.to_string());
    println!("to_plain = {to_plain:?}");
    assert!(to_plain.is_err());

    // The infallible path panics instead.
    let b = a.clone();
    assert_eq!(b.shape(), a.shape());
}
