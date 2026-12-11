// K208: Plain write_data_fn writes through destination strides whose elements overlap.
//
// `PlainBase::new` allows a `PlainDataMut` owner (here `PlainDataViewMut`) with 0 or overlapping
// strides (its Safety section does not forbid it, and `as_ndarray_mut` documents and rejects such
// arrays). `plain/write.rs` wraps those strides in `StridedBuf::from_slice_mut`, whose contract
// forbids two indices mapping to the same byte, and copies into them in NdIterUnordered order.
//
// This test asserts the CORRECT (consistent) behavior: a write into a destination whose elements
// may overlap is rejected with InvalidArgument, like `as_ndarray_mut` and push-mode
// `check_out_buf` reject the same strides. It fails while the bug exists.

use jix::dtype::Dtyped;
use jix::error::ErrorKind;
use jix::storage::{PlainBase, PlainDataViewMut};
use jix::{Array, TypeDyn};
use ndarray::{Ix2, array};

#[test]
fn write_into_overlapping_plain_destination_is_rejected() {
    // (shape, byte strides) of i32 elements over a 6-element buffer
    let cases: [([u64; 2], [usize; 2]); 3] = [
        ([3, 2], [4, 8]), // (2,0) and (0,1) share byte offset 8
        ([3, 2], [0, 4]), // broadcast dim 0
        ([2, 3], [8, 4]), // rows overlap by one element
    ];
    let src = array![[1i32, 2], [3, 4], [5, 6]];
    let mut failures = Vec::new();
    for (shape, strides) in cases {
        let mut data = [0i32; 6];
        let ptr = data.as_mut_ptr().cast::<u8>();
        // SAFETY: `data` outlives `a`, is valid to read and write over the whole strided span,
        // and is accessed only through `a` while it lives. PlainBase::new does not forbid
        // overlapping elements for a PlainDataMut owner.
        let storage = unsafe {
            PlainBase::<_, TypeDyn>::new(PlainDataViewMut::new(), ptr, &shape, &strides, i32::DTYPE)
        }
        .unwrap();
        let mut a = Array::from_storage(storage).into_typed::<i32>().unwrap();

        let mut_view_err = a.as_ndarray_mut::<Ix2>().map(|_| ()).unwrap_err();
        let value = if shape == [3, 2] {
            src.clone()
        } else {
            src.t().to_owned()
        };
        let res = a.assign_ndarray(&[0, 0], &value);
        drop(a);
        println!(
            "shape {shape:?} strides {strides:?}: as_ndarray_mut -> Err({:?}), assign_ndarray -> {:?}, data = {data:?}",
            mut_view_err.kind(),
            res.as_ref().map_err(|e| e.kind()),
        );
        match res {
            Err(e) if e.kind() == ErrorKind::InvalidArgument => {}
            other => failures.push(format!(
                "shape {shape:?} strides {strides:?}: expected Err(InvalidArgument) like \
                 as_ndarray_mut, got {:?}, data = {data:?}",
                other.map_err(|e| e.kind())
            )),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn write_into_disjoint_plain_destination_still_works() {
    // Control: rows that touch but do not overlap are a valid destination.
    let mut data = [0i32; 6];
    let ptr = data.as_mut_ptr().cast::<u8>();
    // SAFETY: as above, and the elements are disjoint.
    let storage = unsafe {
        PlainBase::<_, TypeDyn>::new(PlainDataViewMut::new(), ptr, &[2, 2], &[8, 4], i32::DTYPE)
    }
    .unwrap();
    let mut a = Array::from_storage(storage).into_typed::<i32>().unwrap();
    a.assign_ndarray(&[0, 0], &array![[1i32, 2], [3, 4]]).unwrap();
    drop(a);
    assert_eq!(data, [1, 2, 3, 4, 0, 0]);
}
