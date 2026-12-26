//! K249: `8 * read_size.nitems(inner_itemsize).1` (jix/src/ops/sub_dtype.rs:124) overflows u64 when
//! the parent struct has itemsize 1 and the read size max is >= 2^61 bytes (ReadSize::new clamps
//! only to isize::MAX / 2 = 2^62 - 1). Debug builds panic with 'attempt to multiply with
//! overflow'; release wraps. Asserts the correct result, so it fails while the bug exists.
use jix::Array;
use jix::dtype::Dtyped;
use ndarray::{Ix1, array};

#[derive(Copy, Clone, Dtyped, Debug, PartialEq)]
#[repr(C)]
struct One {
    a: u8,
}

#[test]
fn field_of_one_byte_struct_with_huge_read_size() {
    let mut a = Array::compact_ndarray(&array![One { a: 1 }, One { a: 2 }, One { a: 3 }]).unwrap();
    a.read_params_mut().set_read_size((1 << 62, 1 << 62));
    // Reading the parent itself with this read size works.
    assert_eq!(a.view().to_ndarray::<Ix1>().unwrap().len(), 3);
    let f = a.dtype_sub_field::<u8>("a");
    assert_eq!(f.to_ndarray::<Ix1>().unwrap(), array![1u8, 2, 3]);
}

#[test]
fn field_of_one_byte_struct_read_size_just_below_2_61_works() {
    // Control: max = 2^61 - 1 keeps 8 * max below 2^64.
    let mut a = Array::compact_ndarray(&array![One { a: 1 }, One { a: 2 }, One { a: 3 }]).unwrap();
    a.read_params_mut().set_read_size(((1 << 61) - 1, (1 << 61) - 1));
    let f = a.dtype_sub_field::<u8>("a");
    assert_eq!(f.to_ndarray::<Ix1>().unwrap(), array![1u8, 2, 3]);
}

#[test]
fn field_of_one_byte_struct_read_size_exactly_2_61() {
    // Boundary: 8 * 2^61 = 2^64 already overflows (debug panic; release wraps to a threshold of 0,
    // so every read is tiled).
    let mut a = Array::compact_ndarray(&array![One { a: 1 }, One { a: 2 }, One { a: 3 }]).unwrap();
    a.read_params_mut().set_read_size((1 << 61, 1 << 61));
    let f = a.dtype_sub_field::<u8>("a");
    assert_eq!(f.to_ndarray::<Ix1>().unwrap(), array![1u8, 2, 3]);
}

#[test]
fn field_of_one_byte_struct_read_size_just_above_2_61() {
    // Release: 8 * (2^61 + 1) wraps to a threshold of 8, so a read of more than 8 elements is
    // tiled with a read size that covers it whole, and the tile recurses forever (stack overflow
    // abort). Debug: overflow panic.
    let mut a = Array::compact_ndarray(&ndarray::Array1::from_shape_fn(16, |i| One { a: i as u8 }))
        .unwrap();
    a.read_params_mut().set_read_size(((1 << 61) + 1, (1 << 61) + 1));
    let f = a.dtype_sub_field::<u8>("a");
    assert_eq!(f.to_ndarray::<Ix1>().unwrap(), ndarray::Array1::from_shape_fn(16, |i| i as u8));
}
