//! K232: Dtype::from_fields sorts its fields by offset, but a zero-sized field that shares its
//! offset with a non-zero-sized field is accepted only when it comes first in the input. The
//! layout (no gap, no overlap) is the same in both orders, so both should give the same dtype.
//! Asserts the correct behavior: fails while the bug exists.
use jix::dtype::{Dtype, Dtyped};

fn empty() -> Dtype {
    Dtype::from_fields(vec![]).unwrap()
}

#[test]
fn zero_sized_field_first_and_second_agree() {
    let z_first = Dtype::from_fields(vec![
        ("z".to_string(), 0, empty()),
        ("a".to_string(), 0, i32::DTYPE),
    ])
    .unwrap();
    assert_eq!(z_first.itemsize(), 4);

    let a_first = Dtype::from_fields(vec![
        ("a".to_string(), 0, i32::DTYPE),
        ("z".to_string(), 0, empty()),
    ]);
    match &a_first {
        Ok(d) => println!("a_first: Ok, itemsize {}", d.itemsize()),
        Err(e) => println!("a_first: Err({e})"),
    }
    let a_first = a_first.unwrap();
    assert_eq!(a_first.itemsize(), 4);
    assert_eq!(a_first, z_first);
}

#[test]
fn zero_sized_field_listed_after_its_neighbour() {
    // Same layout as `struct { a: i32, z: Empty, b: i32 }` (what the derive produces: z@4, b@4),
    // listed in a different order.
    let in_layout_order = Dtype::from_fields(vec![
        ("a".to_string(), 0, i32::DTYPE),
        ("z".to_string(), 4, empty()),
        ("b".to_string(), 4, i32::DTYPE),
    ])
    .unwrap();
    assert_eq!(in_layout_order.itemsize(), 8);

    let shuffled = Dtype::from_fields(vec![
        ("a".to_string(), 0, i32::DTYPE),
        ("b".to_string(), 4, i32::DTYPE),
        ("z".to_string(), 4, empty()),
    ]);
    match &shuffled {
        Ok(d) => println!("shuffled: Ok, itemsize {}", d.itemsize()),
        Err(e) => println!("shuffled: Err({e})"),
    }
    let shuffled = shuffled.unwrap();
    assert_eq!(shuffled.itemsize(), 8);
    assert_eq!(shuffled, in_layout_order);
}
