// `#[derive(Dtyped)]` tests the way a downstream crate uses it.
// This reach some edge cases that cant be used by tests that exists inside the jix crate itself.
//
// `jix` is renamed to `jix_core` here, so every struct needs `#[dtyped(crate = "::jix_core")]` to
// redirect the generated code away from the default `::jix`. The default path is covered by the
// doc tests in the `jix` crate, which compile as real downstream crates.

#![allow(dead_code)]

use jix_core::dtype::{Dtype, Dtyped};
use ndarray::Ix1;

// ---- #[repr(C)] structs with named fields ----

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(C)]
struct Pixel {
    r: u8,
    g: u8,
    b: u8,
}

#[test]
fn repr_c_named_fields() {
    let d = Pixel::DTYPE;
    assert_eq!(d.itemsize(), 3);
    assert_eq!(d.itemsize() as usize, size_of::<Pixel>());
    assert_eq!(d.alignment().as_usize(), align_of::<Pixel>());
    assert!(d.is_aligned());
    assert_eq!(d.shape(), &[]);

    let fields = d.fields().unwrap();
    assert_eq!(fields.len(), 3);
    assert_eq!(fields[0].name, "r");
    assert_eq!(fields[1].name, "g");
    assert_eq!(fields[2].name, "b");
    assert_eq!(
        fields.iter().map(|f| f.offset).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
}

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(C)]
struct Padded {
    a: u8,
    _pad: [u8; 7],
    b: f64,
}

#[test]
fn repr_c_explicit_padding_field() {
    let d = Padded::DTYPE;
    // Implicit padding is rejected, so the gap before `b` is filled by `_pad`.
    assert_eq!(d.itemsize(), 16);
    assert_eq!(d.itemsize() as usize, size_of::<Padded>());
    assert_eq!(d.alignment().as_usize(), 8);
    let fields = d.fields().unwrap();
    assert_eq!(fields[0].offset, 0);
    assert_eq!(fields[1].offset, 1);
    assert_eq!(fields[2].offset, 8);
}

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(C)]
struct RawIdent {
    r#type: u8,
}

#[test]
fn raw_ident_field() {
    assert_eq!(RawIdent::DTYPE.fields().unwrap()[0].name, "type");
}

// Names in the user's scope that the generated code used to pick up.
mod shadowed {
    #![allow(unused_macros, clippy::extra_unused_type_parameters)]
    use jix_core::dtype::Dtyped;

    const fn size_of<T>() -> usize {
        1
    }
    const fn align_of<T>() -> usize {
        1
    }
    macro_rules! assert {
        ($($t:tt)*) => {};
    }
    const BASE_OFFSET: usize = 3;
    #[allow(non_upper_case_globals)]
    const fields_size: usize = 0;

    #[derive(Copy, Clone, Dtyped)]
    #[dtyped(crate = "::jix_core")]
    #[repr(C)]
    pub struct Shadowed {
        a: u8,
        b: [u8; BASE_OFFSET],
        c: u32,
    }
}

#[test]
fn derive_is_hygienic() {
    let d = shadowed::Shadowed::DTYPE;
    assert_eq!(d.itemsize(), 8);
    assert_eq!(d.alignment().as_usize(), 4);
    let offsets = d
        .fields()
        .unwrap()
        .iter()
        .map(|f| f.offset)
        .collect::<Vec<_>>();
    assert_eq!(offsets, [0, 1, 4]);
}

// ---- packed structs ----

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(C, packed)]
struct PackedC {
    a: u8,
    b: u32,
}

#[test]
fn repr_packed_has_no_padding() {
    let d = PackedC::DTYPE;
    assert_eq!(d.itemsize(), 5);
    assert_eq!(d.itemsize() as usize, size_of::<PackedC>());
    assert_eq!(d.alignment().as_usize(), 1);
    assert!(!d.is_aligned());
    let fields = d.fields().unwrap();
    assert_eq!(fields[0].offset, 0);
    assert_eq!(fields[1].offset, 1);
}

// ---- #[repr(transparent)] newtypes ----

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(transparent)]
struct Meters(f32);

#[test]
fn repr_transparent_forwards_inner_dtype() {
    assert_eq!(Meters::DTYPE, f32::DTYPE);
    assert_eq!(Meters::DTYPE.itemsize() as usize, size_of::<Meters>());
    assert_eq!(Meters::DTYPE.scalar_kind(), f32::DTYPE.scalar_kind());
}

// ---- where clauses ----

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(transparent)]
struct Wrapper<T>(T)
where
    T: Copy;

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(C)]
struct WithWhere
where
    u32: Copy,
{
    a: u32,
}

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(C)]
struct Pair<T> {
    a: T,
    b: T,
}

#[test]
fn generic_named_fields() {
    let d = <Pair<u16> as Dtyped>::DTYPE;
    assert_eq!(d.itemsize(), 4);
    let fields = d.fields().unwrap();
    assert_eq!((fields[1].offset, &fields[1].dtype), (2, &u16::DTYPE));
}

#[test]
fn where_clause_is_kept() {
    assert_eq!(<Wrapper<f64> as Dtyped>::DTYPE, f64::DTYPE);
    assert_eq!(WithWhere::DTYPE.fields().unwrap()[0].dtype, u32::DTYPE);
}

// ---- zero-sized struct ----

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(C)]
struct Empty {}

#[test]
fn empty_struct_is_zero_sized() {
    let d = Empty::DTYPE;
    assert_eq!(d.itemsize(), 0);
    assert_eq!(d.itemsize() as usize, size_of::<Empty>());
    assert_eq!(d.fields().unwrap(), &[]);
    assert_eq!(d, Dtype::from_fields(vec![]).unwrap());
}

// ---- array fields ----

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(C)]
struct Vertex {
    pos: [f32; 3],
    id: u32,
}

#[test]
fn array_field() {
    let d = Vertex::DTYPE;
    assert_eq!(d.itemsize(), 16);
    assert_eq!(d.itemsize() as usize, size_of::<Vertex>());
    let fields = d.fields().unwrap();
    assert_eq!(fields[0].dtype, <[f32; 3] as Dtyped>::DTYPE);
    assert_eq!(fields[0].dtype.shape(), &[3]);
    assert_eq!(fields[1].offset, 12);
}

// ---- nested derived structs ----

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(C)]
struct Point {
    x: f32,
    y: f32,
}

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(C)]
struct Segment {
    start: Point,
    end: Point,
}

#[test]
fn nested_struct_field() {
    let d = Segment::DTYPE;
    assert_eq!(d.itemsize(), 16);
    assert_eq!(d.itemsize() as usize, size_of::<Segment>());
    let fields = d.fields().unwrap();
    assert_eq!(fields[0].dtype, Point::DTYPE);
    assert_eq!(fields[1].offset, 8);
}

// ---- generic transparent newtypes ----
//
// Only the transparent branch supports generics. The named-fields branch declares intermediate
// `const` items for the per-field offsets, and a nested const cannot name a type parameter of the
// item it sits in, so a generic `#[repr(C)]` struct does not compile.

#[derive(Copy, Clone, Dtyped)]
#[dtyped(crate = "::jix_core")]
#[repr(transparent)]
struct Tagged<T>(T);

#[test]
fn generic_transparent_newtype() {
    assert_eq!(<Tagged<u8> as Dtyped>::DTYPE, u8::DTYPE);
    assert_eq!(<Tagged<f64> as Dtyped>::DTYPE, f64::DTYPE);
    assert_eq!(<Tagged<Point> as Dtyped>::DTYPE, Point::DTYPE);
    assert_eq!(
        <Tagged<Point> as Dtyped>::DTYPE.itemsize() as usize,
        size_of::<Tagged<Point>>()
    );
}

// ---- the derived type actually works as an array element ----

#[test]
fn derived_struct_round_trips_through_an_array() {
    let pixels = ndarray::array![
        Pixel { r: 1, g: 2, b: 3 },
        Pixel { r: 4, g: 5, b: 6 },
        Pixel { r: 7, g: 8, b: 9 },
    ];
    let arr = jix_core::Array::compact_ndarray(&pixels).unwrap();
    assert_eq!(arr.dtype(), &Pixel::DTYPE);

    let out = arr.to_ndarray::<Ix1>().unwrap();
    assert_eq!(out.len(), 3);
    for (a, b) in out.iter().zip(pixels.iter()) {
        assert_eq!((a.r, a.g, a.b), (b.r, b.g, b.b));
    }
}

#[test]
fn derived_struct_field_can_be_read_as_a_sub_array() {
    let pixels = ndarray::array![Pixel { r: 1, g: 2, b: 3 }, Pixel { r: 4, g: 5, b: 6 }];
    let arr = jix_core::Array::compact_ndarray(&pixels).unwrap();
    let greens = arr.dtype_sub_field::<u8>("g").to_ndarray::<Ix1>().unwrap();
    assert_eq!(greens.as_slice().unwrap(), &[2, 5]);
}
