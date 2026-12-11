// Repro for K236 (run 2026-12-11-scan-129-6): #[derive(Dtyped)] builds DTYPE with
// new_struct_borrowed_unchecked and never checks the struct nesting limit that Dtype::new_struct
// enforces (DTYPE_NESTING_MAX = 32), although the Dtyped Safety section requires "a dtype that
// Dtype::new_struct / Dtype::set_shape accept". Derived dtypes can also share sub-dtypes, so with
// zero-sized leaves every recursive Dtype walk (eq, nesting_depth, Debug, to_proto) is
// exponential in the number of type definitions.
//
// The tests assert the CORRECT behavior, so they fail while the bug exists. NOTE: if the fix
// rejects deep derives at compile time, `N33` below stops compiling and the first test must be
// dropped (that compile error is then the regression test).

use std::io::Cursor;
use std::time::{Duration, Instant};

use jix::Array;
use jix::dtype::{Dtype, Dtyped};
use jix::storage::CompactParams;

macro_rules! chain {
    ($prev:ident) => {};
    ($prev:ident, $name:ident $(, $rest:ident)*) => {
        #[derive(Copy, Clone, Dtyped)]
        #[repr(C)]
        #[allow(dead_code)]
        struct $name {
            x: $prev,
        }
        chain!($name $(, $rest)*);
    };
}

#[derive(Copy, Clone, Dtyped)]
#[repr(C)]
struct N0 {
    v: u8,
}
// N33 is N0 wrapped in 33 single-field structs: nesting depth 34.
chain!(
    N0, N1, N2, N3, N4, N5, N6, N7, N8, N9, N10, N11, N12, N13, N14, N15, N16, N17, N18, N19, N20,
    N21, N22, N23, N24, N25, N26, N27, N28, N29, N30, N31, N32, N33
);

macro_rules! doubling {
    ($prev:ident) => {};
    ($prev:ident, $name:ident $(, $rest:ident)*) => {
        #[derive(Copy, Clone, Dtyped)]
        #[repr(C)]
        #[allow(dead_code)]
        struct $name {
            a: $prev,
            b: $prev,
        }
        doubling!($name $(, $rest)*);
    };
}

#[derive(Copy, Clone, Dtyped)]
#[repr(C)]
struct Z0 {}
// Zk has two fields of type Z(k-1): 2^k field paths, all zero-sized, 2k + 1 distinct dtypes.
doubling!(
    Z0, Z1, Z2, Z3, Z4, Z5, Z6, Z7, Z8, Z9, Z10, Z11, Z12, Z13, Z14, Z15, Z16, Z17, Z18, Z19, Z20,
    Z21, Z22
);

#[derive(Copy, Clone, Dtyped)]
#[repr(C)]
#[allow(dead_code)]
struct Top {
    v: u8,
    z: Z22,
}

/// Dtyped Safety (jix/src/dtype.rs:1212): the dtype must be one that Dtype::new_struct accepts.
/// Rebuild N33::DTYPE through the checked constructor and write an array of N33.
#[test]
fn derived_dtype_is_accepted_by_new_struct() {
    let d = N33::DTYPE;
    let fields = d.fields().unwrap();
    let rebuilt = Dtype::new_struct(
        fields
            .iter()
            .map(|f| (f.name.to_string(), f.offset, f.dtype.clone())),
        d.shape(),
        d.itemsize(),
        d.alignment(),
    );
    let rebuilt_msg = rebuilt.as_ref().map(|_| ()).map_err(|e| e.message().to_string());
    println!("new_struct of N33's own layout: {rebuilt_msg:?}");

    let v: N33 = unsafe { std::mem::transmute::<u8, N33>(7) };
    let a = Array::compact_ndarray(&ndarray::array![v, v]).unwrap();
    let mut buf = Cursor::new(Vec::new());
    let w = a.write_to(&mut buf, CompactParams::default());
    let w_msg = w.as_ref().map(|_| ()).map_err(|e| e.message().to_string());
    println!("write_to of an Array<Compact<N33>>: {w_msg:?}");

    assert!(
        rebuilt.is_ok(),
        "derived N33::DTYPE is rejected by Dtype::new_struct: {rebuilt_msg:?}"
    );
    assert!(w.is_ok(), "write_to of a derived Dtyped type fails: {w_msg:?}");
}

/// A 1-byte element type whose dtype has 2 * 22 + 2 distinct nodes: comparing it with itself (the
/// check_dtype gate of into_typed) should not walk 2^22 field paths.
#[test]
fn derived_zst_dag_dtype_eq_is_cheap() {
    let a = std::hint::black_box(Top::DTYPE);
    let b = std::hint::black_box(Top::DTYPE);
    let t = Instant::now();
    let eq = std::hint::black_box(&a) == std::hint::black_box(&b);
    let eq_time = t.elapsed();
    println!("Top: itemsize {}, Top::DTYPE == Top::DTYPE -> {eq} in {eq_time:?}", a.itemsize());

    // The same cost on a public gate: into_typed compares the stored dtype with Top::DTYPE.
    let v: Top = unsafe { std::mem::transmute::<u8, Top>(1) };
    let arr = Array::compact_ndarray(&ndarray::array![v]).unwrap().into_typed_dyn();
    let t = Instant::now();
    let typed = arr.into_typed::<Top>();
    let into_typed_time = t.elapsed();
    println!("into_typed::<Top>() -> ok={} in {into_typed_time:?}", typed.is_ok());

    assert!(eq);
    assert!(
        eq_time < Duration::from_millis(5),
        "Dtype eq of a 1-byte derived dtype took {eq_time:?}"
    );
    assert!(
        into_typed_time < Duration::from_millis(5),
        "into_typed of a 1-byte derived dtype took {into_typed_time:?}"
    );
}
