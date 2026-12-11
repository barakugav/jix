// Repro for bug-hunt run 2026-12-11-scan-129-9, finding K241.
//
// A reduction kernel whose State is zero-sized does not compile: the lane-count const block in
// `fold_one_cell_per_simd` (jix/src/ops/reduction/common.rs:872) divides by
// `size_of::<K::State>()` without the `max(.., 1)` guard that line 876 has. This file asserts
// the CORRECT behavior. While the bug exists it FAILS TO COMPILE (error[E0080]: attempt to divide
// `16_usize` / `32_usize` / `64_usize` by zero, once per SIMD level). With the guard added, it
// builds and both tests pass (checked in a scratch copy of the crate).
//
// cargo test --manifest-path jix/Cargo.toml --all-features --test repro_k241 -- --nocapture

use jix::Array;
use jix::dtype::Dtyped;
use ndarray::{Ix0, Ix1, array};

#[derive(Clone, Copy, Dtyped)]
#[repr(C)]
struct Num {
    v: u32,
}

/// A variance kernel that only needs the item count, so `State = ()`. Every method is safe and
/// valid for the public, unsealed `jix::scalar::Variance` trait.
impl jix::scalar::Variance for Num {
    type Output = f64;
    type State = ();
    fn init() {}
    fn update(_state: (), _item: Num) {}
    fn merge_states(_a: (), _b: ()) {}
    fn finalize(_state: (), _ddof: f64, nitems: u64, _sqrt: bool) -> f64 {
        nitems as f64
    }
}

#[test]
fn variance_with_zero_sized_state_compiles_and_counts_items() {
    let a = Array::compact_ndarray(&array![1u32, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    let v = a.transmute_elements::<Num>().var(0usize, 0.0);
    assert_eq!(v.to_ndarray::<Ix0>().unwrap()[[]], 8.0);
}

#[derive(Clone, Copy, Dtyped)]
#[repr(C)]
struct Empty {}

#[derive(Clone, Copy, Dtyped)]
#[repr(C)]
struct Num2 {
    v: u32,
}

/// A `Sum` whose output (and so its state) is a zero-sized `Dtyped` type. `ReductionOp::new`
/// rejects it at run time (`check_dtype_size_nonzero`, UnsupportedDtype); code that handles that
/// `Err` and reads the `Ok` case must still compile.
impl jix::scalar::Sum for Num2 {
    type Output = Empty;
    const IS_PRECISE: bool = true;
    fn init() -> Empty {
        Empty {}
    }
    fn empty() -> Empty {
        Empty {}
    }
    fn update(s: Empty, _item: Num2) -> Empty {
        s
    }
    fn merge_states(a: Empty, _b: Empty) -> Empty {
        a
    }
}

#[test]
fn sum_with_zero_sized_output_returns_err() {
    let a = Array::compact_ndarray(&array![1u32, 2, 3]).unwrap();
    let r = jix::ops::Sum::new(a.transmute_elements::<Num2>().into_storage(), 0usize);
    match r {
        Ok(r) => {
            // Reading the reduction monomorphizes the fold loop.
            let out = Array::from_storage(r).to_ndarray::<Ix1>();
            panic!("expected Err from Sum::new, got Ok (read: {:?})", out.map(|o| o.len()));
        }
        Err(e) => {
            eprintln!("Sum::new with a zero-sized output: Err({e})");
            assert_eq!(e.kind(), jix::error::ErrorKind::UnsupportedDtype);
        }
    }
}

// Scratch-only extra checks (with the guard applied): multi-cell layouts.
#[test]
fn variance_zero_sized_state_2d() {
    let nd = ndarray::Array2::from_shape_fn((3, 5), |(i, j)| (i * 5 + j) as u32);
    let a = Array::compact_ndarray(&nd).unwrap();
    let v0 = a.view().transmute_elements::<Num>().var(0usize, 0.0);
    assert_eq!(v0.to_ndarray::<Ix1>().unwrap(), ndarray::Array1::from_elem(5, 3.0));
    let v1 = a.view().transmute_elements::<Num>().var(1usize, 0.0);
    assert_eq!(v1.to_ndarray::<Ix1>().unwrap(), ndarray::Array1::from_elem(3, 5.0));
    let v01 = a.view().transmute_elements::<Num>().var((0, 1), 0.0);
    assert_eq!(v01.to_ndarray::<Ix0>().unwrap()[[]], 15.0);
    let s1 = a.view().transmute_elements::<Num>().permute_dims(&[1, 0]).std(1usize, 0.0);
    assert_eq!(s1.to_ndarray::<Ix1>().unwrap(), ndarray::Array1::from_elem(5, 3.0));
    let big = Array::compact_fn(&[3, 200_000], |i| i[1] as u32).unwrap();
    let vb = big.transmute_elements::<Num>().var(1usize, 0.0);
    assert_eq!(vb.to_ndarray::<Ix1>().unwrap(), ndarray::Array1::from_elem(3, 200_000.0));
}
