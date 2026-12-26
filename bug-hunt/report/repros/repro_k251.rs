//! K251 (run 2026-12-25-fixcheck-1): since e8989fa (#132) `compact_ndarray_with` no longer calls
//! `tune` before `compact_with`, so it inherits the Plain source's read size
//! (`ReadParams::default_for_block_size(L1)`, params.rs:777-792 via inherit_unset_from_spec,
//! params.rs:384-385) and loses tune's one-block floor (params.rs:519-523).
//! `compact_ndarray_ptr` ("Same as compact_ndarray_with but takes a raw pointer",
//! construct.rs:144) and `compact_fn_with` (construct.rs:290) still tune first and keep the floor.
//! So for the same data and params the constructors give different read sizes, and through the
//! read size different f32 reduction results (the K150 mechanism) and lazy-read speed (K212).
//!
//! The tests assert the CORRECT behavior (the constructors agree), so they fail while the bug
//! exists.
use std::time::Instant;

use jix::Array;
use jix::dtype::Dtyped;
use jix::storage::{CompactParams, ReadParams};
use ndarray::{Array2, Ix0, Ix2};

const NCOLS: usize = 64;

/// Rows per block, so that one block is larger than the default read size min of this host.
fn block_rows() -> usize {
    let (min, _) = ReadParams::default().read_size();
    let bytes = (2 * min).next_power_of_two().max(1 << 20);
    bytes as usize / (NCOLS * 4)
}

fn params() -> CompactParams {
    CompactParams::new()
        .block_shape(&[block_rows() as u32, NCOLS as u32])
        .unwrap()
}

fn data(seed: u64, nrows: usize) -> Array2<f32> {
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    Array2::from_shape_fn((nrows, NCOLS), |_| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        ((st >> 11) as f64 / (1u64 << 53) as f64 * 2000.0 - 1000.0) as f32
    })
}

fn via_ptr(nd: &Array2<f32>, params: CompactParams) -> jix::CompactArray<f32> {
    let shape: Vec<u64> = nd.shape().iter().map(|&s| s as u64).collect();
    let strides: Vec<usize> = nd.strides().iter().map(|&s| s as usize * 4).collect();
    // SAFETY: `nd` is a live, standard-layout ndarray of f32 with these shape and byte strides.
    unsafe { Array::compact_ndarray_ptr(nd.as_ptr().cast(), &shape, &strides, f32::DTYPE, params) }
        .unwrap()
        .into_typed::<f32>()
        .unwrap()
}

#[test]
fn constructors_agree_on_read_size() {
    let nd = data(1, 4 * block_rows());
    let with = Array::compact_ndarray_with(&nd, params()).unwrap();
    let ptr = via_ptr(&nd, params());
    let nrows = nd.shape()[0] as u64;
    let fun = Array::compact_fn_with(&[nrows, NCOLS as u64], params(), |i| {
        nd[[i[0] as usize, i[1] as usize]]
    })
    .unwrap();
    println!("ReadParams::default()  {:?}", ReadParams::default().read_size());
    println!("block bytes            {}", block_rows() * NCOLS * 4);
    println!("compact_ndarray_with   {:?}", with.read_params().read_size());
    println!("compact_ndarray_ptr    {:?}", ptr.read_params().read_size());
    println!("compact_fn_with        {:?}", fun.read_params().read_size());
    assert_eq!(
        with.read_params().read_size(),
        ptr.read_params().read_size(),
        "compact_ndarray_with and compact_ndarray_ptr (documented as the same) disagree on the \
         read size"
    );
    assert_eq!(
        with.read_params().read_size(),
        fun.read_params().read_size(),
        "compact_ndarray_with and compact_fn_with disagree on the read size"
    );
}

#[test]
fn constructors_agree_on_f32_sums() {
    let nrows = 16 * block_rows();
    let mut diffs = vec![];
    for seed in 1..8 {
        let nd = data(seed, nrows);
        let with = Array::compact_ndarray_with(&nd, params()).unwrap();
        let ptr = via_ptr(&nd, params());
        let s_with = with.slice((.., 0..8)).sum((0, 1)).to_ndarray::<Ix0>().unwrap()[[]];
        let s_ptr = ptr.slice((.., 0..8)).sum((0, 1)).to_ndarray::<Ix0>().unwrap()[[]];
        println!("seed {seed}: compact_ndarray_with {s_with:?}, compact_ndarray_ptr {s_ptr:?}");
        if s_with.to_bits() != s_ptr.to_bits() {
            diffs.push((seed, s_with, s_ptr));
        }
    }
    assert!(
        diffs.is_empty(),
        "the same data and params give different f32 sums by constructor: {diffs:?}"
    );
}

/// Informational: K212's quadratic re-decode now also hits compact_ndarray_with. Asserts only the
/// values (timing is printed, not asserted).
#[test]
fn lazy_read_speed_print() {
    let nd = Array2::<f32>::from_shape_fn((1024, 4096), |(i, j)| (i * 4096 + j) as f32);
    let p = CompactParams::new().block_shape(&[1024, 4096]).unwrap();
    let with = Array::compact_ndarray_with(&nd, p.clone()).unwrap();
    let ptr = via_ptr(&nd, p);
    let t = Instant::now();
    let r_with = (with.view() + 1.0f32).to_ndarray::<Ix2>().unwrap();
    let t_with = t.elapsed();
    let t = Instant::now();
    let r_ptr = (ptr.view() + 1.0f32).to_ndarray::<Ix2>().unwrap();
    let t_ptr = t.elapsed();
    assert_eq!(r_with, r_ptr);
    println!(
        "16 MiB block, (a + 1): compact_ndarray_with {:?} in {t_with:?}; \
         compact_ndarray_ptr {:?} in {t_ptr:?}",
        with.read_params().read_size(),
        ptr.read_params().read_size()
    );
}

/// Supporting check for the fix sketch (passes today): since #132 `tune` defaults block_size to
/// the L1 size also for a fixed block shape, so tuning first (compact_ndarray_ptr) no longer
/// passes a different block_size target on than inheriting from the Plain spec
/// (compact_ndarray_with): a later compaction of a broadcast of either gets the same blocks. So
/// re-adding the early tune to compact_ndarray_with would not bring K213 back.
#[test]
fn tuning_first_no_longer_changes_block_size_target() {
    let nd = Array2::<f32>::from_shape_fn((1, 64), |(_, j)| j as f32);
    let p = CompactParams::new().block_shape(&[1, 64]).unwrap();
    let with = Array::compact_ndarray_with(&nd, p.clone()).unwrap();
    let ptr = via_ptr(&nd, p);
    let bw = with.broadcast(&[4096, 64]).compact().unwrap();
    let bp = ptr.broadcast(&[4096, 64]).compact().unwrap();
    println!(
        "broadcast compact block shapes: from compact_ndarray_with {:?}, from compact_ndarray_ptr {:?}",
        bw.block_shape(),
        bp.block_shape()
    );
    assert_eq!(bw.block_shape(), bp.block_shape());
}
