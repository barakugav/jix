// K212: a new compact array's read size depends on how it was built. `CompactParams::tune` floors
// the read size at one block only when no read params were inherited, so
// `compact_ndarray_with(nd, p)` (tunes first) and `plain_ndarray_view(nd).compact_with(p)`
// (inherits the plain source's unraised default) give different read sizes, and with them
// different f32 sums of lazy views. Asserts the CORRECT behavior, so it fails while the bug exists.
use jix::Array;
use jix::storage::{CompactParams, ReadParams};
use ndarray::{Array2, Ix0};

const NCOLS: usize = 64;

/// Rows per block such that one f32 block is larger than this host's default read-size min
/// (at least 1 MiB, as in the report).
fn block_rows() -> usize {
    let (min, _) = ReadParams::default().read_size();
    let bytes = (2 * min).next_power_of_two().max(1 << 20);
    bytes as usize / (NCOLS * 4)
}

fn data(seed: u64, nrows: usize) -> Array2<f32> {
    let mut st = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    Array2::from_shape_fn((nrows, NCOLS), |_| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        ((st >> 11) as f64 / (1u64 << 53) as f64 * 2000.0 - 1000.0) as f32
    })
}

fn params() -> CompactParams {
    CompactParams::new()
        .block_shape(&[block_rows() as u32, NCOLS as u32])
        .unwrap()
}

#[test]
fn compact_ndarray_with_and_plain_compact_with_agree_on_read_size() {
    let nd = data(1, 4 * block_rows());
    let a = Array::compact_ndarray_with(&nd, params()).unwrap();
    let b = Array::plain_ndarray_view(nd.view())
        .unwrap()
        .compact_with(params())
        .unwrap();
    println!(
        "default {:?}; block bytes {}; compact_ndarray_with {:?}; plain.compact_with {:?}",
        ReadParams::default().read_size(),
        block_rows() * NCOLS * 4,
        a.read_params().read_size(),
        b.read_params().read_size(),
    );
    assert_eq!(
        a.read_params().read_size(),
        b.read_params().read_size(),
        "same data and params, different read size"
    );
}

#[test]
fn compact_ndarray_with_and_plain_compact_with_agree_on_f32_sums() {
    let nrows = 16 * block_rows();
    let mut diffs = vec![];
    for seed in 1..8 {
        let nd = data(seed, nrows);
        let a = Array::compact_ndarray_with(&nd, params()).unwrap();
        let b = Array::plain_ndarray_view(nd.view())
            .unwrap()
            .compact_with(params())
            .unwrap();
        let sa = a.view().slice((.., 0..8)).sum((0, 1));
        let sa = sa.to_ndarray::<Ix0>().unwrap()[[]];
        let sb = b.view().slice((.., 0..8)).sum((0, 1));
        let sb = sb.to_ndarray::<Ix0>().unwrap()[[]];
        println!("seed {seed}: compact_ndarray_with sum {sa:?}, plain.compact_with sum {sb:?}");
        if sa.to_bits() != sb.to_bits() {
            diffs.push((seed, sa, sb));
        }
    }
    assert!(
        diffs.is_empty(),
        "same data and params, different f32 sums: {diffs:?}"
    );
}

/// The same root cause slows lazy reads: each read tile (read_size.max) inside a block decodes
/// the whole block. Prints timings; asserts the two paths are within 3x of each other.
#[test]
fn compact_ndarray_with_and_plain_compact_with_read_at_similar_speed() {
    let rows = 2048;
    let cols = 2048; // 16 MiB f32 block, one block
    let nd = data(1, rows);
    let nd = Array2::from_shape_fn((rows, cols), |(i, j)| nd[[i, j % NCOLS]] + j as f32);
    let p = || CompactParams::new().block_shape(&[rows as u32, cols as u32]).unwrap();
    let a = Array::compact_ndarray_with(&nd, p()).unwrap();
    let b = Array::plain_ndarray_view(nd.view()).unwrap().compact_with(p()).unwrap();
    let time = |x: &Array<jix::storage::Compact<f32>>| {
        let t = std::time::Instant::now();
        let r = (x.view() + 1.0f32).to_ndarray::<ndarray::Ix2>().unwrap();
        (t.elapsed(), r[[0, 0]])
    };
    let (ta, _) = time(&a);
    let (tb, _) = time(&b);
    println!(
        "compact_ndarray_with {:?} read in {ta:?}; plain.compact_with {:?} read in {tb:?}",
        a.read_params().read_size(),
        b.read_params().read_size()
    );
    assert!(tb < 3 * ta && ta < 3 * tb, "{ta:?} vs {tb:?}");
}
