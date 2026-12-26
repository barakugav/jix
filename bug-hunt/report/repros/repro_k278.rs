// Repro for K278 (run 2026-12-25-scan-135-3), a new trigger of K256 (jix/src/codec/mod.rs:120).
//
// Shape ops that change the dims reset only Delta / DimPermute filters
// (`CodecParams::update_filters_on_shape_op`), but every non-last ByteShuffle adds a leading
// bytes dim and `compute_filters_input_layout` (codec/filter.rs:179-185) rejects a non-last
// ByteShuffle whose input already has 8 dims. A chain of k leading non-last ByteShuffles is thus
// valid only on a block of n dims with n + k - 1 < 8. K256 covers k = 1 (8-dim views). Here:
// k = 3 fails on 6-dim views of a valid 5-dim array, k = 2 on 7-dim views of a valid 6-dim array.
// The views read correctly; compact() / compact_with(default) / write_to(.., default) inherit the
// chain and fail with InvalidArgument. Each test asserts the correct behavior (success with the
// right values), so it fails while the bug exists.
use std::io::Cursor;

use jix::storage::{CompactParams, Filter};
use jix::{Array, ops::stack};
use ndarray::{ArrayD, Axis, IxDyn};

const BS: Filter = Filter::ByteShuffle;
const BIT: Filter = Filter::BitShuffle;

fn src(shape: &[usize], filters: &[Filter]) -> (ArrayD<u16>, jix::CompactArray<u16>) {
    let nd = ArrayD::from_shape_fn(IxDyn(shape), |ix| {
        ndarray::Dimension::as_array_view(&ix)
            .iter()
            .enumerate()
            .map(|(i, &x)| (x * (i + 3)) as u16)
            .sum::<u16>()
    });
    let params = CompactParams::new().filters(filters).unwrap();
    let a = Array::compact_ndarray_with(&nd, params).unwrap();
    // The source itself compacts and round-trips with the inherited chain.
    let c = a.view().compact().expect("compact() of the valid source");
    assert_eq!(c.to_ndarray::<IxDyn>().unwrap(), nd);
    (nd, a)
}

// k = 3: [BS, BS, BS, BIT] on a 5-dim array, 6-dim insert_dim view.
#[test]
fn k3_compact_of_6dim_insert_dim_view() {
    let (nd, a) = src(&[2, 2, 2, 2, 3], &[BS, BS, BS, BIT]);
    let v = a.view().insert_dim(0);
    let expected = nd.insert_axis(Axis(0));
    assert_eq!(v.to_ndarray::<IxDyn>().unwrap(), expected, "the view reads correctly");
    let c = v.compact().expect("compact() of a valid 6-dim view");
    assert_eq!(c.to_ndarray::<IxDyn>().unwrap(), expected);
}

// k = 3: 6-dim reshape view, compact_with(default params).
#[test]
fn k3_compact_with_default_of_6dim_reshape_view() {
    let (nd, a) = src(&[2, 2, 2, 2, 3], &[BS, BS, BS, BIT]);
    let v = a.view().reshape(&[1, 2, 2, 2, 2, 3]);
    let expected = nd.insert_axis(Axis(0));
    let c = v
        .compact_with(CompactParams::default())
        .expect("compact_with(default) of a valid 6-dim view");
    assert_eq!(c.to_ndarray::<IxDyn>().unwrap(), expected);
}

// k = 3: 6-dim stack view, write_to(.., default params), read back.
#[test]
fn k3_write_to_of_6dim_stack_view() {
    let (_, a) = src(&[2, 2, 2, 2, 3], &[BS, BS, BS, BIT]);
    let v = stack([a.view(), a.view()], 3);
    let mut buf = Cursor::new(Vec::new());
    v.write_to(&mut buf, CompactParams::default())
        .expect("write_to of a valid 6-dim view");
}

// k = 2: [BS, BS, BIT] on a 6-dim array, 7-dim insert_dim view.
#[test]
fn k2_compact_of_7dim_insert_dim_view() {
    let (nd, a) = src(&[2, 2, 2, 2, 2, 3], &[BS, BS, BIT]);
    let v = a.view().insert_dim(2);
    let expected = nd.insert_axis(Axis(2));
    assert_eq!(v.to_ndarray::<IxDyn>().unwrap(), expected, "the view reads correctly");
    let c = v.compact().expect("compact() of a valid 7-dim view");
    assert_eq!(c.to_ndarray::<IxDyn>().unwrap(), expected);
}
