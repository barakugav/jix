// Repro for K256 (run 2026-12-25-fixcheck-2): shape ops that add dims reset only Delta /
// DimPermute filters (codec/mod.rs:120-125), but a non-last ByteShuffle needs a block of < 8 dims
// (codec/filter.rs:180-185). A 7-dim compact array with [ByteShuffle, BitShuffle] gives a valid
// 8-dim view whose compact() / write_to fails with InvalidArgument. Each test asserts the correct
// behavior, so it fails while the bug exists.
use std::io::Cursor;

use jix::storage::{CompactParams, Filter};
use jix::{Array, ops::stack};
use ndarray::{ArrayD, IxDyn};

fn src(filters: &[Filter]) -> (ArrayD<u16>, jix::CompactArray<u16>) {
    let nd = ArrayD::from_shape_fn(IxDyn(&[2, 2, 2, 2, 2, 2, 3]), |ix| {
        ndarray::Dimension::as_array_view(&ix).iter().sum::<usize>() as u16 * 7
    });
    let params = CompactParams::new().filters(filters).unwrap();
    let a = Array::compact_ndarray_with(&nd, params).unwrap();
    (nd, a)
}

#[test]
fn compact_of_insert_dim_view() {
    let (nd, a) = src(&[Filter::ByteShuffle, Filter::BitShuffle]);
    let v = a.view().insert_dim(0);
    assert_eq!(v.to_ndarray::<IxDyn>().unwrap(), nd.clone().insert_axis(ndarray::Axis(0)));
    let c = v.compact().expect("compact() of a valid 8-dim view");
    assert_eq!(c.to_ndarray::<IxDyn>().unwrap(), nd.insert_axis(ndarray::Axis(0)));
}

#[test]
fn compact_with_default_params_of_reshape_view() {
    let (_, a) = src(&[Filter::ByteShuffle, Filter::ByteShuffle]);
    let v = a.view().reshape(&[2, 2, 2, 2, 2, 2, 3, 1]);
    v.compact_with(CompactParams::default())
        .expect("compact_with(default) of a valid 8-dim view");
}

#[test]
fn write_to_of_stack_view() {
    let (_, a) = src(&[Filter::ByteShuffle, Filter::BitShuffle]);
    let v = stack([a.view(), a.view()], 0);
    let mut buf = Cursor::new(Vec::new());
    v.write_to(&mut buf, CompactParams::default())
        .expect("write_to of a valid 8-dim view");
}
