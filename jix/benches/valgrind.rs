//! Instruction-count benchmarks run under Valgrind by Gungraun, for the pr_report CI job.
//!
//! Counts are stable between runs, unlike wall-clock times, so a base and head run on the same
//! machine can be compared directly. Needs Linux, valgrind and `gungraun-runner` matching the
//! `gungraun` version in Cargo.toml.

mod common;

use std::hint::black_box;
use std::ops::Neg;

use gungraun::{library_benchmark, library_benchmark_group, main};
use jix::storage::CompactParams;
use jix::{Array, CompactArray, PlainArray};
use ndarray::Ix2;

use crate::common::{Profile, create_data};

const SHAPE: [u64; 2] = [256, 256];
const ITEM: [u64; 2] = [100, 100];

fn compact() -> CompactArray<i32> {
    let data = create_data::<i32>(Profile::Smooth, &SHAPE, 0x5cefcbc2fbd7e8c0);
    let params = CompactParams::new().block_shape(&[30, 30]).unwrap();
    Array::compact_ndarray_with(&data, params).unwrap()
}

fn plain() -> PlainArray<i32> {
    let data = create_data::<i32>(Profile::Smooth, &SHAPE, 0x5cefcbc2fbd7e8c0);
    Array::plain_ndarray(data).unwrap()
}

fn plain_pair() -> (PlainArray<i32>, PlainArray<i32>) {
    let a = create_data::<i32>(Profile::Smooth, &SHAPE, 0xcb06da9be056e350);
    let b = create_data::<i32>(Profile::Smooth, &SHAPE, 0x1eb06f0c81f140f3);
    (
        Array::plain_ndarray(a).unwrap(),
        Array::plain_ndarray(b).unwrap(),
    )
}

/// The calls made in the setup before the measured one, so the counts leave out one-time costs such
/// as the first touch of a thread local or a lazy static.
const WARMUP_CALLS: usize = 9;

/// Leaks the input, so the measured function only borrows it and its drop is not counted.
fn warm_up<T, R>(make: fn() -> T, op: fn(&T) -> R) -> &'static T {
    let input = Box::leak(Box::new(make()));
    for _ in 0..WARMUP_CALLS {
        black_box(op(black_box(input)));
    }
    input
}

/// A leaked input the measured function mutates. Gungraun reborrows a bare `&'static mut` input in
/// a closure, which fails to compile, but moves this one.
struct LeakedMut<T: 'static>(&'static mut T);

/// Like [`warm_up`], for an op that mutates its input.
fn warm_up_mut<T, R>(make: fn() -> T, op: fn(&mut T) -> R) -> LeakedMut<T> {
    let input = Box::leak(Box::new(make()));
    for _ in 0..WARMUP_CALLS {
        black_box(op(black_box(&mut *input)));
    }
    LeakedMut(input)
}

fn read_compact_item_op(a: &CompactArray<i32>) -> i32 {
    a.get(&ITEM).unwrap()
}

#[library_benchmark]
#[bench::default(args = (compact, read_compact_item_op), setup = warm_up)]
fn read_compact_item(input: &'static CompactArray<i32>) -> i32 {
    black_box(read_compact_item_op(input))
}

fn read_compact_full_op(a: &CompactArray<i32>) -> ndarray::Array2<i32> {
    a.to_ndarray::<Ix2>().unwrap()
}

#[library_benchmark]
#[bench::default(args = (compact, read_compact_full_op), setup = warm_up)]
fn read_compact_full(input: &'static CompactArray<i32>) -> ndarray::Array2<i32> {
    black_box(read_compact_full_op(input))
}

fn read_plain_item_op(a: &PlainArray<i32>) -> i32 {
    a.get(&ITEM).unwrap()
}

#[library_benchmark]
#[bench::default(args = (plain, read_plain_item_op), setup = warm_up)]
fn read_plain_item(input: &'static PlainArray<i32>) -> i32 {
    black_box(read_plain_item_op(input))
}

fn read_plain_full_op(a: &PlainArray<i32>) -> ndarray::Array2<i32> {
    a.to_ndarray::<Ix2>().unwrap()
}

#[library_benchmark]
#[bench::default(args = (plain, read_plain_full_op), setup = warm_up)]
fn read_plain_full(input: &'static PlainArray<i32>) -> ndarray::Array2<i32> {
    black_box(read_plain_full_op(input))
}

fn op1_neg_plain_item_op(a: &PlainArray<i32>) -> i32 {
    a.view().neg().get(&ITEM).unwrap()
}

#[library_benchmark]
#[bench::default(args = (plain, op1_neg_plain_item_op), setup = warm_up)]
fn op1_neg_plain_item(input: &'static PlainArray<i32>) -> i32 {
    black_box(op1_neg_plain_item_op(input))
}

fn op1_neg_plain_full_op(a: &PlainArray<i32>) -> ndarray::Array2<i32> {
    a.view().neg().to_ndarray::<Ix2>().unwrap()
}

#[library_benchmark]
#[bench::default(args = (plain, op1_neg_plain_full_op), setup = warm_up)]
fn op1_neg_plain_full(input: &'static PlainArray<i32>) -> ndarray::Array2<i32> {
    black_box(op1_neg_plain_full_op(input))
}

fn op2_add_plain_item_op((a, b): &(PlainArray<i32>, PlainArray<i32>)) -> i32 {
    (a.view() + b.view()).get(&ITEM).unwrap()
}

#[library_benchmark]
#[bench::default(args = (plain_pair, op2_add_plain_item_op), setup = warm_up)]
fn op2_add_plain_item(input: &'static (PlainArray<i32>, PlainArray<i32>)) -> i32 {
    black_box(op2_add_plain_item_op(input))
}

fn op2_add_plain_full_op((a, b): &(PlainArray<i32>, PlainArray<i32>)) -> ndarray::Array2<i32> {
    (a.view() + b.view()).to_ndarray::<Ix2>().unwrap()
}

#[library_benchmark]
#[bench::default(args = (plain_pair, op2_add_plain_full_op), setup = warm_up)]
fn op2_add_plain_full(input: &'static (PlainArray<i32>, PlainArray<i32>)) -> ndarray::Array2<i32> {
    black_box(op2_add_plain_full_op(input))
}

fn write_plain_item_op(a: &mut PlainArray<i32>) {
    a.set(&ITEM, 7).unwrap()
}

#[library_benchmark]
#[bench::default(args = (plain, write_plain_item_op), setup = warm_up_mut)]
fn write_plain_item(input: LeakedMut<PlainArray<i32>>) {
    write_plain_item_op(black_box(input.0))
}

library_benchmark_group!(
    name = core,
    benchmarks = [
        read_compact_item,
        read_compact_full,
        read_plain_item,
        read_plain_full,
        op1_neg_plain_item,
        op1_neg_plain_full,
        op2_add_plain_item,
        op2_add_plain_full,
        write_plain_item
    ]
);

main!(library_benchmark_groups = core);
