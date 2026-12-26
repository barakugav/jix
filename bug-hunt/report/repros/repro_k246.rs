//! K246 (run 2026-12-25-fixcheck-1): `Array::compact_ndarray_ptr`'s Safety section still demands
//! the whole strided span (gap bytes included) in one allocation and unwritten, while
//! `plain_ndarray_ptr`, which it forwards to, was reworded by #133 (K111 / K202 fix) to an
//! element-only contract.
//!
//! - `compact_from_a_view_whose_gaps_another_thread_writes` shows the code needs only the
//!   element-only contract: it compacts the left half of a `split_at` while another thread writes
//!   the right half, whose elements are the left half's gap bytes. It passes, and is the test to
//!   run under Miri (Tree Borrows) to show no UB.
//! - `compact_ndarray_ptr_safety_matches_plain_ndarray_ptr` asserts the docs agree. It FAILS while
//!   the doc drift exists and passes once the Safety section is reworded.

use jix::Array;
use jix::dtype::Dtyped;
use jix::storage::{Compact, CompactParams};
use jix::TypeDyn;
use ndarray::{Array2, Axis, array};

#[test]
fn compact_from_a_view_whose_gaps_another_thread_writes() {
    // Row-major 2x4 i32: the left half [.., 0..2] spans bytes [0, 24), which holds the right
    // half's elements at [8, 16).
    let mut nd = Array2::<i32>::from_shape_fn((2, 4), |(i, j)| (i * 4 + j) as i32);
    let (left, mut right) = nd.view_mut().split_at(Axis(1), 2);
    let ptr = left.as_ptr().cast::<u8>();
    let strides: Vec<usize> = left.strides().iter().map(|&s| s as usize * 4).collect();
    let compacted = std::thread::scope(|scope| {
        scope.spawn(move || right.fill(-1));
        // SAFETY (element-only, as plain_ndarray_ptr states it): the elements of `left` lie in
        // `nd`'s allocation and nothing writes them during the call. The gap bytes between them
        // (the right half) ARE written concurrently, which the current compact_ndarray_ptr doc
        // forbids but the code does not need.
        unsafe {
            Array::<Compact<TypeDyn>>::compact_ndarray_ptr(
                ptr,
                &[2, 2],
                &strides,
                i32::DTYPE,
                CompactParams::default(),
            )
        }
        .unwrap()
    });
    let got = compacted.into_typed::<i32>().unwrap().to_ndarray().unwrap();
    assert_eq!(got, array![[0, 1], [4, 5]]);
    assert_eq!(nd, array![[0, 1, -1, -1], [4, 5, -1, -1]]);
}

/// Returns the `# Safety` section of the doc comment right before `pub unsafe fn <name>(`.
fn safety_doc(src: &str, name: &str) -> String {
    let at = src.find(&format!("pub unsafe fn {name}(")).expect("function not found");
    let doc: Vec<&str> = src[..at]
        .lines()
        .rev()
        .skip(1) // the partial line holding `pub unsafe fn`'s indentation
        .take_while(|l| l.trim_start().starts_with("///"))
        .collect();
    let doc: Vec<&str> = doc.into_iter().rev().map(|l| l.trim_start()).collect();
    let start = doc.iter().position(|l| *l == "/// # Safety").expect("no Safety section");
    doc[start..].join("\n")
}

#[test]
fn compact_ndarray_ptr_safety_matches_plain_ndarray_ptr() {
    let compact = safety_doc(include_str!("../src/array/construct.rs"), "compact_ndarray_ptr");
    let plain = safety_doc(include_str!("../src/storage/plain/construct.rs"), "plain_ndarray_ptr");
    println!("compact_ndarray_ptr:\n{compact}\n\nplain_ndarray_ptr:\n{plain}");
    // The function it forwards to states the element-only contract (#133)...
    assert!(plain.contains("All elements lie in one allocation"));
    assert!(!plain.contains("gaps between elements included"));
    // ...so compact_ndarray_ptr, which only calls plain_ndarray_ptr then compacts, should too.
    assert!(
        !compact.contains("gaps"),
        "compact_ndarray_ptr's Safety still requires the whole strided span (gap bytes included) \
         to be in one allocation and unwritten, stricter than plain_ndarray_ptr's element-only \
         contract it forwards to"
    );
}
