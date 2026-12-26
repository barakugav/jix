//! K276 (run 2026-12-25-scan-135-3): `Dtype::new_struct_borrowed_unchecked` is a `pub const unsafe
//! fn` with no `# Safety` section. Nothing states which (fields, itemsize, alignment, is_aligned)
//! it may be given, yet the rest of the crate assumes every struct `Dtype` satisfies what
//! `Dtype::new_struct` checks (fields tile the element, no zero-sized field, unique names, ...).
//!
//! The dtype does not have to come from a `Dtyped` impl (whose trait Safety text would cover it):
//! the safe `transmute_elements_dyn` takes any runtime `Dtype`. Here a struct dtype whose only
//! field lies past the end of the 4-byte element is relabelled onto a plain `u32` array, and
//! `dtype_sub_field` then reads 4 bytes past every element: for the last one, past the end of the
//! ndarray's allocation (a Miri error, heap garbage natively). A second test shows a non-memory
//! consequence: duplicate field names give an archive that write_to writes and read_from refuses.
//!
//! Run: cargo test --manifest-path jix/Cargo.toml --all-features --test
//!      repro_k276 -- --nocapture
//! Miri: python jix/run_miri.py --all-features --test repro_k276 --
//!      sub_field_of_unchecked_struct_dtype_stays_in_bounds
//!      (log: bug-hunt/report/repros/K276_miri.log)
//!
//! These tests assert the CORRECT behavior (the bogus layout is refused somewhere before any read),
//! so they fail while the hazard exists. A docs-only fix (a `# Safety` section) makes these inputs
//! documented UB, and the tests would then be removed rather than pass.

use std::borrow::Cow;

use jix::dtype::{Alignment, Dtype, DtypeField, Dtyped};
use jix::ops::Transmute;
use jix::{Array, TypeDyn};
use ndarray::Ix1;

/// A struct dtype of itemsize 4 whose field `x: u32` sits at offset 4, i.e. entirely past the end
/// of the element. `Dtype::new_struct` rejects this layout.
fn field_past_end_dtype() -> Dtype {
    let fields: &'static [DtypeField] = Box::leak(Box::new([DtypeField {
        name: Cow::Borrowed("x"),
        offset: 4,
        dtype: u32::DTYPE,
    }]));
    // SAFETY: none stated - the function has no `# Safety` section.
    unsafe { Dtype::new_struct_borrowed_unchecked(fields, 4, Alignment::new(4).unwrap(), true) }
}

#[test]
fn checked_constructor_rejects_the_same_layout() {
    // Reference point: the checked constructor refuses this layout.
    let checked = Dtype::new_struct(
        vec![("x".to_string(), 4, u32::DTYPE)],
        &[],
        4,
        Alignment::new(4).unwrap(),
    );
    assert!(checked.is_err());
}

#[test]
fn sub_field_of_unchecked_struct_dtype_stays_in_bounds() {
    let bogus = field_past_end_dtype();
    let a = Array::plain_ndarray(ndarray::array![1u32, 2, 3]).unwrap();
    // Safe API from here on.
    let relabelled = match Transmute::<_, TypeDyn>::new_array(a, bogus) {
        Ok(t) => t,
        Err(_) => return, // refusing the layout is a correct outcome
    };
    let field = match relabelled.dtype_sub_field::<u32>("x").to_ndarray::<Ix1>() {
        Ok(v) => v,
        Err(_) => return, // so is an error at read time
    };
    // Reaching here means bytes 4..8 of every 4-byte element were read: element i's "x" is
    // element i+1, and the last one is 4 bytes past the end of the ndarray's buffer.
    panic!(
        "a struct dtype from new_struct_borrowed_unchecked with a field past the end of the \
         element was accepted and read out of bounds: x = {field:?}"
    );
}

/// Same missing contract, no memory error: duplicate field names. `to_proto` writes them, and
/// `from_proto` (which goes through `new_struct`) refuses them, so jix writes an archive it cannot
/// read back.
#[test]
fn archive_of_unchecked_struct_dtype_round_trips() {
    use jix::storage::{ArchiveValidation, CompactParams};
    use std::io::Cursor;

    let fields: &'static [DtypeField] = Box::leak(Box::new([
        DtypeField {
            name: Cow::Borrowed("a"),
            offset: 0,
            dtype: u16::DTYPE,
        },
        DtypeField {
            name: Cow::Borrowed("a"),
            offset: 2,
            dtype: u16::DTYPE,
        },
    ]));
    // SAFETY: none stated - the function has no `# Safety` section.
    let dup = unsafe {
        Dtype::new_struct_borrowed_unchecked(fields, 4, Alignment::new(2).unwrap(), true)
    };
    let a = Array::plain_ndarray(ndarray::array![1u32, 2, 3]).unwrap();
    let t = Transmute::<_, TypeDyn>::new_array(a, dup).unwrap();
    let mut buf = Cursor::new(Vec::new());
    let written = t.write_to(&mut buf, CompactParams::default());
    if written.is_err() {
        return; // refusing to write it is a correct outcome
    }
    let read = Array::read_from(Cursor::new(buf.into_inner()), None, ArchiveValidation::default());
    assert!(
        read.is_ok(),
        "write_to accepted a dtype that read_from then rejects: {:?}",
        read.err()
    );
}
