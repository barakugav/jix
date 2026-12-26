//! K273 (run 2026-12-25-scan-135-2): `PlainBase::new`'s `# Errors` section (and those of the
//! wrappers that pass its errors on) leaves out the `InvalidArgument` "Data pointer is null" it
//! returns for a null `data` on a non-empty shape (jix/src/storage/plain/construct.rs:71), and
//! never says that a null `data` is accepted for an empty shape (:70).
//!
//! - `null_pointer_behavior` pins the behavior (passes today): Err(InvalidArgument) for a
//!   non-empty shape, Ok for an empty one.
//! - `errors_docs_list_the_null_pointer_error` asserts the docs describe it. It FAILS while the
//!   doc gap exists and passes once the Errors sections are completed.

use jix::dtype::Dtyped;
use jix::error::ErrorKind;
use jix::storage::{PlainBase, PlainDataView, PlainView, PlainViewMut};
use jix::Array;

#[test]
fn null_pointer_behavior() {
    let new = |shape: &[u64]| unsafe {
        PlainBase::new(PlainDataView::new(), std::ptr::null(), shape, &[4], i32::DTYPE)
    };
    let err = new(&[2]).map(|_| ()).unwrap_err();
    println!("PlainBase::new(null, [2]) -> {err}");
    assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    assert!(new(&[0]).is_ok(), "null is accepted for an empty shape");

    let err = unsafe {
        Array::<PlainView<'_, i32>>::plain_ndarray_ptr(std::ptr::null(), &[2], &[4], i32::DTYPE)
    }
    .map(|_| ())
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    let err = unsafe {
        Array::<PlainViewMut<'_, i32>>::plain_ndarray_ptr_mut(
            std::ptr::null_mut(),
            &[2],
            &[4],
            i32::DTYPE,
        )
    }
    .map(|_| ())
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidArgument);
}

/// Returns the doc comment right before `pub unsafe fn <name>(`, from `# Errors` up to the next
/// section (or the end), or "" if it has no `# Errors` section.
fn errors_doc(src: &str, name: &str) -> String {
    let at = src.find(&format!("pub unsafe fn {name}(")).expect("function not found");
    let doc: Vec<&str> = src[..at]
        .lines()
        .rev()
        .skip(1) // the partial line holding `pub unsafe fn`'s indentation
        .take_while(|l| l.trim_start().starts_with("///"))
        .collect();
    let doc: Vec<&str> = doc.into_iter().rev().map(|l| l.trim_start()).collect();
    let Some(start) = doc.iter().position(|l| *l == "/// # Errors") else {
        return String::new();
    };
    let end = doc[start + 1..]
        .iter()
        .position(|l| l.starts_with("/// # "))
        .map_or(doc.len(), |e| start + 1 + e);
    doc[start..end].join("\n")
}

#[test]
fn errors_docs_list_the_null_pointer_error() {
    let src = include_str!("../src/storage/plain/construct.rs");
    let mut failures = Vec::new();
    for name in ["new", "plain_ndarray_ptr", "plain_ndarray_ptr_mut"] {
        let errors = errors_doc(src, name);
        println!("--- {name} ---\n{errors}\n");
        // Either the section names the null-pointer error itself, or (for a wrapper) it defers
        // to PlainBase::new's errors.
        let lower = errors.to_lowercase();
        if !(lower.contains("null") || (name != "new" && errors.contains("PlainBase::new"))) {
            failures.push(name);
        }
    }
    assert!(
        failures.is_empty(),
        "these # Errors sections do not mention the InvalidArgument returned for a null data \
         pointer on a non-empty shape (construct.rs:71): {failures:?}"
    );
}
