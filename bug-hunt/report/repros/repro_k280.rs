//! K280 (run 2026-12-25-scan-135-4): `Array::write_to_file` cleans up a failed write with
//! `remove_file` on the caller's path as given. Since #131 the path is no longer made absolute
//! first, so if the process cwd changes during the write (another thread's `set_current_dir`,
//! here simulated deterministically from a `map` closure), the cleanup unlinks a same-named file
//! in the NEW cwd and leaves the partial archive in the old one.
//!
//! Asserts the correct behavior, so it fails while the bug exists.
use std::fs;

use jix::Array;

#[test]
fn write_to_file_cleanup_survives_cwd_change() {
    let root = tempfile::tempdir().unwrap();
    let a_dir = root.path().join("a");
    let b_dir = root.path().join("b");
    fs::create_dir(&a_dir).unwrap();
    fs::create_dir(&b_dir).unwrap();
    // An unrelated file that write_to_file never created
    fs::write(b_dir.join("out.jix"), b"unrelated").unwrap();
    std::env::set_current_dir(&a_dir).unwrap();

    let src = Array::compact_ndarray(&ndarray::array![1i32, 2, 3, 4]).unwrap();
    let b = b_dir.clone();
    // The closure moves the cwd to b during the write; the division by zero then fails the write
    let view = src.map(move |x: i32| {
        std::env::set_current_dir(&b).unwrap();
        x
    }) / 0i32;
    let res = view.write_to_file("out.jix");
    let a_exists = a_dir.join("out.jix").exists();
    let b_exists = b_dir.join("out.jix").exists();
    eprintln!(
        "write result: {:?}; a/out.jix exists: {a_exists}; b/out.jix exists: {b_exists}",
        res.as_ref().err().map(|e| e.kind())
    );
    assert!(res.is_err());
    assert!(b_exists, "the unrelated b/out.jix was deleted by the cleanup");
    assert!(!a_exists, "the partial archive a/out.jix was left behind");
}
