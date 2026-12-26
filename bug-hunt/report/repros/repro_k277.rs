// Repro for bug-hunt run 2026-12-25-scan-135-3, finding K277.
//
// `to_buf_strided` checks the region against isize::MAX bytes (`check_alloc_size`) and documents
// an `Err` when it does not fit. `BufferPool::allocate` (util/buf_pool.rs:46) then raises the
// alignment to the cache line and calls `Layout::from_size_align(size, cache_line).unwrap()`,
// which rejects any size above `isize::MAX - (cache_line - 1)`. A pull read in that band panics
// with `LayoutError` instead of returning `Err`.
//
// Each source holds one byte, and the panic comes before any allocation, so nothing large is
// allocated. Asserts the CORRECT behavior (an `Err`, no panic): fails while the bug exists.
// Runs on 64-bit and natively on i686 (the band is computed from isize::MAX).

use std::panic::{AssertUnwindSafe, catch_unwind};

use jix::dtype::Dtyped;
use jix::storage::{PlainView, StorageRwLock};
use jix::{Array, StorageBase};

fn pull_read<S: StorageBase>(a: &Array<S>, n: u64) {
    let r = catch_unwind(AssertUnwindSafe(|| {
        a.to_buf_strided(&[0..n], None).map(|b| b.strides().to_vec())
    }));
    match r {
        Ok(Ok(strides)) => println!("n={n}: Ok (strides {strides:?})"),
        Ok(Err(e)) => println!("n={n}: Err({:?}: {e})", e.kind()),
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            panic!("n={n}: pull read panicked instead of returning a Result: {msg:?}");
        }
    }
}

/// A region of `isize::MAX - 1` bytes: accepted by check_alloc_size, rejected by Layout at the
/// cache-line alignment the pool uses.
fn band_size() -> u64 {
    isize::MAX as u64 - 1
}

#[test]
fn tile_pull_read_in_layout_band() {
    let n = band_size();
    let a = Array::compact_ndarray(&ndarray::array![7u8]).unwrap().tile(n, 0);
    pull_read(&a, n);
}

#[test]
fn rwlock_pull_read_in_layout_band() {
    let n = band_size();
    let byte = [7u8];
    let plain = unsafe {
        Array::<PlainView<u8>>::plain_ndarray_ptr(byte.as_ptr(), &[n], &[0], u8::DTYPE)
    }
    .unwrap();
    let locked = Array::from_storage(StorageRwLock::new(plain.into_storage()));
    pull_read(&locked, n);
}

#[test]
fn one_byte_over_isize_max_is_a_clean_err() {
    // Control: one byte past check_alloc_size's bound is rejected with an Err, as documented
    // (u16, so the dim itself stays within the i64::MAX shape limit on 64-bit).
    let n = isize::MAX as u64 / 2 + 1;
    let a = Array::compact_ndarray(&ndarray::array![7u16]).unwrap().tile(n, 0);
    let r = a.to_buf_strided(&[0..n], None);
    println!("control n={n}: {:?}", r.as_ref().err().map(|e| e.kind()));
    assert!(r.is_err());
}
