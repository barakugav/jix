// Verifier repro for K271 (run 2026-12-25-scan-135-1).
//
// A write pointer from `StridedBuf::data_ptr_mut()` should stay valid across a later
// `data_ptr()` on the same buffer, as it does for a borrowed buffer (first half) and as
// `Vec::as_mut_ptr` does across `Vec::as_ptr`. For a pool-backed buffer (what `to_buf_strided`
// returns for a compact array, second half) `data_mut()` / `data()` build a whole-capacity
// `&mut [u8]` / `&[u8]` on every call, so under Tree Borrows `data_ptr()` freezes the first
// pointer and the second write through it is UB. Passes natively; fails only under Miri:
//   python jix/run_miri.py --all-features --test repro_k271
use jix::Array;
use jix::storage::StridedBuf;
use ndarray::array;

#[test]
fn data_ptr_mut_pointer_survives_data_ptr() {
    // Borrowed arm: the stored pointer is handed out with no retag - fine under Tree Borrows.
    let mut dst = [1i32, 2];
    let mut view =
        unsafe { StridedBuf::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), &[2], &[4], 4) };
    let p = view.data_ptr_mut().unwrap();
    unsafe { p.cast::<i32>().write_unaligned(10) };
    let _ = view.data_ptr();
    unsafe { p.cast::<i32>().write_unaligned(20) };
    drop(view);
    assert_eq!(dst, [20, 2]);

    // Pool arm (a materialized pull of a compact array): the same sequence.
    let a = Array::compact_ndarray(&array![1i32, 2]).unwrap();
    let mut buf = a.to_buf_strided(&[0..2], None).unwrap();
    let p = buf.data_ptr_mut().expect("a materialized pull buffer is writable");
    unsafe { p.cast::<i32>().write_unaligned(10) };
    let _ = buf.data_ptr();
    unsafe { p.cast::<i32>().write_unaligned(20) };
    assert_eq!(unsafe { buf.data_ptr().cast::<i32>().read_unaligned() }, 20);
}
