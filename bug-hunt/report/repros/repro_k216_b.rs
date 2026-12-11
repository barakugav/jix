// K216 (run 2026-12-10-scan-129-3), duplicate of K216.
//
// On a 32-bit target, assign_ndarray / assign_ndarray_ptr run check_region_size over the WHOLE
// written region (jix/src/array/write.rs:111), so writing a broadcast (0-stride) value into a
// Compact array over isize::MAX bytes fails with "read region ... does not fit in memory",
// although the Compact write reads its source one bounded chunk at a time (compact.rs:975) and a
// 0-stride source spans one item. assign_array of the same broadcast value succeeds.
//
// i686 only (check_region_size is a no-op on 64-bit):
//   bug-hunt/tools/cargo-i686 test --release --manifest-path jix/Cargo.toml --all-features \
//       --test repro_k216_b -- --nocapture --test-threads=1
//
// Asserts the CORRECT behavior (Ok, every element written), so it fails while the bug exists.

#[cfg(target_pointer_width = "32")]
mod i686 {
    use jix::Array;
    use ndarray::{Ix1, arr0, array};

    // 2^29 u32 items = 2 GiB = isize::MAX + 1 bytes on 32-bit; compressed, the array is tiny.
    const N: u64 = 1 << 29;

    fn big_compact() -> jix::CompactArray<u32> {
        let a = Array::compact_ndarray(&array![0u32])
            .unwrap()
            .broadcast(&[N])
            .compact()
            .unwrap();
        assert_eq!(a.shape(), &[N]);
        a
    }

    #[test]
    fn control_assign_array_broadcast() {
        let mut a = big_compact();
        let src = Array::compact_ndarray(&array![5u32]).unwrap().broadcast(&[N]);
        let r = a.assign_array(&[0], &src, None);
        println!("assign_array(broadcast jix source): {r:?}");
        r.unwrap();
        assert_eq!(a.get(&[0]).unwrap(), 5);
        assert_eq!(a.get(&[N - 1]).unwrap(), 5);
    }

    #[test]
    fn assign_ndarray_broadcast() {
        let mut a = big_compact();
        let one = arr0(7u32);
        let view = one.broadcast(Ix1(N as usize)).unwrap(); // 0-stride, one item in memory
        let r = a.assign_ndarray(&[0], &view);
        println!("assign_ndarray(broadcast ndarray view): {r:?}");
        r.unwrap();
        assert_eq!(a.get(&[0]).unwrap(), 7);
        assert_eq!(a.get(&[N - 1]).unwrap(), 7);
    }

    #[test]
    fn assign_ndarray_ptr_zero_stride() {
        // What Python's `a[...] = 9` does on a mutable compact array (__setitem__ fast path).
        let mut a = big_compact();
        let value = 9u32;
        let r = unsafe { a.assign_ndarray_ptr(&[0..N], (&raw const value).cast(), &[0], None) };
        println!("assign_ndarray_ptr(0 stride): {r:?}");
        r.unwrap();
        assert_eq!(a.get(&[0]).unwrap(), 9);
        assert_eq!(a.get(&[N - 1]).unwrap(), 9);
    }
}
