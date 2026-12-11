// K216 (run 2026-12-10-scan-129-2): on a 32-bit target, assign_ndarray / assign_ndarray_ptr run
// check_region_size over the WHOLE written region (jix/src/array/write.rs:111), so a broadcast
// (0-stride) source written into a Compact array larger than isize::MAX bytes fails with
// "does not fit in memory", although the Compact write reads its source one bounded chunk at a
// time and a 0-stride source occupies one item. assign_array of the same broadcast source has no
// whole-region check and succeeds.
//
// i686 only (the check is compiled out on 64-bit):
//   bug-hunt/tools/cargo-i686 test --manifest-path jix/Cargo.toml --all-features \
//       --test repro_k216 -- --nocapture --test-threads=1
//
// Asserts the CORRECT behavior (Ok, every element written), so it fails while the bug exists.

#[cfg(target_pointer_width = "32")]
mod i686 {
    use jix::Array;
    use jix::storage::CompactParams;
    use ndarray::{Ix1, array};

    // 2 GiB + 1 MiB of u32: over isize::MAX bytes on 32-bit, but only 2^29 + 2^18 items, so an
    // ndarray broadcast view of this shape is still valid there. (u32, not f64: on i686 a debug
    // build trips the known K8 alignment debug_assert for 8-byte types.)
    const N: u64 = (1 << 29) + (1 << 18);

    #[test]
    fn broadcast_write_into_compact_over_isize_max_bytes() {
        // A Compact array of zeros with 16 MiB blocks: compressed it is tiny.
        let mut a = Array::compact_ndarray(&array![0u32])
            .unwrap()
            .broadcast(&[N])
            .compact_with(CompactParams::new().block_shape(&[1 << 22]).unwrap())
            .unwrap();
        assert_eq!(a.shape(), &[N]);

        // Control: the same broadcast source through assign_array works chunk by chunk.
        let src = Array::compact_ndarray(&array![5u32]).unwrap().broadcast(&[N]);
        let r = a.assign_array(&[0], &src, None);
        println!("assign_array(broadcast jix source): {r:?}");
        r.unwrap();
        assert_eq!(a.get(&[N - 1]).unwrap(), 5);

        // Safe API: assign_ndarray with a 0-stride ndarray view.
        let one = array![7u32];
        let view = one.broadcast(Ix1(N as usize)).unwrap();
        let r = a.assign_ndarray(&[0], &view);
        println!("assign_ndarray(broadcast ndarray view): {r:?}");

        // Raw-pointer API (the Python `a[...] = scalar` fast path): a 0-stride source.
        let value = 9u32;
        let r2 = unsafe { a.assign_ndarray_ptr(&[0..N], (&raw const value).cast(), &[0], None) };
        println!("assign_ndarray_ptr(0 stride): {r2:?}");

        r.unwrap();
        r2.unwrap();
        assert_eq!(a.get(&[0]).unwrap(), 9);
        assert_eq!(a.get(&[N - 1]).unwrap(), 9);
    }
}
