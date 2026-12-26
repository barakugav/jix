// K283 internal repro (run 2026-12-25-scan-135-4): UnsafeCopy<ArrayVec<Filter, 4>> byte-copies a
// Filter variant with drop glue, so cloning a CodecParams double-frees it.
//
// Not reachable today: every current Filter variant is plain data. This repro adds the kind of
// variant the archive schema already describes (RearrangeFilter.split_sizes) to a SCRATCH COPY of
// the crate, and shows that (1) it compiles silently, because the needs_drop assert in
// filters2unsafecopy (jix/src/codec/filter.rs:67) is commented out, and (2) the clone aliases the
// Vec and the second drop aborts. NOTE: test (b) aborts the test process (SIGABRT from glibc).
//
// Scratch setup (never in the shared tree):
//   cp -r jix (without target/ and tests/) bug-hunt/runs/2026-12-25-scan-135-4/scratch/crate-K283
//   point its jix-macros path dependency at /home/user/jix/jix-macros, then in the copy:
//   - jix/src/codec/filter.rs, enum Filter: add
//         /// K283 scratch: a hypothetical future variant with heap data.
//         Rearrange {
//             /// split sizes
//             split_sizes: Vec<u32>,
//         },
//     and the arms `Filter::Rearrange { .. } => unimplemented!(),` in Filter::encode / decode,
//     `Filter::Rearrange { .. } => {}` in compute_filters_input_layout;
//   - jix/src/archive/block.rs (filter -> schema map at :148-161): add
//         Filter::Rearrange { split_sizes } => {
//             schema::filter::Kind::Rearrange(schema::RearrangeFilter {
//                 split_sizes: split_sizes.iter().map(|&s| s as u64).collect(),
//                 ..Default::default()
//             })
//         }
//   - append the module below to jix/src/codec/filter.rs.
//
// Run:
//   CARGO_TARGET_DIR=bug-hunt/runs/2026-12-25-scan-135-4/scratch/target-K283 cargo test \
//     --manifest-path bug-hunt/runs/2026-12-25-scan-135-4/scratch/crate-K283/Cargo.toml \
//     --all-features --lib f004_codec_params_clone_owns_its_filters -- --nocapture
//   (same with f004_codec_params_clone_then_drop_both)
//
// Observed (x86_64, debug):
//   (a) original buffer 0x7f0928000d30, clone buffer 0x7f0928000d30
//       panicked: CodecParams::clone aliased the Vec of a Filter: both drops free it
//   (b) dropped the original; the clone now holds 3
//       free(): double free detected in tcache 2
//       (signal: 6, SIGABRT: process abort signal)
//   With the commented-out line re-enabled, `cargo test --no-run` fails with
//       error[E0080]: evaluation panicked: assertion failed: !std::mem::needs_drop::<Filter>()
//       ... while instantiating `fn codec::filter::filters2unsafecopy::<4>`
//   but `cargo check` passes (an inline const in a generic fn is checked only at
//   monomorphization); an item-level `const _: () = assert!(!std::mem::needs_drop::<Filter>());`
//   fails `cargo check` too.

#[cfg(test)]
mod f004_tests {
    use super::*;
    use crate::codec::CodecParams;

    fn split_sizes(p: &CodecParams) -> &Vec<u32> {
        match &p.filters[0] {
            Filter::Rearrange { split_sizes } => split_sizes,
            _ => unreachable!(),
        }
    }

    /// (a) A clone must own its own heap data. Fails while UnsafeCopy byte-copies the filters.
    #[test]
    fn f004_codec_params_clone_owns_its_filters() {
        let mut p = CodecParams::default();
        p.filters(&[Filter::Rearrange { split_sizes: vec![1, 2, 3] }]).unwrap();
        let q = p.clone();
        let (pp, qp) = (split_sizes(&p).as_ptr(), split_sizes(&q).as_ptr());
        println!("original buffer {pp:p}, clone buffer {qp:p}");
        let aliased = pp == qp;
        if aliased {
            std::mem::forget(q); // skip the double free so the assert below can report
        }
        assert!(!aliased, "CodecParams::clone aliased the Vec of a Filter: both drops free it");
    }

    /// (b) Clone then drop both: a double free (glibc aborts the process).
    #[test]
    fn f004_codec_params_clone_then_drop_both() {
        let mut p = CodecParams::default();
        p.filters(&[Filter::Rearrange { split_sizes: vec![1, 2, 3] }]).unwrap();
        let q = p.clone();
        drop(p);
        println!("dropped the original; the clone now holds {:?}", split_sizes(&q).len());
        drop(q);
        println!("dropped the clone");
    }
}
