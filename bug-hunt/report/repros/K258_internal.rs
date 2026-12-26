// K258 internal repro: appended at the end of a scratch copy of jix/src/codec/delta.rs
// (bug-hunt/runs/2026-12-25-fixcheck-2/scratch/crate-f004/src/codec/delta.rs, a copy of jix/ at
// 6a72670 whose Cargo.toml points jix-macros at /home/user/jix/jix-macros).
//
// Run:
//   CARGO_TARGET_DIR=bug-hunt/runs/2026-12-25-fixcheck-2/scratch/target-filterkernels \
//   cargo test --manifest-path bug-hunt/runs/2026-12-25-fixcheck-2/scratch/crate-f004/Cargo.toml \
//     --all-features --lib repro_f004 -- --nocapture --test-threads 1
//
// Asserts the CORRECT behavior: when the buffer length disagrees with the layout, Delta must
// either panic (as dim_permute's release assert does) or write every dst byte. It fails while
// Delta silently skips the bytes past the last whole chunk.
#[cfg(test)]
mod repro_f004 {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use crate::Context;
    use crate::codec::{CodecParams, Filter, compute_filters_input_layout};
    use crate::dtype::Dtyped;

    /// Runs `f` on a `len`-byte dst poisoned with 0x00 and with 0xFF. Passes if it panics;
    /// otherwise both runs must give the same bytes, i.e. every dst byte was written.
    fn writes_every_byte_or_panics(
        what: &str,
        len: usize,
        f: impl Fn(&mut [u8]),
    ) {
        let run = |fill: u8| {
            let mut dst = vec![fill; len];
            f(&mut dst);
            dst
        };
        match catch_unwind(AssertUnwindSafe(|| (run(0x00), run(0xFF)))) {
            Err(_) => println!("{what}: panicked (correct)"),
            Ok((a, b)) => {
                let unwritten = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                println!("{what}: dst after a 0x00 fill {a:?}");
                println!("{what}: dst after a 0xFF fill {b:?}");
                assert_eq!(
                    unwritten,
                    0,
                    "{what}: {unwritten} of {len} dst bytes were never written"
                );
            }
        }
    }

    /// 24-byte buffers for a (4, 4) u16 layout of 32 bytes: shorter than one chunk, so nothing is
    /// written (decode_within_blocks path: lag 8 <= 16, chunk 32 >= 16).
    #[test]
    fn repro_f004_buffer_shorter_than_one_chunk() {
        let src = (0..24u8).collect::<Vec<_>>();
        writes_every_byte_or_panics("decode 24 B, layout [4, 4] u16", 24, |dst| {
            decode(&src, dst, 2, &[4, 4], 0)
        });
    }

    /// 32-byte buffers for a (3, 5) u16 layout of 30 bytes: the 2 bytes past the only whole chunk
    /// are skipped (decode_generic path: lag 10 > 16 is false, chunk 30; lag 10 is not 16..=128).
    #[test]
    fn repro_f004_buffer_longer_than_the_layout() {
        let src = (0..32u8).collect::<Vec<_>>();
        writes_every_byte_or_panics("decode 32 B, layout [3, 5] u16", 32, |dst| {
            decode(&src, dst, 2, &[3, 5], 0)
        });
    }

    /// The whole Decoder (zstd + one Delta filter) with a layout of 32 bytes and a 24-byte block:
    /// the decoded length check passes (24 == 24) and decode returns Ok, but the filter never
    /// writes the caller's dst (with one filter, Delta decodes from the pool tmp into dst).
    #[test]
    #[cfg_attr(miri, ignore)]
    fn repro_f004_decoder_returns_ok_with_dst_unwritten() {
        let ctx = Context::default();
        let mut params = CodecParams::default();
        params.filters(&[Filter::Delta { dim: 0 }]).unwrap();
        let plain = (0..24u8).collect::<Vec<_>>();
        let src = zstd::bulk::compress(&plain, 3).unwrap();
        let layout = compute_filters_input_layout(&params.filters, &u16::DTYPE, &[4, 4]).unwrap();
        let layout = layout.layouts();
        writes_every_byte_or_panics("Decoder 24 B, layout [4, 4] u16", 24, |dst| {
            let decoder = ctx.decoder(&params, &layout);
            let res = decoder.decode(&src, dst);
            println!("Decoder::decode returned {:?}", res.as_ref().map(|_| ()));
            res.unwrap();
        });
    }
}
