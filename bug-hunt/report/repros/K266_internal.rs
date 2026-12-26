// K266 internal repro (run 2026-12-25-fixcheck-2). Append to a scratch copy of jix/src/codec/delta.rs
// (crate-f012, with `fearless_simd = { version = "1.4", features = ["force_support_fallback"] }`) and run
//   CARGO_TARGET_DIR=bug-hunt/runs/2026-12-25-fixcheck-2/scratch/target-filterkernels \
//   cargo test --manifest-path bug-hunt/runs/2026-12-25-fixcheck-2/scratch/crate-f012/Cargo.toml \
//     --all-features --lib f012 -- --nocapture --test-threads 1
//
// decode_within_blocks (delta.rs:311-359) is only correct where swizzle_dyn_within_blocks maps an
// index of 0x80 to a zero byte, which fearless_simd documents as "varies by platform". The guard
// `emulates_swizzles` (scalar/simd.rs:392-398) is a denylist of the two levels known today not to do
// it (Sse2, Fallback); `fearless_simd::Level` is #[non_exhaustive]. The test runs the kernel on the
// two 1.4.0 levels whose swizzle takes `index % 16` (standing in for any future level that does not
// zero 0x80) and asserts the CORRECT result, so it fails while the kernel depends on the platform.
// `f012_precise_variant_is_level_independent` shows that the same kernel with swizzle_dyn_precise
// (documented: out-of-range gives zero) is correct on every level.
#[cfg(test)]
mod f012_tests {
    use super::*;

    fn encode_reference<W: Word>(src: &[u8], len: usize, lag: usize) -> Vec<u8> {
        let chunk = len * lag;
        let mut dst = vec![0u8; src.len()];
        for (src, dst) in src.chunks_exact(chunk).zip(dst.chunks_exact_mut(chunk)) {
            dst[..lag].copy_from_slice(&src[..lag]);
            for k in (lag..chunk).step_by(size_of::<W>()) {
                W::load(&src[k..]).wrapping_sub(W::load(&src[k - lag..])).store(&mut dst[k..]);
            }
        }
        dst
    }

    fn data(n: usize) -> Vec<u8> {
        (0..n).map(|i| ((i as u64).wrapping_mul(0x9E3779B97F4A7C15) >> 37) as u8).collect()
    }

    /// decode_within_blocks of `W` words, `len` rows of `lag` bytes, `outer` chunks, at `simd`.
    fn run<W: Word, S: Simd>(simd: S, outer: usize, len: usize, lag: usize, precise: bool) -> bool {
        let n = outer * len * lag;
        let src = data(n);
        let encoded = encode_reference::<W>(&src, len, lag);
        let mut decoded = vec![0x5Au8; n];
        if precise {
            simd.vectorize(|| decode_within_blocks_precise::<W, S>(&encoded, &mut decoded, len * lag, lag, simd));
        } else {
            simd.vectorize(|| decode_within_blocks::<W, S>(&encoded, &mut decoded, len * lag, lag, simd));
        }
        decoded == src
    }

    /// Every (W, lag) that decode_impl sends to decode_within_blocks; returns the failing cases.
    fn all_cases<S: Simd>(simd: S, precise: bool) -> Vec<String> {
        let mut bad = Vec::new();
        let name = std::any::type_name::<S>();
        for (w, inners) in [(1usize, 1..=16usize), (2, 1..=8), (4, 1..=4), (8, 1..=2)] {
            for inner in inners {
                let lag = inner * w;
                for len in [16usize.div_ceil(lag), 5, 17, 64] {
                    if len * lag < 16 {
                        continue;
                    }
                    for outer in [1usize, 3] {
                        let ok = match w {
                            1 => run::<u8, S>(simd, outer, len, lag, precise),
                            2 => run::<u16, S>(simd, outer, len, lag, precise),
                            4 => run::<u32, S>(simd, outer, len, lag, precise),
                            _ => run::<u64, S>(simd, outer, len, lag, precise),
                        };
                        if !ok {
                            bad.push(format!("{name} W={w} lag={lag} len={len} outer={outer}"));
                        }
                    }
                }
            }
        }
        bad
    }

    /// The same kernel as decode_within_blocks, with swizzle_dyn_precise in place of
    /// swizzle_dyn_within_blocks (the suggested fix).
    fn decode_within_blocks_precise<W: Word, S: Simd>(
        src: &[u8],
        dst: &mut [u8],
        chunk: usize,
        lag: usize,
        simd: S,
    ) {
        const V_SIZE: usize = 16;
        let up = |n: usize| u8x16::from_fn(simd, |i| if i >= n { (i - n) as u8 } else { 0x80 });
        let shifts = [up(lag), up(2 * lag), up(4 * lag), up(8 * lag)];
        let repeat_last = u8x16::from_fn(simd, |i| (V_SIZE - lag + i % lag) as u8);
        let swizzle = |v: W::Vec128<S>, indices: u8x16<S>| {
            W::Vec128::<S>::from_bytes(v.to_bytes().swizzle_dyn_precise(indices))
        };
        for (src, dst) in src.chunks_exact(chunk).zip(dst.chunks_exact_mut(chunk)) {
            let mut prev = W::Vec128::<S>::splat(simd, W::default());
            for (src, dst) in src
                .as_chunks::<V_SIZE>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<V_SIZE>().0.iter_mut())
            {
                let mut sums = load::<W::Vec128<S>, S>(src, simd);
                sums += swizzle(sums, shifts[0]);
                if size_of::<W>() <= 4 {
                    sums += swizzle(sums, shifts[1]);
                }
                if size_of::<W>() <= 2 {
                    sums += swizzle(sums, shifts[2]);
                }
                if size_of::<W>() == 1 {
                    sums += swizzle(sums, shifts[3]);
                }
                prev = sums + swizzle(prev, repeat_last);
                store(prev, dst);
            }
            let k = dst.len() / V_SIZE * V_SIZE;
            decode_tail::<W>(src, dst, lag, k);
        }
    }

    /// What each 1.4.0 level gives for an index of 0x80.
    #[test]
    fn f012_index_0x80_per_level() {
        fn probe<S: Simd>(simd: S) -> (u8, u8) {
            let v = u8x16::from_fn(simd, |i| 0xB0 + i as u8);
            let idx = u8x16::splat(simd, 0x80);
            (v.swizzle_dyn_within_blocks(idx)[0], v.swizzle_dyn_precise(idx)[0])
        }
        let fb = SimdLevel::fallback();
        let SimdLevel::Fallback(s) = fb else { panic!() };
        println!("fallback: within_blocks(0x80) = {:#04x}, precise(0x80) = {:#04x}, emulates_swizzles = {}", probe(s).0, probe(s).1, emulates_swizzles(fb));
        let level = SimdLevel::new();
        if let Some(s) = level.as_sse2() {
            println!("sse2:     within_blocks(0x80) = {:#04x}, precise(0x80) = {:#04x}", probe(s).0, probe(s).1);
        }
        if let Some(s) = level.as_sse4_2() {
            println!("sse4.2:   within_blocks(0x80) = {:#04x}, precise(0x80) = {:#04x}", probe(s).0, probe(s).1);
        }
        if let Some(s) = level.as_avx2() {
            println!("avx2:     within_blocks(0x80) = {:#04x}, precise(0x80) = {:#04x}", probe(s).0, probe(s).1);
        }
        if let Some(s) = level.as_avx512() {
            println!("avx512:   within_blocks(0x80) = {:#04x}, precise(0x80) = {:#04x}", probe(s).0, probe(s).1);
        }
    }

    /// Asserts the correct behavior: the within-blocks decode is right whatever a level does with an
    /// out-of-range swizzle index. Fails today on the levels that take `index % 16`.
    #[test]
    fn f012_decode_within_blocks_level_independent() {
        let mut bad = Vec::new();
        let SimdLevel::Fallback(fb) = SimdLevel::fallback() else { panic!() };
        bad.extend(all_cases(fb, false));
        let level = SimdLevel::new();
        if let Some(s) = level.as_sse2() {
            bad.extend(all_cases(s, false));
        }
        if let Some(s) = level.as_sse4_2() {
            let b = all_cases(s, false);
            println!("sse4.2 (pshufb) failing cases: {}", b.len());
            bad.extend(b);
        }
        if let Some(s) = level.as_avx2() {
            let b = all_cases(s, false);
            println!("avx2 (pshufb) failing cases: {}", b.len());
            bad.extend(b);
        }
        // The issue's own example: u32, block shape (64, 3), Delta dim 0 -> lag 12 bytes, chunk 768
        let ok_example = run::<u32, _>(fb, 1, 64, 12, false);
        println!("fallback u32 (64, 3) dim 0: correct = {ok_example}");
        println!("{} failing cases, e.g.:", bad.len());
        for case in bad.iter().take(12) {
            println!("  {case}");
        }
        assert!(bad.is_empty(), "{} failing cases", bad.len());
    }

    /// The suggested fix: with swizzle_dyn_precise the kernel is right on every level.
    #[test]
    fn f012_precise_variant_is_level_independent() {
        let mut bad = Vec::new();
        let SimdLevel::Fallback(fb) = SimdLevel::fallback() else { panic!() };
        bad.extend(all_cases(fb, true));
        let level = SimdLevel::new();
        if let Some(s) = level.as_sse2() {
            bad.extend(all_cases(s, true));
        }
        if let Some(s) = level.as_sse4_2() {
            bad.extend(all_cases(s, true));
        }
        if let Some(s) = level.as_avx2() {
            bad.extend(all_cases(s, true));
        }
        if let Some(s) = level.as_avx512() {
            bad.extend(all_cases(s, true));
        }
        assert!(bad.is_empty(), "{bad:?}");
    }
}
