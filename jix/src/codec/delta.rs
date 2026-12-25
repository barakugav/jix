use fearless_simd::{
    Bytes, Level as SimdLevel, Simd, SimdBase, u8x16, u8x32, u8x64, u16x8, u16x16, u16x32, u32x4,
    u32x8, u32x16, u64x2, u64x4, u64x8,
};

use crate::scalar::simd::emulates_swizzles;
use crate::storage::BlockSize;

/// Replaces each element with its difference from the element before it along `dim`, keeping the
/// first one. The elements are taken as unsigned ints of their size, and wrap.
pub(crate) fn encode(src: &[u8], dst: &mut [u8], itemsize: usize, shape: &[BlockSize], dim: usize) {
    if src.is_empty() {
        return;
    }
    let (len, inner_len) = compute_lengths(shape, dim);
    match itemsize {
        2 => encode_dispatch::<u16>(src, dst, len, inner_len),
        4 => encode_dispatch::<u32>(src, dst, len, inner_len),
        8 => encode_dispatch::<u64>(src, dst, len, inner_len),
        _ => encode_dispatch::<u8>(src, dst, len, inner_len * itemsize),
    }

    #[inline(never)]
    fn encode_dispatch<W: Word>(src: &[u8], dst: &mut [u8], len: usize, inner_len: usize) {
        fearless_simd::dispatch!(SimdLevel::new(), simd => encode_simd::<W, _>(src, dst, len, inner_len, simd));
    }
}

pub(crate) fn decode(src: &[u8], dst: &mut [u8], itemsize: usize, shape: &[BlockSize], dim: usize) {
    if src.is_empty() {
        return;
    }
    let (len, inner_len) = compute_lengths(shape, dim);
    let simd_level = SimdLevel::new();
    match itemsize {
        2 => decode_impl::<u16>(src, dst, len, inner_len, simd_level),
        4 => decode_impl::<u32>(src, dst, len, inner_len, simd_level),
        8 => decode_impl::<u64>(src, dst, len, inner_len, simd_level),
        _ => decode_impl::<u8>(src, dst, len, inner_len * itemsize, simd_level),
    }
}

fn compute_lengths(shape: &[BlockSize], dim: usize) -> (usize, usize) {
    // we treat the data as (B, len, inner_len), where
    // - B is the batch dimension, the number of chunks, the product of the dimensions before `dim`
    // - len is the length of the dimension `dim`
    // - inner_len is the number of elements in one step along `dim`, the product of the dimensions after `dim`

    let inner_len = shape[dim + 1..].iter().map(|&s| s as usize).product();
    (shape[dim] as usize, inner_len)
}

#[inline(always)]
fn encode_simd<W: Word, S: Simd>(
    src: &[u8],
    dst: &mut [u8],
    len: usize,
    inner_len: usize,
    simd: S,
) {
    assert!(!src.is_empty() && src.len() == dst.len());
    let (chunk, inner_len_bytes) = (len * inner_len * size_of::<W>(), inner_len * size_of::<W>());
    // All the words but the first row, across the chunks too: the first rows of the chunks are
    // copied over it after. TODO: this is a bit ugly
    apply_op2::<W, SUB, S>(
        &src[inner_len_bytes..],
        &src[..src.len() - inner_len_bytes],
        &mut dst[inner_len_bytes..],
        simd,
    );
    for k in (0..src.len()).step_by(chunk) {
        dst[k..k + inner_len_bytes].copy_from_slice(&src[k..k + inner_len_bytes]);
    }
}

const SUB: bool = true;
const ADD: bool = false;
/// Apply OP, word by word.
#[inline(always)]
fn apply_op2<W: Word, const OP: bool, S: Simd>(a: &[u8], b: &[u8], dst: &mut [u8], simd: S) {
    let k = 0;
    // 256 vectors
    let k = k + apply_op2_vectors::<W::Vec256<S>, OP, S>(&a[k..], &b[k..], &mut dst[k..], simd);
    // 128 vector
    let k = k + apply_op2_vectors::<W::Vec128<S>, OP, S>(&a[k..], &b[k..], &mut dst[k..], simd);
    // tail
    let (a, b, dst) = (&a[k..], &b[k..], &mut dst[k..]);
    let width = size_of::<W>();
    for ((a, b), dst) in a
        .chunks_exact(width)
        .zip(b.chunks_exact(width))
        .zip(dst.chunks_exact_mut(width))
    {
        let (a, b) = (W::load(a), W::load(b));
        let value = match OP {
            SUB => a.wrapping_sub(b),
            ADD => a.wrapping_add(b),
        };
        value.store(dst);
    }
}
#[inline(always)]
fn apply_op2_vectors<V: SimdBase<S>, const OP: bool, S: Simd>(
    a: &[u8],
    b: &[u8],
    dst: &mut [u8],
    simd: S,
) -> usize {
    let width = size_of::<V>();
    for ((a, b), dst) in a
        .chunks_exact(width)
        .zip(b.chunks_exact(width))
        .zip(dst.chunks_exact_mut(width))
    {
        let (a, b) = (load::<V, S>(a, simd), load::<V, S>(b, simd));
        let value = match OP {
            SUB => a - b,
            ADD => a + b,
        };
        store(value, dst);
    }
    dst.len() / width * width
}

fn decode_impl<W: Word>(
    src: &[u8],
    dst: &mut [u8],
    len: usize,
    inner_len: usize,
    simd_level: SimdLevel,
) {
    assert!(!src.is_empty() && src.len() == dst.len());
    let (chunk, inner_len_bytes) = (len * inner_len * size_of::<W>(), inner_len * size_of::<W>());
    // A row of `stride` bytes is the row before plus its `src`: a row of at most a 128-bit block
    // is decoded within each block, a row of at most two 512-bit vectors down its columns, both
    // carrying the row before in registers, and a wider one row by row, loading the row before
    // back (a load waits a few cycles for the stores it reads, hidden only by a wide row). Picked
    // once for all the chunks, so that each loop holds only its own values
    if inner_len_bytes <= 16 && chunk >= 16 && !emulates_swizzles(simd_level) {
        decode_within_blocks_dispatch::<W>(src, dst, chunk, inner_len_bytes, simd_level);

        #[inline(never)]
        fn decode_within_blocks_dispatch<W: Word>(
            src: &[u8],
            dst: &mut [u8],
            chunk: usize,
            lag: usize,
            simd_level: SimdLevel,
        ) {
            fearless_simd::dispatch!(simd_level, simd => decode_within_blocks::<W, _>(src, dst, chunk, lag, simd));
        }
    } else if (16..=128).contains(&inner_len_bytes) {
        // In vectors of the narrowest width that a row is at most two of
        let lag = inner_len_bytes;
        if lag <= 32 {
            decode_by_columns_dispatch::<W, 16>(src, dst, chunk, lag, simd_level);
        } else if lag <= 64 {
            decode_by_columns_dispatch::<W, 32>(src, dst, chunk, lag, simd_level);
        } else {
            decode_by_columns_dispatch::<W, 64>(src, dst, chunk, lag, simd_level);
        }

        #[inline(never)]
        fn decode_by_columns_dispatch<W: Word, const WIDTH: usize>(
            src: &[u8],
            dst: &mut [u8],
            chunk: usize,
            lag: usize,
            simd_level: SimdLevel,
        ) {
            fearless_simd::dispatch!(simd_level, simd => decode_by_columns::<W, WIDTH, _>(src, dst, chunk, lag, simd));
        }
    } else if inner_len_bytes > 128 {
        decode_row_by_row_impl_dispatch::<W>(src, dst, chunk, inner_len_bytes, simd_level);

        #[inline(never)]
        fn decode_row_by_row_impl_dispatch<W: Word>(
            src: &[u8],
            dst: &mut [u8],
            chunk: usize,
            lag: usize,
            simd_level: SimdLevel,
        ) {
            fearless_simd::dispatch!(simd_level, simd => decode_row_by_row::<W, _>(src, dst, chunk, lag, simd));
        }
    } else {
        // TODO: do we need a simd dispatch here?
        decode_generic_impl_dispatch::<W>(src, dst, chunk, inner_len_bytes, simd_level);

        #[inline(never)]
        fn decode_generic_impl_dispatch<W: Word>(
            src: &[u8],
            dst: &mut [u8],
            chunk: usize,
            lag: usize,
            simd_level: SimdLevel,
        ) {
            fearless_simd::dispatch!(simd_level, simd => decode_generic::<W, _>(src, dst, chunk, lag, simd));
        }
    }
}

#[inline(always)]
fn decode_generic<W: Word, S: Simd>(
    src: &[u8],
    dst: &mut [u8],
    chunk: usize,
    inner_len_bytes: usize,
    _simd: S,
) {
    for (src, dst) in src.chunks_exact(chunk).zip(dst.chunks_exact_mut(chunk)) {
        dst[..inner_len_bytes].copy_from_slice(&src[..inner_len_bytes]);
        decode_tail::<W>(src, dst, inner_len_bytes, inner_len_bytes);
    }
}
/// Decodes the rest of a chunk from byte `offset`: `dst[k] = src[k] + dst[k - lag]`, word by word,
/// the running sums of the words `lag` bytes apart.
#[inline(always)]
fn decode_tail<W: Word>(src: &[u8], dst: &mut [u8], lag: usize, mut offset: usize) {
    assert!(
        // help the compiler drop the bounds checks in the loop
        size_of::<W>() <= lag && lag <= offset && offset <= dst.len()
    );
    let src = &src[..dst.len()]; // TODO: is this needed?
    while dst.len() - offset >= size_of::<W>() {
        let value = W::load(&src[offset..]).wrapping_add(W::load(&dst[offset - lag..]));
        value.store(&mut dst[offset..]);
        offset += size_of::<W>();
    }
}

/// Decodes each chunk of `chunk` bytes row by row of `lag` bytes, each `src` plus the row before.
#[inline(always)]
fn decode_row_by_row<W: Word, S: Simd>(
    src: &[u8],
    dst: &mut [u8],
    chunk: usize,
    lag: usize,
    simd: S,
) {
    for (src, dst) in src.chunks_exact(chunk).zip(dst.chunks_exact_mut(chunk)) {
        dst[..lag].copy_from_slice(&src[..lag]);
        for k in (lag..chunk).step_by(lag) {
            let (prev, row) = dst[k - lag..k + lag].split_at_mut(lag);
            apply_op2::<W, ADD, S>(&src[k..k + lag], prev, row, simd);
        }
    }
}

/// Decodes each chunk of `chunk` bytes for a lag of one to two vectors of `WIDTH` bytes (16, 32 or
/// 64): the running sums down two columns of one vector, the first and the last vector of each
/// row, in registers. Where they overlap, both write the same sums to the bytes they share.
#[inline(always)]
fn decode_by_columns<W: Word, const WIDTH: usize, S: Simd>(
    src: &[u8],
    dst: &mut [u8],
    chunk: usize,
    lag: usize,
    simd: S,
) {
    match WIDTH {
        16 => sum_two_columns::<W::Vec128<S>, S>(src, dst, chunk, lag, simd),
        32 => sum_two_columns::<W::Vec256<S>, S>(src, dst, chunk, lag, simd),
        64 => sum_two_columns::<W::Vec512<S>, S>(src, dst, chunk, lag, simd),
        _ => unreachable!(),
    }
}

#[inline(always)]
fn sum_two_columns<V: SimdBase<S>, S: Simd>(
    src: &[u8],
    dst: &mut [u8],
    chunk: usize,
    lag: usize,
    simd: S,
) {
    let width = size_of::<V>();
    assert!(width <= lag && lag <= 2 * width);
    let last = lag - width; // where the last vector of a row starts
    for (src, dst) in src.chunks_exact(chunk).zip(dst.chunks_exact_mut(chunk)) {
        let zero = V::splat(simd, Default::default());
        let (mut first_sum, mut last_sum) = (zero, zero);
        for (src, dst) in src.chunks_exact(lag).zip(dst.chunks_exact_mut(lag)) {
            first_sum += load::<V, S>(src, simd);
            last_sum += load::<V, S>(&src[last..], simd);
            store(first_sum, dst);
            store(last_sum, &mut dst[last..]);
        }
    }
}

/// Decodes each chunk of `chunk` bytes for a lag of at most 16 bytes, where a 128-bit vector holds
/// a row or more, so its words depend on each other and the row before can't just be added. Each
/// vector of 16 bytes (a "block" of the 128-bit swizzles, not a jix block) takes two steps:
///
/// 1. The running sums within the vector: byte `i` gets `src[i] + src[i - lag] + ...` down to the
///    vector's first byte. In log steps: adding the sums moved up by `lag`, `2 * lag`, `4 * lag`,
///    ... bytes, zeros moved in, each step doubles the terms of every sum.
/// 2. The carry: the sum of byte `i` goes on in the vector before, whose decoded word at byte
///    `16 - lag + i % lag` holds all the rest of it. So the last `lag` bytes of that vector,
///    repeated, are added.
///
/// E.g. for a lag of one u32, the vector `[a, b, c, d]` and the last decoded word `p`, the steps
/// give `[a, a+b, b+c, c+d]`, `[a, a+b, a+b+c, a+b+c+d]`, then `[p+a, p+a+b, p+a+b+c, p+a+b+c+d]`.
///
/// Only the carry passes from one vector to the next, a swizzle and an add, so the scans of
/// several vectors run at once. The words after the last whole vector are added one by one, which
/// reads the `lag` bytes before them: a chunk must be a vector at least. Only where the byte
/// swizzles are not emulated (see [`emulates_swizzles`]), which would not move zeros in.
#[inline(always)]
fn decode_within_blocks<W: Word, S: Simd>(
    src: &[u8],
    dst: &mut [u8],
    chunk: usize,
    lag: usize,
    simd: S,
) {
    const V_SIZE: usize = 16; // 128 bit
    // The swizzles moving a vector up by `lag`, `2 * lag`, `4 * lag` and `8 * lag` bytes, moving
    // zeros in: `pshufb`, `tbl` and the wasm swizzle do for an index of 0x80, which fearless_simd
    // leaves to the platform
    let up = |n: usize| u8x16::from_fn(simd, |i| if i >= n { (i - n) as u8 } else { 0x80 });
    let shifts = [up(lag), up(2 * lag), up(4 * lag), up(8 * lag)];
    // The swizzle repeating the last `lag` bytes of a vector
    let repeat_last = u8x16::from_fn(simd, |i| (V_SIZE - lag + i % lag) as u8);
    let swizzle = |v: W::Vec128<S>, indices| {
        W::Vec128::<S>::from_bytes(v.to_bytes().swizzle_dyn_within_blocks(indices))
    };
    for (src, dst) in src.chunks_exact(chunk).zip(dst.chunks_exact_mut(chunk)) {
        // The last decoded vector, zero before the first: the first row is `src`
        let mut prev = W::Vec128::<S>::splat(simd, W::default());
        for (src, dst) in src
            .as_chunks::<V_SIZE>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<V_SIZE>().0.iter_mut())
        {
            // A sum has at most `V_SIZE / lag` terms, and `lag` is a word or more, so
            // `log2(V_SIZE / word)` steps sum them all: 4 for u8 down to 1 for u64. A step can
            // still move all zeros in (e.g. u32 and a lag of 8), but skipping it would cost a
            // branch. Not a loop over the steps: that changes the code around this loop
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

trait Word: Copy + Default {
    type Vec512<S: Simd>: SimdBase<S, Element = Self>;
    type Vec256<S: Simd>: SimdBase<S, Element = Self>;
    type Vec128<S: Simd>: SimdBase<S, Element = Self, ByteVector = u8x16<S>>;
    fn load(bytes: &[u8]) -> Self;
    fn store(self, bytes: &mut [u8]);
    fn wrapping_add(self, other: Self) -> Self;
    fn wrapping_sub(self, other: Self) -> Self;
}
macro_rules! impl_word {
    ($T:ty, $Vec512:ident, $Vec256:ident, $Vec128:ident) => {
        impl Word for $T {
            type Vec512<S: Simd> = $Vec512<S>;
            type Vec256<S: Simd> = $Vec256<S>;
            type Vec128<S: Simd> = $Vec128<S>;
            #[inline(always)]
            fn load(bytes: &[u8]) -> Self {
                <$T>::from_le_bytes(bytes[..size_of::<Self>()].try_into().unwrap())
            }
            #[inline(always)]
            fn store(self, bytes: &mut [u8]) {
                bytes[..size_of::<Self>()].copy_from_slice(&self.to_le_bytes());
            }
            #[inline(always)]
            fn wrapping_add(self, other: Self) -> Self {
                <$T>::wrapping_add(self, other)
            }
            #[inline(always)]
            fn wrapping_sub(self, other: Self) -> Self {
                <$T>::wrapping_sub(self, other)
            }
        }
    };
}
impl_word!(u8, u8x64, u8x32, u8x16);
impl_word!(u16, u16x32, u16x16, u16x8);
impl_word!(u32, u32x16, u32x8, u32x4);
impl_word!(u64, u64x8, u64x4, u64x2);

#[inline(always)]
fn load<V: SimdBase<S>, S: Simd>(bytes: &[u8], simd: S) -> V {
    V::from_bytes(V::ByteVector::from_slice(simd, &bytes[..size_of::<V>()]))
}

#[inline(always)]
fn store<V: SimdBase<S>, S: Simd>(v: V, bytes: &mut [u8]) {
    v.to_bytes().store_slice(&mut bytes[..size_of::<V>()]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differences_along_each_dim() {
        // A (2, 3) block of u16
        let items = [1u16, 5, 2, 10, 20, 40];
        let src = items
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>();
        let cases = [(0, [1u16, 5, 2, 9, 15, 38]), (1, [1, 4, 65533, 10, 10, 20])];
        for (dim, expected) in cases {
            let mut encoded = vec![0u8; src.len()];
            encode(&src, &mut encoded, 2, &[2, 3], dim);
            let got = encoded
                .chunks(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect::<Vec<_>>();
            assert_eq!(got, expected);
            let mut decoded = vec![0u8; src.len()];
            decode(&encoded, &mut decoded, 2, &[2, 3], dim);
            assert_eq!(decoded, src);
        }
    }

    #[test]
    fn round_trips_every_itemsize() {
        for itemsize in [1, 2, 3, 4, 8, 16] {
            let shape = [3, 4, 5];
            let n = 60 * itemsize;
            let src = (0..n).map(|i| (i * 37 % 251) as u8).collect::<Vec<_>>();
            for dim in 0..3 {
                let mut encoded = vec![0u8; n];
                encode(&src, &mut encoded, itemsize, &shape, dim);
                let mut decoded = vec![0u8; n];
                decode(&encoded, &mut decoded, itemsize, &shape, dim);
                assert_eq!(decoded, src, "itemsize {itemsize} dim {dim}");
            }
        }
    }

    /// Word by word, for `(len, inner)` chunks of `W`.
    fn encode_reference<W: Word>(src: &[u8], dst: &mut [u8], len: usize, inner: usize) {
        let (chunk, stride) = (len * inner * size_of::<W>(), inner * size_of::<W>());
        for (src, dst) in src.chunks_exact(chunk).zip(dst.chunks_exact_mut(chunk)) {
            dst[..stride].copy_from_slice(&src[..stride]);
            for k in (stride..chunk).step_by(size_of::<W>()) {
                W::load(&src[k..])
                    .wrapping_sub(W::load(&src[k - stride..]))
                    .store(&mut dst[k..]);
            }
        }
    }

    /// `encode_simd` and `decode_impl` at every SIMD level this CPU supports (not only the one
    /// `dispatch!` picks) against the reference, for every word size, with lags of one word (the
    /// running sums), below a 128-bit vector, below a 256-bit vector and above, and chunks of
    /// lengths around the vector widths.
    #[test]
    fn simd_agrees_with_reference_all_levels() {
        fn check<S: Simd>(simd: S) {
            fn one<W: Word, S: Simd>(simd: S) {
                for inner in [1, 2, 3, 5, 8, 16, 17, 32, 64, 65, 100] {
                    for len in [1, 2, 3, 15, 16, 17, 33, 64, 100] {
                        for outer in [1, 3] {
                            let n = outer * len * inner * size_of::<W>();
                            let src = (0..n).map(|i| (i * 7 + i / 5) as u8).collect::<Vec<_>>();
                            let mut expected = vec![0u8; n];
                            encode_reference::<W>(&src, &mut expected, len, inner);
                            let mut encoded = vec![0u8; n];
                            simd.vectorize(|| {
                                encode_simd::<W, S>(&src, &mut encoded, len, inner, simd)
                            });
                            let level = std::any::type_name::<S>();
                            let case =
                                format!("{level} size {} {outer}x{len}x{inner}", size_of::<W>());
                            assert_eq!(encoded, expected, "encode {case}");
                            let mut decoded = vec![0u8; n];
                            decode_impl::<W>(&encoded, &mut decoded, len, inner, simd.level());
                            assert_eq!(decoded, src, "decode {case}");
                        }
                    }
                }
            }
            one::<u8, S>(simd);
            one::<u16, S>(simd);
            one::<u32, S>(simd);
            one::<u64, S>(simd);
        }

        let level = SimdLevel::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if let Some(s) = level.as_sse2() {
                check(s);
            }
            if let Some(s) = level.as_sse4_2() {
                check(s);
            }
            if let Some(s) = level.as_avx2() {
                check(s);
            }
            if let Some(s) = level.as_avx512() {
                check(s);
            }
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(s) = level.as_neon() {
            check(s);
        }
        let _ = level;
    }
}
