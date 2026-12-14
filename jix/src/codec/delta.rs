use fearless_simd::{
    Bytes, Level as SimdLevel, Simd, SimdBase, u8x16, u8x32, u16x8, u16x16, u32x4, u32x8, u64x2,
    u64x4,
};

use crate::storage::BlockSize;

/// Replaces each element with its difference from the element before it along `dim`, keeping the
/// first one. The elements are taken as unsigned ints of their size, and wrap.
pub(crate) fn encode(src: &[u8], dst: &mut [u8], itemsize: usize, shape: &[BlockSize], dim: usize) {
    let (len, inner) = len_inner(shape, dim);
    match itemsize {
        2 => encode_impl::<u16>(src, dst, len, inner),
        4 => encode_impl::<u32>(src, dst, len, inner),
        8 => encode_impl::<u64>(src, dst, len, inner),
        _ => encode_impl::<u8>(src, dst, len, inner * itemsize),
    }
}

pub(crate) fn decode(src: &[u8], dst: &mut [u8], itemsize: usize, shape: &[BlockSize], dim: usize) {
    let (len, inner) = len_inner(shape, dim);
    match itemsize {
        2 => decode_impl::<u16>(src, dst, len, inner),
        4 => decode_impl::<u32>(src, dst, len, inner),
        8 => decode_impl::<u64>(src, dst, len, inner),
        _ => decode_impl::<u8>(src, dst, len, inner * itemsize),
    }
}

/// The length of `dim`, and the number of elements in one step along it.
fn len_inner(shape: &[BlockSize], dim: usize) -> (usize, usize) {
    let inner = shape[dim + 1..].iter().map(|&s| s as usize).product();
    (shape[dim] as usize, inner)
}

// The block is a run of chunks of `len * inner` words, each a `(len, inner)` matrix: word `k` of a
// chunk lags `inner` words behind, `stride` bytes.

#[inline(never)]
fn encode_impl<W: Word>(src: &[u8], dst: &mut [u8], len: usize, inner: usize) {
    fearless_simd::dispatch!(SimdLevel::new(), simd => encode_simd::<W, _>(simd, src, dst, len, inner));
}

#[inline(always)]
fn encode_simd<W: Word, S: Simd>(simd: S, src: &[u8], dst: &mut [u8], len: usize, inner: usize) {
    assert_eq!(src.len(), dst.len());
    let (chunk, stride) = (len * inner * W::SIZE, inner * W::SIZE);
    if src.is_empty() {
        return;
    }
    // All the words but the first row, across the chunks too: the first rows of the chunks are
    // copied over it after
    let n = src.len() - stride;
    add_sub::<W, S, SUB>(simd, &src[stride..], &src[..n], &mut dst[stride..]);
    for k in (0..src.len()).step_by(chunk) {
        dst[k..k + stride].copy_from_slice(&src[k..k + stride]);
    }
}

#[inline(never)]
fn decode_impl<W: Word>(src: &[u8], dst: &mut [u8], len: usize, inner: usize) {
    fearless_simd::dispatch!(SimdLevel::new(), simd => decode_simd::<W, _>(simd, src, dst, len, inner));
}

#[inline(always)]
fn decode_simd<W: Word, S: Simd>(simd: S, src: &[u8], dst: &mut [u8], len: usize, inner: usize) {
    assert_eq!(src.len(), dst.len());
    let (chunk, stride) = (len * inner * W::SIZE, inner * W::SIZE);
    if src.is_empty() {
        return;
    }
    // Vectors read whole vectors decoded before, as a load across two stores waits for them to
    // reach the cache: as wide as the stride is a multiple of, else, for rows of two vectors or
    // more, row by row, where a vector reads the one stored at its place in the row before. Picked
    // once for all the chunks, so that each loop holds only its own values
    let (vector, block) = (size_of::<W::Vector<S>>(), size_of::<W::Block<S>>());
    if stride < 16 && chunk >= 16 && !emulates_swizzles(simd) {
        let sums = SumsWithinBlocks::new(simd, stride);
        add_lagged::<W>(src, dst, chunk, stride, |src, dst| {
            sums.add_lagged::<W>(src, dst)
        });
    } else if stride.is_multiple_of(vector) {
        add_lagged::<W>(src, dst, chunk, stride, |src, dst| {
            add_lagged_vectors::<S, W::Vector<S>>(simd, src, dst, stride)
        });
    } else if stride >= 2 * vector {
        add_lagged::<W>(src, dst, chunk, stride, |src, dst| {
            add_rows::<W, S>(simd, src, dst, stride)
        });
    } else if stride.is_multiple_of(block) {
        add_lagged::<W>(src, dst, chunk, stride, |src, dst| {
            add_lagged_vectors::<S, W::Block<S>>(simd, src, dst, stride)
        });
    } else {
        add_lagged::<W>(src, dst, chunk, stride, |src, dst| {
            dst[..stride].copy_from_slice(&src[..stride]);
            stride
        });
    }
}

// The ops of [`add_sub`].
const ADD: bool = false;
const SUB: bool = true;

/// `dst = a + b`, or `a - b` if `SUB`, word by word.
#[inline(always)]
fn add_sub<W: Word, S: Simd, const SUB: bool>(simd: S, a: &[u8], b: &[u8], dst: &mut [u8]) {
    let k = add_sub_vectors::<S, W::Vector<S>, SUB>(simd, a, b, dst);
    let k = k + add_sub_vectors::<S, W::Block<S>, SUB>(simd, &a[k..], &b[k..], &mut dst[k..]);
    let (a, b, dst) = (&a[k..], &b[k..], &mut dst[k..]);
    for ((a, b), dst) in words::<W>(a)
        .zip(words::<W>(b))
        .zip(dst.chunks_exact_mut(W::SIZE))
    {
        let (a, b) = (W::load(a), W::load(b));
        if SUB {
            a.wrapping_sub(b)
        } else {
            a.wrapping_add(b)
        }
        .store(dst);
    }
}

/// The whole vectors of `V` of [`add_sub`]. Returns their bytes.
#[inline(always)]
fn add_sub_vectors<S: Simd, V: SimdBase<S>, const SUB: bool>(
    simd: S,
    a: &[u8],
    b: &[u8],
    dst: &mut [u8],
) -> usize {
    let width = size_of::<V>();
    let (a, b) = (a.chunks_exact(width), b.chunks_exact(width));
    for ((a, b), dst) in a.zip(b).zip(dst.chunks_exact_mut(width)) {
        let (a, b) = (load::<S, V>(simd, a), load::<S, V>(simd, b));
        store(if SUB { a - b } else { a + b }, dst);
    }
    dst.len() / width * width
}

/// Decodes each chunk: the first `lag` bytes of `src`, then `dst[k] = src[k] + dst[k - lag]`, word
/// by word, the running sums of the words `lag` bytes apart. `start` decodes the start of a chunk
/// and returns its length: the words after are added one by one.
#[inline(always)]
fn add_lagged<W: Word>(
    src: &[u8],
    dst: &mut [u8],
    chunk: usize,
    lag: usize,
    start: impl Fn(&[u8], &mut [u8]) -> usize,
) {
    for (src, dst) in src.chunks_exact(chunk).zip(dst.chunks_exact_mut(chunk)) {
        let mut k = start(src, dst);
        // Which lets the compiler drop the bounds checks of the loop
        assert!(W::SIZE <= lag && lag <= k && k <= dst.len());
        let src = &src[..dst.len()];
        while dst.len() - k >= W::SIZE {
            W::load(&src[k..])
                .wrapping_add(W::load(&dst[k - lag..]))
                .store(&mut dst[k..]);
            k += W::SIZE;
        }
    }
}

/// The start of [`add_lagged`] in vectors of `V`, each `src` plus the decoded vector `lag` bytes
/// back.
#[inline(always)]
fn add_lagged_vectors<S: Simd, V: SimdBase<S>>(
    simd: S,
    src: &[u8],
    dst: &mut [u8],
    lag: usize,
) -> usize {
    dst[..lag].copy_from_slice(&src[..lag]);
    let width = size_of::<V>();
    // Which lets the compiler drop the bounds checks of the loop
    assert!(width <= lag && lag <= dst.len());
    let src = &src[..dst.len()];
    let mut k = lag;
    while dst.len() - k >= width {
        let sum = load::<S, V>(simd, &src[k..]) + load::<S, V>(simd, &dst[k - lag..]);
        store(sum, &mut dst[k..]);
        k += width;
    }
    k
}

/// [`add_lagged`] row by row of `lag` bytes, each `src` plus the row before.
#[inline(always)]
fn add_rows<W: Word, S: Simd>(simd: S, src: &[u8], dst: &mut [u8], lag: usize) -> usize {
    dst[..lag].copy_from_slice(&src[..lag]);
    let (mut prev, mut rest) = dst.split_at_mut(lag);
    for src in src[lag..].chunks_exact(lag) {
        let (row, next) = rest.split_at_mut(lag);
        add_sub::<W, S, ADD>(simd, src, prev, row);
        (prev, rest) = (row, next);
    }
    dst.len()
}

/// [`add_lagged`] for a lag of less than a 128-bit block, of a run of at least one: each block takes
/// the running sums of its words `lag` bytes apart, plus the last `lag` decoded bytes before it,
/// repeated. Only where the byte swizzles are not emulated (see [`emulates_swizzles`]).
struct SumsWithinBlocks<S: Simd> {
    /// Byte swizzles moving a block up by `lag`, `2 * lag`, `4 * lag` and `8 * lag` bytes, moving
    /// zeros in (`pshufb`, `tbl` and the wasm swizzle do for an index of 0x80, which fearless_simd
    /// leaves to the platform): the steps of the running sums
    shifts: [u8x16<S>; 4],
    /// The byte swizzle repeating the last `lag` bytes of a block
    repeat_last: u8x16<S>,
}
impl<S: Simd> SumsWithinBlocks<S> {
    #[inline(always)]
    fn new(simd: S, lag: usize) -> Self {
        let up = |n: usize| u8x16::from_fn(simd, |i| if i >= n { (i - n) as u8 } else { 0x80 });
        Self {
            shifts: [up(lag), up(2 * lag), up(4 * lag), up(8 * lag)],
            repeat_last: u8x16::from_fn(simd, |i| (16 - lag + i % lag) as u8),
        }
    }

    /// The start of [`add_lagged`]: its whole blocks.
    #[inline(always)]
    fn add_lagged<W: Word>(&self, src: &[u8], dst: &mut [u8]) -> usize {
        let Self {
            shifts,
            repeat_last,
        } = *self;
        let simd = repeat_last.simd;
        let swizzle = |v: W::Block<S>, indices| {
            W::Block::<S>::from_bytes(v.to_bytes().swizzle_dyn_within_blocks(indices))
        };
        let mut prev = W::Block::<S>::splat(simd, W::default());
        for (src, dst) in src.chunks_exact(16).zip(dst.chunks_exact_mut(16)) {
            // A shift by `lag` bytes per step, doubling: as the lag is at least a word, the shifts
            // of 16 bytes or more, zeros, are skipped
            let mut sums = load::<S, W::Block<S>>(simd, src);
            sums += swizzle(sums, shifts[0]);
            if W::SIZE <= 4 {
                sums += swizzle(sums, shifts[1]);
            }
            if W::SIZE <= 2 {
                sums += swizzle(sums, shifts[2]);
            }
            if W::SIZE == 1 {
                sums += swizzle(sums, shifts[3]);
            }
            prev = sums + swizzle(prev, repeat_last);
            store(prev, dst);
        }
        dst.len() / 16 * 16
    }
}

/// Whether the byte swizzles of `simd` are emulated, byte by byte (SSE2 has no `pshufb`): slower
/// than words, and taking the indices modulo 16, so that an index of 0x80 moves no zero in.
#[inline(always)]
fn emulates_swizzles<S: Simd>(simd: S) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if matches!(simd.level(), SimdLevel::Sse2(_)) {
        return true;
    }
    simd.level().is_fallback()
}

/// The whole words of `bytes`.
#[inline(always)]
fn words<W: Word>(bytes: &[u8]) -> std::slice::ChunksExact<'_, u8> {
    bytes.chunks_exact(W::SIZE)
}

/// The vector at the start of `bytes`.
#[inline(always)]
fn load<S: Simd, V: SimdBase<S>>(simd: S, bytes: &[u8]) -> V {
    V::from_bytes(V::ByteVector::from_slice(simd, &bytes[..size_of::<V>()]))
}

/// Writes `v` at the start of `bytes`.
#[inline(always)]
fn store<S: Simd, V: SimdBase<S>>(v: V, bytes: &mut [u8]) {
    v.to_bytes().store_slice(&mut bytes[..size_of::<V>()]);
}

/// An unsigned int the differences are taken on, with its vectors.
trait Word: Copy + Default {
    const SIZE: usize;
    /// A 256-bit vector of words: wider ones are no faster, and need longer runs.
    type Vector<S: Simd>: SimdBase<S, Element = Self>;
    /// A 128-bit vector of words.
    type Block<S: Simd>: SimdBase<S, Element = Self, ByteVector = u8x16<S>>;
    fn load(bytes: &[u8]) -> Self;
    fn store(self, bytes: &mut [u8]);
    fn wrapping_add(self, other: Self) -> Self;
    fn wrapping_sub(self, other: Self) -> Self;
}
macro_rules! impl_word {
    ($T:ty, $vector:ident, $block:ident) => {
        impl Word for $T {
            const SIZE: usize = size_of::<$T>();
            type Vector<S: Simd> = $vector<S>;
            type Block<S: Simd> = $block<S>;
            #[inline(always)]
            fn load(bytes: &[u8]) -> Self {
                <$T>::from_le_bytes(bytes[..Self::SIZE].try_into().unwrap())
            }
            #[inline(always)]
            fn store(self, bytes: &mut [u8]) {
                bytes[..Self::SIZE].copy_from_slice(&self.to_le_bytes());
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
impl_word!(u8, u8x32, u8x16);
impl_word!(u16, u16x16, u16x8);
impl_word!(u32, u32x8, u32x4);
impl_word!(u64, u64x4, u64x2);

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
        let (chunk, stride) = (len * inner * W::SIZE, inner * W::SIZE);
        for (src, dst) in src.chunks_exact(chunk).zip(dst.chunks_exact_mut(chunk)) {
            dst[..stride].copy_from_slice(&src[..stride]);
            for k in (stride..chunk).step_by(W::SIZE) {
                W::load(&src[k..])
                    .wrapping_sub(W::load(&src[k - stride..]))
                    .store(&mut dst[k..]);
            }
        }
    }

    /// `encode_simd` and `decode_simd` at every SIMD level this CPU supports (not only the one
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
                            let n = outer * len * inner * W::SIZE;
                            let src = (0..n).map(|i| (i * 7 + i / 5) as u8).collect::<Vec<_>>();
                            let mut expected = vec![0u8; n];
                            encode_reference::<W>(&src, &mut expected, len, inner);
                            let mut encoded = vec![0u8; n];
                            simd.vectorize(|| {
                                encode_simd::<W, S>(simd, &src, &mut encoded, len, inner)
                            });
                            let level = std::any::type_name::<S>();
                            let case = format!("{level} size {} {outer}x{len}x{inner}", W::SIZE);
                            assert_eq!(encoded, expected, "encode {case}");
                            let mut decoded = vec![0u8; n];
                            simd.vectorize(|| {
                                decode_simd::<W, S>(simd, &encoded, &mut decoded, len, inner)
                            });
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
