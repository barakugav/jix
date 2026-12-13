use crate::storage::BlockSize;

/// Replaces each element with its difference from the element before it along `dim`, keeping the
/// first one. The elements are taken as unsigned ints of their size, and wrap.
pub(super) fn encode(src: &[u8], dst: &mut [u8], itemsize: usize, shape: &[BlockSize], dim: usize) {
    let (len, inner) = len_inner(shape, dim);
    match itemsize {
        2 => encode_impl::<u16>(src, dst, len, inner),
        4 => encode_impl::<u32>(src, dst, len, inner),
        8 => encode_impl::<u64>(src, dst, len, inner),
        _ => encode_impl::<u8>(src, dst, len, inner * itemsize),
    }
}

pub(super) fn decode(src: &[u8], dst: &mut [u8], itemsize: usize, shape: &[BlockSize], dim: usize) {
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

/// Each chunk of `len * inner` words is a `(len, inner)` matrix, and word `k` of it lags `inner`
/// words behind.
fn encode_impl<W: Word>(src: &[u8], dst: &mut [u8], len: usize, inner: usize) {
    assert_eq!(src.len(), dst.len());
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

fn decode_impl<W: Word>(src: &[u8], dst: &mut [u8], len: usize, inner: usize) {
    assert_eq!(src.len(), dst.len());
    let (chunk, stride) = (len * inner * W::SIZE, inner * W::SIZE);
    for (src, dst) in src.chunks_exact(chunk).zip(dst.chunks_exact_mut(chunk)) {
        dst[..stride].copy_from_slice(&src[..stride]);
        for k in (stride..chunk).step_by(W::SIZE) {
            W::load(&src[k..])
                .wrapping_add(W::load(&dst[k - stride..]))
                .store(&mut dst[k..]);
        }
    }
}

trait Word: Copy {
    const SIZE: usize;
    fn load(bytes: &[u8]) -> Self;
    fn store(self, bytes: &mut [u8]);
    fn wrapping_add(self, other: Self) -> Self;
    fn wrapping_sub(self, other: Self) -> Self;
}
macro_rules! impl_word {
    ($($T:ty),*) => {$(
        impl Word for $T {
            const SIZE: usize = size_of::<$T>();
            fn load(bytes: &[u8]) -> Self {
                <$T>::from_le_bytes(bytes[..Self::SIZE].try_into().unwrap())
            }
            fn store(self, bytes: &mut [u8]) {
                bytes[..Self::SIZE].copy_from_slice(&self.to_le_bytes());
            }
            fn wrapping_add(self, other: Self) -> Self {
                <$T>::wrapping_add(self, other)
            }
            fn wrapping_sub(self, other: Self) -> Self {
                <$T>::wrapping_sub(self, other)
            }
        }
    )*};
}
impl_word!(u8, u16, u32, u64);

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
}
