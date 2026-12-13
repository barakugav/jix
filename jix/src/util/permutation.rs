use std::num::NonZero;

use crate::util::{DimBitmap, Unaligned};
use crate::{DimArray, DimIdx, NDIM_MAX};

/// A permutation of the dims `0..ndim`: a sequence that holds each of them exactly once, for up
/// to [`NDIM_MAX`](crate::NDIM_MAX) dims.
///
/// It can stand for a reordering of the dims, as in
/// [`Array::permute_dims`](crate::Array::permute_dims), where position `i` holds the input dim
/// that becomes output dim `i`, or for an order over the dims, such as a memory layout listed from
/// the outermost dim to the innermost.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct DimPermutation {
    //  0-23: permutation bits, 3 bits per dim, 8 dims max
    // 24-27: ndim
    // 28-30: unused
    //    31: always 1
    repr: Unaligned<NonZero<u32>>,
}
impl DimPermutation {
    /// Creates a permutation from its dims in order, or `None` if `permutation` does not hold each
    /// of `0..permutation.len()` exactly once or has more than [`NDIM_MAX`](crate::NDIM_MAX) dims.
    pub fn from_slice(permutation: &[usize]) -> Option<Self> {
        Self::try_from_iter(permutation.iter().copied())
    }

    /// Like [`from_slice`](Self::from_slice), from an iterator.
    pub fn try_from_iter(iter: impl IntoIterator<Item = usize>) -> Option<Self> {
        let mut permutation_bits = 0u32;
        let mut seen = DimBitmap::filled(NDIM_MAX, false);
        for (i, dim) in iter.into_iter().enumerate() {
            if dim >= NDIM_MAX || seen.get(dim) {
                return None;
            }
            seen.set(dim, true);
            debug_assert!((dim & !bit_mask(3)) == 0);
            permutation_bits |= (dim as u32) << (i * 3);
        }
        let ndim = seen.count_ones();
        if let Some(highest) = seen.highest()
            && highest + 1 != ndim
        {
            return None;
        }
        debug_assert!(permutation_bits & !bit_mask(24) == 0);

        let value = permutation_bits | ((ndim as u32) << 24) | (1 << 31);
        let repr = Unaligned(NonZero::new(value).unwrap());
        Some(DimPermutation { repr })
    }

    /// Like [`from_slice`](Self::from_slice), from a slice of [`DimIdx`].
    pub(crate) fn from_dims(arr: &[DimIdx]) -> Option<Self> {
        Self::try_from_iter(arr.iter().map(|&dim| dim as usize))
    }

    /// The identity permutation `0..ndim`.
    ///
    /// Panics if `ndim` is more than
    /// [`NDIM_MAX`](crate::NDIM_MAX).
    pub fn identity(ndim: usize) -> Self {
        Self::try_from_iter(0..ndim).unwrap()
    }

    /// Whether the dims are in ascending order, `0..ndim`.
    pub fn is_identity(&self) -> bool {
        *self == Self::identity(self.ndim())
    }

    /// The inverse permutation: position `d` of it holds the position of dim `d` in `self`.
    pub fn inverse(&self) -> Self {
        let mut inverse = [0; NDIM_MAX];
        for (i, dim) in self.iter().enumerate() {
            inverse[dim] = i;
        }
        Self::from_slice(&inverse[..self.ndim()]).unwrap()
    }

    /// The number of dims.
    pub fn ndim(&self) -> usize {
        let repr = self.repr.get().get();
        let ndim = ((repr >> 24) & 0xf) as usize;
        unsafe { std::hint::assert_unchecked(ndim <= NDIM_MAX) };
        ndim
    }

    /// The dim at position `i`, or `None` if `i >= ndim`.
    pub fn get(&self, i: usize) -> Option<usize> {
        if i >= self.ndim() {
            return None;
        }
        let repr = self.repr.get().get();
        Some(((repr >> (i * 3)) & 0x7) as usize)
    }

    /// The dims, in order.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = usize> + ExactSizeIterator {
        (0..self.ndim()).map(|i| self.get(i).unwrap())
    }

    /// The dims, in order, as a `Vec`.
    pub fn to_vec(&self) -> Vec<usize> {
        self.iter().collect()
    }

    /// The dims, in order, as a [`DimArray`].
    pub(crate) fn to_dim_array(self) -> DimArray<DimIdx> {
        self.iter().map(|dim| dim as DimIdx).collect()
    }
}

impl core::fmt::Debug for DimPermutation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

fn bit_mask<T>(size: T) -> T
where
    T: core::ops::Shl<Output = T> + core::ops::Sub<Output = T> + From<u8>,
{
    (T::from(1) << size) - T::from(1)
}

#[cfg(test)]
mod tests {
    use super::DimPermutation;

    #[test]
    fn new_and_get() {
        for dims in [
            vec![],
            vec![0],
            vec![1, 0],
            vec![2, 0, 1],
            (0..8).rev().collect(),
        ] {
            let perm = DimPermutation::from_slice(&dims).unwrap();
            assert_eq!(perm.ndim(), dims.len());
            assert_eq!(perm.to_vec(), dims);
            assert_eq!(perm.get(dims.len()), None);
            assert_eq!(
                perm.iter().rev().collect::<Vec<_>>(),
                dims.iter().rev().copied().collect::<Vec<_>>()
            );
            let dim_array = perm.to_dim_array();
            assert_eq!(DimPermutation::from_dims(&dim_array), Some(perm));
            let inverse = perm.inverse();
            for (i, dim) in perm.iter().enumerate() {
                assert_eq!(inverse.get(dim), Some(i));
            }
            assert_eq!(inverse.inverse(), perm);
            assert_eq!(
                perm.is_identity(),
                perm == DimPermutation::identity(dims.len())
            );
        }
        for ndim in 0..=8 {
            let identity = DimPermutation::identity(ndim);
            assert!(identity.is_identity());
            assert_eq!(identity.to_vec(), (0..ndim).collect::<Vec<_>>());
        }
        for dims in [vec![1], vec![0, 0], vec![0, 2], (0..9).collect()] {
            assert_eq!(DimPermutation::from_slice(&dims), None, "{dims:?}");
        }
    }
}
