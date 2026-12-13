use crate::codec::bit_shuffle::BitShuffleFilter;
use crate::codec::byte_shuffle::ByteShuffleFilter;
use crate::codec::{MAX_FILTERS, delta, dim_permute};
use crate::dimension::{DimArray, NDIM_MAX};
use crate::dtype::{Dtype, Dtyped};
use crate::error::{Result, ensure};
use crate::storage::BlockSize;
use crate::util::arrayvec::ArrayVec;
use crate::util::buf_pool::BufferPool;
use crate::util::{DimPermutation, UnsafeCopy};

/// A byte transform applied to block data before compression and reversed after decompression.
///
/// Filters rearrange the raw element bytes into a layout that compresses better. A pipeline of
/// filters is applied in order when encoding and in reverse order when decoding.
///
/// The dtype and block shape are provided to the filters, and may be changed by the filters.
/// For example [`ByteShuffle`](Filter::ByteShuffle) adds a leading dim, one per
/// byte of the element, a [`DimPermute`](Filter::DimPermute) permutes the shape, etc.
///
/// For most numeric workloads [`ByteShuffle`](Filter::ByteShuffle) is the right default: it is
/// fast and reliably improves the ratio by grouping bytes of the same significance across
/// elements (e.g. all the low bytes, then all the high bytes). [`BitShuffle`](Filter::BitShuffle)
/// does the same per bit, which can compress low-entropy data better at a higher CPU cost.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Filter {
    /// Groups bytes by their position within each element across a block.
    ///
    /// For a block of `n` elements with itemsize `k`, byte `i` of element `j` is placed at
    /// position `i * n + j` in the output. This makes runs of similar values in the same
    /// byte position contiguous, which Zstd can exploit for much better compression ratios
    /// on numeric data.
    ///
    /// The filters after it get dtype of u8 and shape `(k, *block_shape)`.
    ByteShuffle,
    /// Groups bits by their position within each element across a block.
    ///
    /// Compresses better than byte shuffle on data with low bit entropy (e.g. small integers
    /// stored in a wider type, or many repeated values), at a higher CPU cost to both encode
    /// and decode.
    ///
    /// The filters after it get the block as a 1-d run of u8 bytes.
    BitShuffle,
    /// Replaces each element with its difference from the element before it along `dim` of the
    /// block, which is small for smooth data.
    ///
    /// The difference is taken on the raw bits, so it is lossless for any dtype, floats included.
    Delta {
        /// The block dim to take the differences along.
        dim: u8,
    },
    /// Reorders the dims of each block, as
    /// [`Array::permute_dims`](crate::Array::permute_dims) does for an array: dim `i` of the
    /// output is dim `dims[i]` of the block. The filters after it see the permuted block shape.
    DimPermute {
        /// The block dim that becomes each output dim, a permutation of `0..ndim`.
        dims: DimPermutation,
    },
    //
    // CAREFUL: if you add new variants, make sure filters2unsafecopy is still correct
}
pub(crate) fn filters2unsafecopy<const N: usize>(
    filters: ArrayVec<Filter, N>,
) -> UnsafeCopy<ArrayVec<Filter, N>> {
    // CAREFUL: if you add new variants, make sure filters2unsafecopy is still correct
    // const { assert!(!std::mem::needs_drop::<Filter>()) };

    // SAFETY: a Filter is plain data with no drop or clone code, so a copy of its bytes is a clone
    unsafe { UnsafeCopy::new(filters) }
}

impl Filter {
    pub(crate) fn encode(
        &self,
        src: &[u8],
        dst: &mut [u8],
        layout: &FilterLayout<'_>,
        buf_pool: &BufferPool,
    ) {
        let (dtype, shape) = (layout.dtype, layout.shape);
        match self {
            Filter::ByteShuffle => ByteShuffleFilter.encode(src, dst, dtype, buf_pool),
            Filter::BitShuffle => BitShuffleFilter.encode(src, dst, dtype, buf_pool),
            Filter::Delta { dim } => {
                delta::encode(src, dst, dtype.itemsize() as usize, shape, *dim as usize)
            }
            Filter::DimPermute { dims } => dim_permute::encode(src, dst, dtype, shape, *dims),
        }
    }

    pub(crate) fn decode(
        &self,
        src: &[u8],
        dst: &mut [u8],
        layout: &FilterLayout<'_>,
        buf_pool: &BufferPool,
    ) {
        let (dtype, shape) = (layout.dtype, layout.shape);
        match self {
            Filter::ByteShuffle => ByteShuffleFilter.decode(src, dst, dtype, buf_pool),
            Filter::BitShuffle => BitShuffleFilter.decode(src, dst, dtype, buf_pool),
            Filter::Delta { dim } => {
                delta::decode(src, dst, dtype.itemsize() as usize, shape, *dim as usize)
            }
            Filter::DimPermute { dims } => dim_permute::decode(src, dst, dtype, shape, *dims),
        }
    }
}

pub(super) trait FilterImpl {
    fn encode(&self, src: &[u8], dst: &mut [u8], dtype: &Dtype, buf_pool: &BufferPool);
    fn decode(&self, src: &[u8], dst: &mut [u8], dtype: &Dtype, buf_pool: &BufferPool);
}

/// The dtype and block shape a filter gets as input.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FilterLayout<'a> {
    pub(crate) dtype: &'a Dtype,
    pub(crate) shape: &'a [BlockSize],
}
#[derive(Clone, Debug)]
pub(crate) struct FilterLayoutOwned {
    pub(crate) dtype: Dtype,
    pub(crate) shape: DimArray<BlockSize>,
}
#[derive(Clone, Debug)]
pub(crate) struct FiltersLayoutOwned(ArrayVec<FilterLayoutOwned, MAX_FILTERS>);
impl FiltersLayoutOwned {
    pub(crate) fn layouts(&self) -> ArrayVec<FilterLayout<'_>, MAX_FILTERS> {
        let mut layouts = ArrayVec::new();
        for owned in &self.0 {
            layouts.push(FilterLayout {
                dtype: &owned.dtype,
                shape: &owned.shape,
            });
        }
        layouts
    }

    /// The input layout of each filter: the `self` ones, or else the layout of a block of `dtype`
    /// and `block_shape`, the only one with at most one filter.
    pub(crate) fn get<'a>(
        slf: Option<&'a Self>,
        dtype: &'a Dtype,
        block_shape: &'a [BlockSize],
    ) -> ArrayVec<FilterLayout<'a>, MAX_FILTERS> {
        match slf {
            Some(slf) => slf.layouts(),
            None => {
                let mut layouts = ArrayVec::new();
                layouts.push(FilterLayout {
                    dtype,
                    shape: block_shape,
                });
                layouts
            }
        }
    }
}

/// Compute the input layout for each filter, taking into account the transformations applied by filters before it.
pub(crate) fn compute_filters_input_layout(
    filters: &[Filter],
    dtype: &Dtype,
    block_shape: &[BlockSize],
) -> Result<FiltersLayoutOwned> {
    let mut layout = FilterLayoutOwned {
        dtype: dtype.clone(),
        shape: DimArray::from_slice(block_shape).unwrap(),
    };
    let mut layouts = ArrayVec::new();
    for (i, filter) in filters.iter().enumerate() {
        layouts.push(layout.clone());
        let shape = &layout.shape;
        let itemsize = layout.dtype.itemsize();
        let is_last = i + 1 == filters.len();
        match filter {
            // The bytes dim is needed only by the filters after it
            Filter::ByteShuffle if !is_last => {
                ensure!(
                    shape.len() < NDIM_MAX,
                    InvalidArgument,
                    "No filter can follow a byte shuffle of a block of {NDIM_MAX} dims"
                );
                let mut bytes_shape = DimArray::from_slice(&[itemsize as BlockSize]).unwrap();
                for &len in shape {
                    bytes_shape.push(len);
                }
                layout.shape = bytes_shape;
                layout.dtype = u8::DTYPE;
            }
            Filter::ByteShuffle => {}
            Filter::BitShuffle => {
                let nbytes = shape.iter().product::<BlockSize>() * itemsize as BlockSize;
                layout.shape = DimArray::from_slice(&[nbytes]).unwrap();
                layout.dtype = u8::DTYPE;
            }
            Filter::Delta { dim } => ensure!(
                (*dim as usize) < shape.len(),
                InvalidArgument,
                "Delta dim {dim} is out of range for the {} block dims",
                shape.len()
            ),
            Filter::DimPermute { dims } => {
                let ndim = shape.len();
                ensure!(
                    dims.ndim() == ndim,
                    InvalidArgument,
                    "DimPermute dims {dims:?} are not a permutation of the {ndim} block dims"
                );
                layout.shape = dims.iter().map(|d| shape[d]).collect();
            }
        }
    }
    if filters.is_empty() {
        layouts.push(layout);
    }
    Ok(FiltersLayoutOwned(layouts))
}

#[cfg(test)]
pub(super) mod tests {
    use crate::codec::filter::FilterImpl;
    use crate::dtype::Dtyped;
    use crate::util::buf_pool::BufferPool;
    use crate::util::gen_data_bytes_from_slice;

    pub(crate) fn test_roundtrip<F, T>(items: &[T])
    where
        F: FilterImpl + Default,
        T: Dtyped,
    {
        let data = gen_data_bytes_from_slice::<T>(items);
        let src = data.as_slice();
        let dtype = T::DTYPE;
        let buf_pool = BufferPool::new();
        let mut encoded = vec![0u8; src.len()];
        F::default().encode(src, &mut encoded, &dtype, &buf_pool);
        let mut decoded = vec![0u8; src.len()];
        F::default().decode(&encoded, &mut decoded, &dtype, &buf_pool);
        assert_eq!(decoded, src);
    }

    /// Shared proptest driver for filter tests.
    ///
    /// Generic over the dtype only, with the per-filter check passed as a fn pointer, to
    /// avoid per-filter monomorphization.
    #[inline(never)]
    pub(crate) fn run_bytes_proptest<T>(check: fn(&[T]))
    where
        T: crate::util::ScalarStrategy,
    {
        let strategy = proptest::collection::vec(
            <T as crate::util::ScalarStrategy>::any_strategy(),
            0..=1000usize,
        );
        let mut runner =
            proptest::test_runner::TestRunner::new(proptest::test_runner::Config::default());
        runner
            .run(&strategy, |data| {
                check(&data);
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn layouts_follow_the_filters() {
        use crate::codec::filter::{Filter, compute_filters_input_layout};
        use crate::dtype::Dtype;
        use crate::util::DimPermutation;

        let shapes = |filters: &[Filter], dtype: &Dtype, block_shape: &[u32]| {
            let stored = compute_filters_input_layout(filters, dtype, block_shape).unwrap();
            stored
                .layouts()
                .iter()
                .map(|l| (l.dtype.itemsize(), l.shape.to_vec()))
                .collect::<Vec<_>>()
        };
        let filters = [
            Filter::DimPermute {
                dims: DimPermutation::from_slice(&[1, 0]).unwrap(),
            },
            Filter::ByteShuffle,
            Filter::Delta { dim: 2 },
            Filter::BitShuffle,
        ];
        let expected = [
            (4, vec![16, 3]),
            (4, vec![3, 16]),
            (1, vec![4, 3, 16]),
            (1, vec![4, 3, 16]),
        ];
        assert_eq!(shapes(&filters, &f32::DTYPE, &[16, 3]), expected);
        let expected = [
            (1, vec![16, 3]),
            (1, vec![3, 16]),
            (1, vec![1, 3, 16]),
            (1, vec![1, 3, 16]),
        ];
        assert_eq!(shapes(&filters, &u8::DTYPE, &[16, 3]), expected);

        // No room for the bytes dim of an 8-dim block, so a byte shuffle must be its last filter
        let block_shape = [2, 3, 1, 1, 1, 1, 4, 5];
        for filters in [
            vec![Filter::ByteShuffle],
            vec![Filter::BitShuffle, Filter::ByteShuffle],
            vec![Filter::Delta { dim: 7 }, Filter::ByteShuffle],
        ] {
            assert!(compute_filters_input_layout(&filters, &u16::DTYPE, &block_shape).is_ok());
        }
        let filters = [Filter::ByteShuffle, Filter::BitShuffle];
        let err = compute_filters_input_layout(&filters, &u16::DTYPE, &block_shape).unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArgument);
        // Single bytes get a bytes dim too
        assert!(compute_filters_input_layout(&filters, &u8::DTYPE, &block_shape).is_err());
    }
}
