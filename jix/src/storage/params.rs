use std::sync::{Arc, LazyLock};

use crate::codec::{Codec, CodecParams, Filter};
use crate::context::CacheScope;
use crate::dtype::{Dtype, Itemsize};
use crate::error::{
    Result, check_dtype_size_nonzero, check_ndim, check_shape_overflow, ensure, error,
};
use crate::storage::cache_id::{ArrayCacheId, ArrayCacheIdSet};
use crate::storage::compact::BlockSize;
use crate::util::{
    DimArray, DimBitmap, DimIdx, DimPermutation, Idx, IterExt, ScaleWeight, scale_read_shape,
};
use crate::{Array, BLOCK_SIZE_BYTES_MAX, Dimension, NDIM_MAX, StorageBase, dim_arr};

const ELEMENT_COST_MAX: f32 = u64::MAX as f32; // 2^64

/// Target byte range `(min, max)` for a single read region: a hint for how much data a read pass
/// pulls through memory. See [`ReadParams::set_read_size`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReadSize {
    pub(crate) min: u64,
    pub(crate) max: u64,
}

impl ReadSize {
    pub(crate) fn new(min: u64, max: u64) -> Self {
        let limit = isize::MAX as u64 / 2;
        let min = min.clamp(1, limit);
        let max = max.clamp(min, limit);
        Self { min, max }
    }

    /// The range expressed in element counts for `itemsize`, each floored at 1.
    #[inline]
    pub(crate) fn nitems(self, itemsize: Itemsize) -> (u64, u64) {
        debug_assert!(itemsize > 0, "itemsize must be non-zero");
        let itemsize = itemsize as u64;
        ((self.min / itemsize).max(1), (self.max / itemsize).max(1))
    }
}

/// A range derived from the L1 and L2 cache sizes.
impl Default for ReadSize {
    fn default() -> Self {
        static DEFAULT: LazyLock<ReadSize> = LazyLock::new(|| {
            let cache_sizes = crate::util::cpu_cache::cache_sizes();
            let l2 = cache_sizes.l2 as u64;
            let read_size_min = std::cmp::max(cache_sizes.l1_data as u64 / 2, l2 / 16);
            let read_size_max = l2 / 2;
            ReadSize::new(read_size_min, read_size_max)
        });
        *DEFAULT
    }
}

/// Parameters controlling how reads are performed, independent of how the data was written.
///
/// A [`Context`](crate::Context) holds the params its reads use. An array holds the params
/// that its reads without a context use, see [`Array::read_params`]; set them on a compact or plain
/// array with [`Array::read_params_mut`], and the lazy views built on it inherit them.
///
/// # Examples
///
/// ```
/// use jix::{Array, Context};
///
/// let mut a = Array::plain_ndarray(ndarray::Array1::<i32>::zeros(100))?;
/// a.read_params_mut().set_read_size((64, 128));
///
/// // new_for_array() starts from the read params of the array, and can override them.
/// let mut context = Context::new_for_array(&a)?;
/// assert_eq!(context.read_params().read_size(), (64, 128));
/// context.read_params_mut().set_read_size((16, 32));
/// # Ok::<(), jix::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadParams {
    pub(crate) read_size: ReadSize,
}

impl Default for ReadParams {
    #[inline]
    fn default() -> Self {
        Self {
            read_size: ReadSize::default(),
        }
    }
}

impl ReadParams {
    pub(crate) fn default_for_block_size(block_size: u64) -> Self {
        let read_size = ReadSize::default();
        let read_size = ReadSize::new(read_size.min.max(block_size), read_size.max);
        Self { read_size }
    }

    /// The target byte range `(min, max)` for a single read region, see
    /// [`set_read_size`](Self::set_read_size).
    #[inline]
    pub fn read_size(&self) -> (u64, u64) {
        (self.read_size.min, self.read_size.max)
    }

    /// Sets the target byte range `(min, max)` for a single read region. `min` is raised to at
    /// least 1 and `max` to at least `min`.
    ///
    /// A read region is the rectangular slab the engine pulls and decompresses in one pass when
    /// materializing a lazy pipeline or a sub-region read. Its shape is derived by scaling the
    /// storage block shape toward this byte budget:
    ///
    /// - `max` is the *scale-down ceiling*: an oversized read shape is shrunk until it fits
    ///   within `max`.
    /// - `min` is the *scale-up floor*: a read shape is then grown up to `min`, or up to
    ///   `2 * max` along a dimension the data is duplicated along (e.g. a broadcast one).
    ///
    /// When the source array's block grid differs from the output's, a read that straddles
    /// source blocks decompresses whole blocks for a partial slice, and neighboring reads
    /// decompress the same block again. Larger regions span more blocks per call and dilute that
    /// waste; `max` bounds their cache footprint.
    ///
    /// The default is a range chosen according to the CPU cache sizes.
    pub fn set_read_size(&mut self, size_hint: (u64, u64)) {
        self.read_size = ReadSize::new(size_hint.0, size_hint.1);
    }
}

/// Mutable access to the [`ReadParams`] of a compact or plain storage, and of pointers to them.
///
/// An [`Array`] of such a storage has the same method, [`Array::read_params_mut`].
pub trait StorageReadParamsMut: crate::util::Sealed {
    /// See [`Array::read_params_mut`].
    fn read_params_mut(&mut self) -> &mut ReadParams;
}

impl<S: StorageReadParamsMut> StorageReadParamsMut for &mut S {
    #[inline]
    fn read_params_mut(&mut self) -> &mut ReadParams {
        (**self).read_params_mut()
    }
}

impl<S: StorageReadParamsMut> StorageReadParamsMut for Box<S> {
    #[inline]
    fn read_params_mut(&mut self) -> &mut ReadParams {
        (**self).read_params_mut()
    }
}

/// Parameters for writing a block-compressed array: its block layout and codec.
///
/// `CompactParams` groups two independent sets of configuration:
///
/// - **Codec** - the compression configuration applied when encoding blocks for a new array, set
///   via [`codec`](Self::codec), [`level`](Self::level) and [`filters`](Self::filters). It affects
///   the compression ratio and CPU cost, not the block layout.
/// - **Block layout** - the nd-block shape the array is divided into, each block compressed
///   independently, set via [`block_shape`](Self::block_shape) or computed from
///   [`block_size`](Self::block_size). It is critical for performance and should match the access
///   pattern of your workload.
///
/// # When are params applied?
///
/// - When a new array is constructed, such as via [`Array::compact_ndarray`]: the data is split
///   into blocks per the block layout, and each block is compressed with the codec, level and
///   filters.
/// - When an array is copied, such as via [`Array::compact`] or [`Array::compact_with`]: unset
///   params are inherited from the source array. A compact source (not a lazy view) keeps its
///   block shape and codec. A lazy view (e.g. from `Add`, `Reshape`) takes the codec of the first
///   compact array it reads (the default codec if it reads none), and derives its block layout
///   from its inputs by an approximate heuristic that tries to keep user-set params. The ops that
///   change the dims (reductions, `Reshape`, `PermuteDims`, `InsertDim`, `RemoveDim`, `Stack`)
///   reset filters that operate on a specific dim ([`Filter::Delta`], [`Filter::DimPermute`]) to
///   the default filters, keeping the rest of the codec. Shape ops (e.g. `Reshape`, `PermuteDims`)
///   are especially likely to change the block layout - consider passing explicit params to
///   `compact_with` after them, or checking that the resulting block layout suits your access
///   pattern. The new array also keeps the source's read size (see [`ReadParams::set_read_size`]).
///
/// # Recommended usage
///
/// Use `CompactParams::new()` (equivalent to `CompactParams::default()`) for most cases: the
/// defaults select a block shape according to the CPU cache sizes and use Zstd level 3 with byte
/// shuffling. For latency-sensitive workloads with a known access pattern, set `block_shape`
/// explicitly.
///
/// ```
/// use jix::Array;
/// use jix::storage::CompactParams;
///
/// // Construct an array with a specific block shape.
/// let data = ndarray::Array2::<f32>::zeros((1024, 1024));
/// let za = Array::compact_ndarray_with(&data, CompactParams::new().block_shape(&[64, 64])?)?;
///
/// // After a shape-changing op, pin the block shape explicitly.
/// let out_params = CompactParams::new().block_shape(&[128, 128])?;
/// let transposed = za.permute_dims(&[1, 0]).compact_with(out_params)?;
/// # Ok::<(), jix::Error>(())
/// ```
#[derive(Clone, Default, Debug)]
pub struct CompactParams {
    pub(crate) block_shape: Option<DimArray<BlockSize>>,
    pub(crate) block_shape_fixed_dims: Option<DimBitmap>,
    pub(crate) block_size: Option<u64>,
    pub(crate) codec_params: Option<CodecParams>,
    pub(crate) read_params: Option<ReadParams>, // inherited from a source array
}

impl CompactParams {
    /// Creates a new `CompactParams` with all fields unset (equivalent to [`Default::default()`]).
    ///
    /// The block layout is automatically selected according to cache size heuristics when not set
    /// explicitly.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the explicit storage block shape, in items per dimension.
    ///
    /// When set, the array is stored in nd-blocks of exactly this shape, except that a block dim
    /// larger than the array is clamped to the array's length in that dim. This overrides any
    /// auto-computed shape.
    ///
    /// The block shape is kept as is when the array, or a lazy view over it, is compacted again
    /// without a new block shape, except along dims where an op makes the block length
    /// irrelevant, such as a broadcast dim.
    ///
    /// Fails with `TooManyDimensions` if given more than [`NDIM_MAX`](crate::NDIM_MAX) entries.
    pub fn block_shape(mut self, block_shape: &[BlockSize]) -> Result<Self> {
        check_ndim(block_shape.len())?;
        self.block_shape = Some(DimArray::from_slice(block_shape).unwrap());
        Ok(self)
    }

    /// Sets, per dimension, whether that dimension of [`block_shape`](Self::block_shape) is
    /// fixed.
    ///
    /// A fixed dimension (`true`) keeps its exact block length when the block shape is later
    /// rescaled. A non-fixed one (`false`) may be resized to fit the target block size, e.g. after
    /// an operation that makes its original length irrelevant (a broadcast or reduced dimension).
    ///
    /// `fixed` must have one entry per dimension. A block shape is required: set with
    /// [`block_shape`](Self::block_shape) or inherited from the source in [`Array::compact_with`].
    /// When unset, a block shape set with `block_shape` is all-fixed, an inherited one keeps the
    /// source's fixed dims, and an auto-computed one is all-non-fixed. An inherited block shape
    /// larger than the maximum block size has no fixed dim.
    ///
    /// Fails with `TooManyDimensions` if given more than [`NDIM_MAX`](crate::NDIM_MAX) entries.
    #[allow(dead_code)]
    pub(crate) fn block_shape_fixed_dims(mut self, fixed: &[bool]) -> Result<Self> {
        check_ndim(fixed.len())?;
        self.block_shape_fixed_dims = Some(fixed.iter().copied().collect());
        Ok(self)
    }

    /// Sets the target block size in bytes, used when auto-computing the block shape.
    ///
    /// When `block_shape` is not set, the block shape is chosen so that each block is
    /// approximately this many bytes. That includes recomputing a block shape inherited from a
    /// source whose own block shape was auto-computed, and resizing the dims of an inherited block
    /// shape that an op made irrelevant, such as a broadcast dim. A block shape set with
    /// [`block_shape`](Self::block_shape), here or on the source, is kept as is. The default is a
    /// size chosen according to the CPU cache sizes.
    #[must_use]
    pub fn block_size(mut self, size_hint: u64) -> Self {
        self.block_size = Some(size_hint);
        self
    }

    /// Sets the compression codec used when writing blocks.
    ///
    /// Defaults to [`Codec::Zstd`] when not set.
    ///
    /// The codec, level, filters and [byte plane split](Self::split_byte_planes) are inherited
    /// only as a group: setting any of them resets the others to their defaults.
    #[must_use]
    pub fn codec(mut self, codec: Codec) -> Self {
        self.codec_params
            .get_or_insert_with(CodecParams::default)
            .codec(codec);
        self
    }

    /// Set the compression level.
    ///
    /// Higher levels trade CPU time for better compression ratios. For zstd, level 3 is the
    /// default.
    ///
    /// The codec, level, filters and [byte plane split](Self::split_byte_planes) are inherited
    /// only as a group: setting any of them resets the others to their defaults.
    ///
    /// Fails with `InvalidArgument` if `level` does not fit in an `i8`.
    pub fn level(mut self, level: i32) -> Result<Self> {
        self.codec_params
            .get_or_insert_with(CodecParams::default)
            .level(level)?;
        Ok(self)
    }

    /// Sets the pre-compression filter pipeline (up to 4 filters).
    ///
    /// Filters are applied in order before compression and reversed after decompression. For most
    /// numeric dtypes [`Filter::ByteShuffle`] (the default) gives a good ratio improvement at low
    /// cost; [`Filter::BitShuffle`] can do better on low-entropy data at higher CPU cost. Pass an
    /// empty slice to disable filtering.
    ///
    /// The codec, level, filters and [byte plane split](Self::split_byte_planes) are inherited
    /// only as a group: setting any of them resets the others to their defaults.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArgument` if `filters` contains more than 4 elements.
    pub fn filters(mut self, filters: &[Filter]) -> Result<Self> {
        self.codec_params
            .get_or_insert_with(CodecParams::default)
            .filters(filters)?;
        Ok(self)
    }

    /// Sets whether to compress each plane of a block on its own. Off by default.
    ///
    /// The planes are the slices along dim 0 of the data Zstd gets, the output of the last filter:
    /// one per byte of the element after a [`Filter::ByteShuffle`], or one per index of the first
    /// block dim with no filters. Data of one dim, such as the output of a [`Filter::BitShuffle`],
    /// or of more than 65535 planes is not split.
    ///
    /// The planes can have very different stats, such as the skewed high bytes and the noisy low
    /// bytes of floats. Zstd codes the literals of up to 128 KiB with one table, so it shares a
    /// table between the planes of a block unless they are split. Splitting often compresses
    /// better, mainly when the planes are smaller than 128 KiB, but each plane costs a few bytes
    /// of its own, so many tiny planes compress worse. Encoding may be slower, decoding is usually
    /// the same.
    ///
    /// The codec, level, filters and byte plane split are inherited only as a group: setting any
    /// of them resets the others to their defaults.
    #[must_use]
    pub fn split_byte_planes(mut self, split: bool) -> Self {
        self.codec_params
            .get_or_insert_with(CodecParams::default)
            .split_byte_planes(split);
        self
    }

    /// Fills in any unset fields in `self` from `array`'s storage spec.
    ///
    /// Fields that are already set in `self` are not overwritten. This mirrors what
    /// [`Array::compact_with`] does internally, and is useful when building params that should
    /// inherit most settings from an existing array while overriding specific ones.
    #[allow(unused)]
    pub(crate) fn inherit_unset_from_array<S>(&mut self, array: &Array<S>)
    where
        S: StorageBase,
    {
        self.inherit_unset_from_spec(&array.storage().spec(), array.dtype());
    }

    pub(crate) fn inherit_unset_from_spec(&mut self, spec: &ArraySpec<'_>, dtype: &Dtype) {
        if self.codec_params.is_none() {
            self.codec_params = spec.codec_params().cloned();
        }

        if self.block_shape.is_none() {
            let block_shape = spec.block_shape();
            let mut block_shape_fixed_dims = self
                .block_shape_fixed_dims
                .unwrap_or(spec.block_shape_fixed_dims());

            let block_bytes = block_shape
                .iter()
                .map(|&b| b as u64)
                .chain([dtype.itemsize() as u64])
                .try_shape_product();
            // If the block size exceeds the maximum allowed, enabled block shape scaling
            if block_bytes.is_none_or(|n| n > BLOCK_SIZE_BYTES_MAX)
                // if len is wrong, keep as is for later failure
                && block_shape_fixed_dims.len() == block_shape.len()
            {
                block_shape_fixed_dims = DimBitmap::filled(block_shape.len(), false);
            }

            self.block_shape = Some(block_shape.clone());
            self.block_shape_fixed_dims = Some(block_shape_fixed_dims);
        }
        self.block_size.get_or_insert(spec.block_size());
        self.read_params
            .get_or_insert_with(|| spec.read_params().clone());
    }

    /// Resolve and validate the block geometry of `self` for an array of `shape` and `dtype`.
    ///
    /// Fields left `None` are auto-computed:
    ///
    /// - `block_shape` - chosen so that each block is approximately `block_size` bytes. Block dims
    ///   longer than the array are clamped to it in any case.
    /// - `block_shape_fixed_dims` - requires `block_shape`. Defaults to all-fixed for an explicit
    ///   `block_shape` and all-non-fixed for an auto-computed one. Non-fixed dims are rescaled
    ///   toward `block_size`. See [`DimBitmap`].
    /// - `block_size` - the L1 data cache size, capped at `BLOCK_SIZE_BYTES_MAX`.
    /// - `read_params` - a read size derived from the L1 and L2 cache sizes, with a minimum of at
    ///   least `block_size` and one block.
    ///
    /// # Errors
    ///
    /// - `TooManyDimensions` if `shape` has more than [`NDIM_MAX`](crate::NDIM_MAX) dims.
    /// - `UnsupportedDtype` if `dtype` has itemsize 0.
    /// - `InvalidArgument` if `block_shape_fixed_dims` is set without `block_shape`, if either
    ///   does not have one entry per dim, if a block dim is 0, or if a block is larger than
    ///   `BLOCK_SIZE_BYTES_MAX` bytes.
    /// - `InvalidShapeOperation` if `shape` overflows, or `shape` padded to the block shape has too
    ///   many items.
    pub(crate) fn tune(&mut self, shape: &[u64], dtype: &Dtype) -> Result<()> {
        let block_shape = self.block_shape.clone();
        let block_shape_fixed_dims = self.block_shape_fixed_dims;

        let ndim = shape.len();
        check_ndim(ndim)?;
        let itemsize = dtype.itemsize() as u64;
        check_dtype_size_nonzero(dtype)?;
        check_shape_overflow(shape, itemsize)?;

        let cache_sizes = crate::util::cpu_cache::cache_sizes();

        ensure!(
            block_shape_fixed_dims.is_none() || block_shape.is_some(),
            InvalidArgument,
            "block_shape_fixed_dims is specified but block_shape is not specified"
        );
        let block_shape_fixed_dims = block_shape_fixed_dims
            .unwrap_or_else(|| DimBitmap::filled(ndim, block_shape.is_some()));
        ensure!(
            ndim == block_shape_fixed_dims.len(),
            InvalidArgument,
            "ndim does not match block_shape_fixed_dims length: expected {}, got {}",
            ndim,
            block_shape_fixed_dims.len()
        );
        let fixed_block_shape = block_shape_fixed_dims.all();
        let block_size = self
            .block_size
            .unwrap_or(cache_sizes.l1_data as u64)
            .min(BLOCK_SIZE_BYTES_MAX);
        // Compute block shape
        let mut block_shape = block_shape.unwrap_or_else(|| {
            Self::scale_block_shape(
                &dim_arr(ndim, |_| 1),
                &dim_arr(ndim, |_| true),
                block_size / itemsize,
                shape,
            )
        });
        ensure!(
            ndim == block_shape.len(),
            InvalidArgument,
            "ndim does not match block_shape length: expected {}, got {}",
            ndim,
            block_shape.len()
        );
        // Clamp block dims that exceed the array to the array boundary
        for (b, &s) in block_shape.iter_mut().zip(shape) {
            *b = (*b as u64).min(s.max(1)) as BlockSize;
        }
        // Scale block_shape up to block_size
        if !fixed_block_shape {
            ensure!(
                (0..ndim).all(|dim| !block_shape_fixed_dims.get(dim)
                    || (block_shape[dim] > 0 && block_shape[dim] as u64 <= shape[dim].max(1))),
                InvalidArgument,
                "block_shape {:?} is invalid for array shape {:?}",
                block_shape,
                shape
            );
            block_shape = Self::scale_block_shape(
                &dim_arr(ndim, |dim| {
                    if block_shape_fixed_dims.get(dim) {
                        block_shape[dim]
                    } else {
                        1
                    }
                }),
                &dim_arr(ndim, |dim| !block_shape_fixed_dims.get(dim)),
                block_size / itemsize,
                shape,
            );
        }
        ensure!(
            block_shape
                .iter()
                .zip(shape)
                .all(|(&b, &s)| b > 0 && b as u64 <= s.max(1)),
            InvalidArgument,
            "block_shape {:?} is invalid for array shape {:?}",
            block_shape,
            shape
        );
        let block_bytes = block_shape
            .iter()
            .map(|&b| b as u64)
            .chain([itemsize])
            .try_shape_product()
            .filter(|&n| n <= BLOCK_SIZE_BYTES_MAX)
            .ok_or_else(|| {
                error!(
                    InvalidArgument,
                    "block_shape {:?} with itemsize {} exceeds the maximum of {} bytes per block",
                    block_shape,
                    itemsize,
                    BLOCK_SIZE_BYTES_MAX
                )
            })?;
        // The archive reader checks this, so a written array can always be read back
        let padded_shape = shape
            .iter()
            .zip(&block_shape)
            .map(|(&s, &b)| s.next_multiple_of(b as u64));
        ensure!(
            padded_shape.try_shape_product().is_some(),
            InvalidShapeOperation,
            "shape {shape:?} padded to block_shape {block_shape:?} has too many items"
        );
        let block_size = block_size.max(1);
        // Read at least one block
        let read_size_min = block_size.max(block_bytes);
        self.read_params
            .get_or_insert_with(|| ReadParams::default_for_block_size(read_size_min));

        self.block_shape = Some(block_shape);
        self.block_shape_fixed_dims = Some(block_shape_fixed_dims);
        self.block_size = Some(block_size);
        Ok(())
    }

    fn scale_block_shape(
        block_shape: &[BlockSize],
        scale_dim: &[bool],
        block_size_max: u64,
        shape: &[u64],
    ) -> DimArray<BlockSize> {
        let ndim = shape.len();
        let mut volume = block_shape.iter().map(|&b| b as u64).product::<u64>();
        let mut scaled_block_shape = (0..ndim)
            .rev()
            .map(|dim| {
                let mut block_len = block_shape[dim];
                if scale_dim[dim] {
                    block_len =
                        Self::block_len_heuristic(block_len, shape[dim], block_size_max, volume);
                    volume = volume / (block_shape[dim].max(1) as u64) * block_len as u64;
                };
                block_len
            })
            .collect::<DimArray<_>>();
        scaled_block_shape.reverse();
        scaled_block_shape
    }

    fn block_len_heuristic(
        base_block_len: BlockSize,
        dim_len: u64,
        max_volume: u64,
        inner_block_volume: u64,
    ) -> BlockSize {
        if dim_len <= 1 {
            return 1;
        }
        let base_block_len = base_block_len as u64;
        let max_block_len = (max_volume / inner_block_volume)
            .min(dim_len)
            .min(1 << 30)
            .floor_to_multiple(base_block_len)
            .max(1);
        let base_block_len = base_block_len.min(max_block_len).max(1);
        let block_len = if max_block_len == dim_len {
            dim_len
        } else {
            // multiple_of should a power of 2, on the order of dim_len//8
            let multiple_of = base_block_len
                * ((dim_len.min(max_block_len) / (16 * base_block_len)) + 1)
                    .next_power_of_two()
                    .min(1 << 20);

            // Use the largest block length that is a multiple of multiple_of and require
            // less than 12.5% padding
            (1..=(max_block_len / multiple_of))
                .rev()
                .map(|m| m * multiple_of)
                .find(|&block_len| {
                    let padding = dim_len.next_multiple_of(block_len) - dim_len;
                    padding <= dim_len / 8
                })
                .unwrap_or(multiple_of)
        };
        debug_assert!(1 <= block_len && block_len <= dim_len);
        block_len.try_into().unwrap()
    }

    pub(crate) fn into_spec(
        self,
        shape: &[u64],
        dtype: &Dtype,
        flags: ArraySpecFlags,
    ) -> Result<ArraySpecOwned> {
        let mut params = self;
        params.tune(shape, dtype)?;
        let spec = ArraySpecOwned::new(
            params.block_shape.unwrap(),
            params.block_shape_fixed_dims.unwrap(),
            params.block_size.unwrap(),
            params.read_params.unwrap(),
            // Only compact arrays have a codec
            flags
                .is_compact()
                .then(|| params.codec_params.unwrap_or_default()),
            flags,
        );

        {
            let spec = spec.as_ref();
            let ndim = shape.len();
            assert_eq!(spec.block_shape().len(), ndim);
            assert!(
                spec.block_shape()
                    .iter()
                    .zip(shape)
                    .all(|(&b, &s)| (0..=s.max(1)).contains(&(b as u64)))
            );
            assert_eq!(spec.block_shape_fixed_dims().len(), ndim);
            assert!(spec.block_size() > 0);
            assert!(spec.read_params().read_size.min > 0);
        }

        Ok(spec)
    }
}

/// Internal specs of an array.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct ArraySpec<'a> {
    shared: &'a Arc<ArraySpecShared>,
    dynamic: &'a ArraySpecDynamic,
}
/// Owned version of [`ArraySpec`].
///
/// It holds two sets of parameters:
/// - "shared" parameters, rarely modified by view operations. They live behind an [`Arc`], so
///   cloning an owned spec (see [`ArraySpec::to_owned`]) does not copy them.
/// - "dynamic" parameters, more likely to be modified by view operations, stored directly in the
///   array struct.
///
/// Views that only modify the dynamic parameters hold just an [`ArraySpecDynamic`], and borrow the
/// shared parameters from their input with [`ArraySpec::with_dynamic_spec`].
#[derive(Clone)]
pub(crate) struct ArraySpecOwned {
    shared: Arc<ArraySpecShared>,
    dynamic: ArraySpecDynamic,
}
/// See [`ArraySpecOwned`] docs.
#[derive(Clone)]
pub(crate) struct ArraySpecShared {
    block_size: u64,
    read_params: ReadParams,
}
/// See [`ArraySpecOwned`] docs.
#[derive(Clone)]
pub(crate) struct ArraySpecDynamic {
    /// Per-dimension block length, in items.
    ///
    /// For **Compact**/**CompactMmap** storage this is the literal storage block shape (blocks are
    /// compressed independently at this granularity). For **every other** storage or lazy view it
    /// is the *minimum read shape that doesn't waste work*: the smallest per-dim read tile below
    /// which a read would redundantly re-read or recompute underlying data (e.g. a broadcast dim's
    /// whole length, so the single source element is read once rather than once per tile). It
    /// seeds [`scale_read_shape`](crate::util::scale_read_shape), which scales the read region
    /// down/up from it.
    pub(crate) block_shape: DimArray<BlockSize>,

    /// Per-dimension "fixed" flags for [`block_shape`](Self::block_shape).
    ///
    /// A fixed dim keeps its exact block length when a **new Compact array** is materialized
    /// (`CompactParams::tune`/`scale_block_shape`); a non-fixed dim may be freely resized to fit the
    /// target block size. This flag only affects Compact materialization - it does *not* enter the
    /// read path (`scale_read_shape` ignores it).
    pub(crate) block_shape_fixed_dims: DimBitmap,

    /// Estimated cost of reading a single element from this array, ignoring any broadcasting or
    /// duplication (see [`combine_elementwise_hints`]).
    pub(crate) element_cost: f32,

    /// Per-dimension coverage weight: the fraction of this array's per-element read cost that is
    /// *redone once per tile band* along that dim. See [`ScaleWeight`].
    ///
    /// [`NONE`](ScaleWeight::NONE) for a leaf (nothing is duplicated, so a wider tile saves no
    /// work), [`FULL`](ScaleWeight::FULL) for a dim the whole view is duplicated along
    /// ([`Broadcast`](crate::ops::Broadcast), [`Tile`](crate::ops::Tile)): there, a tile that does
    /// not cover the dim re-reads the underlying data once per band. Element-wise ops mix their
    /// inputs' weights by [`element_cost`](Self::element_cost), so an expensive duplicated operand
    /// dominates a cheap one.
    ///
    /// Purely a *coverage* quantity: it says nothing about storage granularity, which lives in
    /// [`block_shape`](Self::block_shape).
    pub(crate) read_shape_scale_weight: DimArray<ScaleWeight>,

    /// The order in which [`scale_read_shape`](crate::util::scale_read_shape) scales the dims: a
    /// permutation of `0..ndim` in **ascending coverage priority** - `[0]` is the dim least worth
    /// covering, the last entry the one most worth covering.
    ///
    /// The two scans run from opposite ends: the down-scan shrinks from the front, the up-scan
    /// grows from the back. So the *last* entry is the first dim to be grown and the last to be
    /// shrunk. For a C-contiguous leaf the order is `[0, 1, .., ndim-1]`, which grows the innermost
    /// dim first.
    ///
    /// It is [`read_shape_scale_weight`](Self::read_shape_scale_weight) sorted ascending, with
    /// [`read_layout_order`](Self::read_layout_order) as the (stable) tie-break, so for an array
    /// with no duplication at all (every weight [`NONE`](ScaleWeight::NONE)) the two are equal.
    /// Cached here so a read does not have to sort.
    pub(crate) read_shape_scale_order: DimPermutation,

    /// The memory layout that is cheapest to read this array into: a permutation of `0..ndim`,
    /// **outermost (largest stride) first**. C-order is `[0, 1, .., ndim-1]`, F-order is
    /// `[ndim-1, .., 0]`.
    ///
    /// A reader that allocates its own destination (e.g.
    /// [`to_ndarray_sub`](crate::Array::to_ndarray_sub), or a pull read through
    /// [`alloc_out_buf`](crate::storage::alloc_out_buf)) lays the buffer out in this
    /// order so the copy runs straight through instead of transposing. It is a pure hint: it never
    /// changes which values a read produces, only the strides of a freshly allocated destination.
    pub(crate) read_layout_order: DimPermutation,

    /// The codec params of the first compact array reachable from this array, `None` if there is
    /// none, with filters that name dims reset by the ops that change the dims, see
    /// [`CodecParams::update_filters_on_shape_op`]. [`Array::compact`](crate::Array::compact)
    /// inherits them.
    pub(crate) codec_params: Option<CodecParams>,

    /// The set of array IDs reachable more than once from this array, that are accessed with the
    /// same index as this array, e.g. `x` in `x + x`.
    pub(crate) arrays_to_cache: Option<Arc<ArrayCacheIdSet>>,

    /// The set of array IDs reachable from this array that are accessed with the
    /// same index as this array, e.g. `x` and `y` in `x + y`.
    pub(crate) arrays_to_cache_potentially: Option<Arc<ArrayCacheIdSet>>,

    pub(crate) flags: ArraySpecFlags,
}
impl ArraySpecOwned {
    pub(crate) fn new(
        block_shape: DimArray<BlockSize>,
        block_shape_fixed_dims: DimBitmap,
        block_size: u64,
        read_params: ReadParams,
        codec_params: Option<CodecParams>,
        flags: ArraySpecFlags,
    ) -> Self {
        let shared = ArraySpecShared {
            block_size,
            read_params,
        };
        let ndim = block_shape.len();
        let mut dynamic = ArraySpecDynamic::new(
            block_shape,
            block_shape_fixed_dims,
            1.0,
            dim_arr(ndim, |_| ScaleWeight::NONE),
            DimPermutation::identity(ndim), // default to C-order
            codec_params,
        );
        dynamic.flags = flags;
        Self {
            shared: Arc::new(shared),
            dynamic,
        }
    }

    pub(crate) fn new_uncompressed(
        shape: &DimArray<u64>,
        dtype: &Dtype,
        flags: ArraySpecFlags,
    ) -> Result<Self> {
        let ndim = shape.len();
        debug_assert!(ndim <= NDIM_MAX); // enforced by DimArray capacity
        check_dtype_size_nonzero(dtype)?;
        check_shape_overflow(shape, dtype.itemsize() as u64)?;
        let block_size =
            (crate::util::cpu_cache::cache_sizes().l1_data as u64).clamp(1, BLOCK_SIZE_BYTES_MAX);
        Ok(Self::new(
            dim_arr(ndim, |_| 1),
            DimBitmap::filled(ndim, false),
            block_size,
            ReadParams::default_for_block_size(block_size),
            None,
            flags,
        ))
    }

    #[inline]
    pub(crate) fn as_ref(&self) -> ArraySpec<'_> {
        ArraySpec {
            shared: &self.shared,
            dynamic: &self.dynamic,
        }
    }

    pub(crate) fn dynamic_mut(&mut self) -> &mut ArraySpecDynamic {
        &mut self.dynamic
    }
    pub(crate) fn read_params_mut(&mut self) -> &mut ReadParams {
        &mut Arc::make_mut(&mut self.shared).read_params
    }
}
impl<'a> ArraySpec<'a> {
    #[inline]
    pub(crate) fn with_dynamic_spec(self, dynamic: &'a ArraySpecDynamic) -> Self {
        Self { dynamic, ..self }
    }

    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_owned(&self) -> ArraySpecOwned {
        ArraySpecOwned {
            shared: Arc::clone(self.shared),
            dynamic: self.dynamic.clone(),
        }
    }

    #[inline(always)]
    fn shared(&self) -> &'a ArraySpecShared {
        self.shared
    }
    #[inline(always)]
    pub(crate) fn dynamic(&self) -> &'a ArraySpecDynamic {
        self.dynamic
    }

    #[inline(always)]
    pub(crate) fn block_size(&self) -> u64 {
        self.shared().block_size
    }
    #[inline(always)]
    pub(crate) fn read_params(&self) -> &'a ReadParams {
        &self.shared().read_params
    }
    #[inline(always)]
    pub(crate) fn codec_params(&self) -> Option<&'a CodecParams> {
        self.dynamic().codec_params.as_ref()
    }
    #[inline(always)]
    pub(crate) fn block_shape(&self) -> &'a DimArray<BlockSize> {
        &self.dynamic().block_shape
    }
    #[inline(always)]
    pub(crate) fn block_shape_fixed_dims(&self) -> DimBitmap {
        self.dynamic().block_shape_fixed_dims
    }
    #[doc(hidden)]
    #[inline(always)]
    pub fn element_cost(&self) -> f32 {
        self.dynamic().element_cost
    }
    #[inline(always)]
    pub(crate) fn read_shape_scale_weight(&self) -> &'a [ScaleWeight] {
        &self.dynamic().read_shape_scale_weight
    }
    #[inline(always)]
    pub(crate) fn read_shape_scale_order(&self) -> DimPermutation {
        self.dynamic().read_shape_scale_order
    }
    #[doc(hidden)]
    #[inline(always)]
    pub fn read_layout_order(&self) -> DimPermutation {
        self.dynamic().read_layout_order
    }

    // internal use only
    #[doc(hidden)]
    #[inline(always)]
    pub fn flags(&self) -> ArraySpecFlags {
        self.dynamic().flags
    }
    #[inline(always)]
    pub(crate) fn read_tiling(&self) -> ReadTiling {
        self.flags().read_tiling()
    }
    #[inline(always)]
    pub(crate) fn may_lock(&self) -> bool {
        self.flags().may_lock()
    }

    /// Scale a read tile to the `(min, max)` read size in items (see [`ReadSize::nitems`]). Seeds
    /// every dim from `block_shape` and scales them in order by
    /// [`read_shape_scale_order`](ArraySpecDynamic::read_shape_scale_order).
    pub(crate) fn read_shape_heuristic<D>(
        &self,
        max_shape: &[u64],
        array_shape: &[u64],
        read_size_nitems: (u64, u64),
    ) -> D
    where
        D: Dimension,
    {
        let block_shape = self.block_shape();
        let mut read_shape = D::from_fn(max_shape.len(), |dim| block_shape[dim] as u64);
        let order = self.read_shape_scale_order();
        scale_read_shape(
            read_shape.as_mut_slice(),
            max_shape,
            array_shape,
            read_size_nitems,
            u64::MAX,
            self.read_shape_scale_weight(),
            order.iter(),
        );
        read_shape
    }
}

impl ArraySpecDynamic {
    pub(crate) fn new(
        block_shape: DimArray<BlockSize>,
        block_shape_fixed_dims: DimBitmap,
        element_cost: f32,
        read_shape_scale_weight: DimArray<ScaleWeight>,
        read_layout_order: DimPermutation,
        codec_params: Option<CodecParams>,
    ) -> Self {
        debug_assert_eq!(read_shape_scale_weight.len(), block_shape.len());
        debug_assert_eq!(read_layout_order.ndim(), block_shape.len());
        let read_shape_scale_order =
            scale_order_from_weights(&read_shape_scale_weight, read_layout_order);
        Self {
            block_shape,
            block_shape_fixed_dims,
            element_cost: element_cost.clamp(0.0, ELEMENT_COST_MAX),
            read_shape_scale_weight,
            read_shape_scale_order,
            read_layout_order,
            codec_params,

            arrays_to_cache: None,
            arrays_to_cache_potentially: None,

            flags: ArraySpecFlags::new(),
        }
    }

    pub(crate) fn add_elementwise_cost(&mut self, extra: f32) {
        let old_cost = self.element_cost;
        let new_cost = (old_cost + extra).min(ELEMENT_COST_MAX);
        self.element_cost = new_cost;

        let dilution = if new_cost > 0.0 {
            (old_cost / new_cost) as f64
        } else {
            0.0
        };
        for weight in self.read_shape_scale_weight.as_mut_slice() {
            if !weight.is_none() {
                *weight = ScaleWeight::new(weight.f64() * dilution);
            }
        }
        self.read_shape_scale_order =
            scale_order_from_weights(&self.read_shape_scale_weight, self.read_layout_order);
    }

    #[inline(never)]
    pub(crate) fn add_cache_id(&mut self, id: ArrayCacheId) {
        let is_new = self
            .arrays_to_cache_potentially
            .as_ref()
            .is_none_or(|s| !s.contains(id));
        if is_new {
            let arrays_to_cache_potentially =
                Arc::make_mut(self.arrays_to_cache_potentially.get_or_insert_default());
            let is_new = arrays_to_cache_potentially.insert(id);
            debug_assert!(is_new);
            return;
        }

        let is_new = self
            .arrays_to_cache
            .as_ref()
            .is_none_or(|s| !s.contains(id));
        if is_new {
            let arrays_to_cache = Arc::make_mut(self.arrays_to_cache.get_or_insert_default());
            let is_new = arrays_to_cache.insert(id);
            debug_assert!(is_new);
        }
    }

    pub(crate) fn add_cache_ids_from(&mut self, specs: &[ArraySpec<'_>]) {
        self.add_cache_ids_from_impl(specs, true);
    }

    pub(crate) fn add_cache_ids_from_impl(
        &mut self,
        specs: &[ArraySpec<'_>],
        repeats_across_inners: bool,
    ) {
        for spec in specs.iter().map(|spec| spec.dynamic()) {
            let Some(inner_potential_cache) = &spec.arrays_to_cache_potentially else {
                // spec doesnt cache anything, even potentially, skip it
                debug_assert!(spec.arrays_to_cache.is_none());
                continue;
            };

            let Some(potential_cache) = &mut self.arrays_to_cache_potentially else {
                // self's sets are empty, copy the inner's sets via shallow clone
                debug_assert!(self.arrays_to_cache.is_none());
                self.arrays_to_cache_potentially = Some(inner_potential_cache.clone());
                self.arrays_to_cache = spec.arrays_to_cache.clone();
                continue;
            };

            let potential_cache = Arc::make_mut(potential_cache);
            for id in inner_potential_cache.iter() {
                let new_id = potential_cache.insert(id);

                if !new_id && repeats_across_inners {
                    Arc::make_mut(self.arrays_to_cache.get_or_insert_default()).insert(id);
                }
            }
            if let Some(inner_to_cache) = &spec.arrays_to_cache {
                let to_cache = Arc::make_mut(self.arrays_to_cache.get_or_insert_default());
                for id in inner_to_cache.iter() {
                    to_cache.insert(id);
                }
            }
        }
    }

    /// Create a cache scope for a storage that reads its inner storages at other regions than the
    /// one it is read at (shape ops other than broadcasts, reductions).
    ///
    /// Call it after merging the inner cache ids into this spec with
    /// [`add_cache_ids_from`](Self::add_cache_ids_from). Reads from outside the storage do not read
    /// the same regions of the storages it reaches, so their ids are cleared from this spec.
    #[inline(never)]
    pub(crate) fn with_cache_scope(&mut self) -> CacheScope {
        self.arrays_to_cache_potentially = None;
        let arrays_to_cache = self.arrays_to_cache.take();
        CacheScope { arrays_to_cache }
    }
}

pub(crate) fn scale_order_from_weights(
    weight: &[ScaleWeight],
    layout_order: DimPermutation,
) -> DimPermutation {
    let mut order = layout_order.to_dim_array();
    order.sort_by_key(|&d| weight[d as usize]);
    DimPermutation::from_dims(&order).unwrap()
}

/// Insert `dim` into a `read_layout_order` when its position in the order carries no meaning.
pub(crate) fn read_layout_order_insert_dont_care_dim(order: &mut DimArray<DimIdx>, dim: usize) {
    debug_assert!(!order.contains(&(dim as DimIdx)));
    let pos = order
        .iter()
        .position(|&d| d as usize > dim)
        .unwrap_or(order.len());
    order.insert(pos, dim as DimIdx);
}

/// Combine the read hints of the inputs of a *selection* op - one where each output element reads
/// exactly one input (e.g. [`Concatenate`](crate::ops::Concatenate)/[`Stack`](crate::ops::Stack)).
///
/// `weights[i]` is the number of output elements taken from input `i` (any consistent unit - only
/// the ratios matter). A selection reads one input per output element, so both the cost and the
/// weights are the *weighted average* over the inputs, not a sum.
pub(crate) fn combine_select_hints(
    specs: &[ArraySpec<'_>],
    weights: &[f64],
) -> (f32, DimArray<ScaleWeight>, DimPermutation) {
    debug_assert_eq!(specs.len(), weights.len());
    let total = weights.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    combine_hints(specs, |i| weights[i] / total)
}

/// Combine the read hints of the inputs of an element-wise op (same shape).
///
/// Every output element reads *every* input, so the costs add (weight 1 each).
pub(crate) fn combine_elementwise_hints(
    specs: &[ArraySpec<'_>],
) -> (f32, DimArray<ScaleWeight>, DimPermutation) {
    combine_hints(specs, |_| 1.0)
}

fn combine_hints(
    specs: &[ArraySpec<'_>],
    input_weight: impl Fn(usize) -> f64,
) -> (f32, DimArray<ScaleWeight>, DimPermutation) {
    let ndim = specs[0].block_shape().len();
    let weighted_cost = |i: usize| input_weight(i) * specs[i].element_cost() as f64;
    let element_cost = (0..specs.len()).map(weighted_cost).sum::<f64>() + 1.0;
    let weight = dim_arr(ndim, |d| {
        let duplicated = (0..specs.len())
            .map(|i| weighted_cost(i) * specs[i].read_shape_scale_weight()[d].f64())
            .sum::<f64>();
        ScaleWeight::new(duplicated / element_cost)
    });

    // The layout order of the costliest input, the first one on a tie
    let max_cost_index = specs
        .iter()
        .map(|spec| spec.element_cost())
        .enumerate()
        .max_by(|(i_a, a), (i_b, b)| a.partial_cmp(b).unwrap().then(i_b.cmp(i_a)))
        .unwrap()
        .0;
    (
        element_cost as f32,
        weight,
        specs[max_cost_index].read_layout_order(),
    )
}

/// Combine the block layout (`block_shape` + `block_shape_fixed_dims`) of several equal-ndim inputs
/// of an element-wise or selection op (binary, `where`, map-multiple, concatenate, stack).
pub(crate) fn combine_block_layout(specs: &[ArraySpec<'_>]) -> (DimArray<BlockSize>, DimBitmap) {
    let ndim = specs[0].block_shape().len();
    let block_shape = dim_arr(ndim, |d| {
        specs
            .iter()
            .map(|spec| spec.block_shape()[d])
            .max()
            .unwrap_or(1)
    });
    let block_shape_fixed_dims = (0..ndim)
        .map(|d| {
            let mut fixed_inputs = specs
                .iter()
                .filter(|spec| spec.block_shape_fixed_dims().get(d))
                .peekable();
            fixed_inputs.peek().is_some()
                && fixed_inputs.all(|spec| spec.block_shape()[d] == block_shape[d])
        })
        .collect::<DimBitmap>();
    (block_shape, block_shape_fixed_dims)
}

/// The codec params of the first input that has any.
pub(crate) fn combine_codec_params(specs: &[ArraySpec<'_>]) -> Option<CodecParams> {
    specs.iter().find_map(|sp| sp.codec_params()).cloned()
}

pub(crate) use flags::{ArraySpecFlags, ReadTiling};
pub(crate) mod flags {
    use crate::storage::ArraySpec;

    #[doc(hidden)]
    #[derive(Clone, Copy)]
    pub struct ArraySpecFlags(u8);

    /// The array is stored in a compact layout, divided into nd-blocks, each compressed
    /// independently.
    const IS_COMPACT: u8 = 0b0000_0001;

    const READ_TILING_SHIFT: u32 = 1;
    const READ_TILING_SIZE: u32 = 3;
    const READ_TILING_MASK: u8 = ((1 << READ_TILING_SIZE) - 1) << READ_TILING_SHIFT;

    /// A read may wait on a lock, like [`StorageRwLock`](crate::storage::StorageRwLock).
    const MAY_LOCK: u8 = 0b0001_0000;

    #[allow(dead_code)]
    impl ArraySpecFlags {
        pub(crate) const fn new() -> Self {
            Self(0)
                .clear_compact()
                // tiled is a conservative default
                .with_read_tiling(ReadTiling::Tiled)
        }

        #[doc(hidden)]
        pub const fn is_compact(&self) -> bool {
            self.0 & IS_COMPACT != 0
        }
        pub(crate) const fn set_compact(mut self) -> Self {
            self.0 |= IS_COMPACT;
            self
        }
        pub(crate) const fn clear_compact(mut self) -> Self {
            self.0 &= !IS_COMPACT;
            self
        }

        #[doc(hidden)]
        pub const fn read_tiling(&self) -> ReadTiling {
            let bits = (self.0 & READ_TILING_MASK) >> READ_TILING_SHIFT;
            const fn bits_(read_tiling: ReadTiling) -> u8 {
                ArraySpecFlags::read_tiling_bits(read_tiling)
            }
            match bits {
                _ if bits == bits_(ReadTiling::ZeroCopy) => ReadTiling::ZeroCopy,
                _ if bits == bits_(ReadTiling::Fusable) => ReadTiling::Fusable,
                _ if bits == bits_(ReadTiling::SinglePass) => ReadTiling::SinglePass,
                _ if bits == bits_(ReadTiling::PullSinglePass) => ReadTiling::PullSinglePass,
                _ if bits == bits_(ReadTiling::Tiled) => ReadTiling::Tiled,
                // unreachable
                _ => ReadTiling::Tiled,
            }
        }
        pub(crate) const fn with_read_tiling(mut self, kind: ReadTiling) -> Self {
            let bits = Self::read_tiling_bits(kind);
            debug_assert!({
                #[allow(clippy::int_plus_one)]
                let max = (1 << READ_TILING_SIZE) - 1;
                bits <= max
            });
            self.0 = (self.0 & !READ_TILING_MASK) | (bits << READ_TILING_SHIFT);
            self
        }

        #[doc(hidden)]
        pub const fn may_lock(&self) -> bool {
            self.0 & MAY_LOCK != 0
        }
        pub(crate) const fn with_may_lock(mut self, may_lock: bool) -> Self {
            if may_lock {
                self.0 |= MAY_LOCK;
            } else {
                self.0 &= !MAY_LOCK;
            }
            self
        }
        pub(crate) fn with_may_locks_any_specs(self, specs: &[ArraySpec<'_>]) -> Self {
            self.with_may_lock(specs.iter().any(|spec| spec.flags().may_lock()))
        }

        const fn read_tiling_bits(read_tiling: ReadTiling) -> u8 {
            match read_tiling {
                ReadTiling::ZeroCopy => 0,
                ReadTiling::Fusable => 1,
                ReadTiling::SinglePass => 2,
                ReadTiling::PullSinglePass => 3,
                ReadTiling::Tiled => 4,
            }
        }
    }
    impl Default for ArraySpecFlags {
        fn default() -> Self {
            Self::new()
        }
    }

    #[doc(hidden)]
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
    pub enum ReadTiling {
        /// A pull returns a view into existing memory: no compute, no allocation.
        ZeroCopy,
        /// A fused element-wise tree whose leaves are all [`ZeroCopy`](Self::ZeroCopy): it streams
        /// from the source memory into the destination, with no temporary.
        Fusable,
        /// One top-level read writes straight into the destination, but as a pipeline leaf or a
        /// pull it fills a temporary.
        SinglePass,
        /// A pull fills at most one temporary no bigger than the region and hands back a view of
        /// it, like a broadcast of a [`SinglePass`](Self::SinglePass) read. A push needs the read
        /// to be cut into tiles.
        PullSinglePass,
        /// Needs the read to be cut into tiles.
        Tiled,
    }

    impl ReadTiling {
        /// An element-wise op fused into one pipeline with its inputs.
        pub(crate) fn fused(inputs: &[ArraySpec<'_>]) -> Self {
            let max = inputs.iter().map(|spec| spec.read_tiling()).max();
            if max.unwrap_or(Self::ZeroCopy) <= Self::Fusable {
                Self::Fusable
            } else {
                Self::Tiled
            }
        }

        /// An op that forwards a read to its input, re-strided: a pull it hands back as a view,
        /// a push it passes down with the destination re-strided.
        pub(crate) fn forwarded(self) -> Self {
            match self {
                Self::ZeroCopy => Self::ZeroCopy,
                Self::Fusable | Self::SinglePass => Self::SinglePass,
                Self::PullSinglePass => Self::PullSinglePass,
                Self::Tiled => Self::Tiled,
            }
        }

        /// An op that pulls its input region, no bigger than its own, and hands back a view of it.
        pub(crate) fn pulled_view(self) -> Self {
            match self {
                Self::ZeroCopy => Self::ZeroCopy,
                Self::Tiled => Self::Tiled,
                _ => Self::PullSinglePass,
            }
        }

        /// An op that pulls its input and copies it into the destination.
        pub(crate) fn pulled_copy(self) -> Self {
            match self {
                Self::ZeroCopy => Self::SinglePass,
                _ => Self::Tiled,
            }
        }

        /// An op that pushes its inputs' reads into pieces of the destination.
        pub(crate) fn pushed_pieces(inputs: &[ArraySpec<'_>]) -> Self {
            let max = inputs.iter().map(|spec| spec.read_tiling()).max();
            max.unwrap_or(Self::ZeroCopy).pushed()
        }

        /// An op that pushes its input's read into the destination.
        pub(crate) fn pushed(self) -> Self {
            if self <= Self::SinglePass {
                Self::SinglePass
            } else {
                Self::Tiled
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use ndarray::ShapeBuilder;

    use super::scale_order_from_weights;
    use crate::storage::CompactParams;
    use crate::storage::params::{
        ArraySpecDynamic, ArraySpecFlags, ArraySpecOwned, DimBitmap, DimIdx, DimPermutation,
        ELEMENT_COST_MAX, ReadParams, ReadSize, combine_block_layout, combine_elementwise_hints,
        combine_select_hints,
    };
    use crate::util::ScaleWeight;
    use crate::{Array, BLOCK_SIZE_BYTES_MAX, CompactArray, StorageBase};

    #[test]
    fn compact_with_keeps_caller_fixed_dims() {
        let data = ndarray::Array2::<i32>::zeros((64, 64));
        let params = CompactParams::new().block_shape(&[8, 32]).unwrap();
        let a = Array::compact_ndarray_with(&data, params).unwrap();

        let params = CompactParams::new()
            .block_shape_fixed_dims(&[true, false])
            .unwrap()
            .block_size(8 * 64 * 4);
        let c = a.compact_with(params).unwrap();
        assert_eq!(c.storage().spec().block_shape()[..], [8, 64]);
    }

    #[test]
    fn block_larger_than_max_block_bytes_is_rejected() {
        // 2 GiB of u8 in one block
        let a = || {
            Array::compact_ndarray(&ndarray::array![7u8])
                .unwrap()
                .broadcast(&[1 << 31])
        };
        let params = CompactParams::new().block_shape(&[1 << 31]).unwrap();
        assert!(a().compact_with(params).is_err());
    }

    fn bits(bm: DimBitmap) -> Vec<bool> {
        bm.into_iter().collect()
    }

    /// A spec with the given block layout and read hints.
    fn spec_with(
        block_shape: &[BlockSize],
        fixed: &[bool],
        element_cost: f32,
        weight: &[ScaleWeight],
        layout_order: &[DimIdx],
    ) -> ArraySpecOwned {
        let dynamic = ArraySpecDynamic::new(
            block_shape.iter().copied().collect(),
            fixed.iter().copied().collect(),
            element_cost,
            weight.iter().copied().collect(),
            DimPermutation::from_dims(layout_order).unwrap(),
            None,
        );
        let (block_shape, fixed) = (dynamic.block_shape.clone(), dynamic.block_shape_fixed_dims);
        let flags = ArraySpecFlags::new();
        let mut spec =
            ArraySpecOwned::new(block_shape, fixed, 1, ReadParams::default(), None, flags);
        *spec.dynamic_mut() = dynamic;
        spec
    }

    /// A 2-d spec with the given read hints.
    fn hint_spec(
        element_cost: f32,
        weight: [ScaleWeight; 2],
        layout: [DimIdx; 2],
    ) -> ArraySpecOwned {
        spec_with(&[1, 1], &[false, false], element_cost, &weight, &layout)
    }

    /// Assert a weight equals `fraction`, up to the quantization step of [`ScaleWeight`].
    #[track_caller]
    fn assert_weight(weight: ScaleWeight, fraction: f64) {
        let step = 1.0 / u16::MAX as f64;
        let diff = (weight.f64() - fraction).abs();
        assert!(diff <= step, "{weight:?} is not {fraction} (diff {diff})");
    }

    #[test]
    fn combine_elementwise_hints_weights_by_cost() {
        // Both operands are fully duplicated along one dim, but along different dims. The weights
        // are carried across as absolute duplicated cost and renormalized, so the expensive
        // operand's dim ends up worth far more - and it supplies the layout order too.
        let cheap_layout = [0u8, 1];
        let costly_layout = [1u8, 0];
        let full = [ScaleWeight::FULL, ScaleWeight::NONE];
        let cheap = hint_spec(1.0, full, cheap_layout);
        let costly = hint_spec(1000.0, [full[1], full[0]], costly_layout);
        let (ec, weight, layout) = combine_elementwise_hints(&[cheap.as_ref(), costly.as_ref()]);
        assert_eq!(ec, 1.0 + 1000.0 + 1.0);
        assert_weight(weight[0], 1.0 / 1002.0);
        assert_weight(weight[1], 1000.0 / 1002.0);
        assert_eq!(layout, DimPermutation::from_dims(&costly_layout).unwrap());
        // The derived order runs lowest-weight first, so the costly operand's dim is scaled first.
        assert_eq!(scale_order_from_weights(&weight, layout).to_vec(), &[0, 1]);
    }

    #[test]
    fn combine_select_hints_weights_by_output_share() {
        // Each output element reads exactly one input, so cost and weight are the *weighted
        // average* over the inputs - here the costly input supplies three quarters of the output.
        let layout = [0u8, 1];
        let full = [ScaleWeight::FULL, ScaleWeight::NONE];
        let cheap = hint_spec(1.0, full, layout);
        let costly = hint_spec(1000.0, [full[1], full[0]], layout);
        let (ec, weight, _) = combine_select_hints(&[cheap.as_ref(), costly.as_ref()], &[1.0, 3.0]);
        let expected_ec = 0.25 * 1.0 + 0.75 * 1000.0 + 1.0;
        assert_eq!(ec, expected_ec as f32);
        assert_weight(weight[0], 0.25 / expected_ec);
        assert_weight(weight[1], (0.75 * 1000.0) / expected_ec);
    }

    #[test]
    fn max_cost_layout_order_breaks_ties_toward_the_first_input() {
        let first = [1u8, 0];
        let second = [0u8, 1];
        let none = [ScaleWeight::NONE; 2];
        let (a, b) = (hint_spec(8.0, none, first), hint_spec(8.0, none, second));
        let (_, _, layout) = combine_elementwise_hints(&[a.as_ref(), b.as_ref()]);
        assert_eq!(layout, DimPermutation::from_dims(&first).unwrap());
    }

    #[test]
    fn scale_weight_round_trips_and_keeps_a_positive_fraction_positive() {
        assert_eq!(ScaleWeight::new(0.0), ScaleWeight::NONE);
        assert_eq!(ScaleWeight::new(-1.0), ScaleWeight::NONE);
        assert_eq!(ScaleWeight::new(1.0), ScaleWeight::FULL);
        assert_eq!(ScaleWeight::new(2.0), ScaleWeight::FULL);
        assert_eq!(ScaleWeight::NONE.f64(), 0.0);
        assert_eq!(ScaleWeight::FULL.f64(), 1.0);
        for fraction in [1e-9, 1e-5, 0.25, 0.47, 0.999] {
            let w = ScaleWeight::new(fraction);
            assert!(!w.is_none(), "a positive fraction must not quantize away");
            assert_weight(w, fraction.max(1.0 / u16::MAX as f64));
        }
        // Ordering the u16 directly orders the fractions, which is what the scale order relies on.
        assert!(ScaleWeight::new(0.1) < ScaleWeight::new(0.2));
    }

    #[test]
    fn widening_view_rescales_an_oversized_inherited_block_shape() {
        // One fixed block of 2^20 + 8 items, over 1 GiB as 1 KiB items.
        let n = (1 << 20) + 8;
        let params = CompactParams::new().block_shape(&[n as u32]).unwrap();
        let a = Array::compact_ndarray_with(&ndarray::Array1::<u8>::zeros(n), params).unwrap();
        let a = a.map(|x: u8| [x as f64; 128]);
        let mut params = CompactParams::new();
        params.inherit_unset_from_spec(&a.storage().spec(), a.dtype());
        params.tune(a.shape(), a.dtype()).unwrap();
        let block_shape = params.block_shape.unwrap();
        assert!(block_shape[0] as u64 * 1024 <= BLOCK_SIZE_BYTES_MAX);
    }

    #[test]
    fn wrong_length_fixed_dims_are_rejected_with_an_oversized_inherited_block() {
        let n = (1 << 20) + 8;
        let params = CompactParams::new().block_shape(&[n as u32]).unwrap();
        let a = Array::compact_ndarray_with(&ndarray::Array1::<u8>::zeros(n), params).unwrap();
        let a = a.map(|x: u8| [x as f64; 128]);
        let mut params = CompactParams::new()
            .block_shape_fixed_dims(&[true; 3])
            .unwrap();
        params.inherit_unset_from_spec(&a.storage().spec(), a.dtype());
        assert!(params.tune(a.shape(), a.dtype()).is_err());
    }

    #[test]
    fn element_cost_is_bounded() {
        // Each add doubles the cost, past f32::MAX if unbounded.
        let x = Array::compact_ndarray(&ndarray::Array1::<f32>::zeros(0)).unwrap();
        let mut x = x.into_any();
        for _ in 0..130 {
            x = (x.clone() + x).into_any();
        }
        assert_eq!(x.storage().spec().element_cost(), ELEMENT_COST_MAX);
        // A zero-length concatenate member weighs its cost by 0.
        let one = Array::compact_ndarray(&ndarray::array![5.0f32])
            .unwrap()
            .into_any();
        let c = crate::ops::Concatenate::new_array(vec![x, one.clone()], 0).unwrap();
        crate::ops::Concatenate::new_array(vec![c.into_any(), one], 0).unwrap();
    }

    #[test]
    fn a_unary_op_dilutes_the_scale_weight() {
        let a = Array::compact_ndarray(
            &ndarray::Array::from_shape_vec([3, 4], (0..12i32).collect()).unwrap(),
        )
        .unwrap();
        // A compact leaf reads at cost 8; broadcasting dim 1 duplicates the whole of it.
        let bc = a.sum(1).insert_dim(1).broadcast(&[3, 4]);
        let cost = bc.storage().spec().element_cost();
        assert_eq!(
            bc.storage().spec().read_shape_scale_weight(),
            &[ScaleWeight::NONE, ScaleWeight::FULL]
        );

        // Each unary op adds one unit of work per *output* element, which a tile boundary never
        // makes anyone redo - so the duplicated share of the total shrinks.
        let once = std::ops::Neg::neg(bc.view());
        assert_eq!(once.storage().spec().element_cost(), cost + 1.0);
        assert_weight(
            once.storage().spec().read_shape_scale_weight()[1],
            (cost / (cost + 1.0)) as f64,
        );

        let twice = std::ops::Neg::neg(once.view());
        assert_eq!(twice.storage().spec().element_cost(), cost + 2.0);
        assert_weight(
            twice.storage().spec().read_shape_scale_weight()[1],
            (cost / (cost + 2.0)) as f64,
        );

        // Diluting never claims a dim stopped being duplicated, and never invents duplication.
        assert!(!twice.storage().spec().read_shape_scale_weight()[1].is_none());
        assert_eq!(
            twice.storage().spec().read_shape_scale_weight()[0],
            ScaleWeight::NONE
        );
        // The order is a pure function of the weights, so it survives the rescale.
        assert_eq!(
            twice.storage().spec().read_shape_scale_order(),
            bc.storage().spec().read_shape_scale_order()
        );
    }

    #[test]
    fn scale_order_is_the_layout_order_when_nothing_is_duplicated() {
        // With no duplication every weight ties, and the stable sort leaves the layout order
        // intact - which is what keeps a strided leaf's contiguity preference.
        for layout in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
            let layout = DimPermutation::from_slice(&layout).unwrap();
            assert_eq!(
                scale_order_from_weights(&[ScaleWeight::NONE; 3], layout),
                layout
            );
        }
    }

    #[test]
    fn read_hints_propagate_through_reduction_and_broadcast() {
        let a = Array::compact_ndarray(
            &ndarray::Array::from_shape_vec([3, 4], (0..12i32).collect()).unwrap(),
        )
        .unwrap();
        // A compact leaf reads at element_cost 8, with C-order scaling (inner dim first).
        {
            let sp = a.storage().spec();
            assert_eq!(sp.element_cost(), 8.0);
            assert_eq!(sp.read_shape_scale_weight(), &[ScaleWeight::NONE; 2]);
            assert_eq!(sp.read_shape_scale_order().to_vec(), &[0, 1]);
        }
        // Reduce over dim 1 (extent 4), re-insert the dim, and broadcast back to [3, 4].
        let bc = a.sum(1).insert_dim(1).broadcast(&[3, 4]);
        let sp = bc.storage().spec();
        // Reduction folds the whole reduced extent per output: 8 * (4 + 4) = 64.
        assert_eq!(sp.element_cost(), 64.0);
        // The broadcast dim (1) is the one worth covering, so it scales first - last in the order.
        assert_eq!(
            sp.read_shape_scale_weight(),
            &[ScaleWeight::NONE, ScaleWeight::FULL]
        );
        assert_eq!(
            sp.read_shape_scale_order().iter().last().unwrap(),
            1,
            "broadcast dim should scale first, got {:?}",
            sp.read_shape_scale_order()
        );
    }

    #[test]
    fn read_hints_combine_in_binary_op() {
        let plain = Array::compact_ndarray(
            &ndarray::Array::from_shape_vec([3, 4], (0..12i64).collect()).unwrap(),
        )
        .unwrap();
        let a = Array::compact_ndarray(
            &ndarray::Array::from_shape_vec([3, 4], (0..12i32).collect()).unwrap(),
        )
        .unwrap();
        // `sum` promotes i32 -> i64, matching `plain`'s dtype for the binary op.
        let bc = a.sum(1).insert_dim(1).broadcast(&[3, 4]);
        let out = plain.maximum(bc);
        let sp = out.storage().spec();
        // element_cost = plain (8) + broadcasted reduction (64) + 1.
        assert_eq!(sp.element_cost(), 8.0 + 64.0 + 1.0);
        // The costlier operand (the broadcasted reduction) dominates the gain: its broadcast dim
        // is scaled first, i.e. last in the order.
        assert!(sp.read_shape_scale_weight()[1] > sp.read_shape_scale_weight()[0]);
        assert_eq!(sp.read_shape_scale_order().iter().last().unwrap(), 1);
    }

    #[test]
    fn views_inherit_the_codec_of_the_first_compact_input() {
        use crate::storage::Filter;

        let nd = ndarray::Array1::from_iter(0..16i32);
        let params = CompactParams::new().filters(&[Filter::BitShuffle]).unwrap();
        let bit = Array::compact_ndarray_with(&nd, params).unwrap();
        let byte = Array::compact_ndarray(&nd).unwrap();
        let plain = Array::plain_ndarray(nd.clone()).unwrap();
        assert!(plain.storage().spec().codec_params().is_none());

        let c = (plain.view() + bit.view()).compact().unwrap();
        assert!(matches!(c.compression_filters(), [Filter::BitShuffle]));
        let c = (bit.view() + byte.view()).compact().unwrap();
        assert!(matches!(c.compression_filters(), [Filter::BitShuffle]));
        let c = (-plain.view()).reshape(&[4, 4]).compact().unwrap();
        assert!(matches!(c.compression_filters(), [Filter::ByteShuffle]));
    }

    #[test]
    fn views_of_other_dims_reset_the_filters_that_name_dims() {
        use crate::ops::stack;
        use crate::storage::Filter;

        fn filters<S: StorageBase>(a: &Array<S>) -> String {
            let params = a.storage().spec().codec_params().unwrap().clone();
            assert_eq!(params.level, 7);
            format!("{:?}", params.filters.as_slice())
        }

        let nd = ndarray::Array2::from_shape_fn((8, 8), |(i, j)| (i * 8 + j) as i64);
        let params = CompactParams::new().level(7).unwrap();
        let params = params.filters(&[Filter::Delta { dim: 1 }, Filter::BitShuffle]);
        let a = Array::compact_ndarray_with(&nd, params.unwrap()).unwrap();
        let kept = filters(&a);
        let reset = format!("{:?}", [Filter::ByteShuffle]);

        // The same dims keep the filters
        assert_eq!(filters(&(a.view() + a.view())), kept);
        assert_eq!(filters(&a.view().slice((1.., ..))), kept);

        // Other dims reset them, keeping the level
        assert_eq!(filters(&a.view().sum(1)), reset);
        assert_eq!(filters(&a.view().permute_dims(&[1, 0])), reset);
        assert_eq!(filters(&a.view().reshape(&[64])), reset);
        assert_eq!(filters(&a.view().insert_dim(0)), reset);
        assert_eq!(filters(&a.view().slice((0..1, ..)).remove_dim(0)), reset);
        assert_eq!(filters(&stack([a.view(), a.view()], 0)), reset);

        // The delta dim 1 would not fit the 1-d sum
        let sum = a.view().sum(1).compact().unwrap();
        assert_eq!(sum.to_ndarray().unwrap(), nd.sum_axis(ndarray::Axis(1)));

        // Filters that name no dims are kept
        let params = CompactParams::new().filters(&[Filter::BitShuffle]).unwrap();
        let bit = Array::compact_ndarray_with(&nd, params).unwrap();
        let sum = bit.view().sum(1).compact().unwrap();
        assert!(matches!(sum.compression_filters(), [Filter::BitShuffle]));

        // A byte shuffle of single bytes adds a bytes dim too, so a cast keeps the dims of the
        // filters after it
        let params = CompactParams::new().filters(&[Filter::ByteShuffle, Filter::Delta { dim: 2 }]);
        let a = Array::compact_ndarray_with(&nd, params.unwrap()).unwrap();
        let bytes = a.view().cast::<u8>().compact().unwrap();
        assert!(matches!(
            bytes.compression_filters(),
            [_, Filter::Delta { dim: 2 }]
        ));
        assert_eq!(bytes.to_ndarray().unwrap(), nd.mapv(|x| x as u8));
    }

    #[test]
    fn read_shape_scale_order_is_layout_order_for_compact_and_follows_gain_for_views() {
        let a = Array::compact_ndarray(
            &ndarray::Array::from_shape_vec([3, 4, 5], (0..60i32).collect()).unwrap(),
        )
        .unwrap();
        // A compact leaf duplicates nothing, so the order is just its layout order.
        assert_eq!(
            a.storage().spec().read_shape_scale_order(),
            a.storage().spec().read_layout_order()
        );
        assert_eq!(
            a.storage().spec().read_shape_scale_order().to_vec(),
            &[0, 1, 2]
        );

        // A broadcast makes its dim the one worth covering: highest gain, so it sorts last and is
        // grown first.
        let bc = a.sum(1).insert_dim(1).broadcast(&[3, 4, 5]);
        let order = bc.storage().spec().read_shape_scale_order();
        assert_eq!(
            order.to_vec(),
            &[0, 2, 1],
            "broadcast dim should sort last, got {order:?}"
        );
    }

    #[test]
    fn read_layout_order_is_c_order_for_a_compact_leaf() {
        let a = Array::compact_ndarray(
            &ndarray::Array::from_shape_vec([3, 4, 5], (0..60i32).collect()).unwrap(),
        )
        .unwrap();
        // Compact blocks are stored C-order, so the outermost-first layout order is [0, 1, 2].
        assert_eq!(a.storage().spec().read_layout_order().to_vec(), &[0, 1, 2]);
    }

    #[test]
    fn read_layout_order_follows_strides_for_a_plain_leaf() {
        // An F-order ndarray: dim 0 has the smallest stride, so dim 1 is the outermost dim.
        let arr =
            ndarray::Array::from_shape_vec([3, 4].f(), (0..12i32).collect::<Vec<_>>()).unwrap();
        let a = Array::plain_ndarray(arr).unwrap();
        assert_eq!(a.storage().spec().read_layout_order().to_vec(), &[1, 0]);
    }

    #[test]
    fn read_layout_order_keeps_a_size_one_dim_at_its_shape_position() {
        // C-order with a size-1 dim stays exactly C-order, so readers' "already C-order" fast
        // path keeps firing.
        let c = ndarray::Array::from_shape_vec([4, 1, 5], (0..20i32).collect::<Vec<_>>()).unwrap();
        let a = Array::plain_ndarray(c).unwrap();
        assert_eq!(a.storage().spec().read_layout_order().to_vec(), &[0, 1, 2]);

        // F-order [4, 5, 1]: the size-1 dim carries the largest stride (20 items) but is never
        // stepped, so it must not be mistaken for the outermost dim.
        let f =
            ndarray::Array::from_shape_vec([4, 5, 1].f(), (0..20i32).collect::<Vec<_>>()).unwrap();
        let a = Array::plain_ndarray(f).unwrap();
        assert_eq!(a.storage().spec().read_layout_order().to_vec(), &[1, 0, 2]);
    }

    #[test]
    fn read_layout_order_puts_a_zero_stride_dim_outermost() {
        // A broadcast ndarray view has stride 0 on the expanded dim. Outermost is the only
        // placement that leaves the copy's inner run contiguous for both operands.
        let base =
            ndarray::Array::from_shape_vec([4, 1, 5], (0..20i32).collect::<Vec<_>>()).unwrap();
        let view = base.broadcast([4, 3, 5]).unwrap();
        let a = Array::plain_ndarray_view(view).unwrap();
        assert_eq!(a.storage().spec().read_layout_order().to_vec(), &[1, 0, 2]);
    }

    fn compact_i32(shape: [usize; 3]) -> CompactArray<i32> {
        let n = shape.iter().product::<usize>() as i32;
        Array::compact_ndarray(
            &ndarray::Array::from_shape_vec(shape, (0..n).collect::<Vec<_>>()).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn read_layout_order_reindexes_through_permute_dims() {
        let a = compact_i32([3, 4, 5]);
        // Reversing the dims reverses the layout: the inner dim (2) becomes the outermost output
        // dim (0), so the outermost-first order is [2, 1, 0].
        let t = a.view().permute_dims(&[2, 1, 0]);
        assert_eq!(t.storage().spec().read_layout_order().to_vec(), &[2, 1, 0]);
        // A rotation: output dim i reads input dim `dims[i]`, so input dim 0 (outermost) lands on
        // output dim 1, input dim 1 on output dim 2, and input dim 2 on output dim 0.
        let t = a.view().permute_dims(&[2, 0, 1]);
        assert_eq!(t.storage().spec().read_layout_order().to_vec(), &[1, 2, 0]);
    }

    #[test]
    fn read_layout_order_drops_reduced_dims() {
        let a = compact_i32([3, 4, 5]);
        // Layout [2, 1, 0]; reducing dim 1 leaves dims 2 and 0 in that relative order, renumbered
        // to the output's [1, 0].
        let r = a.view().permute_dims(&[2, 1, 0]).sum(1);
        assert_eq!(r.storage().spec().read_layout_order().to_vec(), &[1, 0]);
    }

    #[test]
    fn read_layout_order_drops_removed_dims() {
        let a = compact_i32([3, 1, 5]);
        // Layout [2, 1, 0]; removing the size-1 dim 1 leaves dims 2 and 0, renumbered to [1, 0].
        let r = a.view().permute_dims(&[2, 1, 0]).remove_dim(1);
        assert_eq!(r.storage().spec().read_layout_order().to_vec(), &[1, 0]);
    }

    #[test]
    fn read_layout_order_splices_an_inserted_dim_at_its_shape_position() {
        let a = Array::compact_ndarray(
            &ndarray::Array::from_shape_vec([3, 4], (0..12i32).collect::<Vec<_>>()).unwrap(),
        )
        .unwrap();
        // A C-order input must stay exactly C-order so the readers' fast path keeps firing.
        let i = a.view().insert_dim(1);
        assert_eq!(i.storage().spec().read_layout_order().to_vec(), &[0, 1, 2]);
        // Transposed: old dims 0, 1 map to new 0, 2 and keep their [1, 0] relative order as
        // [2, 0]; the new dim splices in ahead of the first higher-numbered dim.
        let i = a.view().permute_dims(&[1, 0]).insert_dim(1);
        assert_eq!(i.storage().spec().read_layout_order().to_vec(), &[1, 2, 0]);
    }

    #[test]
    fn read_layout_order_survives_a_one_to_one_reshape_only() {
        let a = compact_i32([3, 4, 5]);
        // Every output dim maps 1:1 to a source dim, so the layout carries through.
        let r = a.view().permute_dims(&[2, 1, 0]).reshape(&[5, 4, 3]);
        assert_eq!(r.storage().spec().read_layout_order().to_vec(), &[2, 1, 0]);
        // Merging dims 0 and 1 has no honest layout - a reshape is defined on C-order flattening -
        // so the output falls back to C-order.
        let r = a.view().permute_dims(&[2, 1, 0]).reshape(&[20, 3]);
        assert_eq!(r.storage().spec().read_layout_order().to_vec(), &[0, 1]);
    }

    #[test]
    fn read_layout_order_forwards_through_elementwise_and_broadcast() {
        let a = Array::compact_ndarray(
            &ndarray::Array::from_shape_vec([3, 1], (0..3i32).collect::<Vec<_>>()).unwrap(),
        )
        .unwrap();
        // A unary elementwise op only bumps element_cost; the layout passes straight through.
        let n = a.view().permute_dims(&[1, 0]).map(|x: i32| x * 2);
        assert_eq!(n.storage().spec().read_layout_order().to_vec(), &[1, 0]);
        // Broadcast forwards too: a duplicated dim keeps its position.
        let b = a.view().permute_dims(&[1, 0]).broadcast(&[4, 3]);
        assert_eq!(b.storage().spec().read_layout_order().to_vec(), &[1, 0]);
    }

    fn compact_2d_i32(shape: [usize; 2]) -> CompactArray<i32> {
        let n = shape.iter().product::<usize>() as i32;
        Array::compact_ndarray(
            &ndarray::Array::from_shape_vec(shape, (0..n).collect::<Vec<_>>()).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn read_layout_order_takes_the_costliest_operand_in_a_binary_op() {
        // A transposed compact leaf: F-order, and cheap at element_cost 8.
        let t = Array::compact_ndarray(
            &ndarray::Array::from_shape_vec([3, 4], (0..12i64).collect::<Vec<_>>()).unwrap(),
        )
        .unwrap();
        // A broadcast reduction over [4, 3]: C-order, and expensive at 8 * (3 + 4) = 56.
        let src = compact_2d_i32([4, 3]);
        let costly = || src.view().sum(1).insert_dim(1).broadcast(&[4, 3]);
        assert_eq!(costly().storage().spec().element_cost(), 8.0 * (3.0 + 4.0));

        // The costlier operand supplies the layout, whichever side it sits on.
        let out = t.view().permute_dims(&[1, 0]).maximum(costly());
        assert_eq!(out.storage().spec().read_layout_order().to_vec(), &[0, 1]);
        let out = costly().maximum(t.view().permute_dims(&[1, 0]));
        assert_eq!(out.storage().spec().read_layout_order().to_vec(), &[0, 1]);
    }

    #[test]
    fn read_layout_order_takes_the_costliest_input_in_concatenate() {
        let c_order = compact_2d_i32([4, 3]);
        let src = compact_2d_i32([3, 4]);
        // Three maps over a transposed leaf: F-order at element_cost 8 + 3 = 11.
        let costly = src
            .view()
            .permute_dims(&[1, 0])
            .map(|x: i32| x)
            .map(|x: i32| x)
            .map(|x: i32| x);
        assert_eq!(costly.storage().spec().element_cost(), 11.0);

        // Input 1 is the costliest, so its F-order layout wins over input 0's C-order.
        let out = crate::ops::concatenate((c_order.view(), costly), 0);
        assert_eq!(out.storage().spec().read_layout_order().to_vec(), &[1, 0]);
    }

    #[test]
    fn read_layout_order_takes_the_costliest_input_in_where() {
        let cond = Array::compact_ndarray(
            &ndarray::Array::from_shape_vec([4, 3], vec![crate::scalar::bool8::TRUE; 12]).unwrap(),
        )
        .unwrap();
        let c_order = compact_2d_i32([4, 3]);
        let src = compact_2d_i32([3, 4]);
        let costly = src
            .view()
            .permute_dims(&[1, 0])
            .map(|x: i32| x)
            .map(|x: i32| x)
            .map(|x: i32| x);

        // `y` is the costliest of the three, so its F-order layout wins - not `x`'s.
        let out = cond.view().select(c_order.view(), costly);
        assert_eq!(out.storage().spec().read_layout_order().to_vec(), &[1, 0]);
    }

    #[test]
    fn read_layout_order_splices_stacks_new_dim_at_its_shape_position() {
        let a = compact_2d_i32([3, 4]);
        // Both inputs are transposed [4, 3] views with layout [1, 0]. Stacking at dim 1 relabels
        // them to [2, 0], then the new dim splices in ahead of the first higher-numbered dim.
        let out = crate::ops::stack(
            (
                a.view().permute_dims(&[1, 0]),
                a.view().permute_dims(&[1, 0]),
            ),
            1,
        );
        assert_eq!(
            out.storage().spec().read_layout_order().to_vec(),
            &[1, 2, 0]
        );
    }

    #[test]
    fn combine_block_layout_takes_max_and_fixes_on_agreement() {
        // dim 0: `a` fixes it at the max len (4) -> fixed. dim 1: `b` fixes it at the max len (8),
        // the shorter `a` does not fix it -> fixed. dim 2: `a` fixes it at 2, below `b`'s 5 -> not
        // fixed. dim 3: equal len (5) but neither fixed -> not fixed.
        let layout_spec = |block_shape: &[BlockSize], fixed: &[bool]| {
            spec_with(
                block_shape,
                fixed,
                1.0,
                &[ScaleWeight::NONE; 4],
                &[0, 1, 2, 3],
            )
        };
        let a = layout_spec(&[4, 2, 2, 5], &[true, false, true, false]);
        let b = layout_spec(&[4, 8, 5, 5], &[false, true, false, false]);
        let (bs, fx) = combine_block_layout(&[a.as_ref(), b.as_ref()]);
        assert_eq!(bs.as_slice(), &[4, 8, 5, 5]);
        assert_eq!(bits(fx), [true, true, false, false]);
    }

    #[test]
    fn scalar_and_plain_keep_the_compact_block_shape() {
        let params = CompactParams::new().block_shape(&[1024, 1]).unwrap();
        let data = ndarray::Array2::<f32>::zeros((1024, 1024));
        let a = Array::compact_ndarray_with(&data, params).unwrap();
        let scalar = crate::__private::Scalar::new(2.0f32, &[1024, 1024]);
        let c = (a.view() * Array::from_storage(scalar.unwrap()))
            .compact()
            .unwrap();
        assert_eq!(c.storage().spec().block_shape()[..], [1024, 1]);
        let plain = Array::plain_ndarray_view(data.view()).unwrap();
        let c = (a + plain).compact().unwrap();
        assert_eq!(c.storage().spec().block_shape()[..], [1024, 1]);

        let params = CompactParams::new().block_shape(&[64, 64]).unwrap();
        let a = Array::compact_ndarray_with(&data, params).unwrap();
        let plain = Array::plain_ndarray_view(data.view()).unwrap();
        let c = (a + plain).compact().unwrap();
        assert_eq!(c.storage().spec().block_shape()[..], [64, 64]);
    }

    #[test]
    fn binary_op_keeps_block_shape_a_granularity_and_moves_coverage_to_gain() {
        // A small explicit block on dim 1. The broadcast must NOT inflate it: `block_shape` is the
        // storage granularity, and a tile cut below it re-decodes every block once per band. The
        // "cover this dim" wish lives in `read_shape_scale_weight` instead.
        // The ops consume their receiver, so build two identical arrays.
        let mk = || {
            let params = CompactParams::new().block_shape(&[3, 2]).unwrap();
            Array::compact_ndarray_with(
                &ndarray::Array::from_shape_vec([3, 4], (0..12i64).collect()).unwrap(),
                params,
            )
            .unwrap()
        };
        let a = mk();
        assert_eq!(a.storage().spec().block_shape()[1], 2);

        // std-like: reduce dim 1, re-insert it, broadcast back.
        let bc = mk().sum(1).insert_dim(1).broadcast(&[3, 4]);
        {
            let sp = bc.storage().spec();
            // The reduction dropped dim 1 and `insert_dim` put back a length-1 dim, so the
            // granularity there really is 1 - and the broadcast leaves it alone instead of
            // inflating it to the full extent 4, which is what used to force the tile off the
            // block grid.
            assert_eq!(sp.block_shape()[1], 1, "broadcast forwards the granularity");
            assert_eq!(
                sp.read_shape_scale_weight(),
                &[ScaleWeight::NONE, ScaleWeight::FULL]
            );
        }

        let out = a.maximum(bc);
        let sp = out.storage().spec();
        assert_eq!(sp.block_shape().as_slice(), &[3, 2]);
        // `a` fixes both dims, and the shorter unfixed dim 1 (1) of the broadcast does not unfix it.
        assert_eq!(bits(sp.block_shape_fixed_dims()), [true, true]);
        // The broadcasted operand is much the costlier (64 vs 8), so it dominates the combined
        // gain: 64 * 1.0 / (8 + 64 + 1).
        assert_eq!(sp.element_cost(), 8.0 + 64.0 + 1.0);
        assert_eq!(sp.read_shape_scale_weight()[0], ScaleWeight::NONE);
        assert_weight(sp.read_shape_scale_weight()[1], 64.0 / 73.0);
    }

    #[test]
    fn plain_leaf_read_shape_scale_order_follows_strides() {
        // C-contiguous: most contiguous (last) dim scales first, like a compact leaf - i.e. it
        // sorts last in the order.
        let c = Array::plain_ndarray(
            ndarray::Array::from_shape_vec([3, 4], (0..12i32).collect()).unwrap(),
        )
        .unwrap();
        assert_eq!(
            c.storage().spec().read_shape_scale_order().to_vec(),
            &[0, 1]
        );

        // A size-1 dim reads the same regardless of coverage, so it scales last.
        let s = Array::plain_ndarray(
            ndarray::Array::from_shape_vec([3, 1], (0..3i32).collect()).unwrap(),
        )
        .unwrap();
        assert_eq!(
            s.storage().spec().read_shape_scale_order().to_vec(),
            &[0, 1]
        );
    }

    #[test]
    fn dim_bitmap_filled_and_len() {
        let all = DimBitmap::filled(3, true);
        assert_eq!(all.len(), 3);
        assert_eq!(bits(all), [true, true, true]);

        let none = DimBitmap::filled(3, false);
        assert_eq!(none.len(), 3);
        assert_eq!(bits(none), [false, false, false]);

        assert_eq!(DimBitmap::filled(0, true).len(), 0);
        assert_eq!(DimBitmap::filled(8, true).len(), 8);
    }

    #[test]
    fn dim_bitmap_get_set() {
        let mut bm = DimBitmap::filled(3, false);
        assert!(!bm.get(0));
        bm.set(2, true);
        assert!(bm.get(2));
        assert!(!bm.get(1));
        bm.set(2, false);
        assert!(!bm.get(2));

        assert!(DimBitmap::filled(8, true).get(0));
        assert!(DimBitmap::filled(8, true).get(7));
    }

    #[test]
    fn dim_bitmap_all() {
        assert!(DimBitmap::filled(8, true).all());
        assert!(DimBitmap::filled(0, true).all());
        assert!(!DimBitmap::filled(1, false).all());

        let mut bm = DimBitmap::filled(2, false);
        bm.set(0, true);
        assert!(!bm.all());
        bm.set(1, true);
        assert!(bm.all());
    }

    #[test]
    fn dim_bitmap_insert() {
        // [fixed, free, fixed], insert a non-fixed dim at pos 1 -> [fixed, free(new), free, fixed]
        let mut bm = DimBitmap::filled(3, false);
        bm.set(0, true);
        bm.set(2, true);
        bm.insert(1, false);
        assert_eq!(bm.len(), 4);
        assert_eq!(bits(bm), [true, false, false, true]);

        // insert at the front shifts everything up.
        let mut bm = DimBitmap::filled(1, false);
        bm.set(0, true);
        bm.insert(0, false);
        assert_eq!(bits(bm), [false, true]);
    }

    #[test]
    fn dim_bitmap_from_into_iter_roundtrips() {
        let src = [true, false, true, false];
        let bm: DimBitmap = src.iter().copied().collect();
        assert_eq!(bm.len(), 4);
        assert_eq!(bits(bm), src);

        // Reorder/select via iterators (what the ops do): keep dims 0 and 2.
        let selected: DimBitmap = bm
            .into_iter()
            .enumerate()
            .filter_map(|(dim, c)| (dim == 0 || dim == 2).then_some(c))
            .collect();
        assert_eq!(bits(selected), [true, true]);
    }

    #[test]
    fn read_size_normalizes_and_converts() {
        // min floored at 1, max raised to at least min.
        assert_eq!(ReadSize::new(0, 0), ReadSize::new(1, 1));
        let huge = ReadSize::new(u64::MAX, u64::MAX);
        let half = isize::MAX as u64 / 2;
        assert_eq!((huge.min, huge.max), (half, half));
        let rs = ReadSize::new(10, 4); // max < min -> max raised to min
        assert_eq!((rs.min, rs.max), (10, 10));

        let rs = ReadSize::new(32 * 1024, 256 * 1024);
        assert_eq!((rs.min, rs.max), (32 * 1024, 256 * 1024));

        // nitems divides by itemsize, flooring each at 1.
        let (min_n, max_n) = ReadSize::new(32, 256).nitems(4u16);
        assert_eq!((min_n, max_n), (8, 64));
        let (min_n, max_n) = ReadSize::new(2, 256).nitems(4u16); // 2/4 -> floored to 1
        assert_eq!((min_n, max_n), (1, 64));
    }

    #[test]
    fn block_shape_fixed_dims_controls_scaling() {
        use crate::dtype::Dtyped;

        // All dims fixed by default: the explicit block shape is preserved exactly.
        let spec = CompactParams::new()
            .block_shape(&[4, 4])
            .unwrap()
            .into_spec(&[1024, 1024], &i32::DTYPE, ArraySpecFlags::default())
            .unwrap();
        assert_eq!(spec.as_ref().block_shape().as_slice(), &[4, 4]);
        assert!(spec.as_ref().block_shape_fixed_dims().all());

        // Release dim 1: it may grow to fill the block-size budget, while dim 0 stays pinned.
        let spec = CompactParams::new()
            .block_shape(&[4, 4])
            .unwrap()
            .block_shape_fixed_dims(&[true, false])
            .unwrap()
            .block_size(4 * 1024 * i32::DTYPE.itemsize() as u64)
            .into_spec(&[1024, 1024], &i32::DTYPE, ArraySpecFlags::default())
            .unwrap();
        let bs = spec.as_ref().block_shape();
        assert_eq!(bs[0], 4, "fixed dim 0 must be preserved");
        assert!(bs[1] > 4, "non-fixed dim 1 should scale up: {bs:?}");
        assert!(spec.as_ref().block_shape_fixed_dims().get(0));
        assert!(!spec.as_ref().block_shape_fixed_dims().get(1));
    }

    #[test]
    fn block_shape_larger_than_array_is_clamped() {
        use crate::dtype::Dtyped;

        let spec = CompactParams::new()
            .block_shape(&[1024, 1, 8])
            .unwrap()
            .into_spec(&[4, 3, 0], &i32::DTYPE, ArraySpecFlags::default())
            .unwrap();
        assert_eq!(spec.as_ref().block_shape().as_slice(), &[4, 1, 1]);
    }

    #[test]
    fn block_shape_fixed_dims_without_block_shape_errors() {
        use crate::dtype::Dtyped;
        let params = CompactParams::new()
            .block_shape_fixed_dims(&[false])
            .unwrap();
        let result = params.into_spec(&[8], &i32::DTYPE, ArraySpecFlags::default());
        match result {
            Err(e) => assert!(matches!(e.kind(), crate::error::ErrorKind::InvalidArgument)),
            Ok(_) => panic!("expected InvalidArgument error"),
        }
    }

    #[test]
    fn block_shape_fixed_dims_length_mismatch_errors() {
        use crate::dtype::Dtyped;
        // A 3-element fixed-dims mask on a 2-D array is a length mismatch.
        let params = CompactParams::new()
            .block_shape(&[4, 4])
            .unwrap()
            .block_shape_fixed_dims(&[true, false, true])
            .unwrap();
        let result = params.into_spec(&[1024, 1024], &i32::DTYPE, ArraySpecFlags::default());
        match result {
            Err(e) => assert!(matches!(e.kind(), crate::error::ErrorKind::InvalidArgument)),
            Ok(_) => panic!("expected InvalidArgument error"),
        }
    }

    #[test]
    fn example() {
        let data = ndarray::Array2::<f32>::zeros((1024, 1024));
        let params = CompactParams::new().block_shape(&[64, 64]).unwrap();
        let za = Array::compact_ndarray_with(&data, params).unwrap();

        // After a shape-changing op, pin the block shape explicitly.
        let out_params = CompactParams::new().block_shape(&[128, 128]).unwrap();
        let transposed = za.permute_dims(&[1, 0]).compact_with(out_params).unwrap();
        assert_eq!(transposed.shape(), &[1024, 1024]);
    }

    #[test]
    fn flattened_codec_methods_roundtrip() {
        use crate::codec::{Codec, Filter};

        // Unset by default -> getters return None.
        assert!(CompactParams::new().codec_params.is_none());

        let params = CompactParams::new()
            .codec(Codec::Zstd)
            .level(7)
            .unwrap()
            .filters(&[Filter::ByteShuffle, Filter::BitShuffle])
            .unwrap();

        let codec_params = params.codec_params.as_ref().unwrap();
        assert!(matches!(codec_params.codec, Codec::Zstd));
        assert_eq!(codec_params.level, 7);
        assert_eq!(codec_params.filters.len(), 2);
        assert_eq!(codec_params.filters.len(), 2);
    }

    #[test]
    fn read_size_defaults_to_cache_window() {
        use crate::dtype::Dtyped;
        use crate::util::cpu_cache::cache_sizes;
        let spec = CompactParams::new()
            .block_shape(&[8])
            .unwrap()
            .into_spec(&[8], &i32::DTYPE, ArraySpecFlags::default())
            .unwrap();
        let rs = spec.as_ref().read_params().read_size;
        let cs = cache_sizes();
        let block_size = 8 * i32::DTYPE.itemsize() as u64;
        // When unset, the read-size window is derived automatically from the CPU cache sizes:
        // a valid, non-degenerate range no smaller than the block and bounded by the caches.
        assert!(
            rs.min >= block_size,
            "min {} < block_size {block_size}",
            rs.min
        );
        assert!(rs.min <= rs.max, "min {} > max {}", rs.min, rs.max);
        assert!(rs.max <= cs.l2 as u64, "max {} > l2 {}", rs.max, cs.l2);
    }

    // ---- block-shape scaling heuristics ----
    //
    // `scale_block_shape` chooses a per-dimension block length so that the total block volume
    // (product of the lengths) stays approximately within `block_size_max` items, filling that
    // budget greedily from the innermost (last) dim outward. `scale_dim[d] == false` marks a
    // fixed dim that must keep its input length; scaled dims are sized by `block_len_heuristic`
    // and clamped to `[1, shape[d]]`. Because the heuristics only approximate the target, the
    // budget assertions below check "not wildly over", not a strict ceiling.

    use crate::storage::compact::BlockSize;

    fn sbs(
        block_shape: &[BlockSize],
        scale_dim: &[bool],
        block_size_max: u64,
        shape: &[u64],
    ) -> Vec<BlockSize> {
        CompactParams::scale_block_shape(block_shape, scale_dim, block_size_max, shape).to_vec()
    }

    fn vol(block: &[BlockSize]) -> u64 {
        block.iter().map(|&b| b as u64).product()
    }

    #[test]
    fn scale_block_shape_output_len_matches_ndim() {
        assert_eq!(
            sbs(&[1, 1, 1], &[true, true, true], 1000, &[100, 100, 100]).len(),
            3
        );
        assert_eq!(sbs(&[4], &[false], 1000, &[100]).len(), 1);
    }

    #[test]
    fn scale_block_shape_preserves_fixed_dims() {
        // dims 0 and 2 are fixed and must survive unchanged; dim 1 is scaled.
        let out = sbs(&[7, 1, 3], &[false, true, false], 10_000, &[100, 100, 100]);
        assert_eq!(out[0], 7);
        assert_eq!(out[2], 3);
    }

    #[test]
    fn scale_block_shape_clamps_within_shape() {
        // Every chosen block length must land in [1, shape[dim]], scaled or fixed.
        for (bs, sd, budget, shape) in [
            (vec![1, 1], vec![true, true], 64u64, vec![50u64, 50]),
            (vec![1, 1, 1], vec![true, true, true], 1000, vec![7, 200, 3]),
            (vec![1], vec![true], 10, vec![1000]),
            (vec![1], vec![true], 1_000_000, vec![5]),
        ] {
            let out = sbs(&bs, &sd, budget, &shape);
            for (d, &b) in out.iter().enumerate() {
                assert!(b >= 1, "dim {d}: block len {b} < 1 for shape {shape:?}");
                assert!(
                    b as u64 <= shape[d].max(1),
                    "dim {d}: block len {b} exceeds shape {}",
                    shape[d]
                );
            }
        }
    }

    #[test]
    fn scale_block_shape_singleton_scaled_dim_is_one() {
        // A scaled dimension of extent 1 must collapse to a block length of 1.
        let out = sbs(&[1, 1], &[true, true], 1000, &[1, 500]);
        assert_eq!(out[0], 1);
        // A fully-degenerate shape stays all ones.
        assert_eq!(sbs(&[1, 1], &[true, true], 1000, &[1, 1]), vec![1, 1]);
    }

    #[test]
    fn scale_block_shape_fully_auto_stays_near_budget() {
        // The all-scaled path must not blow far past the budget. Also guards the `multiple_of`
        // cap fix (dim_len.min(max_block_len)) via a huge dim with a tiny budget.
        for (budget, shape) in [
            (64u64, vec![1_000_000u64]),
            (100, vec![1000]),
            (1000, vec![1000, 1000]),
            (256, vec![10_000, 10_000]),
            (4096, vec![64, 64, 64]),
        ] {
            let ndim = shape.len();
            let out = sbs(&vec![1; ndim], &vec![true; ndim], budget, &shape);
            assert!(
                vol(&out) <= budget * 8,
                "fully-auto volume {} >> budget {budget} for shape {shape:?}: {out:?}",
                vol(&out)
            );
        }
    }

    #[test]
    fn scale_block_shape_reserves_budget_for_outer_fixed_dim() {
        // Regression: an OUTER fixed dim (index 0, processed last) must still be reserved out of
        // the budget when an inner scaled dim is sized, or the block overshoots wildly.
        let out = sbs(&[50, 1], &[false, true], 100, &[1000, 1000]);
        assert_eq!(out[0], 50, "fixed dim must be preserved");
        assert!(
            vol(&out) <= 100 * 4,
            "outer fixed dim not reserved out of budget: volume {} for {out:?}",
            vol(&out)
        );
    }

    #[test]
    fn scale_block_shape_inner_fixed_dim_stays_near_budget() {
        // Symmetric case: an INNER fixed dim (last index, processed first) is already accounted
        // for even before the fix. Ensures the fix does not regress this direction.
        let out = sbs(&[1, 50], &[true, false], 100, &[1000, 1000]);
        assert_eq!(out[1], 50);
        assert!(vol(&out) <= 100 * 4, "volume {} for {out:?}", vol(&out));
    }

    #[test]
    fn scale_block_shape_scaled_dim_yields_to_fixed_dims() {
        // Two fixed dims already exceed the budget; the remaining scaled dim must shrink to 1
        // rather than greedily taking the whole budget on top of them.
        let out = sbs(&[40, 40, 1], &[false, false, true], 100, &[100, 100, 100]);
        assert_eq!(out[0], 40);
        assert_eq!(out[1], 40);
        assert_eq!(
            out[2], 1,
            "scaled dim should collapse to 1 under budget pressure: {out:?}"
        );
    }

    #[test]
    fn block_len_heuristic_returns_one_for_degenerate_dim() {
        assert_eq!(CompactParams::block_len_heuristic(5, 1, 1000, 1), 1);
        assert_eq!(CompactParams::block_len_heuristic(1, 0, 1000, 1), 1);
    }

    #[test]
    fn block_len_heuristic_never_exceeds_dim_len_or_budget() {
        // Result stays within the dimension extent and roughly within the per-dim budget
        // (max_volume / inner_block_volume). Guards the `multiple_of` cap fix.
        for (base, dim_len, max_volume, inner) in [
            (1u32, 1_000_000u64, 64u64, 1u64),
            (1, 1000, 100, 1),
            (1, 1000, 100, 50),
            (8, 500, 4096, 2),
            (1, 10, 1_000_000, 1),
        ] {
            let b = CompactParams::block_len_heuristic(base, dim_len, max_volume, inner) as u64;
            assert!(b >= 1 && b <= dim_len, "block len {b} out of [1,{dim_len}]");
            let budget = (max_volume / inner).max(1);
            assert!(
                b <= budget * 4,
                "block len {b} >> per-dim budget {budget} (base={base}, dim_len={dim_len})"
            );
        }
    }

    #[test]
    fn block_len_heuristic_budget_shrinks_with_inner_volume() {
        // A larger inner-block volume leaves less budget, so the chosen length cannot grow.
        let big = CompactParams::block_len_heuristic(1, 10_000, 4096, 1);
        let small = CompactParams::block_len_heuristic(1, 10_000, 4096, 64);
        assert!(
            small <= big,
            "expected {small} <= {big} as inner volume grows"
        );
    }

    // ---- Zero-itemsize dtypes ----
    //
    // `Dtype` supports itemsize 0 (an empty struct), but an array of such a dtype does
    // not: the block layout is derived by dividing a byte budget by the itemsize. `tune` is the
    // single gate every leaf storage passes through, so it is where the rejection belongs.

    fn zero_itemsize_dtype() -> crate::dtype::Dtype {
        let d = crate::dtype::Dtype::from_fields(vec![]).unwrap();
        assert_eq!(d.itemsize(), 0);
        d
    }

    #[test]
    fn tune_rejects_zero_itemsize() {
        let mut params = CompactParams::new();
        let err = params.tune(&[8], &zero_itemsize_dtype()).unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::UnsupportedDtype);
    }

    #[test]
    fn into_spec_rejects_zero_itemsize() {
        let err = CompactParams::new()
            .into_spec(&[8], &zero_itemsize_dtype(), ArraySpecFlags::default())
            .map(|_| ())
            .unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::UnsupportedDtype);
    }

    // The leaf storages, through their public entry points.

    #[test]
    fn compact_nd_ptr_rejects_zero_itemsize() {
        let buf = [0u8; 8];
        let result = unsafe {
            Array::<crate::storage::Compact<crate::TypeDyn>>::compact_ndarray_ptr(
                buf.as_ptr(),
                &[4],
                &[0usize],
                zero_itemsize_dtype(),
                CompactParams::new(),
            )
        };
        assert_eq!(
            result.unwrap_err().kind(),
            crate::error::ErrorKind::UnsupportedDtype
        );
    }

    #[test]
    fn plain_ndarray_ptr_rejects_zero_itemsize() {
        let buf = [0u8; 8];
        let result = unsafe {
            Array::<crate::storage::PlainView<'_, crate::TypeDyn>>::plain_ndarray_ptr(
                buf.as_ptr(),
                &[4],
                &[0usize],
                zero_itemsize_dtype(),
            )
        };
        assert_eq!(
            result.unwrap_err().kind(),
            crate::error::ErrorKind::UnsupportedDtype
        );
    }

    // An empty struct is a `Dtyped` type with itemsize 0, so it reaches `tune` through `T::DTYPE`
    // rather than through a caller-supplied runtime dtype.
    #[test]
    fn compact_fn_rejects_zero_itemsize_element() {
        #[derive(Copy, Clone, crate::dtype::Dtyped)]
        #[dtyped(crate = "crate")]
        #[repr(C)]
        struct Empty {}

        let result = CompactArray::<Empty>::compact_fn(&[4], |_| Empty {});
        assert_eq!(
            result.unwrap_err().kind(),
            crate::error::ErrorKind::UnsupportedDtype
        );
    }

    // An empty shape whose size would overflow if a zero dim grew to one. Ops on an existing
    // array assume its shape is valid, so every constructor must reject this up front.
    const OVERFLOWING_EMPTY_SHAPE: [u64; 3] = [0, 1 << 40, 1 << 40];

    #[test]
    fn into_spec_rejects_overflowing_shape() {
        let err = CompactParams::new()
            .into_spec(
                &OVERFLOWING_EMPTY_SHAPE,
                &<i32 as crate::dtype::Dtyped>::DTYPE,
                ArraySpecFlags::default(),
            )
            .map(|_| ())
            .unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidShapeOperation);
    }

    #[test]
    fn compact_fn_rejects_overflowing_shape() {
        let result = Array::compact_fn(&OVERFLOWING_EMPTY_SHAPE, |_| 0i32);
        assert_eq!(
            result.unwrap_err().kind(),
            crate::error::ErrorKind::InvalidShapeOperation
        );
    }

    #[test]
    fn compact_rejects_overflowing_padded_shape() {
        // 3 * 0x5555_5555_5555_5555 == u64::MAX, and the block dim 2 pads the 3 to 4.
        let shape = [0, 3, 0x5555_5555_5555_5555];
        let params = CompactParams::new().block_shape(&[1, 2, 1]).unwrap();
        let result = Array::compact_fn_with(&shape, params, |_| 0u8);
        assert_eq!(
            result.unwrap_err().kind(),
            crate::error::ErrorKind::InvalidShapeOperation
        );
        let a = Array::compact_ndarray(&ndarray::Array3::<u8>::zeros((0, 1, 1))).unwrap();
        let a = a.broadcast(&[0, 3, 0x5555_5555_5555_5555]);
        assert!(a.compact().is_err());
        assert!(
            a.write_to(std::io::Cursor::new(vec![]), CompactParams::default())
                .is_err()
        );
    }

    #[test]
    fn plain_ndarray_ptr_rejects_overflowing_shape() {
        let buf = [0u8; 8];
        let result = unsafe {
            Array::<crate::storage::PlainView<'_, crate::TypeDyn>>::plain_ndarray_ptr(
                buf.as_ptr(),
                &OVERFLOWING_EMPTY_SHAPE,
                &[0usize; 3],
                <i32 as crate::dtype::Dtyped>::DTYPE,
            )
        };
        assert_eq!(
            result.unwrap_err().kind(),
            crate::error::ErrorKind::InvalidShapeOperation
        );
    }

    #[test]
    fn scalar_rejects_overflowing_shape() {
        let result = crate::__private::Scalar::new(0i32, &OVERFLOWING_EMPTY_SHAPE).map(|_| ());
        assert_eq!(
            result.unwrap_err().kind(),
            crate::error::ErrorKind::InvalidShapeOperation
        );
    }

    #[test]
    fn read_tiling_flags_roundtrip() {
        use super::ReadTiling::{Fusable, PullSinglePass, SinglePass, Tiled, ZeroCopy};
        assert_eq!(ArraySpecFlags::new().read_tiling(), Tiled);
        for kind in [ZeroCopy, Fusable, SinglePass, PullSinglePass, Tiled] {
            let flags = ArraySpecFlags::new().set_compact().with_read_tiling(kind);
            assert_eq!(flags.read_tiling(), kind);
            assert!(flags.is_compact());
            let flags = flags.with_read_tiling(Tiled).with_read_tiling(kind);
            assert_eq!(flags.read_tiling(), kind);
            assert!(!flags.may_lock());
            assert_eq!(flags.with_may_lock(true).read_tiling(), kind);
        }
    }

    #[test]
    fn read_tiling_of_expressions() {
        use super::ReadTiling::{self, Fusable, PullSinglePass, SinglePass, Tiled, ZeroCopy};
        use crate::StorageBase;
        use crate::ops::{concatenate, stack};
        use crate::storage::scalar::Scalar;

        fn kind<S: StorageBase>(a: Array<S>) -> ReadTiling {
            a.storage().spec().read_tiling()
        }
        let data = ndarray::Array2::<i32>::zeros((4, 6));
        let plain = || Array::plain_ndarray(data.clone()).unwrap();
        let compact = || Array::compact_ndarray(&data).unwrap();
        let row = || Array::plain_ndarray(ndarray::Array2::<i32>::zeros((1, 6))).unwrap();
        let scalar = |shape: &[u64]| Array::from_storage(Scalar::new(1i32, shape).unwrap());

        // Leaves
        assert_eq!(kind(plain()), ZeroCopy);
        assert_eq!(kind(scalar(&[4, 6])), ZeroCopy);
        assert_eq!(kind(compact()), SinglePass);

        // Element-wise ops fuse over zero-copy leaves, whatever the depth
        assert_eq!(kind(-plain()), Fusable);
        assert_eq!(kind(plain() + plain()), Fusable);
        assert_eq!(kind((plain() + plain()) * plain()), Fusable);
        assert_eq!(kind(plain() + scalar(&[4, 6])), Fusable);
        assert_eq!(kind(plain().map(|x: i32| x * 2)), Fusable);
        assert_eq!(kind(row().broadcast(&[4, 6]) + plain()), Fusable);
        // A compact leaf is decompressed into a temporary
        assert_eq!(kind(-compact()), Tiled);
        assert_eq!(kind(compact() + plain()), Tiled);

        // Views of a view are views
        assert_eq!(kind(plain().slice((1..3, ..))), ZeroCopy);
        assert_eq!(kind(plain().permute_dims(&[1, 0])), ZeroCopy);
        assert_eq!(kind(plain().insert_dim(0).remove_dim(0)), ZeroCopy);
        assert_eq!(kind(row().broadcast(&[4, 6])), ZeroCopy);
        assert_eq!(kind(plain().transmute_elements::<u32>()), ZeroCopy);
        // Re-strided ops forward a top-level read, but a parent can't fuse through them
        assert_eq!(kind((-plain()).slice((1..3, ..))), SinglePass);
        assert_eq!(kind((-plain()).permute_dims(&[1, 0])), SinglePass);
        assert_eq!(kind(compact().insert_dim(0)), SinglePass);
        assert_eq!(kind(-(-plain()).permute_dims(&[1, 0])), Tiled);
        // Broadcast pulls its input, it is only free over a view. Otherwise a pull fills one
        // temporary no bigger than the region, but a push needs tiling
        assert_eq!(kind((-row()).broadcast(&[4, 6])), PullSinglePass);
        let broadcast = || compact().slice((0..1, ..)).broadcast(&[4, 6]);
        assert_eq!(kind(broadcast()), PullSinglePass);
        assert_eq!(kind(broadcast().permute_dims(&[1, 0])), PullSinglePass);
        assert_eq!(kind(broadcast().slice((.., 1..3))), PullSinglePass);
        let stepped = (.., crate::ops::SliceItem::new(None, None, 2));
        assert_eq!(kind(broadcast().slice(stepped)), Tiled);
        assert_eq!(kind(-broadcast()), Tiled);
        assert_eq!(kind(concatenate((broadcast(), broadcast()), 0)), Tiled);

        // Copies
        assert_eq!(kind(plain().flip(0)), SinglePass);
        assert_eq!(kind(plain().repeat(2, 0)), SinglePass);
        assert_eq!(kind(plain().tile(2, 0)), SinglePass);
        assert_eq!(kind(compact().tile(2, 0)), Tiled);
        assert_eq!(kind(plain().roll(1, 0)), SinglePass);
        assert_eq!(kind(compact().roll(1, 0)), SinglePass);
        assert_eq!(kind(plain().reshape(&[24])), SinglePass);
        assert_eq!(kind(concatenate((plain(), plain()), 0)), SinglePass);
        assert_eq!(kind(concatenate((compact(), -plain()), 0)), SinglePass);
        assert_eq!(kind(concatenate((plain(), -compact()), 0)), Tiled);
        assert_eq!(kind(stack((plain(), compact()), 0)), SinglePass);

        // Type-erased, a parent reads it with `read_data`
        assert_eq!(kind(plain().into_any()), ZeroCopy);
        assert_eq!(kind((-plain()).into_any()), SinglePass);
        assert_eq!(kind(-plain().into_any()), Fusable);
        let any_neg = (-plain()).into_any();
        assert_eq!(kind(any_neg + plain()), Tiled);

        // Reductions are left tiled for now
        assert_eq!(kind(plain().sum(0usize)), Tiled);
    }
}
