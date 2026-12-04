//! Block-compressed nd-array storage backends.
//!
//! This module provides the three concrete [`StorageBase`] implementations that store array
//! data as independently compressed nd-blocks:
//!
//! - [`Compact`] - heap-allocated; the standard in-memory storage.
//! - [`CompactView`] - borrows its data from an existing byte buffer.
//! - [`CompactMmap`] - memory-mapped; the OS pages data from disk on demand.
//!
//! All three are thin wrappers around [`ArrayBlockTableStorageBase`], which contains the
//! actual nd-array logic and delegates 1D block I/O to
//! [`BlockTable`](crate::storage::block::BlockTable).

use std::marker::PhantomData;

use crate::codec::EncoderParams;
use crate::dimension::dim_arr;
use crate::dtype::{Alignment, Dtype};
use crate::element_type::check_element_type;
use crate::error::{Result, check_get_range, check_region_size};
use crate::storage::block::{BlockLocation, BlockSize, BlockTable, BlockTableStorage, Owned, View};
use crate::storage::cache_id::ArrayCacheId;
use crate::storage::params::{ArraySpecFlags, ArraySpecOwned, ReadTiling};
use crate::storage::{
    ArraySpec, CompactParams, ElementType, Index, OutBuf, StorageMut, StridedBuf, check_out_buf,
};
use crate::util::iter::NdIter;
use crate::util::{
    Func, NdCopier, PtrMutNoalias, PtrNoalias, SliceExt, calc_block_end, cast_slice_mut,
    default_strides, scale_read_shape,
};
use crate::{Array, Context, Dim, DimDyn, DimVec, Dimension, StorageBase};

/// Heap-allocated, block-compressed nd-array storage.
///
/// The array data is divided into fixed-size nd-blocks, each compressed independently, and the
/// compressed bytes are held in a heap buffer owned by this struct.
///
/// The type parameter **`ET: ElementType`** is the compile-time element type, either the element
/// type itself (e.g. `Compact<f32>`) or [`TypeDyn`](crate::TypeDyn) (runtime only). Arrays built
/// from typed sources are typed; arrays loaded from disk carry `TypeDyn`. Use
/// [`Array::into_typed`](crate::Array::into_typed) to go from `TypeDyn` to a static type.
///
/// Created by [`Array::compact_ndarray`](crate::Array::compact_ndarray),
/// [`Array::compact`](crate::Array::compact) and their variants or by deserializing an archive
/// file. The memory-mapped equivalent is [`CompactMmap`].
///
/// Its block layout and compression settings are available through methods of `Array`, e.g.
/// [`Array::block_shape`].
///
/// # Block codec pipeline
///
/// Each block is encoded through a two-stage pipeline before being stored:
///
/// ```text
/// raw block bytes
///     |
///     v
/// [ Filter 0 ] -> [ Filter 1 ] -> ...  (optional pre-compression transforms)
///     |
///     v
/// [ Codec (e.g. Zstd) ]                (lossless compression)
///     |
///     v
/// stored block bytes
/// ```
///
/// Decoding reverses the pipeline exactly: decompress first, then apply the filters in reverse
/// order.
///
/// ## Configuration
///
/// The codec, compression level, and filter pipeline are chosen at write time through
/// [`CompactParams`]: [`codec`](CompactParams::codec), [`level`](CompactParams::level), and
/// [`filters`](CompactParams::filters). They are stored alongside the data, so readers never need
/// to know them in advance.
///
/// ## Filters
///
/// [`Filter`](crate::storage::Filter)s are byte-level transforms that rearrange element data into a layout
/// that compresses better. [`Filter::ByteShuffle`](crate::storage::Filter::ByteShuffle), the default, suits
/// most numeric data; [`Filter::BitShuffle`](crate::storage::Filter::BitShuffle) can compress low-entropy
/// data further at higher CPU cost.
///
/// ## Context
///
/// [`Context`](crate::Context) holds a long-lived decompressor and reusable scratch
/// buffers. Reads without one create one per call, borrowing the decompressor of the thread; pass
/// one to the `to_buf_*` reads (e.g. [`Array::to_buf_slice`](crate::Array::to_buf_slice)) to also
/// reuse the scratch buffers across many block reads.
///
/// # Writing
///
/// A `Compact` array can be written in place, e.g. by
/// [`Array::assign_array`](crate::Array::assign_array): each block the write touches is encoded
/// again with the codec and filters of the array.
pub struct Compact<ET>(pub(crate) ArrayBlockTableStorageBase<crate::storage::block::Owned, ET>);

/// Borrowed, block-compressed nd-array storage.
///
/// Same layout as [`Compact`] but borrows its compressed bytes from an existing byte slice
/// instead of owning them. Used internally when constructing temporary views into a
/// pre-encoded buffer.
///
/// Its block layout and compression settings are available through methods of `Array`, e.g.
/// [`Array::block_shape`].
pub struct CompactView<'a, ET>(
    pub(crate) ArrayBlockTableStorageBase<crate::storage::block::View<'a>, ET>,
);

/// Memory-mapped, block-compressed nd-array storage.
///
/// Same layout as [`Compact`] (see there for details) but the compressed bytes are served from a
/// memory-mapped file. The OS pages data into memory on demand, avoiding a full file read at open
/// time. Arrays loaded via mmap always start as `CompactMmap<TypeDyn>`, as the element type is read
/// from the file header at runtime.
///
/// Created by [`Array::read_from_file_mmap`](crate::Array::read_from_file_mmap).
///
/// Its block layout and compression settings are available through methods of `Array`, e.g.
/// [`Array::block_shape`].
pub struct CompactMmap<ET>(pub(crate) ArrayBlockTableStorageBase<crate::storage::block::Mmap, ET>);
macro_rules! impl_array_storage {
    ($Storage:ident < $($lt:lifetime,)? ET >) => {
        impl<$($lt,)? ET> crate::storage::ArrayStorageImpl for $Storage<$($lt,)? ET> {}
        impl<$($lt,)? ET> StorageBase for $Storage<$($lt,)? ET>
        where
            ET: crate::ElementType,
        {
            type ElementType = ET;

            #[inline(always)]
            fn read_data<'rd>(
                &'rd self,
                index: &Index<'_>,
                context: &Context,
                out: crate::storage::OutBuf<'_, 'rd>,
            ) -> Result<()> {
                self.0.read_data(index, context, out)
            }

            #[inline(always)]
            fn shape(&self) -> &[u64] {
                self.0.shape()
            }
            #[inline(always)]
            fn dtype(&self) -> &Dtype {
                self.0.blocks.dtype()
            }

            #[inline(always)]
            fn spec(&self) -> ArraySpec<'_> {
                self.0.spec.as_ref()
            }

            fn info(&self) -> crate::storage::ArrayStorageInfo<'_> {
                crate::storage::ArrayStorageInfo::new("Compact")
            }

            fn downcast_variant_ref(&self) -> Option<crate::storage::StorageVariantRef<'_>> {
                let view = self.0.as_view().element_type_change().unwrap();
                Some(crate::storage::StorageVariantRef::Compact(CompactView(view)))
            }

            type ElementTypeChange<NewET: ElementType> = $Storage<$($lt,)? NewET>;
            #[inline]
            fn element_type_change<NewET: ElementType>(self) -> Result<Self::ElementTypeChange<NewET>> {
                Ok($Storage(self.0.element_type_change()?))
            }
        }
    };
}
impl_array_storage!(Compact<ET>);
impl_array_storage!(CompactView<'a, ET>);
impl_array_storage!(CompactMmap<ET>);

/// Nd-array layer on top of [`BlockTable<S>`](crate::storage::block::BlockTable).
///
/// Bridges the nd-array world of [`StorageBase`] and the 1D block world of [`BlockTable`].
/// The array's nd-blocks are stored in row-major order in the `BlockTable`: an nd-block at
/// grid position `(b0, b1, ..., bn)` has 1D index
/// `b0 * block_grid_shape[1] * ... * block_grid_shape[n] + ... + bn`.
///
/// The number of blocks per dimension is `block_grid_shape[d] = ceil(shape[d] / block_shape[d])`.
/// All blocks in the `BlockTable` are full-size: blocks at the array edge are padded, so `shape[d]`
/// need not be a multiple of `block_shape[d]`.
///
/// The block shape (in items, not bytes) and codec params are kept in `spec` - not in
/// `BlockTable` - so that [`StorageBase::spec`] can propagate them through lazy view operations
/// and [`compact_with`](crate::Array::compact_with).
pub(crate) struct ArrayBlockTableStorageBase<S, ET>
where
    S: BlockTableStorage,
{
    pub(crate) blocks: BlockTable<S>,
    shape: DimDyn,
    element_type: PhantomData<ET>,

    pub(crate) spec: ArraySpecOwned,
    cache_id: ArrayCacheId,
}
impl<S, ET> ArrayBlockTableStorageBase<S, ET>
where
    S: BlockTableStorage,
{
    /// Construct the nd-array layer from a pre-built `BlockTable`.
    ///
    /// The block shape resolved from `params` must match the block geometry already encoded in
    /// `blocks`.
    pub(crate) fn new(blocks: BlockTable<S>, shape: DimDyn, params: CompactParams) -> Result<Self>
    where
        ET: ElementType,
    {
        check_element_type::<ET>(blocks.dtype())?;
        let shape_slice = shape.as_slice();
        let mut spec = params.into_spec(
            shape_slice,
            blocks.dtype(),
            ArraySpecFlags::new()
                .set_compact()
                .with_read_tiling(ReadTiling::SinglePass),
        )?;
        // Reading a compact element is more expensive than reading a plain element (1).
        spec.dynamic_mut().element_cost = 8.0;
        let block_shape = spec.as_ref().block_shape();
        debug_assert_eq!(
            block_shape.iter().map(|&b| b as u64).product::<u64>(),
            blocks.block_size as u64
        );
        debug_assert_eq!(
            shape_slice
                .iter()
                .zip(block_shape)
                .map(|(&s, &b)| s.div_ceil(b as u64))
                .product::<u64>(),
            blocks.nblocks()
        );
        let cache_id = ArrayCacheId::new();
        spec.dynamic_mut().add_cache_id(cache_id);
        Ok(Self {
            blocks,
            shape,
            element_type: PhantomData,
            spec,
            cache_id,
        })
    }

    /// Returns the nd-block shape (items per dimension) used by this storage.
    #[inline(always)]
    pub(crate) fn block_shape(&self) -> &[BlockSize] {
        self.spec.as_ref().block_shape()
    }

    #[inline(always)]
    pub(crate) fn shape(&self) -> &[u64] {
        self.shape.as_slice()
    }

    #[inline]
    fn read_data<'rd>(
        &'rd self,
        index: &Index<'_>,
        context: &Context,
        out: OutBuf<'_, 'rd>,
    ) -> Result<()>
    where
        ET: ElementType,
    {
        context.read_cached(self.cache_id, index, self.blocks.dtype(), out, |out| {
            self.read_data_uncached(index, context, out)
        })
    }

    /// Read a rectangular sub-region of the nd-array into `buf`.
    ///
    /// Identifies which nd-blocks overlap `index`, decompresses each in turn, and copies the
    /// relevant portion of each block into the correct position in `buf`.
    ///
    /// ## Algorithm
    ///
    /// 1. For each dimension, compute the range of block indices that overlap `index`, and track
    ///    two flags across all dimensions:
    ///    `b_begin[d] = index.start()[d] / block_shape[d]`,
    ///    `b_end[d]   = ceil(index.end(d) / block_shape[d])`;
    ///    `is_single_block` - every dimension touches exactly one block
    ///    (`b_begin[d] + 1 == b_end[d]`);
    ///    `is_aligned` - the region starts and ends on block boundaries in every dimension.
    ///
    /// 2. **Fast path (aligned single block)** - if `is_single_block && is_aligned` and `buf` is
    ///    contiguous, the requested region *is* one whole block, so compute the 1D block index via
    ///    row-major flattening and call
    ///    [`BlockTable::read_block`](crate::storage::block::BlockTable::read_block) directly into
    ///    `buf`. No temporary buffer and no copy needed.
    ///
    /// 3. **Fast path (single block)** - otherwise, if `is_single_block`, decompress the block once
    ///    into `tmp_buf`, then do a single strided `NdCopier` copy of the requested sub-region into
    ///    `buf`, skipping the `NdIter` setup below.
    ///
    /// 4. **General path** - iterate over every nd-block in the touched range using `NdIter`,
    ///    extended with two side-cars:
    ///    - `nd_iter_ext_logical_global_index` - yields the 1D `BlockTable` index for each
    ///      block (row-major flattening of the nd block index within `block_grid_shape`).
    ///    - `NdIterExtBlockOffsetSize` - yields `(block_inner_offset, block_size)`: the
    ///      element-space start offset within the block and the active nd extent, both clipped
    ///      to the requested `index` at the array boundaries.
    ///
    ///    \
    ///    For each block:
    ///    - Compute `out_start`: byte offset into `buf` where this region's first element
    ///      belongs, using the strides of `buf` and the element-space position of the active
    ///      region relative to `index`.
    ///    - If the block is full, `buf` is C-contiguous and the block is one contiguous run in
    ///      it, decompress the block straight into `buf` at `out_start` and skip the steps below.
    ///    - Otherwise decompress the full block into `tmp_buf` (a scratch buffer from `context`,
    ///      sized for one full block, reused across iterations).
    ///    - Compute `active_start`: byte offset into `tmp_buf` of the active region's first
    ///      element, using the block's row-major strides and `block_inner_offset`.
    ///    - Copy the active sub-region from `tmp_buf` into `buf` with `NdCopier`, respecting
    ///      both strides.
    #[inline(always)]
    fn read_data_uncached<'rd>(
        &'rd self,
        index: &Index<'_>,
        context: &Context,
        out: OutBuf<'_, 'rd>,
    ) -> Result<()>
    where
        ET: ElementType,
    {
        let shape = self.shape();
        let dtype = self.blocks.dtype();
        check_out_buf(&out, shape, index, dtype.itemsize() as usize)?;
        let out_shape = index.size();
        debug_assert!(!out_shape.contains(&0));
        let out = out.materialize(
            context,
            out_shape,
            dtype,
            self.spec.as_ref().read_layout_order(),
        );
        let is_contiguous = out.is_contiguous(out_shape, dtype);

        let ndim = index.ndim();
        let block_shape = self.block_shape();
        assert!(shape.len() == ndim && block_shape.len() == ndim);

        let mut b_range = dim_arr(ndim, |_| 0..0);
        let mut is_single_block = true; // every dimension touches exactly one block.
        let mut is_block_aligned = true; // the requested region starts and ends on block boundaries in every dimension.
        for dim in 0..ndim {
            let b = block_shape[dim] as u64;
            let (i_start, i_end) = (index.start()[dim], index.end(dim));
            let (b_begin, b_end) = (i_start / b, calc_block_end(i_start, i_end, b));
            b_range[dim] = b_begin..b_end;
            is_single_block &= b_begin + 1 == b_end;
            is_block_aligned &= i_start.is_multiple_of(b) && i_end.is_multiple_of(b);
        }

        // Row-major-flattened 1D block index
        let single_block_idx = is_single_block.then(|| {
            (0..ndim).fold(0u64, |blk_idx, dim| {
                let block_grid_len = shape[dim].div_ceil(block_shape[dim] as u64);
                blk_idx * block_grid_len + b_range[dim].start
            })
        });

        // Fast path for an aligned single-block read into a contiguous destination
        if let Some(single_block_idx) = single_block_idx
            && is_block_aligned
            && is_contiguous
        {
            let nitems = out_shape.iter().product::<usize>();
            let (out_buf, _out_strides) = out.data_mut();
            let buf = &mut out_buf[..nitems * dtype.itemsize() as usize];
            self.blocks.read_block(single_block_idx, buf, context)?;
            return Ok(());
        }

        let read_fn = match self.shape().len() {
            1 => read_data_slow::<Dim<1>>,
            2 => read_data_slow::<Dim<2>>,
            3 => read_data_slow::<Dim<3>>,
            4 => read_data_slow::<Dim<4>>,
            _ => read_data_slow::<DimDyn>,
        };
        read_fn(
            &DynStorage {
                shape: self.shape(),
                dtype: self.blocks.dtype(),
                block_shape: self.block_shape(),
                read_block_fn: &|block_idx: u64, dst: &mut [u8]| {
                    self.blocks.read_block(block_idx, dst, context)
                },
            },
            index,
            out,
            context,
            single_block_idx,
        )?;

        Ok(())
    }
}

struct DynStorage<'a> {
    shape: &'a [u64],
    dtype: &'a Dtype,
    block_shape: &'a [BlockSize],
    read_block_fn: &'a dyn for<'b> Func<(u64, &'b mut [u8]), Output = Result<()>>,
}
#[inline(never)]
fn read_data_slow<ActualD: Dimension>(
    storage: &DynStorage<'_>,
    index: &Index<'_>,
    out: &mut StridedBuf<'_>,
    context: &Context,
    single_block_idx: Option<u64>,
) -> Result<()> {
    let shape = storage.shape;
    let dtype = storage.dtype;
    let block_shape = storage.block_shape;
    let (buf, out_strides) = out.data_mut();
    let ndim = index.ndim();
    assert!(shape.len() == ndim && block_shape.len() == ndim);
    let itemsize = dtype.itemsize() as usize;
    let out_shape = ActualD::vec(ndim, |dim| index.size()[dim]);
    let block_shape_u64 = ActualD::vec(ndim, |dim| block_shape[dim] as u64);
    let block_strides = default_strides(&block_shape_u64, itemsize);
    let copier = NdCopier::new(dtype);

    // Pre-allocate a buffer large enough for a full block.
    let full_buf_len =
        block_shape_u64.as_ref().iter().copied().product::<u64>() as usize * itemsize;
    let mut tmp_pool_buf = context.allocate_buf(full_buf_len, dtype.alignment());
    let tmp_buf = &mut tmp_pool_buf.as_mut_slice()[..full_buf_len];

    // Fast path for (unaligned) single-block read
    if let Some(single_block_idx) = single_block_idx {
        storage.read_block_fn.call((single_block_idx, tmp_buf))?;

        // Byte offset into `tmp_buf` of the requested region's first element.
        let active_start = (0..ndim)
            .map(|dim| {
                let inner_offset = index.start()[dim] % block_shape_u64[dim];
                inner_offset as usize * block_strides[dim]
            })
            .sum::<usize>();
        let src = unsafe { tmp_buf.get_unchecked(active_start..) };

        unsafe {
            copier.copy(
                PtrNoalias::from_slice(src),
                PtrMutNoalias::from_slice(buf),
                out_shape.as_ref(),
                block_strides.as_ref(),
                out_strides,
                dtype,
            )
        };
        context.return_buf(tmp_pool_buf);
        return Ok(());
    }

    // A block can be decoded straight into `buf` - skipping `tmp_buf` and the
    // `NdCopier` scatter - when the destination is C-contiguous and the block is a single
    // contiguous run
    let read_into_out = {
        let c_strides = default_strides(&out_shape, itemsize);
        let out_buf_contiguous =
            (0..ndim).all(|d| out_shape[d] == 1 || out_strides[d] == c_strides[d]);
        let lead_dim = (0..ndim).find(|&d| block_shape[d] > 1);
        let inner_full_width =
            lead_dim.is_none_or(|k| (k + 1..ndim).all(|d| out_shape[d] == block_shape[d] as usize));
        out_buf_contiguous && inner_full_width
    };

    // Block-space begin/end for NdIter.
    let block_begin = ActualD::vec(ndim, |dim| index.start()[dim] / block_shape_u64[dim]);
    let block_end = ActualD::vec(ndim, |dim| {
        calc_block_end(index.start()[dim], index.end(dim), block_shape_u64[dim])
    });
    let block_grid_shape = ActualD::vec(ndim, |dim| shape[dim].div_ceil(block_shape[dim] as u64));

    let block_iter = NdIter::builder_with_begin(block_begin, block_end)
        .with_logical_global_index_ext(block_grid_shape.as_ref())
        .with_block_offset_size_ext(
            &ActualD::vec(ndim, |dim| index.start()[dim]),
            &ActualD::vec(ndim, |dim| index.end(dim)),
            block_shape_u64.clone(),
        )
        .build();
    for (block_idx, (block_global_id, (block_inner_offset, block_size))) in block_iter {
        // Map the active region's start to its position in the output array.
        let out_start = (0..ndim)
            .map(|dim| {
                let full_idx = block_idx[dim] * block_shape_u64[dim] + block_inner_offset[dim];
                let out_idx = full_idx - index.start()[dim];
                out_idx as usize * out_strides[dim]
            })
            .sum::<usize>();

        let direct = read_into_out && (0..ndim).all(|d| block_size[d] == block_shape_u64[d]);
        let read_dst = if direct {
            &mut buf[out_start..out_start + full_buf_len]
        } else {
            &mut tmp_buf[..]
        };

        storage.read_block_fn.call((block_global_id, read_dst))?;

        if !direct {
            let active_start = (0..ndim)
                .map(|dim| block_inner_offset[dim] as usize * block_strides[dim])
                .sum::<usize>();
            let src = unsafe { tmp_buf.get_unchecked(active_start..) };
            let dst = unsafe { buf.get_unchecked_mut(out_start..) };

            unsafe {
                copier.copy(
                    PtrNoalias::from_slice(src),
                    PtrMutNoalias::from_slice(dst),
                    ActualD::vec(ndim, |dim| block_size[dim] as usize).as_ref(),
                    block_strides.as_ref(),
                    out_strides,
                    dtype,
                )
            };
        }
    }
    context.return_buf(tmp_pool_buf);

    Ok(())
}

impl<S, ET> ArrayBlockTableStorageBase<S, ET>
where
    S: BlockTableStorage,
{
    fn codec(&self) -> &crate::storage::Codec {
        &self.blocks.decoder_config().codec
    }

    fn filters(&self) -> &[crate::storage::Filter] {
        self.blocks.decoder_config().filters.as_ref()
    }

    fn block_shape_fixed_dims(&self) -> Vec<bool> {
        let fixed = self.spec.as_ref().block_shape_fixed_dims();
        (0..self.block_shape().len())
            .map(|d| fixed.get(d))
            .collect()
    }

    fn read_params_mut(&mut self) -> &mut crate::storage::ReadParams {
        self.spec.read_params_mut()
    }

    fn set_block_shape_fixed_dims(&mut self, fixed: &[bool]) -> Result<()> {
        let ndim = self.block_shape().len();
        crate::error::ensure!(
            fixed.len() == ndim,
            InvalidArgument,
            "ndim does not match block_shape_fixed_dims length: expected {ndim}, got {}",
            fixed.len()
        );
        self.spec.dynamic_mut().block_shape_fixed_dims = fixed.iter().copied().collect();
        Ok(())
    }

    fn as_view(&self) -> ArrayBlockTableStorageBase<View<'_>, ET>
    where
        ET: ElementType,
    {
        ArrayBlockTableStorageBase {
            cache_id: self.cache_id,
            blocks: self.blocks.as_ref(),
            shape: self.shape.clone(),
            element_type: PhantomData,
            spec: self.spec.clone(),
        }
    }

    fn to_owned(&self) -> Result<ArrayBlockTableStorageBase<Owned, ET>> {
        // A new cache id, as the clone's data may be written independently of the original
        let cache_id = ArrayCacheId::new();
        let mut spec = self.spec.clone();
        let dynamic = spec.dynamic_mut();
        dynamic.arrays_to_cache_potentially = None;
        dynamic.arrays_to_cache = None;
        dynamic.add_cache_id(cache_id);

        Ok(ArrayBlockTableStorageBase {
            blocks: self.blocks.to_owned()?,
            shape: self.shape.clone(),
            element_type: PhantomData,
            spec,
            cache_id,
        })
    }

    #[inline]
    pub(crate) fn element_type_change<NewET: ElementType>(
        self,
    ) -> Result<ArrayBlockTableStorageBase<S, NewET>>
    where
        ET: ElementType,
    {
        check_element_type::<NewET>(self.blocks.dtype())?;
        Ok(ArrayBlockTableStorageBase {
            cache_id: self.cache_id,
            blocks: self.blocks,
            shape: self.shape,
            element_type: PhantomData,
            spec: self.spec,
        })
    }
}

impl<ET: ElementType> Clone for Compact<ET> {
    fn clone(&self) -> Self {
        Compact(self.0.to_owned().expect("Failed to clone Compact storage"))
    }
}
impl<ET> Clone for CompactView<'_, ET> {
    fn clone(&self) -> Self {
        let base = &self.0;
        CompactView(ArrayBlockTableStorageBase {
            blocks: base.blocks.clone(),
            shape: base.shape.clone(),
            element_type: PhantomData,
            spec: base.spec.clone(),
            cache_id: base.cache_id,
        })
    }
}

/// Methods of the block-compressed storages [`Compact`], [`CompactView`] and [`CompactMmap`], and
/// of pointers to them.
///
/// An [`Array`] of such a storage has the same methods (see e.g. [`Array::block_shape`]).
///
/// See also [`CompactStorageMethodsMut`].
pub trait CompactStorageMethods: StorageBase + crate::util::Sealed {
    /// See [`Array::block_shape`].
    fn block_shape(&self) -> &[BlockSize];

    /// See [`Array::codec`].
    fn codec(&self) -> &crate::storage::Codec;

    /// See [`Array::compression_filters`].
    fn compression_filters(&self) -> &[crate::storage::Filter];

    /// See [`Array::clone_compact`].
    fn clone_compact(&self) -> Result<Compact<Self::ElementType>>
    where
        Self: Sized;
}

/// Methods of the block-compressed storages that allow mutable access.
///
/// See also [`CompactStorageMethods`].
pub trait CompactStorageMethodsMut:
    CompactStorageMethods + crate::storage::StorageReadParamsMut
{
}

macro_rules! impl_compact_storage_methods {
    ([$($gen:tt)*] $S:ty) => {
        impl<$($gen)*> crate::util::Sealed for $S {}
        impl<$($gen)*> crate::storage::CompactStorageMethods for $S {
            #[inline]
            fn block_shape(&self) -> &[crate::storage::BlockSize] {
                self.0.block_shape()
            }

            #[inline]
            fn codec(&self) -> &crate::storage::Codec {
                self.0.codec()
            }

            #[inline]
            fn compression_filters(&self) -> &[crate::storage::Filter] {
                self.0.filters()
            }

            fn clone_compact(&self) -> Result<Compact<Self::ElementType>> {
                Ok(Compact(self.0.to_owned()?))
            }
        }

        impl<$($gen)*> crate::storage::StorageReadParamsMut for $S {
            #[inline]
            fn read_params_mut(&mut self) -> &mut crate::storage::ReadParams {
                self.0.read_params_mut()
            }
        }

        impl<$($gen)*> crate::storage::CompactStorageMethodsMut for $S {}

        impl<$($gen)*> crate::__private::BlockShapeFixedDims for $S {
            fn block_shape_fixed_dims(&self) -> Vec<bool> {
                self.0.block_shape_fixed_dims()
            }

            fn set_block_shape_fixed_dims(&mut self, fixed: &[bool]) -> crate::error::Result<()> {
                self.0.set_block_shape_fixed_dims(fixed)
            }
        }
    };
}

impl_compact_storage_methods!([ET: crate::ElementType] Compact<ET>);
impl_compact_storage_methods!(['a, ET: crate::ElementType] CompactView<'a, ET>);
impl_compact_storage_methods!([ET: crate::ElementType] CompactMmap<ET>);

impl<S: CompactStorageMethods> Array<S> {
    /// The shape of one block, in elements per dimension.
    ///
    /// Each block is compressed on its own, so a read decompresses every block it touches, in
    /// full. Blocks at the end of a dim may be padded with zeros out past the array's shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::CompactParams;
    /// use ndarray::Array2;
    ///
    /// let data = Array2::<f32>::zeros((100, 100));
    /// let params = CompactParams::new().block_shape(&[32, 64])?;
    /// let a = Array::compact_ndarray_with(&data, params)?;
    /// assert_eq!(a.block_shape(), &[32, 64]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn block_shape(&self) -> &[BlockSize] {
        self.storage.block_shape()
    }

    /// The codec the blocks were compressed with.
    ///
    /// Comes from the stored data, so for an array read from a file it is the codec the file was
    /// written with.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::Codec;
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![1.0f32, 2.0, 3.0])?;
    /// assert!(matches!(a.codec(), Codec::Zstd));
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn codec(&self) -> &crate::storage::Codec {
        self.storage.codec()
    }

    /// The filters applied to each block before compression, in the order they were applied.
    ///
    /// Comes from the stored data, like [`codec`](Self::codec).
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::{CompactParams, Filter};
    /// use ndarray::array;
    ///
    /// let data = array![1u32, 2, 3];
    /// let params = CompactParams::new().filters(&[Filter::BitShuffle])?;
    /// let a = Array::compact_ndarray_with(&data, params)?;
    /// assert!(matches!(a.compression_filters(), [Filter::BitShuffle]));
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn compression_filters(&self) -> &[crate::storage::Filter] {
        self.storage.compression_filters()
    }

    /// Copy this array into a new [`Compact`] that owns its data.
    ///
    /// The compressed blocks are copied as they are, without decompressing them, so it is much
    /// cheaper than [`compact`](Array::compact), which decodes and re-encodes the data. The copy
    /// keeps the block shape, codec, filters and read params.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::ArchiveValidation;
    /// use ndarray::array;
    ///
    /// let tmp_dir = tempfile::tempdir()?;
    /// let path = tmp_dir.path().join("data.jix");
    /// Array::compact_ndarray(&array![1i32, 2, 3])?.write_to_file(&path)?;
    ///
    /// let len = std::fs::metadata(&path)?.len();
    /// // Safety: the file is not modified while it is mapped.
    /// let mmap = unsafe { Array::read_from_file_mmap(&path, 0, len, ArchiveValidation::default())? };
    /// let copy = mmap.clone_compact()?;
    /// drop(mmap);
    /// drop(tmp_dir);
    /// assert_eq!(copy.into_typed::<i32>()?.to_ndarray()?, array![1, 2, 3]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn clone_compact(&self) -> Result<Array<Compact<S::ElementType>>> {
        self.storage.clone_compact().map(Array::from_storage)
    }
}

impl<S: crate::__private::BlockShapeFixedDims> crate::__private::BlockShapeFixedDims for Array<S> {
    fn block_shape_fixed_dims(&self) -> Vec<bool> {
        self.storage.block_shape_fixed_dims()
    }

    fn set_block_shape_fixed_dims(&mut self, fixed: &[bool]) -> Result<()> {
        self.storage.set_block_shape_fixed_dims(fixed)
    }
}

macro_rules! impl_compact_storage_methods_ptr {
    ($Ptr:ty) => {
        impl<S: CompactStorageMethods> CompactStorageMethods for $Ptr {
            #[inline]
            fn block_shape(&self) -> &[BlockSize] {
                (**self).block_shape()
            }

            #[inline]
            fn codec(&self) -> &crate::storage::Codec {
                (**self).codec()
            }

            #[inline]
            fn compression_filters(&self) -> &[crate::storage::Filter] {
                (**self).compression_filters()
            }

            #[inline]
            fn clone_compact(&self) -> Result<Compact<Self::ElementType>> {
                (**self).clone_compact()
            }
        }
    };
}

impl_compact_storage_methods_ptr!(&S);
impl_compact_storage_methods_ptr!(&mut S);
impl_compact_storage_methods_ptr!(Box<S>);
impl_compact_storage_methods_ptr!(std::rc::Rc<S>);
impl_compact_storage_methods_ptr!(std::sync::Arc<S>);

macro_rules! impl_compact_storage_methods_mut_ptr {
    ($Ptr:ty) => {
        impl<S: CompactStorageMethodsMut> CompactStorageMethodsMut for $Ptr {}
    };
}

impl_compact_storage_methods_mut_ptr!(&mut S);
impl_compact_storage_methods_mut_ptr!(Box<S>);

impl<ET: ElementType> StorageMut for Compact<ET> {
    unsafe fn write_data_fn<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        spec: Option<&ArraySpec<'_>>,
        mut data: impl FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()>
    where
        Self: Sized,
    {
        unsafe { self.write_data_fn_dyn(index, context, spec, &mut data) }
    }

    unsafe fn write_data_fn_dyn<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        spec: Option<&ArraySpec<'_>>,
        data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()> {
        unsafe { self.0.write_data_fn_dyn(index, context, spec, data) }
    }
}

impl<ET: ElementType> ArrayBlockTableStorageBase<Owned, ET> {
    unsafe fn write_data_fn_dyn<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        spec: Option<&ArraySpec<'_>>,
        data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()> {
        let data_len = self.blocks.block_data.len();

        let write_fn = match index.ndim() {
            1 => write_data_fn_impl::<Dim<1>>,
            2 => write_data_fn_impl::<Dim<2>>,
            3 => write_data_fn_impl::<Dim<3>>,
            4 => write_data_fn_impl::<Dim<4>>,
            _ => write_data_fn_impl::<DimDyn>,
        };
        let write_result = unsafe {
            write_fn(
                &mut self.blocks,
                self.shape.as_slice(),
                &self.spec.as_ref(),
                index,
                context,
                spec,
                data,
            )
        };

        write_result.inspect_err(|_err| {
            // restore original state
            self.blocks.block_data.truncate(data_len)
        })?;

        self.blocks.shrink_data()
    }
}

#[inline(never)]
unsafe fn write_data_fn_impl<'a, D: Dimension>(
    blocks: &mut BlockTable<Owned>,
    shape: &[u64],
    own_spec: &ArraySpec<'_>,
    index: &Index<'_>,
    context: &Context,
    spec: Option<&ArraySpec<'_>>,
    data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
) -> Result<()> {
    check_get_range(shape, index)?;
    let ndim = index.ndim();
    let dtype = blocks.dtype().clone();
    let itemsize = dtype.itemsize() as usize;
    let block_shape = D::vec(ndim, |dim| own_spec.block_shape()[dim] as u64);
    let block_strides = default_strides(&block_shape, itemsize);
    let block_len = block_shape.as_ref().iter().product::<u64>() as usize * itemsize;
    let copier = NdCopier::new(&dtype);

    // Encode with the codec and filters of the stored blocks, which decode with them
    let decoder_config = blocks.decoder_config();
    let encoder_params = EncoderParams {
        codec: decoder_config.codec.clone(),
        filters: decoder_config.filters.clone(),
        level: own_spec
            .encoder_params()
            .map_or(EncoderParams::default().level, |p| p.level),
    };
    let encoder = context.encoder(&encoder_params, &dtype);
    let compressed_bound = encoder.encode_bound(block_len);
    let mut compressed_buf = context.allocate_buf(compressed_bound, dtype.alignment());
    let mut block_buf = context.allocate_buf(block_len, dtype.alignment());

    let block_begin = D::vec(ndim, |dim| index.start()[dim] / block_shape[dim]);
    let block_end = D::vec(ndim, |dim| {
        calc_block_end(index.start()[dim], index.end(dim), block_shape[dim])
    });
    let touched_blocks_shape = D::vec(ndim, |dim| block_end[dim] - block_begin[dim]);
    let nblocks = touched_blocks_shape.as_ref().iter().product::<u64>() as usize;
    let block_grid_shape = D::vec(ndim, |dim| shape[dim].div_ceil(block_shape[dim]));

    // The source is read a chunk at a time, a box of our blocks. As in compaction, the chunk
    // is seeded with the source block shape and scaled to the read size, so that (hopefully)
    // neither a source block nor one of ours is decoded more than once. Without a source spec,
    // we seeds it with our own (one) block shape.
    let spec = spec.unwrap_or(own_spec);
    let src_block_shape = spec.block_shape();
    debug_assert_eq!(src_block_shape.len(), ndim);
    let mut chunk_shape_in_blocks = D::vec(ndim, |dim| {
        (src_block_shape[dim] as u64 / block_shape[dim]).max(1)
    });
    let read_size = context.read_size();
    let (min_chunk, max_chunk) = (
        (read_size.min / block_len as u64).max(1),
        (read_size.max / block_len as u64).max(1),
    );
    scale_read_shape(
        chunk_shape_in_blocks.as_mut(),
        touched_blocks_shape.as_ref(),
        touched_blocks_shape.as_ref(),
        (min_chunk, max_chunk),
        spec.read_shape_scale_weight(),
        spec.read_shape_scale_order().iter().map(|&i| i as usize),
    );
    let max_chunk_shape = D::vec(ndim, |dim| {
        (chunk_shape_in_blocks[dim] * block_shape[dim]) as usize
    });
    check_region_size(max_chunk_shape.as_ref(), itemsize)?;
    let max_chunk_len = max_chunk_shape.as_ref().iter().product::<usize>() * itemsize;
    let mut chunk_buf = context.allocate_buf(max_chunk_len, dtype.alignment());

    // The new location of each written block, set only once all of them are written
    struct NewLoc {
        block_idx: u64,
        loc: BlockLocation,
    }
    let new_locs_len = nblocks * size_of::<NewLoc>();
    let new_locs_align = Alignment::new(align_of::<NewLoc>()).unwrap();
    let mut new_locs_buf = context.allocate_buf(new_locs_len, new_locs_align);
    let new_locs =
        unsafe { cast_slice_mut::<u8, NewLoc>(&mut new_locs_buf.as_mut_slice()[..new_locs_len]) };
    let mut new_locs_count = 0;

    let chunk_iter = NdIter::builder(D::vec(ndim, |dim| {
        touched_blocks_shape[dim].div_ceil(chunk_shape_in_blocks[dim])
    }))
    .with_block_offset_size_ext(
        &D::vec(ndim, |_| 0),
        &touched_blocks_shape,
        chunk_shape_in_blocks.clone(),
    )
    .build();
    for (chunk_idx, (_, chunk_nblocks)) in chunk_iter {
        // The chunk holds whole blocks, padding included, in C order
        let chunk_block_begin = D::vec(ndim, |dim| {
            block_begin[dim] + chunk_idx[dim] * chunk_shape_in_blocks[dim]
        });
        let chunk_start = D::vec(ndim, |dim| chunk_block_begin[dim] * block_shape[dim]);
        let chunk_shape = D::vec(ndim, |dim| chunk_nblocks[dim] * block_shape[dim]);
        let chunk_strides = default_strides(&chunk_shape, itemsize);
        let chunk_len = chunk_shape.as_ref().iter().product::<u64>() as usize * itemsize;
        let chunk = &mut chunk_buf.as_mut_slice()[..chunk_len];
        // Whether each block is one contiguous run of the chunk, decoded and encoded in place
        let in_place =
            (0..ndim).all(|dim| block_shape[dim] == 1 || chunk_strides[dim] == block_strides[dim]);
        let blocks_iter = || {
            NdIter::builder_with_begin(
                chunk_block_begin.clone(),
                D::vec(ndim, |dim| chunk_block_begin[dim] + chunk_nblocks[dim]),
            )
            .with_logical_global_index_ext(block_grid_shape.as_ref())
            .with_strides_offset_ext(
                D::vec(ndim, |dim| block_shape[dim] as usize * chunk_strides[dim]),
                0usize,
            )
            .build()
        };
        // The items of a block, not counting the padding
        let block_valid_shape = |block_idx: &D::Vec<u64>| {
            D::vec(ndim, |dim| {
                block_shape[dim].min(shape[dim] - block_idx[dim] * block_shape[dim]) as usize
            })
        };

        // Decode into the chunk the blocks the region writes only part of, to keep the rest of
        // their items
        for (block_idx, (block_global_id, chunk_offset)) in blocks_iter() {
            let valid_shape = block_valid_shape(&block_idx);
            // Whether the region writes all the items of the block, not counting the padding
            let full = (0..ndim).all(|dim| {
                let block_start = block_idx[dim] * block_shape[dim];
                index.start()[dim] <= block_start
                    && block_start + valid_shape[dim] as u64 <= index.end(dim)
            });
            let is_edge = (0..ndim).any(|dim| valid_shape[dim] as u64 != block_shape[dim]);
            let block_in_chunk = &mut chunk[chunk_offset..];
            if !full && in_place {
                let block = &mut block_in_chunk[..block_len];
                blocks.read_block(block_global_id, block, context)?;
            } else if !full {
                let block = &mut block_buf.as_mut_slice()[..block_len];
                blocks.read_block(block_global_id, block, context)?;
                unsafe {
                    copier.copy(
                        PtrNoalias::from_slice(block),
                        PtrMutNoalias::from_slice(block_in_chunk),
                        valid_shape.as_ref(),
                        block_strides.as_ref(),
                        chunk_strides.as_ref(),
                        &dtype,
                    )
                };
            } else if is_edge && in_place {
                block_in_chunk[..block_len].fill(0); // zero the padding, as compaction does
            }
        }

        // Read the part of the region in the chunk
        let sub_start = D::vec(ndim, |dim| chunk_start[dim].max(index.start()[dim]));
        let sub_end = D::vec(ndim, |dim| {
            (chunk_start[dim] + chunk_shape[dim]).min(index.end(dim))
        });
        let sub_offset = (0..ndim)
            .map(|dim| (sub_start[dim] - chunk_start[dim]) as usize * chunk_strides[dim])
            .sum::<usize>();
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                chunk.as_mut_ptr().add(sub_offset),
                chunk_len - sub_offset,
            )
        };
        let mut out = unsafe {
            StridedBuf::from_slice_mut(dst, chunk_strides.as_ref().to_dim_vec::<DimDyn>())
        };
        let sub_index_start = D::vec(ndim, |dim| sub_start[dim] - index.start()[dim]);
        let sub_index_size = D::vec(ndim, |dim| (sub_end[dim] - sub_start[dim]) as usize);
        let sub_index =
            unsafe { Index::new_unchecked(sub_index_start.as_ref(), sub_index_size.as_ref()) };
        data(&sub_index, context, OutBuf::push(&mut out))?;

        // Encode the blocks
        for (block_idx, (block_global_id, chunk_offset)) in blocks_iter() {
            let block = if in_place {
                &chunk[chunk_offset..][..block_len]
            } else {
                let valid_shape = block_valid_shape(&block_idx);
                let block = &mut block_buf.as_mut_slice()[..block_len];
                if (0..ndim).any(|dim| valid_shape[dim] as u64 != block_shape[dim]) {
                    block.fill(0); // zero the padding, as compaction does
                }
                unsafe {
                    copier.copy(
                        PtrNoalias::from_slice(&chunk[chunk_offset..]),
                        PtrMutNoalias::from_slice(block),
                        valid_shape.as_ref(),
                        chunk_strides.as_ref(),
                        block_strides.as_ref(),
                        &dtype,
                    )
                };
                block
            };
            let compressed = &mut compressed_buf.as_mut_slice()[..compressed_bound];
            let compressed_len = encoder.encode(block, compressed)?;
            let loc = blocks.append_block_data(&compressed[..compressed_len]);
            new_locs[new_locs_count] = NewLoc {
                block_idx: block_global_id,
                loc,
            };
            new_locs_count += 1;
        }
    }
    debug_assert_eq!(new_locs_count, nblocks);
    context.return_buf(chunk_buf);
    context.return_buf(block_buf);
    context.return_buf(compressed_buf);

    for new_loc in &*new_locs {
        blocks.blocks_loc[new_loc.block_idx as usize] = new_loc.loc;
    }
    context.return_buf(new_locs_buf);
    Ok(())
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use std::collections::HashSet;
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::context::tests::context_read_cache_len;
    use crate::scalar::bool8;
    use crate::storage::cache_id::{ArrayCacheId, ArrayCacheIdSet};
    use crate::storage::{
        ArraySpec, ArrayStorageExt, CompactParams, Index, OutBuf, StridedBuf, split_ranges,
    };
    use crate::util::DimArray;
    use crate::{Array, Context, Storage, StorageBase};

    /// Read `index` from a compact `i32` array both into a plain contiguous buffer and into a
    /// *strided* destination whose inner spacing is doubled (a one-element gap between consecutive
    /// slots, propagated outward). Assert the strided slots match the contiguous read exactly and
    /// that the gap elements are left untouched - i.e. `read_data` scatters straight into the
    /// caller's byte-strides instead of staging through a contiguous scratch and scattering at the
    /// end.
    fn check_strided_matches_contiguous(
        shape: &[usize],
        block_shape: &[u32],
        index: &[Range<u64>],
    ) {
        let n: usize = shape.iter().product();
        let nd = ndarray::ArrayD::from_shape_vec(
            shape.to_vec(),
            (0..n as i32).map(|x| x * 7 - 11).collect(),
        )
        .unwrap();
        let params = CompactParams::new().block_shape(block_shape).unwrap();
        let za = Array::compact_ndarray_with(&nd, params).unwrap();
        let ctx = Context::new_for_array(&za).unwrap();
        let storage = za.into_storage();

        let ndim = index.len();
        let out_shape = index
            .iter()
            .map(|r| (r.end - r.start) as usize)
            .collect::<Vec<_>>();
        let nitems: usize = out_shape.iter().product();

        // Reference: a plain contiguous read.
        let mut expected = vec![0i32; nitems.max(1)];
        {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(expected.as_mut_ptr().cast::<u8>(), nitems * 4)
            };
            let c = crate::util::default_strides_slice(&out_shape, 4);
            let mut out = unsafe { StridedBuf::from_slice_mut(bytes, c) };
            let (start, size) = split_ranges(index);
            storage
                .read_data_push(&Index::new(&start, &size).unwrap(), &ctx, &mut out)
                .unwrap();
        }

        // Strided destination: element strides with a doubled inner spacing so every other element
        // is an untouched gap. Backed by a `Vec<i32>` for 4-alignment.
        let mut el_strides = vec![0usize; ndim];
        if ndim > 0 {
            el_strides[ndim - 1] = 2;
            for d in (0..ndim - 1).rev() {
                el_strides[d] = el_strides[d + 1] * out_shape[d + 1];
            }
        }
        let span = (0..ndim)
            .map(|d| out_shape[d].saturating_sub(1) * el_strides[d])
            .sum::<usize>()
            + 1;
        const SENTINEL: i32 = i32::MIN;
        let mut backing = vec![SENTINEL; span.max(1)];
        let byte_strides = el_strides.iter().map(|&s| s * 4).collect::<Vec<_>>();
        {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>(), backing.len() * 4)
            };
            let mut out = unsafe {
                StridedBuf::from_slice_mut(bytes, DimArray::from_slice(&byte_strides).unwrap())
            };
            let (start, size) = split_ranges(index);
            storage
                .read_data_push(&Index::new(&start, &size).unwrap(), &ctx, &mut out)
                .unwrap();
        }

        // Compare every logical output element to its strided slot, tracking which backing
        // elements are slots so the rest can be asserted untouched.
        let mut is_slot = vec![false; backing.len()];
        let mut coord = vec![0usize; ndim];
        for (flat, &want) in expected[..nitems].iter().enumerate() {
            let mut rem = flat;
            for d in (0..ndim).rev() {
                coord[d] = rem % out_shape[d];
                rem /= out_shape[d];
            }
            let slot = (0..ndim).map(|d| coord[d] * el_strides[d]).sum::<usize>();
            assert_eq!(backing[slot], want, "coord {coord:?}");
            is_slot[slot] = true;
        }
        for (i, &v) in backing.iter().enumerate() {
            if !is_slot[i] {
                assert_eq!(v, SENTINEL, "gap at element {i} was overwritten");
            }
        }
    }

    #[test]
    fn read_into_strided_output_multi_block() {
        // A full read spanning many blocks -> the general (multi-block) path scatters each block
        // into the strided destination at its own `out_start`.
        check_strided_matches_contiguous(&[6, 8], &[3, 2], &[0..6, 0..8]);
    }

    #[test]
    fn read_into_strided_output_unaligned_single_block() {
        // A sub-region inside a single block -> the single-block slow branch scatters once.
        check_strided_matches_contiguous(&[4, 4], &[4, 4], &[1..3, 1..3]);
    }

    #[test]
    fn read_into_strided_output_aligned_single_block() {
        // An aligned single block whose destination is strided: the direct `read_block` fast path
        // (which needs a contiguous buffer) is skipped and the slow branch scatters instead.
        check_strided_matches_contiguous(&[4, 4], &[2, 2], &[0..2, 0..2]);
    }

    #[test]
    fn read_into_strided_output_3d_multi_block() {
        check_strided_matches_contiguous(&[4, 4, 4], &[2, 2, 2], &[0..4, 0..4, 0..4]);
    }

    /// Read `index` from a compact `i32` array into a plain *contiguous* destination and compare to
    /// the source values over that range. This drives `read_data_slow`'s direct-into-`buf` path
    /// (for full blocks spanning the full output width in the inner dims) and its `tmp_buf` +
    /// `NdCopier` fallback (for clipped/boundary blocks) - the result must be identical either way.
    fn check_contiguous_read(shape: &[usize], block_shape: &[u32], index: &[Range<u64>]) {
        let n: usize = shape.iter().product();
        let nd = ndarray::ArrayD::from_shape_vec(
            shape.to_vec(),
            (0..n as i32).map(|x| x * 13 - 7).collect(),
        )
        .unwrap();
        let params = CompactParams::new().block_shape(block_shape).unwrap();
        let za = Array::compact_ndarray_with(&nd, params).unwrap();
        let ctx = Context::new_for_array(&za).unwrap();
        let storage = za.into_storage();

        let ndim = index.len();
        let out_shape = index
            .iter()
            .map(|r| (r.end - r.start) as usize)
            .collect::<Vec<_>>();
        let nitems: usize = out_shape.iter().product();

        let mut got = vec![0i32; nitems.max(1)];
        {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(got.as_mut_ptr().cast::<u8>(), nitems * 4)
            };
            let c = crate::util::default_strides_slice(&out_shape, 4);
            let mut out = unsafe { StridedBuf::from_slice_mut(bytes, c) };
            let (start, size) = split_ranges(index);
            storage
                .read_data_push(&Index::new(&start, &size).unwrap(), &ctx, &mut out)
                .unwrap();
        }

        // Expected: the source values over `index`, in row-major order.
        let mut coord = vec![0usize; ndim];
        for (flat, &g) in got[..nitems].iter().enumerate() {
            let mut rem = flat;
            for d in (0..ndim).rev() {
                coord[d] = rem % out_shape[d];
                rem /= out_shape[d];
            }
            let nd_idx = (0..ndim)
                .map(|d| coord[d] + index[d].start as usize)
                .collect::<Vec<_>>();
            assert_eq!(g, nd[ndarray::IxDyn(&nd_idx)], "coord {coord:?}");
        }
    }

    #[test]
    fn contiguous_read_multi_block_dim0_full_inner() {
        // Blocks stack only along dim 0 and each spans the full inner width -> every block is read
        // straight into `buf` (the direct path), no scratch/copy.
        check_contiguous_read(&[8, 4], &[2, 4], &[0..8, 0..4]);
    }

    #[test]
    fn contiguous_read_clipped_dim0_boundaries() {
        // `index[0]` is not block-aligned, so the first/last dim-0 blocks are clipped (partial) and
        // must use the `tmp_buf` fallback, while the full interior blocks are read directly. Mixed.
        check_contiguous_read(&[8, 4], &[2, 4], &[1..7, 0..4]);
    }

    #[test]
    fn contiguous_read_multi_inner_blocks_uses_tmp() {
        // The output is several blocks wide in the inner dim, so no block spans the full inner
        // width -> the direct path is disabled entirely and every block goes through `tmp_buf`.
        check_contiguous_read(&[4, 8], &[4, 2], &[0..4, 0..8]);
    }

    #[test]
    fn contiguous_read_unaligned_inner_dim_uses_tmp() {
        // The output is exactly one block wide in the inner dim (`out_shape[1] == block_shape[1]`),
        // yet `index[1]` is block-*unaligned*, so the inner dim is split across two clipped blocks.
        // The per-block full check (all dims, not just the leading one) must reject them and fall
        // back to `tmp_buf`; a leading-dim-only check would corrupt here.
        check_contiguous_read(&[4, 8], &[4, 4], &[0..4, 1..5]);
    }

    #[test]
    fn contiguous_read_3d_full_blocks_direct() {
        // 3D: dim 0 stacks full blocks, inner dims span the full output width -> direct path.
        check_contiguous_read(&[4, 3, 2], &[2, 3, 2], &[0..4, 0..3, 0..2]);
    }

    #[test]
    fn contiguous_read_leading_size1_dim_direct() {
        // A leading dim of extent 1 (block extent 1 there too): the first dim with block extent > 1
        // is dim 1, so dim 0 is ignored and dim 1 becomes the stacking dim. Each full block is a
        // contiguous run -> the direct path applies even though `out_shape[0] != ...` for dim 0.
        check_contiguous_read(&[1, 8, 4], &[1, 2, 4], &[0..1, 0..8, 0..4]);
    }

    #[test]
    fn contiguous_read_inner_size1_wider_output_uses_tmp() {
        // A block that is extent-1 in an *inner* dim whose output is wider (`block_shape[1] == 1`
        // but `out_shape[1] == 3`) is NOT a contiguous run - blindly ignoring the size-1 dim would
        // corrupt. The inner-full-width gate rejects it, so every block uses `tmp_buf`.
        check_contiguous_read(&[8, 3, 4], &[2, 1, 4], &[0..8, 0..3, 0..4]);
    }

    #[test]
    fn read_into_c_contiguous_strided_ignoring_size1_dim() {
        // A strided destination whose only non-C-contiguous stride is on a length-1 dim (dim 0)
        // still counts as contiguous - that stride never steps - so the direct-into-`buf` path
        // applies. Result must match a plain read.

        let nd = ndarray::ArrayD::from_shape_vec(
            vec![1usize, 8, 4],
            (0..32i32).map(|x| x * 3 - 5).collect(),
        )
        .unwrap();
        let params = CompactParams::new().block_shape(&[1, 2, 4]).unwrap();
        let za = Array::compact_ndarray_with(&nd, params).unwrap();
        let ctx = Context::new_for_array(&za).unwrap();
        let storage = za.into_storage();

        // C-order byte strides for [1, 8, 4] i32 are [128, 16, 4]; give dim 0 (length 1) a bogus
        // large stride that must be ignored. The footprint is unaffected (dim 0 has one element).
        let byte_strides = [4000usize, 16, 4];
        let mut backing = vec![i32::MIN; 32];
        {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>(), 32 * 4)
            };
            let mut out = unsafe {
                StridedBuf::from_slice_mut(bytes, DimArray::from_slice(&byte_strides).unwrap())
            };
            storage
                .read_data_push(&Index::new(&[0, 0, 0], &[1, 8, 4]).unwrap(), &ctx, &mut out)
                .unwrap();
        }
        let expected: Vec<i32> = (0..32).map(|x| x * 3 - 5).collect();
        assert_eq!(backing, expected);
    }

    #[test]
    fn single_block_read_into_misaligned_contiguous_buf() {
        // Block decoding is byte-level, so a packed destination that is *not* aligned to the dtype
        // still takes the direct `read_block` fast path. Miri checks the accesses.

        let nd =
            ndarray::ArrayD::from_shape_vec(vec![2usize, 3], (0..6i32).map(|x| x + 1).collect())
                .unwrap();
        // Single block covering the whole array.
        let params = CompactParams::new().block_shape(&[2, 3]).unwrap();
        let za = Array::compact_ndarray_with(&nd, params).unwrap();
        let ctx = Context::new_for_array(&za).unwrap();
        let storage = za.into_storage();

        // Byte buffer whose window starts one byte past a 4-aligned address.
        let mut backing = [0u8; 6 * 4 + 4];
        let off = backing.as_ptr().align_offset(4) + 1;
        {
            let bytes = &mut backing[off..off + 6 * 4];
            let mut out = unsafe {
                StridedBuf::from_slice_mut(bytes, DimArray::from_slice(&[12, 4]).unwrap())
            };
            storage
                .read_data_push(&Index::new(&[0, 0], &[2, 3]).unwrap(), &ctx, &mut out)
                .unwrap();
        }
        let got = (0..6)
            .map(|i| unsafe {
                backing
                    .as_ptr()
                    .add(off + i * 4)
                    .cast::<i32>()
                    .read_unaligned()
            })
            .collect::<Vec<_>>();
        assert_eq!(got, [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn aligned_single_block_c_contiguous_strided_ok() {
        // An aligned single block with a *strided* destination whose strides happen to be exactly
        // C-contiguous. `read_data` routes it to `read_data_slow` (strided); the direct-into-`buf`
        // path is nd-loop-only, so this takes the single-block `tmp_buf` + scatter path. The
        // backing buffer has trailing slack that must be left untouched.

        let nd =
            ndarray::ArrayD::from_shape_vec(vec![2usize, 3], (0..6i32).map(|x| x + 1).collect())
                .unwrap();
        // Single block covering the whole array.
        let params = CompactParams::new().block_shape(&[2, 3]).unwrap();
        let za = Array::compact_ndarray_with(&nd, params).unwrap();
        let ctx = Context::new_for_array(&za).unwrap();
        let storage = za.into_storage();

        // C-contiguous byte strides for [2, 3] i32: [3*4, 4] = [12, 4]. Backing has trailing slack.
        const SENTINEL: i32 = i32::MIN;
        let mut backing = vec![SENTINEL; 6 + 2];
        let byte_strides = [12usize, 4];
        {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>(), backing.len() * 4)
            };
            let mut out = unsafe {
                StridedBuf::from_slice_mut(bytes, DimArray::from_slice(&byte_strides).unwrap())
            };
            storage
                .read_data_push(&Index::new(&[0, 0], &[2, 3]).unwrap(), &ctx, &mut out)
                .unwrap();
        }
        assert_eq!(&backing[..6], &[1, 2, 3, 4, 5, 6]);
        assert_eq!(&backing[6..], &[SENTINEL, SENTINEL], "wrote past the block");
    }

    fn read_i32s(buf: &StridedBuf<'_>, len: usize) -> Vec<i32> {
        let stride = buf.strides()[0];
        (0..len)
            .map(|i| unsafe {
                buf.data_ptr()
                    .add(i * stride)
                    .cast::<i32>()
                    .read_unaligned()
            })
            .collect()
    }

    /// A compact `0..64` i32 array with blocks of 8.
    fn arange64() -> Array<super::Compact<i32>> {
        let nd = ndarray::Array1::from_iter(0..64i32);
        let params = CompactParams::new().block_shape(&[8]).unwrap();
        Array::compact_ndarray_with(&nd, params).unwrap()
    }

    #[test]
    fn read_cache_reuses_repeated_pull_reads() {
        let index = Index::new(&[4], &[16]).unwrap();
        let za = arange64();
        let ctx = Context::new_for_array(&za).unwrap();
        // `x` is reached twice from `x + x`, so it is cached.
        let xx = za.view() + za.view();
        let storage = za.storage();

        {
            let _scope = ctx.cache_scope(&xx.storage().spec().dynamic().arrays_to_cache);
            let a = storage.read_data_pull(&index, &ctx).unwrap();
            let b = storage.read_data_pull(&index, &ctx).unwrap();
            assert_eq!(
                a.data_ptr(),
                b.data_ptr(),
                "the second read should hit the cache"
            );

            // Reading another region evicts the entry, but must leave the live views intact.
            let c = storage
                .read_data_pull(&Index::new(&[20], &[16]).unwrap(), &ctx)
                .unwrap();
            assert_eq!(read_i32s(&a, 16), (4..20).collect::<Vec<_>>());
            assert_eq!(read_i32s(&b, 16), (4..20).collect::<Vec<_>>());
            assert_eq!(read_i32s(&c, 16), (20..36).collect::<Vec<_>>());
        }

        // Outside of a top level read nothing is cached.
        let a = storage.read_data_pull(&index, &ctx).unwrap();
        let b = storage.read_data_pull(&index, &ctx).unwrap();
        assert_ne!(a.data_ptr(), b.data_ptr());
    }

    #[test]
    fn read_cache_different_regions_of_same_array() {
        let za = arange64();
        let sum = (za.view().slice((0..32,)) + za.view().slice((32..64,)))
            .to_ndarray::<ndarray::Ix1>()
            .unwrap();
        let expected = ndarray::Array1::from_iter((0..32).map(|i| i + (i + 32)));
        assert_eq!(sum.as_slice().unwrap(), expected.as_slice().unwrap());
    }

    #[test]
    fn arrays_to_cache_are_reachable_more_than_once() {
        type Ids = HashSet<ArrayCacheId>;
        // The arrays to cache potentially and the arrays to cache.
        let ids = |spec: ArraySpec<'_>| -> (Ids, Ids) {
            let dynamic = spec.dynamic();
            let set = |s: &Option<Arc<ArrayCacheIdSet>>| s.iter().flat_map(|s| s.iter()).collect();
            (
                set(&dynamic.arrays_to_cache_potentially),
                set(&dynamic.arrays_to_cache),
            )
        };
        // The id of an op: the one id it reaches that its inputs do not.
        let own_id = |spec: ArraySpec<'_>, inputs: &Ids| {
            let own = ids(spec).0.difference(inputs).copied().collect::<Vec<_>>();
            assert_eq!(own.len(), 1);
            own[0]
        };
        let (x, y) = (arange64(), arange64());
        let (x_id, y_id) = (x.storage().0.cache_id, y.storage().0.cache_id);
        let none = Ids::new();

        assert_eq!(ids(x.storage().spec()), (Ids::from([x_id]), none.clone()));
        let xy = x.view() + y.view();
        let xy_id = own_id(xy.storage().spec(), &Ids::from([x_id, y_id]));
        let xy_ids = Ids::from([x_id, y_id, xy_id]);
        assert_eq!(ids(xy.storage().spec()), (xy_ids.clone(), none.clone()));
        let xx = x.view() + x.view();
        let xx_id = own_id(xx.storage().spec(), &Ids::from([x_id]));
        assert_eq!(
            ids(xx.storage().spec()),
            (Ids::from([x_id, xx_id]), Ids::from([x_id]))
        );
        // A repeated op is cached, as are the storages it reaches.
        let sq = xy.view() * xy.view();
        let sq_id = own_id(sq.storage().spec(), &xy_ids);
        let mut sq_ids = xy_ids.clone();
        sq_ids.insert(sq_id);
        assert_eq!(ids(sq.storage().spec()), (sq_ids, xy_ids.clone()));

        // Broadcasts and dims inserted in front keep the ids, as they read their input at the
        // region other such paths read it at.
        let bcast = xy.view().insert_dim([0, 1]).broadcast(&[2, 3, 64]);
        assert_eq!(ids(bcast.storage().spec()), (xy_ids.clone(), none.clone()));
        // Other shape ops read their input at other regions: they clear the ids, and cache the
        // arrays their input reaches more than once in a scope of their own.
        let sliced = xx.view().slice((0..8,));
        assert_eq!(ids(sliced.storage().spec()), (none.clone(), none.clone()));
        let inserted = xx.view().insert_dim(1);
        assert_eq!(ids(inserted.storage().spec()), (none.clone(), none.clone()));
        // `x` is reached twice, but each time in a scope of its own.
        let outer = inserted.view() + x.view().insert_dim(1);
        let outer_id = own_id(outer.storage().spec(), &none);
        assert_eq!(
            ids(outer.storage().spec()),
            (Ids::from([outer_id]), none.clone())
        );

        // Reductions too, but they keep their own id.
        let sum = xx.view().sum(0);
        let sum_id = own_id(sum.storage().spec(), &none);
        assert_eq!(
            ids(sum.storage().spec()),
            (Ids::from([sum_id]), none.clone())
        );

        // A stack reads its inputs at the same region, a concatenation at different ones.
        let stacked = crate::ops::stack([x.view(), y.view(), x.view()], 0);
        assert_eq!(ids(stacked.storage().spec()), (none.clone(), none.clone()));
        let cat = crate::ops::concatenate([x.view(), y.view(), x.view()], 0);
        assert_eq!(ids(cat.storage().spec()), (none.clone(), none.clone()));
        let cat = crate::ops::concatenate((xx.view(), y.view()), 0);
        assert_eq!(ids(cat.storage().spec()), (none.clone(), none));
    }

    #[test]
    fn read_cache_reuses_repeated_op_reads() {
        let index = Index::new(&[4], &[16]).unwrap();
        let (x, y) = (arange64(), arange64());
        let xy = x.view() + y.view();
        let sq = xy.view() * xy.view();
        let ctx = Context::new_for_array(&x).unwrap();
        {
            let _scope = ctx.cache_scope(&sq.storage().spec().dynamic().arrays_to_cache);
            let a = xy.storage().read_data_pull(&index, &ctx).unwrap();
            let b = xy.storage().read_data_pull(&index, &ctx).unwrap();
            assert_eq!(a.data_ptr(), b.data_ptr());
            assert_eq!(
                read_i32s(&b, 16),
                (4..20).map(|i| 2 * i).collect::<Vec<_>>()
            );
            // `x` and `y` are reached twice too, through `xy`.
            assert_eq!(context_read_cache_len(&ctx), 3);
        }
        assert_eq!(context_read_cache_len(&ctx), 0);
    }

    #[test]
    fn reduction_reads_do_not_evict_other_entries() {
        let index = Index::new(&[4], &[16]).unwrap();
        let x = arange64();
        let max = x.view().max(0);
        // `x` is reached twice, but not from the reduction.
        let expr = (x.view() + max.view().insert_dim(0).broadcast(&[64])) * x.view();
        let ctx = Context::new_for_array(&x).unwrap();
        {
            let _scope = ctx.cache_scope(&expr.storage().spec().dynamic().arrays_to_cache);
            let a = x.storage().read_data_pull(&index, &ctx).unwrap();
            max.storage()
                .read_data_pull(&Index::new(&[], &[]).unwrap(), &ctx)
                .unwrap();
            let b = x.storage().read_data_pull(&index, &ctx).unwrap();
            assert_eq!(a.data_ptr(), b.data_ptr());
        }
        let expected = (0..64).map(|i| (i + 63) * i).collect::<Vec<_>>();
        assert_eq!(
            expr.to_ndarray::<ndarray::Ix1>().unwrap().to_vec(),
            expected
        );
    }

    #[test]
    fn reduction_drops_its_entries() {
        let x = arange64();
        let max = (x.view() * x.view()).max(0);
        let ctx = Context::new_for_array(&x).unwrap();
        {
            let _scope = ctx.cache_scope(&max.storage().spec().dynamic().arrays_to_cache);
            let max = max
                .storage()
                .read_data_pull(&Index::new(&[], &[]).unwrap(), &ctx)
                .unwrap();
            assert_eq!(
                unsafe { max.data_ptr().cast::<i32>().read_unaligned() },
                63 * 63
            );
            // The reads of `x` within the reduction were cached, but are dropped after it.
            assert_eq!(context_read_cache_len(&ctx), 0);
        }
    }

    #[test]
    fn shape_op_reads_do_not_evict_other_entries() {
        let index = Index::new(&[4], &[16]).unwrap();
        let x = arange64();
        // `x` is reached twice outside of the flip, which reads it at another region.
        let flipped = x.view().flip(0);
        let expr = (x.view() + flipped.view()) * x.view();
        let ctx = Context::new_for_array(&x).unwrap();
        {
            let _scope = ctx.cache_scope(&expr.storage().spec().dynamic().arrays_to_cache);
            let a = x.storage().read_data_pull(&index, &ctx).unwrap();
            let f = flipped.storage().read_data_pull(&index, &ctx).unwrap();
            assert_eq!(read_i32s(&f, 16), (44..60).rev().collect::<Vec<_>>());
            let b = x.storage().read_data_pull(&index, &ctx).unwrap();
            assert_eq!(a.data_ptr(), b.data_ptr());
        }
        let expected = (0..64).map(|i| (i + 63 - i) * i).collect::<Vec<_>>();
        assert_eq!(
            expr.to_ndarray::<ndarray::Ix1>().unwrap().to_vec(),
            expected
        );
    }

    #[test]
    fn nested_top_level_read_restores_the_cache() {
        let index = Index::new(&[4], &[16]).unwrap();
        let x = arange64();
        let xx = x.view() + x.view();
        let ctx = Context::new_for_array(&x).unwrap();
        let scope = ctx.cache_scope(&xx.storage().spec().dynamic().arrays_to_cache);
        let a = x.storage().read_data_pull(&index, &ctx).unwrap();
        // The nested read caches `x` at another region, replacing the entry until it ends.
        let sq = x.view() * x.view();
        let mut nested = [0i32; 16];
        let bytes = unsafe { std::slice::from_raw_parts_mut(nested.as_mut_ptr().cast::<u8>(), 64) };
        sq.to_buf_slice(&[20..36], bytes, Some(&ctx)).unwrap();
        assert_eq!(nested.to_vec(), (20..36).map(|i| i * i).collect::<Vec<_>>());
        let b = x.storage().read_data_pull(&index, &ctx).unwrap();
        assert_eq!(a.data_ptr(), b.data_ptr());
        assert_eq!(context_read_cache_len(&ctx), 1);
        drop(scope);
        assert_eq!(context_read_cache_len(&ctx), 0);
    }

    #[test]
    fn cache_scope_is_isolated() {
        let x = arange64();
        let xx = x.view() + x.view();
        let to_cache = &xx.storage().spec().dynamic().arrays_to_cache;
        let ctx = Context::new_for_array(&x).unwrap();
        let _scope = ctx.cache_scope(to_cache);
        let read = || {
            x.storage()
                .read_data_pull(&Index::new(&[4], &[16]).unwrap(), &ctx)
                .unwrap()
        };
        let a = read();
        for inner_to_cache in [to_cache, &None] {
            // A scope does not see the entries of the enclosing one, whether it caches or not.
            let inner = ctx.cache_scope(inner_to_cache);
            assert_ne!(read().data_ptr(), a.data_ptr());
            drop(inner);
            // They are restored when it ends.
            assert_eq!(read().data_ptr(), a.data_ptr());
        }
    }

    #[test]
    fn read_cache_shares_views_of_cached_reads() {
        let index = Index::new(&[4], &[16]).unwrap();
        let x = arange64();
        let ctx = Context::new_for_array(&x).unwrap();
        // A storage whose read passes the read of `x` through, as a shape op would.
        let pass_id = ArrayCacheId::new();
        let mut ids = ArrayCacheIdSet::default();
        ids.insert(x.storage().0.cache_id);
        ids.insert(pass_id);
        let _scope = ctx.cache_scope(&Some(Arc::new(ids)));
        let a = x.storage().read_data_pull(&index, &ctx).unwrap();
        let mut b = None;
        ctx.read_cached(pass_id, &index, x.dtype(), OutBuf::pull(&mut b), |out| {
            x.storage().read_data(&index, &ctx, out)
        })
        .unwrap();
        let b = b.unwrap();
        // The read of `x` is a view of its cached buffer, which is cached for the storage too.
        assert_eq!(b.data_ptr(), a.data_ptr());
        assert_eq!(context_read_cache_len(&ctx), 2);
    }

    /// A reduction of `0..64` to its max, counting the calls of its reduce function in `calls`,
    /// and the number of calls a read of it makes.
    fn counted_max(
        calls: &'static AtomicUsize,
    ) -> (Array<impl Storage<Item = i32> + use<>>, usize) {
        let max = arange64().reduce_unordered(0, |a: i32, b: i32| {
            calls.fetch_add(1, Ordering::Relaxed);
            a.max(b)
        });
        calls.store(0, Ordering::Relaxed);
        assert_eq!(max.to_ndarray::<ndarray::Ix0>().unwrap()[()], 63);
        let per_read = calls.swap(0, Ordering::Relaxed);
        assert!(per_read > 0);
        (max, per_read)
    }

    /// The max of each row of an 8x8 array, counting the calls of its reduce function in `calls`,
    /// and the number of calls a read of it makes.
    fn counted_row_max(
        calls: &'static AtomicUsize,
    ) -> (Array<impl Storage<Item = i32> + use<>>, usize) {
        let nd = ndarray::Array2::from_shape_fn((8, 8), |(i, j)| (8 * i + j) as i32);
        let params = CompactParams::new().block_shape(&[4, 4]).unwrap();
        let x = Array::compact_ndarray_with(&nd, params).unwrap();
        let max = x.reduce_unordered(1, |a: i32, b: i32| {
            calls.fetch_add(1, Ordering::Relaxed);
            a.max(b)
        });
        calls.store(0, Ordering::Relaxed);
        let expected = (0..8).map(|i| 8 * i + 7).collect::<Vec<_>>();
        assert_eq!(max.to_ndarray::<ndarray::Ix1>().unwrap().to_vec(), expected);
        let per_read = calls.swap(0, Ordering::Relaxed);
        assert!(per_read > 0);
        (max, per_read)
    }

    #[test]
    fn read_cache_serves_push_reads() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let index = Index::new(&[2], &[4]).unwrap();
        let (max, per_read) = counted_row_max(&CALLS);
        let twice = max.view() + max.view();
        let ctx = Context::new_for_array(&max).unwrap();
        const SENTINEL: i32 = -1;
        let mut backing = [SENTINEL; 16];
        {
            let _scope = ctx.cache_scope(&twice.storage().spec().dynamic().arrays_to_cache);
            max.storage().read_data_pull(&index, &ctx).unwrap();
            assert_eq!(CALLS.load(Ordering::Relaxed), per_read / 2);
            // A push read of the cached region copies it into `out`, at the strides of `out`.
            let mut out = unsafe {
                StridedBuf::from_raw_parts_mut(backing.as_mut_ptr().cast(), &[4], &[8], 4)
            };
            max.storage()
                .read_data_push(&index, &ctx, &mut out)
                .unwrap();
            assert_eq!(CALLS.load(Ordering::Relaxed), per_read / 2);
            // A push read is not added to the cache: the entry is still the pull read.
            assert_eq!(context_read_cache_len(&ctx), 1);
        }
        let expected = [23, SENTINEL, 31, SENTINEL, 39, SENTINEL, 47, SENTINEL];
        assert_eq!(&backing[..8], &expected);
        assert!(backing[8..].iter().all(|&v| v == SENTINEL));
    }

    #[test]
    fn read_cache_checks_push_reads() {
        let index = Index::new(&[4], &[16]).unwrap();
        let x = arange64();
        let xx = x.view() + x.view();
        let ctx = Context::new_for_array(&x).unwrap();
        let _scope = ctx.cache_scope(&xx.storage().spec().dynamic().arrays_to_cache);
        x.storage().read_data_pull(&index, &ctx).unwrap();
        // A push read of the cached region into a too small `out` fails, as an uncached one does.
        let mut backing = [0i32; 16];
        let mut out =
            unsafe { StridedBuf::from_raw_parts_mut(backing.as_mut_ptr().cast(), &[8], &[4], 4) };
        let res = x.storage().read_data_push(&index, &ctx, &mut out);
        assert!(res.is_err());
    }

    #[test]
    fn select_push_read_is_cached() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let (max, per_read) = counted_row_max(&CALLS);
        let nd = ndarray::Array1::from_iter((0..8).map(|i| bool8::from(i % 2 == 0)));
        let cond = Array::compact_ndarray(&nd).unwrap();
        // `select` reads `y` in pull mode, then `x` in push mode into its output.
        let expr = cond.select(max.view(), max.view());
        let expected = (0..8).map(|i| 8 * i + 7).collect::<Vec<_>>();
        assert_eq!(
            expr.to_ndarray::<ndarray::Ix1>().unwrap().to_vec(),
            expected
        );
        assert_eq!(CALLS.load(Ordering::Relaxed), per_read);
    }

    #[test]
    fn broadcast_reads_are_cached() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let (max, per_read) = counted_max(&CALLS);
        let x = arange64();
        // Each operand broadcasts the max on its own, as Python broadcasting does.
        let centered = || x.view() - max.view().insert_dim(0).broadcast(&[64]);
        let expr = centered() * centered();
        let expected = (0..64).map(|i| (i - 63) * (i - 63)).collect::<Vec<_>>();
        assert_eq!(
            expr.to_ndarray::<ndarray::Ix1>().unwrap().to_vec(),
            expected
        );
        assert_eq!(CALLS.load(Ordering::Relaxed), per_read);
    }

    #[test]
    fn shape_op_caches_repeats_of_its_input() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let (max, per_read) = counted_max(&CALLS);
        let twice = max.view().insert_dim(0) + max.view().insert_dim(0);
        // Inserting a dim at the end reads the input at another region, in a scope of its own.
        let expr = twice.insert_dim(1);
        assert!(expr.storage().spec().dynamic().arrays_to_cache.is_none());
        assert_eq!(expr.to_ndarray::<ndarray::Ix2>().unwrap()[[0, 0]], 126);
        assert_eq!(CALLS.load(Ordering::Relaxed), per_read);
    }

    #[test]
    fn unit_length_concat_caches_repeats_of_its_inputs() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let (max, per_read) = counted_max(&CALLS);
        // Every input has length 1, so each is read at the same region, as in a stack. The maps
        // pull `max`, as a push read is not cached.
        let expr = crate::ops::concatenate(
            (
                max.view().map(|x| x + 1).insert_dim(0),
                max.view().map(|x| x * 2).insert_dim(0),
            ),
            0,
        );
        assert_eq!(
            expr.to_ndarray::<ndarray::Ix1>().unwrap().to_vec(),
            [64, 126]
        );
        assert_eq!(CALLS.load(Ordering::Relaxed), per_read);
    }

    /// Arrays reached through shape ops at different regions.
    #[test]
    fn read_cache_through_shape_ops() {
        let nd = ndarray::Array2::from_shape_fn((8, 8), |(i, j)| (8 * i + j) as i32);
        let params = CompactParams::new().block_shape(&[4, 4]).unwrap();
        let x = Array::compact_ndarray_with(&nd, params).unwrap();
        let t = || x.view().permute_dims(&[1, 0]);
        let check = |a: ndarray::Array2<i32>, b: ndarray::Array2<i32>| assert_eq!(a, b);

        check((x.view() + t()).to_ndarray().unwrap(), &nd + &nd.t());
        check(
            (x.view() + t() + x.view()).to_ndarray().unwrap(),
            &nd + &nd.t() + &nd,
        );
        check(
            ((x.view() + x.view()).permute_dims(&[1, 0]) + x.view())
                .to_ndarray()
                .unwrap(),
            (&nd + &nd).t().to_owned() + &nd,
        );
        let s = |r: Range<u64>| x.view().slice((r, 0..8));
        check(
            (s(1..8) - s(0..7)).to_ndarray().unwrap(),
            &nd.slice(ndarray::s![1.., ..]) - &nd.slice(ndarray::s![..7, ..]),
        );
        check(
            crate::ops::concatenate((x.view() + t(), x.view() * x.view()), 0)
                .to_ndarray()
                .unwrap(),
            ndarray::concatenate![ndarray::Axis(0), &nd + &nd.t(), &nd * &nd],
        );
        let stacked = crate::ops::stack((x.view() + t(), x.view() + x.view()), 0);
        let expected = ndarray::stack![ndarray::Axis(0), &nd + &nd.t(), &nd + &nd];
        assert_eq!(stacked.to_ndarray::<ndarray::Ix3>().unwrap(), expected);
    }

    // -----------------------------------------------------------------------
    // CompactStorageMethods
    // -----------------------------------------------------------------------

    #[test]
    fn methods_describe_blocks_and_codec() {
        use crate::storage::{Codec, Filter};

        let nd = ndarray::Array2::from_shape_fn((5, 7), |(i, j)| (i * 7 + j) as i32);
        let params = CompactParams::new().block_shape(&[2, 3]).unwrap();
        let a = Array::compact_ndarray_with(&nd, params).unwrap();
        assert_eq!(a.block_shape(), &[2, 3]);
        assert!(matches!(a.codec(), Codec::Zstd));
        assert!(matches!(a.compression_filters(), [Filter::ByteShuffle]));

        let params = CompactParams::new()
            .filters(&[Filter::BitShuffle, Filter::ByteShuffle])
            .unwrap();
        let b = Array::compact_ndarray_with(&nd, params).unwrap();
        assert!(matches!(
            b.compression_filters(),
            [Filter::BitShuffle, Filter::ByteShuffle]
        ));
    }

    #[test]
    fn methods_through_pointers() {
        use crate::__private::BlockShapeFixedDims;
        use std::rc::Rc;

        let nd = ndarray::Array2::from_shape_fn((5, 7), |(i, j)| (i * 7 + j) as i32);
        let params = CompactParams::new().block_shape(&[2, 3]).unwrap();
        let mut a = Array::compact_ndarray_with(&nd, params).unwrap();
        a.set_block_shape_fixed_dims(&[true, false]).unwrap();
        let data_ptr = |a: &super::Compact<i32>| a.0.blocks.block_data.as_ptr();
        let ptr = data_ptr(a.storage());

        // Through a `Box`, which allows mutable access
        let mut boxed = Array::from_storage(Box::new(a.into_storage()));
        assert_eq!(boxed.block_shape(), &[2, 3]);
        boxed.read_params_mut().set_read_size((16, 32));
        let copy = boxed.clone_compact().unwrap();
        assert_ne!(data_ptr(copy.storage()), ptr);
        assert_eq!(copy.read_params().read_size(), (16, 32));
        assert_eq!(copy.block_shape_fixed_dims(), [true, false]);

        // Through a shared pointer
        let rc = Array::from_storage(Rc::new(boxed.into_storage()));
        let copy = rc.view().clone_compact().unwrap();
        assert_ne!(data_ptr(copy.storage()), ptr);
        assert_eq!(copy.to_ndarray().unwrap(), nd);
    }

    #[test]
    fn methods_on_view_and_mmap() {
        use crate::__private::BlockShapeFixedDims;
        use crate::storage::{CompactStorageMethods, Filter};

        let nd = ndarray::Array2::from_shape_fn((6, 5), |(i, j)| (i * 5 + j) as f64);
        let params = CompactParams::new()
            .block_shape(&[4, 2])
            .unwrap()
            .filters(&[Filter::BitShuffle])
            .unwrap();
        let a = Array::compact_ndarray_with(&nd, params).unwrap();

        let view = a.storage().as_compact().unwrap();
        assert_eq!(view.block_shape(), &[4, 2]);
        assert!(matches!(view.compression_filters(), [Filter::BitShuffle]));

        // The block shape and filters come from the file, and a later compact keeps the filters.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.jix");
        a.write_to_file(&path).unwrap();
        let len = path.metadata().unwrap().len();
        let validation = crate::storage::ArchiveValidation::default();
        let mut mmap = unsafe { Array::read_from_file_mmap(&path, 0, len, validation) }.unwrap();
        assert_eq!(mmap.block_shape(), &[4, 2]);
        assert!(matches!(mmap.compression_filters(), [Filter::BitShuffle]));
        assert!(matches!(
            mmap.compact().unwrap().compression_filters(),
            [Filter::BitShuffle]
        ));

        assert!(mmap.set_block_shape_fixed_dims(&[true]).is_err());
        mmap.set_block_shape_fixed_dims(&[true, false]).unwrap();
        assert_eq!(mmap.block_shape_fixed_dims(), [true, false]);
    }

    #[test]
    fn clone_packs_the_blocks_in_order() {
        let nd = ndarray::Array2::from_shape_fn((7, 9), |(i, j)| (i * 9 + j) as i32);
        let params = CompactParams::new().block_shape(&[3, 4]).unwrap();
        let a = Array::compact_ndarray_with(&nd, params).unwrap();
        let b = a.clone();
        assert_eq!(b.to_ndarray().unwrap(), nd);
        assert_eq!(b.block_shape(), a.block_shape());

        let blocks = &b.storage.0.blocks;
        let mut offset = 0;
        for i in 0..blocks.nblocks() {
            let (block_offset, len) = blocks.block_location(i);
            assert_eq!(block_offset, offset);
            offset += len as u64;
        }
        assert_eq!(blocks.block_data.len() as u64, offset);

        // The clone gets its own cache id, both on the storage and in its spec
        let (a_id, b_id) = (a.storage.0.cache_id, b.storage.0.cache_id);
        assert_ne!(a_id, b_id);
        let ids = b
            .storage
            .0
            .spec
            .as_ref()
            .dynamic()
            .arrays_to_cache_potentially
            .clone();
        assert_eq!(ids.unwrap().iter().collect::<Vec<_>>(), [b_id]);
        assert!(
            b.storage
                .0
                .spec
                .as_ref()
                .dynamic()
                .arrays_to_cache
                .is_none()
        );
    }

    #[test]
    fn clone_compact_view_shares_the_data() {
        let nd = ndarray::Array2::from_shape_fn((7, 9), |(i, j)| (i * 9 + j) as i32);
        let params = CompactParams::new().block_shape(&[3, 4]).unwrap();
        let a = Array::compact_ndarray_with(&nd, params).unwrap();
        let view = Array::from_storage(a.storage.as_compact().unwrap());
        let b = view.clone();
        let (v_data, b_data) = (
            &view.storage.0.blocks.block_data,
            &b.storage.0.blocks.block_data,
        );
        assert_eq!(v_data.as_ptr(), b_data.as_ptr());
        assert_eq!(view.storage.0.cache_id, b.storage.0.cache_id);
        assert_eq!(b.into_typed::<i32>().unwrap().to_ndarray().unwrap(), nd);
    }

    #[test]
    fn clone_compact_copies_the_blocks() {
        let nd = ndarray::Array2::from_shape_fn((7, 9), |(i, j)| (i * 9 + j) as i32);
        let params = CompactParams::new().block_shape(&[3, 4]).unwrap();
        let a = Array::compact_ndarray_with(&nd, params).unwrap();
        let data = a.storage.0.blocks.block_data.as_ptr();

        let view = Array::from_storage(super::CompactView(a.storage.0.as_view()));
        assert_eq!(view.storage.0.blocks.block_data.as_ptr(), data);
        let copy = view.clone_compact().unwrap();
        assert_ne!(copy.storage.0.blocks.block_data.as_ptr(), data);
        assert_ne!(copy.storage.0.cache_id, a.storage.0.cache_id);
        assert_eq!(copy.to_ndarray().unwrap(), nd);

        let copy = a.clone_compact().unwrap();
        assert_ne!(copy.storage.0.blocks.block_data.as_ptr(), data);
        assert_ne!(copy.storage.0.cache_id, a.storage.0.cache_id);
        assert_eq!(copy.to_ndarray().unwrap(), nd);
    }

    #[test]
    fn clone_compact_copies_an_mmap() {
        let nd = ndarray::Array2::from_shape_fn((7, 9), |(i, j)| (i * 9 + j) as i32);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.jix");
        Array::compact_ndarray(&nd)
            .unwrap()
            .write_to_file(&path)
            .unwrap();
        let len = path.metadata().unwrap().len();
        let validation = crate::storage::ArchiveValidation::default();
        let mmap = unsafe { Array::read_from_file_mmap(&path, 0, len, validation) }.unwrap();
        let owned = mmap.clone_compact().unwrap();
        drop(mmap);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(owned.into_typed::<i32>().unwrap().to_ndarray().unwrap(), nd);
    }

    /// Compressed bytes in `block_data` that no block points to.
    fn unused_block_bytes<ET>(za: &Array<super::Compact<ET>>) -> u64 {
        let blocks = &za.storage.0.blocks;
        let used = (0..blocks.nblocks())
            .map(|i| blocks.block_location(i).1 as u64)
            .sum::<u64>();
        blocks.block_data.len() as u64 - used
    }

    #[test]
    fn write_regions_of_every_kind() {
        use ndarray::{Array2, s};

        // 7x10 in 3x4 blocks: the last block row and column are padded
        let mut expected = Array2::from_shape_fn((7, 10), |(i, j)| (i * 10 + j) as i32);
        let params = CompactParams::new().block_shape(&[3, 4]).unwrap();
        let mut za = Array::compact_ndarray_with(&expected, params).unwrap();
        let mut value = 0;
        // Whole dim, one aligned block, inside one block, across blocks, only the boundary block
        for (r0, r1) in [(0, 7), (3, 6), (1, 2), (2, 7), (6, 7)] {
            for (c0, c1) in [(0, 10), (4, 8), (1, 3), (3, 9), (8, 10)] {
                value += 1000;
                let data =
                    Array2::from_shape_fn((r1 - r0, c1 - c0), |(i, j)| value + (i * 10 + j) as i32);
                za.assign_ndarray(&[r0 as u64, c0 as u64], &data).unwrap();
                expected.slice_mut(s![r0..r1, c0..c1]).assign(&data);
                assert_eq!(za.to_ndarray().unwrap(), expected, "{r0}..{r1}, {c0}..{c1}");
            }
        }
        let used = za.storage.0.blocks.block_data.len() as u64 - unused_block_bytes(&za);
        assert!(unused_block_bytes(&za) <= used);
    }

    #[test]
    fn write_a_lazy_pipeline_keeps_the_codec() {
        use ndarray::{Array2, s};

        use crate::storage::Filter;

        let nd = Array2::from_shape_fn((9, 11), |(i, j)| (i * 11 + j) as u16);
        let params = CompactParams::new()
            .block_shape(&[4, 4])
            .unwrap()
            .filters(&[Filter::BitShuffle])
            .unwrap()
            .level(9)
            .unwrap();
        let mut za = Array::compact_ndarray_with(&nd, params).unwrap();

        let src_params = CompactParams::new().block_shape(&[3, 5]).unwrap();
        let src_nd = Array2::from_shape_fn((6, 7), |(i, j)| (i * 100 + j) as u16);
        let src = Array::compact_ndarray_with(&src_nd, src_params).unwrap();
        let src = src.view() + Array::plain_ndarray(src_nd.clone()).unwrap();
        za.assign_array(&[2, 3], &src, None).unwrap();

        let mut expected = nd.clone();
        expected.slice_mut(s![2..8, 3..10]).assign(&(&src_nd * 2));
        assert_eq!(za.to_ndarray().unwrap(), expected);
        assert!(matches!(za.compression_filters(), [Filter::BitShuffle]));
        assert_eq!(za.compact().unwrap().to_ndarray().unwrap(), expected);
    }

    #[test]
    fn rewriting_blocks_repacks_the_data() {
        let nd = ndarray::Array1::from_shape_fn(64, |i| i as i64);
        let params = CompactParams::new().block_shape(&[8]).unwrap();
        let mut za = Array::compact_ndarray_with(&nd, params).unwrap();
        let mut expected = nd.clone();
        for i in 0..200 {
            let at = (i * 7) % 64;
            za.set(&[at as u64], -(i as i64)).unwrap();
            expected[at] = -(i as i64);
            let used = za.storage.0.blocks.block_data.len() as u64 - unused_block_bytes(&za);
            assert!(unused_block_bytes(&za) <= used, "write {i}");
        }
        assert_eq!(za.to_ndarray().unwrap(), expected);
    }

    #[test]
    fn write_in_chunks_of_every_kind() {
        use ndarray::{Array2, s};

        // 13x17 in 3x4 blocks, the last block row and column are padded
        let nd = Array2::from_shape_fn((13, 17), |(i, j)| (i * 17 + j) as i32);
        let params = CompactParams::new().block_shape(&[3, 4]).unwrap();
        let za = Array::compact_ndarray_with(&nd, params).unwrap();
        let mut value = 0;
        // A source block that is a multiple of ours, the same, unaligned, and larger than the array
        for src_block_shape in [[6, 8], [3, 4], [5, 7], [16, 20]] {
            // One block per chunk, several, and all of them
            for read_size in [1, 300, 1 << 20] {
                // Aligned to our blocks, unaligned, and the whole array
                for (r0, r1, c0, c1) in [(3, 12, 4, 16), (1, 11, 2, 15), (0, 13, 0, 17)] {
                    value += 1000;
                    let src_nd = Array2::from_shape_fn((r1 - r0, c1 - c0), |(i, j)| {
                        value + (i * 17 + j) as i32
                    });
                    let src_params = CompactParams::new().block_shape(&src_block_shape).unwrap();
                    let src = Array::compact_ndarray_with(&src_nd, src_params).unwrap();
                    let mut context = Context::new().unwrap();
                    context
                        .read_params_mut()
                        .set_read_size((read_size, read_size));
                    let mut za = za.clone();
                    za.assign_array(&[r0 as u64, c0 as u64], &src, Some(&context))
                        .unwrap();
                    let mut expected = nd.clone();
                    expected.slice_mut(s![r0..r1, c0..c1]).assign(&src_nd);
                    let at = format!("{src_block_shape:?} {read_size} {r0}..{r1}, {c0}..{c1}");
                    assert_eq!(za.to_ndarray().unwrap(), expected, "{at}");
                    assert_eq!(
                        za.compact().unwrap().to_ndarray().unwrap(),
                        expected,
                        "{at}"
                    );
                }
            }
        }
    }

    #[test]
    fn write_reads_the_source_in_its_blocks() {
        use crate::storage::StorageMut;

        // Our blocks are 3x4 (48 bytes) and the source's 6x8, so a 12x16 write takes 4 source blocks
        let nd = ndarray::Array2::from_shape_fn((12, 16), |(i, j)| (i * 16 + j) as i32);
        let params = CompactParams::new().block_shape(&[3, 4]).unwrap();
        let src_params = CompactParams::new().block_shape(&[6, 8]).unwrap();
        let src = Array::compact_ndarray_with(&-&nd, src_params).unwrap();
        let index = unsafe { Index::new_unchecked(&[0, 0], &[12, 16]) };
        let spec = src.storage.spec();
        // A read of one source block, of one of ours, and of the whole region
        for (spec, read_size, expected_calls) in [
            (Some(&spec), (1, 4 * 48), 4),
            (None, (1, 4 * 48), 16),
            (None, (16 * 48, 16 * 48), 1),
        ] {
            let mut context = Context::new().unwrap();
            context.read_params_mut().set_read_size(read_size);
            let mut za = Array::compact_ndarray_with(&nd, params.clone()).unwrap();
            let mut calls = 0;
            unsafe {
                za.storage
                    .write_data_fn(&index, &context, spec, |sub_idx, context, out| {
                        calls += 1;
                        src.to_buf_strided_checked(sub_idx, out, Some(context))
                    })
                    .unwrap()
            };
            assert_eq!(calls, expected_calls);
            assert_eq!(za.to_ndarray().unwrap(), -&nd);
        }
    }

    #[test]
    fn a_failed_write_changes_nothing() {
        use crate::storage::StorageMut;

        let nd = ndarray::Array2::from_shape_fn((7, 10), |(i, j)| (i * 10 + j) as i32);
        let params = CompactParams::new().block_shape(&[3, 4]).unwrap();
        let mut za = Array::compact_ndarray_with(&nd, params).unwrap();
        let src = Array::plain_ndarray(-&nd).unwrap();
        let data_len = za.storage.0.blocks.block_data.len();
        // Reads one block at a time
        let mut context = Context::new().unwrap();
        context.read_params_mut().set_read_size((1, 48));
        let index = unsafe { Index::new_unchecked(&[0, 0], &[7, 10]) };
        // Fails on the third of the nine blocks, after writing two of them
        let mut calls = 0;
        let res = unsafe {
            za.storage
                .write_data_fn(&index, &context, None, |sub_idx, context, out| {
                    calls += 1;
                    crate::error::ensure!(calls < 3, InvalidArgument, "write fails");
                    src.to_buf_strided_checked(sub_idx, out, Some(context))
                })
        };
        assert!(res.is_err());
        assert_eq!(calls, 3);
        assert_eq!(za.storage.0.blocks.block_data.len(), data_len);
        assert_eq!(za.to_ndarray().unwrap(), nd);
    }
}
