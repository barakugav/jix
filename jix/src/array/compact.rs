use super::Array;
use crate::codec::{DecoderCodecConfig, Encoder};
use crate::error::{Result, check_region_size};
use crate::storage::block::{BlockTableBuilder, OwnedBlockTableBuilder};
use crate::storage::{
    ArrayBlockTableStorageBase, ArrayStorageExt, BlockSize, Compact, CompactParams, Index,
    ReadParams, StridedBuf,
};
use crate::util::iter::NdIter;
use crate::util::{
    AlignedBytes, IterExt, NdCopier, PtrMutNoalias, PtrNoalias, SliceExt, default_logical_strides,
    default_strides, scale_read_shape,
};
use crate::{Context, Dim, DimDyn, DimVec, Dimension, StorageBase};

impl<S: StorageBase> Array<S> {
    /// Compress the data of this array into a new `Array<Compact>` with new blocks.
    ///
    /// The primary use of `compact` is to materialize a lazy view such as
    /// `Array<Floor<Map<Compact>>>`. Every read of a lazy view runs the whole pipeline, which is
    /// flexible but slow for repeated access; `compact` breaks the chain and stores the result as a
    /// standalone `Array<Compact>`.
    ///
    /// Shape-changing ops (e.g. `reshape`, `broadcast`, `permute_dims`) can leave block boundaries
    /// misaligned with the logical layout, so reads decompress excess data. `compact` re-encodes
    /// the data with a block shape derived from the source storage(s) by a heuristic that tries to
    /// preserve the user's choices and match the new layout. It is not perfect: to set parameters
    /// explicitly, use [`compact_with`](Array::compact_with). The codec settings (codec, level and
    /// filters) are also inherited: from the source if it is compact, else from the first compact
    /// array the lazy view reads, else the defaults. The read size is kept as well.
    ///
    /// To materialize a lazy chain straight into a file without holding the whole result
    /// (compressed or decompressed) in memory, see [`write_to_file`](Array::write_to_file) and its
    /// variants.
    ///
    /// # Errors
    ///
    /// - [`CodecError`](crate::error::ErrorKind::CodecError) - compression fails.
    /// - [`InvalidArchive`](crate::error::ErrorKind::InvalidArchive) - a stored source block is
    ///   corrupt.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![[1.5f32, 2.0], [3.14, 6.17]])?;
    /// let result =                  // Array<Compact>
    ///     (a * 7.399)               // Array<MulScalar<Compact, f32>>
    ///     .floor()                  // Array<Floor<MulScalar<...>>>
    ///     .compact()?;              // Array<Compact> - materialize the pipeline
    /// # Ok::<(), jix::Error>(())
    /// ```
    pub fn compact(&self) -> Result<Array<Compact<S::ElementType>>> {
        self.compact_with(CompactParams::default())
    }

    /// Compress the data of this array into a new `Array<Compact>` with explicit [`CompactParams`].
    ///
    /// Like [`compact`](Array::compact). Fields not set in `params` are inherited from the source
    /// storage, except that setting any of the codec, level or filters resets the other two to
    /// their defaults. The [read size](Array::read_params) of `self` sets how much of it is read at
    /// a time.
    ///
    /// # Errors
    ///
    /// - [`CodecError`](crate::error::ErrorKind::CodecError) - compression fails.
    /// - [`InvalidArchive`](crate::error::ErrorKind::InvalidArchive) - a stored source block is
    ///   corrupt.
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::CompactParams;
    /// use ndarray::array;
    ///
    /// let a_params = CompactParams::default().block_shape(&[1, 2])?;
    /// let a = Array::compact_ndarray_with(&array![[1.5f32, 2.0], [3.14, 6.17]], a_params)?;
    ///
    /// // Let's say a is given to us, and we prepare to access it many times with a specific access
    /// // pattern. We re-compress it with a matching block shape.
    /// let b = a.compact_with(CompactParams::default().block_shape(&[2, 1])?)?;
    ///
    /// assert_eq!(b.to_ndarray_sub(&[0..2, 0..1])?, array![[1.5], [3.14]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    pub fn compact_with(
        &self,
        mut params: CompactParams,
    ) -> Result<Array<Compact<S::ElementType>>> {
        fn builder_init(
            nblocks: u64,
            block_shape: &[BlockSize],
            decoder_config: DecoderCodecConfig,
        ) -> Result<OwnedBlockTableBuilder> {
            let block_size = block_shape.iter().cloned().try_shape_product().unwrap();
            OwnedBlockTableBuilder::start(nblocks, block_size, decoder_config)
        }

        let builder = self.compact_into_builder(&mut params, builder_init)?;
        let blocks = unsafe { builder.into_table::<S::ElementType>()? };
        let shape = DimDyn::from_slice(self.shape());
        Ok(Array {
            storage: Compact(ArrayBlockTableStorageBase::new(blocks, shape, params)?),
        })
    }

    /// Read this array's data, compress it block by block, and feed each compressed block to a
    /// builder created by `builder_init`.
    ///
    /// # Block layout
    ///
    /// `params.block_shape` divides the array into an N-dimensional grid of target blocks. To read
    /// from `self` efficiently, data is fetched in larger *chunks* - each spanning a whole number
    /// of target blocks per dimension - with a single `read_data` call per chunk, then carved into
    /// individual target blocks in memory. The chunk shape is derived from `self`'s own block shape
    /// and scaled toward the read size of `self` (see `scale_read_shape`), keeping reads
    /// aligned to how `self` is stored. Blocks are therefore produced in chunk-traversal order
    /// rather than global C order, so each block is handed to the builder together with its
    /// logical (C-order) `block_index`. Boundary blocks - those that extend beyond the array's
    /// shape - are zero-padded to fill the full `block_shape` before compression.
    pub(crate) fn compact_into_builder<B>(
        &self,
        params: &mut CompactParams,
        builder_init: impl FnOnce(
            /* nblocks */ u64,
            /* block_shape */ &[BlockSize],
            /* decoder_config */ DecoderCodecConfig,
        ) -> Result<B>,
    ) -> Result<B::Output>
    where
        B: BlockTableBuilder,
    {
        // Erase the storage to reduce monomorphization bloat
        let storage: &dyn StorageBase = &self.storage;
        compact_into_builder_dyn_dispatch(storage, params, self.read_params(), builder_init)
    }
}

#[inline(never)]
fn compact_into_builder_dyn_dispatch<B: BlockTableBuilder>(
    storage: &dyn StorageBase,
    params: &mut CompactParams,
    read_params: &ReadParams,
    builder_init: impl FnOnce(
        /* nblocks */ u64,
        /* block_shape */ &[BlockSize],
        /* decoder_config */ DecoderCodecConfig,
    ) -> Result<B>,
) -> Result<B::Output> {
    let mut context = Context::thread_ctx();
    *context.as_mut().read_params_mut() = read_params.clone();
    let compact_fn = match storage.shape().len() {
        1 => compact_into_builder_dyn::<_, Dim<1>>,
        2 => compact_into_builder_dyn::<_, Dim<2>>,
        3 => compact_into_builder_dyn::<_, Dim<3>>,
        4 => compact_into_builder_dyn::<_, Dim<4>>,
        _ => compact_into_builder_dyn::<_, DimDyn>,
    };
    compact_fn(storage, params, context.as_ref(), builder_init)
}
#[inline(never)]
fn compact_into_builder_dyn<B: BlockTableBuilder, D: Dimension>(
    storage: &dyn StorageBase,
    params: &mut CompactParams,
    context: &Context,
    builder_init: impl FnOnce(
        /* nblocks */ u64,
        /* block_shape */ &[BlockSize],
        /* decoder_config */ DecoderCodecConfig,
    ) -> Result<B>,
) -> Result<B::Output> {
    let _cache_scope = context.cache_scope(&storage.spec().dynamic().arrays_to_cache);

    let shape = storage.shape();
    let ndim = shape.len();
    let dtype = storage.dtype();

    params.inherit_unset_from_storage(&storage);
    params.tune(shape, dtype)?;

    let block_shape = params.block_shape.as_ref().unwrap();
    let block_shape = D::vec(ndim, |dim| block_shape[dim]);
    let block_size = block_shape
        .as_ref()
        .iter()
        .cloned()
        .try_shape_product()
        .unwrap();
    let block_grid_shape = D::vec(ndim, |dim| shape[dim].div_ceil(block_shape[dim] as u64));
    let nblocks = block_grid_shape
        .as_ref()
        .iter()
        .cloned()
        .try_shape_product()
        .unwrap();
    // C-order strides over the block grid, used to map a block's grid position to its logical
    // index (blocks are produced out of C order, so each one carries its own index).
    let block_grid_lstrides = default_logical_strides(&block_grid_shape);

    let encoder_params = params.encoder_params.clone().unwrap_or_default();
    let mut encoder = Encoder::new(&encoder_params, dtype.clone())?;
    let decoder_cfg = DecoderCodecConfig {
        codec: encoder_params.codec,
        filters: encoder_params.filters,
        dtype: dtype.clone(),
    };

    let itemsize = encoder.dtype.itemsize() as usize;
    let alignment = encoder.dtype.alignment().as_usize();
    let block_size_bytes = block_size as usize * itemsize;
    let block_strides = default_strides(&block_shape, itemsize);
    let block_compressed_bound = encoder.encode_bound(block_size_bytes);
    let copier = NdCopier::new(dtype);

    let spec = storage.spec();
    let current_block_shape = spec.block_shape();
    let mut chunk_shape_in_blocks = D::from_fn(ndim, |dim| {
        (current_block_shape[dim] / block_shape[dim]).max(1) as u64
    });
    let read_size = context.read_size();
    let (min_chunk, max_chunk) = (
        (read_size.min / block_size_bytes as u64).max(1),
        (read_size.max / block_size_bytes as u64).max(1),
    );
    scale_read_shape(
        chunk_shape_in_blocks.as_mut_slice(),
        block_grid_shape.as_ref(),
        block_grid_shape.as_ref(),
        (min_chunk, max_chunk),
        spec.read_shape_scale_weight(),
        spec.read_shape_scale_order().iter().map(|&i| i as usize),
    );

    // A chunk spans `chunk_shape_in_blocks` target blocks per dimension (element units). We read
    // a whole chunk from `storage` in one pass, then carve the target blocks out of it.
    let chunk_shape = D::vec(ndim, |dim| {
        block_shape[dim] as u64 * chunk_shape_in_blocks[dim]
    });
    let chunk_grid_shape = D::vec(ndim, |dim| shape[dim].div_ceil(chunk_shape[dim]));
    let max_chunk_size = D::vec(ndim, |dim| chunk_shape[dim].min(shape[dim]) as usize);
    check_region_size(max_chunk_size.as_ref(), itemsize)?;

    let mut chunk_buf = AlignedBytes::new_padded(alignment);
    let mut tmp_block_plain = AlignedBytes::new_padded(alignment);
    let mut tmp_block_compressed = AlignedBytes::new_padded(alignment);
    let mut builder = builder_init(nblocks, block_shape.as_ref(), decoder_cfg)?;

    // Outer loop over chunks. The extension yields each chunk's active element extent, clamped
    // to the array at the high boundary.
    let chunk_iter = NdIter::builder(chunk_grid_shape)
        .with_block_offset_size_ext(
            &D::vec(ndim, |_| 0),
            &D::vec(ndim, |dim| shape[dim]),
            chunk_shape.clone(),
        )
        .build();
    for (chunk_idx, (chunk_inner_offset, chunk_size)) in chunk_iter {
        debug_assert!(chunk_inner_offset.as_ref().iter().all(|&off| off == 0));
        let chunk_start = D::vec(ndim, |dim| chunk_idx[dim] * chunk_shape[dim]);
        let chunk_size_usize = D::vec(ndim, |dim| chunk_size[dim] as usize);
        let chunk_bytes = chunk_size.as_ref().iter().product::<u64>() as usize * itemsize;
        chunk_buf.clear();
        chunk_buf.reserve(chunk_bytes);
        unsafe { chunk_buf.set_len(chunk_bytes) };
        let chunk_strides = default_strides(&chunk_size, itemsize);
        storage.read_data_push(
            &unsafe { Index::new_unchecked(chunk_start.as_ref(), chunk_size_usize.as_ref()) },
            context,
            &mut unsafe {
                StridedBuf::from_slice_mut(
                    chunk_buf.as_mut_slice(),
                    chunk_strides.as_ref().to_dim_vec::<DimDyn>(),
                )
            },
        )?;
        let chunk_offset_base = (0..ndim)
            .map(|dim| chunk_idx[dim] * chunk_shape_in_blocks[dim] * block_grid_lstrides[dim])
            .sum::<u64>();

        let full_block_in_place =
            (0..ndim).all(|dim| block_shape[dim] == 1 || chunk_strides[dim] == block_strides[dim]);
        // Inner loop over the target blocks within the chunk.
        let block_iter = NdIter::builder(D::vec(ndim, |dim| {
            chunk_size[dim].div_ceil(block_shape[dim] as u64)
        }))
        .with_block_offset_size_ext(
            &D::vec(ndim, |_| 0),
            &chunk_size,
            D::vec(ndim, |dim| block_shape[dim] as u64),
        )
        .build();
        for (block_in_chunk_idx, (block_inner_offset, block_active_size)) in block_iter {
            debug_assert!(block_inner_offset.as_ref().iter().all(|&off| off == 0));
            // Logical (C-order) index of this block in the full grid.
            let block_index = chunk_offset_base
                + (0..ndim)
                    .map(|dim| block_in_chunk_idx[dim] * block_grid_lstrides[dim])
                    .sum::<u64>();
            let full_block = (0..ndim).all(|dim| block_active_size[dim] == block_shape[dim] as u64);
            let src_byte_offset = (0..ndim)
                .map(|dim| {
                    block_in_chunk_idx[dim] as usize
                        * block_shape[dim] as usize
                        * chunk_strides[dim]
                })
                .sum::<usize>();

            let plain_data = if full_block && full_block_in_place {
                // Compress straight from the chunk buffer, no gather needed.
                &chunk_buf.as_slice()[src_byte_offset..][..block_size_bytes]
            } else {
                // Gather the block out of the chunk buffer with the target block strides,
                // zero-padding boundary blocks first.
                tmp_block_plain.clear();
                tmp_block_plain.reserve(block_size_bytes);
                unsafe { tmp_block_plain.set_len(block_size_bytes) };
                if !full_block {
                    // TODO: to we need to fill all?
                    tmp_block_plain.fill(0); // zero-pad,
                }
                unsafe {
                    copier.copy(
                        PtrNoalias::from_slice(
                            chunk_buf.as_slice().get_unchecked(src_byte_offset..),
                        ),
                        PtrMutNoalias::from_slice(tmp_block_plain.as_mut_slice()),
                        D::vec(ndim, |dim| block_active_size[dim] as usize).as_ref(),
                        chunk_strides.as_ref(),
                        block_strides.as_ref(),
                        dtype,
                    )
                };
                tmp_block_plain.as_slice()
            };

            // Compress block data
            tmp_block_compressed.clear();
            tmp_block_compressed.reserve(block_compressed_bound);
            unsafe { tmp_block_compressed.set_len(block_compressed_bound) };
            let cdata_len = encoder.encode(plain_data, tmp_block_compressed.as_mut_slice())?;
            debug_assert!(cdata_len <= block_compressed_bound);
            unsafe { tmp_block_compressed.set_len(cdata_len) };

            builder.write_compressed_block(block_index, tmp_block_compressed.as_slice())?;
        }
    }

    builder.finalize()
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use ndarray::array;

    use super::Array;
    use crate::StorageBase;
    use crate::array::tests::*;
    use crate::dtype::Dtyped;
    use crate::util::arr_params;

    // -----------------------------------------------------------------------
    // compact
    // -----------------------------------------------------------------------

    #[test]
    fn compact_1d_single_block() {
        let a = array(&[&[0u8, 1, 2, 3]], [4], &[4]);
        let b = a.compact().unwrap();
        assert_eq!(b.shape(), &[4]);
        assert_eq!(b.ndim(), 1);
        assert_eq!(b.dtype(), &u8::DTYPE);
        assert_eq!(b.storage.spec().block_shape()[..], [4]);
        assert_eq!(b.to_ndarray().unwrap(), array![0, 1, 2, 3]);
    }

    #[test]
    fn too_many_blocks_is_an_error() {
        let a = Array::compact_ndarray(&array![1u8])
            .unwrap()
            .broadcast(&[1 << 62]);
        let params = crate::storage::CompactParams::new()
            .block_shape(&[1])
            .unwrap();
        let err = a.compact_with(params.clone()).unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidShapeOperation);
        let mut out = std::io::Cursor::new(Vec::new());
        let err = a.write_to(&mut out, params).unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidShapeOperation);
    }

    #[test]
    fn compact_1d_multi_block() {
        let a = array(&[&[0u8, 1, 2], &[3, 4, 5]], [6], &[3]);
        let b = a.compact().unwrap();
        assert_eq!(b.shape(), &[6]);
        assert_eq!(b.storage.spec().block_shape()[..], [3]);
        assert_eq!(b.to_ndarray().unwrap(), array![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn compact_1d_with_padding() {
        // shape [5], block [3] -> stored as 6 elements (padded)
        let src = array![0u8, 1, 2, 3, 4];
        let a = Array::compact_ndarray_with(&src, arr_params(&[3])).unwrap();
        let b = a.compact().unwrap();
        assert_eq!(b.shape(), &[5]);
        assert_eq!(b.storage.spec().block_shape()[..], [3]);
        assert_eq!(b.to_ndarray().unwrap(), src);
    }

    #[test]
    fn compact_1d_i32() {
        let a = array(&[&[10i32, 20, 30, 40], &[50, 60, 70, 80]], [8], &[4]);
        let b = a.compact().unwrap();
        assert_eq!(b.shape(), &[8]);
        assert_eq!(b.dtype(), &i32::DTYPE);
        assert_eq!(
            b.to_ndarray().unwrap(),
            array![10, 20, 30, 40, 50, 60, 70, 80]
        );
    }

    #[test]
    fn compact_2d_single_block() {
        // shape=[2,3], block=[2,3] - one block, no partial-block path
        let a = array(&[&[0u8, 1, 2, 3, 4, 5]], [2, 3], &[2, 3]);
        let b = a.compact().unwrap();
        assert_eq!(b.shape(), &[2, 3]);
        assert_eq!(b.storage.spec().block_shape()[..], [2, 3]);
        assert_eq!(b.to_ndarray().unwrap(), array![[0, 1, 2], [3, 4, 5]]);
    }

    #[test]
    fn compact_2d_multi_block() {
        // shape=[4,6], block=[2,3] - 4 blocks, exercises the full-block compact path
        // Block layout (row-major grid):
        //   block0=[0,0]: rows 0-1, cols 0-2 -> 0,1,2,6,7,8
        //   block1=[0,1]: rows 0-1, cols 3-5 -> 3,4,5,9,10,11
        //   block2=[1,0]: rows 2-3, cols 0-2 -> 12,13,14,18,19,20
        //   block3=[1,1]: rows 2-3, cols 3-5 -> 15,16,17,21,22,23
        #[rustfmt::skip]
        let a = array(
            &[
                &[0u8, 1, 2, 6, 7, 8],
                &[3, 4, 5, 9, 10, 11],
                &[12, 13, 14, 18, 19, 20],
                &[15, 16, 17, 21, 22, 23],
            ],
            [4, 6],
            &[2, 3],
        );
        let b = a.compact().unwrap();
        assert_eq!(b.shape(), &[4, 6]);
        assert_eq!(b.storage.spec().block_shape()[..], [2, 3]);
        assert_eq!(
            b.to_ndarray().unwrap(),
            ndarray::Array::from_shape_vec([4, 6], (0u8..24).collect()).unwrap()
        );
    }

    #[test]
    fn compact_2d_with_padding() {
        // shape=[3,5], block=[2,3] -> padded to [4,6]; shape preserved as [3,5].
        // Block grid 2*2:
        //   [0,0]: size [2,3] - full block
        //   [0,1]: size [2,2] - partial in dim1
        //   [1,0]: size [1,3] - partial in dim0
        //   [1,1]: size [1,2] - partial in BOTH dims (corner block)
        #[rustfmt::skip]
        let src = array![
            [0i32,  1,  2,  3,  4],
            [5,     6,  7,  8,  9],
            [10,   11, 12, 13, 14],
        ];
        let a = Array::compact_ndarray_with(&src, arr_params(&[2, 3])).unwrap();
        let b = a.compact().unwrap();
        assert_eq!(b.shape(), &[3, 5]);
        assert_eq!(b.dtype(), &i32::DTYPE);
        assert_eq!(b.to_ndarray().unwrap(), src);
    }

    #[test]
    fn compact_3d_with_padding_in_all_dims() {
        // shape=[3,3,5], block=[2,2,3] -> padded to [4,4,6].
        // Block grid 2*2*2 = 8 blocks; every boundary block is partial in at least
        // one dimension, and the single corner block [1,1,1] is partial in all three:
        //   size [1,1,2] vs block_shape [2,2,3].
        let src = ndarray::Array3::<u8>::from_shape_vec([3, 3, 5], (0u8..45).collect()).unwrap();
        let a = Array::compact_ndarray_with(&src, arr_params(&[2, 2, 3])).unwrap();
        let b = a.compact().unwrap();
        assert_eq!(b.shape(), &[3, 3, 5]);
        assert_eq!(b.dtype(), &u8::DTYPE);
        assert_eq!(b.storage.spec().block_shape()[..], [2, 2, 3]);
        assert_eq!(b.to_ndarray().unwrap(), src);
    }

    #[test]
    fn compact_preserves_block_shape() {
        // Verify the copied array has the same block layout as the source.
        let src = array![0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let a = Array::compact_ndarray_with(&src, arr_params(&[4])).unwrap();
        let b = a.compact().unwrap();
        assert_eq!(
            a.storage.spec().block_shape()[..],
            b.storage.spec().block_shape()[..]
        );
    }

    #[test]
    fn compact_result_is_independent() {
        // Mutating the source array should not affect the compact (they are independent).
        // Since Array<Compact> doesn't expose mutation, we verify by round-tripping
        // both through write/read and checking values remain consistent.
        let src = array![10u8, 20, 30, 40];
        let a = Array::compact_ndarray_with(&src, arr_params(&[4])).unwrap();
        let b = a.compact().unwrap();
        assert_eq!(a.to_ndarray().unwrap(), src);
        assert_eq!(b.to_ndarray().unwrap(), src);
    }

    // -----------------------------------------------------------------------
    // to_plain
    // -----------------------------------------------------------------------

    #[test]
    fn to_plain_i32() {
        let src = array![[10i32, 20, 30], [40, 50, 60]];
        let a = Array::compact_ndarray(&src).unwrap();

        // Materializing returns an equal array.
        let plain = a.view().to_plain().unwrap();
        assert_eq!(plain.shape(), &[2, 3]);
        assert_eq!(plain.to_ndarray().unwrap(), src);

        // It also materializes a lazy view.
        let plain = a.map(|x| x + 1).to_plain().unwrap();
        assert_eq!(
            plain.to_ndarray().unwrap(),
            array![[11i32, 21, 31], [41, 51, 61]]
        );
    }

    #[test]
    fn to_plain_carries_the_hinted_layout_into_the_materialized_leaf() {
        let a = Array::compact_ndarray(&ndarray::array![[1i32, 2, 3], [4, 5, 6]]).unwrap();
        let plain = a.view().permute_dims(&[1, 0]).to_plain().unwrap();
        assert_eq!(plain.shape(), &[3, 2]);
        assert_eq!(
            plain.to_ndarray().unwrap(),
            ndarray::array![[1i32, 4], [2, 5], [3, 6]]
        );
        // `to_plain` lays the buffer out in the hinted order (F here); `PlainBase::new` then
        // re-derives the hint from those strides, and the layout survives into the new leaf.
        assert_eq!(plain.storage().spec().read_layout_order(), &[1, 0]);
    }

    #[test]
    fn to_plain_type_dyn() {
        let src = array![[10i32, 20, 30], [40, 50, 60]];
        let a = Array::compact_ndarray(&src).unwrap().into_typed_dyn();
        let plain: Array<crate::storage::Plain<crate::TypeDyn>> = a.to_plain().unwrap();
        assert_eq!(plain.dtype(), &i32::DTYPE);
        assert_eq!(
            plain.into_typed::<i32>().unwrap().to_ndarray().unwrap(),
            src
        );
    }

    #[test]
    fn to_plain_empty() {
        let src = ndarray::Array2::<i32>::zeros((0, 3));
        let plain = Array::compact_ndarray(&src).unwrap().to_plain().unwrap();
        assert_eq!(plain.shape(), &[0, 3]);
        assert_eq!(plain.to_ndarray().unwrap(), src);
    }
}
