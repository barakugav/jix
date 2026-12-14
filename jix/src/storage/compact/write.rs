use std::mem::MaybeUninit;

use crate::codec::FiltersLayoutOwned;
use crate::dtype::Alignment;
use crate::error::{Result, check_get_range, check_region_size};
use crate::storage::compact::{BlockLocation, BlockTable, Compact, CompactBase, Owned};
use crate::storage::{ArraySpec, Index, OutBuf, StorageMut, StridedBuf};
use crate::util::iter::NdIter;
use crate::util::{
    NdCopier, PtrMutNoalias, PtrNoalias, SliceExt, calc_block_end, cast_slice_mut, default_strides,
    scale_read_shape,
};
use crate::{Context, Dim, DimDyn, DimVec, Dimension, ElementType};

impl<ET: ElementType> CompactBase<Owned, ET> {
    unsafe fn write_data<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        spec: Option<&ArraySpec<'_>>,
        data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()> {
        let data_len = self.blocks.block_data.len();

        let write_fn = match index.ndim() {
            1 => write_data_impl::<Dim<1>>,
            2 => write_data_impl::<Dim<2>>,
            3 => write_data_impl::<Dim<3>>,
            4 => write_data_impl::<Dim<4>>,
            _ => write_data_impl::<DimDyn>,
        };
        let write_result = unsafe {
            write_fn(
                &mut self.blocks,
                self.shape.as_slice(),
                &self.spec.as_ref(),
                self.filters_input_layout.as_deref(),
                index,
                context,
                data,
                spec,
            )
        };

        write_result.inspect_err(|_err| {
            // restore original state
            self.blocks.block_data.truncate(data_len)
        })?;

        // TODO: this operation is not "write-safe", meaning it can fail and leave the storage in
        // an inconsistent state. Fix it
        self.blocks.shrink_data()
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn write_data_impl<'a, D: Dimension>(
    blocks: &mut BlockTable<Owned>,
    shape: &[u64],
    own_spec: &ArraySpec<'_>,
    filters_input_layout: Option<&FiltersLayoutOwned>,
    index: &Index<'_>,
    context: &Context,
    data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    data_spec: Option<&ArraySpec<'_>>,
) -> Result<()> {
    check_get_range(shape, index)?;
    let ndim = index.ndim();
    let dtype = blocks.dtype().clone();
    let itemsize = dtype.itemsize() as usize;
    let block_shape = D::vec(ndim, |dim| own_spec.block_shape()[dim] as u64);
    let block_strides = default_strides(&block_shape, itemsize);
    let block_len = block_shape.as_ref().iter().product::<u64>() as usize * itemsize;
    let copier = NdCopier::new(&dtype);

    // Decode and encode with the params of the stored blocks
    let codec_params = blocks.codec_params().clone();
    let filters_input_layout =
        FiltersLayoutOwned::get(filters_input_layout, &dtype, own_spec.block_shape());
    let decoder = context.decoder(&codec_params, &filters_input_layout);
    let encoder = context.encoder(&codec_params, &filters_input_layout);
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
    let spec = data_spec.unwrap_or(own_spec);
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
        isize::MAX as u64 / block_len.max(1) as u64,
        spec.read_shape_scale_weight(),
        spec.read_shape_scale_order().iter(),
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
    let new_locs = &mut new_locs_buf.as_mut_slice()[..new_locs_len];
    let new_locs = unsafe { cast_slice_mut::<u8, MaybeUninit<NewLoc>>(new_locs) };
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
                blocks.read_block(block_global_id, block, &decoder)?;
            } else if !full {
                let block = &mut block_buf.as_mut_slice()[..block_len];
                blocks.read_block(block_global_id, block, &decoder)?;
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
            new_locs[new_locs_count].write(NewLoc {
                block_idx: block_global_id,
                loc,
            });
            new_locs_count += 1;
        }
    }
    debug_assert_eq!(new_locs_count, nblocks);
    context.return_buf(chunk_buf);
    context.return_buf(block_buf);
    context.return_buf(compressed_buf);

    for new_loc in &new_locs[..new_locs_count] {
        let new_loc = unsafe { new_loc.assume_init_ref() };
        blocks.blocks_loc[new_loc.block_idx as usize] = new_loc.loc;
    }
    context.return_buf(new_locs_buf);
    Ok(())
}

impl BlockTable<Owned> {
    /// Append the compressed bytes of a block to the data buffer and return their location. No
    /// block points to them until its entry in `blocks_loc` is set to it, and the bytes it replaces
    /// stay in the data buffer until [`shrink_data`](Self::shrink_data) drops them.
    pub(crate) fn append_block_data(&mut self, compressed: &[u8]) -> BlockLocation {
        let loc = BlockLocation::new(self.block_data.len() as u64, compressed.len() as u32);
        self.block_data.extend_from_slice(compressed);
        loc
    }

    /// Repack the data buffer once the bytes of replaced blocks are over half the bytes in use.
    pub(crate) fn shrink_data(&mut self) -> Result<()> {
        // TODO: keep a running count of the used bytes, this sum makes every write O(nblocks)
        let used = self
            .blocks_loc
            .iter()
            .map(|loc| loc.len() as u64)
            .sum::<u64>();
        if self.block_data.len() as u64 >= used.saturating_add(used / 2) {
            *self = self.to_owned()?; // TODO: shrink in place
        }
        Ok(())
    }
}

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
        unsafe { self.0.write_data(index, context, spec, &mut data) }
    }

    unsafe fn write_data_fn_dyn<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        spec: Option<&ArraySpec<'_>>,
        data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()> {
        unsafe { self.0.write_data(index, context, spec, data) }
    }
}

#[cfg(test)]
mod tests {
    use crate::storage::{CompactParams, Index};
    use crate::{Array, Context, StorageBase};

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
