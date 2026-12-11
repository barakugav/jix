use std::marker::PhantomData;

use crate::codec::CodecParams;
use crate::dtype::Dtype;
use crate::element_type::check_element_type;
use crate::error::{Result, ensure};
use crate::storage::CompactParams;
use crate::storage::cache_id::ArrayCacheId;
use crate::storage::compact::{
    BlockLocation, BlockSize, BlockTable, BlockTableStorage, Compact, CompactBase, CompactView,
    Owned, View,
};
use crate::storage::params::{ArraySpecFlags, ReadTiling};
use crate::{Context, DimDyn, Dimension, ElementType};

impl BlockLocation {
    pub(crate) fn alloc_table(nblocks: u64) -> Result<Vec<Self>> {
        let mut table = Vec::new();
        let n = usize::try_from(nblocks).ok();
        ensure!(
            n.is_some_and(|n| table.try_reserve_exact(n).is_ok()),
            InvalidShapeOperation,
            "the location table of {nblocks} blocks does not fit in memory"
        );
        table.resize(n.unwrap(), Self::default());
        Ok(table)
    }
}

impl<S> BlockTable<S>
where
    S: BlockTableStorage,
{
    /// Construct a `BlockTable` from pre-encoded data.
    ///
    /// # Arguments
    ///
    /// - `block_data` - concatenated compressed bytes for all blocks.
    /// - `blocks_loc` - one [`BlockLocation`] per block; block `i`'s compressed bytes are the `len`
    ///   bytes of `block_data` starting at `offset` of entry `i`. Blocks need not be contiguous or
    ///   in order. Locations are not checked here: an out-of-bounds block fails when read.
    /// - `nblocks` - number of blocks; must equal `blocks_loc.len()`.
    /// - `block_size` - number of items per block (must be `> 0`).
    /// - `dtype` - element type of the stored items.
    /// - `codec_params` - the params the blocks were encoded with.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArgument` if `block_size == 0`.
    pub(crate) fn new(
        block_data: S::Data<u8>,
        blocks_loc: S::Data<BlockLocation>,
        nblocks: u64,
        block_size: BlockSize,
        dtype: Dtype,
        codec_params: CodecParams,
    ) -> Result<Self> {
        ensure!(block_size > 0, InvalidArgument, "block_size must be > 0");
        let nitems = nblocks * block_size as u64;
        debug_assert_eq!(blocks_loc.as_ref().len() as u64, nblocks);
        Ok(Self {
            block_data,
            blocks_loc,
            nitems,
            block_size,
            dtype,
            codec_params,
        })
    }

    pub(crate) fn as_ref(&self) -> BlockTable<View<'_>> {
        BlockTable {
            block_data: self.block_data.as_ref(),
            blocks_loc: self.blocks_loc.as_ref(),
            nitems: self.nitems,
            block_size: self.block_size,
            dtype: self.dtype.clone(),
            codec_params: self.codec_params.clone(),
        }
    }

    pub(crate) fn to_owned(&self) -> Result<BlockTable<Owned>> {
        let nblocks = self.nblocks();
        let data_len = (0..nblocks)
            .filter_map(|i| Some(self.block_bytes(i).ok()?.len() as u64))
            .sum::<u64>();

        let mut block_data = Vec::with_capacity(usize::try_from(data_len).unwrap());
        let mut blocks_loc = Vec::with_capacity(usize::try_from(nblocks).unwrap());
        for blk_i in 0..nblocks {
            let bytes = self.block_bytes(blk_i)?;
            let loc = BlockLocation::new(block_data.len() as u64, bytes.len() as u32);
            block_data.extend_from_slice(bytes);
            blocks_loc.push(loc);
        }

        Ok(BlockTable {
            block_data,
            blocks_loc,
            nitems: self.nitems,
            block_size: self.block_size,
            dtype: self.dtype.clone(),
            codec_params: self.codec_params.clone(),
        })
    }
}

impl Clone for BlockTable<Owned> {
    fn clone(&self) -> Self {
        self.to_owned().expect("Failed to clone blocks")
    }
}
impl Clone for BlockTable<View<'_>> {
    fn clone(&self) -> Self {
        BlockTable {
            block_data: self.block_data,
            blocks_loc: self.blocks_loc,
            nitems: self.nitems,
            block_size: self.block_size,
            dtype: self.dtype.clone(),
            codec_params: self.codec_params.clone(),
        }
    }
}

/// A sink that consumes a block table's compressed blocks one at a time and finalizes into some
/// output - either in memory ([`OwnedBlockTableBuilder`], turned into a [`BlockTable`] by
/// [`into_table`](OwnedBlockTableBuilder::into_table)) or as bytes streamed to an archive
/// (`BlockArchiveWriter`).
pub(crate) trait BlockTableBuilder {
    /// What [`finalize`](Self::finalize) yields.
    type Output;

    /// Append one block's compressed bytes and record its `[offset, length]` pair at logical index
    /// `block_index`. Bytes are appended in call order, but `block_index` may be supplied in any
    /// order, so the data buffer's physical layout need not match the logical block order.
    fn write_compressed_block(&mut self, block_index: u64, compressed: &[u8]) -> Result<()>;

    /// Consume the builder, completing the block table and returning its [`Output`](Self::Output).
    fn finalize(self) -> Result<Self::Output>;
}

/// In-memory implementor of [`BlockTableBuilder`].
///
/// Accumulates compressed blocks into heap `Vec`s. [`finalize`](BlockTableBuilder::finalize)
/// returns the builder itself; [`into_table`](Self::into_table) makes it a
/// [`BlockTable<Owned>`].
pub(crate) struct OwnedBlockTableBuilder {
    block_data: Vec<u8>,
    blocks_loc: Vec<BlockLocation>,
    block_size: BlockSize,
    dtype: Dtype,
    codec_params: CodecParams,
    nblocks: u64,
}
impl OwnedBlockTableBuilder {
    pub(crate) fn start(
        nblocks: u64,
        block_size: BlockSize,
        dtype: Dtype,
        codec_params: CodecParams,
    ) -> Result<Self> {
        Ok(Self {
            block_data: Vec::new(),
            blocks_loc: BlockLocation::alloc_table(nblocks)?,
            block_size,
            dtype,
            codec_params,
            nblocks,
        })
    }

    pub(crate) unsafe fn into_table(self) -> Result<BlockTable<Owned>> {
        BlockTable::new(
            self.block_data,
            self.blocks_loc,
            self.nblocks,
            self.block_size,
            self.dtype,
            self.codec_params,
        )
    }
}

impl BlockTableBuilder for OwnedBlockTableBuilder {
    type Output = Self;

    /// Append `compressed` to the end of the data buffer and record its `(offset, len)` location
    /// at `block_index`.
    fn write_compressed_block(&mut self, block_index: u64, compressed: &[u8]) -> Result<()> {
        let offset = self.block_data.len() as u64;
        self.block_data.extend_from_slice(compressed);
        self.blocks_loc[block_index as usize] = BlockLocation::new(offset, compressed.len() as u32);
        Ok(())
    }

    fn finalize(self) -> Result<Self> {
        Ok(self)
    }
}

impl BlockTable<Owned> {
    /// Build a `BlockTable` by encoding raw item bytes in one shot.
    ///
    /// Splits `data` into blocks of `block_size * dtype.itemsize()` bytes and compresses each with
    /// `codec_params`. This is the single-call alternative to the incremental
    /// [`OwnedBlockTableBuilder`].
    ///
    /// # Arguments
    ///
    /// - `data` - contiguous raw (uncompressed) item bytes.
    /// - `dtype` - element type of the stored items.
    /// - `block_size` - number of items per block (must be `> 0`).
    /// - `codec_params` - codec pipeline (filters + compressor) applied to each block.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArgument` if:
    /// - `dtype.itemsize() == 0`
    /// - `block_size == 0`
    /// - `data.len()` is not a multiple of `dtype.itemsize()`
    /// - The resulting `nitems` is not a multiple of `block_size`
    #[allow(unused)]
    pub(crate) fn build_from_data(
        data: &[u8],
        dtype: Dtype,
        block_size: BlockSize,
        codec_params: &CodecParams,
    ) -> Result<Self> {
        let itemsize = dtype.itemsize();
        ensure!(itemsize > 0, InternalError, "itemsize must be > 0");
        ensure!(block_size > 0, InvalidArgument, "block_size must be > 0");
        ensure!(
            data.len().is_multiple_of(itemsize as usize),
            InvalidArgument,
            "data length must be a multiple of itemsize"
        );
        let nitems = data.len() / itemsize as usize;
        ensure!(
            nitems.is_multiple_of(block_size as usize),
            InvalidArgument,
            "nitems must be a multiple of block_size"
        );

        let b_size_bytes = block_size as usize * itemsize as usize;
        let context = Context::default();
        let encoder = context.encoder(codec_params, &dtype);
        let max_blk_cdata_len = encoder.encode_bound(b_size_bytes);

        let nblocks = nitems / block_size as usize;
        let mut block_data = Vec::<u8>::new();
        let mut blocks_loc = vec![BlockLocation::default(); nblocks];
        for (block_idx, plain_data) in data.chunks(b_size_bytes).enumerate() {
            debug_assert_eq!(plain_data.len(), b_size_bytes);
            let block_data_len = block_data.len();
            block_data.reserve(max_blk_cdata_len);
            #[allow(clippy::uninit_vec)]
            unsafe {
                block_data.set_len(block_data_len + max_blk_cdata_len)
            };
            let blk_buf = &mut block_data[block_data_len..];
            let blk_cdata_len = encoder.encode(plain_data, blk_buf)?;
            debug_assert!(blk_cdata_len <= max_blk_cdata_len);
            unsafe { block_data.set_len(block_data_len + blk_cdata_len) };
            blocks_loc[block_idx] = BlockLocation::new(block_data_len as u64, blk_cdata_len as u32);
        }

        BlockTable::new(
            block_data,
            blocks_loc,
            nblocks as u64,
            block_size,
            dtype,
            codec_params.clone(),
        )
    }
}

impl<S, ET> CompactBase<S, ET>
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

    pub(crate) fn as_view(&self) -> CompactBase<View<'_>, ET>
    where
        ET: ElementType,
    {
        CompactBase {
            cache_id: self.cache_id,
            blocks: self.blocks.as_ref(),
            shape: self.shape.clone(),
            element_type: PhantomData,
            spec: self.spec.clone(),
        }
    }

    pub(super) fn to_owned(&self) -> Result<CompactBase<Owned, ET>> {
        // A new cache id, as the clone's data may be written independently of the original
        let cache_id = ArrayCacheId::new();
        let mut spec = self.spec.clone();
        let dynamic = spec.dynamic_mut();
        dynamic.arrays_to_cache_potentially = None;
        dynamic.arrays_to_cache = None;
        dynamic.add_cache_id(cache_id);

        Ok(CompactBase {
            blocks: self.blocks.to_owned()?,
            shape: self.shape.clone(),
            element_type: PhantomData,
            spec,
            cache_id,
        })
    }

    #[inline]
    pub(crate) fn element_type_change<NewET: ElementType>(self) -> Result<CompactBase<S, NewET>>
    where
        ET: ElementType,
    {
        check_element_type::<NewET>(self.blocks.dtype())?;
        Ok(CompactBase {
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
        CompactView(CompactBase {
            blocks: base.blocks.clone(),
            shape: base.shape.clone(),
            element_type: PhantomData,
            spec: base.spec.clone(),
            cache_id: base.cache_id,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{BlockSize, BlockTable};
    use crate::codec::CodecParams;
    use crate::dtype::Dtyped;
    use crate::error::Result;
    use crate::storage::CompactParams;
    use crate::storage::compact::{BlockTableStorage, Owned};
    use crate::util::{AlignedBytes, cast_slice};
    use crate::{Array, Context, StorageBase};

    fn decode_block<S>(table: &BlockTable<S>, idx: usize, context: &mut Context) -> Vec<u8>
    where
        S: BlockTableStorage,
    {
        let block_bytes = table.block_size as usize * table.dtype().itemsize() as usize;
        let mut buf = vec![0u8; block_bytes];
        table.read_block(idx as u64, &mut buf, context).unwrap();
        buf
    }

    pub(crate) fn build_from_items<T>(
        items: &[T],
        block_size: BlockSize,
        codec_params: &CodecParams,
    ) -> Result<BlockTable<Owned>>
    where
        T: Dtyped,
    {
        BlockTable::build_from_data(
            unsafe { cast_slice::<T, u8>(items) },
            T::DTYPE,
            block_size,
            codec_params,
        )
    }

    #[test]
    fn build_single_block() {
        let items: Vec<u8> = (0u8..8).collect();
        let table = build_from_items(&items, 8, &CodecParams::default()).unwrap();
        assert_eq!(table.nblocks(), 1);
        assert_eq!(table.nitems, 8);
        let mut context = Context::default();
        assert_eq!(decode_block(&table, 0, &mut context), items);
    }

    #[test]
    fn build_multiple_blocks_exact_divisor() {
        let items: Vec<u8> = (0u8..12).collect();
        let table = build_from_items(&items, 4, &CodecParams::default()).unwrap();
        assert_eq!(table.nblocks(), 3);
        assert_eq!(table.nitems, 12);
        let mut context = Context::default();
        assert_eq!(decode_block(&table, 0, &mut context), items[0..4]);
        assert_eq!(decode_block(&table, 1, &mut context), items[4..8]);
        assert_eq!(decode_block(&table, 2, &mut context), items[8..12]);
    }

    #[test]
    fn build_multiple_blocks_non_divisible_panics() {
        // 10 items, block_size=4 -> not divisible, should panic
        let items: Vec<u8> = (0u8..10).collect();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            build_from_items(&items, 4, &CodecParams::default()).unwrap();
        }));
        assert!(result.is_err());
    }

    #[test]
    fn build_with_itemsize_greater_than_one() {
        let items: Vec<u32> = vec![10, 20, 30, 40];
        let table = build_from_items(&items, 2, &CodecParams::default()).unwrap();
        assert_eq!(table.nblocks(), 2);
        assert_eq!(table.nitems, 4);
        let mut context = Context::default();
        assert_eq!(decode_block(&table, 0, &mut context), unsafe {
            cast_slice::<u32, u8>(&items[0..2])
        });
        assert_eq!(decode_block(&table, 1, &mut context), unsafe {
            cast_slice::<u32, u8>(&items[2..4])
        });
    }

    #[test]
    fn to_owned_packs_the_blocks_in_order() {
        let items: Vec<u8> = (0..12).collect();
        let table = build_from_items(&items, 4, &CodecParams::default()).unwrap();

        // Lay the blocks out in reverse with a gap after each
        let mut data = Vec::new();
        let mut locs = vec![super::BlockLocation::default(); 3];
        for i in (0..3).rev() {
            let bytes = table.block_bytes(i).unwrap();
            locs[i as usize] = super::BlockLocation::new(data.len() as u64, bytes.len() as u32);
            data.extend_from_slice(bytes);
            data.extend_from_slice(&[0xAB; 5]);
        }
        let (dtype, params) = (table.dtype.clone(), table.codec_params.clone());
        let shuffled = BlockTable::<super::View<'_>>::new(&data, &locs, 3, 4, dtype, params);

        let owned = shuffled.unwrap().to_owned().unwrap();
        let mut context = Context::default();
        let mut offset = 0;
        for i in 0..3 {
            assert_eq!(owned.block_location(i).0, offset);
            offset += owned.block_location(i).1 as u64;
            let block = decode_block(&owned, i as usize, &mut context);
            assert_eq!(block, items[i as usize * 4..][..4]);
        }
        assert_eq!(owned.block_data.len() as u64, offset);
    }

    #[test]
    fn to_owned_out_of_bounds_block_is_an_error() {
        let table = build_from_items(&[0u8; 4], 4, &CodecParams::default()).unwrap();
        let locs = [super::BlockLocation::new(0, u32::MAX)];
        let (dtype, params) = (table.dtype.clone(), table.codec_params.clone());
        let data = table.block_data.as_ref();
        let bad = BlockTable::<super::View<'_>>::new(data, &locs, 1, 4, dtype, params);
        assert!(bad.unwrap().to_owned().is_err());
    }

    fn make_storage<T: Dtyped>(
        items: &[T],
        block_size: BlockSize,
        codec_params: &CodecParams,
    ) -> BlockTable<Owned> {
        BlockTable::build_from_data(
            unsafe { cast_slice::<T, u8>(items) },
            T::DTYPE,
            block_size,
            codec_params,
        )
        .unwrap()
    }

    fn read_block_items<T, S>(storage: &BlockTable<S>, idx: usize) -> Vec<T>
    where
        T: Dtyped,
        S: BlockTableStorage,
    {
        let context = Context::default();
        let block_bytes = storage.block_size as usize * storage.dtype().itemsize() as usize;
        let mut buf =
            AlignedBytes::with_capacity_exact(T::DTYPE.alignment().as_usize(), block_bytes);
        unsafe { buf.set_len(block_bytes) };
        storage.read_block(idx as u64, &mut buf, &context).unwrap();
        unsafe { cast_slice::<u8, T>(&buf) }.to_vec()
    }

    #[test]
    fn single_block_u8_round_trips() {
        let items: Vec<u8> = (0..8).collect();
        let s = make_storage(&items, 8, &CodecParams::default());
        assert_eq!(s.nitems, 8);
        assert_eq!(s.block_size, 8);
        assert_eq!(s.dtype(), &u8::DTYPE);
        assert_eq!(read_block_items::<u8, _>(&s, 0), items);
    }

    #[test]
    fn two_blocks_i32_round_trips() {
        let items: Vec<i32> = (0..8).collect();
        let s = make_storage(&items, 4, &CodecParams::default());
        assert_eq!(s.nitems, 8);
        assert_eq!(s.block_size, 4);
        assert_eq!(read_block_items::<i32, _>(&s, 0), items[..4]);
        assert_eq!(read_block_items::<i32, _>(&s, 1), items[4..]);
    }

    #[test]
    fn multiple_blocks_f32_round_trips() {
        let items: Vec<f32> = (0..12).map(|x| x as f32 * 0.5).collect();
        let s = make_storage(&items, 4, &CodecParams::default());
        assert_eq!(s.nitems, 12);
        assert_eq!(s.block_size, 4);
        for b in 0..3 {
            assert_eq!(read_block_items::<f32, _>(&s, b), items[b * 4..(b + 1) * 4]);
        }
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
        let variant = a.storage.downcast_variant_ref().unwrap();
        let view = Array::from_storage(variant.as_compact().unwrap());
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
}
