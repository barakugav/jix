use std::marker::PhantomData;
use std::sync::Arc;

use crate::codec::{Codec, Compressor, DecoderCodecConfig, Encoder, EncoderParams};
use crate::dtype::Dtype;
use crate::element_type::check_element_type;
use crate::error::{Result, ensure, error};
use crate::util::{SendSyncPtr, Unaligned};
use crate::{ElementType, ReadContext};

const _: () = const {
    assert!(
        cfg!(target_endian = "little"),
        "Only little-endian is supported"
    );
};

/// Size of a block along one dimension.
pub type BlockSize = u32;

/// Location of one block within the compressed data buffer: its compressed bytes are the `len`
/// bytes starting at `offset`. Block lengths always fit in `u32`. The fields have alignment 1, so
/// the struct has no padding (12 bytes) and a memory-mapped archive can be read in place at any
/// file offset.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct BlockLocation {
    /// Byte offset into the data buffer where the block's compressed data begins.
    offset: Unaligned<u64>,
    /// Byte length of the block's compressed data.
    len: Unaligned<u32>,
}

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
const _: () = assert!(size_of::<BlockLocation>() == 12 && align_of::<BlockLocation>() == 1);
impl BlockLocation {
    #[inline]
    pub(crate) fn new(offset: u64, len: u32) -> Self {
        Self {
            offset: Unaligned::new(offset),
            len: Unaligned::new(len),
        }
    }
    #[inline(always)]
    pub(crate) fn offset(&self) -> u64 {
        self.offset.get()
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> u32 {
        self.len.get()
    }
}

/// Compressed 1D storage of typed items, divided into independently-encoded fixed-size blocks.
///
/// Items are stored as a flat sequence of `nitems` elements of type `dtype`. The sequence is
/// split into blocks of `block_size` items each; every block is compressed independently using
/// the codec pipeline described by `decoder_config`. All blocks are full - `nitems` must be an
/// exact multiple of `block_size`.
///
/// The compressed bytes of all blocks live in a single byte buffer (`block_data`), in any order.
/// A parallel array of [`BlockLocation`] entries (`blocks_loc`) gives O(1) random access: block
/// `i` occupies `blocks_loc[i].len` bytes of `block_data` starting at `blocks_loc[i].offset`.
///
/// # Storage backends
///
/// The generic parameter `S: `[`BlockTableStorage`] determines how `block_data` and `blocks_loc`
/// are held in memory:
/// - [`Owned`] - heap-allocated; produced by [`OwnedBlockTableBuilder`] or
///   [`Self::build_from_data`].
/// - [`View<'a>`] - borrowed slice; zero-copy view into an existing byte buffer.
/// - [`Mmap`] - memory-mapped file; data is read from disk on demand by the OS.
///
/// # Invariants
///
/// - `block_size > 0`
/// - `nitems % block_size == 0`
/// - `blocks_loc.len() == nblocks`
pub(crate) struct BlockTable<S, ET>
where
    S: BlockTableStorage,
{
    pub(crate) block_data: S::Data<u8>,
    pub(crate) blocks_loc: S::Data<BlockLocation>,

    pub(crate) nitems: u64,
    element_type: PhantomData<ET>,

    /// The number of items (not bytes) in each block. All blocks are full (nitems is divisible by
    /// block_size).
    pub(crate) block_size: BlockSize,

    decoder_config: DecoderCodecConfig,
}
impl<S, ET> BlockTable<S, ET>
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
    /// - `decoder_config` - codec and dtype configuration used when decoding blocks.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArgument` if `block_size == 0`, and an error if `decoder_config.dtype` does
    /// not match `ET`.
    pub(crate) fn new(
        block_data: S::Data<u8>,
        blocks_loc: S::Data<BlockLocation>,
        nblocks: u64,
        block_size: BlockSize,
        decoder_config: DecoderCodecConfig,
    ) -> Result<Self>
    where
        ET: ElementType,
    {
        ensure!(block_size > 0, InvalidArgument, "block_size must be > 0");
        let nitems = nblocks * block_size as u64;
        debug_assert_eq!(blocks_loc.as_ref().len() as u64, nblocks);
        check_element_type::<ET>(&decoder_config.dtype)?;
        Ok(Self {
            block_data,
            blocks_loc,
            nitems,
            element_type: PhantomData,
            block_size,
            decoder_config,
        })
    }

    /// Get the dtype of items in this storage.
    #[inline(always)]
    pub(crate) fn dtype(&self) -> &Dtype {
        &self.decoder_config.dtype
    }

    /// Get the number of blocks in this storage.
    #[inline(always)]
    pub(crate) fn nblocks(&self) -> u64 {
        self.nitems / self.block_size as u64
    }

    /// Byte offset and length of block `block_idx`'s compressed data within `block_data`.
    #[inline(always)]
    pub(crate) fn block_location(&self, block_idx: u64) -> (u64, BlockSize) {
        let loc = &self.blocks_loc.as_ref()[block_idx as usize];
        (loc.offset(), loc.len())
    }

    /// Compressed bytes of block `block_idx`
    #[inline]
    pub(crate) fn block_bytes(&self, block_idx: u64) -> Result<&[u8]> {
        let (offset, len) = self.block_location(block_idx);
        let offset = usize::try_from(offset).ok();
        let bytes =
            offset.and_then(|offset| self.block_data.as_ref().get(offset..)?.get(..len as usize));
        bytes.ok_or_else(|| {
            error!(
                InvalidArchive,
                "Block {block_idx} is out of the data bounds"
            )
        })
    }

    /// Decompress one block into `buf`.
    ///
    /// # Arguments
    ///
    /// - `block_idx` - zero-based block index in `0..(nitems / block_size)`.
    ///   **Panics** if out of range.
    /// - `buf` - destination buffer. Must be exactly `block_size * dtype.itemsize()` bytes.
    /// - `context` - read context carrying reusable buffers and decoder state.
    ///
    /// # Errors
    ///
    /// Returns `InvalidBufferSize` if `buf` has the wrong length, and `InvalidArchive` if the
    /// block lies outside `block_data`. Propagates any codec error.
    #[inline]
    pub(crate) fn read_block(
        &self,
        block_idx: u64,
        buf: &mut [u8],
        context: &ReadContext,
    ) -> Result<()>
    where
        ET: ElementType,
    {
        let b_size_bytes = self.block_size as usize * self.dtype().itemsize() as usize;
        ensure!(
            buf.len() == b_size_bytes,
            InvalidBufferSize,
            "Buffer size does not match block size: got {}, expected {b_size_bytes}",
            buf.len()
        );

        let block_data = self.block_bytes(block_idx)?;
        let decoder = context.decoder(&self.decoder_config);
        decoder.decode(block_data, buf)
    }

    pub(crate) fn as_ref(&self) -> BlockTable<View<'_>, ET>
    where
        ET: ElementType,
    {
        BlockTable {
            block_data: self.block_data.as_ref(),
            blocks_loc: self.blocks_loc.as_ref(),
            nitems: self.nitems,
            element_type: PhantomData,
            block_size: self.block_size,
            decoder_config: self.decoder_config.clone(),
        }
    }

    pub(crate) fn to_owned(&self) -> Result<BlockTable<Owned, ET>> {
        let nblocks = self.nblocks();
        let data_len = (0..nblocks)
            .filter_map(|i| {
                let x = self.block_bytes(i).ok();
                Some(x?.len() as u64)
            })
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
            element_type: PhantomData,
            block_size: self.block_size,
            decoder_config: self.decoder_config.clone(),
        })
    }

    #[inline(always)]
    pub(crate) fn decoder_config(&self) -> &DecoderCodecConfig {
        &self.decoder_config
    }

    #[inline]
    pub(crate) fn element_type_change<NewET: ElementType>(self) -> Result<BlockTable<S, NewET>>
    where
        ET: ElementType,
    {
        check_element_type::<NewET>(self.dtype())?;
        Ok(BlockTable {
            block_data: self.block_data,
            blocks_loc: self.blocks_loc,
            nitems: self.nitems,
            element_type: PhantomData,
            block_size: self.block_size,
            decoder_config: self.decoder_config,
        })
    }
}

impl<ET> Clone for BlockTable<Owned, ET> {
    fn clone(&self) -> Self {
        self.to_owned().expect("Failed to clone blocks")
    }
}
impl<ET> Clone for BlockTable<View<'_>, ET> {
    fn clone(&self) -> Self {
        BlockTable {
            block_data: self.block_data,
            blocks_loc: self.blocks_loc,
            nitems: self.nitems,
            element_type: PhantomData,
            block_size: self.block_size,
            decoder_config: self.decoder_config.clone(),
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
    decoder_config: DecoderCodecConfig,
    nblocks: u64,
}

impl OwnedBlockTableBuilder {
    pub(crate) fn start(
        nblocks: u64,
        block_size: BlockSize,
        decoder_config: DecoderCodecConfig,
    ) -> Result<Self> {
        Ok(Self {
            block_data: Vec::new(),
            blocks_loc: BlockLocation::alloc_table(nblocks)?,
            block_size,
            decoder_config,
            nblocks,
        })
    }

    pub(crate) unsafe fn into_table<ET>(self) -> Result<BlockTable<Owned, ET>>
    where
        ET: ElementType,
    {
        BlockTable::new(
            self.block_data,
            self.blocks_loc,
            self.nblocks,
            self.block_size,
            self.decoder_config,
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

impl<ET> BlockTable<Owned, ET> {
    /// Build a `BlockTable` by encoding raw item bytes in one shot.
    ///
    /// Splits `data` into blocks of `block_size * dtype.itemsize()` bytes and compresses each with
    /// `encoder_params`. This is the single-call alternative to the incremental
    /// [`OwnedBlockTableBuilder`].
    ///
    /// # Arguments
    ///
    /// - `data` - contiguous raw (uncompressed) item bytes.
    /// - `dtype` - element type of the stored items.
    /// - `block_size` - number of items per block (must be `> 0`).
    /// - `encoder_params` - codec pipeline (filters + compressor) applied to each block.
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
        encoder_params: &EncoderParams,
    ) -> Result<Self>
    where
        ET: ElementType,
    {
        let itemsize = dtype.itemsize();
        ensure!(itemsize > 0, InvalidArgument, "itemsize must be > 0");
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
        let mut encoder = Encoder::new(encoder_params, dtype.clone())?;
        let max_blk_cdata_len = encoder.encode_bound(b_size_bytes);

        let nblocks = nitems / block_size as usize;
        let mut block_data = Vec::<u8>::new();
        let mut blocks_loc = vec![BlockLocation::default(); nblocks];
        for (block_idx, plain_data) in data.chunks(b_size_bytes).enumerate() {
            ensure!(
                plain_data.len() == b_size_bytes,
                InvalidArgument,
                "Block data size does not match block size: got {}, expected {b_size_bytes}",
                plain_data.len()
            );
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

        let decoder_config = DecoderCodecConfig {
            codec: match &encoder.compressor {
                Compressor::Zstd(_) => Codec::Zstd,
            },
            filters: encoder.filters.clone(),
            dtype: dtype.clone(),
        };
        BlockTable::new(
            block_data,
            blocks_loc,
            nblocks as u64,
            block_size,
            decoder_config,
        )
    }
}

/// Abstraction over the backing storage of a [`BlockTable`]'s arrays (`block_data`, `blocks_loc`).
///
/// The associated type `Data<T>` determines how a typed array is held in memory:
/// - [`Owned`] - heap-allocated `Vec<T>`; owns its data.
/// - [`View<'a>`] - a borrowed slice `&'a [T]`; zero-copy view into existing memory.
/// - [`Mmap`] - memory-mapped file via [`MmapData<T>`]; the `Arc<Mmap>` keeps the mapping
///   alive for as long as any `BlockTable<Mmap>` referencing it exists.
pub(crate) trait BlockTableStorage {
    type Data<T: 'static>: AsRef<[T]>;
}

pub(crate) struct Owned(pub(crate) PhantomData<()>);
pub(crate) struct View<'a>(pub(crate) PhantomData<&'a ()>);
pub(crate) struct Mmap {
    pub(crate) mmap: Arc<memmap2::Mmap>,
    pub(crate) base_offset: u64,
}
impl BlockTableStorage for Owned {
    type Data<T: 'static> = Vec<T>;
}
impl<'a> BlockTableStorage for View<'a> {
    type Data<T: 'static> = &'a [T];
}
/// The `BlockTableStorage::Data<T>` type for memory-mapped storage.
///
/// Pairs an `Arc<Mmap>` - which keeps the memory mapping alive - with a raw pointer and
/// length describing the typed slice within it. The pointer is derived directly from the
/// mapped region, so no allocation or copy takes place when reading.
pub(crate) struct MmapData<T: 'static> {
    #[allow(unused)]
    pub(crate) mmap: Arc<memmap2::Mmap>,
    pub(crate) data: (SendSyncPtr<T>, usize),
}
impl<T: 'static> AsRef<[T]> for MmapData<T> {
    #[inline(always)]
    fn as_ref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.data.0.as_ptr(), self.data.1) }
    }
}
impl BlockTableStorage for Mmap {
    type Data<T: 'static> = MmapData<T>;
}

#[cfg(test)]
mod tests {
    use super::{BlockSize, BlockTable};
    use crate::ReadContext;
    use crate::codec::EncoderParams;
    use crate::dtype::Dtyped;
    use crate::error::Result;
    use crate::storage::ElementType;
    use crate::storage::block::{BlockTableStorage, Owned};
    use crate::util::{AlignedBytes, cast_slice};

    fn decode_block<S, ET>(
        table: &BlockTable<S, ET>,
        idx: usize,
        context: &mut ReadContext,
    ) -> Vec<u8>
    where
        S: BlockTableStorage,
        ET: ElementType,
    {
        let block_bytes = table.block_size as usize * table.dtype().itemsize() as usize;
        let mut buf = vec![0u8; block_bytes];
        table.read_block(idx as u64, &mut buf, context).unwrap();
        buf
    }

    fn build_from_items<T>(
        items: &[T],
        block_size: BlockSize,
        encoder_params: &EncoderParams,
    ) -> Result<BlockTable<Owned, T>>
    where
        T: Dtyped,
    {
        BlockTable::build_from_data(
            unsafe { cast_slice::<T, u8>(items) },
            T::DTYPE,
            block_size,
            encoder_params,
        )
    }

    #[test]
    fn build_single_block() {
        let items: Vec<u8> = (0u8..8).collect();
        let table = build_from_items(&items, 8, &EncoderParams::default()).unwrap();
        assert_eq!(table.nblocks(), 1);
        assert_eq!(table.nitems, 8);
        let mut context = ReadContext::default();
        assert_eq!(decode_block(&table, 0, &mut context), items);
    }

    #[test]
    fn build_multiple_blocks_exact_divisor() {
        let items: Vec<u8> = (0u8..12).collect();
        let table = build_from_items(&items, 4, &EncoderParams::default()).unwrap();
        assert_eq!(table.nblocks(), 3);
        assert_eq!(table.nitems, 12);
        let mut context = ReadContext::default();
        assert_eq!(decode_block(&table, 0, &mut context), items[0..4]);
        assert_eq!(decode_block(&table, 1, &mut context), items[4..8]);
        assert_eq!(decode_block(&table, 2, &mut context), items[8..12]);
    }

    #[test]
    fn build_multiple_blocks_non_divisible_panics() {
        // 10 items, block_size=4 -> not divisible, should panic
        let items: Vec<u8> = (0u8..10).collect();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            build_from_items(&items, 4, &EncoderParams::default()).unwrap();
        }));
        assert!(result.is_err());
    }

    #[test]
    fn build_with_itemsize_greater_than_one() {
        let items: Vec<u32> = vec![10, 20, 30, 40];
        let table = build_from_items(&items, 2, &EncoderParams::default()).unwrap();
        assert_eq!(table.nblocks(), 2);
        assert_eq!(table.nitems, 4);
        let mut context = ReadContext::default();
        assert_eq!(decode_block(&table, 0, &mut context), unsafe {
            cast_slice::<u32, u8>(&items[0..2])
        });
        assert_eq!(decode_block(&table, 1, &mut context), unsafe {
            cast_slice::<u32, u8>(&items[2..4])
        });
    }

    #[test]
    fn out_of_bounds_block_location_is_an_error() {
        let table = build_from_items(&[0u8; 4], 4, &EncoderParams::default()).unwrap();
        let locs = [super::BlockLocation::new(0, u32::MAX)];
        let config = table.decoder_config.clone();
        let bad =
            BlockTable::<super::View<'_>, u8>::new(table.block_data.as_ref(), &locs, 1, 4, config);
        let bad = bad.unwrap();
        assert!(bad.block_bytes(0).is_err());
        let mut buf = [0u8; 4];
        assert!(
            bad.read_block(0, &mut buf, &ReadContext::default())
                .is_err()
        );
    }

    #[test]
    fn to_owned_packs_the_blocks_in_order() {
        let items: Vec<u8> = (0..12).collect();
        let table = build_from_items(&items, 4, &EncoderParams::default()).unwrap();

        // Lay the blocks out in reverse with a gap after each
        let mut data = Vec::new();
        let mut locs = vec![super::BlockLocation::default(); 3];
        for i in (0..3).rev() {
            let bytes = table.block_bytes(i).unwrap();
            locs[i as usize] = super::BlockLocation::new(data.len() as u64, bytes.len() as u32);
            data.extend_from_slice(bytes);
            data.extend_from_slice(&[0xAB; 5]);
        }
        let config = table.decoder_config.clone();
        let shuffled = BlockTable::<super::View<'_>, u8>::new(&data, &locs, 3, 4, config);

        let owned = shuffled.unwrap().to_owned().unwrap();
        let mut context = ReadContext::default();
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
        let table = build_from_items(&[0u8; 4], 4, &EncoderParams::default()).unwrap();
        let locs = [super::BlockLocation::new(0, u32::MAX)];
        let config = table.decoder_config.clone();
        let bad =
            BlockTable::<super::View<'_>, u8>::new(table.block_data.as_ref(), &locs, 1, 4, config);
        assert!(bad.unwrap().to_owned().is_err());
    }

    fn make_storage<T: Dtyped>(
        items: &[T],
        block_size: BlockSize,
        encoder_params: &EncoderParams,
    ) -> BlockTable<Owned, T> {
        BlockTable::build_from_data(
            unsafe { cast_slice::<T, u8>(items) },
            T::DTYPE,
            block_size,
            encoder_params,
        )
        .unwrap()
    }

    fn read_block_items<T, S>(storage: &BlockTable<S, T>, idx: usize) -> Vec<T>
    where
        T: Dtyped,
        S: BlockTableStorage,
    {
        let context = ReadContext::default();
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
        let s = make_storage(&items, 8, &EncoderParams::default());
        assert_eq!(s.nitems, 8);
        assert_eq!(s.block_size, 8);
        assert_eq!(s.dtype(), &u8::DTYPE);
        assert_eq!(read_block_items::<u8, _>(&s, 0), items);
    }

    #[test]
    fn two_blocks_i32_round_trips() {
        let items: Vec<i32> = (0..8).collect();
        let s = make_storage(&items, 4, &EncoderParams::default());
        assert_eq!(s.nitems, 8);
        assert_eq!(s.block_size, 4);
        assert_eq!(read_block_items::<i32, _>(&s, 0), items[..4]);
        assert_eq!(read_block_items::<i32, _>(&s, 1), items[4..]);
    }

    #[test]
    fn multiple_blocks_f32_round_trips() {
        let items: Vec<f32> = (0..12).map(|x| x as f32 * 0.5).collect();
        let s = make_storage(&items, 4, &EncoderParams::default());
        assert_eq!(s.nitems, 12);
        assert_eq!(s.block_size, 4);
        for b in 0..3 {
            assert_eq!(read_block_items::<f32, _>(&s, b), items[b * 4..(b + 1) * 4]);
        }
    }

    #[test]
    fn buffer_too_small_returns_error() {
        let items: Vec<u8> = (0..4).collect();
        let s = make_storage(&items, 4, &EncoderParams::default());
        let mut buf = vec![0u8; 3]; // one byte short
        let context = ReadContext::default();
        assert!(s.read_block(0, &mut buf, &context).is_err());
    }
}
