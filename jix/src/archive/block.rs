use std::io::{Read, Seek, SeekFrom, Write};
use std::mem::MaybeUninit;
use std::num::NonZero;

use crate::archive::common::{ArchiveReader, ArchiveWriter, Section, map_read_error};
use crate::archive::schema;
use crate::codec::{Codec, CodecParams, Filter, MAX_FILTERS, filters2unsafecopy};
use crate::dtype::{DTYPE_NESTING_MAX, Dtype};
use crate::error::{Error, Result, bail, ensure, error};
use crate::storage::ArchiveValidation;
use crate::storage::compact::{
    BlockLocation, BlockSize, BlockTable, BlockTableBuilder, BlockTableStorage, Mmap, MmapData,
    Owned,
};
use crate::util::arrayvec::ArrayVec;
use crate::util::{
    DimPermutation, SendSync, cast_slice, cast_slice_mut, value_as_bytes, value_from_io,
};

/// Extension of [`BlockTableStorage`] that can populate its `Data<T>` arrays from an archive.
///
/// [`BlockTable::read_content`] calls `read_section` twice - once for `block_data` (`T = u8`)
/// and once for `blocks_loc` (`T = BlockLocation`) - delegating all I/O and lifetime management to
/// the storage-specific implementation:
///
/// - [`Owned`] - reads the section bytes into a freshly allocated `Vec<T>`.
/// - [`Mmap`] - returns a zero-copy [`MmapData<T>`] pointer into the already-mapped region.
pub(crate) trait BlockTableStorageRead: BlockTableStorage {
    /// Read one archive section into a typed array appropriate for this storage backend.
    ///
    /// # Arguments
    ///
    /// - `reader` - the open archive reader.
    /// - `section` - byte offset and length of the section within the archive.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArchive` if the section is out of bounds, its size is not a multiple of
    /// `size_of::<T>()`, or the data pointer is not properly aligned (mmap only). Propagates I/O
    /// errors.
    fn read_section<T, R>(
        &self,
        reader: &mut ArchiveReader<R>,
        section: Section,
    ) -> Result<Self::Data<T>>
    where
        T: Copy + 'static,
        R: Read + Seek;
}

impl<S> BlockTable<S>
where
    S: BlockTableStorage,
{
    /// Write this `BlockTable`'s content into an already-opened [`ArchiveWriter`].
    ///
    /// Feeds a [`BlockArchiveWriter`] each block's compressed bytes, sliced from
    /// `self.block_data` without re-compression.
    pub(crate) fn write_content<W>(&self, writer: &mut ArchiveWriter<W>) -> Result<()>
    where
        W: Write + Seek,
    {
        assert!(self.nitems.is_multiple_of(self.block_size as u64));
        let nblocks = self.nitems / self.block_size as u64;

        let mut block_writer = BlockArchiveWriter::start(
            writer,
            nblocks,
            self.block_size,
            self.dtype(),
            self.codec_params(),
        )?;
        for block_index in 0..nblocks {
            block_writer.write_compressed_block(block_index, self.block_bytes(block_index)?)?;
        }
        block_writer.finalize()
    }
}

/// Stateful writer that serializes a block table's content into an already-opened
/// [`ArchiveWriter`], owning all the section-offset bookkeeping.
///
/// The caller drives an explicit loop: [`start`](Self::start) writes the header and TOC
/// placeholder and positions the stream at the data section; then for each block the caller calls
/// [`write_compressed_block`](Self::write_compressed_block); finally [`finalize`](Self::finalize)
/// closes it out.
///
/// # Wire layout (within the writer's section)
///
/// ```text
/// [ protobuf BlockTableHeader ]
/// [ TOC placeholder: 2 * Section (overwritten by finalize) ]
/// [ blocks_loc:    nblocks * BlockLocation ]
/// [ block_data:    concatenated compressed block bytes ]
/// ```
pub(crate) struct BlockArchiveWriter<'w, W> {
    writer: &'w mut ArchiveWriter<W>,
    /// Absolute offset of the TOC placeholder, overwritten by `finalize`.
    toc_offset: u64,
    /// Absolute offset where the `blocks_loc` section begins.
    blocks_loc_offset: u64,
    /// Absolute offset where the `block_data` section begins.
    block_data_offset: u64,
    /// Block locations indexed by logical block index. Written to the locations section in
    /// `finalize`, since blocks may arrive out of order.
    blocks_loc: Vec<BlockLocation>,
    /// Total bytes of compressed block data written so far (the running data-section offset).
    block_data_total_len: u64,
}

impl<'w, W> BlockArchiveWriter<'w, W>
where
    W: Write + Seek,
{
    /// Write the header and TOC placeholder, reserve the `blocks_loc` section, and seek to
    /// `block_data_offset`, ready for the block loop.
    pub(crate) fn start(
        writer: &'w mut ArchiveWriter<W>,
        nblocks: u64,
        block_size: BlockSize,
        dtype: &Dtype,
        codec_params: &CodecParams,
    ) -> Result<Self> {
        let blocks_loc = BlockLocation::alloc_table(nblocks)?;
        let nitems = nblocks * block_size as u64;
        ensure!(
            dtype.nesting_depth() <= DTYPE_NESTING_MAX,
            InvalidArgument,
            "struct dtype is nested more than the maximum {DTYPE_NESTING_MAX} levels"
        );

        // Write header
        let header = schema::BlockTableHeader {
            dtype: Some(dtype.to_proto()),
            nitems,
            block_size: block_size as u64,
            codec: Some(schema::Codec {
                kind: Some(match codec_params.codec {
                    Codec::Zstd => schema::codec::Kind::Zstd(schema::ZstdCodec {
                        level: codec_params.level as i32,
                        split_byte_planes: codec_params.split_byte_planes,
                    }),
                }),
            }),
            filters: codec_params
                .filters
                .iter()
                .map(|f| schema::Filter {
                    kind: Some(match f {
                        Filter::ByteShuffle => schema::filter::Kind::ByteShuffle(()),
                        Filter::BitShuffle => schema::filter::Kind::BitShuffle(()),
                        Filter::Delta { dim } => schema::filter::Kind::Delta(schema::DeltaFilter {
                            dim: *dim as u32,
                            kind: schema::delta_filter::Kind::Unsigned as i32,
                        }),
                        Filter::DimPermute { dims } => {
                            schema::filter::Kind::Rearrange(schema::RearrangeFilter {
                                permute: dims.iter().map(|d| d as u32).collect(),
                                ..Default::default()
                            })
                        }
                    }),
                })
                .collect(),
            body_description: Some(schema::block_table_header::BodyDescription::ContiguousV1(())),
        };
        writer.write_message(&header).map_err(Error::io)?;

        // Write table of contents (placeholder for now, overwritten by finalize)
        let table_of_contents = [Section::default(); 2];
        let toc_offset = writer.stream_position().map_err(Error::io)?;
        writer
            .write_all(unsafe { value_as_bytes(&table_of_contents) })
            .map_err(Error::io)?;

        let blocks_loc_offset = writer.stream_position().map_err(Error::io)?;
        let block_data_offset =
            blocks_loc_offset.checked_add(nblocks * size_of::<BlockLocation>() as u64);
        ensure!(
            writer.base_offset <= toc_offset
                && toc_offset <= blocks_loc_offset
                && block_data_offset.is_some_and(|o| o <= i64::MAX as u64),
            InvalidArgument,
            "unexpected stream positions {toc_offset} and {blocks_loc_offset}, an archive must end before i64::MAX"
        );
        let block_data_offset = block_data_offset.unwrap();

        // Seek to data section; the loop writes there without seeking.
        writer
            .seek(SeekFrom::Start(block_data_offset))
            .map_err(Error::io)?;

        Ok(Self {
            writer,
            toc_offset,
            blocks_loc_offset,
            block_data_offset,
            blocks_loc,
            block_data_total_len: 0,
        })
    }
}

impl<'w, W> BlockTableBuilder for BlockArchiveWriter<'w, W>
where
    W: Write + Seek,
{
    type Output = ();

    /// Append `compressed` to the data section (no seek) and record its `(offset, len)` at index
    /// `block_index`, with the offset relative to the data section start. The locations are
    /// buffered in memory and written out in [`finalize`](Self::finalize).
    fn write_compressed_block(&mut self, block_index: u64, compressed: &[u8]) -> Result<()> {
        let offset = self.block_data_total_len;
        self.writer.write_all(compressed).map_err(Error::io)?;
        self.block_data_total_len += compressed.len() as u64;

        self.blocks_loc[block_index as usize] = BlockLocation::new(offset, compressed.len() as u32);
        Ok(())
    }

    /// Write the accumulated locations section, overwrite the placeholder TOC with the real section
    /// positions/sizes, then restore the stream to the end of the data section. Fails with
    /// `InvalidArgument` if the writer is in append mode.
    fn finalize(self) -> Result<()> {
        // The block data was written sequentially; now persist the full locations section.
        self.writer
            .seek(SeekFrom::Start(self.blocks_loc_offset))
            .map_err(Error::io)?;
        self.writer
            .write_all(unsafe { cast_slice::<BlockLocation, u8>(self.blocks_loc.as_slice()) })
            .map_err(Error::io)?;

        let table_of_contents = [
            Section {
                offset: self.blocks_loc_offset as i64 - self.writer.base_offset as i64,
                size: self.blocks_loc.len() as u64 * size_of::<BlockLocation>() as u64,
            },
            Section {
                offset: self.block_data_offset as i64 - self.writer.base_offset as i64,
                size: self.block_data_total_len,
            },
        ];
        self.writer
            .seek(SeekFrom::Start(self.toc_offset))
            .map_err(Error::io)?;
        self.writer
            .write_all(unsafe { value_as_bytes(&table_of_contents) })
            .map_err(Error::io)?;
        self.writer.flush().map_err(Error::io)?;
        ensure!(
            // An append-mode writer ignores the seeks above and writes at the end instead
            self.writer.stream_position().map_err(Error::io)?
                == self.toc_offset + size_of_val(&table_of_contents) as u64,
            InvalidArgument,
            "the writer did not write at the position it seeked to, is it in append mode?"
        );
        self.writer
            .seek(SeekFrom::Start(
                self.block_data_offset + self.block_data_total_len,
            ))
            .map_err(Error::io)?;
        Ok(())
    }
}

impl<S> BlockTable<S>
where
    S: BlockTableStorage,
{
    /// Deserialize a `BlockTable` from an already-opened [`ArchiveReader`].
    ///
    /// Reads the protobuf `BlockTableHeader` and the TOC, then dispatches to
    /// `storage.read_section()` for the block-data and block-locations sections: [`Owned`] copies
    /// them into heap `Vec`s; [`Mmap`] returns zero-copy pointers into the mapping.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArchive` if the header is malformed (missing or unknown codec, filter, body
    /// description or dtype, too many filters, bad `block_size` or `nitems`), if a section is out
    /// of bounds, not a multiple of its item size or does not match the block count, or, with
    /// [`ArchiveValidation::Strict`], if a block location is out of bounds. Propagates I/O errors
    /// from `reader` and errors from [`BlockTable::new`].
    pub(crate) fn read_content<R>(
        reader: &mut ArchiveReader<R>,
        storage: S,
        validation: ArchiveValidation,
    ) -> Result<Self>
    where
        R: Read + Seek,
        S: BlockTableStorageRead,
    {
        let header = reader.read_message::<schema::BlockTableHeader>()?;
        let codec = header
            .codec
            .and_then(|c| c.kind)
            .ok_or_else(|| error!(InvalidArchive, "unknown or missing codec in header"))?;
        let (codec, level, split_byte_planes) = match codec {
            schema::codec::Kind::Zstd(zstd) => {
                let level = NonZero::new(zstd.level).map(NonZero::get);
                (Codec::Zstd, level, zstd.split_byte_planes)
            }
        };
        let level = level
            .map(|level| {
                i8::try_from(level).map_err(|_| {
                    error!(InvalidArchive, "compression level {level} is out of range")
                })
            })
            .transpose()?;
        ensure!(
            header.filters.len() <= MAX_FILTERS,
            InvalidArchive,
            "too many filters in header"
        );
        let filters = header
            .filters
            .iter()
            .map(|f| {
                Ok(Some(match &f.kind {
                    Some(schema::filter::Kind::ByteShuffle(())) => Filter::ByteShuffle,
                    Some(schema::filter::Kind::BitShuffle(())) => Filter::BitShuffle,
                    Some(schema::filter::Kind::Delta(f)) => {
                        ensure!(
                            f.kind() == schema::delta_filter::Kind::Unsigned,
                            InvalidArchive,
                            "unsupported delta filter kind"
                        );
                        Filter::Delta {
                            dim: u8::try_from(f.dim).map_err(|_| {
                                error!(InvalidArchive, "delta filter dim {} is too large", f.dim)
                            })?,
                        }
                    }
                    Some(schema::filter::Kind::Rearrange(f)) => {
                        ensure!(
                            f.split_counts.is_empty()
                                && f.split_sizes.is_empty()
                                && f.merge_counts.is_empty(),
                            InvalidArchive,
                            "only a permute is supported of the rearrange filters"
                        );
                        if f.permute.is_empty() {
                            return Ok(None); // An empty permute leaves the block as is
                        }
                        let dims =
                            DimPermutation::try_from_iter(f.permute.iter().map(|&d| d as usize));
                        Filter::DimPermute {
                            dims: dims.ok_or_else(|| {
                                error!(InvalidArchive, "invalid permute filter {:?}", f.permute)
                            })?,
                        }
                    }
                    None => {
                        bail!(InvalidArchive, "unknown filter in header");
                    }
                }))
            })
            .filter_map(Result::transpose)
            .collect::<Result<ArrayVec<_, MAX_FILTERS>>>()?;

        // Read body data sections
        let (block_data, blocks_loc) = match header.body_description {
            Some(schema::block_table_header::BodyDescription::ContiguousV1(())) => {
                let [blocks_loc_section, block_data_section] = unsafe {
                    value_from_io::<[Section; 2]>(reader.reader_mut()).map_err(map_read_error)?
                };

                let block_data = storage.read_section(reader, block_data_section)?;
                let blocks_loc =
                    storage.read_section::<BlockLocation, _>(reader, blocks_loc_section)?;

                // Leave the reader at the end of the archive
                let end_offset = [blocks_loc_section, block_data_section]
                    .map(|s| s.offset.saturating_add_unsigned(s.size))
                    .into_iter()
                    .max()
                    .unwrap();
                reader
                    .seek_relative_to_base(end_offset)
                    .map_err(Error::io)?;

                (block_data, blocks_loc)
            }
            None => bail!(
                InvalidArchive,
                "missing or unknown body description in header"
            ),
        };

        let block_size = BlockSize::try_from(header.block_size)
            .ok()
            .filter(|&b| b > 0)
            .ok_or_else(|| error!(InvalidArchive, "invalid block_size {}", header.block_size))?;
        ensure!(
            header.nitems.is_multiple_of(block_size as u64),
            InvalidArchive,
            "nitems {} is not a multiple of block_size {block_size}",
            header.nitems
        );
        let nblocks = header.nitems / block_size as u64;
        ensure!(
            blocks_loc.as_ref().len() as u64 == nblocks,
            InvalidArchive,
            "block locations length {} does not match {nblocks} blocks",
            blocks_loc.as_ref().len()
        );

        // validation checks
        let check_block_locations = match validation {
            ArchiveValidation::Minimal => false,
            ArchiveValidation::Strict => true,
        };
        if check_block_locations {
            let data_len = block_data.as_ref().len() as u64;
            let blocks_loc = blocks_loc.as_ref();
            // Each block's (offset, len) location must lie within the data section. Blocks may be
            // stored in any order, so there is no cross-block ordering to check.
            let valid = blocks_loc.iter().all(|loc| {
                let (offset, len) = (loc.offset(), loc.len() as u64);
                offset <= data_len && len <= data_len - offset
            });
            ensure!(
                valid,
                InvalidArchive,
                "invalid block location: an (offset, len) pair is out of bounds"
            );
            // Blocks should not overlap, so their lengths add up to at most the data section length
            let blocks_len_total = blocks_loc
                .iter()
                .fold(0u64, |total, loc| total.saturating_add(loc.len() as u64));
            ensure!(
                blocks_len_total <= data_len,
                InvalidArchive,
                "invalid block locations: their lengths add up to {blocks_len_total} bytes, more \
                 than the {data_len} bytes of block data section"
            );
        }

        let dtype = header
            .dtype
            .as_ref()
            .ok_or_else(|| error!(InvalidArchive, "missing dtype in header"))
            .and_then(Dtype::from_proto)?;
        let codec_params = CodecParams {
            level: level.unwrap_or(CodecParams::default_level(&codec)),
            codec,
            filters: filters2unsafecopy(filters),
            split_byte_planes,
        };

        Self::new(
            block_data,
            blocks_loc,
            nblocks,
            block_size,
            dtype,
            codec_params,
        )
    }
}

impl BlockTableStorageRead for Owned {
    /// Read `section` into a heap-allocated `Vec<T>`.
    ///
    /// Reads the raw bytes from `reader` into a zeroed buffer, then converts the
    /// `Vec<MaybeUninit<T>>` to `Vec<T>` in place.
    fn read_section<T, R>(
        &self,
        reader: &mut ArchiveReader<R>,
        section: Section,
    ) -> Result<Self::Data<T>>
    where
        T: Copy + 'static,
        R: Read + Seek,
    {
        reader.check_section_bounds(&section)?;

        ensure!(
            section.size.is_multiple_of(size_of::<T>() as u64),
            InvalidArchive,
            "section size is not a multiple of item size"
        );
        let too_large = || error!(InvalidArchive, "section size {} is too large", section.size);
        if section.size > isize::MAX as u64 {
            return Err(too_large());
        }
        let len = (section.size / size_of::<T>() as u64) as usize;

        reader
            .seek_relative_to_base(section.offset)
            .map_err(Error::io)?;
        let mut data = Vec::<MaybeUninit<T>>::new();
        // read in chunks, as we treat the section length as potentially untrusted and large.
        while data.len() < len {
            let start = data.len();
            let new_len = (start * 2).max(4096).min(len);
            let more = new_len - start;
            data.try_reserve_exact(more).map_err(|_| too_large())?;
            data.resize(new_len, MaybeUninit::zeroed());
            let chunk = unsafe { cast_slice_mut::<MaybeUninit<T>, u8>(&mut data[start..]) };
            reader
                .reader_mut()
                .read_exact(chunk)
                .map_err(map_read_error)?;
        }
        let mut data = std::mem::ManuallyDrop::new(data);
        Ok(unsafe {
            Vec::from_raw_parts(data.as_mut_ptr().cast::<T>(), data.len(), data.capacity())
        })
    }
}

impl BlockTableStorageRead for Mmap {
    /// Return a zero-copy [`MmapData<T>`] pointing into the memory-mapped region.
    ///
    /// `mmap` is cloned (an `Arc` bump) to keep the mapping alive for the lifetime of the returned
    /// `MmapData`. Fails if the section is out of bounds or its byte offset within the mapping is
    /// not aligned to `T`.
    fn read_section<T, R>(
        &self,
        reader: &mut ArchiveReader<R>,
        section: Section,
    ) -> Result<Self::Data<T>>
    where
        T: Copy + 'static,
        R: Read + Seek,
    {
        reader.check_section_bounds(&section)?;

        ensure!(
            section.size.is_multiple_of(size_of::<T>() as u64),
            InvalidArchive,
            "section size is not a multiple of item size"
        );
        let len = section.size as usize / size_of::<T>();

        let offset = self.base_offset.checked_add(section.offset as u64);
        let end = offset.and_then(|offset| offset.checked_add(section.size));
        ensure!(
            end.is_some_and(|end| end <= self.mmap.len() as u64),
            InvalidArchive,
            "section is out of mapped file bounds"
        );
        let offset = offset.unwrap() as usize;
        let data = self.mmap[offset..].as_ptr().cast::<T>();
        ensure!(
            data.is_aligned(),
            InvalidArchive,
            "data section offset is not properly aligned"
        );

        Ok(MmapData {
            mmap: self.mmap.clone(),
            data: (unsafe { SendSync::new(data) }, len),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Seek, Write};
    use std::marker::PhantomData;

    use crate::Context;
    use crate::archive::common::{ArchiveReader, ArchiveWriter};
    use crate::archive::schema;
    use crate::codec::CodecParams;
    use crate::dtype::Dtyped;
    use crate::storage::ArchiveValidation;
    use crate::storage::compact::tests::{build_from_items, filters_layout_1d};
    use crate::storage::compact::{BlockSize, BlockTable, Owned};
    use crate::util::cast_slice;

    /// Build a table from `items`, write it into `stream` and read it back.
    fn round_trip<T: Dtyped>(
        items: &[T],
        block_size: BlockSize,
        mut stream: impl Read + Write + Seek,
    ) -> BlockTable<Owned> {
        let table = build_from_items(items, block_size, &CodecParams::default());
        let mut writer = ArchiveWriter::new(&mut stream, schema::ArchiveType::BlockTable).unwrap();
        table.write_content(&mut writer).unwrap();
        stream.rewind().unwrap();

        let mut reader = ArchiveReader::new(&mut stream, None).unwrap();
        reader.read_file_meta().unwrap();
        BlockTable::read_content(&mut reader, Owned(PhantomData), ArchiveValidation::Strict)
            .unwrap()
    }

    /// Decompress all blocks of `table` back to back.
    fn decode_all(table: &BlockTable<Owned>) -> Vec<u8> {
        let itemsize = table.dtype().itemsize() as usize;
        let mut buf = vec![0u8; table.nitems as usize * itemsize];
        let block_bytes = table.block_size as usize * itemsize;
        let context = Context::default();
        let filters_input_layout = filters_layout_1d(table);
        let filters_input_layout = filters_input_layout.layouts();
        let decoder = table.decoder(&context, &filters_input_layout);
        for (i, block) in buf.chunks_mut(block_bytes).enumerate() {
            table.read_block(i as u64, block, &decoder).unwrap();
        }
        buf
    }

    #[test]
    fn round_trip_single_block() {
        let items: Vec<u8> = (0u8..8).collect();
        let table = round_trip(&items, 8, std::io::Cursor::new(Vec::new()));
        assert_eq!(table.nblocks(), 1);
        assert_eq!(table.nitems, 8);
        assert_eq!(table.block_size, 8);
        assert_eq!(*table.dtype(), u8::DTYPE);
        assert_eq!(decode_all(&table), items);
    }

    #[test]
    fn round_trip_multiple_blocks() {
        let items: Vec<u8> = (0u8..12).collect();
        let table = round_trip(&items, 4, std::io::Cursor::new(Vec::new()));
        assert_eq!(table.nblocks(), 3);
        assert_eq!(table.nitems, 12);
        assert_eq!(decode_all(&table), items);
    }

    #[test]
    fn round_trip_preserves_blocks_loc_ordering() {
        let items: Vec<u8> = (0u8..12).collect();
        let table = round_trip(&items, 3, std::io::Cursor::new(Vec::new()));
        // Each block has a non-empty range, and blocks are stored back-to-back (no gaps).
        let mut expected_offset = 0u64;
        for i in 0..table.nblocks() {
            let (offset, len) = table.block_location(i);
            assert_eq!(offset, expected_offset);
            assert!(len > 0);
            expected_offset += len as u64;
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn round_trip_file() {
        let items: Vec<u32> = (0u32..18).collect();
        let table = round_trip(&items, 3, tempfile::tempfile().unwrap());
        assert_eq!(table.nblocks(), 6);
        assert_eq!(table.nitems, 18);
        assert_eq!(decode_all(&table), unsafe { cast_slice::<u32, u8>(&items) });
    }
}
