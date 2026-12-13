use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Arc;

use crate::archive::block::{BlockArchiveWriter, BlockTableStorageRead};
use crate::archive::common::{ArchiveReader, ArchiveWriter};
use crate::archive::schema;
use crate::archive::version::lib_version;
use crate::codec::CodecParams;
use crate::dtype::Dtype;
use crate::error::{Error, Result, check_ndim, ensure, error};
use crate::storage::compact::{BlockSize, BlockTable, BlockTableStorage};
use crate::storage::{
    ArchiveValidation, Compact, CompactBase, CompactMmap, CompactParams, CompactStorageMethods,
};
use crate::util::{IterExt, dim_arr};
use crate::{Array, DimDyn, Dimension, StorageBase, TypeDyn};

impl Array<Compact<TypeDyn>> {
    /// Load a compressed array from a `.jix` file, allocating storage on the heap.
    ///
    /// Reads an array saved with [`write_to_file`](Array::write_to_file) or
    /// [`write_to`](Array::write_to). Use [`read_from_file_with`](Array::read_from_file_with) if
    /// the array occupies only part of a larger file, or
    /// [`read_from_file_mmap`](Array::read_from_file_mmap) for memory-mapped (zero-copy) loading.
    ///
    /// The array keeps the block shape, codec, compression level and filters of the file, and
    /// arrays later compacted from it inherit them. Its read size can be set with
    /// [`read_params_mut`](Array::read_params_mut).
    ///
    /// # Arguments
    ///
    /// - `path`: path to the `.jix` file containing the array.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let tmp_dir = tempfile::tempdir()?;
    /// let path = tmp_dir.path().join("data.jix");
    ///
    /// Array::compact_ndarray(&array![[1.0f32, 2.0], [3.0, 4.0]])?.write_to_file(&path)?;
    /// let array = Array::read_from_file(&path)?;
    /// assert_eq!(array.shape(), &[2, 2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn read_from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let len = path.metadata().map_err(Error::io)?.len();
        Self::read_from_file_with(path, 0, len, ArchiveValidation::default())
    }

    /// Load a compressed array from a byte range within a file.
    ///
    /// Use this when several arrays, or an array and other data, are packed into one file and you
    /// know the byte `offset` and `len` of the array to read.
    ///
    /// # Arguments
    ///
    /// - `path`: path to the `.jix` file containing the array.
    /// - `offset`: byte offset of the start of the array's archive section within the file.
    /// - `len`: byte length of the array's archive section. Must not run past the end of the
    ///   file.
    /// - `validation`: how thoroughly the archive is checked, see [`ArchiveValidation`].
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::ArchiveValidation;
    /// use jix::storage::CompactParams;
    /// use ndarray::array;
    ///
    /// let tmp_dir = tempfile::tempdir()?;
    /// let path = tmp_dir.path().join("packed.jix");
    ///
    /// // Write two arrays back-to-back into a single file and record their positions.
    /// let a = Array::compact_ndarray(&array![0u8, 1, 2, 3])?;
    /// let b = Array::compact_ndarray(&array![10u8, 20, 30, 40, 50, 60])?;
    /// let mut f = std::fs::File::create(&path)?;
    /// a.write_to(&mut f, CompactParams::default())?;
    /// let offset = f.metadata()?.len();
    /// b.write_to(&mut f, CompactParams::default())?;
    /// let total = f.metadata()?.len();
    ///
    /// // Read the second array back using its offset.
    /// let b2 =
    ///     Array::read_from_file_with(&path, offset, total - offset, ArchiveValidation::default())?;
    /// assert_eq!(b2.shape(), &[6]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn read_from_file_with(
        path: &Path,
        offset: u64,
        len: u64,
        validation: ArchiveValidation,
    ) -> Result<Self> {
        let file = File::open(path).map_err(Error::io)?;
        let mut reader = BufReader::new(file);
        reader.seek(SeekFrom::Start(offset)).map_err(Error::io)?;
        Self::read_from(reader, Some(len), validation)
    }

    /// Load a compressed array from a generic reader.
    ///
    /// # Arguments
    ///
    /// - `reader`: any source implementing `Read` + `Seek` containing the array's archive section.
    /// - `len`: byte length of the archive section within the reader, used for bounds checking.
    ///   Must not run past the end of the reader. Pass `None` to read to the end of the reader.
    /// - `validation`: how thoroughly the archive is checked, see [`ArchiveValidation`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::io::Cursor;
    ///
    /// use jix::Array;
    /// use jix::storage::ArchiveValidation;
    /// use jix::storage::CompactParams;
    /// use ndarray::array;
    ///
    /// // Serialize to an in-memory buffer and read it back.
    /// let original = Array::compact_ndarray(&array![1i32, 2, 3, 4])?;
    /// let mut buf = Cursor::new(Vec::new());
    /// original.write_to(&mut buf, CompactParams::default())?;
    ///
    /// let bytes = buf.into_inner();
    /// let loaded = Array::read_from(Cursor::new(bytes), None, ArchiveValidation::default())?;
    /// let loaded = loaded.into_typed::<i32>()?;
    /// assert_eq!(loaded.to_ndarray()?, array![1i32, 2, 3, 4].into_dyn());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn read_from(
        reader: impl Read + Seek,
        len: Option<u64>,
        validation: ArchiveValidation,
    ) -> Result<Self> {
        let storage = CompactBase::read_from(
            reader,
            len,
            crate::storage::compact::Owned(PhantomData),
            validation,
        )?;
        Ok(Self {
            storage: Compact(storage),
        })
    }
}

impl Array<CompactMmap<TypeDyn>> {
    /// Load a compressed array from a file using memory mapping (zero-copy).
    ///
    /// The file is mapped into virtual address space instead of copied to the heap. The OS pages
    /// data in on demand, so only the blocks you read are loaded into physical memory. The
    /// mapping stays alive as long as the returned array or any clone or view of it exists.
    ///
    /// Useful for large arrays when you only access a subset of blocks, or as the source of a
    /// streaming write pipeline (see [`write_to_file`](Array::write_to_file)).
    ///
    /// # Arguments
    ///
    /// - `path`: path to the `.jix` file containing the array.
    /// - `offset`: byte offset of the start of the array's archive section within the file.
    /// - `len`: byte length of the array's archive section. Must not run past the end of the
    ///   file.
    /// - `validation`: how thoroughly the archive is checked, see [`ArchiveValidation`].
    ///
    /// # Safety
    ///
    /// Using the returned array is *Undefined Behavior* if the underlying file is modified, in or
    /// out of process, while it is mapped. Applications must consider the risk and take
    /// appropriate precautions. Solutions such as file permissions, locks or process-private (e.g.
    /// unlinked) files exist but are platform specific and limited.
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
    /// Array::compact_ndarray(&array![[1.0f32, 2.0], [3.0, 4.0]])?.write_to_file(&path)?;
    ///
    /// let len = std::fs::metadata(&path)?.len();
    /// // Safety: the file is not modified after this point.
    /// let array = unsafe { Array::read_from_file_mmap(&path, 0, len, ArchiveValidation::default())? };
    /// assert_eq!(array.shape(), &[2, 2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub unsafe fn read_from_file_mmap(
        path: &Path,
        offset: u64,
        len: u64,
        validation: ArchiveValidation,
    ) -> Result<Self> {
        let file = File::open(path).map_err(Error::io)?;
        let mmap = unsafe { memmap2::Mmap::map(&file).map_err(Error::io)? };
        let mut reader = BufReader::new(file);
        reader.seek(SeekFrom::Start(offset)).map_err(Error::io)?;

        let storage = CompactBase::read_from(
            reader,
            Some(len),
            crate::storage::compact::Mmap {
                mmap: Arc::new(mmap),
                base_offset: offset,
            },
            validation,
        )?;

        Ok(Self {
            storage: CompactMmap(storage),
        })
    }
}

impl<S: StorageBase> Array<S> {
    /// Save the array to a new file at `path`.
    ///
    /// Works for any array: a compact array streams its compressed blocks to disk without
    /// decompressing; a lazy view (slice, op chain, etc.) compresses on the fly, so the full
    /// decompressed data is never held in memory. On error, the partial file is removed.
    ///
    /// # Arguments
    ///
    /// `path`: path to the new `.jix` file to create. Must not already exist.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let array = Array::compact_ndarray(&array![[1.0f32, 2.0], [3.0, 4.0]])?;
    ///
    /// let tmp_dir = tempfile::tempdir()?;
    /// let path = tmp_dir.path().join("output.jix");
    /// array.write_to_file(&path)?;
    ///
    /// let loaded = Array::read_from_file(&path)?;
    /// let loaded = loaded.into_typed::<f32>()?;
    /// assert_eq!(
    ///     loaded.to_ndarray()?,
    ///     array![[1.0f32, 2.0], [3.0, 4.0]].into_dyn()
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// The following reads a large array from disk via mmap, applies some lazy operations,
    /// and writes the result directly to a new file - without ever holding the full
    /// array (compressed or decompressed) in memory:
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::ArchiveValidation;
    /// use ndarray::array;
    ///
    /// let tmp_dir = tempfile::tempdir()?;
    /// let path = tmp_dir.path().join("large.jix");
    /// Array::compact_ndarray(&array![[2.3_f32, 6.99], [-99.1, 0.0]])?.write_to_file(&path)?;
    /// let len = std::fs::metadata(&path)?.len();
    ///
    /// // Map the file - compressed blocks are paged in on demand, no heap copy.
    /// // Safety: the file is not modified while `src` is live.
    /// let src = unsafe { Array::read_from_file_mmap(&path, 0, len, ArchiveValidation::default())? };
    ///
    /// // Build a lazy view - no data is read yet
    /// let view = src.into_typed::<f32>()?.exp() + 1.0;
    ///
    /// // Write to a new file: blocks are decompressed, modified by ops, and re-compressed one at
    /// // a time. The full array is never held in memory, not even in its compressed form.
    /// view.write_to_file(tmp_dir.path().join("modified.jix"))?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn write_to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let writer = BufWriter::new(std::fs::File::create_new(path).map_err(Error::io)?);
        let result = self.write_to(writer, CompactParams::default());
        if result.is_err() {
            // Don't leave a partial archive behind
            let revert_result = std::fs::remove_file(path);
            if let Err(err) = revert_result {
                eprintln!("Error cleaning up partial archive: {err}");
            }
        }
        result
    }

    /// Write the array to a generic writer.
    ///
    /// Like [`write_to_file`](Array::write_to_file) but takes any writer (an in-memory buffer, a
    /// file holding several arrays, a custom container format) and encoding parameters, for
    /// control over the block shape or codec.
    ///
    /// **When the array is already compact** (`Compact` or `CompactMmap` storage, also behind a
    /// view or another wrapper that leaves the data unchanged), its compressed blocks are copied
    /// to the writer as-is and `params` is ignored.
    ///
    /// **For any other array** (lazy views, op chains, plain buffers), each block is read from
    /// the source and compressed according to `params`, with unset fields inherited from the
    /// source as in [`compact_with`](Array::compact_with).
    ///
    /// # Arguments
    ///
    /// - `writer`: any destination implementing `Write` + `Seek`. It must support seeking back,
    ///   so it can't be a file opened in append mode.
    /// - `params`: encoding parameters controlling block shape and codec. Ignored when the array
    ///   is already compact.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::io::Cursor;
    ///
    /// use jix::Array;
    /// use jix::storage::ArchiveValidation;
    /// use jix::storage::CompactParams;
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![[1i32, 2, 3, 4], [5, 6, 7, 8]])?;
    /// let b = Array::compact_ndarray(&array![10u8, 20, 30])?;
    ///
    /// // Write two arrays into a single buffer and record where the second one starts.
    /// let mut buf = Cursor::new(Vec::new());
    /// // A lazy view is compressed on the fly, here into blocks of 1x2 items.
    /// let scaled = a * 10;
    /// scaled.write_to(&mut buf, CompactParams::new().block_shape(&[1, 2])?)?;
    /// let offset = buf.position();
    /// // A compact array copies its compressed blocks as-is, so `params` is ignored.
    /// b.write_to(&mut buf, CompactParams::default())?;
    ///
    /// // Read back each array from its byte range.
    /// let bytes = buf.into_inner();
    /// let scaled2 = Array::read_from(
    ///     Cursor::new(&bytes[..offset as usize]),
    ///     Some(offset),
    ///     ArchiveValidation::default(),
    /// )?;
    /// assert_eq!(
    ///     scaled2.into_typed::<i32>()?.to_ndarray()?,
    ///     array![[10, 20, 30, 40], [50, 60, 70, 80]].into_dyn()
    /// );
    /// let b2 = Array::read_from(
    ///     Cursor::new(&bytes[offset as usize..]),
    ///     None,
    ///     ArchiveValidation::default(),
    /// )?;
    /// assert_eq!(
    ///     b2.into_typed::<u8>()?.to_ndarray()?,
    ///     array![10u8, 20, 30].into_dyn()
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn write_to(&self, writer: impl Write + Seek, mut params: CompactParams) -> Result<()> {
        let mut writer =
            ArchiveWriter::new(writer, schema::ArchiveType::ArrayV1).map_err(Error::io)?;
        let shape = self.shape().to_vec();

        // The variant (and any lock it holds) lives until the end of the block
        if let Some(storage) = self
            .storage
            .downcast_variant_ref()
            .as_ref()
            .and_then(|v| v.as_compact())
        {
            let header = schema::ArrayHeader {
                shape,
                block_shape: storage.block_shape().iter().map(|s| *s as u64).collect(),
            };
            writer.write_message(&header).map_err(Error::io)?;

            storage.0.blocks.write_content(&mut writer)?;
            return writer.flush().map_err(Error::io);
        }

        fn builder_init<'w, W: Write + Seek>(
            writer: &'w mut ArchiveWriter<W>,
            shape: Vec<u64>,
        ) -> impl FnOnce(u64, &[BlockSize], &Dtype, &CodecParams) -> Result<BlockArchiveWriter<'w, W>>
        {
            move |nblocks, block_shape, dtype, codec_params| {
                let header = schema::ArrayHeader {
                    shape,
                    block_shape: block_shape.iter().map(|s| *s as u64).collect(),
                };
                writer.write_message(&header).map_err(Error::io)?;

                let block_size = block_shape.iter().cloned().try_shape_product().unwrap();
                BlockArchiveWriter::start(writer, nblocks, block_size, dtype, codec_params)
            }
        }

        self.compact_into_builder(&mut params, builder_init(&mut writer, shape))?;

        writer.flush().map_err(Error::io)
    }
}

impl<S> CompactBase<S, TypeDyn>
where
    S: BlockTableStorage,
{
    pub(crate) fn read_from(
        reader: impl Read + Seek,
        len: Option<u64>,
        storage: S,
        validation: ArchiveValidation,
    ) -> Result<Self>
    where
        S: BlockTableStorageRead,
    {
        let mut reader = ArchiveReader::new(reader, len)?;
        let f_meta = reader.read_file_meta()?;
        Self::read_body(&mut reader, &f_meta, storage, validation).map_err(|mut err| {
            let version_str = f_meta.lib_version.as_ref().map(|v| v.to_string());
            let version_str = version_str.as_deref().unwrap_or("unknown");

            use std::fmt::Write;
            let _write_err = write!(
                err.message_mut(),
                " (archive written by jix {version_str}, read by jix {})",
                lib_version()
            );

            err
        })
    }

    fn read_body<R: Read + Seek>(
        reader: &mut ArchiveReader<R>,
        f_meta: &schema::FileMetadata,
        storage: S,
        validation: ArchiveValidation,
    ) -> Result<Self>
    where
        S: BlockTableStorageRead,
    {
        ensure!(
            f_meta.archive_type == schema::ArchiveType::ArrayV1 as i32,
            InvalidArchive,
            "unexpected jix file type: expected {:?}, actual {:?}",
            schema::ArchiveType::ArrayV1,
            schema::ArchiveType::try_from(f_meta.archive_type)
        );

        let header = reader.read_message::<schema::ArrayHeader>()?;
        let ndim = header.shape.len();
        check_ndim(ndim)?;
        let shape = DimDyn::from_slice(header.shape.as_slice());
        ensure!(
            shape.as_slice().iter().all(|&s| s <= i64::MAX as u64),
            InvalidArchive,
            "array shape {shape:?} has a dim larger than i64::MAX"
        );
        ensure!(
            header.block_shape.len() == ndim,
            InvalidArchive,
            "array block_shape has different ndim {} than shape {ndim}",
            header.block_shape.len(),
        );
        ensure!(
            header
                .block_shape
                .iter()
                .zip(shape.as_slice())
                .all(|(&b, &s)| b > 0 && b <= s.max(1) && b <= BlockSize::MAX as u64),
            InvalidArchive,
            "invalid block shape {:?} for array shape {:?}",
            header.block_shape,
            shape
        );
        let block_shape = dim_arr(ndim, |dim| header.block_shape[dim] as BlockSize);
        // Compute padded shape in usize for nitems validation.
        let expected_nitems = (0..ndim)
            .map(|dim| {
                let s = shape[dim];
                let b = block_shape[dim] as u64;
                if s == 0 { 0 } else { s.next_multiple_of(b) }
            })
            .try_shape_product()
            .ok_or_else(|| {
                error!(
                    InvalidArchive,
                    "array shape {shape:?} with block shape {block_shape:?} has too many items"
                )
            })?;
        let expected_block_size =
            block_shape
                .iter()
                .cloned()
                .try_shape_product()
                .ok_or_else(|| {
                    error!(
                        InvalidArchive,
                        "block shape {block_shape:?} has too many items for a block"
                    )
                })?;
        let expected_nblocks = block_shape
            .iter()
            .zip(shape.as_slice().iter())
            .map(|(&b, &s)| s.div_ceil(b as u64))
            .product::<u64>();

        let blocks = BlockTable::read_content(reader, storage, validation)?;
        ensure!(
            blocks.block_size == expected_block_size,
            InvalidArchive,
            "array blocks have block size {} that does not match expected {} from block shape {:?}",
            blocks.block_size,
            expected_block_size,
            block_shape
        );
        ensure!(
            blocks.nitems == expected_nitems,
            InvalidArchive,
            "array blocks nitems {} does not match shape product {expected_nitems}",
            blocks.nitems
        );
        ensure!(
            blocks.nblocks() == expected_nblocks,
            InvalidArchive,
            "array blocks nblocks {} does not match expected {} from shape and block_shape",
            blocks.nblocks(),
            expected_nblocks
        );

        // Later compactions reuse the file's codec, level and filters
        let params = CompactParams {
            block_shape: Some(block_shape),
            codec_params: Some(blocks.codec_params().clone()),
            ..CompactParams::default()
        };
        Self::new(blocks, shape, params)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Seek, Write};

    use ndarray::ArrayD;

    use crate::__private::BlockShapeFixedDims;
    use crate::archive::schema;
    use crate::dtype::Dtyped;
    use crate::storage::{ArchiveValidation, Compact, CompactParams};
    use crate::util::{arr_params, carray_strategy_any};
    use crate::{Array, CompactArray, Dimension, IntoDimension, StorageBase, TypeDyn};

    #[test]
    fn read_back_to_back_archives() {
        let a = Array::compact_ndarray(&ndarray::array![1i32, 2, 3]).unwrap();
        let b = Array::compact_ndarray(&ndarray::array![4i64, 5]).unwrap();
        let mut buf = Cursor::new(Vec::new());
        a.write_to(&mut buf, CompactParams::default()).unwrap();
        b.write_to(&mut buf, CompactParams::default()).unwrap();
        buf.rewind().unwrap();
        let read =
            |buf: &mut Cursor<Vec<u8>>| Array::read_from(buf, None, ArchiveValidation::Strict);
        let a2 = read(&mut buf).unwrap().into_typed::<i32>().unwrap();
        let b2 = read(&mut buf).unwrap().into_typed::<i64>().unwrap();
        assert_eq!(
            a2.to_ndarray().unwrap(),
            ndarray::array![1, 2, 3].into_dyn()
        );
        assert_eq!(b2.to_ndarray().unwrap(), ndarray::array![4, 5].into_dyn());
    }

    #[test]
    fn read_from_a_position_past_i64_max_fails() {
        let a = Array::compact_ndarray(&ndarray::array![1i32, 2, 3]).unwrap();
        let mut buf = Cursor::new(Vec::new());
        a.write_to(&mut buf, CompactParams::default()).unwrap();
        buf.set_position(1 << 63);
        assert!(Array::read_from(buf, None, ArchiveValidation::Strict).is_err());
    }

    #[test]
    fn deepest_struct_dtype_round_trips() {
        use crate::dtype::{DTYPE_NESTING_MAX, Dtype};
        let mut dtype = u8::DTYPE;
        for _ in 0..DTYPE_NESTING_MAX {
            dtype = Dtype::from_fields(vec![("f".to_string(), 0, dtype)]).unwrap();
        }
        assert!(Dtype::from_fields(vec![("f".to_string(), 0, dtype.clone())]).is_err());

        let data = [7u8; 4];
        let a: Array<crate::storage::PlainView<'_, TypeDyn>> =
            unsafe { Array::plain_ndarray_ptr(data.as_ptr(), &[4], &[1], dtype.clone()).unwrap() };
        let mut buf = Cursor::new(Vec::new());
        a.write_to(&mut buf, CompactParams::default()).unwrap();
        let len = buf.get_ref().len() as u64;
        buf.rewind().unwrap();
        let b = Array::read_from(buf, Some(len), ArchiveValidation::Strict);
        assert_eq!(b.unwrap().dtype(), &dtype);
    }

    /// Writes `a`, edits its array and block table headers, and reads the result back.
    fn read_edited<S: StorageBase>(
        a: &Array<S>,
        edit: impl FnOnce(&mut schema::ArrayHeader, &mut schema::BlockTableHeader),
    ) -> crate::error::Result<Array<Compact<TypeDyn>>> {
        use prost::Message;
        let mut bytes = Cursor::new(Vec::new());
        a.write_to(&mut bytes, CompactParams::default()).unwrap();
        let bytes = bytes.into_inner();
        // The magic, the file metadata, the two headers, then the [blocks_loc, block_data] TOC.
        let mut pos = 4;
        let mut msgs = [&bytes[..0]; 3];
        for msg in &mut msgs {
            let len = prost::decode_length_delimiter(&bytes[pos..]).unwrap();
            pos += prost::length_delimiter_len(len);
            *msg = &bytes[pos..pos + len];
            pos += len;
        }
        let mut header = schema::ArrayHeader::decode(msgs[1]).unwrap();
        let mut blocks = schema::BlockTableHeader::decode(msgs[2]).unwrap();
        edit(&mut header, &mut blocks);
        let mut out = bytes[..4].to_vec();
        prost::encode_length_delimiter(msgs[0].len(), &mut out).unwrap();
        out.extend_from_slice(msgs[0]);
        header.encode_length_delimited(&mut out).unwrap();
        blocks.encode_length_delimited(&mut out).unwrap();
        // Section offsets are from the archive start.
        let delta = out.len() as i64 - pos as i64;
        for section in bytes[pos..pos + 32].chunks(16) {
            let offset = i64::from_le_bytes(section[..8].try_into().unwrap());
            out.extend_from_slice(&(offset + delta).to_le_bytes());
            out.extend_from_slice(&section[8..]);
        }
        out.extend_from_slice(&bytes[pos + 32..]);
        let len = out.len() as u64;
        Array::read_from(Cursor::new(out), Some(len), ArchiveValidation::Strict)
    }

    #[test]
    fn header_block_sizes_over_u32_are_rejected() {
        let a = Array::compact_ndarray_with(&ndarray::array![0u8, 1, 2, 3], arr_params(&[2]));
        let a = a.unwrap();
        assert!(read_edited(&a, |_, _| {}).is_ok());
        assert!(read_edited(&a, |h, _| h.block_shape[0] = (1 << 32) + 2).is_err());
        assert!(read_edited(&a, |_, b| b.block_size = (1 << 32) + 2).is_err());
    }

    #[test]
    fn header_dims_over_i64_are_rejected() {
        let a = Array::compact_ndarray_with(&ndarray::array![0u8, 1, 2, 3], arr_params(&[2]));
        let a = a.unwrap();
        assert!(read_edited(&a, |h, _| h.shape[0] = u64::MAX).is_err());
    }

    #[test]
    fn read_keeps_the_file_block_shape() {
        let src = ndarray::Array2::from_shape_fn((64, 64), |(i, j)| (i * 64 + j) as i32);
        let params = CompactParams::new().block_shape(&[8, 32]).unwrap();
        let a = Array::compact_ndarray_with(&src, params).unwrap();
        let mut bytes = Cursor::new(Vec::new());
        a.write_to(&mut bytes, CompactParams::default()).unwrap();

        let mut a = Array::read_from(
            Cursor::new(bytes.into_inner()),
            None,
            ArchiveValidation::Strict,
        )
        .unwrap();
        a.set_block_shape_fixed_dims(&[false, false]).unwrap();
        assert_eq!(a.block_shape(), &[8, 32]);
        assert_eq!(a.block_shape_fixed_dims(), [false, false]);
        assert_eq!(
            a.into_typed::<i32>()
                .unwrap()
                .to_ndarray::<ndarray::Ix2>()
                .unwrap(),
            src
        );
    }

    #[test]
    fn compaction_of_a_view_of_a_read_array_makes_the_original_blocks() {
        let a = Array::compact_ndarray(&ndarray::array![1.5f32]).unwrap();
        let mut bytes = Cursor::new(Vec::new());
        a.write_to(&mut bytes, CompactParams::default()).unwrap();
        let read = Array::read_from(Cursor::new(bytes.into_inner()), None, Default::default());
        let read = read.unwrap().into_typed::<f32>().unwrap();

        let compact_broadcast = |a: CompactArray<f32>| {
            let b = a.broadcast(&[1_000_000]).compact().unwrap();
            b.block_shape().to_vec()
        };
        let block_shape = compact_broadcast(a);
        assert!(block_shape[0] > 1);
        assert_eq!(compact_broadcast(read), block_shape);
    }

    #[test]
    #[cfg_attr(miri, ignore)] // zstd
    fn read_keeps_the_file_codec_params() {
        let src = ndarray::Array1::from_shape_fn(4096, |i| (i * i % 251) as u32);
        let compact = |params: CompactParams| {
            let params = params.block_shape(&[1024]).unwrap();
            Array::compact_ndarray_with(&src, params).unwrap()
        };
        let blocks = |a: &CompactArray<u32>| {
            let blocks = &a.storage().0.blocks;
            (0..4)
                .map(|i| blocks.block_bytes(i).unwrap().to_vec())
                .collect::<Vec<_>>()
        };
        fn write_read<S: StorageBase>(a: &Array<S>) -> CompactArray<u32> {
            let mut bytes = Cursor::new(Vec::new());
            a.write_to(&mut bytes, CompactParams::default()).unwrap();
            bytes.rewind().unwrap();
            let b = Array::read_from(bytes, None, ArchiveValidation::Strict).unwrap();
            b.into_typed::<u32>().unwrap()
        }
        for params in [
            CompactParams::new().level(19).unwrap(),
            CompactParams::new().split_byte_planes(true),
        ] {
            let a = compact(params);
            // Each changes how the blocks compress, so the blocks show which params were used
            assert_ne!(blocks(&a), blocks(&compact(CompactParams::new())));

            // Both from a compact array and from a lazy view over it
            let mut b = write_read(&a);
            assert_eq!(blocks(&write_read(&(a.clone() + 0u32))), blocks(&a));

            // Compactions and mutations use the params too
            assert_eq!(blocks(&b.compact().unwrap()), blocks(&a));
            b.assign_ndarray(&[0], &src).unwrap();
            assert_eq!(blocks(&b), blocks(&a));
        }
    }

    #[test]
    fn header_level_out_of_i8_range_is_rejected() {
        let a = Array::compact_ndarray(&ndarray::array![0u8, 1, 2, 3]).unwrap();
        let set_level = |level| {
            move |_: &mut schema::ArrayHeader, b: &mut schema::BlockTableHeader| {
                b.codec = Some(schema::Codec {
                    kind: Some(schema::codec::Kind::Zstd(schema::ZstdCodec {
                        level,
                        ..Default::default()
                    })),
                });
            }
        };
        assert!(read_edited(&a, set_level(-128)).is_ok());
        let err = read_edited(&a, set_level(128)).unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArchive);
    }

    #[test]
    fn header_rearrange_other_than_a_permute_is_rejected() {
        let a = Array::compact_ndarray(&ndarray::array![[0u8, 1], [2, 3]]).unwrap();
        let set_rearrange = |rearrange: schema::RearrangeFilter| {
            move |_: &mut schema::ArrayHeader, b: &mut schema::BlockTableHeader| {
                b.filters = vec![schema::Filter {
                    kind: Some(schema::filter::Kind::Rearrange(rearrange.clone())),
                }];
            }
        };
        let permute = schema::RearrangeFilter {
            permute: vec![1, 0],
            ..Default::default()
        };
        assert!(read_edited(&a, set_rearrange(permute.clone())).is_ok());

        // An empty permute leaves the block as is, so it adds no filter
        let read = read_edited(&a, set_rearrange(Default::default())).unwrap();
        assert!(read.compression_filters().is_empty());
        for rearrange in [
            schema::RearrangeFilter {
                split_counts: vec![2, 1],
                split_sizes: vec![2, 1, 2],
                ..permute.clone()
            },
            schema::RearrangeFilter {
                merge_counts: vec![2],
                ..permute
            },
        ] {
            let err = read_edited(&a, set_rearrange(rearrange)).unwrap_err();
            assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArchive);
        }
    }

    #[test]
    fn huge_section_size_without_len_is_an_error() {
        let a = Array::compact_ndarray(&ndarray::array![0u8, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        let mut bytes = Cursor::new(Vec::new());
        a.write_to(&mut bytes, CompactParams::default()).unwrap();
        let bytes = bytes.into_inner();
        // Skip the magic and the three messages to the [blocks_loc, block_data] sections.
        let mut toc = 4;
        for _ in 0..3 {
            let len = prost::decode_length_delimiter(&bytes[toc..]).unwrap();
            toc += prost::length_delimiter_len(len) + len;
        }
        // A 16 TiB block_data section in a ~100 byte stream, and one whose size only matches the
        // real one when truncated to 32 bits.
        let size = u64::from_le_bytes(bytes[toc + 24..toc + 32].try_into().unwrap());
        for bad_size in [1u64 << 44, (1 << 32) + size] {
            let mut bytes = bytes.clone();
            bytes[toc + 24..toc + 32].copy_from_slice(&bad_size.to_le_bytes());
            let result = Array::read_from(Cursor::new(bytes), None, ArchiveValidation::Strict);
            assert!(result.is_err());
        }
    }

    #[test]
    fn overlapping_block_locations_fail_strict_validation() {
        let nd = ndarray::array![0u8, 1, 2, 3];
        let params = CompactParams::new().block_shape(&[1]).unwrap();
        let a = Array::compact_ndarray_with(&nd, params).unwrap();
        let mut bytes = Cursor::new(Vec::new());
        a.write_to(&mut bytes, CompactParams::default()).unwrap();
        let mut bytes = bytes.into_inner();
        // Skip the magic and the three messages to the TOC, then point every block location, right
        // after the TOC, at the whole data section: each copy of a block would copy all of it.
        let mut toc = 4;
        for _ in 0..3 {
            let len = prost::decode_length_delimiter(&bytes[toc..]).unwrap();
            toc += prost::length_delimiter_len(len) + len;
        }
        let data_len = u64::from_le_bytes(bytes[toc + 24..toc + 32].try_into().unwrap());
        for i in 0..4 {
            let loc = toc + 32 + 12 * i;
            bytes[loc..loc + 8].copy_from_slice(&0u64.to_le_bytes());
            bytes[loc + 8..loc + 12].copy_from_slice(&(data_len as u32).to_le_bytes());
        }
        let read = |validation| Array::read_from(Cursor::new(bytes.clone()), None, validation);
        assert!(read(ArchiveValidation::Minimal).is_ok());
        let err = read(ArchiveValidation::Strict).unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArchive);
    }

    #[test]
    fn parse_error_names_the_lib_versions() {
        let a = Array::compact_ndarray(&ndarray::array![0u8, 1, 2, 3]).unwrap();
        let mut bytes = Cursor::new(Vec::new());
        a.write_to(&mut bytes, CompactParams::default()).unwrap();
        let mut bytes = bytes.into_inner();
        // Corrupt the block_data section size in the TOC, after the three messages.
        let mut toc = 4;
        for _ in 0..3 {
            let len = prost::decode_length_delimiter(&bytes[toc..]).unwrap();
            toc += prost::length_delimiter_len(len) + len;
        }
        bytes[toc + 24..toc + 32].copy_from_slice(&(1u64 << 44).to_le_bytes());
        let Err(err) = Array::read_from(Cursor::new(bytes), None, ArchiveValidation::Strict) else {
            panic!("expected an error");
        };
        let version = env!("CARGO_PKG_VERSION");
        assert!(
            err.message().ends_with(&format!(
                "(archive written by jix {version}, read by jix {version})"
            )),
            "{}",
            err.message()
        );
    }

    #[test]
    fn write_to_append_mode_file_is_an_error() {
        let a = Array::compact_ndarray(&ndarray::array![1u8, 2, 3, 4]).unwrap();
        let file = tempfile::NamedTempFile::new().unwrap();
        let writer = std::fs::OpenOptions::new()
            .append(true)
            .open(file.path())
            .unwrap();
        assert!(a.write_to(writer, CompactParams::default()).is_err());
    }

    #[test]
    fn reader_is_never_handed_uninit_bytes() {
        // A safe `Read` may look at `buf` before filling it; it must only ever see zeros.
        struct Snoop(Cursor<Vec<u8>>, bool);
        impl std::io::Read for Snoop {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.1 |= buf.iter().any(|&b| b != 0);
                self.0.read(buf)
            }
        }
        impl Seek for Snoop {
            fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
                self.0.seek(pos)
            }
        }

        let a = Array::compact_ndarray(&ndarray::array![1u8, 2, 3, 4]).unwrap();
        let mut bytes = Cursor::new(Vec::new());
        a.write_to(&mut bytes, CompactParams::default()).unwrap();
        drop(vec![0xA5u8; 4096]); // leave stale bytes in the allocator
        let mut snoop = Snoop(Cursor::new(bytes.into_inner()), false);
        Array::read_from(&mut snoop, None, Default::default()).unwrap();
        assert!(!snoop.1);
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    fn compact<T>(vals: Vec<T>, shape: impl IntoDimension, block_shape: &[usize]) -> CompactArray<T>
    where
        T: Dtyped,
    {
        let shape = shape.into_dimension().unwrap();
        let shape_usize = shape
            .as_slice()
            .iter()
            .map(|d| *d as usize)
            .collect::<Vec<_>>();
        let src = ArrayD::from_shape_vec(shape_usize, vals).unwrap();
        Array::compact_ndarray_with(&src, arr_params(block_shape)).unwrap()
    }

    fn write_read<T: Dtyped, D: ndarray::Dimension>(a: &CompactArray<T>) -> ndarray::Array<T, D> {
        let mut buf = Cursor::new(Vec::new());
        a.write_to(&mut buf, CompactParams::default()).unwrap();
        let bytes = buf.into_inner();
        let array =
            Array::read_from(Cursor::new(bytes), None, ArchiveValidation::default()).unwrap();
        array.into_typed::<T>().unwrap().to_ndarray().unwrap()
    }

    // -----------------------------------------------------------------------
    // Proptest: roundtrip for many dtypes
    //
    // Tests that write_to + read_from recovers the original values for
    // arbitrary inputs, covering:
    //   - 1D single block (no padding)
    //   - 1D multi-block with a padded last block
    //   - 2D multi-block with padding in both dimensions
    // -----------------------------------------------------------------------

    macro_rules! test_archive_roundtrip_dtype {
        ($dtype:ident) => {
            paste::paste! {
                proptest::proptest! {
                    #[test]
                    fn [<roundtrip_ $dtype>](
                        (src, a) in carray_strategy_any::<$dtype>()
                    ) {
                        proptest::prop_assert_eq!(write_read::<$dtype, _>(&a), src);
                    }
                }
            }
        };
    }

    test_archive_roundtrip_dtype!(u8);
    test_archive_roundtrip_dtype!(i64);
    test_archive_roundtrip_dtype!(f64);

    // -----------------------------------------------------------------------
    // Fixed-input roundtrip covering the same three shapes the proptest above
    // targets (1D single block, 1D multi-block with a padded last block, 2D
    // multi-block padded in both dims), plus dtype min/max and 0.
    // -----------------------------------------------------------------------

    #[test]
    fn roundtrip_i32_concrete() {
        // 1D single block: no padding.
        let vals = vec![i32::MIN, -1, 0, 1, i32::MAX];
        let src = ndarray::Array::from_shape_vec([5], vals.clone()).unwrap();
        let a = compact(vals, [5], &[5]);
        assert_eq!(write_read(&a), src);

        // 1D multi-block: shape 7, block 3 -> blocks of 3, 3, 1 (padded last block).
        let vals = vec![i32::MIN, -2, -1, 0, 1, 2, i32::MAX];
        let src = ndarray::Array::from_shape_vec([7], vals.clone()).unwrap();
        let a = compact(vals, [7], &[3]);
        assert_eq!(write_read(&a), src);

        // 2D multi-block: shape [5, 3], block [2, 2] -> padding in both dims.
        let vals: Vec<i32> = (0..15).map(|x| x - 7).collect();
        let src = ndarray::Array::from_shape_vec([5, 3], vals.clone()).unwrap();
        let a = compact(vals, [5, 3], &[2, 2]);
        assert_eq!(write_read(&a), src);
    }

    #[test]
    fn roundtrip_f32_concrete() {
        // 1D single block: no padding.
        let vals = vec![f32::MIN, -1.5, 0.0, 1.5, f32::MAX];
        let src = ndarray::Array::from_shape_vec([5], vals.clone()).unwrap();
        let a = compact(vals, [5], &[5]);
        assert_eq!(write_read(&a), src);

        // 1D multi-block: shape 7, block 3 -> blocks of 3, 3, 1 (padded last block).
        let vals = vec![f32::MIN, -2.5, -1.0, 0.0, 1.0, 2.5, f32::MAX];
        let src = ndarray::Array::from_shape_vec([7], vals.clone()).unwrap();
        let a = compact(vals, [7], &[3]);
        assert_eq!(write_read(&a), src);

        // 2D multi-block: shape [5, 3], block [2, 2] -> padding in both dims.
        let vals: Vec<f32> = (0..15).map(|x| (x - 7) as f32 * 0.5).collect();
        let src = ndarray::Array::from_shape_vec([5, 3], vals.clone()).unwrap();
        let a = compact(vals, [5, 3], &[2, 2]);
        assert_eq!(write_read(&a), src);
    }

    // -----------------------------------------------------------------------
    // Many blocks (>100)
    // -----------------------------------------------------------------------

    #[test]
    fn many_blocks_1d_i32() {
        // 630 items, block 5 -> 126 blocks
        let vals = (0..630i32).collect::<Vec<_>>();
        let src = ndarray::Array::from_shape_vec([630], vals.clone()).unwrap();
        let a = compact(vals, [630], &[5]);
        assert_eq!(write_read(&a), src);
    }

    #[test]
    fn many_blocks_2d_f64() {
        // shape [60, 24], block [4, 3] -> 15*8 = 120 blocks
        let vals: Vec<f64> = (0..60 * 24).map(|x: i32| x as f64).collect();
        let src = ndarray::Array::from_shape_vec([60, 24], vals.clone()).unwrap();
        let a = compact(vals, [60, 24], &[4, 3]);
        assert_eq!(write_read(&a), src);
    }

    // -----------------------------------------------------------------------
    // 3-D arrays
    // -----------------------------------------------------------------------

    #[test]
    fn array_3d_multiblock_f32() {
        // shape [10, 11, 12], block [2, 3, 4] -> 5*4*3 = 60 blocks
        let vals: Vec<f32> = (0..10 * 11 * 12).map(|x: i32| x as f32).collect();
        let src = ndarray::Array::from_shape_vec([10, 11, 12], vals.clone()).unwrap();
        let a = compact(vals, [10, 11, 12], &[2, 3, 4]);
        let got = write_read(&a);
        assert_eq!(got.shape(), &[10, 11, 12]);
        assert_eq!(got, src);
    }

    #[test]
    fn array_3d_all_dims_padded_i64() {
        // shape [5, 7, 11], block [3, 4, 5] - every dimension needs padding
        let vals: Vec<i64> = (0..5 * 7 * 11_i64).collect();
        let src = ndarray::Array::from_shape_vec([5, 7, 11], vals.clone()).unwrap();
        let a = compact(vals, [5, 7, 11], &[3, 4, 5]);
        let got = write_read(&a);
        assert_eq!(got.shape(), &[5, 7, 11]);
        assert_eq!(got, src);
    }

    // -----------------------------------------------------------------------
    // Non-zero offsets and trailing padding between packed arrays
    //
    // Three arrays of different dtypes and shapes are written back-to-back into
    // a single buffer with 177-byte gaps between them. Each is read back
    // independently by passing the correct (offset, len) pair to
    // read_from.
    // -----------------------------------------------------------------------

    #[test]
    fn packed_arrays_nonzero_offsets_with_trailing_padding() {
        const PAD: usize = 177;

        let src0 = ndarray::Array::from_shape_vec([6], (0..6u8).collect()).unwrap();
        let src1 = ndarray::Array::from_shape_vec([3, 4], (0..12i32).collect()).unwrap();
        let src2 = ndarray::Array::from_shape_vec(
            [2, 3, 5],
            (0..30).map(|x: i32| x as f64 * 0.5).collect(),
        )
        .unwrap();

        let mut buf = Cursor::new(Vec::<u8>::new());

        let a0 = compact(src0.iter().cloned().collect(), [6], &[3]);
        a0.write_to(&mut buf, CompactParams::default()).unwrap();
        let end0 = buf.stream_position().unwrap();
        buf.write_all(&[0u8; PAD]).unwrap();
        let start1 = buf.stream_position().unwrap();

        let a1 = compact(src1.iter().cloned().collect(), [3, 4], &[2, 2]);
        a1.write_to(&mut buf, CompactParams::default()).unwrap();
        let end1 = buf.stream_position().unwrap();
        let len1 = end1 - start1;
        buf.write_all(&[0u8; PAD]).unwrap();
        let start2 = buf.stream_position().unwrap();

        let a2 = compact(src2.iter().cloned().collect(), [2, 3, 5], &[1, 2, 3]);
        a2.write_to(&mut buf, CompactParams::default()).unwrap();
        let end2 = buf.stream_position().unwrap();
        let len2 = end2 - start2;

        let bytes = buf.into_inner();

        let r0 = Array::read_from(
            Cursor::new(&bytes),
            Some(end0),
            ArchiveValidation::default(),
        )
        .unwrap();
        assert_eq!(r0.shape(), &[6]);
        assert_eq!(
            r0.into_typed::<u8>().unwrap().to_ndarray().unwrap(),
            src0.into_dyn()
        );

        let r1 = Array::read_from(
            Cursor::new(&bytes[start1 as usize..]),
            Some(len1),
            ArchiveValidation::default(),
        )
        .unwrap();
        assert_eq!(r1.shape(), &[3, 4]);
        assert_eq!(
            r1.into_typed::<i32>().unwrap().to_ndarray().unwrap(),
            src1.into_dyn()
        );

        let r2 = Array::read_from(
            Cursor::new(&bytes[start2 as usize..]),
            Some(len2),
            ArchiveValidation::default(),
        )
        .unwrap();
        assert_eq!(r2.shape(), &[2, 3, 5]);
        assert_eq!(
            r2.into_typed::<f64>().unwrap().to_ndarray().unwrap(),
            src2.into_dyn()
        );
    }

    // -----------------------------------------------------------------------
    // write_to: lazy views and compact-streams-directly
    // -----------------------------------------------------------------------

    #[test]
    fn write_to_lazy_neg_view_i32() {
        // Negation is applied on the fly during write; no full decompressed array
        // is materialized.
        let vals: Vec<i32> = (1..=12i32).collect();
        let src = ndarray::Array::from_shape_vec([3, 4], vals.clone()).unwrap();
        let expected = -&src;
        let a = compact(vals, [3, 4], &[2, 2]);

        let view = -a.view();
        let mut buf = Cursor::new(Vec::new());
        view.write_to(&mut buf, arr_params(&[2, 2])).unwrap();

        let got = Array::read_from(
            Cursor::new(buf.into_inner()),
            None,
            ArchiveValidation::default(),
        )
        .unwrap();
        let got = got.into_typed::<i32>().unwrap().to_ndarray().unwrap();
        assert_eq!(got, expected.into_dyn());
    }

    #[test]
    fn write_to_op_chain_3d_i32() {
        // 3-D array, double negation (identity), written via a lazy op chain.
        let vals: Vec<i32> = (1..=3 * 4 * 5i32).collect();
        let src = ndarray::Array::from_shape_vec([3, 4, 5], vals.clone()).unwrap();
        let a = compact(vals, [3, 4, 5], &[2, 2, 3]);

        let view = -(-a.view()); // neg * neg = identity
        let mut buf = Cursor::new(Vec::new());
        view.write_to(&mut buf, arr_params(&[2, 2, 3])).unwrap();

        let got = Array::read_from(
            Cursor::new(buf.into_inner()),
            None,
            ArchiveValidation::default(),
        )
        .unwrap();
        let got = got.into_typed::<i32>().unwrap().to_ndarray().unwrap();
        assert_eq!(got, src.into_dyn());
    }

    #[test]
    fn write_to_add_chain_f32() {
        // (a + a) over a compact array - params control the output block shape;
        // the source is read block-by-block, never fully materialized.
        let vals: Vec<f32> = (0..24).map(|x: i32| x as f32).collect();
        let src = ndarray::Array::from_shape_vec([4, 6], vals.clone()).unwrap();
        let expected = &src + &src;
        let a = compact(vals, [4, 6], &[2, 3]);

        let view = a.view() + a.view();
        let mut buf = Cursor::new(Vec::new());
        view.write_to(&mut buf, arr_params(&[2, 3])).unwrap();

        let got = Array::read_from(
            Cursor::new(buf.into_inner()),
            None,
            ArchiveValidation::default(),
        )
        .unwrap();
        let got = got.into_typed::<f32>().unwrap().to_ndarray().unwrap();
        assert_eq!(got, expected.into_dyn());
    }

    #[test]
    fn write_to_compact_ignores_params() {
        // For a compact source, write_to must produce identical bytes regardless of the params
        // passed - the compressed blocks are streamed directly.
        let vals: Vec<i32> = (0..16i32).collect();
        let a = compact(vals, [16], &[4]);

        let mut plain = Cursor::new(Vec::new());
        a.write_to(&mut plain, CompactParams::default()).unwrap();

        let mut with_different_params = Cursor::new(Vec::new());
        a.write_to(&mut with_different_params, arr_params(&[8]))
            .unwrap();

        assert_eq!(plain.into_inner(), with_different_params.into_inner());
    }

    // -----------------------------------------------------------------------
    // File I/O  (skipped under Miri, which cannot perform real file syscalls)
    // -----------------------------------------------------------------------

    #[cfg(not(miri))]
    #[test]
    fn write_to_file_and_read_from_file_u8() {
        let vals: Vec<u8> = (0..24u8).collect();
        let src = ndarray::Array::from_shape_vec([4, 6], vals.clone()).unwrap();
        let a = compact(vals, [4, 6], &[2, 3]);

        // Use a path that does not yet exist so create_new succeeds.
        let tmp_dir = tempfile::tempdir().unwrap();
        let path = tmp_dir.path().join("array.jix");
        a.write_to_file(&path).unwrap();

        let got = Array::read_from_file(&path)
            .unwrap()
            .into_typed::<u8>()
            .unwrap()
            .to_ndarray()
            .unwrap();
        assert_eq!(got.shape(), &[4, 6]);
        assert_eq!(got, src.into_dyn());
    }

    #[cfg(not(miri))]
    #[test]
    fn write_to_file_fails_if_already_exists() {
        let vals: Vec<i32> = (0..4i32).collect();
        let a = compact(vals, [4], &[4]);
        // NamedTempFile creates the file; write_to_file (create_new) must fail.
        let tmp = tempfile::NamedTempFile::new().unwrap();
        assert!(a.write_to_file(tmp.path()).is_err());
    }

    #[cfg(not(miri))]
    #[test]
    fn read_from_file_section_two_dtypes_packed() {
        // Two arrays of different dtypes written consecutively; each is read back
        // via read_from_file_with using the recorded (offset, len).
        let src0 = ArrayD::<u8>::from_shape_vec(vec![6], (0..6u8).collect()).unwrap();
        let src1 = ndarray::Array::from_shape_vec([4, 5], (0..20).map(|x: i32| x as f32).collect())
            .unwrap();

        let tmp = tempfile::NamedTempFile::new().unwrap();
        let path = tmp.path().to_path_buf();

        let mut f = std::fs::File::create(&path).unwrap();
        let a = compact(src0.iter().cloned().collect(), [6], &[3]);
        a.write_to(&mut f, CompactParams::default()).unwrap();
        let off1 = f.metadata().unwrap().len();
        let a = compact(src1.iter().cloned().collect(), [4, 5], &[2, 3]);
        a.write_to(&mut f, CompactParams::default()).unwrap();
        let total = f.metadata().unwrap().len();
        drop(f);

        let r0 = Array::read_from_file_with(&path, 0, off1, ArchiveValidation::default()).unwrap();
        assert_eq!(r0.into_typed::<u8>().unwrap().to_ndarray().unwrap(), src0);

        let r1 =
            Array::read_from_file_with(&path, off1, total - off1, ArchiveValidation::default())
                .unwrap();
        assert_eq!(
            r1.into_typed::<f32>().unwrap().to_ndarray().unwrap(),
            src1.into_dyn()
        );
    }

    #[cfg(not(miri))]
    #[test]
    fn read_len_past_end_is_an_error() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let a = compact((0..6u8).collect(), [6], &[3]);
        a.write_to(
            std::fs::File::create(tmp.path()).unwrap(),
            CompactParams::default(),
        )
        .unwrap();
        let bytes = std::fs::read(tmp.path()).unwrap();
        let total = bytes.len() as u64;

        for (offset, len) in [(0, total + 1), (1, total), (total + 1, 1)] {
            let err =
                Array::read_from_file_with(tmp.path(), offset, len, ArchiveValidation::default())
                    .unwrap_err();
            assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArgument);

            let err = unsafe {
                Array::read_from_file_mmap(tmp.path(), offset, len, ArchiveValidation::default())
            }
            .unwrap_err();
            assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArgument);
        }

        let err = Array::read_from(
            std::io::Cursor::new(&bytes),
            Some(total + 1),
            ArchiveValidation::default(),
        )
        .unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArgument);
    }

    // -----------------------------------------------------------------------
    // mmap round-trips
    // -----------------------------------------------------------------------

    #[cfg(not(miri))]
    #[test]
    fn mmap_read_basic_i64() {
        let vals: Vec<i64> = (0..24i64).collect();
        let src = ndarray::Array::from_shape_vec([4, 6], vals.clone()).unwrap();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let a = compact(vals, [4, 6], &[2, 3]);
        a.write_to(
            std::fs::File::create(tmp.path()).unwrap(),
            CompactParams::default(),
        )
        .unwrap();
        let len = std::fs::metadata(tmp.path()).unwrap().len();

        let got = unsafe {
            Array::read_from_file_mmap(tmp.path(), 0, len, ArchiveValidation::default()).unwrap()
        }
        .into_typed::<i64>()
        .unwrap()
        .to_ndarray()
        .unwrap();
        assert_eq!(got, src.into_dyn());
    }

    #[cfg(not(miri))]
    #[test]
    fn mmap_read_nonzero_offset() {
        // Two arrays in one file; read only the second via mmap with its offset.
        let src1 =
            ndarray::Array::from_shape_vec([2, 3, 4], (0..24).map(|x: i32| x as f32).collect())
                .unwrap();

        let tmp = tempfile::NamedTempFile::new().unwrap();
        let path = tmp.path().to_path_buf();
        let mut f = std::fs::File::create(&path).unwrap();
        // Pad with an unrelated array first.
        let a = compact((0..4u8).collect(), [4], &[4]);
        a.write_to(&mut f, CompactParams::default()).unwrap();
        let offset = f.metadata().unwrap().len();
        let a = compact(src1.iter().cloned().collect(), [2, 3, 4], &[1, 2, 2]);
        a.write_to(&mut f, CompactParams::default()).unwrap();
        let len = f.metadata().unwrap().len() - offset;
        drop(f);

        let got = unsafe {
            Array::read_from_file_mmap(&path, offset, len, ArchiveValidation::default()).unwrap()
        }
        .into_typed::<f32>()
        .unwrap()
        .to_ndarray()
        .unwrap();
        assert_eq!(got, src1.into_dyn());
    }

    #[cfg(not(miri))]
    #[test]
    fn mmap_read_at_any_file_offset() {
        // An archive moved to any byte offset (embedded, concatenated) must still map in place.
        let mut bytes = std::io::Cursor::new(Vec::new());
        let a = compact((0..40).map(|x| x as f64).collect(), [40], &[8]);
        a.write_to(&mut bytes, CompactParams::default()).unwrap();
        let bytes = bytes.into_inner();
        for offset in 0..8u64 {
            let tmp = tempfile::NamedTempFile::new().unwrap();
            let mut data = vec![0xAAu8; offset as usize];
            data.extend_from_slice(&bytes);
            std::fs::write(tmp.path(), data).unwrap();
            let got = unsafe {
                Array::read_from_file_mmap(
                    tmp.path(),
                    offset,
                    bytes.len() as u64,
                    ArchiveValidation::default(),
                )
                .unwrap()
            }
            .into_typed::<f64>()
            .unwrap()
            .to_ndarray::<ndarray::Ix1>()
            .unwrap();
            assert_eq!(got.to_vec(), (0..40).map(|x| x as f64).collect::<Vec<_>>());
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn mmap_read_many_blocks_3d_i32() {
        // [10, 11, 12] with blocks [2, 3, 4] -> 5*4*3 = 60 blocks; all dims padded.
        let vals: Vec<i32> = (0..10 * 11 * 12i32).collect();
        let src = ndarray::Array::from_shape_vec([10, 11, 12], vals.clone()).unwrap();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let a = compact(vals, [10, 11, 12], &[2, 3, 4]);
        a.write_to(
            std::fs::File::create(tmp.path()).unwrap(),
            CompactParams::default(),
        )
        .unwrap();
        let len = std::fs::metadata(tmp.path()).unwrap().len();

        let got = unsafe {
            Array::read_from_file_mmap(tmp.path(), 0, len, ArchiveValidation::default()).unwrap()
        }
        .into_typed::<i32>()
        .unwrap()
        .to_ndarray()
        .unwrap();
        assert_eq!(got, src.into_dyn());
    }

    #[cfg(not(miri))]
    #[test]
    fn mmap_source_pipeline_neg_write_to() {
        // Full streaming pipeline: mmap source -> lazy neg view -> write_to.
        // The full array is never held decompressed in memory.
        let vals: Vec<i32> = (1..=4 * 5 * 6i32).collect();
        let src = ndarray::Array::from_shape_vec([4, 5, 6], vals.clone()).unwrap();
        let expected = -&src;

        let tmp = tempfile::NamedTempFile::new().unwrap();
        let a = compact(vals, [4, 5, 6], &[2, 2, 3]);
        a.write_to(
            std::fs::File::create(tmp.path()).unwrap(),
            CompactParams::default(),
        )
        .unwrap();
        let len = std::fs::metadata(tmp.path()).unwrap().len();

        let mmap_arr = unsafe {
            Array::read_from_file_mmap(tmp.path(), 0, len, ArchiveValidation::default()).unwrap()
        };
        let mmap_arr = mmap_arr.into_typed::<i32>().unwrap();
        let view = -mmap_arr.view();

        let mut out_buf = Cursor::new(Vec::new());
        view.write_to(&mut out_buf, arr_params(&[2, 2, 3])).unwrap();

        let got = Array::read_from(
            Cursor::new(out_buf.into_inner()),
            None,
            ArchiveValidation::default(),
        )
        .unwrap();
        let got = got.into_typed::<i32>().unwrap().to_ndarray().unwrap();
        assert_eq!(got, expected.into_dyn());
    }

    /// A compact source behind a wrapper that does not change its data is written by copying its
    /// compressed blocks: the output is byte-identical to writing the source itself and `params` is
    /// ignored.
    #[test]
    fn write_compact_behind_wrappers_copies_blocks() {
        fn write<S: crate::StorageBase>(a: &Array<S>) -> Vec<u8> {
            let mut buf = Cursor::new(Vec::new());
            // A block shape different from the source's, ignored when the source is compact.
            a.write_to(&mut buf, arr_params(&[2, 8])).unwrap();
            buf.into_inner()
        }
        let make = || compact::<i32>((0..64).collect(), [8, 8], &[4, 4]);
        let mut expected = Cursor::new(Vec::new());
        let a = make();
        a.write_to(&mut expected, CompactParams::default()).unwrap();
        let expected = expected.into_inner();

        assert_eq!(write(&make()), expected);
        assert_eq!(write(&make().view()), expected);
        assert_eq!(write(&make().view().into_typed_dyn()), expected);
        assert_eq!(write(&make().into_any()), expected);
        assert_eq!(write(&make().into_any().into_any()), expected);
        assert_eq!(write(&make().into_any().into_typed_dyn()), expected);

        // A lazy op with the same values is re-encoded with the given params.
        assert_ne!(write(&(-(-make())).into_any()), expected);
    }
}
