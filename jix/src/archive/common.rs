use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::{Deref, DerefMut};

use prost::Message;

use crate::archive::schema::{self, ArchiveType};
use crate::archive::version::lib_version;
use crate::error::{Error, Result, bail, ensure, error};
use crate::util::{value_as_bytes, value_from_io};

const MAGIC: &[u8; 4] = b"jix1";

#[derive(Default, Clone, Copy)]
#[repr(C)]
struct Header {
    magic: [u8; 4],
}

#[derive(Default, Clone, Copy)]
#[repr(C)]
pub(crate) struct Section {
    /// Offset in bytes from the beginning of the archive.
    pub(crate) offset: i64,
    /// Size of the section in bytes.
    pub(crate) size: u64,
}

pub(crate) struct ArchiveWriter<W> {
    writer: W,
    pub(crate) base_offset: u64,
    tmp_buf: Vec<u8>,
}
impl<W> ArchiveWriter<W> {
    pub(crate) fn new(mut writer: W, archive_type: ArchiveType) -> io::Result<Self>
    where
        W: Write + Seek,
    {
        let base_offset = writer.stream_position()?;
        let mut writer = Self {
            writer,
            base_offset,
            tmp_buf: Vec::new(),
        };

        let header = Header { magic: *MAGIC };
        writer.write_all(unsafe { value_as_bytes(&header) })?;

        let file_metadata = schema::FileMetadata {
            archive_type: archive_type as i32,
            lib_version: Some(lib_version()),
        };
        writer.write_message(&file_metadata)?;

        Ok(writer)
    }

    pub(crate) fn write_message(&mut self, message: &impl Message) -> io::Result<usize>
    where
        W: Write,
    {
        self.tmp_buf.clear();
        message
            .encode_length_delimited(&mut self.tmp_buf)
            // can't fail, vec has unlimited capacity
            .unwrap();
        let msg_len = self.tmp_buf.len();
        self.writer.write_all(&self.tmp_buf)?;
        self.tmp_buf.clear();
        Ok(msg_len)
    }

    // pub(crate) fn write_section(&mut self, data: &[u8], alignment: usize) -> io::Result<Section>
    // where
    //     W: Write + Seek,
    // {
    //     let offset = self.stream_position()?;
    //     let padded_offset = offset.next_multiple_of(alignment as u64);
    //     let padding = padded_offset - offset;
    //     if padding > 0 {
    //         self.tmp_buf.clear();
    //         self.tmp_buf.resize(padding as usize, 0);
    //         self.writer.write_all(self.tmp_buf.as_slice())?;
    //         self.tmp_buf.clear();
    //     }
    //     let offset = padded_offset;

    //     self.write_all(data)?;
    //     let size = data.len() as u64;
    //     Ok(Section {
    //         offset: offset as i64 - self.base_offset as i64,
    //         size,
    //     })
    // }
}
impl<W> Deref for ArchiveWriter<W> {
    type Target = W;
    #[inline(always)]
    fn deref(&self) -> &W {
        &self.writer
    }
}
impl<W> DerefMut for ArchiveWriter<W> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut W {
        &mut self.writer
    }
}

pub(crate) struct ArchiveReader<R> {
    reader: std::io::Take<R>,
    total_size: u64,
    tmp_buf: Vec<u8>,
}
impl<R> ArchiveReader<R> {
    pub(crate) fn new(mut reader: R, length: Option<u64>) -> Result<Self>
    where
        R: Read + Seek,
    {
        #[allow(clippy::seek_from_current)]
        let start = reader.seek(SeekFrom::Current(0)).map_err(Error::io)?;
        let end = reader.seek(SeekFrom::End(0)).map_err(Error::io)?;
        ensure!(
            end <= i64::MAX as u64,
            InvalidArgument,
            "stream position {end} is larger than i64::MAX"
        );
        reader.seek(SeekFrom::Start(start)).map_err(Error::io)?;
        let available = end.saturating_sub(start);
        let total_size = match length {
            Some(length) => {
                ensure!(
                    length <= available,
                    InvalidArgument,
                    "length {length} is larger than the {available} bytes available"
                );
                length
            }
            None => available,
        };
        let mut reader = reader.take(total_size);
        ensure!(
            reader.limit() >= size_of::<Header>() as u64,
            InvalidArchive,
            "jix file too short: length={}",
            reader.limit()
        );

        let header = unsafe { value_from_io::<Header>(&mut reader).map_err(map_read_error)? };
        ensure!(
            &header.magic == MAGIC,
            InvalidArchive,
            "invalid jix file: invalid header magic {:?}",
            header.magic
        );

        Ok(Self {
            reader,
            total_size,
            tmp_buf: Vec::new(),
        })
    }

    pub(crate) fn read_message<M>(&mut self) -> Result<M>
    where
        R: Read,
        M: Message + Default,
    {
        self.try_read_message::<M>()?.ok_or_else(|| {
            error!(
                InvalidArchive,
                "unexpected end of file while reading message"
            )
        })
    }
    pub(crate) fn try_read_message<M>(&mut self) -> Result<Option<M>>
    where
        R: Read,
        M: Message + Default,
    {
        let length = match self.read_uleb128()? {
            Some(length) => length,
            None => return Ok(None),
        };
        let msg_bytes = self.read_slice(length)?;
        let msg = M::decode(msg_bytes).map_err(|e| {
            error!(
                InvalidArchive,
                "failed to decode {}: {e}",
                std::any::type_name::<M>()
            )
        })?;
        Ok(Some(msg))
    }

    fn read_uleb128(&mut self) -> Result<Option<u64>>
    where
        R: Read,
    {
        let mut x: u64 = 0;
        for i in 0..10 {
            let b = match self.read_byte().map_err(Error::io)? {
                Some(b) => b,
                None => {
                    if i == 0 {
                        return Ok(None);
                    } else {
                        bail!(InvalidArchive, "unexpected end of file");
                    }
                }
            };
            if i == 9 && b > 1 {
                bail!(InvalidArchive, "uleb128 does not fit in u64");
            }
            x |= u64::from(b & 0x7F) << (i * 7);
            if b < 0x80 {
                return Ok(Some(x));
            }
        }
        unreachable!()
    }

    #[inline(always)]
    fn read_byte(&mut self) -> std::io::Result<Option<u8>>
    where
        R: Read,
    {
        let mut byte = 0;
        Ok(match self.reader.read(std::slice::from_mut(&mut byte))? {
            0 => None,
            _ => Some(byte),
        })
    }

    fn read_slice(&mut self, len: u64) -> Result<&[u8]>
    where
        R: Read,
    {
        self.tmp_buf.clear();
        let n = (&mut self.reader)
            .take(len)
            .read_to_end(&mut self.tmp_buf)
            .map_err(Error::io)?;
        ensure!(
            n as u64 == len,
            InvalidArchive,
            "unexpected end of file while reading message"
        );
        Ok(self.tmp_buf.as_slice())
    }

    #[inline]
    pub(crate) fn reader_mut(&mut self) -> &mut impl Read
    where
        R: Read,
    {
        &mut self.reader
    }

    // pub(crate) fn read_section(&mut self, section: &Section) -> io::Result<Vec<u8>>
    // where
    //     R: Read + Seek,
    // {
    //     let mut buf = Vec::with_capacity(section.size as usize);
    //     #[allow(clippy::uninit_vec)]
    //     unsafe {
    //         buf.set_len(section.size as usize)
    //     };
    //     self.read_section_into(section, buf.as_mut_slice())?;
    //     Ok(buf)
    // }

    pub(crate) fn read_file_meta(&mut self) -> Result<schema::FileMetadata>
    where
        R: Read,
    {
        self.read_message()
    }

    pub(crate) fn seek_relative_to_base(&mut self, offset: i64) -> io::Result<()>
    where
        R: Seek,
    {
        // Prefer seek_relative over seek as BufReader always discard its buffer on seek
        let pos_relative = offset - self.reader.stream_position()? as i64;
        self.reader.seek_relative(pos_relative)
    }

    pub(crate) fn check_section_bounds(&self, section: &Section) -> Result<()> {
        let end = u64::try_from(section.offset)
            .ok()
            .and_then(|o| o.checked_add(section.size));
        ensure!(
            end.is_some_and(|end| end <= self.total_size),
            InvalidArchive,
            "section is out of archive bounds"
        );
        Ok(())
    }
}

pub(crate) fn map_read_error(err: io::Error) -> Error {
    if err.kind() == io::ErrorKind::UnexpectedEof {
        error!(InvalidArchive, "unexpected end of file")
    } else {
        Error::io(err)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn reading_past_the_end_of_the_archive() {
        let mut reader = reader_after_metadata(&[]);
        assert!(
            reader
                .try_read_message::<schema::FileMetadata>()
                .unwrap()
                .is_none()
        );

        let mut reader = reader_after_metadata(&[]);
        let err = reader.read_message::<schema::FileMetadata>().unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArchive);
    }

    #[test]
    fn uleb128_spans_several_bytes() {
        // 300 = 0b100101100 -> two groups of seven bits, low group first with the continuation bit.
        let mut reader = reader_after_metadata(&[0xAC, 0x02]);
        assert_eq!(reader.read_uleb128().unwrap(), Some(300));
    }

    #[test]
    fn uleb128_that_never_terminates_is_an_error() {
        let mut reader = reader_after_metadata(&[0x80]);
        let err = reader.read_uleb128().unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArchive);
    }

    #[test]
    fn uleb128_longer_than_u64_is_an_error() {
        let max = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01];
        let mut reader = reader_after_metadata(&max);
        assert_eq!(reader.read_uleb128().unwrap(), Some(u64::MAX));
        for bytes in [
            &[0x80; 10][..],
            &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x02],
        ] {
            let mut reader = reader_after_metadata(bytes);
            let err = reader.read_uleb128().unwrap_err();
            assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArchive);
        }
    }

    #[test]
    fn section_bounds_overflow_is_an_error() {
        let mut reader = reader_after_metadata(&[]);
        let total_size = 100;
        reader.total_size = total_size;
        for (offset, size) in [
            (i64::MAX, (1 << 63) + 2),
            (1, u64::MAX),
            (-1, 1),
            (0, total_size + 1),
        ] {
            assert!(
                reader
                    .check_section_bounds(&Section { offset, size })
                    .is_err()
            );
        }
        assert!(
            reader
                .check_section_bounds(&Section {
                    offset: 0,
                    size: total_size
                })
                .is_ok()
        );
    }

    #[test]
    fn huge_message_length_is_an_error() {
        // A length prefix of 2^62 with no bytes after it.
        let mut reader =
            reader_after_metadata(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x40]);
        let err = reader.read_message::<schema::FileMetadata>().unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArchive);
    }

    #[test]
    fn malformed_message_is_invalid_archive() {
        // Length 1, then a lone tag byte for field 1 (varint) with no value after it.
        let mut reader = reader_after_metadata(&[0x01, 0x08]);
        let err = reader.read_message::<schema::FileMetadata>().unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArchive);
    }

    /// A reader positioned just past the file metadata that `ArchiveWriter::new` writes, with
    /// `payload` appended as the rest of the stream.
    fn reader_after_metadata(payload: &[u8]) -> ArchiveReader<Cursor<Vec<u8>>> {
        let mut buf = Cursor::new(Vec::new());
        {
            let mut writer = ArchiveWriter::new(&mut buf, schema::ArchiveType::ArrayV1).unwrap();
            // Deref/DerefMut hand out the wrapped writer.
            assert_eq!(
                writer.stream_position().unwrap(),
                (*writer).stream_position().unwrap()
            );
            writer.write_all(payload).unwrap();
        }
        let mut reader = ArchiveReader::new(Cursor::new(buf.into_inner()), None).unwrap();
        reader.read_message::<schema::FileMetadata>().unwrap();
        reader
    }
}
