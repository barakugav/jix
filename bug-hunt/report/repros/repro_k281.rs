//! K281 (run 2026-12-25-scan-135-4): archive headers that `read_body` accepts but that
//! `CompactBase::new` -> `tune` rejects come back with the wrong error kind.
//!
//! `read_body` (jix/src/archive/array.rs) checks the header, then leaves three checks to `tune`
//! (jix/src/storage/params.rs): itemsize > 0, shape * itemsize fits u64, and block bytes
//! <= 2^30. A file that breaks one of them is invalid metadata, so it should fail with
//! `ErrorKind::InvalidArchive` like every other header inconsistency. It fails with
//! `UnsupportedDtype` / `InvalidShapeOperation` / `InvalidArgument` instead.
//!
//! These tests assert the CORRECT behavior (InvalidArchive), so they fail while the bug exists.
use std::io::Cursor;

use jix::Array;
use jix::error::ErrorKind;
use jix::storage::{ArchiveValidation, CompactParams};
use prost::Message;

// Local copies of the archive messages (jix/schema/proto/jix/v1/{array,dtype}.proto).
#[derive(Clone, PartialEq, ::prost::Message)]
struct ArrayHeader {
    #[prost(uint64, repeated, tag = "1")]
    shape: Vec<u64>,
    #[prost(uint64, repeated, tag = "2")]
    block_shape: Vec<u64>,
}
#[derive(Clone, PartialEq, ::prost::Message)]
struct Dtype {
    #[prost(uint32, repeated, tag = "3")]
    shape: Vec<u32>,
    #[prost(uint32, tag = "4")]
    itemsize: u32,
    #[prost(uint32, tag = "5")]
    alignment: u32,
    #[prost(oneof = "DtypeKind", tags = "1, 2")]
    kind: Option<DtypeKind>,
}
#[derive(Clone, PartialEq, ::prost::Oneof)]
enum DtypeKind {
    #[prost(message, tag = "1")]
    Scalar(DtypeScalar),
    #[prost(message, tag = "2")]
    Struct(DtypeStruct),
}
#[derive(Clone, Copy, PartialEq, ::prost::Message)]
struct DtypeScalar {
    #[prost(int32, tag = "1")]
    kind: i32,
    #[prost(int32, tag = "2")]
    endianness: i32,
}
#[derive(Clone, PartialEq, ::prost::Message)]
struct DtypeStruct {
    #[prost(message, repeated, tag = "1")]
    fields: Vec<Field>,
}
#[derive(Clone, PartialEq, ::prost::Message)]
struct Field {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(uint32, tag = "2")]
    offset: u32,
    #[prost(message, optional, tag = "3")]
    dtype: Option<Dtype>,
}
/// BlockTableHeader fields 1-3; the others (codec, filters, body description) are carried over
/// as raw bytes.
#[derive(Clone, PartialEq, ::prost::Message)]
struct TableHead {
    #[prost(message, optional, tag = "1")]
    dtype: Option<Dtype>,
    #[prost(uint64, tag = "2")]
    nitems: u64,
    #[prost(uint64, tag = "3")]
    block_size: u64,
}

struct Edit {
    header: ArrayHeader,
    table: TableHead,
    blocks_loc: Vec<u8>,
    block_data: Vec<u8>,
}

/// Write the archive of `[0u8, 1, 2, 3]`, let `edit` change its headers and sections, re-encode
/// it (layout: magic | meta | ArrayHeader | BlockTableHeader | TOC | blocks_loc | block_data)
/// and read it back with Strict validation.
fn read_edited(
    edit: impl FnOnce(&mut Edit),
) -> Result<Array<jix::storage::Compact<jix::TypeDyn>>, jix::Error> {
    let a = Array::compact_ndarray(&ndarray::array![0u8, 1, 2, 3]).unwrap();
    let mut bytes = Cursor::new(Vec::new());
    a.write_to(&mut bytes, CompactParams::default()).unwrap();
    let bytes = bytes.into_inner();
    assert_eq!(&bytes[..4], b"jix1");

    let mut pos = 4;
    let mut msgs = [&bytes[..0]; 3];
    for msg in &mut msgs {
        let len = prost::decode_length_delimiter(&bytes[pos..]).unwrap();
        pos += prost::length_delimiter_len(len);
        *msg = &bytes[pos..pos + len];
        pos += len;
    }
    let section = |i: usize| {
        let s = &bytes[pos + 16 * i..pos + 16 * (i + 1)];
        let offset = i64::from_le_bytes(s[..8].try_into().unwrap()) as usize;
        let size = u64::from_le_bytes(s[8..].try_into().unwrap()) as usize;
        bytes[offset..offset + size].to_vec()
    };
    let mut rest = Vec::new();
    let mut buf = msgs[2];
    while !buf.is_empty() {
        let start = buf;
        let (tag, wire_type) = prost::encoding::decode_key(&mut buf).unwrap();
        prost::encoding::skip_field(wire_type, tag, &mut buf, Default::default()).unwrap();
        if tag > 3 {
            rest.extend_from_slice(&start[..start.len() - buf.len()]);
        }
    }
    let mut e = Edit {
        header: ArrayHeader::decode(msgs[1]).unwrap(),
        table: TableHead::decode(msgs[2]).unwrap(),
        blocks_loc: section(0),
        block_data: section(1),
    };
    edit(&mut e);

    let mut table = e.table.encode_to_vec();
    table.extend_from_slice(&rest);
    let mut out = b"jix1".to_vec();
    prost::encode_length_delimiter(msgs[0].len(), &mut out).unwrap();
    out.extend_from_slice(msgs[0]);
    e.header.encode_length_delimited(&mut out).unwrap();
    prost::encode_length_delimiter(table.len(), &mut out).unwrap();
    out.extend_from_slice(&table);
    let loc_offset = out.len() as u64 + 32;
    let data_offset = loc_offset + e.blocks_loc.len() as u64;
    for (offset, size) in [
        (loc_offset, e.blocks_loc.len()),
        (data_offset, e.block_data.len()),
    ] {
        out.extend_from_slice(&(offset as i64).to_le_bytes());
        out.extend_from_slice(&(size as u64).to_le_bytes());
    }
    out.extend_from_slice(&e.blocks_loc);
    out.extend_from_slice(&e.block_data);
    let len = out.len() as u64;
    Array::read_from(Cursor::new(out), Some(len), ArchiveValidation::Strict)
}

#[test]
fn control_unedited_archive_reads_back() {
    let r = read_edited(|_| {}).unwrap();
    assert_eq!(
        r.into_typed::<u8>().unwrap().to_ndarray().unwrap(),
        ndarray::array![0u8, 1, 2, 3].into_dyn()
    );
}

/// One u8 block of 2^31 items (2 GiB, over BLOCK_SIZE_BYTES_MAX = 2^30): read_body only checks
/// that the block product fits u32. The single block location is kept.
#[test]
fn block_over_one_gib_is_invalid_archive() {
    let n = 1u64 << 31;
    let err = read_edited(|e| {
        e.header.shape = vec![n];
        e.header.block_shape = vec![n];
        e.table.nitems = n;
        e.table.block_size = n;
    })
    .unwrap_err();
    eprintln!("block over 1 GiB: {:?}: {err}", err.kind());
    assert_eq!(err.kind(), ErrorKind::InvalidArchive, "{err}");
}

/// An empty struct dtype (itemsize 0) passes Dtype::from_proto; only tune rejects it.
#[test]
fn empty_struct_dtype_is_invalid_archive() {
    let err = read_edited(|e| {
        e.table.dtype = Some(Dtype {
            shape: vec![],
            itemsize: 0,
            alignment: 1,
            kind: Some(DtypeKind::Struct(DtypeStruct { fields: vec![] })),
        });
    })
    .unwrap_err();
    eprintln!("empty struct dtype: {:?}: {err}", err.kind());
    assert_eq!(err.kind(), ErrorKind::InvalidArchive, "{err}");
}

/// shape * itemsize overflows u64 although shape, padded nitems and the block item count all fit:
/// a u8 dtype with inner shape [65535] (itemsize 65535), blocks of 2^32 - 1 items and 65538
/// blocks, every location (0, 0) and an empty data section.
#[test]
fn shape_bytes_overflow_is_invalid_archive() {
    let b = u32::MAX as u64;
    let nblocks = 65538u64;
    let s = nblocks * b;
    assert!(s.checked_mul(65535).is_none());
    let err = read_edited(|e| {
        e.header.shape = vec![s];
        e.header.block_shape = vec![b];
        e.table.nitems = s;
        e.table.block_size = b;
        let mut dtype = e.table.dtype.clone().unwrap();
        dtype.shape = vec![65535];
        dtype.itemsize = 65535;
        e.table.dtype = Some(dtype);
        e.blocks_loc = vec![0u8; nblocks as usize * 12];
        e.block_data = Vec::new();
    })
    .unwrap_err();
    eprintln!("shape bytes overflow: {:?}: {err}", err.kind());
    assert_eq!(err.kind(), ErrorKind::InvalidArchive, "{err}");
}
