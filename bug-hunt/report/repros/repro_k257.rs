// Repro for K257 (run 2026-12-25-fixcheck-2).
//
// A malformed archive whose filter chain does not fit its block shape is a corrupt file, so the
// reader should report ErrorKind::InvalidArchive (the kind every other structural check of the
// archive reader returns, and the one ErrorKind's docs give for "invalid metadata values").
// Today the chain is checked only in CompactBase::new -> compute_filters_input_layout
// (jix/src/codec/filter.rs:179-213), with the InvalidArgument meant for user-supplied params.
//
// Each test writes a valid archive, patches its filter list in place (same byte length) so it no
// longer fits the block, and reads it back. They assert the CORRECT kind, so they fail while the
// bug exists.
use std::io::Cursor;

use jix::Array;
use jix::error::ErrorKind;
use jix::storage::{ArchiveValidation, CompactParams, Filter};
use ndarray::{ArrayD, IxDyn};

fn archive_bytes(shape: &[usize], filters: &[Filter]) -> Vec<u8> {
    let n: usize = shape.iter().product();
    let nd = ArrayD::from_shape_vec(IxDyn(shape), (0..n as u16).collect()).unwrap();
    let params = CompactParams::new().filters(filters).unwrap();
    let a = Array::compact_ndarray_with(&nd, params).unwrap();
    let mut buf = Cursor::new(Vec::new());
    a.write_to(&mut buf, CompactParams::default()).unwrap();
    let bytes = buf.into_inner();
    // The unpatched archive reads back fine.
    Array::read_from(Cursor::new(bytes.clone()), None, ArchiveValidation::Strict).unwrap();
    bytes
}

fn patch(bytes: &mut [u8], from: &[u8], to: &[u8]) {
    assert_eq!(from.len(), to.len());
    let hits: Vec<usize> = (0..=bytes.len() - from.len())
        .filter(|&i| &bytes[i..i + from.len()] == from)
        .collect();
    assert_eq!(hits.len(), 1, "pattern {from:02x?} found {} times", hits.len());
    bytes[hits[0]..hits[0] + to.len()].copy_from_slice(to);
}

fn read_err_kind(bytes: Vec<u8>) -> (ErrorKind, String) {
    let err = Array::read_from(Cursor::new(bytes), None, ArchiveValidation::Strict).unwrap_err();
    println!("{:?}: {err}", err.kind());
    (err.kind(), err.to_string())
}

#[test]
fn delta_dim_out_of_range_is_invalid_archive() {
    let mut bytes = archive_bytes(&[8, 8], &[Filter::Delta { dim: 1 }]);
    // BlockTableHeader.filters[0] = Filter { delta: DeltaFilter { dim: 1, kind: UNSIGNED } }
    patch(
        &mut bytes,
        &[0x2a, 0x06, 0x1a, 0x04, 0x08, 0x01, 0x10, 0x01],
        &[0x2a, 0x06, 0x1a, 0x04, 0x08, 0x05, 0x10, 0x01], // dim 5 of a 2-dim block
    );
    let (kind, msg) = read_err_kind(bytes);
    assert_eq!(kind, ErrorKind::InvalidArchive, "{msg}");
}

#[test]
fn dim_permute_of_wrong_rank_is_invalid_archive() {
    let dims = jix::storage::DimPermutation::from_slice(&[1, 0, 2]).unwrap();
    let mut bytes = archive_bytes(&[2, 4, 8], &[Filter::DimPermute { dims }]);
    // Filter { rearrange: RearrangeFilter { permute: [1, 0, 2] } }; rewrite the packed permute as
    // [1, 0] (the 1 as the non-minimal 2-byte varint 81 00) to keep the length.
    patch(
        &mut bytes,
        &[0x22, 0x05, 0x1a, 0x03, 0x01, 0x00, 0x02],
        &[0x22, 0x05, 0x1a, 0x03, 0x81, 0x00, 0x00],
    );
    let (kind, msg) = read_err_kind(bytes);
    assert_eq!(kind, ErrorKind::InvalidArchive, "{msg}");
}

#[test]
fn filter_after_byte_shuffle_of_8_dim_block_is_invalid_archive() {
    let shape = [1, 1, 1, 1, 1, 1, 4, 8];
    let mut bytes = archive_bytes(&shape, &[Filter::Delta { dim: 0 }, Filter::ByteShuffle]);
    // Swap the two filters: [Delta { dim: 0 }, ByteShuffle] -> [ByteShuffle, Delta { dim: 0 }]
    // (proto3 omits the zero dim: Filter { delta: DeltaFilter { kind: UNSIGNED } } = 1a 02 10 01)
    patch(
        &mut bytes,
        &[0x2a, 0x04, 0x1a, 0x02, 0x10, 0x01, 0x2a, 0x02, 0x0a, 0x00],
        &[0x2a, 0x02, 0x0a, 0x00, 0x2a, 0x04, 0x1a, 0x02, 0x10, 0x01],
    );
    let (kind, msg) = read_err_kind(bytes);
    assert_eq!(kind, ErrorKind::InvalidArchive, "{msg}");
}
