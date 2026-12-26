// Verifier repro for K275 (run 2026-12-25-scan-135-3): a crafted archive whose TOC places its
// sections before the TOC moves the reader back after a successful read_from, so a sequential
// read-until-EOF loop re-reads the same archive forever.
//
// Asserts the CORRECT behavior (each successful read leaves the stream at or past the bytes it
// parsed, or the archive is rejected), so it fails while the bug exists.
use std::io::{Cursor, Seek};

use jix::Array;
use jix::storage::{ArchiveValidation, CompactParams};

/// Returns the offset of the TOC in a single archive: after the 4-byte magic and the three
/// uleb128-length-prefixed protobuf messages.
fn toc_offset(bytes: &[u8]) -> usize {
    let mut pos = 4;
    for _ in 0..3 {
        let (mut len, mut shift) = (0usize, 0);
        loop {
            let b = bytes[pos];
            pos += 1;
            len |= usize::from(b & 0x7F) << shift;
            shift += 7;
            if b < 0x80 {
                break;
            }
        }
        pos += len;
    }
    pos
}

/// An empty u8 array written by jix, with its 32 TOC bytes zeroed: both (empty) sections are at
/// offset 0, i.e. before the TOC.
fn crafted_archive() -> Vec<u8> {
    let a = Array::compact_ndarray(&ndarray::Array1::<u8>::zeros(0)).unwrap();
    let mut buf = Cursor::new(Vec::new());
    a.write_to(&mut buf, CompactParams::default()).unwrap();
    let mut bytes = buf.into_inner();
    let toc = toc_offset(&bytes);
    assert_eq!(toc + 32, bytes.len(), "the empty array has empty sections after the TOC");
    bytes[toc..toc + 32].fill(0);
    bytes
}

#[test]
fn successful_read_leaves_stream_past_the_parsed_bytes() {
    let bytes = crafted_archive();
    let total = bytes.len() as u64;
    let mut cursor = Cursor::new(bytes);
    let r = Array::read_from(&mut cursor, None, ArchiveValidation::Strict);
    let pos = cursor.stream_position().unwrap();
    println!("archive len {total}: read ok={} pos after = {pos}", r.is_ok());
    assert!(
        r.is_err() || pos >= total,
        "read_from returned Ok but left the stream at {pos}, before the end ({total}) of the \
         magic, headers and TOC it parsed"
    );
}

#[test]
fn read_until_eof_loop_terminates() {
    let one = crafted_archive();
    let total = one.len() as u64;
    let mut stream = one.clone();
    stream.extend_from_slice(&one);
    let mut cursor = Cursor::new(stream);
    let mut reads = 0;
    // The pattern of read_back_to_back_archives (jix/src/archive/array.rs:555): read arrays one
    // after another until the stream is exhausted (or a read fails).
    while cursor.stream_position().unwrap() < 2 * total {
        let r = Array::read_from(&mut cursor, None, ArchiveValidation::Strict);
        let pos = cursor.stream_position().unwrap();
        println!("read {reads}: ok={} pos after = {pos}", r.is_ok());
        if r.is_err() {
            break;
        }
        reads += 1;
        assert!(
            reads <= 2,
            "the loop does not advance: {reads} successful reads of 2 archives, stream at {pos}"
        );
    }
}
