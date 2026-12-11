//! K222 (run 2026-12-11-scan-129-4): archive reader/writer do unchecked arithmetic on stream
//! positions, so a `Read + Seek` / `Write + Seek` whose positions are >= 2^63 (or straddle it)
//! panics with "attempt to subtract/add with overflow" in a debug build instead of returning an
//! `Err` (reader) or round-tripping (writer). Release builds wrap instead.
//!
//! These tests assert the CORRECT behavior, so they fail (panic) while the bug exists.

use std::collections::BTreeMap;
use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};

use jix::Array;
use jix::storage::{ArchiveValidation, CompactParams};
use ndarray::array;

/// A std `Cursor` may legally sit past the end of its data, at any u64 position. Reading an
/// archive from there must report "too short", not panic.
/// Panics at jix/src/archive/common.rs:123 (`start as i64 - end as i64`).
#[test]
fn read_from_cursor_positioned_at_2_pow_63_returns_err() {
    let original = Array::compact_ndarray(&array![1i32, 2, 3, 4]).unwrap();
    let mut buf = Cursor::new(Vec::new());
    original.write_to(&mut buf, CompactParams::default()).unwrap();
    let bytes = buf.into_inner();

    let mut reader = Cursor::new(bytes.as_slice());
    reader.set_position(1 << 63);
    let result = Array::read_from(reader, None, ArchiveValidation::default());
    assert!(result.is_err(), "expected Err for a reader past its end");
}

/// An honest sparse in-memory device: every u64 position is addressable, writes land where the
/// position says, reads return what was written (zeros elsewhere), and its end is the highest
/// position written. Nothing about it lies.
#[derive(Default)]
struct Sparse {
    pos: u64,
    end: u64,
    data: BTreeMap<u64, u8>,
}

impl Write for Sparse {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        for (i, b) in buf.iter().enumerate() {
            self.data.insert(self.pos + i as u64, *b);
        }
        self.pos += buf.len() as u64;
        self.end = self.end.max(self.pos);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Read for Sparse {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = (self.end.saturating_sub(self.pos)).min(buf.len() as u64) as usize;
        for (i, b) in buf[..n].iter_mut().enumerate() {
            *b = self.data.get(&(self.pos + i as u64)).copied().unwrap_or(0);
        }
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for Sparse {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let new = match pos {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::Current(d) => self.pos.checked_add_signed(d),
            SeekFrom::End(d) => self.end.checked_add_signed(d),
        };
        self.pos = new.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "bad seek"))?;
        Ok(self.pos)
    }
}

/// An archive written at a base just below 2^63 crosses 2^63 inside the archive. All section
/// offsets are relative to the base and small, so this must round-trip.
/// Panics at jix/src/archive/block.rs:214 (`blocks_loc_offset as i64 - base_offset as i64`).
#[test]
fn write_to_and_read_from_straddling_2_pow_63_round_trips() {
    let base = (1u64 << 63) - 8;
    let original = Array::compact_ndarray(&array![1i32, 2, 3, 4]).unwrap();

    let mut dev = Sparse {
        pos: base,
        end: base,
        ..Default::default()
    };
    original
        .write_to(&mut dev, CompactParams::default())
        .expect("write_to an archive straddling 2^63 should succeed");

    dev.pos = base;
    let loaded = Array::read_from(&mut dev, None, ArchiveValidation::default())
        .expect("read_from an archive straddling 2^63 should succeed")
        .into_typed::<i32>()
        .unwrap();
    assert_eq!(loaded.to_ndarray().unwrap(), array![1i32, 2, 3, 4].into_dyn());
}
