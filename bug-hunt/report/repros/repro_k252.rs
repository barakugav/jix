//! K252 (run 2026-12-25-fixcheck-1): write_to and read_from disagree on which stream positions an
//! archive may occupy. `BlockArchiveWriter::start` (archive/block.rs:176-186) checks only that the
//! block data STARTS at or before i64::MAX ("an archive must end before i64::MAX"), while
//! `ArchiveReader::new` (archive/common.rs:121-127) rejects any stream whose END is past
//! i64::MAX. So an archive whose block data crosses i64::MAX is written with Ok(()) and can never
//! be read back; and an archive at offset 0, read with an explicit length, is rejected when the
//! stream holds anything past i64::MAX.
//!
//! These tests assert the CORRECT behavior (writer and reader agree), so they fail while the bug
//! exists.
use std::collections::BTreeMap;
use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};

use jix::Array;
use jix::storage::{ArchiveValidation, CompactParams};

/// An honest, sparse in-memory device: any u64 position, unwritten bytes read as 0.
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
        let n = self.end.saturating_sub(self.pos).min(buf.len() as u64) as usize;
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

/// A view of `dev` whose position 0 is `dev`'s position `base`.
struct Window<'a> {
    dev: &'a mut Sparse,
    base: u64,
}
impl Read for Window<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.dev.read(buf)
    }
}
impl Seek for Window<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let pos = match pos {
            SeekFrom::Start(n) => SeekFrom::Start(self.base + n),
            other => other,
        };
        Ok(self.dev.seek(pos)? - self.base)
    }
}

/// Header, TOC and block locations lie below i64::MAX; only the block data crosses it.
#[test]
fn write_to_and_read_from_agree_on_an_archive_crossing_i64_max() {
    let nd = ndarray::Array1::from_shape_fn(4096, |i| (i as u32).wrapping_mul(2654435761));
    let original = Array::compact_ndarray(&nd).unwrap();
    let mut probe = Cursor::new(Vec::new());
    original
        .write_to(&mut probe, CompactParams::default())
        .unwrap();
    let total = probe.get_ref().len() as u64;

    let base = i64::MAX as u64 - total / 2;
    let mut dev = Sparse {
        pos: base,
        end: base,
        ..Default::default()
    };
    let w = original.write_to(&mut dev, CompactParams::default());
    println!(
        "archive of {total} bytes at base {base}: write_to -> {w:?}, device end {} (i64::MAX = {})",
        dev.end,
        i64::MAX
    );
    // Sanity: the bytes written are a valid archive - read through a window that shifts positions
    // down by `base`, it reads back exactly. Only the absolute positions make read_from refuse it.
    if w.is_ok() {
        let mut win = Window {
            dev: &mut dev,
            base,
        };
        win.seek(SeekFrom::Start(0)).unwrap();
        let shifted = Array::read_from(&mut win, Some(total), ArchiveValidation::Strict).unwrap();
        let shifted = shifted.into_typed::<u32>().unwrap().to_ndarray().unwrap();
        assert_eq!(shifted, nd.clone().into_dyn());
        println!("the same bytes read through a window shifted by -base: round trip OK");
    }
    dev.pos = base;
    let r = Array::read_from(&mut dev, Some(total), ArchiveValidation::Strict);
    println!("read_from -> {:?}", r.as_ref().map(|a| a.shape().to_vec()));
    assert_eq!(
        w.is_ok(),
        r.is_ok(),
        "write_to accepted an archive that read_from rejects (or the other way round)"
    );
    if let Ok(r) = r {
        let back = r.into_typed::<u32>().unwrap().to_ndarray().unwrap();
        assert_eq!(back, nd.into_dyn());
    }
}

/// An archive lying entirely at small offsets, read with an explicit length, is rejected because
/// the stream holds a byte past i64::MAX.
#[test]
fn archive_at_zero_with_explicit_length_reads_whatever_lies_past_it() {
    let original = Array::compact_ndarray(&ndarray::array![1i32, 2, 3, 4]).unwrap();
    let mut dev = Sparse::default();
    original.write_to(&mut dev, CompactParams::default()).unwrap();
    let len = dev.end;
    dev.pos = (1u64 << 63) + 100;
    dev.write_all(&[1]).unwrap();
    dev.pos = 0;
    let r = Array::read_from(&mut dev, Some(len), ArchiveValidation::Strict);
    println!(
        "archive at 0 (len {len}) of a stream ending at {}: {:?}",
        dev.end,
        r.as_ref().err()
    );
    let back = r.unwrap().into_typed::<i32>().unwrap().to_ndarray().unwrap();
    assert_eq!(back, ndarray::array![1, 2, 3, 4].into_dyn());
}
