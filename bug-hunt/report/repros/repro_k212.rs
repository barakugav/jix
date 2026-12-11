// K212: `Array::compact_with` copies the source's read params into the new compact array before
// `tune` runs (params.rs:348-349), so `tune`'s "read size at least one block" floor
// (params.rs:492-496) is skipped. `compact_ndarray_with` (construct.rs:108 tunes first) and an
// archive read (archive/array.rs:533-539, read_params None) get the floor. The same compressed
// array therefore reads with a different read size depending on how it was built, and a lazy
// read of the compact_with one decodes each large block about block_bytes / read_size.max times.
//
// The test asserts the correct behavior (all construction paths agree, and the read size is at
// least one block as `tune` documents), so it fails while the bug exists.
use std::io::Cursor;
use std::time::Instant;

use jix::Array;
use jix::storage::{ArchiveValidation, CompactParams, ReadParams};
use ndarray::{Array2, Ix2};

#[test]
fn compact_with_read_size_matches_other_paths() {
    // One 16 MiB block, larger than the default read size max (L2 / 2) on any common host.
    let (rows, cols) = (1024usize, 4096usize);
    let data = Array2::from_shape_fn((rows, cols), |(i, j)| ((i * 31 + j * 7) % 1000) as f32);
    let params = CompactParams::new().block_shape(&[rows as u32, cols as u32]).unwrap();
    let block_bytes = (rows * cols * 4) as u64;

    let via_ndarray = Array::compact_ndarray_with(&data, params.clone()).unwrap();
    let via_compact_with = Array::plain_ndarray(data.clone())
        .unwrap()
        .compact_with(params)
        .unwrap();
    let mut buf = Cursor::new(Vec::new());
    via_compact_with
        .write_to(&mut buf, CompactParams::default())
        .unwrap();
    let via_archive = Array::read_from(Cursor::new(buf.into_inner()), None, ArchiveValidation::Strict)
        .unwrap()
        .into_typed::<f32>()
        .unwrap();

    println!("block bytes                    {block_bytes}");
    println!("ReadParams::default()          {:?}", ReadParams::default().read_size());
    println!("compact_ndarray_with read size {:?}", via_ndarray.read_params().read_size());
    println!("compact_with read size         {:?}", via_compact_with.read_params().read_size());
    println!("archive read size              {:?}", via_archive.read_params().read_size());

    // Same compressed array, one lazy op: time it per construction path (evidence only).
    for (name, arr) in [
        ("compact_ndarray_with", &via_ndarray),
        ("compact_with", &via_compact_with),
        ("archive", &via_archive),
    ] {
        let t = Instant::now();
        let v = (arr.view() + 1.0f32).to_ndarray::<Ix2>().unwrap();
        println!("{name:20} (a + 1) read in {:?}", t.elapsed());
        assert_eq!(v[[5, 5]], data[[5, 5]] + 1.0);
    }

    assert_eq!(
        via_compact_with.read_params().read_size(),
        via_ndarray.read_params().read_size(),
        "compact_with and compact_ndarray_with of the same data and params disagree on the read size"
    );
    assert_eq!(
        via_compact_with.read_params().read_size(),
        via_archive.read_params().read_size(),
        "a compact_with array and its archive round trip disagree on the read size"
    );
    assert!(
        via_compact_with.read_params().read_size().0 >= block_bytes,
        "compact_with read size {:?} is below its {block_bytes}-byte block",
        via_compact_with.read_params().read_size()
    );
}
