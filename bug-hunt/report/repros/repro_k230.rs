// K230 (run 2026-12-11-scan-129-5): every Compact write calls BlockTable::shrink_data
// (jix/src/storage/compact.rs:911), which sums the lengths of ALL block locations
// (jix/src/storage/block.rs:438-448) to decide whether to repack. A one-element `set` touches one
// block, but its cost grows linearly with the number of blocks of the array.
//
// The test asserts the expected behavior (a one-element set costs about the same whatever the
// array size, like `get`), so it fails while the bug exists. Wall-clock timing: it takes the
// minimum over several batches and allows a 3x margin.
use std::hint::black_box;
use std::time::Instant;

use jix::Array;
use jix::storage::CompactParams;

const BLOCK: u32 = 16;

fn make(n: u64) -> Array<jix::storage::Compact<i32>> {
    Array::compact_fn(&[n], |_| 0i32)
        .unwrap()
        .compact_with(CompactParams::new().block_shape(&[BLOCK]).unwrap())
        .unwrap()
}

/// Minimum over `batches` of the mean time of one `set` (us), at scattered indices.
fn per_set_us(a: &mut Array<jix::storage::Compact<i32>>, n: u64, batches: u64, per: u64) -> f64 {
    // Warm up: the first append may grow (reallocate) the block data buffer
    a.set(&[0], 1).unwrap();
    let mut best = f64::INFINITY;
    for b in 0..batches {
        let t = Instant::now();
        for i in 0..per {
            let k = b * per + i;
            a.set(&[(k * 7919) % n], k as i32).unwrap();
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e6 / per as f64);
    }
    best
}

fn per_get_us(a: &Array<jix::storage::Compact<i32>>, n: u64, count: u64) -> f64 {
    let t = Instant::now();
    let mut acc = 0i64;
    for k in 0..count {
        acc += a.get(&[(k * 7919) % n]).unwrap() as i64;
    }
    black_box(acc);
    t.elapsed().as_secs_f64() * 1e6 / count as f64
}

/// The cost (us) of summing a `len: u32` field over `nblocks` 12-byte entries, as shrink_data does.
fn scan_us(nblocks: usize) -> f64 {
    let table: Vec<[u32; 3]> = (0..nblocks as u32).map(|i| [i, 0, 17]).collect();
    let reps = 20;
    let t = Instant::now();
    for _ in 0..reps {
        let used: u64 = black_box(&table).iter().map(|e| e[2] as u64).sum();
        black_box(used);
    }
    t.elapsed().as_secs_f64() * 1e6 / reps as f64
}

#[test]
fn set_cost_does_not_grow_with_block_count() {
    let small_n = 1u64 << 14; // 1024 blocks
    let large_n = 1u64 << 22; // 262144 blocks

    let mut small = make(small_n);
    let mut large = make(large_n);

    let set_small = per_set_us(&mut small, small_n, 5, 100);
    let set_large = per_set_us(&mut large, large_n, 5, 100);
    let get_small = per_get_us(&small, small_n, 2000);
    let get_large = per_get_us(&large, large_n, 2000);

    let nb_small = (small_n / BLOCK as u64) as usize;
    let nb_large = (large_n / BLOCK as u64) as usize;
    println!(
        "nblocks={nb_small:>7}: per-set={set_small:8.2} us  per-get={get_small:6.2} us  \
         scan-of-table={:8.2} us",
        scan_us(nb_small)
    );
    println!(
        "nblocks={nb_large:>7}: per-set={set_large:8.2} us  per-get={get_large:6.2} us  \
         scan-of-table={:8.2} us",
        scan_us(nb_large)
    );
    println!(
        "set ratio large/small = {:.1}x, extra per set = {:.2} us",
        set_large / set_small,
        set_large - set_small
    );

    // The data stays correct
    assert_eq!(large.get(&[(499 * 7919) % large_n]).unwrap(), 499);

    // A one-element set touches one block, so its cost should not depend on the array size
    assert!(
        set_large < 3.0 * set_small,
        "a one-element set on a {nb_large}-block array costs {set_large:.2} us, \
         {:.1}x the {set_small:.2} us on a {nb_small}-block array",
        set_large / set_small
    );
}
