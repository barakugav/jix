use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use jix::__private::bench_util::{delta_decode, delta_encode};

/// A block layout: its shape for `n` elements, the delta dim, and a name.
struct Layout {
    name: &'static str,
    shape: fn(u32) -> Vec<u32>,
    dim: usize,
}

const LAYOUTS: &[Layout] = &[
    // A 1-d block: a running sum over the whole block (stride 1)
    Layout {
        name: "1d",
        shape: |n| vec![n],
        dim: 0,
    },
    // Along the rows of a 2-d block: short running sums (stride 1)
    Layout {
        name: "rows64",
        shape: |n| vec![n / 64, 64],
        dim: 1,
    },
    // Along the pixels of an RGB image (stride 3)
    Layout {
        name: "rgb",
        shape: |n| vec![n / 192, 64, 3],
        dim: 1,
    },
    // Along the columns of a 2-d block: one row from the row before it (stride 64)
    Layout {
        name: "cols64",
        shape: |n| vec![n / 64, 64],
        dim: 0,
    },
    // The same with narrow rows, of a vector or less for most dtypes (stride 8)
    Layout {
        name: "cols8",
        shape: |n| vec![n / 8, 8],
        dim: 0,
    },
    // The same with rows that are not a whole number of vectors for some dtypes (stride 100)
    Layout {
        name: "cols100",
        shape: |n| vec![n / 100, 100],
        dim: 0,
    },
];

fn bench_delta(c: &mut Criterion) {
    let mut group = c.benchmark_group("delta");
    group
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(1));
    for block_bytes in [4 << 10, 64 << 10, 1 << 20] {
        for itemsize in [1, 2, 4, 8] {
            for layout in LAYOUTS {
                // The largest block of the layout's shape within `block_bytes`
                let shape = (layout.shape)((block_bytes / itemsize) as u32);
                let nbytes = shape.iter().product::<u32>() as usize * itemsize;
                // Smooth data: what the filter is for
                let src = (0..nbytes)
                    .map(|i| (i / 7 + i % 3) as u8)
                    .collect::<Vec<_>>();
                let dim = layout.dim;
                let mut encoded = vec![0u8; nbytes];
                delta_encode(&src, &mut encoded, itemsize, &shape, dim);
                let mut decoded = vec![0u8; nbytes];
                delta_decode(&encoded, &mut decoded, itemsize, &shape, dim);
                assert_eq!(decoded, src);
                group.throughput(Throughput::Bytes(nbytes as u64));
                let id = format!("{}KiB/u{}/{}", block_bytes >> 10, itemsize * 8, layout.name);
                group.bench_function(BenchmarkId::new("encode", &id), |b| {
                    b.iter(|| delta_encode(black_box(&src), &mut encoded, itemsize, &shape, dim))
                });
                group.bench_function(BenchmarkId::new("decode", &id), |b| {
                    b.iter(|| {
                        delta_decode(black_box(&encoded), &mut decoded, itemsize, &shape, dim)
                    })
                });
            }
        }
    }
    group.finish();
}

criterion_group!(benches, bench_delta);
criterion_main!(benches);
