//! EXPERIMENTAL probe: heap allocations per small read, with and without reusing the scratch
//! buffers between reads. The companion of `benches/thread_alloc.rs`, which has the careful
//! timings; this one counts allocations through a counting global allocator, and prints the
//! best and median ns/read of rounds of the modes interleaved, which holds up better than
//! criterion's back-to-back runs on a noisy shared host. The speedup is of the best times.
//!
//! ```text
//! cargo run --release --example thread_alloc_probe
//! ```
//!
//! Modes:
//! - `get/fresh` - `Array::get` as on main: a context per call, fresh scratch buffers.
//! - `get/thread_pool` - `Array::get` with the experimental thread-local buffer pool.
//! - `slice/fresh` - `to_buf_slice(.., None)` of a 1x1 region: a context per call, like `get`.
//! - `slice/explicit_ctx` - `to_buf_slice(.., Some(&ctx))` with one long-lived `Context`.

#[path = "../benches/common/thread_alloc.rs"]
mod scenarios;

use std::alloc::{GlobalAlloc, Layout, System};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use jix::__private::set_thread_pool_retain_bytes;
use jix::{Array, Context, Storage};

use crate::scenarios::{Positions, RETAIN_BYTES, ScenarioVisitor, for_each_scenario};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(new_size as u64, Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static GLOBAL: Counting = Counting;

/// Rounds per mode. The modes run interleaved, round by round over the same positions, so a
/// slow phase of a noisy host hits all of them alike.
const ROUNDS: usize = 30;
/// Target duration of one round of one mode.
const ROUND_NS: f64 = 10e6;

struct Mode<'a> {
    name: &'static str,
    retain_bytes: usize,
    read: Box<dyn FnMut(usize) + 'a>,
}

struct Stats {
    allocs: f64,
    kib: f64,
    best_ns: f64,
    median_ns: f64,
}

/// Time per read of `n` reads from position `start`.
fn run_round(mode: &mut Mode<'_>, start: usize, n: usize) -> f64 {
    set_thread_pool_retain_bytes(mode.retain_bytes);
    (mode.read)(start); // untimed: lets the thread pool, when on, take its buffers
    let t = Instant::now();
    for i in start..start + n {
        (mode.read)(i);
    }
    let ns = t.elapsed().as_nanos() as f64 / n as f64;
    set_thread_pool_retain_bytes(0);
    ns
}

fn measure(modes: &mut [Mode<'_>]) -> Vec<Stats> {
    let counts: Vec<(f64, f64)> = modes
        .iter_mut()
        .map(|mode| {
            set_thread_pool_retain_bytes(mode.retain_bytes);
            for i in 0..100 {
                (mode.read)(i);
            }
            let (allocs0, bytes0) = (ALLOCS.load(Relaxed), ALLOC_BYTES.load(Relaxed));
            const N: usize = 200;
            for i in 0..N {
                (mode.read)(i);
            }
            set_thread_pool_retain_bytes(0);
            let allocs = (ALLOCS.load(Relaxed) - allocs0) as f64 / N as f64;
            let kib = (ALLOC_BYTES.load(Relaxed) - bytes0) as f64 / N as f64 / 1024.0;
            (allocs, kib)
        })
        .collect();

    let estimate = run_round(&mut modes[0], 0, 50);
    let n = ((ROUND_NS / estimate) as usize).clamp(16, 1 << 20);
    let mut times = vec![Vec::with_capacity(ROUNDS); modes.len()];
    for round in 0..ROUNDS {
        for (mode, times) in modes.iter_mut().zip(&mut times) {
            times.push(run_round(mode, round * n, n));
        }
    }

    counts
        .into_iter()
        .zip(times)
        .map(|((allocs, kib), mut times)| {
            times.sort_by(f64::total_cmp);
            Stats {
                allocs,
                kib,
                best_ns: times[0],
                median_ns: times[times.len() / 2],
            }
        })
        .collect()
}

/// `to_buf_slice` of the `i`-th 1x1 region into a buffer of its own.
fn slice_reader<'a, S: Storage>(
    array: &'a Array<S>,
    regions: &'a [Vec<Range<u64>>],
    ctx: Option<&'a Context>,
) -> impl FnMut(usize) + 'a {
    let itemsize = array.dtype().itemsize() as usize;
    let mut out = [0u64; 2];
    move |i| {
        let buf =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), itemsize) };
        array
            .to_buf_slice(&regions[i % regions.len()], buf, ctx)
            .unwrap();
    }
}

struct Probe;

impl ScenarioVisitor for Probe {
    fn visit<S: Storage>(&mut self, name: &str, array: &Array<S>, positions: &Positions) {
        let (indices, regions) = (&positions.indices, &positions.regions);
        let get = |i: usize| {
            std::hint::black_box(array.get(&indices[i % indices.len()]).unwrap());
        };
        let ctx = Context::new_for_array(array).unwrap();
        let mut modes = [
            Mode {
                name: "get/fresh",
                retain_bytes: 0,
                read: Box::new(get),
            },
            Mode {
                name: "get/thread_pool",
                retain_bytes: RETAIN_BYTES,
                read: Box::new(get),
            },
            Mode {
                name: "slice/fresh",
                retain_bytes: 0,
                read: Box::new(slice_reader(array, regions, None)),
            },
            Mode {
                name: "slice/explicit_ctx",
                retain_bytes: 0,
                read: Box::new(slice_reader(array, regions, Some(&ctx))),
            },
        ];
        let stats = measure(&mut modes);
        let base = stats[0].best_ns;
        for (mode, s) in modes.iter().zip(&stats) {
            println!(
                "| {name:<38} | {:<18} | {:>6.2} | {:>9.1} | {:>8.0} | {:>8.0} | {:>6.2}x |",
                mode.name,
                s.allocs,
                s.kib,
                s.best_ns,
                s.median_ns,
                base / s.best_ns
            );
        }
    }
}

fn main() {
    println!(
        "| {:<38} | {:<18} | {:>6} | {:>9} | {:>8} | {:>8} | {:>7} |",
        "scenario", "mode", "allocs", "KiB alloc", "best ns", "med ns", "speedup"
    );
    println!(
        "|{:-<40}|{:-<20}|{:->8}|{:->11}|{:->10}|{:->10}|{:->9}|",
        "", "", ":", ":", ":", ":", ":"
    );
    for_each_scenario(&mut Probe);
}
