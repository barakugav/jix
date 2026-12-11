// K215: `assign_array(.., None)` documents "None creates one for this call, with the parameters
// of the array" (array/write.rs:153-155), but builds its context from the SOURCE's read params
// (array/write.rs:197-206). The Compact write sizes its chunk buffer by `context.read_size()`
// (storage/compact.rs:959-977), so the same write into the same target allocates a buffer sized
// by whatever read size the source carries.
//
// The repro asserts the documented behavior: `None` behaves like a context made from the target's
// read params (`Context::new_for_array(&a)`). Measured through the largest single allocation.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use jix::storage::CompactParams;
use jix::{Array, Context};
use ndarray::Ix1;

struct Track;
static ON: AtomicBool = AtomicBool::new(false);
static MAX: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Track {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if ON.load(Ordering::Relaxed) {
            MAX.fetch_max(l.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static GLOBAL: Track = Track;

fn largest_alloc(f: impl FnOnce()) -> usize {
    MAX.store(0, Ordering::Relaxed);
    ON.store(true, Ordering::Relaxed);
    f();
    ON.store(false, Ordering::Relaxed);
    MAX.load(Ordering::Relaxed)
}

#[test]
fn assign_array_none_uses_the_read_params_of_the_target() {
    let n = 1u64 << 20; // 4 MiB of i32, blocks of 4 KiB
    let params = CompactParams::new().block_shape(&[1024]).unwrap();
    let mut a = Array::compact_fn_with(&[n], params.clone(), |_| 0i32).unwrap();
    // The target asks for small reads.
    a.read_params_mut().set_read_size((4096, 4096));
    // The source carries a large read size.
    let mut src = Array::compact_fn_with(&[n], params, |i| i[0] as i32).unwrap();
    src.read_params_mut().set_read_size((1 << 26, 1 << 26));

    // What the doc promises for None: a context with the read params of the target.
    let ctx = Context::new_for_array(&a).unwrap();
    let documented = largest_alloc(|| a.assign_array(&[0], &src, Some(&ctx)).unwrap());
    drop(ctx);
    let with_none = largest_alloc(|| a.assign_array(&[0], &src, None).unwrap());

    // The written values are right either way.
    let got = a.to_ndarray::<Ix1>().unwrap();
    assert!(got.iter().enumerate().all(|(i, &v)| v == i as i32));

    println!(
        "largest allocation: Some(Context::new_for_array(&a)): {documented} B, None: {with_none} B"
    );
    assert!(
        with_none <= 2 * documented,
        "assign_array(.., None) allocated {with_none} B, a context with the target's read params \
         {documented} B: None does not use the parameters of the array"
    );
}
