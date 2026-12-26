//! K259 (run 2026-12-25-fixcheck-2): a read nested in another read on the SAME `Context` skips
//! its own lock scope (`Context::needs_lock_scope`, jix/src/storage/lock.rs:379-382, is false
//! while the outer scope's lock map is non-empty), so a mutable array outside the outer read's
//! tree is locked per `read_data` call and the nested read is torn by a concurrent write.
//!
//! The tests assert the CORRECT behavior (the nested read is a snapshot, as a top-level read or a
//! nested read on another context is), so they fail while the bug exists.
//!
//! Deterministic: after the first piece of `b` is read, the gate asks a writer thread to set `b`
//! to ones and waits until the write is done, or 1 s if the write is (correctly) blocked by the
//! read lock. With the bug the write is never blocked, so every later piece reads ones.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use jix::storage::{Compact, CompactParams, StorageRwLock};
use jix::{Array, Context};
use ndarray::Array1;

const N: usize = 1024;

type Shared = Array<Arc<StorageRwLock<Compact<i32>>>>;

fn params() -> CompactParams {
    CompactParams::new().block_shape(&[64]).unwrap()
}

fn shared(n: usize) -> Shared {
    let mut c = Array::compact_ndarray_with(&Array1::<i32>::zeros(n), params()).unwrap();
    c.read_params_mut().set_read_size((16, 64));
    Array::from_storage(Arc::new(StorageRwLock::new(c.into_storage())))
}

fn context() -> Context {
    let mut ctx = Context::new().unwrap();
    ctx.read_params_mut().set_read_size((16, 64));
    ctx
}

/// `b.map(id)` whose first element starts a writer that sets `b` to ones, and waits for the write
/// to finish (at most 1 s), so a write that is not blocked lands before the next piece.
fn gated(b: &Shared) -> (impl Fn(i32) -> i32 + use<>, JoinHandle<()>) {
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let mut w = b.clone();
    let writer = std::thread::spawn(move || {
        go_rx.recv().unwrap();
        w.assign_ndarray(&[0], &Array1::<i32>::ones(N)).unwrap();
        let _ = done_tx.send(());
    });
    let started = AtomicBool::new(false);
    let done_rx = Mutex::new(done_rx);
    let gate = move |x: i32| {
        if !started.swap(true, Ordering::Relaxed) {
            go_tx.send(()).unwrap();
            let _ = done_rx.lock().unwrap().recv_timeout(Duration::from_secs(1));
        }
        x
    };
    (gate, writer)
}

fn count(v: &[i32]) -> (usize, usize) {
    (
        v.iter().filter(|&&x| x == 0).count(),
        v.iter().filter(|&&x| x == 1).count(),
    )
}

fn to_vec(buf: &[u8]) -> Vec<i32> {
    buf.chunks(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Control: the same read of `b` at top level on `ctx` is a snapshot (passes).
#[test]
fn control_top_level_read_is_a_snapshot() {
    let b = shared(N);
    let ctx = context();
    let (gate, writer) = gated(&b);
    let mut buf = vec![0u8; N * 4];
    b.clone()
        .map(gate)
        .to_buf_slice(&[0..N as u64], &mut buf, Some(&ctx))
        .unwrap();
    writer.join().unwrap();
    let (zeros, ones) = count(&to_vec(&buf));
    println!("top level: zeros={zeros} ones={ones}");
    assert_eq!((zeros, ones), (N, 0));
}

/// The read of `b`, nested in a read of another mutable array `a` on the SAME context.
#[test]
fn nested_read_on_same_context_is_a_snapshot() {
    let a = shared(1);
    let b = shared(N);
    let ctx = context();
    let ctx = &ctx;
    let got = Mutex::new(None);
    let outer = a.clone().map(|x: i32| {
        let (gate, writer) = gated(&b);
        let mut buf = vec![0u8; N * 4];
        b.clone()
            .map(gate)
            .to_buf_slice(&[0..N as u64], &mut buf, Some(ctx))
            .unwrap();
        *got.lock().unwrap() = Some((to_vec(&buf), writer));
        x
    });
    let mut buf = [0u8; 4];
    outer.to_buf_slice(&[0..1], &mut buf, Some(ctx)).unwrap();
    let (got, writer) = got.into_inner().unwrap().unwrap();
    writer.join().unwrap();
    let (zeros, ones) = count(&got);
    println!("nested, same context: zeros={zeros} ones={ones}");
    assert_eq!(
        (zeros, ones),
        (N, 0),
        "torn nested read: {zeros} zeros and {ones} ones"
    );
}

/// `assign_array` from `b`, nested in a read of `a` on the SAME context (write.rs:210 skips the
/// source's lock scope the same way): the chunked copy into `c` is torn.
#[test]
fn nested_assign_array_on_same_context_copies_a_snapshot() {
    let a = shared(1);
    let b = shared(N);
    let ctx = context();
    let ctx = &ctx;
    let c =
        Mutex::new(Array::compact_ndarray_with(&Array1::<i32>::from_elem(N, 7), params()).unwrap());
    let writer_slot = Mutex::new(None);
    let outer = a.clone().map(|x: i32| {
        let (gate, writer) = gated(&b);
        c.lock()
            .unwrap()
            .assign_array(&[0], &b.clone().map(gate), Some(ctx))
            .unwrap();
        *writer_slot.lock().unwrap() = Some(writer);
        x
    });
    let mut buf = [0u8; 4];
    outer.to_buf_slice(&[0..1], &mut buf, Some(ctx)).unwrap();
    writer_slot.into_inner().unwrap().unwrap().join().unwrap();
    let got = c
        .into_inner()
        .unwrap()
        .to_ndarray::<ndarray::Ix1>()
        .unwrap()
        .to_vec();
    let (zeros, ones) = count(&got);
    println!("nested assign_array, same context: zeros={zeros} ones={ones}");
    assert_eq!(
        (zeros, ones),
        (N, 0),
        "torn nested assign_array copy: {zeros} zeros and {ones} ones"
    );
}

/// Control: the same nested read on ANOTHER context opens its own scope (passes).
#[test]
fn control_nested_read_on_other_context_is_a_snapshot() {
    let a = shared(1);
    let b = shared(N);
    let ctx = context();
    let ctx2 = context();
    let ctx2 = &ctx2;
    let got = Mutex::new(None);
    let outer = a.clone().map(|x: i32| {
        let (gate, writer) = gated(&b);
        let mut buf = vec![0u8; N * 4];
        b.clone()
            .map(gate)
            .to_buf_slice(&[0..N as u64], &mut buf, Some(ctx2))
            .unwrap();
        *got.lock().unwrap() = Some((to_vec(&buf), writer));
        x
    });
    let mut buf = [0u8; 4];
    outer.to_buf_slice(&[0..1], &mut buf, Some(&ctx)).unwrap();
    let (got, writer) = got.into_inner().unwrap().unwrap();
    writer.join().unwrap();
    let (zeros, ones) = count(&got);
    println!("nested, other context: zeros={zeros} ones={ones}");
    assert_eq!((zeros, ones), (N, 0));
}
