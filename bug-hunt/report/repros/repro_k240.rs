// Repro for K240 (run 2026-12-11-scan-129-9).
//
// `jix::scalar::Variance` is a public, safe, unsealed trait with an unconstrained `type State`.
// When `size_of::<State>() == output itemsize` and the State alignment fits the output buffer,
// the reduction driver folds the states straight into the caller's push buffer
// (jix/src/ops/reduction/common.rs:513-528). If the read then fails (an inner Err) or a user
// kernel method panics, the caller's `&mut [u8]` keeps the raw State bytes - including the
// State's padding, which a typed write of the State leaves uninitialized. Reading the caller's
// own buffer in safe code is then UB.
//
// Detection: ONLY under Miri (`python jix/run_miri.py --all-features --test
// repro_k240`). A native debug build reads whatever garbage the padding
// holds and cannot tell; the tests print the bytes. Each test asserts the correct behavior: after
// a failed read the caller's buffer holds initialized bytes (reading them is not UB).
use jix::Array;
use jix::dtype::Dtyped;

#[derive(Clone, Copy, Dtyped)]
#[repr(C)]
struct Num {
    v: u32,
}

// State (u32, u16): 8 bytes, 2 of them padding, align 4. Output [u32; 2]: 8 bytes, align 4.
impl jix::scalar::Variance for Num {
    type Output = [u32; 2];
    type State = (u32, u16);
    fn init() -> (u32, u16) {
        (0, 0)
    }
    fn update(s: (u32, u16), x: Num) -> (u32, u16) {
        // A panic here exercises the unwinding path (test 2); never for the Err test's data.
        assert!(x.v != 7, "user kernel panics on 7");
        (s.0 + 1, s.1)
    }
    fn merge_states(a: (u32, u16), b: (u32, u16)) -> (u32, u16) {
        (a.0 + b.0, a.1 | b.1)
    }
    fn finalize(s: (u32, u16), _ddof: f64, _nitems: u64, _sqrt: bool) -> [u32; 2] {
        [s.0, 0]
    }
}

#[repr(align(8))]
struct Aligned([u8; 8]);

fn read_all(buf: &[u8]) -> u32 {
    // Typed reads of every byte of the caller's own buffer: UB if any byte is uninitialized.
    buf.iter().map(|&b| b as u32).sum()
}

#[test]
fn failed_read_leaves_buffer_initialized() {
    // 4 elements; the divisor is 0 only at the last one, so the first tile folds into `buf` and
    // the second tile's inner read fails with ErrorKind::Arithmetic.
    let a = Array::compact_ndarray(&ndarray::arr1(&[1u32; 4])).unwrap();
    let b = Array::compact_ndarray(&ndarray::arr1(&[1u32, 1, 1, 0])).unwrap();
    let v = (a / b).transmute_elements::<Num>().var(0usize, 0.0);
    let mut ctx = jix::Context::new_for_array(&v).unwrap();
    ctx.read_params_mut().set_read_size((4, 8)); // 2 u32 items per tile

    let mut aligned = Aligned([0xAA; 8]);
    let buf = &mut aligned.0;
    let res = v.to_buf_slice(&[], buf, Some(&ctx));
    println!("read result: {:?}", res.as_ref().map(|_| ()));
    assert!(res.is_err(), "the inner read must fail with the division by zero");
    // Correct behavior: the destination is unspecified but initialized.
    let s = read_all(buf);
    println!("bytes after the failed read: {:?} (sum {s})", &buf[..]);
}

#[test]
fn panicking_kernel_leaves_buffer_initialized() {
    // No inner error: the user's `update` panics on the 4th item (second tile), the caller
    // catches the panic and looks at its buffer.
    let a = Array::compact_ndarray(&ndarray::arr1(&[1u32, 1, 1, 7])).unwrap();
    let v = a.transmute_elements::<Num>().var(0usize, 0.0);
    let mut ctx = jix::Context::new_for_array(&v).unwrap();
    ctx.read_params_mut().set_read_size((4, 8));

    let mut aligned = Aligned([0xAA; 8]);
    let buf = &mut aligned.0;
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = v.to_buf_slice(&[], &mut *buf, Some(&ctx));
    }));
    assert!(caught.is_err(), "the user kernel must panic");
    let s = read_all(buf);
    println!("bytes after the caught panic: {:?} (sum {s})", &buf[..]);
}
