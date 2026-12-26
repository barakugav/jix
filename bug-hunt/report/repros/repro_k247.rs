// K247 (run 2026-12-25-fixcheck-1): the K231 fix bounds the scalar splat per op (a scalar of
// <= 256 B is still splatted into [T2; N]), not per fused pipeline. A u8 array runs 512 lanes on
// AVX-512, so each fused scalar op makes a 128 KiB splat plus its by-value copies, and in a debug
// build every op of the chain is inlined into one frame. Three chained 256 B scalar ops overflow a
// 2 MiB thread.
//
// CRASHES THE PROCESS (stack overflow -> SIGABRT) in debug builds on an AVX-512 host while the bug
// exists, which also kills the other tests of this binary. Run one test per process:
//
//   cargo test --manifest-path jix/Cargo.toml --all-features \
//       --test repro_k247 -- --exact <test name> --nocapture
//
// `chain3_scalar_256b_on_2mib_thread` asserts the correct behavior (fails while the bug exists);
// the two controls pass: one 256 B op alone, and the same chain with a 257 B scalar (applied one
// element at a time by the fix).
use jix::Array;
use jix::dtype::Dtyped;
use ndarray::{Array1, Ix1};

macro_rules! table {
    ($T:ident, $n:expr) => {
        #[derive(Clone, Copy, Dtyped)]
        #[repr(C)]
        struct $T {
            bits: [u8; $n],
        }
        impl jix::scalar::BitAnd<$T> for u8 {
            type Output = u8;
            fn bitand(self, rhs: $T) -> u8 {
                self & rhs.bits[self as usize % $n]
            }
        }
        impl $T {
            fn new() -> Self {
                let mut t = $T { bits: [0; $n] };
                for (i, b) in t.bits.iter_mut().enumerate() {
                    *b = (i * 7 + 3) as u8;
                }
                t
            }
        }
    };
}
table!(T256, 256);
table!(T257, 257);

fn input() -> Array1<u8> {
    Array1::from_iter((0..4096u32).map(|i| i as u8))
}

fn expected<const W: usize>(bits: &[u8; W], depth: usize) -> Array1<u8> {
    input().mapv(|mut x| {
        for _ in 0..depth {
            x &= bits[x as usize % W];
        }
        x
    })
}

/// Runs `f` on a thread with the default stack size of spawned threads (2 MiB).
fn on_2mib_thread(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn chain3_scalar_256b_on_2mib_thread() {
    on_2mib_thread(|| {
        let a = Array::compact_ndarray(&input()).unwrap();
        let t = T256::new();
        let got = (((a & t) & t) & t).to_ndarray::<Ix1>().unwrap();
        assert_eq!(got, expected(&t.bits, 3));
    });
}

#[test]
fn control_single_scalar_256b_on_2mib_thread() {
    on_2mib_thread(|| {
        let a = Array::compact_ndarray(&input()).unwrap();
        let t = T256::new();
        let got = (a & t).to_ndarray::<Ix1>().unwrap();
        assert_eq!(got, expected(&t.bits, 1));
    });
}

#[test]
fn control_chain3_scalar_257b_on_2mib_thread() {
    on_2mib_thread(|| {
        let a = Array::compact_ndarray(&input()).unwrap();
        let t = T257::new();
        let got = (((a & t) & t) & t).to_ndarray::<Ix1>().unwrap();
        assert_eq!(got, expected(&t.bits, 3));
    });
}

/// Same as `chain3_scalar_256b_on_2mib_thread` with 8 chained ops: also aborts in debug builds,
/// passes in release builds (whose stack use does not grow with the chain length).
#[test]
fn chain8_scalar_256b_on_2mib_thread() {
    on_2mib_thread(|| {
        let a = Array::compact_ndarray(&input()).unwrap();
        let t = T256::new();
        let c = (((((((a & t) & t) & t) & t) & t) & t) & t) & t;
        assert_eq!(c.to_ndarray::<Ix1>().unwrap(), expected(&t.bits, 8));
    });
}
