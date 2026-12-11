//! K231 repro: a scalar operand wider than the array element type makes the scalar-op kernels
//! (`ScalarKernel::apply_bulk`, op2_scalar.rs:52 / :74) splat it into `[T; N]` with `N` sized
//! for the array element only (up to 512 lanes for u8). A few KiB of scalar then overflow the
//! stack.
//!
//! THESE TESTS CRASH THE PROCESS while the bug exists ("has overflowed its stack" / SIGABRT),
//! so run them one at a time with `--exact <name>`. They assert the correct result.

use jix::Array;
use jix::dtype::Dtyped;
use jix::ops::{Lhs, SubScalar};
use ndarray::{Array1, Ix1};

/// A 2 KiB lookup-table operand.
#[derive(Clone, Copy, Dtyped)]
#[repr(C)]
struct Table {
    bits: [u8; 2048],
}

impl jix::scalar::BitAnd<Table> for u8 {
    type Output = u8;
    fn bitand(self, rhs: Table) -> u8 {
        self & rhs.bits[self as usize]
    }
}

impl jix::scalar::Sub<u8> for Table {
    type Output = u8;
    fn sub(self, rhs: u8) -> u8 {
        self.bits[rhs as usize].wrapping_sub(rhs)
    }
}

fn input() -> Array1<u8> {
    Array1::from_iter((0..4096u32).map(|i| i as u8))
}

fn table() -> Table {
    let mut t = Table { bits: [0; 2048] };
    for (i, b) in t.bits.iter_mut().enumerate() {
        *b = (i * 7 + 3) as u8;
    }
    t
}

/// `array & scalar` (Rhs side, op2_scalar.rs:52) on the default 2 MiB test thread.
#[test]
fn rhs_scalar_2k() {
    let t = table();
    let a = Array::compact_ndarray(&input()).unwrap();
    let got = (a & t).to_ndarray::<Ix1>().unwrap();
    let want = input().mapv(|x| x & t.bits[x as usize]);
    assert_eq!(got, want);
}

/// `scalar - array` (Lhs side, op2_scalar.rs:74) on the default 2 MiB test thread.
#[test]
fn lhs_scalar_2k() {
    let t = table();
    let a = Array::compact_ndarray(&input()).unwrap();
    let got = SubScalar::<_, Table, Lhs>::new_array(t, a)
        .unwrap()
        .to_ndarray::<Ix1>()
        .unwrap();
    let want = input().mapv(|x| t.bits[x as usize].wrapping_sub(x));
    assert_eq!(got, want);
}

/// Control: the same op with the table as a broadcast array operand (Op2, whose lane count
/// counts both inputs) works on the same thread.
#[test]
fn control_array_operand_2k() {
    let t = table();
    let a = Array::compact_ndarray(&input()).unwrap();
    let ts = Array::compact_ndarray(&Array1::from_elem(1, t))
        .unwrap()
        .broadcast(&[4096]);
    let got = (a & ts).to_ndarray::<Ix1>().unwrap();
    let want = input().mapv(|x| x & t.bits[x as usize]);
    assert_eq!(got, want);
}

/// An 8 KiB scalar on a thread with the 8 MiB stack of a typical main thread.
#[test]
fn rhs_scalar_8k_on_8mib_thread() {
    #[derive(Clone, Copy, Dtyped)]
    #[repr(C)]
    struct Big {
        bits: [u8; 8192],
    }
    impl jix::scalar::BitAnd<Big> for u8 {
        type Output = u8;
        fn bitand(self, rhs: Big) -> u8 {
            self & rhs.bits[self as usize]
        }
    }
    std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(|| {
            let mut t = Big { bits: [0; 8192] };
            for (i, b) in t.bits.iter_mut().enumerate() {
                *b = (i * 7 + 3) as u8;
            }
            let a = Array::compact_ndarray(&input()).unwrap();
            let got = (a & t).to_ndarray::<Ix1>().unwrap();
            let want = input().mapv(|x| x & t.bits[x as usize]);
            assert_eq!(got, want);
        })
        .unwrap()
        .join()
        .unwrap();
}

/// Control: the same 2 KiB scalar against a u64 array (MAX_ITEMSIZE 8, so 8x fewer lanes) works.
#[test]
fn control_u64_array_2k() {
    impl jix::scalar::BitAnd<Table> for u64 {
        type Output = u64;
        fn bitand(self, rhs: Table) -> u64 {
            self & rhs.bits[self as usize % 2048] as u64
        }
    }
    let t = table();
    let x = Array1::from_iter(0..4096u64);
    let a = Array::compact_ndarray(&x).unwrap();
    let got = (a & t).to_ndarray::<Ix1>().unwrap();
    let want = x.mapv(|v| v & t.bits[v as usize % 2048] as u64);
    assert_eq!(got, want);
}
