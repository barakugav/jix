// K234 (run 2026-12-11-scan-129-6): #[derive(Dtyped)] emits a second `where` keyword when the
// struct has its own where clause. COMPILE-FAIL repro: while the bug exists this file does not
// compile ("cannot define duplicate `where` clauses on an item"); once fixed, it compiles and the
// tests pass. Kept out of jix/tests while it fails, so other targets still build.
use jix::dtype::Dtyped;

// Generic repr(transparent) newtype - the only generic shape the derive supports - with its
// bound in a where clause instead of inline.
#[derive(Copy, Clone, Dtyped)]
#[repr(transparent)]
struct W<T>(T)
where
    T: Copy;

// Non-generic named-field struct with a (trivial) where clause.
#[derive(Copy, Clone, Dtyped)]
#[repr(C)]
struct S
where
    u32: Copy,
{
    a: u32,
}

#[test]
fn transparent_with_where_clause() {
    assert_eq!(<W<u32> as Dtyped>::DTYPE, u32::DTYPE);
    assert_eq!(<W<f64> as Dtyped>::DTYPE, f64::DTYPE);
}

#[test]
fn named_struct_with_where_clause() {
    let d = <S as Dtyped>::DTYPE;
    assert_eq!(d.itemsize(), 4);
    assert_eq!(d.fields().unwrap()[0].dtype, u32::DTYPE);
}
