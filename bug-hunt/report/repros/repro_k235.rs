// Repro for K235 (bug-hunt run 2026-12-11-scan-129-6).
//
// This file FAILS TO COMPILE while the bug exists: #[derive(Dtyped)] emits an unhygienic
// `let fields_size = ...;` (jix-macros/src/lib.rs:158), which resolves in the user's scope. A
// constant, static, unit struct or tuple struct named `fields_size` there turns the `let` into a
// pattern that is a constant (E0005, refutable) or that may not shadow the item (E0530).
// Once the generated binding is hygienic (or replaced by an inline expression), this compiles and
// the tests below pass.
#![allow(non_upper_case_globals)]

use jix::dtype::Dtyped;

mod with_const {
    use jix::dtype::Dtyped;

    pub const fields_size: usize = 8;

    #[derive(Copy, Clone, Dtyped)]
    #[repr(C)]
    pub struct P {
        pub a: u32,
        pub b: u32,
    }
}

mod with_static {
    use jix::dtype::Dtyped;

    pub static fields_size: usize = 8;

    #[derive(Copy, Clone, Dtyped)]
    #[repr(C)]
    pub struct Q {
        pub a: u16,
        pub b: u16,
    }
}

#[test]
fn derive_with_fields_size_const_in_scope() {
    assert_eq!(with_const::P::DTYPE.itemsize(), 8);
    assert_eq!(with_const::fields_size, 8);
}

#[test]
fn derive_with_fields_size_static_in_scope() {
    assert_eq!(with_static::Q::DTYPE.itemsize(), 4);
    assert_eq!(with_static::fields_size, 8);
}
