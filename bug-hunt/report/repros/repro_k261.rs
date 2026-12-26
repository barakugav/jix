// K261 (run 2026-12-25-fixcheck-2): #[derive(Dtyped)] spells the primitive `usize` by its bare name
// at the call site (jix-macros/src/lib.rs:147, `Itemsize::MAX as usize`), so a user type named
// `usize` in the deriving module makes a valid struct fail to compile.
//
// This test asserts the CORRECT behavior (both structs derive Dtyped with itemsize 4). While the
// bug exists it does NOT compile (E0308 for the type alias, E0605 for the struct), so never leave
// it in jix/tests once the run is over.

#![allow(dead_code, non_camel_case_types)]

mod alias {
    use jix::dtype::Dtyped;

    type usize = u64;

    #[derive(Copy, Clone, Dtyped)]
    #[repr(C)]
    pub struct P {
        pub a: u32,
    }
}

mod structure {
    use jix::dtype::Dtyped;

    pub struct usize;

    #[derive(Copy, Clone, Dtyped)]
    #[repr(C)]
    pub struct Q {
        pub a: u32,
    }
}

#[test]
fn derive_does_not_resolve_user_usize() {
    use jix::dtype::Dtyped;
    assert_eq!(alias::P::DTYPE.itemsize(), 4);
    assert_eq!(structure::Q::DTYPE.itemsize(), 4);
}
