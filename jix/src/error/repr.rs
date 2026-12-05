//! The bit-packed representation of [`Error`](super::Error): a single tagged pointer.
//!
//! Modeled on the bit-packed representation of `std::io::Error`. The pointee of every variant is
//! aligned to at least 4, so the two low bits of its address are always zero, and they hold the
//! variant tag instead:
//!
//! | tag    | variant                      | stored pointer                      |
//! |--------|------------------------------|-------------------------------------|
//! | `0b01` | [`ErrorData::Generic`]       | the `Box<Generic>`, plus one byte   |
//! | `0b00` | [`ErrorData::SimpleMessage`] | the `&'static SimpleMessage`, as is |
//! | `0b10` | unused                       |                                     |
//! | `0b11` | unused                       |                                     |
//!
//! `SimpleMessage` gets the zero tag so a reference to it is stored untouched, which keeps
//! [`Repr::new_simple_message`] a `const fn`.

use core::marker::PhantomData;
use core::ptr::NonNull;

use super::{ErrorData, Generic, SimpleMessage};

const TAG_MASK: usize = 0b11;
const TAG_GENERIC: usize = 0b01;
const TAG_SIMPLE_MESSAGE: usize = 0b00;

/// One of the [`ErrorData`] variants, packed into a single tagged pointer.
///
/// Semantically an `ErrorData<Box<Generic>>`: it owns the `Box<Generic>` of the generic variant.
pub(super) struct Repr(NonNull<()>, PhantomData<ErrorData<Box<Generic>>>);

// SAFETY: `Repr` is semantically an `ErrorData<Box<Generic>>`, which is `Send` and `Sync` (checked
// below): the pointer is either an owned `Box<Generic>` or a `&'static SimpleMessage`.
unsafe impl Send for Repr {}
// SAFETY: as for `Send`.
unsafe impl Sync for Repr {}

impl Repr {
    #[inline]
    pub(super) fn new_generic(generic: Box<Generic>) -> Self {
        let ptr = NonNull::from(Box::leak(generic));
        // The address of a `Generic` is a multiple of its alignment, so its tag bits are zero,
        // unless an allocator handed out a misaligned pointer.
        debug_assert_eq!(ptr.addr().get() & TAG_MASK, 0);
        // `map_addr` keeps the provenance of the `Box`, which `decode` gives back to
        // `Box::from_raw`.
        let tagged = ptr.map_addr(|addr| addr | TAG_GENERIC).cast::<()>();
        Self(tagged, PhantomData)
    }

    #[inline]
    pub(super) const fn new_simple_message(message: &'static SimpleMessage) -> Self {
        // The address of a `SimpleMessage` is a multiple of its alignment, so its tag bits are
        // already `TAG_SIMPLE_MESSAGE` (zero).
        let ptr = core::ptr::from_ref(message).cast_mut().cast::<()>();
        // SAFETY: references are never null.
        Self(unsafe { NonNull::new_unchecked(ptr) }, PhantomData)
    }

    #[inline]
    pub(super) fn data(&self) -> ErrorData<&Generic> {
        // SAFETY: `self.0` comes from a `Repr`, and the `&Generic` borrows `self`.
        unsafe { decode(self.0, |generic| &*generic) }
    }

    #[inline]
    pub(super) fn data_mut(&mut self) -> ErrorData<&mut Generic> {
        // SAFETY: `self.0` comes from a `Repr`, and the `&mut Generic` borrows `self` mutably.
        unsafe { decode(self.0, |generic| &mut *generic) }
    }
}

impl Drop for Repr {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `self.0` comes from a `Repr`, which owns the `Box<Generic>` of the generic
        // variant, and is dropped only once.
        unsafe { drop(decode(self.0, |generic| Box::from_raw(generic))) }
    }
}

/// Decode a [`Repr`] pointer, turning the pointer to the `Generic` of the generic variant into a
/// `C` with `make_generic`.
///
/// # Safety
///
/// `ptr` must be the pointer of a live [`Repr`], and `make_generic` must respect that the `Repr`
/// owns the `Generic` (e.g. a `Box<Generic>` made from it must not outlive or double-free it).
#[inline]
unsafe fn decode<C>(
    ptr: NonNull<()>,
    make_generic: impl FnOnce(*mut Generic) -> C,
) -> ErrorData<C> {
    let tag = ptr.addr().get() & TAG_MASK;
    if tag == TAG_GENERIC {
        // Undo the tag of `Repr::new_generic`, keeping the provenance of the `Box`.
        let generic = ptr
            .as_ptr()
            .wrapping_byte_sub(TAG_GENERIC)
            .cast::<Generic>();
        ErrorData::Generic(make_generic(generic))
    } else {
        debug_assert_eq!(tag, TAG_SIMPLE_MESSAGE);
        // SAFETY: a `Repr` with this tag was made by `Repr::new_simple_message` from a
        // `&'static SimpleMessage`, stored untouched.
        ErrorData::SimpleMessage(unsafe { ptr.cast::<SimpleMessage>().as_ref() })
    }
}

// Compile-time checks of the assumptions the encoding relies on for soundness.
const _: () = {
    // Both pointees leave the tag bits of their address zero.
    assert!(align_of::<Generic>() > TAG_MASK);
    assert!(align_of::<SimpleMessage>() > TAG_MASK);
    // The tagged pointer of a `Generic` stays inside its allocation.
    assert!(size_of::<Generic>() >= TAG_GENERIC);
    // Both are thin pointers.
    assert!(size_of::<Box<Generic>>() == size_of::<NonNull<()>>());
    assert!(size_of::<&'static SimpleMessage>() == size_of::<NonNull<()>>());
    // The tags are distinct and fit in the mask, and a `&'static SimpleMessage` is stored as is.
    assert!(TAG_GENERIC & !TAG_MASK == 0);
    assert!(TAG_SIMPLE_MESSAGE == 0);
    assert!(TAG_GENERIC != TAG_SIMPLE_MESSAGE);
    // The unconditional `Send` and `Sync` impls above hold for what `Repr` stands for.
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ErrorData<Box<Generic>>>();
};
