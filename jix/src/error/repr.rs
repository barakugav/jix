//! The bit-packed representation of [`Error`](super::Error): a single tagged pointer.
//!
//! Modeled on the bit-packed representation of `std::io::Error`. The pointee of every variant is
//! aligned to at least 4, so the two low bits of its address are always zero, and they hold the
//! variant tag instead:
//!
//! | tag    | variant                      | stored pointer                 |
//! |--------|------------------------------|--------------------------------|
//! | `0b01` | [`ErrorData::Generic`]       | the `Box<Generic>`             |
//! | `0b00` | [`ErrorData::SimpleMessage`] | the `&'static SimpleMessage`   |
//! | `0b10` | unused                       |                                |
//! | `0b11` | unused                       |                                |

use core::marker::PhantomData;
use core::ops::Deref;
use core::ptr::NonNull;

use super::{ErrorData, Generic, SimpleMessage};

const TAG_MASK: usize = 0b11;
const TAG_GENERIC: usize = 0b01;
const TAG_SIMPLE_MESSAGE: usize = 0b00;

/// One of the [`ErrorData`] variants, packed into a single tagged pointer.
///
/// Semantically an `ErrorData<Box<Generic>>`: it owns the `Box<Generic>` of the generic variant.
pub(super) struct Repr(NonNull<()>, PhantomData<ErrorData<Box<Generic>>>);

// SAFETY: the pointer is either an owned `Box<Generic>` or a `&'static SimpleMessage`.
unsafe impl Send for Repr {}
unsafe impl Sync for Repr {}

impl Repr {
    #[inline]
    pub(super) fn new_generic(generic: Box<Generic>) -> Self {
        let ptr = NonNull::from(Box::leak(generic));
        debug_assert_eq!(ptr.addr().get() & TAG_MASK, 0);
        let tagged = ptr.map_addr(|addr| addr | TAG_GENERIC).cast::<()>();
        Self(tagged, PhantomData)
    }

    #[inline]
    pub(super) const fn new_simple_message(message: &'static SimpleMessage) -> Self {
        let ptr = NonNull::from_ref(message);
        const { assert!(TAG_SIMPLE_MESSAGE == 0) }; // we dont do any tagging to support const
        let tagged = ptr.cast::<()>();
        Self(tagged, PhantomData)
    }

    #[inline]
    pub(super) fn data(&self) -> ErrorData<&Generic> {
        unsafe { decode(self.0, |generic| &*generic) }
    }

    #[inline]
    pub(super) fn data_mut(&mut self) -> ErrorData<&mut Generic> {
        unsafe { decode(self.0, |generic| &mut *generic) }
    }
}

impl Drop for Repr {
    #[inline]
    fn drop(&mut self) {
        unsafe { drop(decode(self.0, |generic| Box::from_raw(generic))) }
    }
}

/// Decode a [`Repr`] pointer, turning the pointer to the `Generic` of the generic variant into a
/// `GenericPtr` with `make_generic`.
///
/// # Safety
///
/// `ptr` must be the pointer of a live [`Repr`], and `make_generic` must respect that the `Repr`
/// owns the `Generic` (e.g. a `Box<Generic>` made from it must not outlive or double-free it).
#[inline]
unsafe fn decode<GenericPtr: Deref<Target = Generic>>(
    ptr: NonNull<()>,
    make_generic: impl FnOnce(*mut Generic) -> GenericPtr,
) -> ErrorData<GenericPtr> {
    let tag = ptr.addr().get() & TAG_MASK;
    let ptr = ptr.as_ptr().wrapping_byte_sub(tag); // remove the tag
    if tag == TAG_GENERIC {
        ErrorData::Generic(make_generic(ptr.cast::<Generic>()))
    } else {
        debug_assert_eq!(tag, TAG_SIMPLE_MESSAGE);
        ErrorData::SimpleMessage(unsafe { &*ptr.cast::<SimpleMessage>() })
    }
}

// Compile-time checks of the assumptions the encoding relies on for soundness.
#[allow(clippy::absurd_extreme_comparisons)]
const _: () = {
    // Both pointees leave the tag bits of their address zero.
    assert!(align_of::<Generic>() > TAG_MASK);
    assert!(align_of::<SimpleMessage>() > TAG_MASK);
    // The tagged pointers stay inside their allocations.
    assert!(size_of::<Generic>() >= TAG_GENERIC);
    assert!(size_of::<SimpleMessage>() >= TAG_SIMPLE_MESSAGE);
    // Both are thin pointers.
    assert!(size_of::<Box<Generic>>() == size_of::<NonNull<()>>());
    assert!(size_of::<&'static SimpleMessage>() == size_of::<NonNull<()>>());
    // The tags are distinct and fit in the mask.
    assert!(TAG_GENERIC & !TAG_MASK == 0);
    assert!(TAG_SIMPLE_MESSAGE & !TAG_MASK == 0);
    assert!(TAG_GENERIC != TAG_SIMPLE_MESSAGE);
    // The unconditional `Send` and `Sync` impls above hold for what `Repr` stands for.
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ErrorData<Box<Generic>>>();
};
