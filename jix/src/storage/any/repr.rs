use std::alloc::Layout;
use std::any::TypeId;
use std::ptr::NonNull;
use std::sync::atomic::AtomicUsize;

use crate::dtype::Dtype;
use crate::storage::params::ArraySpecOwned;
use crate::{DimDyn, Dimension, StorageBase};

pub(super) struct AnyHeader {
    // Unused by `StorageAnyMut`, where it stays 1
    pub(super) refcount: AtomicUsize,
    pub(super) type_id: TypeId,
    pub(super) metadata: AnyMetadata,
}
pub(super) struct AnyMetadata {
    pub(super) shape: DimDyn,
    pub(super) dtype: Dtype,
    pub(super) spec: ArraySpecOwned,
}

// `StorageAny` and `StorageAnyMut` are `Send + Sync` relying on this
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AnyMetadata>();
};

impl AnyHeader {
    /// The header of the allocation `storage` is in.
    ///
    /// # Safety
    ///
    /// `storage` points to a storage allocated by [`alloc_storage_any`].
    #[inline(always)]
    pub(super) unsafe fn from_storage<T: ?Sized>(storage: *mut T) -> *mut Self {
        unsafe { storage.cast::<u8>().sub(size_of::<Self>()).cast() }
    }
}

impl AnyMetadata {
    fn new(storage: &dyn StorageBase) -> Self {
        let mut spec = storage.spec().to_owned();

        // A parent can't fuse through the erased storage, it reads it with `read_data`
        let flags = &mut spec.dynamic_mut().flags;
        *flags = flags.with_read_tiling(flags.read_tiling().forwarded());

        Self {
            shape: DimDyn::from_slice(storage.shape()),
            dtype: storage.dtype().clone(),
            spec,
        }
    }
}

/// The allocation behind a [`StorageAny`](super::StorageAny) or
/// [`StorageAnyMut`](super::StorageAnyMut) is `{padding, header, storage}`: the padding goes
/// before the header, so the header ends where the storage starts, at a constant offset from it
/// whatever the storage's alignment.
///
/// Returns the allocation's layout and the storage's offset in it.
pub(super) fn alloc_layout(storage: Layout) -> (Layout, usize) {
    Layout::new::<AnyHeader>().extend(storage).unwrap()
}

/// Copies `storage` into a new allocation, bytewise, writes the header before it with a refcount
/// of 1 and the storage's `type_id`, and returns a pointer to the storage. The caller should treat `storage` as moved.
#[inline(never)]
pub(super) fn alloc_storage_any(
    storage: &(dyn StorageBase + Send + Sync),
    type_id: TypeId,
) -> NonNull<u8> {
    let (layout, offset) = alloc_layout(Layout::for_value(storage));
    let header = AnyHeader {
        refcount: AtomicUsize::new(1),
        type_id,
        metadata: AnyMetadata::new(storage),
    };
    unsafe {
        let base = std::alloc::alloc(layout);
        if base.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        let dst = base.add(offset);
        let src = (storage as *const dyn StorageBase).cast::<u8>();
        std::ptr::copy_nonoverlapping(src, dst, size_of_val(storage));
        AnyHeader::from_storage(dst).write(header);
        NonNull::new_unchecked(dst)
    }
}

/// Drops an allocation made by [`alloc_storage_any`], including its header and storage, and frees
/// the memory.
///
/// # Safety
///
/// `storage` points to a storage allocated by [`alloc_storage_any`], it has no other owner, and no
/// reference to it is left.
#[inline(never)]
pub(super) unsafe fn drop_storage_any(storage: NonNull<dyn StorageBase + Send + Sync>) {
    unsafe {
        let (layout, offset) = alloc_layout(Layout::for_value(storage.as_ref()));
        let storage = storage.as_ptr();
        std::ptr::drop_in_place(AnyHeader::from_storage(storage));
        std::ptr::drop_in_place(storage);
        std::alloc::dealloc(storage.cast::<u8>().sub(offset), layout);
    }
}
