use std::any::TypeId;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;

use crate::{StorageBase, StorageMut, TypeDyn};

mod repr;

/// A type-erased storage: any storage behind a reference-counted pointer, with reads forwarded to
/// it dynamically.
///
/// Only the storage type is erased, the element type `ET` is kept. Cloning shares the storage,
/// like `Arc`. Use [`ArrayAny`](crate::ArrayAny) (the alias `Array<StorageAny<ET>>`) to hold
/// arrays of different storage types in one collection, such as a `Vec<ArrayAny<f32>>`; convert
/// an array with [`Array::into_any`](crate::Array::into_any).
///
/// It is read-only; see [`StorageAnyMut`](crate::storage::StorageAnyMut) for a storage that can be
/// written in place.
pub struct StorageAny<ET = TypeDyn> {
    // Points to the storage. The header is right before it, in the same allocation, see
    // `alloc_layout`.
    storage: NonNull<dyn StorageBase + Send + Sync>,
    element_type: PhantomData<ET>,
}
impl<ET> StorageAny<ET> {
    pub(crate) fn new<S>(storage: S) -> Self
    where
        S: StorageBase<ElementType = ET> + Send + Sync + 'static,
    {
        // Keep the code here minimal, as it is in a generic function with S, and it gets compiled
        // many many times. Most of the logic should be in alloc_storage_any
        let storage = ManuallyDrop::new(storage); // will be moved bytewise into the allocation
        Self {
            storage: repr::alloc_storage_any(&*storage, TypeId::of::<S>()).cast::<S>(),
            element_type: PhantomData,
        }
    }
}
mod immutable;

/// A type-erased storage that can be mutated in place: any [`StorageMut`] behind an owning
/// pointer, with reads and writes forwarded to it dynamically.
///
/// Like [`StorageAny`], but owned like a `Box` instead of shared like
/// an `Arc`: it can't be cloned, so it can always be mutated. Use
/// [`ArrayAnyMut`](crate::ArrayAnyMut) (the alias `Array<StorageAnyMut<ET>>`); convert an array
/// with [`Array::into_any_mut`](crate::Array::into_any_mut).
pub struct StorageAnyMut<ET = TypeDyn> {
    // Points to the storage, in an allocation laid out as for `StorageAny`
    storage: NonNull<dyn StorageMut + Send + Sync>,
    element_type: PhantomData<ET>,
}
impl<ET> StorageAnyMut<ET> {
    pub(crate) fn new<S>(storage: S) -> Self
    where
        S: StorageMut<ElementType = ET> + Send + Sync + 'static,
    {
        // As in StorageAny::new, keep the code here minimal
        let storage = ManuallyDrop::new(storage); // will be moved bytewise into the allocation
        // Upcast from `dyn StorageMut`, so `S` gets no separate `dyn StorageBase` vtable
        let storage_mut: &(dyn StorageMut + Send + Sync) = &*storage;
        Self {
            storage: repr::alloc_storage_any(storage_mut, TypeId::of::<S>()).cast::<S>(),
            element_type: PhantomData,
        }
    }
}
mod mutable;
