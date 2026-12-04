use std::alloc::Layout;
use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::dtype::Dtyped;
use crate::error::{Result, error};

/// The owner of the data of a [`PlainBase`](crate::storage::PlainBase) storage, kept alongside its
/// data pointer to keep the data alive.
///
/// # Safety
///
/// As long as this value is held in the array, it must keep the data pointer valid for reads.
pub unsafe trait PlainData {}

/// A mutable version of [`PlainData`].
///
/// # Safety
///
/// As long as this value is held in the array, it must keep the data pointer valid for writes.
pub unsafe trait PlainDataMut: PlainData {}

/// A heap allocation that owns the data of a [`Plain`](crate::storage::Plain) storage.
pub struct PlainDataOwned {
    ptr: NonNull<u8>,
    layout: Layout,
}
impl PlainDataOwned {
    /// Create a `PlainDataOwned` from a raw pointer and its layout.
    ///
    /// # Safety
    ///
    /// `ptr` was allocated by the global allocator with `layout`, or `layout.size()` is 0, in
    /// which case nothing is deallocated. There should be no other references to the allocation.
    pub unsafe fn from_raw_parts(ptr: NonNull<u8>, layout: Layout) -> Self {
        Self { ptr, layout }
    }

    pub(crate) fn from_vec<T: Dtyped>(vec: Vec<T>) -> Self {
        let mut vec = std::mem::ManuallyDrop::new(vec);
        // A `Vec<T>` allocates `Layout::array::<T>(capacity)`, and `T: Copy` needs no drop.
        let layout = Layout::array::<T>(vec.capacity()).unwrap();
        let ptr = NonNull::new(vec.as_mut_ptr()).unwrap().cast();
        unsafe { Self::from_raw_parts(ptr, layout) }
    }

    /// Allocates `size` uninitialized bytes aligned to `align`.
    pub(crate) fn alloc(size: usize, align: usize) -> Result<Self> {
        let layout = Layout::from_size_align(size, align).map_err(|_| {
            error!(
                InvalidShapeOperation,
                "Allocation of {size} bytes aligned to {align} does not fit in memory"
            )
        })?;
        if size == 0 {
            let ptr = NonNull::new(std::ptr::without_provenance_mut(align)).unwrap();
            return Ok(Self { ptr, layout });
        }
        let ptr = unsafe { std::alloc::alloc(layout) };
        let ptr = NonNull::new(ptr).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        Ok(unsafe { Self::from_raw_parts(ptr, layout) })
    }

    /// A pointer to the start of the allocation.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// A mutable pointer to the start of the allocation.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Get the raw pointer and layout of the allocation, without deallocating it.
    pub fn into_raw_parts(self) -> (NonNull<u8>, Layout) {
        let ptr = self.ptr;
        let layout = self.layout;
        std::mem::forget(self);
        (ptr, layout)
    }
}
impl Drop for PlainDataOwned {
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }
}
unsafe impl Send for PlainDataOwned {}
unsafe impl Sync for PlainDataOwned {}
unsafe impl PlainData for PlainDataOwned {}
unsafe impl PlainDataMut for PlainDataOwned {}

/// A heap allocation that owns the data of a [`PlainBase`](crate::storage::PlainBase) storage,
/// like [`PlainDataOwned`], but does not allow writes. For data whose elements overlap in memory,
/// e.g. a broadcast array.
pub struct PlainDataOwnedImmutable(PlainDataOwned);
impl PlainDataOwnedImmutable {
    /// Create a `PlainDataOwnedImmutable` from a raw pointer and its layout.
    ///
    /// # Safety
    ///
    /// `ptr` was allocated by the global allocator with `layout`, or `layout.size()` is 0, in
    /// which case nothing is deallocated. There should be no other references to the allocation.
    pub unsafe fn from_raw_parts(ptr: NonNull<u8>, layout: Layout) -> Self {
        Self(unsafe { PlainDataOwned::from_raw_parts(ptr, layout) })
    }

    /// A pointer to the start of the allocation.
    pub fn as_ptr(&self) -> *const u8 {
        self.0.as_ptr()
    }

    /// Get the raw pointer and layout of the allocation, without deallocating it.
    pub fn into_raw_parts(self) -> (NonNull<u8>, Layout) {
        self.0.into_raw_parts()
    }
}
unsafe impl PlainData for PlainDataOwnedImmutable {}

/// A marker for data borrowed for the lifetime `'a`, the owner of a
/// [`PlainView`](crate::storage::PlainView) storage.
#[derive(Clone, Copy)]
pub struct PlainDataView<'a>(PhantomData<&'a ()>);
impl PlainDataView<'_> {
    /// Create the marker. It keeps nothing alive: the caller of
    /// [`PlainBase::new`](crate::storage::PlainBase::new) makes sure the data outlives `'a`.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self(PhantomData)
    }
}
unsafe impl PlainData for PlainDataView<'_> {}

/// A marker for data borrowed mutably for the lifetime `'a`: a
/// [`PlainBase`](crate::storage::PlainBase) storage holding it can be written in place.
pub struct PlainDataViewMut<'a>(PhantomData<&'a mut ()>);
impl PlainDataViewMut<'_> {
    /// Create the marker. It keeps nothing alive: the caller of
    /// [`PlainBase::new`](crate::storage::PlainBase::new) makes sure the data outlives `'a`, and
    /// is not accessed through anything else during `'a`.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self(PhantomData)
    }
}
unsafe impl PlainData for PlainDataViewMut<'_> {}
unsafe impl PlainDataMut for PlainDataViewMut<'_> {}
