use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::ptr::NonNull;

/// An aligned allocation of uninitialized bytes, freed on drop.
pub(crate) struct Buffer {
    ptr: NonNull<u8>,
    layout: Layout,
}
impl Buffer {
    /// Allocates `layout.size()` uninitialized bytes, aligned to `layout.align()`. A zero size
    /// allocates nothing, and the pointer is dangling but aligned.
    #[inline]
    pub(crate) fn new(layout: Layout) -> Self {
        let ptr = if layout.size() == 0 {
            NonNull::new(std::ptr::without_provenance_mut(layout.align())).unwrap()
        } else {
            // SAFETY: the size is nonzero.
            NonNull::new(unsafe { alloc(layout) }).unwrap_or_else(|| handle_alloc_error(layout))
        };
        Self { ptr, layout }
    }

    /// The number of bytes allocated.
    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.layout.size()
    }

    #[inline]
    pub(crate) fn alignment(&self) -> usize {
        self.layout.align()
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// The `capacity()` allocated bytes.
    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: the allocation holds `capacity()` bytes.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.capacity()) }
    }

    /// The `capacity()` allocated bytes.
    #[inline(always)]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the allocation holds `capacity()` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), self.capacity()) }
    }
}

impl Drop for Buffer {
    #[inline]
    fn drop(&mut self) {
        if self.layout.size() > 0 {
            // SAFETY: allocated by `new` with this layout.
            unsafe { dealloc(self.ptr.as_ptr(), self.layout) }
        }
    }
}

// SAFETY: `Buffer` uniquely owns a plain byte allocation, like `Box<[u8]>`.
unsafe impl Send for Buffer {}
// SAFETY: as above; shared access only reads through `&self`.
unsafe impl Sync for Buffer {}
