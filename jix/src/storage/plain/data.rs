use std::alloc::Layout;
use std::ptr::NonNull;

use crate::dtype::Dtyped;
use crate::error::{Result, error};

/// Owned heap allocation of `Plain` array data.
pub(crate) struct Owned {
    pub(crate) ptr: NonNull<u8>,
    layout: Layout,
}
impl Owned {
    pub(crate) fn from_vec<T: Dtyped>(vec: Vec<T>) -> Self {
        let mut vec = std::mem::ManuallyDrop::new(vec);
        // A `Vec<T>` allocates `Layout::array::<T>(capacity)`, and `T: Copy` needs no drop.
        let layout = Layout::array::<T>(vec.capacity()).unwrap();
        let ptr = NonNull::new(vec.as_mut_ptr()).unwrap().cast();
        Self { ptr, layout }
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
        Ok(Self { ptr, layout })
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}
impl Drop for Owned {
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }
}
// SAFETY: `Owned` uniquely owns plain bytes, like a `Vec<u8>`.
unsafe impl Send for Owned {}
unsafe impl Sync for Owned {}
