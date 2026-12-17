#![allow(unused)]
#![allow(clippy::unnecessary_cast)]

// Derived from the aligned-vec crate by Sarah Quinones (MIT,
// https://github.com/sarah-quinones/aligned-vec). Copied and modified.
// See the top-level NOTICE file for full attribution and license text.

/// Type wrapping a runtime alignment value.
#[derive(Copy, Clone)]
pub struct RuntimeAlign {
    align: usize,
}

impl RuntimeAlign {
    #[inline]
    #[track_caller]
    fn new(align: usize) -> Self {
        if !align.is_power_of_two() {
            #[inline(never)]
            fn panic_align_not_power_of_two(align: usize) -> ! {
                panic!("alignment ({align}) is not a power of two.");
            }
            panic_align_not_power_of_two(align);
        }
        RuntimeAlign { align }
    }

    #[inline]
    fn alignment(self) -> usize {
        self.align
    }
}

use core::ptr::{NonNull, null_mut};
use std::alloc::{Layout, alloc, alloc_zeroed, dealloc, handle_alloc_error, realloc};

pub struct RawAlignedBytes {
    pub ptr: NonNull<u8>,
    pub capacity: usize,
    pub align: RuntimeAlign,
}

// SAFETY: `RawAlignedBytes` uniquely owns a plain byte allocation, like `Box<[u8]>`.
unsafe impl Send for RawAlignedBytes {}
// SAFETY: as above; shared access only reads through `&self`.
unsafe impl Sync for RawAlignedBytes {}

impl Drop for RawAlignedBytes {
    #[inline]
    fn drop(&mut self) {
        if self.capacity > 0 {
            // SAFETY: memory was allocated with alloc::alloc::alloc
            unsafe {
                dealloc(
                    self.ptr.as_ptr() as *mut u8,
                    Layout::from_size_align_unchecked(self.capacity, self.align.alignment()),
                )
            }
        }
    }
}

pub fn capacity_overflow() -> ! {
    panic!("capacity overflow")
}

impl RawAlignedBytes {
    const MIN_NON_ZERO_CAP: usize = 8;

    /// # Safety
    ///
    /// `align` must be a power of two.
    /// `align` must be greater than or equal to `core::mem::align_of::<u8>()`.
    #[inline]
    pub unsafe fn new_unchecked(align: usize) -> Self {
        unsafe { Self::from_raw_parts(null_mut::<u8>().wrapping_add(align), 0, align) }
    }

    /// # Safety
    ///
    /// `align` must be a power of two.
    /// `align` must be greater than or equal to `core::mem::align_of::<u8>()`.
    #[inline]
    pub unsafe fn with_capacity_unchecked(capacity: usize, align: usize) -> Self {
        if capacity == 0 {
            unsafe { Self::new_unchecked(align) }
        } else {
            Self {
                ptr: unsafe { NonNull::new_unchecked(with_capacity_unchecked(capacity, align)) },
                capacity,
                align: RuntimeAlign::new(align),
            }
        }
    }

    /// # Safety
    ///
    /// `align` must be a power of two.
    /// `align` must be greater than or equal to `core::mem::align_of::<u8>()`.
    #[inline]
    pub unsafe fn with_capacity_unchecked_zeroed(capacity: usize, align: usize) -> Self {
        if capacity == 0 {
            unsafe { Self::new_unchecked(align) }
        } else {
            Self {
                ptr: unsafe {
                    NonNull::new_unchecked(with_capacity_unchecked_zeroed(capacity, align))
                },
                capacity,
                align: RuntimeAlign::new(align),
            }
        }
    }

    #[inline]
    pub unsafe fn from_raw_parts(ptr: *mut u8, capacity: usize, align: usize) -> Self {
        Self {
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            capacity,
            align: RuntimeAlign::new(align),
        }
    }

    /// Returns the capacity of the vector.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn align(&self) -> usize {
        self.align.alignment()
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}

pub unsafe fn with_capacity_unchecked(capacity: usize, align: usize) -> *mut u8 {
    debug_assert!(capacity > 0);
    if !unsafe { is_valid_alloc(capacity, align) } {
        capacity_overflow();
    }

    let layout = unsafe { Layout::from_size_align_unchecked(capacity, align) };
    let ptr = unsafe { alloc(layout) };
    if ptr.is_null() {
        handle_alloc_error(layout);
    }
    ptr
}

pub unsafe fn with_capacity_unchecked_zeroed(capacity: usize, align: usize) -> *mut u8 {
    debug_assert!(capacity > 0);
    if !unsafe { is_valid_alloc(capacity, align) } {
        capacity_overflow();
    }

    let layout = unsafe { Layout::from_size_align_unchecked(capacity, align) };
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        handle_alloc_error(layout);
    }
    ptr
}

#[inline]
unsafe fn is_valid_alloc(alloc_size: usize, align: usize) -> bool {
    debug_assert!(align.is_power_of_two());
    // "size, when rounded up to the nearest multiple of align, must not overflow isize"
    let max = (isize::MAX as usize) - (align - 1);
    alloc_size <= max
}
