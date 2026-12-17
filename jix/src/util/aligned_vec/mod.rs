#![allow(unused)]
#![allow(clippy::unnecessary_cast)]

// Derived from the aligned-vec crate by Sarah Quinones (MIT,
// https://github.com/sarah-quinones/aligned-vec). Copied and modified.
// See the top-level NOTICE file for full attribution and license text.

pub(crate) use raw::RawAlignedBytes;

mod raw;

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
