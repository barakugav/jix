use std::alloc::Layout;
use std::cell::UnsafeCell;
use std::sync::Arc;

use crate::dtype::Alignment;
use crate::util::Buffer;

/// A pool of aligned byte buffers.
///
/// Byte shuffle, bit shuffle, lazy op storages and others need temporary working memory.
/// Allocating fresh buffers on every block is expensive, so `BufferPool` keeps a small free list
/// per alignment class and returns previously allocated buffers when possible.
///
/// Buffers are vended as [`Buffer`]s, which the user gives back explicitly with
/// [`return_buf`](Self::return_buf); a buffer that is dropped instead (e.g. on an error path) is
/// simply freed. The pool keeps bare allocations (pointer and capacity): the contents are scratch,
/// so there is no length to track or bytes to preserve.
///
/// The pool is not thread-safe: it is owned and used by a single thread.
pub(crate) struct BufferPool {
    /// Free list for alignments <= CACHE_LINE_SIZE, all allocated at CACHE_LINE_SIZE alignment.
    align_standard: UnsafeCell<Vec<Buffer>>,
    /// Free lists for alignments > CACHE_LINE_SIZE, sorted by alignment value.
    align_other: UnsafeCell<Option<Box<AlignedFreeLists>>>,
}
type AlignedFreeLists = Vec<(Alignment, Vec<Buffer>)>;

impl BufferPool {
    pub(crate) fn new() -> Self {
        Self {
            align_standard: UnsafeCell::new(Vec::new()),
            align_other: UnsafeCell::new(None),
        }
    }

    /// Borrows a buffer of at least `size` uninitialized bytes, aligned to at least `alignment`.
    ///
    /// The buffer is popped from the free list when one is available and large enough; otherwise
    /// a fresh allocation is made (a popped buffer that is too small is freed, not grown, so its
    /// stale bytes are never copied).
    pub(crate) fn allocate(&self, size: usize, alignment: Alignment) -> Buffer {
        let (pool, pool_align) = self.get_pool(alignment);
        let pool = unsafe { &mut *pool };
        match pool.pop() {
            Some(buf) if buf.capacity() >= size => buf,
            _ => Buffer::new(Layout::from_size_align(size, pool_align.as_usize()).unwrap()),
        }
    }

    pub(crate) fn return_buf(&self, buf: Buffer) {
        let (pool, _) = self.get_pool(buf.alignment().try_into().unwrap());
        let pool = unsafe { &mut *pool };
        pool.push(buf);
    }

    /// EXPERIMENTAL: whether the pool holds no buffer.
    pub(crate) fn is_empty(&self) -> bool {
        let align_other = unsafe { &*self.align_other.get() };
        unsafe { &*self.align_standard.get() }.is_empty()
            && align_other
                .as_ref()
                .is_none_or(|lists| lists.iter().all(|(_align, pool)| pool.is_empty()))
    }

    /// EXPERIMENTAL: frees buffers until the pooled ones hold at most `max_bytes` in total,
    /// keeping the most recently returned buffers of each free list first.
    pub(crate) fn trim_to(&self, max_bytes: usize) {
        let mut total = 0usize;
        let mut trim = |pool: &mut Vec<Buffer>| {
            // `allocate` pops from the back, so the back is the hottest: keep it first.
            let mut keep_from = pool.len();
            while keep_from > 0 && total + pool[keep_from - 1].capacity() <= max_bytes {
                keep_from -= 1;
                total += pool[keep_from].capacity();
            }
            pool.drain(..keep_from);
        };
        trim(unsafe { &mut *self.align_standard.get() });
        if let Some(align_other) = unsafe { &mut *self.align_other.get() } {
            for (_align, pool) in align_other.iter_mut() {
                trim(pool);
            }
        }
    }

    pub(crate) fn return_shared(&self, buf: Arc<Buffer>) {
        if let Some(buf) = Arc::into_inner(buf) {
            self.return_buf(buf);
        }
    }

    /// Returns a raw pointer to the free list for `alignment` together with the actual alignment
    /// that will be used for allocations from that list.
    ///
    /// Alignments <= `CACHE_LINE_SIZE` are folded into the single `align_standard` list
    /// (allocated at `CACHE_LINE_SIZE`-byte alignment). Larger alignments are looked up (or
    /// inserted) in the sorted `align_other` list.
    fn get_pool(&self, alignment: Alignment) -> (*mut Vec<Buffer>, Alignment) {
        let standard_alignment = Alignment::cache_line();
        let alignment = alignment.max(standard_alignment);

        if alignment.as_usize() <= standard_alignment.as_usize() {
            (self.align_standard.get(), standard_alignment)
        } else {
            let align_other = unsafe { &mut *self.align_other.get() }.get_or_insert_default();
            debug_assert!(
                align_other
                    .iter()
                    .zip(align_other.iter().skip(1))
                    .all(|((align1, _pool1), (align2, _pool2))| align1 < align2)
            );

            let (idx, exists) = align_other
                .iter()
                .map(|(align, _pool)| *align)
                .enumerate()
                .find(|(_idx, align)| *align >= alignment)
                .map(|(idx, align)| (idx, align == alignment))
                .unwrap_or((align_other.len(), false));

            if !exists {
                align_other.insert(idx, (alignment, Vec::new()));
            }
            let pool = &mut align_other[idx].1;
            (pool, alignment)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::cpu_cache::CACHE_LINE_SIZE;

    #[test]
    fn small_alignments_share_one_free_list() {
        let pool = BufferPool::new();
        for alignment in [1usize, 8, CACHE_LINE_SIZE] {
            let buf = pool.allocate(64, Alignment::new(alignment).unwrap());
            assert!(buf.as_slice().len() >= 64);
            assert!((buf.as_slice().as_ptr() as usize).is_multiple_of(CACHE_LINE_SIZE));
            pool.return_buf(buf);
        }
        // Each buffer was returned before the next request, so one allocation served all three.
        assert!(unsafe { &*pool.align_other.get() }.is_none());
        assert_eq!(unsafe { &*pool.align_standard.get() }.len(), 1);
    }

    #[test]
    fn reuses_a_large_enough_buffer_and_replaces_a_small_one() {
        let pool = BufferPool::new();
        let align = Alignment::new(8).unwrap();
        let first = pool.allocate(256, align);
        let first_ptr = first.as_slice().as_ptr();
        pool.return_buf(first);

        // Smaller request: the pooled allocation is reused whole.
        let smaller = pool.allocate(100, align);
        assert_eq!(smaller.as_slice().as_ptr(), first_ptr);
        assert_eq!(smaller.as_slice().len(), 256);
        pool.return_buf(smaller);

        // Larger request: the pooled allocation is too small and is replaced, not grown.
        let mut larger = pool.allocate(4096, align);
        assert!(larger.as_mut_slice().len() >= 4096);
        larger.as_mut_slice()[..4096].fill(7);
        pool.return_buf(larger);
        let free = unsafe { &*pool.align_standard.get() };
        assert_eq!(free.len(), 1);
        assert!(free[0].capacity() >= 4096);
    }

    #[test]
    fn over_aligned_buffers_get_a_free_list_each() {
        let pool = BufferPool::new();
        let wide = Alignment::new(CACHE_LINE_SIZE * 4).unwrap();
        let narrow = Alignment::new(CACHE_LINE_SIZE * 2).unwrap();

        // `wide` first so the second request has to insert *before* it and keep the list sorted.
        for alignment in [wide, narrow, wide] {
            let buf = pool.allocate(128, alignment);
            assert!((buf.as_slice().as_ptr() as usize).is_multiple_of(alignment.as_usize()));
            pool.return_buf(buf);
        }

        let lists = unsafe { &*pool.align_other.get() }.as_ref().unwrap();
        assert_eq!(lists.len(), 2);
        assert_eq!(lists[0].0, narrow);
        assert_eq!(lists[1].0, wide);
    }
}
