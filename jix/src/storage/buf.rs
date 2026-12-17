use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::Arc;

use crate::dtype::Dtype;
use crate::error::{Result, check_get_range, check_region_size, ensure};
use crate::storage::{Index, StorageExt};
use crate::util::Buffer;
use crate::util::buf_pool::BufferPool;
use crate::util::{
    DimArray, DimPermutation, NdCopier, PtrMutNoalias, PtrNoalias, SliceExt, default_strides_slice,
    dim_arr, strides_for_layout_order,
};
use crate::{Context, DimDyn, StorageBase};

/// A borrowed, strided view over a region of array bytes - the value produced and consumed by
/// [`StorageBase::read_data`](crate::StorageBase::read_data).
///
/// A `StridedBuf` pairs a block of bytes with one byte stride per dimension. Element
/// `(i0, i1, ..., in)` of the read region lives at byte offset
/// `i0*strides[0] + i1*strides[1] + ... + in*strides[n]` from the start of the buffer. The struct
/// carries no shape, dtype, or length of its own: those come from the read request (the index
/// ranges and the array's dtype), and it is the caller's job to interpret the bytes accordingly.
///
/// The data is NOT guaranteed to be aligned to the element dtype - neither the base pointer nor the
/// strides - so read and write elements through it with unaligned accesses. No method of this crate
/// requires a `StridedBuf` to be aligned.
///
/// # Examples
///
/// Build a strided view over a caller-owned buffer and read it back through the strides:
///
/// ```
/// use jix::storage::StridedBuf;
///
/// // Four contiguous i32 values: 4 elements, one dimension, a 4-byte stride.
/// let values = [10i32, 20, 30, 40];
/// let buf = unsafe { StridedBuf::from_raw_parts(values.as_ptr().cast::<u8>(), &[4], &[4], 4) };
/// assert_eq!(buf.strides(), &[4]);
///
/// // Element `i` lives at `data_ptr() + i * strides[0]`.
/// let base = buf.data_ptr();
/// let stride = buf.strides()[0];
/// for i in 0..4 {
///     let elem = unsafe { base.add(i * stride).cast::<i32>().read_unaligned() };
///     assert_eq!(elem, values[i]);
/// }
/// ```
pub struct StridedBuf<'a> {
    data: StridedBufData<'a>,
    /// Byte stride per dimension of the read region.
    strides: DimArray<usize>,
}

// SAFETY: a `StridedBuf` owns a pool buffer, or borrows its elements for `'a` like a `&'a [u8]` or
// `&'a mut [u8]` would.
unsafe impl Send for StridedBuf<'_> {}
unsafe impl Sync for StridedBuf<'_> {}

enum StridedBufData<'a> {
    Borrowed {
        ptr: NonNull<u8>,
        #[allow(unused)]
        lifetime: PhantomData<&'a [u8]>,
    },
    BorrowedMut {
        ptr: NonNull<u8>,
        #[allow(unused)]
        lifetime: PhantomData<&'a mut [u8]>,
    },
    PoolBuf {
        buf: Buffer,
        offset: usize,
    },
    PoolBufMut {
        buf: Buffer,
        offset: usize,
    },
    Shared {
        buf: Arc<Buffer>,
        offset: usize,
    },
}

impl<'a> StridedBuf<'a> {
    #[inline]
    unsafe fn new(data: StridedBufData<'a>, strides: DimArray<usize>) -> Self {
        Self { data, strides }
    }

    /// Build a read-only [`StridedBuf`] from a raw base pointer and byte `strides`.
    ///
    /// # Safety
    ///
    /// Every element of the region, at `data + sum(i[d] * strides[d])` for an index `i` in
    /// `shape`, must be valid for reads of `itemsize` bytes, and must not be mutated, for the
    /// lifetime `'a`. The elements must lie in one allocation. `data`
    /// must be non-null even for an empty region, e.g. `NonNull::dangling()`.
    #[inline]
    pub unsafe fn from_raw_parts(
        data: *const u8,
        shape: &[usize],
        strides: &[usize],
        itemsize: usize,
    ) -> Self {
        let _ = (shape, itemsize);
        unsafe { Self::from_ptr(data, strides.to_dim_vec::<DimDyn>()) }
    }

    /// Build a writable [`StridedBuf`] from a raw base pointer and byte `strides`.
    ///
    /// # Safety
    ///
    /// Every element of the region, at `data + sum(i[d] * strides[d])` for an index `i` in
    /// `shape`, must be valid for reads and writes of `itemsize` bytes for the lifetime `'a`, and
    /// must not be accessed through any other pointer during `'a`: when used as the `out` of a
    /// read, no element may be memory read by any array in the lazy chain (e.g. a
    /// [`Plain`](crate::storage::Plain) over the same buffer). The elements must lie in one
    /// allocation. `data` must be non-null even for an empty region, e.g. `NonNull::dangling()`.
    /// No two different indices may map to the same byte offset (the strides must not alias, so
    /// no broadcast dims).
    #[inline]
    pub unsafe fn from_raw_parts_mut(
        data: *mut u8,
        shape: &[usize],
        strides: &[usize],
        itemsize: usize,
    ) -> Self {
        let _ = (shape, itemsize);
        unsafe { Self::from_ptr_mut(data, strides.to_dim_vec::<DimDyn>()) }
    }

    /// Create a read-only view at `ptr` with the given (byte) `strides`.
    ///
    /// # Safety
    ///
    /// Every element the view is read at must be valid for reads, and must not be mutated, for
    /// the lifetime `'a` The elements must lie in one allocation. `ptr` must be non-null.
    #[inline]
    pub(crate) unsafe fn from_ptr(ptr: *const u8, strides: DimArray<usize>) -> Self {
        let data = StridedBufData::Borrowed {
            ptr: unsafe { NonNull::new_unchecked(ptr.cast_mut()) },
            lifetime: PhantomData,
        };
        unsafe { Self::new(data, strides) }
    }

    /// Create a writable view at `ptr` with the given (byte) `strides`.
    ///
    /// # Safety
    ///
    /// Every element the view is accessed at must be valid for reads and writes, and must not be
    /// accessed through any other pointer, for the lifetime `'a`. The elements must lie in one
    /// allocation. No two different indices may map to the same byte offset (the strides must not
    /// alias, so no broadcast dims). `ptr` must be non-null.
    #[inline]
    pub(crate) unsafe fn from_ptr_mut(ptr: *mut u8, strides: DimArray<usize>) -> Self {
        let data = StridedBufData::BorrowedMut {
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            lifetime: PhantomData,
        };
        unsafe { Self::new(data, strides) }
    }

    /// Create a read-only view into `data` with the given (byte) `strides`.
    ///
    /// # Safety
    ///
    /// The caller must ensure every strided access implied by `strides` (and the read shape it will
    /// be used with) stays in bounds of `data`.
    #[inline]
    pub(crate) unsafe fn from_slice(data: &'a [u8], strides: DimArray<usize>) -> Self {
        unsafe { Self::from_ptr(data.as_ptr(), strides) }
    }

    /// Creates a writable view into `data` with the given (byte) `strides`.
    ///
    /// # Safety
    ///
    /// The caller must ensure every strided access implied by `strides` (and the read shape it will
    /// be used with) stays in bounds of `data`. No two different indices may map to the same byte
    /// offset (the strides must not alias, so no broadcast dims).
    #[inline]
    pub(crate) unsafe fn from_slice_mut(data: &'a mut [u8], strides: DimArray<usize>) -> Self {
        unsafe { Self::from_ptr_mut(data.as_mut_ptr(), strides) }
    }

    /// Create a writable view into a pooled buffer with the given (byte) `strides`.
    ///
    /// # Safety
    ///
    /// Same contract as [`from_slice_mut`](Self::from_slice_mut).
    #[inline]
    pub(crate) unsafe fn from_pool(buf: Buffer, strides: DimArray<usize>) -> Self {
        let data = StridedBufData::PoolBufMut { buf, offset: 0 };
        unsafe { Self::new(data, strides) }
    }

    /// Create a read-only view into a shared pooled buffer with the given (byte) `strides`.
    ///
    /// # Safety
    ///
    /// Same contract as [`from_slice`](Self::from_slice).
    #[inline]
    pub(crate) unsafe fn from_shared(buf: Arc<Buffer>, strides: DimArray<usize>) -> Self {
        let data = StridedBufData::Shared { buf, offset: 0 };
        unsafe { Self::new(data, strides) }
    }

    #[inline]
    pub(crate) fn is_writable(&self) -> bool {
        matches!(
            self.data,
            StridedBufData::BorrowedMut { .. } | StridedBufData::PoolBufMut { .. }
        )
    }

    #[inline]
    pub(crate) fn make_readonly(&mut self) {
        let empty = StridedBufData::Borrowed {
            ptr: NonNull::dangling(),
            lifetime: PhantomData,
        };
        self.data = match std::mem::replace(&mut self.data, empty) {
            StridedBufData::BorrowedMut { ptr, .. } => StridedBufData::Borrowed {
                ptr,
                lifetime: PhantomData,
            },
            StridedBufData::PoolBufMut { buf, offset } => StridedBufData::PoolBuf { buf, offset },
            data => data,
        };
    }

    /// The byte stride of each dimension.
    #[inline]
    pub fn strides(&self) -> &[usize] {
        self.strides.as_ref()
    }

    #[inline]
    pub(crate) fn strides_arr(&self) -> DimArray<usize> {
        self.strides.clone()
    }

    /// Re-label with `strides` in place, keeping the same backing bytes.
    ///
    /// # Safety
    ///
    /// Same contract as [`from_slice_mut`](Self::from_slice_mut) for a writable buffer. Call
    /// [`make_readonly`](Self::make_readonly) first to relabel with aliasing strides.
    #[inline]
    pub(crate) unsafe fn set_strides(&mut self, strides: DimArray<usize>) {
        self.strides = strides;
    }

    /// A raw pointer to the first byte of the buffer.
    ///
    /// Access it using the strides.
    #[inline]
    pub fn data_ptr(&self) -> *const u8 {
        self.data().0
    }

    /// A mutable raw pointer to the first byte of the buffer.
    ///
    /// `None` if this is a read-only view. Access it using the strides.
    #[inline]
    pub fn data_ptr_mut(&mut self) -> Option<*mut u8> {
        self.is_writable().then(|| self.data_mut().0)
    }

    #[inline]
    pub(crate) fn data(&self) -> (*const u8, &DimArray<usize>) {
        let data = match &self.data {
            StridedBufData::Borrowed { ptr, .. } | StridedBufData::BorrowedMut { ptr, .. } => {
                ptr.as_ptr().cast_const()
            }
            StridedBufData::PoolBuf { buf, offset }
            | StridedBufData::PoolBufMut { buf, offset } => buf.as_slice()[*offset..].as_ptr(),
            StridedBufData::Shared { buf, offset } => buf.as_slice()[*offset..].as_ptr(),
        };
        (data, &self.strides)
    }

    /// A writable pointer to the first byte and the strides. Panics on a read-only buffer.
    #[inline]
    pub(crate) fn data_mut(&mut self) -> (*mut u8, &DimArray<usize>) {
        let data = match &mut self.data {
            StridedBufData::BorrowedMut { ptr, .. } => ptr.as_ptr(),
            StridedBufData::PoolBufMut { buf, offset } => {
                buf.as_mut_slice()[*offset..].as_mut_ptr()
            }
            StridedBufData::Borrowed { .. }
            | StridedBufData::PoolBuf { .. }
            | StridedBufData::Shared { .. } => {
                panic!("data_mut on a read-only StridedBuf view")
            }
        };
        (data, &self.strides)
    }

    /// Whether the strides are exactly row-major packed for `shape` and `dtype`'s itemsize.
    #[inline]
    pub(crate) fn is_contiguous(&self, shape: &[usize], dtype: &Dtype) -> bool {
        let (_data, strides) = self.data();
        strides == default_strides_slice(shape, dtype.itemsize() as usize).as_ref()
    }

    /// Whether the strides are exactly row-major packed for `shape` and `dtype`'s itemsize, and
    /// the base pointer is aligned to `dtype`'s alignment.
    #[inline]
    pub(crate) fn is_contiguous_aligned(&self, shape: &[usize], dtype: &Dtype) -> bool {
        let (data, _strides) = self.data();
        self.is_contiguous(shape, dtype)
            && (data as usize).is_multiple_of(dtype.alignment().as_usize())
    }

    /// Copy `src` - laid out at `src_strides` over `shape` - into this destination, honoring this
    /// buffer's own strides.
    ///
    /// # Safety
    ///
    /// `src_strides` and this buffer's strides must both describe `shape`-sized regions of
    /// elements readable at `src` and of this buffer respectively, and both must have length
    /// `shape.len()`. No element of `src` may be an element of this buffer.
    #[inline]
    pub(crate) unsafe fn copy_from(
        &mut self,
        src: *const u8,
        src_strides: &[usize],
        shape: &[usize],
        dtype: &Dtype,
    ) {
        let (dst, dst_strides) = self.data_mut();
        let copier = NdCopier::new(dtype);
        unsafe {
            copier.copy(
                PtrNoalias::new(src),
                PtrMutNoalias::new(dst),
                shape,
                src_strides,
                dst_strides,
                dtype,
            )
        };
    }

    /// Create a new view into the same underlying bytes, offset by `n` bytes.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the resulting view is still valid for the same shape and
    /// strides.
    #[inline]
    pub(crate) unsafe fn with_offset(self, n: usize) -> Self {
        let strides = self.strides;
        let data = match self.data {
            StridedBufData::Borrowed { ptr, .. } => StridedBufData::Borrowed {
                ptr: unsafe { ptr.add(n) },
                lifetime: PhantomData,
            },
            StridedBufData::BorrowedMut { ptr, .. } => StridedBufData::BorrowedMut {
                ptr: unsafe { ptr.add(n) },
                lifetime: PhantomData,
            },
            StridedBufData::PoolBuf { buf, offset } => StridedBufData::PoolBuf {
                buf,
                offset: offset + n,
            },
            StridedBufData::PoolBufMut { buf, offset } => StridedBufData::PoolBufMut {
                buf,
                offset: offset + n,
            },
            StridedBufData::Shared { buf, offset } => StridedBufData::Shared {
                buf,
                offset: offset + n,
            },
        };
        unsafe { StridedBuf::new(data, strides) }
    }

    #[inline]
    pub(crate) fn view_mut(&mut self) -> StridedBuf<'_> {
        let strides = self.strides.clone();
        unsafe { self.view_mut_at(0, strides) }
    }

    /// A writable view of this buffer from byte `offset` on, with `strides`.
    ///
    /// # Safety
    ///
    /// The same contract as [`from_slice_mut`](Self::from_slice_mut), for the bytes of this buffer
    /// from `offset` on.
    #[inline]
    pub(crate) unsafe fn view_mut_at(
        &mut self,
        offset: usize,
        strides: DimArray<usize>,
    ) -> StridedBuf<'_> {
        let (ptr, _) = self.data_mut();
        unsafe { StridedBuf::from_ptr_mut(ptr.add(offset), strides) }
    }
    #[inline]
    pub(crate) unsafe fn view_mut_with_offset(&mut self, offset: usize) -> StridedBuf<'_> {
        unsafe { self.view_mut_at(offset, self.strides.clone()) }
    }
    #[inline]
    pub(crate) unsafe fn view_mut_with_strides(
        &mut self,
        strides: DimArray<usize>,
    ) -> StridedBuf<'_> {
        unsafe { self.view_mut_at(0, strides) }
    }

    pub(crate) fn return_to(self, pool: &BufferPool) {
        self.into_bytes().return_to(pool);
    }

    #[inline]
    pub(crate) fn into_bytes(self) -> StridedBufBytes {
        match self.data {
            StridedBufData::Borrowed { .. } | StridedBufData::BorrowedMut { .. } => {
                StridedBufBytes::None
            }
            StridedBufData::PoolBuf { buf, .. } | StridedBufData::PoolBufMut { buf, .. } => {
                StridedBufBytes::Pool(buf)
            }
            StridedBufData::Shared { buf, .. } => StridedBufBytes::Shared(buf),
        }
    }

    pub(crate) fn into_shared(self) -> Result<(Arc<Buffer>, usize, DimArray<usize>), Self> {
        Ok(match self.data {
            StridedBufData::PoolBuf { buf, offset }
            | StridedBufData::PoolBufMut { buf, offset } => (Arc::new(buf), offset, self.strides),
            StridedBufData::Shared { buf, offset } => (buf, offset, self.strides),
            _ => return Err(self),
        })
    }
}

/// The pooled buffer behind a [`StridedBuf`], if any.
#[derive(Default)]
pub(crate) enum StridedBufBytes {
    /// The view borrowed memory outside the pool.
    #[default]
    None,
    Pool(Buffer),
    Shared(Arc<Buffer>),
}

impl StridedBufBytes {
    pub(crate) fn return_to(self, pool: &BufferPool) {
        match self {
            StridedBufBytes::None => {}
            StridedBufBytes::Pool(buf) => pool.return_buf(buf),
            StridedBufBytes::Shared(buf) => pool.return_shared(buf),
        }
    }
}

#[inline(always)]
pub(crate) fn check_out_buf(
    out: &OutBuf<'_, '_>,
    array_shape: &[u64],
    index: &Index<'_>,
    itemsize: usize,
) -> Result<()> {
    check_get_range(array_shape, index)?;
    check_region_size(index.size(), itemsize)?;
    match &out.0 {
        OutBufInner::Push(out) => check_out_buf_impl(out, index, itemsize),
        OutBufInner::Pull(_) => Ok(()),
    }
}

#[inline]
pub(crate) fn check_out_buf_dims(out: &StridedBuf, ndim: usize) -> Result<()> {
    ensure!(
        out.strides().len() == ndim,
        InvalidArgument,
        "out buffer has {} strides but array has {} dimensions",
        out.strides().len(),
        ndim
    );
    ensure!(
        out.is_writable(),
        InvalidArgument,
        "out buffer must be a writable destination, not a read-only view"
    );
    Ok(())
}

#[inline(never)]
pub(crate) fn check_out_buf_impl(
    out: &StridedBuf,
    index: &Index<'_>,
    itemsize: usize,
) -> Result<()> {
    check_out_buf_dims(out, index.ndim())?;
    let size = index.size();
    let strides = out.strides();
    let d_len_stride = |d: usize| (size[d] as u64, strides[d] as u64);

    /// The span in bytes of a region with `(len, stride)` dims.
    ///
    /// If every dim steps past the span of the previous dims, meaning no two elements overlap,
    /// returns Some(span), otherwise None.
    fn disjoint_span(dims: impl Iterator<Item = (u64, u64)>, itemsize: usize) -> Option<u64> {
        dims.filter(|&(len, _)| len > 1)
            .try_fold(itemsize as u64, |span, (len, stride)| {
                (stride >= span).then(|| stride.saturating_mul(len - 1).saturating_add(span))
            })
    }

    let mut span = None;
    if span.is_none() {
        // common fast path, strides decrease with the dim
        span = disjoint_span((0..size.len()).rev().map(d_len_stride), itemsize);
    }
    if span.is_none() {
        // general path, sort dims by stride
        let mut dims = dim_arr(size.len(), d_len_stride);
        dims.sort_unstable_by_key(|&(_len, stride)| stride);
        span = disjoint_span(dims.into_iter(), itemsize);
    }

    ensure!(
        span.is_some(),
        InvalidArgument,
        "out buffer strides {:?} overlap over the region {index:?}",
        out.strides()
    );
    Ok(())
}

#[inline]
pub(crate) fn alloc_out_buf(
    context: &Context,
    shape: &[usize],
    dtype: &Dtype,
    layout_order: DimPermutation,
) -> StridedBuf<'static> {
    let itemsize = dtype.itemsize() as usize;
    let buf = context.allocate_buf(
        shape.iter().product::<usize>() * itemsize,
        dtype.alignment(),
    );
    let strides = strides_for_layout_order(shape, itemsize, layout_order);
    unsafe { StridedBuf::from_pool(buf, strides) }
}

/// The destination of a [`StorageBase::read_data`](crate::StorageBase::read_data).
pub struct OutBuf<'s, 'a>(pub(crate) OutBufInner<'s, 'a>);

pub(crate) enum OutBufInner<'s, 'a> {
    Push(&'s mut StridedBuf<'a>),
    Pull(&'s mut Option<StridedBuf<'a>>),
}

impl<'s, 'a> OutBuf<'s, 'a> {
    #[inline(always)]
    pub(crate) fn push(out: &'s mut StridedBuf<'a>) -> Self {
        Self(OutBufInner::Push(out))
    }

    #[inline(always)]
    pub(crate) fn pull(slot: &'s mut Option<StridedBuf<'a>>) -> Self {
        debug_assert!(slot.is_none());
        Self(OutBufInner::Pull(slot))
    }

    #[inline(always)]
    pub(crate) fn is_pull(&self) -> bool {
        matches!(self.0, OutBufInner::Pull(_))
    }

    #[inline]
    pub(crate) fn materialize(
        self,
        context: &Context,
        shape: &[usize],
        dtype: &Dtype,
        layout_order: DimPermutation,
    ) -> &'s mut StridedBuf<'a> {
        match self.0 {
            OutBufInner::Push(out) => out,
            OutBufInner::Pull(slot) => {
                write_out_buf_slot(slot, alloc_out_buf(context, shape, dtype, layout_order))
            }
        }
    }

    #[inline]
    pub(crate) fn set(
        self,
        data: StridedBuf<'a>,
        index: &Index<'_>,
        dtype: &Dtype,
        context: &Context,
    ) -> Result<()> {
        match self.0 {
            OutBufInner::Pull(slot) => _ = write_out_buf_slot(slot, data),
            OutBufInner::Push(out) => {
                let itemsize = dtype.itemsize() as usize;
                check_out_buf_impl(out, index, itemsize)?;
                let (src, src_strides) = data.data();
                assert_eq!(src_strides.len(), index.ndim());
                // SAFETY: the source holds the region it was read for, and the destination holds
                // it by the contract of the read.
                unsafe { out.copy_from(src, src_strides, index.size(), dtype) };
                context.return_buf_strided(data);
            }
        }
        Ok(())
    }
}

/// Puts `value` in `slot`, which must be empty, and returns it.
#[inline(always)]
pub(crate) fn write_out_buf_slot<'a, 'b>(
    slot: &'a mut Option<StridedBuf<'b>>,
    value: StridedBuf<'b>,
) -> &'a mut StridedBuf<'b> {
    let old = slot.replace(value);
    // Checked after `old` is forgotten: alive into the panic, it would be saved whole.
    let was_none = old.is_none();
    std::mem::forget(old);
    assert!(was_none);
    slot.as_mut().unwrap()
}

/// Read a stride-remapping forwarder's inner region once, honoring the mode of `out`.
///
/// A forwarder like `PermuteDims`/`InsertDim`/`RemoveDim` relates its output dims to its inner
/// dims by a fixed per-dim correspondence. The inner read is the same either way; only the
/// direction of the stride remap differs:
/// - pull: read the inner region into the slot and relabel its strides into output order, in
///   place, with `inner2outer_strides_fn(inner_strides) -> output_strides`.
/// - push: re-stride the destination into inner order with
///   `outer2inner_strides_fn(output_strides) -> inner_strides` and forward it down, so the inner
///   storage writes in place.
///
/// # Safety
///
/// The caller should ensure the created strides are valid.
#[inline]
pub(crate) unsafe fn read_data_and_map_strides<'a>(
    inner: &'a impl StorageBase,
    inner_index: &Index<'_>,
    context: &Context,
    out: OutBuf<'_, 'a>,
    inner2outer_strides_fn: impl FnOnce(&[usize]) -> DimArray<usize>,
    outer2inner_strides_fn: impl FnOnce(&[usize]) -> DimArray<usize>,
) -> Result<()> {
    match out.0 {
        OutBufInner::Pull(slot) => {
            let buf = inner.read_data_pull_in(inner_index, context, slot)?;
            let strides = inner2outer_strides_fn(buf.strides());
            unsafe { buf.set_strides(strides) };
            Ok(())
        }
        OutBufInner::Push(out) => {
            let inner_strides = outer2inner_strides_fn(out.strides());
            let mut inner_out = unsafe { out.view_mut_at(0, inner_strides) };
            inner.read_data(inner_index, context, OutBuf::push(&mut inner_out))
        }
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use ndarray::array;

    use crate::Array;

    #[test]
    fn strided_buf_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<super::StridedBuf<'static>>();
    }

    #[test]
    fn out_overlapping_over_the_region_is_rejected() {
        // A writable pull result with strides [0, 4], reused as `out` of a 3-row read.
        let a = Array::plain_ndarray(array![1i32, 2, 3, 4]).unwrap();
        let a = a.flip(0).insert_dim(0);
        let mut out = a.to_buf_strided(&[0..1, 0..4], None).unwrap();
        let big = Array::plain_ndarray(array![[10i32, 11, 12, 13], [20, 21, 22, 23]]).unwrap();
        assert!(unsafe { big.to_buf_strided_into(&[0..2, 0..4], &mut out, None) }.is_err());
        assert!(unsafe { big.to_buf_strided_into(&[1..2, 0..4], &mut out, None) }.is_ok());
    }

    #[test]
    fn aliasing_pull_result_is_not_accepted_as_out() {
        let b = Array::plain_ndarray(array![[1.0f32], [2.0]])
            .unwrap()
            .flip(0)
            .broadcast(&[2, 4]);
        let n = -Array::plain_ndarray(array![[1.0f32]])
            .unwrap()
            .broadcast(&[2, 4]);
        let x = Array::plain_ndarray(array![[1.0f32, 2., 3., 4.], [5., 6., 7., 8.]]).unwrap();
        for mut out in [
            b.to_buf_strided(&[0..2, 0..4], None).unwrap(),
            n.to_buf_strided(&[0..2, 0..4], None).unwrap(),
        ] {
            assert!(out.data_ptr_mut().is_none());
            let res = unsafe { x.view().to_buf_strided_into(&[0..2, 0..4], &mut out, None) };
            assert!(res.is_err());
        }
    }
}
