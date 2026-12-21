use std::alloc::Layout;
use std::mem::MaybeUninit;
use std::ops::Range;

use super::Array;
use crate::dtype::Alignment;
use crate::error::{
    Result, check_alloc_size, check_get_buffer_size, check_ndim, check_ranges, check_region_size,
    ensure,
};
use crate::storage::params::{ReadSize, ReadTiling};
use crate::storage::{
    Index, OutBuf, StorageExt, StridedBuf, check_out_buf_dims, check_out_buf_impl, split_ranges,
};
use crate::util::Buffer;
use crate::util::iter::NdIter;
use crate::util::{
    advise_huge_pages, calc_block_end, cast_slice_mut, default_strides_slice, dim_arr,
};
use crate::{Context, Dim, DimDyn, Dimension, NDIM_MAX, PlainArray, Storage, StorageBase};

impl<S: StorageBase> Array<S> {
    /// Read the entire array into a new heap-allocated [`ndarray::Array`].
    ///
    /// For a lazy view (e.g. `Array<Add<Mul<Compact, _>, _>>`), `to_ndarray` runs the whole
    /// operation pipeline, and every call redoes the work. To read the result more than once,
    /// materialize it first with [`compact`](Array::compact) (or
    /// [`compact_with`](Array::compact_with) to control the block shape).
    ///
    /// The returned array is not necessarily C-contiguous: the implementation picks the memory
    /// layout. For a specific layout, use [`to_buf_strided_into`](Array::to_buf_strided_into) with
    /// a destination of your own strides.
    ///
    /// # Errors
    ///
    /// - [`InvalidShapeOperation`](crate::error::ErrorKind::InvalidShapeOperation) - `D` has a
    ///   different ndim than the array, or the result does not fit in memory.
    /// - [`InvalidArchive`](crate::error::ErrorKind::InvalidArchive) - a stored block is corrupt.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![[1.0f32, 2.0], [3.0, 4.0]])?;
    /// let nd = a.to_ndarray()?;
    /// assert_eq!(nd, array![[1.0f32, 2.0], [3.0, 4.0]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    ///
    /// Materialize a lazy pipeline. The arithmetic only runs inside `to_ndarray`:
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::{Ix2, array};
    ///
    /// let a = Array::compact_ndarray(&array![[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]])?;
    /// let b = Array::compact_ndarray(&ndarray::Array2::<f32>::ones((2, 3)))?;
    ///
    /// // Build a lazy view: (a + b) * 2 - 1
    /// let lazy = (a + b).map(|x| x * 2.0f32 - 1.0f32);
    /// assert_eq!(lazy.shape(), &[2, 3]);
    ///
    /// let nd = lazy.to_ndarray::<Ix2>()?; // executes the pipeline
    /// assert_eq!(nd[[0, 0]], (1.0 + 1.0) * 2.0 - 1.0);
    /// assert_eq!(nd[[1, 2]], (6.0 + 1.0) * 2.0 - 1.0);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn to_ndarray<D>(&self) -> Result<ndarray::Array<S::Item, D>>
    where
        S: Storage,
        D: ndarray::Dimension,
    {
        let shape = self.shape();
        let full_range = dim_arr(shape.len(), |dim| 0..shape[dim]);
        self.to_ndarray_sub(full_range.as_ref())
    }

    /// Read a rectangular sub-region of the array into a fresh heap-allocated [`ndarray::Array`].
    ///
    /// `index` contains one half-open `start..end` range per dimension within
    /// `0..self.shape()[dim]`. The result has shape `[index[0].len(), index[1].len(), ...]`
    /// and contains the corresponding elements from the source. Use it to read a window of a
    /// large array, or to stream over it tile by tile without holding all of it in memory.
    ///
    /// The returned array is not necessarily C-contiguous: the implementation picks the memory
    /// layout. For a specific layout, use [`to_buf_strided_into`](Array::to_buf_strided_into) with
    /// a destination of your own strides.
    ///
    /// # What gets decompressed
    ///
    /// For [`Array<Compact>`](crate::storage::Compact) (and views layered on top of it),
    /// `to_ndarray_sub` only touches the blocks that overlap `index`:
    ///
    /// - **Block-aligned ranges**: if `index` aligns to block boundaries on every dim,
    ///   exactly the covered blocks are decompressed - no wasted work.
    /// - **Unaligned ranges**: the overlapping boundary blocks are decompressed in full, and
    ///   their elements outside `index` are discarded.
    ///
    /// To keep sub-region reads cheap, choose a `block_shape` (via
    /// [`CompactParams::block_shape`](crate::storage::CompactParams::block_shape) when creating
    /// the array) that matches your access pattern.
    ///
    /// For lazy views (e.g. after `reshape`, `permute_dims`, `broadcast`, or element-wise
    /// ops), the index range is propagated inward through the chain and only the
    /// corresponding region of the innermost storage is read. A shape-changing op can
    /// scramble the mapping such that a small output range still touches many input blocks;
    /// materialize with [`compact`](Array::compact) before iterating sub-regions to avoid this.
    ///
    /// # `Context` reuse
    ///
    /// Each call reads with a [`Context`] of its own, whose scratch buffers are allocated
    /// new (the decompressor is kept per thread). For many small reads, read into buffers of
    /// your own with [`to_buf_slice`](Array::to_buf_slice) or
    /// [`to_buf_strided_into`](Array::to_buf_strided_into), passing them one shared context.
    ///
    /// # Errors
    ///
    /// - [`InvalidIndex`](crate::error::ErrorKind::InvalidIndex) - `index` is out of bounds or
    ///   has a different number of dimensions than the array.
    /// - [`InvalidShapeOperation`](crate::error::ErrorKind::InvalidShapeOperation) - `D` has a
    ///   different ndim than the array, or the result does not fit in memory.
    /// - [`InvalidArchive`](crate::error::ErrorKind::InvalidArchive) - a stored block is corrupt.
    ///
    /// # Examples
    ///
    /// Stream a large array tile by tile:
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::CompactParams;
    /// use ndarray::Ix2;
    ///
    /// // 256x256 f32 array stored as 32x32 blocks.
    /// let data = ndarray::Array2::<f32>::from_shape_fn((256, 256), |(i, j)| (i + j) as f32);
    /// let a = Array::compact_ndarray_with(&data, CompactParams::new().block_shape(&[32, 32])?)?;
    ///
    /// // Walk the array as 64x64 tiles. 32 divides 64, so each call decompresses exactly
    /// // 2*2 = 4 blocks - no boundary waste.
    /// let mut total = 0.0f32;
    /// for tr in 0..4 {
    ///     for tc in 0..4 {
    ///         let tile =
    ///             a.to_ndarray_sub::<Ix2>(&[(tr * 64)..((tr + 1) * 64), (tc * 64)..((tc + 1) * 64)])?;
    ///         total += tile.sum();
    ///     }
    /// }
    /// assert!(total > 0.0);
    /// # Ok::<(), jix::Error>(())
    /// ```
    ///
    /// Sub-region reads also work on lazy views - the requested range is propagated through
    /// the pipeline so the inner storage only sees the corresponding window:
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6], [7, 8, 9]])?;
    /// let scaled = a * 10;
    ///
    /// assert_eq!(
    ///     scaled.to_ndarray_sub(&[1..3, 1..3])?,
    ///     array![[50, 60], [80, 90]]
    /// );
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn to_ndarray_sub<D>(&self, index: &[Range<u64>]) -> Result<ndarray::Array<S::Item, D>>
    where
        S: Storage,
        D: ndarray::Dimension,
    {
        check_ranges(self.shape(), index)?;
        let (start, size) = split_ranges(index);
        let ndim = self.ndim();
        if let Some(expected) = D::NDIM {
            ensure!(
                ndim == expected,
                InvalidShapeOperation,
                "Cannot read an array of ndim {ndim} into an ndarray of ndim {expected}"
            );
        }
        let itemsize = self.dtype().itemsize() as usize;
        check_alloc_size(&size, itemsize)?;
        let mut out_shape = D::zeros(ndim);
        for dim in 0..ndim {
            out_shape[dim] = size[dim];
        }
        let is_empty = size.contains(&0);

        let mut array = {
            let spec = self.storage.spec();
            let layout_order = spec.read_layout_order();
            if layout_order.is_identity() {
                // C-order hint
                ndarray::Array::uninit(out_shape)
            } else {
                // Custom layout hint
                let mut alloc_shape = D::zeros(ndim);
                let mut inv_order = D::zeros(ndim);
                for (dim, (order_dim, inv_dim)) in layout_order
                    .iter()
                    .zip(layout_order.inverse().iter())
                    .enumerate()
                {
                    alloc_shape[dim] = out_shape[order_dim];
                    inv_order[dim] = inv_dim;
                }
                ndarray::Array::uninit(alloc_shape).permuted_axes(inv_order)
            }
        };
        advise_huge_pages(array.as_mut_ptr().cast::<u8>(), array.len() * itemsize);

        if !is_empty {
            let index = unsafe { Index::new_unchecked(&start, &size) };
            let buf_strides = dim_arr(ndim, |dim| array.strides()[dim] as usize * itemsize);
            let buf = unsafe {
                cast_slice_mut::<MaybeUninit<S::Item>, u8>(std::slice::from_raw_parts_mut(
                    array.as_mut_ptr(),
                    array.len(),
                ))
            };
            let mut out = unsafe { StridedBuf::from_slice_mut(buf, buf_strides) };
            unsafe { self.to_buf_strided_checked(&index, OutBuf::push(&mut out), None) }?;
        }
        Ok(unsafe { array.assume_init() })
    }

    /// Read a rectangular sub-region into a caller-supplied byte buffer.
    ///
    /// The packed-destination shorthand for [`to_buf_strided_into`](Array::to_buf_strided_into).
    /// `buf` must be exactly `index.iter().map(|r| r.len()).product() * self.dtype().itemsize()`
    /// bytes; it needs no particular alignment. Elements are written in row-major (C-contiguous)
    /// order.
    ///
    /// Use [`to_buf_strided_into`](Array::to_buf_strided_into) for a strided destination, or
    /// [`to_buf_strided`](Array::to_buf_strided) to let the array hand back a buffer of its own.
    ///
    /// # Arguments
    ///
    /// - `index` - one half-open range (`start..end`) per dimension, within the array bounds.
    /// - `buf` - the destination.
    /// - `context` - context carrying reusable buffers, decoder state and the read size.
    ///   `None` creates one for this call, with the read parameters of the array; pass the same one
    ///   to many reads to reuse its buffers (see [`Context`]).
    ///
    /// # Errors
    ///
    /// - [`InvalidIndex`](crate::error::ErrorKind::InvalidIndex) - `index` is out of bounds or
    ///   has a different number of dimensions than the array.
    /// - [`InvalidBufferSize`](crate::error::ErrorKind::InvalidBufferSize) - `buf` has the wrong
    ///   length for the requested range and dtype.
    /// - [`InvalidShapeOperation`](crate::error::ErrorKind::InvalidShapeOperation) - on a 32-bit
    ///   target, the region does not fit in memory.
    /// - [`InvalidArchive`](crate::error::ErrorKind::InvalidArchive) - a stored block is corrupt.
    ///
    /// On any error, the contents of the destination are unspecified.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::{Array, Context};
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6], [7, 8, 9]])?;
    ///
    /// let context = Context::new_for_array(&a)?;
    /// let mut buf = vec![0u32; 4];
    /// {
    ///     let buf =
    ///         unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, buf.len() * 4) };
    ///     a.to_buf_slice(&[1..3, 1..3], buf, Some(&context))?;
    /// }
    /// assert_eq!(buf, vec![5, 6, 8, 9]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn to_buf_slice(
        &self,
        index: &[Range<u64>],
        buf: &mut [u8],
        context: Option<&Context>,
    ) -> Result<()> {
        let dtype = self.dtype();
        check_ranges(self.shape(), index)?;
        let (start, size) = split_ranges(index);
        check_region_size(&size, dtype.itemsize() as usize)?;
        check_get_buffer_size(&size, dtype, buf)?;
        if size.contains(&0) {
            return Ok(());
        }
        let strides = default_strides_slice(&size, dtype.itemsize() as usize);
        let index = unsafe { Index::new_unchecked(&start, &size) };
        let mut out = unsafe { StridedBuf::from_slice_mut(buf, strides) };
        unsafe { self.to_buf_strided_checked(&index, OutBuf::push(&mut out), context) }?;
        Ok(())
    }

    /// Read a rectangular sub-region into a buffer of the array's choosing.
    ///
    /// The array returns the cheapest buffer it can - a borrowed view into its own memory (possibly
    /// with broadcast/stride-0 dims), or a freshly materialized one - and picks the strides. The
    /// bytes are only contiguous if the strides say so.
    ///
    /// Use [`to_buf_strided_into`](Array::to_buf_strided_into) instead to write the region into a
    /// destination of your own.
    ///
    /// # Arguments
    ///
    /// - `index` - one half-open range (`start..end`) per dimension, within the array bounds.
    /// - `context` - context carrying reusable buffers, decoder state and the read size.
    ///   `None` creates one for this call, with the read parameters of the array; pass the same one
    ///   to many reads to reuse its buffers (see [`Context`]).
    ///
    /// # Alignment
    ///
    /// No alignment is promised of the returned buffer: it is only as aligned as its backing bytes
    /// happen to be. Reinterpret the bytes as typed values with unaligned reads, or stage the
    /// region through a buffer of your own.
    ///
    /// # Errors
    ///
    /// - [`InvalidIndex`](crate::error::ErrorKind::InvalidIndex) - `index` has the wrong number
    ///   of ranges, or a range starts after it ends or reaches past the array shape.
    /// - [`InvalidShapeOperation`](crate::error::ErrorKind::InvalidShapeOperation) - the region
    ///   does not fit in memory.
    /// - [`InvalidArchive`](crate::error::ErrorKind::InvalidArchive) - a stored block is corrupt.
    ///
    /// # Examples
    ///
    /// The array hands back a buffer, and the strides say where each element lives:
    ///
    /// ```
    /// use jix::{Array, Context};
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6], [7, 8, 9]])?;
    /// let context = Context::new_for_array(&a)?;
    ///
    /// let buf = a.to_buf_strided(&[1..3, 1..3], Some(&context))?;
    /// let (base, strides) = (buf.data_ptr(), buf.strides());
    /// let mut values = Vec::new();
    /// for i in 0..2 {
    ///     for j in 0..2 {
    ///         let offset = i * strides[0] + j * strides[1];
    ///         values.push(unsafe { base.add(offset).cast::<i32>().read_unaligned() });
    ///     }
    /// }
    /// assert_eq!(values, vec![5, 6, 8, 9]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn to_buf_strided<'a>(
        &'a self,
        index: &[Range<u64>],
        context: Option<&Context>,
    ) -> Result<StridedBuf<'a>> {
        check_ranges(self.shape(), index)?;
        let (start, size) = split_ranges(index);
        check_alloc_size(&size, self.dtype().itemsize() as usize)?;
        if size.contains(&0) {
            return Ok(self.alloc_empty(&size));
        }
        let index = unsafe { Index::new_unchecked(&start, &size) };
        let mut slot = None;
        unsafe { self.to_buf_strided_checked(&index, OutBuf::pull(&mut slot), context) }?;
        Ok(slot.expect("a pull read puts its buffer in the slot"))
    }

    #[cold]
    fn alloc_empty(&self, size: &[usize]) -> StridedBuf<'static> {
        let buf =
            Buffer::new(Layout::from_size_align(0, Alignment::cache_line().as_usize()).unwrap());
        let strides = dim_arr(size.len(), |_| 0);
        unsafe { StridedBuf::from_pool(buf, strides) }
    }

    /// Read a rectangular sub-region into `out`, at `out`'s own strides.
    ///
    /// The raw I/O primitive underlying [`to_ndarray`](Array::to_ndarray),
    /// [`to_ndarray_sub`](Array::to_ndarray_sub), and [`to_buf_slice`](Array::to_buf_slice), the
    /// shorthand for a packed row-major `out`.
    ///
    /// # Arguments
    ///
    /// - `index` - one half-open range (`start..end`) per dimension, within the array bounds.
    /// - `out` - the destination: writable, with one stride per array dimension, under which no
    ///   two elements of the region overlap. No alignment is required of it.
    /// - `context` - context carrying reusable buffers, decoder state and the read size.
    ///   `None` creates one for this call, with the read parameters of the array; pass the same one
    ///   to many reads to reuse its buffers (see [`Context`]).
    ///
    /// # Errors
    ///
    /// - [`InvalidIndex`](crate::error::ErrorKind::InvalidIndex) - `index` has the wrong number
    ///   of ranges, or a range starts after it ends or reaches past the array shape.
    /// - [`InvalidArgument`](crate::error::ErrorKind::InvalidArgument) - `out` is a read-only
    ///   view, has a number of strides that does not match the array's dimensions, or has strides
    ///   under which two elements of the region overlap.
    /// - [`InvalidShapeOperation`](crate::error::ErrorKind::InvalidShapeOperation) - on a 32-bit
    ///   target, the region does not fit in memory.
    /// - [`InvalidArchive`](crate::error::ErrorKind::InvalidArchive) - a stored block is corrupt.
    ///
    /// On any error, the contents of the destination are unspecified.
    ///
    /// # Safety
    ///
    /// For a writable `out`, every element of the region at `out`'s strides, at
    /// `out.data_ptr() + sum(i[d] * strides[d])` for an index `i` in the region's size, must be
    /// valid for writes of the dtype's itemsize, and must not be accessed through any other
    /// pointer during the call: no element may be memory read by any array in the lazy chain
    /// (e.g. a [`Plain`](crate::storage::Plain) over the same buffer). The elements must lie in
    /// one allocation.
    ///
    /// # Examples
    ///
    /// Write the region into a column-major destination:
    ///
    /// ```
    /// use jix::storage::StridedBuf;
    /// use jix::{Array, Context};
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6], [7, 8, 9]])?;
    /// let context = Context::new_for_array(&a)?;
    ///
    /// // 2x2 destination, column-major: stride 4 bytes down a column, 8 bytes across a row.
    /// let mut dst = [0i32; 4];
    /// // SAFETY: `dst` holds the 2x2 region at these strides.
    /// unsafe {
    ///     let mut out =
    ///         StridedBuf::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), &[2, 2], &[4, 8], 4);
    ///     a.to_buf_strided_into(&[1..3, 1..3], &mut out, Some(&context))?;
    /// }
    /// assert_eq!(dst, [5, 8, 6, 9]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub unsafe fn to_buf_strided_into(
        &self,
        index: &[Range<u64>],
        out: &mut StridedBuf<'_>,
        context: Option<&Context>,
    ) -> Result<()> {
        check_ranges(self.shape(), index)?;
        let (start, size) = split_ranges(index);
        let itemsize = self.dtype().itemsize() as usize;
        check_region_size(&size, itemsize)?;
        if size.contains(&0) {
            return check_out_buf_dims(out, size.len());
        }
        let index = unsafe { Index::new_unchecked(&start, &size) };
        check_out_buf_impl(out, &index, itemsize)?;
        unsafe { self.to_buf_strided_checked(&index, OutBuf::push(&mut out.view_mut()), context) }
    }

    // Like `to_buf_strided` / `to_buf_strided_into`, for an `index` the caller checked against the
    // shape and the region size, and an `out` that passes `check_out_buf_impl`.
    #[inline(always)]
    pub(crate) unsafe fn to_buf_strided_checked<'a>(
        &'a self,
        index: &Index<'_>,
        out: OutBuf<'_, 'a>,
        context: Option<&Context>,
    ) -> Result<()> {
        let spec = self.storage.spec();

        let thread_ctx;
        let context = match context {
            Some(context) => context,
            None => {
                let needs_decompressor = spec.flags().read_tiling() != ReadTiling::ZeroCopy;
                thread_ctx =
                    Context::thread_ctx_with(spec.read_params().clone(), needs_decompressor);
                thread_ctx.as_ref()
            }
        };

        let single_read_tiling = if out.is_pull() {
            ReadTiling::PullSinglePass
        } else {
            ReadTiling::SinglePass
        };
        let single_read = spec.flags().read_tiling() <= single_read_tiling || {
            let dtype = self.dtype();
            let nitems = index.size().iter().product::<usize>();
            let (min_nitems, _) = context.read_size().nitems(dtype.itemsize());
            nitems as u64 <= min_nitems
        };

        let needs_cache_scope = context.needs_cache_scope(&spec.dynamic().arrays_to_cache);
        let needs_lock_scope = context.needs_lock_scope(&spec);
        let inline_read = single_read && !needs_cache_scope && !needs_lock_scope;

        if inline_read {
            // Fast path for non-tiled reads, with no caching/locking
            self.storage.read_data(index, context, out)
        } else {
            self.to_buf_strided_out_of_line(index, context, out, single_read)
        }
    }

    #[inline(never)]
    fn to_buf_strided_out_of_line<'a>(
        &'a self,
        index: &Index<'_>,
        context: &Context,
        out: OutBuf<'_, 'a>,
        single_read: bool,
    ) -> Result<()> {
        let spec = self.storage.spec();
        let _cache_scope = context.cache_scope(&spec.dynamic().arrays_to_cache);
        let _lock_scope = context.lock_scope(&self.storage)?;

        if single_read {
            // Fast path for non-tiled reads
            self.storage.read_data(index, context, out)
        } else {
            // Erase the storage so the body is monomorphized once
            let storage: &dyn StorageBase = &self.storage;
            storage_read_data_tiled(storage, index, context, out, context.read_size())
        }
    }
}

/// Read `index` of `storage` in pieces of about `read_size` bytes each.
#[inline(never)]
pub(crate) fn storage_read_data_tiled<'a>(
    storage: &'a dyn StorageBase,
    index: &Index<'_>,
    context: &Context,
    out: OutBuf<'_, 'a>,
    read_size: ReadSize,
) -> Result<()> {
    let to_ndarray_fn = match storage.shape().len() {
        0 => to_buf_strided_slow_dyn::<Dim<0>>,
        1 => to_buf_strided_slow_dyn::<Dim<1>>,
        2 => to_buf_strided_slow_dyn::<Dim<2>>,
        3 => to_buf_strided_slow_dyn::<Dim<3>>,
        4 => to_buf_strided_slow_dyn::<Dim<4>>,
        5 => to_buf_strided_slow_dyn::<Dim<5>>,
        6 => to_buf_strided_slow_dyn::<Dim<6>>,
        _ => to_buf_strided_slow_dyn::<DimDyn>,
    };
    to_ndarray_fn(storage, index, context, out, read_size)
}

// index range and buffer size are not checked
#[inline(never)]
fn to_buf_strided_slow_dyn<'a, D: Dimension>(
    storage: &'a dyn StorageBase,
    index: &Index<'_>,
    context: &Context,
    out: OutBuf<'_, 'a>,
    read_size: ReadSize,
) -> Result<()> {
    let shape = storage.shape();
    let ndim = index.ndim();
    let dtype = storage.dtype();

    let spec = storage.spec();
    let out_shape = index.size();
    let out = out.materialize(context, out_shape, dtype, spec.read_layout_order());
    debug_assert!(!out_shape.contains(&0));
    let max_shape = D::vec(ndim, |dim| out_shape[dim] as u64);
    let read_shape = spec.read_shape_heuristic::<D>(
        max_shape.as_ref(),
        shape,
        read_size.nitems(dtype.itemsize()),
    );
    // Block-space begin/end for NdIter.
    let block_begin = D::vec(ndim, |dim| index.start()[dim] / read_shape[dim]);
    let block_end = D::vec(ndim, |dim| {
        calc_block_end(index.start()[dim], index.end(dim), read_shape[dim])
    });
    // NdIter that yields blocks of size <= read_shape
    let block_iter = NdIter::builder_with_begin(block_begin, block_end)
        .with_block_offset_size_ext(
            &D::vec(ndim, |dim| index.start()[dim]),
            &D::vec(ndim, |dim| index.end(dim)),
            D::vec(ndim, |dim| read_shape[dim]),
        )
        .build();

    for (block_idx, (block_inner_offset, block_size)) in block_iter {
        let block_start = D::vec(ndim, |dim| {
            block_idx[dim] * read_shape[dim] + block_inner_offset[dim]
        });

        let out_offset = (0..ndim)
            .map(|dim| (block_start[dim] - index.start()[dim]) as usize * out.strides()[dim])
            .sum::<usize>();

        let mut block_out = unsafe { out.view_mut_with_offset(out_offset) };
        let block_size = D::vec(ndim, |dim| block_size[dim] as usize);
        let block_index =
            unsafe { Index::new_unchecked(block_start.as_ref(), block_size.as_ref()) };
        storage.read_data_push(&block_index, context, &mut block_out)?;
    }
    Ok(())
}

impl<S: StorageBase> Array<S> {
    /// Read a single element at `index`.
    ///
    /// Each call decompresses every block it touches, so use
    /// [`to_ndarray_sub`](Array::to_ndarray_sub) to read many elements in bulk.
    ///
    /// # Errors
    ///
    /// - [`InvalidIndex`](crate::error::ErrorKind::InvalidIndex) - `index` is out of bounds or
    ///   has a different number of dimensions than the array.
    /// - [`InvalidArchive`](crate::error::ErrorKind::InvalidArchive) - a stored block is corrupt.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6]])?;
    /// assert_eq!(a.get(&[1, 2])?, 6);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn get(&self, index: &[u64]) -> Result<S::Item>
    where
        S: Storage,
    {
        check_ndim(index.len())?;
        let index = Index::new(index, &[1; NDIM_MAX][..index.len()])?;
        let mut value = MaybeUninit::<S::Item>::zeroed();
        let buf = unsafe {
            std::slice::from_raw_parts_mut(value.as_mut_ptr().cast::<u8>(), size_of::<S::Item>())
        };
        let mut out = unsafe { StridedBuf::from_slice_mut(buf, dim_arr(index.ndim(), |_| 0)) };
        let spec = self.storage.spec();
        let needs_decompressor = spec.flags().read_tiling() != ReadTiling::ZeroCopy;
        let context = Context::thread_ctx_with(spec.read_params().clone(), needs_decompressor);
        let context = context.as_ref();
        let _cache_scope = context.cache_scope(&spec.dynamic().arrays_to_cache);
        let _lock_scope = context.lock_scope(&self.storage)?;
        self.storage
            .read_data(&index, context, OutBuf::push(&mut out))?;
        Ok(unsafe { value.assume_init() })
    }

    /// Read the only element of an array with a single element, like NumPy's `ndarray.item()`.
    ///
    /// # Errors
    ///
    /// - [`InvalidShapeOperation`](crate::error::ErrorKind::InvalidShapeOperation) - the array
    ///   does not have exactly one element.
    /// - [`InvalidArchive`](crate::error::ErrorKind::InvalidArchive) - a stored block is corrupt.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6]])?;
    /// assert_eq!(a.sum((0, 1)).item()?, 21);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn item(&self) -> Result<S::Item>
    where
        S: Storage,
    {
        let shape = self.shape();
        ensure!(
            shape.iter().all(|&dim| dim == 1),
            InvalidShapeOperation,
            "Cannot take the item of an array of shape {shape:?}"
        );
        self.get(&[0; NDIM_MAX][..self.ndim()])
    }

    /// Read the entire array into a new heap-allocated `Array<Plain>`.
    ///
    /// Equivalent to `Array::plain_ndarray(self.to_ndarray()?)` (when the element type is known at
    /// compile time).
    ///
    /// Like [`compact`](Array::compact), `to_plain` materializes an intermediate array: it breaks
    /// the lazy storage chain - an operation pipeline or a shape view such as the output of
    /// [`reshape`](Array::reshape) - so that later reads use the stored result instead of
    /// re-running the pipeline. Unlike `compact` it skips compression, so it is cheaper to produce
    /// and to read back, at the cost of holding the full data uncompressed in memory. Like
    /// `compact`, it keeps the [read params](Array::read_params) of `self`.
    ///
    /// This pays off most when an expensive view is broadcast into another operation: broadcasting
    /// reads the same elements many times, and each read would re-evaluate the view. For example,
    /// dividing an array by its per-row standard deviation (`a / a.std(dim=1)` in NumPy terms; in
    /// Rust the reduction must be broadcast back to `a`'s shape explicitly) recomputes the
    /// reduction for every element it is broadcast against unless the `std` result is materialized
    /// first.
    ///
    /// # Errors
    ///
    /// - [`InvalidShapeOperation`](crate::error::ErrorKind::InvalidShapeOperation) - the result
    ///   does not fit in memory.
    /// - [`InvalidArchive`](crate::error::ErrorKind::InvalidArchive) - a stored block is corrupt.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![[1.0f64, 3.0], [4.0, 8.0]])?;
    ///
    /// // Dividing `a` by its per-row std broadcasts the reduction across the columns. Without
    /// // `to_plain` the `std` view would be re-evaluated for every column; materializing it once
    /// // computes each row's std a single time.
    /// let std = a.view().std(1, 0.0).insert_dim(1).to_plain()?; // shape [2, 1]
    /// let normalized = (a / std.broadcast(&[2, 2])).to_ndarray()?;
    ///
    /// assert_eq!(normalized, array![[1.0f64, 3.0], [2.0, 4.0]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    pub fn to_plain(&self) -> Result<PlainArray<S::ElementType>> {
        let shape = self.shape();
        if cfg!(target_pointer_width = "32") {
            ensure!(
                shape.iter().all(|&n| usize::try_from(n).is_ok()),
                InvalidShapeOperation,
                "array of shape {shape:?} does not fit in memory"
            );
        }
        let shape_usize = dim_arr(shape.len(), |dim| shape[dim] as usize);
        let dtype = self.dtype();
        let itemsize = dtype.itemsize() as usize;
        check_alloc_size(&shape_usize, itemsize)?;
        let is_empty = shape.contains(&0);

        // Lay the buffer out in the order the storage hints
        let mut strides = dim_arr(shape.len(), |_| 0);
        let mut nbytes = itemsize;
        for dim in self.storage.spec().read_layout_order().iter().rev() {
            strides[dim] = nbytes;
            nbytes *= shape_usize[dim].max(1);
        }
        let nbytes = if is_empty { 0 } else { nbytes };
        let mut allocation =
            crate::storage::plain::PlainDataOwned::alloc(nbytes, dtype.alignment().as_usize())?;
        let data_ptr = allocation.as_mut_ptr();
        advise_huge_pages(data_ptr, nbytes);

        if !is_empty {
            let start = dim_arr(shape.len(), |_| 0);
            let index = unsafe { Index::new_unchecked(&start, &shape_usize) };
            let buf = unsafe { std::slice::from_raw_parts_mut(data_ptr, nbytes) };
            let mut out = unsafe { StridedBuf::from_slice_mut(buf, strides.clone()) };
            unsafe { self.to_buf_strided_checked(&index, OutBuf::push(&mut out), None) }?;
        }
        let mut array =
            unsafe { Array::plain_owned(allocation, data_ptr, shape, &strides, dtype.clone()) }?;
        *array.read_params_mut() = self.read_params().clone();
        Ok(array)
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use ndarray::{Ix1, Ix2, Ix3, IxDyn, array};

    use super::Array;
    use crate::array::tests::*;
    use crate::dtype::Dtyped;
    use crate::error::ErrorKind;
    use crate::storage::{CompactParams, PlainView, StridedBuf};

    // -----------------------------------------------------------------------
    // to_ndarray - 1D
    // -----------------------------------------------------------------------

    #[test]
    fn to_ndarray_1d_single_block() {
        let a = array(&[&[0u8, 1, 2, 3]], [4], &[4]);
        let got = a.to_ndarray().unwrap();
        assert_eq!(got, array![0, 1, 2, 3]);
    }

    #[test]
    fn to_ndarray_1d_two_blocks() {
        let a = array(&[&[0u8, 1, 2], &[3, 4, 5]], [6], &[3]);
        let got = a.to_ndarray().unwrap();
        assert_eq!(got, array![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn to_ndarray_1d_i32() {
        let a = array(&[&[10i32, 20, 30, 40], &[50, 60, 70, 80]], [8], &[4]);
        let got = a.to_ndarray().unwrap();
        assert_eq!(got, array![10, 20, 30, 40, 50, 60, 70, 80]);
    }

    // -----------------------------------------------------------------------
    // to_ndarray - 2D
    // Block-major order: block [r,c] = row-major grid index r*ncols_blocks+c.
    // shape=[4,6], block_shape=[2,3] -> grid 2*2:
    //   block0=[0,0]: rows 0-1, cols 0-2 -> 0,1,2,6,7,8
    //   block1=[0,1]: rows 0-1, cols 3-5 -> 3,4,5,9,10,11
    //   block2=[1,0]: rows 2-3, cols 0-2 -> 12,13,14,18,19,20
    //   block3=[1,1]: rows 2-3, cols 3-5 -> 15,16,17,21,22,23
    // -----------------------------------------------------------------------

    #[test]
    fn to_ndarray_2d() {
        #[rustfmt::skip]
        let a = array(
            &[
                &[0u8, 1, 2, 6, 7, 8],
                &[3, 4, 5, 9, 10, 11],
                &[12, 13, 14, 18, 19, 20],
                &[15, 16, 17, 21, 22, 23],
            ],
            [4, 6],
            &[2, 3],
        );
        let got = a.to_ndarray().unwrap();
        assert_eq!(
            got,
            ndarray::Array::from_shape_vec([4, 6], (0u8..24).collect()).unwrap()
        );
    }

    // -----------------------------------------------------------------------
    // to_ndarray_sub - 1D
    // -----------------------------------------------------------------------

    #[test]
    fn to_ndarray_sub_1d_full_range() {
        let a = array(&[&[0u8, 1, 2], &[3, 4, 5]], [6], &[3]);
        let got = a.to_ndarray_sub(&[0..6]).unwrap();
        assert_eq!(got, array![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn to_ndarray_sub_1d_aligned_second_block() {
        let a = array(&[&[0u8, 1, 2], &[3, 4, 5]], [6], &[3]);
        let got = a.to_ndarray_sub(&[3..6]).unwrap();
        assert_eq!(got, array![3, 4, 5]);
    }

    #[test]
    fn to_ndarray_sub_1d_cross_block_boundary() {
        let a = array(&[&[0u8, 1, 2], &[3, 4, 5]], [6], &[3]);
        let got = a.to_ndarray_sub(&[1..5]).unwrap();
        assert_eq!(got, array![1, 2, 3, 4]);
    }

    #[test]
    fn to_ndarray_sub_1d_within_single_block() {
        let a = array(&[&[0u8, 1, 2], &[3, 4, 5]], [6], &[3]);
        let got = a.to_ndarray_sub(&[1..2]).unwrap();
        assert_eq!(got, array![1]);
    }

    #[test]
    fn get_reads_one_element() {
        let a = array(
            &[&[0u8, 1, 2, 6, 7, 8], &[3, 4, 5, 9, 10, 11]],
            [2, 6],
            &[2, 3],
        );
        assert_eq!(a.get(&[1, 4]).unwrap(), 10);
        assert_eq!(a.get(&[2, 0]).unwrap_err().kind(), ErrorKind::InvalidIndex);
        assert_eq!(a.get(&[0]).unwrap_err().kind(), ErrorKind::InvalidIndex);
        assert_eq!(
            a.get(&[u64::MAX, 0]).unwrap_err().kind(),
            ErrorKind::InvalidIndex
        );
    }

    #[test]
    fn item_reads_the_only_element() {
        let a = array(
            &[&[0u8, 1, 2, 6, 7, 8], &[3, 4, 5, 9, 10, 11]],
            [2, 6],
            &[2, 3],
        );
        assert_eq!(a.view().slice((1..2, 4..5)).item().unwrap(), 10);
        assert_eq!(a.view().sum((0, 1)).item().unwrap(), 66);
        assert_eq!(
            a.item().unwrap_err().kind(),
            ErrorKind::InvalidShapeOperation
        );
    }

    // -----------------------------------------------------------------------
    // to_ndarray_sub - 2D
    // shape=[4,6], block_shape=[2,3], data as in to_ndarray_2d test.
    // range=[1..3, 2..5] -> output shape [2,3]:
    //   [8,  9,  10]
    //   [14, 15, 16]
    // -----------------------------------------------------------------------

    #[test]
    fn to_ndarray_sub_2d() {
        #[rustfmt::skip]
        let a = array(
            &[
                &[0u8, 1, 2, 6, 7, 8],
                &[3, 4, 5, 9, 10, 11],
                &[12, 13, 14, 18, 19, 20],
                &[15, 16, 17, 21, 22, 23],
            ],
            [4, 6],
            &[2, 3],
        );
        let got = a.to_ndarray_sub(&[1..3, 2..5]).unwrap();
        assert_eq!(got, array![[8u8, 9, 10], [14, 15, 16]]);
    }

    #[test]
    fn to_buf_slice_into_a_misaligned_buf() {
        // A packed destination needs no particular alignment. Run under Miri to check the accesses.
        let src = ndarray::Array2::from_shape_fn((3, 4), |(r, c)| (r * 4 + c) as i32);
        let a = Array::compact_ndarray(&src).unwrap();

        // A byte window starting one byte past a 4-aligned address.
        let mut backing = [0u8; 12 * 4 + 4];
        let off = backing.as_ptr().align_offset(4) + 1;
        a.to_buf_slice(&[0..3, 0..4], &mut backing[off..off + 12 * 4], None)
            .unwrap();

        let got = (0..12)
            .map(|i| unsafe {
                backing
                    .as_ptr()
                    .add(off + i * 4)
                    .cast::<i32>()
                    .read_unaligned()
            })
            .collect::<Vec<_>>();
        assert_eq!(got, (0..12i32).collect::<Vec<_>>());
    }

    // -----------------------------------------------------------------------
    // to_buf_strided / to_buf_strided_into, over the block-splitting slow path
    // -----------------------------------------------------------------------

    #[test]
    fn to_ndarray_sub_empty_range_on_a_hinted_layout() {
        // `to_ndarray_sub` takes its strides from the allocation, and ndarray zeroes *every*
        // stride once any extent is 0 - so an empty read must not depend on them being dense.
        let a = Array::compact_ndarray(&ndarray::array![[1i32, 2, 3], [4, 5, 6]]).unwrap();
        let t = a.view().permute_dims(&[1, 0]);
        assert_eq!(
            t.to_ndarray_sub::<Ix2>(&[1..1, 0..2]).unwrap().shape(),
            &[0, 2]
        );
        assert_eq!(
            t.to_ndarray_sub::<Ix2>(&[0..3, 1..1]).unwrap().shape(),
            &[3, 0]
        );
        assert_eq!(
            t.to_ndarray_sub::<Ix2>(&[2..2, 1..1]).unwrap().shape(),
            &[0, 0]
        );
    }

    #[test]
    fn to_ndarray_allocates_in_the_hinted_layout() {
        let a = Array::compact_ndarray(&ndarray::array![[1i32, 2, 3], [4, 5, 6]]).unwrap();
        // A plain C-order read stays C-contiguous.
        let nd = a.to_ndarray().unwrap();
        assert_eq!(nd, ndarray::array![[1i32, 2, 3], [4, 5, 6]]);
        assert!(nd.as_slice().is_some());

        // Transposed: the destination follows the source's layout, so it comes back F-contiguous
        // and the copy runs straight through instead of transposing every element.
        let t = a.view().permute_dims(&[1, 0]).to_ndarray().unwrap();
        assert_eq!(t, ndarray::array![[1i32, 4], [2, 5], [3, 6]]);
        assert_eq!(t.strides(), &[1, 3]);
        assert!(t.as_slice().is_none());
    }

    #[test]
    fn to_ndarray_empty_region_too_large_errors() {
        let a = Array::compact_ndarray(&ndarray::array![[[7u8]]]).unwrap();
        let a = a.broadcast(&[0, 1 << 62, 3]);
        assert!(a.to_ndarray::<ndarray::IxDyn>().is_err());
    }

    #[test]
    fn pull_mode_allocates_in_the_hinted_layout() {
        let a = Array::compact_ndarray(
            &ndarray::Array::from_shape_vec([4, 5], (0..20i32).collect::<Vec<_>>()).unwrap(),
        )
        .unwrap();
        // Shape [5, 4] with layout order [1, 0]. Flip forwards the layout and allocates its own
        // pull-mode buffer, which must follow it: dim 1 outermost, dim 0 contiguous.
        let f = a.view().permute_dims(&[1, 0]).flip(0);
        let buf = f.to_buf_strided(&[0..5, 0..4], None).unwrap();
        assert_eq!(buf.strides(), &[4, 20]);
    }

    #[test]
    fn to_buf_strided_pull_and_push_over_a_split_read() {
        let src = ndarray::Array2::from_shape_fn((12, 10), |(r, c)| (r * 100 + c) as i32);
        // A tiny read-size budget forces the read to be cut into several pieces, so the test
        // exercises the block-splitting path rather than a single forwarded read.
        let params = CompactParams::new().block_shape(&[4, 5]).unwrap();
        let mut a = Array::compact_ndarray_with(&src, params).unwrap();
        a.read_params_mut().set_read_size((16, 64));

        let index = [2..11, 1..9];
        let (rows, cols) = (9usize, 8usize);
        let at = |r: usize, c: usize| src[(r + 2, c + 1)];

        // Pull mode: the array hands back a buffer, and its strides say where each element sits.
        {
            let buf = a.to_buf_strided(&index, None).unwrap();
            let (base, strides) = (buf.data_ptr(), buf.strides());
            for r in 0..rows {
                for c in 0..cols {
                    let got = unsafe {
                        base.add(r * strides[0] + c * strides[1])
                            .cast::<i32>()
                            .read_unaligned()
                    };
                    assert_eq!(got, at(r, c), "pull mismatch at ({r}, {c})");
                }
            }
        }

        // Push mode into a column-major destination: every piece of the split read has to land at
        // the destination's own strides, not at row-major ones.
        let itemsize = size_of::<i32>();
        let mut dst = vec![0i32; rows * cols];
        unsafe {
            let mut out = StridedBuf::from_raw_parts_mut(
                dst.as_mut_ptr().cast(),
                &[rows, cols],
                &[itemsize, rows * itemsize],
                itemsize,
            );
            a.to_buf_strided_into(&index, &mut out, None).unwrap();
        }
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(dst[c * rows + r], at(r, c), "push mismatch at ({r}, {c})");
            }
        }

        // The same region through the packed row-major shorthand.
        let mut dst = vec![0i32; rows * cols];
        {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len() * itemsize)
            };
            a.to_buf_slice(&index, bytes, None).unwrap();
        }
        let expected = (0..rows)
            .flat_map(|r| (0..cols).map(move |c| at(r, c)))
            .collect::<Vec<_>>();
        assert_eq!(dst, expected);
    }

    #[test]
    fn to_buf_strided_empty_range() {
        let a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6]]).unwrap();
        let buf = a.to_buf_strided(&[1..1, 0..3], None).unwrap();
        assert_eq!(buf.strides().len(), 2);
    }

    #[test]
    fn empty_reads_write_nothing() {
        let a = Array::plain_ndarray(array![[1i32, 2, 3], [4, 5, 6]]).unwrap();
        let sum = a.view() + a.view();
        for (index, shape) in [([1..1, 0..3], [0, 3]), ([0..2, 3..3], [2, 0])] {
            let read = sum.to_ndarray_sub::<ndarray::Ix2>(&index).unwrap();
            assert_eq!(read.shape(), shape);
            assert!(sum.to_buf_strided(&index, None).is_ok());
            sum.to_buf_slice(&index, &mut [], None).unwrap();

            let mut dst = [7i32; 6];
            unsafe {
                let mut out =
                    StridedBuf::from_raw_parts_mut(dst.as_mut_ptr().cast(), &[2, 3], &[12, 4], 4);
                sum.to_buf_strided_into(&index, &mut out, None).unwrap();
            }
            assert_eq!(dst, [7; 6]);
        }
    }

    #[test]
    fn to_buf_strided_rejects_a_bad_destination() {
        let a = Array::compact_ndarray(&array![[1i32, 2], [3, 4]]).unwrap();
        let itemsize = size_of::<i32>();
        let mut dst = [0i32; 4];

        // A read-only view cannot be written into.
        let err = unsafe {
            let mut out = StridedBuf::from_raw_parts(
                dst.as_ptr().cast(),
                &[2, 2],
                &[2 * itemsize, itemsize],
                itemsize,
            );
            a.to_buf_strided_into(&[0..2, 0..2], &mut out, None)
        }
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidArgument);

        // One stride per array dimension, no more and no fewer.
        let err = unsafe {
            let mut out = StridedBuf::from_raw_parts_mut(
                dst.as_mut_ptr().cast(),
                &[4],
                &[itemsize],
                itemsize,
            );
            a.to_buf_strided_into(&[0..2, 0..2], &mut out, None)
        }
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn to_buf_strided_rejects_a_bad_destination_of_a_split_read() {
        // A tiny read-size budget cuts the read into pieces, each read into a view of `out`.
        let params = CompactParams::new().block_shape(&[4, 4]).unwrap();
        let mut a =
            Array::compact_ndarray_with(&ndarray::Array2::<i32>::ones((8, 8)), params).unwrap();
        a.read_params_mut().set_read_size((16, 64));
        let itemsize = size_of::<i32>();
        // A destination whose rows all overlap: the pieces of different rows would not. It is
        // rejected before any piece is written.
        let mut dst = [0i32; 8];
        let err = unsafe {
            let mut out = StridedBuf::from_raw_parts_mut(
                dst.as_mut_ptr().cast(),
                &[1, 8],
                &[0, itemsize],
                itemsize,
            );
            a.to_buf_strided_into(&[0..8, 0..8], &mut out, None)
        }
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidArgument);
        assert_eq!(dst, [0; 8]);
    }

    #[test]
    fn to_ndarray_checks_the_requested_ndim() {
        let a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6]]).unwrap();

        // A static ndim must match the array's; a dynamic one always does.
        assert_eq!(a.to_ndarray::<Ix2>().unwrap(), array![[1, 2, 3], [4, 5, 6]]);
        assert_eq!(
            a.to_ndarray::<IxDyn>().unwrap(),
            array![[1, 2, 3], [4, 5, 6]].into_dyn()
        );
        for err in [
            a.to_ndarray::<Ix1>().unwrap_err(),
            a.to_ndarray::<Ix3>().unwrap_err(),
            a.to_ndarray_sub::<Ix1>(&[0..1, 0..2]).unwrap_err(),
        ] {
            assert_eq!(err.kind(), ErrorKind::InvalidShapeOperation);
        }
        // An invalid index is reported before the ndim mismatch.
        assert_eq!(
            a.to_ndarray_sub::<Ix1>(&[0..1]).unwrap_err().kind(),
            ErrorKind::InvalidIndex
        );
    }

    #[test]
    fn read_entries_agree_on_an_empty_region_with_huge_extents() {
        let b = Array::compact_ndarray(&array![[[7u8]]])
            .unwrap()
            .broadcast(&[0, 1 << 20, 1 << 20]);
        let idx = [0..0, 0..(1u64 << 20), 0..(1 << 20)];
        let strided = b
            .to_buf_strided(&idx, None)
            .map(|_| ())
            .map_err(|e| e.kind());
        let sub = b
            .to_ndarray_sub::<IxDyn>(&idx)
            .map(|_| ())
            .map_err(|e| e.kind());
        let slice = b.to_buf_slice(&idx, &mut [], None).map_err(|e| e.kind());
        assert_eq!(strided, sub);
        assert_eq!(slice, sub);
    }

    #[test]
    fn to_buf_strided_rejects_a_region_over_isize_max() {
        let m = 1u64 << 21;
        let x = Array::compact_ndarray(&array![[[1u8]]])
            .unwrap()
            .broadcast(&[m, m, m]);
        let s = x.view() + x.view();
        let r = s.to_buf_strided(&[0..m, 0..m, 0..m], None);
        assert_eq!(
            r.err().map(|e| e.kind()),
            Some(ErrorKind::InvalidShapeOperation)
        );
    }

    #[test]
    fn pull_of_a_broadcast_compact_is_a_view() {
        // 4 TiB if the pull were materialized
        let (m, n) = (1u64 << 20, 1u64 << 20);
        let a = Array::compact_ndarray(&array![[1.5f32]]).unwrap();
        let b = a.broadcast(&[m, n]);
        let buf = b.to_buf_strided(&[0..m, 0..n], None).unwrap();
        assert_eq!(buf.strides(), [0, 0]);
        let p = b.permute_dims(&[1, 0]).slice((0..n, 1..m));
        let buf = p.to_buf_strided(&[0..n, 0..m - 1], None).unwrap();
        assert_eq!(buf.strides(), [0, 0]);
    }

    #[test]
    fn to_plain_keeps_the_read_params() {
        let mut a = Array::compact_ndarray(&array![1i32, 2, 3]).unwrap();
        a.read_params_mut().set_read_size((16, 32));
        let plain = (a + 1).to_plain().unwrap();
        assert_eq!(plain.read_params().read_size(), (16, 32));
        assert_eq!(plain.to_ndarray().unwrap(), array![2, 3, 4]);
    }

    #[test]
    fn to_plain_copies_in_the_same_memory_order() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let a = Array::plain_ndarray(nd.clone().reversed_axes()).unwrap();

        let copy = a.view().to_plain().unwrap();
        assert_ne!(copy.data_ptr(), a.data_ptr());
        assert_eq!(copy.strides(), a.strides());
        assert_eq!(copy.to_ndarray().unwrap(), nd.t());
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn to_plain_of_a_view_too_big_to_copy_fails() {
        let x = 7i32;
        let ptr = (&raw const x).cast::<u8>();
        let a = unsafe {
            Array::<PlainView<i32>>::plain_ndarray_ptr(ptr, &[1 << 61], &[0], i32::DTYPE)
        }
        .unwrap();
        assert_eq!(a.get(&[5]).unwrap(), 7);
        let err = a.to_plain().err().unwrap();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidShapeOperation);
    }
}
