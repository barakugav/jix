use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::dtype::{Dtype, Dtyped};
use crate::error::{Result, bail, check_ndim, ensure, error};
use crate::storage::params::{ArraySpecFlags, ReadTiling, read_layout_order_insert_dont_care_dim};
use crate::storage::plain::PlainDataOwned;
use crate::storage::{
    CompactParams, Plain, PlainBase, PlainData, PlainDataView, PlainDataViewMut, PlainView,
    PlainViewMut,
};
use crate::util::{DimArray, DimIdx, DimPermutation, IterExt, SendSync, dim_arr};
use crate::{Array, DimDyn, Dimension, ElementType, PlainArray, StorageBase, TypeDyn};

impl<A: PlainData> PlainBase<A, TypeDyn> {
    /// Construct a `PlainBase` storage from a raw pointer, shape, and byte strides.
    ///
    /// # Arguments
    ///
    /// * `allocation` - a value that owns (or keeps alive) the memory behind `data`; stored
    ///   alongside the pointer so the borrow checker enforces its lifetime through `A`. If `A` is
    ///   a [`PlainDataMut`](crate::storage::PlainDataMut), the storage may write the memory.
    /// * `data` - pointer to the first element (i.e. already offset to
    ///   `[0, 0, ..., 0]` of the logical view).
    /// * `shape` - number of elements along each dimension.
    /// * `strides` - byte distance between adjacent elements along each
    ///   dimension. Must have the same length as `shape`.
    /// * `dtype` - element type descriptor; used for itemsize.
    ///
    /// `data` and `strides` need not be aligned to `dtype.alignment()`: a `Plain` read lends a
    /// view of the caller's own bytes, and per the [`read_data`](StorageBase::read_data)
    /// contract a lent view is only as aligned as the bytes behind it. Consumers that need
    /// alignment stage the region themselves.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// * `shape.len()` exceeds the maximum supported number of dimensions.
    /// * `strides.len() != shape.len()`.
    /// * The number of elements exceeds `isize::MAX`.
    /// * `dtype` has itemsize 0, or the byte size of `shape` overflows.
    ///
    /// # Safety
    ///
    /// The caller must ensure:
    /// * `data` is a valid, non-dangling pointer for the lifetime of the
    ///   returned `PlainBase`.
    /// * The memory region reachable via `data` and `strides` is valid to
    ///   read for all index combinations in `0..shape[d]` on each dimension
    ///   `d`.
    /// * Every byte from the first to the last element (the strided span, gaps between elements
    ///   included) lies in one allocation, and none of it is written, or borrowed through a
    ///   `&mut`, while the array is read or while a buffer returned by a pull read of it (or of a
    ///   lazy view over it) is alive.
    /// * If `A` is a [`PlainDataMut`](crate::storage::PlainDataMut), the memory region is also
    ///   valid to write, none of it is accessed through anything but the returned `PlainBase`
    ///   while it lives, and no two elements overlap in memory (e.g. no broadcast dim with a
    ///   stride of 0).
    pub unsafe fn new(
        allocation: A,
        data: *const u8,
        shape: &[u64],
        strides: &[usize], // in bytes
        dtype: Dtype,
    ) -> Result<Self> {
        check_ndim(shape.len())?;
        let shape = dim_arr(shape.len(), |d| shape[d]);
        let data = match NonNull::new(data.cast_mut()) {
            Some(data) => data,
            None if shape.contains(&0) => NonNull::dangling(),
            None => bail!(InvalidArgument, "Data pointer is null"),
        };
        let ndim = shape.len();

        ensure!(
            strides.len() == ndim,
            InvalidArgument,
            "Strides length {} does not match number of dimensions {ndim}",
            strides.len()
        );
        let strides = dim_arr(ndim, |d| strides[d]);

        let nitems = shape
            .as_slice()
            .iter()
            .map(|&len| len.max(1))
            .try_shape_product();
        ensure!(
            nitems.is_some_and(|n| n <= isize::MAX as u64),
            InvalidShapeOperation,
            "Shape {:?} has too many elements",
            shape.as_slice()
        );

        let mut spec = CompactParams::default().into_spec(
            shape.as_slice(),
            &dtype,
            ArraySpecFlags::new().with_read_tiling(ReadTiling::ZeroCopy),
        )?;
        spec.dynamic_mut().block_shape = dim_arr(ndim, |_| 1);

        // Layout order by contiguity: the outermost (largest stride) real dim comes first.
        {
            let shape = shape.as_slice();
            let degenerate = |d: usize| shape[d] <= 1;
            let broadcast = |d: usize| !degenerate(d) && strides[d] == 0;
            let regular = |d: usize| !degenerate(d) && !broadcast(d);

            // sort "regular" dims
            let mut order = (0..ndim)
                .filter(|&d| regular(d))
                .map(|d| d as DimIdx)
                .collect::<DimArray<_>>();
            order.sort_by_key(|&d| (std::cmp::Reverse(strides[d as usize]), d));

            // Insert broadcasted dims at the beginning of the order, outermost
            for broadcasted_dim in (0..ndim)
                .filter(|&d| broadcast(d))
                .map(|d| d as DimIdx)
                .rev()
            {
                order.insert(0, broadcasted_dim);
            }

            // dims with size<=1 are "dont care"
            for d in (0..ndim).filter(|&d| degenerate(d)) {
                read_layout_order_insert_dont_care_dim(&mut order, d);
            }

            let order = DimPermutation::from_dims(&order).unwrap();
            let dynamic = spec.dynamic_mut();
            dynamic.read_shape_scale_order = crate::storage::params::scale_order_from_weights(
                &dynamic.read_shape_scale_weight,
                order,
            );
            dynamic.read_layout_order = order;
        }

        Ok(Self {
            allocation,
            data: unsafe { SendSync::new(data) },
            shape,
            strides,
            dtype,
            element_type: PhantomData,
            spec,
        })
    }
}

impl<A: PlainData, ET> PlainBase<A, ET> {
    /// Fails if two elements overlap in memory, e.g. along a broadcast (0-stride) dim. For the
    /// constructors of a writable storage.
    fn check_no_overlap(&self) -> Result<()> {
        if self.shape.contains(&0) {
            return Ok(());
        }
        // The layout order has the dims by decreasing stride, broadcast dims first: from the
        // innermost out, each stepped dim must step over all the elements of the dims inside it
        let mut span = self.dtype.itemsize() as u64;
        for d in self.spec.as_ref().read_layout_order().iter().rev() {
            if self.shape[d] <= 1 {
                continue;
            }
            ensure!(
                self.strides[d] as u64 >= span,
                InvalidArgument,
                "Strides {:?} of a writable array make elements overlap in memory",
                self.strides.as_slice()
            );
            span = span.saturating_add((self.shape[d] - 1).saturating_mul(self.strides[d] as u64));
        }
        Ok(())
    }
}

impl<T> PlainArray<T> {
    /// Create a [`Plain`] array that takes ownership of an `ndarray` array.
    ///
    /// The ndarray's allocation is moved into the returned `Array`; no element
    /// data is copied. The resulting array respects the ndarray's existing
    /// memory layout (C-order, Fortran-order, transposed, etc.) and can handle
    /// non-contiguous strides.
    ///
    /// A `Plain` storage does not compress the data, and is useful when you want to treat regular
    /// ndarrays as `Array`, for example to participate in math operations with compressed arrays.
    ///
    /// # Errors
    ///
    /// Returns an error if the ndarray's number of dimensions exceeds the
    /// maximum supported ndim, or if it has a negative stride (e.g. a reversed axis).
    pub fn plain_ndarray<D>(arr: ndarray::Array<T, D>) -> Result<Self>
    where
        T: Dtyped,
        D: ndarray::Dimension,
    {
        let shape = shape_from_ndarray(arr.shape())?;
        let strides = strides_from_ndarray::<T>(arr.shape(), arr.strides())?;

        let (allocation, allocation_offset) = arr.into_raw_vec_and_offset();
        let mut allocation = PlainDataOwned::from_vec(allocation);
        let mut data_ptr = allocation.as_mut_ptr();
        if let Some(allocation_offset) = allocation_offset {
            data_ptr = unsafe { data_ptr.add(allocation_offset * size_of::<T>()) };
        }

        unsafe { Self::plain_owned(allocation, data_ptr, shape.as_slice(), &strides, T::DTYPE) }
    }
}

impl<ET: ElementType> Array<Plain<ET>> {
    pub(crate) unsafe fn plain_owned(
        allocation: PlainDataOwned,
        data: *const u8,
        shape: &[u64],
        strides: &[usize],
        dtype: Dtype,
    ) -> Result<Self> {
        let storage = unsafe { PlainBase::new(allocation, data, shape, strides, dtype) }?;
        storage.check_no_overlap()?;
        Ok(Array::from_storage(storage.element_type_change()?))
    }
}

impl<'a, T> Array<PlainView<'a, T>> {
    /// Internal implementation for creating a `Plain` array that borrows from an ndarray view.
    ///
    /// Note this function does not have any lifetime bounds on the input array.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the lifetime `'a` correctly reflects the lifetime of the
    /// borrowed *data* in `arr`.
    unsafe fn plain_ndarray_ref_impl<S, D>(arr: &ndarray::ArrayBase<S, D>) -> Result<Self>
    where
        S: ndarray::Data<Elem = T>,
        D: ndarray::Dimension,
        T: Dtyped,
    {
        let shape = shape_from_ndarray(arr.shape())?;
        let strides = strides_from_ndarray::<T>(arr.shape(), arr.strides())?;
        let data_ptr = arr.as_ptr().cast::<u8>();
        unsafe { Self::plain_ndarray_ptr(data_ptr, shape.as_slice(), &strides, T::DTYPE) }
    }

    /// Create a [`PlainView`] array that borrows from an ndarray.
    ///
    /// No element data is copied. The resulting array shares memory with
    /// `arr` and is valid for its lifetime `'a`. Any layout supported by
    /// ndarray (C-order, Fortran-order, non-contiguous slices, transposed
    /// views, etc.) is handled correctly, except negative strides.
    ///
    /// A `Plain` storage does not compress the data, and is useful when you want to treat regular
    /// ndarrays as `Array`, for example to participate in math operations with compressed arrays.
    ///
    /// # Errors
    ///
    /// Returns an error if the ndarray's number of dimensions exceeds the
    /// maximum supported ndim, or if it has a negative stride (e.g. a reversed axis).
    pub fn plain_ndarray_ref<S, D>(arr: &'a ndarray::ArrayBase<S, D>) -> Result<Self>
    where
        S: ndarray::Data<Elem = T>,
        D: ndarray::Dimension,
        T: Dtyped,
    {
        // SAFETY: `arr` is 'a, so the returned `Plain` will not outlive the data in `arr`.
        unsafe { Self::plain_ndarray_ref_impl(arr) }
    }

    /// Create a [`PlainView`] array that borrows from an ndarray view.
    ///
    /// Similar to [`Self::plain_ndarray_ref`] but takes an `ArrayView` instead of an `ArrayBase`.
    /// See `plain_ndarray_ref` for more details.
    pub fn plain_ndarray_view<D>(arr: ndarray::ArrayView<'a, T, D>) -> Result<Self>
    where
        D: ndarray::Dimension,
        T: Dtyped,
    {
        // SAFETY: `arr` *data* is 'a, so the returned `Plain` will not outlive the data in `arr`.
        unsafe { Self::plain_ndarray_ref_impl(&arr) }
    }
}
impl<ET> Array<PlainView<'_, ET>> {
    /// Create a [`PlainView`] array from a raw pointer, shape, and byte strides, borrowing from an
    /// external allocation.
    ///
    /// No element data is copied: the resulting array shares memory with the external allocation.
    /// The buffer may be laid out in any order (C-contiguous, Fortran-contiguous, transposed,
    /// sliced with gaps, etc.), and neither `data_ptr` nor `strides` need be aligned to
    /// `dtype.alignment()`.
    ///
    /// A `Plain` storage does not compress the data, and is useful when you want to treat regular
    /// buffers as `Array`, for example to participate in math operations with compressed arrays.
    ///
    /// # Arguments
    ///
    /// * `data_ptr` - pointer to the first element.
    /// * `shape` - number of elements along each dimension.
    /// * `strides` - the element strides in bytes. Must have the same length as `shape`.
    /// * `dtype` - element type descriptor; used for itemsize.
    ///
    /// # Safety
    ///
    /// The caller must ensure:
    /// * `data_ptr` is a valid, non-dangling pointer for the lifetime of the returned `Array`.
    /// * The memory region reachable via `data_ptr` and `strides` is valid to read for all index
    ///   combinations in `0..shape[d]` on each dimension `d`.
    /// * Elements accessed by the data pointer must be valid for the specified `dtype`.
    /// * Every byte from the first to the last element (the strided span, gaps between elements
    ///   included) lies in one allocation, and none of it is written, or borrowed through a
    ///   `&mut`, while the array is read or while a buffer returned by a pull read of it (or of a
    ///   lazy view over it) is alive.
    pub unsafe fn plain_ndarray_ptr(
        data_ptr: *const u8,
        shape: &[u64],
        strides: &[usize],
        dtype: Dtype,
    ) -> Result<Self>
    where
        ET: ElementType,
    {
        let allocation = PlainDataView::new();
        let storage = unsafe { PlainBase::new(allocation, data_ptr, shape, strides, dtype) }?;
        Ok(Array::from_storage(storage.element_type_change::<ET>()?))
    }
}

impl<'a, T> Array<PlainViewMut<'a, T>> {
    /// Create a [`PlainViewMut`] array that borrows mutably from an ndarray.
    ///
    /// No element data is copied: writes to the returned array, e.g. by
    /// [`Array::assign_array`], go straight to `arr`. Any layout supported by ndarray is handled,
    /// except negative strides.
    ///
    /// # Errors
    ///
    /// Returns an error if the ndarray's number of dimensions exceeds the
    /// maximum supported ndim, or if it has a negative stride (e.g. a reversed axis).
    ///
    /// # Safety
    ///
    /// Reads and writes of the returned array cover every byte from the first to the last element
    /// of `arr` (its strided span), including the gaps between its elements. While the returned
    /// array lives, none of these bytes may be accessed through anything else.
    ///
    /// This always holds when `arr` owns its data, or views all of it. It may not hold when `arr`
    /// is a view of part of an array, as the gaps may hold elements of other views. For example,
    /// after `let (l, r) = nd.view_mut().split_at(Axis(1), 2)` on a 2x4 row-major `nd`, `l` holds
    /// the elements 0, 1, 4, 5 and `r` the elements 2, 3, 6, 7, so their spans overlap: reading
    /// one while writing the other is undefined behavior, even though they share no element.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let mut nd = array![[1i32, 2, 3], [4, 5, 6]];
    /// // SAFETY: `nd` owns its data.
    /// let mut a = unsafe { Array::plain_ndarray_ref_mut(&mut nd) }?;
    /// a.assign_ndarray(&[0, 1], &array![[20, 30]])?;
    /// assert_eq!(nd, array![[1, 20, 30], [4, 5, 6]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    pub unsafe fn plain_ndarray_ref_mut<S, D>(arr: &'a mut ndarray::ArrayBase<S, D>) -> Result<Self>
    where
        S: ndarray::DataMut<Elem = T>,
        D: ndarray::Dimension,
        T: Dtyped,
    {
        // `as_mut_ptr` may un-share an `ArcArray` / `CowArray` into a new layout, so it goes first
        let data_ptr = arr.as_mut_ptr().cast::<u8>();
        let shape = shape_from_ndarray(arr.shape())?;
        let strides = strides_from_ndarray::<T>(arr.shape(), arr.strides())?;
        // SAFETY: `arr` is borrowed mutably for 'a, an ndarray never has overlapping elements,
        // and the caller makes sure nothing else accesses the span of `arr`.
        unsafe { Self::plain_ndarray_ptr_mut(data_ptr, shape.as_slice(), &strides, T::DTYPE) }
    }

    /// Create a [`PlainViewMut`] array that borrows mutably from an ndarray view.
    ///
    /// Similar to [`Self::plain_ndarray_ref_mut`] but takes an `ArrayViewMut` instead of an
    /// `ArrayBase`. See `plain_ndarray_ref_mut` for more details.
    ///
    /// # Safety
    ///
    /// Same as [`Self::plain_ndarray_ref_mut`]: while the returned array lives, no byte from the
    /// first to the last element of `arr` may be accessed through anything else, e.g. another
    /// view from the same `split_at` or `multi_slice_mut`.
    pub unsafe fn plain_ndarray_view_mut<D>(
        mut arr: ndarray::ArrayViewMut<'a, T, D>,
    ) -> Result<Self>
    where
        D: ndarray::Dimension,
        T: Dtyped,
    {
        let shape = shape_from_ndarray(arr.shape())?;
        let strides = strides_from_ndarray::<T>(arr.shape(), arr.strides())?;
        let data_ptr = arr.as_mut_ptr().cast::<u8>();
        // SAFETY: the *data* of `arr` is borrowed mutably for 'a, an ndarray never has
        // overlapping elements, and the caller makes sure nothing else accesses the span of `arr`.
        unsafe { Self::plain_ndarray_ptr_mut(data_ptr, shape.as_slice(), &strides, T::DTYPE) }
    }
}
impl<ET> Array<PlainViewMut<'_, ET>> {
    /// Create a [`PlainViewMut`] array from a raw pointer, shape, and byte strides, borrowing
    /// mutably from an external allocation.
    ///
    /// Same as [`Array::plain_ndarray_ptr`], but the array can be mutated in place.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidArgument`](crate::error::ErrorKind::InvalidArgument) if two elements
    /// overlap in memory, e.g. along a broadcast (0-stride) dim.
    ///
    /// # Safety
    ///
    /// The caller must ensure:
    /// * `data_ptr` is a valid, non-dangling pointer for the lifetime of the returned `Array`.
    /// * The memory region reachable via `data_ptr` and `strides` is valid to read and write for
    ///   all index combinations in `0..shape[d]` on each dimension `d`.
    /// * Elements accessed by the data pointer must be valid for the specified `dtype`.
    /// * Every byte from the first to the last element (the strided span, gaps between elements
    ///   included) lies in one allocation, and none of it is accessed through anything but the
    ///   returned `Array` while it lives.
    pub unsafe fn plain_ndarray_ptr_mut(
        data_ptr: *mut u8,
        shape: &[u64],
        strides: &[usize],
        dtype: Dtype,
    ) -> Result<Self>
    where
        ET: ElementType,
    {
        let allocation = PlainDataViewMut::new();
        let storage = unsafe { PlainBase::new(allocation, data_ptr, shape, strides, dtype) }?;
        storage.check_no_overlap()?;
        Ok(Array::from_storage(storage.element_type_change::<ET>()?))
    }
}

#[inline]
fn shape_from_ndarray(shape: &[usize]) -> Result<DimDyn> {
    check_ndim(shape.len())?;
    Ok(DimDyn::from_fn(shape.len(), |i| shape[i] as u64))
}

pub(crate) fn strides_from_ndarray<T>(
    shape: &[usize],
    strides: &[isize],
) -> Result<DimArray<usize>> {
    let empty = shape.contains(&0);
    std::iter::zip(shape, strides)
        .map(|(&len, &s)| {
            if len <= 1 || empty {
                return Ok(size_of::<T>()); // no element is addressed through this stride
            }
            let s = usize::try_from(s)
                .map_err(|_| error!(InvalidArgument, "Negative strides are not supported"))?;
            Ok(s * size_of::<T>())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use ndarray::{array, s};

    use crate::Array;

    #[test]
    fn negative_strides_are_an_error() {
        use crate::error::ErrorKind;

        let base = array![[1i32, 2, 3], [4, 5, 6]];
        let reversed = base.slice(s![..;-1, ..]);
        let kind = |r: crate::error::Result<()>| r.unwrap_err().kind();
        assert_eq!(
            kind(Array::plain_ndarray_view(reversed).map(|_| ())),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            kind(Array::plain_ndarray_ref(&reversed).map(|_| ())),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            kind(Array::compact_ndarray(&reversed).map(|_| ())),
            ErrorKind::InvalidArgument
        );
        let mut owned = array![[1i32, 2, 3]];
        owned.invert_axis(ndarray::Axis(1));
        assert_eq!(
            kind(Array::plain_ndarray(owned).map(|_| ())),
            ErrorKind::InvalidArgument
        );

        // A length-1 dim is never stepped, its negative stride is fine.
        let mut owned = array![[1i32, 2, 3]];
        owned.invert_axis(ndarray::Axis(0));
        let a = Array::plain_ndarray(owned).unwrap();
        assert_eq!(a.to_ndarray().unwrap(), array![[1, 2, 3]]);

        // A zero-element array addresses no element, any stride is fine.
        let empty = base.slice(s![..0, ..;-1]);
        let a = Array::plain_ndarray_view(empty).unwrap();
        assert_eq!(a.shape(), &[0, 3]);
    }

    #[test]
    fn owned_1d_shape() {
        let a = Array::plain_ndarray(array![1i32, 2, 3]).unwrap();
        assert_eq!(a.shape(), &[3u64]);
    }

    #[test]
    fn owned_1d_dtype_i32() {
        use crate::dtype::ScalarKind;
        let a = Array::plain_ndarray(array![0i32]).unwrap();
        assert_eq!(a.dtype().try_to_scalar(), Some(ScalarKind::I32));
    }

    #[test]
    fn view_1d_shape() {
        let nd = array![1i32, 2, 3];
        let a = Array::plain_ndarray_ref(&nd).unwrap();
        assert_eq!(a.shape(), &[3u64]);
    }

    #[test]
    fn plain_ndarray_view_reads_back_the_borrowed_data() {
        let owned = ndarray::array![[1i32, 2, 3], [4, 5, 6]];
        let array = Array::plain_ndarray_view(owned.view()).unwrap();
        assert_eq!(array.to_ndarray().unwrap(), owned);

        // A transposed view is non-contiguous, so the strides come from the view itself.
        let transposed = Array::plain_ndarray_view(owned.t()).unwrap();
        assert_eq!(
            transposed.to_ndarray().unwrap(),
            owned.t().as_standard_layout().into_owned()
        );
    }

    #[test]
    fn too_many_elements_is_an_error() {
        use crate::error::ErrorKind;

        // A broadcast array addresses one element, but ndarray can't view more than isize::MAX.
        let data = [0u8];
        let make = |len: u64| unsafe {
            Array::<crate::storage::PlainView<'_, u8>>::plain_ndarray_ptr(
                data.as_ptr(),
                &[len, 2],
                &[0, 0],
                <u8 as crate::dtype::Dtyped>::DTYPE,
            )
        };
        assert!(make(isize::MAX as u64 / 2).is_ok());
        let err = make(isize::MAX as u64 / 2 + 1).map(|_| ()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidShapeOperation);
    }

    #[test]
    fn plain_ndarray_mut_shares_the_data() {
        let mut nd = array![[1i32, 2, 3], [4, 5, 6]];
        let ptr = nd.as_ptr().cast::<u8>();
        let mut a = unsafe { Array::plain_ndarray_ref_mut(&mut nd) }.unwrap();
        assert_eq!(a.data_ptr(), ptr);
        assert_eq!(a.to_ndarray().unwrap(), array![[1, 2, 3], [4, 5, 6]]);
        a.as_data_slice_mut().unwrap()[0] = 10;
        assert_eq!(nd[[0, 0]], 10);

        // A transposed view, written at its own strides
        let mut a =
            unsafe { Array::plain_ndarray_view_mut(nd.view_mut().reversed_axes()) }.unwrap();
        assert_eq!(a.strides(), &[4, 12]);
        a.assign_ndarray(&[2, 0], &array![[30, 60]]).unwrap();
        assert_eq!(nd, array![[10, 2, 30], [4, 5, 60]]);

        // A shared `ArcArray` view is un-shared into a new layout
        let base = ndarray::ArcArray::from_shape_vec(12, (0..12i32).collect()).unwrap();
        let _keep = base.clone();
        let mut v = base.slice_move(s![..;3]);
        let a = unsafe { Array::plain_ndarray_ref_mut(&mut v) }.unwrap();
        assert_eq!(a.to_ndarray().unwrap(), array![0, 3, 6, 9]);

        let mut reversed = nd.slice_mut(s![.., ..;-1]);
        let err = unsafe { Array::plain_ndarray_view_mut(reversed.view_mut()) }
            .map(|_| ())
            .unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArgument);
    }
}
