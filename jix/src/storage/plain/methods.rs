use std::marker::PhantomData;

use crate::error::{Result, bail, check_alloc_size, ensure};
use crate::storage::plain::PlainDataOwned;
use crate::storage::{
    ElementType, Plain, PlainBase, PlainData, PlainDataMut, PlainDataView, PlainDataViewMut,
    PlainView, PlainViewMut,
};
use crate::util::{DimArray, NdCopier, PtrMutNoalias, PtrNoalias, SendSync, dim_arr};
use crate::{Array, Storage, StorageBase};

impl<A: PlainDataMut, ET> PlainBase<A, ET> {
    fn as_view_mut(&mut self) -> PlainBase<PlainDataViewMut<'_>, ET> {
        PlainBase {
            allocation: PlainDataViewMut::new(),
            data: self.data,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            dtype: self.dtype.clone(),
            element_type: PhantomData,
            spec: self.spec.clone(),
        }
    }
}

impl<A: PlainData, ET> PlainBase<A, ET> {
    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.data.as_ptr()
    }

    pub(super) fn as_view(&self) -> PlainBase<PlainDataView<'_>, ET> {
        PlainBase {
            allocation: PlainDataView::new(),
            data: self.data,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            dtype: self.dtype.clone(),
            element_type: PhantomData,
            spec: self.spec.clone(),
        }
    }

    fn to_owned(&self) -> Result<PlainBase<PlainDataOwned, ET>> {
        let shape = dim_arr(self.shape.len(), |d| self.shape[d] as usize);
        let itemsize = self.dtype.itemsize() as usize;
        check_alloc_size(&shape, itemsize)?;

        // Contiguous strides, from the innermost dim of the layout order out
        let mut strides = dim_arr(shape.len(), |_| 0);
        let mut stride = itemsize;
        for &d in self.spec.as_ref().read_layout_order().iter().rev() {
            strides[d as usize] = stride;
            stride *= shape[d as usize].max(1);
        }

        let nitems = shape.iter().product::<usize>();
        let nbytes = nitems * itemsize;
        let mut allocation = PlainDataOwned::alloc(nbytes, self.dtype.alignment().as_usize())?;
        if nitems > 0 {
            let src_span = itemsize
                + std::iter::zip(&shape, &self.strides)
                    .map(|(&len, &stride)| (len - 1) * stride)
                    .sum::<usize>();
            unsafe {
                let src = PtrNoalias::new(self.data.as_ptr(), src_span);
                let dst = PtrMutNoalias::new(allocation.as_mut_ptr(), nbytes);
                NdCopier::new(&self.dtype).copy(
                    src,
                    dst,
                    &shape,
                    &self.strides,
                    &strides,
                    &self.dtype,
                );
            }
        }

        Ok(PlainBase {
            data: unsafe { SendSync::new(allocation.ptr) },
            allocation,
            shape: self.shape.clone(),
            strides,
            dtype: self.dtype.clone(),
            element_type: PhantomData,
            spec: self.spec.clone(),
        })
    }

    #[inline]
    fn strides(&self) -> &[usize] {
        self.strides.as_ref()
    }
}

/// Methods of the plain (uncompressed) storages [`Plain`], [`PlainView`] and [`PlainBase`], and of
/// pointers to them.
///
/// An [`Array`] of such a storage has the same methods (see e.g. [`Array::data_ptr`]).
///
/// See also [`PlainStorageMethodsMut`].
pub trait PlainStorageMethods: StorageBase + crate::util::Sealed {
    /// See [`Array::data_ptr`].
    fn data_ptr(&self) -> *const u8;

    /// See [`Array::strides`].
    fn strides(&self) -> &[usize];

    /// See [`Array::plain_view`].
    fn plain_view(&self) -> PlainView<'_, Self::ElementType>
    where
        Self: Sized;
}
macro_rules! impl_plain_storage_methods {
    ([$($gen:tt)*] $S:ty $(, .$field:tt)?) => {
        impl<$($gen)*> crate::util::Sealed for $S {}
        impl<$($gen)*> crate::storage::PlainStorageMethods for $S {
            #[inline]
            fn data_ptr(&self) -> *const u8 {
                self $(.$field)? .as_ptr()
            }

            #[inline]
            fn strides(&self) -> &[usize] {
                self $(.$field)? .strides()
            }

            #[inline]
            fn plain_view(&self) -> crate::storage::PlainView<'_, Self::ElementType> {
                self $(.$field)? .as_view()
            }
        }

        impl<$($gen)*> crate::storage::StorageReadParamsMut for $S {
            #[inline]
            fn read_params_mut(&mut self) -> &mut crate::storage::ReadParams {
                self $(.$field)? .spec.read_params_mut()
            }
        }
    };
}
impl_plain_storage_methods!([A: PlainData, ET: ElementType] PlainBase<A, ET>);
macro_rules! impl_plain_storage_methods_ptr {
    ($Ptr:ty) => {
        impl<S: PlainStorageMethods> PlainStorageMethods for $Ptr {
            #[inline]
            fn data_ptr(&self) -> *const u8 {
                (**self).data_ptr()
            }

            #[inline]
            fn strides(&self) -> &[usize] {
                (**self).strides()
            }

            #[inline]
            fn plain_view(&self) -> PlainView<'_, Self::ElementType> {
                (**self).plain_view()
            }
        }
    };
}

impl_plain_storage_methods_ptr!(&S);
impl_plain_storage_methods_ptr!(&mut S);
impl_plain_storage_methods_ptr!(Box<S>);
impl_plain_storage_methods_ptr!(std::rc::Rc<S>);
impl_plain_storage_methods_ptr!(std::sync::Arc<S>);

/// Methods of the plain (uncompressed) storages that allow mutable access.
///
/// See also [`PlainStorageMethods`].
pub trait PlainStorageMethodsMut: PlainStorageMethods {
    /// See [`Array::data_ptr_mut`].
    fn data_ptr_mut(&mut self) -> *mut u8;

    /// See [`Array::plain_view_mut`].
    fn plain_view_mut(&mut self) -> PlainViewMut<'_, Self::ElementType>
    where
        Self: Sized;
}
impl<A: PlainDataMut, ET: ElementType> PlainStorageMethodsMut for PlainBase<A, ET> {
    #[inline]
    fn data_ptr_mut(&mut self) -> *mut u8 {
        self.data.as_ptr()
    }

    #[inline]
    fn plain_view_mut(&mut self) -> PlainViewMut<'_, ET> {
        self.as_view_mut()
    }
}
macro_rules! impl_plain_storage_methods_mut_ptr {
    ($Ptr:ty) => {
        impl<S: PlainStorageMethodsMut> PlainStorageMethodsMut for $Ptr {
            #[inline]
            fn data_ptr_mut(&mut self) -> *mut u8 {
                (**self).data_ptr_mut()
            }

            #[inline]
            fn plain_view_mut(&mut self) -> PlainViewMut<'_, Self::ElementType> {
                (**self).plain_view_mut()
            }
        }
    };
}
impl_plain_storage_methods_mut_ptr!(&mut S);
impl_plain_storage_methods_mut_ptr!(Box<S>);

impl<S: PlainStorageMethods> Array<S> {
    /// A raw pointer to the first element, at index `[0, 0, ..., 0]`.
    ///
    /// Element `[i0, i1, ...]` is at byte offset `i0 * strides[0] + i1 * strides[1] + ...` (see
    /// [`strides`](Self::strides)). The pointer may not be aligned to the element type if the
    /// array was made with [`Array::plain_ndarray_ptr`].
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::{array, s};
    ///
    /// let nd = array![[1u8, 2, 3], [4, 5, 6]];
    /// let a = Array::plain_ndarray_ref(&nd)?;
    /// assert_eq!(a.data_ptr(), nd.as_ptr()); // no copy
    ///
    /// let b = Array::plain_ndarray_view(nd.slice(s![1.., 1..]))?;
    /// assert_eq!(unsafe { *b.data_ptr() }, 5);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn data_ptr(&self) -> *const u8 {
        self.storage.data_ptr()
    }

    /// A raw mutable pointer to the first element, at index `[0, 0, ..., 0]`.
    ///
    /// Same as [`data_ptr`](Self::data_ptr), but the data may be written through it.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let mut a = Array::plain_ndarray(array![[1u8, 2], [3, 4]])?;
    /// unsafe { *a.data_ptr_mut() = 10 };
    /// assert_eq!(a.to_ndarray()?, array![[10, 2], [3, 4]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn data_ptr_mut(&mut self) -> *mut u8
    where
        S: PlainStorageMethodsMut,
    {
        self.storage.data_ptr_mut()
    }

    /// The stride of each dimension, **in bytes** (ndarray's strides are in elements).
    ///
    /// Strides are never negative. A stride of 0 is a broadcast dim. The stride of a dim of
    /// length 1 is never used and may be anything.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::{s, Array3};
    ///
    /// let nd = Array3::<f64>::zeros((2, 3, 4));
    /// assert_eq!(Array::plain_ndarray_ref(&nd)?.strides(), &[96, 32, 8]);
    ///
    /// let every_other = nd.slice(s![.., .., ..;2]);
    /// assert_eq!(Array::plain_ndarray_view(every_other)?.strides(), &[96, 32, 16]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn strides(&self) -> &[usize] {
        self.storage.strides()
    }

    /// Check if the data is in standard layout: C-contiguous, i.e. row-major with no gaps.
    ///
    /// Dims of length 1 are ignored, and an array with no elements is always in standard layout.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::{Array2, s};
    ///
    /// let nd = Array2::<f32>::zeros((3, 4));
    /// assert!(Array::plain_ndarray_ref(&nd)?.is_standard_layout());
    /// assert!(!Array::plain_ndarray_view(nd.t())?.is_standard_layout());
    /// assert!(Array::plain_ndarray_view(nd.slice(s![1..2, ..]))?.is_standard_layout());
    /// assert!(!Array::plain_ndarray_view(nd.slice(s![.., 1..3]))?.is_standard_layout());
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn is_standard_layout(&self) -> bool {
        // TODO: keep a pre-computed flag for this
        let shape = self.shape();
        if shape.contains(&0) {
            return true;
        }
        let mut expected = self.dtype().itemsize() as u64;
        for (&len, &stride) in std::iter::zip(shape, self.strides()).rev() {
            if len > 1 && stride as u64 != expected {
                return false;
            }
            expected *= len;
        }
        true
    }

    /// Check if the data is contiguous: the elements fill one block of memory with no gaps, with
    /// the dims in any order (C, Fortran, or any other permutation).
    ///
    /// Dims of length 1 are ignored, and an array with no elements is always contiguous. A
    /// broadcast dim (stride 0) makes the array non-contiguous.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::{s, Array2};
    ///
    /// let nd = Array2::<f32>::zeros((3, 4));
    /// assert!(Array::plain_ndarray_ref(&nd)?.is_contiguous());
    /// assert!(Array::plain_ndarray_view(nd.t())?.is_contiguous()); // Fortran layout
    /// assert!(!Array::plain_ndarray_view(nd.slice(s![.., ..;2]))?.is_contiguous());
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        // TODO: keep a pre-computed flag for this
        let shape = self.shape();
        if shape.contains(&0) {
            return true;
        }
        let strides = self.strides();
        // Walk the stepped dims from the innermost (smallest stride) out: each must start right
        // where the dims inside it end.
        let mut dims = (0..shape.len())
            .filter(|&d| shape[d] > 1)
            .collect::<DimArray<usize>>();
        dims.sort_by_key(|&d| strides[d]);
        let mut expected = self.dtype().itemsize() as u64;
        for d in dims {
            if strides[d] as u64 != expected {
                return false;
            }
            expected *= shape[d];
        }
        true
    }

    /// The raw bytes of the array in row-major order, or `None` if it is not in
    /// [standard layout](Self::is_standard_layout).
    ///
    /// Works for any element type, including [`TypeDyn`](crate::TypeDyn), and for unaligned data.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let a = Array::plain_ndarray(array![[1u16, 2], [3, 4]])?;
    /// assert_eq!(a.as_data_bytes(), Some(&[1u8, 0, 2, 0, 3, 0, 4, 0][..]));
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn as_data_bytes(&self) -> Option<&[u8]> {
        if !self.is_standard_layout() {
            return None;
        }
        let nbytes = self.nitems() as usize * self.dtype().itemsize() as usize;
        if nbytes == 0 {
            return Some(&[]);
        }
        Some(unsafe { std::slice::from_raw_parts(self.data_ptr(), nbytes) })
    }

    /// The raw bytes of the array in row-major order, mutably, or `None` if it is not in
    /// [standard layout](Self::is_standard_layout).
    ///
    /// See [`as_data_bytes`](Self::as_data_bytes).
    #[inline]
    pub fn as_data_bytes_mut(&mut self) -> Option<&mut [u8]>
    where
        S: PlainStorageMethodsMut,
    {
        if !self.is_standard_layout() {
            return None;
        }
        let nbytes = self.nitems() as usize * self.dtype().itemsize() as usize;
        if nbytes == 0 {
            return Some(&mut []);
        }
        Some(unsafe { std::slice::from_raw_parts_mut(self.data_ptr_mut(), nbytes) })
    }

    /// The elements of the array in row-major order, or `None` if it is not in
    /// [standard layout](Self::is_standard_layout) or the data is not aligned to the element
    /// type.
    ///
    /// Data from an ndarray is always aligned; only [`Array::plain_ndarray_ptr`] and
    /// [`PlainBase::new`] can make unaligned arrays. Needs a compile-time element type: for
    /// [`TypeDyn`](crate::TypeDyn), call [`Array::into_typed`] first.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let a = Array::plain_ndarray(array![[1.0f32, 2.0], [3.0, 4.0]])?;
    /// assert_eq!(a.as_data_slice(), Some(&[1.0f32, 2.0, 3.0, 4.0][..]));
    ///
    /// let t = Array::plain_ndarray(array![[1.0f32, 2.0], [3.0, 4.0]].reversed_axes())?;
    /// assert_eq!(t.as_data_slice(), None); // not row-major
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn as_data_slice(&self) -> Option<&[S::Item]>
    where
        S: Storage,
    {
        if !self.is_standard_layout() {
            return None;
        }
        let nitems = self.nitems() as usize;
        if nitems == 0 {
            return Some(&[]);
        }
        let ptr = self.data_ptr().cast::<S::Item>();
        ptr.is_aligned()
            .then(|| unsafe { std::slice::from_raw_parts(ptr, nitems) })
    }

    /// The elements of the array in row-major order, mutably, or `None` if it is not in
    /// [standard layout](Self::is_standard_layout) or the data is not aligned to the element
    /// type.
    ///
    /// See [`as_data_slice`](Self::as_data_slice).
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let mut a = Array::plain_ndarray(array![[1.0f32, 2.0], [3.0, 4.0]])?;
    /// a.as_data_slice_mut().unwrap()[1] = 20.0;
    /// assert_eq!(a.to_ndarray()?, array![[1.0f32, 20.0], [3.0, 4.0]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn as_data_slice_mut(&mut self) -> Option<&mut [S::Item]>
    where
        S: Storage + PlainStorageMethodsMut,
    {
        if !self.is_standard_layout() {
            return None;
        }
        let nitems = self.nitems() as usize;
        if nitems == 0 {
            return Some(&mut []);
        }
        let ptr = self.data_ptr_mut().cast::<S::Item>();
        ptr.is_aligned()
            .then(|| unsafe { std::slice::from_raw_parts_mut(ptr, nitems) })
    }

    /// Borrow the data as an [`ndarray::ArrayView`], without a copy.
    ///
    /// Works for any layout, including sliced and broadcast ones. `D` (e.g. `Ix2` or `IxDyn`)
    /// is checked against the array's ndim at runtime. Needs a compile-time element type: for
    /// [`TypeDyn`](crate::TypeDyn), call [`Array::into_typed`] first.
    ///
    /// # Errors
    ///
    /// - [`InvalidShapeOperation`](crate::error::ErrorKind::InvalidShapeOperation) - `D` has a
    ///   different ndim than the array.
    /// - [`InvalidArgument`](crate::error::ErrorKind::InvalidArgument) - the data is not aligned
    ///   to the element type, or a stride is not a whole number of elements. Only possible for
    ///   arrays made with [`Array::plain_ndarray_ptr`] or [`PlainBase::new`].
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::{array, s, Ix2};
    ///
    /// let nd = array![[1i32, 2, 3, 4], [5, 6, 7, 8]];
    /// let a = Array::plain_ndarray_view(nd.slice(s![.., ..;2]))?;
    ///
    /// let view = a.as_ndarray::<Ix2>()?;
    /// assert_eq!(view, array![[1, 3], [5, 7]]);
    /// assert_eq!(view.as_ptr(), nd.as_ptr()); // same memory
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn as_ndarray<D>(&self) -> Result<ndarray::ArrayView<'_, S::Item, D>>
    where
        S: Storage,
        D: ndarray::Dimension,
    {
        use ndarray::ShapeBuilder;

        let shape = self.shape();
        let ndim = shape.len();
        if let Some(expected) = D::NDIM {
            ensure!(
                ndim == expected,
                InvalidShapeOperation,
                "Can't create ndarray view of ndim {ndim} as an ndarray of ndim {expected}"
            );
        }
        let mut dim = D::zeros(ndim);
        for d in 0..ndim {
            dim[d] = shape[d] as usize;
        }
        if shape.contains(&0) {
            let ptr = std::ptr::NonNull::<S::Item>::dangling().as_ptr();
            return Ok(unsafe { ndarray::ArrayView::from_shape_ptr(dim, ptr) });
        }

        let ptr = self.data_ptr().cast::<S::Item>();
        ensure!(
            ptr.is_aligned(),
            InvalidArgument,
            "Can't create ndarray view: data pointer {ptr:?} is not aligned to the element alignment {}",
            align_of::<S::Item>()
        );
        let mut strides = D::zeros(ndim);
        for d in 0..ndim {
            let stride = self.strides()[d];
            strides[d] = if stride.is_multiple_of(size_of::<S::Item>()) {
                stride / size_of::<S::Item>()
            } else if shape[d] == 1 {
                0 // never stepped
            } else {
                bail!(
                    InvalidArgument,
                    "Can't create ndarray view: stride {stride} of dim {d} is not a multiple of the itemsize {}",
                    size_of::<S::Item>()
                );
            };
        }
        Ok(unsafe { ndarray::ArrayView::from_shape_ptr(dim.strides(strides), ptr) })
    }

    /// Borrow the data as an [`ndarray::ArrayViewMut`], without a copy.
    ///
    /// See [`as_ndarray`](Self::as_ndarray).
    ///
    /// # Errors
    ///
    /// Same as [`as_ndarray`](Self::as_ndarray), and
    /// [`InvalidArgument`](crate::error::ErrorKind::InvalidArgument) if elements may overlap in
    /// memory, e.g. a broadcast dim. Only possible for arrays made with [`PlainBase::new`].
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::{array, s, Ix2};
    ///
    /// let mut a = Array::plain_ndarray(array![[1i32, 2, 3], [4, 5, 6]])?;
    /// a.as_ndarray_mut::<Ix2>()?.slice_mut(s![.., 1]).fill(0);
    /// assert_eq!(a.to_ndarray()?, array![[1, 0, 3], [4, 0, 6]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    pub fn as_ndarray_mut<D>(&mut self) -> Result<ndarray::ArrayViewMut<'_, S::Item, D>>
    where
        S: Storage + PlainStorageMethodsMut,
        D: ndarray::Dimension,
    {
        use ndarray::ShapeBuilder;

        let view = self.as_ndarray::<D>()?;
        let dim = view.raw_dim();
        if view.is_empty() {
            let ptr = std::ptr::NonNull::<S::Item>::dangling().as_ptr();
            return Ok(unsafe { ndarray::ArrayViewMut::from_shape_ptr(dim, ptr) });
        }
        let mut strides = D::zeros(dim.ndim());
        for (stride, &s) in std::iter::zip(strides.slice_mut(), view.strides()) {
            *stride = s as usize;
        }

        // Walk the stepped dims from the innermost (smallest stride) out: each must step over
        // all the elements of the dims inside it.
        let mut dims = (0..dim.ndim())
            .filter(|&d| dim[d] > 1)
            .collect::<DimArray<usize>>();
        dims.sort_by_key(|&d| strides[d]);
        let mut span = 1;
        for d in dims {
            ensure!(
                strides[d] >= span,
                InvalidArgument,
                "Can't create mutable ndarray view: elements may overlap in memory"
            );
            span += (dim[d] - 1) * strides[d];
        }

        let ptr = self.data_ptr_mut().cast::<S::Item>();
        Ok(unsafe { ndarray::ArrayViewMut::from_shape_ptr(dim.strides(strides), ptr) })
    }

    /// Borrow the array as a [`PlainView`] array, without a copy.
    ///
    /// The view has the same data, layout and read params. Unlike [`view`](Self::view), its type
    /// does not depend on the storage, e.g. a [`Plain`] array and a [`PlainView`] array give the
    /// same view type.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let a = Array::plain_ndarray(array![[1i32, 2], [3, 4]])?;
    /// let v = a.plain_view();
    /// assert_eq!(v.data_ptr(), a.data_ptr()); // no copy
    /// assert_eq!(v.to_ndarray()?, array![[1, 2], [3, 4]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn plain_view(&self) -> Array<PlainView<'_, S::ElementType>> {
        Array::from_storage(self.storage.plain_view())
    }

    /// Borrow the array mutably as a [`PlainViewMut`] array, without a copy.
    ///
    /// Same as [`plain_view`](Self::plain_view), but supports mutable access to the array elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let mut a = Array::plain_ndarray(array![[1i32, 2], [3, 4]])?;
    /// a.plain_view_mut().assign_ndarray(&[1, 0], &array![[30, 40]])?;
    /// assert_eq!(a.to_ndarray()?, array![[1, 2], [30, 40]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn plain_view_mut(&mut self) -> Array<PlainViewMut<'_, S::ElementType>>
    where
        S: PlainStorageMethodsMut,
    {
        Array::from_storage(self.storage.plain_view_mut())
    }
}

impl<ET: ElementType> Clone for Plain<ET> {
    fn clone(&self) -> Self {
        self.to_owned().expect("Failed to clone Plain storage")
    }
}
impl<ET> Clone for PlainView<'_, ET> {
    fn clone(&self) -> Self {
        PlainBase {
            allocation: self.allocation,
            data: self.data,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            dtype: self.dtype.clone(),
            element_type: PhantomData,
            spec: self.spec.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{ArrayD, array, s};

    use crate::Array;

    #[test]
    fn methods_standard_layout() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let a = Array::plain_ndarray_ref(&nd).unwrap();
        assert_eq!(a.data_ptr(), nd.as_ptr().cast::<u8>());
        assert_eq!(a.strides(), &[12, 4]);
        assert!(a.is_standard_layout());
        assert!(a.is_contiguous());
        assert_eq!(a.as_data_slice(), Some(&[1, 2, 3, 4, 5, 6][..]));
        let bytes = nd.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        assert_eq!(a.as_data_bytes(), Some(&bytes[..]));
        assert_eq!(a.as_ndarray().unwrap(), nd);
    }

    #[test]
    fn methods_fortran_layout() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let a = Array::plain_ndarray(nd.clone().reversed_axes()).unwrap();
        assert_eq!(a.strides(), &[4, 12]);
        assert!(!a.is_standard_layout());
        assert!(a.is_contiguous());
        assert_eq!(a.as_data_slice(), None);
        assert_eq!(a.as_data_bytes(), None);
        assert_eq!(a.as_ndarray().unwrap(), nd.t());
    }

    #[test]
    fn methods_permuted_3d_is_contiguous() {
        let nd = ArrayD::from_shape_vec(vec![2, 3, 4], (0..24).collect::<Vec<i64>>()).unwrap();
        let permuted = nd.view().permuted_axes(vec![1, 2, 0]);
        let a = Array::plain_ndarray_view(permuted.clone()).unwrap();
        assert!(!a.is_standard_layout());
        assert!(a.is_contiguous());
        assert_eq!(a.as_ndarray::<ndarray::IxDyn>().unwrap(), permuted);
    }

    #[test]
    fn methods_through_pointers() {
        use std::sync::Arc;

        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let a = Array::plain_ndarray(nd.clone()).unwrap();
        let ptr = a.data_ptr();

        // Through a `Box`, which allows mutable access
        let mut boxed = Array::from_storage(Box::new(a.into_storage()));
        assert_eq!(boxed.data_ptr(), ptr);
        assert_eq!(boxed.as_data_slice(), Some(&[1, 2, 3, 4, 5, 6][..]));
        boxed.read_params_mut().set_read_size((16, 32));
        assert_eq!(boxed.read_params().read_size(), (16, 32));

        // Through a shared pointer
        let arc = Array::from_storage(Arc::new(boxed.into_storage()));
        assert_eq!(arc.data_ptr(), ptr);
        assert_eq!(arc.strides(), &[12, 4]);
        assert_eq!(arc.view().as_ndarray().unwrap(), nd);
    }

    #[test]
    fn methods_with_gaps() {
        let nd = array![[1i32, 2, 3, 4], [5, 6, 7, 8]];
        for sliced in [nd.slice(s![.., ..;2]), nd.slice(s![.., 1..3])] {
            let a = Array::plain_ndarray_view(sliced).unwrap();
            assert_eq!(a.data_ptr(), sliced.as_ptr().cast::<u8>());
            assert!(!a.is_standard_layout());
            assert!(!a.is_contiguous());
            assert_eq!(a.as_data_slice(), None);
            assert_eq!(a.as_data_bytes(), None);
            let view = a.as_ndarray::<ndarray::Ix2>().unwrap();
            assert_eq!(view, sliced);
            assert_eq!(view.as_ptr(), sliced.as_ptr());
        }
        // A row slice has no gaps.
        let row = nd.slice(s![1..2, ..]);
        let a = Array::plain_ndarray_view(row).unwrap();
        assert!(a.is_standard_layout());
        assert_eq!(a.as_data_slice(), Some(&[5, 6, 7, 8][..]));
    }

    #[test]
    fn methods_ignore_length_one_dims() {
        // A length-1 dim with a stride that is neither packed nor a whole number of elements.
        let data = [1u16, 2, 3];
        let a = unsafe {
            Array::<crate::storage::PlainView<'_, u16>>::plain_ndarray_ptr(
                data.as_ptr().cast(),
                &[1, 3],
                &[1001, 2],
                <u16 as crate::dtype::Dtyped>::DTYPE,
            )
        }
        .unwrap();
        assert!(a.is_standard_layout());
        assert!(a.is_contiguous());
        assert_eq!(a.as_data_slice(), Some(&data[..]));
        assert_eq!(a.as_ndarray().unwrap(), array![[1u16, 2, 3]]);
    }

    #[test]
    fn methods_broadcast() {
        let data = [7i32, 8];
        let a = unsafe {
            Array::<crate::storage::PlainView<'_, i32>>::plain_ndarray_ptr(
                data.as_ptr().cast(),
                &[3, 2],
                &[0, 4],
                <i32 as crate::dtype::Dtyped>::DTYPE,
            )
        }
        .unwrap();
        assert!(!a.is_standard_layout());
        assert!(!a.is_contiguous());
        assert_eq!(a.as_data_slice(), None);
        let view = a.as_ndarray::<ndarray::Ix2>().unwrap();
        assert_eq!(view, array![[7, 8], [7, 8], [7, 8]]);
        assert_eq!(view.strides(), &[0, 1]);
    }

    #[test]
    fn methods_empty() {
        let nd = ndarray::Array2::<f32>::zeros((0, 3));
        let a = Array::plain_ndarray(nd).unwrap();
        assert!(a.is_standard_layout());
        assert!(a.is_contiguous());
        assert_eq!(a.as_data_slice(), Some(&[][..]));
        assert_eq!(a.as_data_bytes(), Some(&[][..]));
        let view = a.as_ndarray::<ndarray::Ix2>().unwrap();
        assert_eq!(view.shape(), &[0, 3]);

        // An empty array may come with a null pointer.
        let a = unsafe {
            Array::<crate::storage::PlainView<'_, f32>>::plain_ndarray_ptr(
                std::ptr::null(),
                &[2, 0],
                &[3, 1],
                <f32 as crate::dtype::Dtyped>::DTYPE,
            )
        }
        .unwrap();
        assert_eq!(a.as_data_slice(), Some(&[][..]));
        assert_eq!(a.as_ndarray::<ndarray::Ix2>().unwrap().shape(), &[2, 0]);
    }

    #[test]
    fn methods_misaligned() {
        let backing = [0u64; 4];
        let base = unsafe { backing.as_ptr().cast::<u8>().add(1) };
        let a = unsafe {
            Array::<crate::storage::PlainView<'_, i32>>::plain_ndarray_ptr(
                base,
                &[2, 3],
                &[12, 4],
                <i32 as crate::dtype::Dtyped>::DTYPE,
            )
        }
        .unwrap();
        assert_eq!(a.data_ptr(), base);
        assert!(a.is_standard_layout());
        assert_eq!(a.as_data_bytes().map(<[u8]>::len), Some(24));
        assert_eq!(a.as_data_slice(), None);
        let err = a.as_ndarray::<ndarray::Ix2>().unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArgument);
    }

    #[test]
    fn methods_ndarray_view_errors() {
        use crate::error::ErrorKind;

        let a = Array::plain_ndarray(array![[1i32, 2], [3, 4]]).unwrap();
        let err = a.as_ndarray::<ndarray::Ix3>().unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidShapeOperation);

        // A stride that is not a whole number of elements on a stepped dim.
        let backing = [0u32; 8];
        let a = unsafe {
            Array::<crate::storage::PlainView<'_, u16>>::plain_ndarray_ptr(
                backing.as_ptr().cast(),
                &[2, 2],
                &[5, 2],
                <u16 as crate::dtype::Dtyped>::DTYPE,
            )
        }
        .unwrap();
        let err = a.as_ndarray::<ndarray::Ix2>().unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn methods_plain_base() {
        use crate::TypeDyn;
        use crate::dtype::Dtyped;
        use crate::storage::{PlainBase, PlainDataOwned};

        let data = PlainDataOwned::from_vec(vec![1i32, 2, 3, 4, 5, 6]);
        let ptr = data.as_ptr();
        let storage =
            unsafe { PlainBase::<_, TypeDyn>::new(data, ptr, &[3, 2], &[4, 12], i32::DTYPE) }
                .unwrap();
        let a = Array::from_storage(storage);
        assert_eq!(a.data_ptr(), ptr);
        assert_eq!(a.strides(), &[4, 12]);
        assert!(!a.is_standard_layout());
        assert!(a.is_contiguous());
        assert_eq!(a.as_data_bytes(), None);

        let a = a.into_typed::<i32>().unwrap();
        assert_eq!(a.as_data_slice(), None);
        assert_eq!(a.as_ndarray().unwrap(), array![[1, 4], [2, 5], [3, 6]]);
    }

    #[test]
    fn clone_is_contiguous_in_the_same_dim_order() {
        use ndarray::ShapeBuilder;

        let nd = ArrayD::from_shape_fn(vec![3, 4, 5].f(), |i| {
            (i[0] * 100 + i[1] * 10 + i[2]) as i32
        });
        let cases = [
            nd.clone(),
            nd.clone().slice_move(s![.., 1..3, ..]).into_dyn(),
            nd.clone().permuted_axes(vec![2, 0, 1]),
            nd.clone().slice_move(s![.., 0..0, ..]).into_dyn(),
            ArrayD::from_elem(vec![], 7),
        ];
        for nd in cases {
            let a = Array::plain_ndarray(nd.clone()).unwrap();
            let b = a.clone();
            assert_eq!(b.to_ndarray().unwrap(), nd);
            let view = b.as_ndarray::<ndarray::IxDyn>().unwrap();
            assert!(view.as_slice_memory_order().is_some());
            if !nd.is_empty() {
                let strides = a.as_ndarray::<ndarray::IxDyn>().unwrap().strides().to_vec();
                let mut order = (0..nd.ndim()).collect::<Vec<_>>();
                order.sort_by_key(|&d| std::cmp::Reverse(strides[d]));
                assert!(
                    order
                        .windows(2)
                        .all(|w| view.strides()[w[0]] > view.strides()[w[1]])
                );
            }
        }
    }

    #[test]
    fn clone_plain_view_shares_the_data() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let nd = nd.t();
        let a = Array::plain_ndarray_view(nd).unwrap();
        let b = a.clone();
        assert_eq!(b.to_ndarray().unwrap(), nd);
        let b_view = b.as_ndarray::<ndarray::Ix2>().unwrap();
        assert_eq!(b_view.as_ptr(), nd.as_ptr());
        assert_eq!(b_view.strides(), nd.strides());
    }

    #[test]
    fn methods_mut() {
        let mut a = Array::plain_ndarray(array![[1u16, 2, 3], [4, 5, 6]].reversed_axes()).unwrap();
        assert_eq!(a.as_data_slice_mut(), None);
        assert_eq!(a.as_data_bytes_mut(), None);
        a.as_ndarray_mut::<ndarray::Ix2>().unwrap()[[2, 0]] = 30;
        assert_eq!(a.to_ndarray().unwrap(), array![[1, 4], [2, 5], [30, 6]]);

        let mut a = Array::plain_ndarray(array![[1u16, 2], [3, 4]]).unwrap();
        a.as_data_bytes_mut().unwrap()[2] = 20;
        assert_eq!(a.as_data_slice_mut().unwrap(), &mut [1, 20, 3, 4]);
        unsafe { *a.data_ptr_mut().cast::<u16>() = 10 };
        assert_eq!(a.to_ndarray().unwrap(), array![[10, 20], [3, 4]]);

        let mut a = Array::plain_ndarray(ndarray::Array2::<f32>::zeros((0, 3))).unwrap();
        assert_eq!(a.as_data_slice_mut(), Some(&mut [][..]));
        assert_eq!(a.as_ndarray_mut::<ndarray::Ix2>().unwrap().shape(), &[0, 3]);
    }

    #[test]
    fn plain_view_shares_the_data() {
        use std::sync::Arc;

        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let mut a = Array::plain_ndarray(nd.clone().reversed_axes()).unwrap();
        a.read_params_mut().set_read_size((16, 32));
        let ptr = a.data_ptr();

        let v = a.plain_view();
        assert_eq!(v.data_ptr(), ptr);
        assert_eq!(v.strides(), a.strides());
        assert_eq!(v.read_params().read_size(), (16, 32));
        assert_eq!(v.to_ndarray().unwrap(), nd.t());
        // A view of a view, and through a shared pointer
        assert_eq!(v.plain_view().data_ptr(), ptr);
        let arc = Array::from_storage(Arc::new(a.into_storage()));
        assert_eq!(arc.plain_view().to_ndarray().unwrap(), nd.t());

        // Writes through a mutable view, a mutable view of it, and a boxed storage
        let mut a = Array::plain_ndarray(nd.clone()).unwrap();
        let mut v = a.plain_view_mut();
        v.assign_ndarray(&[0, 0], &array![[10]]).unwrap();
        v.plain_view_mut()
            .assign_ndarray(&[0, 1], &array![[20]])
            .unwrap();
        let mut boxed = Array::from_storage(Box::new(a.into_storage()));
        boxed
            .plain_view_mut()
            .assign_ndarray(&[0, 2], &array![[30]])
            .unwrap();
        assert_eq!(boxed.to_ndarray().unwrap(), array![[10, 20, 30], [4, 5, 6]]);
    }

    #[test]
    fn as_ndarray_mut_rejects_overlapping_elements() {
        use crate::TypeDyn;
        use crate::dtype::Dtyped;
        use crate::error::ErrorKind;
        use crate::storage::{PlainBase, PlainDataViewMut};

        let mut data = [1i32, 2, 3, 4, 5, 6];
        let make = |data: &mut [i32; 6], shape: &[u64], strides: &[usize]| {
            let ptr = data.as_mut_ptr().cast::<u8>();
            let storage = unsafe {
                PlainBase::<_, TypeDyn>::new(
                    PlainDataViewMut::new(),
                    ptr,
                    shape,
                    strides,
                    i32::DTYPE,
                )
            }
            .unwrap();
            Array::from_storage(storage).into_typed::<i32>().unwrap()
        };
        // A broadcast dim, and rows that overlap by one element
        for (shape, strides) in [([3, 2], [0, 4]), ([2, 3], [8, 4])] {
            let mut a = make(&mut data, &shape, &strides);
            let err = a.as_ndarray_mut::<ndarray::Ix2>().unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidArgument);
        }
        // Rows that touch but don't overlap, and a length-1 dim with a zero stride
        for (shape, strides) in [([2, 2], [8, 4]), ([1, 4], [0, 4])] {
            let mut a = make(&mut data, &shape, &strides);
            a.as_ndarray_mut::<ndarray::Ix2>().unwrap().fill(7);
        }
        assert_eq!(data, [7, 7, 7, 7, 5, 6]);
    }
}
