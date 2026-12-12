use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::OnceLock;

use jix_core::__private::ReadTiling;
use jix_core::storage::{
    Codec, CompactParams, CompactStorageMethods, DimPermutation, Filter, StorageAnyMut,
    StorageRwLock, StridedBuf,
};
use jix_core::{Array, ArrayAny, ArrayAnyMut, StorageBase, StorageMut, TypeDyn};
use numpy::npyffi::npy_intp;
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{
    PyIndexError, PyNotImplementedError, PyOverflowError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyAnyMethods, PyComplex, PyDict, PyFloat, PyInt, PyString, PyTuple};

use crate::dtype::dtype_to_numpy;
use crate::misc::shares_storage_impl;
use crate::ops::common::{broadcast_strides, trailing_dims_c_contiguous};
use crate::ops::{Operand, RoundingMode, broadcast_array_impl, cast_safe, plain_from_numpy};
use crate::type_hint::{
    Dim, ItemOrTuple, NumpyArray, NumpyDtype, Shape, ShapeLen, ValueOrUnimplemented,
};
use crate::util::{
    DimArray, IntoPyResult, NumpyDimArray, StorageFormatter, dim_arr, maybe_detach,
    numpy_empty_ordered, numpy_items,
};

/// A multi-dimensional compressed array.
///
/// `Array` is the central type in jix. It stores n-dimensional numeric data in a
/// block-compressed format - the array is divided into nd-blocks, each compressed
/// independently with Zstd. Data is decoded on demand: constructing an array or
/// chaining operations does no I/O. Actual decompression happens only when you
/// materialize the result, for example by indexing with `[]`, calling `.numpy()`,
/// `.plain()`, `.compact()`, or `.write_to()`.
///
/// # Creating arrays
///
/// | Function | Description |
/// |---|---|
/// | [`jix.compact(data)`][jix.compact] | Compress any array-like (NumPy array, list, scalar) into a new jix array. |
/// | [`jix.asarray(data)`][jix.asarray] | Create a jix array *view* of any array-like. Useful for mixing plain data with jix arrays in operations. |
/// | [`jix.read_array(path)`][jix.read_array] | Load an array from a `.jix` file. |
///
/// ```python
/// import jix
/// import numpy as np
///
/// # From a NumPy array
/// a = jix.compact(np.arange(100, dtype=np.float32).reshape(10, 10))
///
/// # From a list
/// b = jix.compact([[1, 2, 3], [4, 5, 6]])
///
/// # From a file
/// c = jix.read_array("data.jix")
/// ```
///
/// # Reading data
///
/// Call `.numpy()` (or `[]`) to decode the array - or a sub-region of it - into a NumPy
/// array. Unless `out=` is given, the result is a fresh allocation; mutations to it do not
/// affect the source array. Both forms accept the same index syntax:
///
/// ```python
/// a.numpy()           # full array
/// a.numpy(0)          # row 0 (integer drops that dim)
/// a.numpy(slice(1,4)) # rows 1-3 (slice keeps the dim)
/// a[0, 1:3]           # shorthand via __getitem__
/// a[..., -1]          # last column of any-rank array
/// ```
///
/// # Mutating arrays
///
/// Arrays are immutable by default. Pass `mutable=True` to [`jix.compact()`][jix.compact],
/// [`.plain()`][jix.Array.plain] or [`jix.read_array()`][jix.read_array] to create one that can
/// be mutated in place with `a[index] = value`:
///
/// ```python
/// a = jix.compact(np.zeros((4, 4), dtype=np.float32), mutable=True)
/// a[0] = 1.0                                   # a row, from a scalar
/// a[1:3, 2:] = np.ones((2, 2), dtype=np.float32)
/// a[3] = jix.compact(np.arange(4, dtype=np.float32)) * 2  # a lazy view, computed while written
/// ```
///
/// Mutating a compact array decompresses and re-compresses only the blocks the region touches.
/// Lazy views of a mutable array, such as `a + 1`, read its current data, so they see later
/// mutations. A mutable array uses a lock internally to sync reads and writes, so it has some
/// additional overhead.
///
/// # Operations
///
/// Operations return a new `Array` that wraps the input and records the transformation.
/// No data is copied or computed at call time - the computation runs in a single pass when
/// you read the result. Chains compose without intermediate allocations:
///
/// ```python
/// result = (a.cast('float64') - a.mean()).abs().sum(dim=0).numpy()
/// ```
///
/// A longer example, from compression through a lazy pipeline to a file:
///
/// ```python
/// import jix
/// import numpy as np
///
/// # Compress a 2-D float32 NumPy array.
/// a = jix.compact(np.array([[1.5, 2.0, -9.0], [3.14, 6.17, 0.0]], dtype=np.float32))
/// assert a.shape == (2, 3)
/// assert a.dtype == np.float32
///
/// # Read a single element and a sub-region. Only the blocks they touch are
/// # decompressed, not the whole array, so random access reads are relatively fast.
/// assert a[1, 1] == np.float32(6.17)
/// assert np.array_equal(a[0:2, 1:3], np.array([[2.0, -9.0], [6.17, 0.0]], dtype=np.float32))
///
/// # Apply operations, creating lazy views. Operands can be jix arrays, NumPy arrays or
/// # Python scalars, and broadcast against each other as in NumPy.
/// scaled = a.exp().floor() * 2 + np.ones(3, dtype=np.float32)
/// # Lazy views are still arrays: reading data runs the pipeline on demand, possibly on a
/// # subset of the original array.
/// assert scaled.shape == (2, 3)
/// assert scaled[1, 1] == 957.0
///
/// # Reduce, cast, and materialize the pipeline by recompressing.
/// result = scaled.argmax(dim=1).cast("int16").compact()
/// assert result.shape == (2,)
/// assert result.dtype == np.int16
/// result.write_to("result.jix")
/// ```
///
/// ## Shape operations
///
/// Shape operations remap the array's indices without copying data, returning lazy views.
/// Reshape (and its `flatten` shorthand) is the most prone to read-amplification: when the
/// new layout crosses block boundaries that the original layout respected, reading the view
/// may decompress more data than the request appears to touch. Materialize the result with
/// [`.compact()`][jix.Array.compact] to re-encode with a block layout suited to the new
/// shape when you intend to read it more than once.
///
/// # Persistence
///
/// Save an array with [`.write_to(path)`][jix.Array.write_to] or
/// [`jix.write_array()`][jix.write_array], and reload it with [`jix.read_array()`][jix.read_array].
/// Multiple arrays can be written back-to-back into a single file and read back by supplying
/// `offset` and `len`.
///
/// ```python
/// a.write_to("data.jix")
/// b = jix.read_array("data.jix")
/// ```
///
/// # Copying and re-encoding
///
/// [`.compact()`][jix.Array.compact] materializes the current array (including any pending lazy
/// operations) into a new compressed array. This is also the way to tune the block layout
/// after shape-changing operations:
///
/// ```python
/// # Transpose and re-encode with a block layout suited for column access
/// b = jix.compact(a.T, params={"block_shape": [1024, 1]})
/// ```
///
/// # Architecture overview
///
/// Internally each `Array` holds a type-erased storage object that provides three main things: the
/// array's shape, its element dtype, and the ability to read any rectangular sub-region into a raw
/// byte buffer. The primary concrete storage is a heap-allocated block-compressed backend; a
/// memory-mapped variant is also available. Every operation constructs a new storage that wraps the
/// input(s) and applies its transformation on each read request. Reads release the GIL while
/// decompressing, so Python threads can run concurrently. A mutable array keeps its storage
/// behind a read-write lock, and this capability must be opt in explicitly during construction,
/// as it adds an additional overhead for every data access.
#[pyclass(name = "Array", module = "jix", frozen)]
pub struct PyArray {
    /// The array.
    ///
    /// A mutable array holds a [`MutableStorage`], see [`PyArray::as_mutable`].
    pub(crate) arr: ArrayAny,
    numpy_dtype: OnceLock<Py<PyArrayDescr>>,
}
type MutableStorage = StorageRwLock<StorageAnyMut>;

impl PyArray {
    #[inline]
    pub(crate) fn new(array: ArrayAny) -> Self {
        Self {
            arr: array,
            numpy_dtype: OnceLock::new(),
        }
    }
    #[inline]
    pub(crate) fn new_mut(array: ArrayAnyMut) -> Self {
        let storage: MutableStorage = StorageRwLock::new(array.into_storage());
        Self::new(Array::from_storage(storage).into_any())
    }

    #[inline]
    pub(crate) fn new_mut_maybe(
        array: Array<impl StorageMut<ElementType = TypeDyn> + Send + Sync + 'static>,
        mutable: bool,
    ) -> Self {
        if mutable {
            Self::new_mut(array.into_any_mut())
        } else {
            Self::new(array.into_any())
        }
    }

    fn as_mutable(&self) -> Option<Array<&MutableStorage>> {
        self.arr
            .storage()
            .downcast_ref::<MutableStorage>()
            .map(Array::from_storage)
    }

    #[allow(clippy::type_complexity)]
    fn parse_index<'py>(
        &self,
        index: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(DimArray<Range<u64>>, DimArray<u64>, DimArray<bool>)> {
        let arr_shape = self.arr.shape();
        let parsed = crate::ops::parse_basic_index(arr_shape, index)?;

        let mut index = DimArray::new();
        let mut out_shape = DimArray::new();
        for (dim, item) in parsed.items.iter().enumerate() {
            let start = item.start.unwrap() as u64;
            let end = item.end.unwrap() as u64;
            index.push(start..end);
            if !parsed.drop_dims[dim] {
                out_shape.push(end - start);
            }
        }

        let ndim = arr_shape.len();
        if index.len() != ndim {
            return Err(PyIndexError::new_err(format!(
                "index has {} dimensions, but array has {ndim}",
                index.len()
            )));
        }
        for (dim, r) in index.iter().enumerate() {
            if r.start > r.end || r.end > arr_shape[dim] {
                return Err(PyIndexError::new_err(format!(
                    "index {r:?} is out of bounds for dim {dim} with size {}",
                    arr_shape[dim]
                )));
            }
        }
        Ok((index, out_shape, parsed.drop_dims))
    }

    fn check_output_array(
        &self,
        out: &Bound<'_, PyUntypedArray>,
        np_dtype: &Bound<'_, PyArrayDescr>,
        out_shape: &[u64],
    ) -> PyResult<()> {
        let expected_dtype = np_dtype.base();
        let out_dtype = out.dtype();
        if !out_dtype.is_equiv_to(&expected_dtype) {
            return Err(PyValueError::new_err(format!(
                "out has dtype {out_dtype}, expected {expected_dtype}"
            )));
        }
        if out.ndim() != out_shape.len()
            || out
                .shape()
                .iter()
                .zip(out_shape)
                .any(|(&a, &b)| a as u64 != b)
        {
            return Err(PyValueError::new_err(format!(
                "out has shape {:?}, expected {out_shape:?}",
                out.shape()
            )));
        }

        let (flags, data) = unsafe {
            let ptr = out.as_array_ptr();
            ((*ptr).fields.flags, (*ptr).fields.data as usize)
        };
        if flags & numpy::npyffi::NPY_ARRAY_WRITEABLE == 0 {
            return Err(PyValueError::new_err("out is not writeable"));
        }
        if out_shape.contains(&0) {
            // numpy reports all-zero strides for an empty array, so the layout
            // checks below will fail
            return Ok(());
        }

        // A `StridedBuf` destination holds unsigned byte strides and must not map two different
        // indices onto the same byte, which rules out reversed and broadcast views. Elements must
        // also land on the dtype's alignment, so require it of the base and of every stride.
        let alignment = self.arr.dtype().alignment().as_usize();
        if !data.is_multiple_of(alignment) {
            return Err(PyValueError::new_err(format!(
                "out array is not aligned to {alignment} bytes"
            )));
        }
        for (dim, (&stride, &extent)) in out.strides().iter().zip(out.shape()).enumerate() {
            if extent <= 1 {
                continue; // never stepped, so its stride is irrelevant
            }
            if stride < 0 {
                return Err(PyValueError::new_err(format!(
                    "out array has a negative stride {stride} on dim {dim}, unsupported"
                )));
            }
            if stride == 0 {
                return Err(PyValueError::new_err(format!(
                    "out has a zero stride on dim {dim}, broadcast views cannot be written into"
                )));
            }
            if !(stride as usize).is_multiple_of(alignment) {
                return Err(PyValueError::new_err(format!(
                    "out has stride {stride} on dim {dim}, which is not a multiple of the \
                     dtype alignment {alignment}"
                )));
            }
        }
        // Each element is written as one packed block, so its inner dims must be C-contiguous.
        let mut inner_stride = expected_dtype.itemsize() as isize;
        for dim in (out_shape.len() - np_dtype.ndim()..out_shape.len()).rev() {
            if out.shape()[dim] > 1 && out.strides()[dim] != inner_stride {
                return Err(PyValueError::new_err(format!(
                    "out has stride {} on inner dim {dim}, expected {inner_stride}",
                    out.strides()[dim]
                )));
            }
            inner_stride *= out.shape()[dim] as isize;
        }
        // In stride order, each stepped dim must step past the span of the smaller ones.
        let mut dims = (out.strides().iter().zip(out.shape()))
            .filter(|&(_, &len)| len > 1)
            .map(|(&stride, &len)| (stride as usize, len))
            .collect::<Vec<_>>();
        dims.sort_unstable();
        let mut span = expected_dtype.itemsize();
        for (stride, len) in dims {
            if stride < span {
                return Err(PyValueError::new_err(
                    "out array elements overlap, two of them share memory",
                ));
            }
            span += stride * (len - 1);
        }
        Ok(())
    }

    /// A read-only NumPy view of the region `index` of `slf`, without a copy, or `None` if `slf` is
    /// not a plain array that is not mutable. The view keeps `slf` alive as its base.
    fn numpy_view<'py>(
        slf: &Bound<'py, Self>,
        index: &[Range<u64>],
        drop_dims: &[bool],
        np_dtype: &Bound<'py, PyArrayDescr>,
    ) -> PyResult<Option<Bound<'py, PyUntypedArray>>> {
        let py = slf.py();
        let storage = slf.get().arr.storage();
        // A mutable array sits behind a lock, so its data may change under the view. Checking
        // first also means `downcast_variant_ref` below never waits for a lock with the GIL held.
        if storage.spec().flags().may_lock() {
            return Ok(None);
        }
        let variant = storage.downcast_variant_ref();
        let Some(plain) = variant.as_ref().and_then(|v| v.as_plain()) else {
            return Ok(None);
        };
        let plain = Array::from_storage(plain);

        let offset = if index.iter().any(|r| r.is_empty()) {
            0
        } else {
            (index.iter().zip(plain.strides()))
                .map(|(r, &stride)| r.start as usize * stride)
                .sum::<usize>()
        };
        let data = plain.data_ptr().wrapping_add(offset);
        let mut dims = NumpyDimArray::<npy_intp>::new();
        let mut strides = NumpyDimArray::<npy_intp>::new();
        for (dim, r) in index.iter().enumerate() {
            if !drop_dims[dim] {
                dims.push((r.end - r.start) as npy_intp);
                strides.push(plain.strides()[dim] as npy_intp);
            }
        }
        // NumPy expands an inner shape of the dtype into trailing C-contiguous dims of its base
        let base_dtype = np_dtype.base();
        let n_outer = dims.len();
        dims.extend(np_dtype.shape().into_iter().map(|d| d as npy_intp));
        strides.extend(dims[n_outer..].iter().map(|_| 0));
        let mut inner_stride = base_dtype.itemsize() as npy_intp;
        for dim in (n_outer..dims.len()).rev() {
            strides[dim] = inner_stride;
            inner_stride *= dims[dim];
        }

        let view = unsafe {
            let ptr = numpy::PY_ARRAY_API.PyArray_NewFromDescr(
                py,
                numpy::npyffi::get_type_object(py, numpy::npyffi::NpyTypes::PyArray_Type),
                base_dtype.into_dtype_ptr(),
                dims.len() as std::ffi::c_int,
                dims.as_mut_ptr(),
                strides.as_mut_ptr(),
                data.cast_mut().cast(),
                0, // readonly
                std::ptr::null_mut(),
            );
            Bound::from_owned_ptr_or_err(py, ptr)?.cast_into_unchecked::<PyUntypedArray>()
        };

        // Set the base object of the view to keep `self` alive.
        let res = unsafe {
            numpy::PY_ARRAY_API.PyArray_SetBaseObject(
                py,
                view.as_array_ptr(),
                slf.clone().into_any().into_ptr(),
            )
        };
        if res != 0 {
            return Err(PyErr::fetch(py));
        }

        Ok(Some(view))
    }

    pub(crate) fn numpy_dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDescr>> {
        if let Some(dtype) = self.numpy_dtype.get() {
            return Ok(dtype.bind(py).clone());
        }
        let dtype = dtype_to_numpy(py, self.arr.dtype())?;
        self.set_numpy_dtype_if_missing(dtype.clone());
        Ok(dtype)
    }

    pub(crate) fn set_numpy_dtype_if_missing(&self, dtype: Bound<'_, PyArrayDescr>) {
        let _ = self.numpy_dtype.set(dtype.unbind());
    }

    /// Give this array the NumPy dtype of `other`, if `other` already has one.
    pub(crate) fn copy_numpy_dtype_from(&self, py: Python<'_>, other: &PyArray) {
        if let Some(dtype) = other.numpy_dtype.get() {
            let _ = self.numpy_dtype.set(dtype.clone_ref(py));
        }
    }

    pub(crate) fn storage_str(&self, py: Python<'_>) -> String {
        // `info()` may hold a lock, never wait for it with the GIL held
        let arr = &self.arr;
        py.detach(|| StorageFormatter(arr.storage()).to_string())
    }
}
#[pymethods]
impl PyArray {
    /// The shape of the array: a tuple of dim lengths.
    ///
    /// ```python
    /// import jix
    ///
    /// a = jix.compact([1, 2, 3, 4])
    /// assert a.shape == (4,)
    ///
    /// b = jix.compact([[1, 2], [3, 4], [5, 6]])
    /// assert b.shape == (3, 2)
    /// ```
    #[getter]
    #[inline]
    pub fn shape<'py>(&self, py: Python<'py>) -> PyResult<Shape<'py>> {
        PyTuple::new(py, self.arr.shape().iter().copied()).map(Shape)
    }

    /// The number of dimensions (dims) of the array.
    ///
    /// ```python
    /// import jix
    ///
    /// a = jix.compact([1, 2, 3, 4])
    /// assert a.ndim == 1
    ///
    /// b = jix.compact([[1, 2], [3, 4], [5, 6]])
    /// assert b.ndim == 2
    /// ```
    #[getter]
    #[inline]
    pub fn ndim(&self) -> usize {
        self.arr.shape().len()
    }

    /// The total number of elements in the array (the product of the dim lengths).
    ///
    /// ```python
    /// import jix
    ///
    /// a = jix.compact([1, 2, 3, 4])
    /// assert a.size == 4
    ///
    /// b = jix.compact([[1, 2], [3, 4], [5, 6]])
    /// assert b.size == 6
    /// ```
    #[getter]
    pub fn size(&self) -> PyResult<u64> {
        Ok(self.arr.shape().iter().product::<u64>())
    }

    /// The length of the array along the first dim (dim 0). Raises `ValueError` on a
    /// zero-dimensional array.
    ///
    /// ```python
    /// import jix
    ///
    /// a = jix.compact([1, 2, 3, 4])
    /// assert len(a) == 4
    ///
    /// b = jix.compact([[1, 2], [3, 4], [5, 6]])
    /// assert len(b) == 3
    /// ```
    #[inline]
    pub fn __len__(&self) -> PyResult<usize> {
        let len = *self
            .arr
            .shape()
            .first()
            .ok_or_else(|| PyValueError::new_err("zero-dimensional array has no length"))?;
        usize::try_from(len).map_err(|_| {
            PyOverflowError::new_err(format!("array length too large for usize: {len}"))
        })
    }

    /// The data type of the array elements, as a NumPy dtype object.
    ///
    /// ```python
    /// import jix
    /// import numpy as np
    ///
    /// a = jix.compact([1, 2, 3, 4], dtype='int32')
    /// assert a.dtype == np.dtype('int32')
    ///
    /// b = jix.compact([[1.0, 2.0], [3.0, 4.0]], dtype='float64')
    /// assert b.dtype == np.dtype('float64')
    /// ```
    #[getter]
    #[inline]
    pub fn dtype<'py>(&self, py: Python<'py>) -> PyResult<NumpyDtype<'py>> {
        self.numpy_dtype(py).map(NumpyDtype)
    }

    /// The block shape of a compact array, or `None` if the array is not compact.
    ///
    /// Returns a tuple of block lengths, one per dimension, or `None` if the array is not compact,
    /// e.g., a plain array or a lazy view.
    ///
    /// ```python
    /// import jix
    ///
    /// a = jix.compact([[1, 2], [3, 4], [5, 6]], params={"block_shape": [2, 1]})
    /// assert a.block_shape == (2, 1)
    /// assert (a + 1).block_shape is None
    /// assert a.plain().block_shape is None
    /// ```
    #[getter]
    pub fn block_shape<'py>(&self, py: Python<'py>) -> PyResult<Option<Shape<'py>>> {
        let block_shape = py.detach(|| {
            let variant = self.arr.storage().downcast_variant_ref()?;
            Some(variant.as_compact()?.block_shape().to_vec())
        });
        let Some(block_shape) = block_shape else {
            return Ok(None);
        };
        Ok(Some(Shape(PyTuple::new(py, block_shape)?)))
    }

    /// Decode the array (or a sub-region of it) into a NumPy array.
    ///
    /// This is the primary way to materialize a [`jix.Array`][jix.Array] into a form that ordinary
    /// Python and NumPy code can consume. It decodes the compressed block data, copies it into a
    /// NumPy array - freshly allocated unless you pass `out` - and returns that array. Mutations to
    /// the result do not affect this array. With `copy=None` or `copy=False`, a plain array that
    /// is not mutable is instead returned as a read-only view of its data, without a copy.
    ///
    /// Args:
    ///     index: Selects a sub-region to read. Accepts the same syntax Python uses inside
    ///         `[...]`:
    ///
    ///         | Form | Example | Effect |
    ///         |---|---|---|
    ///         | omitted / `None` | `arr.numpy()` | read the whole array |
    ///         | integer | `arr[2]` or `arr.numpy(2)` | select a single position along dim 0 |
    ///         | slice | `arr[1:4]` or `arr.numpy(slice(1, 4))` | select a range along dim 0 |
    ///         | `...` (Ellipsis) | `arr[...]` or `arr.numpy(...)` | fill all remaining dims with full slices |
    ///         | tuple of the above | `arr[0, 1:3, ..., :-2]` | index each dim independently |
    ///
    ///         Most callers use `__getitem__` (`arr[...]`) instead; the two are equivalent.
    ///
    ///         **Integers:** Select one position along the corresponding dim and **remove** that
    ///         dim from the output shape (just like NumPy). Negative indices are supported
    ///         (`-1` means the last element). Out-of-bounds raises `IndexError`.
    ///
    ///         **Slices:** Select a contiguous range and **keep** that dim in the output.
    ///         `start` defaults to `0`; `stop` defaults to the dim length. Both may be
    ///         negative. The **step must be 1**. An empty slice (`start == stop`) is valid and
    ///         produces a dim of length 0. Bounds are checked strictly (unlike NumPy, which
    ///         silently clamps out-of-range endpoints).
    ///
    ///         **Ellipsis (`...`):** Expands to as many full-range slices as needed to cover all
    ///         remaining dims. At most one ellipsis is allowed.
    ///
    ///         **Omitted trailing dims:** If the index covers fewer dims than the array has, the
    ///         remaining dims receive implicit full-range slices.
    ///
    ///     out: An existing NumPy array to decode into, instead of allocating a new one. It must
    ///         have the same dtype as `self` and exactly the shape the `index` selects, and it must
    ///         be writeable. For a dtype with an inner shape, the array should have the base dtype
    ///         and have shape expanded with the dtype inner dims.
    ///
    ///         The destination does not have to be C-contiguous - almost any strided view works.
    ///         Three kinds of view are rejected: reversed ones (a negative stride, e.g.
    ///         `big[::-1]`), broadcast ones (a zero stride over a dim longer than 1) and ones whose
    ///         elements overlap (e.g. a `sliding_window_view`). The destination must also be
    ///         aligned to the dtype.
    ///
    ///         It must not share memory with a buffer this array reads from (see the
    ///         warning), and another thread must not modify it during the call. If the call
    ///         raises, the contents of `out` are unspecified.
    ///
    ///     copy: Whether to copy the data into a new NumPy array. Defaults to `True`. `None` means
    ///         copy if necessary, `False` means never copy (raise if can't return a view).
    ///         The view is read-only and keeps this array alive (it is the view's `base`).
    ///         With `out`, the data is always copied, so `copy=False` raises.
    ///
    /// Warning:
    ///     **`out` must not share memory with a buffer the array itself reads from**, with
    ///     semantics like `np.shares_memory`. jix does not check for this, and the result is
    ///     undefined behavior - corrupted values, or a crash.
    ///
    ///     The overlap arises when the array, or anything in its lazy chain, was built
    ///     with the very NumPy array being passed as `out`. [`jix.asarray()`][jix.asarray]
    ///     wraps that buffer without copying it, so the read would be scattering
    ///     decoded elements into the same bytes it is still reading from. Using numpy
    ///     arrays in ops (like `a + x`, `a - x.T`) can also trigger this overlap if `x` is
    ///     used as `out`.
    ///
    ///     ```python
    ///     x = np.arange(12, dtype=np.int32).reshape(3, 4)
    ///     a = jix.asarray(x)      # a is a view of x's buffer - no copy
    ///
    ///     (a + 1).numpy(out=x)    # UNDEFINED - do not do this
    ///     (a + x).numpy(out=x)    # UNDEFINED too: x is wrapped without a copy
    ///     x[...] = (a + 1).numpy()  # do this instead
    ///     ```
    ///
    /// Returns:
    ///     A NumPy array with the same dtype as `self`, and the shape determined by the `index`
    ///         argument (or `self.shape` when no index is supplied). Without `out`, a new
    ///         allocation whose memory layout is implementation-defined (it usually follows the
    ///         source's memory order, like NumPy `order='K'`). With `out`, that same object, so
    ///         `arr.numpy(out=dst) is dst`. As in NumPy, a dtype with an inner shape is expanded:
    ///         the result has its base dtype and the inner dims as trailing dims.
    ///
    /// Raises:
    ///     IndexError: Integer index out of bounds, slice `start` or `stop` out of bounds or
    ///         `start > stop`, more index items than array dimensions, more than one ellipsis, or
    ///         an unsupported index item type (anything other than an integer, slice, `...`, or
    ///         tuple of these).
    ///     ValueError: Slice step other than 1. Or `out` has the wrong dtype or shape, is not
    ///         writeable, is not aligned to the dtype, has a negative or zero stride on a dim
    ///         longer than 1, has non-C-contiguous inner (dtype) dims, or has overlapping
    ///         elements. Or `copy=False` and the array can't be viewed without a copy, or `out`
    ///         is given.
    ///     TypeError: `out` is not a NumPy array.
    ///
    /// ```python
    /// import jix
    /// import numpy as np
    ///
    /// a = jix.compact(np.arange(12, dtype=np.int32).reshape(3, 4))
    ///
    /// # Decode into a buffer you own, instead of allocating a fresh one per read.
    /// dst = np.empty((3, 4), dtype=np.int32)
    /// assert a.numpy(out=dst) is dst
    ///
    /// # The destination may be a strided view of a larger array.
    /// big = np.zeros((3, 8), dtype=np.int32)
    /// a.numpy(out=big[:, ::2])
    ///
    /// # View the data of a plain array without a copy.
    /// p = a.plain()
    /// v = p.numpy(copy=False)
    /// assert v.base is p and not v.flags.writeable
    /// ```
    #[pyo3(signature = (index=None, *, out=None, copy=true))]
    #[inline]
    pub fn numpy<'py>(
        slf: &Bound<'py, Self>,
        index: Option<&Bound<'py, PyAny>>,
        out: Option<NumpyArray<'py>>,
        copy: Option<bool>,
    ) -> PyResult<NumpyArray<'py>> {
        if copy == Some(false) && out.is_some() {
            return Err(PyValueError::new_err(
                "copy=False can't be used with out, which is always copied into",
            ));
        }

        let py = slf.py();
        let this = slf.get();
        let out = out.map(|out| out.0);
        let (index, out_shape, drop_dims) = this.parse_index(index)?;
        // NumPy expands an inner shape of the dtype into trailing dims of its base dtype.
        let np_dtype = this.numpy_dtype(py)?;

        if copy != Some(true) {
            if out.is_none()
                && let Some(view) = Self::numpy_view(slf, &index, &drop_dims, &np_dtype)?
            {
                return Ok(NumpyArray(view));
            }
            if copy == Some(false) {
                return Err(PyValueError::new_err(format!(
                    "copy=False, but only a plain array that is not mutable can be viewed without \
                    a copy, got storage `{}`",
                    this.storage_str(py)
                )));
            }
        }
        let np_shape = out_shape
            .iter()
            .copied()
            .chain(np_dtype.shape().into_iter().map(|d| d as u64))
            .collect::<Vec<_>>();

        let itemsize = this.arr.dtype().itemsize() as usize;
        let ndim = index.len();
        let read_shape = dim_arr(ndim, |d| (index[d].end - index[d].start) as usize);

        let np_arr = match out {
            None => {
                // Allocate in the dim order the storage reports as cheapest to read into, so the
                // decode writes straight through instead of transposing.
                let mut np_dim = dim_arr(ndim, |_| 0usize);
                let mut n_dims = 0;
                for dim in 0..ndim {
                    np_dim[dim] = n_dims;
                    n_dims += !drop_dims[dim] as usize;
                }

                let order = this
                    .arr
                    .storage()
                    .spec()
                    .read_layout_order()
                    .iter()
                    .filter(|&dim| !drop_dims[dim])
                    .map(|dim| np_dim[dim])
                    .chain(out_shape.len()..np_shape.len())
                    .collect::<Vec<_>>();
                numpy_empty_ordered(np_dtype.base(), &np_shape, &order)?
            }
            Some(np_arr) => {
                this.check_output_array(&np_arr, &np_dtype, &np_shape)?;
                np_arr
            }
        };

        let nitems = read_shape.iter().product::<usize>();
        if nitems == 0 {
            return Ok(NumpyArray(np_arr));
        }

        // `to_buf_strided_into` wants one stride per *array* dimension, but an integer index item
        // drops its dim from `np_arr`. Put a stride back for each dropped dim. Reading them back
        // off `np_arr` keeps one source of truth, whether it is the caller's `out=` or our own
        // allocation above.
        let strides = {
            let mut np_strides = np_arr.strides()[..out_shape.len()].iter().rev();
            let mut strides = dim_arr(ndim, |_| 0usize);
            for dim in (0..ndim).rev() {
                if drop_dims[dim] {
                    strides[dim] = if dim + 1 < ndim {
                        strides[dim + 1] * read_shape[dim + 1]
                    } else {
                        itemsize
                    };
                } else {
                    let stride = *np_strides.next().unwrap();
                    strides[dim] = if stride >= 0 {
                        stride as usize
                    } else {
                        // `check_output_array` rejected negative strides on dims longer than 1.
                        // A shorter dim is never stepped, so NumPy reporting a negative stride
                        // for it (`x[::-1]` where that dim has length 1) is harmless - use the
                        // C-order value instead of casting a negative number to a huge `usize`.
                        debug_assert!(read_shape[dim] <= 1);
                        if dim + 1 < ndim {
                            strides[dim + 1] * read_shape[dim + 1]
                        } else {
                            itemsize
                        }
                    };
                }
            }
            strides
        };

        // SAFETY: `np_arr` is a live NumPy array whose memory covers every element of the
        // `read_shape` region at `strides` - it was either freshly allocated for `read_shape`, or
        // checked by `check_out_array`.
        let mut out = unsafe {
            StridedBuf::from_raw_parts_mut(
                (*np_arr.as_array_ptr()).fields.data.cast::<u8>(),
                read_shape.as_slice(),
                strides.as_slice(),
                itemsize,
            )
        };

        let should_detach = {
            let spec = this.arr.storage().spec();
            let single_read = spec.flags().read_tiling() <= ReadTiling::SinglePass;
            let read_cost = (nitems * itemsize) as f32 * spec.element_cost().max(1.0);
            !single_read || read_cost > 4096.0 || spec.flags().may_lock()
        };
        maybe_detach(py, should_detach, || {
            // SAFETY: `out` holds the `read_shape` region, see above.
            unsafe { this.arr.to_buf_strided_into(&index, &mut out, None) }.into_py_result()
        })?;

        Ok(NumpyArray(np_arr))
    }

    /// Returns the single element of a zero-dimensional array as a Python scalar.
    ///
    /// Equivalent to `self.numpy().item()`. Full reductions such as [`sum()`][jix.Array.sum]
    /// return a zero-dimensional array, so `item()` is the way to get a plain Python number out
    /// of them.
    ///
    /// Returns:
    ///     The element as a Python scalar (`int`, `float`, `complex` or `bool`).
    ///
    /// Raises:
    ///     ValueError: If the array is not zero-dimensional, or its dtype has an inner shape.
    ///
    /// ```python
    /// import jix
    ///
    /// a = jix.compact([[1, 2], [3, 4]])
    /// assert a.sum().item() == 10
    /// assert isinstance(a.sum().item(), int)
    /// ```
    pub fn item<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.get();
        if this.ndim() != 0 {
            return Err(PyValueError::new_err(format!(
                "item() requires a zero-dimensional array, got an array with ndim {}",
                this.ndim()
            )));
        }
        if !this.arr.dtype().shape().is_empty() {
            return Err(PyValueError::new_err(
                "item() does not support a dtype with an inner shape, use numpy() instead",
            ));
        }
        Self::numpy(slf, None, None, None)?.call_method0("item")
    }

    /// Read the array into a new plain (uncompressed) jix array.
    ///
    /// Like [`compact()`][jix.Array.compact], `plain()` breaks the lazy operation chain - or a
    /// shape view such as the output of [`reshape()`][jix.Array.reshape] - so that later reads use
    /// the stored result instead of re-running the pipeline. Skipping compression makes it cheaper
    /// to produce and to read back, at the cost of keeping the full data in memory.
    ///
    /// This helps most when an expensive view is broadcast into another operation, since each
    /// broadcast read re-evaluates the view. For example, `a / a.std(dim=1, keepdim=True)`
    /// recomputes the standard deviation for every element it is broadcast against, whereas
    /// `a / a.std(dim=1, keepdim=True).plain()` computes it once. Use
    /// [`compact()`][jix.Array.compact] instead to compress the intermediate (e.g. it is large).
    ///
    /// Args:
    ///     mutable: If `True`, the result can be mutated with `a[index] = value`. Reads and
    ///         writes of a mutable array take a lock, so they cost a little more. Defaults to
    ///         `False`.
    ///
    /// Returns:
    ///     A plain [`jix.Array`][jix.Array] with the same shape and dtype as `self`.
    ///
    /// ```python
    /// import jix
    ///
    /// a = jix.compact([[1.0, 3.0], [4.0, 8.0]])
    /// # Dividing by the per-row std broadcasts the reduction across the columns; `.plain()`
    /// # materializes it once instead of recomputing it for every column.
    /// normalized = a / a.std(dim=1, keepdim=True).plain()
    /// # normalized == [[1.0, 3.0], [2.0, 4.0]]
    /// ```
    #[pyo3(signature = (*, mutable=false))]
    pub fn plain<'py>(&self, py: Python<'py>, mutable: bool) -> PyResult<Bound<'py, PyArray>> {
        let plain = py.detach(|| self.arr.to_plain()).into_py_result()?;
        let array = Self::new_mut_maybe(plain, mutable);
        array.copy_numpy_dtype_from(py, self);
        Bound::new(py, array)
    }

    /// Read the array (or a sub-region of it) into a NumPy array: `a[index]` is `a.numpy(index)`.
    #[inline]
    pub fn __getitem__<'py>(
        slf: &Bound<'py, Self>,
        index: &Bound<'py, PyAny>,
    ) -> PyResult<NumpyArray<'py>> {
        Self::numpy(slf, Some(index), None, Some(true))
    }

    /// Write `value` into the region `index` of a mutable array: `a[index] = value`.
    ///
    /// The write holds the lock of the array while it reads `value`. So if `value` reads another
    /// mutable array `b`, don't write `b` from `a` in another thread at the same time
    /// (`a[...] = b + 1` and `b[...] = a + 1`): the two writes can deadlock. Call `.plain()` on
    /// `value` first to avoid it.
    ///
    /// Args:
    ///     index: See `numpy()` for accepted index types and behavior.
    ///     value: Anything [`jix.asarray()`][jix.asarray] accepts, broadcast to the shape of
    ///         `a[index]`. It is cast to the dtype of the array using safe casting rules.
    ///
    /// Raises:
    ///     ValueError: If the array is not [`mutable`][jix.Array.mutable], or `value` reads
    ///         this array, e.g. `a[...] = a + 1` (see [`jix.shares_storage()`][jix.shares_storage]).
    ///         Call `.plain()` on `value` first.
    ///     TypeError: If `value` can't be safely cast to the dtype of the array.
    ///     OverflowError: If `value` is a Python scalar that doesn't fit the dtype of the array.
    ///
    /// ```python
    /// import jix
    ///
    /// a = jix.compact([[1, 2, 3], [4, 5, 6]], mutable=True)
    /// a[0] = 0
    /// a[:, 1:] = [7, 8]
    /// a[1, 2] = jix.compact(9)
    /// assert a.numpy().tolist() == [[0, 7, 8], [4, 7, 9]]
    /// ```
    pub fn __setitem__(
        &self,
        py: Python<'_>,
        index: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let Some(mut self_mut) = self.as_mutable() else {
            return Err(PyValueError::new_err(
                "array is not mutable, create or copy it with mutable=True",
            ));
        };
        let (index, out_shape, drop_dims) = self.parse_index(Some(index))?;
        let dtype = self_mut.dtype();
        let value = if dtype.shape().is_empty() || value.is_instance_of::<PyArray>() {
            Operand::from_any(value)?
        } else {
            // NumPy holds an inner shape as trailing dims of the base dtype: cast the value to the
            // base dtype, broadcast its trailing dims to the inner shape, then fold them back
            let mut base = dtype.clone();
            base.set_shape(&[]).into_py_result()?;
            let value = cast_safe(Operand::from_any(value)?, &base)?;
            let value = Bound::new(py, PyArray::new(value))?;
            let value = PyArray::numpy(&value, None, None, None)?.0;
            let outer_ndim = value.ndim().saturating_sub(dtype.shape().len());
            let mut shape = value.shape()[..outer_ndim].to_vec();
            shape.extend(dtype.shape().iter().map(|&d| d as usize));
            let numpy = py.import("numpy")?;
            let value = numpy.call_method1("broadcast_to", (value, shape))?;
            let mut value = value.cast_into::<PyUntypedArray>()?;
            if !trailing_dims_c_contiguous(&value, outer_ndim) {
                value = numpy
                    .call_method1("ascontiguousarray", (value,))?
                    .cast_into()?;
            }
            Operand::Array(plain_from_numpy(value, dtype.clone(), None)?)
        };
        py.detach(|| {
            let value = cast_safe(value, self_mut.dtype())?;

            let spec = value.storage().spec();
            if spec.flags().may_lock() && shares_storage_impl(value.storage(), self_mut.storage()) {
                return Err(PyValueError::new_err(
                    "The given 'value' depends on this array, which would create a read-write conflict. Call .plain() on it first.",
                ));
            }

            // fast path for plain data (scalar, numpy array)
            if let Some(variant) = value.storage().downcast_variant_ref()
                && let Some(plain) = variant.as_plain().map(Array::from_storage)
                && let Some(strides) =
                    broadcast_strides(plain.shape(), plain.strides(), &out_shape, &drop_dims)
                && !spec.flags().may_lock()
            {
                return unsafe { self_mut.assign_ndarray_ptr(&index, plain.data_ptr(), &strides, None) }
                    .into_py_result();
            }

            // broadcast value to match the shape of the written region
            let value = {
                let mut leading = out_shape.len().saturating_sub(value.ndim());
                let mut new_dims = DimArray::new();
                for (d, &dropped) in drop_dims.iter().enumerate() {
                    if dropped {
                        new_dims.push(d);
                    } else if leading > 0 {
                        new_dims.push(d);
                        leading -= 1;
                    }
                }
                let value_shape = index.iter().map(|r| r.end - r.start).collect::<DimArray<_>>();
                broadcast_array_impl(value, new_dims.as_slice(), &value_shape).into_py_result()?
            };

            let offset = index.iter().map(|r| r.start).collect::<DimArray<_>>();
            self_mut.assign_array(&offset, &value, None).into_py_result()
        })
    }

    /// Whether the array can be mutated with `a[index] = value`.
    ///
    /// Mutable arrays guard their data behind a lock, which adds overhead to every read and
    /// write. This capability must be opted in explicitly during construction (see
    /// [`jix.compact()`][jix.compact] for example).
    /// Lazy views of a mutable array, such as `a + 1`, are not mutable, but they are live, so they
    /// see mutations of the underlying array.
    #[getter]
    pub fn mutable(&self) -> bool {
        self.as_mutable().is_some()
    }

    /// A read-only view of the array, which sees later mutations of it. Returns the array itself
    /// if it is not mutable.
    ///
    /// Ops that are a no-op for their arguments, such as `a.reshape(a.shape)` or `+a`, return
    /// this view of a mutable `a`, like any other op result.
    pub fn readonly<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        let this = slf.get();
        if !this.mutable() {
            return Ok(slf.clone());
        }
        let view = PyArray::new(this.arr.clone().into_any());
        view.copy_numpy_dtype_from(slf.py(), this);
        Bound::new(slf.py(), view)
    }

    /// Converts the array to a NumPy array; the hook behind `np.asarray(a)` and `np.array(a)`.
    ///
    /// Reads the whole array via `numpy()`, so the result is always a new allocation.
    ///
    /// Args:
    ///     dtype: If given, the result is cast to this dtype.
    ///     copy: `None` or `True` are accepted. `False` raises, since the data is always copied.
    ///
    /// Returns:
    ///     A NumPy array with the same shape as `self`, with the inner dims of a dtype with an
    ///         inner shape appended, as in `numpy()`.
    ///
    /// Raises:
    ///     ValueError: `copy=False`.
    #[pyo3(signature = (dtype=None, copy=None))]
    pub fn __array__<'py>(
        slf: &Bound<'py, Self>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<NumpyArray<'py>> {
        if copy == Some(false) {
            return Err(PyValueError::new_err(
                "a jix Array cannot be converted to a NumPy array without a copy",
            ));
        }

        let py = slf.py();
        let mut arr = Self::numpy(slf, None, None, Some(true))?;

        if let Some(dtype) = dtype {
            // NumPy appends a subarray dtype's shape itself, so cast only to its base
            let dtype = {
                let descr = PyArrayDescr::new(py, dtype)?;
                if descr.has_subarray() {
                    descr.base().into_any()
                } else {
                    dtype.clone()
                }
            };

            let kwargs = PyDict::new(py);
            kwargs.set_item("copy", false)?;
            arr.0 = arr
                .call_method("astype", (dtype,), Some(&kwargs))?
                .cast_into()?;
        }

        Ok(arr)
    }

    /// Copies the data of an array into a new compact array by compressing it into new blocks. See
    /// [`jix.compact()`][jix.compact].
    #[pyo3(signature = (*, params=None, mutable=false))]
    pub fn compact<'py>(
        slf: &Bound<'py, Self>,
        params: Option<Bound<'_, PyDict>>,
        mutable: bool,
    ) -> PyResult<Bound<'py, Self>> {
        crate::compact(slf, None, params, mutable)
    }

    /// Return a string representation of the array as `Array(shape=..., dtype=..., storage=...)`.
    pub fn __str__(&self, py: Python<'_>) -> String {
        let arr = &self.arr;
        let shape_str = arr
            .shape()
            .iter()
            .map(|d| format!("{},", d))
            .collect::<DimArray<_>>()
            .join(" ");

        format!(
            "Array(shape=({}), dtype={}, storage={})",
            shape_str,
            arr.dtype(),
            self.storage_str(py)
        )
    }

    /// Return a string representation of the array as `Array(shape=..., dtype=..., storage=...)`.
    pub fn __repr__(&self, py: Python<'_>) -> String {
        self.__str__(py)
    }

    // == archive I/O ==

    /// Write the array to a file or a file-like object. See [`jix.write_array()`][jix.write_array].
    #[pyo3(signature = (path_or_writer, *, append=false, params=None))]
    pub fn write_to(
        slf: &Bound<'_, Self>,
        path_or_writer: &Bound<'_, PyAny>,
        append: bool,
        params: Option<Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        crate::archive::write_array(slf, path_or_writer, append, params)
    }

    /// Copy the array. Supported for Compact and Plain arrays, otherwise raise `TypeError`.
    pub fn __copy__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        let copy = py.detach(|| {
            let mutable = self.mutable();
            let variant = self.arr.storage().downcast_variant_ref();
            let variant = variant.as_ref();
            if let Some(compact) = variant.and_then(|v| v.as_compact()) {
                let copy = Array::from_storage(compact).clone_compact()?;
                Ok(Some(Self::new_mut_maybe(copy, mutable)))
            } else if let Some(plain) = variant.and_then(|v| v.as_plain()) {
                let copy = Array::from_storage(plain).to_plain()?;
                Ok(Some(Self::new_mut_maybe(copy, mutable)))
            } else {
                Ok(None)
            }
        });
        let Some(copy) = copy.into_py_result()? else {
            return Err(PyTypeError::new_err(format!(
                "Can't copy jix array with storage `{}`, consider calling .compact() or .plain() first",
                self.storage_str(py),
            )));
        };
        copy.copy_numpy_dtype_from(py, self);
        Bound::new(py, copy)
    }

    /// Deepcopy the array. Supported for Compact and Plain arrays, otherwise raise `TypeError`.
    pub fn __deepcopy__<'py>(
        &self,
        py: Python<'py>,
        memo: &Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, Self>> {
        let _ = memo;
        self.__copy__(py)
    }

    /// Support for `pickle`.
    pub fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        crate::pickle::reduce_array(slf)
    }

    // == arithmetic ops ==

    /// Element-wise addition of two arrays. See [`jix.add()`][jix.add].
    pub fn add(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        crate::ops::add(slf, other)
    }

    /// Element-wise addition of two arrays. See [`jix.add()`][jix.add].
    pub fn __add__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::add(slf, other))
    }

    /// Element-wise addition of two arrays. See [`jix.add()`][jix.add].
    pub fn __radd__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::add(other, slf))
    }

    /// Element-wise subtraction of two arrays. See [`jix.subtract()`][jix.subtract].
    pub fn subtract(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        crate::ops::subtract(slf, other)
    }

    /// Element-wise subtraction of two arrays. See [`jix.subtract()`][jix.subtract].
    pub fn __sub__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::subtract(slf, other))
    }

    /// Element-wise subtraction of two arrays. See [`jix.subtract()`][jix.subtract].
    pub fn __rsub__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::subtract(other, slf))
    }

    /// Element-wise multiplication of two arrays. See [`jix.multiply()`][jix.multiply].
    pub fn multiply(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        crate::ops::multiply(slf, other)
    }

    /// Element-wise multiplication of two arrays. See [`jix.multiply()`][jix.multiply].
    pub fn __mul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::multiply(slf, other))
    }

    /// Element-wise multiplication of two arrays. See [`jix.multiply()`][jix.multiply].
    pub fn __rmul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::multiply(other, slf))
    }

    /// Element-wise division of two arrays, with the quotient optionally rounded to an integer. See
    /// [`jix.divide()`][jix.divide].
    #[pyo3(signature = (other, *, rounding_mode=None))]
    pub fn divide(
        slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        rounding_mode: Option<RoundingMode>,
    ) -> PyResult<Self> {
        crate::ops::divide(slf, other, rounding_mode)
    }

    /// Element-wise division of two arrays. See [`jix.divide()`][jix.divide].
    pub fn __truediv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::divide(slf, other, None))
    }

    /// Element-wise division of two arrays. See [`jix.divide()`][jix.divide].
    pub fn __rtruediv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::divide(other, slf, None))
    }

    /// Element-wise floored division of two arrays (`a // b`), as Python's and numpy's `//`. See
    /// [`jix.divide()`][jix.divide].
    pub fn __floordiv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || {
            crate::ops::divide(slf, other, Some(RoundingMode::Floor))
        })
    }

    /// Element-wise floored division of two arrays (`a // b`), as Python's and numpy's `//`. See
    /// [`jix.divide()`][jix.divide].
    pub fn __rfloordiv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || {
            crate::ops::divide(other, slf, Some(RoundingMode::Floor))
        })
    }

    /// Element-wise remainder of two arrays, floored by default. See
    /// [`jix.remainder()`][jix.remainder].
    #[pyo3(
        signature = (other, *, rounding_mode: "Literal['trunc', 'floor', 'euclid']" = "floor")
    )]
    pub fn remainder(
        slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        rounding_mode: &str,
    ) -> PyResult<Self> {
        crate::ops::remainder(slf, other, rounding_mode)
    }

    /// Element-wise floored remainder of two arrays (`a % b`), as Python's and numpy's `%`. See
    /// [`jix.remainder()`][jix.remainder].
    pub fn __mod__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::remainder(slf, other, "floor"))
    }

    /// Element-wise floored remainder of two arrays (`a % b`), as Python's and numpy's `%`. See
    /// [`jix.remainder()`][jix.remainder].
    pub fn __rmod__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::remainder(other, slf, "floor"))
    }

    /// Element-wise exponentiation (`a ** b`). See [`jix.power()`][jix.power].
    pub fn pow(slf: &Bound<'_, Self>, exponent: &Bound<'_, PyAny>) -> PyResult<Self> {
        crate::ops::power(slf, exponent)
    }

    /// Element-wise exponentiation (`a ** b`). See [`jix.power()`][jix.power].
    pub fn __pow__<'py>(
        slf: &Bound<'py, Self>,
        exponent: &Bound<'py, PyAny>,
        modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        if modulo.is_some() {
            return Err(PyNotImplementedError::new_err(
                "modulo argument to pow() is not supported",
            ));
        }
        binary_op_builtin(exponent, || crate::ops::power(slf, exponent))
    }

    /// Element-wise exponentiation (`b ** a`). See [`jix.power()`][jix.power].
    pub fn __rpow__<'py>(
        slf: &Bound<'py, Self>,
        base: &Bound<'py, PyAny>,
        modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        if modulo.is_some() {
            return Err(PyNotImplementedError::new_err(
                "modulo argument to pow() is not supported",
            ));
        }
        binary_op_builtin(base, || crate::ops::power(base, slf))
    }

    /// Arithmetic negation applied element-wise. See [`jix.negative()`][jix.negative].
    pub fn negative(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::negative(slf)
    }

    /// Arithmetic negation applied element-wise. See [`jix.negative()`][jix.negative].
    pub fn __neg__<'py>(slf: &Bound<'py, Self>) -> PyResult<Self> {
        crate::ops::negative(slf)
    }

    /// Unary plus (`+a`). This is a no-op.
    ///
    /// Supported dtypes: integer, float and complex scalars. Like numpy and torch, `bool` (and
    /// struct dtypes) raise.
    pub fn __pos__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        let dtype = slf.get().arr.dtype();
        let is_supported = dtype
            .try_to_scalar()
            .is_some_and(|scalar| scalar.is_integer() | scalar.is_float() | scalar.is_complex());

        if !is_supported {
            return Err(PyTypeError::new_err(format!(
                "Op 'positive' does not support operands with dtypes [{dtype}]"
            )));
        }

        Self::readonly(slf)
    }

    /// Computes the absolute value of each element. See [`jix.absolute()`][jix.absolute].
    pub fn abs<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        crate::ops::absolute(slf)
    }

    /// Computes the absolute value of each element. See [`jix.absolute()`][jix.absolute].
    pub fn __abs__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        crate::ops::absolute(slf)
    }

    /// Computes the natural exponential (`e^x`) of each element. See [`jix.exp()`][jix.exp].
    pub fn exp(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::exp(slf)
    }

    /// Computes the square root of each element. See [`jix.sqrt()`][jix.sqrt].
    pub fn sqrt(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::sqrt(slf)
    }

    /// Squares each element (`x * x`). See [`jix.square()`][jix.square].
    pub fn square(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::square(slf)
    }

    /// Rounds each element up to the nearest integer (towards +inf). See [`jix.ceil()`][jix.ceil].
    pub fn ceil<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        crate::ops::ceil(slf)
    }

    /// Rounds each element down to the nearest integer (towards -inf). See
    /// [`jix.floor()`][jix.floor].
    pub fn floor<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        crate::ops::floor(slf)
    }

    /// Rounds each element to the nearest integer. See [`jix.round()`][jix.round].
    pub fn round<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        crate::ops::round(slf)
    }

    // == bitwise ops ==

    /// Element-wise bitwise AND of two arrays. See [`jix.bitwise_and()`][jix.bitwise_and].
    pub fn __and__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::bitwise_and(slf, other))
    }

    /// Element-wise bitwise AND of two arrays. See [`jix.bitwise_and()`][jix.bitwise_and].
    pub fn __rand__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::bitwise_and(other, slf))
    }

    /// Element-wise bitwise OR of two arrays. See [`jix.bitwise_or()`][jix.bitwise_or].
    pub fn __or__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::bitwise_or(slf, other))
    }

    /// Element-wise bitwise OR of two arrays. See [`jix.bitwise_or()`][jix.bitwise_or].
    pub fn __ror__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::bitwise_or(other, slf))
    }

    /// Element-wise bitwise XOR of two arrays. See [`jix.bitwise_xor()`][jix.bitwise_xor].
    pub fn __xor__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::bitwise_xor(slf, other))
    }

    /// Element-wise bitwise XOR of two arrays. See [`jix.bitwise_xor()`][jix.bitwise_xor].
    pub fn __rxor__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::bitwise_xor(other, slf))
    }

    /// Element-wise bitwise NOT (one's complement). See [`jix.bitwise_not()`][jix.bitwise_not].
    pub fn __invert__<'py>(slf: &Bound<'py, Self>) -> PyResult<Self> {
        crate::ops::bitwise_not(slf)
    }

    /// Element-wise left shift (`a << b`). See
    /// [`jix.bitwise_left_shift()`][jix.bitwise_left_shift].
    pub fn __lshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::bitwise_left_shift(slf, other))
    }

    /// Element-wise left shift (`a << b`). See
    /// [`jix.bitwise_left_shift()`][jix.bitwise_left_shift].
    pub fn __rlshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::bitwise_left_shift(other, slf))
    }

    /// Element-wise right shift (`a >> b`). See
    /// [`jix.bitwise_right_shift()`][jix.bitwise_right_shift].
    pub fn __rshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::bitwise_right_shift(slf, other))
    }

    /// Element-wise right shift (`a >> b`). See
    /// [`jix.bitwise_right_shift()`][jix.bitwise_right_shift].
    pub fn __rrshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::bitwise_right_shift(other, slf))
    }

    // == in-place ops ==
    // They raise instead of rebinding `a` to a new array that `a`'s other references don't see.

    /// `a += b` raises `TypeError`: use `a = a + b`.
    pub fn __iadd__(&self, _other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place_op_error("+")
    }

    /// `a -= b` raises `TypeError`: use `a = a - b`.
    pub fn __isub__(&self, _other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place_op_error("-")
    }

    /// `a *= b` raises `TypeError`: use `a = a * b`.
    pub fn __imul__(&self, _other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place_op_error("*")
    }

    /// `a /= b` raises `TypeError`: use `a = a / b`.
    pub fn __itruediv__(&self, _other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place_op_error("/")
    }

    /// `a //= b` raises `TypeError`: use `a = a // b`.
    pub fn __ifloordiv__(&self, _other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place_op_error("//")
    }

    /// `a %= b` raises `TypeError`: use `a = a % b`.
    pub fn __imod__(&self, _other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place_op_error("%")
    }

    /// `a **= b` raises `TypeError`: use `a = a ** b`.
    pub fn __ipow__(
        &self,
        _other: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        in_place_op_error("**")
    }

    /// `a &= b` raises `TypeError`: use `a = a & b`.
    pub fn __iand__(&self, _other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place_op_error("&")
    }

    /// `a |= b` raises `TypeError`: use `a = a | b`.
    pub fn __ior__(&self, _other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place_op_error("|")
    }

    /// `a ^= b` raises `TypeError`: use `a = a ^ b`.
    pub fn __ixor__(&self, _other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place_op_error("^")
    }

    /// `a <<= b` raises `TypeError`: use `a = a << b`.
    pub fn __ilshift__(&self, _other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place_op_error("<<")
    }

    /// `a >>= b` raises `TypeError`: use `a = a >> b`.
    pub fn __irshift__(&self, _other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place_op_error(">>")
    }

    // == comparison ops ==

    /// Element-wise less-than test (`a < b`). See [`jix.less()`][jix.less].
    pub fn __lt__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::less(slf, other))
    }

    /// Element-wise less-than-or-equal test (`a <= b`). See [`jix.less_equal()`][jix.less_equal].
    pub fn __le__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::less_equal(slf, other))
    }

    /// Element-wise greater-than test (`a > b`). See [`jix.greater()`][jix.greater].
    pub fn __gt__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::greater(slf, other))
    }

    /// Element-wise greater-than-or-equal test (`a >= b`). See
    /// [`jix.greater_equal()`][jix.greater_equal].
    pub fn __ge__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::greater_equal(slf, other))
    }

    /// Element-wise equality test (`a == b`). See [`jix.equal()`][jix.equal].
    pub fn __eq__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::equal(slf, other))
    }

    /// Element-wise inequality test (`a != b`). See [`jix.not_equal()`][jix.not_equal].
    pub fn __ne__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<ValueOrUnimplemented<Self>> {
        binary_op_builtin(other, || crate::ops::not_equal(slf, other))
    }

    // == reduction ops ==

    /// Reduces one or more dims with logical AND: returns `True` if all elements are truthy. See
    /// [`jix.all()`][jix.all].
    #[pyo3(signature = (dim=None, *, keepdim=false))]
    pub fn all(
        slf: &Bound<'_, Self>,
        dim: Option<ItemOrTuple<Dim>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        crate::ops::all(slf, dim, keepdim)
    }

    /// Reduces one or more dims with logical OR: returns `True` if any element is truthy. See
    /// [`jix.any()`][jix.any].
    #[pyo3(signature = (dim=None, *, keepdim=false))]
    pub fn any(
        slf: &Bound<'_, Self>,
        dim: Option<ItemOrTuple<Dim>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        crate::ops::any(slf, dim, keepdim)
    }

    /// Reduces one or more dims by taking the maximum element. See [`jix.max()`][jix.max].
    #[pyo3(signature = (dim=None, *, keepdim=false))]
    pub fn max(
        slf: &Bound<'_, Self>,
        dim: Option<ItemOrTuple<Dim>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        crate::ops::max(slf, dim, keepdim)
    }

    /// Reduces one or more dims by taking the minimum element. See [`jix.min()`][jix.min].
    #[pyo3(signature = (dim=None, *, keepdim=false))]
    pub fn min(
        slf: &Bound<'_, Self>,
        dim: Option<ItemOrTuple<Dim>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        crate::ops::min(slf, dim, keepdim)
    }

    /// Returns the index of the maximum element along a single dim. See
    /// [`jix.argmax()`][jix.argmax].
    #[pyo3(signature = (dim=None, *, keepdim=false))]
    pub fn argmax(slf: &Bound<'_, Self>, dim: Option<Dim>, keepdim: bool) -> PyResult<Self> {
        crate::ops::argmax(slf, dim, keepdim)
    }

    /// Returns the index of the minimum element along a single dim. See
    /// [`jix.argmin()`][jix.argmin].
    #[pyo3(signature = (dim=None, *, keepdim=false))]
    pub fn argmin(slf: &Bound<'_, Self>, dim: Option<Dim>, keepdim: bool) -> PyResult<Self> {
        crate::ops::argmin(slf, dim, keepdim)
    }

    /// Reduces one or more dims by summing all elements. See [`jix.sum()`][jix.sum].
    #[pyo3(signature = (dim=None, *, keepdim=false))]
    pub fn sum(
        slf: &Bound<'_, Self>,
        dim: Option<ItemOrTuple<Dim>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        crate::ops::sum(slf, dim, keepdim)
    }

    /// Computes the arithmetic mean along one or more dims. See [`jix.mean()`][jix.mean].
    #[pyo3(signature = (dim=None, *, keepdim=false))]
    pub fn mean(
        slf: &Bound<'_, Self>,
        dim: Option<ItemOrTuple<Dim>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        crate::ops::mean(slf, dim, keepdim)
    }

    /// Reduces one or more dims by multiplying all elements. See [`jix.product()`][jix.product].
    #[pyo3(signature = (dim=None, *, keepdim=false))]
    pub fn prod(
        slf: &Bound<'_, Self>,
        dim: Option<ItemOrTuple<Dim>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        crate::ops::product(slf, dim, keepdim)
    }

    /// Computes the standard deviation along one or more dims. See [`jix.std()`][jix.std].
    #[pyo3(signature = (dim=None, *, keepdim=false, ddof=0.0))]
    pub fn std(
        slf: &Bound<'_, Self>,
        dim: Option<ItemOrTuple<Dim>>,
        keepdim: bool,
        ddof: f64,
    ) -> PyResult<Self> {
        crate::ops::std(slf, dim, keepdim, ddof)
    }

    /// Computes the variance along one or more dims. See [`jix.var()`][jix.var].
    #[pyo3(signature = (dim=None, *, keepdim=false, ddof=0.0))]
    pub fn var(
        slf: &Bound<'_, Self>,
        dim: Option<ItemOrTuple<Dim>>,
        keepdim: bool,
        ddof: f64,
    ) -> PyResult<Self> {
        crate::ops::var(slf, dim, keepdim, ddof)
    }

    /// Casts each element of the array to a new dtype. See [`jix.cast()`][jix.cast].
    pub fn cast<'py>(
        slf: &Bound<'py, Self>,
        dtype: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::cast(slf, dtype)
    }

    // == shape ops ==

    /// Reinterprets an array with a different shape. See [`jix.reshape()`][jix.reshape].
    pub fn reshape<'py>(
        slf: &Bound<'py, Self>,
        shape: ItemOrTuple<ShapeLen>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::reshape(slf, shape)
    }

    /// Collapses the array into a single dimension. See [`jix.flatten()`][jix.flatten].
    pub fn flatten<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        crate::ops::flatten(slf)
    }

    /// Reorders the dims of an array (generalized transpose). See
    /// [`jix.permute_dims()`][jix.permute_dims].
    #[pyo3(signature = (dims=None))]
    pub fn permute_dims<'py>(
        slf: &Bound<'py, Self>,
        dims: Option<Vec<Dim>>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::permute_dims(slf, dims)
    }

    /// Swaps two dims of an array. See [`jix.swapdims()`][jix.swapdims].
    #[pyo3(signature = (dim0, dim1))]
    pub fn swapdims<'py>(
        slf: &Bound<'py, Self>,
        dim0: Dim,
        dim1: Dim,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::swapdims(slf, dim0, dim1)
    }

    /// Reverses all dims; shorthand for `permute_dims()` with no arguments. See
    /// [`jix.permute_dims()`][jix.permute_dims].
    #[allow(non_snake_case)]
    #[getter]
    pub fn T<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyArray>> {
        crate::ops::permute_dims(slf, None)
    }

    /// Expands the array to a larger shape by repeating elements along length-1 dimensions. See
    /// [`jix.broadcast()`][jix.broadcast].
    #[pyo3(signature = (shape))]
    pub fn broadcast<'py>(
        slf: &Bound<'py, Self>,
        shape: ItemOrTuple<ShapeLen>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::broadcast(slf, shape)
    }

    /// Selects a sub-region of the array as a lazy view. See [`jix.slice()`][jix.slice].
    pub fn slice<'py>(
        slf: &Bound<'py, Self>,
        index: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::slice(slf, index)
    }

    /// Removes length-1 dimensions from the array's shape. See [`jix.squeeze()`][jix.squeeze].
    #[pyo3(signature = (dim=None))]
    pub fn squeeze<'py>(
        slf: &Bound<'py, Self>,
        dim: Option<ItemOrTuple<Dim>>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::squeeze(slf, dim)
    }

    /// Inserts new length-1 dimensions at specified positions in the array's shape. See
    /// [`jix.unsqueeze()`][jix.unsqueeze].
    pub fn unsqueeze<'py>(
        slf: &Bound<'py, Self>,
        dim: ItemOrTuple<Dim>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::unsqueeze(slf, dim)
    }

    /// Repeats each element along the given dim. See [`jix.repeat()`][jix.repeat].
    #[pyo3(signature = (repeats, dim=None))]
    pub fn repeat<'py>(
        slf: &Bound<'py, Self>,
        repeats: u64,
        dim: Option<Dim>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::repeat(slf, repeats, dim)
    }

    /// Reverses the order of elements along the given dim. See [`jix.flip()`][jix.flip].
    #[pyo3(signature = (dim=None))]
    pub fn flip<'py>(
        slf: &Bound<'py, Self>,
        dim: Option<ItemOrTuple<Dim>>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::flip(slf, dim)
    }

    /// Rolls elements along a dim, wrapping at the boundary. See [`jix.roll()`][jix.roll].
    #[pyo3(signature = (shift, dim=None))]
    pub fn roll<'py>(
        slf: &Bound<'py, Self>,
        shift: i64,
        dim: Option<Dim>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::roll(slf, shift, dim)
    }

    /// Replicates the array along a single dim. See [`jix.tile()`][jix.tile].
    #[pyo3(signature = (repeats, dim=None))]
    pub fn tile<'py>(
        slf: &Bound<'py, Self>,
        repeats: u64,
        dim: Option<Dim>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::tile(slf, repeats, dim)
    }

    // == complex ops ==

    /// Extracts the real part of each complex element. See [`jix.real()`][jix.real].
    #[getter]
    pub fn real<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyArray>> {
        crate::ops::real(slf)
    }

    /// Extracts the imaginary part of each complex element. See [`jix.imag()`][jix.imag].
    #[getter]
    pub fn imag(slf: &Bound<'_, Self>) -> PyResult<PyArray> {
        crate::ops::imag(slf)
    }

    // == trigonometric ops ==

    /// Computes the sine of each element (input in radians). See [`jix.sin()`][jix.sin].
    pub fn sin(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::sin(slf)
    }

    /// Computes the cosine of each element (input in radians). See [`jix.cos()`][jix.cos].
    pub fn cos(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::cos(slf)
    }

    /// Computes the tangent of each element (input in radians). See [`jix.tan()`][jix.tan].
    pub fn tan(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::tan(slf)
    }

    /// Computes the arcsine of each element; output is in radians in `[-pi/2, pi/2]`. See
    /// [`jix.asin()`][jix.asin].
    pub fn asin(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::asin(slf)
    }

    /// Computes the arccosine of each element; output is in radians in `[0, pi]`. See
    /// [`jix.acos()`][jix.acos].
    pub fn acos(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::acos(slf)
    }

    /// Computes the arctangent of each element; output is in radians in `(-pi/2, pi/2)`. See
    /// [`jix.atan()`][jix.atan].
    pub fn atan(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::atan(slf)
    }

    /// Computes the logarithm of each element; defaults to the natural logarithm. See
    /// [`jix.log()`][jix.log].
    #[pyo3(signature = (base=None))]
    pub fn log(slf: &Bound<'_, Self>, base: Option<f64>) -> PyResult<Self> {
        crate::ops::log(slf, base)
    }

    /// Clamps each element to `[min, max]`. See [`jix.clamp()`][jix.clamp].
    #[pyo3(signature = (min=None, max=None))]
    pub fn clamp<'py>(
        slf: &Bound<'py, Self>,
        min: Option<&Bound<'py, PyAny>>,
        max: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::clamp(slf, min, max)
    }

    /// Returns the sign of each element. See [`jix.sign()`][jix.sign].
    pub fn sign(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::sign(slf)
    }

    // == float predicates ==

    /// Tests whether each element is finite. See [`jix.isfinite()`][jix.isfinite].
    pub fn isfinite(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::isfinite(slf)
    }

    /// Tests whether each element is infinite. See [`jix.isinf()`][jix.isinf].
    pub fn isinf(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::isinf(slf)
    }

    /// Tests whether each element is `NaN`. See [`jix.isnan()`][jix.isnan].
    pub fn isnan(slf: &Bound<'_, Self>) -> PyResult<Self> {
        crate::ops::isnan(slf)
    }

    // == dim ops ==

    /// Inserts new length-1 dimensions at specified positions. See
    /// [`jix.insert_dim()`][jix.insert_dim].
    pub fn insert_dim<'py>(
        slf: &Bound<'py, Self>,
        dim: ItemOrTuple<Dim>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::insert_dim(slf, dim)
    }

    /// Removes length-1 dimensions from the array's shape. See
    /// [`jix.remove_dim()`][jix.remove_dim].
    pub fn remove_dim<'py>(
        slf: &Bound<'py, Self>,
        dim: ItemOrTuple<Dim>,
    ) -> PyResult<Bound<'py, Self>> {
        crate::ops::remove_dim(slf, dim)
    }

    /// Always raises: an array has no single truth value.
    ///
    /// Use `.any().item()` or `.all().item()` instead.
    ///
    /// Raises:
    ///     ValueError: Always.
    pub fn __bool__(&self) -> PyResult<bool> {
        Err(PyValueError::new_err(
            "the truth value of a jix.Array is ambiguous; use .any() or .all(), \
             and .item() to get a Python bool",
        ))
    }

    /// Always raises: iterating an array is not supported.
    ///
    /// Use `.numpy()` and iterate the NumPy array instead.
    ///
    /// Raises:
    ///     TypeError: Always.
    pub fn __iter__(&self) -> PyResult<Py<PyAny>> {
        Err(PyTypeError::new_err(
            "iteration over a jix.Array is not supported; use .numpy()",
        ))
    }

    /// Always raises: `in` on an array is not supported.
    ///
    /// Use `(a == value).any().item()` instead.
    ///
    /// Raises:
    ///     TypeError: Always.
    pub fn __contains__(&self, _value: &Bound<'_, PyAny>) -> PyResult<bool> {
        Err(PyTypeError::new_err(
            "`in` on a jix.Array is not supported; use (a == value).any()",
        ))
    }

    // Opts out of NumPy ufuncs
    #[classattr]
    #[allow(non_upper_case_globals)]
    const __array_ufunc__: Option<()> = None;
}

/// Compact any array-like object to a new [`jix.Array`][jix.Array] by compressing it into new
/// blocks.
///
/// The data is compressed even if the input is already a jix array. Besides converting non-jix
/// objects, the main use of `compact` is to materialize a lazy operation chain, such as the result
/// of `a * 2.0 + b`: every read of a lazy array re-runs the whole pipeline, which is flexible but
/// can be slow for repeated access, while the compacted result is a standalone compressed array.
///
/// Lazy ops that change the shape (e.g. `reshape`, `broadcast`, `permute_dims`) can leave block
/// boundaries misaligned with the new layout, so that reads decompress excess data. Compacting
/// their result re-encodes the data with a block shape derived for the new layout, by a heuristic
/// that aims to preserve user choices. It is not perfect: pass explicit `params` when you know
/// the access pattern.
///
/// Args:
///     array: The input data to compress: a Python scalar, list, tuple, NumPy array, jix array,
///         or any other object accepted by
///         [`numpy.asarray`](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html).
///     dtype: Optional dtype to cast the array to before compressing. Accepts anything
///         `numpy.dtype()` accepts. When omitted the input dtype is preserved.
///     params: A dictionary of block layout, codec and read settings, with the optional keys
///         below; other keys raise `TypeError`. Unset keys are inherited from `array` if it is a
///         jix array (a lazy one takes the codec of the first compact array it reads. Ops that
///         change the number of dims reset the filters to default if some filters operate on a
///         numbered dim), and chosen automatically otherwise, except
///         that setting any of `codec`, `compression_level`, `filters` or `split_byte_planes`
///         resets the others to their defaults. The block layout is critical for performance and
///         should match your access pattern; the codec defaults suit most workloads.
///
///         - `block_shape`: The block shape, as a list of integers (one per dimension), each
///             clamped to the array boundary. For example, if you always read row slices,
///             `[1, <row_length>]` avoids decompressing neighboring rows. When not set, the shape
///             is auto-computed to fit approximately `block_size` bytes. A block shape set here is
///             kept by arrays later compacted from the result, or from lazy views over it, except
///             along dims an op makes irrelevant, such as a broadcast dim.
///
///         - `block_size`: Target block size in bytes, used when the block shape is
///             auto-computed. That includes recomputing an auto-computed block shape inherited
///             from `array`, and resizing dims an op made irrelevant, such as a broadcast dim. A
///             block shape set with `block_shape`, here or when `array` was compacted, is kept as
///             is. Defaults to a size chosen automatically according to the CPU cache sizes.
///
///         - `read_size`: The target byte range for a single read region of the returned array
///             and of the lazy arrays built on it, as `(min, max)`, given as either a scalar `s`
///             (treated as `(s, s)`) or a 2-element `(min, max)` tuple of non-negative ints. It
///             only affects reads, and is not stored by `write_array()`.
///
///             A read region is the rectangular slab the engine pulls and decompresses in one
///             pass when materializing a lazy pipeline or a sub-region read. Its shape is derived
///             by scaling the storage block shape toward this byte budget. The two bounds steer
///             that scaling differently:
///
///             - `max` is the *scale-down ceiling*: an oversized read shape is shrunk only until
///               it fits within `max`. Keeping `max` large lets reads stay big.
///             - `min` is the *scale-up floor*: an undersized read shape is grown only up to
///               `min`. Reads already at or above `min` are left as the scale-down step produced
///               them.
///
///             The motivation is block-grid misalignment. When the source array's block shape
///             differs from the output's, a read that straddles source-block boundaries forces
///             whole-block decompression for a partial slice, and neighboring reads re-decompress
///             the same block. Larger read regions span more blocks per call and dilute that
///             wasted work (no alignment guarantee, but the waste shrinks as the region grows);
///             the counter-pressure is cache residency, which the `max` ceiling bounds.
///
///             When unset, the range is inherited from `array`, or chosen automatically according
///             to the CPU cache sizes.
///
///         - `codec`: Compression algorithm applied to each block. The only accepted value, and
///             the default, is `"zstd"`.
///
///         - `compression_level`: Compression level passed to the codec.
///             Higher values compress more but are slower to encode. Defaults to 3.
///
///         - `filters`: List of filters applied to the raw block bytes *before* compression,
///             each a name or a `(name, options)` tuple, with the options as a dict. Filters
///             improve the compression ratio for typed numeric data:
///
///             - `"byte-shuffle"` reorders the block bytes as: first byte of all elements, then
///               the second bytes of all elements, and so on.
///             - `"bit-shuffle"` reorders the block bits as: first bit of all elements, then
///               the second bits of all elements, and so on.
///             - `("delta", {"dim": 0})` replaces each element with its difference from the
///               element before it along a block dim (here dim 0). Most performant when operating
///               on dim *other* than the last.
///             - `("dim-permute", {"dims": [1, 0]})` reorders the dims of each block (here swaps
///               two dims).
///
///             Defaults to `["byte-shuffle"]`.
///
///         - `split_byte_planes`: If `True`, each plane of a block (a slice along dim 0 of the
///             output of the last filter) is compressed on its own, with its own Zstd tables.
///             It is usually paired after `"byte-shuffle"`, where each plane becomes a byte plane
///             (e.g. the first byte of all elements). Often compresses better, mainly when the
///             planes are smaller than 128 KiB, but many tiny planes compress worse. Usually
///             encoding is slower and decoding is unaffected. Defaults to `False`.
///     mutable: If `True`, the result can be mutated with `a[index] = value`. Reads and
///         writes of a mutable array take a lock, so they cost a little more. Defaults to
///         `False`.
///
/// Returns:
///     A new compact [`jix.Array`][jix.Array] with all data compressed into blocks.
///
/// Raises:
///     ValueError: If the input cannot be converted by `jix.asarray`, the array has more
///         dimensions than jix supports, or the array has negative strides (e.g. a reversed
///         slice `a[::-1]`).
///
/// Examples:
///     ```python
///     import jix
///     import numpy as np
///
///     # Create new compact arrays from various inputs
///     a = jix.compact([1, 2, 3]) # from python list
///     assert a.numpy().tolist() == [1, 2, 3]
///     b = jix.compact(np.array([66, 8])) # from numpy
///     assert b.numpy().tolist() == [66, 8]
///     c = jix.compact(a, params={"block_shape": [2]}) # from another jix array (recompress)
///     assert c.numpy().tolist() == [1, 2, 3]
///
///     # Compacting a lazy computation pipeline
///     d = jix.compact([[1.5, 2.0], [3.14, 6.17]], dtype=np.float32)
///     e = (
///         (d * 7.399)  # Array<Mul<Compact, Scalar<f32>>> (lazy views, rust internal types)
///         .floor()     # Array<Floor<Mul<Compact, Scalar<f32>>>>
///         .compact()   # Array<Compact> - materialize the pipeline
///     )
///
///     # After a shape-changing op, pin the block shape explicitly
///     f = jix.compact(d.T, params={"block_shape": [2, 1]})
///     ```
#[pyfunction]
#[pyo3(signature = (array, *, dtype=None, params=None, mutable=false))]
pub fn compact<'py>(
    array: &Bound<'py, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    params: Option<Bound<'_, PyDict>>,
    mutable: bool,
) -> PyResult<Bound<'py, PyArray>> {
    let py = array.py();
    let array = crate::asarray(array, dtype, None)?;
    let params = resolve_array_params(
        py,
        params,
        &[
            "block_shape",
            "block_size",
            "read_size",
            "codec",
            "compression_level",
            "filters",
            "split_byte_planes",
        ],
    )?;

    let array = array.get();
    let mut compacted = py.detach(|| array.arr.compact_with(params.params).into_py_result())?;
    if let Some(read_size) = params.read_size {
        compacted.read_params_mut().set_read_size(read_size);
    }

    Bound::new(py, PyArray::new_mut_maybe(compacted, mutable))
}

/// The `params` dict of a Python function, parsed.
pub(crate) struct ResolvedParams {
    /// Every key but `read_size`.
    pub(crate) params: CompactParams,
    pub(crate) read_size: Option<(u64, u64)>,
}

/// Parses a `params` dict, raising `TypeError` on a key that is not in `allowed`.
pub(crate) fn resolve_array_params(
    py: Python<'_>,
    params: Option<Bound<'_, PyDict>>,
    allowed: &[&str],
) -> PyResult<ResolvedParams> {
    let mut resolved = ResolvedParams {
        params: CompactParams::default(),
        read_size: None,
    };
    let Some(kwargs) = params else {
        return Ok(resolved);
    };

    let mut kwargs = kwargs.extract::<BTreeMap<PyBackedStr, Py<PyAny>>>()?;
    let unexpected = kwargs
        .keys()
        .map(|key| &**key)
        .filter(|key| !allowed.contains(key))
        .collect::<Vec<_>>();
    if !unexpected.is_empty() {
        return Err(PyTypeError::new_err(format!(
            "Unexpected array params kwargs: {}",
            unexpected.join(", ")
        )));
    }
    macro_rules! extract_arg {
        ($key:expr, $T:ty, $type_name:expr) => {
            kwargs
                .remove($key)
                .and_then(|v| {
                    let v = v.bind(py);
                    (!v.is_none()).then(|| {
                        v.extract::<$T>().map_err(|e| {
                            PyTypeError::new_err(format!(
                                "{} must be of type {}: {e}",
                                $key, $type_name
                            ))
                        })
                    })
                })
                .transpose()
        };
    }
    let block_shape = extract_arg!("block_shape", Vec<u32>, "list[int]")?;
    let block_size = extract_arg!("block_size", u64, "int")?;
    let read_size = extract_arg!("read_size", ItemOrTuple<u64>, "int or tuple[int]")?;
    let codec = extract_arg!("codec", PyBackedStr, "str")?;
    let compression_level = extract_arg!("compression_level", i32, "int")?;
    let filters = extract_arg!("filters", Vec<FilterArg>, "list[str | tuple[str, dict]]")?;
    let split_byte_planes = extract_arg!("split_byte_planes", bool, "bool")?;

    #[derive(FromPyObject)]
    enum FilterArg {
        Name(PyBackedStr),
        WithOptions(PyBackedStr, BTreeMap<PyBackedStr, Py<PyAny>>),
    }

    let mut params = CompactParams::default();
    if let Some(block_shape) = block_shape {
        params = params.block_shape(&block_shape).into_py_result()?;
    }
    if let Some(block_size) = block_size {
        params = params.block_size(block_size);
    }
    if let Some(read_size) = read_size {
        if read_size.len() != 1 && read_size.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "read_size must be a scalar or a 2-element tuple, got {} elements",
                read_size.len()
            )));
        }
        let read_size = read_size.into_dim_array()?;
        resolved.read_size = Some(match *read_size.as_slice() {
            [read_size] => (read_size, read_size),
            [min, max] => (min, max),
            _ => unreachable!(),
        });
    }

    if let Some(codec) = codec {
        match &*codec {
            "zstd" => params = params.codec(Codec::Zstd),
            _ => {
                return Err(PyValueError::new_err(format!("Unsupported codec: {codec}")));
            }
        }
    }
    if let Some(compression_level) = compression_level {
        params = params.level(compression_level).into_py_result()?;
    }
    if let Some(filters) = filters {
        let filters = filters
            .into_iter()
            .map(|filter| {
                let (name, mut options) = match filter {
                    FilterArg::Name(name) => (name, BTreeMap::new()),
                    FilterArg::WithOptions(name, options) => (name, options),
                };
                let mut option = |key: &str| {
                    options.remove(key).ok_or_else(|| {
                        PyTypeError::new_err(format!("Filter {name} needs the option {key}"))
                    })
                };
                let filter = match &*name {
                    "byte-shuffle" => Filter::ByteShuffle,
                    "bit-shuffle" => Filter::BitShuffle,
                    "delta" => Filter::Delta {
                        dim: option("dim")?.extract(py)?,
                    },
                    "dim-permute" => Filter::DimPermute {
                        dims: {
                            let dims: Vec<usize> = option("dims")?.extract(py)?;
                            DimPermutation::from_slice(&dims).ok_or_else(|| {
                                PyValueError::new_err(format!(
                                    "Invalid dim permutation: {:?}",
                                    dims
                                ))
                            })?
                        },
                    },
                    _ => {
                        let msg = format!("Unsupported filter: {name}");
                        return Err(PyValueError::new_err(msg));
                    }
                };
                if !options.is_empty() {
                    let keys = options.keys().map(|key| &**key).collect::<Vec<_>>();
                    let msg = format!("Unexpected options for filter {name}: {}", keys.join(", "));
                    return Err(PyTypeError::new_err(msg));
                }
                Ok(filter)
            })
            .collect::<Result<Vec<_>, _>>()?;
        params = params.filters(&filters).into_py_result()?;
    }
    if let Some(split_byte_planes) = split_byte_planes {
        params = params.split_byte_planes(split_byte_planes);
    }

    resolved.params = params;
    Ok(resolved)
}

fn in_place_op_error(op: &str) -> PyResult<()> {
    Err(PyTypeError::new_err(format!(
        "jix arrays don't support `{op}=`: use `a = a {op} b`, or `a[...] = a {op} b` to mutate an \
         array"
    )))
}

fn binary_op_builtin(
    other: &Bound<'_, PyAny>,
    op: impl FnOnce() -> PyResult<PyArray>,
) -> PyResult<ValueOrUnimplemented<PyArray>> {
    let py = other.py();
    let is_known_type = other.is_instance_of::<PyArray>()
        || other.is_instance_of::<PyUntypedArray>()
        || other.is_instance_of::<PyInt>()
        || other.is_instance_of::<PyFloat>()
        || other.is_instance_of::<PyComplex>()
        || other.is_instance(numpy_items(py)?.generic.bind(py))?;
    if !is_known_type {
        let opts_out = other.is_none()
            || other.is_instance_of::<PyString>()
            || other
                .get_type()
                .getattr("__array_ufunc__")
                .is_ok_and(|f| f.is_none());
        if opts_out {
            return Ok(ValueOrUnimplemented::NotImplemented);
        }
    }

    op().map(ValueOrUnimplemented::Value)
}
