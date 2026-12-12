use std::fmt::Write;
use std::mem::{ManuallyDrop, MaybeUninit};

use jix_core::error::ErrorKind;
use jix_core::{Array, ArrayAny, NDIM_MAX, StorageBase};
use numpy::npyffi::{PyArray_Dims, npy_intp};
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{
    PyArithmeticError, PyIndexError, PyOSError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::marker::Ungil;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PySlice;
use pyo3::types::slice::PySliceIndices;

use crate::type_hint::Dim;

pub(crate) type DimArray<T> = arrayvec::ArrayVec<T, NDIM_MAX>;
pub(crate) type NumpyDimArray<T> = arrayvec::ArrayVec<T, 32>;

/// Resolves a Python `slice` against a sequence of length `length`, WITHOUT the
/// numpy-style clamping performed by [`PySlice::indices`][pyo3::types::PySliceMethods::indices].
#[inline]
pub(crate) fn slice_unpack(slice: &Bound<'_, PySlice>, length: i64) -> PyResult<PySliceIndices> {
    use pyo3::ffi::Py_ssize_t;
    let Ok(length) = Py_ssize_t::try_from(length) else {
        return Err(PyIndexError::new_err(format!(
            "cannot slice a dim of length {length} on this platform"
        )));
    };
    let mut start: Py_ssize_t = 0;
    let mut stop: Py_ssize_t = 0;
    let mut step: Py_ssize_t = 0;
    // SAFETY: `slice` is a live `PySlice` and the out-pointers are valid and non-null.
    // `PySlice_Unpack` writes through them on success and sets a Python error on failure.
    if unsafe { pyo3::ffi::PySlice_Unpack(slice.as_ptr(), &mut start, &mut stop, &mut step) } < 0 {
        return Err(PyErr::fetch(slice.py()));
    }
    let raw = unsafe { &*slice.as_ptr().cast::<pyo3::ffi::PySliceObject>() };
    if stop == Py_ssize_t::MAX && raw.stop == unsafe { pyo3::ffi::Py_None() } {
        stop = length;
    }
    // A bound past Py_ssize_t::MAX is clamped to it, which is in range for a dim of that length
    if length == Py_ssize_t::MAX {
        for (bound, raw) in [(start, raw.start), (stop, raw.stop)] {
            let raw = unsafe { Bound::from_borrowed_ptr(slice.py(), raw) };
            if bound == Py_ssize_t::MAX && !raw.is_none() && raw.extract::<i64>().is_err() {
                return Err(PyIndexError::new_err(format!(
                    "slice bound {raw} is out of bounds for a dim of size {length}"
                )));
            }
        }
    }
    Ok(PySliceIndices::new(start, stop, step))
}

#[inline(always)]
pub(crate) fn dim_arr<T>(ndim: usize, f: impl FnMut(usize) -> T) -> DimArray<T> {
    (0..ndim).map(f).collect()
}
#[inline(always)]
pub(crate) fn check_ndim(ndim: usize) -> PyResult<()> {
    if ndim > NDIM_MAX {
        Err(PyValueError::new_err(format!(
            "Number of dimensions {ndim} exceeds the maximum supported {NDIM_MAX}"
        )))
    } else {
        Ok(())
    }
}

pub(crate) trait IntoAnyDyn {
    /// [`into_any`](jix_core::Array::into_any) followed by erasing the element type.
    fn into_any_dyn(self) -> ArrayAny;
}
impl<S> IntoAnyDyn for Array<S>
where
    S: StorageBase + Send + Sync + 'static,
{
    #[inline]
    fn into_any_dyn(self) -> ArrayAny {
        self.into_any().into_typed_dyn()
    }
}

pub(crate) trait IntoPyResult<T> {
    fn into_py_result(self) -> PyResult<T>;
}
impl<T> IntoPyResult<T> for Result<T, jix_core::Error> {
    fn into_py_result(self) -> PyResult<T> {
        fn py_err_clone(err: &PyErr) -> PyErr {
            Python::attach(|py| err.clone_ref(py))
        }

        fn map_err(e: jix_core::Error) -> PyErr {
            // A Python exception wrapped inside the source chain
            if let Some(source) = std::error::Error::source(&e) {
                let py_err = None;
                let py_err = py_err.or_else(|| source.downcast_ref::<PyErr>());
                let py_err = py_err.or_else(|| {
                    source
                        .downcast_ref::<std::io::Error>()?
                        .get_ref()?
                        .downcast_ref::<PyErr>()
                });
                if let Some(py_err) = py_err {
                    return py_err_clone(py_err);
                }
            }

            let err_str = format!("{e}");
            match e.kind() {
                ErrorKind::Arithmetic => PyArithmeticError::new_err(err_str),
                ErrorKind::UnsupportedDtype => PyTypeError::new_err(err_str),
                ErrorKind::Io => {
                    let source = std::error::Error::source(&e)
                        .and_then(|s| s.downcast_ref::<std::io::Error>());
                    match source {
                        Some(io_err) => std::io::Error::new(io_err.kind(), err_str).into(),
                        None => PyOSError::new_err(err_str),
                    }
                }
                ErrorKind::InvalidIndex => PyIndexError::new_err(err_str),
                _ => PyRuntimeError::new_err(err_str),
            }
        }

        self.map_err(map_err)
    }
}

#[inline]
pub(crate) fn maybe_detach<T, F>(py: Python<'_>, detach: bool, f: F) -> T
where
    F: Ungil + FnOnce() -> T,
    T: Ungil,
{
    if detach { py.detach(f) } else { f() }
}

#[inline]
pub(crate) fn numpy_empty<'py>(
    dtype: Bound<'py, PyArrayDescr>,
    shape: &[u64],
) -> PyResult<Bound<'py, PyUntypedArray>> {
    let py = dtype.py();
    if shape.iter().any(|&d| d > npy_intp::MAX as u64) {
        return Err(PyValueError::new_err(format!(
            "array of shape {shape:?} is too big"
        )));
    }
    let shape = shape
        .iter()
        .map(|&d| d as npy_intp)
        .collect::<NumpyDimArray<_>>();
    let is_fortran = false;
    let np_arr = unsafe {
        numpy::PY_ARRAY_API.PyArray_Empty(
            py,
            shape.len() as _,
            shape.as_ptr().cast_mut(),
            dtype.into_dtype_ptr(),
            if is_fortran { -1 } else { 0 },
        )
    };
    unsafe { Bound::from_owned_ptr_or_err(py, np_arr).map(|ob| ob.cast_into_unchecked()) }
}

/// Allocate an uninitialized NumPy array of `shape` whose dims are nested in `order` - outermost
/// dim first - instead of always C-contiguous.
pub(crate) fn numpy_empty_ordered<'py>(
    dtype: Bound<'py, PyArrayDescr>,
    shape: &[u64],
    order: &[usize],
) -> PyResult<Bound<'py, PyUntypedArray>> {
    debug_assert_eq!(order.len(), shape.len());
    if order.iter().enumerate().all(|(dim, &d)| dim == d) {
        return numpy_empty(dtype, shape);
    }
    let py = dtype.py();
    let ndim = shape.len();
    let arr = numpy_empty(
        dtype,
        &order
            .iter()
            .map(|&d| shape[d])
            .collect::<NumpyDimArray<_>>(),
    )?;

    // Dim `d` of the result is allocation dim `i`, where `order[i] == d`.
    let mut permute = (0..ndim).map(|_| 0).collect::<NumpyDimArray<npy_intp>>();
    for (i, &d) in order.iter().enumerate() {
        permute[d] = i as npy_intp;
    }
    let mut permute = PyArray_Dims {
        ptr: permute.as_mut_ptr(),
        len: permute.len() as std::ffi::c_int,
    };
    // SAFETY: `arr` is a live NumPy array of `ndim` dims and `permute` is a permutation of them.
    let np_arr =
        unsafe { numpy::PY_ARRAY_API.PyArray_Transpose(py, arr.as_array_ptr(), &mut permute) };
    unsafe { Bound::from_owned_ptr_or_err(py, np_arr).map(|ob| ob.cast_into_unchecked()) }
}

#[allow(unused)]
#[inline]
pub(crate) fn numpy_reshape<'py>(
    arr: Bound<'py, PyUntypedArray>,
    shape: &[u64],
) -> PyResult<Bound<'py, PyUntypedArray>> {
    let py = arr.py();
    let ndim = shape.len();
    let shape = dim_arr(ndim, |dim| shape[dim] as npy_intp);
    let mut shape = numpy::npyffi::PyArray_Dims {
        ptr: shape.as_ptr().cast_mut(),
        len: ndim as _,
    };
    let np_arr = unsafe {
        numpy::PY_ARRAY_API.PyArray_Newshape(
            py,
            arr.as_array_ptr(),
            &mut shape as *mut _,
            numpy::npyffi::NPY_ORDER::NPY_ANYORDER,
        )
    };

    unsafe { Bound::from_owned_ptr_or_err(py, np_arr).map(|ob| ob.cast_into_unchecked()) }
}

pub(crate) struct NumpyItems {
    pub(crate) generic: Py<PyAny>,
    pub(crate) asarray: Py<PyAny>,
}
pub(crate) fn numpy_items(py: Python) -> PyResult<&'static NumpyItems> {
    static NUMPY_ITEMS: PyOnceLock<NumpyItems> = PyOnceLock::new();
    NUMPY_ITEMS.get_or_try_init(py, || {
        let np = numpy::get_array_module(py)?;
        Ok(NumpyItems {
            generic: np.getattr("generic")?.unbind(),
            asarray: np.getattr("asarray")?.unbind(),
        })
    })
}

#[inline]
pub(crate) fn normalize_dim(dim: Dim, ndim: usize) -> PyResult<usize> {
    let dim = dim.0;
    let ndim = ndim as i32;
    if dim < -ndim || dim >= ndim {
        return Err(PyValueError::new_err(format!(
            "dim {dim} is out of bounds for array of dimension {ndim}"
        )));
    }
    Ok(if dim < 0 {
        (ndim + dim) as usize
    } else {
        dim as usize
    })
}
#[inline]
pub(crate) fn normalize_dim_optional(dim: Option<Dim>, ndim: usize) -> PyResult<usize> {
    match dim {
        Some(dim) => normalize_dim(dim, ndim),
        None => {
            if ndim != 1 {
                return Err(PyValueError::new_err(
                    "dim must be specified for arrays with ndim != 1",
                ));
            }
            Ok(0)
        }
    }
}

#[inline]
pub(crate) fn normalize_dims(dims: &[Dim], ndim: usize) -> PyResult<DimArray<usize>> {
    if ndim > NDIM_MAX {
        return Err(PyValueError::new_err(format!(
            "Number of dimensions {ndim} exceeds the maximum supported {NDIM_MAX}"
        )));
    }
    if dims.len() > NDIM_MAX {
        return Err(PyValueError::new_err(format!(
            "Got {} dims, more than the maximum supported {NDIM_MAX}",
            dims.len()
        )));
    }
    dims.iter().map(|a| normalize_dim(*a, ndim)).collect()
}
#[inline]
pub(crate) fn normalize_dims_optional(
    dims: Option<&[Dim]>,
    ndim: usize,
) -> PyResult<DimArray<usize>> {
    if ndim > NDIM_MAX {
        return Err(PyValueError::new_err(format!(
            "Number of dimensions {ndim} exceeds the maximum supported {NDIM_MAX}"
        )));
    }
    match dims {
        Some(dims) => normalize_dims(dims, ndim),
        None => Ok((0..ndim).collect()),
    }
}

#[allow(unused)]
pub(crate) struct UnsafeSend<T>(T);
unsafe impl<T> Send for UnsafeSend<T> {}
#[allow(unused)]
impl<T> UnsafeSend<T> {
    #[inline]
    pub(crate) unsafe fn new(value: T) -> Self {
        Self(value)
    }

    #[inline]
    pub(crate) unsafe fn into_inner(self) -> T {
        self.0
    }
}

pub(crate) trait IterExt: Iterator {
    #[inline]
    fn try_collect_array<T, E, const N: usize>(self) -> Result<Option<[T; N]>, E>
    where
        Self: Sized + Iterator<Item = Result<T, E>>,
        T: Sized,
    {
        let mut iter = self;
        let mut res = arrayvec::ArrayVec::<T, N>::new();
        let mut res_iter = 0..N;
        loop {
            match (iter.next(), res_iter.next()) {
                (Some(item), Some(_)) => res.push(item?),
                (None, None) => break,
                (_, _) => return Ok(None), // length mismatch
            }
        }
        Ok(Some(res.into_inner().unwrap_or_else(|_| unreachable!())))
    }
}
impl<I> IterExt for I where I: Iterator {}

/// Compute the byte span of a region accessed by `shape` and `strides`.
#[inline]
pub(crate) fn strided_span_bytes(shape: &[usize], strides: &[usize], itemsize: usize) -> usize {
    let mut biggest_offset = 0;
    for (&len, &stride) in shape.iter().zip(strides) {
        if len == 0 {
            return 0;
        }
        biggest_offset += stride * (len - 1);
    }
    biggest_offset + itemsize
}

#[inline]
pub(crate) fn array_try_from_fn<T, E, const N: usize>(
    mut f: impl FnMut(usize) -> Result<T, E>,
) -> Result<[T; N], E> {
    let mut data = MaybeUninit::<[T; N]>::uninit();
    let ptr = data.as_mut_ptr().cast::<T>();
    if const { !std::mem::needs_drop::<T>() } {
        for i in 0..N {
            #[allow(clippy::question_mark)]
            let value = match f(i) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            unsafe { ptr.add(i).write(value) };
        }
    } else {
        struct InitGuard<T> {
            ptr: *mut T,
            initialized: usize,
        }
        impl<T> Drop for InitGuard<T> {
            #[inline(always)]
            fn drop(&mut self) {
                unsafe {
                    std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                        self.ptr,
                        self.initialized,
                    ))
                };
            }
        }
        let mut guard = InitGuard {
            ptr,
            initialized: 0,
        };
        while guard.initialized < N {
            #[allow(clippy::question_mark)]
            let value = match f(guard.initialized) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            unsafe { ptr.add(guard.initialized).write(value) };
            guard.initialized += 1;
        }
        std::mem::forget(guard);
    }
    Ok(unsafe { data.assume_init() })
}

#[inline]
pub(crate) fn array_try_map<T, U, E, const N: usize>(
    src: [T; N],
    mut f: impl FnMut(usize, T) -> Result<U, E>,
) -> Result<[U; N], E> {
    let mut src = ManuallyDrop::new(src);
    if const { !std::mem::needs_drop::<T>() } {
        // SAFETY: every index is read at most once, and `src` is never dropped (`T` has no drop)
        return array_try_from_fn(
            #[inline(always)]
            |i| f(i, unsafe { std::ptr::read(&src[i]) }),
        );
    }

    /// Drops the items `src[next..]` that were not mapped yet
    struct DropGuard<'a, T, const N: usize> {
        src: &'a mut ManuallyDrop<[T; N]>,
        next: usize,
    }
    impl<T, const N: usize> Drop for DropGuard<'_, T, N> {
        #[inline(always)]
        fn drop(&mut self) {
            // SAFETY: the items `next..` were never read out, and are dropped exactly once here.
            unsafe { std::ptr::drop_in_place(&mut self.src[self.next..]) };
        }
    }
    let mut unconsumed = DropGuard {
        src: &mut src,
        next: 0,
    };
    array_try_from_fn(
        #[inline(always)]
        |i| {
            let item = unsafe { std::ptr::read(&unconsumed.src[i]) };
            unconsumed.next = i + 1;
            f(i, item)
        },
    )
}

pub(crate) struct StorageFormatter<'a>(pub(crate) &'a dyn StorageBase);
impl StorageFormatter<'_> {
    fn format_storage(
        storage: &dyn StorageBase,
        f: &mut std::fmt::Formatter<'_>,
        n_printed: &mut usize,
    ) -> std::fmt::Result {
        let info = storage.info();
        let deps = info.dependencies();
        if ["Any", "AnyMut", "IntoType", "IntoDim"].contains(&info.name()) && deps.len() == 1 {
            return Self::format_storage(deps[0], f, n_printed);
        }
        f.write_str(info.name())?;
        *n_printed += 1;
        if !deps.is_empty() {
            const MAX_ITEMS: usize = 8;

            f.write_char('<')?;
            for (i, dep) in deps.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                if *n_printed >= MAX_ITEMS {
                    f.write_str("...")?;
                    break;
                }
                Self::format_storage(*dep, f, n_printed)?;
            }
            f.write_char('>')?;
        }
        Ok(())
    }
}
impl std::fmt::Display for StorageFormatter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut n_printed = 0;
        Self::format_storage(self.0, f, &mut n_printed)
    }
}

#[cfg(test)]
mod tests {
    use pyo3::prelude::*;

    #[ctor::ctor(unsafe)]
    fn init_python() {
        // Usually when writing tests for Python bindings, we need add the modules using `append_to_inittab`, but
        // because we are using the venv, `jix` is already installed and we can import it directly.
        //
        // Note that due to the above, when modifying the bindings, re-install the package to make the changes
        // effective in the tests.
        //
        // pyo3::append_to_inittab!(jix);

        Python::initialize();

        Python::attach(|py| {
            // Pyo3 doesn't detect venv on MacOS.
            //
            // In its documentation it says it does, but it seems to behave weird.
            // Setting PYO3_PYTHON or any other env var (that I tried) doesn't work, so we have to do it manually.
            //
            // (1)
            // Python sys.path contains the path to the site-packages of the global python, so when we add the venv
            // site-packages, we have to add it at the beginning of the list, so it's the first one to be checked.
            // This is considered a bad practice, but it's the only way to make it work.
            // This solves most use cases, but does not work if there are editable packages installed in the venv.
            //
            // (2)
            // To make editable packages work, we have to call site.addsitedir. It processes the .pth files under
            // site-packages, properly adding the editable packages.
            //
            // Existing open issues in Pyo3:
            // - https://github.com/PyO3/pyo3/issues/3284
            // - https://github.com/PyO3/pyo3/issues/1741
            if std::env::var("VIRTUAL_ENV").is_ok() {
                py.run(
                    cr#"
import os, sys
venv_path = os.environ['VIRTUAL_ENV']
if os.name == 'nt':
    packages_path = f"{venv_path}/Lib/site-packages"
else:
    packages_path = f"{venv_path}/lib/python3.13/site-packages"
# DO NOT CHANGE to `.append(..)`
sys.path.insert(0, packages_path)

# DO NOT REMOVE
import site
site.addsitedir(packages_path)
        "#,
                    None,
                    None,
                )
                .unwrap();
            }
        });
    }
}
