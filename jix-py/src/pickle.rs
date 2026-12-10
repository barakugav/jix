use std::io::Cursor;

use jix_core::__private::BlockShapeFixedDims;
use jix_core::storage::{ArchiveValidation, CompactParams, ReadParams};
use jix_core::{Array, StorageBase};
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyBytes, PyDict, PyTuple};

use crate::PyArray;
use crate::archive::apply_read_params;
use crate::array::resolve_array_params;
use crate::dtype::dtype_from_numpy;
use crate::ops::plain_from_numpy;
use crate::util::IntoPyResult;

const PICKLE_VERSION: u32 = 1;

pub(crate) fn reduce_array<'py>(
    array: &Bound<'py, PyArray>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
    let py = array.py();
    let array = array.get();
    let arr = &array.arr;

    let params = PyDict::new(py);
    let read_size = arr.read_params().read_size();
    if read_size != ReadParams::default().read_size() {
        params.set_item("read_size", read_size)?;
    }
    if array.mutable() {
        params.set_item("mutable", true)?;
    }

    // The variant may hold a lock, never wait for it with the GIL held. Drop it before reading the
    // array below, which takes the lock again
    let (fixed_dims, is_plain) = py.detach(|| {
        let variant = arr.storage().downcast_variant_ref();
        let variant = variant.as_ref();
        let compact = variant.and_then(|v| v.as_compact());
        let fixed_dims = compact.map(|c| c.block_shape_fixed_dims().to_vec());
        (fixed_dims, variant.is_some_and(|v| v.as_plain().is_some()))
    });
    let (kind, data) = if let Some(fixed_dims) = fixed_dims {
        params.set_item("block_shape_fixed_dims", fixed_dims)?;

        let mut bytes = Cursor::new(Vec::new());
        py.detach(|| arr.write_to(&mut bytes, CompactParams::default()))
            .into_py_result()?;
        ("Compact", PyBytes::new(py, bytes.get_ref()).into_any())
    } else if is_plain {
        // `numpy()` expands an inner shape of the dtype into trailing dims, so keep the dtype
        let np_dtype = array.numpy_dtype(py)?;
        if np_dtype.has_subarray() {
            params.set_item("dtype", np_dtype)?;
        }
        // TODO: `array.numpy` allocate a new numpy array, we can avoid this copy by creating
        // a numpy array which directly views the underlying storage
        ("Plain", array.numpy(py, None, None)?.0.into_any())
    } else {
        return Err(PyTypeError::new_err(format!(
            "Can't pickle jix array with storage `{}`, consider calling .compact() or .plain() first",
            array.storage_str(py),
        )));
    };

    let unpickle = py.import("jix")?.getattr("_unpickle_array")?;
    let args = (PICKLE_VERSION, kind, (data, params)).into_pyobject(py)?;
    Ok((unpickle, args))
}

/// Unpickle an array.
#[pyfunction]
#[pyo3(signature = (*args))]
pub fn _unpickle_array(args: &Bound<'_, PyTuple>) -> PyResult<PyArray> {
    let py = args.py();
    let version = args.get_item(0)?.extract::<u32>()?;
    if version != PICKLE_VERSION {
        return Err(PyValueError::new_err(format!(
            "unsupported jix pickle version {version}, it may come from a newer jix than {}",
            env!("CARGO_PKG_VERSION")
        )));
    }

    // Unlike user kwargs, ignore unknown params: a newer jix may add some.
    let known_params = |params: &Bound<'_, PyDict>, keys: &[&str]| {
        let known = PyDict::new(py);
        for &key in keys {
            if let Some(value) = params.get_item(key)? {
                known.set_item(key, value)?;
            }
        }
        resolve_array_params(py, Some(known), keys)
    };

    let mutable = |params: &Bound<'_, PyDict>| -> PyResult<bool> {
        let mutable = params.get_item("mutable")?.map(|v| v.extract::<bool>());
        Ok(mutable.transpose()?.unwrap_or(false))
    };

    let (_, kind, kind_args) = args.extract::<(u32, PyBackedStr, Bound<'_, PyAny>)>()?;
    match &*kind {
        "Compact" => {
            let (bytes, params) = kind_args.extract::<(Bound<'_, PyBytes>, Bound<'_, PyDict>)>()?;
            let mutable = mutable(&params)?;
            let fixed_dims = params
                .get_item("block_shape_fixed_dims")?
                .map(|v| v.extract::<Vec<bool>>())
                .transpose()?;
            let params = known_params(&params, &["read_size"])?;

            let bytes = bytes.as_bytes();
            let mut array = py
                .detach(|| Array::read_from(Cursor::new(bytes), None, ArchiveValidation::default()))
                .into_py_result()?;
            apply_read_params(&mut array, &params);
            if let Some(fixed_dims) = fixed_dims {
                array
                    .set_block_shape_fixed_dims(&fixed_dims)
                    .into_py_result()?;
            }
            Ok(PyArray::new_mut_maybe(array, mutable))
        }
        "Plain" => {
            let (np_arr, params) =
                kind_args.extract::<(Bound<'_, PyUntypedArray>, Bound<'_, PyDict>)>()?;
            let mutable = mutable(&params)?;
            let np_dtype = match params.get_item("dtype")? {
                Some(dtype) => {
                    let dtype = dtype.cast_into::<PyArrayDescr>()?;
                    // The array holds the base dtype, and `plain_from_numpy` checks that its
                    // trailing dims match the inner shape
                    if !dtype.base().is_equiv_to(&np_arr.dtype()) {
                        return Err(PyValueError::new_err(format!(
                            "pickled dtype {dtype} does not match the array dtype {}",
                            np_arr.dtype()
                        )));
                    }
                    dtype
                }
                None => np_arr.dtype(),
            };
            let read_size = known_params(&params, &["read_size"])?.read_size;

            let array = plain_from_numpy(np_arr, dtype_from_numpy(&np_dtype)?, read_size)?;
            let array = if mutable {
                // Python code may still reach the NumPy array, so write a copy of it
                let copy = py.detach(|| array.to_plain()).into_py_result()?;
                PyArray::new_mut(copy.into_any_mut())
            } else {
                PyArray::new(array)
            };
            array.set_numpy_dtype_if_missing(np_dtype);
            Ok(array)
        }
        _ => Err(PyValueError::new_err(format!(
            "unsupported jix pickle array kind {kind:?}"
        ))),
    }
}
