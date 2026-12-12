use jix_core::ArrayAny;
use jix_core::dtype::{Dtype, ScalarKind};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::array::PyArray;
use crate::ops::common::{CastKind, Operand};
use crate::util::{IntoAnyDyn, IntoPyResult};
#[pyfunction]
/// Casts each element of `array` to a new dtype.
///
/// Supported casts:
///
/// - Between any two non-complex scalar types: `int8`, `int16`, `int32`, `int64`, `uint8`,
///   `uint16`, `uint32`, `uint64`, `float16`, `float32`, `float64`, `bool`.
/// - From any non-complex scalar type to a complex type (`complex64`, `complex128`): the value
///   becomes the real part and the imaginary part is zero.
/// - Between the two complex types (`complex64` <-> `complex128`), and from a complex type to
///   `bool`.
///
/// `bool` conversions follow C semantics: zero -> `False`, any non-zero value -> `True`.
/// Casting from a complex type to a real numeric type (int, uint, or float) is not supported,
/// and a struct dtype can only be cast to itself.
///
/// Args:
///     array: Array to cast.
///     dtype: The target dtype. Accepts a numpy dtype object, a dtype string (e.g.
///         `'float32'`), or a Python type like `np.float32`.
///
/// Raises:
///     TypeError: If the cast is not supported.
///
/// Returns:
///     A lazy [`jix.Array`][jix.Array] view with the new dtype.
///
/// Examples:
///     ```python
///     import jix
///     import numpy as np
///
///     a = jix.compact([1, 2, 3, 4], dtype=np.int32)
///     result = jix.cast(a, np.float64)
///     assert np.array_equal(result.numpy(), [1.0, 2.0, 3.0, 4.0])
///
///     # Zero -> False, non-zero -> True
///     b = jix.compact([0, 1, -2, 0], dtype=np.int32)
///     result = jix.cast(b, bool)
///     assert np.array_equal(result.numpy(), [False, True, True, False])
///     ```
pub fn cast<'py>(
    array: &Bound<'py, PyAny>,
    dtype: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyArray>> {
    crate::ops::asarray(array, Some(dtype), None)
}
#[inline(never)]
pub(crate) fn cast_impl(array: ArrayAny, dtype: &Dtype) -> PyResult<ArrayAny> {
    let arr_dtype = array.dtype();
    if arr_dtype == dtype {
        return Ok(array); // no-op, same dtype
    }
    if arr_dtype.is_equivalent(dtype) {
        return Ok(array.transmute_elements_dyn(dtype.clone()).into_any());
    }
    let Some((src, dst)) = arr_dtype.try_to_scalar().zip(dtype.try_to_scalar()) else {
        return Err(PyTypeError::new_err(format!(
            "Unsupported cast from {} to {}",
            arr_dtype, dtype
        )));
    };
    use jix_core::scalar::{Complex, bool8, f16};

    if src.is_integer() && dst.is_integer() && src.itemsize() == dst.itemsize() {
        let array = array.transmute_elements_dyn(dtype.clone());
        return Ok(array.into_any());
    }

    macro_rules! cast_typed {
        ($array:ident, $Dst:ty) => {{
            let array = jix_core::ops::Cast::<_, $Dst>::new_array($array);
            array.map(|arr| arr.into_any_dyn())
        }};
    }
    macro_rules! cast_num {
        ($Src:ty) => {{
            let array = array.into_typed::<$Src>().unwrap();
            match dst {
                ScalarKind::I8 => cast_typed!(array, i8),
                ScalarKind::I16 => cast_typed!(array, i16),
                ScalarKind::I32 => cast_typed!(array, i32),
                ScalarKind::I64 => cast_typed!(array, i64),
                ScalarKind::U8 => cast_typed!(array, u8),
                ScalarKind::U16 => cast_typed!(array, u16),
                ScalarKind::U32 => cast_typed!(array, u32),
                ScalarKind::U64 => cast_typed!(array, u64),
                ScalarKind::F16 => cast_typed!(array, f16),
                ScalarKind::F32 => cast_typed!(array, f32),
                ScalarKind::F64 => cast_typed!(array, f64),
                ScalarKind::ComplexF32 => cast_typed!(array, Complex<f32>),
                ScalarKind::ComplexF64 => cast_typed!(array, Complex<f64>),
                ScalarKind::Bool8 => cast_typed!(array, bool8),
            }
        }};
    }
    macro_rules! cast_complex {
        ($Src:ty) => {{
            let array = array.into_typed::<$Src>().unwrap();
            match dst {
                ScalarKind::I8
                | ScalarKind::I16
                | ScalarKind::I32
                | ScalarKind::I64
                | ScalarKind::U8
                | ScalarKind::U16
                | ScalarKind::U32
                | ScalarKind::U64
                | ScalarKind::F16
                | ScalarKind::F32
                | ScalarKind::F64 => {
                    return Err(PyTypeError::new_err(format!(
                        "Unsupported cast from {} to {}",
                        array.dtype(),
                        dtype
                    )));
                }
                ScalarKind::ComplexF32 => cast_typed!(array, Complex<f32>),
                ScalarKind::ComplexF64 => cast_typed!(array, Complex<f64>),
                ScalarKind::Bool8 => cast_typed!(array, bool8),
            }
        }};
    }
    let arr = match src {
        ScalarKind::I8 => cast_num!(i8),
        ScalarKind::I16 => cast_num!(i16),
        ScalarKind::I32 => cast_num!(i32),
        ScalarKind::I64 => cast_num!(i64),
        ScalarKind::U8 => cast_num!(u8),
        ScalarKind::U16 => cast_num!(u16),
        ScalarKind::U32 => cast_num!(u32),
        ScalarKind::U64 => cast_num!(u64),
        ScalarKind::F16 => cast_num!(f16),
        ScalarKind::F32 => cast_num!(f32),
        ScalarKind::F64 => cast_num!(f64),
        ScalarKind::ComplexF32 => cast_complex!(Complex<f32>),
        ScalarKind::ComplexF64 => cast_complex!(Complex<f64>),
        ScalarKind::Bool8 => cast_num!(bool8),
    };
    arr.into_py_result()
}

/// Casts `value` to `dtype` under the safe casting rules, see [`CastKind::Safe`]
pub(crate) fn cast_safe(value: Operand, dtype: &Dtype) -> PyResult<ArrayAny> {
    let scalar_dtype = dtype.try_to_scalar();
    let allowed = match (scalar_dtype, &value) {
        (Some(scalar_dtype), _) => value
            .rank_precision()
            .is_some_and(|src| CastKind::Safe.is_cast_allowed(src, scalar_dtype)),
        (None, Operand::PyArray(array)) => array.get().arr.dtype().is_equivalent(dtype),
        (None, Operand::Array(array)) => array.dtype().is_equivalent(dtype),
        (None, Operand::Scalar { .. }) => false,
    };
    if !allowed {
        return Err(PyTypeError::new_err(format!(
            "Cannot safely cast {} to {}",
            value.dtype_name(),
            dtype
        )));
    }
    match scalar_dtype {
        Some(scalar_dtype) => value.cast(scalar_dtype)?.into_array(),
        None => cast_impl(value.into_array()?, dtype),
    }
}
