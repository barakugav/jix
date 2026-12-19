use jix_core::scalar::{Complex, f16};
use pyo3::prelude::*;

use crate::PyArray;
use crate::ops::common::{OpDescriptor, Operand, Precision, Rank, Scalar, define_op1_table};

/// Tests whether each element is `NaN` (not a number).
///
/// Supported dtypes: `f16`, `f32`, `f64`, `Complex<f32>`, `Complex<f64>`, and `bool` and
/// integers, which are always finite, so the result is all `False`.
///
/// Args:
///     array: Input array.
///
/// Returns:
///     A lazy [`jix.Array`][jix.Array] of dtype `bool` with the same shape as `array`.
///
/// Examples:
///     ```python
///     import jix
///     import numpy as np
///
///     a = jix.compact([float('nan'), 1.0, float('inf'), -1.0], dtype=np.float32)
///     result = jix.isnan(a)
///     assert np.array_equal(result.numpy(), [True, False, False, False])
///     ```
#[pyo3::pyfunction]
pub fn isnan<'py>(array: &Bound<'py, PyAny>) -> PyResult<PyArray> {
    let dispatch_table = define_op1_table!(
        isnan,
        IsNan,
        dispatch = {
            [f16, f32, f64, Complex<f32>, Complex<f64>],
            None
        }
    );
    classify(dispatch_table, array, false)
}
/// Tests whether each element is finite (not `+/-inf` and not `NaN`).
///
/// Supported dtypes: `f16`, `f32`, `f64`, `Complex<f32>`, `Complex<f64>`, and `bool` and
/// integers, which are always finite.
///
/// Args:
///     array: Input array.
///
/// Returns:
///     A lazy [`jix.Array`][jix.Array] of dtype `bool` with the same shape as `array`.
///
/// Examples:
///     ```python
///     import jix
///     import numpy as np
///
///     a = jix.compact([1.0, float('nan'), float('inf'), float('-inf')], dtype=np.float32)
///     result = jix.isfinite(a)
///     assert np.array_equal(result.numpy(), [True, False, False, False])
///     ```
#[pyo3::pyfunction]
pub fn isfinite<'py>(array: &Bound<'py, PyAny>) -> PyResult<PyArray> {
    let dispatch_table = define_op1_table!(
        isfinite,
        IsFinite,
        dispatch = {
            [f16, f32, f64, Complex<f32>, Complex<f64>],
            None
        }
    );
    classify(dispatch_table, array, true)
}
/// Tests whether each element is infinite (`+inf` or `-inf`).
///
/// Supported dtypes: `f16`, `f32`, `f64`, `Complex<f32>`, `Complex<f64>`, and `bool` and
/// integers, which are always finite, so the result is all `False`.
///
/// Args:
///     array: Input array.
///
/// Returns:
///     A lazy [`jix.Array`][jix.Array] of dtype `bool` with the same shape as `array`.
///
/// Examples:
///     ```python
///     import jix
///     import numpy as np
///
///     a = jix.compact([float('inf'), float('-inf'), float('nan'), 1.0], dtype=np.float32)
///     result = jix.isinf(a)
///     assert np.array_equal(result.numpy(), [True, True, False, False])
///     ```
#[pyo3::pyfunction]
pub fn isinf<'py>(array: &Bound<'py, PyAny>) -> PyResult<PyArray> {
    let dispatch_table = define_op1_table!(
        isinf,
        IsInfinite,
        dispatch = {
            [f16, f32, f64, Complex<f32>, Complex<f64>],
            None
        }
    );
    classify(dispatch_table, array, false)
}

/// Applies `dispatch_table` to `array`, or gives `int_value` for every element of a bool or
/// integer array.
fn classify(
    dispatch_table: &OpDescriptor<1, ()>,
    array: &Bound<'_, PyAny>,
    int_value: bool,
) -> PyResult<PyArray> {
    let array = Operand::from_any(array)?;
    if !array
        .rank_precision()
        .is_some_and(|(rank, _)| matches!(rank, Rank::Bool | Rank::UInt | Rank::Int))
    {
        return Ok(PyArray::new(dispatch_table.dispatch1(array)?));
    }
    let shape = match &array {
        Operand::PyArray(array) => array.get().arr.shape().iter().copied().collect(),
        Operand::Array(array) => array.shape().iter().copied().collect(),
        Operand::Scalar { shape, .. } => shape.clone(),
    };
    let res = Operand::Scalar {
        value: Scalar::Bool(int_value),
        shape,
        precision: Some(Precision::P1),
    };
    Ok(PyArray::new(res.into_array()?))
}
