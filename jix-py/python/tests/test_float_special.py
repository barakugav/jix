"""
Tests for element-wise float classification ops. Mirrors the test block in
jix/src/ops/elementwise/float_special.rs. isnan is kept as a property test; isfinite/isinf
use fixed-input `test_*_concrete` functions ([nan, inf, -inf, 0.0, 1.0] per dtype).
"""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.strategies import DataObject
from tests_util import (
    assert_array_matches,
    carray_strategy,
    maybe_non_finite_element_strategy,
)

import jix

_float_dtypes = [np.float16, np.float32, np.float64]


@pytest.mark.parametrize("dtype", _float_dtypes)
@given(st.data())
def test_isnan(dtype: np.dtype, data: DataObject):
    np_a, za = data.draw(
        carray_strategy(dtype, element_st=maybe_non_finite_element_strategy(dtype)),
        label="array",
    )
    assert_array_matches(jix.isnan(za), np.isnan(np_a), data=data)


@pytest.mark.parametrize("dtype", _float_dtypes)
def test_isfinite_concrete(dtype: np.dtype):
    np_a = np.array([float("nan"), float("inf"), float("-inf"), 0.0, 1.0], dtype=dtype)
    za = jix.compact(np_a)
    assert_array_matches(jix.isfinite(za), np.isfinite(np_a))


@pytest.mark.parametrize("dtype", _float_dtypes)
def test_isinf_concrete(dtype: np.dtype):
    np_a = np.array([float("nan"), float("inf"), float("-inf"), 0.0, 1.0], dtype=dtype)
    za = jix.compact(np_a)
    assert_array_matches(jix.isinf(za), np.isinf(np_a))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_concrete(dtype: np.dtype):
    nan, inf = float("nan"), float("inf")
    np_a = np.array([1 + 2j, complex(nan, 0), complex(0, -inf), complex(inf, nan)], dtype=dtype)
    za = jix.compact(np_a)
    np.testing.assert_array_equal(jix.isnan(za).numpy(), np.isnan(np_a))
    np.testing.assert_array_equal(jix.isfinite(za).numpy(), np.isfinite(np_a))
    np.testing.assert_array_equal(jix.isinf(za).numpy(), np.isinf(np_a))


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.int64])
def test_ints_concrete(dtype: np.dtype):
    np_a = np.zeros((2, 3), dtype=dtype)
    za = jix.compact(np_a)
    for op, np_op in [(jix.isnan, np.isnan), (jix.isfinite, np.isfinite), (jix.isinf, np.isinf)]:
        result = op(za)
        assert result.dtype == np.bool_
        np.testing.assert_array_equal(result.numpy(), np_op(np_a))
    assert not jix.isnan(5).numpy()
