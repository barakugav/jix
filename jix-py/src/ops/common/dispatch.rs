use std::borrow::Cow;

use jix_core::ArrayAny;
use jix_core::dtype::{Dtyped, ScalarKind};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::ops::common::{
    CastKind, Operand, Precision, Rank, Scalar, cast_python_scalars_to_default_precision,
    has_float16_input,
};
use crate::type_hint::ItemOrTuple;
use crate::util::{Func, IntoPyResult, IterExt};

/// Runtime dtype-dispatch table for an op with `IN_N` array inputs.
///
/// Holds one [`OpFnDescriptor`] per supported (typed) implementation. At call time
/// [`dispatch_args`](Self::dispatch_args) walks `fns` in order and picks the first whose input
/// dtypes are reachable from the operands' dtypes under each descriptor's [`CastKind`], casting
/// the operands to that descriptor's dtypes before invoking it. Order therefore matters: list
/// exact/narrower dtypes before wider cast targets. Raises `TypeError` if none match.
pub(crate) struct OpDescriptor<const IN_N: usize, ExtraArgs> {
    name: &'static str,
    fns: Vec<OpFnDescriptor<IN_N, ExtraArgs>>,

    cast_untyped_float_to_f64: bool,
}
pub(crate) struct OpFnDescriptor<const IN_N: usize, ExtraArgs> {
    f: Box<
        dyn Func<([ArrayAny; IN_N], ExtraArgs), Output = Result<ArrayAny, jix_core::Error>>
            + Send
            + Sync,
    >,
    input_desc: [OpFnInputDescriptor; IN_N],
}
pub(crate) struct OpFnInputDescriptor {
    dtype: ScalarKind,
    allowed_cast: CastKind,
}
impl OpFnInputDescriptor {
    pub(crate) fn new<T: Dtyped>(allowed_cast: CastKind) -> Self {
        Self {
            dtype: const { const { &T::DTYPE }.try_to_scalar().unwrap() },
            allowed_cast,
        }
    }
}

impl<const IN_N: usize, ExtraArgs> OpDescriptor<IN_N, ExtraArgs> {
    pub(crate) fn new(name: &'static str, fns: Vec<OpFnDescriptor<IN_N, ExtraArgs>>) -> Self {
        Self {
            name,
            fns,
            cast_untyped_float_to_f64: false,
        }
    }

    pub(crate) fn cast_untyped_float_to_f64(mut self, flag: bool) -> Self {
        self.cast_untyped_float_to_f64 = flag;
        self
    }
}

// impl<const IN_N: usize> OpFnDescriptor<IN_N, ()> {
//     fn new(
//         input_desc: [OpFnInputDescriptor; IN_N],
//         f: impl Fn([ArrayAny; IN_N]) -> PyResult<ArrayAny> + Send + Sync + 'static,
//     ) -> Self {
//         Self::new_args(input_desc, move |inputs, _| f(inputs))
//     }
// }
impl<const IN_N: usize, ExtraArgs> OpFnDescriptor<IN_N, ExtraArgs> {
    fn new_args(
        input_desc: [OpFnInputDescriptor; IN_N],
        f: impl Fn([ArrayAny; IN_N], ExtraArgs) -> Result<ArrayAny, jix_core::Error>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            input_desc,
            f: Box::new(move |(inputs, extra_args)| f(inputs, extra_args)),
        }
    }
}
impl<ExtraArgs> OpFnDescriptor<1, ExtraArgs> {
    pub(crate) fn new1_args<T>(
        allowed_cast: CastKind,
        f: impl Fn(ArrayAny<T>, ExtraArgs) -> Result<ArrayAny, jix_core::Error> + Send + Sync + 'static,
    ) -> Self
    where
        T: Dtyped,
    {
        let input_desc = [OpFnInputDescriptor::new::<T>(allowed_cast)];

        Self::new_args(input_desc, move |inputs, extra_args| {
            let [input] = inputs;
            let input = input_into_typed(input);
            f(input, extra_args)
        })
    }
}
impl OpFnDescriptor<1, ()> {
    pub(crate) fn new1<T>(
        allowed_cast: CastKind,
        f: impl Fn(ArrayAny<T>) -> Result<ArrayAny, jix_core::Error> + Send + Sync + 'static,
    ) -> Self
    where
        T: Dtyped,
    {
        Self::new1_args(allowed_cast, move |input, ()| f(input))
    }
}
impl OpFnDescriptor<2, ()> {
    pub(crate) fn new2<T1, T2>(
        allowed_cast: impl Into<ItemOrTuple<CastKind>>,
        f: impl Fn(ArrayAny<T1>, ArrayAny<T2>) -> Result<ArrayAny, jix_core::Error>
        + Send
        + Sync
        + 'static,
    ) -> Self
    where
        T1: Dtyped,
        T2: Dtyped,
    {
        let f = move |inputs: [ArrayAny; 2]| {
            let [input1, input2] = inputs;
            let (input1, input2) = inputs2_into_typed::<T1, T2>(input1, input2);
            f(input1, input2)
        };

        let allowed_cast = match allowed_cast.into() {
            ItemOrTuple::Item(cast) => [cast; 2],
            ItemOrTuple::Sequence(items) => items.try_into().unwrap(),
        };
        let [allowed_cast1, allowed_cast2] = allowed_cast;
        let input_desc = [
            OpFnInputDescriptor::new::<T1>(allowed_cast1),
            OpFnInputDescriptor::new::<T2>(allowed_cast2),
        ];

        Self::new_args(input_desc, move |inputs, _| f(inputs))
    }
}
impl OpFnDescriptor<3, ()> {
    pub(crate) fn new3<T>(
        allowed_cast: CastKind,
        f: impl Fn(ArrayAny<T>, ArrayAny<T>, ArrayAny<T>) -> Result<ArrayAny, jix_core::Error>
        + Send
        + Sync
        + 'static,
    ) -> Self
    where
        T: Dtyped,
    {
        let input_desc = [(); 3].map(|()| OpFnInputDescriptor::new::<T>(allowed_cast));
        Self::new_args(input_desc, move |inputs, ()| {
            let [a, b, c] = inputs_into_typed(inputs);
            f(a, b, c)
        })
    }
}
impl<ExtraArgs> OpFnDescriptor<2, ExtraArgs> {
    /// Like [`new2`](OpFnDescriptor::new2) but passes `extra_args` through to the closure.
    /// Both inputs must have the same dtype `T`.
    pub(crate) fn new2_args<T>(
        allowed_cast: CastKind,
        f: impl Fn(ArrayAny<T>, ArrayAny<T>, ExtraArgs) -> Result<ArrayAny, jix_core::Error>
        + Send
        + Sync
        + 'static,
    ) -> Self
    where
        T: Dtyped,
    {
        let input_desc = [
            OpFnInputDescriptor::new::<T>(allowed_cast),
            OpFnInputDescriptor::new::<T>(allowed_cast),
        ];
        Self::new_args(input_desc, move |inputs, extra_args| {
            let [input1, input2] = inputs_into_typed(inputs);
            f(input1, input2, extra_args)
        })
    }
}

impl<const IN_N: usize, ExtraArgs> OpDescriptor<IN_N, ExtraArgs> {
    #[inline(never)]
    pub(crate) fn dispatch_args(
        &self,
        inputs: [Operand; IN_N],
        extra_args: ExtraArgs,
    ) -> PyResult<ArrayAny> {
        let in_dtypes = inputs.each_ref().map(|input| input.rank_precision());
        let in_dtypes = in_dtypes
            .map(|x| x.ok_or(()))
            .into_iter()
            .try_collect_array::<_, _, IN_N>()
            .ok()
            .flatten();

        if let Some(mut in_dtypes) = in_dtypes {
            cast_python_scalars_to_default_precision(&mut in_dtypes);
            let typed_float = in_dtypes.iter().any(|(rank, precision)| {
                matches!(rank, Rank::Float | Rank::Complex) && precision.is_some()
            });
            if self.cast_untyped_float_to_f64 && !typed_float {
                for (rank, precision) in &mut in_dtypes {
                    if matches!(rank, Rank::Float | Rank::Complex) && precision.is_none() {
                        *precision = Some(Precision::P8);
                    }
                }
            }
            let has_float16_input = has_float16_input(&in_dtypes);

            for op_fn in &self.fns {
                if !has_float16_input {
                    // if none of the inputs is f16, never dispatch a function that requires f16
                    let has_f16_desc = op_fn
                        .input_desc
                        .iter()
                        .any(|input_desc| input_desc.dtype == ScalarKind::F16);
                    if has_f16_desc {
                        continue;
                    }
                }

                let dtypes_supported = in_dtypes.iter().zip(op_fn.input_desc.iter()).all(
                    |(input_dtype, input_desc)| {
                        input_desc
                            .allowed_cast
                            .is_cast_allowed(*input_dtype, input_desc.dtype)
                    },
                );
                if !dtypes_supported {
                    continue;
                }

                let inputs: [ArrayAny; IN_N] = inputs
                    .into_iter()
                    .zip(op_fn.input_desc.iter())
                    .map(|(input, input_desc)| input.cast(input_desc.dtype)?.into_array())
                    .try_collect_array()?
                    .unwrap();

                return op_fn.f.call((inputs, extra_args)).into_py_result();
            }
        }

        Err(unsupported_dtype_error(self.name, &inputs))
    }
}

#[cold]
#[inline(never)]
pub(crate) fn unsupported_dtype_error(name: &str, inputs: &[Operand]) -> PyErr {
    let ops_types = inputs
        .iter()
        .map(|dtype| match dtype {
            Operand::PyArray(array) => Cow::Owned(format!("{}", array.get().arr.dtype())),
            Operand::Array(array) => Cow::Owned(format!("{}", array.dtype())),
            Operand::Scalar {
                value,
                shape: _,
                precision,
            } => Cow::Borrowed(match (value, precision) {
                (Scalar::Bool(_), _) => "bool",
                (Scalar::UInt(_), None) => "uint",
                (Scalar::UInt(_), Some(Precision::P1)) => "u8",
                (Scalar::UInt(_), Some(Precision::P2)) => "u16",
                (Scalar::UInt(_), Some(Precision::P4)) => "u32",
                (Scalar::UInt(_), Some(Precision::P8)) => "u64",
                (Scalar::Int(_), None) => "int",
                (Scalar::Int(_), Some(Precision::P1)) => "i8",
                (Scalar::Int(_), Some(Precision::P2)) => "i16",
                (Scalar::Int(_), Some(Precision::P4)) => "i32",
                (Scalar::Int(_), Some(Precision::P8)) => "i64",
                (Scalar::Float(_), None) => "float",
                (Scalar::Float(_), Some(Precision::P2)) => "f16",
                (Scalar::Float(_), Some(Precision::P4)) => "f32",
                (Scalar::Float(_), Some(Precision::P8)) => "f64",
                (Scalar::Float(_), Some(_)) => "float<?>",
                (Scalar::Complex(_), None) => "Complex",
                (Scalar::Complex(_), Some(Precision::P4)) => "Complex<f32>",
                (Scalar::Complex(_), Some(Precision::P8)) => "Complex<f64>",
                (Scalar::Complex(_), Some(_)) => "Complex<?>",
            }),
        })
        .collect::<Vec<_>>();
    let ops_types_str = ops_types.join(", ");
    PyTypeError::new_err(format!(
        "Op '{name}' does not support operands with dtypes [{ops_types_str}]"
    ))
}
impl<const IN_N: usize> OpDescriptor<IN_N, ()> {
    fn dispatch(&self, inputs: [Operand; IN_N]) -> PyResult<ArrayAny> {
        Self::dispatch_args(self, inputs, ())
    }
}
impl OpDescriptor<1, ()> {
    pub(crate) fn dispatch1(&self, array: Operand) -> PyResult<ArrayAny> {
        Self::dispatch(self, [array])
    }
}
impl OpDescriptor<2, ()> {
    pub(crate) fn dispatch2(&self, a: Operand, b: Operand) -> PyResult<ArrayAny> {
        Self::dispatch(self, [a, b])
    }
}
impl OpDescriptor<3, ()> {
    pub(crate) fn dispatch3(&self, a: Operand, b: Operand, c: Operand) -> PyResult<ArrayAny> {
        Self::dispatch(self, [a, b, c])
    }
}

#[inline(never)]
fn input_into_typed<T: Dtyped>(input1: ArrayAny) -> ArrayAny<T> {
    input1.into_typed::<T>().unwrap()
}
#[inline(never)]
fn inputs2_into_typed<T1: Dtyped, T2: Dtyped>(
    input1: ArrayAny,
    input2: ArrayAny,
) -> (ArrayAny<T1>, ArrayAny<T2>) {
    (
        input_into_typed::<T1>(input1),
        input_into_typed::<T2>(input2),
    )
}
#[inline(never)]
fn inputs_into_typed<T: Dtyped, const N: usize>(inputs: [ArrayAny; N]) -> [ArrayAny<T>; N] {
    inputs.map(|input| input_into_typed::<T>(input))
}
