macro_rules! define_op1_desc {
    (
        $CoreOp:ident,
        [$($ty:ty),*],
        $cast_kind:ident
    ) => {
        [$(crate::ops::common::define_op1_desc!(@one $CoreOp, $ty, $cast_kind)),*]
    };
    (@one $CoreOp:ident, $ty:ty, $cast_kind:ident) => {
        crate::ops::common::OpFnDescriptor::new1::<$ty>(crate::ops::common::CastKind::$cast_kind, |[a], _args: ()| {
            let a = crate::ops::common::input_into_typed::<$ty>(a);
            jix_core::ops::$CoreOp::new_array(a).map(crate::util::IntoAnyDyn::into_any_dyn)
        })
    };

    (
        $CoreOp:ident,
        extra_args = $extra_args_struct:ident as $args:ident $extra_args_group:tt,
        [$($ty:ty),*],
        $cast_kind:ident
    ) => {
        [$(
            crate::ops::common::define_op1_desc!(
                @inner_with_extra_args
                $CoreOp,
                extra_args = $extra_args_struct as $args $extra_args_group,
                $ty,
                $cast_kind
            ),
        )*]
    };
    (
        @inner_with_extra_args
        $CoreOp:ident,
        extra_args = $extra_args_struct:ident as $args:ident { $($accessor:expr),* $(,)? },
        $ty:ty,
        $cast_kind:ident
    ) => {
        crate::ops::common::OpFnDescriptor::<1, $extra_args_struct>::new1::<$ty>(crate::ops::common::CastKind::$cast_kind, |[a], $args| {
            let a = crate::ops::common::input_into_typed::<$ty>(a);
            jix_core::ops::$CoreOp::new_array(a, $($accessor),*)
                .map(crate::util::IntoAnyDyn::into_any_dyn)
        })
    };
}

macro_rules! define_op1_table {
    (
        $name:ident,
        $CoreOp:ident,
        dispatch = { $($dispatch:tt)* }
    ) => {{
        static DISPATCH_TABLE: crate::ops::common::OpDescriptor<1, ()> =
            crate::ops::common::OpDescriptor::new(
                stringify!($name),
                &crate::ops::common::define_op1_desc!(
                    $CoreOp,
                    $($dispatch)*
                ),
            );
        &DISPATCH_TABLE
    }};
}

macro_rules! define_op1 {
    (
        $(#[$meta:meta])* $name:ident,
        $CoreOp:ident,
        dispatch = { $($dispatch:tt)* }
    ) => {
        $(#[$meta])*
        #[pyo3::pyfunction]
        pub fn $name<'py>(
            array: &pyo3::Bound<'py, pyo3::PyAny>,
        ) -> pyo3::PyResult<crate::PyArray> {
            let array = crate::ops::common::Operand::from_any(array)?;

            let dispatch_table = crate::ops::common::define_op1_table!(
                $name,
                $CoreOp,
                dispatch = { $($dispatch)* }
            );
            let res = dispatch_table.dispatch1(array)?;

            Ok(crate::PyArray::from_core(res))
        }
    };
}

macro_rules! define_op2_desc {
    (
        $CoreOp:ident,
        [$($items:tt)*],
        ($a_cast:ident, $b_cast:ident)
    ) => {
        crate::ops::common::define_op2_desc!(@acc $CoreOp, $a_cast, $b_cast, [], $($items)*)
    };
    (
        $CoreOp:ident,
        [$($items:tt)*],
        $cast_kind:ident
    ) => {
        crate::ops::common::define_op2_desc!($CoreOp, [$($items)*], ($cast_kind, $cast_kind))
    };

    (
        @acc $CoreOp:ident, $a_cast:ident, $b_cast:ident, [$($done:expr,)*],
        ($a_ty:ty, $b_ty:ty) $(, $($rest:tt)*)?
    ) => {
        crate::ops::common::define_op2_desc!(
            @acc $CoreOp, $a_cast, $b_cast,
            [$($done,)* crate::ops::common::define_op2_desc!(@desc $CoreOp, $a_ty, $b_ty, $a_cast, $b_cast),],
            $($($rest)*)?
        )
    };
    (
        @acc $CoreOp:ident, $a_cast:ident, $b_cast:ident, [$($done:expr,)*],
        $ty:ty $(, $($rest:tt)*)?
    ) => {
        crate::ops::common::define_op2_desc!(
            @acc $CoreOp, $a_cast, $b_cast,
            [$($done,)* crate::ops::common::define_op2_desc!(@desc $CoreOp, $ty, $ty, $a_cast, $b_cast),],
            $($($rest)*)?
        )
    };
    (@acc $CoreOp:ident, $a_cast:ident, $b_cast:ident, [$($done:expr,)*], $(,)?) => {
        [$($done),*]
    };

    (@desc $CoreOp:ident, $a_ty:ty, $b_ty:ty, $a_cast:ident, $b_cast:ident) => {
        crate::ops::common::OpFnDescriptor::new2::<$a_ty, $b_ty>(
            [crate::ops::common::CastKind::$a_cast, crate::ops::common::CastKind::$b_cast],
            |inputs, _args: ()| {
                let (a, b) = crate::ops::common::inputs2_into_typed::<$a_ty, $b_ty>(inputs);
                jix_core::ops::$CoreOp::new_array(a, b)
                    .map(crate::util::IntoAnyDyn::into_any_dyn)
            },
        )
    };
}

macro_rules! define_op2_table {
    (
        $name:ident,
        $CoreOp:ident,
        dispatch = { $($dispatch:tt)* }
        $(, $option:ident = $option_val:expr)*
    ) => {{
        static DISPATCH_TABLE: crate::ops::common::OpDescriptor<2, ()> =
            crate::ops::common::OpDescriptor::new(
                stringify!($name),
                &crate::ops::common::define_op2_desc!(
                    $CoreOp,
                    $($dispatch)*
                ),
            )
            $(.$option($option_val))*;
        &DISPATCH_TABLE
    }};
}

macro_rules! define_op2 {
    (
        $(#[$meta:meta])* $name:ident,
        $CoreOp:ident,
        dispatch = { $($dispatch:tt)* }
        $(, $option:ident = $option_val:expr)*
    ) => {
        $(#[$meta])*
        #[pyo3::pyfunction]
        pub fn $name<'py>(
            a: &pyo3::Bound<'py, pyo3::PyAny>,
            b: &pyo3::Bound<'py, pyo3::PyAny>,
        ) -> pyo3::PyResult<crate::PyArray> {
            let a = crate::ops::common::Operand::from_any(a)?;
            let b = crate::ops::common::Operand::from_any(b)?;
            let [a, b] = crate::ops::common::broadcast_operands([a, b])?;

            let dispatch_table = crate::ops::common::define_op2_table!(
                $name,
                $CoreOp,
                dispatch = { $($dispatch)* }
                $(, $option = $option_val)*
            );
            let res = dispatch_table.dispatch2(a, b)?;

            Ok(crate::PyArray::from_core(res))
        }
    };
}

pub(crate) use {
    define_op1, define_op1_desc, define_op1_table, define_op2, define_op2_desc, define_op2_table,
};
