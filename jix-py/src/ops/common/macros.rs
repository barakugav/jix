macro_rules! dispatch_entries1 {
    (
        $CoreOp:ident,
        [$($T:ty),*],
        $CastKind:ident
    ) => {
        [$(crate::ops::common::dispatch_entries1!(@entry $CoreOp, $T, $CastKind)),*]
    };
    (@entry $CoreOp:ident, $T:ty, $CastKind:ident) => {
        crate::ops::common::OpFnDescriptor::new1::<$T>(crate::ops::common::CastKind::$CastKind, |[a], _args: ()| {
            let a = crate::ops::common::input_into_typed::<$T>(a);
            jix_core::ops::$CoreOp::new_array(a).map(crate::util::IntoAnyDyn::into_any_dyn)
        })
    };

    (
        $CoreOp:ident,
        extra_args = $extra_args_struct:ident as $args:ident $extra_args_group:tt,
        [$($T:ty),*],
        $CastKind:ident
    ) => {
        [$(
            crate::ops::common::dispatch_entries1!(
                @inner_with_extra_args
                $CoreOp,
                extra_args = $extra_args_struct as $args $extra_args_group,
                $T,
                $CastKind
            ),
        )*]
    };
    (
        @inner_with_extra_args
        $CoreOp:ident,
        extra_args = $extra_args_struct:ident as $args:ident { $($accessor:expr),* $(,)? },
        $T:ty,
        $CastKind:ident
    ) => {
        crate::ops::common::OpFnDescriptor::<1, $extra_args_struct>::new1::<$T>(crate::ops::common::CastKind::$CastKind, |[a], $args| {
            let a = crate::ops::common::input_into_typed::<$T>(a);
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
                &crate::ops::common::dispatch_entries1!(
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

macro_rules! dispatch_entries2 {
    (
        $CoreOp:ident,
        [$($items:tt)*],
        ($ACast:ident, $BCast:ident)
    ) => {
        crate::ops::common::dispatch_entries2!(@acc $CoreOp, $ACast, $BCast, [], $($items)*)
    };
    (
        $CoreOp:ident,
        [$($items:tt)*],
        $CastKind:ident
    ) => {
        crate::ops::common::dispatch_entries2!($CoreOp, [$($items)*], ($CastKind, $CastKind))
    };

    (
        @acc $CoreOp:ident, $ACast:ident, $BCast:ident, [$($done:expr,)*],
        ($A:ty, $B:ty) $(, $($rest:tt)*)?
    ) => {
        crate::ops::common::dispatch_entries2!(
            @acc $CoreOp, $ACast, $BCast,
            [$($done,)* crate::ops::common::dispatch_entries2!(@desc $CoreOp, $A, $B, $ACast, $BCast),],
            $($($rest)*)?
        )
    };
    (
        @acc $CoreOp:ident, $ACast:ident, $BCast:ident, [$($done:expr,)*],
        $T:ty $(, $($rest:tt)*)?
    ) => {
        crate::ops::common::dispatch_entries2!(
            @acc $CoreOp, $ACast, $BCast,
            [$($done,)* crate::ops::common::dispatch_entries2!(@desc $CoreOp, $T, $T, $ACast, $BCast),],
            $($($rest)*)?
        )
    };
    (@acc $CoreOp:ident, $ACast:ident, $BCast:ident, [$($done:expr,)*], $(,)?) => {
        [$($done),*]
    };

    (@desc $CoreOp:ident, $A:ty, $B:ty, $ACast:ident, $BCast:ident) => {
        crate::ops::common::OpFnDescriptor::new2::<$A, $B>(
            [crate::ops::common::CastKind::$ACast, crate::ops::common::CastKind::$BCast],
            |inputs, _args: ()| {
                let (a, b) = crate::ops::common::inputs2_into_typed::<$A, $B>(inputs);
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
                &crate::ops::common::dispatch_entries2!(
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
    define_op1, define_op1_table, define_op2, define_op2_table, dispatch_entries1,
    dispatch_entries2,
};
