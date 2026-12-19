use crate::ops::elementwise::op1::{define_array_op1_method, define_op1};
use crate::ops::prelude::*;

pub(crate) mod traits {
    #[cfg(feature = "num-complex")]
    use crate::scalar::Complex;
    #[allow(unused_imports)]
    use crate::scalar::bool8;
    #[cfg(feature = "half")]
    use crate::scalar::f16;
    use crate::scalar::traits_util::{define_scalar_op1_trait, impl_scalar_op1};

    /// Define the float classification scalar trait `$Trait` as `f32`'s `$f`.
    macro_rules! classify_op1 {
        (
            $(#[$trait_meta:meta])* $Trait:ident,
            $(#[$fn_meta:meta])* $f:ident,
            $f_bulk:ident
        ) => {
            define_scalar_op1_trait!(
                $(#[$trait_meta])* $Trait,
                $(#[$fn_meta])* $f,
                bulk_fn: $f_bulk,
            );
            impl_scalar_op1!(
                impl $Trait for [f32, f64] {
                    type Output = bool8;
                    fn $f = |x| x.$f(),
                    fn $f_bulk = |x| x.$f(),
                }
            );
            #[cfg(feature = "half")]
            impl_scalar_op1!(
                impl $Trait for [f16] {
                    type Output = bool8;
                    fn $f = |x| x.$f().into(),
                }
            );
        };
    }
    classify_op1!(
        /// NaN test operation, as [`f32::is_nan`]. The output dtype is `bool8`.
        IsNan,
        /// Test whether the value is `NaN` (not a number).
        is_nan,
        is_nan_bulk
    );
    classify_op1!(
        /// Finiteness test operation, as [`f32::is_finite`]: `false` for `+/-inf` and `NaN`. The
        /// output dtype is `bool8`.
        IsFinite,
        /// Test whether the value is finite (not `+/-inf` and not `NaN`).
        is_finite,
        is_finite_bulk
    );
    classify_op1!(
        /// Infinity test operation, as [`f32::is_infinite`]: `true` only for `+inf` and `-inf`. The
        /// output dtype is `bool8`.
        IsInfinite,
        /// Test whether the value is infinite (`+inf` or `-inf`).
        is_infinite,
        is_infinite_bulk
    );

    // As numpy: NaN or infinite if either part is
    #[cfg(feature = "num-complex")]
    impl_scalar_op1!(
        impl IsNan for [Complex<f32>, Complex<f64>] {
            type Output = bool8;
            fn is_nan = |x| (x.re.is_nan() || x.im.is_nan()).into(),
        }
    );
    #[cfg(feature = "num-complex")]
    impl_scalar_op1!(
        impl IsFinite for [Complex<f32>, Complex<f64>] {
            type Output = bool8;
            fn is_finite = |x| (x.re.is_finite() && x.im.is_finite()).into(),
        }
    );
    #[cfg(feature = "num-complex")]
    impl_scalar_op1!(
        impl IsInfinite for [Complex<f32>, Complex<f64>] {
            type Output = bool8;
            fn is_infinite = |x| (x.re.is_infinite() || x.im.is_infinite()).into(),
        }
    );
}

define_op1!(
    /// Tests whether each element is `NaN` (not a number).
    ///
    /// See [`jix::scalar::IsNan`](crate::scalar::IsNan) scalar trait for the per-element semantics.
    ///
    /// The result is a lazy view.
    ///
    /// This struct is the bare storage implementation, the operation is also available as
    /// [`Array::is_nan()`](crate::Array::is_nan).
    ///
    /// # Examples
    /// ```
    /// use jix::scalar::bool8;
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![f32::NAN, 1.0f32, f32::INFINITY, -1.0f32])?;
    /// let result = a.is_nan().to_ndarray()?;
    /// assert_eq!(result, array![bool8::TRUE, bool8::FALSE, bool8::FALSE, bool8::FALSE]);
    ///
    /// // Shape is preserved for 2-D input.
    /// let b = Array::compact_ndarray(&array![[f32::NAN, 1.0f32], [2.0f32, f32::NAN]])?;
    /// let result = b.is_nan().to_ndarray()?;
    /// assert_eq!(result, array![[bool8::TRUE, bool8::FALSE], [bool8::FALSE, bool8::TRUE]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    IsNan,
    IsNanKernel,
    crate::scalar::IsNan::is_nan,
    simd: is_nan_bulk,
);
define_op1!(
    /// Tests whether each element is finite (not `+/-inf` and not `NaN`).
    ///
    /// See [`jix::scalar::IsFinite`](crate::scalar::IsFinite) scalar trait for the
    /// per-element semantics.
    ///
    /// The result is a lazy view.
    ///
    /// This struct is the bare storage implementation, the operation is also available as
    /// [`Array::is_finite()`](crate::Array::is_finite).
    ///
    /// # Examples
    /// ```
    /// use jix::scalar::bool8;
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let a =
    ///     Array::compact_ndarray(&array![1.0f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY])?;
    /// let result = a.is_finite().to_ndarray()?;
    /// assert_eq!(result, array![bool8::TRUE, bool8::FALSE, bool8::FALSE, bool8::FALSE]);
    ///
    /// // Shape is preserved for 2-D input.
    /// let b = Array::compact_ndarray(&array![[1.0f32, f32::INFINITY], [f32::NAN, -2.0f32]])?;
    /// let result = b.is_finite().to_ndarray()?;
    /// assert_eq!(result, array![[bool8::TRUE, bool8::FALSE], [bool8::FALSE, bool8::TRUE]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    IsFinite,
    IsFiniteKernel,
    crate::scalar::IsFinite::is_finite,
    simd: is_finite_bulk,
);
define_op1!(
    /// Tests whether each element is infinite (`+inf` or `-inf`).
    ///
    /// See [`jix::scalar::IsInfinite`](crate::scalar::IsInfinite) scalar trait for the
    /// per-element semantics.
    ///
    /// The result is a lazy view.
    ///
    /// This struct is the bare storage implementation, the operation is also available as
    /// [`Array::is_infinite()`](crate::Array::is_infinite).
    ///
    /// # Examples
    /// ```
    /// use jix::scalar::bool8;
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let a =
    ///     Array::compact_ndarray(&array![f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0f32])?;
    /// let result = a.is_infinite().to_ndarray()?;
    /// assert_eq!(result, array![bool8::TRUE, bool8::TRUE, bool8::FALSE, bool8::FALSE]);
    ///
    /// // Shape is preserved for 2-D input.
    /// let b =
    ///     Array::compact_ndarray(&array![[f32::INFINITY, 0.0f32], [-1.0f32, f32::NEG_INFINITY]])?;
    /// let result = b.is_infinite().to_ndarray()?;
    /// assert_eq!(result, array![[bool8::TRUE, bool8::FALSE], [bool8::FALSE, bool8::TRUE]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    IsInfinite,
    IsInfiniteKernel,
    crate::scalar::IsInfinite::is_infinite,
    simd: is_infinite_bulk,
);

impl<S: StorageBase> Array<S> {
    define_array_op1_method!(is_nan: IsNan, crate::scalar::IsNan);
    define_array_op1_method!(is_finite: IsFinite, crate::scalar::IsFinite);
    define_array_op1_method!(is_infinite: IsInfinite, crate::scalar::IsInfinite);
}

#[cfg(test)]
mod tests {
    use crate::ops::elementwise::op1::tests::test_op1;
    use crate::scalar::bool8;

    /// The `apply_bulk` of the kernels of this module against their scalar semantics, on every
    /// SIMD level of the CPU, over edge cases.
    #[test]
    fn simd_bodies_all_levels() {
        use fearless_simd::Simd;

        use super::{IsFiniteKernel, IsInfiniteKernel, IsNanKernel};
        use crate::ops::elementwise::op1::Op1Kernel;
        use crate::util::{SimdTestValues, assert_same_elements, for_each_simd_level};

        fn check<S: Simd>(simd: S) {
            macro_rules! case {
                ($kernel:ident, $T:ty, $f:expr) => {
                    let xs = <$T>::simd_test_values(0);
                    let what = concat!(stringify!($kernel), " ", stringify!($T));
                    assert_same_elements(
                        $kernel.apply_bulk(xs, &mut Default::default(), simd),
                        |i| bool8::from($f(xs[i])),
                        what,
                    );
                };
            }
            simd.vectorize(|| {
                case!(IsNanKernel, f32, f32::is_nan);
                case!(IsNanKernel, f64, f64::is_nan);
                case!(IsFiniteKernel, f32, f32::is_finite);
                case!(IsFiniteKernel, f64, f64::is_finite);
                case!(IsInfiniteKernel, f32, f32::is_infinite);
                case!(IsInfiniteKernel, f64, f64::is_infinite);
            });
        }
        for_each_simd_level!(check);
    }
    #[cfg(feature = "half")]
    use crate::scalar::f16;

    // full domain is valid; output is bool so NaN inputs produce well-defined bool results
    test_op1!(
        is_nan,
        |a| bool8::from(a.is_nan()),
        [f32, f64],
        maybe_non_finite_strategy,
        #[cfg(feature = "half")]
        [f16]
    );

    #[test]
    fn is_finite_concrete() {
        use crate::Array;
        // Edge inputs: NaN, +inf, -inf, 0.0, 1.0 - only 0.0 and 1.0 are finite.
        let nd = ndarray::array![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 1.0];
        let za = Array::compact_ndarray(&nd).unwrap();
        let expected = nd.mapv(|a: f32| bool8::from(a.is_finite()));
        crate::util::assert_array_matches(&za.view().is_finite(), &expected);

        let nd64 = ndarray::array![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, 1.0];
        let za64 = Array::compact_ndarray(&nd64).unwrap();
        let expected64 = nd64.mapv(|a: f64| bool8::from(a.is_finite()));
        crate::util::assert_array_matches(&za64.view().is_finite(), &expected64);

        #[cfg(feature = "half")]
        {
            let ndh = ndarray::array![
                f16::NAN,
                f16::INFINITY,
                f16::NEG_INFINITY,
                f16::from_f32(0.0),
                f16::from_f32(1.0)
            ];
            let zah = Array::compact_ndarray(&ndh).unwrap();
            let expectedh = ndh.mapv(|a: f16| bool8::from(a.is_finite()));
            crate::util::assert_array_matches(&zah.view().is_finite(), &expectedh);
        }
    }

    #[test]
    fn is_infinite_concrete() {
        use crate::Array;
        // Edge inputs: NaN, +inf, -inf, 0.0, 1.0 - only +inf/-inf are infinite.
        let nd = ndarray::array![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 1.0];
        let za = Array::compact_ndarray(&nd).unwrap();
        let expected = nd.mapv(|a: f32| bool8::from(a.is_infinite()));
        crate::util::assert_array_matches(&za.view().is_infinite(), &expected);

        let nd64 = ndarray::array![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, 1.0];
        let za64 = Array::compact_ndarray(&nd64).unwrap();
        let expected64 = nd64.mapv(|a: f64| bool8::from(a.is_infinite()));
        crate::util::assert_array_matches(&za64.view().is_infinite(), &expected64);

        #[cfg(feature = "half")]
        {
            let ndh = ndarray::array![
                f16::NAN,
                f16::INFINITY,
                f16::NEG_INFINITY,
                f16::from_f32(0.0),
                f16::from_f32(1.0)
            ];
            let zah = Array::compact_ndarray(&ndh).unwrap();
            let expectedh = ndh.mapv(|a: f16| bool8::from(a.is_infinite()));
            crate::util::assert_array_matches(&zah.view().is_infinite(), &expectedh);
        }
    }

    #[cfg(feature = "num-complex")]
    #[test]
    fn complex_concrete() {
        use crate::Array;
        use crate::scalar::Complex;
        let (nan, inf) = (f64::NAN, f64::INFINITY);
        let nd = ndarray::array![
            Complex::new(1.0, 2.0),
            Complex::new(nan, 0.0),
            Complex::new(0.0, -inf),
            Complex::new(inf, nan)
        ];
        let za = Array::compact_ndarray(&nd).unwrap();
        let expected = |v: [bool; 4]| ndarray::Array1::from_iter(v.map(bool8::from));
        assert_eq!(
            za.view().is_nan().to_ndarray().unwrap(),
            expected([false, true, false, true])
        );
        assert_eq!(
            za.view().is_finite().to_ndarray().unwrap(),
            expected([true, false, false, false])
        );
        assert_eq!(
            za.view().is_infinite().to_ndarray().unwrap(),
            expected([false, false, true, true])
        );
        let za32 = za.cast::<Complex<f32>>();
        assert_eq!(
            za32.is_infinite().to_ndarray().unwrap(),
            expected([false, false, true, true])
        );
    }
}
