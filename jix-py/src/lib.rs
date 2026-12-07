#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
//
#![doc = include_str!("../docs/module.md")]
//!
//! # Acknowledgements
//!
//! This project would not exist without the work of several upstream authors and communities.
//! Specifically, this project was greatly inspired by the
//! [C-Blosc2](https://github.com/Blosc/c-blosc2) library. This crate can almost be seen as a port
//! of ideas and natural Rust evolution of C-Blosc2. See the `THANKS.md` at the repository root for
//! a more complete list of contributors and inspirations, and the `NOTICE` file for full
//! attribution and license text.

use pyo3::prelude::*;

mod archive;
mod array;
mod dtype;
mod misc;
mod ops;
mod pickle;
mod type_hint;
mod util;

pub use archive::ArchiveValidation;
pub use ops::RoundingMode;
pub use type_hint::*;

#[doc = include_str!("../docs/module.md")]
#[pymodule]
mod jix {
    /// The version of the jix library.
    #[allow(non_upper_case_globals)]
    #[pymodule_export]
    pub const __version__: &str = env!("CARGO_PKG_VERSION");

    /// The build profile of the jix library (e.g., "debug" or "release").
    #[allow(non_upper_case_globals)]
    #[pymodule_export]
    pub const _build_profile: &str = env!("BUILD_PROFILE");

    #[pymodule_export]
    pub use crate::array::PyArray;

    #[pymodule_export]
    pub use crate::array::compact;

    #[pymodule_export]
    pub use crate::archive::{read_array, write_array};

    #[pymodule_export]
    pub use crate::pickle::_unpickle_array;

    #[pymodule_export]
    pub use crate::ops::{asarray, cast};

    #[pymodule_export]
    pub use crate::ops::{add, divide, multiply, power, remainder, subtract};

    #[pymodule_export]
    pub use crate::ops::{
        bitwise_and, bitwise_left_shift, bitwise_not, bitwise_or, bitwise_right_shift,
        bitwise_rotate_left, bitwise_rotate_right, bitwise_xor, byteswap, count_ones, count_zeros,
        leading_zeros, logical_and, logical_not, logical_or, logical_xor, reverse_bits,
        trailing_zeros,
    };

    #[pymodule_export]
    pub use crate::ops::r#where;

    #[pymodule_export]
    pub use crate::ops::{
        equal, greater, greater_equal, isclose, less, less_equal, maximum, minimum, not_equal,
    };

    #[pymodule_export]
    pub use crate::ops::{
        broadcast, concatenate, flatten, flip, insert_dim, permute_dims, remove_dim, repeat,
        reshape, roll, slice, squeeze, stack, swapdims, tile, unsqueeze,
    };

    #[pymodule_export]
    pub use crate::ops::{
        absolute, acos, asin, atan, ceil, cos, exp, floor, log, negative, round, sign, sin, sqrt,
        square, tan,
    };

    #[pymodule_export]
    pub use crate::ops::{isfinite, isinf, isnan};

    #[pymodule_export]
    pub use crate::ops::{all, any, argmax, argmin, clamp, max, mean, min, product, std, sum, var};

    #[pymodule_export]
    pub use crate::ops::dtype_sub_field;

    #[pymodule_export]
    pub use crate::ops::{imag, real};

    #[pymodule_export]
    pub use crate::misc::shares_storage;
}
pub use crate::jix::*;
