//! Error type for the `jix` crate.

use core::fmt;
use std::borrow::Cow;
use std::ops::Range;

use crate::dtype::Dtype;
use crate::storage::Index;
use crate::util::{Idx, IterExt};
use crate::{Dimension, NDIM_MAX};

mod repr;

use repr::Repr;

/// The single error type of all fallible operations in this crate.
///
/// [`Error::kind`] gives the failure category, for programmatic matching; [`Error::message`] (or
/// the [`Display`](fmt::Display) impl) gives a human-readable description.
///
/// An `Error` is the size of a single pointer (so is a `Result<(), Error>`), and an error whose
/// message is a fixed string known at compile time allocates nothing.
pub struct Error {
    repr: Repr,
}

/// The storage variants of an [`Error`], packed into a single pointer by [`Repr`].
///
/// `C` is how the [`Generic`] variant is held: `Box<Generic>` when owned, `&Generic` or
/// `&mut Generic` when borrowed.
enum ErrorData<C> {
    /// The default: a runtime message, and maybe a source error.
    Generic(C),
    /// A kind and a static message, both known at compile time: no allocation.
    SimpleMessage(&'static SimpleMessage),
}

/// The default, heap-allocated variant of an [`Error`].
struct Generic {
    kind: ErrorKind,
    message: Cow<'static, str>,
    source: Option<Box<dyn std::error::Error + Send + Sync>>,
}

/// An error kind and a static message, stored as a `&'static SimpleMessage` in an [`Error`] so that
/// creating the error allocates nothing. Built at compile time by [`error!`] from a plain literal
/// message.
///
/// The alignment leaves room for the variant tag of [`Repr`] in the low bits of its address.
#[repr(align(4))]
pub(crate) struct SimpleMessage {
    kind: ErrorKind,
    message: &'static str,
}
impl SimpleMessage {
    #[inline]
    pub(crate) const fn new(kind: ErrorKind, message: &'static str) -> Self {
        Self { kind, message }
    }
}

impl Error {
    /// Create a new [`Error`] with the given [`ErrorKind`] and a human-readable `message`.
    pub fn new(kind: ErrorKind, message: impl Into<Cow<'static, str>>) -> Self {
        Self::from_generic(Generic {
            kind,
            message: message.into(),
            source: None,
        })
    }

    fn from_generic(generic: Generic) -> Self {
        Self {
            repr: Repr::new_generic(Box::new(generic)),
        }
    }

    /// Create an [`Error`] from a static message, without allocating. Prefer [`error!`], which
    /// calls this for a plain literal message.
    #[inline]
    pub(crate) const fn from_static_message(message: &'static SimpleMessage) -> Self {
        Self {
            repr: Repr::new_simple_message(message),
        }
    }
}
impl Error {
    /// Get the error kind.
    #[inline]
    pub fn kind(&self) -> ErrorKind {
        match self.repr.data() {
            ErrorData::Generic(generic) => generic.kind,
            ErrorData::SimpleMessage(message) => message.kind,
        }
    }

    /// Get the error message.
    #[inline]
    pub fn message(&self) -> &str {
        match self.repr.data() {
            ErrorData::Generic(generic) => &generic.message,
            ErrorData::SimpleMessage(message) => message.message,
        }
    }

    /// Get the error message for editing, moving a static message to the heap first.
    pub(crate) fn message_mut(&mut self) -> &mut String {
        match self.repr.data() {
            ErrorData::Generic(_) => {}
            ErrorData::SimpleMessage(&SimpleMessage { kind, message }) => {
                *self = Self::new(kind, message);
            }
        }
        match self.repr.data_mut() {
            ErrorData::Generic(generic) => generic.message.to_mut(),
            ErrorData::SimpleMessage(_) => {
                unreachable!("static message was just moved to the heap")
            }
        }
    }

    pub(crate) fn io(err: std::io::Error) -> Self {
        Self::from_generic(Generic {
            kind: ErrorKind::Io,
            message: format!("IO error: {err}").into(),
            source: Some(Box::new(err)),
        })
    }
}

/// The category of an [`Error`], for programmatic matching.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Index out of bounds, slice start > end, nd-index with wrong number of dimensions, etc
    InvalidIndex,
    /// Buffer size is too small for the requested operation
    InvalidBufferSize,
    /// Number of dimensions exceeds max, see [`NDIM_MAX`]
    TooManyDimensions,
    /// Shape operation (e.g. reshape, permute_dims, concatenate) is invalid for the given shape and
    /// arguments
    InvalidShapeOperation,
    /// Unsupported dtype by operation, or incorrect dtype when accessing array data, etc
    UnsupportedDtype,
    /// Invalid argument. Generic error.
    InvalidArgument,

    /// I/O error while reading/writing archive file, or invalid file path, etc
    Io,
    /// Archive file (serialized array) is invalid or corrupted
    /// (e.g. missing required metadata, invalid metadata values, invalid layout, truncated file,
    /// a block that fails to decompress, etc)
    InvalidArchive,
    /// Compression failure, or invalid compression params
    CodecError,
    /// An integer element-wise operation hit a result it can't represent (e.g. division by zero,
    /// or an integer raised to a negative integer power).
    Arithmetic,
}

impl fmt::Debug for Error {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt.debug_struct("Error")
            .field("kind", &self.kind())
            .field("message", &self.message())
            .finish()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.message().fmt(fmt)
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self.repr.data() {
            ErrorData::Generic(generic) => generic.source.as_deref().map(|e| e as _),
            ErrorData::SimpleMessage(_) => None,
        }
    }
}
pub(crate) type Result<T, E = Error> = std::result::Result<T, E>;

/// Create an [`Error`] of kind `$Kind` with a message formatted like [`format!`].
///
/// Literals with braces always go through [`format!`], which handles inline arguments and the
/// `{{` / `}}` escapes. A plain literal message (no arguments, inline or not, and no braces at
/// all) is a fixed string, so it gets a `&'static` [`SimpleMessage`] built at compile time
/// instead, and the error allocates nothing.
macro_rules! error {
    ($Kind:ident, $msg:literal $(,)?) => {
        if const { !crate::error::is_plain_message($msg) } {
            crate::Error::new(crate::error::ErrorKind::$Kind, format!($msg))
        } else {
            crate::Error::from_static_message(const {
                &crate::error::SimpleMessage::new(crate::error::ErrorKind::$Kind, $msg)
            })
        }
    };
    ($Kind:ident, $($arg:tt)*) => {
        crate::Error::new(crate::error::ErrorKind::$Kind, format!($($arg)*))
    };
}
macro_rules! bail {
    ($Kind:ident, $($arg:tt)*) => {
        return Err(crate::error::error!($Kind, $($arg)*))
    };
}
macro_rules! ensure {
    ($cond:expr, $Kind:ident, $($arg:tt)*) => {
        if !$cond {
            crate::error::bail!($Kind, $($arg)*);
        }
    };
}
pub(crate) use {bail, ensure, error};

/// Whether `format!(message)` is `message` itself: it has no braces, so neither arguments nor
/// escapes. Used by [`error!`] at compile time.
pub(crate) const fn is_plain_message(message: &str) -> bool {
    let bytes = message.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' || bytes[i] == b'}' {
            return false;
        }
        i += 1;
    }
    true
}

/// Check that `ndim` does not exceed [`NDIM_MAX`].
#[inline]
pub(crate) fn check_ndim(ndim: usize) -> Result<()> {
    #[cold]
    #[inline(never)]
    fn check_ndim_fail(ndim: usize) -> Result<()> {
        bail!(
            TooManyDimensions,
            "Too many dimensions: {ndim} (max={NDIM_MAX})"
        );
    }
    if ndim > NDIM_MAX {
        return check_ndim_fail(ndim);
    }
    Ok(())
}

#[track_caller]
#[inline]
pub(crate) fn assert_dim<D: Dimension>(ndim: usize) {
    #[track_caller]
    #[cold]
    #[inline(never)]
    fn assert_dim_fail<D: Dimension>(ndim: usize) -> ! {
        if let Some(expected) = D::NDIM {
            panic!("ndim {ndim} does not match expected {expected} for this dimension type");
        } else {
            panic!("Too many dimensions: {ndim} (max={NDIM_MAX})");
        }
    }
    if let Some(expected) = D::NDIM {
        if ndim != expected {
            assert_dim_fail::<D>(ndim);
        }
    } else if ndim > NDIM_MAX {
        assert_dim_fail::<D>(ndim);
    }
}

#[inline(always)]
pub(crate) fn check_dtype(actual: &Dtype, expected: &Dtype) -> Result<()> {
    if actual != expected {
        #[cold]
        #[inline(never)]
        fn fail_check_dtype(actual: &Dtype, expected: &Dtype) -> Result<()> {
            bail!(
                UnsupportedDtype,
                "expected dtype {expected} but got {actual}"
            );
        }
        return fail_check_dtype(actual, expected);
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn check_dtype_size_nonzero(dtype: &Dtype) -> Result<()> {
    if dtype.itemsize() == 0 {
        #[cold]
        #[inline(never)]
        fn fail_check_dtype_size_nonzero(dtype: &Dtype) -> Result<()> {
            bail!(
                UnsupportedDtype,
                "arrays of a zero-sized dtype are not supported: {dtype}"
            );
        }
        return fail_check_dtype_size_nonzero(dtype);
    }
    Ok(())
}

#[inline]
pub(crate) fn check_shape_overflow(shape: &[u64], itemsize: u64) -> Result<()> {
    let product = shape.iter().cloned().chain([itemsize]).try_shape_product();
    if product.is_none() || shape.iter().any(|&d| d > i64::MAX as u64) {
        #[cold]
        #[inline(never)]
        fn shape_overflow_fail(shape: &[u64], itemsize: u64) -> Result<()> {
            bail!(
                InvalidShapeOperation,
                "shape {shape:?} with itemsize {itemsize} overflows: dims must be at most \
                 i64::MAX and the byte size must fit in u64"
            );
        }
        return shape_overflow_fail(shape, itemsize);
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn get_range_fail_ndim(shape_ndim: usize, index_ndim: usize) -> Result<()> {
    bail!(
        InvalidIndex,
        "Index has different number of dimensions {index_ndim} than shape {shape_ndim}"
    )
}

#[cold]
#[inline(never)]
fn check_range_fail(dim: usize, range: Range<u64>, dim_size: u64) -> Result<()> {
    bail!(
        InvalidIndex,
        "Index range {range:?} out of bounds for shape dimension {dim} with size {dim_size}"
    )
}

#[inline]
pub(crate) fn check_ranges(shape: &[u64], ranges: &[Range<u64>]) -> Result<()> {
    check_ndim(ranges.len())?;
    if shape.len() != ranges.len() {
        return get_range_fail_ndim(shape.len(), ranges.len());
    }
    for (dim, (range, &dim_size)) in ranges.iter().zip(shape).enumerate() {
        if range.start > range.end || range.end > dim_size {
            return check_range_fail(dim, range.clone(), dim_size);
        }
    }
    ensure!(
        ranges
            .iter()
            .all(|r| usize::try_from(r.end - r.start).is_ok()),
        InvalidShapeOperation,
        "read region {ranges:?} does not fit in memory"
    );
    Ok(())
}

/// Like [`check_ranges`], for the region of size `size` at `start`, which need not fit in memory.
#[inline]
pub(crate) fn check_region<S: Idx>(shape: &[u64], start: &[u64], size: &[S]) -> Result<()> {
    check_ndim(start.len())?;
    ensure!(
        start.len() == size.len(),
        InvalidIndex,
        "Index start has {} dimensions but its size has {}",
        start.len(),
        size.len()
    );
    if shape.len() != start.len() {
        return get_range_fail_ndim(shape.len(), start.len());
    }
    for (dim, ((&start, &size), &dim_size)) in start.iter().zip(size).zip(shape).enumerate() {
        let size = size.u64();
        if start.checked_add(size).is_none_or(|end| end > dim_size) {
            return check_range_fail(dim, start..start.saturating_add(size), dim_size);
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn check_get_range(shape: &[u64], index: &Index<'_>) -> Result<()> {
    if shape.len() != index.ndim() {
        return get_range_fail_ndim(shape.len(), index.ndim());
    }
    for (dim, &dim_size) in shape.iter().enumerate() {
        if index.end(dim) > dim_size {
            return check_range_fail(dim, index.start()[dim]..index.end(dim), dim_size);
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn check_get_range_ndim(shape: &[u64], index: &Index<'_>) -> Result<()> {
    if shape.len() != index.ndim() {
        return get_range_fail_ndim(shape.len(), index.ndim());
    }
    Ok(())
}

#[inline]
pub(crate) fn check_get_buffer_size(size: &[usize], dtype: &Dtype, buf: &mut [u8]) -> Result<()> {
    let required_size = size
        .iter()
        .map(|&n| n as u64)
        .chain([dtype.itemsize() as u64])
        .try_shape_product();
    let buf_len = buf.len();

    if Some(buf_len as u64) != required_size {
        #[cold]
        #[inline(never)]
        fn buffer_size_fail(
            buf_len: usize,
            required_size: u64,
            size: &[usize],
            dtype: &Dtype,
        ) -> Result<()> {
            bail!(
                InvalidBufferSize,
                "Unexpected buffer size {buf_len} for a region of size {size:?} with dtype {dtype} (required size: {required_size})"
            );
        }
        return buffer_size_fail(buf_len, required_size.unwrap_or(u64::MAX), size, dtype);
    }
    Ok(())
}

/// Check that a region of `size` fits in memory, on every target.
#[inline]
pub(crate) fn check_alloc_size(size: &[usize], itemsize: usize) -> Result<()> {
    let bytes = size
        .iter()
        .map(|&n| n.max(1) as u64)
        .chain([itemsize as u64])
        .try_shape_product();
    ensure!(
        bytes.is_some_and(|b| b <= isize::MAX as u64),
        InvalidShapeOperation,
        "read region of size {size:?} with itemsize {itemsize} does not fit in memory"
    );
    Ok(())
}

#[inline]
pub(crate) fn check_region_size(size: &[usize], itemsize: usize) -> Result<()> {
    if cfg!(target_pointer_width = "32") {
        check_alloc_size(size, itemsize)?;
    }
    Ok(())
}

/// An arithmetic error an integer element-wise operation can hit while computing its output: a
/// result with no integer value. It always fails the read, with [`ErrorKind::Arithmetic`].
///
/// Float operations report no errors: their `inf` and `NaN` results carry them.
/// Integer overflow wraps (two's complement), including `MIN / -1`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
#[repr(u8)]
pub(crate) enum ArithmeticErrorKind {
    /// Integer division or remainder by zero.
    DivideByZero = 1,
    /// An integer base raised to a negative integer exponent.
    NegativePower = 2,
}

/// The arithmetic errors an element-wise computation hit.
///
/// Scalar kernels that can hit an error, like [`scalar::Div`](crate::scalar::Div), take a
/// `&mut ArithmeticStatus`: rather than panicking, they produce a fallback value for the element
/// and set the status to error. After the computation, [`into_result`](Self::into_result) turns
/// the status into `Ok` or an error with [`ErrorKind::Arithmetic`].
///
/// ```
/// use jix::error::{ArithmeticStatus, ErrorKind};
/// use jix::scalar::Div;
///
/// let mut status = ArithmeticStatus::default();
/// assert_eq!(7i32.div(2, &mut status), 3);
/// assert!(status.into_result().is_ok());
/// assert_eq!(7i32.div(0, &mut status), 0);
/// assert_eq!(
///     status.into_result().unwrap_err().kind(),
///     ErrorKind::Arithmetic
/// );
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ArithmeticStatus(u8);
impl ArithmeticStatus {
    /// Create a new `ArithmeticStatus` with no errors set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set `error` if `cond` holds.
    #[inline(always)]
    pub(crate) fn set_if(&mut self, error: ArithmeticErrorKind, cond: bool) {
        self.0 |= error as u8 * cond as u8;
    }

    /// Whether `error` is set.
    #[inline(always)]
    pub(crate) fn contains(self, error: ArithmeticErrorKind) -> bool {
        (self.0 & error as u8) != 0
    }

    /// Whether no error is set.
    #[inline(always)]
    pub(crate) fn is_ok(self) -> bool {
        self.0 == 0
    }

    /// `Ok` if no error is set, else an [`ErrorKind::Arithmetic`] error describing the first one.
    #[inline]
    pub fn into_result(self) -> Result<()> {
        #[cold]
        #[inline(never)]
        fn fail(status: ArithmeticStatus) -> Result<()> {
            Err(if status.contains(ArithmeticErrorKind::DivideByZero) {
                error!(Arithmetic, "integer division or modulo by zero")
            } else if status.contains(ArithmeticErrorKind::NegativePower) {
                error!(
                    Arithmetic,
                    "integers to negative integer powers are not allowed"
                )
            } else {
                error!(Arithmetic, "unknown arithmetic error")
            })
        }
        if !self.is_ok() {
            return fail(self);
        }
        Ok(())
    }
}
impl std::ops::BitOrAssign for ArithmeticStatus {
    #[inline(always)]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}
impl From<ArithmeticErrorKind> for ArithmeticStatus {
    #[inline(always)]
    fn from(error: ArithmeticErrorKind) -> Self {
        Self(error as u8)
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;
    use crate::dtype::Dtyped;
    use crate::{Dim, DimDyn};

    fn is_static(err: &Error) -> bool {
        matches!(err.repr.data(), ErrorData::SimpleMessage(_))
    }

    #[test]
    fn error_is_one_pointer() {
        assert_eq!(size_of::<Error>(), size_of::<usize>());
        assert_eq!(size_of::<Result<(), Error>>(), size_of::<usize>());
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<Error>();
    }

    #[test]
    fn formatted_message_is_generic() {
        let n = 3;
        for (err, message) in [
            (error!(InvalidIndex, "index {n}"), "index 3"),
            (error!(InvalidIndex, "index {}", n), "index 3"),
            (error!(InvalidIndex, "index {{n}}"), "index {n}"),
            (Error::new(ErrorKind::InvalidIndex, "runtime"), "runtime"),
            (Error::new(ErrorKind::InvalidIndex, n.to_string()), "3"),
        ] {
            assert!(!is_static(&err), "{message}");
            assert_eq!(err.kind(), ErrorKind::InvalidIndex);
            assert_eq!(err.message(), message);
            assert_eq!(err.to_string(), message);
            assert!(std::error::Error::source(&err).is_none());
        }
    }

    #[test]
    fn plain_literal_message_is_static() {
        let err = error!(InvalidArgument, "plain message");
        assert!(is_static(&err));
        assert_eq!(err.kind(), ErrorKind::InvalidArgument);
        assert_eq!(err.message(), "plain message");
        assert_eq!(err.to_string(), "plain message");
        assert_eq!(
            format!("{err:?}"),
            r#"Error { kind: InvalidArgument, message: "plain message" }"#
        );
        assert!(std::error::Error::source(&err).is_none());

        let ensured = || -> Result<()> {
            ensure!(false, InvalidArchive, "ensured",);
            Ok(())
        };
        let err = ensured().unwrap_err();
        assert!(is_static(&err));
        assert_eq!(err.kind(), ErrorKind::InvalidArchive);
        assert_eq!(err.message(), "ensured");

        let err = ArithmeticStatus::from(ArithmeticErrorKind::DivideByZero)
            .into_result()
            .unwrap_err();
        assert!(is_static(&err));
        assert_eq!(err.kind(), ErrorKind::Arithmetic);
    }

    #[test]
    fn message_mut_moves_static_message_to_heap() {
        let mut err = error!(InvalidArchive, "bad archive");
        err.message_mut().push_str(" (context)");
        assert!(!is_static(&err));
        assert_eq!(err.kind(), ErrorKind::InvalidArchive);
        assert_eq!(err.message(), "bad archive (context)");
        err.message_mut().push('!');
        assert_eq!(err.message(), "bad archive (context)!");
    }

    #[test]
    fn io_error_keeps_source() {
        let err = Error::io(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"));
        assert!(!is_static(&err));
        assert_eq!(err.kind(), ErrorKind::Io);
        assert_eq!(err.message(), "IO error: missing");
        let source = std::error::Error::source(&err).unwrap();
        let source = source.downcast_ref::<std::io::Error>().unwrap();
        assert_eq!(source.kind(), std::io::ErrorKind::NotFound);
    }

    #[test]
    fn errors_move_across_threads() {
        let errs = [
            error!(CodecError, "generic {}", 1),
            Error::io(std::io::Error::other("io")),
            error!(CodecError, "static"),
        ];
        let messages = std::thread::spawn(move || {
            errs.iter()
                .map(|e| e.message().to_owned())
                .collect::<Vec<_>>()
        });
        assert_eq!(
            messages.join().unwrap(),
            ["generic 1", "IO error: io", "static"]
        );
    }

    #[test]
    fn is_plain_message_rejects_any_brace() {
        assert!(is_plain_message(""));
        assert!(is_plain_message("no braces here"));
        for message in ["{x}", "{}", "{{", "}}", "a { b", "a } b"] {
            assert!(!is_plain_message(message), "{message}");
        }
    }

    #[test]
    fn check_ndim_rejects_too_many() {
        assert!(check_ndim(0).is_ok());
        assert!(check_ndim(NDIM_MAX).is_ok());
        let too_many = check_ndim(NDIM_MAX + 1).unwrap_err();
        assert_eq!(too_many.kind(), ErrorKind::TooManyDimensions);
    }

    #[test]
    #[should_panic(expected = "does not match expected")]
    fn assert_dim_rejects_static_mismatch() {
        assert_dim::<Dim<2>>(3);
    }

    #[test]
    #[should_panic(expected = "Too many dimensions")]
    fn assert_dim_rejects_too_many() {
        assert_dim::<DimDyn>(NDIM_MAX + 1);
    }

    #[test]
    fn check_shape_overflow_catches_u64_product() {
        assert!(check_shape_overflow(&[1000, 1000], 4).is_ok());
        let err = check_shape_overflow(&[u64::MAX, 2], 4).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidShapeOperation);
        assert!(check_shape_overflow(&[i64::MAX as u64], 1).is_ok());
        let err = check_shape_overflow(&[i64::MAX as u64 + 1], 1).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidShapeOperation);
    }

    #[test]
    #[allow(clippy::reversed_empty_ranges)]
    fn check_get_range_validates_ndim_and_bounds() {
        assert!(check_ranges(&[2, 3], &[0..2, 0..3]).is_ok());
        for bad in [&[0..2][..], &[0..2, 0..4], &[2..1, 0..3]] {
            let kind = check_ranges(&[2, 3], bad).unwrap_err().kind();
            assert_eq!(kind, ErrorKind::InvalidIndex, "{bad:?}");
        }

        assert!(check_region(&[2, 3], &[0, 1], &[2u64, 2]).is_ok());
        assert!(check_region(&[2, 3], &[2, 3], &[0u64, 0]).is_ok());
        for (start, size) in [
            (&[0][..], &[2u64][..]),
            (&[0, 0], &[2]),
            (&[0, 0], &[2, 4]),
            (&[0, 3], &[2, 1]),
            (&[0, u64::MAX], &[2, 2]),
        ] {
            let kind = check_region(&[2, 3], start, size).unwrap_err().kind();
            assert_eq!(kind, ErrorKind::InvalidIndex, "{start:?} {size:?}");
        }

        let check = |start, size| check_get_range(&[2, 3], &Index::new(start, size).unwrap());
        assert!(check(&[0, 0], &[2, 3]).is_ok());
        for (start, size) in [(&[0][..], &[2][..]), (&[0, 0], &[2, 4]), (&[0, 1], &[2, 3])] {
            assert_eq!(
                check(start, size).unwrap_err().kind(),
                ErrorKind::InvalidIndex,
                "{start:?} {size:?}"
            );
        }
    }

    #[test]
    #[cfg(target_pointer_width = "32")]
    fn read_region_must_fit_in_memory_on_32_bit() {
        assert!(check_region_size(&[1 << 30, 1], 1).is_ok());
        assert!(check_region_size(&[1 << 30, 2], 1).is_err());
        assert!(check_ranges(&[1 << 33], &[0..1 << 32]).is_err());
        assert!(check_region(&[1 << 33], &[0], &[1u64 << 32]).is_ok());
    }

    #[test]
    fn check_get_buffer_size_requires_the_exact_size() {
        let dtype = i32::DTYPE;
        let mut exact = [0u8; 24];
        assert!(check_get_buffer_size(&[2, 3], &dtype, &mut exact).is_ok());
        let mut short = [0u8; 8];
        let err = check_get_buffer_size(&[2, 3], &dtype, &mut short).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidBufferSize);
    }
}
