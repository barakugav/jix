#![allow(rustdoc::redundant_explicit_links)]
//! Element type descriptors and related primitives.
//!
//! The central type is [`Dtype`], the runtime descriptor of an array element's layout. Its docs
//! cover scalar vs. struct dtypes and the inner shape.
//!
//! # Key types
//!
//! | Type | Purpose |
//! |------|---------|
//! | [`Dtype`] | Runtime element-type descriptor (kind, itemsize, alignment, inner shape) |
//! | [`ScalarKind`] | Enum of every supported scalar primitive |
//! | [`Dtyped`] | Trait (and derive macro) mapping a Rust type to its `Dtype` at compile time |
//! | [`Alignment`] | Newtype for alignment values; guarantees power-of-two and non-zero |
//! | [`Itemsize`] | Alias for `u16`, used for per-element byte sizes and field offsets |
//!
//! # Numeric type coverage
//!
//! Scalar dtypes span integers, floats, complex numbers, and booleans:
//!
//! - **Integers**: `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`
//! - **Floats**: `f16`, `f32`, `f64`
//! - **Complex**: `Complex<f32>`, `Complex<f64>`
//! - **Boolean**: `bool8`

use std::borrow::Cow;
use std::collections::HashSet;
use std::hint::assert_unchecked;
use std::mem::ManuallyDrop;

use crate::error::{Error, Result, bail, ensure, error};
#[cfg(feature = "num-complex")]
use crate::scalar::Complex;
use crate::scalar::bool8;
#[cfg(feature = "half")]
use crate::scalar::f16;
use crate::util::IterExt;
use crate::util::arrayvec::ArrayVec;

/// A type alignment in bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Alignment(AlignmentInner);
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[allow(dead_code)]
#[repr(u16)]
enum AlignmentInner {
    A1 = 1 << 0,
    A2 = 1 << 1,
    A4 = 1 << 2,
    A8 = 1 << 3,
    A16 = 1 << 4,
    A32 = 1 << 5,
    A64 = 1 << 6,
    A128 = 1 << 7,
    A256 = 1 << 8,
    A512 = 1 << 9,
    A1024 = 1 << 10,
    A2048 = 1 << 11,
    A4096 = 1 << 12,
    A8192 = 1 << 13,
    A16384 = 1 << 14,
    A32768 = 1 << 15,
}

impl Alignment {
    /// Creates a new `Alignment` from an integer value in bytes.
    ///
    /// Returns `None` unless the value is a non-zero power of two of at most 32768 bytes (the
    /// current maximum, which may change).
    #[inline(always)]
    pub const fn new(value: usize) -> Option<Self> {
        if 1 <= value && value <= 32768 && value.is_power_of_two() {
            // SAFETY: By precondition, this must be a power of two, and
            // our variants encompass all possible powers of two.
            Some(Self(unsafe {
                std::mem::transmute::<u16, AlignmentInner>(value as u16)
            }))
        } else {
            None
        }
    }

    /// Creates a new `Alignment` for the given type `T`, using its natural alignment.
    #[inline(always)]
    pub const fn of<T>() -> Self {
        Self::new(align_of::<T>()).unwrap()
    }

    pub(crate) const fn cache_line() -> Self {
        const CACHE_LINE_ALIGNMENT: Alignment =
            Alignment::new(crate::util::cpu_cache::CACHE_LINE_SIZE).unwrap();
        CACHE_LINE_ALIGNMENT
    }

    /// Returns the underlying value of the alignment in bytes.
    #[inline(always)]
    pub const fn as_usize(self) -> usize {
        let align = self.0 as usize;
        unsafe { assert_unchecked(align != 0 && align.is_power_of_two()) };
        align
    }
}
impl std::fmt::Debug for Alignment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.as_usize(), f)
    }
}
impl std::fmt::Display for Alignment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.as_usize(), f)
    }
}
impl TryFrom<usize> for Alignment {
    type Error = Error;

    #[inline(always)]
    fn try_from(value: usize) -> Result<Self> {
        Self::new(value).ok_or_else(|| {
            error!(
                InvalidArgument,
                "invalid alignment {value}: must be a non-zero power of two, and less than or equal to 32768"
            )
        })
    }
}

/// The type used to represent dtype itemsize in bytes.
///
/// Also used for field offsets in struct dtypes.
pub type Itemsize = u16;

/// The maximum number of dimensions of a dtype's inner shape (not of the array shape).
pub const DTYPE_NDIM_MAX: usize = 4;

pub(crate) const DTYPE_NESTING_MAX: usize = 32;
type DtypeShape = ArrayVec<Itemsize, DTYPE_NDIM_MAX>;

/// Runtime descriptor of an element type: captures all layout information needed to interpret
/// the raw bytes stored in an [`Array`](crate::Array).
///
/// A `Dtype` answers three questions about every element in an array:
/// - **What kind** of data is it (signed int, float, struct of named fields, ...)?
/// - **How many bytes** does one logical element occupy ([`itemsize`](Self::itemsize))?
/// - **What alignment** does an element need in memory ([`alignment`](Self::alignment))?
///
/// # Two Flavors
///
/// ## Scalar dtypes
///
/// Cover all primitive numeric and boolean types built into the library. Each variant of
/// [`ScalarKind`] has a fixed itemsize and alignment:
///
/// | Scalar kind | itemsize | alignment |
/// |-------------|----------|-----------|
/// | `I8` / `U8` / `Bool8` | 1 | 1 |
/// | `I16` / `U16` / `F16` | 2 | 2 |
/// | `I32` / `U32` / `F32` | 4 | 4 |
/// | `I64` / `U64` / `F64` | 8 | 8 |
/// | `ComplexF32` | 8 | 4 |
/// | `ComplexF64` | 16 | 8 |
///
/// Create a scalar dtype with [`Dtype::new_scalar`], or read it as a compile-time constant from
/// the [`Dtyped::DTYPE`] implementation of a Rust primitive:
///
/// ```rust
/// use jix::dtype::{Dtype, Dtyped, ScalarKind};
///
/// let d = Dtype::new_scalar(ScalarKind::F64);
/// assert_eq!(d, f64::DTYPE);
/// assert_eq!(d.itemsize(), 8);
/// assert_eq!(d.alignment().as_usize(), 8);
/// assert_eq!(d.shape(), &[]);
/// assert_eq!(d.scalar_kind(), Some(ScalarKind::F64));
/// assert_eq!(d.fields(), None);
/// ```
///
/// ## Struct dtypes
///
/// Group named fields with explicit byte offsets. Each field is itself a `Dtype`, allowing
/// arbitrary nesting (structs of structs, arrays of structs, etc.).
///
/// Struct dtypes never contain padding: the fields must cover every byte of the element, back
/// to back in offset order. Padding bytes are uninitialized, and jix reads elements as raw bytes,
/// so a layout that needs padding must spell it out as an explicit field (e.g. a `[u8; N]` field
/// named `_pad`).
///
/// Struct layout comes in two variants matching C representations:
///
/// - **Aligned** (`#[repr(C)]`): every field sits at a multiple of its own alignment, and the
///   itemsize is a multiple of the maximum field alignment, which is also the struct alignment.
/// - **Packed** (`#[repr(C, packed)]`): fields at any offset, struct alignment 1.
///
/// Create struct dtypes with [`Dtype::from_fields`] (auto-detects layout) or
/// [`Dtype::new_struct`] (explicit control when auto-detection is ambiguous):
///
/// ```rust
/// use jix::dtype::{Dtype, Dtyped};
///
/// // Aligned layout: id (u8) at 0, 3 explicit padding bytes, grade (f32) at 4.
/// // Total itemsize = 8, alignment = 4.
/// let aligned = Dtype::from_fields(vec![
///     ("id".to_string(), 0, u8::DTYPE),
///     ("_pad".to_string(), 1, <[u8; 3]>::DTYPE),
///     ("grade".to_string(), 4, f32::DTYPE),
/// ])
/// .unwrap();
/// assert_eq!(aligned.itemsize(), 8);
/// assert_eq!(aligned.alignment().as_usize(), 4);
/// assert!(aligned.is_aligned());
///
/// // Packed layout: id (u8) at 0, grade (f32) at 1. Total itemsize = 5, alignment = 1.
/// let packed = Dtype::from_fields(vec![
///     ("id".to_string(), 0, u8::DTYPE),
///     ("grade".to_string(), 1, f32::DTYPE),
/// ])
/// .unwrap();
/// assert_eq!(packed.itemsize(), 5);
/// assert_eq!(packed.alignment().as_usize(), 1);
/// assert!(!packed.is_aligned());
///
/// // Implicit padding is rejected: bytes 1..4 are not covered by any field.
/// assert!(
///     Dtype::from_fields(vec![
///         ("id".to_string(), 0, u8::DTYPE),
///         ("grade".to_string(), 4, f32::DTYPE),
///     ])
///     .is_err()
/// );
/// ```
///
/// # Inner Shape
///
/// Both scalar and struct dtypes can carry an *inner shape*: a small, fixed-size sub-array of
/// up to [`DTYPE_NDIM_MAX`] dimensions baked into each logical element. This is how Rust
/// fixed-size arrays (`[T; N]`) are represented, and how NumPy sub-array dtypes are encoded.
///
/// The inner shape **multiplies the itemsize** but does not add dimensions to the containing
/// `Array`. A dtype with shape `[3]` and element type `f32` occupies 12 bytes per logical
/// element; the array's own `shape()` still counts logical elements.
///
/// ```rust
/// use jix::dtype::Dtyped;
///
/// // [f32; 3]: one logical element = 3 floats back to back.
/// let d = <[f32; 3] as Dtyped>::DTYPE;
/// assert_eq!(d.shape(), &[3]);
/// assert_eq!(d.itemsize(), 12);
///
/// // [[i32; 4]; 2]: inner shape is [2, 4], itemsize = 2 * 4 * 4 = 32.
/// let d = <[[i32; 4]; 2] as Dtyped>::DTYPE;
/// assert_eq!(d.shape(), &[2, 4]);
/// assert_eq!(d.itemsize(), 32);
/// ```
///
/// # Obtaining a `Dtype`
///
/// | Method | Use when |
/// |--------|----------|
/// | `T::DTYPE` ([`Dtyped`] constant) | Rust type known at compile time |
/// | [`Dtype::new_scalar`] | Building a scalar dtype from a [`ScalarKind`] at runtime |
/// | [`Dtype::from_fields`] | Building a struct dtype; auto-detects packed vs. aligned |
/// | [`Dtype::new_struct`] | Building a struct dtype with explicit shape, itemsize and alignment |
///
/// The [`Dtyped`] derive macro generates the `const DTYPE` for any `#[repr(C)]` or
/// `#[repr(C, packed)]` struct:
///
/// ```rust
/// use jix::dtype::{Dtype, Dtyped};
///
/// #[derive(Copy, Clone, Dtyped)]
/// #[repr(C)]
/// struct Pixel {
///     r: u8,
///     g: u8,
///     b: u8,
/// }
///
/// let d = Pixel::DTYPE;
/// assert_eq!(d.itemsize(), 3);
/// assert_eq!(d.alignment().as_usize(), 1);
/// let fields = d.fields().unwrap();
/// assert_eq!(fields[0].name, "r");
/// assert_eq!(fields[1].name, "g");
/// assert_eq!(fields[2].name, "b");
/// ```
///
/// # Constraints
///
/// - **Little-endian only** - big-endian targets do not compile.
/// - **Inner shape dimensions** - at most [`DTYPE_NDIM_MAX`] (currently 4).
/// - **Itemsize limit** - stored as [`Itemsize`] (`u16`); the total bytes per element must not
///   exceed `u16::MAX`.
/// - **Field offsets** - must conform to either an aligned (`#[repr(C)]`) or packed
///   (`#[repr(C, packed)]`) layout; arbitrary custom offsets are rejected.
#[derive(Clone)]
pub struct Dtype(DtypeInner);
#[derive(Clone)]
enum DtypeInner {
    Scalar {
        itemsize: Itemsize,
        alignment: Alignment,
        shape: DtypeShape,
        kind: ScalarKind,
        // endianness: Endianness,
    },
    StructOwned {
        itemsize: Itemsize,
        alignment: Alignment,
        is_aligned: bool,
        shape: DtypeShape,
        fields: OwnedFields,
    },
    StructBorrowed {
        itemsize: Itemsize,
        alignment: Alignment,
        is_aligned: bool,
        shape: DtypeShape,
        fields: &'static [DtypeField],
    },
}

const _: () = {
    if size_of::<usize>() == 8 {
        assert!(size_of::<Dtype>() <= 32);
    }
};

/// A field of a struct dtype.
#[derive(Debug, Clone, PartialEq)]
pub struct DtypeField {
    /// The field name.
    pub name: Cow<'static, str>,
    /// The byte offset of the field from the start of the struct.
    pub offset: Itemsize,
    /// The dtype of the field.
    pub dtype: Dtype,
}

/// The kind of a scalar dtype, representing all primitive scalar types supported by the library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarKind {
    /// [`i8`] dtype.
    I8,
    /// [`i16`] dtype.
    I16,
    /// [`i32`] dtype.
    I32,
    /// [`i64`] dtype.
    I64,
    /// [`u8`] dtype.
    U8,
    /// [`u16`] dtype.
    U16,
    /// [`u32`] dtype.
    U32,
    /// [`u64`] dtype.
    U64,
    #[allow(rustdoc::redundant_explicit_links)]
    /// [`f16`](crate::scalar::f16) dtype.
    F16,
    /// [`f32`] dtype.
    F32,
    /// [`f64`] dtype.
    F64,
    /// [`Complex<f32>`] dtype, as two consecutive `f32` values for the real and imaginary parts.
    ComplexF32,
    /// [`Complex<f64>`] dtype, as two consecutive `f64` values for the real and imaginary parts.
    ComplexF64,
    /// [`bool8`](crate::scalar::bool8) dtype, one byte: zero is false, any other value true.
    Bool8,
}
/// The endianness of a scalar.
#[allow(unused)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Endianness {
    /// Little-endian.
    Little,
    /// Big-endian.
    Big,
}
impl Dtype {
    /// Creates a new scalar dtype.
    ///
    /// The created dtype will use the native endianness.
    ///
    /// ```rust
    /// use jix::dtype::{Dtype, Dtyped, ScalarKind};
    ///
    /// let i32_dtype = Dtype::new_scalar(ScalarKind::I32);
    /// assert_eq!(i32_dtype.scalar_kind(), Some(ScalarKind::I32));
    /// assert_eq!(i32_dtype.fields(), None);
    /// assert_eq!(i32_dtype.itemsize(), 4);
    /// assert_eq!(i32_dtype.alignment().as_usize(), 4);
    /// assert_eq!(i32_dtype.shape(), &[]);
    ///
    /// let f64_dtype = Dtype::new_scalar(ScalarKind::F64);
    /// assert_eq!(f64_dtype.scalar_kind(), Some(ScalarKind::F64));
    /// assert_eq!(f64_dtype.fields(), None);
    /// assert_eq!(f64_dtype.itemsize(), 8);
    /// assert_eq!(f64_dtype.alignment().as_usize(), 8);
    /// assert_eq!(f64_dtype.shape(), &[]);
    ///
    /// # #[cfg(feature = "num-complex")] {
    /// let complex_f32_dtype = Dtype::new_scalar(ScalarKind::ComplexF32);
    /// assert_eq!(
    ///     complex_f32_dtype.scalar_kind(),
    ///     Some(ScalarKind::ComplexF32)
    /// );
    /// assert_eq!(complex_f32_dtype.itemsize(), 8);
    /// assert_eq!(complex_f32_dtype.alignment().as_usize(), 4);
    ///
    /// assert_eq!(i32_dtype, i32::DTYPE);
    /// assert_eq!(f64_dtype, f64::DTYPE);
    /// assert_eq!(complex_f32_dtype, jix::scalar::Complex::<f32>::DTYPE);
    /// # }
    /// ```
    #[inline(always)]
    pub const fn new_scalar(kind: ScalarKind) -> Self {
        // assert!(Endianness::native() == Endianness::Little);

        const _: () = const {
            assert!(
                cfg!(target_endian = "little"),
                "Only little-endian is supported"
            );
        };
        Self(DtypeInner::Scalar {
            kind,
            // endianness: Endianness::native(),
            shape: DtypeShape::new(),
            itemsize: kind.itemsize(),
            alignment: kind.alignment(),
        })
    }

    /// Creates a new struct dtype from a set of field definitions.
    ///
    /// # Arguments
    ///
    /// * `fields` - The fields as (name, offset, dtype) tuples, offsets in bytes from the start of
    ///   the struct. Names must be unique.
    ///
    /// The fields must cover every byte of the struct without gaps or overlap; padding is not
    /// supported and has to be given as an explicit field. A field can't be zero-sized. The
    /// itemsize is the end of the last field.
    ///
    /// The layout is detected as aligned if every field sits at a multiple of its alignment and the
    /// itemsize is a multiple of the maximum field alignment, and as packed otherwise. See
    /// [`Self::is_aligned`] for details. Some layouts are valid as both (e.g. two `i32` fields);
    /// they are detected as aligned. Use [`Self::new_struct`] to build the packed one instead.
    ///
    /// ```rust
    /// use jix::dtype::{Dtype, Dtyped};
    ///
    /// /// A student struct with aligned fields. `Dtyped` rejects padding, so the gap before
    /// /// `grade` is spelled out as an explicit field.
    /// #[derive(Copy, Clone, Dtyped)]
    /// #[repr(C)]
    /// struct Student {
    ///     id: u8,
    ///     _pad: [u8; 3],
    ///     grade: f32,
    /// }
    /// let student_dtype = Dtype::from_fields(vec![
    ///     ("id".to_string(), 0, u8::DTYPE),
    ///     ("_pad".to_string(), 1, <[u8; 3]>::DTYPE),
    ///     ("grade".to_string(), 4, f32::DTYPE),
    /// ])
    /// .unwrap();
    /// assert_eq!(student_dtype.fields().unwrap().len(), 3);
    /// let fields = student_dtype.fields().unwrap();
    /// assert_eq!(fields[0].name, "id");
    /// assert_eq!(fields[0].offset, 0);
    /// assert_eq!(fields[0].dtype, u8::DTYPE);
    /// assert_eq!(fields[1].name, "_pad");
    /// assert_eq!(fields[1].offset, 1);
    /// assert_eq!(fields[1].dtype, <[u8; 3]>::DTYPE);
    /// assert_eq!(fields[2].name, "grade");
    /// assert_eq!(fields[2].offset, 4);
    /// assert_eq!(fields[2].dtype, f32::DTYPE);
    /// assert_eq!(student_dtype.scalar_kind(), None);
    /// assert_eq!(student_dtype.itemsize(), 8);
    /// assert_eq!(student_dtype.alignment().as_usize(), 4);
    /// assert_eq!(student_dtype.shape(), &[]);
    ///
    /// // Compare with the derived dtype of the struct
    /// assert_eq!(Student::DTYPE, student_dtype);
    ///
    /// /// A packed student struct.
    /// #[derive(Copy, Clone, Dtyped)]
    /// #[repr(C, packed)]
    /// struct StudentPacked {
    ///     id: u8,
    ///     grade: f32,
    /// }
    /// let student_packed_dtype = Dtype::from_fields(vec![
    ///     ("id".to_string(), 0, u8::DTYPE),
    ///     ("grade".to_string(), 1, f32::DTYPE),
    /// ])
    /// .unwrap();
    /// assert_eq!(student_packed_dtype.itemsize(), 5);
    /// assert_eq!(student_packed_dtype.alignment().as_usize(), 1);
    /// assert_eq!(StudentPacked::DTYPE, student_packed_dtype);
    /// ```
    pub fn from_fields(fields: Vec<(String, Itemsize, Dtype)>) -> Result<Self> {
        let mut fields = fields;
        fields.sort_by_key(|(_name, offset, _dtype)| *offset);
        let fields = fields
            .into_iter()
            .map(|(name, offset, dtype)| DtypeField {
                name: Cow::Owned(name),
                offset,
                dtype,
            })
            .collect::<Box<_>>();

        // No padding, so the fields end exactly at the itemsize.
        let itemsize = fields
            .last()
            .map_or(0, |f| f.offset.saturating_add(f.dtype.itemsize()));
        Self::check_fields(&fields, itemsize)?;

        let max_alignment = Self::max_field_alignment(&fields);
        let (alignment, is_aligned) = if Self::is_aligned_struct(&fields, itemsize, max_alignment) {
            (max_alignment, true)
        } else {
            (Alignment::new(1).unwrap(), false)
        };

        Ok(Self(DtypeInner::StructOwned {
            fields: OwnedFields::new(fields),
            shape: DtypeShape::new(),
            itemsize,
            alignment,
            is_aligned,
        }))
    }

    /// Creates a new struct dtype by specifying all of the parameters explicitly.
    ///
    /// Usually [`Self::from_fields`] is enough; this is needed only when the field offsets are
    /// valid for both a packed and an aligned layout.
    ///
    /// # Arguments
    ///
    /// * `fields` - The fields as (name, offset, dtype) tuples, offsets in bytes from the start of
    ///   the struct. Names must be unique.
    /// * `shape` - The inner shape: at most [`DTYPE_NDIM_MAX`] dims, none of them zero, with a
    ///   product that fits [`Itemsize`]. Empty means no inner shape.
    /// * `itemsize` - The itemsize in bytes, a multiple of the shape product.
    /// * `alignment` - The alignment in bytes.
    ///
    /// The fields must be given in offset order and cover every byte of one element (`itemsize`
    /// divided by the shape product) without gaps or overlap: padding is not supported and has to
    /// be given as an explicit field. A field can't be zero-sized. With an alignment of 1 the
    /// struct is packed, otherwise it must be a valid aligned layout. See [`Self::is_aligned`] for
    /// details.
    ///
    /// ```rust
    /// use jix::dtype::{Alignment, Dtype, Dtyped, Itemsize};
    ///
    /// // `{ a: i32 at 0, b: i32 at 4 }` is valid both as an aligned struct (alignment 4) and as a
    /// // packed one (alignment 1). `Dtype::from_fields` picks the aligned one, so build the packed
    /// // one by passing the itemsize and alignment explicitly.
    /// let packed = Dtype::new_struct(
    ///     vec![
    ///         ("a".to_string(), 0, i32::DTYPE),
    ///         ("b".to_string(), 4, i32::DTYPE),
    ///     ],
    ///     &[],
    ///     8,
    ///     Alignment::new(1).unwrap(),
    /// )
    /// .unwrap();
    /// assert_eq!(packed.alignment().as_usize(), 1);
    /// assert!(!packed.is_aligned());
    ///
    /// // The C struct `struct Person { float weight; uint8_t age; }` has 3 bytes of padding after
    /// // `age`. Padding is not supported, so this layout is rejected.
    /// assert!(
    ///     Dtype::new_struct(
    ///         vec![
    ///             ("weight".to_string(), 0, f32::DTYPE),
    ///             ("age".to_string(), 4, u8::DTYPE),
    ///         ],
    ///         &[],
    ///         8,
    ///         Alignment::new(4).unwrap(),
    ///     )
    ///     .is_err()
    /// );
    ///
    /// // Adding the padding as an explicit field makes it valid.
    /// let person = Dtype::new_struct(
    ///     vec![
    ///         ("weight".to_string(), 0, f32::DTYPE),
    ///         ("age".to_string(), 4, u8::DTYPE),
    ///         ("_pad".to_string(), 5, <[u8; 3]>::DTYPE),
    ///     ],
    ///     &[],
    ///     8,
    ///     Alignment::new(4).unwrap(),
    /// )
    /// .unwrap();
    /// assert_eq!(person.itemsize(), 8);
    /// assert!(person.is_aligned());
    /// ```
    pub fn new_struct(
        fields: impl IntoIterator<Item = (String, Itemsize, Dtype)>,
        shape: &[Itemsize],
        itemsize: Itemsize,
        alignment: Alignment,
    ) -> Result<Self> {
        let shape = DtypeShape::from_slice(shape).ok_or_else(|| {
            error!(
                InvalidArgument,
                "Dtype shape length exceeds the maximum supported dim number {}", DTYPE_NDIM_MAX
            )
        })?;
        let shape_prod = shape
            .iter()
            .try_fold(1 as Itemsize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| error!(InvalidArgument, "Dtype shape overflow"))?;
        ensure!(
            shape_prod != 0,
            InvalidArgument,
            "Dtype shape has zero elements"
        );
        ensure!(
            itemsize.is_multiple_of(shape_prod),
            InvalidArgument,
            "Dtype itemsize is not a multiple of the shape product"
        );
        let element_itemsize = itemsize / shape_prod;

        let fields = fields
            .into_iter()
            .map(|(name, offset, dtype)| DtypeField {
                name: Cow::Owned(name),
                offset,
                dtype,
            })
            .collect::<Box<_>>();
        Self::check_fields(&fields, element_itemsize)?;

        let is_aligned = if Self::is_aligned_struct(&fields, element_itemsize, alignment) {
            true
        } else if alignment.as_usize() == 1 {
            false
        } else {
            bail!(
                InvalidArgument,
                "struct alignment {} is neither 1 (packed) nor a valid aligned layout",
                alignment.as_usize()
            );
        };

        Ok(Self(DtypeInner::StructOwned {
            fields: OwnedFields::new(fields),
            shape,
            itemsize,
            alignment,
            is_aligned,
        }))
    }

    #[doc(hidden)]
    pub const unsafe fn new_struct_borrowed_unchecked(
        fields: &'static [DtypeField],
        itemsize: Itemsize,
        alignment: Alignment,
        is_aligned: bool,
    ) -> Self {
        Self(DtypeInner::StructBorrowed {
            fields,
            shape: DtypeShape::new(),
            itemsize,
            alignment,
            is_aligned,
        })
    }

    #[inline(always)]
    pub(crate) fn new_ref<T: Dtyped>() -> &'static Self {
        const { &T::DTYPE }
    }

    fn check_fields(fields: &[DtypeField], itemsize: Itemsize) -> Result<()> {
        let depth = 1 + fields
            .iter()
            .map(|f| f.dtype.nesting_depth())
            .max()
            .unwrap_or(0);
        ensure!(
            depth <= DTYPE_NESTING_MAX,
            InvalidArgument,
            "struct dtype is nested {depth} levels, more than the maximum {DTYPE_NESTING_MAX}"
        );
        let mut seen_names = HashSet::new();
        let mut expected_offset: Itemsize = 0;
        for field in fields {
            let name = &field.name;
            ensure!(
                seen_names.insert(name),
                InvalidArgument,
                "duplicate field name `{name}` in struct dtype"
            );
            ensure!(
                field.dtype.itemsize() > 0,
                InvalidArgument,
                "struct dtype field `{name}` is zero-sized, which is not supported"
            );
            ensure!(
                field.offset == expected_offset,
                InvalidArgument,
                "struct dtype field `{name}` is at offset {}, expected {expected_offset}: \
                 fields must be given in offset order, \
                 and padding between fields is not supported, add an explicit padding field instead",
                field.offset
            );
            expected_offset = expected_offset
                .checked_add(field.dtype.itemsize())
                .ok_or_else(|| error!(InvalidArgument, "struct dtype itemsize overflow"))?;
        }
        ensure!(
            expected_offset == itemsize,
            InvalidArgument,
            "struct dtype fields end at offset {expected_offset} but the itemsize is {itemsize}: \
             trailing padding is not supported, add an explicit padding field instead"
        );
        Ok(())
    }

    fn max_field_alignment(fields: &[DtypeField]) -> Alignment {
        fields
            .iter()
            .map(|f| f.dtype.alignment())
            .max()
            .unwrap_or(Alignment::new(1).unwrap())
    }

    fn is_aligned_struct(fields: &[DtypeField], itemsize: Itemsize, alignment: Alignment) -> bool {
        let align_of = |dtype: &Dtype| dtype.alignment().as_usize() as Itemsize;
        alignment == Self::max_field_alignment(fields)
            && itemsize.is_multiple_of(alignment.as_usize() as Itemsize)
            && fields
                .iter()
                .all(|f| f.offset.is_multiple_of(align_of(&f.dtype)))
    }

    /// Get the scalar kind of the dtype, if it is a scalar dtype.
    ///
    /// A dtype with `Some` scalar kind can still have an inner shape; see
    /// [`Self::try_to_scalar`].
    #[inline(always)]
    pub const fn scalar_kind(&self) -> Option<ScalarKind> {
        match &self.0 {
            DtypeInner::Scalar { kind, .. } => Some(*kind),
            DtypeInner::StructOwned { .. } | DtypeInner::StructBorrowed { .. } => None,
        }
    }

    /// Get the fields of the dtype, if it is a struct dtype.
    #[inline(always)]
    pub fn fields(&self) -> Option<&[DtypeField]> {
        match &self.0 {
            DtypeInner::Scalar { .. } => None,
            DtypeInner::StructOwned { fields, .. } => Some(fields),
            DtypeInner::StructBorrowed { fields, .. } => Some(fields),
        }
    }

    /// The struct nesting depth: 0 for a scalar, 1 + the deepest field for a struct.
    pub(crate) fn nesting_depth(&self) -> usize {
        self.fields().map_or(0, |fields| {
            1 + fields
                .iter()
                .map(|f| f.dtype.nesting_depth())
                .max()
                .unwrap_or(0)
        })
    }

    /// Get the shape of the dtype.
    ///
    /// Empty shape means a single element of the dtype.
    #[inline(always)]
    pub fn shape(&self) -> &[Itemsize] {
        match &self.0 {
            DtypeInner::Scalar { shape, .. } => shape,
            DtypeInner::StructOwned { shape, .. } => shape,
            DtypeInner::StructBorrowed { shape, .. } => shape,
        }
    }

    const fn shape_mut(&mut self) -> &mut DtypeShape {
        match &mut self.0 {
            DtypeInner::Scalar { shape, .. } => shape,
            DtypeInner::StructOwned { shape, .. } => shape,
            DtypeInner::StructBorrowed { shape, .. } => shape,
        }
    }

    /// Get the itemsize of the dtype.
    ///
    /// With an inner shape, this is the base itemsize times the product of the shape.
    #[inline(always)]
    pub const fn itemsize(&self) -> Itemsize {
        match &self.0 {
            DtypeInner::Scalar { itemsize, .. } => *itemsize,
            DtypeInner::StructOwned { itemsize, .. } => *itemsize,
            DtypeInner::StructBorrowed { itemsize, .. } => *itemsize,
        }
    }

    const fn itemsize_mut(&mut self) -> &mut Itemsize {
        match &mut self.0 {
            DtypeInner::Scalar { itemsize, .. } => itemsize,
            DtypeInner::StructOwned { itemsize, .. } => itemsize,
            DtypeInner::StructBorrowed { itemsize, .. } => itemsize,
        }
    }

    /// Get the alignment of the dtype.
    ///
    /// For scalar dtypes, [`ScalarKind::alignment()`]. For struct dtypes, `1` if packed, or the
    /// maximum alignment of the fields if aligned.
    #[inline(always)]
    pub const fn alignment(&self) -> Alignment {
        match &self.0 {
            DtypeInner::Scalar { alignment, .. } => *alignment,
            DtypeInner::StructOwned { alignment, .. } => *alignment,
            DtypeInner::StructBorrowed { alignment, .. } => *alignment,
        }
    }

    /// Returns whether the dtype is aligned (like C structs) or packed.
    ///
    /// In both layouts the fields are back to back with no padding: each offset is the sum of the
    /// itemsizes of the previous fields, and the itemsize is the sum over all fields. Padding that
    /// a C layout needs must be an explicit field.
    ///
    /// - Packed struct has alignment 1, and its fields can be at any offset. This matches
    ///   `#[repr(C, packed)]` in Rust, and is compatible with packed structs in C, numpy, etc.
    /// - Aligned struct has the maximum alignment of all fields, every field sits at a multiple of
    ///   its own alignment, and the itemsize is a multiple of the struct alignment. This matches
    ///   `#[repr(C)]` in Rust (with any padding as explicit fields), and is compatible with aligned
    ///   structs in C, numpy, etc.
    /// - Custom alignment that doesn't match either of the above layouts is not supported.
    ///
    /// Scalar dtypes are always aligned.
    #[inline]
    pub fn is_aligned(&self) -> bool {
        match &self.0 {
            DtypeInner::Scalar { .. } => true,
            DtypeInner::StructOwned { is_aligned, .. } => *is_aligned,
            DtypeInner::StructBorrowed { is_aligned, .. } => *is_aligned,
        }
    }

    /// The scalar kind, if this is a scalar dtype with no inner shape.
    #[inline(always)]
    pub const fn try_to_scalar(&self) -> Option<ScalarKind> {
        let DtypeInner::Scalar {
            kind,
            itemsize,
            alignment,
            shape,
        } = &self.0
        else {
            return None;
        };
        if !shape.is_empty()
            || *itemsize != kind.itemsize()
            || alignment.as_usize() != kind.alignment().as_usize()
        {
            return None;
        }
        Some(*kind)
    }

    /// Set the inner shape of the dtype, updating the itemsize to
    /// `itemsize * new_shape.product() / old_shape.product()`.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArgument` if the new shape has more than [`DTYPE_NDIM_MAX`] dimensions,
    /// contains a zero dimension, or overflows [`Itemsize`].
    pub fn set_shape(&mut self, shape: &[Itemsize]) -> Result<()> {
        let shape = DtypeShape::from_slice(shape).ok_or_else(|| {
            error!(
                InvalidArgument,
                "Dtype shape length exceeds the maximum supported dim number {}", DTYPE_NDIM_MAX
            )
        })?;
        let shape_prod = shape
            .iter()
            .cloned()
            .try_shape_product()
            .ok_or_else(|| error!(InvalidArgument, "Dtype shape overflow"))?;
        ensure!(
            shape_prod != 0,
            InvalidArgument,
            "Dtype shape has zero elements"
        );
        let current_shape_size = self.shape().iter().cloned().product::<Itemsize>();
        assert!(self.itemsize().is_multiple_of(current_shape_size));
        let base_itemsize = self.itemsize() / current_shape_size;
        *self.itemsize_mut() = base_itemsize
            .checked_mul(shape_prod)
            .ok_or_else(|| error!(InvalidArgument, "Dtype shape overflow"))?;
        *self.shape_mut() = shape;
        Ok(())
    }

    #[inline]
    fn is_eq<const CHECK_ALIGNMENT: bool>(&self, other: &Dtype) -> bool {
        if !(self.itemsize() == other.itemsize() && self.shape() == other.shape()) {
            return false;
        }
        if CHECK_ALIGNMENT && self.alignment() != other.alignment() {
            return false;
        }
        match (self.scalar_kind(), other.scalar_kind()) {
            (Some(scalar1), Some(scalar2)) => scalar1 == scalar2,
            (None, None) => {
                #[inline(never)]
                fn fields_eq<const CHECK_ALIGNMENT: bool>(a: &Dtype, b: &Dtype) -> bool {
                    let (a_fields, b_fields) = (a.fields(), b.fields());
                    let (Some(a_fields), Some(b_fields)) = (a_fields, b_fields) else {
                        return a_fields.is_none() && b_fields.is_none();
                    };
                    if a_fields.len() != b_fields.len() {
                        return false;
                    }
                    a_fields.iter().zip(b_fields).all(|(a, b)| {
                        a.name == b.name
                            && a.offset == b.offset
                            && a.dtype.is_eq::<CHECK_ALIGNMENT>(&b.dtype)
                    })
                }
                // Dtype::eq is a recursive function, because struct dtypes can contain other struct
                // dtypes as fields. Recursive functions are not inlinable, so we add here an
                // inline(never) function, making the eq inlinable.
                // This is critical, as `eq` is in many places in which the arguments are known at
                // compile time, inlining it make the equality check a compile-time constant, which
                // enabled other optimizations.
                fields_eq::<CHECK_ALIGNMENT>(self, other)
            }
            _ => false,
        }
    }

    /// Whether the two dtypes have the same itemsize, inner shape, scalar kind and fields (names,
    /// offsets and equivalent dtypes), ignoring the alignment: e.g. a packed struct and the aligned
    /// struct of the same fields, which NumPy considers equal. `==` compares the alignment too.
    ///
    /// The elements of one can be read as the other with
    /// [`Array::transmute_elements_dyn`](crate::Array::transmute_elements_dyn).
    pub fn is_equivalent(&self, other: &Dtype) -> bool {
        self.is_eq::<false>(other)
    }
}
impl std::fmt::Debug for Dtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut f = f.debug_struct("Dtype");
        match &self.0 {
            DtypeInner::Scalar { kind, .. } => f.field("scalar", kind),
            DtypeInner::StructOwned { fields, .. } => f.field("fields", fields),
            DtypeInner::StructBorrowed { fields, .. } => f.field("fields", fields),
        };
        f.field("shape", &self.shape())
            .field("itemsize", &self.itemsize())
            .field("alignment", &self.alignment())
            .finish()
    }
}
impl std::fmt::Display for Dtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(scalar) = self.try_to_scalar() {
            match scalar {
                ScalarKind::I8 => f.write_str("i8"),
                ScalarKind::I16 => f.write_str("i16"),
                ScalarKind::I32 => f.write_str("i32"),
                ScalarKind::I64 => f.write_str("i64"),
                ScalarKind::U8 => f.write_str("u8"),
                ScalarKind::U16 => f.write_str("u16"),
                ScalarKind::U32 => f.write_str("u32"),
                ScalarKind::U64 => f.write_str("u64"),
                ScalarKind::F16 => f.write_str("f16"),
                ScalarKind::F32 => f.write_str("f32"),
                ScalarKind::F64 => f.write_str("f64"),
                ScalarKind::ComplexF32 => f.write_str("Complex<f32>"),
                ScalarKind::ComplexF64 => f.write_str("Complex<f64>"),
                ScalarKind::Bool8 => f.write_str("bool"),
            }
        } else {
            std::fmt::Debug::fmt(self, f)
        }
    }
}
impl PartialEq for Dtype {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.is_eq::<true>(other)
    }
}

impl ScalarKind {
    /// Get the size of the scalar in bytes.
    #[inline(always)]
    pub const fn itemsize(&self) -> Itemsize {
        match self {
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 => 4,
            Self::I64 => 8,
            Self::U8 => 1,
            Self::U16 => 2,
            Self::U32 => 4,
            Self::U64 => 8,
            Self::F16 => 2,
            Self::F32 => 4,
            Self::F64 => 8,
            Self::ComplexF32 => 8,
            Self::ComplexF64 => 16,
            Self::Bool8 => 1,
        }
    }

    /// Get the alignment of the scalar in bytes.
    #[inline(always)]
    pub const fn alignment(&self) -> Alignment {
        let align = match self {
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 => 4,
            Self::I64 => 8,
            Self::U8 => 1,
            Self::U16 => 2,
            Self::U32 => 4,
            Self::U64 => 8,
            Self::F16 => 2,
            Self::F32 => 4,
            Self::F64 => 8,
            Self::ComplexF32 => 4,
            Self::ComplexF64 => 8,
            Self::Bool8 => 1,
        };
        Alignment::new(align).unwrap()
    }

    /// Check if this scalar is an integer type (signed or unsigned).
    ///
    /// Returns true for `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`.
    #[inline]
    pub fn is_integer(&self) -> bool {
        self.is_signed_integer() || self.is_unsigned_integer()
    }

    /// Check if this scalar is a signed integer type.
    ///
    /// Returns true for `i8`, `i16`, `i32`, `i64`.
    #[inline]
    pub fn is_signed_integer(&self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    /// Check if this scalar is an unsigned integer type.
    ///
    /// Returns true for `u8`, `u16`, `u32`, `u64`.
    #[inline]
    pub fn is_unsigned_integer(&self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    /// Check if this scalar is a floating point type.
    ///
    /// Returns true for `f16`, `f32`, `f64`.
    #[inline]
    pub fn is_float(&self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::F64)
    }

    /// Check if this scalar is a complex type.
    ///
    /// Returns true for `Complex<f32>` and `Complex<f64>`.
    #[inline]
    pub fn is_complex(&self) -> bool {
        matches!(self, Self::ComplexF32 | Self::ComplexF64)
    }

    /// Check if this scalar is a boolean type.
    ///
    /// Returns true for `bool8`.
    #[inline]
    pub fn is_bool(&self) -> bool {
        matches!(self, Self::Bool8)
    }

    /// Try to convert this scalar to a signed integer type, if it is an integer type.
    ///
    /// Returns:
    /// - `Some(I8)` for `I8` and `U8`
    /// - `Some(I16)` for `I16` and `U16`
    /// - `Some(I32)` for `I32` and `U32`
    /// - `Some(I64)` for `I64` and `U64`
    /// - `None` for others
    #[inline]
    pub fn to_signed_integer(&self) -> Option<Self> {
        Some(match self {
            Self::U8 | Self::I8 => Self::I8,
            Self::U16 | Self::I16 => Self::I16,
            Self::U32 | Self::I32 => Self::I32,
            Self::U64 | Self::I64 => Self::I64,
            _ => return None,
        })
    }

    /// Try to convert this scalar to an unsigned integer type, if it is an integer type.
    ///
    /// Returns:
    /// - `Some(U8)` for `I8` and `U8`
    /// - `Some(U16)` for `I16` and `U16`
    /// - `Some(U32)` for `I32` and `U32`
    /// - `Some(U64)` for `I64` and `U64`
    /// - `None` for others
    #[inline]
    pub fn to_unsigned_integer(&self) -> Option<Self> {
        Some(match self {
            Self::I8 | Self::U8 => Self::U8,
            Self::I16 | Self::U16 => Self::U16,
            Self::I32 | Self::U32 => Self::U32,
            Self::I64 | Self::U64 => Self::U64,
            _ => return None,
        })
    }
}
#[allow(unused)]
impl Endianness {
    /// Get the native endianness.
    #[inline(always)]
    pub const fn native() -> Self {
        if cfg!(target_endian = "little") {
            Endianness::Little
        } else {
            Endianness::Big
        }
    }
}

/// The field list of an owned struct dtype.
///
/// It exists only to make the drop `inline(never)`, which breaks the recursive drop of `Dtype`
/// so that dropping `T::DTYPE` can be inlined.
struct OwnedFields(ManuallyDrop<Box<[DtypeField]>>);

impl OwnedFields {
    fn new(fields: Box<[DtypeField]>) -> Self {
        Self(ManuallyDrop::new(fields))
    }
}
impl Drop for OwnedFields {
    #[inline(never)]
    fn drop(&mut self) {
        // SAFETY: `self.0` is dropped exactly once, here, and never read afterwards.
        unsafe { ManuallyDrop::drop(&mut self.0) };
    }
}
impl Clone for OwnedFields {
    fn clone(&self) -> Self {
        Self::new((*self.0).clone())
    }
}
impl std::ops::Deref for OwnedFields {
    type Target = [DtypeField];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl std::fmt::Debug for OwnedFields {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&**self, f)
    }
}

/// A trait for types that can be represented by a [`Dtype`].
///
/// Each array records its element type at runtime as a [`Dtype`]; conversions between
/// type-erased and typed arrays (such as [`ndarray::ArrayBase`]) check it against `T::DTYPE`.
///
/// The trait requires `Copy`, so element types cannot implement `Drop`.
/// A struct field can't be zero-sized either, so the derive rejects one.
///
/// The derive macro [`Dtyped`] implements this trait for structs.
/// ```rust
/// use jix::dtype::{Dtype, Dtyped};
///
/// #[derive(Copy, Clone, Dtyped)]
/// #[repr(C)]
/// struct MyStruct {
///     a: i32,
///     b: u8,
///     _pad: [u8; 3],
/// }
/// let expected_dtype = Dtype::from_fields(vec![
///     ("a".to_string(), 0, i32::DTYPE),
///     ("b".to_string(), 4, u8::DTYPE),
///     ("_pad".to_string(), 5, <[u8; 3]>::DTYPE),
/// ]);
/// assert_eq!(MyStruct::DTYPE, expected_dtype.unwrap());
/// ```
///
/// # No padding
///
/// A `Dtyped` type must not contain padding bytes: every byte of the type has to belong to some
/// field. jix reads elements as raw bytes (to compress them, copy them, write them to disk...), and
/// padding bytes are uninitialized, so reading them is undefined behavior.
///
/// The derive macro rejects a struct with padding at compile time. To use such a struct, add the
/// padding as an explicit field, usually a byte array like `_pad: [u8; N]`, so the bytes are
/// part of the element and always initialized. Alternatively, use `#[repr(C, packed)]`, which has
/// no padding at all.
///
/// ```rust,compile_fail
/// use jix::dtype::Dtyped;
///
/// #[derive(Copy, Clone, Dtyped)]
/// #[repr(C)]
/// struct MyStruct {
///     a: i32,
///     b: u8, // followed by 3 bytes of implicit padding - rejected
/// }
/// ```
///
/// # Safety
///
/// The dtype must match the size, alignment and fields of the type, which for a struct usually
/// means `#[repr(C)]` (aligned) or `#[repr(C, packed)]` (packed). The type must not contain any
/// padding bytes.
///
/// Every bit pattern must be a valid value of the type, as arrays are read from files and foreign
/// buffers without validation. This is why `bool` is not `Dtyped`; use [`bool8`] instead.
///
/// The dtype must be one that [`Dtype::new_struct`] / [`Dtype::set_shape`] accept: the shape has no
/// zero dims, its product fits [`Itemsize`], and a zero-sized dtype has no shape. This is why
/// `[T; N]` is `Dtyped` only for `N > 0` and a non-zero-sized `T`:
///
/// ```rust,compile_fail
/// use jix::dtype::Dtyped;
///
/// let _ = <[u32; 0]>::DTYPE;
/// ```
pub unsafe trait Dtyped: Copy + Send + Sync + Sized + 'static {
    /// Get the dtype representing the type layout and inner fields.
    const DTYPE: Dtype;
}

// Re-export derive macro
pub use jix_macros::Dtyped;

macro_rules! impl_dtyped_scalar {
    ($T:ty, $Kind:ident) => {
        unsafe impl Dtyped for $T {
            const DTYPE: Dtype = Dtype::new_scalar(ScalarKind::$Kind);
        }
    };
}

impl_dtyped_scalar!(i8, I8);
impl_dtyped_scalar!(i16, I16);
impl_dtyped_scalar!(i32, I32);
impl_dtyped_scalar!(i64, I64);
impl_dtyped_scalar!(u8, U8);
impl_dtyped_scalar!(u16, U16);
impl_dtyped_scalar!(u32, U32);
impl_dtyped_scalar!(u64, U64);
#[cfg(feature = "half")]
impl_dtyped_scalar!(f16, F16);
impl_dtyped_scalar!(f32, F32);
impl_dtyped_scalar!(f64, F64);
#[cfg(feature = "num-complex")]
impl_dtyped_scalar!(Complex<f32>, ComplexF32);
#[cfg(feature = "num-complex")]
impl_dtyped_scalar!(Complex<f64>, ComplexF64);
impl_dtyped_scalar!(bool8, Bool8);

unsafe impl<T: Dtyped, const N: usize> Dtyped for [T; N] {
    const DTYPE: Dtype = {
        let mut dtype = T::DTYPE;
        assert!(N > 0, "Dtyped is not supported for zero-length arrays");
        assert!(
            size_of::<T>() > 0,
            "Dtyped is not supported for arrays of zero-sized types"
        );
        assert!(
            N <= Itemsize::MAX as usize,
            "Array size exceeds maximum supported dtype shape size of Itemsize::MAX"
        );
        let n = N as Itemsize;
        dtype.shape_mut().insert_first_const(n);
        *dtype.itemsize_mut() *= n;
        dtype
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn field(name: &'static str, offset: Itemsize, dtype: Dtype) -> DtypeField {
        DtypeField {
            name: Cow::Borrowed(name),
            offset,
            dtype,
        }
    }

    // ---- Scalar dtype basics ----

    #[test]
    fn alignment_rejects_values_that_are_not_a_small_power_of_two() {
        assert!(Alignment::new(0).is_none());
        assert!(Alignment::new(3).is_none());
        assert!(Alignment::new(1 << 16).is_none());
        assert!(Alignment::new(64).is_some());
        let err = Alignment::try_from(3usize).unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::InvalidArgument);
    }

    #[test]
    fn borrowed_struct_dtype_matches_the_derived_one() {
        #[derive(Copy, Clone, Debug, crate::dtype::Dtyped)]
        #[dtyped(crate = "crate")]
        #[repr(C)]
        struct Pair {
            x: i32,
            y: i32,
        }

        static FIELDS: [DtypeField; 2] = [
            field("x", 0, <i32 as Dtyped>::DTYPE),
            field("y", 4, <i32 as Dtyped>::DTYPE),
        ];
        // This is what `#[derive(Dtyped)]` builds, but at run time rather than in a const.
        let built = unsafe {
            Dtype::new_struct_borrowed_unchecked(&FIELDS, 8, Alignment::new(4).unwrap(), true)
        };
        assert_eq!(built, Pair::DTYPE);
        assert!(built.is_aligned());

        // Reshaping goes through the borrowed-struct arms of the shape and itemsize accessors.
        let mut shaped = built.clone();
        shaped.set_shape(&[3]).unwrap();
        assert_eq!(shaped.shape(), &[3]);
        assert_eq!(shaped.itemsize(), 24);
    }

    #[test]
    fn scalar_kind_predicates_and_display() {
        let cases = &[
            // kind, Display text, signed, unsigned, float, complex, bool
            (ScalarKind::I8, "i8", true, false, false, false, false),
            (ScalarKind::I16, "i16", true, false, false, false, false),
            (ScalarKind::I32, "i32", true, false, false, false, false),
            (ScalarKind::I64, "i64", true, false, false, false, false),
            (ScalarKind::U8, "u8", false, true, false, false, false),
            (ScalarKind::U16, "u16", false, true, false, false, false),
            (ScalarKind::U32, "u32", false, true, false, false, false),
            (ScalarKind::U64, "u64", false, true, false, false, false),
            (ScalarKind::F16, "f16", false, false, true, false, false),
            (ScalarKind::F32, "f32", false, false, true, false, false),
            (ScalarKind::F64, "f64", false, false, true, false, false),
            (
                ScalarKind::ComplexF32,
                "Complex<f32>",
                false,
                false,
                false,
                true,
                false,
            ),
            (
                ScalarKind::ComplexF64,
                "Complex<f64>",
                false,
                false,
                false,
                true,
                false,
            ),
            (ScalarKind::Bool8, "bool", false, false, false, false, true),
        ];
        for &(kind, name, signed, unsigned, float, complex, boolean) in cases {
            assert_eq!(Dtype::new_scalar(kind).to_string(), name);
            assert_eq!(kind.is_signed_integer(), signed, "{name}");
            assert_eq!(kind.is_unsigned_integer(), unsigned, "{name}");
            assert_eq!(kind.is_integer(), signed || unsigned, "{name}");
            assert_eq!(kind.is_float(), float, "{name}");
            assert_eq!(kind.is_complex(), complex, "{name}");
            assert_eq!(kind.is_bool(), boolean, "{name}");

            // Both conversions are defined for exactly the integer kinds, and keep the width.
            let (to_signed, to_unsigned) = (kind.to_signed_integer(), kind.to_unsigned_integer());
            assert_eq!(to_signed.is_some(), kind.is_integer(), "{name}");
            assert_eq!(to_unsigned.is_some(), kind.is_integer(), "{name}");
            if let (Some(signed_kind), Some(unsigned_kind)) = (to_signed, to_unsigned) {
                assert!(signed_kind.is_signed_integer(), "{name}");
                assert!(unsigned_kind.is_unsigned_integer(), "{name}");
                assert_eq!(signed_kind.itemsize(), kind.itemsize(), "{name}");
                assert_eq!(unsigned_kind.itemsize(), kind.itemsize(), "{name}");
            }
        }
    }

    #[test]
    fn struct_dtype_never_equals_a_scalar_of_the_same_layout() {
        #[derive(Copy, Clone, Debug, crate::dtype::Dtyped)]
        #[dtyped(crate = "crate")]
        #[repr(C)]
        struct OneI64 {
            a: i64,
        }

        // Same itemsize, alignment and shape, so equality comes down to struct-vs-scalar.
        assert_eq!(OneI64::DTYPE.itemsize(), i64::DTYPE.itemsize());
        assert_eq!(OneI64::DTYPE.alignment(), i64::DTYPE.alignment());
        assert_ne!(OneI64::DTYPE, i64::DTYPE);
    }

    #[test]
    fn scalar_itemsize_and_alignment() {
        let cases: &[(ScalarKind, Itemsize, /* alignment */ usize)] = &[
            (ScalarKind::I8, 1, 1),
            (ScalarKind::I16, 2, 2),
            (ScalarKind::I32, 4, 4),
            (ScalarKind::I64, 8, 8),
            (ScalarKind::U8, 1, 1),
            (ScalarKind::U16, 2, 2),
            (ScalarKind::U32, 4, 4),
            (ScalarKind::U64, 8, 8),
            (ScalarKind::F16, 2, 2),
            (ScalarKind::F32, 4, 4),
            (ScalarKind::F64, 8, 8),
            (ScalarKind::ComplexF32, 8, 4),
            (ScalarKind::ComplexF64, 16, 8),
            (ScalarKind::Bool8, 1, 1),
        ];
        for &(kind, expected_size, expected_align) in cases {
            let expected_align = Alignment::new(expected_align).unwrap();
            let d = Dtype::new_scalar(kind);
            assert_eq!(d.itemsize(), expected_size, "{kind:?} itemsize");
            assert_eq!(d.alignment(), expected_align, "{kind:?} alignment");
            assert_eq!(d.shape(), &[] as &[Itemsize], "{kind:?} shape");
            assert_eq!(d.scalar_kind(), Some(kind), "{kind:?} scalar_kind");
            assert!(d.fields().is_none(), "{kind:?} fields should be None");
        }
    }

    #[test]
    fn scalar_equality() {
        assert_eq!(i32::DTYPE, i32::DTYPE);
        assert_ne!(i32::DTYPE, i64::DTYPE);
        assert_ne!(i32::DTYPE, u32::DTYPE);
        assert_ne!(i32::DTYPE, f64::DTYPE);
    }

    // ---- Array dtype ----

    #[test]
    fn array_prepends_shape_and_scales_itemsize() {
        let d = <[f64; 77] as Dtyped>::DTYPE;
        assert_eq!(d.shape(), &[77]);
        assert_eq!(d.itemsize(), 77 * 8);
        assert_eq!(d.alignment().as_usize(), 8);
        assert_eq!(d.scalar_kind(), Some(ScalarKind::F64));
    }

    #[test]
    fn nested_array_accumulates_shape() {
        let d = <[[i32; 3]; 2] as Dtyped>::DTYPE;
        assert_eq!(d.shape(), &[2, 3]);
        assert_eq!(d.itemsize(), 2 * 3 * 4);
        assert_eq!(d.alignment().as_usize(), 4);
    }

    #[test]
    fn array_size_1_has_shape() {
        let d = <[u8; 1] as Dtyped>::DTYPE;
        assert_eq!(d.shape(), &[1]);
        assert_eq!(d.itemsize(), 1);
    }

    // ---- from_fields ----

    #[test]
    fn from_fields_detects_packed_layout() {
        // u8 at 0, f64 at 1: contiguous -> packed
        let dtype = Dtype::from_fields(vec![
            ("a".to_string(), 0, u8::DTYPE),
            ("b".to_string(), 1, f64::DTYPE),
        ])
        .unwrap();
        assert_eq!(dtype.itemsize(), 9);
        assert_eq!(dtype.alignment().as_usize(), 1);
        let fields = dtype.fields().unwrap();
        assert_eq!(fields[0], field("a", 0, u8::DTYPE));
        assert_eq!(fields[1], field("b", 1, f64::DTYPE));
    }

    #[test]
    fn from_fields_detects_aligned_layout() {
        // u8 at 0, explicit 7 byte pad, f64 at 8: every field at its alignment -> aligned
        let dtype = Dtype::from_fields(vec![
            ("a".to_string(), 0, u8::DTYPE),
            ("_pad".to_string(), 1, <[u8; 7]>::DTYPE),
            ("b".to_string(), 8, f64::DTYPE),
        ])
        .unwrap();
        assert_eq!(dtype.itemsize(), 16);
        assert_eq!(dtype.alignment().as_usize(), 8);
        assert!(dtype.is_aligned());
    }

    #[test]
    fn from_fields_padding_between_fields_errors() {
        // u8 at 0, f64 at 8: bytes 1..8 are not covered by any field.
        let result = Dtype::from_fields(vec![
            ("a".to_string(), 0, u8::DTYPE),
            ("b".to_string(), 8, f64::DTYPE),
        ]);
        assert!(result.is_err());
    }

    #[test]
    fn from_fields_zero_sized_field_errors() {
        let empty = Dtype::from_fields(vec![]).unwrap();
        for offset in [0, 4] {
            let result = Dtype::from_fields(vec![
                ("a".to_string(), 0, i32::DTYPE),
                ("z".to_string(), offset, empty.clone()),
            ]);
            assert!(result.is_err());
        }
    }

    #[test]
    fn packed_and_aligned_struct_are_equivalent() {
        let fields = |inner: Dtype| {
            vec![
                ("a".to_string(), 0, i32::DTYPE),
                ("b".to_string(), 4, inner),
            ]
        };
        let align = |a| Alignment::new(a).unwrap();
        let inner_packed = Dtype::new_struct(fields(f32::DTYPE), &[], 8, align(1)).unwrap();
        let inner_aligned = Dtype::new_struct(fields(f32::DTYPE), &[], 8, align(4)).unwrap();
        let packed = Dtype::new_struct(fields(inner_packed), &[], 12, align(1)).unwrap();
        let aligned = Dtype::new_struct(fields(inner_aligned), &[], 12, align(4)).unwrap();
        assert_ne!(packed, aligned);
        assert!(packed.is_equivalent(&aligned));
        assert!(i32::DTYPE.is_equivalent(&i32::DTYPE));
        assert!(!i32::DTYPE.is_equivalent(&u32::DTYPE));
        let renamed = Dtype::from_fields(vec![
            ("a".to_string(), 0, i32::DTYPE),
            ("c".to_string(), 4, f32::DTYPE),
        ])
        .unwrap();
        assert!(!renamed.is_equivalent(&Dtype::from_fields(fields(f32::DTYPE)).unwrap()));
    }

    #[test]
    fn from_fields_overlapping_fields_errors() {
        let result = Dtype::from_fields(vec![
            ("a".to_string(), 0, i32::DTYPE),
            ("b".to_string(), 2, i32::DTYPE),
        ]);
        assert!(result.is_err());
    }

    #[test]
    fn from_fields_ambiguous_single_field_detected_as_aligned() {
        // Single field: packed and aligned offsets are identical.
        // from_fields tries aligned first, so it always returns the aligned layout.
        let dtype = Dtype::from_fields(vec![("x".to_string(), 0, f64::DTYPE)]).unwrap();
        assert_eq!(dtype.itemsize(), 8);
        assert_eq!(dtype.alignment().as_usize(), 8);
    }

    #[test]
    fn from_fields_i32_u8_without_tail_padding_is_packed() {
        // { a: i32 at 0, b: u8 at 4 } - an aligned layout would need 3 bytes of tail padding, which
        // is not allowed, so the only valid layout is packed with itemsize 5.
        let dtype = Dtype::from_fields(vec![
            ("a".to_string(), 0, i32::DTYPE),
            ("b".to_string(), 4, u8::DTYPE),
        ])
        .unwrap();
        assert_eq!(dtype.alignment().as_usize(), 1);
        assert_eq!(dtype.itemsize(), 5);
        assert!(!dtype.is_aligned());
    }

    #[test]
    fn from_fields_ambiguous_i32_i32_detected_as_aligned() {
        // { a: i32 at 0, b: i32 at 4 } - valid both as packed (alignment 1) and aligned
        // (alignment 4). from_fields prefers aligned; use new_struct() for the packed one.
        let dtype = Dtype::from_fields(vec![
            ("a".to_string(), 0, i32::DTYPE),
            ("b".to_string(), 4, i32::DTYPE),
        ])
        .unwrap();
        assert_eq!(dtype.alignment().as_usize(), 4);
        assert_eq!(dtype.itemsize(), 8);
        assert!(dtype.is_aligned());
    }

    #[test]
    fn from_fields_sorts_by_offset() {
        // Fields given in reverse order - result should be sorted ascending by offset.
        let dtype = Dtype::from_fields(vec![
            ("b".to_string(), 1, f32::DTYPE),
            ("a".to_string(), 0, u8::DTYPE),
        ])
        .unwrap();
        let fields = dtype.fields().unwrap();
        assert_eq!(fields[0].name, "a");
        assert_eq!(fields[0].offset, 0);
        assert_eq!(fields[1].name, "b");
        assert_eq!(fields[1].offset, 1);
    }

    #[test]
    fn from_fields_duplicate_names_errors() {
        let result = Dtype::from_fields(vec![
            ("x".to_string(), 0, i32::DTYPE),
            ("x".to_string(), 4, i32::DTYPE),
        ]);
        assert!(result.is_err());
    }

    #[test]
    fn from_fields_invalid_offsets_errors() {
        // Offset 3 for f64 is neither packed (would be 1) nor aligned (would be 8).
        let result = Dtype::from_fields(vec![
            ("a".to_string(), 0, u8::DTYPE),
            ("b".to_string(), 3, f64::DTYPE),
        ]);
        assert!(result.is_err());
    }

    #[test]
    fn from_fields_itemsize_overflow_errors() {
        let result = Dtype::from_fields(vec![
            ("a".to_string(), 0, <[u8; 65000]>::DTYPE),
            ("b".to_string(), 65000, <[u8; 1000]>::DTYPE),
        ]);
        assert!(result.is_err());
        let result = Dtype::from_fields(vec![("x".to_string(), u16::MAX, u16::DTYPE)]);
        assert!(result.is_err());
    }

    // ---- new_struct ----

    #[test]
    fn new_struct_duplicate_names_errors() {
        let result = Dtype::new_struct(
            vec![
                ("x".to_string(), 0, i32::DTYPE),
                ("x".to_string(), 4, i32::DTYPE),
            ],
            &[],
            8,
            4.try_into().unwrap(),
        );
        assert!(result.is_err());
    }

    #[test]
    fn new_struct_packed_explicit() {
        // Disambiguate the i32+i32 case: explicitly request packed layout.
        let dtype = Dtype::new_struct(
            vec![
                ("a".to_string(), 0, i32::DTYPE),
                ("b".to_string(), 4, i32::DTYPE),
            ],
            &[],
            8,
            1.try_into().unwrap(),
        )
        .unwrap();
        assert_eq!(dtype.itemsize(), 8);
        assert_eq!(dtype.alignment().as_usize(), 1);
        assert!(!dtype.is_aligned());
    }

    #[test]
    fn new_struct_aligned_explicit() {
        // The C layout of { i32, u8 } with its tail padding as an explicit field.
        let dtype = Dtype::new_struct(
            vec![
                ("a".to_string(), 0, i32::DTYPE),
                ("b".to_string(), 4, u8::DTYPE),
                ("_pad".to_string(), 5, <[u8; 3]>::DTYPE),
            ],
            &[],
            8,
            4.try_into().unwrap(),
        )
        .unwrap();
        assert_eq!(dtype.itemsize(), 8);
        assert_eq!(dtype.alignment().as_usize(), 4);
        assert!(dtype.is_aligned());
    }

    #[test]
    fn new_struct_trailing_padding_errors() {
        // The C layout of { i32, u8 } has 3 bytes of tail padding that no field covers.
        assert!(
            Dtype::new_struct(
                vec![
                    ("a".to_string(), 0, i32::DTYPE),
                    ("b".to_string(), 4, u8::DTYPE),
                ],
                &[],
                8,
                4.try_into().unwrap(),
            )
            .is_err()
        );
    }

    #[test]
    fn new_struct_padding_between_fields_errors() {
        // u8 at 0, f32 at 4: bytes 1..4 are padding.
        assert!(
            Dtype::new_struct(
                vec![
                    ("a".to_string(), 0, u8::DTYPE),
                    ("b".to_string(), 4, f32::DTYPE),
                ],
                &[],
                8,
                4.try_into().unwrap(),
            )
            .is_err()
        );
    }

    #[test]
    fn new_struct_aligned_with_misaligned_field_errors() {
        // No padding, but `b` at offset 1 is not a multiple of its alignment, so the layout is
        // only valid as packed.
        assert!(
            Dtype::new_struct(
                vec![
                    ("a".to_string(), 0, u8::DTYPE),
                    ("b".to_string(), 1, f32::DTYPE),
                    ("_pad".to_string(), 5, <[u8; 3]>::DTYPE),
                ],
                &[],
                8,
                4.try_into().unwrap(),
            )
            .is_err()
        );
    }

    #[test]
    fn new_struct_with_multidim_shape() {
        let dtype = Dtype::new_struct(
            vec![("a".to_string(), 0, u8::DTYPE)],
            &[2, 3],
            6, // 2*3*1
            1.try_into().unwrap(),
        )
        .unwrap();
        assert_eq!(dtype.shape(), &[2, 3]);
        assert_eq!(dtype.itemsize(), 6);
    }

    #[test]
    fn new_struct_shape_zero_errors() {
        assert!(
            Dtype::new_struct(
                vec![("a".to_string(), 0, u8::DTYPE)],
                &[0],
                0,
                1.try_into().unwrap()
            )
            .is_err()
        );
    }

    #[test]
    fn new_struct_too_many_dims_errors() {
        // DTYPE_NDIM_MAX = 4; five dimensions must be rejected.
        assert!(
            Dtype::new_struct(
                vec![("a".to_string(), 0, u8::DTYPE)],
                &[1, 1, 1, 1, 1],
                1,
                1.try_into().unwrap(),
            )
            .is_err()
        );
    }

    #[test]
    fn new_struct_max_dims_works() {
        // Exactly DTYPE_NDIM_MAX = 4 dimensions should succeed.
        let dtype = Dtype::new_struct(
            vec![("a".to_string(), 0, u8::DTYPE)],
            &[1, 2, 3, 4],
            24, // 1*2*3*4
            1.try_into().unwrap(),
        )
        .unwrap();
        assert_eq!(dtype.shape(), &[1, 2, 3, 4]);
        assert_eq!(dtype.itemsize(), 24);
    }

    #[test]
    fn new_struct_itemsize_not_multiple_of_shape_errors() {
        // shape=[3], element must be 4 bytes (i32), total must be 12; 10 is not valid.
        assert!(
            Dtype::new_struct(
                vec![("a".to_string(), 0, i32::DTYPE)],
                &[3],
                10,
                4.try_into().unwrap()
            )
            .is_err()
        );
    }

    #[test]
    fn new_struct_wrong_alignment_errors() {
        // f64 field requires alignment 8; declaring alignment 4 is rejected as invalid offsets
        // (alignment 4 matches neither packed=1 nor aligned=8 layout).
        assert!(
            Dtype::new_struct(
                vec![("a".to_string(), 0, f64::DTYPE)],
                &[],
                8,
                4.try_into().unwrap()
            )
            .is_err()
        );
    }

    #[test]
    fn new_struct_packed_wrong_offset_errors() {
        // Packed struct (alignment=1): b must be at offset 4, not 5.
        assert!(
            Dtype::new_struct(
                vec![
                    ("a".to_string(), 0, i32::DTYPE),
                    ("b".to_string(), 5, u8::DTYPE),
                ],
                &[],
                6,
                1.try_into().unwrap(),
            )
            .is_err()
        );
    }

    #[test]
    fn new_struct_itemsize_too_small_errors() {
        // Packed i32+u8 must be exactly 5; declaring 4 makes the fields overrun the itemsize.
        assert!(
            Dtype::new_struct(
                vec![
                    ("a".to_string(), 0, i32::DTYPE),
                    ("b".to_string(), 4, u8::DTYPE),
                ],
                &[],
                4,
                1.try_into().unwrap(),
            )
            .is_err()
        );
    }

    // ---- Derive macro ----

    #[derive(Copy, Clone, Dtyped)]
    #[dtyped(crate = "crate")]
    #[repr(C)]
    struct SimpleStruct {
        a: u8,
        _pad0: [u8; 3],
        b: f32,
        c: i16,
        _pad1: [u8; 2],
    }

    #[test]
    fn derive_simple_struct() {
        let dtype = SimpleStruct::DTYPE;
        assert_eq!(dtype.itemsize() as usize, size_of::<SimpleStruct>());
        assert_eq!(
            dtype.alignment().as_usize(),
            std::mem::align_of::<SimpleStruct>()
        );
        assert_eq!(dtype.itemsize(), 12);
        assert_eq!(dtype.alignment().as_usize(), 4);
        assert_eq!(dtype.shape(), &[]);
        let fields = dtype.fields().unwrap();
        assert_eq!(fields.len(), 5);
        assert_eq!(fields[0], field("a", 0, u8::DTYPE));
        assert_eq!(fields[1], field("_pad0", 1, <[u8; 3]>::DTYPE));
        assert_eq!(fields[2], field("b", 4, f32::DTYPE));
        assert_eq!(fields[3], field("c", 8, i16::DTYPE));
        assert_eq!(fields[4], field("_pad1", 10, <[u8; 2]>::DTYPE));
    }

    #[derive(Copy, Clone, Dtyped)]
    #[dtyped(crate = "crate")]
    #[repr(C, packed)]
    struct PackedStruct {
        a: u8,
        b: f32,
        c: i16,
    }

    #[test]
    fn derive_packed_struct() {
        let dtype = PackedStruct::DTYPE;
        assert_eq!(dtype.itemsize() as usize, size_of::<PackedStruct>());
        assert_eq!(
            dtype.alignment().as_usize(),
            std::mem::align_of::<PackedStruct>()
        );
        assert_eq!(dtype.itemsize(), 7);
        assert_eq!(dtype.alignment().as_usize(), 1);
        assert_eq!(dtype.shape(), &[]);
        let fields = dtype.fields().unwrap();
        assert_eq!(fields.len(), 3);
        assert_eq!(fields[0], field("a", 0, u8::DTYPE));
        assert_eq!(fields[1], field("b", 1, f32::DTYPE));
        assert_eq!(fields[2], field("c", 5, i16::DTYPE));
    }

    #[derive(Copy, Clone, Dtyped)]
    #[dtyped(crate = "crate")]
    #[repr(transparent)]
    struct NewtypeWrapper(SimpleStruct);

    #[test]
    fn derive_transparent_newtype() {
        assert_eq!(NewtypeWrapper::DTYPE, SimpleStruct::DTYPE);
        assert_eq!(
            NewtypeWrapper::DTYPE.itemsize() as usize,
            size_of::<NewtypeWrapper>()
        );
    }

    #[derive(Copy, Clone, Dtyped)]
    #[dtyped(crate = "crate")]
    #[repr(C)]
    struct NestedStruct {
        a: SimpleStruct,
        _pad: [u8; 4],
        b: f64,
    }

    #[test]
    fn derive_nested_struct() {
        let dtype = NestedStruct::DTYPE;
        assert_eq!(dtype.itemsize() as usize, size_of::<NestedStruct>());
        assert_eq!(
            dtype.alignment().as_usize(),
            std::mem::align_of::<NestedStruct>()
        );
        // SimpleStruct: 12 bytes, align 4. f64: 8 bytes, align 8.
        // a at 0, _pad at 12, b at 16, total 24
        assert_eq!(dtype.itemsize(), 24);
        assert_eq!(dtype.alignment().as_usize(), 8);
        let fields = dtype.fields().unwrap();
        assert_eq!(fields[0], field("a", 0, SimpleStruct::DTYPE));
        assert_eq!(fields[1], field("_pad", 12, <[u8; 4]>::DTYPE));
        assert_eq!(fields[2], field("b", 16, f64::DTYPE));
    }

    #[derive(Copy, Clone, Dtyped)]
    #[dtyped(crate = "crate")]
    #[repr(C)]
    struct ArrayFieldStruct {
        a: [i32; 3],
    }

    #[test]
    fn derive_struct_with_array_field() {
        let dtype = ArrayFieldStruct::DTYPE;
        assert_eq!(dtype.itemsize() as usize, size_of::<ArrayFieldStruct>());
        assert_eq!(
            dtype.alignment().as_usize(),
            std::mem::align_of::<ArrayFieldStruct>()
        );
        assert_eq!(dtype.itemsize(), 12);
        assert_eq!(dtype.alignment().as_usize(), 4);
        let fields = dtype.fields().unwrap();
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].name, "a");
        assert_eq!(fields[0].offset, 0);
        // The field dtype should carry the array shape.
        assert_eq!(fields[0].dtype.shape(), &[3]);
        assert_eq!(fields[0].dtype.itemsize(), 12);
        assert_eq!(fields[0].dtype.scalar_kind(), Some(ScalarKind::I32));
    }

    #[derive(Copy, Clone, Dtyped)]
    #[dtyped(crate = "crate")]
    #[repr(C)]
    struct DeepNested {
        inner: NestedStruct,
        x: u32,
        _pad: [u8; 4],
    }

    #[test]
    fn derive_deeply_nested_struct() {
        let dtype = DeepNested::DTYPE;
        assert_eq!(dtype.itemsize() as usize, size_of::<DeepNested>());
        assert_eq!(
            dtype.alignment().as_usize(),
            std::mem::align_of::<DeepNested>()
        );
        // NestedStruct: 24 bytes, align 8. u32: 4 bytes, align 4.
        // inner at 0, x at 24, _pad at 28, total 32
        assert_eq!(dtype.itemsize(), 32);
        assert_eq!(dtype.alignment().as_usize(), 8);
        let fields = dtype.fields().unwrap();
        assert_eq!(fields[0], field("inner", 0, NestedStruct::DTYPE));
        assert_eq!(fields[1], field("x", 24, u32::DTYPE));
        assert_eq!(fields[2], field("_pad", 28, <[u8; 4]>::DTYPE));
    }

    // ---- set_shape ----

    #[test]
    fn set_shape_on_scalar_sets_shape_and_scales_itemsize() {
        let mut d = i32::DTYPE;
        assert_eq!(d.shape(), &[] as &[Itemsize]);
        assert_eq!(d.itemsize(), 4);
        d.set_shape(&[3, 2]).unwrap();
        assert_eq!(d.shape(), &[3, 2]);
        assert_eq!(d.itemsize(), 4 * 3 * 2);
        assert_eq!(d.alignment().as_usize(), 4);
        assert_eq!(d.scalar_kind(), Some(ScalarKind::I32));
    }

    #[test]
    fn set_shape_empty_resets_to_scalar() {
        let mut d = <[u8; 5] as Dtyped>::DTYPE;
        assert_eq!(d.shape(), &[5]);
        assert_eq!(d.itemsize(), 5);
        d.set_shape(&[]).unwrap();
        assert_eq!(d.shape(), &[] as &[Itemsize]);
        assert_eq!(d.itemsize(), 1);
    }

    #[test]
    fn set_shape_replaces_existing_shape() {
        let mut d = <[[f32; 4]; 2] as Dtyped>::DTYPE;
        assert_eq!(d.shape(), &[2, 4]);
        assert_eq!(d.itemsize(), 2 * 4 * 4);
        d.set_shape(&[10]).unwrap();
        assert_eq!(d.shape(), &[10]);
        assert_eq!(d.itemsize(), 10 * 4);
    }

    #[test]
    fn set_shape_zero_dimension_errors() {
        let mut d = i32::DTYPE;
        assert!(d.set_shape(&[0]).is_err());
        assert!(d.set_shape(&[3, 0, 1]).is_err());
    }

    #[test]
    fn set_shape_too_many_dims_errors() {
        let mut d = u8::DTYPE;
        assert!(d.set_shape(&[1, 1, 1, 1, 1]).is_err());
    }

    #[test]
    fn set_shape_max_dims_succeeds() {
        let mut d = u8::DTYPE;
        d.set_shape(&[1, 1, 1, 1]).unwrap();
        assert_eq!(d.shape(), &[1, 1, 1, 1]);
        assert_eq!(d.itemsize(), 1);
    }

    #[test]
    fn set_shape_overflow_errors() {
        let mut d = u8::DTYPE;
        assert!(d.set_shape(&[Itemsize::MAX, Itemsize::MAX]).is_err());
    }

    #[test]
    fn dtyped_array_of_max_len() {
        let mut d = u8::DTYPE;
        d.set_shape(&[Itemsize::MAX]).unwrap();
        assert_eq!(<[u8; Itemsize::MAX as usize]>::DTYPE, d);
    }

    // ---- Zero-itemsize dtypes ----

    #[test]
    fn empty_struct_has_zero_itemsize() {
        let d = Dtype::from_fields(vec![]).unwrap();
        assert_eq!(d.itemsize(), 0);
        assert_eq!(d.alignment().as_usize(), 1);
        assert_eq!(d.shape(), &[] as &[Itemsize]);
        assert_eq!(d.fields().unwrap(), &[]);
        assert!(d.is_aligned());
        assert_eq!(d.scalar_kind(), None);
    }

    #[test]
    fn empty_struct_new_struct_matches_from_fields() {
        let explicit = Dtype::new_struct(Vec::new(), &[], 0, Alignment::new(1).unwrap()).unwrap();
        assert_eq!(explicit.itemsize(), 0);
        assert_eq!(explicit, Dtype::from_fields(vec![]).unwrap());
    }

    #[test]
    fn empty_struct_with_inner_shape() {
        // itemsize 0 is a multiple of any shape product, so an inner shape is still allowed.
        let d = Dtype::new_struct(Vec::new(), &[3, 4], 0, Alignment::new(1).unwrap()).unwrap();
        assert_eq!(d.itemsize(), 0);
        assert_eq!(d.shape(), &[3, 4]);
    }

    #[test]
    fn set_shape_keeps_empty_struct_at_zero_itemsize() {
        let mut d = Dtype::from_fields(vec![]).unwrap();
        d.set_shape(&[2, 3]).unwrap();
        assert_eq!(d.shape(), &[2, 3]);
        assert_eq!(d.itemsize(), 0);
    }

    #[test]
    fn derived_empty_struct_has_zero_itemsize() {
        #[derive(Copy, Clone, Dtyped)]
        #[dtyped(crate = "crate")]
        #[repr(C)]
        struct Empty {}

        assert_eq!(Empty::DTYPE.itemsize(), 0);
        assert_eq!(size_of::<Empty>(), 0);
        assert_eq!(Empty::DTYPE.fields().unwrap(), &[]);
        assert_eq!(Empty::DTYPE, Dtype::from_fields(vec![]).unwrap());
    }
}
