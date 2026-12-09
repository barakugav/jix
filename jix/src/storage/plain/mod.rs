use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::DimArray;
use crate::dtype::Dtype;
use crate::storage::params::ArraySpecOwned;
use crate::util::SendSync;

mod construct;
pub(crate) use construct::strides_from_ndarray;

mod read;

mod methods;
pub use methods::*;

mod write;

mod data;
pub use data::*;

/// Storage type that provides a zero-copy view into an arbitrary strided buffer.
///
/// `PlainBase` lets uncompressed data be the storage of an `Array`, unlike the block-compressed
/// [`Compact`](crate::storage::Compact). It is useful when regular ndarrays need to behave like
/// `Array`, for example to participate in math operations with compressed arrays.
///
/// `PlainBase<A, ...>` holds a raw pointer into a buffer owned by `A`, together with a
/// per-dimension shape and byte strides. The buffer may be laid out in any order (C-contiguous,
/// Fortran-contiguous, transposed, sliced with gaps, etc.): a pull read lends a view of the
/// requested sub-region at these strides, and a push read copies it into the destination.
///
/// The type parameter `A` is the *owner* of the underlying memory, a [`PlainData`]; keeping it
/// alongside the pointer keeps the data valid. If it is also a [`PlainDataMut`], the data can be
/// written in place, e.g. by [`Array::assign_array`](crate::Array::assign_array). Most code uses
/// one of these types:
///
/// * [`Plain<ET>`] - owns the data allocation, a [`PlainDataOwned`] (see
///   [`Array::plain_ndarray`](crate::Array::plain_ndarray)).
/// * [`PlainView<'a, ET>`] - borrows the data, [`PlainDataView<'a>`] is a marker for the borrowed
///   allocation (see [`Array::plain_ndarray_ref`](crate::Array::plain_ndarray_ref)).
/// * [`PlainViewMut<'a, ET>`] - borrows the data mutably, with the marker
///   [`PlainDataViewMut<'a>`] (see [`Array::plain_ndarray_ref_mut`](crate::Array::plain_ndarray_ref_mut)).
///
/// Other owners, e.g. a Python object keeping a NumPy buffer alive, use `PlainBase` directly
/// through [`PlainBase::new`].
///
/// Its data is accessible directly, without a copy, through methods of `Array`, e.g.
/// [`Array::data_ptr`](crate::Array::data_ptr).
///
/// `ET: ElementType` tracks the element type at the type level and follows the same semantics as
/// [`Compact<ET>`](crate::storage::Compact): the ndarray constructors give e.g. `Plain<f32>`,
/// while [`PlainBase::new`] and [`Array::plain_ndarray_ptr`](crate::Array::plain_ndarray_ptr)
/// start from a runtime [`Dtype`].
///
/// # Examples
///
/// Mix a plain array with a compressed array in an element-wise operation:
///
/// ```
/// # use jix::Array;
/// use ndarray::array;
///
/// let nd_compact = array![[1.0f32, 2.0], [3.0, 4.0]];
/// let compact = Array::compact_ndarray(&nd_compact)?;
///
/// let nd_plain = array![[10.0f32, 20.0], [30.0, 40.0]];
/// let plain = Array::plain_ndarray(nd_plain)?;
///
/// // The result is computed lazily - no data is read until to_ndarray() is called.
/// let result = (compact + plain).to_ndarray()?;
/// assert_eq!(result, array![[11.0f32, 22.0], [33.0, 44.0]]);
/// # Ok::<(), jix::Error>(())
/// ```
pub struct PlainBase<A: PlainData, ET> {
    #[allow(unused)]
    allocation: A,

    data: SendSync<NonNull<u8>>,
    shape: DimArray<u64>,
    strides: DimArray<usize>, // in bytes
    dtype: Dtype,
    element_type: PhantomData<ET>,
    spec: ArraySpecOwned,
}

/// Uncompressed nd-array storage that owns its data.
///
/// A [`PlainBase`] (see there for details) that owns the heap allocation of the data.
/// Created by [`Array::plain_ndarray`](crate::Array::plain_ndarray) and
/// [`Array::to_plain`](crate::Array::to_plain).
///
/// Its data can be accessed directly, without a copy, through methods of `Array`, e.g.
/// [`Array::data_ptr`](crate::Array::data_ptr), and written in place, e.g. by
/// [`Array::assign_array`](crate::Array::assign_array).
pub type Plain<ET> = PlainBase<PlainDataOwned, ET>;

/// Uncompressed nd-array storage that borrows its data.
///
/// A [`PlainBase`] (see there for details) that borrows the data for the lifetime `'a` instead of
/// owning it.
///
/// Created by [`Array::plain_ndarray_ref`](crate::Array::plain_ndarray_ref),
/// [`Array::plain_ndarray_view`](crate::Array::plain_ndarray_view),
/// [`Array::plain_ndarray_ptr`](crate::Array::plain_ndarray_ptr) and
/// [`Array::plain_view`](crate::Array::plain_view).
///
/// Its data is accessible directly, without a copy, through methods of `Array`, e.g.
/// [`Array::data_ptr`](crate::Array::data_ptr).
pub type PlainView<'a, ET> = PlainBase<PlainDataView<'a>, ET>;

/// Uncompressed nd-array storage that borrows its data mutably.
///
/// A [`PlainBase`] (see there for details) that borrows the data mutably for the lifetime `'a`,
/// so it can be mutated in place, e.g. by [`Array::assign_array`](crate::Array::assign_array).
///
/// Created by [`Array::plain_ndarray_ref_mut`](crate::Array::plain_ndarray_ref_mut),
/// [`Array::plain_ndarray_view_mut`](crate::Array::plain_ndarray_view_mut),
/// [`Array::plain_ndarray_ptr_mut`](crate::Array::plain_ndarray_ptr_mut) and
/// [`Array::plain_view_mut`](crate::Array::plain_view_mut).
///
/// Creating one from an ndarray is `unsafe`: reads and writes cover the bytes between the elements
/// too, so no other view may access them while the array lives (see
/// [`Array::plain_ndarray_ref_mut`](crate::Array::plain_ndarray_ref_mut)).
///
/// Its data is accessible directly, without a copy, through methods of `Array`, e.g.
/// [`Array::data_ptr_mut`](crate::Array::data_ptr_mut).
pub type PlainViewMut<'a, ET> = PlainBase<PlainDataViewMut<'a>, ET>;
