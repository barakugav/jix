use crate::dtype::{Dtype, Dtyped};
use crate::error::{Result, check_dtype};
use crate::ops::{ElementwisePipeline, OperandTyped};
use crate::storage::{
    ArraySpec, ArrayStorageInfo, CompactView, Index, LockToken, OutBuf, PlainStorageMethods,
    PlainView, StorageGuard, StridedBuf,
};
use crate::{Context, ElementType, TypeDyn};

/// The backing data source of an [`Array<S>`](crate::Array).
///
/// `Array<S>` is generic over its storage `S: StorageBase`, which provides three main things: the
/// array's shape, its element dtype, and reading any rectangular sub-region into a byte buffer.
/// Everything else - slicing, reshaping, arithmetic, reductions - is built on these three methods.
///
/// # Primary storage backends
///
/// The block-compressed backends [`Compact`](crate::storage::Compact) (heap-allocated) and
/// [`CompactMmap`](crate::storage::CompactMmap) (memory-mapped file) store the array as
/// independently compressed nd-blocks, the primary on-disk format.
///
/// # Adapter
///
/// [`Plain`](crate::storage::Plain) wraps a contiguous or strided in-memory buffer, so regular
/// Rust/ndarray data can be combined with compact arrays.
///
/// # Lazy operation views
///
/// Every operation on an `Array<S>` returns a new `Array` whose storage wraps the
/// original, applying the transformation lazily on each `read_data` call:
///
/// ```text
/// arr.neg()                  -> Array<Neg<S>>
/// arr.reshape(new_shape)     -> Array<Reshape<S>>
/// arr.permute_dims(dims)     -> Array<PermuteDims<S>>
/// arr1.add(arr2)             -> Array<Add<S1, S2>>
/// arr.sum(dim)               -> Array<Sum<S>>
/// arr.cast::<f32>()          -> Array<Cast<S, f32>>
/// ```
///
/// No data is copied or computed until `read_data` is called. At that point the index
/// transformation propagates inward through the storage chain and only the minimum
/// required data is read from the innermost backend.
///
/// # Static dispatch
///
/// Because `Array<S>` is monomorphized over `S` at compile time, chains of operations
/// carry zero heap allocation or virtual dispatch overhead. The full static type of an
/// expression - e.g. `Array<Add<Neg<S1>, Reshape<S2>>>` - is resolved by the compiler.
pub trait StorageBase: crate::util::Sealed {
    /// The compile-time element type of arrays backed by this storage.
    ///
    /// Either the element type itself, e.g. `f32` (known at compile time), or
    /// [`TypeDyn`] (only available at runtime via [`dtype()`](StorageBase::dtype)).
    ///
    /// Operations that require knowing the element type (arithmetic, comparisons, reductions,
    /// cast) are bounded on [`Storage`], a shorthand
    /// for `StorageBase<ElementType = T>`. Arrays loaded from disk carry `TypeDyn`; call
    /// [`Array::into_typed::<T>()`](crate::Array::into_typed) to assert the expected element
    /// type and re-enable those operations.
    type ElementType: ElementType
    where
        Self: Sized;

    /// Read a sub-region of the array into `out`, as a [`StridedBuf`].
    ///
    /// The single I/O method of a storage: all higher-level reads (`to_ndarray`,
    /// `to_ndarray_sub`, etc.) bottom out here.
    ///
    /// The two modes mirror NumPy's `out=`, and are picked by `out` (see [`OutBuf`]):
    /// - **pull**: the impl puts the cheapest buffer it can in the slot of `out` - a borrowed view
    ///   into its own memory (possibly with broadcast/stride-0 dims), or a freshly materialized
    ///   one - and picks the strides. The bytes are only contiguous if the strides say so.
    /// - **push**: the region must be written into the buffer of `out` at its own strides. It must
    ///   be writable and have one stride per array dimension.
    ///
    /// # Arguments
    ///
    /// - `index` - a start and a size per dimension, one per dimension of `self.shape()`.
    ///   The region must be within the array shape bounds; an [`Index`] is never empty.
    /// - `context` - context carrying reusable buffers and decoder state.
    /// - `out` - the destination, as described above.
    ///
    /// # Alignment
    ///
    /// No alignment is required of a push destination, and none is promised of a pulled buffer:
    /// it is only as aligned as its backing bytes happen to be. Reinterpret the bytes as typed
    /// values with unaligned reads, or stage the region through a buffer of your own.
    fn read_data<'a>(
        &'a self,
        index: &Index<'_>,
        context: &Context,
        out: OutBuf<'_, 'a>,
    ) -> Result<()>;

    /// Read a sub-region as an element-wise pipeline over `T`.
    ///
    /// Where [`read_data`](Self::read_data) materializes the region into a single buffer, this
    /// returns a tree of operations with operands at the leaves and ops at the inner nodes. The
    /// default implementation reads the region into a leaf buffer; ops override it to build the
    /// tree recursively from their inner storages.
    ///
    /// # Arguments
    ///
    /// Same as [`read_data`](Self::read_data): the region to read, and the read
    /// context.
    #[doc(hidden)]
    #[inline]
    fn read_as_elementwise_pipeline<'a, T>(
        &'a self,
        index: &Index<'_>,
        context: &Context,
    ) -> Result<impl ElementwisePipeline<T> + use<'a, T, Self>>
    where
        T: Dtyped,
        Self: Sized,
    {
        check_dtype(Dtype::new_ref::<T>(), self.dtype())?;
        let data = self.read_data_pull(index, context)?;
        Ok(unsafe { OperandTyped::new_input(data, Dtype::new_ref::<T>()) })
    }

    /// Returns the shape of the array, one element per dimension.
    fn shape(&self) -> &[u64];

    /// Returns the element dtype of the array.
    fn dtype(&self) -> &Dtype;

    /// Returns metadata about this storage backend.
    #[doc(hidden)]
    fn spec(&self) -> ArraySpec<'_>;

    /// Returns info about this storage and its dependencies, for debugging and introspection.
    #[doc(hidden)]
    fn info(&self) -> ArrayStorageInfo<'_>;

    /// If this storage is one of the storages of [`StorageVariantRef`], or forwards to one
    /// unchanged, return a borrowed view of it, which may hold a guard (e.g. a read lock) while
    /// alive.
    #[doc(hidden)]
    #[inline(always)]
    fn downcast_variant_ref(&self) -> Option<StorageVariantRef<'_>> {
        None
    }
    /// Take the read lock of every storage and its dependencies, and keep it in `context` until
    /// the read that called this ends, so the many `read_data` calls of that read see the same
    /// data.
    ///
    /// If this storage does not hold any locks *itself*, this function does nothing and returns
    /// `false`. This doesn't mean its dependencies shouldn't be locked.
    #[doc(hidden)]
    #[inline]
    fn lock(&self, context: &Context, token: &mut LockToken) -> Result<bool> {
        let _ = (context, token);
        Ok(false)
    }

    /// The concrete storage type after swapping the element type to `NewET`.
    type ElementTypeChange<NewET: ElementType>: StorageBase<ElementType = NewET>
    where
        Self: Sized;

    /// Consume `self`, validate the new element type against the runtime dtype, and return the
    /// re-tagged storage.
    ///
    /// Returns [`ErrorKind::UnsupportedDtype`](crate::error::ErrorKind::UnsupportedDtype) if
    /// `NewET = T` and the runtime dtype does not equal `T::DTYPE`. Always succeeds for
    /// `NewET = TypeDyn`.
    #[doc(hidden)]
    fn element_type_change<NewET: ElementType>(self) -> Result<Self::ElementTypeChange<NewET>>
    where
        Self: Sized;
}

/// A [`StorageBase`] whose element type is statically known.
///
/// Shorthand for `StorageBase<ElementType = T>`, with `T` as the associated type `Item`.
/// All element-wise operations - arithmetic, comparisons, reductions, type casts - are bounded
/// on this trait so the compiler can dispatch to the correct scalar implementation without
/// runtime checks.
///
/// To obtain `Storage` from a `TypeDyn` array (e.g. after loading from disk), use
/// [`Array::into_typed::<T>()`](crate::Array::into_typed).
pub trait Storage: StorageBase<ElementType = Self::Item> + Sized {
    /// The concrete Rust element type stored in this array (e.g. `f32`, `i64`).
    type Item: Dtyped;
}
impl<S, T> Storage for S
where
    S: StorageBase<ElementType = T>,
    T: Dtyped,
{
    type Item = T;
}

/// A storage whose data can be mutated in place.
///
/// The mutation methods of [`Array`](crate::Array) (e.g.
/// [`assign_array`](crate::Array::assign_array)) are implemented using this trait.
pub trait StorageMut: StorageBase {
    /// Write to the region `index` of the array from the source `data`.
    ///
    /// # Arguments
    ///
    /// - `index` - a start and a size per dimension, within the array shape.
    /// - `context` - context carrying reusable buffers, codec state, etc.
    /// - `spec` - the spec of the source, if any.
    /// - `data` - the source. It is called with a sub-region, at coordinates relative to the start
    ///   of `index`, and must read it into its [`OutBuf`], like
    ///   [`read_data`](StorageBase::read_data) does: in push mode the whole sub-region must be
    ///   written into the buffer at its strides, in pull mode a buffer holding it must be put in
    ///   the slot.
    ///
    /// # Safety
    ///
    /// Each call of `data` must fill the whole sub-region it is given with valid items of
    /// [`dtype`](StorageBase::dtype): in push mode by writing every item of the buffer of the
    /// [`OutBuf`], in pull mode by putting in the slot a buffer that holds the sub-region at its
    /// strides. A pulled buffer must not overlap the memory of the array.
    unsafe fn write_data_fn<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        spec: Option<&ArraySpec<'_>>,
        data: impl FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()>
    where
        Self: Sized;

    /// Like [`write_data_fn`](Self::write_data_fn), with `data` as a trait object, so it can be
    /// called on a `dyn StorageMut`.
    ///
    /// # Safety
    ///
    /// The same as [`write_data_fn`](Self::write_data_fn).
    unsafe fn write_data_fn_dyn<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        spec: Option<&ArraySpec<'_>>,
        data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()>;
}

pub(crate) trait StorageExt: StorageBase {
    #[inline(always)]
    fn read_data_pull<'a>(
        &'a self,
        index: &Index<'_>,
        context: &Context,
    ) -> Result<StridedBuf<'a>> {
        let mut slot = None;
        self.read_data_pull_in(index, context, &mut slot)?;
        Ok(slot.unwrap())
    }

    #[inline(always)]
    fn read_data_pull_in<'s, 'a>(
        &'a self,
        index: &Index<'_>,
        context: &Context,
        slot: &'s mut Option<StridedBuf<'a>>,
    ) -> Result<&'s mut StridedBuf<'a>> {
        self.read_data(index, context, OutBuf::pull(slot))?;
        Ok(slot
            .as_mut()
            .expect("a pull read puts its buffer in the slot"))
    }

    #[inline(always)]
    fn read_data_push<'a>(
        &'a self,
        index: &Index<'_>,
        context: &Context,
        out: &mut StridedBuf<'a>,
    ) -> Result<()> {
        self.read_data(index, context, OutBuf::push(out))
    }
}
impl<S: StorageBase + ?Sized> StorageExt for S {}

/// A borrowed view of a storage of a specific kind, see [`StorageBase::downcast_variant_ref`].
///
/// It may hold a guard, e.g. the read lock of a
/// [`StorageRwLock`](crate::storage::StorageRwLock) the storage is behind, so the views it lends
/// are borrowed from it, and can't outlive it. While it is alive, don't write the array, nor read
/// it again, on the same thread: either may deadlock.
#[doc(hidden)]
pub struct StorageVariantRef<'a> {
    inner: StorageVariantRefInner<'a>,
    // Keeps `inner` valid. Declared last, so it is dropped last
    guard: Option<StorageGuard<'a>>,
}
enum StorageVariantRefInner<'a> {
    Compact(CompactView<'a, TypeDyn>),
    Plain(PlainView<'a, TypeDyn>),
}
impl<'a> StorageVariantRef<'a> {
    pub(crate) fn plain(view: PlainView<'a, TypeDyn>) -> Self {
        Self {
            inner: StorageVariantRefInner::Plain(view),
            guard: None,
        }
    }

    pub(crate) fn compact(view: CompactView<'a, TypeDyn>) -> Self {
        Self {
            inner: StorageVariantRefInner::Compact(view),
            guard: None,
        }
    }

    pub(crate) fn with_guard(mut self, guard: StorageGuard<'a>) -> Self {
        self.guard = Some(StorageGuard::chain(self.guard.take(), guard));
        self
    }

    /// The view of the storage, if it is block-compressed.
    pub fn as_compact(&self) -> Option<CompactView<'_, TypeDyn>> {
        match &self.inner {
            StorageVariantRefInner::Compact(view) => Some(CompactView(view.0.as_view())),
            _ => None,
        }
    }

    /// The view of the storage, if it is plain (uncompressed).
    pub fn as_plain(&self) -> Option<PlainView<'_, TypeDyn>> {
        match &self.inner {
            StorageVariantRefInner::Plain(view) => Some(view.plain_view()),
            _ => None,
        }
    }
}
