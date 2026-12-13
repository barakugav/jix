mod aligned_vec;
#[allow(unused_imports)]
pub(crate) use aligned_vec::{AlignedBytes, RawAlignedBytes};

mod arr_sequence;
pub use arr_sequence::*;

pub(crate) mod arrayvec;
pub(crate) mod buf_pool;
pub(crate) mod cpu_cache;
pub(crate) mod hint;

pub(crate) mod iter;

mod arr_ext;
pub(crate) use arr_ext::*;

mod nd_copy;
pub(crate) use nd_copy::*;

mod page_size;
pub(crate) use page_size::*;

mod nd_iter_unordered;
pub(crate) use nd_iter_unordered::*;

mod nd_iter_unordered_dyn;
pub(crate) use nd_iter_unordered_dyn::*;

mod bitmap;
pub(crate) use bitmap::*;

mod permutation;
pub use permutation::*;

mod sealed {
    pub trait Sealed {}

    impl<S: Sealed + ?Sized> Sealed for &S {}
    impl<S: Sealed + ?Sized> Sealed for &mut S {}
    impl<S: Sealed + ?Sized> Sealed for Box<S> {}
    impl<S: Sealed + ?Sized> Sealed for std::rc::Rc<S> {}
    impl<S: Sealed + ?Sized> Sealed for std::sync::Arc<S> {}
}
pub(crate) use sealed::Sealed;

use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};

pub(crate) use crate::dimension::{DimArray, DimIdx, dim_arr, try_dim_arr};
use crate::{DimVec, Dimension};

pub(crate) trait Idx:
    Clone
    + Copy
    + PartialEq
    + Eq
    + PartialOrd
    + Ord
    + core::ops::Add<Output = Self>
    + core::ops::AddAssign
    + core::ops::Sub<Output = Self>
    + core::ops::SubAssign
    + core::ops::Mul<Output = Self>
    + core::ops::MulAssign
    + core::ops::Div<Output = Self>
    + core::ops::DivAssign
    + core::ops::Rem<Output = Self>
    + core::fmt::Display
    + core::fmt::Debug
    + core::iter::Sum
    + 'static
{
    const ZERO: Self;
    const ONE: Self;

    fn u64(self) -> u64;
    fn from_u64(n: u64) -> Self;

    fn checked_mul(self, rhs: Self) -> Option<Self>;

    #[inline(always)]
    fn floor_to_multiple(self, m: Self) -> Self {
        debug_assert!(m > Self::ZERO);
        (self / m) * m
    }
}
macro_rules! impl_idx_for_primitive {
    ($T:ty) => {
        impl Idx for $T {
            const ZERO: Self = 0;
            const ONE: Self = 1;

            #[inline(always)]
            fn u64(self) -> u64 {
                self as u64
            }
            #[inline(always)]
            fn from_u64(n: u64) -> Self {
                n as $T
            }

            #[inline(always)]
            fn checked_mul(self, rhs: Self) -> Option<Self> {
                self.checked_mul(rhs)
            }
        }
    };
}
impl_idx_for_primitive!(usize);
impl_idx_for_primitive!(u16);
impl_idx_for_primitive!(u32);
impl_idx_for_primitive!(u64);

/// Compute the byte span of a region accessed by `shape` and `strides`.
#[cfg(test)]
pub(crate) fn strided_span_bytes(shape: &[usize], strides: &[usize], itemsize: usize) -> usize {
    if shape.contains(&0) {
        return 0;
    }
    std::iter::zip(shape, strides)
        .map(|(&len, &stride)| stride * (len - 1))
        .sum::<usize>()
        + itemsize
}

#[inline]
pub(crate) fn default_strides<V, IxIn: Idx, IxOut: Idx>(
    shape: &V,
    itemsize: IxOut,
) -> <V::Dimension as Dimension>::Vec<IxOut>
where
    V: DimVec<IxIn>,
{
    let shape = shape.as_ref();
    default_strides_from_iter::<V::Dimension, IxOut>(
        shape.len(),
        shape.iter().copied().map(|s| IxOut::from_u64(s.u64())),
        itemsize,
    )
}
#[inline]
pub(crate) fn default_strides_from_iter<D: Dimension, Ix: Idx>(
    ndim: usize,
    shape: impl DoubleEndedIterator<Item = Ix>,
    itemsize: Ix,
) -> D::Vec<Ix> {
    let mut strides = D::vec(ndim, |_| itemsize);
    if ndim > 1 {
        for (i, s) in shape.rev().take(ndim - 1).enumerate() {
            let dim = ndim - i - 1;
            strides[dim - 1] = strides[dim] * s;
        }
    }
    strides
}
#[inline]
pub(crate) fn default_logical_strides<V, Ix: Idx>(shape: &V) -> V
where
    V: DimVec<Ix>,
{
    default_strides(shape, Ix::ONE)
}

#[inline]
pub(crate) fn strides_for_layout_order<Ix: Idx>(
    shape: &[Ix],
    itemsize: Ix,
    layout_order: DimPermutation,
) -> DimArray<Ix> {
    let ndim = shape.len();
    debug_assert_eq!(layout_order.ndim(), ndim);
    let mut strides = dim_arr(ndim, |_| itemsize);
    let mut acc = itemsize;
    for d in layout_order.iter().rev() {
        strides[d] = acc;
        acc *= shape[d];
    }
    strides
}

#[inline]
pub(crate) fn default_strides_slice<Ix: Idx>(shape: &[Ix], itemsize: Ix) -> DimArray<Ix> {
    let ndim = shape.len();
    let mut strides = dim_arr(ndim, |_| itemsize);
    if ndim > 0 {
        for dim in (0..ndim - 1).rev() {
            strides[dim] = strides[dim + 1] * shape[dim + 1];
        }
    }
    strides
}
#[inline]
pub(crate) fn default_logical_strides_slice<Ix: Idx>(shape: &[Ix]) -> DimArray<Ix> {
    default_strides_slice(shape, Ix::ONE)
}

#[inline(always)]
pub(crate) unsafe fn cast_slice<T, U>(slice: &[T]) -> &[U]
where
    T: Copy + Sized,
    U: Copy + Sized,
{
    let (ptr, len) = (slice.as_ptr().cast::<U>(), slice.len());
    let len_bytes = len * size_of::<T>();
    assert!(ptr.is_aligned() && size_of::<U>() > 0 && len_bytes.is_multiple_of(size_of::<U>()));
    unsafe { std::slice::from_raw_parts(ptr.cast::<U>(), len_bytes / size_of::<U>()) }
}
#[inline(always)]
pub(crate) unsafe fn cast_slice_mut<T, U>(slice: &mut [T]) -> &mut [U]
where
    T: Sized,
    U: Sized,
{
    let (ptr, len) = (slice.as_mut_ptr().cast::<U>(), slice.len());
    let len_bytes = len * size_of::<T>();
    assert!(ptr.is_aligned() && size_of::<U>() > 0 && len_bytes.is_multiple_of(size_of::<U>()));
    unsafe { std::slice::from_raw_parts_mut(ptr.cast::<U>(), len_bytes / size_of::<U>()) }
}

pub(crate) trait IterExt: Iterator {
    // Compute .product(), but also check that a prod with zeros replaces with ones does not
    // overflow. This guard us from overflows when further manipulating arrays in shape ops.
    #[inline]
    fn try_shape_product(mut self) -> Option<Self::Item>
    where
        Self: Sized,
        Self::Item: Idx,
    {
        self.try_fold((Self::Item::ONE, Self::Item::ONE), |(safe_acc, acc), x| {
            let safe_acc = safe_acc.checked_mul(x.max(Self::Item::ONE))?;
            Some((safe_acc, acc * x))
        })
        .map(|(_safe_acc, acc)| acc)
    }

    #[inline]
    fn collect_dim_vec<D>(mut self, size: usize) -> D::Vec<Self::Item>
    where
        Self: Sized,
        D: Dimension,
    {
        let (sz_low, sz_high) = self.size_hint();
        assert!(sz_low <= size && sz_high.is_none_or(|h| size <= h));

        let v = D::vec(size, |_| self.next().unwrap());
        assert!(self.next().is_none());
        v
    }
}
impl<Iter: Iterator> IterExt for Iter {}

// pub(crate) enum MaybeOwned<'a, T> {
//     Owned(T),
//     Borrowed(&'a T),
// }
// impl<'a, T> AsRef<T> for MaybeOwned<'a, T> {
//     fn as_ref(&self) -> &T {
//         match self {
//             MaybeOwned::Owned(t) => t,
//             MaybeOwned::Borrowed(t) => t,
//         }
//     }
// }

// pub(crate) enum CowMut<'a, T> {
//     Owned(T),
//     Borrowed(&'a mut T),
// }
// impl<'a, T> AsRef<T> for CowMut<'a, T> {
//     fn as_ref(&self) -> &T {
//         match self {
//             CowMut::Owned(t) => t,
//             CowMut::Borrowed(t) => t,
//         }
//     }
// }
// impl<'a, T> AsMut<T> for CowMut<'a, T> {
//     fn as_mut(&mut self) -> &mut T {
//         match self {
//             CowMut::Owned(t) => t,
//             CowMut::Borrowed(t) => t,
//         }
//     }
// }

/// Applies a pipeline of byte transformations with two pre-allocated scratch buffers,
/// alternating between them at each step, so no step allocates.
///
/// - [`Init`](Self::Init): no step applied yet; the current data is `original_data`.
/// - [`Alternating`](Self::Alternating): `main_buf` holds the current data and
///   `secondary_buf` is the next write target.
///
/// Call [`edit`](Self::edit) to obtain `(src, dst)` for each step and write the
/// transformed bytes into `dst`. After all steps, call [`data`](Self::data) to read
/// the final result.
pub(crate) enum AlternatingBuffers<'a> {
    Init {
        original_data: &'a [u8],
        tmp_buf1: &'a mut [u8],
        tmp_buf2: &'a mut [u8],
    },
    Alternating {
        main_buf: &'a mut [u8],
        secondary_buf: &'a mut [u8],
    },
}
impl<'a> AlternatingBuffers<'a> {
    /// Starts in the [`Init`](Self::Init) state over the source `data`, with `tmp_buf1` and
    /// `tmp_buf2` as the scratch buffers.
    #[inline]
    pub(crate) fn with_const_src(
        data: &'a [u8],
        tmp_buf1: &'a mut [u8],
        tmp_buf2: &'a mut [u8],
    ) -> Self {
        Self::Init {
            original_data: data,
            tmp_buf1,
            tmp_buf2,
        }
    }

    #[inline]
    pub(crate) fn new(main_buf: &'a mut [u8], secondary_buf: &'a mut [u8]) -> Self {
        Self::Alternating {
            main_buf,
            secondary_buf,
        }
    }

    /// Returns the current data: `original_data` in [`Init`](Self::Init), `main_buf` in
    /// [`Alternating`](Self::Alternating).
    #[allow(dead_code)]
    pub(crate) fn data(&self) -> &[u8] {
        match self {
            Self::Init {
                original_data,
                tmp_buf1: _,
                tmp_buf2: _,
            } => original_data,
            Self::Alternating {
                main_buf,
                secondary_buf: _,
            } => main_buf,
        }
    }

    pub(crate) fn into_data(self) -> &'a [u8] {
        match self {
            Self::Init {
                original_data,
                tmp_buf1: _,
                tmp_buf2: _,
            } => original_data,
            Self::Alternating {
                main_buf,
                secondary_buf: _,
            } => main_buf,
        }
    }

    /// Returns `(src, dst)` for the next step: `src` is the current data, and `dst` becomes
    /// the current data, so [`data`](Self::data) reflects what the caller writes into it.
    ///
    /// - In [`Init`](Self::Init): switches to [`Alternating`](Self::Alternating) with
    ///   `tmp_buf1` as `main_buf`, then returns `(original_data, tmp_buf1)`.
    /// - In [`Alternating`](Self::Alternating): swaps `main_buf` <-> `secondary_buf`, then
    ///   returns `(old main_buf, new main_buf)`.
    pub(crate) fn edit(&mut self) -> (&[u8], &mut [u8]) {
        match self {
            Self::Init {
                original_data,
                tmp_buf1,
                tmp_buf2,
            } => {
                let data = *original_data;
                let main_buf = *tmp_buf1 as *mut [u8];
                let secondary_buf = *tmp_buf2 as *mut [u8];
                *self = Self::Alternating {
                    main_buf: unsafe { &mut *main_buf },
                    secondary_buf: unsafe { &mut *secondary_buf },
                };
                let buf = match self {
                    Self::Alternating { main_buf, .. } => main_buf,
                    _ => unreachable!(),
                };
                (data, buf)
            }
            Self::Alternating {
                main_buf,
                secondary_buf,
            } => {
                std::mem::swap(main_buf, secondary_buf);
                let prev_main_buf = secondary_buf;
                let prev_secondary_buf = main_buf;
                (prev_main_buf, prev_secondary_buf)
            }
        }
    }
}

/// A per-dim read-shape scaling weight: the fraction of an array's per-element read cost that is
/// *redone once per tile band* along that dim (see
/// [`read_shape_scale_weight`](crate::storage::params::ArraySpecDynamic::read_shape_scale_weight)).
///
/// Always in `[0, 1]`: leaves duplicate nothing ([`NONE`](Self::NONE)), a fully duplicated dim
/// is [`FULL`](Self::FULL), and every combine renormalizes by a divisor strictly larger than the
/// sum it divides. Stored as `u16` fixed point rather than `f32` to keep [`ArraySpecDynamic`]
/// small.
///
/// [`ArraySpecDynamic`]: crate::storage::params::ArraySpecDynamic
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub(crate) struct ScaleWeight(u16);

impl ScaleWeight {
    /// Nothing is duplicated along this dim, so a wider tile saves no work.
    pub(crate) const NONE: Self = Self(0);
    /// The whole view is duplicated along this dim: a tile that does not cover it re-reads
    /// everything underneath once per band.
    pub(crate) const FULL: Self = Self(u16::MAX);

    pub(crate) fn new(fraction: f64) -> Self {
        if fraction <= 0.0 {
            return Self::NONE;
        }
        if fraction >= 1.0 {
            return Self::FULL;
        }
        Self(((fraction * Self::FULL.0 as f64).round() as u16).max(1))
    }

    pub(crate) fn f64(self) -> f64 {
        self.0 as f64 / Self::FULL.0 as f64
    }

    pub(crate) fn is_none(self) -> bool {
        self == Self::NONE
    }
}

/// Choose a read tile from a block-shape seed, steered by a per-dim coverage priority.
///
/// `read_shape` enters holding the block-shape seed - the storage granularity, i.e. the smallest
/// per-dim read below which blocks would be decoded more than once - and leaves holding the chosen
/// tile. `scale_order` lists the dims in **ascending coverage priority** (see
/// [`read_shape_scale_order`](crate::storage::params::ArraySpecDynamic::read_shape_scale_order)),
/// so the *last* dim listed is the first one grown - for a C-contiguous leaf, the innermost dim.
///
/// A non-[`NONE`](ScaleWeight::NONE) `weight[d]` means a tile that does not cover `d` re-reads
/// underlying data once per band, so growing `d` saves work: it may grow the tile up to
/// `2 * max_nitems` items, but never past `hard_max_nitems`. Other dims stop at `min_nitems`, since
/// past that a bigger tile only costs cache.
///
/// 1. clamp each scaled dim into `[1, max_shape]`,
/// 2. scale down to `<= max_nitems` if the seed itself does not fit, shrinking the lowest-priority
///    dims first,
/// 3. scale up, highest priority first, by an integer multiple of the (block-aligned) seed toward
///    each dim's extent, up to that dim's target,
/// 4. snap any scaled dim that reached `max_shape[d]` to the full `array_shape[d]`, so the read
///    boundary doesn't split the requested range along an unaligned start.
///
/// Dims absent from `scale_order` are left exactly as seeded and still count toward the budget.
/// Both callers pass the spec's full `read_shape_scale_order`, so in practice every dim is scaled.
pub(crate) fn scale_read_shape(
    read_shape: &mut [u64],
    max_shape: &[u64],
    array_shape: &[u64],
    target_nitems: (u64, u64),
    hard_max_nitems: u64,
    weight: &[ScaleWeight],
    scale_order: impl Iterator<Item = usize>,
) {
    let ndim = max_shape.len();
    assert_eq!(array_shape.len(), ndim);
    assert_eq!(read_shape.len(), ndim);
    assert_eq!(weight.len(), ndim);
    let (min_nitems, max_nitems) = target_nitems;

    // The dims to scale, in ascending coverage priority; dims absent from it are left as seeded.
    let order = scale_order.collect::<DimArray<_>>();
    debug_assert!(order.len() <= ndim);

    // Clamp the seed of each scaled dim into [1, max_shape].
    for &dim in order.iter() {
        read_shape[dim] = read_shape[dim].clamp(1, max_shape[dim].max(1));
    }

    // Scale down, lowest priority first
    let mut current_volume = read_shape.iter().product::<u64>();
    for &dim in order.iter() {
        if current_volume <= max_nitems {
            break;
        }
        let others = current_volume / read_shape[dim];
        let new_len = (max_nitems / others.max(1)).clamp(1, read_shape[dim]);
        current_volume = others * new_len;
        read_shape[dim] = new_len;
    }

    // Scale up, highest priority first
    for &dim in order.iter().rev() {
        let dim_len = max_shape[dim].max(1);
        let target = if weight[dim].is_none() {
            min_nitems
        } else {
            max_nitems.saturating_mul(2).min(hard_max_nitems)
        };
        let mult_by_budget = target / current_volume.max(1);
        let mult_by_range = dim_len.div_ceil(read_shape[dim]);
        let multiplier = mult_by_budget.min(mult_by_range).max(1);
        let new_read_size = (read_shape[dim] * multiplier).min(dim_len);
        current_volume = current_volume / read_shape[dim] * new_read_size;
        read_shape[dim] = new_read_size;
    }

    // Snap any scaled dim already covering its full requested range to `array_shape[d]` so the read
    // boundary doesn't accidentally split the range along an unaligned start.
    for &dim in order.iter() {
        if read_shape[dim] == max_shape[dim] {
            read_shape[dim] = array_shape[dim].max(1);
        }
    }
}

#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct SendSync<T>(T);
unsafe impl<T> Send for SendSync<T> {}
unsafe impl<T> Sync for SendSync<T> {}
impl<T> SendSync<T> {
    #[inline]
    pub unsafe fn new(value: T) -> Self {
        Self(value)
    }
}
impl<T> std::ops::Deref for SendSync<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[inline(always)]
pub(crate) unsafe fn value_as_bytes<T>(val: &T) -> &[u8]
where
    T: Sized + Send + Sync + Copy + 'static,
{
    let val: *const T = val;
    unsafe { std::slice::from_raw_parts(val.cast::<u8>(), size_of::<T>()) }
}

// pub(crate) unsafe fn value_from_bytes<T>(bytes: &[u8]) -> T
// where
//     T: Sized + Send + Sync + Copy + 'static,
// {
//     assert!(bytes.len() == size_of::<T>());
//     let ptr = bytes.as_ptr().cast::<T>();
//     unsafe { *ptr }
// }

/// A `T` stored with alignment 1, so it can be read in place at any byte offset.
#[repr(C, packed)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct Unaligned<T>(T);
impl<T: Copy> Unaligned<T> {
    #[inline(always)]
    pub(crate) fn new(value: T) -> Self {
        Self(value)
    }
    #[inline(always)]
    pub(crate) fn get(self) -> T {
        self.0
    }
}

/// A `T` whose clone copies its bytes instead of calling `T::clone`, for a type whose clone is a
/// copy that the compiler does not see as one.
pub(crate) struct UnsafeCopy<T>(T);
impl<T> UnsafeCopy<T> {
    /// # Safety
    ///
    /// For every value of `T`, a copy of its bytes must be a valid clone of it, and dropping both
    /// must be sound.
    #[inline]
    pub(crate) unsafe fn new(value: T) -> Self {
        Self(value)
    }
}
impl<T> Deref for UnsafeCopy<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl<T> DerefMut for UnsafeCopy<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
impl<T> Clone for UnsafeCopy<T> {
    #[inline]
    fn clone(&self) -> Self {
        // SAFETY: a copy of the bytes is a clone, see `new`
        Self(unsafe { std::ptr::read(&self.0) })
    }
}
impl<T: std::fmt::Debug> std::fmt::Debug for UnsafeCopy<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&**self, f)
    }
}

#[inline]
pub(crate) unsafe fn value_from_io<T>(mut src: impl std::io::Read) -> std::io::Result<T>
where
    T: Sized + Send + Sync + Copy + 'static,
{
    // fill with 0 is a bit of waste, but rust Read trait implementor can potentially read from the given buffer
    let mut val = MaybeUninit::<T>::zeroed();
    {
        let buf = unsafe {
            std::slice::from_raw_parts_mut(val.as_mut_ptr().cast::<u8>(), size_of::<T>())
        };
        src.read_exact(buf)?;
    }
    Ok(unsafe { val.assume_init() })
}

macro_rules! or_else {
    ($( { $($optional:tt)+ } )? or { $($else:tt)+ }) => {
        crate::util::or_else!(@impl_ $( { $($optional)+ } )? or { $($else)* })
    };
    (@impl_ { $($optional:tt)+ } or { $($else:tt)* }) => {
        $($optional)*
    };
    (@impl_ or { $($else:tt)* }) => {
        $($else)*
    };
}
// macro_rules! if_none {
//     ($( { $($optional:tt)+ } )? than { $($else:tt)+ }) => {
//         crate::util::if_none!(@impl_ $( { $($optional)+ } )? than { $($else)* });
//     };
//     (@impl_ { $($optional:tt)+ } than { $($else:tt)* }) => {
//     };
//     (@impl_ than { $($else:tt)* }) => {
//         $($else)*
//     };
// }
pub(crate) use or_else;

#[inline]
pub(crate) fn calc_block_end(begin: u64, end: u64, block_size: u64) -> u64 {
    debug_assert!(begin <= end);
    // div_ceil always works for all cases, except for empty ranges where begin is not aligned with block_size
    if begin == end {
        end / block_size
    } else {
        end.div_ceil(block_size)
    }
}

pub(crate) trait SliceExt<T> {
    fn to_dim_vec<D>(&self) -> D::Vec<T>
    where
        D: Dimension,
        T: Clone;
}
impl<T> SliceExt<T> for [T] {
    #[inline]
    fn to_dim_vec<D>(&self) -> D::Vec<T>
    where
        D: Dimension,
        T: Clone,
    {
        D::vec(self.len(), |i| self[i].clone())
    }
}

/// Whether reads and writes of pointers have to be naturally aligned.
///
/// x86-64 and aarch64 address unaligned data at full speed, only slower when crossing a cache line.
///
/// Pass this to [`PtrExt::read_maybe_aligned`] / [`PtrMutExt::write_maybe_aligned`].
pub(crate) const REQUIRE_ALIGNED: bool = !cfg!(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "aarch64"
));

/// A `*const T` carried across a function boundary as a reference, so LLVM tags it `noalias`.
///
/// Rust only puts `noalias` on a parameter that arrives as a reference; a bare `*const T` gets
/// nothing, and the callee then has to assume it may alias every other pointer it holds. This
/// wrapper keeps the reference in the ABI while its type says what is really passed: a
/// non-aliasing pointer to `T`.
///
/// `noalias` is a *parameter* attribute, so it only lands on a direct reference-typed argument of
/// a function that is not inlined away - which in practice means the `#[inline(never)]` inner
/// loops.
///
/// The reference covers zero bytes (`&[u8; 0]`), so it makes no claim on the memory around the
/// pointer: a strided view may step over bytes that belong to others, such as the gaps between its
/// elements, which another thread may write. `noalias` still covers every access made through
/// pointers derived from it, and so does the Tree Borrows model jix's unsafe code follows:
/// nothing else may write a byte read through it while the function runs. Stacked
/// Borrows does not allow such an access beyond the reference's zero bytes.
pub(crate) struct PtrNoalias<'a, T>(&'a [u8; 0], PhantomData<T>);
impl<T> Copy for PtrNoalias<'_, T> {}
impl<T> Clone for PtrNoalias<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> PtrNoalias<'a, T> {
    /// Wraps a pointer.
    ///
    /// # Safety
    ///
    /// `ptr` must be non-null, and nothing may write a byte read through the result while a
    /// function that takes it as an argument runs, which is what makes the `noalias` tag this type
    /// exists for truthful.
    #[inline(always)]
    pub(crate) unsafe fn new(ptr: *const u8) -> Self {
        Self(unsafe { &*ptr.cast::<[u8; 0]>() }, PhantomData)
    }

    /// Wraps the start of `bytes` as a `noalias` pointer to `T`.
    #[inline(always)]
    pub(crate) fn from_slice(bytes: &'a [u8]) -> Self {
        unsafe { Self::new(bytes.as_ptr()) }
    }

    #[inline(always)]
    pub(crate) fn as_ptr(&self) -> *const T {
        self.0.as_ptr().cast::<T>()
    }

    /// This pointer advanced by `offset` bytes.
    ///
    /// # Safety
    ///
    /// The result must be in bounds of the same allocation, as for [`pointer::add`].
    #[inline(always)]
    pub(crate) unsafe fn bytes_offset(self, offset: usize) -> Self {
        unsafe { Self::new(self.0.as_ptr().add(offset)) }
    }

    #[inline(always)]
    pub(crate) fn cast<U>(self) -> PtrNoalias<'a, U> {
        PtrNoalias(self.0, PhantomData)
    }
}

/// A `*mut T` carried across a function boundary as a mutable reference, so LLVM tags it `noalias`.
///
/// Same as [`PtrNoalias`], but for mutable pointers: nothing else may access a byte accessed
/// through it while a function that takes it as an argument runs.
pub(crate) struct PtrMutNoalias<'a, T>(&'a mut [u8; 0], PhantomData<T>);

impl<'a, T> PtrMutNoalias<'a, T> {
    /// Wraps a pointer.
    ///
    /// # Safety
    ///
    /// `ptr` must be non-null, and nothing else may access a byte accessed through the result
    /// while a function that takes it as an argument runs, which is what makes the `noalias` tag
    /// this type exists for truthful.
    #[inline(always)]
    pub(crate) unsafe fn new(ptr: *mut u8) -> Self {
        Self(unsafe { &mut *ptr.cast::<[u8; 0]>() }, PhantomData)
    }

    /// Wraps the start of `bytes` as a `noalias` pointer to `T`.
    #[inline(always)]
    pub(crate) fn from_slice(bytes: &'a mut [u8]) -> Self {
        unsafe { Self::new(bytes.as_mut_ptr()) }
    }

    #[inline(always)]
    pub(crate) fn as_ptr(&self) -> *const T {
        self.0.as_ptr().cast::<T>()
    }

    #[allow(clippy::wrong_self_convention)]
    #[inline(always)]
    pub(crate) fn as_mut_ptr(self) -> *mut T {
        self.0.as_mut_ptr().cast::<T>()
    }

    /// This pointer advanced by `offset` bytes.
    ///
    /// # Safety
    ///
    /// The result must be in bounds of the same allocation, as for [`pointer::add`].
    #[inline(always)]
    pub(crate) unsafe fn bytes_offset(&mut self, offset: usize) -> PtrMutNoalias<'_, T> {
        unsafe { PtrMutNoalias::new(self.0.as_mut_ptr().add(offset)) }
    }

    #[inline(always)]
    pub(crate) fn cast<U>(self) -> PtrMutNoalias<'a, U> {
        PtrMutNoalias(self.0, PhantomData)
    }
}

pub(crate) trait PtrExt<T> {
    unsafe fn read_maybe_aligned<const ALIGNED: bool>(self) -> T;
}
impl<T> PtrExt<T> for *const T {
    #[inline(always)]
    unsafe fn read_maybe_aligned<const ALIGNED: bool>(self) -> T {
        if ALIGNED {
            unsafe { self.read() }
        } else {
            unsafe { self.read_unaligned() }
        }
    }
}
impl<T> PtrExt<T> for *mut T {
    #[inline(always)]
    unsafe fn read_maybe_aligned<const ALIGNED: bool>(self) -> T {
        unsafe { self.cast_const().read_maybe_aligned::<ALIGNED>() }
    }
}
pub(crate) trait PtrMutExt<T> {
    unsafe fn write_maybe_aligned<const ALIGNED: bool>(self, val: T);
}
impl<T> PtrMutExt<T> for *mut T {
    #[inline(always)]
    unsafe fn write_maybe_aligned<const ALIGNED: bool>(self, val: T) {
        if ALIGNED {
            unsafe { self.write(val) }
        } else {
            unsafe { self.write_unaligned(val) }
        }
    }
}

#[inline]
pub(crate) const fn prev_power_of_two(x: usize) -> usize {
    if x == 0 { 1 } else { 1 << x.ilog2() }
}

#[inline]
pub(crate) const fn const_min(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}

#[inline]
pub(crate) const fn const_max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

/// Like a regular `Fn`, but doesnt implement FnOnce and FnMut, which reduce binary size.
pub(crate) trait Func<Args> {
    type Output;
    fn call(&self, args: Args) -> Self::Output;
}

/// Like a regular `FnMut`, but doesnt implement FnOnce and Fn, which reduces binary size.
pub(crate) trait FuncMut<Args> {
    type Output;
    fn call_mut(&mut self, args: Args) -> Self::Output;
}

macro_rules! impl_func {
    ($($arg:ident)*) => {
        impl<F, O, $($arg),*> crate::util::Func<($($arg,)*)> for F
        where
            F: Fn($($arg),*) -> O,
        {
            type Output = O;
            #[allow(non_snake_case)]
            #[inline(always)]
            fn call(&self, ($($arg,)*): ($($arg,)*)) -> O {
                self($($arg),*)
            }
        }
        impl<F, O, $($arg),*> crate::util::FuncMut<($($arg,)*)> for F
        where
            F: FnMut($($arg),*) -> O,
        {
            type Output = O;
            #[allow(non_snake_case)]
            #[inline(always)]
            fn call_mut(&mut self, ($($arg,)*): ($($arg,)*)) -> O {
                self($($arg),*)
            }
        }
    };
}
impl_func!(A0);
impl_func!(A0 A1);
impl_func!(A0 A1 A2);
impl_func!(A0 A1 A2 A3);
impl_func!(A0 A1 A2 A3 A4);

#[cfg(test)]
mod tests {
    use super::{
        AlternatingBuffers, ScaleWeight, calc_block_end, default_strides_slice, scale_read_shape,
    };
    use crate::DimDyn;

    #[test]
    fn try_shape_product_zero_does_not_hide_overflow() {
        use super::IterExt;
        assert_eq!([2u64, 0, 3].into_iter().try_shape_product(), Some(0));
        assert_eq!(
            [0u64, 1 << 40, 1 << 40].into_iter().try_shape_product(),
            None
        );
        assert_eq!(
            [1u64 << 40, 1 << 40, 0].into_iter().try_shape_product(),
            None
        );
    }

    #[test]
    fn calc_block_end_non_empty_ranges() {
        // Non-empty ranges behave like div_ceil of the end.
        assert_eq!(calc_block_end(0, 4, 4), 1); // exactly one block
        assert_eq!(calc_block_end(0, 3, 4), 1); // partial block
        assert_eq!(calc_block_end(1, 5, 4), 2); // spans two blocks
        assert_eq!(calc_block_end(0, 8, 4), 2); // two full blocks
    }

    #[test]
    fn calc_block_end_empty_aligned_ranges() {
        // An empty range starting on a block boundary touches zero blocks.
        assert_eq!(calc_block_end(0, 0, 4), 0); // 0 blocks, begin = 0 / 4 = 0
        assert_eq!(calc_block_end(4, 4, 4), 1); // 0 blocks, begin = 4 / 4 = 1
        assert_eq!(calc_block_end(8, 8, 4), 2); // 0 blocks, begin = 8 / 4 = 2
    }

    #[test]
    fn calc_block_end_empty_unaligned_ranges() {
        // Regression: an empty range whose start is NOT block-aligned must still
        // touch zero blocks. The buggy `end.div_ceil(block_size)` returned one
        // block too many here (e.g. ceil(3 / 4) = 1 while begin / 4 = 0).
        for block_size in 1..=8u64 {
            for begin in 0..=16u64 {
                // begin == end -> empty range -> zero blocks -> end == begin block.
                assert_eq!(
                    calc_block_end(begin, begin, block_size),
                    begin / block_size,
                    "empty range [{begin}, {begin}) with block_size {block_size}",
                );
            }
        }
    }

    #[test]
    fn test_default_strides() {
        let s = |shape, itemsize| default_strides_slice(shape, itemsize).to_vec();
        assert_eq!(s(&[], 4), &[] as &[usize]);
        assert_eq!(s(&[5], 2), &[2]);
        assert_eq!(s(&[3, 4], 4), &[16, 4]);
        assert_eq!(s(&[2, 3, 4], 1), &[12, 4, 1]);
        assert_eq!(s(&[2, 3, 4], 8), &[96, 32, 8]);
    }

    // --- AlternatingBuffers ---

    /// data() on a freshly created Init state returns the original slice.
    #[test]
    fn alternating_buffers_init_data() {
        let data = [1u8, 2, 3, 4];
        let mut buf1 = [0u8; 4];
        let mut buf2 = [0u8; 4];
        let ab = AlternatingBuffers::with_const_src(&data, &mut buf1, &mut buf2);
        assert_eq!(ab.data(), &[1u8, 2, 3, 4]);
    }

    /// The first edit() call transitions from Init to Alternating, returning
    /// (original_data, tmp_buf1). After writing to dst, data() reflects the result.
    #[test]
    fn alternating_buffers_first_edit_transitions() {
        let data = [1u8, 2, 3, 4];
        let mut buf1 = [0u8; 4];
        let mut buf2 = [0u8; 4];
        let mut ab = AlternatingBuffers::with_const_src(&data, &mut buf1, &mut buf2);

        {
            let (src, dst) = ab.edit();
            assert_eq!(src, &[1u8, 2, 3, 4]);
            dst.copy_from_slice(&[10, 20, 30, 40]);
        }

        assert!(matches!(ab, AlternatingBuffers::Alternating { .. }));
        assert_eq!(ab.data(), &[10u8, 20, 30, 40]);
    }

    /// A second edit() call reads the output of the first and writes a new result.
    #[test]
    fn alternating_buffers_two_edits() {
        let data = [1u8, 2, 3];
        let mut buf1 = [0u8; 3];
        let mut buf2 = [0u8; 3];
        let mut ab = AlternatingBuffers::with_const_src(&data, &mut buf1, &mut buf2);

        {
            let (src, dst) = ab.edit();
            assert_eq!(src, &[1u8, 2, 3]);
            for (d, &b) in dst.iter_mut().zip(src) {
                *d = b + 10;
            }
        }
        assert_eq!(ab.data(), &[11u8, 12, 13]);

        {
            let (src, dst) = ab.edit();
            assert_eq!(src, &[11u8, 12, 13]);
            for (d, &b) in dst.iter_mut().zip(src) {
                *d = b + 10;
            }
        }
        assert_eq!(ab.data(), &[21u8, 22, 23]);
    }

    /// Three or more edits continue to alternate correctly.
    #[test]
    fn alternating_buffers_pipeline() {
        let data = [0u8];
        let mut buf1 = [0u8; 1];
        let mut buf2 = [0u8; 1];
        let mut ab = AlternatingBuffers::with_const_src(&data, &mut buf1, &mut buf2);

        for step in 1u8..=5 {
            let (src, dst) = ab.edit();
            let prev = src[0];
            dst[0] = prev + step;
        }
        // 0 + 1 + 2 + 3 + 4 + 5 = 15
        assert_eq!(ab.data(), &[15u8]);
    }

    /// edit() src correctly mirrors data() from the previous step.
    #[test]
    fn alternating_buffers_src_matches_previous_data() {
        let data = [42u8];
        let mut buf1 = [0u8; 1];
        let mut buf2 = [0u8; 1];
        let mut ab = AlternatingBuffers::with_const_src(&data, &mut buf1, &mut buf2);

        for _ in 0..4 {
            let current = ab.data().to_vec();
            let (src, dst) = ab.edit();
            assert_eq!(src, current.as_slice());
            dst[0] = src[0].wrapping_add(1);
        }
    }

    #[test]
    fn scale_read_shape_uses_max_to_cap_and_min_to_grow() {
        use crate::Dimension;
        // 1-D: total range 1000 elems. Window items: min=16, max=256.
        // Seed read_shape from a small block (8); scale-up should grow toward min (16+),
        // and the volume must never exceed ~max (256).
        let total = [1000u64];
        let mut read_shape = DimDyn::from_fn(1, |_| 8);
        scale_read_shape(
            read_shape.as_mut_slice(),
            &total,
            &total,
            (16, 256),
            u64::MAX,
            &[ScaleWeight::NONE],
            0..1,
        );
        let v = read_shape[0];
        assert!(v >= 16, "expected scale-up to reach the min floor, got {v}");
        assert!(
            v <= 256,
            "expected scale-down to respect the max ceiling, got {v}"
        );

        // Large seed (full range) must be CAPPED by the `max` ceiling, not collapsed to `min`.
        // If scale-down mistakenly used `min` (16), this would shrink to ~16 instead of ~max.
        let mut read_shape = DimDyn::from_fn(1, |_| 1000);
        scale_read_shape(
            read_shape.as_mut_slice(),
            &total,
            &total,
            (16, 256),
            u64::MAX,
            &[ScaleWeight::NONE],
            0..1,
        );
        let v = read_shape[0];
        assert!(v <= 256, "expected scale-down to cap at max, got {v}");
        assert!(
            v >= 128,
            "expected the cap to stay near max, not collapse to min, got {v}"
        );
    }

    #[test]
    fn scale_read_shape_prioritizes_high_order_dim() {
        use crate::Dimension;
        // 2-D [100, 100], budget max=200 items. Seed the whole thing (over budget -> scale down).
        // Order is lowest-priority-first, so dim 1 is the one worth covering.
        let shape = [100u64, 100];
        let mut read_shape = DimDyn::from_fn(2, |_| 100);
        scale_read_shape(
            read_shape.as_mut_slice(),
            &shape,
            &shape,
            (1, 200),
            u64::MAX,
            &[ScaleWeight::NONE, ScaleWeight::FULL],
            [0usize, 1].into_iter(),
        );
        assert_eq!(read_shape[1], 100, "high-priority dim stays fully covered");
        assert!(
            read_shape[0] <= 2,
            "low-priority dim absorbs the shrink, got {}",
            read_shape[0]
        );
    }

    #[test]
    fn scale_read_shape_overshoots_only_for_a_dim_worth_covering() {
        use crate::Dimension;
        // Seed [4, 4] on a [1000, 1000] array, budget (16, 64). Dim 1 is highest priority in both
        // runs; it may only spend past the max budget when its weight says covering it saves work.
        let shape = [1000u64, 1000];
        let scale = |weight: [ScaleWeight; 2], hard_max: u64| {
            let mut read_shape = DimDyn::from_fn(2, |_| 4);
            scale_read_shape(
                read_shape.as_mut_slice(),
                &shape,
                &shape,
                (16, 64),
                hard_max,
                &weight,
                [0usize, 1].into_iter(),
            );
            read_shape[0] * read_shape[1]
        };
        assert!(
            scale([ScaleWeight::NONE; 2], u64::MAX) <= 64,
            "nothing to cover -> stop at the min budget"
        );
        assert!(
            scale([ScaleWeight::NONE, ScaleWeight::FULL], u64::MAX) > 64,
            "a dim worth covering may overshoot"
        );
        assert!(
            scale([ScaleWeight::NONE, ScaleWeight::FULL], 64) <= 64,
            "but never past the hard max"
        );
    }

    #[test]
    fn scale_read_shape_scales_only_ordered_dims() {
        use crate::Dimension;
        // The order lists only dim 1, so dim 0 is left exactly as seeded and only dim 1 grows.
        let shape = [100u64, 100];
        let mut read_shape = DimDyn::from_fn(2, |_| 7);
        scale_read_shape(
            read_shape.as_mut_slice(),
            &shape,
            &shape,
            (200, 200),
            u64::MAX,
            &[ScaleWeight::NONE; 2],
            std::iter::once(1usize),
        );
        assert_eq!(read_shape[0], 7, "unlisted dim is left exactly as seeded");
        // dim 1 grows in seed-multiples toward the budget: 7 * floor(200 / 7^2) = 7 * 4 = 28.
        assert_eq!(read_shape[1], 28, "listed dim scales toward the budget");
    }

    /// `strided_span_bytes` sizes the buffers tests access through a `StridedBuf`, so it has to
    /// cover the *furthest* element - reached by stepping every dim at once, i.e. the sum of the per-dim
    /// spans rather than the largest of them.
    #[test]
    fn strided_span_bytes_covers_the_furthest_element() {
        #[track_caller]
        fn check(shape: &[usize], strides: &[usize], itemsize: usize) {
            // Brute-force the furthest byte any element of the region touches.
            let mut furthest = 0;
            let mut idx = vec![0usize; shape.len()];
            loop {
                let offset: usize = idx.iter().zip(strides).map(|(i, s)| i * s).sum();
                furthest = furthest.max(offset + itemsize);
                let mut d = shape.len();
                loop {
                    if d == 0 {
                        assert_eq!(
                            super::strided_span_bytes(shape, strides, itemsize),
                            furthest,
                            "shape={shape:?} strides={strides:?} itemsize={itemsize}"
                        );
                        return;
                    }
                    d -= 1;
                    idx[d] += 1;
                    if idx[d] < shape[d] {
                        break;
                    }
                    idx[d] = 0;
                }
            }
        }

        // A single dim: the span is just that dim's reach.
        check(&[4], &[1], 1);
        check(&[3], &[8], 4);
        // Several dims at once: only the sum reaches element (1, 1) at offset 11.
        check(&[2, 2], &[10, 1], 1);
        check(&[3, 4], &[16, 4], 4);
        check(&[2, 3, 4], &[48, 16, 4], 4);
        // Gaps, broadcast dims and unit dims.
        check(&[2, 3], &[100, 4], 4);
        check(&[2, 3], &[0, 4], 4);
        check(&[1, 5, 1], &[400, 4, 200], 4);
        // A zero-length dim makes the region empty.
        assert_eq!(super::strided_span_bytes(&[0], &[4], 4), 0);
        assert_eq!(super::strided_span_bytes(&[2, 0, 3], &[24, 8, 4], 4), 0);
        assert_eq!(
            super::strided_span_bytes(&[30, 0], &[usize::MAX / 2, 4], 4),
            0
        );
    }

    #[test]
    fn prev_power_of_two() {
        use super::prev_power_of_two;
        assert_eq!(prev_power_of_two(0), 1);
        assert_eq!(prev_power_of_two(1), 1);
        assert_eq!(prev_power_of_two(2), 2);
        assert_eq!(prev_power_of_two(3), 2);
        assert_eq!(prev_power_of_two(5), 4);
        assert_eq!(prev_power_of_two(8), 8);
        assert_eq!(prev_power_of_two(1023), 512);
        assert_eq!(prev_power_of_two(usize::MAX), 1 << (usize::BITS - 1));
    }
}

#[cfg(test)]
mod test_util;
#[cfg(test)]
pub(crate) use test_util::*;

#[doc(hidden)]
pub mod bench_util;
