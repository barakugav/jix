mod construct;
pub(crate) use construct::{BlockTableBuilder, OwnedBlockTableBuilder};

mod read;
mod write;

use std::marker::PhantomData;
use std::sync::Arc;

use crate::codec::{CodecParams, FiltersLayoutOwned};
use crate::dtype::Dtype;
use crate::error::Result;
use crate::storage::cache_id::ArrayCacheId;
use crate::storage::params::ArraySpecOwned;
use crate::storage::{ArraySpec, Index};
use crate::util::{SendSync, Unaligned};
use crate::{Array, Context, DimDyn, Dimension, ElementType, StorageBase};

/// Heap-allocated, block-compressed nd-array storage.
///
/// The array data is divided into fixed-size nd-blocks, each compressed independently, and the
/// compressed bytes are held in a heap buffer owned by this struct.
///
/// The type parameter **`ET: ElementType`** is the compile-time element type, either the element
/// type itself (e.g. `Compact<f32>`) or [`TypeDyn`](crate::TypeDyn) (runtime only). Arrays built
/// from typed sources are typed; arrays loaded from disk carry `TypeDyn`. Use
/// [`Array::into_typed`](crate::Array::into_typed) to go from `TypeDyn` to a static type.
///
/// Created by [`Array::compact_ndarray`](crate::Array::compact_ndarray),
/// [`Array::compact`](crate::Array::compact) and their variants or by deserializing an archive
/// file. The memory-mapped equivalent is [`CompactMmap`].
///
/// Its block layout and compression settings are available through methods of `Array`, e.g.
/// [`Array::block_shape`].
///
/// # Block codec pipeline
///
/// Each block is encoded through a two-stage pipeline before being stored:
///
/// ```text
/// raw block bytes
///     |
///     v
/// [ Filter 0 ] -> [ Filter 1 ] -> ...  (optional pre-compression transforms)
///     |
///     v
/// [ Codec (e.g. Zstd) ]                (lossless compression)
///     |
///     v
/// stored block bytes
/// ```
///
/// Decoding reverses the pipeline exactly: decompress first, then apply the filters in reverse
/// order.
///
/// ## Configuration
///
/// The codec, compression level, and filter pipeline are chosen at write time through
/// [`CompactParams`](crate::storage::CompactParams): [`codec`](crate::storage::CompactParams::codec),
/// [`level`](crate::storage::CompactParams::level), and
/// [`filters`](crate::storage::CompactParams::filters). They are stored alongside the data, so readers never need
/// to know them in advance.
///
/// ## Filters
///
/// [`Filter`](crate::storage::Filter)s are byte-level transforms that rearrange element data into a layout
/// that compresses better. [`Filter::ByteShuffle`](crate::storage::Filter::ByteShuffle), the default, suits
/// most numeric data; [`Filter::BitShuffle`](crate::storage::Filter::BitShuffle) can compress low-entropy
/// data further at higher CPU cost.
///
/// ## Context
///
/// [`Context`](crate::Context) holds a long-lived decompressor and reusable scratch
/// buffers. Reads without one create one per call, borrowing the decompressor of the thread; pass
/// one to the `to_buf_*` reads (e.g. [`Array::to_buf_slice`](crate::Array::to_buf_slice)) to also
/// reuse the scratch buffers across many block reads.
///
/// # Mutation
///
/// A `Compact` array can be mutated in place, e.g. by
/// [`Array::assign_array`](crate::Array::assign_array): each block the mutation touches is encoded
/// again with the codec, compression level and filters of the array.
pub struct Compact<ET>(pub(crate) CompactBase<Owned, ET>);

/// Borrowed, block-compressed nd-array storage.
///
/// Same layout as [`Compact`] but borrows its compressed bytes from an existing byte slice
/// instead of owning them. Used internally when constructing temporary views into a
/// pre-encoded buffer.
///
/// Its block layout and compression settings are available through methods of `Array`, e.g.
/// [`Array::block_shape`].
pub struct CompactView<'a, ET>(pub(crate) CompactBase<View<'a>, ET>);

/// Memory-mapped, block-compressed nd-array storage.
///
/// Same layout as [`Compact`] (see there for details) but the compressed bytes are served from a
/// memory-mapped file. The OS pages data into memory on demand, avoiding a full file read at open
/// time. Arrays loaded via mmap always start as `CompactMmap<TypeDyn>`, as the element type is read
/// from the file header at runtime.
///
/// Created by [`Array::read_from_file_mmap`](crate::Array::read_from_file_mmap).
///
/// Its block layout and compression settings are available through methods of `Array`, e.g.
/// [`Array::block_shape`].
pub struct CompactMmap<ET>(pub(crate) CompactBase<Mmap, ET>);

/// Nd-array layer on top of [`BlockTable<S>`](BlockTable).
///
/// Bridges the nd-array world of [`StorageBase`] and the 1D block world of [`BlockTable`].
/// The array's nd-blocks are stored in row-major order in the `BlockTable`: an nd-block at
/// grid position `(b0, b1, ..., bn)` has 1D index
/// `b0 * block_grid_shape[1] * ... * block_grid_shape[n] + ... + bn`.
///
/// The number of blocks per dimension is `block_grid_shape[d] = ceil(shape[d] / block_shape[d])`.
/// All blocks in the `BlockTable` are full-size: blocks at the array edge are padded, so `shape[d]`
/// need not be a multiple of `block_shape[d]`.
///
/// The block shape (in items, not bytes) and codec params are kept in `spec` - not in
/// `BlockTable` - so that [`StorageBase::spec`] can propagate them through lazy view operations
/// and [`compact_with`](crate::Array::compact_with).
pub(crate) struct CompactBase<S, ET>
where
    S: BlockTableStorage,
{
    pub(crate) blocks: BlockTable<S>,
    shape: DimDyn,
    element_type: PhantomData<ET>,

    pub(crate) spec: ArraySpecOwned,
    cache_id: ArrayCacheId,

    /// The input layout of each filter of the blocks.
    ///
    /// If we have zero or one filters, we dont store this field, and use the base layout - the
    /// array dtype and block_shape.
    filters_input_layout: Option<Box<FiltersLayoutOwned>>,
}

impl<S, ET> CompactBase<S, ET>
where
    S: BlockTableStorage,
{
    /// Returns the nd-block shape (items per dimension) used by this storage.
    #[inline(always)]
    pub(crate) fn block_shape(&self) -> &[BlockSize] {
        self.spec.as_ref().block_shape()
    }

    #[inline(always)]
    pub(crate) fn shape(&self) -> &[u64] {
        self.shape.as_slice()
    }

    fn codec(&self) -> &crate::storage::Codec {
        &self.blocks.codec_params().codec
    }

    fn filters(&self) -> &[crate::storage::Filter] {
        self.blocks.codec_params().filters.as_ref()
    }

    fn block_shape_fixed_dims(&self) -> Vec<bool> {
        let fixed = self.spec.as_ref().block_shape_fixed_dims();
        (0..self.block_shape().len())
            .map(|d| fixed.get(d))
            .collect()
    }

    fn read_params_mut(&mut self) -> &mut crate::storage::ReadParams {
        self.spec.read_params_mut()
    }

    fn set_block_shape_fixed_dims(&mut self, fixed: &[bool]) -> Result<()> {
        let ndim = self.block_shape().len();
        crate::error::ensure!(
            fixed.len() == ndim,
            InvalidArgument,
            "ndim does not match block_shape_fixed_dims length: expected {ndim}, got {}",
            fixed.len()
        );
        self.spec.dynamic_mut().block_shape_fixed_dims = fixed.iter().copied().collect();
        Ok(())
    }
}

macro_rules! impl_array_storage {
    ($Storage:ident < $($lt:lifetime,)? ET >) => {
        impl<$($lt,)? ET> crate::util::Sealed for $Storage<$($lt,)? ET> {}
        impl<$($lt,)? ET> StorageBase for $Storage<$($lt,)? ET>
        where
            ET: crate::ElementType,
        {
            type ElementType = ET;

            #[inline(always)]
            fn read_data<'rd>(
                &'rd self,
                index: &Index<'_>,
                context: &Context,
                out: crate::storage::OutBuf<'_, 'rd>,
            ) -> Result<()> {
                self.0.read_data(index, context, out)
            }

            #[inline(always)]
            fn shape(&self) -> &[u64] {
                self.0.shape()
            }
            #[inline(always)]
            fn dtype(&self) -> &Dtype {
                self.0.blocks.dtype()
            }

            #[inline(always)]
            fn spec(&self) -> ArraySpec<'_> {
                self.0.spec.as_ref()
            }

            fn info(&self) -> crate::storage::ArrayStorageInfo<'_> {
                crate::storage::ArrayStorageInfo::new("Compact")
            }

            fn downcast_variant_ref(&self) -> Option<crate::storage::StorageVariantRef<'_>> {
                let view = self.0.as_view().element_type_change().unwrap();
                Some(crate::storage::StorageVariantRef::compact(CompactView(view)))
            }

            type ElementTypeChange<NewET: ElementType> = $Storage<$($lt,)? NewET>;
            #[inline]
            fn element_type_change<NewET: ElementType>(self) -> Result<Self::ElementTypeChange<NewET>> {
                Ok($Storage(self.0.element_type_change()?))
            }
        }
    };
}
impl_array_storage!(Compact<ET>);
impl_array_storage!(CompactView<'a, ET>);
impl_array_storage!(CompactMmap<ET>);

/// Methods of the block-compressed storages [`Compact`], [`CompactView`] and [`CompactMmap`], and
/// of pointers to them.
///
/// An [`Array`] of such a storage has the same methods (see e.g. [`Array::block_shape`]).
///
/// See also [`CompactStorageMethodsMut`].
pub trait CompactStorageMethods: StorageBase + crate::util::Sealed {
    /// See [`Array::block_shape`].
    fn block_shape(&self) -> &[BlockSize];

    /// See [`Array::codec`].
    fn codec(&self) -> &crate::storage::Codec;

    /// See [`Array::compression_filters`].
    fn compression_filters(&self) -> &[crate::storage::Filter];

    /// See [`Array::clone_compact`].
    fn clone_compact(&self) -> Result<Compact<Self::ElementType>>
    where
        Self: Sized;
}
macro_rules! impl_compact_storage_methods {
    ([$($gen:tt)*] $S:ty) => {
        impl<$($gen)*> crate::storage::CompactStorageMethods for $S {
            #[inline]
            fn block_shape(&self) -> &[crate::storage::BlockSize] {
                self.0.block_shape()
            }

            #[inline]
            fn codec(&self) -> &crate::storage::Codec {
                self.0.codec()
            }

            #[inline]
            fn compression_filters(&self) -> &[crate::storage::Filter] {
                self.0.filters()
            }

            fn clone_compact(&self) -> Result<Compact<Self::ElementType>> {
                Ok(Compact(self.0.to_owned()?))
            }
        }

        impl<$($gen)*> crate::storage::StorageReadParamsMut for $S {
            #[inline]
            fn read_params_mut(&mut self) -> &mut crate::storage::ReadParams {
                self.0.read_params_mut()
            }
        }


        impl<$($gen)*> crate::__private::BlockShapeFixedDims for $S {
            fn block_shape_fixed_dims(&self) -> Vec<bool> {
                self.0.block_shape_fixed_dims()
            }

            fn set_block_shape_fixed_dims(&mut self, fixed: &[bool]) -> crate::error::Result<()> {
                self.0.set_block_shape_fixed_dims(fixed)
            }
        }
    };
}
impl_compact_storage_methods!([ET: ElementType] Compact<ET>);
impl_compact_storage_methods!(['a, ET: ElementType] CompactView<'a, ET>);
impl_compact_storage_methods!([ET: ElementType] CompactMmap<ET>);
macro_rules! impl_compact_storage_methods_ptr {
    ($Ptr:ty) => {
        impl<S: CompactStorageMethods> CompactStorageMethods for $Ptr {
            #[inline]
            fn block_shape(&self) -> &[BlockSize] {
                (**self).block_shape()
            }

            #[inline]
            fn codec(&self) -> &crate::storage::Codec {
                (**self).codec()
            }

            #[inline]
            fn compression_filters(&self) -> &[crate::storage::Filter] {
                (**self).compression_filters()
            }

            #[inline]
            fn clone_compact(&self) -> Result<Compact<Self::ElementType>> {
                (**self).clone_compact()
            }
        }
    };
}
impl_compact_storage_methods_ptr!(&S);
impl_compact_storage_methods_ptr!(&mut S);
impl_compact_storage_methods_ptr!(Box<S>);
impl_compact_storage_methods_ptr!(std::rc::Rc<S>);
impl_compact_storage_methods_ptr!(std::sync::Arc<S>);

/// Methods of the block-compressed storages that allow mutable access.
///
/// See also [`CompactStorageMethods`].
pub trait CompactStorageMethodsMut: CompactStorageMethods {}
impl<ET: ElementType> CompactStorageMethodsMut for Compact<ET> {}
macro_rules! impl_compact_storage_methods_mut_ptr {
    ($Ptr:ty) => {
        impl<S: CompactStorageMethodsMut> CompactStorageMethodsMut for $Ptr {}
    };
}
impl_compact_storage_methods_mut_ptr!(&mut S);
impl_compact_storage_methods_mut_ptr!(Box<S>);

impl<S: CompactStorageMethods> Array<S> {
    /// The shape of one block, in elements per dimension.
    ///
    /// Each block is compressed on its own, so a read decompresses every block it touches, in
    /// full. Blocks at the end of a dim may be padded with zeros out past the array's shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::CompactParams;
    /// use ndarray::Array2;
    ///
    /// let data = Array2::<f32>::zeros((100, 100));
    /// let params = CompactParams::new().block_shape(&[32, 64])?;
    /// let a = Array::compact_ndarray_with(&data, params)?;
    /// assert_eq!(a.block_shape(), &[32, 64]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn block_shape(&self) -> &[BlockSize] {
        self.storage.block_shape()
    }

    /// The codec the blocks were compressed with.
    ///
    /// Comes from the stored data, so for an array read from a file it is the codec the file was
    /// written with.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::Codec;
    /// use ndarray::array;
    ///
    /// let a = Array::compact_ndarray(&array![1.0f32, 2.0, 3.0])?;
    /// assert!(matches!(a.codec(), Codec::Zstd));
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn codec(&self) -> &crate::storage::Codec {
        self.storage.codec()
    }

    /// The filters applied to each block before compression, in the order they were applied.
    ///
    /// Comes from the stored data, like [`codec`](Self::codec).
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::{CompactParams, Filter};
    /// use ndarray::array;
    ///
    /// let data = array![1u32, 2, 3];
    /// let params = CompactParams::new().filters(&[Filter::BitShuffle])?;
    /// let a = Array::compact_ndarray_with(&data, params)?;
    /// assert!(matches!(a.compression_filters(), [Filter::BitShuffle]));
    /// # Ok::<(), jix::Error>(())
    /// ```
    #[inline]
    pub fn compression_filters(&self) -> &[crate::storage::Filter] {
        self.storage.compression_filters()
    }

    /// Copy this array into a new [`Compact`] that owns its data.
    ///
    /// The compressed blocks are copied as they are, without decompressing them, so it is much
    /// cheaper than [`compact`](Array::compact), which decodes and re-encodes the data. The copy
    /// keeps the block shape, codec, compression level, filters and read params.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::ArchiveValidation;
    /// use ndarray::array;
    ///
    /// let tmp_dir = tempfile::tempdir()?;
    /// let path = tmp_dir.path().join("data.jix");
    /// Array::compact_ndarray(&array![1i32, 2, 3])?.write_to_file(&path)?;
    ///
    /// let len = std::fs::metadata(&path)?.len();
    /// // Safety: the file is not modified while it is mapped.
    /// let mmap = unsafe { Array::read_from_file_mmap(&path, 0, len, ArchiveValidation::default())? };
    /// let copy = mmap.clone_compact()?;
    /// drop(mmap);
    /// drop(tmp_dir);
    /// assert_eq!(copy.into_typed::<i32>()?.to_ndarray()?, array![1, 2, 3]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn clone_compact(&self) -> Result<Array<Compact<S::ElementType>>> {
        self.storage.clone_compact().map(Array::from_storage)
    }
}

impl<S: crate::__private::BlockShapeFixedDims> crate::__private::BlockShapeFixedDims for Array<S> {
    fn block_shape_fixed_dims(&self) -> Vec<bool> {
        self.storage.block_shape_fixed_dims()
    }

    fn set_block_shape_fixed_dims(&mut self, fixed: &[bool]) -> Result<()> {
        self.storage.set_block_shape_fixed_dims(fixed)
    }
}

/// Compressed 1D storage of typed items, divided into independently-encoded fixed-size blocks.
///
/// Items are stored as a flat sequence of `nitems` elements of type `dtype`. The sequence is
/// split into blocks of `block_size` items each; every block is compressed independently using
/// the codec pipeline described by `codec_params`. All blocks are full - `nitems` must be an
/// exact multiple of `block_size`.
///
/// The compressed bytes of all blocks live in a single byte buffer (`block_data`), in any order.
/// A parallel array of [`BlockLocation`] entries (`blocks_loc`) gives O(1) random access: block
/// `i` occupies `blocks_loc[i].len` bytes of `block_data` starting at `blocks_loc[i].offset`.
///
/// # Storage backends
///
/// The generic parameter `S: `[`BlockTableStorage`] determines how `block_data` and `blocks_loc`
/// are held in memory:
/// - [`Owned`] - heap-allocated; produced by [`OwnedBlockTableBuilder`].
/// - [`View<'a>`] - borrowed slice; zero-copy view into an existing byte buffer.
/// - [`Mmap`] - memory-mapped file; data is read from disk on demand by the OS.
///
/// # Invariants
///
/// - `block_size > 0`
/// - `nitems % block_size == 0`
/// - `blocks_loc.len() == nblocks`
pub(crate) struct BlockTable<S>
where
    S: BlockTableStorage,
{
    pub(crate) block_data: S::Data<u8>,
    pub(crate) blocks_loc: S::Data<BlockLocation>,

    pub(crate) nitems: u64,

    /// The number of items (not bytes) in each block. All blocks are full (nitems is divisible by
    /// block_size).
    pub(crate) block_size: BlockSize,

    dtype: Dtype,
    codec_params: CodecParams, // TODO: CompactBase also hold specs which hold another codec_params
}

impl<S> BlockTable<S>
where
    S: BlockTableStorage,
{
    /// Get the dtype of items in this storage.
    #[inline(always)]
    pub(crate) fn dtype(&self) -> &Dtype {
        &self.dtype
    }

    /// Get the number of blocks in this storage.
    #[inline(always)]
    pub(crate) fn nblocks(&self) -> u64 {
        self.nitems / self.block_size as u64
    }

    /// Byte offset and length of block `block_idx`'s compressed data within `block_data`.
    #[inline(always)]
    pub(crate) fn block_location(&self, block_idx: u64) -> (u64, BlockSize) {
        let loc = &self.blocks_loc.as_ref()[block_idx as usize];
        (loc.offset(), loc.len())
    }

    #[inline(always)]
    pub(crate) fn codec_params(&self) -> &CodecParams {
        &self.codec_params
    }
}

const _: () = const {
    assert!(
        cfg!(target_endian = "little"),
        "Only little-endian is supported"
    );
};

/// Size of a block along one dimension.
pub type BlockSize = u32;

/// Location of one block within the compressed data buffer: its compressed bytes are the `len`
/// bytes starting at `offset`. Block lengths always fit in `u32`. The fields have alignment 1, so
/// the struct has no padding (12 bytes) and a memory-mapped archive can be read in place at any
/// file offset.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct BlockLocation {
    /// Byte offset into the data buffer where the block's compressed data begins.
    offset: Unaligned<u64>,
    /// Byte length of the block's compressed data.
    len: Unaligned<u32>,
}

const _: () = assert!(size_of::<BlockLocation>() == 12 && align_of::<BlockLocation>() == 1);
impl BlockLocation {
    #[inline]
    pub(crate) fn new(offset: u64, len: u32) -> Self {
        Self {
            offset: Unaligned::new(offset),
            len: Unaligned::new(len),
        }
    }
    #[inline(always)]
    pub(crate) fn offset(&self) -> u64 {
        self.offset.get()
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> u32 {
        self.len.get()
    }
}

/// Abstraction over the backing storage of a [`BlockTable`]'s arrays (`block_data`, `blocks_loc`).
///
/// The associated type `Data<T>` determines how a typed array is held in memory:
/// - [`Owned`] - heap-allocated `Vec<T>`; owns its data.
/// - [`View<'a>`] - a borrowed slice `&'a [T]`; zero-copy view into existing memory.
/// - [`Mmap`] - memory-mapped file via [`MmapData<T>`]; the `Arc<Mmap>` keeps the mapping
///   alive for as long as any `BlockTable<Mmap>` referencing it exists.
pub(crate) trait BlockTableStorage {
    type Data<T: 'static>: AsRef<[T]>;
}

pub(crate) struct Owned(pub(crate) PhantomData<()>);
pub(crate) struct View<'a>(pub(crate) PhantomData<&'a ()>);
pub(crate) struct Mmap {
    pub(crate) mmap: Arc<memmap2::Mmap>,
    pub(crate) base_offset: u64,
}
impl BlockTableStorage for Owned {
    type Data<T: 'static> = Vec<T>;
}
impl<'a> BlockTableStorage for View<'a> {
    type Data<T: 'static> = &'a [T];
}
/// The `BlockTableStorage::Data<T>` type for memory-mapped storage.
///
/// Pairs an `Arc<Mmap>` - which keeps the memory mapping alive - with a raw pointer and
/// length describing the typed slice within it. The pointer is derived directly from the
/// mapped region, so no allocation or copy takes place when reading.
pub(crate) struct MmapData<T: 'static> {
    #[allow(unused)]
    pub(crate) mmap: Arc<memmap2::Mmap>,
    pub(crate) data: (SendSync<*const T>, usize),
}
impl<T: 'static> AsRef<[T]> for MmapData<T> {
    #[inline(always)]
    fn as_ref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(*self.data.0, self.data.1) }
    }
}
impl BlockTableStorage for Mmap {
    type Data<T: 'static> = MmapData<T>;
}

#[cfg(test)]
pub(crate) mod tests {
    // re-export
    pub(crate) use super::construct::tests::{build_from_items, filters_layout_1d};
    use crate::storage::CompactParams;
    use crate::{Array, StorageBase};

    #[test]
    fn methods_describe_blocks_and_codec() {
        use crate::storage::{Codec, Filter};

        let nd = ndarray::Array2::from_shape_fn((5, 7), |(i, j)| (i * 7 + j) as i32);
        let params = CompactParams::new().block_shape(&[2, 3]).unwrap();
        let a = Array::compact_ndarray_with(&nd, params).unwrap();
        assert_eq!(a.block_shape(), &[2, 3]);
        assert!(matches!(a.codec(), Codec::Zstd));
        assert!(matches!(a.compression_filters(), [Filter::ByteShuffle]));

        let params = CompactParams::new()
            .filters(&[Filter::BitShuffle, Filter::ByteShuffle])
            .unwrap();
        let b = Array::compact_ndarray_with(&nd, params).unwrap();
        assert!(matches!(
            b.compression_filters(),
            [Filter::BitShuffle, Filter::ByteShuffle]
        ));
    }

    #[test]
    fn methods_through_pointers() {
        use std::rc::Rc;

        use crate::__private::BlockShapeFixedDims;

        let nd = ndarray::Array2::from_shape_fn((5, 7), |(i, j)| (i * 7 + j) as i32);
        let params = CompactParams::new().block_shape(&[2, 3]).unwrap();
        let mut a = Array::compact_ndarray_with(&nd, params).unwrap();
        a.set_block_shape_fixed_dims(&[true, false]).unwrap();
        let data_ptr = |a: &super::Compact<i32>| a.0.blocks.block_data.as_ptr();
        let ptr = data_ptr(a.storage());

        // Through a `Box`, which allows mutable access
        let mut boxed = Array::from_storage(Box::new(a.into_storage()));
        assert_eq!(boxed.block_shape(), &[2, 3]);
        boxed.read_params_mut().set_read_size((16, 32));
        let copy = boxed.clone_compact().unwrap();
        assert_ne!(data_ptr(copy.storage()), ptr);
        assert_eq!(copy.read_params().read_size(), (16, 32));
        assert_eq!(copy.block_shape_fixed_dims(), [true, false]);

        // Through a shared pointer
        let rc = Array::from_storage(Rc::new(boxed.into_storage()));
        let copy = rc.view().clone_compact().unwrap();
        assert_ne!(data_ptr(copy.storage()), ptr);
        assert_eq!(copy.to_ndarray().unwrap(), nd);
    }

    #[test]
    fn methods_on_view_and_mmap() {
        use crate::__private::BlockShapeFixedDims;
        use crate::storage::{CompactStorageMethods, Filter};

        let nd = ndarray::Array2::from_shape_fn((6, 5), |(i, j)| (i * 5 + j) as f64);
        let params = CompactParams::new()
            .block_shape(&[4, 2])
            .unwrap()
            .filters(&[Filter::BitShuffle])
            .unwrap();
        let a = Array::compact_ndarray_with(&nd, params).unwrap();

        let variant = a.storage().downcast_variant_ref().unwrap();
        let view = variant.as_compact().unwrap();
        assert_eq!(view.block_shape(), &[4, 2]);
        assert!(matches!(view.compression_filters(), [Filter::BitShuffle]));

        // The block shape and filters come from the file, and a later compact keeps the filters.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.jix");
        a.write_to_file(&path).unwrap();
        let len = path.metadata().unwrap().len();
        let validation = crate::storage::ArchiveValidation::default();
        let mut mmap = unsafe { Array::read_from_file_mmap(&path, 0, len, validation) }.unwrap();
        assert_eq!(mmap.block_shape(), &[4, 2]);
        assert!(matches!(mmap.compression_filters(), [Filter::BitShuffle]));
        assert!(matches!(
            mmap.compact().unwrap().compression_filters(),
            [Filter::BitShuffle]
        ));

        assert!(mmap.set_block_shape_fixed_dims(&[true]).is_err());
        mmap.set_block_shape_fixed_dims(&[true, false]).unwrap();
        assert_eq!(mmap.block_shape_fixed_dims(), [true, false]);
    }
}
