#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

//! Multi-dimensional array library with block-compressed storage and lazy-evaluated operations.
//!
//! Jix arrays behave like regular n-dimensional arrays, but store their data in compressed blocks
//! and decode them on demand. The library is designed around two ideas:
//!
//! - **Block-based compression** - the array is divided into an n-dimensional grid of fixed-size
//!   blocks, each compressed independently. Only the blocks touched by a read request are
//!   decompressed, enabling efficient random-access into large arrays without loading everything
//!   into memory. Similarly, mutating an element or a sub-region recompresses only the relevant
//!   blocks.
//!
//! - **Lazy operation chains** - every operation (arithmetic, shape manipulation, type cast,
//!   reduction, ...) returns a new [`Array<Op<...>>`](Array), rather than a materialized result.
//!   Computation only runs when data is explicitly requested (e.g. via
//!   [`.to_ndarray()`](Array::to_ndarray) or [`.compact()`](Array::compact)). Because the full
//!   operation chain is encoded in the static type, the compiler can inline the entire pipeline
//!   into a single efficient read loop with no virtual dispatch.
//!
//! # Quick start
//!
//! ```
//! use jix::Array;
//! use jix::dtype::Dtyped;
//! use ndarray::{Ix2, array};
//!
//! // Compress a 2-D f32 ndarray into a block-compressed Array<Compact>.
//! let mut a = Array::compact_ndarray(&array![[1.5f32, 2.0, -9.0], [3.14, 6.17, 0.0]])?;
//! assert_eq!(a.shape(), &[2, 3]);
//! assert_eq!(a.dtype(), &f32::DTYPE);
//!
//! // Decompress into a regular `ndarray::Array2<f32>` array.
//! let decompressed = a.to_ndarray::<Ix2>()?;
//! assert_eq!(decompressed[[0, 0]], 1.5);
//!
//! // Read a single element and a sub-region. Only the blocks they touch are
//! // decompressed, not the whole array, so random access reads are relatively fast.
//! assert_eq!(a.get(&[1, 1])?, 6.17);
//! assert_eq!(
//!     a.to_ndarray_sub(&[0..2, 1..3])?,
//!     array![[2.0, -9.0], [6.17, 0.0]]
//! );
//!
//! // Mutate a region in place. Only the blocks it touches are decompressed and re-compressed.
//! a.assign_ndarray(&[0, 1], &array![[7.0f32, 8.0]])?;
//! assert_eq!(a.get(&[0, 2])?, 8.0);
//!
//! // Build a lazy operation pipeline - no data is read yet.
//! let ones = Array::compact_ndarray(&ndarray::Array2::<f32>::ones((2, 3)))?;
//! let result = a                  // Array<Compact>
//!     .exp()                      // Array<Exp<Compact>>
//!     .floor()                    // Array<Floor<Exp<Compact>>>
//!     * 2.0                       // Array<MulScalar<Floor<...>, f32>>
//!     + ones;                     // Array<Add<MulScalar<...>, Compact>>
//!
//! // materialize the pipeline into a new compressed Array<Compact>
//! let result_compressed = result.compact()?;
//! // or, materialize into an uncompressed jix Array<Plain> (cheaper than compact, useful
//! // e.g. to reuse an intermediate view that would otherwise be recomputed on every read)
//! let result_plain = result.to_plain()?;
//! // or alternatively, materialize into an uncompressed ndarray::Array
//! let result_decompressed = result.to_ndarray::<Ix2>()?;
//! // or alternatively, materialize directly to disk without ever holding the
//! // full result in memory - blocks are decompressed, transformed, re-compressed
//! // and written one at a time.
//! let tmp_dir = tempfile::tempdir()?;
//! result.write_to_file(tmp_dir.path().join("result.jix"))?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # When should I use this library?
//!
//! Jix's two main features - block-compressed ndarrays and lazy operation chains -
//! can be used independently, and each fits a different scenario.
//!
//! - **Random access to a compressed array.**
//!   When you want to minimize the size of an array - on disk or in memory - but still need
//!   to read small regions of it at a time, jix's compact arrays let you decompress just the
//!   blocks that overlap each read. The same applies when you have many small arrays and want
//!   to keep their combined footprint low.
//!   A classic example is a machine-learning data loader that randomly samples chunks from
//!   a large dataset. This use case needs only the compact array - no lazy pipeline required.
//! - **Reducing peak memory usage of array ops**
//!   Usually, in crates like `ndarray` or the `NumPy` library, a full intermediate array is
//!   allocated for every step in a chain of operations, which can lead to high peak memory usage.
//!   Jix's lazy operation chains avoid this by building a pipeline that compute each output block
//!   one by one, so the peak memory is bounded by O(block_size). This also has the benefit of
//!   better cache locality, but most of the times this alone doesn't achieve better performance
//!   than the common eager libraries.
//! - **Computation on arrays that don't fit in memory.**
//!   For arrays too large to hold in memory, jix's lazy operation chains let you mmap an array
//!   from disk, apply a pipeline of operations on top of it, and stream the result back to
//!   disk - without ever holding the full array in memory, not even in its compressed form.
//!   This use case needs only the lazy pipeline; you can build it on a plain array backed
//!   by an mmap'd file, without using the compact format.
//!
//! ## When NOT to use jix
//!
//! - if you want to compress an array but always read it in full, you don't need jix at all - just
//!   zip and unzip the whole array with a general-purpose compressor. Although some of jix filters
//!   are dtype aware, so you may want to test the compression ratio and speed for your specific
//!   data.
//!
//! # Core type: `Array<S>`
//!
//! [`Array<S>`](Array) is generic over its storage backend [`S: StorageBase`](StorageBase). The
//! storage trait has three main methods: `shape()`, `dtype()`, and `read_data(sub_range)`.
//! Everything else - slicing, arithmetic, reductions, serialization - is implemented on top of
//! those three.
//!
//! The type parameter `S` carries the full operation chain at compile time:
//!
//! ```text
//! Array<Compact>
//!   .neg()                 -> Array<Neg<Compact>>
//!   .reshape(...)          -> Array<Reshape<Neg<Compact>>>
//!   .permute_dims(&[1, 0]) -> Array<PermuteDims<Reshape<...>>>
//!   .add(other)            -> Array<Add<PermuteDims<...>, Compact>>
//!   .sum(0)                -> Array<Sum<Add<...>>>
//!   .compact()?            -> Array<Compact>  - materialize
//! ```
//!
//! There is no runtime evaluation graph or scheduler. The type system *is* the execution plan.
//!
//! # Storage backends
//!
//! | Type | Description |
//! |------|-------------|
//! | [`Array<Compact<...>>`](storage::Compact) | Heap-allocated block-compressed array. The main backend of the library. |
//! | [`Array<CompactMmap<...>>`](storage::CompactMmap) | Block-compressed array served from a memory-mapped file. Created by [`Array::read_from_file_mmap`]. |
//! | [`Array<Op<...>>`](ops) | Lazy operation views defined in [`ops`]. Wrap one or more arrays; apply their transformation on each read. |
//! | [`Array<Plain<T>>`](storage::Plain) | Zero-copy view of a contiguous or strided in-memory buffer. Created by [`Array::plain_ndarray`] (owned) or [`Array::plain_ndarray_ref`] (borrowed). |
//! | [`ArrayAny`] / [`ArrayAnyMut`] | Storage-erased arrays, to hold different storages in one type. [`ArrayAnyMut`] owns its storage, and can be mutated. |
//!
//! # Operations
//!
//! All operations live in [`ops`], and most are also available as methods on [`Array<S>`](Array);
//! the multi-array ones such as [`concatenate`](ops::concatenate) and [`stack`](ops::stack) are
//! free functions. They include:
//!
//! **Element-wise unary** - `neg`, `abs`, `exp`, `ln`, `sqrt`, `floor`, `ceil`,
//! `round`, `sign`, `sin`, `cos`, `tan`, ...
//!
//! **Element-wise binary** (via `+`, `-`, `*`, `/`, `%` operator overloads and named methods) -
//! `add`, `sub`, `mul`, `div`, `pow`, `minimum`, `maximum`, ...
//!
//! The `+`, `-`, `*`, `/`, `%`, `&`, `|` and `^` operators also take a scalar on either side.
//! It is passed to the op's kernel as is, without building a constant array:
//!
//! ```
//! use jix::Array;
//! use ndarray::array;
//!
//! let a = Array::compact_ndarray(&array![1.0f32, 2.0, 4.0])?;
//! let result = 1.0 - a * 0.5; // Array<SubScalar<MulScalar<Compact, f32>, f32>>
//! assert_eq!(result.to_ndarray()?, array![0.5, 0.0, -1.0]);
//! # Ok::<(), jix::Error>(())
//! ```
//!
//! **Comparisons** - `equal`, `not_equal`, `greater`, `greater_equal`, `less`, ...
//!
//! **Logical** (the bitwise ops below, applied to `bool8` arrays) - `not`, `bitand`, `bitor`,
//! `bitxor`; plus `is_nan`, `is_finite`, `is_infinite`
//!
//! **Bitwise** (via `&`, `|`, `^`, `!` operator overloads and named methods) - `bitand`, `bitor`,
//! `bitxor`, `not`, `bitwise_shift_left`, `bitwise_shift_right`, `count_ones`, ...
//!
//! **Reductions** - `sum`, `mean`, `min`, `max`, `argmin`, `argmax`, `any`, `all`, ...
//!
//! **Shape operations** - `reshape`, `slice`, `permute_dims`, `broadcast`,
//! `insert_dim`, `remove_dim`, `flip`, `roll`, `tile`, `repeat`, `concatenate`, `stack`
//!
//! **Type cast** - `cast::<T>()` converts each element to T.
//!
//!
//! # Mutating arrays
//!
//! An array whose storage implements [`StorageMut`] can be mutated in place, using
//! [`set`](Array::set), [`assign_ndarray`](Array::assign_ndarray), or other assignment methods.
//! The mutable storages are [`Compact`](storage::Compact), [`Plain`](storage::Plain)
//! and [`ArrayAnyMut`]. Memory-mapped arrays, borrowed views and lazy operation views are read-only.
//!
//! Mutating a region of a compact array decompresses only the blocks the region covers in part,
//! and re-compresses every block it touches, with the codec, compression level and filters of the
//! array. Mutating a single element re-compresses its whole block, so mutate in bulk where you can,
//! and pick a block shape that matches how the array is mutated.
//!
//! ```
//! use jix::Array;
//! use ndarray::array;
//!
//! let mut a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6]])?;
//! a.set(&[0, 0], 10)?;
//! a.assign_ndarray(&[1, 1], &array![[50, 60]])?;
//! // Assign a lazy pipeline over another array, without materializing it
//! let b = Array::compact_ndarray(&array![[1i32, 1]])?;
//! a.assign_array(&[0, 1], &(b * 7), None)?;
//! assert_eq!(a.to_ndarray()?, array![[10, 7, 7], [4, 50, 60]]);
//! # Ok::<(), jix::Error>(())
//! ```
//!
//!
//! # Element types
//!
//! Jix tracks element types at two levels:
//!
//! **Runtime - [`Dtype`](dtype::Dtype)**
//!
//! Every array carries a runtime [`Dtype`](dtype::Dtype) that records the kind, size, and
//! alignment of each element. Dtypes come in two flavors:
//!
//! - *Scalar dtypes* cover all primitive numeric and boolean types:
//!   `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `f16`, `f32`, `f64`,
//!   `Complex<f32>`, `Complex<f64>`, `bool8` (using `f16` and `Complex` as Rust element types
//!   needs the `half` and `num-complex` features).
//! - *Struct dtypes* group named fields with explicit byte offsets (C aligned or packed layout),
//!   enabling NumPy-style structured dtypes.
//!
//! Both flavors support an *inner shape*: a small fixed-size sub-array baked into each logical
//! element (e.g. `[f32; 3]` has dtype shape `[3]` and itemsize `12`).
//!
//! The [`Dtyped`](dtype::Dtyped) trait maps a Rust type to its `Dtype` at compile time.
//! Implement it for your own `#[repr(C)]` structs:
//!
//! ```rust
//! use jix::dtype::{Dtype, Dtyped};
//!
//! #[derive(Copy, Clone, Dtyped)]
//! #[repr(C)]
//! struct Pixel {
//!     r: u8,
//!     g: u8,
//!     b: u8,
//! }
//!
//! let pixel_dtype = Pixel::DTYPE;
//! assert_eq!(pixel_dtype.itemsize(), 3);
//! let fields = pixel_dtype.fields().unwrap();
//! assert_eq!(fields[0].name, "r");
//! ```
//!
//! **Compile-time - [`ElementType`], [`TypeDyn`]**
//!
//! In addition to the runtime [`Dtype`](dtype::Dtype), the storage type parameter `S` carries the
//! element type at the *type level* via `S::ElementType`:
//!
//! - A [`Dtyped`](dtype::Dtyped) type, e.g. `f32` - the element type is known at compile time.
//!   Arrays constructed from typed sources carry this automatically (e.g.
//!   `Array::compact_ndarray(&array![1.0f32, 2.0])` yields `Array<Compact<f32>>`).
//!   Most of the element-wise operations require it, as they are bounded by a scalar trait of
//!   the element type.
//!
//! - [`TypeDyn`] - the element type is only known at runtime. Arrays loaded
//!   from disk start with this (`Array<Compact<TypeDyn>>`). Call
//!   [`Array::into_typed::<T>()`](Array::into_typed) to assert the expected element type (checked
//!   against the file header at runtime) and unlock element-wise operations:
//!
//! ```no_run
//! use jix::Array;
//!
//! let src = Array::read_from_file("data.jix")?;
//! // src: Array<Compact<TypeDyn>> - element type unknown at compile time
//! // src: Array<S::ElementType = TypeDyn>
//!
//! let typed = src.into_typed::<f32>()?; // runtime check: dtype must be f32
//! // typed: Array<S::ElementType = f32>
//! let result = typed.exp().sum(0).compact()?;
//! # Ok::<(), jix::Error>(())
//! ```
//!
//!
//! # Codec pipeline
//!
//! Each compressed block passes through the following pipeline on write:
//!
//! ```text
//! raw element bytes  ->  filters  ->  codec compress  ->  stored bytes
//! ```
//!
//! On read, the pipeline is reversed. The filters, byte shuffle (the default) and bit shuffle,
//! improve the codec's ratio on numeric data.
//!
//! Codec settings are controlled via [`CompactParams`](storage::CompactParams):
//!
//! - [`codec`](storage::CompactParams::codec) - the compression codec (e.g.
//!   [`Codec::Zstd`](storage::Codec::Zstd)).
//! - [`level`](storage::CompactParams::level) - the compression level.
//! - [`filters`](storage::CompactParams::filters) - the pre-compression filter pipeline (e.g.
//!   [`Filter::ByteShuffle`](storage::Filter::ByteShuffle)).
//!
//! The codec and filter configuration is serialized into the array archive, so readers never need
//! to know ahead of time which settings were used.
//!
//!
//! # Block layout and performance
//!
//! The n-dimensional block shape has a large impact on both compression ratio and read
//! performance. If the access pattern is known in advance, providing a matching block shape can
//! improve performance significantly.
//!
//! When no block shape is specified, the library selects one automatically according to the CPU
//! cache sizes.
//!
//! [`CompactParams`](storage::CompactParams) groups all layout and codec settings. Unset fields
//! are inherited from the source array when compacting or writing.
//!
//! For tile-at-a-time access patterns:
//!
//! ```
//! use jix::Array;
//! use jix::storage::CompactParams;
//! use ndarray::Ix2;
//!
//! let data = ndarray::Array2::<f32>::zeros((512, 512));
//!
//! // Store with 64*64 blocks - one decompression per tile.
//! let array = Array::compact_ndarray_with(&data, CompactParams::new().block_shape(&[64, 64])?)?;
//!
//! for tile_row in 0..8 {
//!     for tile_col in 0..8 {
//!         let row_range = (tile_row * 64)..((tile_row + 1) * 64);
//!         let col_range = (tile_col * 64)..((tile_col + 1) * 64);
//!         let tile = array.to_ndarray_sub::<Ix2>(&[row_range, col_range])?;
//!         println!("tile ({tile_row},{tile_col}) sum: {}", tile.sum());
//!     }
//! }
//! # Ok::<(), jix::Error>(())
//! ```
//!
//! Shape-changing operations (`reshape`, `permute_dims`, `broadcast`) remap how output indices
//! translate to positions in the underlying blocks. When the new layout crosses block boundaries
//! that the original layout respected, a single read may decompress many more blocks than
//! needed.
//!
//! To avoid this, consider materializing the array with [`.compact()`](Array::compact) after a
//! shape change to re-encode with a freshly derived block shape (or
//! [`.to_plain()`](Array::to_plain)), or [`.compact_with()`](Array::compact_with) to choose the new
//! block shape yourself:
//!
//! ```
//! use jix::Array;
//! use jix::storage::CompactParams;
//!
//! // Compress with 64*64 blocks.
//! let params = CompactParams::new().block_shape(&[64, 64])?;
//! let a = Array::compact_ndarray_with(&ndarray::Array2::<f32>::zeros((1024, 1024)), params)?;
//!
//! // Transpose and re-encode with explicit 128*128 blocks.
//! let transposed = a
//!     .permute_dims(&[1, 0])
//!     .compact_with(CompactParams::new().block_shape(&[128, 128])?)?;
//! # Ok::<(), jix::Error>(())
//! ```
//!
//!
//! # Serialization (`.jix` files)
//!
//! Arrays are serialized to a binary archive format (`.jix`): protobuf metadata (such as the
//! array shape, block shape and codec configuration) followed by the raw compressed block data.
//! Multiple arrays can be packed into a single file back-to-back; each is read back
//! independently using a byte offset and length.
//!
//! **Compatibility:** the `.jix` format may change, but jix guarantees future versions will be
//! able to read files by earlier versions. Older versions are not guaranteed to read files
//! written by newer ones.
//!
//! The primary I/O methods are on [`Array`]:
//!
//! | Method | Description |
//! |--------|-------------|
//! | [`write_to_file`](Array::write_to_file) | Write to a new file. |
//! | [`read_from_file`](Array::read_from_file) | Load from file into heap-allocated storage. |
//! | [`read_from_file_mmap`](Array::read_from_file_mmap) | Memory-map a file for zero-copy block access. |
//!
//! A key property: **a lazy view array can be written directly to a file without ever
//! materializing the full result in memory**. The write path compresses block by block, reading
//! from the source lazily:
//!
//! ```
//! use jix::Array;
//! use jix::storage::ArchiveValidation;
//! use ndarray::array;
//!
//! let tmp_dir = tempfile::tempdir()?;
//! let path = tmp_dir.path().join("large.jix");
//! Array::compact_ndarray(&array![[2.3_f32, 6.99], [-99.1, 0.0]])?.write_to_file(&path)?;
//! let len = std::fs::metadata(&path)?.len();
//!
//! // Memory-map the source - blocks are paged in on demand.
//! // Safety: the file is not modified while `src` is live.
//! let src = unsafe { Array::read_from_file_mmap(&path, 0, len, ArchiveValidation::default())? };
//!
//! // Build a lazy pipeline over the mmap'd data.
//! let processed = src.into_typed::<f32>()?.exp().map(|x| x + 1.0f32);
//!
//! // Streaming write: blocks are decompressed, transformed, and re-compressed one at a time.
//! processed.write_to_file(tmp_dir.path().join("modified.jix"))?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//!
//! # Limits
//!
//! - Maximum array dimensions: [`NDIM_MAX`] (8).
//! - Little-endian targets only - enforced by a compile-time assertion.
//! - Element types must implement [`Dtyped`](dtype::Dtyped); they must be `Copy + Send + Sync +
//!   'static` and must not implement `Drop`. They must have no padding bytes, and every bit
//!   pattern must be a valid value, since arrays are read from files without validation - which
//!   is why the boolean element type is [`bool8`](scalar::bool8) and not `bool`.
//!
//!
//! # Acknowledgements
//!
//! This project would not exist without the work of several upstream authors and communities.
//! Specifically, this project was greatly inspired by the
//! [C-Blosc2](https://github.com/Blosc/c-blosc2) library. This crate can almost be seen as a port
//! of ideas and natural Rust evolution of C-Blosc2. See the `THANKS.md` at the repository root for
//! a more complete list of contributors and inspirations, and the `NOTICE` file for full
//! attribution and license text.

mod array;
pub use array::Array;

mod context;
pub use context::Context;

pub(crate) mod codec;

pub mod dtype;

pub mod scalar;

pub mod storage;
pub use storage::{Storage, StorageBase, StorageMut};

mod archive;

pub mod ops;

mod dimension;
mod element_type;
pub use dimension::*;
pub use element_type::*;

mod util;

pub mod error;
pub use error::Error;

/// Compact (compressed) owned array of type `T` (type alias).
pub type CompactArray<T> = Array<storage::Compact<T>>;

/// Plain (uncompressed) owned array (type alias).
pub type PlainArray<T> = Array<storage::Plain<T>>;

/// Plain (uncompressed) borrowed array (type alias).
pub type PlainArrayView<'a, T> = Array<storage::PlainView<'a, T>>;

/// An array whose storage backend is hidden behind an `Arc<dyn StorageBase>`.
///
/// Use `ArrayAny` when you need to hold arrays of different concrete storage types in the same
/// place - for example a `Vec<ArrayAny>` mixing on-disk, in-memory, and lazy views. All runtime
/// metadata (shape, dtype) is available. The element type `ET` is kept: an `ArrayAny<f32>` still
/// supports element-wise operations, an `ArrayAny` (`ArrayAny<TypeDyn>`) needs
/// [`into_typed`](Array::into_typed) first.
///
/// Create one with [`Array::into_any`].
pub type ArrayAny<ET = TypeDyn> = Array<storage::StorageAny<ET>>;

/// An array whose storage backend is hidden behind a `Box<dyn StorageMut>`.
///
/// Like [`ArrayAny`], but the storage is owned instead of shared: it can't be cloned, and it can be
/// mutated, e.g. with [`assign_array`](Array::assign_array) or [`set`](Array::set).
///
/// Create one with [`Array::into_any_mut`].
pub type ArrayAnyMut<ET = TypeDyn> = Array<storage::StorageAnyMut<ET>>;

const BLOCK_SIZE_BYTES_MAX: u64 = 1 << 30;

#[doc(hidden)]
pub mod __private {
    /// EXPERIMENTAL: thread-local scratch buffer reuse, see `benches/thread_alloc.rs`.
    #[doc(hidden)]
    pub use crate::context::set_thread_pool_retain_bytes;
    pub use crate::storage::params::flags::{ArraySpecFlags, ReadTiling};
    pub use crate::storage::scalar::Scalar;
    #[doc(hidden)]
    pub use crate::util::bench_util;

    /// Which dims of the block shape of a compact array are fixed, i.e. keep their block length
    /// when a later `compact` inherits the block shape. Not part of the public API: jix-py uses
    /// it to keep them through a pickle round trip.
    pub trait BlockShapeFixedDims {
        /// One bool per dim, `true` for a fixed dim.
        fn block_shape_fixed_dims(&self) -> Vec<bool>;

        /// Sets which dims are fixed. Fails with `InvalidArgument` if `fixed` does not have one
        /// entry per dim.
        fn set_block_shape_fixed_dims(&mut self, fixed: &[bool]) -> crate::error::Result<()>;
    }
}
