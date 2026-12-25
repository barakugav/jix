# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Jix is a multi-dimensional array library with **block-compressed storage** and **lazy-evaluated operations**, written
in Rust with Python bindings. Two independent features: (1) arrays split into a grid of
independently Zstd-compressed nd-blocks, so reads decompress only the touched blocks; and (2) lazy
operation chains where every op returns a new view and the whole pipeline is encoded in the static
type, then runs in a single decompression pass when output is requested. Compact and plain arrays
can also be mutated in place (`a[index] = value` in Python), re-compressing only the touched blocks.

## Crate Layout - there is NO Cargo workspace

Each crate is built and tested **independently from its own directory**. The root has no
`Cargo.toml`, and `Cargo.lock` files are per-crate (gitignored). `cargo <cmd> -p jix` from the repo
root will NOT work - you must pass `--manifest-path` or `cd` into the crate directory first.
Prefer `--manifest-path`.

| Directory | Cargo package | Purpose |
|-----------|---------------|---------|
| `jix/` | `jix` | Core Rust library - `Array<S>`, dtype system, ops, storage, archive |
| `jix-macros/` | `jix-macros` | Proc-macro crate. Provides `#[derive(Dtyped)]` |
| `jix-py/` | `jix-python` (lib name `jix`) | PyO3 bindings; publishes the `jix` Python package. Depends on `jix` as `jix_core` with `half` + `num-complex` enabled |
| `jix/schema/` | `jix-schema-gen` (`publish = false`) | Standalone protobuf codegen (see Serialization below) |

## Common Commands

Run from within the relevant crate directory.

```bash
# --- Core library (cd jix) ---
cargo build
cargo test --all-features                 # run all Rust tests
cargo test --all-features <test_name>     # run a single test by name substring
cargo hack check --feature-powerset --depth 2   # CI checks the feature powerset
python run_miri.py --all-features <test_name>   # Miri (with Tree Borrows) on chosen tests; very slow

# --- Python bindings (cd jix-py) ---
maturin develop                           # build + install the extension into the active venv
cargo test --all-features --all-targets   # Rust-side tests of the bindings
maturin generate-stubs --out python      # regenerate the .pyi type stubs
pytest python/tests --numprocesses auto   # Python tests - ALWAYS use --numprocesses auto (pytest-xdist)

# --- Benchmarks ---
cd jix-py && python python/benches/run_all.py   # Python comparison suite (jix vs numpy/blosc2/zarr) -> results/
cd jix && cargo bench                            # Rust benchmarks (criterion; HTML at target/criterion/report/index.html)
cd jix && cargo bench --bench valgrind           # Valgrind instruction counts (Linux + valgrind + gungraun-runner matching the pinned gungraun); used by the pr_report CI job
cd jix-py && cargo bench --bench valgrind        # Same for the Python bindings, calling them through PyO3; also needs an active venv with numpy

# --- Static analysis of the hot loops (llvm-mca, every wheel platform; setup in the script's docstring) ---
# Always LLVM >= 23: Rust >= 1.100 (RUSTUP_TOOLCHAIN=1.100) and an llvm-mca of rustc's LLVM major
# version, from any source (e.g. Homebrew's llvm, a distro package). If none can be had, the LLVM
# release on GitHub (github.com/llvm/llvm-project/releases) always has it: if downloading it is
# blocked, ask for access to GitHub. Never analyze with an older LLVM or an llvm-mca of another major
# version, its numbers are meaningless.
python scripts/analyze_llvm_mca/analyze.py --out <dir> [--platform x86_64-v3] [--fn 'add_*']
python scripts/analyze_llvm_mca/compare.py <new dir> <base dir>   # per-kernel speedups between two runs

# --- Coverage (from repo root) ---
python scripts/coverage_report.py --out <dir>              # all targets; --out is required
python scripts/coverage_report.py --out <dir> --fast       # skip the slow instrumented pytest leg
python scripts/coverage_report.py --out <dir> jix --open   # one target, open the HTML when done

# --- Formatting & linting (per crate, plus ruff/ascii from repo root) ---
cargo fmt --all -- --check                 # in each of jix/schema, jix-macros, jix, jix-py
cargo clippy --all-features
ruff --config .ruff.toml format            # Python formatting
ruff --config .ruff.toml check             # Python linting
python scripts/check_only_ascii.py         # see "ASCII-only" constraint below

# --- Regenerate protobuf Rust (requires protoc installed; cd jix/schema) ---
cargo run                                  # rewrites jix/src/archive/schema/_proto_gen/
```

The `.venv` at `{repo-root}/.venv` is normally already activated in the shell - do NOT
prefix commands with `source .venv/bin/activate` by default. Only activate (or create) it
if a command actually fails because the venv is missing or inactive.

Python dev dependencies: before installing them, make sure a venv is activated at
`{repo-root}/.venv`. If it does not exist, create it with uv using Python 3.13:

```bash
uv venv --python 3.13 .venv      # only if .venv does not already exist
source .venv/bin/activate
uv pip install -r scripts/dev_requirements.txt   # maturin, pytest, pytest-xdist, hypothesis, ruff, mkdocs...
```

## Architecture

### `Array<S: StorageBase>` - the generic core

`StorageBase` (`jix/src/storage/core_trait.rs`, sealed: every impl also needs an empty
`impl crate::util::Sealed for X {}` marker) exposes exactly three things: `shape()`, `dtype()`,
and `read_data(index, ctx, out)` which reads a rectangular sub-region (an `Index`: a start and a
size per dimension) as a `StridedBuf` - a block of bytes plus one byte stride per dimension
(`jix/src/storage/buf.rs`). **Everything** - arithmetic, slicing, reductions, serialization - is
built on top of these three.

`read_data` has two modes, mirroring NumPy's `out=`, picked by `out: OutBuf`:

- **pull** (`OutBuf::pull(&mut slot)`) - the impl puts the cheapest buffer it can in the slot, a
  borrowed view into its own memory (possibly with broadcast 0-stride dims) or a freshly
  materialized one, with strides of its choosing. Shape ops exploit this to hand back a re-strided
  view instead of copying, patching the strides of the inner read's buffer in place.
- **push** (`OutBuf::push(&mut dst)`) - the region is written into `dst` at `dst`'s own strides.
  This is what lets a whole op pipeline write straight into the caller's final destination.

Both return `Result<()>`. Inside the crate, `StorageExt::read_data_pull` / `read_data_push`
wrap the two modes. Impls start with `check_out_buf(&out, ...)`, then either forward `out` to an
inner read, or call `out.materialize(ctx, out_shape, dtype, layout)`, which resolves the two modes
into a single writable buffer - the caller's in push mode, a pooled allocation put in the slot in
pull mode - or end with `out.set(view, ...)`, which hands a view back or copies it into `dst`.

`Array::to_buf_strided(index, ctx)` (pull) and `Array::to_buf_strided_into(index, out, ctx)`
(push) are the array-level entry points: the same two modes, plus a heuristic that cuts an
oversized request into pieces sized by the context's read size, read one at a time.
`Array::to_buf_slice(index, buf, ctx)` is the shorthand for a packed row-major destination.

Mutations go through a second trait, `StorageMut` (same file):
`write_data_fn(index, ctx, spec, data)` calls `data` with sub-regions of `index` and an `OutBuf`
that `data` fills as a `read_data` would, so a lazy source is read straight into the mutated
storage. `Array<S: StorageMut>` gets `set`,
`assign_ndarray`, `assign_ndarray_ptr` and `assign_array` (`jix/src/array/write.rs`). `Compact`
decodes only the blocks the region covers in part, re-encodes every touched block, appends them
and switches the block locations once all are written; `Plain` (with `A: PlainDataMut`) reads the
whole region before copying it in. Both leave the array unchanged when a mutation fails. Lazy ops,
`CompactMmap` and `PlainView` are read-only.

Every storage carries one piece of compile-time info as an associated type, **`ElementType`** -
either the element type itself (`Compact<f32>`: known at compile time) or `TypeDyn` (runtime-only;
arrays loaded from disk start here). `Storage` is the shorthand for `StorageBase<ElementType = T>`
with `T: Dtyped`, and **all element-wise ops require it**. Recover a typed array from a `TypeDyn`
one with `Array::into_typed::<T>()` (runtime-checked against the header).

The number of dims is always a runtime property (`shape().len()`); internally per-dim data lives in
`DimArray<T>` (a stack `ArrayVec` of capacity `NDIM_MAX`). `Dimension` (`Dim<N>` / `DimDyn`) and
`IntoDimension` are crate-internal argument helpers; public APIs take shapes as `&[u64]` (e.g.
`compact_fn`, whose callback gets the index as `&[u64]`). `to_ndarray::<D>()`
/ `to_ndarray_sub::<D>()` return an ndarray of the caller's `D: ndarray::Dimension` (runtime ndim
check). In tests and examples let the comparison pin `D` (`assert_eq!(a.to_ndarray()?, array![..])`);
otherwise annotate it with an imported type (`use ndarray::Ix2;` ... `to_ndarray::<Ix2>()`).

### Lazy evaluation via the type system

Every operation returns `Array<Op<...>>` wrapping its input(s); the type parameter accumulates the
whole pipeline (e.g. `Array<Sum<Add<PermuteDims<Compact>, Compact>>>`). There is **no runtime
evaluation graph or scheduler - the type IS the execution plan.** Shape ops (`Reshape`, `Slice`,
`Broadcast`, `PermuteDims`, `InsertDim`, `RemoveDim`, ...) just remap index ranges without copying.
Nothing runs until you materialize via `.to_ndarray()`, `.compact()`, or `.write_to_file()`/`.write_to()`
- at which point the compiler-inlined pipeline executes in a single block-by-block read loop.

### Storage backends (`jix/src/storage/`)

- `Compact<T>` / `CompactMmap<T>` - heap-allocated / memory-mapped block-compressed storage (the
  main backends).
- `PlainBase<A, ET>` - zero-copy view over a contiguous/strided in-memory buffer, so plain
  ndarrays can participate in the same op chains. `A: PlainData` keeps the buffer alive (and, if
  also `PlainDataMut`, lets it be written): `Plain<ET>` owns it, `PlainView<'a, ET>` /
  `PlainViewMut<'a, ET>` borrow it.
- `ArrayAny<ET = TypeDyn>` (= `Array<StorageAny<ET>>`) - storage-erased (`Arc<dyn StorageBase>`)
  for holding mixed storage types in one collection; keeps the element type `ET`, so an
  `ArrayAny<f32>` still has element-wise ops. `ArrayAnyMut` (`StorageAnyMut`) is its owned,
  mutable counterpart (`Box<dyn StorageMut>`, not `Clone`).
- `StorageRwLock<S>` (`jix/src/storage/lock.rs`) - a mutable storage behind a read-write lock, so
  an `Array<Arc<StorageRwLock<S>>>` can be cloned and still be mutated (`Arc<S>` / `Rc<S>` are
  `StorageMut` when `&S` is). Reads copy the region out under the read lock, mutations take the
  write lock, and its spec sets the `may_lock` flag, which every op propagates. Like
  `std::sync::RwLock`, locking it again from the thread that is mutating it may deadlock, so a
  mutation's source must not read the mutated array (jix-py checks this before `__setitem__`).

### Block storage & codec pipeline

Arrays are an n-d grid of fixed-size blocks, each compressed independently; `BlockTable`
(`jix/src/storage/compact/mod.rs`) tracks per-block offsets for random access, and a `Context` carries
scratch buffers, a zstd decompressor, the read params and a read cache. `StorageBase::read_data`
takes one explicitly; the `to_buf_*` methods take an `Option<&Context>`, and with `None` (as do
all other `Array` read/compact/write methods) create one per call that borrows a thread-local
decompressor (`Context::thread_ctx`). When no block shape is given, one is auto-selected
according to the CPU cache sizes.
Codec pipeline (`jix/src/codec/`): `raw bytes -> filters (byte-shuffle default, bit-shuffle) -> codec
(zstd) -> stored bytes`, reversed on read. Write settings (block layout, codec, level, filters) live in
`CompactParams`; the codec, level and filters are serialized into the archive, so readers never
need to know them in advance, and a read array is compacted and mutated again with them. Read-time
settings such as the read size (how much data one read pass pulls) live in `ReadParams` and are
never stored: `Context::read_params_mut`, or `Array::read_params_mut` on a compact or plain array,
whose `read_params()` the reads without a context use. Methods specific to
compact or plain storages are defined on the storage traits `CompactStorageMethods(Mut)` /
`PlainStorageMethods(Mut)` (plus `StorageReadParamsMut`, shared by both), and mirrored as inherent
methods on `Array<S>` for such an `S`, so users don't import the traits; only storages implement them.

### Type system (`jix/src/dtype.rs`)

Runtime `Dtype` records kind/size/alignment per element. Supports **scalar dtypes** (`i8..i64`,
`u8..u64`, `f16`, `f32/f64`, `Complex<f32>/Complex<f64>`, `bool8`), **struct dtypes** (named fields
with byte offsets, NumPy-style), and an **inner shape** (a small fixed sub-array per element). The
`Dtyped` trait maps a Rust type to its `Dtype`; `#[derive(Dtyped)]` (from `jix-macros`) implements it
for `#[repr(C)]` structs. `bool8`/`f16`/`Complex` live in `jix::scalar`; `f16`/`Complex` are gated
behind the `half` / `num-complex` features. Every bit pattern of a `Dtyped` type must be valid, as
arrays are read from files and NumPy buffers unvalidated, so the boolean element type is
`jix::scalar::bool8` (zero is false, any other byte true) and not `bool`; examples use the
`bool8::TRUE` / `bool8::FALSE` constants.

### Serialization (`.jix` files, `jix/src/archive/`)

Archive = protobuf metadata (shape, block shape, codec config) + raw compressed block bytes. Multiple
arrays can be packed back-to-back in one file, each read back by byte offset + length. A lazy view can
be streamed straight to disk without ever materializing the full result.

The `.proto` sources live in `jix/schema/proto/jix/v1/`. They are **not** compiled at build time -
the `jix-schema-gen` crate (`cd jix/schema && cargo run`, needs `protoc`) regenerates committed Rust
into `jix/src/archive/schema/_proto_gen/`. Edit a `.proto` -> rerun the generator -> commit the output.

### Python bindings (`jix-py/`)

PyO3 + the `numpy` crate. The Python `Array` wraps an `ArrayAny`; operations dispatch over the
runtime dtype (`jix-py/src/ops/common/dispatch.rs`, `dtype_promote.rs`, `broadcast.rs`). The `.pyi`
stubs come from PyO3's own introspection (the `experimental-inspect` feature) via
`maturin generate-stubs`. Type hints come from `FromPyObject::INPUT_TYPE` / `IntoPyObject::OUTPUT_TYPE`;
for types that lack a precise one (e.g. everything from the `numpy` crate) wrap them in a type from
`jix-py/src/type_hint.rs`. String annotations in `#[pyo3(signature = ...)]` are emitted as quoted
strings without imports, so avoid them. The generated `jix-py/python/jix/jix.pyi` is gitignored
(regenerate locally; it won't show up in `git status`). Python source (the thin `__init__.py`
re-export, which also defines the function aliases such as `jix.pow`, + tests) is under `jix-py/python/`.

**Never wait on a storage lock with the GIL held.** An array may sit on a `StorageRwLock`, and
reading it (`read_data`, `to_buf_*`, `write_to`, ...), and even `info()` and
`downcast_variant_ref()`, may take that lock. If the thread holding it waits for the GIL, the two
deadlock. So run any such call inside `py.detach`, and keep the result (and any `StorageVariantRef`
or `ArrayStorageInfo`, which hold the lock while alive) inside the closure. `spec()`, `shape()` and
`dtype()` never lock. A storage tree with a lock has `spec().flags().may_lock()` set, which
`numpy()` checks to skip its no-detach fast path for small reads.

A mutable array (`mutable=True`) holds a `StorageRwLock<StorageAnyMut>` (`PyArray::new_mut`), and
`__setitem__` mutates it: a value that may lock is first checked not to read the array itself
(`shares_storage_impl`), and a plain value (a NumPy array, a list or a scalar) is copied straight
from its memory with `assign_ndarray_ptr`.

## Adding an operation

An op typically exists in two places that must stay in sync: the Rust implementation under
`jix/src/ops/` and its Python dispatch wrapper under `jix-py/src/ops/`. Both are laid out by op
family, with the same file names:

- `ops/elementwise/` - `op1.rs` / `op2.rs` hold only the `Op1` / `Op2` engines and their macros
  (`define_op1!` / `define_op2!` for the op structs, `define_array_op1_method!` /
  `define_array_op2_method!` for the `Array` methods), and `op2_scalar.rs` holds
  `define_op2_scalar!` for an op's scalar storage, e.g. `DivScalar<S, T, Rhs>` for `a / 2.0`
  and `DivScalar<S, T, Lhs>` for `2.0 / a` (a commutative op maps both to `Rhs`), its operators,
  and `ScalarKernel`: an `Op1` kernel running the op's kernel with the scalar splatted, so no extra
  inner loop;
  the ops live in family files (`arith`,
  `div_rem`, `rounding`, `exp_log`, `trig`, `cmp`, `min_max`, `bitwise`, `bit_count`,
  `float_special`, `cast`, `complex`, `map`, `select`).
- `ops/reduction/` - `common.rs` holds the reduction engine and macros; the ops live in
  `arith`, `variance`, `min_max`, `bools`, `custom`.
- `ops/shape_ops/` - one file per shape op.

jix-py uses the same family files under `ops/elementwise/`, but keeps its reduction and shape op
wrappers in single files (`ops/reduction.rs`, `ops/shape_ops.rs`).

In core, a family file holds, in order: its scalar traits and per-dtype impls (a
`pub(crate) mod traits`, re-exported as `jix::scalar::*` through the `traits` aggregators in the
`mod.rs` files), the op structs, one `impl Array<S>` block with their methods, and the tests. Python
tests are named after the same families (`jix-py/python/tests/test_<family>.py`). In jix-py, never
name a file after a `#[pyfunction]` it holds (e.g. `slice.rs` holding `slice`): PyO3 generates a
hidden module of the function's name that `#[pymodule_export]` relies on, and the file module would
shadow it - that is why `cast` lives in `elementwise/casting.rs`. After changing the Python surface,
regenerate stubs with `maturin generate-stubs --out python`.

## Testing Conventions

- **Rust:** tests are inline `#[cfg(test)] mod tests` blocks inside the source files (no top-level
  `tests/` directory). Property tests use `proptest`; shared strategies/assertions live in
  `jix/src/util/test_util.rs`.
- **Python:** `hypothesis` property tests in `jix-py/python/tests/`, with strategies in
  `tests_util.py` that intentionally mirror the Rust `test_util.rs`. Always run under pytest-xdist
  (`--numprocesses auto`). Requires `maturin develop` first.
- Write elementwise reference implementations as plain Python loops, not `np.vectorize`: it is simpler
  and has no measurable effect on test speed.

## Key Constraints

- **ASCII-only source** - `scripts/check_only_ascii.py` fails CI on any non-ASCII byte in a tracked
  file. Use `-` (hyphen), not em-dashes/unicode, in code and docs.
- **Warnings-as-errors is CI-only.** `.github/workflows/ci.yaml` sets `RUSTFLAGS=-D warnings` on each
  build/check/clippy/test step, so warnings - and, via `#![warn(missing_docs)]` in each crate root,
  missing doc comments on public items - are hard errors in CI but only warnings locally. Reproduce
  locally with `RUSTFLAGS="-D warnings" cargo <cmd>`.
- **Little-endian targets only** - enforced by a compile-time assertion.
- **Unsafe code follows Tree Borrows**: a strided view
  borrowed from elsewhere may only access its elements, never the bytes between them, so never
  build a `&[u8]` / `&mut [u8]` over the span of one; `StridedBuf` holds just a pointer,
  and `PtrNoalias` / `PtrMutNoalias` a zero-sized reference. Check unsafe changes with
  `jix/run_miri.py`, which runs Miri with `-Zmiri-tree-borrows` (Miri's default, Stacked Borrows,
  rejects this design).
- **Max 8 array dimensions** (`NDIM_MAX`); **max 4 inner dtype dimensions** (`DTYPE_NDIM_MAX`).
- **Rust edition 2024, MSRV 1.89.0.** Element types must be `Copy + Send + Sync + 'static` and not
  `Drop`.
- Formatting: rustfmt `max_width = 100` (`.rustfmt.toml`); ruff `line-length = 120` (`.ruff.toml`).
- Cargo features (core `jix`): `half` (enables `f16`), `num-complex` (enables `Complex`); default is
  neither. CI checks the full feature powerset, so guard feature-gated code carefully.
