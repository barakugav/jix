# Writes to `Compact` arrays - design notes

Status: discussion only, nothing implemented. Branch `experimental/array-writes`.

## 1. The trait

```rust
/// A storage whose elements can be overwritten in place. Sealed, like `StorageBase`.
pub trait StorageMut: StorageBase {
    /// Overwrite the region `index` with the elements at `data`.
    ///
    /// # Safety
    ///
    /// `data` must point to `index.size()` elements of `self.dtype()`, laid out at `strides`
    /// (one byte stride per dim), readable for the whole call and not aliasing `self`.
    unsafe fn write_data(
        &mut self,
        index: &Index<'_>,
        data: *const u8,
        strides: &[usize],
        context: &ReadContext, // TODO: not a read - needs an encoder, see below
    ) -> Result<()>;
}
```

Notes on the signature:

- **Context.** A write needs a zstd compressor (a `CCtx` is large, around a MiB at level 3,
  so it must be reused like the decompressor is), a decoded-block scratch buffer, a compressed-output buffer
  (`encode_bound`), and the decompressor for read-modify-write of partially covered blocks. Either
  `ReadContext` grows a `RefCell<Option<(level, Compressor)>>` (and is later renamed `Context`), or
  a `WriteContext` wraps a `ReadContext` plus the encoder. A thread-local compressor, mirroring the
  thread-local decompressor, serves the context-less path.
- **Strides are `usize`**, as on the read side, so negative strides (NumPy flipped views) need
  normalizing by the caller (Python layer: copy, or flip the source).
- **Object safety.** No generic methods, so `dyn StorageMut` works; Python needs it (or an
  `as_compact_mut()` hook next to `as_compact()`), since `ArrayAny` is `Arc<dyn StorageBase>`.
- **Atomicity.** Encode every touched block first, then commit all the new locations at the end.
  A failure (OOM, codec, I/O) then leaves the array unchanged, at no extra cost: the commit only
  rewrites a few `BlockLocation`s. Appended bytes are a free staging area (unreferenced until the
  commit, truncated on failure); an in-place overwrite has to encode into scratch first.
- **One loop for every source.** Make the internal primitive "for each touched block, fill its
  region of the decoded block buffer":

  ```rust
  fn update_blocks(
      &mut self,
      index: &Index<'_>,
      ctx: &Context,
      fill: &mut dyn FnMut(&Index<'_> /* sub-region */, &mut StridedBuf<'_> /* dst */) -> Result<()>,
  ) -> Result<()>;
  ```

  `write_data` is `fill = NdCopier` from `(data, strides)`. Writing a lazy `Array<S2>` is
  `fill = src.read_data(sub_index, ctx, OutBuf::push(dst))`: push mode streams the whole source
  pipeline straight into the decoded block, so `a[idx] = expr` never materializes `expr`. It is the
  mirror image of how reads push into the caller's buffer.
- Typed safe wrappers on `Array<S: StorageMut>`: `write_slice(start, &[T])` /
  `write_ndarray(start, view)`, `assign(start, Array<S2>)` (with broadcasting), `fill(index, T)`.

## 2. The per-call write algorithm

1. Compute the touched block range exactly like `read_data_uncached`.
2. Per touched block:
   - **Fully covered** (for an edge block: covered up to the array end): no decode. Copy the source
     into a block buffer and **zero the padding explicitly**: pooled buffers are uninitialized,
     and the padding of edge blocks must stay zero (make it a documented invariant; it also makes a
     later resize free, see 7).
   - **Partially covered**: decode (read-modify-write), patch the region, re-encode.
3. Stage the encoded bytes, then commit (placement policy: section 3).

Write amplification: writing one element costs a decode + encode of a whole block (blocks are
sized to the CPU cache, tens to hundreds of KiB). Scalar writes in a loop are hopeless without
batching (section 5).

Constant fill: compress the constant block once and reuse the bytes for every fully covered block.
Further, the format already lets several locations point at the same bytes, so
`zeros(huge_shape)` can store one block (dedup / sparse arrays for free). Garbage accounting and
compaction then have to treat a slot as live while any location references it.

## 3. Where do the new blocks go?

Constraints:

- (a) The read path (`BlockTable::block_bytes`) must stay one O(1), branch-light indirection.
- (b) **mmap: never overwrite bytes a reader may have mapped** - another process, an `Arc<Mmap>`
  clone in this process, or the `&[u8]` over the mapping that the decoder reads from (memory
  changing under a `&[u8]` is UB). So files are append-only / copy-on-write. An in-memory `Compact` under `&mut self` has no
  readers and can overwrite in place freely.
- (c) Files want crash consistency.
- (d) Serialization already compacts: `BlockTable::write_content` copies the blocks in logical order
  (`write_to`, pickle), so garbage never reaches a freshly written file.
- (e) Python value semantics want cheap snapshots (section 6).

### Option A - one buffer: in place if it fits, else append; amortized compaction

- If the new compressed block fits its old slot, overwrite in place; else append to the end of
  `block_data` and count the old slot as garbage.
- Slot capacity: either the current `len` (a slot only shrinks), or a side table kept in memory only
  (not serialized - serialization compacts anyway). Optional slack, like Postgres' `fillfactor`:
  round a *rewritten* block's slot up (e.g. +12.5%), so hot blocks get headroom and cold ones stay
  tight.
- Trigger: compact when `garbage >= k * live`. Then space amplification is `<= 1 + k` and write
  amplification `<= 1 + 1/k` (each compaction copies `live` bytes, paid for by the `k * live`
  bytes written since the last one). `k = 1` gives `<= 2x` both ways.
- **Sliding in-place compaction** (mark-compact GC style): sort live slots by offset, `memmove` each
  down to a write cursor (the cursor never passes an unprocessed live slot), truncate. No 2x peak.
- Pros: no format change, read path unchanged, smallest diff (`BlockTable`, `as_ref()` and
  `CompactView` untouched). Cons: compaction is one O(live) pause; `Vec` growth reallocs copy the
  whole buffer; no cheap snapshots; for a file, only works if this array's data section is at EOF.

### Option B - free-space map, reuse holes (HDF5, Postgres FSM)

Best-fit placement into holes, optionally with size classes. Variable-size blocks fragment; HDF5 is
the cautionary tale (files never shrink, `h5repack` needed). Skip unless profiling demands it.

### Option C - fixed slots + hole punching (InnoDB transparent page compression)

Every block gets a slot of `encode_bound(block_bytes)`; offsets become implicit and writes always
go in place, with `fallocate(PUNCH_HOLE)` returning the unused tail of each slot to the filesystem.
In memory it defeats compression; on disk it is platform-specific, wastes up to one FS block per
block, and in-place writes break (b) and (c). Not recommended.

### Option D - segments (log-structured: Bitcask, LFS, LSM)

`block_data` becomes a list of segments; a location names `(segment, offset, len)`. Old segments
are immutable; writes append to the tail (active) segment. Compaction is per segment: pick the
segment with the most garbage, copy its live blocks to the tail, drop it - incremental, bounded
pauses. LFS' cost-benefit cleaning applies: clean low-utilization, cold segments first; keeping
rewritten (hot) blocks in their own segments keeps cold segments full.

- Segments are `Arc<[u8]>` in memory, files (or file regions) on disk. A base file stays read-only
  mmapped; new segments are new files or the file tail.
- Snapshot = clone the segment list (refcounts) + the location table (12 B/block).
- **Location encoding, format compatible:** steal the top 16 bits of `BlockLocation::offset` for the
  segment id (48 bits = 256 TiB per segment). A single-segment table is bit-identical to today's
  format (segment 0), so `BlockLocation` stays 12 bytes and readable in place from mmap.
- Degenerate cases: 1 segment = Option A; `nblocks` segments = Option E.

### Option E - one allocation per block

`Vec<Arc<[u8]>>`: the allocator does the free-space management and there is never compaction.
Snapshots = clone the `Vec` (about 10k refcount bumps per GiB at 100 KiB blocks). One allocation
per block is fine at these block sizes, but it gives up the contiguous buffer that `as_ref()` ->
`BlockTable<Borrowed>` / `CompactView` rely on.

### Recommendation

- Move "where are block `i`'s bytes" behind the `BlockTableStorage` impl instead of assuming one
  contiguous `block_data`; the read path stays one indirection.
- **Phase 1 (in-memory `Compact`): Option A**, with staging + commit, in-place-if-fits, sliding
  compaction at `garbage >= live`, plus explicit `garbage_bytes()` / `compact_storage()` so users
  can see it and turn auto-compaction off.
- **Later (mmap, Python snapshots): Option D**, which A grows into without a format break thanks to
  the segment-id-in-offset encoding.

## 4. Is this a database problem? Yes - mostly the easy corner of one

Mapping: block = page, `blocks_loc` = page table / index, compressed variable-size pages = the hard
case every storage engine with compression hits. Our key space is dense (`0..nblocks`), fixed and
known in advance, each key has exactly one live version, and there are no range scans or merges -
so we always have read amplification 1 and only trade **write amplification (compaction copies)
against space amplification (garbage)**.

- **Bitcask** (Riak): append-only data files + an in-memory keydir `key -> (file, offset, size)` +
  merging of old files. That is Option D almost exactly, with a dense array instead of a hash map.
- **LSM trees** (LevelDB, RocksDB): immutable files + compaction, a write/space/read amplification
  trade-off. We do not need their read-side merging since the index is exact.
- **Log-structured file systems** (Sprite LFS, F2FS): segment cleaning, cost-benefit policy,
  hot/cold separation.
- **Copy-on-write / shadow paging** (LMDB, ZFS, btrfs): never overwrite live data; write new pages,
  then atomically switch a root pointer. LMDB alternates two meta pages by transaction id, readers
  hold a snapshot (MVCC), and freed pages are reused only once no reader can see them. The model for
  crash-safe, multi-reader mmap writes.
- **InnoDB compressed pages**: fixed compressed page size plus a modification log inside the page,
  page split when recompression overflows; or transparent compression via hole punching (Option C).
- **Postgres**: `fillfactor` headroom for in-place (HOT) updates, `VACUUM` as garbage collection,
  a free-space map (Option B).
- **WAL**: log small logical updates (index + raw bytes) and apply them to blocks later, so small
  writes skip the immediate read-modify-write. Reads must merge the log. A late phase at most.

The array-storage relatives:

- **HDF5 chunked datasets**: chunk B-tree; a rewritten chunk that grows is reallocated; the
  free-space manager fragments and files never shrink without `h5repack`. Lesson: make compaction
  explicit and observable, and let serialization compact.
- **Zarr**: one object per chunk, the store does the allocation. The v3 sharding codec packs chunks
  plus an index into one object - our single-file archive is essentially one big shard.
- **TileDB**: every write is an immutable timestamped fragment, reads merge fragments, then
  consolidation + vacuuming, with time travel. LSM for arrays.
- **TensorStore OCDBT**: append-only data files + a versioned copy-on-write B+tree manifest. Option
  D + shadow paging.
- **Blosc2 super-chunks**: as far as I know, updating a chunk of a contiguous frame appends it and
  rewrites the offsets index, leaving the old chunk as dead space - close to Option A. Blosc2 is already in the benchmark suite, so writes can be compared
  there.

## 5. Batching (the buffer-pool analogue)

Since every call is a read-modify-write of whole blocks, add a write guard:

```rust
let mut w = a.writer()?;   // holds &mut a: no reader sees a half-applied batch
w.write(...)?; w.write(...)?;
w.commit()?;               // encode dirty blocks, then commit locations; drop = rollback
```

It keeps decoded dirty blocks in a bounded uncompressed cache (LRU, byte budget) and encodes on
eviction or commit, like a DB buffer pool with write-back. Reads through the guard can be served
from the dirty blocks. The encode of the dirty blocks is embarrassingly parallel (the expensive
part); the commit is serial.

## 6. Mutation vs. lazy views - the biggest implication

- **Rust is sound by construction**: a write needs `&mut Compact`; `a.view()` borrows `a`; ops
  consume their inputs. `Array<Arc<Compact>>` needs `Arc::get_mut`, or `make_mut` (copy-on-write,
  requires `Compact: Clone`, see `todo.md`). `a.assign(.., a.view())` does not compile.
- **Python is the problem.** `PyArray` is `frozen` and holds `Arc<dyn StorageBase>`, and every
  lazy op clones the `Arc`. If `a[...] = v` mutated shared storage (interior mutability), then
  `b = a + 1; a[0] = 5; b.numpy()` would see the new `a`: laziness turns mutation into action at a
  distance. NumPy users expect `b` frozen (eager ops) but slices to be live views; we cannot give
  both cheaply.
- Options:
  1. **Immutable + functional update**: `a2 = a.at[idx].set(v)` (JAX-style), fits the frozen
     `PyArray`. Must be eager (a new block table sharing the untouched blocks), not a lazy overlay
     op: `x = x.at[i].set(v)` in a loop would build exactly the deep type-erased chains that
     `todo.md` says overflow the stack.
  2. **`__setitem__` with copy-on-write**: `PyArray` holds a locked slot; a write swaps in a new
     version and existing views keep the old `Arc` - value semantics: everything derived before the
     write, slices included, sees the old data (unlike NumPy views). Mutate in place when the `Arc`
     is unique.
  3. Mutation visible through all views. Not recommended.

  1 and 2 both need cheap structural sharing (Option D/E). Snapshot semantics also make
  self-overlapping assignment (`a[1:] = a[:-1]`) correct for free.

## 7. Other implications - checklist

- **The compression level is not stored** (`archive/array.rs`, "The level is not stored"): writes to
  a loaded array re-encode at the default level 3. Store it in `BlockTableHeader` (an additive proto
  field), or take write params. Codec and filters cannot vary per block (one `DecoderCodecConfig`
  per table).
- **Read cache**: cache-id keyed entries live within a single read and writes need `&mut`, so
  nothing goes stale today. Still mint a new `ArrayCacheId` per write: cheap, and any future
  longer-lived cache is correct for free. jix-py's `ArrayCache` only holds the NumPy dtype.
- **Resize / append along an axis** (zarr `append`, HDF5 extendible datasets): a natural follow-up.
  Growing the leading dim appends locations; growing another dim only re-lays-out the location
  table (row-major flattening changes) - no block bytes move. With zero padding, the newly exposed
  region reads as zeros.
- **Archive format**: garbage and aliased locations are already legal (strict validation only checks
  bounds). Segments, a superblock or a stored level need a version bump (`archive/version.rs`).
- **Several arrays in one file**: an array that is not last cannot grow its data section in place.
  (Section offsets are signed and relative, so its data section could be extended to EOF across the
  arrays after it - legal, but gross.) Prefer segments / side files, or only allow writes to the
  last array.
- **mmap specifics**: `memmap2::Mmap` is read-only and fixed-length. Append with `pwrite` and remap,
  or reserve a large mapping up front (LMDB's `mapsize`; touching past EOF is SIGBUS). Old
  `Arc<Mmap>` holders keep working because old bytes never change. Multi-process: one writer
  (`flock`); readers notice new versions through a generation counter. Durability: fsync data
  before the superblock; a double-buffered superblock with checksum + generation; per-block
  checksums (zstd frame checksum) to catch torn writes.
- **`Plain` writes** (also in `todo.md`): a strided copy, but the `todo.md` note about `&mut [u8]`
  over a whole strided span aliasing (UB) matters even more for writes.
- **Python surface**: `__setitem__` / `.at[]`; RHS = scalar, NumPy array, or a lazy jix array, with
  broadcasting; casting rules (NumPy casts the RHS to the LHS dtype unsafely - decide whether to
  follow); a fast path that releases the GIL.
- **Testing**: model-based proptests - random sequences of writes and compactions applied to a
  `Compact` and an ndarray model, comparing full reads and a serialization round trip after each
  step. Invariants: live + garbage == buffer length, live slots never overlap (unless deduped),
  compaction is idempotent.
- **Benchmarks**: aligned / unaligned / scalar write throughput, space amplification over a long run
  of random writes, comparisons with blosc2 and zarr in `jix-py/python/benches`.

## 8. Open questions

1. Python semantics: functional `.at[].set()`, copy-on-write `__setitem__`, or both?
2. Do mmap writes need crash safety in v1, or is "modify in memory, then `write_to`" enough?
3. Is a single writer enough?
4. Store the compression level in the format now?
5. Is a batch / guard API acceptable, or do scalar writes need to be fast on their own?

## 9. Suggested phases

1. `StorageMut` for in-memory `Compact`: staging + commit, Option A placement, explicit + amortized
   sliding compaction, a compressor in the context, typed wrappers (slice, ndarray, lazy array),
   proptests, benchmarks.
2. Batch writer with a dirty-block cache.
3. Python API (after deciding 8.1), with structural sharing.
4. mmap / file writes: segments, superblock, fsync protocol, format version bump.
5. Resize / append along an axis.
