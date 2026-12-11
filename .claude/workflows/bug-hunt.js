export const meta = {
  name: 'bug-hunt',
  description: 'Hunt hard bugs in jix (unsafe/UB, wrong results, panics): module + concept + dynamic hunters, dedup, adversarial verification with repros, report',
  whenToUse: 'Run a full or partial bug hunt over jix. args: {runId, units?, skip?, kinds?, verify?, focus?, minConfidence?}. Afterwards write the returned reportMarkdown to bug-hunt/runs/<runId>/REPORT.md. See bug-hunt/README.md.',
  phases: [
    { title: 'Hunt', detail: 'one agent per module unit, cross-cutting concept, and dynamic tester' },
    { title: 'Dedup', detail: 'merge findings that share a root cause, drop known issues' },
    { title: 'Verify', detail: 'adversarial verifier per finding: refute first, then reproduce' },
    { title: 'Report', detail: 'write bug-hunt/runs/<runId>/REPORT.md' },
  ],
}

// ---------------------------------------------------------------------------------------------
// Arguments
//   runId          output dir name under bug-hunt/runs/ (default "run"); use a date, e.g. "2026-10-21"
//   units          list of unit-id prefixes to run, e.g. ["reduction", "concept-alignment"]; default all
//   skip           list of unit-id prefixes to leave out (applied after units), e.g. units already hunted
//   kinds          subset of ["module", "concept", "dynamic"]; default all
//   verify         false to skip verification (raw hunter output goes to the report); default true
//   focus          extra instructions appended to every hunter prompt
//   minConfidence  "low" | "medium" | "high": only verify findings at or above it; default "low"
//   seed           {label: result} rebuilt by bug-hunt/tools/seed_from_journal.py from the journal
//                  of an earlier attempt at this run (with the same other arguments): agents whose
//                  label is in it return that result instead of running again
// ---------------------------------------------------------------------------------------------
const A = args || {}
const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '_')
const RUN = A.runId || 'run'
const RUN_DIR = `bug-hunt/runs/${RUN}`
// Scratch / repro integration tests carry the run id so that concurrent runs never collide.
const RS = slug(RUN)
const huntTest = u => `hunt_${RS}__${slug(u.id)}_<n>`
const reproTest = f => `repro_${RS}__${f.id.toLowerCase()}`
const KINDS = A.kinds || ['module', 'concept', 'dynamic']
const FOCUS = A.focus ? `\nAdditional focus for this run: ${A.focus}\n` : ''
const CONF_RANK = { low: 0, medium: 1, high: 2 }
const MIN_CONF = CONF_RANK[A.minConfidence || 'low']
const SEV_RANK = { critical: 0, high: 1, medium: 2, low: 3 }

// Crash recovery without the session's resume cache (see tools/checkpoint.sh): a stage takes
// its seeded results only if every earlier stage came entirely from the seed, since a hunter or
// dedup that runs again produces a different finding list and F-ids.
const SEED = A.seed || {}
const seeded = label => Object.prototype.hasOwnProperty.call(SEED, label)
let freshAgents = 0
const run = (prompt, opts, useSeed) => {
  if (useSeed && seeded(opts.label)) return Promise.resolve(SEED[opts.label])
  freshAgents++
  return agent(prompt, opts)
}

// ---------------------------------------------------------------------------------------------
// Units. `ctx` names docs in bug-hunt/context/. Module units review a slice of files in depth;
// concept units trace one invariant across the codebase; dynamic units write and run tests.
// ---------------------------------------------------------------------------------------------

const MODULE_UNITS = [
  {
    "id": "storage-core-read-contract",
    "ctx": [
      "storage-core"
    ],
    "title": "read_data pull/push contract: StorageBase/Storage/StorageMut traits, OutBuf, StridedBuf, Index",
    "files": [
      "jix/src/storage/core_trait.rs:1-269",
      "jix/src/storage/buf.rs:1-591",
      "jix/src/storage/index.rs:1-113",
      "jix/src/storage/mod.rs:1-146"
    ],
    "consult": [
      "jix/src/util/nd_copy.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/util/mod.rs",
      "jix/src/context.rs",
      "jix/src/error/mod.rs",
      "jix/src/array/read.rs",
      "jix/src/array/write.rs",
      "jix/src/ops/shape_ops/permute_dims.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix/src/ops/shape_ops/remove_dim.rs",
      "jix/src/ops/shape_ops/broadcast.rs",
      "jix/src/ops/shape_ops/slice.rs",
      "jix/src/ops/shape_ops/stack.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/storage/plain/read.rs",
      "jix/src/storage/plain/write.rs"
    ],
    "focus": [
      "NEW OutBuf::set push path (buf.rs:513-536): check_out_buf_impl, the span assert, and returning data to the pool (:532) - can data alias out or still be referenced by a cache entry or user source?",
      "NEW StorageMut contract (core_trait.rs:188-231): does it say who checks that a pulled source covers the sub-region (plain/write.rs:24-37 copies without a span check)? Do all crate callers of the unsafe write_data_fn meet it?",
      "CHANGED owned PoolBuf / StridedBuf<'static> pull results (#110): can a buffer go back to the pool (return_to / into_bytes, buf.rs:328-341) while a view or raw pointer into it lives; does into_shared on a writable buffer break any consumer that writes?",
      "Index: can an empty or length-mismatched index reach a storage through a new_unchecked caller (shape ops, reduction common.rs:600, NEW write sub-indices compact.rs:1085 and plain/write.rs:22)? A mismatch is release UB via assert_unchecked (index.rs:91-95).",
      "Pull slot protocol and push identity: every impl fills the slot exactly once on Ok, an Err-filled slot is never reused, read_data_and_map_strides (buf.rs:568-590) relabels writable buffers without make_readonly, and no push path reassigns *out.",
      "check_out_buf_impl (buf.rs:406-453): disjointness for every stride order, ties, saturation, length-1 dims, and pool capacity minus offset used as len.",
      "alloc_out_buf (buf.rs:456-469): unchecked prod(shape)*itemsize on 64-bit relies on every op's shape overflow checks (casts that grow itemsize); non-permutation layout orders."
    ]
  },
  {
    "id": "storage-core-erasure-forwarders",
    "ctx": [
      "storage-core"
    ],
    "title": "Type erasure (StorageAny / StorageAnyMut), pointer forwarders, StorageVariantRef, info, Scalar",
    "files": [
      "jix/src/storage/any/mod.rs:1-69",
      "jix/src/storage/any/repr.rs:1-108",
      "jix/src/storage/any/immutable.rs:1-131",
      "jix/src/storage/any/mutable.rs:1-160",
      "jix/src/storage/ptr.rs:1-205",
      "jix/src/storage/info.rs:1-86",
      "jix/src/storage/scalar.rs:1-190",
      "jix/src/storage/core_trait.rs:270-321"
    ],
    "consult": [
      "jix/src/storage/lock.rs",
      "jix/src/storage/plain/construct.rs",
      "jix/src/storage/plain/read.rs",
      "jix/src/storage/plain/methods.rs",
      "jix/src/ops/into_type.rs",
      "jix/src/ops/shape_ops/slice.rs",
      "jix/src/ops/shape_ops/flip.rs",
      "jix/src/ops/shape_ops/roll.rs",
      "jix/src/element_type.rs",
      "jix/src/storage/params.rs",
      "jix-py/src/array.rs"
    ],
    "focus": [
      "NEW any/repr.rs layout: header placement (offset - size_of AnyHeader) and alignment for every storage alignment and size (ZST, align above header align, 4096), from_storage pointer math, dealloc layout recomputed from Layout::for_value.",
      "NEW refcount and ownership: Clone/Drop orderings, element_type_change Ok and Err paths, into_immutable relying on refcount 1, panics inside alloc_storage_any or AnyMetadata::new - any double drop, leaked header, or header read through a pointer not from alloc_storage_any?",
      "NEW downcast_ref / type_id gate: can it succeed for a type that is not the stored one? jix-py writes through downcast_ref::<StorageRwLock<StorageAnyMut>> (jix-py/src/array.rs:213-218).",
      "NEW unsafe impl Send/Sync for StorageAny / StorageAnyMut (immutable.rs:79-80, mutable.rs:74-75) and the dyn StorageMut -> dyn StorageBase upcast in StorageAnyMut::new and drop: right vtable, right bounds?",
      "NEW cached metadata (shape / dtype / spec, repr.rs:41-54): any path where the wrapped storage changes after wrapping (StorageAnyMut writes, other Arc clones of a StorageRwLock)?",
      "NEW StorageVariantRef + StorageGuard (core_trait.rs:270-321, lock.rs:221-264) and Scalar::downcast_variant_ref 0-stride PlainView (scalar.rs:176-184): drop order inner before guard, read_unbound lifetimes, consumers of as_plain() that assume writability, non-aliasing strides or alignment.",
      "Forwarders (ptr.rs): methods left at defaults (&dyn, Any: read_as_elementwise_pipeline, downcast_variant_ref) or forwarded wrongly via impl_array_storage_forward! to an engine; StorageMut through Rc/Arc of a StorageRwLock while clones read.",
      "Scalar: contiguous fast fill vs strided copy vs Constant pipeline vs plain view agreement (bool8, struct dtypes, 0-d, alignment assert in cast_slice_mut)."
    ]
  },
  {
    "id": "array-frontend-read-paths",
    "ctx": [
      "array-frontend",
      "storage-core"
    ],
    "title": "Array read entry points, get/item, to_plain, request-splitting slow path",
    "files": [
      "jix/src/array/mod.rs:196-423",
      "jix/src/array/read.rs:1-725"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/storage/index.rs",
      "jix/src/error/mod.rs",
      "jix/src/storage/params.rs",
      "jix/src/util/mod.rs",
      "jix/src/util/iter/block.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/storage/plain/construct.rs",
      "jix/src/storage/plain/data.rs",
      "jix/src/context.rs"
    ],
    "focus": [
      "NEW to_plain (read.rs:691-723): on 32-bit, u64 dims are cast as usize before check_alloc_size - can a truncated (zero) dim reach Index::new_unchecked, and does the push read fully initialize the uninit PlainDataOwned before plain_owned?",
      "NEW get/item (read.rs:596-647): bounds rely only on each storage's check_out_buf - is there a storage or forwarder (scalar storages, StorageRwLock, SubDtype, Transmute, Any) whose size-1, all-zero-stride push read is not range-checked or mishandles a 0 stride?",
      "NEW Option<&Context> entry points: with the context no longer tied to 'a, can a pull buffer outlive or borrow the per-call ThreadCtx, and is the ThreadCtx/_cache_scope drop order sound?",
      "Slow path (read.rs:518-571): are pieces disjoint and covering, and is out_offset correct for permuted, padded and offset outs, now that read_shape_heuristic gets the CONTEXT's read size but spec hints from the array?",
      "to_ndarray_sub: does the layout permutation plus len-1 strides make the from_raw_parts_mut/from_slice_mut view exactly cover the uninit ndarray before assume_init?",
      "Is every Index::new_unchecked in read.rs reached with a non-empty, in-shape, <= NDIM_MAX region, and every usize product computed after the matching size check?"
    ]
  },
  {
    "id": "array-frontend-compaction-write",
    "ctx": [
      "array-frontend",
      "storage-mutation"
    ],
    "title": "Compaction, construction from ndarrays/pointers/closures, NEW in-place writes",
    "files": [
      "jix/src/array/compact.rs:1-344",
      "jix/src/array/construct.rs:1-307",
      "jix/src/array/write.rs:1-254"
    ],
    "consult": [
      "jix/src/storage/block.rs",
      "jix/src/storage/compact.rs",
      "jix/src/storage/plain/write.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/storage/params.rs",
      "jix/src/util/mod.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/codec/mod.rs",
      "jix/src/archive/array.rs",
      "jix/src/storage/plain/construct.rs"
    ],
    "focus": [
      "NEW chunk sizing (compact.rs:241-264): max_chunk_size is cast to usize BEFORE check_region_size and chunk_bytes is a u64 product cast to usize - can any chunk dim or byte size escape the 32-bit bound, and is chunk_size[dim] <= max_chunk_size[dim] always?",
      "NEW pooled chunk/block buffers: can stale bytes (struct padding, full blocks gathered by the copier) or slices past max_chunk_bytes be compressed, and are buffers handled correctly on ? error paths?",
      "Is every block index of the C-order grid written exactly once with partial blocks zero-padded before OwnedBlockTableBuilder::into_table?",
      "NEW write.rs assign_array: does the relative sub_idx passed to the closure always match what Compact/Plain write_data_fn hand out, and does check_region(self.shape(), offset, shape) justify Index::new_unchecked when data's ndim differs from self's?",
      "NEW assign_ndarray_ptr_unchecked / set: are start*stride offsets with user strides and the stride-0 stack source in set sound, and which read params does the write context use (source's vs array's)?",
      "FnStorage (construct.rs:213-289): is the aligned write path valid for every dtype alignment, are offsets relative to begin correct for pull and push, and what happens if f panics or reads on the same thread?",
      "Is tune idempotent on block geometry given compact_ndarray_with/compact_fn_with tune before compaction and into_spec re-tunes?"
    ]
  },
  {
    "id": "array-frontend-context-cache",
    "ctx": [
      "array-frontend",
      "storage-mutation"
    ],
    "title": "Context (buffer pool, lazy codec state, thread-local decompressor) and the scoped read cache",
    "files": [
      "jix/src/context.rs:1-443",
      "jix/src/storage/cache_id.rs:1-230",
      "jix/src/storage/params.rs:637-720",
      "jix/src/storage/params.rs:912-988",
      "jix/src/storage/buf.rs:138-170",
      "jix/src/storage/buf.rs:287-370",
      "jix/src/storage/buf.rs:472-551",
      "jix/src/util/buf_pool.rs:40-120",
      "jix/src/codec/mod.rs:176-266"
    ],
    "consult": [
      "jix/src/storage/compact.rs",
      "jix/src/ops/elementwise/op1.rs",
      "jix/src/ops/elementwise/op2.rs",
      "jix/src/ops/elementwise/map.rs",
      "jix/src/ops/elementwise/select.rs",
      "jix/src/ops/elementwise/min_max.rs",
      "jix/src/ops/elementwise/op2_scalar.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/ops/reduction/common.rs",
      "jix/src/ops/shape_ops/broadcast.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix/src/ops/shape_ops/concatenate.rs",
      "jix/src/ops/shape_ops/permute_dims.rs",
      "jix/src/ops/sub_dtype.rs",
      "jix/src/ops/transmute.rs",
      "jix/src/storage/lock.rs",
      "jix/src/storage/any/"
    ],
    "focus": [
      "NEW thread-local decompressor hand-off (context.rs:138-154, 236-249): is the take/replace sound under nested and reentrant reads, panics, TLS teardown, and a Send ThreadCtx handle moved to another thread?",
      "NEW lazily created compressor/decompressor behind UnsafeCell (codec/mod.rs:176-193, 259-266): is there any path where two &mut overlap (codec calls back into the context, nested writes sharing a context)?",
      "NEW cache vs mutation (#124): with Compact::clone taking a new id but CompactView/as_view/element_type_change sharing it, StorageRwLock and ArrayAnyMut forwarding ids, can a storage be written while a scope that may hold its id is open?",
      "Can a cache hit (context.rs:329-337) return data for another region, dtype, itemsize or storage, and is every hit that skips Compact/ReductionOp/Select check_out_buf preceded by a validated read of that exact region?",
      "Miss path (context.rs:338-388): are into_shared variants, pull results turned read-only, eviction and scope exit while views are lent, return_shared refcounts, and the re-borrow unwrap at context.rs:381 sound under reentrant reads and errors with a filled slot?",
      "ArrayCacheIdMap (cache_id.rs:63-179): does 'values[i] initialized iff keys[i].is_some()' hold on spill, remove, clear_with, Drop and Clone, including when a value drop panics?"
    ]
  },
  {
    "id": "storage-compact-read-path",
    "ctx": [
      "storage-compact"
    ],
    "title": "Compact read path, block table, mmap backing",
    "files": [
      "jix/src/storage/compact.rs:1-531",
      "jix/src/storage/block.rs:1-214",
      "jix/src/storage/block.rs:274-493"
    ],
    "consult": [
      "jix/src/codec/mod.rs",
      "jix/src/storage/buf.rs",
      "jix/src/storage/context.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/util/iter/nd.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/archive/block.rs",
      "jix/src/archive/array.rs"
    ],
    "focus": [
      "[new] check_element_type in CompactBase::new (compact.rs:211): can any path still build a typed CompactBase whose table dtype differs (mmap read, compact_with, downcast_variant_ref 157-160)?",
      "Fast path 1 (compact.rs:366-375) and direct decode (500): do the conditions imply the out region is exactly one packed block, including size-1 dims, 0-d and padded edge blocks?",
      "Every get_unchecked / copier.copy in read_data_slow (446-457, 513-525): are offsets from the ext iterators within both buffers for non-dividing block shapes and partial edge blocks?",
      "BlockTable::new (block.rs:127-146) trusts nblocks / block_size: can a malformed archive or mmap reach read_block with a block_size that disagrees with the spec's block shape?",
      "[changed] return_buf (compact.rs:458, 528): is any buffer returned while still borrowed, or a pooled tmp sliced past its requested length?",
      "Cache hits (compact.rs:258-270, context.rs:295-389): does a push hit with odd dst strides, or a pull hit after element_type_change, return the right bytes?"
    ]
  },
  {
    "id": "storage-compact-clone-pickle",
    "ctx": [
      "storage-compact",
      "py-core"
    ],
    "title": "Views, copies, block-table repack, extension traits, pickling",
    "files": [
      "jix/src/storage/compact.rs:533-913",
      "jix/src/storage/block.rs:215-273",
      "jix/src/storage/block.rs:428-449",
      "jix-py/src/pickle.rs:1-160",
      "jix-py/src/array.rs:1118-1140"
    ],
    "consult": [
      "bug-hunt/context/storage-mutation.md",
      "jix/src/archive/block.rs",
      "jix/src/archive/array.rs",
      "jix/src/lib.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/storage/context.rs"
    ],
    "focus": [
      "[new] to_owned / shrink_data (block.rs:226-249, 438-448): memory amplification from duplicate or overlapping locations, panics on 32-bit, an Err after an already-applied write (compact.rs:906-911)?",
      "[new] Cache ids: as_view shares, to_owned / Clone renew, element_type_change and writes keep - can a cached buffer of one array ever be served for different bytes?",
      "[new] Clone for Compact uses expect (compact.rs:615-619): what happens for Minimal-validated tables with bad locations; is the CompactView clone (620-631) sound?",
      "[new] block_shape_fixed_dims / set_block_shape_fixed_dims (545-566) and the pickle round trip (pickle.rs:21-123): are fixed dims, read_size, codec and mutability all preserved, incl. 0-d and TypeDyn arrays?",
      "[new] write_data_fn_dyn (compact.rs:877-913): truncate on Err, shrink after commit, panic inside the data closure - is the block table always left valid?",
      "[new] Extension traits through &mut S / Box / Rc / Arc (compact.rs:699-741): does any impl forward to the wrong storage or miss BlockShapeFixedDims?"
    ]
  },
  {
    "id": "storage-compact-params",
    "ctx": [
      "storage-compact"
    ],
    "title": "CompactParams, tune, ReadSize, ArraySpec combination",
    "files": [
      "jix/src/storage/params.rs:1-1254",
      "jix/src/util/mod.rs:415-532",
      "jix/src/util/mod.rs:625-633"
    ],
    "consult": [
      "jix/src/lib.rs",
      "jix/src/array/compact.rs",
      "jix/src/archive/array.rs",
      "jix/src/storage/compact.rs"
    ],
    "focus": [
      "[new] ReadSize::new limits (params.rs:23-28) and nitems (32-36): overflow or zero on 32-bit, and the one-block read floor (492-496) for 1 GiB blocks?",
      "[changed] inherit_unset_from_spec (320-350) after the K162 fix: can an inherited block shape with a matching fixed-dims length still exceed 1 GiB or escape the clamp in tune?",
      "tune (374-502): does every check run before every product - can scaling (428-449) or the padded shape product overflow, or yield b == 0 / b > max(s,1) for zero-length dims?",
      "[new] combine_codec_params (1089-1091) and the compact-only codec in into_spec (576-586): do lazy views inherit the right codec when the first input is not compact?",
      "[new] MAY_LOCK flag (1110, 1172-1174) and tiling flags (1193-1251): are they combined correctly across the combine_* paths?",
      "combine_* (1016-1086): empty spec lists, NaN costs / weights (1053 partial_cmp unwrap), ties -> first input?",
      "scale_read_shape (util/mod.rs:473-531): unchecked u64 volume products for large shapes?"
    ]
  },
  {
    "id": "codec-archive-codec-pipeline",
    "ctx": [
      "codec-archive"
    ],
    "title": "Codec pipeline: CodecParams, Encoder/Decoder, byte- and bit-shuffle filters",
    "files": [
      "jix/src/codec/mod.rs:1-288",
      "jix/src/codec/filter.rs:1-52",
      "jix/src/codec/byte_shuffle.rs:1-225",
      "jix/src/codec/bit_shuffle.rs:1-359"
    ],
    "consult": [
      "jix/src/context.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/util/mod.rs",
      "jix/src/storage/block.rs",
      "jix/src/storage/compact.rs",
      "jix/src/array/compact.rs"
    ],
    "focus": [
      "(NEW #124) Can a pool tmp buffer in Encoder::encode (codec/mod.rs:138-172) be returned twice, returned while `data` still borrows it, or read before it is written, given that BitShuffle allocates from and returns to the same pool (bit_shuffle.rs:108,125) while tmp1/tmp2 are held?",
      "(NEW #124) Is the cached compressor in Encoder::compress (codec/mod.rs:176-194), after set_compression_level, byte-for-byte equal to a fresh Compressor::new(level)? What do the error paths at :179-190 leave in context.compressor?",
      "(CHANGED #113/#110) Decoder::decode creates the decompressor lazily with an unwrap (:262), borrows the thread-local one through ThreadCtx, and returns the tmp only on success (:281-283). Can an error leak, lose or corrupt pool or decompressor state?",
      "What does `dst` hold after each Decoder error path? It may be the caller's out buffer through the compact fast path (storage/compact.rs:365-375). Is the length check at :270-274 always before the first filter write?",
      "Is the SIMD byte-shuffle index math (byte_shuffle.rs:49-109,153-193) and every get_unchecked correct for lanes 16/32/64 x itemsize 2/4/8/16, on both the interleave and deinterleave branches, and does the scalar tail start at n_elements_done?",
      "Does the bit-shuffle inverse (bit_shuffle.rs:260-314) undo the forward passes for odd typesize and n % 8 != 0? Does the Decoder's AlternatingBuffers parity (codec/mod.rs:239-256) put the final output in dst for 1 to 4 filters, given that only a debug_assert checks it?"
    ]
  },
  {
    "id": "codec-archive-archive-io",
    "ctx": [
      "codec-archive"
    ],
    "title": "Archive I/O: ArchiveReader/Writer, block table section read/write, validation modes",
    "files": [
      "jix/src/archive/common.rs:1-305",
      "jix/src/archive/block.rs:1-487",
      "jix/src/archive/version.rs:1-46",
      "jix/src/archive/mod.rs:1-31"
    ],
    "consult": [
      "jix/src/storage/block.rs",
      "jix/src/util/mod.rs",
      "jix/src/codec/mod.rs",
      "jix-py/src/archive.rs",
      "jix-py/src/pickle.rs"
    ],
    "focus": [
      "(NEW #128) The zstd level field (block.rs:131-141 write, :276-287,380-384 read): how are 0, negative, out-of-i8 and pre-#128 Empty archives handled? Does every written level read back as the same CodecParams?",
      "(NEW #108) ArchiveReader::new (common.rs:115-158): is the seek arithmetic `Current(start as i64 - end as i64)` and `available` correct for a BufReader with buffered data, a position past EOF, and Python readers whose seek returns None or a huge int?",
      "Are the section bounds (common.rs:285-295) and the Mmap range and pointer checks (block.rs:442-486) enough for every caller `len` and every base_offset, with no out-of-bounds slice or from_raw_parts?",
      "Owned read_section (block.rs:397-439): the chunked zeroed growth, usize::try_from (K189 on 32-bit), and Vec::from_raw_parts layout. read_content reads both sections before it checks block_size, nitems and nblocks: what can a hostile TOC cost?",
      "Strict vs Minimal (block.rs:355-373): Strict accepts overlapping or aliased block ranges. Which consumers sum or copy per-block lengths (to_owned, write_content, shrink_data), and can that amplify memory or output?",
      "BlockArchiveWriter (block.rs:94-243): what happens with unwritten or duplicate block indices, `len as u32`, base offsets in multi-array files, and the append-mode check at :229-235?"
    ]
  },
  {
    "id": "codec-archive-array-format-dtype",
    "ctx": [
      "codec-archive"
    ],
    "title": "Array-level read/write entry points, header validation, dtype protobuf conversions",
    "files": [
      "jix/src/archive/array.rs:1-542",
      "jix/src/archive/schema/conversions.rs:1-181",
      "jix/src/archive/schema/mod.rs:1-8"
    ],
    "consult": [
      "jix/src/dtype.rs",
      "jix/src/storage/compact.rs",
      "jix/src/storage/params.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/storage/lock.rs",
      "jix/src/ops/shape_ops/slice.rs",
      "jix/src/ops/shape_ops/roll.rs",
      "jix/src/ops/shape_ops/flip.rs",
      "jix/src/ops/into_type.rs",
      "jix-py/src/pickle.rs",
      "jix-py/src/array.rs",
      "jix-py/src/archive.rs"
    ],
    "focus": [
      "(CHANGED #123/#127) write_to's compact copy path (array.rs:365-380) holds the downcast_variant_ref guard, which for a StorageRwLock is a read lock, across every call to the user's writer. Can this deadlock (core_trait.rs:270-276), or block a Python writer that mutates the same array?",
      "(CHANGED #123) Is the header shape (self.shape()) always consistent with the variant's block geometry? Is every wrapper that forwards downcast_variant_ref a true identity (slice.rs:126-128, roll.rs:78-80, flip.rs:83-85, into_type.rs:128)?",
      "(CHANGED #112/#128) read_body builds CompactParams from the file (array.rs:533-539). Can tune in CompactBase::new reject, clamp or alter a block shape, codec or level that read_body accepted, or panic on it?",
      "Does the header validation in read_body (array.rs:435-531) check every product or cast before it is used, and in the right order relative to read_content's allocations?",
      "(NEW caller #119) Pickle round trip through write_to and read_from(Cursor, None, Strict) (jix-py/src/pickle.rs:49-51,114): are fixed dims, mutable arrays, and identity views of compact arrays preserved?",
      "Do Dtype::from_proto and to_proto (schema/conversions.rs:10-179) round-trip every dtype new_struct/check_fields/set_shape accepts? Do any accepted dtypes (zero-size fields, packed layouts, nesting depth 32, empty struct) break consumers later?"
    ]
  },
  {
    "id": "pipeline-driver",
    "ctx": [
      "pipeline"
    ],
    "title": "The fused loop, staging, buffer return, inner loops and lane math",
    "files": [
      "jix/src/ops/elementwise/pipeline.rs:1-751"
    ],
    "consult": [
      "jix/src/util/nd_iter_unordered.rs",
      "jix/src/util/nd_iter_unordered_dyn.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/util/mod.rs",
      "jix/src/storage/buf.rs",
      "jix/src/storage/index.rs",
      "jix/src/error/mod.rs",
      "jix/src/context.rs"
    ],
    "focus": [
      "[new #110] Staging and operand buffers go back to the pool at pipeline.rs:313-318 / :450-455. Is anything read after that, and are the Err and panic paths free of leaks and double frees?",
      "[new #122] For the Func-based InnerLoop closure (:144-157, :742-751), do the higher-ranked lifetimes keep dst and status tied to one chunk?",
      "Can inputs_contiguous / output_contiguous be true for an operand whose cursor stride != itemsize (all-size-1 NdIter case, staged output)?",
      "Staging::fill_from cache invariant (stride 0 records usize::MAX) and staging buffer sizes vs chunk_len",
      "REQUIRE_ALIGNED = true paths, incl. the staged-output scatter and aligned [T; LANES] stores",
      "Are the static and dyn drivers equivalent, and what happens with the to_buf_impl operand count at :133-137 when operands() disagrees with N_OPERANDS?",
      "Lane-count const math in inner_loop_per_level and the read_bulk::<1> tail loop",
      "Status accumulation per chunk and the placement of into_result"
    ]
  },
  {
    "id": "pipeline-nodes",
    "ctx": [
      "pipeline"
    ],
    "title": "Operands, output layout, Op1 / Op2 / scalar-op plumbing",
    "files": [
      "jix/src/ops/elementwise/pipeline.rs:753-1028",
      "jix/src/ops/elementwise/op1.rs:1-291",
      "jix/src/ops/elementwise/op2.rs:1-365",
      "jix/src/ops/elementwise/op2_scalar.rs:1-235",
      "jix/src/ops/elementwise/mod.rs:1-71"
    ],
    "consult": [
      "jix/src/storage/core_trait.rs",
      "jix/src/storage/scalar.rs",
      "jix/src/storage/buf.rs",
      "jix/src/context.rs",
      "jix/src/storage/params.rs",
      "jix/src/storage/mod.rs",
      "jix/src/ops/elementwise/cmp.rs",
      "jix/src/ops/elementwise/select.rs",
      "jix/src/ops/elementwise/min_max.rs",
      "jix/src/ops/elementwise/arith.rs",
      "jix/src/ops/elementwise/div_rem.rs",
      "jix/src/ops/elementwise/bitwise.rs",
      "jix/src/ops/reduction/common.rs",
      "jix/src/dtype.rs",
      "jix-py/src/ops/common/dispatch.rs"
    ],
    "focus": [
      "[new #110] Operand::new_input / return_buf_to / Drop (pipeline.rs:779-844): is base_ptr provenance valid after make_readonly and the move into the Cell, and is the buffer never used after it is returned?",
      "[new #117] Is the ScalarKernel Lhs / Rhs argument order right for Sub / Div / RemainderTrunc, is status propagated for a zero scalar divisor, and are the scalar-op-array impls right for every scalar type (bool8, f16, Complex)?",
      "[new #122] Do the Op1 / Op2 / reduction new_impl builders produce the same specs, cache ids and checks as the old generic code, incl. swapped Op2 (cmp.rs:345-420)?",
      "[new #127] Is may_lock propagated by Op1 (with_may_lock) and Op2 (with_may_locks_any_specs)?",
      "Does pick_output_layout produce a non-aliasing layout that fits nitems * itemsize and agrees with the driver's collapse rule?",
      "Do N_OPERANDS / MAX_ITEMSIZE / operands() agree for every node, and is there a dtype check before every transmute_copy?"
    ]
  },
  {
    "id": "pipeline-plumbing",
    "ctx": [
      "pipeline"
    ],
    "title": "MapMultiple, IntoType, DimsArg, ops module",
    "files": [
      "jix/src/ops/elementwise/map.rs:1-432",
      "jix/src/ops/into_type.rs:1-190",
      "jix/src/ops/dims_arg.rs:1-143",
      "jix/src/ops/mod.rs:1-155"
    ],
    "consult": [
      "jix/src/util/arr_sequence.rs",
      "jix/src/storage/mod.rs",
      "jix/src/storage/ptr.rs",
      "jix/src/storage/params.rs",
      "jix/src/element_type.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix/src/ops/shape_ops/remove_dim.rs",
      "jix/src/ops/shape_ops/flip.rs",
      "jix/src/ops/reduction/common.rs"
    ],
    "focus": [
      "[changed #127] MapMultiple spec combination and with_may_locks_any_specs (map.rs:234-279) vs Op2's",
      "Vec / slice MapMultiple scratch and the drop-before-next-call contract of read_bulk_as_iter; the fixed-sequence MAX_ITEMSIZE fix (arr_sequence.rs:221, :320)",
      "[changed #108] IntoType with ElementType::STATIC_DTYPE (into_type.rs:53-61, :115-136): is the inner dtype always checked before a typed pipeline is built, incl. element_type_change?",
      "How does each DimsArg impl's get behave out of range, and does every consumer validate the values?",
      "Constructor errors vs panics on degenerate inputs (zero arrays, shape mismatch, zero-size output)"
    ]
  },
  {
    "id": "pipeline-simd",
    "ctx": [
      "pipeline"
    ],
    "title": "Scalar trait macros and SIMD helpers",
    "files": [
      "jix/src/scalar/simd.rs:1-387",
      "jix/src/scalar/traits_util.rs:1-348",
      "jix/src/scalar/mod.rs:1-30",
      "jix/src/scalar/bool.rs:1-101"
    ],
    "consult": [
      "jix/src/ops/elementwise/op1.rs",
      "jix/src/ops/elementwise/op2.rs",
      "jix/src/ops/elementwise/rounding.rs",
      "jix/src/ops/elementwise/exp_log.rs",
      "jix/src/ops/elementwise/trig.rs",
      "jix/src/ops/elementwise/cmp.rs",
      "jix/src/util/test_util.rs",
      "~/.cargo/registry/src/*/fearless_simd-1.3.0/src/generated/"
    ],
    "focus": [
      "[new #122] float_op1! with simd = |x| expr: inherent-method shadowing in x.$f(), f16 via f32, and SSE2 f64 floor / ceil built from round_ties_even (rounding.rs:37-55) vs std",
      "[new #120] Is the level test in is_f64_on_sse2 (simd.rs:384-387) right for every fearless_simd 1.3 level, and do the other levels' native floor / ceil match std?",
      "map_masks_to_bools / mask8s_from_mask lane order for every element width",
      "map_vectors_different_width chunk / KT / KU arithmetic",
      "Does the scalar fallback for N % lanes != 0 agree with the SIMD body, incl. map_vectors2_status?",
      "Macro arm selection in impl_scalar_op1! / impl_scalar_op2! (bool-output arms, missing bulk fn)",
      "dispatch_baseline! vs runtime dispatch! coverage",
      "Do bool8 ops normalize non-0/1 bytes?"
    ]
  },
  {
    "id": "elementwise-ops-div-rem",
    "ctx": [
      "elementwise-ops",
      "pipeline"
    ],
    "title": "Integer and float division/remainder kernels, incl. the #117 scalar ops",
    "files": [
      "jix/src/ops/elementwise/div_rem.rs:1-881"
    ],
    "consult": [
      "jix/src/ops/elementwise/op2.rs",
      "jix/src/ops/elementwise/op2_scalar.rs",
      "jix/src/scalar/traits_util.rs",
      "jix/src/scalar/simd.rs",
      "jix/src/error/mod.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix-py/src/ops/elementwise/div_rem.rs"
    ],
    "focus": [
      "[new #117] Do DivScalar / RemainderTruncScalar (Lhs and Rhs sides) give the same values and the same DivideByZero errors as Div / RemainderTrunc, in both the bulk and the N=1 tail?",
      "Is MIN / -1 the only non-zero-divisor None from checked_div / checked_rem / checked_rem_euclid, and can the signed floor/euclid/remainder adjustments (div_rem.rs:238, 255, 272-283) overflow?",
      "Do div_rem_trunc and div_rem_trunc_v agree bit for bit for +-0, +-inf, NaN, subnormals and overflowing quotients, now that trunc on SSE2 (the strided baseline) is fearless_simd 1.3's emulation?",
      "Past EXACT_LIMIT (2^24 / 2^53), do the residual-based quotients and the fmod-based remainders stay consistent (divide_floor*b + remainder_floor == a within rounding)?",
      "Is the f16 path (f32 exact quotient, one rounding; native on aarch64+fp16) right for every finite f16 pair?"
    ]
  },
  {
    "id": "elementwise-ops-arith-unary-rounding",
    "ctx": [
      "elementwise-ops",
      "pipeline"
    ],
    "title": "Arithmetic, Pow, unary float ops and rounding (new SSE2 f64 floor/ceil)",
    "files": [
      "jix/src/ops/elementwise/arith.rs:1-736",
      "jix/src/ops/elementwise/rounding.rs:1-154",
      "jix/src/ops/elementwise/exp_log.rs:1-204",
      "jix/src/ops/elementwise/trig.rs:1-251"
    ],
    "consult": [
      "jix/src/ops/elementwise/op1.rs",
      "jix/src/ops/elementwise/op2.rs",
      "jix/src/ops/elementwise/op2_scalar.rs",
      "jix/src/scalar/traits_util.rs",
      "jix/src/scalar/simd.rs",
      "jix/src/util/test_util.rs"
    ],
    "focus": [
      "[new #120] Is the f64 SSE2 Floor/Ceil (rounding.rs:36-55: round_ties_even + fix-up, ceil = -floor(-x)) equal to f64::floor/ceil bit for bit at -0.0, +-0.5, 2^52 - 0.5, >= 2^52, inf and NaN payloads (the SIMD test only uses same_value)?",
      "[changed #120] Do fearless_simd 1.3's SSE2 f32x4/f64x2 floor/ceil/trunc/round_ties_even emulations match the scalar fns at the 2^23 / 2^31 / 2^52 / 2^63 boundaries and for signaling NaN?",
      "[new #117] Do AddScalar/SubScalar/MulScalar compute the right operand order (Sub Lhs = c - x) and is the commutative c op a == a op c mapping bit-exact for f16 and Complex?",
      "Pow: are the NegativePower fallbacks right for every signed width, the i64 > u32::MAX square-and-multiply loop correct, and do the float match arms (0, 1, 2, i32 via f64) agree with powf for NaN / inf / -0 bases?",
      "Do SIMD Abs/Neg/Square wrap at MIN like the scalar fns, and is Sign right for f16, NaN and -0?"
    ]
  },
  {
    "id": "elementwise-ops-cmp-minmax-classify",
    "ctx": [
      "elementwise-ops",
      "pipeline"
    ],
    "title": "Comparisons, ApproxEq, Maximum/Minimum/Clamp and float classification",
    "files": [
      "jix/src/ops/elementwise/cmp.rs:1-732",
      "jix/src/ops/elementwise/min_max.rs:1-395",
      "jix/src/ops/elementwise/float_special.rs:1-168"
    ],
    "consult": [
      "jix/src/ops/elementwise/op2.rs",
      "jix/src/scalar/simd.rs",
      "jix/src/scalar/bool.rs",
      "jix/src/context.rs",
      "jix/src/storage/params.rs"
    ],
    "focus": [
      "[changed #108] Is the rewritten ApproxEq (cmp.rs:208-247) right for inf/inf, inf/finite, MAX vs -MAX (overflowing |a-b|), rtol in (1, 2] and above 2, and f16; is the Complex `&&` per-component rule right?",
      "[changed #124] Does Clamp (min_max.rs:206-245) propagate may_lock and codec params correctly, and is its read_cached / check_out_buf / check_dtype order sound?",
      "Are the mixed u64/i64 formulas exact, and does the swapped Greater/GreaterEqual (Op2::new(b, a, .., true), spec from b) keep operand order, errors and spec consistent?",
      "Do Maximum/Minimum SIMD and scalar agree on NaN (canonical NaN) and signed zero, and is a non-canonical bool8 operand handled consistently?",
      "Is the AVX2 bool mask narrowing for 16/32/64-bit lanes (simd.rs:69-139, 326-360) correct for every comparison and classification op?"
    ]
  },
  {
    "id": "elementwise-ops-bitwise-cast",
    "ctx": [
      "elementwise-ops",
      "pipeline"
    ],
    "title": "Bitwise ops, shifts, bit counting and numeric casts",
    "files": [
      "jix/src/ops/elementwise/bitwise.rs:1-548",
      "jix/src/ops/elementwise/bit_count.rs:1-318",
      "jix/src/ops/elementwise/cast.rs:1-484"
    ],
    "consult": [
      "jix/src/scalar/simd.rs",
      "jix/src/scalar/traits_util.rs",
      "jix/src/ops/elementwise/op1.rs",
      "jix/src/ops/elementwise/op2_scalar.rs",
      "jix-py/src/ops/elementwise/casting.rs"
    ],
    "focus": [
      "[changed #120] Does the SIMD Shr (bitwise.rs:106-121: i32 `cast_unsigned().min(31).cast_signed()`, u32 select) equal unbounded_shr(shift_count(b)) for every (lhs, rhs) signedness pair, incl. negative counts?",
      "[changed #120] Is the CountZeros i32 SIMD body (bit_count.rs:30) equal to the scalar count_zeros?",
      "[new #117] Do BitAnd/Or/XorScalar give canonical bool8 bytes and the right result for every int type, both sides?",
      "Do the cast step chains (cast.rs:195-282, widen/narrow 324-375) and their only_on level lists match Rust `as` at mid-range values (200.0 to u8, 40000.0 to u16, -1.0, 2^31) after the to_float / to_int_precise renames?",
      "Is the jix-py same-size integer cast by transmute_elements_dyn always bit-identical to Cast?"
    ]
  },
  {
    "id": "elementwise-ops-select-transmute-subdtype",
    "ctx": [
      "elementwise-ops",
      "pipeline"
    ],
    "title": "Select, Transmute, SubDtype and Real/Imaginary storages",
    "files": [
      "jix/src/ops/elementwise/select.rs:1-455",
      "jix/src/ops/transmute.rs:1-154",
      "jix/src/ops/sub_dtype.rs:1-203",
      "jix/src/ops/elementwise/complex.rs:1-167"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/context.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/storage/index.rs",
      "jix/src/util/nd_iter_unordered.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/dtype.rs",
      "jix/src/element_type.rs",
      "jix/src/storage/params.rs"
    ],
    "focus": [
      "[changed #110] Is return_buf_strided of the y/cond views (select.rs:215-216) and of SubDtype's tmp (sub_dtype.rs:134) safe for borrowed views, pooled buffers and Shared cache buffers?",
      "[changed #124] Is Select's new read tiling (x.max(SinglePass) only when cond and y are ZeroCopy, select.rs:97-107) and may_lock propagation right, also for Transmute/SubDtype forwarding?",
      "Can a Select cache hit (read_cached before check_out_buf, select.rs:331) serve an index that would fail check_get_range, or a push out of the wrong dtype?",
      "Can the x push into out (or a cache eviction) invalidate the live y/cond views when x, y and cond share storage, and is the typed-loop table right for struct dtypes with itemsize != alignment?",
      "Are SubDtype's with_offset / get_unchecked (sub_dtype.rs:111-120) sound for every parent buffer, and can Transmute / SubDtype pull buffers reach a consumer that assumes the new dtype's alignment?"
    ]
  },
  {
    "id": "reduction-driver",
    "ctx": [
      "reduction"
    ],
    "title": "Reduction driver: construction, bulk/tile loop, state buffers, pool returns, finalize",
    "files": [
      "jix/src/ops/reduction/common.rs:1-20",
      "jix/src/ops/reduction/common.rs:121-648",
      "jix/src/ops/reduction/common.rs:1167-1310"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/context.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/storage/index.rs",
      "jix/src/storage/params.rs",
      "jix/src/util/mod.rs",
      "jix/src/util/iter/nd.rs",
      "jix/src/util/nd_iter_unordered.rs",
      "jix/src/error/mod.rs",
      "jix/src/array/read.rs",
      "jix/src/ops/elementwise/pipeline.rs"
    ],
    "focus": [
      "NEW (#110): `context.return_buf_strided(items)` after every tile (common.rs:621) and `return_buf(tmp_state_buf)` after finalize (644-646) - can a returned buffer still be referenced (an inner storage's own buffer, a Shared read-cache entry a sibling operand still reads, state_buf/out pointing into a slot reused by the next tile's inner read), or be returned twice?",
      "NEW (#112): the tile shape now uses `context.read_size()` (461-465) - does every path, including a top-level read without a context, keep the #108 invariant that a tile is <= isize::MAX bytes, so `tile_size[d] as usize` (598) is lossless on 32-bit (snapped kept dims util/mod.rs:528-533, weighted dims grown to 2*max)?",
      "NEW (#122/#127/#128): out-of-line `new_impl` (132-234) - are dims validation, SUPPORTS_EMPTY, shape overflow check, read_layout_order renumbering, codec_params (208/223), may_lock (226) and cache ids (228-231) forwarded correctly for every input ndim?",
      "state_in_out_buf (513-520) plus in-place finalize (1193-1220): is every kernel that passes the size/align test safe to finalize in place, and can the early return at 1195 skip a needed write?",
      "Unchecked state offset: `get_unchecked_mut(state_offset..)` (603-611) relies on tile containment that is only debug-asserted (590-596) - can any bulk/tile/out-stride combination put state_offset past the state buffer?",
      "Errors after `materialize` (388) - the 32-bit `check_region_size` (530) and the inner read (601) can fail with an uninitialized pooled buffer in the pull slot; does any caller (read_cached_impl, the to_buf_strided pieces, pipeline operands) inspect or reuse that slot after an Err?"
    ]
  },
  {
    "id": "reduction-fold-loops",
    "ctx": [
      "reduction"
    ],
    "title": "Reduction fold loops: kernel contract, reduce_tile_impl, one-cell pairwise/lanes and multi-cell folds, macros",
    "files": [
      "jix/src/ops/reduction/common.rs:21-120",
      "jix/src/ops/reduction/common.rs:650-1166",
      "jix/src/ops/reduction/common.rs:1311-1466"
    ],
    "consult": [
      "jix/src/util/nd_iter_unordered.rs",
      "jix/src/util/mod.rs",
      "jix/src/scalar/simd.rs",
      "jix/src/ops/reduction/min_max.rs"
    ],
    "focus": [
      "NEW (#122): the `&dyn Func` inner-loop dispatch (672-688, 783-794) - does it keep the same INIT/CONTIGUOUS/aligned flag selection and pass the right base_item_idx to every call?",
      "Init vs merge depends only on stream position: `init = base_item_idx == 0` (673) for multi-cell and `assume_init_read` when base_item_idx > 0 (848-853) for one-cell - can len-1 or broadcast reduced dims, reduced dims in reverse memory order, permuted out strides or a kept tile starting mid-block read an uninitialized state or re-init a live one?",
      "One-cell vs multi-cell is chosen by `state_inner_stride == 0` (758) - can an out buffer with a 0 stride on a len>1 kept dim, which skips check_out_buf_impl, reach this path?",
      "ArgMax/ArgMin index correctness across lanes and `idx_step` (980-1007), tails (916), pairwise halves (956-959), lane collapse (1057-1076) and cross-tile merges, with NaN and ties anywhere: is it always the first max?",
      "Contiguous assumptions: `assert_unchecked` on strides (976, 1140-1141) and the synthesized strides of the multi-cell contiguous path (1120) - do the `items_contiguous`/aligned flags (745-770) guarantee them for every coalesced layout?",
      "Lane count constant (866-881) and the [T; LANES] reads (1039-1050) - is `i + LANES <= len` held for every caller, and does the debug stack size of K72 still apply for wide struct dtypes through Reduce?"
    ]
  },
  {
    "id": "reduction-arith-minmax",
    "ctx": [
      "reduction"
    ],
    "title": "Sum/Product/Mean and Max/Min/ArgMax/ArgMin traits and kernels",
    "files": [
      "jix/src/ops/reduction/arith.rs:1-623",
      "jix/src/ops/reduction/min_max.rs:1-443"
    ],
    "consult": [
      "jix/src/ops/reduction/common.rs",
      "jix/src/ops/elementwise/arith.rs",
      "jix/src/ops/elementwise/cast.rs",
      "jix/src/ops/elementwise/min_max.rs",
      "jix/src/scalar/bool.rs",
      "jix/src/scalar/simd.rs"
    ],
    "focus": [
      "NEW: renames to Storage/StorageBase/Sealed and the Mean doc (arith.rs:520-521) - does the doc match the accumulators (i8..i32 in i64, u8..u32/bool8 in u64, i64/u64 in f64, arith.rs:302-318), and can a 64-bit integer Mean overflow somewhere the doc does not mention?",
      "Sum/Product `update_bulk_simd` (arith.rs:16-46): do the scalar fallback on Sse2/Neon and the wide-cast fallback give the same result as the SIMD path for every dtype pair (bool8 -> u64, f16, Complex)?",
      "Sum seeds `-0.0` (arith.rs:103-105) but an empty sum is `+0.0` (386); do the init/merge/finalize paths keep that for one-cell, multi-cell and cross-tile merges?",
      "Mean in-place finalize (state i64/u64/f64 to f64 output, Complex<f64>) when the state lives in `out`: is the NEEDS_FINALIZE claim and the size/align check right for every Mean dtype?",
      "Arg update/merge tie and NaN rules (min_max.rs:60-75): is `merge_states` associative and commutative over disjoint index ranges with NaN on both sides, and do the NEEDS_FINALIZE = false claims for Max/Min (162, 242) hold for every dtype?"
    ]
  },
  {
    "id": "reduction-variance-bools-custom",
    "ctx": [
      "reduction"
    ],
    "title": "Variance/Std (Welford), All/Any, and the user-closure Reduce",
    "files": [
      "jix/src/ops/reduction/variance.rs:1-508",
      "jix/src/ops/reduction/bools.rs:1-152",
      "jix/src/ops/reduction/custom.rs:1-333",
      "jix/src/ops/reduction/mod.rs:1-34"
    ],
    "consult": [
      "jix/src/ops/reduction/common.rs",
      "jix/src/scalar/simd.rs",
      "jix/src/ops/elementwise/cast.rs",
      "jix/src/scalar/bool.rs",
      "jix-py/src/ops/reduction.rs",
      "jix-py/src/util.rs"
    ],
    "focus": [
      "NEW: `Reduce` now has `ElementType = S::Item` (custom.rs:131) and the Sealed/Storage renames - does Reduce's `Output = State = T` and its NEEDS_FINALIZE = false claim (custom.rs:116) still hold for struct and inner-shape dtypes, and is the closure called exactly n-1 times per cell on every fold path?",
      "Welford bulk (`welford_update_bulk`, variance.rs:188-212, multiplying by 1/count) vs scalar `update` (94-103): same count/mean/m2 for every lane split, including partially filled lanes?",
      "Complex variance splits into re/im passes that share `m2` (171-185) and merges with `delta * Complex(r, 0)` (139-141): correct for count 0 on either side (128-133), and is the overflow case of K108 the only NaN source?",
      "Finalize uses `nitems`, not `state.count` (155), with ddof/sqrt in f64 then narrowing (152-159, 214-286): right for ddof = NaN, ddof >= n, inf/NaN m2, f16 and f32 outputs?",
      "All/Any normalize to 0/1 while bool8 Max/Min/Reduce pass a non-canonical byte through - are All/Any's init/update/merge consistent on every fold path, and does the Python wrapper (keepdim, dim=None, negative dims; jix-py/src/util.rs:239-297) map dims correctly?"
    ]
  },
  {
    "id": "shape-ops-forwarders",
    "ctx": [
      "shape-ops"
    ],
    "title": "Re-strided forwards (PermuteDims, InsertDim, RemoveDim) and Broadcast, plus the OutBuf plumbing they use",
    "files": [
      "jix/src/ops/shape_ops/permute_dims.rs:1-203",
      "jix/src/ops/shape_ops/insert_dim.rs:1-247",
      "jix/src/ops/shape_ops/remove_dim.rs:1-241",
      "jix/src/ops/shape_ops/broadcast.rs:1-222",
      "jix/src/storage/buf.rs:353-590"
    ],
    "consult": [
      "jix/src/storage/params.rs",
      "jix/src/storage/index.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/context.rs",
      "jix/src/util/mod.rs"
    ],
    "focus": [
      "[new] Broadcast push (broadcast.rs:169-175) and OutBuf::set push (buf.rs:522-533) now return their source buffer to the pool via return_buf_strided/return_to (buf.rs:326-341): can that buffer still be referenced afterwards (a slot, a view built from it, a Shared cache entry)?",
      "[new] MAY_LOCK and codec params propagation in PermuteDims/InsertDim/RemoveDim/Broadcast::new (permute_dims.rs:81-101, insert_dim.rs:115-133, remove_dim.rs:113-127, broadcast.rs:92-105): any path where a lock-holding inner's MAY_LOCK is lost so jix-py zero-copy or __setitem__ conflict checks (jix-py/src/array.rs:362-375, 970-985) misjudge?",
      "read_data_and_map_strides (buf.rs:568-590): pull relabels a possibly writable pooled buffer (InsertDim stride 0 on inserted extent-1 dims, insert_dim.rs:184-190) and push builds a dst view (RemoveDim stride 0 on removed dims, remove_dim.rs:187-193) - does the set_strides/from_slice_mut contract hold for every dst layout?",
      "Broadcast inner index (broadcast.rs:137-151) and pull 0-stride view after make_readonly (163-168): correct for non-zero request starts, 1 -> 0 and 1 -> N dims?",
      "Layout-order construction (permute_dims.rs:89-93, insert_dim.rs:105-114, remove_dim.rs:107-112): always a permutation of 0..ndim? A non-permutation breaks strides_for_layout_order (util/mod.rs:173-188) and panics in permuted_axes (array/read.rs:210).",
      "check_out_buf_impl (buf.rs:406-453): disjointness check with length-1 dims ignored - can an aliasing push dst slip through and be written by these forwards?"
    ]
  },
  {
    "id": "shape-ops-slice-reshape",
    "ctx": [
      "shape-ops"
    ],
    "title": "Slice (identity, step-1 forward, ZeroCopy stepped view, general stepped path) and Reshape",
    "files": [
      "jix/src/ops/shape_ops/slice.rs:1-452",
      "jix/src/ops/shape_ops/reshape.rs:1-426"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/storage/index.rs",
      "jix/src/storage/params.rs",
      "jix/src/error/mod.rs",
      "jix/src/util/mod.rs"
    ],
    "focus": [
      "[new] Identity Slice: is_identity (slice.rs:126-128) plus downcast_variant_ref forwarding (238-244) and spec no longer returning the inner spec (232-234) - does is_identity imply start 0 everywhere, and can archive write_to (archive/array.rs:360-380) or a holder of the variant ref's read guard misbehave?",
      "[new] ZeroCopy fast path now keyed on the Slice's own flags (slice.rs:164-183): box start/size (157-163, 167-171), step-multiplied strides on a possibly writable pulled box, itemsize stride for length-1 outputs; 32-bit K187/K194 aside, any wrong stride or out-of-box element?",
      "General stepped path (slice.rs:187-221): per-position sub-views from_slice_mut(&mut out_buf[off..]) and inner sizes - offsets correct for every dst stride layout and every mix of stepped/non-stepped dims?",
      "DimSlice::resolve (393-428), range conversion (337-379, saturating, ..=-1) and len div_ceil (431-434): any accepted spec that yields an out-of-range read or a zero length that reaches new_unchecked?",
      "Reshape read scan (reshape.rs:284-302) vs constructor scan (57-69): matched new dims must be an equal-length prefix with skipped orig dims of length 1; check dummy 0 strides (329-332), read_size (342-345) and flat decomposition (353-357) for 0-d and length-1-heavy shapes.",
      "Reshape::new block_shape (74-85) and one_to_one layout order (102-126): entries >= 1 and a permutation for all shape pairs; [new] codec_params / may_lock (127-141)."
    ]
  },
  {
    "id": "shape-ops-copy-ops",
    "ctx": [
      "shape-ops"
    ],
    "title": "Copying ops: Flip, Roll, Repeat, Tile",
    "files": [
      "jix/src/ops/shape_ops/flip.rs:1-227",
      "jix/src/ops/shape_ops/roll.rs:1-204",
      "jix/src/ops/shape_ops/repeat.rs:1-287",
      "jix/src/ops/shape_ops/tile.rs:1-350"
    ],
    "consult": [
      "jix/src/util/nd_copy.rs",
      "jix/src/storage/buf.rs",
      "jix/src/context.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/storage/index.rs"
    ],
    "focus": [
      "[new] Pool return of the pulled temporary after the copy (flip.rs:170, repeat.rs:236, tile.rs:299): is it exclusively owned and unreferenced at that point, including when the inner pull lent a borrowed view or a Shared cache buffer?",
      "[new] Identity Flip/Roll forward out before check_out_buf and the cache scope (flip.rs:98-100, roll.rs:93-95) and forward downcast_variant_ref (flip.rs:190-196, roll.rs:169-175): do the identity conditions (flipped set empty after the len<=1 drop at 60-62; shift 0 after rem_euclid, roll.rs:50-55) guarantee identical shape and element order?",
      "Flip read (flip.rs:111-168): inner_start = shape - end mapping, dst_off (154-157) for flipped dims, NdCopier ranges with get_unchecked - in bounds for any pulled temp strides and any dst strides?",
      "Tile case C (tile.rs:203-299): head/middle/tail split, middle (ndim+1)-d split with src stride 0 and dst stride l*out_strides[k]; check requests starting or ending mid-tile, exact multiples of l, and 32-bit casts.",
      "Repeat copy_region (repeat.rs:153-209): g_start/g_end via calc_block_end (130-131), dst split stride itemsize vs out_strides[k]*n (177-184), first_out_k offset (193-197), head/middle/tail (211-235) for requests starting/ending mid-group.",
      "Roll wrap (roll.rs:116-148): len1/len2, sub-view offsets and inner starts; Tile case B (165-197) the same; no-wrap condition s >= shift || e <= shift (110-115).",
      "Construction (tile.rs:54-116, repeat.rs:38-99): ndim < NDIM_MAX, checked_mul, saturating block shape; [new] Flip/Roll build flags from ArraySpecFlags::new() (flip.rs:65, roll.rs:59) - MAY_LOCK and codec params still carried?"
    ]
  },
  {
    "id": "shape-ops-join",
    "ctx": [
      "shape-ops"
    ],
    "title": "Concatenate and Stack over an ArraySequence",
    "files": [
      "jix/src/ops/shape_ops/concatenate.rs:1-321",
      "jix/src/ops/shape_ops/stack.rs:1-279",
      "jix/src/util/arr_sequence.rs:57-200",
      "jix/src/util/arr_sequence.rs:595-670"
    ],
    "consult": [
      "jix/src/storage/params.rs",
      "jix/src/storage/buf.rs",
      "jix/src/storage/index.rs",
      "jix-py/src/ops/shape_ops.rs",
      "jix-py/src/misc.rs"
    ],
    "focus": [
      "[new] Spec refactor (concatenate.rs:120-151, stack.rs:96-128): with_may_locks_any_specs, combine_codec_params, pushed_pieces(&specs), add_cache_ids_from_impl with unit_lengths - correct with repeated members, length-0 members and mixed MAY_LOCK?",
      "Concatenate border search and single-member forward (concatenate.rs:190-223): unit_lengths index, linear position vs partition_point, empty members (duplicate borders) - can first_arr be empty or out of range, or the forward start be wrong?",
      "Concatenate member loop (241-296): inner_contiguous packed slot out_buf[off..off+bytes] vs strided out_buf[off..]; buf_offset = overlap offset * concat_stride - correct for push dsts with non-default strides and for skipped empty members?",
      "[new] Stack one-member fast path (stack.rs:182-206): pull inserts a 0 stride via set_strides on whatever the inner put in the slot; push views dst without the stack dim - correct for every dst stride and slot buffer kind?",
      "Stack in_place condition (216-217) and per-member sub-views (232-254): arr_size_bytes and out_of_place_strides math.",
      "ArraySequence impls (util/arr_sequence.rs:57-200, 595-670): per-member read_data/spec/shape/dtype dispatch and the tuple ElementType bound; info deps complete for jix-py shares_storage_impl (jix-py/src/misc.rs:41-58).",
      "Python one-array concatenate (jix-py/src/ops/shape_ops.rs:880-884) returns the input object itself - with mutable arrays since #127, do writes through the result alias the input?"
    ]
  },
  {
    "id": "util-memory-pool-alloc",
    "ctx": [
      "util-memory"
    ],
    "title": "BufferPool / PoolBuf, RawAlignedBytes, AlignedBytes, huge-page hint",
    "files": [
      "jix/src/util/buf_pool.rs:1-120",
      "jix/src/util/aligned_vec/raw.rs:1-258",
      "jix/src/util/aligned_vec/mod.rs:1-445",
      "jix/src/util/page_size.rs:1-41"
    ],
    "consult": [
      "jix/src/context.rs",
      "jix/src/storage/buf.rs",
      "jix/src/codec/mod.rs",
      "jix/src/codec/bit_shuffle.rs",
      "jix/src/array/compact.rs",
      "jix/src/storage/compact.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/ops/reduction/common.rs",
      "jix/src/array/read.rs",
      "jix/src/dtype.rs"
    ],
    "focus": [
      "NEW #110 manual returns: can any caller of return_buf/return_shared hand back or drop an allocation while a raw pointer, cursor or StridedBuf view derived from it is still used, or pool it while an Arc clone is still alive?",
      "NEW Arc<PoolBuf> read-only promise: does into_shared (storage/buf.rs:343-350) or the read cache (context.rs CacheEntry, eviction at :338-345 and :384-386) ever share a buffer after a writable pointer to it escaped, or write through a shared one?",
      "Do the alloc and dealloc Layouts always agree (cap-0 empty buffers, align_other classes added in #124, CACHE_LINE_SIZE of 32 on armv7)?",
      "Does any consumer treat the full-capacity as_slice/as_mut_slice length as the logical size (reads of stale bytes, spans checked against capacity instead of size)?",
      "Is every PoolBuf byte written before it is read, and are typed references ever formed over uninitialized pool bytes (NewLoc in storage/compact.rs, the scalar push path)?",
      "get_pool: is the returned *mut Vec ever used after an align_other insert or lazy Box creation, and does anything re-enter the !Sync pool while a &mut Vec from the UnsafeCell is live?",
      "Can the caller-computed size wrap on 32-bit targets (x86, armv7) before allocate, giving a short buffer that is then written in full?",
      "advise_huge_pages: range rounding, overflow and the length passed from array/read.rs:213."
    ]
  },
  {
    "id": "util-memory-arrayvec-bitmap-cache",
    "ctx": [
      "util-memory"
    ],
    "title": "ArrayVec, DimBitmap, CPU cache detection, hints",
    "files": [
      "jix/src/util/arrayvec.rs:1-609",
      "jix/src/util/bitmap.rs:1-131",
      "jix/src/util/hint.rs:1-22",
      "jix/src/util/cpu_cache.rs:1-326"
    ],
    "consult": [
      "jix/src/dimension.rs",
      "jix/src/dtype.rs",
      "jix/src/storage/params.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/ops/shape_ops/stack.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix/src/storage/info.rs",
      "jix/src/archive/block.rs"
    ],
    "focus": [
      "CHANGED #110: ArrayVec Drop now skips clear when !needs_drop::<T>() - is that equivalent for every T and every partially-initialized state (panics mid-extend, mid-insert)?",
      "Can len ever exceed CAP or count an uninitialized slot (push/insert/extend/try_from/clone/from_iter paths, release-mode unchecked asserts)?",
      "insert shift direction and bounds, and insert_first_const const evaluation at CAP boundaries.",
      "ZST element handling and extend_from_slice truncation in release builds.",
      "DimBitmap: insert at pos == len, growing from len 7 to 8, all()/any() for len 0 and 8, shifts by 8.",
      "CHANGED #111: cache detection now under LazyLock - behavior with 0, missing or garbage sysfs values, and params.rs consumers when l1_data == 0.",
      "Is CACHE_LINE_SIZE (32 on armv7) ever smaller than a dtype alignment that pooled buffers must honor?"
    ]
  },
  {
    "id": "util-memory-helpers",
    "ctx": [
      "util-memory"
    ],
    "title": "util/mod.rs helpers: spans, strides, casts, noalias pointers, SendSync, scale_read_shape",
    "files": [
      "jix/src/util/mod.rs:1-863"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/storage/plain/mod.rs",
      "jix/src/storage/plain/write.rs",
      "jix/src/storage/plain/construct.rs",
      "jix/src/storage/block.rs",
      "jix/src/archive/block.rs",
      "jix/src/archive/common.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/ops/elementwise/select.rs",
      "jix/src/ops/reduction/common.rs",
      "jix/src/codec/mod.rs",
      "jix/src/storage/params.rs",
      "jix/src/storage/compact.rs",
      "jix/src/storage/scalar.rs"
    ],
    "focus": [
      "NEW #125 SendSync<T> (generic + Deref): is each use sound, including wrapping mutable Plain views and raw pointers shared across rayon workers?",
      "Do the spans declared to PtrNoalias/PtrMutNoalias::new cover every byte the kernel actually touches (negative strides, broadcast 0-strides, inner dtype shapes)?",
      "PtrMutNoalias overlap: reduction state vs input, select operands, pipeline dst vs sources, and NEW Plain write paths writing over a view pulled from the same memory.",
      "strides_for_layout_order with a non-permutation layout_order, and from_u64 truncation on 32-bit.",
      "AlternatingBuffers: parity, buffer lengths after swap, and the raw-pointer move.",
      "cast_slice / cast_slice_mut / value_as_bytes / value_from_io with T that has invalid bit patterns or over uninitialized bytes (NEW caller storage/compact.rs:988).",
      "scale_read_shape: overflow, zero sizes, duplicate dims, more than 8 dims; NEW caller storage/compact.rs:964; calc_block_end with b == 0.",
      "NEW #122/#123/#126 Func/FuncMut and the Sealed blanket impls for &S/&mut S/Box/Rc/Arc (?Sized): does any unsafe code rely on StorageBase/ArrayStorage only being implemented by crate types whose read_data upholds the out-buffer contract?"
    ]
  },
  {
    "id": "util-nd-copier",
    "ctx": [
      "util-nd"
    ],
    "title": "NdCopier dtype-specialized n-d copy, its new long-dim pre-pass, fill_contiguous and the noalias pointer helpers",
    "files": [
      "jix/src/util/nd_copy.rs:1-471",
      "jix/src/util/mod.rs:103-123",
      "jix/src/util/mod.rs:653-804"
    ],
    "consult": [
      "jix/src/util/nd_iter_unordered.rs",
      "jix/src/dtype.rs",
      "jix/src/storage/buf.rs",
      "jix/src/storage/compact.rs",
      "jix/src/array/compact.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/ops/shape_ops/tile.rs",
      "jix/src/ops/shape_ops/flip.rs",
      "jix/src/ops/shape_ops/repeat.rs",
      "jix/src/ops/sub_dtype.rs",
      "bug-hunt/KNOWN.md"
    ],
    "focus": [
      "NEW (c28c62a) pre-pass nd_copy.rs:66-92: for 0 or 1 long dims does it reproduce exactly what NdIterUnordered did (unit dims dropped whatever their stride, empty early return before any pointer math, 0-d, shape slices longer than 8, stride slices longer or shorter than shape)?",
      "Both 1-d paths (121-148, 399-413) now take every single-long-dim copy from Flip/Tile/Repeat/compact reads: with dst stride 0, both strides 0, stride < itemsize or not a multiple of align_of::<T>(), does every pick_inner_loop route satisfy the assert_unchecked at 250-251 and 308?",
      "Aligned kernel selection: are the base pointers and every stride actually used checked against align_of::<T>() on both paths, including i686 where align_of::<u64>() == 4 (K8 debug_assert at 117)?",
      "copy_untyped routing (388-397) and the doubling fill (366-375) for itemsize 0, 3, 12, 24 on both the 1-d and iterator paths: any out-of-span byte or overlapping copy_nonoverlapping?",
      "Does every yielded bytes_offset (mod.rs:710, 764) stay <= span - itemsize, and does each caller's get_unchecked(off..) sub-slice (compact.rs:438, 504-505; repeat.rs:182-191; flip.rs:157-158; tile.rs:218, 258, 281; sub_dtype.rs:105; array/compact.rs:316) cover the strided span?",
      "fill_contiguous (440-470) has no Safety doc: does its only caller Staging::fill_from (pipeline.rs:528-545) guarantee n >= 1, a non-null dst of n*itemsize bytes and no overlap?"
    ]
  },
  {
    "id": "util-nd-iter-unordered",
    "ctx": [
      "util-nd"
    ],
    "title": "NdIterUnordered / NdIterUnorderedDyn dim sort, coalescing, sentinels and their consumers",
    "files": [
      "jix/src/util/nd_iter_unordered.rs:1-332",
      "jix/src/util/nd_iter_unordered_dyn.rs:1-247"
    ],
    "consult": [
      "jix/src/util/iter/nd.rs",
      "jix/src/util/iter/strides.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/ops/elementwise/select.rs",
      "jix/src/ops/reduction/common.rs",
      "jix/src/util/nd_copy.rs"
    ],
    "focus": [
      "Coalescing (131-152, _dyn 94-116): can 0 strides, equal strides, an excluded operand (new_with) or a wrapped unchecked s[d]*shape[d] merge two dims whose bijection fails for some operand? Is the group stride always the innermost member's?",
      "dims_sort_by (312-331) with the None-transparent arm: always a permutation; any consumer whose correctness (not just speed) depends on the resulting order?",
      "Sentinels: all-unit/0-d gives FAKED strides = size and flags true, empty gives one inner call with len 0; do pipeline (step_by at pipeline.rs:247/378), select.rs:201-212, the reduction fold (common.rs:674-760) and finalize/empty_run (1158-1181) tolerate both?",
      "Static vs dyn parity and the 2-d manual loop (276-290) vs the NdIter path (291-304), with I = u64 in the reduction on 32-bit targets.",
      "Which consumers are order-sensitive (argmax/argmin ties, float folds) or walk aliasing buffers (finalize with state == out)?",
      "New code: none (doc only since 6dbeb15). With NdCopier now handling <= 1 long dim itself, are the single-dim and sentinel branches still correct for the remaining consumers?"
    ]
  },
  {
    "id": "util-nd-iter-ordered",
    "ctx": [
      "util-nd"
    ],
    "title": "NdIter C-order walker, stride-offset / logical-index / block-border extensions, calc_block_end",
    "files": [
      "jix/src/util/iter/mod.rs:1-5",
      "jix/src/util/iter/nd.rs:1-520",
      "jix/src/util/iter/block.rs:1-142",
      "jix/src/util/iter/strides.rs:1-173",
      "jix/src/util/mod.rs:620-629"
    ],
    "consult": [
      "jix/src/storage/compact.rs",
      "jix/src/array/read.rs",
      "jix/src/array/compact.rs",
      "jix/src/array/construct.rs",
      "jix/src/ops/reduction/common.rs",
      "jix/src/ops/shape_ops/flip.rs",
      "jix/src/ops/shape_ops/slice.rs",
      "jix/src/ops/shape_ops/reshape.rs",
      "jix/src/ops/shape_ops/repeat.rs"
    ],
    "focus": [
      "advance/advance_dim (73-120): carry and wrap notifications for ndim 0-8, both the fixed-D carry ladder and the DimDyn loop; does the right-to-left protocol hold for every extension combination?",
      "Block border math (block.rs:55-81, 102-125) for every begin/end/b relation (same block, end % b == 0, begin == end aligned and unaligned, b larger than the range): any wrong (offset, size) or underflow?",
      "Does every caller build NdIter bounds exactly as [begin/b, calc_block_end(begin, end, b)) with b >= 1 (compact.rs:466-481, read.rs:525-537, array/compact.rs:247-286, reduction/common.rs:443-546)?",
      "32-bit: S::from_u64 truncation in the stride-offset extensions with S = usize (construct.rs FnStorage, slice.rs, flip.rs) - is the walked range always bounded to usize first?",
      "nitems / remaining() products and size_hint: still bounded for every caller (settled in batch5 via check_shape_overflow)?",
      "New code: none (doc only since 6dbeb15, 3-extension cap now documented). Does any caller chain a 4th extension or pass bounds that differ from the documented ones?"
    ]
  },
  {
    "id": "util-nd-arr-sequence",
    "ctx": [
      "util-nd"
    ],
    "title": "ArraySequence adapters (arrays, Vec, slices, tuples), pipeline tuples and inline array helpers",
    "files": [
      "jix/src/util/arr_sequence.rs:1-727",
      "jix/src/util/arr_ext.rs:1-258"
    ],
    "consult": [
      "jix/src/ops/elementwise/map.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/ops/shape_ops/stack.rs",
      "jix/src/ops/shape_ops/concatenate.rs",
      "jix/src/storage/core_trait.rs"
    ],
    "focus": [
      "NEW (c28c62a/7ebac4c): read_data now forwards &Index and OutBuf<'_, 'a> and returns Result<()> (62-68, 163-171, 261-269, 358-366, 480-488, 604-615); can the 'a lifetime let a pull view outlive what it borrows, and do stack/concatenate pass the right sub-index?",
      "N_OPERANDS exactness: do 219, 316, 420, 542 and 678 equal what operands() yields for every pipeline type, given pipeline.rs:136-140 unwraps (too few) and only debug_asserts leftovers (too many)?",
      "Vec/slice scratch (444-459, 566-581): is every one of narrays*M slots written before set_len, and can the user closure in map.rs:349-366 re-enter while the UnsafeCell borrow is live?",
      "Empty sequences (narrays() == 0 for Vec, slices, [_; 0]): is every consumer guarded (map.rs:237, stack.rs:66, concatenate.rs:73)?",
      "arr_ext drop guards (27-55, 75-97, 135-163): exactly-once drop on Err and on panic, including the needs_drop const branches?",
      "Index validity of arr across all impls, and tuple out_of_bounds_array_index (723-727)."
    ]
  },
  {
    "id": "types-dtype-core",
    "ctx": [
      "types"
    ],
    "title": "Dtype representation, constructors, validation, set_shape, equality",
    "files": [
      "jix/src/dtype.rs:1-975"
    ],
    "consult": [
      "jix/src/util/mod.rs",
      "jix/src/util/arrayvec.rs",
      "jix/src/archive/schema/conversions.rs",
      "jix-py/src/dtype.rs",
      "jix/src/ops/sub_dtype.rs",
      "jix/src/ops/transmute.rs",
      "jix/src/element_type.rs",
      "jix/src/archive/block.rs"
    ],
    "focus": [
      "(new #114/#122) DtypeField is now a public struct with public fields and try_to_scalar is const with extra itemsize/alignment checks: can any safe API build a Dtype from unchecked DtypeFields, and can a Scalar with an empty shape ever carry an itemsize or alignment different from its kind (set_shape(&[]), [T; N], from_proto)?",
      "Do from_fields (offset sort + saturating_add itemsize, 505-537) and new_struct (caller order, shape product, element_itemsize, 607-664) always establish C1: fields tile [0, element_itemsize) with no padding, unique names, nesting <= 32, alignment 1 or the max field alignment? Any overflow or ZST-at-equal-offset case where check_fields passes an invalid layout?",
      "Can two Dtypes compare equal under PartialEq (948-975) yet differ in byte layout or in what SubDtype / into_typed would read (StructBorrowed vs StructOwned, inner shapes, nested fields)? Only is_aligned is ignored.",
      "set_shape (883-908): is the unchecked current-shape product (900) and assert! (901) reachable with any dtype the crate can build, and does the itemsize/shape update keep C1 for struct dtypes with inner shapes and for zero-sized dtypes?",
      "Alignment::new / as_usize (65-101) transmute and assert_unchecked, and is_aligned_struct casting alignment to u16 (736-743): any value (32768, itemsize 65535) that misbehaves? Is Alignment::cache_line (89-93, new #124) always valid?",
      "Can the archive from_proto path (conversions.rs:10-127) or jix-py dtype_from_numpy produce a dtype violating C1, e.g. new_struct followed by set_shape changing the itemsize, or a scalar whose shape product overflows u16?"
    ]
  },
  {
    "id": "types-dtyped-derive-dims",
    "ctx": [
      "types"
    ],
    "title": "Dtyped trait and impls, #[derive(Dtyped)], ElementType, dimensions",
    "files": [
      "jix/src/dtype.rs:976-1273",
      "jix-macros/src/lib.rs:1-246",
      "jix/src/element_type.rs:1-49",
      "jix/src/dimension.rs:1-514"
    ],
    "consult": [
      "jix-macros/tests/derive_external.rs",
      "jix/src/storage/scalar.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/ops/into_type.rs",
      "jix/src/ops/elementwise/op1.rs",
      "jix/src/ops/elementwise/op2.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/scalar/bool.rs",
      "jix/src/array/mod.rs",
      "jix/src/storage/compact.rs",
      "jix/src/storage/any/immutable.rs",
      "jix/src/storage/any/mutable.rs",
      "jix/src/storage/plain/read.rs"
    ],
    "focus": [
      "(new #108) ElementType is a blanket impl for every T: Dtyped with STATIC_DTYPE, and Array::dtype() / IntoType::dtype() no longer consult the storage: find any storage with ElementType = T whose stored dtype can differ from T::DTYPE (a constructor or element_type_change that skips check_element_type, incl. StorageAny/StorageAnyMut, Scalar and the #117 *Scalar op storages).",
      "(changed #114) The derive now emits DtypeField structs: for every input it accepts (repr(C), repr(C, packed), repr(packed, C), generic repr(transparent), ZST fields, raw idents, nested derived structs, array fields) do offset_of, the size assert, the padding sum, align_of::<Self>() and !is_packed produce a DTYPE matching the Rust layout (D1-D6)?",
      "Can any repr spelling or attribute ordering (cfg_attr, an attribute macro placed after the derive) change the struct layout in a way the token-string repr check (jix-macros/src/lib.rs:76-108) does not see?",
      "Is the Dtyped Safety contract enough for every site that transmutes on T::DTYPE == U::DTYPE (op1.rs:133-135, op2.rs:184-186, storage/scalar.rs:125-128) given per-field DTYPE itemsize/alignment are never compared with size_of/align_of, and D2 is broken on i686 (K8)?",
      "[T; N] impl (dtype.rs:1255-1272): const asserts, insert_first_const and itemsize *= n - any accepted T/N whose DTYPE violates D1 or D6 (T with 4 inner dims, T with DTYPE itemsize != size_of)?",
      "dimension.rs: assert_unchecked(len <= NDIM_MAX) at 151/157 and try_into().unwrap() at 193/288 - reachable with > 8 dims, or dims >= 2^32 on 32-bit, from any public API?"
    ]
  },
  {
    "id": "types-error-root",
    "ctx": [
      "types"
    ],
    "title": "Error tagged-pointer repr, error macros, check_* validators, ArithmeticStatus, crate root",
    "files": [
      "jix/src/error/mod.rs:1-543",
      "jix/src/error/repr.rs:1-109",
      "jix/src/lib.rs:1-502"
    ],
    "consult": [
      "jix/src/storage/index.rs",
      "jix/src/array/read.rs",
      "jix/src/array/write.rs",
      "jix/src/storage/buf.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/archive/array.rs",
      "jix-py/src/util.rs",
      "jix/src/storage/compact.rs",
      "jix/src/util/bench_util.rs"
    ],
    "focus": [
      "(new #129) error/repr.rs: is every stored pointer's low 2 bits free on all shipped targets (i686/armv7 have align 4 for Generic and SimpleMessage), and can any path store tag 0b10/0b11 that decode (75-88) would read as a &'static SimpleMessage?",
      "(new #129) Ownership: is the Box<Generic> freed exactly once across new_generic, message_mut's *self = Self::new(..) swap (error/mod.rs:69-80), data_mut and Drop (repr.rs:61-66)? Any reference from data()/data_mut() that outlives the Repr, and are the unconditional Send/Sync impls justified?",
      "(new #129) error! macro (error/mod.rs:148-161): do the static is_plain_message branch and the cold new_fmt branch always produce identical text ({{ escapes, raw strings, implicit captures, trailing comma), and is the const-promoted &SimpleMessage always 'static and 4-aligned?",
      "(new #124) check_region (351-372) skips the usize check by design: does every caller (write.rs:41, 184, 248 and assign_ndarray_ptr_unchecked 94-115) establish the Index::new_unchecked preconditions (ndim <= 8, equal lengths, non-zero sizes fitting usize, start + size no overflow) before building an Index?",
      "check_ranges / check_get_buffer_size / check_alloc_size / check_region_size: does any caller rely on a product, usize fit or isize::MAX bound these do not check (32-bit, empty regions with huge non-zero extents, buffers wider than the output itemsize)?",
      "ArithmeticStatus: can a kernel's flags be dropped before into_result (pipeline.rs:320, 457) on an early return or chunked path, and does into_result report every set flag?",
      "(changed #108-#127) lib.rs:425-502: does __private (BlockShapeFixedDims, bench_util::nd_copy, Scalar) or a new alias (ArrayAny<ET>, ArrayAnyMut<ET>, PlainArrayView) expose a safe API able to break a storage invariant?"
    ]
  },
  {
    "id": "py-core-read-view",
    "ctx": [
      "py-core",
      "storage-plain"
    ],
    "title": "Python Array read path: numpy(copy=/out=), the #129 zero-copy numpy_view, __getitem__/__array__/item/plain, index parsing, descr cache",
    "files": [
      "jix-py/src/array.rs:177-458",
      "jix-py/src/array.rs:578-923",
      "jix-py/src/array.rs:1020-1068",
      "jix-py/src/util.rs:1-48",
      "jix-py/src/util.rs:125-221",
      "jix-py/src/util.rs:337-348",
      "jix-py/src/ops/shape_ops.rs:229-399"
    ],
    "consult": [
      "jix/src/storage/lock.rs",
      "jix/src/storage/plain/",
      "jix/src/storage/scalar.rs",
      "jix/src/storage/any/",
      "jix/src/array/read.rs",
      "jix/src/storage/buf.rs",
      "jix/src/storage/core_trait.rs",
      "jix-py/src/ops/common/operand.rs",
      "jix-py/python/tests/test_numpy_copy.py",
      "jix-py/python/tests/test_numpy_out.py"
    ],
    "focus": [
      "NEW numpy_view (array.rs:355-431): does every storage whose downcast_variant_ref forwards to a StorageRwLock (IntoType, identity Slice/Flip/Roll, StorageAny/StorageAnyMut, &dyn/Arc wrappers) also set may_lock, so the check at 367-369 really excludes all lock-backed memory and downcast_variant_ref never waits for a lock with the GIL held?",
      "NEW numpy_view: can the returned read-only view outlive or alias memory the jix Array does not control - Scalar storage's plain view, a PlainDataNumpy source later resized with refcheck=False or written by Python, a Plain created from Rust with a length-1 stride > isize::MAX cast to npy_intp (384-391)?",
      "NEW numpy_view inner-shape handling (392-401) and offset (376-383): are dims/strides/offset right for dropped (int-indexed) dims, empty ranges, subarray descrs whose base itemsize differs from the jix itemsize, and can a user re-enable WRITEABLE on the view?",
      "CHANGED numpy(copy=) control flow (695-729): any combination of copy/out/index that returns a view of mutable or lazy data, or skips check_output_array, or raises the wrong exception type?",
      "Stride rebuild and span (array.rs:778-818) for out= and fresh allocations: dropped dims, negative strides on length-1 dims, inner dims, transposed read_layout_order allocation - is strided_span_bytes always within the numpy allocation? Does nitems at 769 overflow on 32-bit before the zero dim?",
      "CHANGED descr cache (OnceLock, 433-451): can a cached user descr (set_numpy_dtype_if_missing / copy_numpy_dtype_from) disagree in itemsize/alignment/layout with arr.dtype() so that check_output_array, numpy_empty_ordered or numpy_view use the wrong base itemsize?"
    ]
  },
  {
    "id": "py-core-mutation-pickle",
    "ctx": [
      "py-core",
      "storage-mutation"
    ],
    "title": "Mutable arrays (#127): __setitem__, mutable constructors, __copy__/__deepcopy__, pickling (#119), shares_storage (#126)",
    "files": [
      "jix-py/src/array.rs:185-218",
      "jix-py/src/array.rs:925-1018",
      "jix-py/src/array.rs:1104-1158",
      "jix-py/src/pickle.rs:1-160",
      "jix-py/src/misc.rs:1-83",
      "jix-py/src/util.rs:439-477",
      "jix-py/python/jix/__init__.py:1-65"
    ],
    "consult": [
      "jix/src/storage/lock.rs",
      "jix/src/array/write.rs",
      "jix/src/storage/compact.rs",
      "jix/src/storage/plain/",
      "jix/src/archive/array.rs",
      "jix-py/src/ops/common/broadcast.rs",
      "jix-py/src/ops/elementwise/casting.rs",
      "jix-py/src/ops/common/operand.rs",
      "jix-py/python/tests/test_mutable.py",
      "jix-py/python/tests/test_copy.py"
    ],
    "focus": [
      "NEW __setitem__ fast path (array.rs:976-985): which assign_ndarray_ptr preconditions (items valid as the dtype, no overlap with self, not written during the call) are actually established - by cast_safe, by mutable storages always owning private memory, by the may_lock check - and which are not (numpy values read detached, free-threaded writers)?",
      "NEW __setitem__ let-chain (977-981): the value's downcast_variant_ref guard is taken before !may_lock is tested - can any read guard (of self or of another mutable array) still be alive when assign_ndarray_ptr / assign_array take self's write lock? Can a value that reads self ever pass the shares_storage_impl check (969-974) and reach either path?",
      "NEW __setitem__ slow path (987-1004): is the dim insertion for dropped/leading dims correct for values with fewer, equal or more dims than the target, broadcast length-1 dims and 0-d targets; are errors mapped to the documented exception types?",
      "NEW mutable constructors (new_mut/new_mut_maybe, jix.compact(mutable=), plain(mutable=), read_array(mutable=), _unpickle_array mutable, __copy__): does any of them put memory that Python or an mmap can still reach behind the lock?",
      "NEW pickle.rs: Plain reduce hands numpy a view (numpy(copy=None)) - is it always consistent with the pickled dtype param? Can crafted _unpickle_array args (wrong tuple shapes, dtype with subarray, block_shape_fixed_dims of wrong length, odd numpy strides/dtypes, protocol-5 out-of-band buffers) cause UB, a panic or silent misinterpretation?",
      "NEW shares_storage_impl (misc.rs:41-81): nested info() guards held while recursing - lock-order deadlocks with writer-preferring RwLock; ZST skip and address identity - false negatives that let __setitem__ write self while reading it?",
      "NEW __copy__/__deepcopy__ (1117-1151): guard lifetime of downcast_variant_ref inside py.detach, mutability preservation, descr copied across storage kinds, mmap sources."
    ]
  },
  {
    "id": "py-core-archive-params",
    "ctx": [
      "py-core"
    ],
    "title": "Archive Python API (read_array/write_array, PyReader/PyWriter, mmap, mutable=) and jix.compact / resolve_array_params",
    "files": [
      "jix-py/src/archive.rs:1-545",
      "jix-py/src/array.rs:2045-2184",
      "jix-py/src/util.rs:49-124",
      "jix-py/src/lib.rs:1-104"
    ],
    "consult": [
      "jix/src/archive/array.rs",
      "jix/src/archive/block.rs",
      "jix/src/archive/mod.rs",
      "jix/src/storage/params.rs",
      "jix/src/storage/lock.rs",
      "jix/src/array/compact.rs",
      "jix-py/python/tests/test_archive.py",
      "jix-py/python/tests/test_bad_input.py"
    ],
    "focus": [
      "write_array to a Python file-like (archive.rs:318-324) of a MUTABLE compact array: core write_to (jix/src/archive/array.rs:365-379) holds the StorageRwLock read guard across write() callbacks with the GIL held - can a write() that writes or reads the same array (same thread, or another thread waiting for the write lock) deadlock?",
      "NEW read_array(mutable=) (archive.rs:85-170): is mmap+mutable the only rejected combination, and is every mutable result backed by private memory (file-like branch, path branch, apply_read_params order)?",
      "PyReader/PyWriter (340-540): BufReader seek-back after a file-like read (158-162) with lying tell()/seek(), None/over-reported returns, exceptions mid-archive; PyMemoryView_FromMemory lifetime beyond K109.",
      "Path write revert (283-317): append to an existing file then failure - set_len to the original size; interaction with a concurrently mmapped reader of the same file; create_new races.",
      "CHANGED resolve_array_params / ResolvedParams (2077-2184): any key silently dropped or applied in the wrong order (read_size after compaction), arity checks before into_dim_array, error types for bad codec/filters/compression_level.",
      "into_py_result mapping (util.rs:79-123): which core error kinds (incl. the #129 tagged Error and the lock's same-thread InvalidArgument) reach Python with a misleading exception type?"
    ]
  },
  {
    "id": "py-core-dtype-surface",
    "ctx": [
      "py-core"
    ],
    "title": "numpy <-> jix dtype mapping, type hints (ShapeLen #108), array helpers, and the Array dunder/op forwarders",
    "files": [
      "jix-py/src/dtype.rs:1-227",
      "jix-py/src/type_hint.rs:1-266",
      "jix-py/src/util.rs:222-336",
      "jix-py/src/util.rs:349-437",
      "jix-py/src/array.rs:459-577",
      "jix-py/src/array.rs:1160-1935",
      "jix-py/src/array.rs:2186-2210"
    ],
    "consult": [
      "jix/src/dtype.rs",
      "jix-py/src/ops/as_array.rs",
      "jix-py/src/ops/elementwise/casting.rs",
      "jix-py/src/ops/reduction.rs",
      "jix-py/src/ops/shape_ops.rs",
      "jix-py/python/tests/test_struct_dtype.py",
      "jix-py/python/tests/test_bad_input.py"
    ],
    "focus": [
      "dtype_from_numpy_nested (dtype.rs:104-227): which numpy descrs (np.dtype([]), nested subarrays in structs, align=True, overlapping or unsorted fields, itemsize > fields) map to a jix dtype whose itemsize/alignment/layout differs from numpy in release builds (the checks at 221-225 are debug_asserts)?",
      "NEW block_shape getter (array.rs:566-576): detached downcast of a mutable or mmap array - guard lifetime and None for non-compact storages.",
      "NEW ShapeLen (type_hint.rs:111-128) and ItemOrTuple: bool rejection, negative values, values beyond i64/NDIM_MAX, numpy integer scalars - consistent errors in reshape/broadcast?",
      "CHANGED binary_op_builtin (array.rs:2186-2210): NotImplemented for None/str - any operand type for which a reflected dunder now loops or returns NotImplemented to the user; operand order of reflected floordiv/remainder/pow.",
      "size/__len__/shape getters (array.rs:474-533): unchecked u64 product in size, usize conversion on 32-bit."
    ]
  },
  {
    "id": "py-ops-dispatch-promotion",
    "ctx": [
      "py-ops"
    ],
    "title": "Runtime dtype dispatch, cast rules, promotion and broadcasting (static fn-pointer tables, broadcast_strides)",
    "files": [
      "jix-py/src/ops/common/dispatch.rs:1-215",
      "jix-py/src/ops/common/macros.rs:1-195",
      "jix-py/src/ops/common/dtype_promote.rs:1-246",
      "jix-py/src/ops/common/broadcast.rs:1-138",
      "jix-py/src/ops/common/mod.rs:1-14",
      "jix-py/src/ops/mod.rs:1-17"
    ],
    "consult": [
      "jix-py/src/ops/common/operand.rs",
      "jix-py/src/util.rs",
      "jix-py/src/array.rs",
      "jix-py/src/type_hint.rs",
      "jix/src/array/write.rs",
      "jix-py/src/ops/shape_ops.rs",
      "jix-py/python/tests/test_type_promotion.py",
      "jix-py/python/tests/test_mutable.py"
    ],
    "focus": [
      "NEW #127: does broadcast_strides (broadcast.rs:111-138) always produce strides that satisfy the unsafe assign_ndarray_ptr contract at array.rs:983 (0-length dims, len-1 value dims, value ndim > out ndim, drop_dims/out_shape count mismatch, 0-d and zero-stride values)?",
      "CHANGED #122: in the static fn-pointer tables, is every descriptor's input dtype identical to the type passed to input_into_typed/inputs2_into_typed (dispatch.rs:196-215), so the into_typed unwrap can never panic?",
      "Are pair kinds (A, B) in dispatch_entries2! applied in input order, and is the tuple arm tried before the single-type arm (macros.rs:98-128)?",
      "Can a Safe pick silently lose value (untyped Int->UInt remap, all-untyped P8 default, f16 skip, f64 flag only without typed floats)?",
      "promotion_target: struct plus scalar, empty operand list, all-untyped, f16 rule - any wrong dtype or missed TypeError?",
      "broadcast_operand: 0-length dims, 8 dims, Scalar shape replacement, PyArray numpy dtype kept via copy_numpy_dtype_from (K199 fix) - consistent with the jix dtype?"
    ]
  },
  {
    "id": "py-ops-operand-cast",
    "ctx": [
      "py-ops"
    ],
    "title": "Python/numpy -> Operand conversion, PlainDataNumpy, Operand::cast, cast_impl/cast_safe, asarray, sub_dtype",
    "files": [
      "jix-py/src/ops/common/operand.rs:1-547",
      "jix-py/src/ops/elementwise/casting.rs:1-169",
      "jix-py/src/ops/as_array.rs:1-92",
      "jix-py/src/ops/sub_dtype.rs:1-57"
    ],
    "consult": [
      "jix/src/storage/plain/construct.rs",
      "jix/src/storage/plain/data.rs",
      "jix/src/storage/plain/mod.rs",
      "jix/src/storage/scalar.rs",
      "jix/src/ops/transmute.rs",
      "jix-py/src/pickle.rs",
      "jix-py/src/dtype.rs",
      "jix-py/src/array.rs",
      "jix-py/python/tests/test_as_array.py",
      "jix-py/python/tests/test_cast.py",
      "jix-py/python/tests/test_mutable.py"
    ],
    "focus": [
      "NEW #125: does plain_from_numpy + PlainBase::new (operand.rs:465-540) meet the construct.rs:43-58 contract for every numpy layout (empty, len-1 dims, zero strides, unaligned, inner-shape branch now reached from pickle.rs:145)?",
      "NEW #125: is `unsafe impl PlainData for PlainDataNumpy` (operand.rs:546) sound, including drops without the GIL and numpy arrays whose data is owned by a base object?",
      "NEW #127: cast_safe (casting.rs:148-169) - does its Safe rule plus Operand::cast range checks accept and reject exactly what test_mutable.py pins (struct targets, bool8 target with Python int, f16, complex -> float)?",
      "Python/numpy scalar conversion (bool before int, np.generic, 0-d .item(), f16 via f32, complex64 parts): any lossy or mis-typed kind?",
      "check_int_in_bounds / check_float_in_bounds: complete for every target (NaN, inf, -0.0, subnormal, complex parts)? Any reachable unreachable!() in into_array?",
      "asarray: after cast_impl + set_numpy_dtype_if_missing, can the cached numpy dtype disagree with the jix dtype; is read_size plumbed only where intended?"
    ]
  },
  {
    "id": "py-ops-arith-wrappers",
    "ctx": [
      "py-ops"
    ],
    "title": "Arithmetic, div/rem, exp/log, rounding, trig, float_special, complex wrappers",
    "files": [
      "jix-py/src/ops/elementwise/arith.rs:1-565",
      "jix-py/src/ops/elementwise/div_rem.rs:1-240",
      "jix-py/src/ops/elementwise/exp_log.rs:1-170",
      "jix-py/src/ops/elementwise/rounding.rs:1-110",
      "jix-py/src/ops/elementwise/trig.rs:1-188",
      "jix-py/src/ops/elementwise/float_special.rs:1-85",
      "jix-py/src/ops/elementwise/complex.rs:1-74",
      "jix-py/src/ops/elementwise/mod.rs:1-38"
    ],
    "consult": [
      "jix-py/src/ops/common/dispatch.rs",
      "jix-py/src/ops/common/macros.rs",
      "jix/src/ops/elementwise/arith.rs",
      "jix/src/ops/elementwise/div_rem.rs",
      "jix/src/ops/elementwise/exp_log.rs",
      "jix-py/python/tests/test_arith.py",
      "jix-py/python/tests/test_div_rem.py",
      "jix-py/python/tests/test_type_promotion.py"
    ],
    "focus": [
      "CHANGED #122: are the hand-written const descriptors (neg_unsigned arith.rs:49-56, unary_shortcut_desc 233-251, log exp_log.rs:126-151) type-consistent with the fn they call?",
      "power: do SQUARE_TABLE/SQRT_TABLE (arith.rs:477-517) produce the same dtype as the Pow table for every operand pair, and is the value switch (554-560) correct for typed and untyped scalars?",
      "multiply(a, a) -> square and the absolute/floor/ceil/round/real fast paths: same dtype and values as the general path, and is returning a mutable input object itself acceptable?",
      "divide/remainder: rounding_mode parsing (FromPyObject vs FromStr) and mapping to DivideTrunc/Floor/Euclid and RemainderTrunc/Floor/Euclid correct for every mode and dtype?",
      "log: base validation (NaN, inf, <= 0, == 1), exact E/2/10 matches, generic f64 path cast back to T?"
    ]
  },
  {
    "id": "py-ops-cmp-bitwise-select",
    "ctx": [
      "py-ops"
    ],
    "title": "Comparisons, isclose, min/max/clamp, bitwise/logical, bit_count, where",
    "files": [
      "jix-py/src/ops/elementwise/cmp.rs:1-447",
      "jix-py/src/ops/elementwise/min_max.rs:1-192",
      "jix-py/src/ops/elementwise/bitwise.rs:1-493",
      "jix-py/src/ops/elementwise/bit_count.rs:1-223",
      "jix-py/src/ops/elementwise/select.rs:1-96"
    ],
    "consult": [
      "jix-py/src/ops/common/dispatch.rs",
      "jix-py/src/ops/common/dtype_promote.rs",
      "jix/src/ops/elementwise/cmp.rs",
      "jix/src/ops/elementwise/bitwise.rs",
      "jix/src/ops/elementwise/select.rs",
      "jix-py/python/tests/test_cmp.py",
      "jix-py/python/tests/test_bitwise.py",
      "jix-py/python/tests/test_select.py",
      "jix-py/python/tests/test_min_max.py"
    ],
    "focus": [
      "CHANGED #117: logical_and/or/xor/not mapped to BitAnd/BitOr/BitXor/Not on an Unsafe-cast bool8 - right truth value for NaN, -0.0, complex inputs?",
      "CHANGED #127: where - copy_numpy_dtype_from(x) after promotion, scalar-condition and `x is y` shortcuts with mutable operands; does a non-bool scalar condition still raise TypeError?",
      "cmp tables: (u64,i64)/(i64,u64) placement versus Python ints and the f64 flag - any comparison that silently loses exactness?",
      "isclose: cast_tol has no range check and rejects complex tolerances; is the float/complex table choice correct for every operand mix?",
      "clamp const descriptors and one-bound delegation; rotate (None, Safe) rows with rotate_amount pre-cast; byteswap 1-byte/bool no-op."
    ]
  },
  {
    "id": "py-ops-shape-ops",
    "ctx": [
      "py-ops"
    ],
    "title": "Shape ops, basic index parsing, broadcast_array_impl",
    "files": [
      "jix-py/src/ops/shape_ops.rs:1-1220"
    ],
    "consult": [
      "jix-py/src/util.rs",
      "jix-py/src/type_hint.rs",
      "jix-py/src/array.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix/src/ops/shape_ops/reshape.rs",
      "jix/src/ops/shape_ops/repeat.rs",
      "jix/src/ops/shape_ops/roll.rs",
      "jix/src/ops/shape_ops/stack.rs",
      "jix/src/error/mod.rs",
      "jix-py/python/tests/test_shape_ops.py",
      "jix-py/python/tests/test_slice.py",
      "jix-py/python/tests/test_getitem.py",
      "jix-py/python/tests/test_mutable.py"
    ],
    "focus": [
      "NEW #126/#127: broadcast_array_impl (shape_ops.rs:106-140) with arbitrary non-leading missing_dims from array.rs:988-1000 - valid InsertDim positions, values with more dims than the region?",
      "CHANGED #108: parse_basic_index (235-385) - IndexError for non-int items, NDIM_MAX items plus Ellipsis, negative indices, start == len, 0-length dims (K195 clamp is known)?",
      "reshape -1 inference with ShapeLen (713-776): zero-size arrays, overflow of known_size, inferred size > i64::MAX?",
      "concatenate/stack: promotion, numpy dtype of the result, single-array fast path, dim normalization (ndim vs ndim+1)?",
      "Early returns (repeat/tile 1, roll 0, identity permute/reshape/broadcast) skip core validation or return a mutable input object - any wrong result or missed error?"
    ]
  },
  {
    "id": "py-ops-reductions",
    "ctx": [
      "py-ops"
    ],
    "title": "Reduction wrappers, dim normalization and ItemOrTuple/Dim/ShapeLen",
    "files": [
      "jix-py/src/ops/reduction.rs:1-535",
      "jix-py/src/util.rs:236-299",
      "jix-py/src/type_hint.rs:90-266"
    ],
    "consult": [
      "jix/src/ops/reduction/common.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix-py/src/ops/common/macros.rs",
      "jix-py/python/tests/test_reduction.py",
      "jix-py/python/tests/test_bad_input.py"
    ],
    "focus": [
      "CHANGED #122/#123: do the static reduction tables with extra args (ddof) pass the extra argument through the macro accessor correctly for var/std?",
      "normalize_dim(s) (util.rs:239-299): i32 arithmetic, NDIM_MAX bound, duplicates left to core - any panic or wrong dim?",
      "keepdim re-insertion at normalized, possibly unsorted positions (reduction.rs:7-23): correct output shape for every dims order?",
      "single_dim variant (argmax/argmin): dim=None only for 1-D, keepdim, argmax table order?",
      "all/any Unsafe -> bool8, product without bool8, mean of narrow ints in 64-bit (new doc note): result dtypes as documented?"
    ]
  },
  {
    "id": "storage-plain-construct-read",
    "ctx": [
      "storage-plain",
      "storage-core"
    ],
    "title": "Plain owners, unsafe constructors, and the read path",
    "files": [
      "jix/src/storage/plain/mod.rs:1-128",
      "jix/src/storage/plain/data.rs:1-148",
      "jix/src/storage/plain/construct.rs:1-428",
      "jix/src/storage/plain/read.rs:1-94"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/storage/index.rs",
      "jix/src/storage/params.rs",
      "jix/src/error/mod.rs",
      "jix/src/util/mod.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/element_type.rs",
      "jix/src/storage/scalar.rs",
      "jix/src/array/read.rs",
      "jix-py/src/ops/common/operand.rs",
      "jix-py/src/array.rs",
      "jix-py/src/pickle.rs"
    ],
    "focus": [
      "NEW PlainBase::new (construct.rs:58-146): a null pointer becomes dangling only for empty shapes. Does the isize::MAX element cap bound every later `as usize` / nitems() on 32-bit (read.rs:39, write.rs:28, methods.rs:304/360/450)? Is read_layout_order always a permutation?",
      "NEW data.rs owners: are the from_vec / alloc / Drop / into_raw_parts layouts and zero sizes right? Is the unconditional Send/Sync sound? What about the safe PlainDataView(Mut)::new markers that only the unsafe `new` pairs?",
      "NEW plain_ndarray (construct.rs:164-180): is the byte-offset arithmetic on *mut u8 right? Are empty ndarrays (offset None) handled? Is the Vec allocation freed exactly once when `new`/into_spec fails after from_vec?",
      "NEW unsafe plain_ndarray_ref_mut / view_mut / ptr_mut (construct.rs:299-404): are the stated preconditions enough for what write.rs and as_ndarray_mut do (ArcArray, zero-length views, transposed views)?",
      "Moved read_data (read.rs:21-55): is the offset/span right with len-1 dims carrying arbitrary user strides, 0 strides and 0-d arrays? Do pull and push agree? K111 is known.",
      "NEW downcast_variant_ref (read.rs:74-78) returns a view for every owner, mutable ones included. Do the jix-py consumers (numpy_view array.rs:356-430, the setitem fast path :976-984, copy :1121-1127) check may_lock before they lend the view or write from it?",
      "to_plain (array/read.rs:691-723) truncates the shape u64 -> usize before any check on 32-bit. In jix-py plain_from_numpy, does the jix dtype itemsize match numpy's? Are the inner shape and stride normalization right?"
    ]
  },
  {
    "id": "storage-plain-methods-write",
    "ctx": [
      "storage-plain",
      "storage-mutation"
    ],
    "title": "Plain accessors, ndarray views, Clone, and the StorageMut write path",
    "files": [
      "jix/src/storage/plain/methods.rs:1-606",
      "jix/src/storage/plain/write.rs:1-51"
    ],
    "consult": [
      "jix/src/storage/core_trait.rs",
      "jix/src/storage/ptr.rs",
      "jix/src/storage/buf.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/util/mod.rs",
      "jix/src/array/write.rs",
      "jix/src/array/read.rs",
      "jix/src/storage/lock.rs",
      "jix/src/storage/any/mutable.rs",
      "jix-py/src/array.rs"
    ],
    "focus": [
      "NEW write_data_fn (write.rs:7-40): do offset/span agree with read.rs? Can the pulled source alias self (StorageRwLock in an Arc, Scalar plain views, the jix-py setitem fast path)? Can slot.expect panic? Does a failed read leave the data unchanged?",
      "NEW: PlainBase::new lets PlainDataMut owners have 0 or overlapping strides, and write.rs wraps them in from_slice_mut, whose contract forbids aliasing strides. Is the result only last-writer-wins, or can NdCopier's coalescing / noalias loops misbehave?",
      "NEW as_ndarray / as_ndarray_mut (methods.rs:432-539): does every ndarray from_shape_ptr precondition hold (non-negative isize strides, especially on len-1 dims with huge strides, alignment, empty arrays)? Is the overlap walk right for ties, 0 strides and overflow?",
      "NEW is_standard_layout / is_contiguous vs as_data_bytes(_mut) / as_data_slice(_mut): is there an input where the predicate holds but the slice runs past the strided span (0-d, len-1 dims, inner-shape dtypes)?",
      "NEW Clone: Plain deep-copies through to_plain and panics on Err (layout by read_layout_order, TypeDyn), PlainView shares the data, and PlainViewMut has no Clone. Is each of these sound and consistent?",
      "NEW plain_view / plain_view_mut and the pointer forwarders (&S, &mut S, Box, Rc, Arc): can safe code get a writer and a reader, or two writers, over the same bytes (also through StorageRwLock / StorageAnyMut)?",
      "NEW TypeDyn plain arrays: is as_data_bytes_mut sound for them? Does assign_array check the dtype before any write?"
    ]
  },
  {
    "id": "storage-mutation-compact-write",
    "ctx": [
      "storage-mutation",
      "storage-compact"
    ],
    "title": "Compact decode-modify-encode write and block table",
    "files": [
      "jix/src/storage/compact.rs:186-280",
      "jix/src/storage/compact.rs:560-600",
      "jix/src/storage/compact.rs:733-741",
      "jix/src/storage/compact.rs:850-1130",
      "jix/src/storage/block.rs:160-256",
      "jix/src/storage/block.rs:352-449",
      "jix/src/context.rs:280-431"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/util/mod.rs",
      "jix/src/util/iter/nd.rs",
      "jix/src/codec/mod.rs",
      "jix/src/archive/block.rs",
      "jix/src/storage/params.rs"
    ],
    "focus": [
      "NEW code (#124-#128): on every Err (source closure, encoder, read_block) and on a panic, are blocks_loc untouched and block_data restored (compact.rs:906-909, 1125-1127), and can shrink_data/to_owned fail after the commit so an applied write returns Err (compact.rs:911, block.rs:438-448)?",
      "For every combination of full / is_edge / in_place (compact.rs:1011-1063, 1088-1119), is each valid item either decoded or written by the source, the padding zeroed or kept as stored, and no stale pool byte encoded?",
      "Chunk sizing seeded with the SOURCE spec's block shape, scale weights and scale order (compact.rs:950-977): does a source with different geometry or dim count misbehave in release (only a debug_assert at 955), and does the 32-bit (u64*u64) as usize at 972-974 truncate before check_region_size?",
      "NewLoc buffer (compact.rs:979-989, 1112-1127): alignment via cast_slice_mut, nblocks*size_of overflow, coverage of all touched blocks when only a debug_assert (1120) checks it, duplicate block_idx?",
      "Block shape comes from own_spec (compact.rs:929) while block_size, dtype and codec_params come from blocks (927, 935, block.rs:196-213): can they disagree for archives, element_type_change or a clamped spec?",
      "Writes keep cache_id (compact.rs:568-597, block.rs:445): can a pull-cached entry for that id (context.rs:295-431) be served after a write within the same cache scope, e.g. through a CompactView from downcast_variant_ref?",
      "Does the source closure's use of the same Context (pool, decoder, nested cache scope) interfere with the encoder and pooled chunk/block/compressed/NewLoc buffers held across the call (compact.rs:934-989, 1086)?"
    ]
  },
  {
    "id": "storage-mutation-lock-ptr-any",
    "ctx": [
      "storage-mutation",
      "storage-core"
    ],
    "title": "StorageRwLock, StorageGuard, pointer forwarders, StorageAnyMut, StorageMut trait",
    "files": [
      "jix/src/storage/lock.rs:1-265",
      "jix/src/storage/ptr.rs:1-205",
      "jix/src/storage/any/mutable.rs:1-160",
      "jix/src/storage/any/mod.rs:40-70",
      "jix/src/storage/any/repr.rs:1-110",
      "jix/src/storage/core_trait.rs:184-321"
    ],
    "consult": [
      "jix/src/storage/info.rs",
      "jix/src/storage/params.rs",
      "jix/src/storage/any/immutable.rs",
      "jix-py/src/misc.rs",
      "jix/src/archive/array.rs"
    ],
    "focus": [
      "NEW code (#126/#127): can any &S or plain/compact view obtained through read_unbound (lock.rs:79-85) outlive its guard - via the ptr.rs forwarders, StorageGuard::chain drop order (lock.rs:247-256), or StorageVariantRef/ArrayStorageInfo field order (core_trait.rs:270-321, info.rs:75)?",
      "read() rejects a same-thread read during a write but write() has no check (lock.rs:63-112): which safe-Rust or Python paths reach a nested write, a write while holding a variant/info guard, or a recursive read while another thread waits to write, and do they deadlock?",
      "Panic mid-write: is the writer token cleared on unwind (WriteGuard drop, lock.rs:98-102), are poisoned reads/writes/info/variant consistent (lock.rs:110-120, 162-177), and what state is left in the inner storage?",
      "StorageRwLock caches shape/dtype/spec (lock.rs:26-54) and StorageAnyMut snapshots them (repr.rs:41-53): can any StorageMut impl change them?",
      "StorageGuard 8-byte trick (lock.rs:221-264): repr(C) first-field fn pointer read, Box leak/from_raw pairing, ZST and over-aligned T, !Send/!Sync requirement of std guards.",
      "StorageAnyMut (any/mutable.rs:13-75, any/mod.rs:49-67): unsafe Send/Sync vs the bounds of new, TypeId downcast_ref, into_immutable reusing the allocation with refcount 1, Drop via drop_storage_any.",
      "ptr.rs:161-204: is StorageRwLock really the only S with for<'s> &'s S: StorageMut, so Rc/Arc clones never write without a lock?"
    ]
  },
  {
    "id": "storage-mutation-write-api-plain-py",
    "ctx": [
      "storage-mutation",
      "storage-plain"
    ],
    "title": "Array write entry points, Plain write, Python __setitem__ and lock/GIL interplay",
    "files": [
      "jix/src/array/write.rs:1-254",
      "jix/src/storage/plain/write.rs:1-52",
      "jix-py/src/array.rs:177-255",
      "jix-py/src/array.rs:357-431",
      "jix-py/src/array.rs:812-841",
      "jix-py/src/array.rs:905-1018",
      "jix-py/src/array.rs:1116-1141",
      "jix-py/src/misc.rs:31-81",
      "jix-py/src/archive.rs:280-330"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/storage/plain/construct.rs",
      "jix/src/storage/plain/methods.rs",
      "jix/src/error/mod.rs",
      "jix/src/array/read.rs",
      "jix-py/src/ops/elementwise/casting.rs",
      "jix-py/src/ops/common/broadcast.rs",
      "jix-py/src/ops/shape_ops.rs",
      "jix-py/src/pickle.rs",
      "jix-py/python/tests/test_mutable.py"
    ],
    "focus": [
      "NEW code (#124-#129): are region, ndim, dtype, stride and size checks complete before each unsafe write_data_fn call (array/write.rs:80-144, 170-223, 242-252), and does assign_array's missing check_region_size let a Plain target pull an unbounded region (plain/write.rs:24)?",
      "Plain write (plain/write.rs:17-38): from_slice_mut over self.strides with no overlap / 0-stride check and a &mut [u8] over the whole span (K111 pattern): can a constructible PlainBase<PlainDataMut> (construct.rs:43-146) with such strides reach it?",
      "__setitem__ (jix-py/src/array.rs:953-1006): is shares_storage_impl (misc.rs:41-81) complete for every way a value can depend on the target (views, casts, asarray aliases, Scalar, poisoned lock with no info deps)?",
      "Fast path vs slow path (array.rs:976-1004): does the fast path ever pass a plain whose dtype differs from the target (cast_safe, casting.rs:148-169), and do broadcast_strides + drop_dims match broadcast_array_impl?",
      "GIL and locks: which sites wait for a mutable array's lock with the GIL held or run Python code under a read lock (jix-py/src/archive.rs:318-324 with archive/array.rs:366-379), and can a write_array callback deadlock on the same array?",
      "Cross-array lock cycles (a[...] = b + 1 vs b[...] = a + 1, documented array.rs:927-930) and free-threaded numpy sources read without the GIL during the detached write (K152 pattern)."
    ]
  }
]

const CONCEPT_UNITS = [
  {
    id: 'concept-push-pull',
    title: 'read_data push/pull contract across every storage and op',
    ctx: ['storage-core', 'shape-ops', 'pipeline'],
    start: ['grep -n "fn read_data<" -r jix/src', 'grep -n "fn read_as_elementwise_pipeline" -r jix/src', 'jix/src/storage/buf.rs (OutBuf, check_out_buf, read_data_and_map_strides)'],
    focus: [
      'In push mode, does every impl write exactly the requested region at dst\'s own strides (not assuming packed, row-major, or zero offset) and return a view of dst - never a pooled buffer or its own memory?',
      'Does any consumer assume a pull-mode result is packed, aligned, writable, or free of 0-stride dims?',
      'Forwarders that re-stride out and push it down (read_data_and_map_strides and similar): is the remapped stride set valid for the inner region in every case, e.g. when the op duplicates, reverses, or drops elements?',
      'Ops that split one request into several inner reads (concatenate, roll, tile, repeat, stack, reductions, Array::to_buf_strided / to_buf_strided_into): does each piece land at the right byte offset of out with the right strides, and are the pieces disjoint and covering?',
      'out with 0-length dims, with strides larger than needed, or as a strided sub-view of a bigger buffer.',
    ],
  },
  {
    id: 'concept-aliasing-lifetimes',
    title: 'Lifetimes, aliasing and noalias claims',
    ctx: ['util-memory', 'storage-core', 'pipeline', 'py-core'],
    start: ['grep -n "transmute" -r jix/src jix-py/src', 'grep -n "PtrNoalias\\|PtrMutNoalias" -r jix/src', 'grep -n "from_raw_parts" -r jix/src jix-py/src', 'jix/src/util/buf_pool.rs'],
    focus: [
      'Every lifetime extension (transmute of lifetimes, &*ptr / &mut *ptr, from_raw_parts with a caller-chosen lifetime): what keeps the memory alive and unmutated for the extended lifetime?',
      'PtrNoalias / PtrMutNoalias / &mut [u8] built over regions that could overlap: an input vs out (a user out buffer that views the same memory as a Plain input; Python out= over the numpy array an input wraps), two operands of one pipeline, src and dst of NdCopier.',
      'Pooled buffers: can a view into a PoolBuf outlive it (returned to the pool and handed out again while still referenced)? Can BufferPool::get be reentered while a &mut to its free list is live?',
      'Reads of stale bytes from a reused PoolBuf that the current request never wrote.',
      'Plain / CompactMmap over external memory: what if the backing memory is mutated or unmapped while an Array exists?',
    ],
  },
  {
    id: 'concept-degenerate-shapes',
    title: 'Empty, zero-length, 0-d and length-1 shapes through every op',
    ctx: ['storage-core', 'shape-ops', 'reduction', 'pipeline', 'util-nd'],
    start: ['grep -nE "\\- 1\\b|div_ceil|ilog2|\\.last\\(\\)\\.unwrap|\\[0\\]" over jix/src (shape / stride code)'],
    focus: [
      'Which `len - 1`, `/ x`, `% x`, div_ceil, ilog2, `.last().unwrap()`, `[0]` on shape / stride slices can see 0 or an empty slice?',
      'product() of an empty shape is 1: code that conflates ndim == 0 with an empty array, or vice versa.',
      'Arrays with a 0-length dim through reshape, broadcast, tile / repeat with count 0, concatenate / stack of empties, reductions over empty dims (identity or error), argmin / argmax of empty, slices to empty ranges with unaligned starts (calc_block_end special case).',
      '0-d arrays through every op, including insert_dim / remove_dim / permute_dims on shape [] and reductions over all dims.',
      'Length-1 dims in dim-merging and stride-sorting logic (their stride is arbitrary and may be anything).',
    ],
  },
  {
    id: 'concept-integer-width',
    title: 'Integer width, overflow and truncation in size and index arithmetic',
    ctx: ['util-memory', 'util-nd', 'storage-compact', 'codec-archive', 'storage-core'],
    start: ['grep -nE " as (usize|u32|i32|i64|u64|isize)\\b" -r jix/src jix-py/src', 'grep -n "product::<usize>\\|product::<u64>" -r jix/src'],
    focus: [
      'Every `as usize` / `as u32` / `as i64` / `as u64` on a size, index, offset or stride: can it truncate on a 32-bit target (x86 and armv7 wheels ship) or flip sign?',
      'Unchecked products shape * stride * itemsize, block counts, block byte sizes, allocation sizes: which inputs make them wrap in release, and does a wrapped value then size an allocation or a from_raw_parts?',
      'Where are byte sizes validated against isize::MAX - at construction, archive load, reshape / broadcast / tile / repeat (which multiply sizes)?',
      'Signed / unsigned mixing in slicing (negative steps, start > end), roll shifts, Python-provided ints.',
    ],
  },
  {
    id: 'concept-dtype-layout',
    title: 'Dtype layout and bit validity: bool, struct, inner shape, f16, complex',
    ctx: ['types', 'elementwise-ops', 'codec-archive', 'py-core'],
    start: ['jix/src/dtype.rs', 'jix/src/scalar/bool.rs (bool8, #89)', 'jix/src/ops/transmute.rs', 'jix/src/ops/sub_dtype.rs', 'grep -n "check_dtype\\|into_typed" -r jix/src jix-py/src', 'grep -n "bool8\\|as bool\\|: bool" -r jix/src'],
    focus: [
      'Where are bytes from an untrusted or unvalidated source (archive file, numpy buffer, transmute, sub_dtype view, stale pool memory) read as a Rust bool or another type with invalid bit patterns? And since #89 made the element type bool8 (any byte valid, non-zero = true): which kernels still assume a bool8 byte is 0 or 1 (bitwise ops, sums, casts, SIMD masks, comparisons)?',
      'Dtype equality / compatibility checks that gate unsafe reinterpretation (into_typed, check_dtype, transmute, sub_dtype, Python dispatch): can two dtypes pass but differ in layout (field order, offsets, padding, inner shape, nested structs, alignment)?',
      'Struct dtypes with itemsize != alignment, padding, or odd itemsizes (3, 6, 12) through copy kernels, shuffles, casts and reductions.',
      'Inner-shape dtypes through shape ops and element-wise ops: is the inner shape treated as part of the element everywhere?',
      'f16 / complex code behind cargo features: do both feature states keep dispatch tables consistent (a missing arm, an arm mapped to the wrong type)?',
    ],
  },
  {
    id: 'concept-alignment',
    title: 'Alignment of typed accesses',
    ctx: ['pipeline', 'util-memory', 'util-nd', 'reduction', 'storage-core'],
    start: ['grep -n "REQUIRE_ALIGNED\\|read_maybe_aligned\\|write_maybe_aligned\\|cast_slice" -r jix/src', 'grep -nE "\\.read\\(\\)|\\.write\\(|from_raw_parts" -r jix/src'],
    focus: [
      'Every typed read / write through a pointer derived from StridedBuf, PoolBuf, mmap or file bytes: aligned or unaligned? If aligned, what proves the alignment, including when strides are not multiples of the alignment and on targets where REQUIRE_ALIGNED is true (armv7, ppc64le)?',
      'cast_slice / cast_slice_mut assert alignment (panic, not UB): are they reachable with unaligned data from a public API?',
      'SIMD loads / stores: aligned variants on possibly unaligned data?',
      'Struct dtypes whose alignment exceeds what BufferPool / AlignedBytes / mmap provide.',
    ],
  },
  {
    id: 'concept-arith-semantics',
    title: 'Arithmetic semantics and error modes of kernels',
    ctx: ['elementwise-ops', 'reduction', 'pipeline', 'py-ops'],
    start: ['jix/src/error.rs (ArithmeticErrorKind and its status set)', 'jix/src/ops/elementwise/op2.rs', 'jix/src/ops/elementwise/op1.rs', 'jix/src/ops/elementwise/div_rem.rs (divide / remainder with rounding_mode)', 'jix/src/ops/elementwise/cast.rs'],
    focus: [
      'Integer division / remainder by zero and MIN / -1, floor-div / mod sign conventions, overflow in add / sub / mul / neg / abs / pow, pow with negative int exponents, shifts by >= bit width or negative counts, float -> int casts of NaN / inf / out-of-range values, int -> float rounding, bool arithmetic.',
      'Does every kernel report the same ArithmeticErrorKind with the same fallback value for the same condition - SIMD body and scalar tail, element-wise ops and reductions, Rust and Python?',
      'Since #95 there are no error modes: integer errors (DivideByZero, NegativePower) always fail the read, float errors are never reported, MIN / -1 wraps. Is every integer error raised on every path (SIMD body, scalar tail, pipelines, reductions, Python), and is an Err raised after a caller-visible out (to_buf_strided_into, to_buf_slice, compaction) was partially written observable?',
      'NaN handling in min / max / argmin / argmax / clip and comparisons; signed zeros; isclose with inf / nan.',
      'Behaviors that silently lose information in a way a user would call a bug (questionable-semantics), even where they differ from NumPy on purpose.',
    ],
  },
  {
    id: 'concept-tiling-coverage',
    title: 'Request splitting and tiling: pieces must exactly cover the request',
    ctx: ['storage-core', 'storage-compact', 'reduction', 'util-nd'],
    start: ['jix/src/array/read.rs (to_buf_strided / to_buf_strided_into and the splitting heuristic), jix/src/array/compact.rs (compaction / write paths)', 'jix/src/util/mod.rs (scale_read_shape, calc_block_end)', 'jix/src/storage/params.rs', 'jix/src/util/iter/block.rs'],
    focus: [
      'Array::to_buf_strided / to_buf_strided_into and the write paths cut a request into cache-sized pieces: are the pieces disjoint, covering, correctly offset into out, and correct at array edges and for unaligned starts?',
      'scale_read_shape and the read-shape heuristics: can they produce a 0-sized tile, a tile larger than the request, or a tile shape the caller does not expect?',
      'Compact reads: block index math for partial edge blocks and ranges that start / end mid-block; the calc_block_end empty-range special case.',
      'Reductions that tile the reduced dims: is accumulator state (sum, var, argmin index offsets) carried correctly across tiles and blocks?',
    ],
  },
  {
    id: 'concept-untrusted-archives',
    title: 'Malformed and adversarial .jix files',
    ctx: ['codec-archive', 'storage-compact', 'types'],
    start: ['jix/src/archive/', 'jix/src/archive/schema/conversions.rs', 'jix-py/src/archive.rs'],
    focus: [
      'From every public read entry point (Rust and Python, bytes / file / mmap): what is validated in ArchiveValidation::Minimal and Strict, and what is trusted?',
      'For each trusted field (shape, block shape, dtype, itemsize, filters, block offsets / lengths, decompressed sizes, byte offsets of arrays in a multi-array file): what happens if it lies - panic, huge allocation, OOB read, UB? Skipping a check in Minimal mode is acceptable only if the consequence stays memory-safe (an Err or a panic), unless documented otherwise.',
      'Decompressed block size that does not match the expected block byte size; filters run on lengths that are not a multiple of itemsize or 8.',
      'Truncated files and truncated mmaps.',
      'Build repros by writing a valid array and then patching bytes of the file.',
    ],
  },
  {
    id: 'concept-python-boundary',
    title: 'Python boundary: numpy memory, GIL, threads, out=',
    ctx: ['py-core', 'py-ops', 'storage-core'],
    start: ['jix-py/src/util.rs', 'jix-py/src/array.rs', 'grep -n "allow_threads\\|detach\\|unsafe" -r jix-py/src'],
    focus: [
      'Zero-copy wrapping of numpy memory: is the numpy object kept alive as long as any jix array or lazy view points into it? Can Python resize, free or mutate it meanwhile?',
      'GIL release while reading or writing numpy memory, and free-threaded CPython builds: data races on numpy buffers or on jix-py internal state.',
      'out= arrays: read-only, non-contiguous, negative-stride, unaligned, byte-swapped, wrong dtype or shape, and out overlapping an input.',
      'Negative-stride and byte-swapped numpy inputs (jix strides are usize; jix is little-endian only).',
      'Python int / slice / index conversions to u64 / usize / i64: overflow, negative values, huge values.',
      'A Rust panic inside a call from Python: does it leave shared state (pools, caches, contexts) inconsistent for later calls?',
    ],
  },
  {
    id: 'concept-threads-send-sync',
    title: 'Send / Sync, interior mutability and global state',
    ctx: ['util-memory', 'storage-core', 'py-core'],
    start: ['grep -n "unsafe impl" -r jix/src jix-py/src', 'grep -n "UnsafeCell\\|RefCell\\|Cell<\\|static \\|OnceLock\\|thread_local" -r jix/src jix-py/src'],
    focus: [
      'Every `unsafe impl Send / Sync`, and every Send / Sync type containing UnsafeCell / Cell / RefCell / raw pointers: is concurrent use actually safe?',
      'Context (ReadContext before #124) and BufferPool: can they be shared across threads, or reentered (a read path that calls back into the same context while holding a borrow)? The zstd decompressor lives in a thread_local since #113 and the compressor / decompressor are created lazily behind UnsafeCell: nested reads, a user closure (map, compact_fn, a write source) that reads on the same thread, panics, TLS teardown.',
      'StorageAny / StorageAnyMut (hand-rolled type erasure, unsafe impl Send / Sync since #126) and StorageRwLock (#127): what bounds are required, and can a !Sync storage end up shared across threads, or a write race a read?',
      'Global state: CPU cache-size detection, statics, lazy-init races.',
    ],
  },
  {
    id: 'concept-mutation-aliasing',
    title: 'In-place writes (#124-#127) vs everything that still reads or borrows the storage, in Rust and Python',
    ctx: ['storage-mutation', 'array-frontend', 'py-core'],
    start: ['grep -n "write_data_fn\\|StorageMut\\|StorageRwLock\\|may_lock\\|plain_view_mut\\|downcast_variant_ref" -r jix/src jix-py/src', 'jix/src/array/write.rs', 'jix/src/storage/lock.rs', 'jix-py/src/array.rs (__setitem__, numpy(copy=...), numpy_view)', 'jix-py/src/misc.rs (shares_storage)'],
    focus: [
      'Every way to keep memory of a storage across a write to it: a PlainView / CompactView or ndarray view from downcast_variant_ref / plain_view / as_ndarray, a pulled buffer kept by the Context read cache, a numpy array from numpy(copy=False) / __array__, a lazy view built before the write, a pickle or archive write in progress. Which see torn or stale data, and which are UB (a & alive while a &mut writes the same bytes)?',
      'Writes whose source reads the target: a[...] = a[::-1], a[1:] = a[:-1], a[...] = a + 1, through views, casts, broadcasts, scalars, asarray aliases of the same numpy memory, two jix arrays over one numpy buffer. Is shares_storage complete, and is the copy-first path taken whenever it is needed (Rust assign_array too)?',
      'Locks: same-thread reentrancy (a write while holding a read guard, a variant / info guard, or from inside a source closure or a Python callback such as a file-like write()), lock-order cycles between two arrays on two threads, the GIL held while waiting for a lock, panics mid-write and poisoning.',
      'Compact writes: block table, garbage and cache_id after a write; CompactView / clones / element_type_change views sharing blocks; mmap-backed and archive-read arrays (can a write reach read-only or file-backed memory?).',
      'Free-threaded Python (no GIL): concurrent __setitem__, reads and numpy access on the same jix array or on the numpy memory it wraps.',
    ],
  },
  {
    id: 'concept-composition',
    title: 'Op composition: code paths that must agree',
    ctx: ['pipeline', 'shape-ops', 'storage-core', 'elementwise-ops'],
    start: ['grep -n "fn read_as_elementwise_pipeline" -r jix/src', 'jix/src/storage/params.rs (ArraySpec, flags)', 'jix/src/ops/maybe_compact.rs'],
    focus: [
      'For each op overriding read_as_elementwise_pipeline: does it compute exactly what its read_data computes (index mapping, broadcasting, dtype)?',
      'ArraySpec / flags / layout propagation: can a flag a wrapper claims (contiguity, no-broadcast, layout order, scale weights) be false for its actual output, so a consumer takes an invalid fast path?',
      'Shape ops over element-wise ops over shape ops (e.g. flip(add(broadcast(a), permute_dims(b)))) with a push-mode out at odd strides: is the forwarded out valid at every level?',
      'Fast paths that depend on the inner storage type (as_compact, maybe_compact): do they agree with the generic path?',
    ],
  },
  {
    id: 'concept-read-contract',
    title: 'The read_data contract after #102-#104: Index (non-empty sizes), OutBuf, and ArrayStorage for &S / &mut S',
    ctx: ['storage-core', 'array-frontend', 'shape-ops', 'pipeline'],
    start: ['jix/src/storage/index.rs', 'jix/src/storage/buf.rs (OutBuf, check_out_buf, read_data_and_map_strides)', 'jix/src/storage/core_trait.rs (read_data, the &S / &mut S impls)', 'grep -n "Index::new\\|Index {\\|split_ranges" -r jix/src', 'jix/src/array/read.rs (the entry points)'],
    focus: [
      'Storages below the Array entry points may now assume a non-empty, in-bounds region. Find every place an Index is built from computed ranges (shape ops mapping an outer region to an inner one, concatenate / stack / tile / repeat / roll pieces, reductions tiling their reads, select, the pipeline, Python wrappers): can any of them produce an empty or out-of-bounds region, and what does the callee then do (unsafe indexing, `size - 1`, NonZeroUsize assumptions)?',
      'Which public paths reach read_data without going through an entry-point check (ArrayStorage::read_data called directly by users, &S / &mut S impls, ArrayAny, Python)? Is Index::new the only constructor, and does it validate against the shape?',
      'OutBuf: in push mode, does every impl write exactly the region at the caller\'s strides and leave the result in the caller\'s buffer; in pull mode, who owns the returned buffer and how long may it be borrowed? Are the new transparent fast paths (full-range Slice, no-op Flip / Roll, a Concatenate read inside one member, select returning one operand) correct in both modes?',
      'ArrayStorage for &mut S: can a &mut S storage be read while another reference to S is alive, or let a read write through it?',
      'Code changed since 6dbeb15 (git diff -M 6dbeb15 HEAD) that converts between Range and start / size, or between u64 and usize sizes: off-by-one, 32-bit truncation, NonZeroUsize built from 0.',
    ],
  },
  {
    id: 'concept-read-cache',
    title: 'The read-result cache for arrays used more than once in one expression (#100)',
    ctx: ['array-frontend', 'storage-compact', 'pipeline', 'shape-ops'],
    start: ['jix/src/context.rs (read_cached, cache_scope)', 'jix/src/storage/cache_id.rs', 'grep -n "cache_id\\|arrays_to_cache\\|read_cached\\|cache_scope" -r jix/src'],
    focus: [
      'Cache key: is a hit only returned for the same array, region, dtype and read mode? What if the same array is read twice with different regions, a different out (strides, offset) or once pull and once push?',
      'Cached buffers: a pull read may lend a buffer while the cache keeps it; can a later read push into, reuse or return to the pool a buffer that is still lent? Is a cached pull result ever handed out as a writable out?',
      'Identity: which ops keep, forward or mint cache ids (into_type, transmute, sub_dtype, cast-by-transmute, Clone, into_any, Python wrappers)? Can two arrays that hold different bytes share an id, so one gets the other\'s cached data?',
      'Scopes and reentrancy: nested top-level reads on the same ReadContext, reads from inside a reduction callback or map closure, panics while a CacheScopeGuard is alive, a ReadContext shared or cloned across threads.',
      'ArrayCacheIdMap / ArrayCacheIdSet (custom map with its own Drop and Clone): memory safety and correctness, growth without bound, FxHasher collisions.',
    ],
  },
]

const DYNAMIC_UNITS = [
  {
    id: 'dynamic-rust-differential',
    title: 'Differential testing of op chains against an ndarray reference (Rust)',
    ctx: ['storage-core', 'shape-ops', 'pipeline', 'reduction'],
    task: [
      'Write integration tests (jix/tests/hunt_dynamic_rust_<n>.rs) that build random op chains - element-wise ops, shape ops (slice with steps, permute, broadcast, flip, roll, tile, repeat, concatenate, stack, reshape), reductions, casts - over small random arrays, and compare against a reference computed with plain ndarray / loops.',
      'Vary the storage: Compact with tiny explicit block shapes (so reads straddle partial blocks), Plain over strided / permuted ndarray views, broadcast inputs, 0-d and 0-length dims.',
      'Vary the materialization: to_ndarray, to_ndarray_sub over random sub-regions, to_buf_slice and to_buf_strided_into into out buffers with permuted / padded strides (and check bytes outside the region are untouched), compact(), and a write_to / read round trip.',
      'Use proptest or a seeded enumeration; keep each run under a few minutes (debug build).',
      'For every mismatch: shrink it, then trace it to a root cause in the code before reporting. A mismatch you cannot explain is reported with low confidence and the minimal failing case.',
    ],
  },
  {
    id: 'dynamic-python-differential',
    title: 'Differential testing against NumPy (Python)',
    ctx: ['py-core', 'py-ops'],
    task: [
      'Write hypothesis or seeded-random scripts (bug-hunt/runs/<run>/scratch/dynamic_py_<n>.py, run with .venv/bin/python) that apply random op chains to numpy arrays and to jix arrays built from them, and compare results.',
      'Cover dtype promotion with Python scalars and mixed dtypes, broadcasting, indexing / slicing with negative steps, reductions with axis / keepdims, shape ops, out= with non-contiguous / offset / transposed numpy outputs, and save / load round trips.',
      'Check the context docs (py-core, py-ops "Intentional behaviors") and jix-py/python/tests before calling a NumPy difference a bug. Report deliberate-but-unreasonable behavior as questionable-semantics.',
      'For every mismatch: shrink it, then trace it to a root cause in the code before reporting.',
    ],
  },
]

// ---------------------------------------------------------------------------------------------
// Schemas
// ---------------------------------------------------------------------------------------------
const FINDING = {
  type: 'object',
  properties: {
    title: { type: 'string', description: 'one line' },
    severity: { type: 'string', enum: ['critical', 'high', 'medium', 'low'] },
    category: {
      type: 'string',
      enum: ['memory-safety', 'unsound-api', 'wrong-result', 'panic', 'overflow', 'resource', 'error-handling', 'questionable-semantics', 'other'],
    },
    file: { type: 'string', description: 'repo-relative path of the defect' },
    line: { type: 'integer' },
    related: { type: 'array', items: { type: 'string' }, description: 'other file:line locations involved' },
    description: { type: 'string', description: 'the defect and its consequence, with the code path' },
    trigger: { type: 'string', description: 'concrete input / state / op chain' },
    expected_vs_actual: { type: 'string' },
    reachability: { type: 'string', enum: ['public-rust-api', 'python-api', 'crate-internal-only', 'unknown'] },
    evidence: { type: 'string', description: 'what you ran and what it printed; empty if nothing was run' },
    confidence: { type: 'string', enum: ['high', 'medium', 'low'] },
  },
  required: ['title', 'severity', 'category', 'file', 'line', 'description', 'trigger', 'expected_vs_actual', 'reachability', 'confidence'],
}
const HUNT_SCHEMA = {
  type: 'object',
  properties: {
    findings: { type: 'array', items: FINDING },
    coverage: { type: 'string', description: 'what was reviewed thoroughly, what was only skimmed or skipped, and why' },
    open_questions: { type: 'array', items: { type: 'string' } },
  },
  required: ['findings', 'coverage'],
}
const DEDUP_SCHEMA = {
  type: 'object',
  properties: {
    groups: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          indices: { type: 'array', items: { type: 'integer' } },
          canonical: { type: 'integer', description: 'the index whose write-up is clearest' },
          known: { type: 'string', description: 'KNOWN.md id if this is an already-known issue with no new trigger, else ""' },
        },
        required: ['indices', 'canonical', 'known'],
      },
    },
  },
  required: ['groups'],
}
const VERDICT_SCHEMA = {
  type: 'object',
  properties: {
    verdict: { type: 'string', enum: ['confirmed', 'plausible', 'refuted', 'intended'] },
    severity: { type: 'string', enum: ['critical', 'high', 'medium', 'low'] },
    category: { type: 'string' },
    title: { type: 'string', description: 'corrected one-line title' },
    reasoning: { type: 'string', description: 'why this verdict; for refuted / intended, the specific reason with file:line' },
    repro_path: { type: 'string', description: 'path of the repro file, or ""' },
    repro_command: { type: 'string' },
    repro_output: { type: 'string', description: 'the decisive lines of output' },
    writeup_path: { type: 'string', description: 'findings/<ID>.md path if written, else ""' },
    fix_sketch: { type: 'string' },
  },
  required: ['verdict', 'severity', 'title', 'reasoning', 'repro_path', 'writeup_path'],
}

// ---------------------------------------------------------------------------------------------
// Prompts
// ---------------------------------------------------------------------------------------------
const bullets = xs => xs.map(x => `- ${x}`).join('\n')
const ctxDocs = u => u.ctx.map(c => `bug-hunt/context/${c}.md`).join(', ')
const READ_FIRST = u => `Read first, in full:
1. bug-hunt/PRIMER.md - mission, severity, key contracts, checklist, how to run experiments, the bar for a finding, and the rules (never modify tracked files; only create new files at the paths it names).
2. ${ctxDocs(u)} - subsystem contracts, unsafe inventory, edge cases, INTENTIONAL behaviors (do not report those as bugs), hot spots.
3. bug-hunt/KNOWN.md - known issues; do not re-report them.`

const RETURN_NOTE = `Return findings (possibly empty), coverage (what you reviewed thoroughly, what you only skimmed or skipped and why - be honest, a silent gap reads as "covered"), and open_questions (what you could not resolve and someone should look at).`

function huntPrompt(u) {
  const scratch = `jix/tests/${huntTest(u)}.rs or ${RUN_DIR}/scratch/${slug(u.id)}_<n>.py`
  if (u.kind === 'module') {
    return `You are a bug hunter on the jix library, one of many hunters working in parallel in this checkout. Run id: ${RUN}.

${READ_FIRST(u)}

Your unit: ${u.id} - ${u.title}

Review in depth (read every line):
${bullets(u.files)}

Consult for contracts (read what you need, follow callers with grep):
${bullets(u.consult)}

Focus questions - starting points, not limits:
${bullets(u.focus)}
${FOCUS}
Method:
- Read the whole unit before forming opinions. For every unsafe block, state its precondition and find where it is established - follow the callers across files.
- Walk the PRIMER checklist for every function. Real bugs are usually an edge case meeting a fast path, or two paths that should agree but do not.
- Try to break each hypothesis yourself before reporting it: is the precondition established elsewhere? is the input reachable? is it documented as intended?
- Confirm promising hypotheses with a small experiment (PRIMER section 4; files: ${scratch}). A few minutes per experiment at most; a well-argued but unconfirmed finding is still worth reporting at medium or low confidence.
- Stay focused on your unit, but follow contracts wherever they lead; report bugs you find elsewhere along the way too.
- The context docs end their "Hot spots" with "Suspicions (unverified)" noted while mapping the code. Settle every one that falls inside your files: report it as a finding if it holds (with your own trigger and evidence), or name it in coverage with the reason it does not.

${RETURN_NOTE}`
  }
  if (u.kind === 'concept') {
    return `You are a bug hunter on the jix library, one of many hunters working in parallel in this checkout. Run id: ${RUN}. Other hunters review each module in depth; you are a CROSS-CUTTING hunter: trace one invariant across the whole codebase (jix/src and jix-py/src), through every place it matters, including the seams between modules that module hunters miss.

${READ_FIRST(u)}
Other context docs in bug-hunt/context/ are available if your trail leads into their subsystems.

Your concept: ${u.id} - ${u.title}

Starting points:
${bullets(u.start)}

Questions to answer for every relevant site:
${bullets(u.focus)}
${FOCUS}
Method:
- First enumerate the sites (grep), then examine each one. Keep a list; in coverage, say which sites you checked and which you did not get to.
- For each site, establish whether the invariant holds and why (cite the line that establishes it). Sites where it holds only by accident of current callers are latent hazards - report those at low severity.
- Confirm promising hypotheses with a small experiment (PRIMER section 4; files: ${scratch}). A well-argued but unconfirmed finding is still worth reporting at medium or low confidence.

${RETURN_NOTE}`
  }
  // dynamic
  return `You are a bug hunter on the jix library, one of many hunters working in parallel in this checkout. Run id: ${RUN}. Other hunters read code; you find bugs by TESTING: write and run differential tests, then explain every failure from the code.

${READ_FIRST(u)}

Your task: ${u.id} - ${u.title}
${bullets(u.task)}
${FOCUS}
Rules: create only new files (Rust: jix/tests/${huntTest(u)}.rs, run with \`cargo test --manifest-path jix/Cargo.toml --all-features --test <name>\`; Python: ${RUN_DIR}/scratch/, run with .venv/bin/python). Never modify tracked files. Do not use Miri for this task. Budget your time: aim for broad coverage over many op combinations rather than exhaustive enumeration of one.

In each finding's evidence, include the minimal failing case and the observed vs expected output. In coverage, list which ops / storages / materialization paths your tests exercised and which they did not.

${RETURN_NOTE}`
}

function verifyPrompt(f, prior) {
  const rt = reproTest(f)
  const second = prior
    ? `\nA first verifier concluded "${prior.verdict}": ${prior.reasoning}\nYou are an independent second verifier. Do not trust that conclusion - redo the analysis. If it was "plausible", focus on producing the decisive repro or the decisive refutation. If it was "refuted", check whether the refutation really closes every trigger the hunters described.\n`
    : ''
  return `You are an adversarial verifier on a bug hunt of the jix library. Run id: ${RUN}. Finding id: ${f.id}.

Read bug-hunt/PRIMER.md (sections 4 and 5 especially) and the context doc(s) for the area: ${f.ctx.map(c => `bug-hunt/context/${c}.md`).join(', ')}.

The finding, as reported by hunter(s) ${f.sources.join(', ')}:
${JSON.stringify(f.finding, null, 2)}
${f.others.length ? `\nThe same root cause was also reported as:\n${f.others.map(o => `- [${o.unit}] ${o.title} (${o.file}:${o.line}): ${o.trigger}`).join('\n')}\n` : ''}${second}
Hunters are often wrong: misread code, a precondition established somewhere they did not look, an unreachable input, intended behavior. Your job is to decide, with evidence.
1. Re-read the code at the cited locations and trace the claimed path end to end.
2. Try to REFUTE it: a check or invariant elsewhere that prevents the trigger (grep the callers), documented intended behavior (context doc "Intentional behaviors", comments, tests), or an unreachable input.
3. If it survives, build the smallest repro: jix/tests/${rt}.rs (public Rust API; \`cargo test --manifest-path jix/Cargo.toml --all-features --test ${rt} -- --nocapture\`) and/or ${RUN_DIR}/repros/${f.id}.py (run with .venv/bin/python). For a memory-safety claim that a debug build cannot show, you may run Miri ONCE on a tiny version: \`python jix/run_miri.py --all-features --test ${rt}\` (it is very slow - keep the test to a handful of elements). For a claim that depends on 32-bit usize or i686 alignment, run the same test natively as 32-bit: \`bug-hunt/tools/cargo-i686 test --manifest-path jix/Cargo.toml --all-features --test ${rt}\`. Follow the PRIMER repro convention: the repro asserts the CORRECT behavior, so it fails while the bug exists.
4. Re-assess the severity with the PRIMER table; it may go up or down.
5. If the verdict is confirmed or plausible, write ${RUN_DIR}/findings/${f.id}.md with the PRIMER template.
Never modify tracked files and do not fix the bug.`
}

// ---------------------------------------------------------------------------------------------
// Run
// ---------------------------------------------------------------------------------------------
const ALL = [
  ...MODULE_UNITS.map(u => ({ ...u, kind: 'module' })),
  ...CONCEPT_UNITS.map(u => ({ ...u, kind: 'concept' })),
  ...DYNAMIC_UNITS.map(u => ({ ...u, kind: 'dynamic' })),
]
const selected = ALL.filter(u => KINDS.includes(u.kind) && (!A.units || A.units.some(p => u.id.startsWith(p))) && !(A.skip || []).some(p => u.id.startsWith(p)))
if (!selected.length) {
  log(`No units match units=${JSON.stringify(A.units)} kinds=${JSON.stringify(KINDS)}. Unit ids: ${ALL.map(u => u.id).join(', ')}`)
  return { runId: RUN, error: 'no units selected' }
}
log(`Run ${RUN}: ${selected.length} hunters (${selected.filter(u => u.kind === 'module').length} module, ${selected.filter(u => u.kind === 'concept').length} concept, ${selected.filter(u => u.kind === 'dynamic').length} dynamic)`)

if (A.seed) log(`Seed: ${Object.keys(SEED).length} recorded agent results (${selected.filter(u => seeded(`hunt:${u.id}`)).length}/${selected.length} hunters)`)

phase('Hunt')
const hunts = await parallel(selected.map(u => () =>
  run(huntPrompt(u), { label: `hunt:${u.id}`, phase: 'Hunt', schema: HUNT_SCHEMA, effort: A.effort }, true)
    .then(r => r && { unit: u, ...r })))
const done = hunts.filter(Boolean)
const failedUnits = selected.filter((u, i) => !hunts[i]).map(u => u.id)
if (failedUnits.length) log(`Hunters that returned nothing (rerun them with units=[...]): ${failedUnits.join(', ')}`)

const raw = done.flatMap(h => h.findings.map(f => ({ unit: h.unit.id, ctx: h.unit.ctx, finding: f })))
log(`${raw.length} raw findings from ${done.length} hunters`)

let verifyList = []
if (raw.length) {
  phase('Dedup')
  const listing = raw.map((r, i) => JSON.stringify({
    i, unit: r.unit, title: r.finding.title, loc: `${r.finding.file}:${r.finding.line}`, related: r.finding.related || [],
    category: r.finding.category, severity: r.finding.severity, description: r.finding.description, trigger: r.finding.trigger,
  })).join('\n')
  const seedDedup = freshAgents === 0
  const dd = await run(`You deduplicate bug reports produced by parallel hunters on the jix library. Read bug-hunt/KNOWN.md first.

Below is one JSON finding per line (field "i" is its index). Group findings that describe the SAME root defect - the same faulty code, even if reported through different triggers, symptoms or locations. Different defects in the same function are different groups. When unsure whether two share a root cause, open the code and check. Set "known" to the KNOWN.md id when a group is an already-known issue and adds no new trigger, else "". Every index must appear in exactly one group.

${listing}`, { label: 'dedup', phase: 'Dedup', schema: DEDUP_SCHEMA }, seedDedup)

  const groups = (dd && dd.groups) || []
  const seen = new Set()
  const clean = []
  for (const g of groups) {
    const idx = [...new Set(g.indices)].filter(i => i >= 0 && i < raw.length && !seen.has(i))
    if (!idx.length) continue
    idx.forEach(i => seen.add(i))
    clean.push({ indices: idx, canonical: idx.includes(g.canonical) ? g.canonical : idx[0], known: g.known || '' })
  }
  raw.forEach((_, i) => { if (!seen.has(i)) clean.push({ indices: [i], canonical: i, known: '' }) })
  const knownDropped = clean.filter(g => g.known)
  if (knownDropped.length) log(`Dropped ${knownDropped.length} groups matching KNOWN.md: ${knownDropped.map(g => `${g.known} (${raw[g.canonical].finding.title})`).join('; ')}`)

  const canon = clean.filter(g => !g.known).map(g => {
    const best = raw[g.canonical]
    const members = g.indices.map(i => raw[i])
    // A group is as severe / confident as its strongest member.
    const severity = members.map(m => m.finding.severity).sort((a, b) => SEV_RANK[a] - SEV_RANK[b])[0]
    const confidence = members.map(m => m.finding.confidence).sort((a, b) => CONF_RANK[b] - CONF_RANK[a])[0]
    return {
      finding: { ...best.finding, severity, confidence },
      sources: [...new Set(members.map(m => m.unit))],
      ctx: [...new Set(members.flatMap(m => m.ctx))],
      others: g.indices.filter(i => i !== g.canonical).map(i => ({ unit: raw[i].unit, ...raw[i].finding })),
    }
  })
  canon.sort((a, b) => SEV_RANK[a.finding.severity] - SEV_RANK[b.finding.severity] || CONF_RANK[b.finding.confidence] - CONF_RANK[a.finding.confidence])
  canon.forEach((c, i) => { c.id = `F${String(i + 1).padStart(3, '0')}` })
  verifyList = canon
  log(`${canon.length} distinct findings after dedup`)
}

let results = []
const toVerify = A.verify === false ? [] : verifyList.filter(f => CONF_RANK[f.finding.confidence] >= MIN_CONF)
const skipped = verifyList.filter(f => !toVerify.includes(f))
if (skipped.length) log(`Not verified (verify=false or below minConfidence): ${skipped.length} findings; they are listed unverified in the report`)

if (toVerify.length) {
  phase('Verify')
  const seedVerify = freshAgents === 0
  results = await pipeline(
    toVerify,
    f => run(verifyPrompt(f), { label: `verify:${f.id}`, phase: 'Verify', schema: VERDICT_SCHEMA, effort: A.effort }, seedVerify),
    (v1, f) => {
      if (!v1) return { f, v: null }
      const serious = SEV_RANK[f.finding.severity] <= SEV_RANK.high
      const needSecond = serious && (v1.verdict === 'plausible' || (v1.verdict === 'refuted' && f.finding.confidence === 'high'))
      if (!needSecond) return { f, v: v1 }
      return run(verifyPrompt(f, v1), { label: `verify2:${f.id}`, phase: 'Verify', schema: VERDICT_SCHEMA, effort: A.effort }, seedVerify)
        .then(v2 => ({ f, v: v2 || v1, first: v1 }))
    },
  )
  results = results.filter(Boolean)
}

phase('Report')
const summary = results.map(({ f, v, first }) => ({
  id: f.id,
  verdict: v ? v.verdict : 'verifier-failed',
  severity: v ? v.severity : f.finding.severity,
  category: (v && v.category) || f.finding.category,
  title: v ? v.title : f.finding.title,
  location: `${f.finding.file}:${f.finding.line}`,
  sources: f.sources,
  reasoning: v ? v.reasoning : '',
  first_opinion: first ? `${first.verdict}: ${first.reasoning}` : '',
  repro: v ? v.repro_path : '',
  writeup: v ? v.writeup_path : '',
}))
const unverified = skipped.map(f => ({ id: f.id, severity: f.finding.severity, confidence: f.finding.confidence, title: f.finding.title, location: `${f.finding.file}:${f.finding.line}`, sources: f.sources, description: f.finding.description, trigger: f.finding.trigger }))
const coverage = done.map(h => ({ unit: h.unit.id, coverage: h.coverage, open_questions: h.open_questions || [], findings: h.findings.length }))

// Subagents may not write report files, so the report agent RETURNS the markdown; the session that
// ran the workflow writes it to `report` from this workflow's return value (`reportMarkdown`).
const seedReport = freshAgents === 0
const report = await run(`Write the final report of jix bug-hunt run "${RUN}" for the maintainers, as markdown (ASCII only - the repo CI rejects non-ASCII bytes). Do NOT write it to a file: your final reply must be exactly the report markdown and nothing else - the caller saves it as ${RUN_DIR}/REPORT.md. Read findings/*.md and the repros under ${RUN_DIR}/ as needed to summarize accurately.

Sections:
1. Summary: counts by verdict and by severity; hunters run; hunters that failed: ${JSON.stringify(failedUnits)}.
2. Findings: a table of confirmed + plausible findings sorted by severity, then confirmed before plausible (ID, severity, verdict, category, title, location, link to findings/<ID>.md when it exists). Then, per finding, a 2-3 line summary. Put questionable-semantics findings in their own sub-section after the bugs.
3. Unverified findings (if any): one line each with severity / confidence / location.
4. Refuted and intended: one line each with the reason - this tunes the next run, keep it.
5. Coverage: one line per hunter from its coverage note; then a list of everything hunters said they skipped or only skimmed.
6. Open questions from hunters, grouped by theme.

Before writing the report, clean up this run's test files in jix/tests/ so the crate's test suite stays clean: mkdir -p ${RUN_DIR}/repros, MOVE every jix/tests/repro_${RS}__*.rs into ${RUN_DIR}/repros/ (keep the file names), and delete jix/tests/hunt_${RS}__*.rs (hunter scratch). Touch no other file in jix/tests/ - other runs may be using them. Also free the disk these tests used: delete jix/target/debug/deps/{repro,hunt}_${RS}__* and target-i686/i686-unknown-linux-musl/debug/deps/{repro,hunt}_${RS}__* (test binaries), the matching .fingerprint/{repro,hunt}_${RS}__* dirs next to deps/, and any scratch/target-* dirs under ${RUN_DIR}/scratch/. Python repros are already in ${RUN_DIR}/repros/. In the report, say how to re-run a repro: copy it back to jix/tests/ and run \`cargo test --manifest-path jix/Cargo.toml --all-features --test <name>\`. Do not modify tracked files.

Verified findings:
${JSON.stringify(summary, null, 1)}

Unverified findings:
${JSON.stringify(unverified, null, 1)}

Hunter coverage:
${JSON.stringify(coverage, null, 1)}`, { label: 'report', phase: 'Report' }, seedReport)

const count = k => summary.filter(s => s.verdict === k).length
return {
  runId: RUN,
  report: `${RUN_DIR}/REPORT.md`,
  note: 'Write reportMarkdown to the report path (subagents cannot write it).',
  hunters: done.length,
  failedHunters: failedUnits,
  rawFindings: raw.length,
  distinct: verifyList.length,
  confirmed: count('confirmed'),
  plausible: count('plausible'),
  refuted: count('refuted'),
  intended: count('intended'),
  unverified: unverified.length,
  findings: summary.filter(s => s.verdict === 'confirmed' || s.verdict === 'plausible').map(s => `${s.id} [${s.severity}/${s.verdict}] ${s.title} (${s.location})`),
  reportMarkdown: typeof report === 'string' ? report.replace(/^```(?:markdown)?\n([\s\S]*)\n```\s*$/, '$1') : '',
}
