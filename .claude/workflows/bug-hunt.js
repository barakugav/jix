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
//   kinds          subset of ["module", "concept", "dynamic", "fixcheck"]; default all
//   verify         false to skip verification (raw hunter output goes to the report); default true
//   focus          extra instructions appended to every hunter prompt
//   minConfidence  "low" | "medium" | "high": only verify findings at or above it; default "low"
//   seed           {label: result} rebuilt by bug-hunt/tools/seed_from_journal.py from the journal
//                  of an earlier attempt at this run (with the same other arguments): agents whose
//                  label is in it return that result instead of running again
//   fixcheck       [{id, title, items: ["K201", ...], ctx: ["storage-plain"], note?}]: fix-check units.
//                  Each re-checks KNOWN.md items that maintainers marked fixed / documented / TODO:
//                  re-runs their repros, reviews the fix, tries the other triggers, and looks for
//                  regressions. Problems become findings (dedup + verify as usual) and every item
//                  gets a verdict in the result's `fixcheck` list. Selected like any unit (ids
//                  should start with "fixcheck-"); kind "fixcheck".
//   fixRange       git range holding the fixes, e.g. "24f9902..e74c976" (fix-check units only)
// ---------------------------------------------------------------------------------------------
const A = args || {}
const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '_')
const RUN = A.runId || 'run'
const RUN_DIR = `bug-hunt/runs/${RUN}`
// Scratch / repro integration tests carry the run id so that concurrent runs never collide.
const RS = slug(RUN)
const huntTest = u => `hunt_${RS}__${slug(u.id)}_<n>`
const reproTest = f => `repro_${RS}__${f.id.toLowerCase()}`
const KINDS = A.kinds || ['module', 'concept', 'dynamic', 'fixcheck']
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

// Remapped from the bug-hunt-map run 2026-12-25-map-135 (main e74c976, #135).
const MODULE_UNITS = [
  {
    "id": "storage-compact-read",
    "ctx": [
      "storage-compact",
      "codec-archive"
    ],
    "title": "Compact read path, block table, mmap backing",
    "files": [
      "jix/src/storage/compact/read.rs:1-354",
      "jix/src/storage/compact/mod.rs:1-240",
      "jix/src/storage/compact/mod.rs:460-615",
      "jix/src/storage/compact/construct.rs:1-133"
    ],
    "consult": [
      "jix/src/codec/mod.rs",
      "jix/src/codec/filter.rs",
      "jix/src/storage/buf.rs",
      "jix/src/storage/index.rs",
      "jix/src/context.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/util/iter",
      "jix/src/util/mod.rs",
      "jix/src/archive/block.rs",
      "jix/src/archive/array.rs"
    ],
    "focus": [
      "[new #131] The Decoder is built once per read from FiltersLayoutOwned::get (read.rs:123-125): can its layout ever differ from the layout the blocks were encoded with (the stored box vs the rebuilt base layout, copies made by views and clones)?",
      "[changed #133] The raw slices at read.rs:133-135 and 265 replaced bounds-checked indexing: do the fast-path conditions and the direct-decode conditions (read_into_out 228-236, full block 263) imply a packed, in-bounds run of out elements for size-1 out dims with odd strides, block dims of 1, 0-d arrays and padded edge blocks?",
      "Every get_unchecked / NdCopier::copy in read_data_slow (209-220, 276-287): are the offsets inside both buffers for block shapes that do not divide the shape and for partial edge blocks?",
      "BlockTable::new (construct.rs:50-69) trusts nblocks / block_size and multiplies them unchecked: can a malformed archive or mmap reach read_block with a block_size that disagrees with the spec block shape?",
      "Read-cache hits (read.rs:25-27, context.rs:308-401): a push hit with odd dst strides (now only checked for overlap, not size), a pull hit after element_type_change or through a CompactView that shares the cache id.",
      "[changed #132] BlockTable::to_owned (construct.rs:82-114) on Minimal-validated tables with duplicate or out-of-bounds locations: is any panic or abort left (try_reserve, with_capacity unwrap at 98)?"
    ]
  },
  {
    "id": "storage-compact-construct-clone",
    "ctx": [
      "storage-compact",
      "codec-archive",
      "storage-mutation"
    ],
    "title": "Constructors, views, extension traits, write-path block-table invariants, pickling",
    "files": [
      "jix/src/storage/compact/construct.rs:134-339",
      "jix/src/storage/compact/mod.rs:241-458",
      "jix/src/storage/compact/write.rs:1-329",
      "jix-py/src/pickle.rs:1-157",
      "jix-py/src/array.rs:1149-1182"
    ],
    "consult": [
      "bug-hunt/context/storage-mutation.md",
      "jix/src/array/compact.rs",
      "jix/src/archive/array.rs",
      "jix/src/archive/block.rs",
      "jix/src/codec/filter.rs",
      "jix/src/lib.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/context.rs"
    ],
    "focus": [
      "[new #131] CompactBase::new (construct.rs:219-261) computes the filter layout from the SPEC block shape after re-running tune: is tune idempotent for the already-tuned params compact_with passes back (array/compact.rs:189-190 then 109)? If not, only debug_asserts guard it and Delta / DimPermute / chained shuffles decode wrong data silently.",
      "[new #131] filters_input_layout copies in as_view / to_owned / element_type_change / Clone (construct.rs:263-338) and its use in the write (write.rs:79-82): always the same layout as the encoder of the stored blocks?",
      "[changed #132] write.rs:131-136 and 260-275 (MaybeUninit NewLoc commit) and 105-124 (chunk scaled with the hard max isize::MAX / block_len): any read of uninitialized memory (also of chunk bytes across the full / is_edge / in_place cases), any 32-bit overflow before check_region_size?",
      "Cache ids: as_view shares, to_owned / Clone renew, element_type_change and writes keep - can a cached buffer of one array ever be served for different bytes?",
      "Extension traits through &mut S / Box / Rc / Arc (mod.rs:307-349): does any impl forward to the wrong storage or miss BlockShapeFixedDims / StorageReadParamsMut?",
      "Pickle round trip (pickle.rs:21-157) and copy.copy: are fixed dims, read_size, codec incl. split_byte_planes and Delta / DimPermute filters, mutability, 0-d and TypeDyn arrays all preserved; is any storage lock waited on with the GIL held?"
    ]
  },
  {
    "id": "storage-compact-params",
    "ctx": [
      "storage-compact"
    ],
    "title": "CompactParams, tune, ReadSize, ArraySpec combination, spec flags",
    "files": [
      "jix/src/storage/params.rs:1-1317",
      "jix/src/util/mod.rs:410-528",
      "jix/src/util/mod.rs:659-667"
    ],
    "consult": [
      "jix/src/codec/mod.rs",
      "jix/src/lib.rs",
      "jix/src/array/compact.rs",
      "jix/src/archive/array.rs",
      "jix/src/storage/compact/construct.rs",
      "jix/src/ops/shape_ops",
      "jix/src/ops/reduction/common.rs",
      "jix/src/util/permutation.rs"
    ],
    "focus": [
      "[changed #132] tune (params.rs:410-529): block_size is now always L1 unless set and the read floor comes from default_for_block_size(max(block_size, block_bytes)); check 32-bit caps, b == 0 or b > max(s,1) for zero-length dims, and overflow in scale_block_shape's unchecked volume product (538) / the division at 565.",
      "[new #132] ArraySpecOwned::new_uncompressed (773-792) skips tune: do Plain / Scalar specs still satisfy every invariant into_spec asserts (615-628) and that later compactions rely on?",
      "[changed #131] inherit_unset_from_spec (356-386) inherits codec params with dim-naming filters (Delta, DimPermute): which spec-building ops change ndim or dim meaning without update_filters_on_shape_op, so that compaction later fails or encodes along the wrong dim?",
      "[changed #131] DimPermutation for read_shape_scale_order / read_layout_order (862-869, 1042-1049, 1085-1112): ties, the from_dims unwrap, NaN element costs reaching partial_cmp().unwrap() at 1104.",
      "[changed #134] flags (1144-1316): PullSinglePass bit value, MAY_LOCK moved to bit 4, and monotonicity of fused / forwarded / pulled_view / pulled_copy / pushed given the new variant between SinglePass and Tiled.",
      "scale_read_shape (util/mod.rs:467-528): unchecked u64 volume products, hard_max_nitems vs min_nitems, and the snap step when max_shape != array_shape."
    ]
  },
  {
    "id": "codec-archive-codec-pipeline",
    "ctx": [
      "codec-archive",
      "storage-compact"
    ],
    "title": "Encoder / Decoder, filter layouts, zstd plane split, DimPermute",
    "files": [
      "jix/src/codec/mod.rs:1-396",
      "jix/src/codec/filter.rs:1-221",
      "jix/src/codec/dim_permute.rs:1-70"
    ],
    "consult": [
      "jix/src/context.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/util/buf.rs",
      "jix/src/util/mod.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/util/permutation.rs",
      "jix/src/storage/compact/construct.rs",
      "jix/src/storage/compact/read.rs",
      "jix/src/storage/compact/write.rs",
      "jix/src/array/compact.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix/src/ops/shape_ops/reshape.rs",
      "jix/src/ops/shape_ops/stack.rs",
      "jix/src/ops/shape_ops/permute_dims.rs"
    ],
    "focus": [
      "(NEW #131) Encoder::new plane count per last filter (mod.rs:152-170) and compress_planes (:256-295): does data.len() / n_planes always divide exactly (pledged size), is n_planes * compress_bound(len / n) always enough for one frame with n flushes, and is the cached CCtx equal to a fresh one after a split encode and after the SessionOnly reset on error?",
      "(NEW #131) compute_filters_input_layout / FiltersLayoutOwned::get (filter.rs:129-220): can any filter see a layout whose byte count differs from its buffer, and are layouts recomputed wherever the filters or the block shape change (construct.rs:247-250, read.rs:123, write.rs:79, array/compact.rs:212)?",
      "(NEW #131) DimPermute encode/decode (dim_permute.rs:8-69) as exact inverses for non-involutive permutations, after a ByteShuffle (u8, ndim + 1), and for a 0-dim block.",
      "(NEW #131) update_filters_on_shape_op (mod.rs:120-125): which ops change ndim or dim meaning without resetting an inherited filter chain that then fails at compact() / write_to (e.g. a non-last ByteShuffle reaching 8 dims)?",
      "(NEW #131) filters2unsafecopy / UnsafeCopy (filter.rs:63-71, util/mod.rs:582-617) with the needs_drop const assert commented out: sound today, and is every clone path a bitwise copy of a drop-free value?",
      "What does dst (possibly the caller's out buffer, read.rs:126-137) hold after each decode error, and is Decoder parity right for 1..4 filters (only a debug_assert at mod.rs:363)?",
      "Pool tmps in Encoder::encode / Decoder::decode with the nested BitShuffle pool use: returned twice, returned while borrowed, or read uninitialized?"
    ]
  },
  {
    "id": "codec-archive-filter-kernels",
    "ctx": [
      "codec-archive"
    ],
    "title": "SIMD filter kernels: Delta, byte shuffle, bit shuffle",
    "files": [
      "jix/src/codec/delta.rs:1-409",
      "jix/src/codec/byte_shuffle.rs:1-225",
      "jix/src/codec/bit_shuffle.rs:1-359"
    ],
    "consult": [
      "jix/src/codec/filter.rs",
      "jix/src/codec/mod.rs",
      "jix/src/scalar/simd.rs",
      "jix/schema/proto/jix/v1/codec.proto"
    ],
    "focus": [
      "(NEW #135) Does each of the four Delta decode paths (delta.rs:139-200: within-blocks, two columns, row by row, scalar) invert encode_simd for W = 1/2/4/8 bytes, lags from one word to > 128 bytes, len == 1, inner == 1 and chunks around 16/32/64/128 bytes?",
      "(NEW #135) decode_within_blocks (delta.rs:311-359): enough shift steps per W (:343-352) for 16 / lag terms, the carry index 16 - lag + i % lag (:325) when lag does not divide 16, and the reliance on swizzle index 0x80 giving 0 on every level that emulates_swizzles (scalar/simd.rs:392-398) lets through (fearless_simd 1.4.0 Fallback uses index % 16).",
      "(NEW #135) sum_two_columns (delta.rs:270-290): overlap of the first and last vector of a row and the width <= lag <= 2*width invariant for each WIDTH; encode_simd (:54-74) cross-chunk differences overwritten by the first-row copies.",
      "(NEW) Is every dst byte written? Delta has no assert that src.len() == prod(shape) * itemsize (unlike dim_permute.rs:63), so chunks_exact would silently skip a remainder and leave uninit pool bytes; can any caller pass such a length? Can decode_tail's assert or step_by(0) panic on a valid block?",
      "(NEW #131) Delta on odd itemsizes (3, 16, struct and inner-shape dtypes) uses bytes without carry: lossless, and matches the codec.proto description written to archives?",
      "SIMD byte-shuffle index math for lanes 16/32/64 x itemsize 2/4/8/16 in both interleave/deinterleave branches, and the scalar tail start at n_elements_done.",
      "Bit-shuffle inverse for odd typesize and n % 8 != 0, including n < 8 with a zero-size tmp."
    ]
  },
  {
    "id": "codec-archive-archive-io",
    "ctx": [
      "codec-archive"
    ],
    "title": "Archive reader/writer, block table (de)serialization, validation modes",
    "files": [
      "jix/src/archive/common.rs:1-308",
      "jix/src/archive/block.rs:1-559",
      "jix/src/archive/version.rs:1-46",
      "jix/src/archive/mod.rs:1-31"
    ],
    "consult": [
      "jix/src/storage/compact/mod.rs",
      "jix/src/storage/compact/construct.rs",
      "jix/src/storage/compact/read.rs",
      "jix/src/util/mod.rs",
      "jix/src/util/permutation.rs",
      "jix/schema/proto/jix/v1/block.proto",
      "jix/schema/proto/jix/v1/codec.proto",
      "jix-py/src/archive.rs",
      "jix-py/src/pickle.rs"
    ],
    "focus": [
      "(NEW #131) Filter and split_byte_planes (de)serialization (block.rs:145-163 write, :298-361 read): is every malformed Delta (kind, dim) or Rearrange (split/merge fields, bad or empty permute) a clean error, does filter_map(Result::transpose) with the dropped empty permute keep the count check meaningful, and does every variant round-trip exactly?",
      "(CHANGED #132) K206 Strict length-sum check (block.rs:428-437), K189 isize::MAX + try_reserve_exact chunked reads (:484-505) and K222 position checks (writer :176-186, reader common.rs:120-128): complete, and do they introduce any new panic (e.g. finalize's block_data_offset + block_data_total_len at block.rs:260)?",
      "ArchiveReader::new seek arithmetic and available (start > end, BufReader read-ahead, Python readers whose seek/tell return odd values, jix-py/src/archive.rs:338-416).",
      "Section bounds for a caller len and for the mapping; Mmap pointer, length (size as usize before the bounds check on 32-bit) and lifetime.",
      "Strict vs Minimal: which later operations (to_owned, Compact::clone, write_content copy, pickle) trust per-block lengths, and what does a Minimal file with overlapping blocks cost?",
      "Writer bookkeeping: unwritten / duplicate block indices, len as u32, base offsets, the append-mode check."
    ]
  },
  {
    "id": "codec-archive-array-format-dtype",
    "ctx": [
      "codec-archive"
    ],
    "title": "Array-level read/write entry points, header validation, dtype protobuf conversions",
    "files": [
      "jix/src/archive/array.rs:1-540",
      "jix/src/archive/schema/conversions.rs:1-181",
      "jix/src/archive/schema/mod.rs:1-8"
    ],
    "consult": [
      "jix/src/dtype.rs",
      "jix/src/storage/compact/construct.rs",
      "jix/src/storage/params.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/storage/lock.rs",
      "jix/src/codec/filter.rs",
      "jix/src/ops/shape_ops/slice.rs",
      "jix/src/ops/shape_ops/roll.rs",
      "jix/src/ops/shape_ops/flip.rs",
      "jix-py/src/pickle.rs"
    ],
    "focus": [
      "(NEW #131) A file whose filter chain does not fit its block shape (Delta dim >= ndim, permute of the wrong ndim, non-last ByteShuffle on 8 dims): always a clean error from CompactBase::new (InvalidArgument), never a panic in a later read, compaction or mutation?",
      "(CHANGED #131) write_to_file (array.rs:280-292) dropped std::path::absolute: can the cleanup remove_file unlink the wrong file after a cwd change, and is impl AsRef<Path> handled consistently?",
      "write_to via downcast_variant_ref (array.rs:358-403): lock held across user writes; header shape vs the variant's block geometry; is every forwarding wrapper a true identity?",
      "Can tune in CompactBase::new reject or alter a block shape or codec params that read_body accepted (array.rs:433-538)?",
      "Header validation arithmetic (padded nitems, block product, nblocks) and the order of checks vs section allocation.",
      "Struct dtypes via from_proto / new_struct / check_fields / set_shape: zero-size fields, unaligned wide fields, nesting exactly 32, alignment up to 32768; to_proto / from_proto round trip."
    ]
  },
  {
    "id": "storage-plain-construct-read",
    "ctx": [
      "storage-plain"
    ],
    "title": "Plain owners, constructors (incl. the new overlap check) and the read path",
    "files": [
      "jix/src/storage/plain/mod.rs:1-124",
      "jix/src/storage/plain/data.rs:1-148",
      "jix/src/storage/plain/construct.rs:1-440",
      "jix/src/storage/plain/read.rs:1-86"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/storage/index.rs",
      "jix/src/storage/params.rs",
      "jix/src/error/mod.rs",
      "jix/src/util/mod.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/util/permutation.rs",
      "jix/src/element_type.rs",
      "jix/src/storage/scalar.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/array/read.rs",
      "jix-py/src/ops/common/operand.rs",
      "jix-py/src/array.rs",
      "jix-py/src/pickle.rs"
    ],
    "focus": [
      "NEW check_no_overlap (construct.rs:150-174): is passing it sufficient for element disjointness under every tie / len-1 / saturation / 32-bit case? It trusts spec.read_layout_order() to be the stride order new() just built; is the allocation freed exactly once when it fails inside plain_owned?",
      "NEW reworded PlainBase::new Safety (construct.rs:44-58: elements instead of the span, no overlap for PlainDataMut owners, not checked by new itself): does every internal caller (plain_ndarray, to_plain, Scalar::downcast_variant_ref, jix-py plain_from_numpy) meet it?",
      "NEW safe plain_ndarray_ref_mut / plain_ndarray_view_mut (construct.rs:350-380): as_mut_ptr ordering for ArcArray / CowArray, empty, transposed and sliced views; does anything in Plain still touch bytes between elements, which would make these safe constructors unsound?",
      "NEW read.rs:30-44 from_ptr instead of a span slice: in-bounds add with len-1 dims carrying arbitrary strides, 0 strides, 0-d; pull vs push agree; the push extent is no longer checked by check_out_buf.",
      "data.rs owners: from_vec layout (capacity, ZST, zero capacity), alloc size 0 / Layout rounding, Drop, into_raw_parts, unconditional Send/Sync, safe markers paired with the unsafe new.",
      "NEW ArraySpecOwned::new_uncompressed + DimPermutation::from_dims(..).unwrap() (construct.rs:95-136): can any accepted input panic or produce a non-permutation?",
      "downcast_variant_ref for every owner (read.rs:65-69) and its jix-py consumers; NEW jix-py setitem inner-shape path (jix-py/src/array.rs:960-982) building a Plain over numpy.broadcast_to output with the target jix dtype: do itemsize and inner shape agree with the NumPy base dtype?"
    ]
  },
  {
    "id": "storage-plain-methods-write",
    "ctx": [
      "storage-plain"
    ],
    "title": "Plain accessors, ndarray views, Clone and the in-place write path",
    "files": [
      "jix/src/storage/plain/methods.rs:1-589",
      "jix/src/storage/plain/write.rs:1-49"
    ],
    "consult": [
      "jix/src/storage/plain/construct.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/storage/ptr.rs",
      "jix/src/storage/buf.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/util/mod.rs",
      "jix/src/array/write.rs",
      "jix/src/array/read.rs",
      "jix/src/storage/lock.rs",
      "jix/src/storage/any/mod.rs",
      "jix-py/src/array.rs"
    ],
    "focus": [
      "NEW write.rs:27-34 from_ptr_mut instead of a span slice: do offsets agree with read.rs, and are non-aliasing destination strides established for every way a PlainDataMut storage can be built (check_no_overlap only runs in plain_owned / plain_ndarray_ptr_mut)?",
      "write_data_fn: can the pulled source alias self (Arc<StorageRwLock>, Scalar views, the jix-py setitem fast path with a NumPy value)? slot.expect panic (:25); no check_region_size before the whole-region pull; does a failed read really leave the data unchanged?",
      "NEW as_ndarray (len-1 strides -> 0, methods.rs:464-478) and as_ndarray_mut without its overlap walk (:501-520): every ndarray from_shape_ptr precondition (non-negative isize strides, max offset, no aliasing for ViewMut, alignment by Rust align vs dtype align, empty arrays).",
      "is_standard_layout / is_contiguous vs as_data_bytes(_mut) / as_data_slice(_mut): any input where a slice covers a non-element byte (0-d, len-1 dims, inner-shape dtypes, 32-bit nitems * itemsize wrap)?",
      "Clone: deep for Plain via to_plain + expect (methods.rs:570-575) - can a Plain built by the checked constructors still make to_plain fail and panic? Shallow for PlainView; no Clone for PlainViewMut.",
      "plain_view / plain_view_mut and the pointer forwarders (methods.rs:40-134): can safe code get a writer and a reader, or two writers, over the same bytes (Box, &mut, Rc/Arc, StorageRwLock, any/)?",
      "TypeDyn arrays: as_data_bytes_mut writes arbitrary bytes (sound only because every Dtyped bit pattern is valid and no Dtyped type has padding); element_type_change dtype checks."
    ]
  },
  {
    "id": "pipeline-driver",
    "ctx": [
      "pipeline"
    ],
    "title": "Fused loop driver: staging, buffer return, inner loops and lane math",
    "files": [
      "jix/src/ops/elementwise/pipeline.rs:1-747"
    ],
    "consult": [
      "jix/src/util/nd_iter_unordered.rs",
      "jix/src/util/nd_iter_unordered_dyn.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/util/buf.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/util/mod.rs",
      "jix/src/storage/buf.rs",
      "jix/src/storage/index.rs",
      "jix/src/error/mod.rs",
      "jix/src/context.rs"
    ],
    "focus": [
      "[new #132] is_wide_broadcast (pipeline.rs:481-511): are the CONTIGUOUS flags exact for every staged/unstaged mix, and does the REQUIRE_ALIGNED rule (:488-490) still stage wide 0-stride inputs at chunk_len_max copies?",
      "[new #133] zero-sized PtrMutNoalias dst (:284, :416) and PtrNoalias/PtrMutNoalias in fill_from/write_to (:561, :586): is no byte written through them read through another pointer while the callee runs? Is the Buffer cursor re-derived via a fresh as_mut_slice() per chunk (:276, :408) sound under Tree Borrows?",
      "Staging and operand buffers go back to the pool at :309-314 / :441-446: is anything read afterwards (dangling base_ptr), and do the Err/panic paths avoid leaks and double frees?",
      "Can InnerLoopFlags mark an operand contiguous while its cursor stride != itemsize (all-size-1 NdIter, staged output), which would make OperandTyped::read_bulk read [T;N] out of bounds?",
      "Staging::fill_from cache invariant (:542-573, stride 0 -> usize::MAX) and staging sizes vs chunk_len",
      "Static vs dyn driver parity (:198-317 vs :320-449) and the release-mode operand count (:134-139)",
      "Lane-count const math (:696-714) and the read_bulk::<1> tail loop (:648-659)",
      "Status accumulation per chunk and into_result placement (:293, :316, :448)"
    ]
  },
  {
    "id": "pipeline-nodes",
    "ctx": [
      "pipeline"
    ],
    "title": "Operands, output layout, Op1/Op2 builders and the scalar-op storages",
    "files": [
      "jix/src/ops/elementwise/pipeline.rs:749-1027",
      "jix/src/ops/elementwise/op1.rs:1-291",
      "jix/src/ops/elementwise/op2.rs:1-365",
      "jix/src/ops/elementwise/op2_scalar.rs:1-245",
      "jix/src/ops/elementwise/mod.rs:1-71"
    ],
    "consult": [
      "jix/src/storage/core_trait.rs",
      "jix/src/storage/scalar.rs",
      "jix/src/storage/buf.rs",
      "jix/src/context.rs",
      "jix/src/storage/params.rs",
      "jix/src/storage/mod.rs",
      "jix/src/storage/lock.rs",
      "jix/src/ops/elementwise/cmp.rs",
      "jix/src/ops/elementwise/select.rs",
      "jix/src/ops/elementwise/min_max.rs",
      "jix/src/ops/elementwise/arith.rs",
      "jix/src/ops/elementwise/div_rem.rs",
      "jix/src/ops/reduction/common.rs",
      "jix/src/dtype.rs"
    ],
    "focus": [
      "[new #132] Wide-scalar fallback (op2_scalar.rs:52-54, :77-79, :84-86): Lhs/Rhs argument order, status ORing, and is a 256 B per-element cap enough when [T2; N] reaches 512 lanes (128 KiB, debug builds)?",
      "[changed #133] Operand::new_input/new_output (pipeline.rs:775-791) with strides_arr and Buffer-derived pointers, and check_out_buf_impl with no length check (storage/buf.rs:494-536): is base_ptr provenance valid after make_readonly plus the move into the Cell?",
      "[new #134] Do Op1/Op2/scalar ops/swapped cmp propagate may_lock and list every input in info(), so that lock_tree (storage/lock.rs:416-427) reaches every locked leaf?",
      "ScalarKernel Lhs vs Rhs order for Sub/Div/RemainderTrunc, and the per-type scalar-op-array impls (op2_scalar.rs:129-175)",
      "Op1/Op2/reduction non-generic new_impl: specs, flags, cache ids and checks, incl. the swapped-operand Op2 (op2.rs:42-86, cmp.rs:348-430)",
      "pick_output_layout (pipeline.rs:929-985) fits nitems*itemsize and agrees with the driver's collapse rule; read-only marking after success (:116-118)",
      "N_OPERANDS / MAX_ITEMSIZE / operands() consistency per node and check_dtype before every transmute_copy (op1.rs:96/:133-135, op2.rs:141/:184-186)"
    ]
  },
  {
    "id": "pipeline-plumbing",
    "ctx": [
      "pipeline"
    ],
    "title": "MapMultiple, IntoType, DimsArg and the ops module",
    "files": [
      "jix/src/ops/elementwise/map.rs:1-432",
      "jix/src/ops/into_type.rs:1-190",
      "jix/src/ops/dims_arg.rs:1-143",
      "jix/src/ops/mod.rs:1-153"
    ],
    "consult": [
      "jix/src/util/arr_sequence.rs",
      "jix/src/storage/mod.rs",
      "jix/src/storage/ptr.rs",
      "jix/src/storage/params.rs",
      "jix/src/storage/lock.rs",
      "jix/src/storage/info.rs",
      "jix/src/element_type.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix/src/ops/reduction/common.rs"
    ],
    "focus": [
      "[new #134] IntoType/Map/MapMultiple do not override lock: do spec().may_lock and info() deps (into_type.rs:120-125, map.rs:388-393) let lock_tree reach every locked leaf, incl. Vec/slice sequences?",
      "MapMultiple spec combination and with_may_locks_any_specs (map.rs:251-271) compared with Op2's",
      "Vec/slice scratch via UnsafeCell and the drop-before-next-call contract of read_bulk_as_iter (arr_sequence.rs:132-139, :433-466); fixed-sequence MAX_ITEMSIZE (:221, :320)",
      "IntoType STATIC_DTYPE checks (into_type.rs:52-60, :115-137): is the inner dtype always checked before a typed pipeline is built, incl. element_type_change?",
      "DimsArg::get out-of-range behavior per impl (dims_arg.rs:44, :115, :133) and validation in each consumer",
      "Errors vs panics on degenerate inputs: zero arrays, mismatched shapes, zero-itemsize output (map.rs:240-250)"
    ]
  },
  {
    "id": "pipeline-simd",
    "ctx": [
      "pipeline"
    ],
    "title": "Scalar trait macros and SIMD helpers",
    "files": [
      "jix/src/scalar/simd.rs:1-398",
      "jix/src/scalar/traits_util.rs:1-348",
      "jix/src/scalar/mod.rs:1-30",
      "jix/src/scalar/bool.rs:1-101"
    ],
    "consult": [
      "jix/src/ops/elementwise/op1.rs",
      "jix/src/ops/elementwise/op2.rs",
      "jix/src/ops/elementwise/rounding.rs",
      "jix/src/ops/elementwise/cmp.rs",
      "jix/src/codec/delta.rs",
      "jix/src/util/test_util.rs",
      "~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/fearless_simd-1.4.0/src/generated"
    ],
    "focus": [
      "[new #135] emulates_swizzles (simd.rs:388-398) vs each level's swizzle_dyn_within_blocks in fearless_simd 1.4 (index 0x80 zeroed vs taken mod 16), incl. x86/aarch64 Fallback and wasm",
      "[changed #135] fearless_simd 1.3 -> 1.4 semantics the scalar traits rely on, per level: round ties-away (+-0.5, |x| >= 2^23), floor/ceil, min/max NaN, narrow order, Avx512 64-lane u8s",
      "float_op1! simd = |x| expr inherent-method shadowing, f16 via f32, SSE2 f64 floor/ceil (rounding.rs:37-56) vs std",
      "mask8s_from_mask (simd.rs:97-139) and the AVX2-only map_masks_to_bools (:326-361): lane order per element width",
      "map_vectors_different_width (:163-207) chunk arithmetic and its N % chunk fallback",
      "N % lanes scalar fallback vs the SIMD body in map_vectors*/map_vectors2_status (:142-273): bit-for-bit and status agreement",
      "Macro arm selection in impl_scalar_op1!/impl_scalar_op2! and dispatch_baseline! (:39-67) vs runtime dispatch! coverage",
      "bool8 ops and comparisons normalize non-0/1 bytes (bool.rs:44-101)"
    ]
  },
  {
    "id": "storage-mutation-compact-write",
    "ctx": [
      "storage-mutation",
      "storage-compact",
      "codec-archive"
    ],
    "title": "Compact decode-modify-encode write, block table, filters",
    "files": [
      "jix/src/storage/compact/write.rs:1-329",
      "jix/src/storage/compact/mod.rs:70-140",
      "jix/src/storage/compact/mod.rs:480-575",
      "jix/src/storage/compact/construct.rs:75-115",
      "jix/src/storage/compact/construct.rs:215-300",
      "jix/src/storage/compact/read.rs:295-355",
      "jix/src/codec/mod.rs:120-400",
      "jix/src/codec/filter.rs:125-222"
    ],
    "consult": [
      "jix/src/util/mod.rs",
      "jix/src/util/iter/nd.rs",
      "jix/src/storage/buf.rs",
      "jix/src/context.rs",
      "jix/src/storage/params.rs",
      "jix/src/archive/block.rs"
    ],
    "focus": [
      "NEW #131: is filters_input_layout computed from own_spec.block_shape() consistent with the encoder/decoder for edge, full and in-place blocks, with more than one filter, Delta, DimPermute and split_byte_planes (encode_bound / compressed_buf sizes)?",
      "NEW #130: compared with 24f9902 storage/compact.rs:852-1130 (and the BlockTable helpers from storage/block.rs), is any check lost, reordered or changed in visibility beyond the #131/#132 edits?",
      "NEW #132: is every MaybeUninit<NewLoc> written before the assume_init reads at commit, and is the isize::MAX / block_len chunk cap correct on 32-bit (plus the unchecked nblocks * size_of::<NewLoc>())?",
      "On every Err and on panic, are blocks_loc untouched and block_data truncated back; and what does shrink_data after the commit (K205, still open) leave behind?",
      "Chunk seeding from a foreign source block shape (debug_assert only), 32-bit casts and compressed.len() as u32 in append_block_data",
      "cache_id kept across writes vs cache scopes, and the source closure sharing the Context (pool, decoder, compressor) with buffers held across the call"
    ]
  },
  {
    "id": "storage-mutation-lock-scope",
    "ctx": [
      "storage-mutation",
      "array-frontend",
      "storage-core"
    ],
    "title": "StorageRwLock, lock scopes, guards, pointer forwarders, StorageAnyMut",
    "files": [
      "jix/src/storage/lock.rs:1-477",
      "jix/src/storage/ptr.rs:1-170",
      "jix/src/storage/core_trait.rs:137-160",
      "jix/src/storage/core_trait.rs:196-243",
      "jix/src/storage/core_trait.rs:282-333",
      "jix/src/context.rs:60-125",
      "jix/src/context.rs:205-220",
      "jix/src/context.rs:300-420",
      "jix/src/array/read.rs:460-530",
      "jix/src/array/read.rs:625-662",
      "jix/src/array/compact.rs:170-190",
      "jix/src/storage/any/mutable.rs:1-160"
    ],
    "consult": [
      "jix/src/storage/info.rs",
      "jix/src/storage/mod.rs",
      "jix/src/storage/params.rs",
      "jix/src/storage/any/immutable.rs",
      "jix/src/storage/any/repr.rs",
      "jix/src/archive/array.rs",
      "jix-py/src/misc.rs"
    ],
    "focus": [
      "NEW #134: can read locks held in tree DFS order (lock_tree) plus the assign_array source scope taken before the target write lock form a deadlock cycle with writers (writer-preferring std RwLock) that did not exist before #134?",
      "NEW #134: needs_lock_scope treats a non-empty map as an open outer scope and LockScope::drop clears the whole map: any nested-scope, user-context or early-release case where a guard is dropped while its &S is still used, or a lock is skipped?",
      "NEW #134: is the erased *const S stored under a lock id always the same S instance (element_type_change, StorageAny wrappers, into_any_mut) and never used past the scope's borrow?",
      "NEW #134: LockToken visit set (fat-pointer identity, ZST storages), release of all guards on an error mid-lock, and the unsafe impl Send for LockedArraysMap vs Context being Send",
      "NEW #132: with the same-thread detection removed, which public paths now re-lock on one thread (map closures, Write impls in write_to, info()/variant guards held across another read)?",
      "Which storages read a storage that their info().dependencies() omits, or wrap one without forwarding lock() (impl_array_storage_forward! does not), so it is neither locked for the read nor seen by shares_storage?",
      "StorageGuard / StorageVariantRef drop order and chain nesting, poison handling (InternalError, info without deps), StorageAnyMut Send/Sync and TypeId downcast"
    ]
  },
  {
    "id": "storage-mutation-write-api-plain-py",
    "ctx": [
      "storage-mutation",
      "storage-plain",
      "py-core"
    ],
    "title": "Array write entry points, Plain write, Python __setitem__ and writes under locks",
    "files": [
      "jix/src/array/write.rs:1-255",
      "jix/src/storage/plain/write.rs:1-49",
      "jix/src/storage/plain/construct.rs:147-175",
      "jix/src/storage/plain/construct.rs:210-225",
      "jix/src/storage/plain/construct.rs:395-416",
      "jix/src/archive/array.rs:358-398",
      "jix-py/src/array.rs:177-220",
      "jix-py/src/array.rs:357-431",
      "jix-py/src/array.rs:815-835",
      "jix-py/src/array.rs:900-1050",
      "jix-py/src/array.rs:1148-1172",
      "jix-py/src/misc.rs:31-86",
      "jix-py/src/archive.rs:258-336",
      "jix-py/src/archive.rs:420-515",
      "jix-py/src/pickle.rs:20-66"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/error/mod.rs",
      "jix/src/storage/plain/data.rs",
      "jix-py/src/ops/elementwise/casting.rs",
      "jix-py/src/ops/common/broadcast.rs",
      "jix-py/src/ops/common/operand.rs",
      "jix-py/src/ops/shape_ops.rs",
      "jix/src/dtype.rs",
      "jix-py/python/tests/test_mutable.py"
    ],
    "focus": [
      "NEW #133: plain write via StridedBuf::from_ptr_mut(self.data.as_ptr().add(offset)) - pointer provenance for owned vs view-mut data, and are the no-alias (check_no_overlap) and copy_from no-overlap preconditions met for every pulled source?",
      "NEW #132: assign_ndarray_ptr without check_region_size and assign_array taking read params from the target spec - any offset overflow or wrong context?",
      "NEW #134: the inner-shape __setitem__ path (broadcast_to shape when the value has fewer dims than the inner shape, ascontiguousarray, plain_from_numpy folding) and alignment-only struct casts vs assign_array's strict dtype == and the untyped fast path",
      "NEW #134: write_array / write_to / pickle under the new lock scopes - is the GIL never held while waiting, and which Python callbacks (PyWriter write/seek/tell) run under read locks of the source tree?",
      "Is shares_storage_impl complete for every way a value can read the target (info deps, StorageAny wrappers, readonly views, casts)?",
      "Fast path vs slow path in __setitem__: same broadcast, dropped-dim and dtype semantics?"
    ]
  },
  {
    "id": "elementwise-ops-div-rem-scalar",
    "ctx": [
      "elementwise-ops"
    ],
    "title": "Division/remainder kernels and the scalar-operand engine (op2_scalar)",
    "files": [
      "jix/src/ops/elementwise/div_rem.rs:1-881",
      "jix/src/ops/elementwise/op2_scalar.rs:1-245"
    ],
    "consult": [
      "jix/src/ops/elementwise/op1.rs",
      "jix/src/ops/elementwise/op2.rs",
      "jix/src/scalar/traits_util.rs",
      "jix/src/scalar/simd.rs",
      "jix/src/error/mod.rs:448-543",
      "jix/src/ops/elementwise/pipeline.rs:25-62",
      "jix/src/ops/elementwise/pipeline.rs:601-731",
      "jix-py/src/ops/elementwise/div_rem.rs"
    ],
    "focus": [
      "[new #132] Does the >256-byte scalar fallback (op2_scalar.rs:52-54, 77-79) give exactly the same values and ArithmeticStatus as the bulk path for every scalar op, Rhs and Lhs?",
      "[new #132] Is SIMD_MAX_ITEMSIZE = 256 (op2_scalar.rs:84-86) enough to prevent stack overflow when several ScalarKernels are fused in one pipeline at 512 lanes (AVX-512 u8), especially in debug builds, given MAX_ITEMSIZE (op1.rs:113) still ignores the scalar?",
      "Do DivScalar / RemainderTruncScalar (Lhs and Rhs) match Div / RemainderTrunc in values and errors, for bulk and N=1 tail runs (a/0, c/a with a==0, MIN/-1)?",
      "Is MIN / -1 the only non-zero None in int_quotient/int_remainder (div_rem.rs:295-328), and does int_error_barrier keep small types from being miscompiled?",
      "Do div_rem_trunc and div_rem_trunc_v (div_rem.rs:398-498) agree bit for bit on +-0, +-inf, NaN, subnormals and overflow on every SIMD level, given fs13's SSE2 trunc emulation?",
      "Past EXACT_LIMIT (div_rem.rs:579-590), are fmod remainders (rem_trunc) and residual quotients (div_floor/div_euclid) consistent with each other and with the scalar path, including f16?"
    ]
  },
  {
    "id": "elementwise-ops-arith-unary-rounding",
    "ctx": [
      "elementwise-ops"
    ],
    "title": "Arithmetic, Pow, Sign/Abs, rounding, exp/log and trig kernels",
    "files": [
      "jix/src/ops/elementwise/arith.rs:1-736",
      "jix/src/ops/elementwise/rounding.rs:1-155",
      "jix/src/ops/elementwise/exp_log.rs:1-204",
      "jix/src/ops/elementwise/trig.rs:1-251"
    ],
    "consult": [
      "jix/src/ops/elementwise/op1.rs",
      "jix/src/ops/elementwise/op2.rs",
      "jix/src/ops/elementwise/op2_scalar.rs",
      "jix/src/scalar/traits_util.rs",
      "jix/src/scalar/simd.rs:383-387",
      "fearless_simd 1.3.0 src/generated/sse2.rs"
    ],
    "focus": [
      "[changed, no logic] After the rounding.rs:7-8 import split (#132), do the simd closures at rounding.rs:16 and 24 still resolve to the local f64-on-SSE2 fix-up functions rather than SimdFloat::floor/ceil?",
      "Do fs13's f32 SSE2 floor/ceil/trunc emulations match the scalar functions at 2^23, 2^31, -0.0, NaN and sNaN (Floor/Ceil/Round SIMD vs N=1 tail)?",
      "Are Add/Sub/MulScalar operand orders right for every type, including f16 (computed in f32, native on aarch64+fp16) and Complex Mul?",
      "Pow (arith.rs:310-393): are the int x signed fallbacks, the i64 exponent > u32::MAX square-and-multiply loop, and the float arms (0, 1, 2, i32 in f64) consistent with powf for NaN, inf and -0?",
      "Do SIMD Abs/Neg/Square wrap at MIN exactly like the scalar wrapping_* functions, and is Sign correct for f16, NaN and -0?"
    ]
  },
  {
    "id": "elementwise-ops-cmp-minmax-classify",
    "ctx": [
      "elementwise-ops"
    ],
    "title": "Comparisons, ApproxEq, Maximum/Minimum/Clamp and float classification",
    "files": [
      "jix/src/ops/elementwise/cmp.rs:1-732",
      "jix/src/ops/elementwise/min_max.rs:1-395",
      "jix/src/ops/elementwise/float_special.rs:1-168"
    ],
    "consult": [
      "jix/src/ops/elementwise/op2.rs",
      "jix/src/scalar/simd.rs:276-360",
      "jix/src/scalar/bool.rs",
      "jix/src/context.rs:308-400",
      "jix/src/storage/params.rs:1138-1315",
      "jix/src/storage/lock.rs:349-427"
    ],
    "focus": [
      "[changed #131, tests] Does the swapped Greater/GreaterEqual storage (cmp.rs:348-492, spec from the original b at 415-421) still report the caller's read params and DimPermutation layout order (test cmp.rs:951-990)?",
      "[#134] Do Clamp's info() (min_max.rs:368) and the swapped comparison's info() (cmp.rs:425) list every input, and do their specs OR may_lock over all inputs, so lock_tree locks everything?",
      "ApproxEq (cmp.rs:208-275): is the overflow branch (abs_small <= abs_large*(rtol-1)) right for rtol in (1, 2] and > 2, for f16, and for Complex with per-component &&?",
      "Are the mixed u64 x i64 / i64 x u64 comparison formulas (cmp.rs:97-98, 140, 156) correct at the boundaries (0, i64::MAX, u64::MAX, i64::MIN)?",
      "Do Maximum/Minimum SIMD and scalar agree on NaN canonicalization (min_max.rs:36-49), and is a non-canonical bool8 operand passed through safely?",
      "Is the AVX2-only bool mask narrowing (simd.rs:69-139, 326-360) correct for every comparison type and lane count?"
    ]
  },
  {
    "id": "elementwise-ops-bitwise-cast",
    "ctx": [
      "elementwise-ops"
    ],
    "title": "Bitwise ops, shifts/rotates, bit counting and casts",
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
      "fearless_simd 1.3.0 (narrow/widen/to_int_precise/to_float)",
      "jix-py/src/ops/elementwise/casting.rs:50-175",
      "jix/src/dtype.rs:917-962"
    ],
    "focus": [
      "[new #134] jix-py cast_impl / cast_safe now wrap is_equivalent dtypes in a Transmute (casting.rs:62-63, 158-159, 171): can a cast between struct dtypes that differ only in nested alignment reach a typed reader that trusts the larger alignment (REQUIRE_ALIGNED targets)?",
      "[new #132] Do BitAnd/Or/XorScalar with a wide user scalar (> 256 bytes) take the per-element fallback correctly?",
      "Are the Shr SIMD casts (bitwise.rs:106-121: i32 count clamp to 31, u32 select 0 for >= 32) right for every signedness pair, and does shift_count (172-193) match for negative counts?",
      "Is CountZeros i32 SIMD (bit_count.rs:30, cast_unsigned) bit-identical to the scalar count?",
      "Do the cast step chains (cast.rs:195-282) and only_on gates give the same result as Rust `as` at mid-range values (200.0 to u8, 40000.0 to u16, -1.0, 2^31, 2^63) on every level, and is the i64/u64 to f32 double-rounding exclusion complete?"
    ]
  },
  {
    "id": "elementwise-ops-select-transmute-subdtype",
    "ctx": [
      "elementwise-ops"
    ],
    "title": "Select, Transmute, SubDtype and Real/Imaginary storages",
    "files": [
      "jix/src/ops/elementwise/select.rs:1-455",
      "jix/src/ops/transmute.rs:1-154",
      "jix/src/ops/sub_dtype.rs:1-211",
      "jix/src/ops/elementwise/complex.rs:1-167"
    ],
    "consult": [
      "jix/src/storage/buf.rs:49-660",
      "jix/src/context.rs:200-400",
      "jix/src/storage/core_trait.rs:100-160",
      "jix/src/storage/index.rs",
      "jix/src/util/nd_iter_unordered.rs",
      "jix/src/util/nd_copy.rs:41-63",
      "jix/src/util/mod.rs:699-812",
      "jix/src/ops/elementwise/pipeline.rs:476-512",
      "jix/src/ops/elementwise/pipeline.rs:845-905",
      "jix/src/dtype.rs:688-1290",
      "jix/src/element_type.rs",
      "jix/src/storage/params.rs:20-41",
      "jix/src/storage/params.rs:1138-1315",
      "jix/src/array/read.rs:529-604",
      "jix/src/storage/lock.rs:340-427"
    ],
    "focus": [
      "[new #132] SubDtype tiled fallback (ops/sub_dtype.rs:115-130): does recursion always terminate (tiles sized at the field itemsize with a scaled ReadSize while :124 re-checks at the parent itemsize, unscaled), can scale() round to 0/1 byte, and can `8 * read_size.nitems(..).1` at :124 overflow?",
      "[new #132] In pull mode the tiled path returns a packed field-size buffer instead of a view: is that fine for every consumer that relied on the ZeroCopy spec, and can the 32-bit path (:117) allocate while the spec claims ZeroCopy (75-80)?",
      "[changed #133] Select read tiling `x.pushed()` (select.rs:97-107): right for every x kind, and is 'cond and y ZeroCopy' still the right condition now that a SubDtype y can tile internally?",
      "[changed #133] Raw-pointer `tmp_buf.add(offset)` and PtrNoalias/PtrMutNoalias::new (ops/sub_dtype.rs:144-151, select.rs:200-202): is every pointer derived from the buffer it accesses so Tree Borrows accepts accesses at parent strides, and can y/cond views alias the pool `out` (cache hits hand out Arc<Buffer> clones)?",
      "[changed #132] SubDtype::new no longer checks the field size: is every struct-dtype constructor (derive, archive decode, jix-py dtype_from_numpy) covered by check_fields' zero-sized-field rejection (dtype.rs:708-712)?",
      "Select calls read_cached (331) before check_out_buf (136) and pulls cond/y before pushing x into out: can the push or a cache eviction (context.rs:352-357) invalidate the live y/cond views?",
      "Can Transmute (transmute.rs:87-95) or SubDtype (ops/sub_dtype.rs:134-139) pull views be under-aligned for the new dtype/field and reach a consumer that forms typed accesses without staging?"
    ]
  },
  {
    "id": "array-frontend-read-paths",
    "ctx": [
      "array-frontend"
    ],
    "title": "Array read entry points, single/tiled split, inline vs out-of-line scopes, to_plain, get/item",
    "files": [
      "jix/src/array/mod.rs:198-408",
      "jix/src/array/read.rs:1-766"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/storage/index.rs",
      "jix/src/error/mod.rs:225-445",
      "jix/src/storage/params.rs:17-100",
      "jix/src/storage/params.rs:1144-1316",
      "jix/src/util/mod.rs:168-182",
      "jix/src/util/mod.rs:467-526",
      "jix/src/util/permutation.rs",
      "jix/src/util/iter/",
      "jix/src/storage/core_trait.rs:60-156",
      "jix/src/storage/lock.rs:338-413",
      "jix/src/ops/sub_dtype.rs:100-150",
      "jix/src/ops/shape_ops/broadcast.rs",
      "jix/src/storage/plain/construct.rs:200-240"
    ],
    "focus": [
      "NEW #134 (c42b5a3): read.rs:482-526 inline vs to_buf_strided_out_of_line, and get :640-648 - is read_data ever run inline when a cache or lock scope was needed (a storage reaching a StorageRwLock whose spec lacks may_lock, a spec snapshot taken before wrapping)? Drop order of ThreadCtx vs _cache_scope / _lock_scope.",
      "NEW #133 PullSinglePass rule (read.rs:482-492): is every storage reporting PullSinglePass (Broadcast pulled_view, forwarded PermuteDims / InsertDim / RemoveDim / Transmute / unstepped Slice / StorageAny) really one temporary no bigger than the region? Memory bound of unsplit huge pulls.",
      "NEW #133 unsafe to_buf_strided_into (:442-458) has no span check and the tiled path uses unchecked view_mut_with_offset (:597): does every in-crate push out (to_ndarray_sub, to_buf_slice, to_plain, tiled pieces, cache hits, assign_array chunks) hold its region? Pieces for unaligned starts, snapped dims, partial last pieces, permuted / padded outs.",
      "NEW pub(crate) storage_read_data_tiled (:529-549) re-entered by SubDtype::read_data with a scaled read size: termination, pull materialize size, no scopes entered.",
      "to_plain (:725-764, K203 fix) strides / nbytes and uninit allocation coverage; to_ndarray_sub layout via DimPermutation::inverse (:197-213); alloc_empty (:373-379).",
      "get / item bounds only via the storage's check_out_buf (cache hits skip it in Compact / Select / reductions); every Index::new_unchecked reached non-empty and in shape."
    ]
  },
  {
    "id": "array-frontend-compaction-write",
    "ctx": [
      "array-frontend"
    ],
    "title": "Compaction chunk loop, ndarray / pointer / closure constructors, mutation entry points",
    "files": [
      "jix/src/array/compact.rs:1-352",
      "jix/src/array/construct.rs:1-304",
      "jix/src/array/write.rs:1-254"
    ],
    "consult": [
      "jix/src/storage/compact/construct.rs",
      "jix/src/storage/compact/mod.rs",
      "jix/src/storage/compact/write.rs",
      "jix/src/storage/plain/write.rs",
      "jix/src/storage/core_trait.rs:158-230",
      "jix/src/storage/params.rs:343-551",
      "jix/src/util/mod.rs:467-526",
      "jix/src/util/nd_copy.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/util/buf.rs",
      "jix/src/codec/mod.rs",
      "jix/src/archive/array.rs:350-400",
      "jix/src/storage/lock.rs:296-427",
      "jix-py/src/archive.rs:258-330",
      "jix-py/src/archive.rs:415-470"
    ],
    "focus": [
      "NEW #132 chunk cap (compact.rs:233-241, hard max isize::MAX / block bytes): is chunk_size <= max_chunk_size always, is the `as usize` at :249 (before check_region_size :250) lossless, is K185 really fixed?",
      "NEW #134 compaction lock scope (compact.rs:183) spans builder.write_compressed_block / finalize, i.e. user Write impls and jix-py's PyWriter calling Python write(): reentrant reads or writes of the same mutable array; assign_array (write.rs:210) takes the source's read locks before the target's write lock - lock order between two threads.",
      "NEW #131 filters_input_layout computed from the target block shape (compact.rs:211-215) vs what the reader computes (storage/compact/construct.rs:248-250).",
      "Pooled chunk / block buffers: stale bytes and struct padding compressed, slices past max_chunk_bytes, buffers leaked on `?`, block_index vs C-order grid so every block is written exactly once, partial blocks zero-padded.",
      "NEW #132 compact_ndarray_with (construct.rs:98-108) no longer pre-tunes: resulting read params; compact_ndarray_ptr / compact_fn_with still tune twice - is tune idempotent on the geometry?",
      "NEW write.rs: target read params for assign_array (K215 fix, :196-208), dropped check_region_size in assign_ndarray_ptr_unchecked (K216 fix), relative sub_idx, unchecked `start * stride` offsets (:131-133), set's stride-0 source.",
      "FnStorage (construct.rs:211-286): NEW raw-pointer write / write_unaligned at out_buf.add(dst_offset), aligned-path condition, offsets relative to begin, panics in f."
    ]
  },
  {
    "id": "array-frontend-context-cache",
    "ctx": [
      "array-frontend",
      "storage-mutation"
    ],
    "title": "Context, thread-local decompressor, read cache, cache ids, lock scopes",
    "files": [
      "jix/src/context.rs:1-475",
      "jix/src/storage/cache_id.rs:1-204",
      "jix/src/storage/lock.rs:217-427"
    ],
    "consult": [
      "jix/src/storage/lock.rs:1-216",
      "jix/src/storage/params.rs:725-792",
      "jix/src/storage/params.rs:935-1040",
      "jix/src/storage/buf.rs:194-208",
      "jix/src/storage/buf.rs:355-441",
      "jix/src/storage/buf.rs:554-632",
      "jix/src/util/buf_pool.rs",
      "jix/src/util/buf.rs",
      "jix/src/codec/mod.rs:225-260",
      "jix/src/codec/mod.rs:355-380",
      "jix/src/storage/compact/read.rs:1-30",
      "jix/src/storage/compact/read.rs:717-1180",
      "jix/src/storage/compact/construct.rs:240-340",
      "jix/src/ops/elementwise/op1.rs",
      "jix/src/ops/elementwise/op2.rs",
      "jix/src/ops/elementwise/map.rs",
      "jix/src/ops/elementwise/select.rs",
      "jix/src/ops/elementwise/min_max.rs",
      "jix/src/ops/reduction/common.rs:225-300",
      "jix/src/ops/shape_ops/broadcast.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix/src/ops/shape_ops/concatenate.rs",
      "jix/src/storage/any/",
      "jix/src/storage/ptr.rs"
    ],
    "focus": [
      "NEW #134 LockScope / LockToken / locked_arrays (lock.rs:217-427, context.rs:70): drop clears ALL guards, nesting prevented only by needs_lock_scope (any guard held), erased guard lifetimes, unsafe impl Send of LockedArraysMap, errors after partial locking, info() of a StorageRwLock during lock_tree re-locking.",
      "Reentrant reads under a lock scope: a closure reading on the same context reuses the outer guards, one using None / get gets a fresh ThreadCtx and read-locks again on the same thread (recursive std RwLock read); thread-local decompressor hand-off (context.rs:143-159, 249-262) under nesting, panics, TLS teardown.",
      "Cache vs mutation: ids of clones (Compact::clone new id vs CompactView / Arc / StorageAny shared), StorageRwLock and ArrayAnyMut spec snapshots carrying inner ids, writes landing during an open scope through per-call locks.",
      "Can a hit (context.rs:342-350, key = id + start + size, no dtype) serve another region, dtype, itemsize or storage? Is every hit that skips check_out_buf (Compact, Select, reductions) preceded by a validated read of that region?",
      "Miss path: into_shared of the NEW util::Buffer variants, pull results turned read-only, eviction and scope exit while views are lent, return_shared refcounts, the re-borrow unwrap at context.rs:389-394 under nested reads.",
      "ArrayCacheIdMap (cache_id.rs:24-181) MaybeUninit invariant on insert / spill / remove / clear_with / Clone / Drop, panics included."
    ]
  },
  {
    "id": "storage-core-stridedbuf",
    "ctx": [
      "storage-core",
      "util-memory"
    ],
    "title": "StridedBuf raw-pointer representation, unsafe constructors/views, copy_from, and the Scalar backend",
    "files": [
      "jix/src/storage/buf.rs:1-460",
      "jix/src/storage/scalar.rs:1-193"
    ],
    "consult": [
      "jix/src/util/buf.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/util/mod.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/context.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/ops/sub_dtype.rs",
      "jix/src/storage/plain/read.rs",
      "jix/src/storage/plain/write.rs",
      "jix/src/storage/plain/construct.rs",
      "jix-py/src/array.rs"
    ],
    "focus": [
      "NEW (#133): StridedBuf holds raw NonNull pointers with no length. For every unsafe constructor and view (from_raw_parts(_mut), from_ptr(_mut), from_slice(_mut), from_pool, from_shared, set_strides, with_offset, view_mut_at/_with_offset/_with_strides), does each caller establish the per-element contract? Is any with_offset/view_mut_at offset past the allocation (NonNull::add is UB, not a panic)?",
      "NEW: the pool arms of data()/data_mut()/data_ptr()/data_ptr_mut() retag a whole-capacity &[u8]/&mut [u8] on every call. Under Tree Borrows, does any path write through a pointer it got before a later retag of the same pool buffer?",
      "NEW: unsafe impl Send/Sync for StridedBuf - can a Borrowed view that is valid only under a lock guard, or a pointer parked in the context, cross threads or outlive that guard?",
      "CHANGED: copy_from now takes src: *const u8 and trusts that both stride sets cover shape. For each caller (Plain push/write, Scalar strided path, OutBuf::set, Broadcast push), are src strides, shape and dtype consistent, and is src never written concurrently (PtrNoalias)?",
      "CHANGED (#132): the Scalar push fast path builds a from_raw_parts_mut over a possibly uninitialized destination, then casts it with cast_slice_mut::<u8, MaybeUninit<T>>. Is region_len exact for every out that passes is_contiguous_aligned, and can the align assert panic on valid input (i686, K8)?",
      "Scalar read_as_elementwise_pipeline (transmute_copy, Constant operand ignoring the offset) and downcast_variant_ref (0-stride plain view of &self.data): do they agree with read_data for 0-d and huge shapes and after element_type_change?",
      "make_readonly / is_writable / into_shared / into_bytes: can a writable buffer with aliasing strides (0 stride on a len > 1 dim) be handed out, or cached by Context::read_cached?"
    ]
  },
  {
    "id": "storage-core-read-contract",
    "ctx": [
      "storage-core"
    ],
    "title": "read_data pull/push contract: StorageBase/StorageMut traits, Index invariant, check_out_buf, OutBuf, alloc_out_buf",
    "files": [
      "jix/src/storage/core_trait.rs:1-280",
      "jix/src/storage/buf.rs:461-669",
      "jix/src/storage/index.rs:1-113",
      "jix/src/storage/mod.rs:94-143"
    ],
    "consult": [
      "jix/src/array/read.rs",
      "jix/src/array/write.rs",
      "jix/src/array/compact.rs",
      "jix/src/context.rs",
      "jix/src/error/mod.rs",
      "jix/src/util/mod.rs",
      "jix/src/util/permutation.rs",
      "jix/src/storage/params.rs",
      "jix/src/storage/lock.rs",
      "jix/src/storage/compact/read.rs",
      "jix/src/storage/compact/write.rs",
      "jix/src/ops/shape_ops/permute_dims.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix/src/ops/shape_ops/remove_dim.rs",
      "jix/src/ops/shape_ops/broadcast.rs",
      "jix/src/ops/shape_ops/slice.rs",
      "jix/src/ops/shape_ops/stack.rs",
      "jix-py/src/array.rs"
    ],
    "focus": [
      "NEW (#133): check_out_buf_impl and OutBuf::set no longer check that a push destination holds the region. Which internal push paths relied on those checks and can now write past their destination? Check Compact write sub-chunks, array/compact.rs chunk reads, cache hits, tiled pieces, and jix-py numpy(out=) check_output_array against the strides it builds.",
      "NEW: to_buf_strided_into is now pub unsafe. Is its per-element Safety section sufficient? What happens with alloc_empty's writable 0-byte buffer (all-0 strides) passed back as out for an all-length-1 region?",
      "CHANGED (#131): alloc_out_buf/materialize take a DimPermutation, but strides_for_layout_order only debug_asserts that its ndim equals the region's. Can any spec (reshape, reductions, concat/stack, sub_dtype, insert/remove_dim, the StorageRwLock read at lock.rs:129) carry a layout order of another ndim and so give aliasing strides on a writable pool buffer in release?",
      "NEW (#134) StorageBase::lock: the default Ok(false) means 'walk info().dependencies()', and impl_array_storage_forward! forwards neither info nor lock. Does every op that reads another storage list it in info()? Is a lock scope taken around every read entry (to_buf_strided_out_of_line, get, assign_array, compaction) and on the inline fast path via needs_lock_scope?",
      "Does every Index::new_unchecked caller (shape ops, reduction/common.rs:603, array/read.rs, array/write.rs, compact/write.rs, plain/write.rs) keep sizes >= 1 and equal lengths <= 8? A violation becomes release UB through assert_unchecked at index.rs:93.",
      "Pull slot protocol: is the slot filled exactly once on Ok on every path (read_data_and_map_strides, the read_cached take/re-put, early returns)? Do read_data_and_map_strides' pull relabel or the slice/stack set_strides (both without make_readonly) ever leave a writable buffer with aliasing strides?",
      "check_out_buf_impl / disjoint_span (saturating u64, len-1 dims skipped, reverse fast path vs sorted path): is any overlapping layout accepted, and does the span overflow on 32-bit?"
    ]
  },
  {
    "id": "storage-core-erasure-forwarders",
    "ctx": [
      "storage-core"
    ],
    "title": "Hand-rolled type erasure (StorageAny/StorageAnyMut), smart-pointer forwarders, StorageVariantRef, ArrayStorageInfo, re-exports",
    "files": [
      "jix/src/storage/any/mod.rs:1-69",
      "jix/src/storage/any/repr.rs:1-108",
      "jix/src/storage/any/immutable.rs:1-131",
      "jix/src/storage/any/mutable.rs:1-160",
      "jix/src/storage/ptr.rs:1-170",
      "jix/src/storage/info.rs:1-87",
      "jix/src/storage/core_trait.rs:282-333",
      "jix/src/storage/mod.rs:1-92"
    ],
    "consult": [
      "jix/src/storage/lock.rs",
      "jix/src/ops/into_type.rs",
      "jix/src/ops/shape_ops/slice.rs",
      "jix/src/ops/shape_ops/flip.rs",
      "jix/src/ops/shape_ops/roll.rs",
      "jix/src/element_type.rs",
      "jix/src/storage/params.rs",
      "jix/src/array/mod.rs",
      "jix/src/lib.rs",
      "jix-py/src/array.rs"
    ],
    "focus": [
      "For every storage size and alignment (ZST, align > header align, 4096), is the AnyHeader at storage_ptr - size_of::<AnyHeader>() inside the allocation and aligned? Does drop_storage_any recompute the same Layout that alloc_storage_any used?",
      "Can downcast_ref succeed for a type other than the stored one, given the TypeId written at construction, element_type_change keeping the allocation, and StorageAnyMut::into_immutable? Is every vtable call made with the receiver type it was built for, including the &dyn StorageMut -> &dyn StorageBase upcast in new and in drop?",
      "Refcount: is the storage dropped exactly once across clone, drop, element_type_change (Ok and Err) and into_immutable, with correct atomic orderings? Does StorageAnyMut ever touch the count?",
      "NEW (#134): ptr.rs forwards lock and info for &S, &mut S, Box, Rc and Arc, while StorageAny(Mut) keep the default lock and list the inner storage as a dependency. Is each StorageRwLock locked exactly once (LockToken::visit dedupes by address + vtable)? Can a pointer parked under a StorageRwLock id be read as another storage type?",
      "NEW (#132): impl StorageBase for &dyn StorageBase was removed (K198). Do the remaining dyn callers (storage_read_data_tiled, lock_tree, StorageAny) reach every override, or do they fall back to a default (read_as_elementwise_pipeline, downcast_variant_ref, lock)?",
      "StorageVariantRef and ArrayStorageInfo hold a StorageGuard (hand-rolled drop_fn) with borrows extended by read_unbound. Check the field drop order, &self-only lending and with_guard chaining: can a view outlive its guard, including through StridedBuf's new Send impl?",
      "jix-py writes through a downcast of ArrayAny to StorageRwLock<StorageAnyMut> (jix-py/src/array.rs:214-219). Can an array not created mutable, or a readonly() wrapper, pass that downcast? Do the identity forwarders of downcast_variant_ref (into_type, slice, flip, roll) describe the outer array's shape and bytes?",
      "K116: deep erased chains recurse once per level on read and drop, and the depth limit KNOWN.md calls fixed is not in the code. Confirm whether a stack overflow is reachable from safe code."
    ]
  },
  {
    "id": "types-dtype-core",
    "ctx": [
      "types"
    ],
    "title": "Dtype descriptor: Alignment, DtypeField, struct construction and validation, accessors, set_shape, is_eq / is_equivalent, PartialEq",
    "files": [
      "jix/src/dtype.rs:1-1007"
    ],
    "consult": [
      "jix/src/util/arrayvec.rs",
      "jix/src/util/mod.rs",
      "jix/src/archive/schema/conversions.rs",
      "jix-py/src/dtype.rs",
      "jix/src/ops/sub_dtype.rs",
      "jix/src/ops/transmute.rs",
      "jix-py/src/ops/elementwise/casting.rs",
      "jix-py/src/ops/common/dtype_promote.rs",
      "jix/src/element_type.rs",
      "jix/src/error/mod.rs"
    ],
    "focus": [
      "NEW #132 is_eq::<CHECK_ALIGNMENT> (916-952): does == still mean exactly what the old fields() == fields() meant (DtypeField's derived eq vs the new recursive is_eq), and can two dtypes be is_equivalent yet differ in layout (offsets, nested inner shapes, scalar alignment)?",
      "NEW #132 zero-sized field rule in check_fields (708-712): can any constructor or parser (from_fields, new_struct, from_proto, jix-py dtype_from_numpy, borrowed/derived dtypes) still produce a struct with an itemsize-0 field, now that SubDtype dropped its check_dtype_size_nonzero?",
      "Can check_fields / is_aligned_struct accept a layout whose fields overlap, leave a gap, or exceed the (element) itemsize, e.g. via u16 offset wrap, saturating_add in from_fields (518-520), or an inner shape on the struct?",
      "new_struct: itemsize / shape_prod element-size arithmetic and alignment decision (614-656) - can a non-1 alignment that is not the max field alignment slip through, or a packed layout be marked aligned?",
      "set_shape (889-914): the unchecked current-shape product and assert at 906-907 - reachable with any dtype a safe API or Dtyped impl in the crate can build? try_to_scalar after set_shape(&[]) and from_proto?",
      "Alignment: transmute in new (75-77) and the derived Ord used by max_field_alignment (734-740) - does variant order always match numeric order?",
      "new_struct_borrowed_unchecked (667-681) has no Safety doc: list what SubDtype / into_typed / Transmute rely on that only this unchecked path could violate."
    ]
  },
  {
    "id": "types-dtyped-derive-dims",
    "ctx": [
      "types"
    ],
    "title": "Dtyped trait and impls, #[derive(Dtyped)], ElementType, dimensions",
    "files": [
      "jix/src/dtype.rs:1009-1306",
      "jix-macros/src/lib.rs:1-258",
      "jix/src/element_type.rs:1-49",
      "jix/src/dimension.rs:1-514"
    ],
    "consult": [
      "jix-macros/tests/derive_external.rs",
      "jix/src/storage/scalar.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/ops/into_type.rs",
      "jix/src/ops/elementwise/op1.rs",
      "jix/src/ops/reduction/common.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/util/arrayvec.rs",
      "jix/src/scalar/bool.rs",
      "jix/src/array/mod.rs"
    ],
    "focus": [
      "NEW #132 generic named-field derive: the unsafe impl exists for every instantiation, but the padding / ZST / size asserts (147-168) fire only when S<X>::DTYPE is evaluated and eval_check (222-226) is skipped for generics. Can a padded or ZST-field instantiation be used as Dtyped (raw byte reads, cast_slice, reduction states) without its DTYPE being evaluated? Same for [T; 0] / [ZST; N].",
      "NEW #132 inline const { &[DtypeField ..] } with offset_of!(Self, f) (172-182) and per-field ZST asserts: is there any struct the derive accepts whose DTYPE does not match its Rust layout (repr(C, packed), packed inside aligned, const-generic array fields, transparent newtypes of ZSTs or of generic T)?",
      "Repr parsing is token-string based (102-108, 124-133, 191): can any accepted attribute combination or spelling change the layout without the macro noticing?",
      "Derived dtype vs runtime rules: per-field DTYPE alignment never compared with align_of, is_aligned = !is_packed, unbounded nesting (K236) - can a derived dtype compare equal (==) to a runtime dtype with a different layout?",
      "[T; N] impl (1288-1305): shape prepend and itemsize product consistent with size_of for nested arrays / structs; const-eval overflow behavior.",
      "ElementType blanket impl (19-22): can any storage with ElementType = T hold a stored dtype different from T::DTYPE, given Array::dtype() / IntoType::dtype() return STATIC_DTYPE without asking the storage?",
      "Dim / DimDyn: ndarray conversions try_into().unwrap() (193, 288) on 32-bit, NDIM_MAX boundary in from_fn / vec / try_dim_arr, and the DimDyn field made pub(crate) in #132 (136) versus the assert_unchecked at 151 / 157."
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
      "jix/src/lib.rs:1-500"
    ],
    "consult": [
      "jix/src/storage/index.rs",
      "jix/src/array/read.rs",
      "jix/src/array/write.rs",
      "jix/src/storage/buf.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/archive/array.rs",
      "jix-py/src/util.rs",
      "jix/src/storage/compact/mod.rs",
      "jix/src/storage/compact/write.rs",
      "jix/src/storage/plain/write.rs"
    ],
    "focus": [
      "Repr (repr.rs:27-88): can any constructor produce a pointer whose low 2 bits collide with a tag on 32- or 64-bit targets? decode reads every non-0b01 tag as a SimpleMessage; is Drop correct for both variants and for the *self = Self::new(..) swap in message_mut (mod.rs:69-80)? Box::leak then Box::from_raw under Tree Borrows?",
      "error! (mod.rs:148-161): do the is_plain_message static branch and the new_fmt branch always print the same text ({{ escapes, raw strings, implicit captures), and is the const { &SimpleMessage::new(..) } always a 'static 4-aligned allocation?",
      "Every validator caller that then builds Index::new_unchecked or a raw slice (array/read.rs:176-455, 720-760; write.rs:41-114, 183-194, 248): empty regions, usize fit (check_region does not check it), ndim order of checks.",
      "CHANGED #132 callers: write.rs:110-111 dropped check_region_size from assign_ndarray_ptr_unchecked and to_plain gained a usize check (read.rs:727-733) - is every 32-bit size product downstream (compact/write.rs, plain/write.rs, broadcast 0-stride sources) still overflow-checked?",
      "check_get_buffer_size / check_alloc_size / check_region_size / check_shape_overflow (294-445): zeros-as-ones products, u64 vs usize comparisons, and the cases where a caller relies on them as the only size justification for an unsafe slice.",
      "ArithmeticStatus (447-542): can any kernel path drop a set flag before into_result (pipeline.rs:316, 448), or report the wrong kind?",
      "lib.rs __private (482-500): can a safe call through BlockShapeFixedDims::set_block_shape_fixed_dims or the bench_util re-export break a storage invariant?"
    ]
  },
  {
    "id": "reduction-driver",
    "ctx": [
      "reduction"
    ],
    "title": "Reduction driver: new/new_impl, spec, read_data, bulk/tile loop, state buffer choice, finalize",
    "files": [
      "jix/src/ops/reduction/common.rs:1-20",
      "jix/src/ops/reduction/common.rs:121-647",
      "jix/src/ops/reduction/common.rs:1165-1307"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/util/mod.rs",
      "jix/src/storage/params.rs",
      "jix/src/context.rs",
      "jix/src/util/nd_iter_unordered.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/util/buf.rs",
      "jix/src/util/permutation.rs",
      "jix/src/codec/mod.rs"
    ],
    "focus": [
      "NEW #133: state_ptr is now a raw pointer and the tile base is PtrMutNoalias::new(state_ptr.add(state_offset)) (common.rs:519-541, 613). Can state_offset (606-608) ever point outside the state region, and with check_out_buf_impl no longer checking the push span against a buffer length, what bounds the out buffer?",
      "NEW #131: read_layout_order becomes a DimPermutation via try_from_iter(..).unwrap() (202-209) and codec filters naming dims are reset (210-213). Can the unwrap panic for a valid inner (ndim 0, all dims reduced, mismatched order ndim)? Are the remaining filters valid for the reduction's changed output dtype?",
      "NEW #132: new() evaluates Dtype::new_ref::<K::State>().itemsize() (245) while read_data passes size_of/Alignment::of (287-288). Does every state_in_out_buf decision and tmp-buffer size stay consistent, and are no uninitialized bytes left in out on Err (533, 604) or unwind?",
      "state_in_out_buf (519-525) plus in-place / aliased finalize (1191-1225): is the early return at 1193 always correct, and is every aliased element read before it is written?",
      "Bulk/tile partition (476-493, 561-625): tile_base_reduced_idx and state_offset arithmetic, tile containment (debug_assert only), Index::new_unchecked, 32-bit usize casts at 601/607.",
      "Error paths: pull slot filled at 393 before fallible steps; tmp buffer and items returned / freed (623, 643-645) - any buffer used after return or returned twice?"
    ]
  },
  {
    "id": "reduction-fold-loops",
    "ctx": [
      "reduction"
    ],
    "title": "Reduction fold loops: kernel contract, reduce_tile_impl, one-cell pairwise/lanes, multi-cell, macros",
    "files": [
      "jix/src/ops/reduction/common.rs:21-120",
      "jix/src/ops/reduction/common.rs:649-1163",
      "jix/src/ops/reduction/common.rs:1309-1465"
    ],
    "consult": [
      "jix/src/util/nd_iter_unordered.rs",
      "jix/src/util/mod.rs",
      "jix/src/scalar/simd.rs",
      "jix/src/storage/buf.rs"
    ],
    "focus": [
      "NEW #133: items_buf is a raw pointer wrapped by unsafe PtrNoalias::new (771) and offset with bytes_offset (776-777); the noalias references are zero bytes wide. Is any gap byte of a strided borrowed items/out buffer touched, or any byte reached through two live noalias pointers?",
      "NEW #132: a zero-sized State makes all state strides 0 so every run (also over kept dims) takes fold_one_cell (756, 846-851) with the lane guard at 870. Does any step assume a non-empty state or a non-dangling pointer?",
      "Init vs merge keyed only on stream position (INIT = base_item_idx == 0 at 672; merge iff base_item_idx > 0 at 847): can any layout (len-1 / broadcast reduced dims, reverse memory order, permuted out strides, single-element tile) visit a cell's later run before its position-0 run?",
      "ArgMax/ArgMin index arithmetic across lanes, tails and pairwise halves (906-1006, 1019-1021) and multi-cell idx (1144): is the first max / first NaN always chosen?",
      "Contiguous [T; LANES] reads and assert_unchecked on strides (974, 1037-1048, 1138-1139): do the contiguity/alignment flags (744-745, 756-770) guarantee them, including the synthesized strides at 1118?",
      "One-cell vs multi-cell selection (756) and the debug_assert at 762-765: correct for the NdIterUnordered single-element and 1-dim cases?"
    ]
  },
  {
    "id": "reduction-arith-minmax",
    "ctx": [
      "reduction"
    ],
    "title": "Sum/Product/Mean and Max/Min/ArgMax/ArgMin traits, ArgState and kernels",
    "files": [
      "jix/src/ops/reduction/arith.rs:1-623",
      "jix/src/ops/reduction/min_max.rs:1-464"
    ],
    "consult": [
      "jix/src/ops/reduction/common.rs",
      "jix/src/ops/elementwise/arith.rs",
      "jix/src/ops/elementwise/min_max.rs",
      "jix/src/ops/elementwise/cast.rs",
      "jix/src/scalar/bool.rs",
      "jix-macros/src/lib.rs"
    ],
    "focus": [
      "NEW #132: ArgState<T> is #[repr(C, packed)] with derived Dtyped (min_max.rs:15-24); update/merge rewritten from tuples (76-92), finalize = state.index (341, 425). Same tie/NaN/lower-index semantics as before, no reference to a packed field, derive correct for a generic packed struct?",
      "NEEDS_FINALIZE = false claims for Sum/Product/Max/Min (arith.rs:413, 510; min_max.rs:179, 259): Output layout identical to State for every impl, including user Sum/Product impls with Output: Dtyped?",
      "Sum init -0.0 vs empty +0.0 (arith.rs:103-110, 384-389) and Product seed: exact for every real dtype, f16 and complex?",
      "update_bulk_simd fallbacks (arith.rs:17-47) and Mean cast_bulk + Sum::update_bulk (279-286): do the SIMD and scalar paths agree for bool8, i8..u64 and f16?",
      "Mean state widths and finalize (arith.rs:261-319): overflow of the i64/u64 sum, nitems == 0 unwrap (593) only for SUPPORTS_EMPTY = false?",
      "bool8 paths: Sum counts non-zero bytes, Max/Min/ArgMax by truthiness with non-canonical bytes."
    ]
  },
  {
    "id": "reduction-variance-bools-custom",
    "ctx": [
      "reduction"
    ],
    "title": "Variance/Std (Welford), All/Any, Reduce closure op",
    "files": [
      "jix/src/ops/reduction/variance.rs:1-511",
      "jix/src/ops/reduction/bools.rs:1-152",
      "jix/src/ops/reduction/custom.rs:1-334",
      "jix/src/ops/reduction/mod.rs:1-34"
    ],
    "consult": [
      "jix/src/ops/reduction/common.rs",
      "jix/src/scalar/simd.rs",
      "jix/src/dtype.rs",
      "jix-macros/src/lib.rs"
    ],
    "focus": [
      "NEW #132: VarianceState is #[repr(C)] Dtyped and Variance::State / Mean::State must be Dtyped; user impls may use any padding-free State, including zero-sized (test variance.rs:537). Any path where a user State breaks the engine's assumptions?",
      "Welford bulk (welford_update_bulk variance.rs:191-215, update_bulk 107-128) vs scalar update (97-106): same counts, same-count reciprocal path, complex re/im passes sharing m2 (174-188).",
      "Chan merge (129-154): count 0, cross-term with complex delta * Complex(r, 0), overflow -> inf / NaN (K108 known open); finalize uses nitems and ddof (155-162).",
      "All/Any seeds and empty results (bools.rs:47-53, 113-119): normalization of non-canonical bool8 bytes and NEEDS_FINALIZE = false.",
      "Reduce (custom.rs:91-121): panicking or non-associative closure, wide T (K72 debug-only), T: Dtyped bound new in #132."
    ]
  },
  {
    "id": "shape-ops-forwarders",
    "ctx": [
      "shape-ops"
    ],
    "title": "Re-striding forwarders (PermuteDims, InsertDim, RemoveDim, Broadcast) and the OutBuf plumbing they rely on",
    "files": [
      "jix/src/ops/shape_ops/permute_dims.rs:1-208",
      "jix/src/ops/shape_ops/insert_dim.rs:1-251",
      "jix/src/ops/shape_ops/remove_dim.rs:1-246",
      "jix/src/ops/shape_ops/broadcast.rs:1-222",
      "jix/src/storage/buf.rs:462-669"
    ],
    "consult": [
      "jix/src/storage/params.rs",
      "jix/src/storage/index.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/storage/lock.rs",
      "jix/src/util/permutation.rs",
      "jix/src/util/mod.rs",
      "jix/src/context.rs"
    ],
    "focus": [
      "[new #131] DimPermutation::try_from_iter/from_dims(..).unwrap() for the layout order (permute_dims.rs:92-98, insert_dim.rs:105-115, remove_dim.rs:107-114): can any input that passes validation, or an inner whose layout-order ndim differs from its shape ndim, panic or give a wrong-ndim order that strides_for_layout_order only debug-asserts?",
      "[new #131] update_filters_on_shape_op in all three constructors: does the reset happen before every use of codec_params, and can a Delta/DimPermute filter survive into a compaction of these views?",
      "[changed #133] check_out_buf_impl (buf.rs:495-535) lost its span <= len check: for each push forward in read_data_and_map_strides (buf.rs:648-669, view_mut_at at 665), does the re-strided dst (InsertDim drops dims, RemoveDim adds 0 strides on extent-1 dims, PermuteDims permutes) address only elements of the caller's region?",
      "[new #133] Broadcast claims pulled_view (PullSinglePass for non-ZeroCopy, non-Tiled inners, broadcast.rs:103): does its pull really cost one inner read with no allocation beyond the region, and is the push path (pull the inner, copy_from with 0 strides, return_buf_strided, broadcast.rs:169-175) safe for 0-stride or Shared inner buffers?",
      "Pull relabels: InsertDim pull gives inserted dims stride 0 on a possibly writable buffer (insert_dim.rs:188-194); Broadcast calls make_readonly before 0 strides (broadcast.rs:166-167). Can a writable buffer ever end up with aliasing strides?",
      "[new #134] MAY_LOCK via with_may_lock and info() deps: does every forwarder keep both exact, since lock_tree (lock.rs:416-427) and jix-py shares_storage_impl walk through them?",
      "Index::new_unchecked in each read_data (permute_dims.rs:144, insert_dim.rs:185, remove_dim.rs:184, broadcast.rs:151): equal-length start/size, sizes >= 1 and inside the inner shape for every valid outer index?"
    ]
  },
  {
    "id": "shape-ops-slice-reshape",
    "ctx": [
      "shape-ops"
    ],
    "title": "Slice (stepped box view, general path) and Reshape (scan matching, per-position reads)",
    "files": [
      "jix/src/ops/shape_ops/slice.rs:1-452",
      "jix/src/ops/shape_ops/reshape.rs:1-425"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/storage/index.rs",
      "jix/src/storage/params.rs",
      "jix/src/error/mod.rs",
      "jix/src/util/mod.rs",
      "jix/src/array/read.rs",
      "jix/src/archive/array.rs"
    ],
    "focus": [
      "[new #132/#133] Stepped Slice read_tiling (slice.rs:103-108: forwarded, plus pushed() if stepped and 32-bit or the inner is not ZeroCopy) against the read path keyed on the inner's flags (slice.rs:170): is the claim never cheaper than the real read in pull and push mode on 32- and 64-bit (array/read.rs:475, 482-496)?",
      "[changed #133] General stepped path out.view_mut_with_offset(dst_byte_offset) (slice.rs:203-219) and Reshape out.view_mut_at(dst_byte_offset, orig_strides) (reshape.rs:333-371): with no slice bounds check and no inner span check left, do offset and strides stay in the caller's region for arbitrary push dsts?",
      "[new #131] Reshape layout order (reshape.rs:102-128: one_to_one, new_of, try_from_iter(..).unwrap() or identity) and codec reset (129-132): can the constructor scan (57-69, no advance on a match) map two new dims to one orig dim and panic?",
      "ZeroCopy box path (slice.rs:163-189): box start/size, checked_mul/usize::try_from/check_region_size, strides x step with itemsize for output lengths <= 1, set_strides on a writable pulled box: correct and non-aliasing?",
      "resolve and Range conversion (slice.rs:337-434): saturation, ..=-1, strict bounds, len = ceil((end-start)/step); any overflow or off-by-one for extreme i64 values?",
      "Identity Slice: is_identity (132-134) and downcast_variant_ref (238-244), which archive write_to uses to write the inner blocks under the outer shape. Same shape and element order always?",
      "Reshape read scan (288-306) and flat decomposition (357-361): is the prefix property (equal lengths for matched dims, length 1 for skipped orig dims) enough for every reshape, including 0-d to/from and size-1 dims?"
    ]
  },
  {
    "id": "shape-ops-copy-ops",
    "ctx": [
      "shape-ops"
    ],
    "title": "Copying and splitting ops: Flip, Roll, Repeat, Tile",
    "files": [
      "jix/src/ops/shape_ops/flip.rs:1-227",
      "jix/src/ops/shape_ops/roll.rs:1-198",
      "jix/src/ops/shape_ops/repeat.rs:1-286",
      "jix/src/ops/shape_ops/tile.rs:1-342"
    ],
    "consult": [
      "jix/src/util/nd_copy.rs",
      "jix/src/storage/buf.rs",
      "jix/src/util/buf.rs",
      "jix/src/context.rs",
      "jix/src/util/buf_pool.rs",
      "jix/src/storage/index.rs",
      "jix/src/util/mod.rs"
    ],
    "focus": [
      "[changed #133] NdCopier now gets raw ptr.add(offset) (flip.rs:159-168, tile.rs:219-228/258-267/280-289, repeat.rs:188-207): is every add inside its allocation and every element of the copied region valid at the given strides, for strided, 0-stride or Shared pulled temps?",
      "[changed #133] Tile case C moved out.data_mut() after the period pull (tile.rs:200-203); Roll (roll.rs:136) and Tile B (tile.rs:183) push into view_mut_with_offset sub-views. Under Tree Borrows, is any pointer from an earlier data_mut used after a later reborrow, and do the sub-view offsets stay inside the region?",
      "[changed #132] Repeat now clears its fixed block dim (repeat.rs:68-75) like Tile (tile.rs:87-88): compare with the old code, is the K239 fix complete and are the scaled block lengths valid BlockSize values?",
      "Tile case C head/middle/tail (tile.rs:197-291) and Repeat copy_region groups (repeat.rs:131-235): boundaries when a request starts or ends mid-tile or mid-group, the (ndim+1)-d split with src stride 0, and out_strides[k] * n or l * out_strides[k] overflow (itemsize used when g_len <= 1)?",
      "Identity Flip/Roll forward before check_out_buf and the cache scope (flip.rs:98-100, roll.rs:93-95) and through downcast_variant_ref (flip.rs:190-196, roll.rs:163-169): is identity exact (length <= 1 dims dropped, shift rem_euclid with len 0)?",
      "Flip/Roll build flags from ArraySpecFlags::new() (flip.rs:64-67, roll.rs:59-61): is every flag that must propagate (MAY_LOCK for #134 lock_tree, read tiling) still carried?",
      "Index::new_unchecked sizes >= 1 for the Roll wrap pieces (roll.rs:120-142) and Tile B pieces (tile.rs:164-191); temps returned to the pool only after their last use?"
    ]
  },
  {
    "id": "shape-ops-join",
    "ctx": [
      "shape-ops"
    ],
    "title": "Multi-input ops: Concatenate and Stack over ArraySequence",
    "files": [
      "jix/src/ops/shape_ops/concatenate.rs:1-309",
      "jix/src/ops/shape_ops/stack.rs:1-272",
      "jix/src/util/arr_sequence.rs:55-200",
      "jix/src/util/arr_sequence.rs:597-670"
    ],
    "consult": [
      "jix/src/storage/params.rs",
      "jix/src/storage/buf.rs",
      "jix/src/storage/index.rs",
      "jix/src/storage/lock.rs",
      "jix-py/src/ops/shape_ops.rs",
      "jix-py/src/misc.rs"
    ],
    "focus": [
      "[changed #133] Member sub-views out.view_mut_at(buf_offset, sub_strides) (concatenate.rs:271-280) and out.view_mut_at(arr_idx * stack_dim_stride, ..) (stack.rs:220-244): packed (default_strides) vs strided cases, is the offset arithmetic in bounds with no slice check?",
      "[changed #133] Stack one-member fast path (stack.rs:186-209): push via view_mut_with_strides(without_dim(out.strides())), pull inserting stride 0 at the stack dim on a possibly writable buffer. Valid in both modes?",
      "[new #131] Stack layout order (shift, read_layout_order_insert_dont_care_dim, from_dims(..).unwrap(), stack.rs:109-114) and codec combine + update_filters_on_shape_op (115-118); Concatenate keeps member 0's filters unchanged. Correct for mixed-layout members?",
      "[new #134] with_may_locks_any_specs (concatenate.rs:140-143, stack.rs:127-130) and info() listing all members (concatenate.rs:300-305, stack.rs:263-268): enough for lock_tree to lock every lockable member exactly once, including the same array repeated?",
      "Concatenate border search and forward (concatenate.rs:196-223): unit_lengths index, linear vs partition_point, req_end <= borders[first_arr], empty members skipped (246-248). Any wrong member or zero-size Index?",
      "In-place condition (is_contiguous on a row-major dst, concatenate.rs:232-237, stack.rs:218-219) vs out_of_place strides: equivalent for leading size-1 dims and arbitrary push strides?",
      "Cache ids: add_cache_ids_from_impl(specs, unit_lengths) (concatenate.rs:144-150) and add_cache_ids_from(specs) with repeats (stack.rs:131). Merged only when members are read at the same region?"
    ]
  },
  {
    "id": "py-ops-dispatch-promotion-reductions",
    "ctx": [
      "py-ops"
    ],
    "title": "Runtime dtype dispatch, Safe/Unsafe cast rules, where/stack/concat promotion (incl. new equivalent-struct transmute), Python-side broadcasting, reduction wrappers",
    "files": [
      "jix-py/src/ops/common/dispatch.rs:1-215",
      "jix-py/src/ops/common/macros.rs:1-195",
      "jix-py/src/ops/common/dtype_promote.rs:1-284",
      "jix-py/src/ops/common/broadcast.rs:1-138",
      "jix-py/src/ops/common/mod.rs:1-14",
      "jix-py/src/ops/mod.rs:1-17",
      "jix-py/src/ops/reduction.rs:1-535"
    ],
    "consult": [
      "jix-py/src/ops/common/operand.rs",
      "jix-py/src/array.rs",
      "jix-py/src/util.rs",
      "jix-py/src/type_hint.rs",
      "jix/src/dtype.rs",
      "jix/src/ops/transmute.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix/src/ops/shape_ops/broadcast.rs",
      "jix-py/python/tests/test_type_promotion.py",
      "jix-py/python/tests/test_struct_dtype.py"
    ],
    "focus": [
      "NEW #134 transmute_dtype_to_equivalent (dtype_promote.rs:177-210): how it picks the target when alignments tie, its early returns on a Scalar or a non-equivalent array, the unreachable!() at :204, PyArray operands that become Operand::Array and lose their cached numpy dtype, and mutable operands (Transmute keeps may_lock).",
      "Does every descriptor's ScalarKind equal the type its fn pointer passes to into_typed().unwrap()? Check the macro tables, the hand-written ones, and the reduction extra_args tables (macros.rs:16-44, reduction.rs:51-59, 98-106).",
      "dispatch_entries2!: are pair kinds (A, B) applied in input order, and is the tuple arm tried before the single-type arm? Does table order ever pick a slot where a later slot was meant (cmp (u64,i64) rows, rotate (None, Safe) rows)?",
      "Safe picks that silently lose a value: the untyped Int->UInt re-rank, the all-untyped P8 default, the f16 skip, the cast_untyped_float_to_f64 flag, and Int/UInt->P8 float always allowed.",
      "promotion_target_impl for where/stack/concatenate: struct dtypes mixed with scalars, an empty list, all-untyped operands, the f16 rule; do the range checks in Operand::cast still apply to promoted Python scalars?",
      "broadcast_strides (broadcast.rs:112-138) against the unsafe assign_ndarray_ptr contract (array.rs:994-1001): 0-length dims, len-1 value dims against len-0 output dims, value ndim > out ndim, 0-stride numpy values (now also from the inner-shape setitem path).",
      "Reductions: dim normalization (i32 math, NDIM_MAX), duplicate dims left to core, keepdim InsertDim positions, the dim=None single-dim rule, all/any via Unsafe->bool8, product without bool8, Python scalar inputs through asarray."
    ]
  },
  {
    "id": "py-ops-operand-cast",
    "ctx": [
      "py-ops"
    ],
    "title": "Python->Operand conversion, scalar range checks, plain_from_numpy / PlainDataNumpy, cast_impl / cast_safe, asarray, dtype_sub_field",
    "files": [
      "jix-py/src/ops/common/operand.rs:1-556",
      "jix-py/src/ops/elementwise/casting.rs:1-173",
      "jix-py/src/ops/as_array.rs:1-92",
      "jix-py/src/ops/sub_dtype.rs:1-57"
    ],
    "consult": [
      "jix-py/src/array.rs",
      "jix-py/src/pickle.rs",
      "jix-py/src/dtype.rs",
      "jix/src/dtype.rs",
      "jix/src/storage/plain/construct.rs",
      "jix/src/storage/plain/data.rs",
      "jix/src/ops/elementwise/cast.rs",
      "jix/src/ops/transmute.rs",
      "jix-py/python/tests/test_mutable.py",
      "jix-py/python/tests/test_type_promotion.py"
    ],
    "focus": [
      "NEW #134 trailing_dims_c_contiguous (operand.rs:465-483) and both callers (plain_from_numpy, inner-shape __setitem__ at array.rs:959-982): bounds on start, numpy itemsize vs jix base itemsize, the is_c_contiguous shortcut on size-0 or length-1 dims, values with fewer dims than the inner shape, 0-d values, and broadcast_to 0-strides in the outer dims.",
      "NEW #134 cast_impl is_equivalent transmute (casting.rs:62-64) and cast_safe struct equivalence (158-159, 171): struct vs inner-shape targets, Scalars refused, a cast into a higher alignment over unaligned numpy data, and the numpy dtype that asarray sets after the transmute (as_array.rs:74-79).",
      "CHANGED #133 check_int_in_bounds F16 (operand.rs:447): the check rounds i128 as f64 then from_f64, while the value takes Scalar::cast (i64 -> f32 -> f16) and then into_array (f64 -> f16). Do they agree at 65504/65520 and for negative ints? Does every path that casts an untyped int to f16 reach the check?",
      "Python/numpy scalar conversion: np.generic tested before PyFloat, bool before int, 0-d .item() extraction for f16/f32/complex64, numpy 0-d struct scalars.",
      "check_float_in_bounds for every target (NaN, inf, -0.0, subnormals, complex parts), and whether any unreachable!() in into_array (209, 230, 238) is reachable.",
      "The PlainBase::new safety contract at operand.rs:541-543: who establishes each point (lifetime via Py ref, one allocation, no concurrent writes, alignment not required); read_size plumbing."
    ]
  },
  {
    "id": "py-ops-arith-wrappers",
    "ctx": [
      "py-ops"
    ],
    "title": "Arithmetic, division/remainder, exp/log, rounding, trig, float-special and complex op wrappers",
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
      "jix-py/src/ops/common/operand.rs",
      "jix-py/src/array.rs",
      "jix/src/ops/elementwise/arith.rs",
      "jix/src/ops/elementwise/exp_log.rs",
      "jix-py/python/tests/test_arith.py",
      "jix-py/python/tests/test_exp_log.py",
      "jix-py/python/tests/test_mutable.py"
    ],
    "focus": [
      "CHANGED #132 readonly returns in absolute, floor, ceil, round and real: is each taken only when the op really is a no-op, with the same dtype and values as the general path? The absolute scalar path (arith.rs:127-142) is not wrapped: wrapping on Int, complex64 norm computed in f64, precision kept.",
      "CHANGED #132 log base check (exp_log.rs:160-165): NaN, -0.0, subnormals, inf, huge bases; the exact-match float patterns (138-140) vs the generic x / ln_base path for f16/f32.",
      "power: are SQUARE_TABLE/SQRT_TABLE exactly the Pow pairs? What does the value switch (554-560) do on typed numpy scalars and on 2.0 vs 2? K181 ordering.",
      "multiply(a, a) -> square for every non-bool dtype incl. complex and Python scalars; negative's neg_unsigned descriptors vs the Safe Neg rows.",
      "divide/remainder rounding_mode parsing and op mapping; Trunc/Floor/Euclid tables with u64 vs i64 operands and Python ints."
    ]
  },
  {
    "id": "py-ops-cmp-bitwise-select",
    "ctx": [
      "py-ops"
    ],
    "title": "Comparison, isclose, min/max/clamp, logical/bitwise/shift/rotate, bit-count/byteswap and where wrappers",
    "files": [
      "jix-py/src/ops/elementwise/cmp.rs:1-447",
      "jix-py/src/ops/elementwise/min_max.rs:1-192",
      "jix-py/src/ops/elementwise/bitwise.rs:1-493",
      "jix-py/src/ops/elementwise/bit_count.rs:1-222",
      "jix-py/src/ops/elementwise/select.rs:1-97"
    ],
    "consult": [
      "jix-py/src/ops/common/dispatch.rs",
      "jix-py/src/ops/common/dtype_promote.rs",
      "jix-py/src/ops/common/broadcast.rs",
      "jix-py/src/array.rs",
      "jix/src/ops/elementwise/select.rs",
      "jix/src/ops/elementwise/cmp.rs",
      "jix-py/python/tests/test_select.py",
      "jix-py/python/tests/test_cmp.py",
      "jix-py/python/tests/test_bitwise.py"
    ],
    "focus": [
      "CHANGED #132 where readonly returns (select.rs:79, 87) and the newly documented claim that the other operand is never read: is it true for every documented scalar condition, and does a non-bool scalar condition still raise TypeError? clamp() (min_max.rs:153) and byteswap (bit_count.rs:176-182) readonly paths.",
      "NEW #134 reached through where: x/y with alignment-equivalent struct dtypes are transmuted before Select. Is the numpy dtype copied from x_py (select.rs:95) consistent with the result's jix dtype?",
      "cmp tables: placement of (u64,i64)/(i64,u64) relative to Python ints; the f64 flag with typed f16/f32 operands; bool8 last (unreachable?).",
      "isclose: typed_float table pick, cast_tol without a range check, complex atol on real operands, rtol/atol from numpy 0-d arrays.",
      "Logical ops on Unsafe-cast bool8 inputs (NaN, -0.0, complex); bitwise tables with bool8 first; rotate_amount pre-cast and the (None, Safe) rows; shift Safe promotion."
    ]
  },
  {
    "id": "py-ops-shape-ops",
    "ctx": [
      "py-ops"
    ],
    "title": "Shape ops and basic-index parsing (broadcast, slice, insert/remove/squeeze, permute/swapdims, reshape/flatten, concatenate/stack, repeat/flip/roll/tile)",
    "files": [
      "jix-py/src/ops/shape_ops.rs:1-1220"
    ],
    "consult": [
      "jix-py/src/util.rs",
      "jix-py/src/type_hint.rs",
      "jix-py/src/array.rs",
      "jix-py/src/ops/common/dtype_promote.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix/src/ops/shape_ops/permute_dims.rs",
      "jix/src/ops/shape_ops/reshape.rs",
      "jix/src/ops/shape_ops/stack.rs",
      "jix/src/ops/shape_ops/concatenate.rs",
      "jix/src/ops/shape_ops/repeat.rs",
      "jix-py/python/tests/test_mutable.py",
      "jix-py/python/tests/test_slice.py"
    ],
    "focus": [
      "CHANGED #132: the ten readonly no-op returns (88, 442, 521, 626, 767, 883, 1032, 1093, 1149, 1214). Is each reached only on a true no-op (reshape/broadcast with -1, permute with fewer dims than ndim, concatenate of one array)? Does any delegating wrapper (squeeze, flatten, swapdims, unsqueeze) bypass them?",
      "NEW #134 reached through concatenate/stack: a packed and an aligned struct mixed. Check the result jix dtype, the numpy dtype copied from py_arrays[0] (887, 970), and the single-array early returns.",
      "parse_basic_index (235-385): IndexError vs ValueError paths, NDIM_MAX + Ellipsis capacity, negative int resolution, and the K195 fix in slice_unpack (util.rs:44-54) including 32-bit lengths.",
      "reshape -1 inference (728-763): known_size 0, overflow, round-tripping a huge inferred dim through i64; broadcast -1 for new leading dims.",
      "insert_dim out_ndim check then unwrap (445-451), normalize_dims for squeeze/permute/flip, and swapdims on 0-d arrays.",
      "broadcast_array_impl with arbitrary missing_dims positions, as the setitem slow path uses it (array.rs:1004-1018)."
    ]
  },
  {
    "id": "py-core-read-view",
    "ctx": [
      "py-core"
    ],
    "title": "numpy output, the zero-copy view, out= checks, index and slice parsing",
    "files": [
      "jix-py/src/array.rs:178-459",
      "jix-py/src/array.rs:579-917",
      "jix-py/src/array.rs:1052-1100",
      "jix-py/src/util.rs:1-71",
      "jix-py/src/util.rs:133-229",
      "jix-py/src/ops/shape_ops.rs:229-385"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/array/read.rs",
      "jix/src/storage/lock.rs",
      "jix/src/storage/plain/",
      "jix/src/storage/scalar.rs",
      "jix/src/storage/any/",
      "jix-py/src/ops/common/operand.rs"
    ],
    "focus": [
      "CHANGED #133: numpy() now builds StridedBuf::from_raw_parts_mut over the numpy data with the GIL held, then calls unsafe to_buf_strided_into detached (array.rs:811-832). Does the SAFETY argument hold for every region, including dropped dims with synthetic strides (780-809) and inner-shape dims? Do the alignment, overlap and length-1 checks in check_output_array (258-354) imply what core's check_out_buf_impl and the to_buf_strided_into Safety section require?",
      "CHANGED #132 (K195 fix): slice_unpack's raw-bound check (util.rs:40-54) uses extract::<i64>. Does it still clamp out-of-range bounds on 32-bit, where Py_ssize_t is i32? Is the raw PySliceObject read valid on PyPy? Are __index__ side effects evaluated twice?",
      "numpy_view (356-432): the offset and strides for inner and dropped dims, the 32-bit `as npy_intp` stride casts, the dangling pointer of an empty Plain, and the may_lock exclusion as the only thing stopping a view of mutable memory. Can Python make the view writable?",
      "With #134 lock scopes, can any numpy()/__getitem__/item/plain path take a storage lock with the GIL held? Check should_detach (823-828) and every downcast_variant_ref call."
    ]
  },
  {
    "id": "py-core-mutation-pickle",
    "ctx": [
      "py-core",
      "storage-mutation"
    ],
    "title": "__setitem__, readonly, in-place ops, copy/pickle, shares_storage",
    "files": [
      "jix-py/src/array.rs:186-219",
      "jix-py/src/array.rs:919-1050",
      "jix-py/src/array.rs:1136-1190",
      "jix-py/src/array.rs:1384-1398",
      "jix-py/src/array.rs:1531-1597",
      "jix-py/src/array.rs:2352-2357",
      "jix-py/src/pickle.rs:1-157",
      "jix-py/src/misc.rs:1-86",
      "jix-py/src/util.rs:434-472",
      "jix-py/python/jix/__init__.py:1-65"
    ],
    "consult": [
      "jix/src/storage/lock.rs",
      "jix/src/array/write.rs",
      "jix/src/storage/compact/mod.rs",
      "jix/src/storage/any/",
      "jix-py/src/ops/common/broadcast.rs",
      "jix-py/src/ops/common/operand.rs",
      "jix-py/src/ops/elementwise/casting.rs",
      "jix-py/src/ops/shape_ops.rs",
      "jix-py/src/ops/elementwise/select.rs",
      "jix-py/src/ops/as_array.rs"
    ],
    "focus": [
      "NEW #134 (K221 fix): __setitem__ inner-shape branch (array.rs:959-982). It casts to the base dtype, then numpy(copy=None), np.broadcast_to, ascontiguousarray and plain_from_numpy. Compare it with numpy semantics for value.ndim() < inner ndim (saturating_sub), zero-stride broadcast views, struct bases, scalars, and a jix Array of the base dtype (which takes the other branch).",
      "CHANGED #134: the same-thread read-while-writing Err is gone, so shares_storage_impl / visit_storages (misc.rs:41-86) is the only guard against a[...] = f(a). Does every storage's info() list all inputs (e.g. a poisoned RwLock)? Lock scopes now hold several read locks at once: are there new deadlocks between a lazy reader and setitem in other threads?",
      "NEW #132: readonly (1042-1050) and the in-place dunders (1531-1597, 2352-2357). Can any path still hand out a mutable alias? (asarray(a, dtype=a.dtype) and cast(a, a.dtype) are intended.) Is the error text actionable, given that it suggests a[...] = a + b, which raises ValueError?",
      "Fast-path guard order and preconditions (994-1002). The downcast_variant_ref guard is taken before the may_lock test. cast_safe now transmutes equivalent dtypes. assign_ndarray_ptr requires no overlap and no concurrent write: which of these does numpy-backed value memory not establish?",
      "Pickle (pickle.rs): read_size is now always stored (29). _unpickle_array validation of untrusted args under Strict archive validation; the plain dtype param equivalence check; protocol-5 buffers aliased by an immutable Plain; the CHANGED visited set in misc.rs (fat-pointer keys, lifetime transmute, ZST nodes)."
    ]
  },
  {
    "id": "py-core-archive-params",
    "ctx": [
      "py-core",
      "codec-archive"
    ],
    "title": "read_array/write_array, the PyReader/PyWriter adapters, jix.compact params parsing, error mapping",
    "files": [
      "jix-py/src/archive.rs:1-517",
      "jix-py/src/array.rs:2036-2350",
      "jix-py/src/util.rs:73-131",
      "jix-py/src/lib.rs:1-104"
    ],
    "consult": [
      "jix/src/archive/array.rs",
      "jix/src/archive/mod.rs",
      "jix/src/storage/params.rs",
      "jix/src/codec/filter.rs",
      "jix/src/util/permutation.rs",
      "jix/src/storage/lock.rs",
      "jix/src/context.rs"
    ],
    "focus": [
      "CHANGED #132: write_array to a file-like is now detached (archive.rs:314-322). PyWriter (418-512) holds Py<PyAny>, attaches per write/seek/tell/flush call, and passes bytes. While attached, core may hold a variant guard or a lock scope on the array being written. Which callbacks deadlock (a K207 residual: callback_read still hangs at e74c976)? Is BufWriter drop/into_parts on the error path sound, and do the i128 seek offsets match the old behavior?",
      "NEW #131: filter option parsing in resolve_array_params (array.rs:2252-2346). Check the FilterArg str|(str, dict) forms, delta dim as u8 (OverflowError vs TypeError), dim-permute DimPermutation validation deferred to compaction, split_byte_planes, and unknown options. Do the allowed key lists in compact (2181-2189) and write_array (archive.rs:267-279) match the docs, and is the write_array doc's group-reset sentence (227-229) stale?",
      "read_array: the attached file-like branch and the BufReader read-ahead seek back (157-161), the mmap branch safety (133-135), and mutable+mmap rejection. The path branch of write_array with create_new/append and revert on failure (300-312).",
      "IntoPyResult (util.rs:87-131): PyErr cloning via Python::attach inside detached closures, and the error-kind mapping for the new filter and lock errors."
    ]
  },
  {
    "id": "py-core-dtype-surface",
    "ctx": [
      "py-core"
    ],
    "title": "dtype mapping, type hints, util helpers, Array properties and operator forwarders",
    "files": [
      "jix-py/src/dtype.rs:1-231",
      "jix-py/src/type_hint.rs:1-266",
      "jix-py/src/util.rs:231-432",
      "jix-py/src/array.rs:460-578",
      "jix-py/src/array.rs:1102-1135",
      "jix-py/src/array.rs:1192-1530",
      "jix-py/src/array.rs:1599-2034",
      "jix-py/src/array.rs:2359-2383"
    ],
    "consult": [
      "jix/src/dtype.rs",
      "jix-py/src/ops/as_array.rs",
      "jix-py/src/ops/elementwise/casting.rs",
      "jix-py/src/ops/common/dtype_promote.rs",
      "jix-py/src/ops/common/dispatch.rs",
      "jix-py/src/ops/reduction.rs"
    ],
    "focus": [
      "CHANGED #132 (K219): dtype_from_numpy now rejects struct fields not in offset order (dtype.rs:215-219, non-strict is_sorted_by_key). Does dtype_to_numpy -> dtype_from_numpy round-trip for nested, aligned/packed and subarray structs? Check the debug asserts (225-229) on i686 (K8).",
      "CHANGED #134: equivalent (alignment-only-different) struct dtypes are transmuted in cast_impl/cast_safe and promotion. Is the cached numpy descr (OnceLock, set_numpy_dtype_if_missing / copy_numpy_dtype_from) still consistent with the array's dtype after such a transmute or a no-op shortcut?",
      "Type-hint extractors (Dim i32, ShapeLen i64, ItemOrTuple tuple-only, NumpyDtype) reject bool and overflow correctly; normalize_dim* negative-axis handling; array_try_from_fn/array_try_map drop guards on early error with Operand (needs_drop).",
      "Operator forwarders: binary_op_builtin NotImplemented rules (2359-2383), reflected ops, the __pos__ readonly change, __bool__/__iter__/__contains__ on 0-d and lock-holding arrays, and that every forwarder that may read a lock-holding array detaches."
    ]
  },
  {
    "id": "util-memory-buffer-pool-noalias",
    "ctx": [
      "util-memory",
      "storage-core"
    ],
    "title": "Buffer, BufferPool, FxHasher, huge-page hint, AlternatingBuffers, cast_slice and the noalias pointer wrappers",
    "files": [
      "jix/src/util/buf.rs:1-72",
      "jix/src/util/buf_pool.rs:1-99",
      "jix/src/util/hash.rs:1-29",
      "jix/src/util/page_size.rs:1-41",
      "jix/src/util/mod.rs:200-221",
      "jix/src/util/mod.rs:289-403",
      "jix/src/util/mod.rs:686-845"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/context.rs",
      "jix/src/codec/mod.rs",
      "jix/src/codec/bit_shuffle.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/ops/elementwise/select.rs",
      "jix/src/ops/reduction/common.rs",
      "jix/src/array/read.rs",
      "jix/src/array/compact.rs",
      "jix/src/storage/compact/write.rs",
      "jix/src/util/nd_copy.rs",
      "jix/src/storage/lock.rs",
      "jix/src/dtype.rs"
    ],
    "focus": [
      "NEW #133 Buffer (buf.rs): is every Layout valid, and the same at alloc and Drop on every path (cap-0 dangling pointer, align_other classes, 32-byte cache line on armv7)? Are Send / Sync sound, given that as_ptr from &self carries write-capable provenance?",
      "NEW #133: Buffer::new is now safe and crate-wide, and return_buf files any alignment <= CACHE_LINE_SIZE into align_standard without a check. Can a non-pool or under-aligned Buffer (array/read.rs:376 is the only production one today) enter a free list and later be handed out for a stricter request?",
      "Manual returns (#110, renamed in #133): is any Buffer returned (return_buf / return_buf_strided / return_shared / Operand::return_buf_to) while a pointer, cursor or re-strided view derived from it is still used? Is one pooled while an Arc clone is alive, or is the returned buffer the one a pull forwarder just put in the caller's slot?",
      "Is the Arc<Buffer> read cache really read-only: into_shared after a writable pointer escaped, and evictions at context.rs:351-358 / :396-399 while a consumer still holds the region?",
      "CHANGED #133 Tree Borrows: pool-backed StridedBuf::data()/data_mut() (storage/buf.rs:273-300) reborrow the whole Buffer through as_slice/as_mut_slice on every call. Is a pointer taken from data_mut()/data_ptr_mut()/as_mut_slice().as_mut_ptr() ever written after another retag of the same Buffer (data(), is_contiguous*, data_ptr())?",
      "CHANGED #133 PtrNoalias / PtrMutNoalias now hold &[u8; 0] and carry no span. For each new / from_slice / bytes_offset caller: does the aliasing claim hold for the callee's whole run (reduction state in out, select x-in-out, pipeline dst vs cursors, Plain write over a pulled view), and is every access inside the allocation?",
      "#133 removed the span <= length check from check_out_buf_impl. Can the size passed to allocate wrap (32-bit products) or come out smaller than the strides put on the buffer (alloc_out_buf, Staging, reduction state), now that nothing compares them? Is every byte written before it is read?",
      "With the multi-filter pipelines of #131 (Delta, DimPermute): is AlternatingBuffers' parity right in Encoder / Decoder, and is its raw-pointer reborrow in edit() sound? Is advise_huge_pages' range math correct for array/read.rs:215 over a permuted ndarray::Array::uninit?"
    ]
  },
  {
    "id": "util-memory-arrayvec-bitmap-permutation-cache",
    "ctx": [
      "util-memory"
    ],
    "title": "ArrayVec / DimArray, DimBitmap, DimPermutation, branch hints and CPU cache detection",
    "files": [
      "jix/src/util/arrayvec.rs:1-609",
      "jix/src/util/bitmap.rs:1-145",
      "jix/src/util/permutation.rs:1-125",
      "jix/src/util/hint.rs:1-23",
      "jix/src/util/cpu_cache.rs:1-326"
    ],
    "consult": [
      "jix/src/dimension.rs",
      "jix/src/dtype.rs",
      "jix/src/codec/filter.rs",
      "jix/src/codec/dim_permute.rs",
      "jix/src/archive/block.rs",
      "jix/src/storage/params.rs",
      "jix/src/ops/shape_ops/stack.rs",
      "jix/src/ops/shape_ops/insert_dim.rs",
      "jix/src/storage/info.rs",
      "jix-py/src/array.rs"
    ],
    "focus": [
      "NEW #131 DimPermutation::try_from_iter: does it reject every non-permutation (gaps, duplicates, dims >= 8, more than 8 items)? Is the repr canonical, so that ndim()'s assert_unchecked, get, inverse and the derived Eq / Hash are sound for the public type built from Python lists (jix-py array.rs:2321) and archive bytes (archive/block.rs:347)?",
      "NEW #131 DimBitmap::count_ones / highest: do they stay correct if bits above len could be set (FromIterator, insert going from len 7 to 8, set), and does every mutator keep the high bits zero?",
      "Can any path store len > CAP or count an uninitialized slot (set_len, the extend guard on panic, the Clone guard, IntoIter next / next_back interplay), given that len() asserts it unchecked?",
      "NEW #131 ArrayVecs of drop-glue T (FilterLayoutOwned holds a Dtype, codec/filter.rs:128-175): are the truncate / Drop / Clone-guard / IntoIter drop paths correct with a panicking clone or drop?",
      "Is insert's shift arithmetic right at index == len and when full? Is insert_first_const correct in const eval (CAP 4 inner shapes)? Are ZSTs handled in extend / Clone / IntoIter, and what happens to the release-mode truncation in extend_from_slice?",
      "Cache detection: what happens with 0, garbage or duplicate sysfs values, and with parse_size overflow on 32-bit? What does storage/params.rs:437-440 do with an unclamped l1_data of 0?",
      "Does anything assume CACHE_LINE_SIZE >= a dtype alignment (it is 32 on armv7, while alignments go up to 32768)?"
    ]
  },
  {
    "id": "util-memory-helpers",
    "ctx": [
      "util-memory"
    ],
    "title": "util/mod.rs helpers: strides, scale_read_shape, SendSync, UnsafeCopy, Unaligned, raw POD I/O, calc_block_end, Func / Sealed",
    "files": [
      "jix/src/util/mod.rs:1-199",
      "jix/src/util/mod.rs:223-288",
      "jix/src/util/mod.rs:405-685",
      "jix/src/util/mod.rs:846-905"
    ],
    "consult": [
      "jix/src/storage/buf.rs",
      "jix/src/storage/plain/mod.rs",
      "jix/src/storage/plain/construct.rs",
      "jix/src/storage/compact/mod.rs",
      "jix/src/archive/block.rs",
      "jix/src/archive/common.rs",
      "jix/src/codec/filter.rs",
      "jix/src/codec/mod.rs",
      "jix/src/storage/params.rs",
      "jix/src/array/compact.rs",
      "jix/src/storage/compact/write.rs"
    ],
    "focus": [
      "NEW #131 UnsafeCopy: is the byte-copy clone of ArrayVec<Filter, 4> sound for every Filter variant and every construction (codec/mod.rs:58, 111, archive/block.rs:448)? The needs_drop const assert at codec/filter.rs:67 is commented out.",
      "CHANGED #132 scale_read_shape hard_max_nitems: does it bound the final tile / chunk on every path (a seed above the max with dims missing from scale_order, the snap step when array_shape > max_shape)? Is isize::MAX / block bytes the right unit for array/compact.rs:238 and storage/compact/write.rs:115? Can the products overflow?",
      "CHANGED #131 strides_for_layout_order(DimPermutation): what happens on an ndim mismatch (checked by debug_assert only), and can acc *= shape[d] overflow when it sizes pool buffers via alloc_out_buf?",
      "SendSync<T> (Send + Sync + Deref for any T): is each use sound, i.e. the Plain data pointer of mutable views (PlainViewMut, jix-py-backed PlainData) and the MmapData slice pointer?",
      "Is value_as_bytes / value_from_io ever called with a padded or invalid-bit-pattern T? Do cast_slice callers ever produce a typed reference over uninit or invalid bytes?",
      "Do default_strides* / Idx::from_u64 truncate on 32-bit? Is try_shape_product correct with zero dims, and are the IterExt::collect_dim_vec assertions correct?",
      "Is calc_block_end ever called with b == 0? Are the Unaligned derives (PartialEq / Eq / Hash, new in #131) on a packed struct correct? Does any unsafe code rely on Sealed / Func beyond the type level?"
    ]
  },
  {
    "id": "util-nd-copier",
    "ctx": [
      "util-nd"
    ],
    "title": "NdCopier, fill_contiguous and the zero-sized noalias pointers they rely on",
    "files": [
      "jix/src/util/nd_copy.rs:1-464",
      "jix/src/util/mod.rs:686-846"
    ],
    "consult": [
      "jix/src/util/nd_iter_unordered.rs",
      "jix/src/dtype.rs",
      "jix/src/storage/buf.rs",
      "jix/src/storage/compact/read.rs",
      "jix/src/storage/compact/write.rs",
      "jix/src/array/compact.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/ops/shape_ops/tile.rs",
      "jix/src/ops/shape_ops/flip.rs",
      "jix/src/ops/shape_ops/repeat.rs",
      "jix/src/ops/sub_dtype.rs",
      "jix/src/codec/dim_permute.rs",
      "jix/src/util/bench_util.rs",
      "bug-hunt/KNOWN.md"
    ],
    "focus": [
      "NEW in #133: the copy contract is now element-wise and bytes_offset is unchecked pointer::add. Does every caller's raw .add() offset (tile.rs:221/261/283, repeat.rs:200-201, flip.rs:161-162, sub_dtype.rs:144) and every yielded offset stay inside one allocation, including for empty sub-regions and lent pull views?",
      "NEW in #131: codec/dim_permute.rs is the first production caller with fully permuted strides over whole blocks. Check sort ties, unit block dims, itemsize 0 or odd, and a permutation length that differs from the block ndim.",
      "Do the assert_unchecked(CONTIG == (stride == size_of T)) sites at nd_copy.rs:248-249 and 306 always see the same strides pick_inner_loop used, on both the 1-d paths (dst stride 0, both strides 0, odd strides) and the n-d paths?",
      "Aligned-kernel selection (base pointers at 117 plus post-coalesce strides at 155-156): is it correct on i686, where align_of u64 is 4, and on armv7/ppc64le (REQUIRE_ALIGNED)?",
      "Untyped routing and the doubling broadcast fill (366-373) for itemsize 0/3/12/24 and (4,2)/(16,16): is n <= filled maintained, and are no bytes outside the elements touched?",
      "CHANGED in #133: fill_contiguous lost its span argument and has no Safety section, and the typed arms read *src even when n == 0. Is any path reachable with n == 0, a null src, or a Staging scratch shorter than n*itemsize?",
      "Does the pre-pass (64-90) agree with the iterator for shape/stride length mismatches and more than 8 dims? Can any mismatch become UB rather than a panic?"
    ]
  },
  {
    "id": "util-nd-iter-unordered",
    "ctx": [
      "util-nd"
    ],
    "title": "NdIterUnordered / NdIterUnorderedDyn: unit-dim drop, stride sort, coalescing, sentinels",
    "files": [
      "jix/src/util/nd_iter_unordered.rs:1-334",
      "jix/src/util/nd_iter_unordered_dyn.rs:1-246"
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
      "Coalescing (131-147; dyn 93-109): can 0 strides, equal strides or an operand excluded by new_with merge two dims when the merged dim is not a bijection for some operand? The check s[d]*shape[d] is an unchecked multiply.",
      "dims_sort_by with None (transparent, non-transitive): does it always produce a permutation, and does any consumer depend on the nesting order (argmax/argmin ties, float folds)?",
      "Sentinels: the all-unit case fakes strides to size, the empty case calls the closure once with len 0, and the single-long-dim case skips the sort. Does every consumer tolerate these (pipeline step_by at 252, reduction return at common.rs:733-735, select.rs:203-214, finalize/empty_run at 1202-1225)?",
      "NEW since #133: consumers turn yielded offsets into pointers with PtrNoalias::new plus pointer::add (select.rs:200-214, reduction/common.rs:771-777, nd_copy n-d paths). Is every yielded offset, including the sentinels' zero offsets for empty regions, an in-allocation address?",
      "Static vs dyn parity (flags, 0 operands, more than 16 operands), and the 2-d manual loop vs the NdIter path in nd_walk_impl: same offsets, same number of calls?",
      "is_strides_aligned covers only strides. Does every consumer also check the base pointer before using aligned access?"
    ]
  },
  {
    "id": "util-nd-iter-ordered",
    "ctx": [
      "util-nd"
    ],
    "title": "NdIter, stride/logical-index extensions and the block offset/size extension",
    "files": [
      "jix/src/util/iter/mod.rs:1-5",
      "jix/src/util/iter/nd.rs:1-520",
      "jix/src/util/iter/block.rs:1-142",
      "jix/src/util/iter/strides.rs:1-172",
      "jix/src/util/mod.rs:196-199",
      "jix/src/util/mod.rs:658-667"
    ],
    "consult": [
      "jix/src/storage/compact/read.rs",
      "jix/src/storage/compact/write.rs",
      "jix/src/array/read.rs",
      "jix/src/array/compact.rs",
      "jix/src/array/construct.rs",
      "jix/src/ops/reduction/common.rs",
      "jix/src/ops/shape_ops/flip.rs",
      "jix/src/ops/shape_ops/slice.rs",
      "jix/src/ops/shape_ops/reshape.rs"
    ],
    "focus": [
      "advance / advance_dim: are carries and wrap notifications reported right-to-left, including the final run-off-the-end step, and do all extensions stay consistent across that step?",
      "Block border math (block.rs:47-125): check every relation of begin, end and b - begin == end, single block, end % b == 0, begin%b != 0 with end in the same block - including the high index that is never visited.",
      "Callers' NdIter bounds vs calc_block_end. NEW: callers moved in #130 (compact/read.rs:245-252, compact/write.rs:138-170 with two extensions). Do their bounds still equal [begin/b, calc_block_end)?",
      "NEW in #132: scale_read_shape gained hard_max_nitems. Can a chunk or block shape reach the block extension as 0 (division and modulo by zero) or differ from the block shape the bounds were computed with?",
      "Stride-offset extensions: from_u64 truncation on 32-bit, usize extensions fed u64 diffs (array/construct.rs:249-251, compact/write.rs:166-169), and whether offsets ever underflow transiently.",
      "0-d and empty ranges, nitems/remaining overflow, and the 3-extension cap (a 4th hits unimplemented!)."
    ]
  },
  {
    "id": "util-nd-arr-sequence",
    "ctx": [
      "util-nd"
    ],
    "title": "ArraySequence adapters (fixed arrays, Vec, slices, 1-12 tuples) and arr_ext inline array helpers",
    "files": [
      "jix/src/util/arr_sequence.rs:1-738",
      "jix/src/util/arr_ext.rs:1-258"
    ],
    "consult": [
      "jix/src/ops/elementwise/map.rs",
      "jix/src/ops/elementwise/pipeline.rs",
      "jix/src/ops/shape_ops/stack.rs",
      "jix/src/ops/shape_ops/concatenate.rs",
      "jix/src/storage/core_trait.rs",
      "jix/src/storage/buf.rs"
    ],
    "focus": [
      "N_OPERANDS must equal exactly what operands() yields for every impl (219, 318, 424, 547, 687). pipeline.rs:134-138 panics on too few operands and only debug_asserts on too many.",
      "Tuple MAX_ITEMSIZE takes the max of the members (688) but holds every member's [Item; N] at once. Is the stack a 12-tuple read uses actually bounded, and is the lane count planned from it?",
      "UnsafeCell scratch (448-465, 571-588): can the user closure in map_multiple re-enter read_bulk_as_iter, or keep an item alive across calls? Are set_len and the writes sound when read_bulk panics?",
      "arr_ext drop/panic safety: InitGuard and DropGuard drop exactly the initialized prefix and the unconsumed tail, with next advanced before f runs.",
      "Empty sequences and out-of-range arr: where are they rejected (map.rs:241-242, stack.rs:65-68, concatenate.rs:72-74), and do any paths bypass those checks?",
      "These files have no new code since 24f9902, but Stack and Concatenate rebuilt their push sub-views in #133 (view_mut_at, view_mut_with_strides). Does each read_data(arr, ..) still get a sub-index inside member arr and a destination view covering exactly that sub-region?"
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
      'Struct dtypes whose alignment exceeds what BufferPool / util::buf::Buffer / mmap provide.',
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
    id: 'concept-lock-scope',
    title: 'Lock scopes since #134: deadlocks and guards held across user code, Python and the GIL',
    ctx: ['storage-mutation', 'array-frontend', 'py-core'],
    start: ['jix/src/storage/lock.rs (LockToken, lock_tree, the read lock scope)', 'jix/src/context.rs (where a scope is opened and closed)', 'grep -n "lock_scope\\|needs_lock_scope\\|fn lock\\b\\|lock_tree\\|may_lock" -r jix/src jix-py/src', 'jix/src/array/read.rs, jix/src/array/compact.rs, jix/src/array/write.rs (entry points that open a scope)', 'jix-py/src/array.rs, jix-py/src/archive.rs (py.detach, PyWriter, __setitem__)'],
    focus: [
      'Enumerate every entry point that opens a lock scope (reads, get, compaction, write_to / write_array, assign_array, numpy(), __setitem__) and every one that should but does not. Is each StorageRwLock locked at most once per scope, whatever the tree shape (one mutable array in several operands, a DAG, StorageAny wrappers, Arc / Rc clones)?',
      'Lock order: #134 takes the read locks of all mutable leaves of a tree. In what order? Can two readers (a + b and b + a) plus a queued writer on each (std RwLock is writer-preferring on Linux) deadlock? Can a reader and a writer (b[...] = a + 1 holds a.read for its source and waits for b.write) deadlock with a third thread? Build the smallest multi-thread repro with a timeout.',
      'What user code runs while a scope holds read guards: map / reduce closures, custom reductions, a Python write() of PyWriter, __array__ or numpy conversions, Drop of user types? A nested read of the same array is fine for a read lock only if no writer is queued: check the writer-preferring case. A nested write deadlocks: which documented and undocumented paths do it?',
      'GIL: is any read lock ever held while waiting for the GIL (py.attach / Python::with_gil inside a detached section, PyWriter), or the GIL held while waiting for a lock (every call listed in CLAUDE.md "Never wait on a storage lock with the GIL held")? Free-threaded builds have no GIL: what replaces it?',
      'Panics and errors inside a scope: are all guards released, is a poisoned lock reported as an error everywhere, and does a scope that fails halfway (one of several locks poisoned) release the ones it took?',
      'Cost: does the scope add per-read overhead or allocations (HashMap / HashSet per read) on the hot path of reads of arrays that never lock (may_lock false)?',
    ],
  },
  {
    id: 'concept-filter-layouts',
    title: 'Filter chains since #131 / #135: Delta, DimPermute, per-byte-plane compression, and filter layouts through every path',
    ctx: ['codec-archive', 'storage-compact', 'storage-mutation', 'shape-ops'],
    start: ['jix/src/codec/mod.rs, jix/src/codec/filter.rs (filter layouts, update_filters_on_shape_op)', 'jix/src/codec/delta.rs, jix/src/codec/dim_permute.rs, jix/src/util/permutation.rs', 'jix/src/storage/params.rs (CodecParams, split_byte_planes, the codec key reset group)', 'jix/src/storage/compact/construct.rs, read.rs, write.rs', 'jix/schema/proto/jix/v1/codec.proto and jix/src/archive/schema/conversions.rs', 'jix-py/src/archive.rs and the Python codec params'],
    focus: [
      'Archive compatibility: jix 0.1.x archives (the format is guaranteed since 0.1.0) must decode identically. Before #131, every filter got the array dtype; since #131, a filter after ByteShuffle / BitShuffle gets a u8 layout. Can a 0.1.x archive with two filters (e.g. a shuffle then another shuffle, or bit-shuffle after byte-shuffle) now decode to wrong bytes? Write an archive with jix at 24f9902 (git worktree) and read it at HEAD.',
      'Every path that carries codec params from a source to a result: compact() of a lazy view, shape ops (reshape, insert_dim, remove_dim, permute_dims, stack, concatenate, slice, broadcast), Compact writes, clone_compact, pickle, write_to / read, compact_with. After a shape op, are Delta dims, DimPermute permutations and byte-plane settings still valid for the new ndim and block shape (dim >= ndim, a permutation of the wrong rank, ByteShuffle needing ndim < 8)?',
      'Decode inverts encode for every dtype and itemsize (1, 2, 3, 12, 16, struct and inner-shape dtypes, bool8, f16, complex), every block shape including partial edge blocks and length-1 dims, every filter order, and split_byte_planes on or off.',
      'Delta (SIMD since #135): wrapping arithmetic per element type, the first element of each row / block, tails shorter than a SIMD vector, unaligned buffers, element types without arithmetic (struct, bool8, f16, complex: what is the delta of those?), and agreement between every SIMD level and the scalar path.',
      'Untrusted parameters from an archive: a Delta dim or DimPermute rank that does not match the array, a filter list longer than any writer produces, plane layouts whose sizes disagree: clean InvalidArchive, never a panic, OOB access or a wrong decode.',
      'Python surface: can every filter and split_byte_planes be set from Python, and do the docs say which keys reset which?',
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
    id: 'dynamic-codec-differential',
    title: 'Round-trip testing of the codec pipeline and filter chains (Rust)',
    ctx: ['codec-archive', 'storage-compact', 'storage-mutation'],
    task: [
      'Write integration tests (jix/tests/hunt_dynamic_codec_<n>.rs) that compact random arrays with random CompactParams - every filter (ByteShuffle, BitShuffle, Delta over each dim, DimPermute with random permutations) in random orders and counts, split_byte_planes on and off, compression levels, and tiny explicit block shapes so blocks are partial - and check the array reads back exactly.',
      'Vary dtypes: every scalar type (with half / num-complex features), bool8, struct dtypes with odd itemsizes (3, 5, 12) and inner shapes, 0-d, length-1 and 0-length dims, up to 8 dims.',
      'Check every path that re-encodes: write_to + read_from (bytes and file, and CompactMmap), clone_compact, compact() of shape-op views (reshape, permute_dims, insert_dim, remove_dim, slice, stack, concatenate, broadcast) of a filtered array, and Compact writes (set, assign_ndarray, assign_array) into a filtered array followed by a full read.',
      'Use proptest or a seeded enumeration; keep each run under a few minutes (debug build).',
      'For every mismatch: shrink it, then trace it to a root cause in the code before reporting.',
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
    items: {
      type: 'array',
      description: 'fix-check units only: one verdict per KNOWN.md item of the unit',
      items: {
        type: 'object',
        properties: {
          k: { type: 'string', description: 'KNOWN.md id, e.g. K201' },
          claimed: { type: 'string', description: 'the status KNOWN.md claims, in a few words' },
          verdict: {
            type: 'string',
            enum: ['fixed', 'fixed-incomplete', 'not-fixed', 'fixed-with-regression', 'documented', 'documented-inaccurate', 'todo-present', 'todo-missing', 'unclear'],
          },
          evidence: { type: 'string', description: 'what you ran and the decisive output (repro result before/after where known)' },
          note: { type: 'string', description: 'what the fix does, and any gap or regression (each gap / regression is also a finding)' },
        },
        required: ['k', 'claimed', 'verdict', 'evidence', 'note'],
      },
    },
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
  if (u.kind === 'fixcheck') {
    const range = A.fixRange || ''
    return `You are checking bug fixes in the jix library, one of several agents working in parallel in this checkout. Run id: ${RUN}.

Read first, in full:
1. bug-hunt/PRIMER.md - how to run experiments, the bar for a finding, and the rules (never modify tracked files; only create new files at the paths it names).
2. ${u.ctx.length ? `${ctxDocs(u)} - subsystem contracts and intentional behaviors (written before these fixes: where they disagree with the code, the code wins).` : 'The docs in bug-hunt/context/ for the code your items touch.'}
3. Your items' entries in bug-hunt/KNOWN.md: each Status line says what the maintainers decided and, for a fix, the subject of the commit that fixed it.
4. bug-hunt/report/BUG_FIX_BRANCH.md - the maintainers' list of these items, and the changes they expect to cost performance.

Your unit: ${u.id} - ${u.title}
Items: ${u.items.join(', ')}
${u.note ? `Note: ${u.note}\n` : ''}The fixes are in ${range || 'the recent commits on main'}: \`git log --format='%h %s' ${range || '-20'}\` lists the commits; a squashed PR's message lists the subjects of the commits it squashed, and \`git log -S <code> ${range}\` / \`git log -L\` on the code a write-up names finds the change. Read every fix diff in full.
${FOCUS}
For each item:
1. Read its write-up bug-hunt/report/findings/<K>.md (what went wrong, and every trigger and variant it names) and its repros in bug-hunt/report/repros/ (repro_<k>*.rs, <K>*.py; each header says how to run it).
2. Re-run every repro of the item at the current HEAD. Rust: copy it to jix/tests/${huntTest(u).replace('<n>', '<k>')}.rs (<k> = the item id), run \`cargo test --manifest-path jix/Cargo.toml --all-features --test <name> -- --nocapture --test-threads=1\`, then delete the copy. If the API changed, port the repro minimally and say so. Python: \`.venv/bin/python -I bug-hunt/report/repros/<K>.py\`, run from ${RUN_DIR}/scratch/. 32-bit items: \`bug-hunt/tools/cargo-i686 test ...\` with the same arguments. Miri (\`python jix/run_miri.py --all-features --test <name> -- --exact <test>\`) is very slow: at most one run, on one tiny test, and only for a memory-safety claim a native run cannot show. All agents share one container's memory (about 15 GB), and the kernel kills processes when it runs out: keep repro sizes small and do not run a test you expect to allocate several GB.
3. Review the fix:
   - fixed: does it remove the root cause, or only the trigger the repro uses? Try the write-up's other triggers and variants, the same pattern at sibling sites (other storages, ops and entry points, Rust and Python), and edge inputs of the new code (empty / 0-d / huge shapes, 32-bit, broadcast, strided, mutable or locked arrays). Does the new code add a defect: a panic or overflow, a wrong result, an error on valid input, unsafe code whose precondition is not established, a broken contract that another module relies on, or a performance cliff far worse than BUG_FIX_BRANCH.md describes? Do the new tests check what they claim?
   - documented: is the documentation there (rustdoc, Python docstrings, docs/), and does it describe the actual behavior accurately and completely?
   - a TODO in the code: is it at the defect, and does it describe the defect accurately?
   - Decisions such as wont-fix or intended are the maintainers' call: do not argue them.
4. Return a verdict for every item in \`items\`. Report each incomplete fix, gap or regression ALSO as a finding (the usual schema, with the KNOWN id in the title, e.g. "K203 fix incomplete: ..."), with your evidence: verifiers will try to refute it and build its repro. Scratch files: ${scratch}.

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
  ...(A.fixcheck || []).map(u => ({ ctx: [], ...u, kind: 'fixcheck' })),
]
const selected = ALL.filter(u => KINDS.includes(u.kind) && (!A.units || A.units.some(p => u.id.startsWith(p))) && !(A.skip || []).some(p => u.id.startsWith(p)))
if (!selected.length) {
  log(`No units match units=${JSON.stringify(A.units)} kinds=${JSON.stringify(KINDS)}. Unit ids: ${ALL.map(u => u.id).join(', ')}`)
  return { runId: RUN, error: 'no units selected' }
}
log(`Run ${RUN}: ${selected.length} hunters (${['module', 'concept', 'dynamic', 'fixcheck'].map(k => `${selected.filter(u => u.kind === k).length} ${k}`).join(', ')})`)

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

Below is one JSON finding per line (field "i" is its index). Group findings that describe the SAME root defect - the same faulty code, even if reported through different triggers, symptoms or locations. Different defects in the same function are different groups. When unsure whether two share a root cause, open the code and check. Set "known" to the KNOWN.md id when a group is an already-known issue and adds no new trigger, else "". A finding that a KNOWN.md item marked fixed is not fixed, that its fix is incomplete, or that a fix caused a regression is new: keep "known" empty for it. Every index must appear in exactly one group.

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
const fixItems = done.filter(h => h.unit.kind === 'fixcheck').flatMap(h => (h.items || []).map(it => ({ unit: h.unit.id, ...it })))
const fixMissing = selected.filter(u => u.kind === 'fixcheck').flatMap(u => u.items.filter(k => !fixItems.some(it => it.k === k)))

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
${fixItems.length || fixMissing.length ? `7. Fix check: a table of every fix-check item (K-id, claimed status, verdict, one-line evidence), then per item whose verdict is not fixed / documented / todo-present a 2-3 line summary naming the finding ID it became, if any. Items with no verdict: ${JSON.stringify(fixMissing)}.
` : ''}
Before writing the report, clean up this run's test files in jix/tests/ so the crate's test suite stays clean: mkdir -p ${RUN_DIR}/repros, MOVE every jix/tests/repro_${RS}__*.rs into ${RUN_DIR}/repros/ (keep the file names), and delete jix/tests/hunt_${RS}__*.rs (hunter scratch). Touch no other file in jix/tests/ - other runs may be using them. Also free the disk these tests used: delete jix/target/debug/deps/{repro,hunt}_${RS}__* and target-i686/i686-unknown-linux-musl/debug/deps/{repro,hunt}_${RS}__* (test binaries), the matching .fingerprint/{repro,hunt}_${RS}__* dirs next to deps/, and any scratch/target-* dirs under ${RUN_DIR}/scratch/. Python repros are already in ${RUN_DIR}/repros/. In the report, say how to re-run a repro: copy it back to jix/tests/ and run \`cargo test --manifest-path jix/Cargo.toml --all-features --test <name>\`. Do not modify tracked files.

Verified findings:
${JSON.stringify(summary, null, 1)}

Unverified findings:
${JSON.stringify(unverified, null, 1)}

Hunter coverage:
${JSON.stringify(coverage, null, 1)}${fixItems.length ? `

Fix-check verdicts:
${JSON.stringify(fixItems, null, 1)}` : ''}`, { label: 'report', phase: 'Report' }, seedReport)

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
  fixcheck: fixItems,
  fixcheckMissing: fixMissing,
  reportMarkdown: typeof report === 'string' ? report.replace(/^```(?:markdown)?\n([\s\S]*)\n```\s*$/, '$1') : '',
}
