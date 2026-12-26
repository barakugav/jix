# jix bug hunt - consolidated report

- Date: 2026-12-26. This report unions every scan so far and keeps only the issues still open at main `e74c976` (#135): the 2026-10/11 scans (14 runs over main after #84-#107), the 2026-12 scans (9 runs over the code #108-#129 added or changed), and the 2026-12-25 runs over #130-#135 (2 fix-check runs and 5 scans). 52 items: 10 from the earlier reports, 42 new.

- Re-check: the 69 items the previous report kept (at `24f9902`, #129) were re-checked at `e74c976` on 2026-12-25 by two fix-check runs (`2026-12-25-fixcheck-1`, `-2`). For each of the 52 items that branch `bug-fix` marked fixed, documented or given a TODO, a fix-check unit re-ran the old repro (ported where #130-#135 broke it) and read the fix commit; section 7 has the verdict per item. 45 are fixed: 33 fully, 8 incompletely and 4 with a regression, and each remainder or regression is a new item (K243-K254, K256, K259-K264, K270). K116 is not fixed (its fix commit is not on main), K205 and K230 have TODOs in the code, and K179, K190 (inaccurately: K264), K210 and K217 (incompletely: K253) are documented. The other 17 were not claimed fixed: 7 stay open and are tracked in `todo.md` (K8, K69, K71, K77, K108, K158, K181), 8 were decided wont-fix and 2 intended (K184, K225). So 10 old items stay below. Every new item's repro was re-run by hand at `e74c976` after the last run (see "Re-running a repro" in section 2).

- Scope: the first 14 runs (pilot, trial2, batch3-batch6, after #84-#92) ran each of the 60 hunter units once; the six 6-unit batches of batch 7 (after #105) re-ran the 36 units over code new or changed in #94-#105; two 6-unit scans covered #106 / #107; nine 6-unit scans covered #108-#129 (after a bug-hunt-map run regenerated the context docs). For #130-#135 (`24f9902..e74c976`: the split of `storage/compact/*`, the Delta / DimPermute filters and per-byte-plane compression, about 40 fixes, element-only strided borrows under Tree Borrows, the lock held for a whole read, Delta SIMD) the context docs were regenerated again (run `2026-12-25-map-135`), then two fix-check runs (12 units, 6 of them hunter units over the new filter and lock code) and five 6-unit scans (`2026-12-25-scan-135-1` to `-5`, 30 hunter units) covered every file the six commits changed. Section 1 lists the runs and section 5 their units.

- Process: each run went Hunt, then Dedup, then Verify (an adversarial verifier per finding, which first tried to refute it, then built a repro), then Report; a fix-check unit instead re-ran an item's repro and reviewed its fix, giving a verdict per item. Severity follows the table in `bug-hunt/PRIMER.md`. Every finding was then triaged into `KNOWN.md`. The consolidations dropped every entry fixed by #86-#135 (205, plus K154, merged into K185) and those judged intended (14), wont-fix (10) or documented (2), which stay in `KNOWN.md` so later runs do not re-file them; they kept the 52 below. Every finding of the 2026-12-25 runs was confirmed, and one (K279: Strict validation rejects overlapping or deduplicated block locations) was judged intended; none was refuted.

## 1. Summary

| verdict | count |
|---------|------:|
| confirmed | 52 |
| plausible | 0 |
| refuted | 0 (not listed, see section 4) |
| intended | 0 (not listed, see section 4) |
| unverified | 0 |

| severity (confirmed + plausible) | count | IDs |
|----------|------:|-----|
| critical | 0 | - |
| high | 1 | K255 |
| medium | 9 | K8, K69, K71, K77, K116, K242, K243, K249, K268 |
| low | 42 | K108, K158, K181, K205, K230, K244, K245, K246, K247, K248, K250, K251, K252, K253, K254, K256, K257, K258, K259, K260, K261, K262, K263, K264, K265, K266, K267, K269, K270, K271, K272, K273, K274, K275, K276, K277, K278, K280, K281, K282, K283, K284 |

By category:
- questionable-semantics: 12 (K181, K250, K251, K252, K257, K259, K260, K262, K264, K267, K274, K282).
- resource: 11 (K116, K158, K230, K247, K248, K254, K265, K269, K270, K272, K275).
- error-handling: 8 (K205, K253, K256, K263, K273, K278, K280, K281).
- wrong-result: 4 (K255, K71, K108, K266).
- memory-safety: 2 (K268, K271).
- panic: 2 (K243, K277).
- pathological-performance: 2 (K69, K77).
- unsound-api: 2 (K283, K284).
- concurrency: 1 (K244).
- deadlock: 1 (K242).
- doc-drift: 1 (K246).
- latent-hazard: 1 (K258).
- other: 1 (K245).
- other (macro hygiene): 1 (K261).
- overflow: 1 (K249).
- portability: 1 (K8).
- unsafe-contract: 1 (K276).

Reachability:
- Python API only: 8 (K181, K250, K260, K263, K264, K267, K274, K282).
- Public Rust API only (not from Python): 16 (K77, K243, K246, K247, K251, K253, K259, K261, K266, K268, K271, K273, K276, K277, K280, K284). Of these, K246, K271, K273, K276 and K284 need user `unsafe` code (a missing or incomplete Safety section, or a raw pointer written through); K247 needs a user impl of a public scalar-op trait; K266 needs a semver-compatible fearless_simd release that changes an out-of-range swizzle; K243, K253 and K268 are reached from safe code.
- 32-bit targets only: 4 (K8 on i686 Linux; K248, K262, K265 on any 32-bit target, K262 and K265 including the x86 / armv7 Python wheels). REQUIRE_ALIGNED targets only (armv7, ppc64le): K254.
- Crate-internal, latent (no public path breaks the precondition today): K258, K283.
- The rest (21) reach through the public Rust API and through Python as well.

Runs (all found items, and which of them are still open):

| run | code | units | findings | still open |
|-----|------|------:|---------:|------------|
| 2026-10-21-pilot | main before #85 | 4 | 13 | K8 |
| 2026-10-22-trial2 | after #86 | 8 | 26 (+2 intended) | - |
| 2026-10-23-batch3 | after #87 | 8 | 22 (+2 intended) | - |
| 2026-10-24-batch4 | after #90 | 8 | 18 | K69, K71, K77 |
| 2026-10-27-batch5 | after #91 | 12 | 23 | - |
| 2026-10-29-batch6 | after #92 | 20 | 42 (+2 intended) | K116 |
| 2026-11-15-batch7-1 | after #105 | 6 | 7 | K158 |
| 2026-11-15-batch7-2 | after #105 | 6 | 3 | - |
| 2026-11-15-batch7-3 | after #105 | 6 | 5 | - |
| 2026-11-15-batch7-4 | after #105 | 6 | 1 (+3 intended) | - |
| 2026-11-15-batch7-5 | after #105 | 6 | 10 (+1 intended) | K181 |
| 2026-11-16-batch7-6 | after #105 | 6 | 1 | - |
| (by hand, while rebasing) | after #92 | - | 2 | K108 |
| 2026-11-16-scan-106-107 | after #107 | 6 | 7 (+1 intended) | - |
| 2026-11-17-scan-106-107-b | after #107 | 6 | 9 | - |
| 2026-12-10-scan-129-1 | after #129 | 6 | 11 | K205 |
| 2026-12-10-scan-129-2 | after #129 | 6 | 6 | - |
| 2026-12-10-scan-129-3 | after #129 | 6 | 4 (3 also found by scan-129-2) | - |
| 2026-12-11-scan-129-4 | after #129 | 6 | 9 | - |
| 2026-12-11-scan-129-5 | after #129 | 6 | 3 | K230 |
| 2026-12-11-scan-129-6 | after #129 | 6 | 6 | - |
| 2026-12-11-scan-129-7 | after #129 | 6 | 1 | - |
| 2026-12-11-scan-129-8 | after #129 | 6 | 2 | - |
| 2026-12-11-scan-129-9 | after #129 | 6 | 2 | - |
| 2026-12-25-fixcheck-1 | after #135 | 6 (fix-check) | 13 (+ verdicts on 33 items) | K242, K243, K244, K245, K246, K247, K248, K249, K250, K251, K252, K253, K254 |
| 2026-12-25-fixcheck-2 | after #135 | 6 (3 fix-check, 3 hunter) | 13 (+ verdicts on 19 items) | K255, K256, K257, K258, K259, K260, K261, K262, K263, K264, K265, K266, K267 |
| 2026-12-25-scan-135-1 | after #135 | 6 | 4 | K268, K269, K270, K271 |
| 2026-12-25-scan-135-2 | after #135 | 6 | 3 | K272, K273, K274 |
| 2026-12-25-scan-135-3 | after #135 | 6 | 4 (+1 intended) | K275, K276, K277, K278 |
| 2026-12-25-scan-135-4 | after #135 | 6 | 4 | K280, K281, K282, K283 |
| 2026-12-25-scan-135-5 | after #135 | 6 | 1 | K284 |

Runs without a hunt are not in the table: `2026-12-10-map-129` and `2026-12-25-map-135` regenerated the context docs for #108-#129 and #130-#135, and `2026-12-10-reverify-129` re-checked the 36 items of the report before last.

Themes:
- High severity (1): K255. #131 changed what a filter after a ByteShuffle / BitShuffle works on (a u8 layout instead of the array dtype), with no archive format change and no version gate. So jix 0.1.0 / 0.1.1 archives with a multi-filter chain read back on main as wrong values with Ok, 8-dim ones fail to load, and main's files read wrong in 0.1.1. The default `[ByteShuffle]` chain is unaffected. The five high items of the previous report (K109, K111, K201, K202, K240) are fixed at `e74c976`; K246 is a doc-only remnant of K111.
- The #134 lock scope (a read holds the read locks of every mutable array in its tree for the whole read) fixed the torn reads of K211 / K214, but: two reads and writes over the same arrays deadlock, since the locks are taken in DFS order with no global order (K242, medium); `LockScope::drop` releases the guards in hash order, so a lock nested by value in another can be released outer-first, which is UB under Miri (K268, medium); user code run during a read (map closures, the Write sink of `write_to`, Python's file-like `write()`) runs under the read locks (K244; K245, the wider K207 residual); a nested read on the same Context skips its scope (K259); and the scope locks every array in the tree, even ones the region never reads (K269).
- The #131 filters and per-byte-plane compression: besides K255, shape ops reset Delta / DimPermute but not a non-last ByteShuffle, so compacting a valid higher-dim view fails (K256, K278); malformed filter chains or headers fail with API error kinds, not InvalidArchive (K257, K281), and out-of-range filter options raise a bare OverflowError (K274); Delta's length check and its SIMD swizzle are latent hazards (K258, K266); the `needs_drop` guard of `UnsafeCopy<Filter>` is commented out (K283); `write_to_file` lost its absolute path (K280).
- Fixes of #132 that are incomplete (section 7): K209 (K243, medium: Clone of an empty owned Plain still panics), K218 (K249, medium: the new SubDtype tiling threshold overflows u64), K207 (K245), K111 (K246, doc), K231 (K247: the splat limit is per op, not per pipeline), K194 (K248, 32-bit), K227 (K250), K213 (K251, a regression), K222 (K252), K217 (K253, doc), K238 (K254, REQUIRE_ALIGNED targets), K211 (K259), K219 (K260), K235 (K261), K195 (K262, 32-bit), K221 (K263, K267), K190 (K264, doc), K206 (K270, the location-table reservation is still infallible).
- Allocation failures that abort instead of returning Err: K265 (32-bit, 1 GiB blocks), K270 (clone of an mmapped array), K272 (`to_plain`); K277 panics on a LayoutError. Untrusted streams: a crafted archive rewinds the stream, so a read-until-EOF loop never ends (K275).
- Unsafe contracts after #133 (element-only strided borrows): `write_data_fn`'s Safety section does not forbid a source from writing past its sub-region, and nothing checks it any more (K284); `new_struct_borrowed_unchecked` has no Safety section (K276); a pool-backed buffer's write pointer is frozen by a later read under Tree Borrows (K271).
- Older items, unchanged at #135: deep op chains recurse (K116, medium: its fix commit is not on main) and copy cache-id sets (K158); K8 (i686 alignment), K69 / K77 (read amplification of split / merge reshapes and stepped slices), K71 (f16 rounding) and K108 (var NaN), K181 (power()'s i32 limit), all tracked in `todo.md`; K205 and K230 (Compact write errors after commit, O(nblocks) per write) have TODOs in the code. Python reads hold the GIL through a block decode (K282).

## 2. Findings

Sorted by severity, then confirmed before plausible, then by ID. Locations are at main `e74c976` (#135).

| ID | severity | verdict | category | title | location | write-up |
|----|----------|---------|----------|-------|----------|----------|
| K255 | high | confirmed | wrong-result | #131 changed what a filter after a ByteShuffle / BitShuffle works on, with no archive format change: jix 0.1.0 / 0.1.1 archives with a multi-filter chain now read back as wrong values with Ok, and 8-dim ones fail to load | `jix/src/codec/filter.rs:180` | [K255](findings/K255.md) |
| K8 | medium | confirmed | portability | i686 Linux: alignment hard-coded to 8 for f64/i64/u64/c128, but the ABI says 4; Python dtype conversion fails and derived-struct archives cannot be read back | `jix/src/dtype.rs:1001` | [K8](findings/K8.md) |
| K69 | medium | confirmed | pathological-performance | Reshape reads every split/merge reshape (flatten, [N]->[a,b], block-aligned splits) one element at a time, decompressing a whole block per element: 400-5000x slower reads | `jix/src/ops/shape_ops/reshape.rs:284` | [K69](findings/K69.md) |
| K71 | medium | confirmed | wrong-result | K28 fix is incomplete: f64 -> f16 via half::f16::from_f64 (no_std software fallback) still mis-rounds on every shipped target except macOS arm64, about 8x as often as the pre-fix f32 double rounding | `jix/src/ops/elementwise/cast.rs:54` | [K71](findings/K71.md) |
| K77 | medium | confirmed | pathological-performance | A stepped Slice over a non-plain inner makes one inner read per output position of the stepped dims, decompressing whole blocks each time: step-2 slices read 200-1500x slower than the whole array | `jix/src/ops/shape_ops/slice.rs:184` | [K77](findings/K77.md) |
| K116 | medium | confirmed | resource | Deep type-erased op chains (every Python op result) recurse once per op level on read and on drop: `x = x + 1` in a loop overflows the native stack (Python SIGSEGV from ~2k levels with the debug extension, ~7k in release; drop from ~30-50k) | `jix/src/storage/core_trait.rs:109` | [K116](findings/K116.md) |
| K242 | medium | confirmed | deadlock | #134 regression: a read holds the read locks of every mutable array in its tree, taken in DFS order with no global order (and assign_array holds the source locks while it waits for the target write lock), so `a + b` / `b + a` readers or `a[...] = b` plus plain writers deadlock | `jix/src/storage/lock.rs:416` | [K242](findings/K242.md) |
| K243 | medium | confirmed | panic | K209 fix incomplete: Clone of an empty owned Plain (from the safe Array::plain_ndarray) panics when its non-zero dims times the itemsize exceed isize::MAX bytes | `jix/src/storage/plain/methods.rs:573` | [K243](findings/K243.md) |
| K249 | medium | confirmed | overflow | SubDtype's K218 tiling threshold `8 * read_size.nitems(inner_itemsize).1` overflows u64 for a 1-byte parent and a read size max >= 2^61: debug panics, release with a max near 2^61 recurses forever and aborts | `jix/src/ops/sub_dtype.rs:124` | [K249](findings/K249.md) |
| K268 | medium | confirmed | memory-safety | #134 regression: LockScope::drop releases the held read guards in hash order, so with a StorageRwLock nested by value in another the outer guard can be released first, and a writer then holds a protected &mut over the inner lock while the reader still unlocks it (UB under Tree Borrows, Miri) | `jix/src/storage/lock.rs:332` | [K268](findings/K268.md) |
| K108 | low | confirmed | wrong-result | var/std of finite data whose deviations overflow returns NaN for 3+ elements (var([1e308, -1e308, 0.0]) = NaN, numpy inf) - the K84 fix partly reverts K67 | `jix/src/ops/reduction/variance.rs:126` | [K108](findings/K108.md) |
| K158 | low | confirmed | resource | Every element-wise op deep-copies the cache-id set of everything below it (#100), so a left-deep lazy chain of n ops holds about n^2/2 ids: memory grows quadratically with chain depth (about 120 MB at 4000 ops, 740 MB at 10000) | `jix/src/storage/params.rs:912` | [K158](findings/K158.md) |
| K181 | low | confirmed | questionable-semantics | `power()` with a float base rejects a Python int exponent outside i32 ("out of bounds for i32"), though the result dtype is float either way and the later (float, float) slot holds it; every other op accepts any i64 int next to a float array | `jix-py/src/ops/elementwise/arith.rs:524` | [K181](findings/K181.md) |
| K205 | low | confirmed | error-handling | Compact write returns Err after it was committed when the post-commit repack (shrink_data -> to_owned) fails on an out-of-bounds block location (Minimal-validated archive); every later write does the same and the garbage is never reclaimed | `jix/src/storage/compact.rs:911` | [K205](findings/K205.md) |
| K230 | low | confirmed | resource | Every Compact write sums all block locations in `shrink_data`, so a one-element `set` or small assign costs O(nblocks) | `jix/src/storage/block.rs:438` | [K230](findings/K230.md) |
| K244 | low | confirmed | concurrency | Since #134, user code run during a read (map closures, the Write sink of write_to / Python write() of write_array on a non-compact source) runs under the read locks, so writing the array from it, or reading it while a writer is queued, hangs (finished before #134; undocumented) | `jix/src/array/compact.rs:183` | [K244](findings/K244.md) |
| K245 | low | confirmed | other | K207 residual is wider than its status and undocumented: a write() of write_array / write_to that only READS the array hangs behind a queued writer; since #134 this also reaches lazy views, mutable Plain and every mutable array in the written tree | `jix-py/src/archive.rs:258` | [K245](findings/K245.md) |
| K246 | low | confirmed | doc-drift | K111 fix incomplete (doc only): compact_ndarray_ptr's Safety still requires the whole strided span (gaps included), while plain_ndarray_ptr, which it calls, requires only the elements | `jix/src/array/construct.rs:127` | [K246](findings/K246.md) |
| K247 | low | confirmed | resource | K231 fix limits the scalar splat per op, not per pipeline: in debug builds 3 chained scalar ops with a 256 B scalar overflow a 2 MiB thread and abort | `jix/src/ops/elementwise/op2_scalar.rs:86` | [K247](findings/K247.md) |
| K248 | low | confirmed | resource | K194 fix incomplete: on 32-bit a SubDtype stays ZeroCopy but materializes the whole region, so a stepped Slice over it pulls its bounding box: 128 MiB for 2 elements at step 2^27, up to 2 GiB - 1 B (and an abort) at larger steps | `jix/src/ops/sub_dtype.rs:78` | [K248](findings/K248.md) |
| K250 | low | confirmed | questionable-semantics | K227 fix gap: the in-place-operator TypeError recommends `a[...] = a op b`, but __setitem__ always rejects that statement with ValueError | `jix-py/src/array.rs:2354` | [K250](findings/K250.md) |
| K251 | low | confirmed | questionable-semantics | K213 fix regression: compact_ndarray_with lost tune's one-block read-size floor, but compact_ndarray_ptr ("same as compact_ndarray_with") and compact_fn_with keep it, so the same data and params give different read sizes, f32 sums and lazy-read speed | `jix/src/array/construct.rs:107` | [K251](findings/K251.md) |
| K252 | low | confirmed | questionable-semantics | K222 fix gap: write_to only checks that the block data starts at or before i64::MAX, so it writes archives that read_from rejects; read_from also rejects an explicit-len archive far below i64::MAX when the stream has a byte past i64::MAX | `jix/src/archive/block.rs:179` | [K252](findings/K252.md) |
| K253 | low | confirmed | error-handling | K217's # Panics doc on Clone for Compact is incomplete: Clone also panics when to_owned's new try_reserve_exact fails, e.g. on a Minimal archive with overlapping in-bounds block locations | `jix/src/storage/compact/construct.rs:313` | [K253](findings/K253.md) |
| K254 | low | confirmed | resource | K238 fix incomplete: on REQUIRE_ALIGNED targets the alignment staging rule still fills 8192 copies of a misaligned wide broadcast (up to 512 MiB per operand per read); a 1-leaf map is enough | `jix/src/ops/elementwise/pipeline.rs:488` | [K254](findings/K254.md) |
| K256 | low | confirmed | error-handling | Shape ops reset only the Delta / DimPermute filters, but a non-last ByteShuffle also needs a block of fewer than 8 dims, so `compact()` / `write_to` of a valid 8-dim view of a 7-dim `[ByteShuffle, BitShuffle]` array fails with InvalidArgument | `jix/src/codec/mod.rs:120` | [K256](findings/K256.md) |
| K257 | low | confirmed | questionable-semantics | An archive whose filter chain does not fit its block shape (Delta dim >= ndim, DimPermute of the wrong rank, a filter after a ByteShuffle of an 8-dim block) fails with ErrorKind::InvalidArgument, not InvalidArchive | `jix/src/codec/filter.rs:199` | [K257](findings/K257.md) |
| K258 | low | confirmed | latent-hazard | Delta checks only `src.len() == dst.len()`, not the length against its layout: a mismatched buffer makes decode return with dst bytes never written (all of them when shorter than one chunk), unlike dim_permute's release assert (latent, crate-internal) | `jix/src/codec/delta.rs:132` | [K258](findings/K258.md) |
| K259 | low | confirmed | questionable-semantics | K211 fix gap: a read nested in another read on the same Context skips its own lock scope, so a mutable array outside the outer tree is locked once per read_data call and the nested read (or nested assign_array copy) is torn by a concurrent write | `jix/src/storage/lock.rs:379` | [K259](findings/K259.md) |
| K260 | low | confirmed | questionable-semantics | NumPy struct field titles are accepted and silently dropped: `asarray(x)` / `compact(x)` / `compact(x, dtype=T)` return an untitled dtype != T, while `asarray(x, dtype=T)` keeps T (K219 fix gap) | `jix-py/src/dtype.rs:198` | [K260](findings/K260.md) |
| K261 | low | confirmed | other (macro hygiene) | `#[derive(Dtyped)]` writes the primitive `usize` as a bare name at the call site, so a user type named `usize` in scope makes a valid named-field struct fail to compile (a K235 sibling the K235 fix did not cover) | `jix-macros/src/lib.rs:147` | [K261](findings/K261.md) |
| K262 | low | confirmed | questionable-semantics | K195 fix incomplete on 32-bit: slice bounds in `[2**31, 2**63)` are still accepted (clamped to the end) on a dim of length `sys.maxsize = 2**31 - 1` | `jix-py/src/util.rs:48` | [K262](findings/K262.md) |
| K263 | low | confirmed | error-handling | K221 fix incomplete: `__setitem__` of an inner-shape dtype array rejects any NumPy value with more than 8 dims, so `m[...] = m.numpy()` fails when outer + inner ndim > 8 | `jix-py/src/array.rs:967` | [K263](findings/K263.md) |
| K264 | low | confirmed | questionable-semantics | K190 doc fix incomplete: write_array's docstring leaves `split_byte_planes` out of the codec keys that reset each other | `jix-py/src/archive.rs:226` | [K264](findings/K264.md) |
| K265 | low | confirmed | resource | 32-bit: tune accepts 1 GiB blocks on every target, but compacting into one holds four ~1 GiB buffers, so the process aborts on allocation failure instead of returning Err; the K185 1-GiB-block repro can therefore never pass | `jix/src/array/compact.rs:253` | [K265](findings/K265.md) |
| K266 | low | confirmed | wrong-result | Delta decode for lags of 16 bytes or less relies on swizzle index 0x80 giving zero, which fearless_simd leaves to the platform, and only a denylist of levels (`emulates_swizzles`) guards it (latent: unreachable with fearless_simd 1.4.0) | `jix/src/codec/delta.rs:322` | [K266](findings/K266.md) |
| K267 | low | confirmed | questionable-semantics | K221 sibling gap: `__setitem__` of an inner-shape dtype array refuses a jix Array value of the base dtype (even a 0-d one), while the same data as NumPy or a Python scalar is accepted | `jix-py/src/array.rs:960` | [K267](findings/K267.md) |
| K269 | low | confirmed | resource | #134 lock scope read-locks every mutable array in the read's tree, even ones the region never reads. A single-element read of a stack/concatenate of N mutable arrays costs O(N), a poisoned untouched array fails the read, and the read waits for writers of untouched arrays | `jix/src/storage/lock.rs:416` | [K269](findings/K269.md) |
| K270 | low | confirmed | resource | BlockTable::to_owned reserves the location-table copy with an infallible Vec::with_capacity right after the fallible data reservation, so clone_compact / Python copy.copy / deepcopy of an mmapped array abort the process (SIGABRT) when the memory left fits the data copy but not the table, where write_to / pickle return Err | `jix/src/storage/compact/construct.rs:98` | [K270](findings/K270.md) |
| K271 | low | confirmed | memory-safety | A write pointer from data_ptr_mut() on a pool-backed StridedBuf is frozen by any later data_ptr() under Tree Borrows; the same code on a borrowed StridedBuf is fine | `jix/src/storage/buf.rs:279` | [K271](findings/K271.md) |
| K272 | low | confirmed | resource | `Array::to_plain` aborts the process (`handle_alloc_error`) when the allocator fails below isize::MAX. Python `.plain()`, `copy.copy` / `copy.deepcopy` of a Plain and unpickling a mutable Plain kill the interpreter, where `numpy()` raises MemoryError | `jix/src/storage/plain/data.rs:60` | [K272](findings/K272.md) |
| K273 | low | confirmed | error-handling | The `# Errors` sections of `PlainBase::new`, `plain_ndarray_ptr` and `plain_ndarray_ptr_mut` leave out the InvalidArgument returned for a null data pointer on a non-empty shape (doc only) | `jix/src/storage/plain/construct.rs:36` | [K273](findings/K273.md) |
| K274 | low | confirmed | questionable-semantics | Filter options skip the params TypeError wrapping: an out-of-range delta `dim` or dim-permute `dims` entry raises a bare OverflowError that names neither the filter nor the option | `jix-py/src/array.rs:2316` | [K274](findings/K274.md) |
| K275 | low | confirmed | resource | A crafted archive with its sections before the TOC moves the stream back to its own start after a successful read, so a read-until-EOF loop of `read_from` / `jix.read_array` never ends | `jix/src/archive/block.rs:373` | [K275](findings/K275.md) |
| K276 | low | confirmed | unsafe-contract | `Dtype::new_struct_borrowed_unchecked` is a `pub const unsafe fn` with no `# Safety` section. The `Dtyped` trait text covers it only inside a `Dtyped` impl, so a struct dtype built directly and passed to the safe `transmute_elements_dyn` makes `SubDtype` read out of bounds | `jix/src/dtype.rs:668` | [K276](findings/K276.md) |
| K277 | low | confirmed | panic | `BufferPool::allocate` unwraps `Layout::from_size_align` at cache-line alignment, so a pull read within CACHE_LINE_SIZE - 1 bytes of isize::MAX passes `check_alloc_size` and then panics with LayoutError instead of returning Err | `jix/src/util/buf_pool.rs:46` | [K277](findings/K277.md) |
| K278 | low | confirmed | error-handling | A K256 trigger the entry does not cover: each extra non-last ByteShuffle lowers the ndim at which an inherited chain fails. So `compact()` / `write_to` of a valid 6-dim view of a 5-dim [ByteShuffle x3, BitShuffle] array (or a 7-dim view of a 6-dim [ByteShuffle x2, BitShuffle] array) returns InvalidArgument | `jix/src/codec/mod.rs:120` | [K278](findings/K278.md) |
| K280 | low | confirmed | error-handling | `write_to_file` deletes its partial archive by the caller's relative path (#131 dropped `std::path::absolute`). If the cwd changes during the write, the cleanup unlinks an unrelated same-named file and leaves the partial archive behind | `jix/src/archive/array.rs:286` | [K280](findings/K280.md) |
| K281 | low | confirmed | error-handling | `read_body` leaves the itemsize, shape-bytes and block-bytes checks to `tune`, so malformed archives fail with UnsupportedDtype / InvalidShapeOperation / InvalidArgument instead of InvalidArchive (new K257 triggers) | `jix/src/archive/array.rs:537` | [K281](findings/K281.md) |
| K282 | low | confirmed | questionable-semantics | `numpy()` / `a[i]` / `item()` keep the GIL for small (<= 512 B) reads of Compact / CompactMmap arrays, yet each read decodes whole blocks, so other Python threads freeze for a full block decode | `jix-py/src/array.rs:823` | [K282](findings/K282.md) |
| K283 | low | confirmed | unsound-api | The `needs_drop` assert that guards `UnsafeCopy<ArrayVec<Filter, 4>>` is commented out, so a future Filter variant with heap data would compile silently and every `CodecParams` clone would double-free it (latent) | `jix/src/codec/filter.rs:67` | [K283](findings/K283.md) |
| K284 | low | confirmed | unsound-api | write_data_fn's Safety section does not forbid a source from writing past its sub-region, and since #133 nothing rejects it: a read of a larger Index into the OutBuf overflows Compact's chunk buffer | `jix/src/storage/core_trait.rs:214` | [K284](findings/K284.md) |

### Bugs

**K255** (high, wrong-result) - In 0.1.0 / 0.1.1 every filter of a chain ran with the array dtype. #131 (2efb80e) made a filter after a non-last ByteShuffle, or after a BitShuffle, run on a u8 layout instead (`compute_filters_input_layout`, filter.rs:163-220). The archive still stores the same filter kinds, there is no version gate, and main still reports 0.1.1. So a 0.1.x file with e.g. `[ByteShuffle, BitShuffle]` and itemsize > 1 reads back as wrong values with Ok, an 8-dim one fails to load, and a file written by main reads as wrong values in real 0.1.1. This breaks the documented compatibility guarantee (lib.rs:365-367, K184). The default `[ByteShuffle]` is unaffected. Repros: `repros/repro_k255.rs` (4 of 5 tests fail, the control passes), `repros/K255.py`.

**K8** (medium).
- **Defect.** `ScalarKind::alignment()` returns 8 for i64/u64/f64/c128 on every target. On i686
  Linux (the shipped manylinux/musllinux x86 wheels) the ABI, Rust `align_of` and numpy all say 4.
- **Effect.**
  - `dtype_to_numpy` requires exact `(itemsize, alignment)` equality, so `.dtype`, `.numpy()`,
    shape ops and `where` raise ValueError for numpy's default dtypes.
  - Derived structs with 8-byte fields write archives that read back as `InvalidArchive`.
- **Evidence.**
  - Rust half: confirmed on a cross-built i686-musl run.
  - Python half: not executed, because no i686 Python was available.
- **Severity.** No UB.

**K71** (medium; Rust and Python).
`half` is built without `std`, so `f16::from_f64` uses its software fallback on every shipped target except aarch64-apple-darwin. The fallback drops the low 32 mantissa bits before rounding: about 5e-4 of uniform random inputs come out 1 ulp off, 8x the pre-fix rate. The original K28 trigger still fails on x86_64 Linux.
The only correctness test is gated to aarch64, and the property oracle calls the same function.
Fix: a correctly rounded f64 -> f16 in jix (round-to-odd to f32, then `from_f32`). Make the test unconditional and give the oracle an independent reference.

**K116** (medium; Python, and Rust via `into_any`).
Every Python op wraps its operands as `IntoType<ArrayStorageAny>`. So `x = x + 1` in a loop builds a type-erased chain, and reads and drops recurse through it, one group of native frames per level.
- The debug extension segfaults at about 2k levels on read and 30-50k levels on drop.
- Release Rust aborts on read at about 7k levels.

There is no depth guard. Memory use stays O(1); only the stack runs out.
Fix: track chain depth in the type-erased wrapper and materialize (or raise) past a threshold. Drop nested `Arc`s iteratively.

**K242** (medium, deadlock) - Since #134 a read takes the read lock of every `StorageRwLock` in its tree, one at a time in DFS order (`lock_tree`, lock.rs:416), and holds them all. `assign_array` opens the source scope (write.rs:210) before it takes the target write lock. std's RwLock lets a queued writer block new readers, so two cases deadlock forever:
- readers of `a + b` and `b + a` with writers queued on both arrays;
- a reader of `a + b`, a thread doing `a[...] = b`, and a writer of `b`.

This is reachable from Python with ordinary code. The documented caveats (lock.rs:34-36, jix-py array.rs:920-924) do not cover it. All 4 Rust tests deadlock at HEAD and pass on the pre-#134 tree. Repros: `repros/repro_k242.rs`, `repros/K242.py`.

**K243** (medium, panic) - `impl Clone for Plain` calls `expect` on `to_plain`. `to_plain` caps the size in bytes, counting a 0 dim as 1, while `PlainBase::new` and `plain_ndarray` cap the number of elements. So `Array::plain_ndarray(Array2::<i16>::zeros((0, 1 << 62))).clone()` panics in safe code with "Failed to clone Plain storage". On i686, `(0, 1 << 30)` triggers it. Rust API only. Repro: `repros/repro_k243.rs`.

**K249** (medium, overflow) - `ReadSize::new` clamps max only to 2^62 - 1, so for a 1-byte parent struct, `8 * nitems(1).1` overflows once max >= 2^61.
- Debug builds panic, in Rust and as a PanicException in Python.
- Release builds with max in [2^61, 2^61 + nitems/8) get a tiny threshold. The read then re-enters `SubDtype::read_data` forever and aborts on a stack overflow.
- This would kill a Python process running a release wheel. That part is argued from the Rust release run, not run on a wheel.

Repros: `repros/repro_k249.rs`, `repros/K249.py`.

**K268** (medium, memory-safety)
- **What happens:** since #134, a read takes its read locks up front and keeps the guards in the context's `HashMap`, keyed by lock id. `StorageRwLock::lock` (lock.rs:166-177) inserts the outer guard first, then locks the inner storage through it. `LockScope::drop` (lock.rs:332) releases the guards with `HashMap::clear`, in FxHash order of the ids. So for a `StorageRwLock<StorageRwLock<S>>` (or a Box / `StorageAnyMut` around the inner lock), the outer guard can be released first.
- **Consequence:** a queued writer then holds a protected `&mut` over the inner lock (`write_data_fn(&mut self)`, lock.rs:191-192) while the reader's inner `read_unlock` still touches its state. That is UB under Tree Borrows, confirmed with Miri. Natively nothing is observable, since only atomics collide. It is Rust-only, because jix-py never nests locks.
- **Suggested fix:** keep the guards in a `Vec` in insertion order and pop from the back. The map then holds only id -> storage pointer.
- **Repro:** `repros/repro_k268.rs` (Miri).

**K108** (low; Rust and Python).
`var([1e308, -1e308, 0.0])` and `var([1e308]*40 + [-1e308]*40)` return NaN; numpy returns inf, and so did jix before #92 (K67). Welford's running mean overflows to -inf on the second item, so the mean and m2 become NaN, and since the K84 fix `finalize` keeps a NaN m2 as NaN to serve NaN / inf inputs. The #107 fix of K166 scales Chan's merge but does not touch Welford's update.
Fix: track a "saw a non-finite input" flag in the state and map a NaN m2 to +inf when it is clear.

**K158** (low; all targets; Python and Rust `into_any` chains).
Since #100 every element-wise op `Arc::make_mut`s the `arrays_to_cache_potentially` set it shares with its input (params.rs:834, :880), deep-copying it. A left-deep chain of n ops, such as `x = x + 1` in a Python loop, therefore holds about n^2/2 ids: about 120 MB at 4000 ops and 740 MB at 10000. Shape ops that call `with_cache_scope` reset the set.

Fix: share the structure, compute `arrays_to_cache` once at read time, or cap the set (it only steers the cache).

**K205** (low; needs an archive read with Minimal validation).
A Compact write commits the new block locations and then calls `shrink_data`. Its `to_owned` fails on an out-of-bounds location that Minimal validation let in. The write then returns Err although it was applied; every later write does the same, and the garbage is never reclaimed.
Fix: make the repack best effort, or decide and run it before the commit.

**K230** (low, resource). Every successful Compact write calls `BlockTable::shrink_data`
(compact.rs:911), which sums `len()` over the whole `blocks_loc` table (block.rs:438-448), so a
one-element `set` costs O(nblocks) and filling an array element by element is quadratic.
Measured with `block_shape=[16]`: 17.6 us per set at 1024 blocks vs 176 us at 262144 (release),
52.7 vs 1239 us (debug); callgrind puts 98.9% of the set instructions in `shrink_data`; `get`
stays flat. It matters mainly with small user block shapes or arrays near 10^5 blocks. Fix: keep
a running `used_bytes` in `BlockTable<Owned>` (deciding the repack before the commit would also
address K205). Repros: `repros/repro_k230.rs` and `repros/K230.py` (both
fail).

**K244** (low, concurrency) - #134 keeps the lock scope alive across the whole read (compact.rs:183, read.rs:516). So a `map` closure, or the `Write` sink of `write_to` on a non-compact source, runs while the read lock is held. In Python this is the `write()` under `jix.write_array(a + 0, f)`. Writing the array from that code deadlocks the thread on itself, and reading it deadlocks behind a queued writer. Before #134 all 4 cases finished, and nothing documents the change. The fix is probably docs, and it overlaps K245. Repros: `repros/repro_k244.rs`, `repros/K244.py`.

**K245** (low, hang + missing docs) - The compact branch of `write_to` holds the read guard across every user `Write::write` (archive/array.rs:363-378). So a Python `write()` that only reads the array, for example `a.numpy()` for logging, hangs as soon as another thread queues `a[...] = v`. KNOWN says this K207 residual is "documented", but no user-facing doc mentions it. #134 also widened it to lazy views, mutable Plain sources and `a + b`. Repros: `repros/K245.py`, `repros/repro_k245.rs`.

**K246** (low, doc drift) - `compact_ndarray_ptr`'s Safety section (construct.rs:127-135) still asks that the whole strided span lie in one allocation and not be written. #133 reworded `plain_ndarray_ptr`, which it calls, to require only the elements. The doc is stricter than needed, so there is no UB, and a Miri Tree Borrows run of the gap-writer case passes. Repro: `repros/repro_k246.rs`.

**K247** (low, resource) - Scalars of 256 B or less are still splatted into `[T2; N]`, with N sized for the array element only (op1.rs:113 ignores T2). For u8 on AVX-512 that is 128 KiB per fused op. In debug builds the `#[inline(always)]` chain shares one stack frame, so 3 chained 256 B scalar ops abort a 2 MiB thread. Release builds are fine. Triggering it needs a user trait impl for a wide type. It has the same shape as K72, which was made wont-fix in debug builds. Repro: `repros/repro_k247.rs`.

**K248** (low, resource, 32-bit) - `SubDtype::new` classes the view ZeroCopy when its parent is ZeroCopy. Since #132, though, its read materializes the whole region when the parent region does not fit (sub_dtype.rs:117-128). A stepped Slice trusts the inner flag (slice.rs:170) and pulls the whole bounding box.
- On i686, a 2-element pull allocates 134217729 B (2 B on x86_64).
- At step 2^30 the allocation aborts under `ulimit -v`.

Repro: `repros/repro_k248.rs`.

**K253** (low, error handling) - `Clone for Compact` is `to_owned().expect(..)`. Since the K206 fix, `to_owned` also fails when `try_reserve_exact` of the summed block lengths fails. A Minimal-validated archive with overlapping in-bounds locations triggers this; Strict validation rejects that archive. The # Panics doc names only out-of-bounds locations. Rust only, since Python uses `clone_compact`. Repro: `repros/repro_k253.rs`.

**K254** (low, resource) - The K238 fix exempted wide broadcasts only from the strided staging rule. The alignment rule (pipeline.rs:488-490) still stages a misaligned 0-stride input and fills it with `chunk_len_max` copies, up to 8192. A broadcast of a packed struct field is enough to trigger it. Rust API only, on REQUIRE_ALIGNED targets such as the shipped armv7 and ppc64le wheels. Shown by simulation; there was no real armv7 run. Repro: `repros/repro_k254.rs`.

**K256** (low, error-handling) - `update_filters_on_shape_op` (codec/mod.rs:120-125) resets inherited filters only when they hold a Delta or a DimPermute. But #131 also forbids any filter after a ByteShuffle on an 8-dim block. So `compact()`, `compact_with(CompactParams::default())` or `write_to(.., default)` of a valid 8-dim insert_dim / reshape / stack view of a 7-dim `[ByteShuffle, BitShuffle]` array fails with InvalidArgument. The view itself reads correctly, and the same pipeline worked before #131. Repros: `repros/repro_k256.rs` (3 of 3 fail), `repros/K256.py`.

**K258** (low, latent-hazard) - `delta::encode` / `decode` check only `src.len() == dst.len()`, and the four decode kernels walk `chunks_exact(chunk)`. So a buffer that does not match its layout leaves dst bytes unwritten (all of them when it is shorter than one chunk), and `Decoder::decode` returns Ok over uninitialized pool memory: the K240 class. dim_permute asserts the length in release; Delta does not. No public path breaks the precondition today; for in-memory tables it rests on a `debug_assert` (construct.rs:236-240). Repro: `repros/F004_internal.rs` (internal, in `scratch/crate-f004`; 3 of 3 fail, incl. a whole Decoder returning Ok with 24 of 24 bytes unwritten).

**K261** (low, macro hygiene) - The derive emits `Itemsize::MAX as usize` with a call-site span (jix-macros/src/lib.rs:147, unchanged since #93). A type named `usize` in the deriving module (an alias, a struct or an import) therefore turns a valid named-field struct into E0308 / E0605. Same class as K235, whose fix removed only the `fields_size` binding; this is the last bare name in the generated code. Fix: `::core::primitive::usize`. Repro: `repros/repro_k261.rs` (does not compile while the bug exists).

**K263** (low, error-handling) - The K221 branch of `__setitem__` wraps a NumPy value with `Operand::from_any` (array.rs:967) before it folds the trailing dims into the inner shape, and that wrapper counts the inner dims against NDIM_MAX. So when outer + inner ndim > 8, every NumPy value that spells out the inner dims is rejected, including the array's own `m[...] = m.numpy()`. The ValueError is clean and the array is unchanged. Repro: `repros/K263.py` (6 cases fail, compact and plain).

**K265** (low, resource) - tune accepts blocks up to 1 GiB (`BLOCK_SIZE_BYTES_MAX`) on every target. But compaction holds the chunk, a gather buffer (allocated even when unused), the compress bound and the encoder's filter tmp at once, about 4x the block bytes, so on 32-bit the 4th allocation fails and the process aborts instead of returning Err. This is why the K185 1-GiB-block repro still aborts; it is not a K185 gap, since the K185 chunk cap is correct. The Compact write path has the same layout (argued from code, not run). Repro: `repros/repro_k265.rs` (i686 only).

**K266** (low, wrong-result, latent) - `decode_within_blocks` (delta.rs:311-359) relies on swizzle index 0x80 giving zero, which fearless_simd documents as platform-dependent. Only the denylist `emulates_swizzles` (SSE2, Fallback) guards it, `Level` is `#[non_exhaustive]`, and jix requires `fearless_simd = "1.4"` with no committed jix/Cargo.lock. Every 1.4.0 level (the newest release) is correct today, but a later 1.x with a new level or a changed swizzle would silently decode wrong values. On the Fallback and SSE2 tokens the kernel fails 390 cases; a copy using `swizzle_dyn_precise` passes on every level. Repro: `repros/F012_internal.rs` (internal, in `scratch/crate-f012`).

**K269** (low, resource)
- **What happens:** `lock_scope_slow` / `lock_tree` (lock.rs:360-374, 416-427) walk `info().dependencies()` over the whole tree and take the read lock of every `StorageRwLock` they reach. `StorageBase::lock` gets no `Index`, so the region is never consulted.
- **Consequences:**
  - One `get` of a stack / concatenate of N mutable arrays costs O(N). In a debug build: 14.9 us at N=16 and 2.56 ms at N=4096, against 4.4 us at both sizes before #134. A row loop is therefore quadratic.
  - A poisoned array that the region never reads fails the read with InternalError.
  - A read waits for writers of arrays it never reads, which widens the K242 / K244 cycles.
  - Python reaches the cost part with ordinary calls (`s = jix.stack(mutable arrays); s[i, 0]`).
- **Suggested fix:** lock lazily on the first `read_data` inside the scope, which keeps #134's per-array snapshot. Alternatively, pass the region to `lock`.
- **Repros:** `repros/repro_k269.rs` (3 of 3 fail at HEAD and 3 of 3 pass on 8924410), `repros/K269.py`.

**K270** (low, resource)
- **What happens:** in `BlockTable::to_owned` (construct.rs:88-98), #132 made the block-data reservation `try_reserve_exact`. The table copy (12 bytes per block) is still `Vec::with_capacity`, which aborts on failure.
- **Consequence:** for a `CompactMmap`, the table lives only in the mapping. When the memory left is in `[data, data + table)`:
  - `clone_compact` (documented as the fallible variant of `Clone`) and Python `copy.copy` / `copy.deepcopy` kill the process;
  - `write_to` / pickle allocate the same table with `BlockLocation::alloc_table` and return Err.
- **Trigger:** an ordinary strict-validated archive is enough. With one-element blocks the table is larger than the data. There is no amplification; this is the K265 class (abort instead of Err).
- **Suggested fix:** `BlockLocation::alloc_table(nblocks)?`, or `try_reserve_exact` mapped to the same error as the data reservation.
- **Repros:** `repros/repro_k270.rs` (aborts), `repros/K270.py`.

**K271** (low, memory-safety)
- **What happens:** for the PoolBuf / PoolBufMut / Shared arms, `StridedBuf::data()` and `data_mut()` (buf.rs:279-280, 291) derive the pointer through `Buffer::as_slice()` / `as_mut_slice()` over the whole capacity (util/buf.rs:46-56). So every call retags.
- **Consequence:** take a pointer from `data_ptr_mut()` and write through it. Any later `data_ptr()`, `is_contiguous()` or `is_contiguous_aligned()` freezes that pointer, and the next write through it is UB under Tree Borrows. The borrowed arms return the stored pointer and are fine.
- **Reach:** it needs user `unsafe` on a pool buffer, such as one from `Array::to_buf_strided`. No internal caller and no Python path hits it.
- **Suggested fix:** `buf.as_ptr().add(offset)` / `as_mut_ptr().add(offset)` with an explicit `offset <= capacity` assert, and document the pointer's stability on `data_ptr_mut`.
- **Repro:** `repros/repro_k271.rs` (Miri).

**K272 (low, confirmed, resource).**
- **What happens:** `PlainDataOwned::alloc` already returns `Result`, but when `std::alloc::alloc` returns null it calls `handle_alloc_error` (data.rs:59-60). `to_plain` checks only `check_alloc_size`, i.e. at most isize::MAX bytes. So a dense copy the allocator refuses (RLIMIT_AS, strict overcommit, or more than RAM + swap) ends in SIGABRT.
- **Who hits it:** in Python, `plain()`, `copy.copy` / `copy.deepcopy` of a Plain, and `_unpickle_array(mutable=True)`. On the same array, `numpy()` raises MemoryError, and `copy.copy` of a Compact returns Err through the K206 fix.
- **Why only low:** `to_ndarray` aborts the same way, and an abort on OOM is the Rust default. The precedents are K270 and K265.
- **Fix:** return Err on a null pointer and map it to MemoryError in jix-py.

**K273 (low, confirmed, doc only).**
- **What happens:** `PlainBase::new` returns `InvalidArgument("Data pointer is null")` when `data` is null and no dim is 0 (construct.rs:68-72). Its `# Errors` list (:36-42) does not mention this. `plain_ndarray_ptr` and `compact_ndarray_ptr` have no `# Errors` section at all, and `plain_ndarray_ptr_mut` lists only the overlap error.
- **Scope:** the behavior is correct and memory-safe. Only the unsafe Rust API can hit it; Python cannot.
- **Fix:** add the missing bullet and document that a null pointer is accepted for an empty shape.

**K275 (low, confirmed, resource).**
- **What happens:** after a successful read, `read_content` seeks to the largest end of the two TOC sections (block.rs:373-381) and ignores the TOC end it has already reached. The sections are only checked to lie inside the archive (common.rs:288-298). So a crafted TOC, for example one with both sections empty at offset 0, leaves the stream at the archive start after an `Ok`.
- **Consequence:** a sequential `Array::read_from` / `jix.read_array` loop never ends, and memory grows without bound if the results are kept.
- **Why low:** only crafted or foreign files trigger it, each call is bounded, and Strict does not catch it.
- **Fix:** seek to the larger of the TOC end and the section ends, or reject under Strict any section that starts before the TOC end.

**K276 (low, confirmed, unsafe-contract).**
- **What happens:** the doc-hidden constructor skips `check_fields` and states no contract. The safe `transmute_elements_dyn` / `Transmute::new_array` check only the itemsize. So a {x: u32 @ 4} dtype of itemsize 4 makes `dtype_sub_field` read past every element: Miri reports UB in NdCopier, called from `SubDtype::read_data` (sub_dtype.rs:149).
- **Second consequence:** with duplicate field names, `write_to` writes an archive that `read_from` then refuses.
- **Scope:** needs user `unsafe` code. Python cannot reach it.
- **Fix:** add a `# Safety` section, or, better, run a const `check_fields` plus the alignment rule in the function's body. Optionally, also bounds-check in `SubDtype::new`.

**K277 (low, confirmed, panic).**
- **What happens:** `check_alloc_size` admits up to isize::MAX bytes, but the pool raises the alignment to the cache line and unwraps the Layout. So a pull read of `isize::MAX - 1` bytes panics with LayoutError instead of returning the documented Err. Two sources show it: a `tile` of a 1-element compact (Tile case C), and a 0-stride `PlainView` behind `StorageRwLock`. Reproduced on x86_64 and i686.
- **Why low:** on 64-bit the neighbouring sizes abort anyway (K272 family). On 32-bit the band is a 63-byte window at 2 GiB.
- **Fix:** tighten the size check by `max(cache line, alignment) - 1`, or make the pool allocation fallible.

**K278 (low, confirmed, error-handling).**
- **What happens:** since #131, a chain with k leading non-last ByteShuffles is valid only on blocks with n + k - 1 < 8 dims. But `update_filters_on_shape_op` resets an inherited chain only when it holds a Delta or a DimPermute. So `insert_dim` / `reshape` / `stack` views keep an invalid chain.
- **Consequence:** the view reads correctly, but `compact()`, `compact_with(default)`, `write_to`, `jix.compact` and `jix.write_array` fail with a misleading "a block of 8 dims" InvalidArgument.
- **Relation to K256:** same root cause as open K256 (k = 1 only), so fold it in there. Of K256's two suggested fixes, only "re-validate the chain on a dummy block of the new ndim" covers this case.

**K280 (low, confirmed, error-handling).** `write_to_file` opens the file with `File::create_new(path)` and, on a failed `write_to`, calls `remove_file(path)` with the same possibly relative path. #131 (2efb80e) removed the `std::path::absolute` that used to come first, so a cwd change mid-write (another thread, or user code such as a `map` closure) deletes a same-named file in the new cwd and leaves the partial archive behind, against the doc. The Python `write_array` still resolves the path (jix-py/src/archive.rs:283) and is not affected. Fix: restore the `std::path::absolute` line, and see section 6 for the inode-check variant.

**K281 (low, confirmed, error-handling).** `read_body` mirrors only part of `tune`'s bounds. Three conditions reach `CompactBase::new` -> `tune` unchecked and fail there with API-argument kinds: an itemsize of 0 (an empty struct dtype, which `Dtype::from_proto` accepts), a shape * itemsize over u64, and a block over 2^30 bytes. Every read is a clean Err. In Python only the empty-struct case changes the exception class (TypeError instead of RuntimeError). Fix together with K257: check these three in `read_body` as InvalidArchive, or map every error from `Self::new` to InvalidArchive.

**K283 (low, confirmed, unsound-api, latent).** `UnsafeCopy::clone` is a `ptr::read` byte copy, which is sound only while `Filter` has no drop glue. The `const { assert!(!std::mem::needs_drop::<Filter>()) }` in `filters2unsafecopy` has been commented out since #131, and `Filter` is `#[non_exhaustive]` and meant to grow (the archive's RearrangeFilter already has list fields). A scratch crate with a `Vec`-holding variant compiles silently and double-frees on the first `CodecParams` clone. Fix: an item-level `const _: () = assert!(!std::mem::needs_drop::<Filter>());`, which `cargo check` also catches, or drop `UnsafeCopy` and clone the at most 4 filters.

**K284 (low, confirmed, unsound-api).** The Safety section of `write_data_fn` (core_trait.rs:214-219) asks the source to fill its sub-region but never forbids writing outside it, and since 8924410 (#133) neither `check_out_buf_impl` nor `OutBuf::set` checks the span. A source that reads an in-bounds but larger `Index` into its `OutBuf` (for example one that ignores `sub` and reads the whole region, which works until the region spans more than one chunk) writes past Compact's pooled chunk buffer (compact/write.rs:220-233): `write_data_fn` returns Ok, then the process dies with SIGSEGV or SIGABRT, and Miri reports UB at compact/read.rs:134. Only user unsafe code reaches it; the library's callers and Python always read exactly the sub-region. Fix: state the requirement in the Safety section (and in `read_data`'s push doc, core_trait.rs:74-75), or have `OutBuf::push` carry its region size so that `check_out_buf` / `OutBuf::set` reject a mismatched `index.size()` with InvalidArgument. That is cheap, makes `read_data` sound for any `OutBuf`, and lets the repro pass as written. This also answers scan-135-4's open question on whether to restore a span check (pipeline-nodes).

### Questionable semantics

**K181** (low, confirmed; Python only). For a float base the Pow table lists (float, i32) before (float, float), an untyped Python int always passes the Safe check into i32, and dispatch does not fall through on a range error. So `f64_arr ** 2**31` raises "out of bounds for i32" although the result is float either way, while every other op accepts any i64 Python int next to a float array. Fix: send an untyped int exponent outside i32 to the (float, float) slot when the base is a float, or at least document the limit and pin it with a test.

**K250** (low) - `in_place_op_error` (jix-py array.rs:2352-2357) suggests "`a[...] = a {op} b` to mutate an array". But `a + b` is a lazy view over a's lock, so `__setitem__` always rejects that statement as self-dependent, which is tested and documented as intended. The forms that do work are `a[...] = (a + b).plain()` and `a[...] = a.plain() + b`, so the message should change. Repro: `repros/K250.py`.

**K251** (low) - #132 removed the early `tune` call only from `compact_ndarray_with`. It now inherits the Plain source's L1 read size and skips tune's one-block floor, while `compact_ndarray_ptr` and `compact_fn_with` keep the floor. For the same data this gives:
- a different read size;
- different f32 sums (the K150 mechanism);
- about 11-12x slower big-block lazy reads (the K212 mechanism).

Python is not affected. Repro: `repros/repro_k251.rs`.

**K252** (low) - `BlockArchiveWriter::start` checks only where the block data starts, and `finalize` adds the data length without a check. `ArchiveReader::new` rejects any stream whose end is past i64::MAX. So:
- an archive that crosses i64::MAX is written with Ok and can never be read back;
- an archive at offset 0 read with an explicit length is rejected if the stream is longer.

Only custom Rust Seek impls or Python file-likes can reach this. Repros: `repros/repro_k252.rs`, `repros/K252.py`.

**K257** (low) - An archive's filter chain is checked against its block shape only in `compute_filters_input_layout`, which serves user `CompactParams` too and returns InvalidArgument. So a corrupt file with a Delta dim >= ndim, a DimPermute of the wrong rank, or a filter after a ByteShuffle of an 8-dim block is reported as InvalidArgument instead of InvalidArchive. This affects only the Rust ErrorKind; Python maps both kinds to RuntimeError. Repro: `repros/repro_k257.rs` (3 patched archives, all fail).

**K259** (low) - `needs_lock_scope` (lock.rs:379-382) skips the scope whenever the context's lock map is non-empty, on the assumption that the outer read holds every lock a nested read needs. So a read nested on the same Context (e.g. in a map closure that captures `&Context`) of a mutable array outside the outer tree is locked once per read_data call, and a concurrent write tears it: the pre-#134 K211 behavior. It is memory-safe and Rust-only (jix-py never passes a Context). Repro: `repros/repro_k259.rs` (the 2 nested tests fail with a 16 / 1008 split, the 2 controls pass).

**K260** (low) - `dtype_from_numpy_nested` (jix-py/src/dtype.rs:198-214) reads only names and offsets, so NumPy field titles are accepted and silently dropped. `asarray(x)`, `compact(x)` and even `compact(x, dtype=T)` return an untitled dtype != T, while `asarray(x, dtype=T)` keeps T. Values are not corrupted, but this breaks the "accepted layouts round trip, others are rejected" contract that K219 enforces for out-of-order fields. Repro: `repros/K260.py`.

**K262** (low) - The K195 check fires only when `raw.extract::<i64>()` fails (jix-py/src/util.rs:48), which means "past Py_ssize_t::MAX" only on 64-bit. On the shipped 32-bit wheels, bounds in `[2**31, 2**63)` on a dim of length `2**31 - 1` are clamped and accepted (`a[2**31:]` has shape (0,)): the exact variant the K195 write-up named. The fix's own pytest test would fail there. Argued from code, since no 32-bit Python is available. Repro: `repros/K262.py` (can fail only on a 32-bit build).

**K264** (low) - write_array's docstring (jix-py/src/archive.rs:227-229, written by the K190 fix in #132) says that codec / compression_level / filters reset each other. But #131 had already put `split_byte_planes` in the same group: setting compression_level resets it, and setting it resets level and filters, both contrary to the docstring. The core docs and jix.compact's docstring are correct. Repro: `repros/K264.py`.

**K267** (low) - The K221 folding branch of `__setitem__` is skipped for any jix Array (array.rs:960). So on an inner-shape target, a jix value of the base dtype, including `jix.asarray(np_val)` and a 0-d `jix.compact(np.int32(5))`, raises TypeError, while the same data as NumPy or a Python scalar is written. The docstring promises "anything jix.asarray() accepts", and the error prints the Rust Debug form of the dtype. Repro: `repros/K267.py` (12 writes fail).

**K274 (low, confirmed).**
- **What happens:** every top-level `params` key goes through `extract_arg!`, which wraps a conversion error in a TypeError that names the key. The #131 filter options are converted with a bare `.extract(py)?` instead (array.rs:2316 for `dim` as u8, :2320 for `dims` as Vec<usize>). So `("delta", {"dim": 256})` or `("dim-permute", {"dims": [-1, 0]})` raises an OverflowError that names neither the filter nor the option. `jix.compact` and `jix.write_array` both behave this way.
- **Scope:** the input is still rejected and nothing is written wrongly.
- **Fix:** wrap the option errors like `extract_arg!` does, and extend `test_dim_filters_bad_args_raise`.

**K282 (low, confirmed, questionable-semantics).** `should_detach` keeps the GIL when a read is `<= SinglePass`, not `may_lock`, and `output bytes * element_cost <= 4096`. Since #108 (31beb00) that includes Compact / CompactMmap (SinglePass, element_cost 8), but each such read decodes every block it touches. So a one-element read stalls all other Python threads: about 106 ms for one 8 MiB block on the debug build, tens of microseconds with the default block in release. This contradicts the class docstring "Reads release the GIL while decompressing" (array.rs:174-175). There is no lock or deadlock risk, since `may_lock` forces a detach. Decide: detach for every decoding storage (or use a block-aware cost), or document the behavior.

### Pathological performance

**K69** (medium; Rust and Python).
Reshape's read-time scan runs past the last orig dim on its first miss. Any reshape whose leading new dim splits or merges dims (flatten, `[N]->[a,b]`, `[6,4]->[2,3,4]`) therefore makes one 1-element inner read per output element, and each read decompresses a whole block.
That is 400-5000x slower than reading the array, about 7 us per element in release: `flatten` of a 256 MB array takes about 8 minutes. It happens even when the split is block-aligned, contrary to the code's own comments. The values are correct.
Fix: a scan that only skips orig dims with larger strides, matching on divisor lengths, `flat` computed over all dims, and range splitting for merges. Alternatively, a block cache in `ReadContext`.

**K77** (medium; Rust only).
A Slice with any step > 1 uses the general path unless it is a pull over a PLAIN_READ inner. That path makes one inner `read_data` per output position of the stepped dims, and on a Compact inner each read decodes whole blocks.
`a[::2]` reads 750-2100x slower than the whole array (about 15 minutes for 1 GiB). The verifier raised the severity from low to match K69.
Fix: read the bounding box once (in chunks) and copy it with `stride * step`, or at least document the cost.

### Test-infrastructure gaps

None open: K151 (SIMD-level test coverage) is wont-fix.

### Re-running a repro

Each repro asserts the correct behavior, so it fails while its bug is present (unless its header says otherwise), and its control tests pass.

- Rust (`repro_kn.rs`): copy it to `jix/tests/`, run `cargo test --manifest-path jix/Cargo.toml --all-features --test repro_kn -- --nocapture --test-threads=1` from the repo root, then delete the copy (`jix/tests/repro_*.rs` is gitignored). Several tests are `#[ignore]`d, run in a child process, or must be run one at a time with `--exact <test>` because they abort or crash the process (K72, K231, K206); the header of each file says how to run them.
- Compile-fail repro (K261): the same command fails to compile while the bug exists (a user type named `usize` breaks the derive) and compiles and passes once it is fixed.
- 32-bit items (K8, K248, K262 by argument, K265): the same with `bug-hunt/tools/cargo-i686 test ...` in place of `cargo test`.
- Miri: `python jix/run_miri.py --all-features --test repro_kn -- --exact <test>` from the repo root, with the repro copied into `jix/tests/`. K268, K271, K276 and K284 show their UB this way (`K268_miri.log`, `K276_miri.log` and `K284_miri.log` hold saved output). Miri is slow on this code: run single tests.
- Python (`Kn.py`): after `maturin develop` in `jix-py`, run `.venv/bin/python -I bug-hunt/report/repros/Kn.py` (exit status 1 while the bug exists).

Repros per ID (original name in its run -> name here):

- K8 (run 2026-10-21-pilot F008): F008.py -> K8.py; repro_2026_10_21_pilot__f008.rs -> repro_k8.rs (ported).
- K69 (run 2026-10-24-batch4 F004): F004.py -> K69.py; repro_2026_10_24_batch4__f004.rs -> repro_k69.rs (ported).
- K71 (run 2026-10-24-batch4 F006): F006.py -> K71.py; repro_2026_10_24_batch4__f006.rs -> repro_k71.rs.
- K77 (run 2026-10-24-batch4 F012): repro_2026_10_24_batch4__f012.rs -> repro_k77.rs (ported).
- K108: repro_k108.rs (new).
- K116 (run 2026-10-29-batch6 F008): F008.py -> K116.py; repro_2026_10_29_batch6__f008.rs -> repro_k116.rs.
- K158 (run 2026-11-15-batch7-1 F006): F006.py -> K158.py; repro_2026_11_15_batch7_1__f006.rs -> repro_k158.rs.
- K181 (run 2026-11-15-batch7-5 F012): F012.py -> K181.py.
- K205 (run 2026-12-10-scan-129-1 F005): F005.py -> K205.py; repro_2026_12_10_scan_129_1__f005.rs -> repro_k205.rs.
- K230 (run 2026-12-11-scan-129-5 F003): F003.py -> K230.py; repro_2026_12_11_scan_129_5__f003.rs -> repro_k230.rs.
- K242 (run 2026-12-25-fixcheck-1 F001): F001.py -> K242.py; repro_2026_12_25_fixcheck_1__f001.rs -> repro_k242.rs.
- K243 (run 2026-12-25-fixcheck-1 F002): repro_2026_12_25_fixcheck_1__f002.rs -> repro_k243.rs.
- K244 (run 2026-12-25-fixcheck-1 F003): F003.py -> K244.py; repro_2026_12_25_fixcheck_1__f003.rs -> repro_k244.rs.
- K245 (run 2026-12-25-fixcheck-1 F004): F004.py -> K245.py; repro_2026_12_25_fixcheck_1__f004.rs -> repro_k245.rs.
- K246 (run 2026-12-25-fixcheck-1 F005): repro_2026_12_25_fixcheck_1__f005.rs -> repro_k246.rs.
- K247 (run 2026-12-25-fixcheck-1 F006): repro_2026_12_25_fixcheck_1__f006.rs -> repro_k247.rs.
- K248 (run 2026-12-25-fixcheck-1 F007): repro_2026_12_25_fixcheck_1__f007.rs -> repro_k248.rs.
- K249 (run 2026-12-25-fixcheck-1 F008): F008.py -> K249.py; repro_2026_12_25_fixcheck_1__f008.rs -> repro_k249.rs.
- K250 (run 2026-12-25-fixcheck-1 F009): F009.py -> K250.py.
- K251 (run 2026-12-25-fixcheck-1 F010): repro_2026_12_25_fixcheck_1__f010.rs -> repro_k251.rs.
- K252 (run 2026-12-25-fixcheck-1 F011): F011.py -> K252.py; repro_2026_12_25_fixcheck_1__f011.rs -> repro_k252.rs.
- K253 (run 2026-12-25-fixcheck-1 F012): repro_2026_12_25_fixcheck_1__f012.rs -> repro_k253.rs.
- K254 (run 2026-12-25-fixcheck-1 F013): repro_2026_12_25_fixcheck_1__f013.rs -> repro_k254.rs.
- K255 (run 2026-12-25-fixcheck-2 F001): F001.py -> K255.py; repro_2026_12_25_fixcheck_2__f001.rs -> repro_k255.rs.
- K256 (run 2026-12-25-fixcheck-2 F002): F002.py -> K256.py; repro_2026_12_25_fixcheck_2__f002.rs -> repro_k256.rs.
- K257 (run 2026-12-25-fixcheck-2 F003): repro_2026_12_25_fixcheck_2__f003.rs -> repro_k257.rs.
- K258 (run 2026-12-25-fixcheck-2 F004): F004_internal.rs -> K258_internal.rs.
- K259 (run 2026-12-25-fixcheck-2 F005): repro_2026_12_25_fixcheck_2__f005.rs -> repro_k259.rs.
- K260 (run 2026-12-25-fixcheck-2 F006): F006.py -> K260.py.
- K261 (run 2026-12-25-fixcheck-2 F007): repro_2026_12_25_fixcheck_2__f007.rs -> repro_k261.rs.
- K262 (run 2026-12-25-fixcheck-2 F008): F008.py -> K262.py.
- K263 (run 2026-12-25-fixcheck-2 F009): F009.py -> K263.py.
- K264 (run 2026-12-25-fixcheck-2 F010): F010.py -> K264.py.
- K265 (run 2026-12-25-fixcheck-2 F011): repro_2026_12_25_fixcheck_2__f011.rs -> repro_k265.rs.
- K266 (run 2026-12-25-fixcheck-2 F012): F012_internal.rs -> K266_internal.rs.
- K267 (run 2026-12-25-fixcheck-2 F013): F013.py -> K267.py.
- K268 (run 2026-12-25-scan-135-1 F001): F001_miri.log -> K268_miri.log; repro_2026_12_25_scan_135_1__f001.rs -> repro_k268.rs.
- K269 (run 2026-12-25-scan-135-1 F002): F002.py -> K269.py; repro_2026_12_25_scan_135_1__f002.rs -> repro_k269.rs.
- K270 (run 2026-12-25-scan-135-1 F003): F003.py -> K270.py; repro_2026_12_25_scan_135_1__f003.rs -> repro_k270.rs.
- K271 (run 2026-12-25-scan-135-1 F004): repro_2026_12_25_scan_135_1__f004.rs -> repro_k271.rs.
- K272 (run 2026-12-25-scan-135-2 F001): F001.py -> K272.py; repro_2026_12_25_scan_135_2__f001.rs -> repro_k272.rs.
- K273 (run 2026-12-25-scan-135-2 F002): repro_2026_12_25_scan_135_2__f002.rs -> repro_k273.rs.
- K274 (run 2026-12-25-scan-135-2 F003): F003.py -> K274.py.
- K275 (run 2026-12-25-scan-135-3 F001): F001.py -> K275.py; repro_2026_12_25_scan_135_3__f001.rs -> repro_k275.rs.
- K276 (run 2026-12-25-scan-135-3 F002): F002_miri.log -> K276_miri.log; repro_2026_12_25_scan_135_3__f002.rs -> repro_k276.rs.
- K277 (run 2026-12-25-scan-135-3 F003): repro_2026_12_25_scan_135_3__f003.rs -> repro_k277.rs.
- K278 (run 2026-12-25-scan-135-3 F004): F004.py -> K278.py; repro_2026_12_25_scan_135_3__f004.rs -> repro_k278.rs.
- K280 (run 2026-12-25-scan-135-4 F001): repro_2026_12_25_scan_135_4__f001.rs -> repro_k280.rs.
- K281 (run 2026-12-25-scan-135-4 F002): F002.py -> K281.py; repro_2026_12_25_scan_135_4__f002.rs -> repro_k281.rs.
- K282 (run 2026-12-25-scan-135-4 F003): F003.py -> K282.py.
- K283 (run 2026-12-25-scan-135-4 F004): F004_internal.rs -> K283_internal.rs.
- K284 (run 2026-12-25-scan-135-5 F001): F001_miri.log -> K284_miri.log; repro_2026_12_25_scan_135_5__f001.rs -> repro_k284.rs.

Notes from the runs, per run (repro names are the new ones). The `scratch/` directories they name (pre-#134 trees, scratch crates, old-version builds) were not kept: each run deleted them at cleanup.

#### 2026-12-25-fixcheck-1

The Rust repros were moved out of `jix/tests/` into `bug-hunt/report/repros/` under the same file names. To re-run one, copy it back to `jix/tests/` and run `cargo test --manifest-path jix/Cargo.toml --all-features --test <name>`. For example, `cp bug-hunt/report/repros/repro_k243.rs jix/tests/`, then run with `--test repro_k243`.

Every repro asserts the correct behavior, so it fails while the bug exists. Special cases:

- K242, K244, K245: a deadlock fails the test after a timeout. The stuck threads are leaked and die with the process.
- K247: aborts the process with a stack overflow in a debug build on an AVX-512 host. Run one test per process with `-- --exact <test name> --nocapture`.
- K248: the `a_*` and `b_*` tests trigger only on 32-bit, so run them with `bug-hunt/tools/cargo-i686`. They pass on x86_64.
- K249: panics in a debug build. Add `--release` to see the stack-overflow abort.
- K254: passes on x86_64, where REQUIRE_ALIGNED is false. To see the failure, run it in a scratch copy of the crate with REQUIRE_ALIGNED forced to true (jix/src/util/mod.rs:691).
  - The hunter's copy is `scratch/crate-fixcheck-kernels/`, with tests `k238_align.rs` and `f013_verify.rs`.
  - Its target dir was deleted at cleanup, so the first build is slow.
- Python repros (`repros/K242.py`, `K244.py`, `K245.py`, `K249.py`, `K250.py`, `K252.py`): run `maturin develop` in `jix-py/`, then `python bug-hunt/report/repros/<file>`. Each one runs its cases in child processes and reports a hang or an abort as a failure.
- `scratch/pre134-K242/` and `scratch/pre134-f003/` hold the pre-#134 tree (8924410). The hunters used it to show that K242 and K244 are regressions. Build a repro against it to compare.

#### 2026-12-25-fixcheck-2

The Rust repros were moved out of `jix/tests/` into `bug-hunt/report/repros/`, renamed: `repro_k255.rs`, `repro_k256.rs`, `repro_k257.rs`, `repro_k259.rs`, `repro_k261.rs` and `repro_k265.rs`. To re-run one, copy it back to `jix/tests/` and run `cargo test --manifest-path jix/Cargo.toml --all-features --test <name>`. For example, `cp bug-hunt/report/repros/repro_k255.rs jix/tests/`, then run with `--test repro_k255 -- --nocapture`. Remove it from `jix/tests/` afterwards.

Every repro asserts the correct behavior, so it fails while the bug exists. Special cases:

- K255: the 0.1.1 fixture archives are inlined as hex. They were written by a scratch build of 871fee0 (`scratch/codec_pipeline_old/`, which also holds the `.jix` files).
- K259: run with `-- --test-threads=1`. It is deterministic: the gate waits for the writer, at most 1 s.
- K261: it does not compile while the bug exists, which breaks every all-target build of jix. Copy it back only to run it.
- K265: it is gated to 32-bit, so run it with `bug-hunt/tools/cargo-i686` in place of `cargo`.
  - Run one test per process: `-- --exact compact_into_one_1_gib_block_does_not_abort` or `-- --exact k185_compact_2_gib_into_1_gib_blocks_does_not_abort`. A failure is a SIGABRT.
  - The control is `#[ignore]`d: `--include-ignored --exact control_compact_into_one_1_gib_block_without_filters_completes`. It maps about 3 GiB.
- K258, K266: internal tests, appended to scratch copies of `jix/src/codec/delta.rs` in `scratch/crate-f004/` and `scratch/crate-f012/` (the latter with fearless_simd's `force_support_fallback`).
  - To re-run one, make a scratch copy of `jix/`, append `repros/K258_internal.rs` (or `K266_internal.rs`) to its `src/codec/delta.rs`, and run `cargo test --all-features --lib repro_f004` (`f012` for K266) in it.
  - Their shared target dir `scratch/target-filterkernels` (5.6 GB) was deleted at cleanup, so the first build is slow. Any `CARGO_TARGET_DIR` works.
- Python repros (`repros/K255.py`, `K256.py`, `K260.py`, `K262.py`, `K263.py`, `K264.py`, `K267.py`): run `maturin develop` in `jix-py/`, then `.venv/bin/python bug-hunt/report/repros/<file>`. Each one exits non-zero while the bug exists. K262.py can fail only on a 32-bit build; it passes on 64-bit.

#### 2026-12-25-scan-135-1

The Rust repros are in `bug-hunt/report/repros/`: `repro_k268.rs`, `repro_k269.rs`, `repro_k270.rs` and `repro_k271.rs`. To re-run one, copy it back to `jix/tests/` and run `cargo test --manifest-path jix/Cargo.toml --all-features --test <name>`. For example:

1. `cp bug-hunt/report/repros/repro_k269.rs jix/tests/`
2. `cargo test --manifest-path jix/Cargo.toml --all-features --test repro_k269 -- --nocapture`
3. Remove the copy from `jix/tests/` afterwards, with its `incremental/` and `build/jix/<hash>/` output.

Every repro asserts the correct behavior. Special cases:

- **K268:** passes natively. The bug shows only under Miri: `MIRIFLAGS=-Zmiri-preemption-rate=1 python jix/run_miri.py --all-features --test repro_k268`. The release order depends on lock ids from a process-wide counter, so keep it the only test in its file. The verifier's Miri log is `repros/K268_miri.log`.
- **K269:** 3 tests. All fail at HEAD and pass on the pre-#134 tree. The first is a timing comparison (16 vs 4096 mutable arrays). The third waits up to 2 s for a blocked read.
- **K270:** while the bug exists, it ABORTS the test process (SIGABRT, "memory allocation of 786432 bytes failed"), which counts as a failure. It installs a global allocator that refuses single allocations above a limit.
- **K271:** passes natively and fails only under Miri: `python jix/run_miri.py --all-features --test repro_k271`. The borrowed-buffer half passes; the pool-buffer half is UB.
- **Python repros** (`repros/K269.py`, `repros/K270.py`): run `maturin develop` in `jix-py/`, then run `.venv/bin/python -I <absolute path to the repro>` from a scratch directory.
  - K269.py fails on its assertion (the 4096 / 16 per-read ratio).
  - K270.py runs each step in a subprocess under RLIMIT_AS and writes a ~92 MB archive to a temp dir. It exits 1 if any child crashed.

#### Re-run of every new repro at `e74c976`

On 2026-12-26, after the last run, `bug-hunt/tools/rerun_repros.sh` re-ran each run's repros (52 files; i686 for K248 and K265) at main `e74c976`, the code all runs tested. Every item still reproduces as its write-up says:

- Rust repros that fail natively (a test assertion or a deadlock timeout): K242 (0 of 4 pass), K243, K244, K245, K246, K248 (i686: 1 of 3 pass), K249, K251, K252, K253, K255 (1 of 5 pass, the control), K256, K257, K259, K269, K273, K275, K276, K277, K278, K280, K281.
- Rust repros that kill the process: K247 (stack overflow, debug build), K265 (i686: allocation abort), K270 (SIGABRT), K272 (allocation abort), K284 (SIGSEGV).
- Compile-fail: K261 (E0308 / E0605 on the user's `usize`).
- Pass natively, as expected: K254 (REQUIRE_ALIGNED targets only), K268 and K271 (the UB shows only under Miri; `K268_miri.log` has the trace, and K271's write-up the Tree Borrows report).
- Python repros: all exit 1 except K262.py, which passes on 64-bit Python as its write-up says (the bug needs `sys.maxsize = 2**31 - 1`).
- Not run: K258_internal.rs, K266_internal.rs and K283_internal.rs patch crate internals and need a scratch copy of the crate (see their headers).

The 10 old items were re-run by the fix-check runs' baseline at `e74c976` (2026-12-25, `bug-hunt/runs/2026-12-25-fixcheck-1/baseline/` before it was dropped): repro_k8 (i686), repro_k69, repro_k71, repro_k77, repro_k108, repro_k158, repro_k205 and repro_k230 still fail; repro_k116 was killed by the kernel at ~14 GB (no depth limit on main); K69.py, K71.py, K116.py, K158.py, K181.py, K205.py and K230.py exit 1; K8.py passes on x86_64, as before (its Python half needs an i686 Python).

## 3. Unverified findings

None. K108 was found by hand, not by a hunter, so no verifier saw it; its repro, written for the first report, reproduces it at `e74c976`.

## 4. Refuted and intended

Not listed: this report keeps only open items. Each run's refuted findings and the hunters' discarded hypotheses were in its own report, which was not kept; the lessons from them are folded into `bug-hunt/context/*.md` ("Intentional behaviors" and the `[RULED OUT in <run>: ...]` tags) and `bug-hunt/README.md`. The 14 findings judged intended stay in `KNOWN.md` as `intended` entries so later runs skip them: K27, K31, K60, K65, K126, K145, K169 (documented in #107), K170, K171, K182, K184 (archive compatibility is guaranteed only since 0.1.0), K191, K225, K279 (2026-12-25-scan-135-3: Strict validation now rejects overlapping or deduplicated block locations, as K206's fix intends). The 10 decided wont-fix (K72, K150, K151, K152, K183, K193, K210, K217, K224, K228) and the 2 documented (K179, K190) stay there too. The 2026-12-25 runs had no refuted findings: all 30 were confirmed (one of them as intended); the fix-check verdicts are in section 7.

## 5. Coverage

Units per run:

- 2026-10-21-pilot: util-memory-alloc-pool, util-memory-arrayvec-bitmap-cache, util-memory-helpers, concept-alignment.
- 2026-10-22-trial2: reduction-fold-loops, pipeline-driver, py-ops-shape-ops, codec-archive-codec-pipeline, shape-ops-copy-ops, elementwise-ops-cmp-clamp-approx, concept-integer-width, dynamic-python-differential.
- 2026-10-23-batch3: types-dtype-layout, storage-compact-read-path, util-nd-copier, codec-archive-archive-io, storage-core-buf-contract, elementwise-ops-op2-arith-div-pow, concept-push-pull, dynamic-rust-differential.
- 2026-10-24-batch4: pipeline-simd, elementwise-ops-bitwise-cast, elementwise-ops-where-transmute-subdtype, reduction-op-kernels, storage-core-array-read-paths, storage-core-leaf-backends, shape-ops-slice-reshape, py-ops-cmp-bitwise-where.
- 2026-10-27-batch5: elementwise-ops-kernel-framework, elementwise-ops-op1-unary-classify-complex, pipeline-nodes, reduction-driver, reduction-scalar-traits, util-nd-iter-unordered, util-nd-iter-ordered, shape-ops-forwarders, shape-ops-join, py-core-read-path, py-ops-operand-broadcast, codec-archive-array-format-dtype.
- 2026-10-29-batch6: types-dtyped-derive, types-dims-errors, storage-compact-params, util-nd-arr-sequence, py-ops-dispatch-promotion, py-ops-arith-wrappers, py-core-numpy-wrap-dtype, py-core-archive-errstate, py-core-array-surface-util, py-ops-reduction-wrappers, util-test-infra, concept-aliasing-lifetimes, concept-degenerate-shapes, concept-dtype-layout, concept-arith-semantics, concept-tiling-coverage, concept-untrusted-archives, concept-python-boundary, concept-threads-send-sync, concept-composition.
- 2026-11-15-batch7-1: storage-core-buf-contract, array-frontend-read-paths, array-frontend-read-cache, shape-ops-forwarders, shape-ops-copy-ops, concept-read-contract.
- 2026-11-15-batch7-2: storage-core-leaf-backends, array-frontend-compaction, storage-compact-read-path, storage-compact-params, shape-ops-slice-reshape, shape-ops-join.
- 2026-11-15-batch7-3: pipeline-driver, pipeline-nodes, pipeline-plumbing, reduction-driver, reduction-variance-bools-custom, concept-read-cache.
- 2026-11-15-batch7-4: elementwise-ops-div-rem, elementwise-ops-arith-pow-unary, elementwise-ops-cmp-minmax-classify, elementwise-ops-select-transmute-subdtype, types-dims-errors-root, concept-arith-semantics.
- 2026-11-15-batch7-5: py-core-read-path, py-core-dtype-surface, py-core-archive-params, py-ops-dispatch-promotion, py-ops-arith-wrappers, py-ops-cmp-bitwise-select.
- 2026-11-16-batch7-6: util-nd-copier, util-nd-arr-sequence, concept-degenerate-shapes, concept-composition, dynamic-rust-differential, dynamic-python-differential.
- 2026-11-16-scan-106-107: codec-archive-archive-io, storage-compact-params, array-frontend-read-paths, array-frontend-compaction, shape-ops-join, py-core-archive-params (over the #106 / #107 diff, including util/page_size.rs and the jix-py array.rs GIL-detach changes).
- 2026-11-17-scan-106-107-b: concept-python-boundary, concept-read-contract, py-ops-dispatch-promotion, py-ops-cmp-bitwise-select, py-ops-shape-ops, elementwise-ops-select-transmute-subdtype (the rest of the #106 / #107 diff: every GIL-detach site, the ReadTiling class of every storage, the jix-py op wrappers, transmute / sub_dtype / select).
- 2026-12-10-scan-129-1: storage-mutation-lock-ptr-any, storage-mutation-compact-write, storage-mutation-write-api-plain-py, storage-plain-construct-read, storage-plain-methods-write, array-frontend-context-cache.
- 2026-12-10-scan-129-2: storage-core-erasure-forwarders, storage-core-read-contract, array-frontend-read-paths, array-frontend-compaction-write, storage-compact-read-path, storage-compact-clone-pickle.
- 2026-12-10-scan-129-3: storage-compact-params, codec-archive-codec-pipeline, codec-archive-array-format-dtype, pipeline-nodes, types-error-root, reduction-driver.
- 2026-12-11-scan-129-4: py-core-read-view, py-core-mutation-pickle, py-core-archive-params, py-core-dtype-surface, py-ops-dispatch-promotion, py-ops-operand-cast.
- 2026-12-11-scan-129-5: elementwise-ops-arith-unary-rounding, elementwise-ops-div-rem, pipeline-plumbing, util-memory-helpers, concept-mutation-aliasing, concept-threads-send-sync.
- 2026-12-11-scan-129-6: types-dtyped-derive-dims, types-dtype-core, elementwise-ops-bitwise-cast, elementwise-ops-select-transmute-subdtype, util-memory-pool-alloc, dynamic-python-differential.
- 2026-12-11-scan-129-7: reduction-fold-loops, py-ops-arith-wrappers, py-ops-cmp-bitwise-select, py-ops-shape-ops, py-ops-reductions, shape-ops-forwarders.
- 2026-12-11-scan-129-8: pipeline-driver, pipeline-simd, shape-ops-copy-ops, shape-ops-slice-reshape, shape-ops-join, elementwise-ops-cmp-minmax-classify.
- 2026-12-11-scan-129-9: codec-archive-archive-io, util-nd-copier, util-nd-iter-ordered, reduction-arith-minmax, reduction-variance-bools-custom, concept-python-boundary.
- 2026-12-25-fixcheck-1: fixcheck-tree-borrows, fixcheck-plain, fixcheck-kernels, fixcheck-tiling, fixcheck-locks-python-io, fixcheck-archive-compact.
- 2026-12-25-fixcheck-2: fixcheck-dtype-derive, fixcheck-python-surface, fixcheck-sizes-params, codec-archive-filter-kernels, codec-archive-codec-pipeline, storage-mutation-lock-scope.
- 2026-12-25-scan-135-1: storage-compact-read, storage-compact-construct-clone, storage-mutation-compact-write, array-frontend-context-cache, storage-core-stridedbuf, concept-lock-scope.
- 2026-12-25-scan-135-2: storage-mutation-write-api-plain-py, py-core-archive-params, storage-compact-params, util-memory-arrayvec-bitmap-permutation-cache, py-core-mutation-pickle, concept-filter-layouts.
- 2026-12-25-scan-135-3: util-memory-buffer-pool-noalias, array-frontend-read-paths, codec-archive-archive-io, storage-plain-construct-read, types-dtype-core, dynamic-codec-differential.
- 2026-12-25-scan-135-4: codec-archive-array-format-dtype, util-memory-helpers, pipeline-nodes, py-core-read-view, reduction-arith-minmax, shape-ops-copy-ops.
- 2026-12-25-scan-135-5: reduction-driver, reduction-variance-bools-custom, shape-ops-join, shape-ops-slice-reshape, shape-ops-forwarders, storage-core-read-contract.

Totals: 204 hunter runs and fix-check units (60 units once, 36 of them again after #105, 12 over #106 / #107, 54 over #108-#129, 42 over #130-#135), 570 agents, about 582M input-token equivalents, not counting the two map runs (the cost table is in `bug-hunt/README.md`). The 2026-12-25 runs alone: 12 fix-check and 30 hunter units, 106 agents, about 118M (plus 38M for the map run).

What the 2026-12 scans left out: three util units with only trivial changes in #108-#129 did not run (util-memory-arrayvec-bitmap-cache, util-nd-iter-unordered, and util-nd-arr-sequence outside the ranges shape-ops-join read). Their ~80 changed lines were checked by hand at `24f9902`: import and rustfmt changes, `OnceLock` -> `LazyLock` in cpu_cache.rs, a `needs_drop` guard in `ArrayVec::drop`, and `FnMut` -> `FuncMut` in the NdIterUnordered walks. The files #108-#129 deleted (maybe_compact.rs, plain.rs, any.rs, archive/util.rs) were split or removed, and their successors were in run units. dynamic-rust-differential and most concept units (all but concept-mutation-aliasing, concept-threads-send-sync and concept-python-boundary) did not run again.

Differential testing in batch 7 (main after #105), all with 0 mismatches: about 190k random Rust op chains (debug, release, i686 release), 13k shape-op chains per element type, about 1.18G bit-for-bit SIMD-level kernel comparisons in release (SSE2 / SSE4.2 / AVX2 / AVX-512, fearless_simd 1.2.0, x86_64 and i686), 160k composition chains, a 36k-case nd_copy fuzz, about 400k Python degenerate-shape checks and 25k random Python ops against NumPy 2.5.4. The scan of #106 / #107 added, also clean: 3000 random compactions and 12000 random lazy expressions through every read entry, an 800-case Stack / Concatenate differential (x86_64 and i686), a 3000-mix `tune` fuzz and an archive truncation sweep at every length; the second scan added a 9000-chain Python shape-op differential, a 14x14 dtype-pair promotion check against `np.result_type`, push-completeness checks of 17 ops into C / F / strided `out=` and a 6-thread GIL-detach stress test.

The 2026-12 scans added, all clean (no mismatch beyond a listed item): about 3,900 random Python writes over 14 dtypes and 12 target constructions, 8-thread write stress (30k-85k writes per run, no torn snapshot) and about 160k random Python op chains, reductions and mixed-dtype ops against NumPy; a 59,171-check exhaustive getitem / setitem differential and 11 shape ops against NumPy; 20,000 Rust op chains read four ways (sub-read, pull, push into padded destinations, through the cache; x86_64 and i686 debug), 40,000 flip / roll / tile / repeat / permute chains, 20k slices and 20k reshapes against ndarray (x86_64 and i686), 4,000 writes per dtype for 10 dtypes plus 0-d and 5-8-dim writes (x86_64 and i686), and 6,000 strided / permuted / broadcast reduction trials with live `assert_unchecked` checks; bit-exact kernels: about 41k f32 / f64 division pairs and every finite f16 dividend (x86_64 debug and release, i686 release), all f32 and 64M f64 floor / ceil / round values, about 120k SIMD values at AVX-512 and stride-3 SSE2, 4M f32 and 4M f16 `ApproxEq` cases against an f64 reference (3 f32 differences near 1e-38, where `rtol * max` underflows to a subnormal: ordinary float rounding), a Python cast differential over 11x11 dtypes and a shift / bitwise differential (nothing beyond K170).

Never covered, on any run: NEON / aarch64 and armv7 (REQUIRE_ALIGNED) builds, fearless_simd's Fallback level, free-threaded Python, the release Python extension, Python on a 32-bit target, and shapes beyond 2^32 on 64-bit. Multi-threaded Python ran only as stress tests on a GIL build of CPython 3.13 (the GIL-detach sites, mutable-array writes and readers). Miri ran only a few tests per run (it is slow on this code), and the SSE4.2 / AVX2 levels only through the in-tree `simd_bodies_all_levels` tests. Areas only reasoned about: armv7 staging with fully collapsed regions, whether the pipeline's staged `fill_contiguous` branch runs for odd-itemsize elements, and the 32-bit edge cases of the util memory helpers.

What the 2026-12-25 runs left out: the units whose files #130-#135 changed only trivially (imports, renames, rustfmt) did not run: util-nd-copier, util-nd-iter-*, util-nd-arr-sequence, types-dtyped-derive-dims outside the derive's `usize` change (K261), elementwise-ops-* other than the fix-check items (K194 / K218 in SubDtype, K231 in the scalar splat, K238 in staging), and the py-ops-* units (their #132 changes were fix-check items: K176, K181, K223, K227, K237). elementwise-ops-select-transmute-subdtype and py-ops-dispatch-promotion-reductions were planned for scan-135-5 and dropped because the fix-check units had covered their changes. dynamic-codec-differential (scan-135-3) ran a random filter-chain round trip over every dtype and block shape against the 0.1.1 reader: nothing beyond K255 / K256 / K278. Never covered is unchanged: no aarch64 / armv7 / ppc64le build, no free-threaded or 32-bit Python, and Miri only on single tests.

## 6. Open questions from hunters

The questions the hunters of batch 7 and of the two #106 / #107 scans left open, grouped by theme; the questions of the earlier runs concerned code that #94-#105 rewrote and are not repeated. F-ids were replaced by K-ids where the finding is in `KNOWN.md`. The batch 7 questions were asked at `a7b0656` and were not re-checked against #107, which fixed many of the items they mention.

### 32-bit, huge sizes and unbounded geometry

From batch7-1, "32-bit sizes and the read budget":

- How to fix the root enabler of K153 and K154 (concept-read-contract)? Either compute in u64 and run `usize::try_from` / `check_region_size` before each Index is built (reduction tiles, compaction chunks), or cap `read_size` at about isize::MAX / 4 on 32-bit.
- K153's release consequences depend on where the reduction state lives: the caller's uninitialized ndarray with `state_in_out_buf`, otherwise a stale pool buffer. Other zero-size consumers were not explored: Plain's `(size - 1) * stride`, and Repeat's `g_end - 1` when `g_end == 0` (concept-read-contract).
- K156's release i686 outcome (box_size wraps to 0, so the Index gets a zero `NonZeroUsize` size) is argued from the code, not run (storage-core-buf-contract).
- K155 vs K64: bound the region on every target in `check_region_size`, as `to_ndarray_sub` already does, or fold this into the K64 fix? Allocations between available memory and isize::MAX still abort through `handle_alloc_error`, and no bound prevents that (array-frontend-read-paths).

From batch7-2, "Unbounded geometry: block count and read_size":

- Where should K160's block-count bound go (storage-compact-read-path)?
  - In `tune`: this covers both builders, but it would also reject archives that the writer could otherwise stream.
  - In each builder's `start`: fallible allocation, `usize::try_from`, and a checked `nblocks * 12`.
  - Note that `BlockArchiveWriter::start` (archive/block.rs:171-203) has already written the header and the TOC placeholder by the time it allocates.
- Should `tune` (or ReadSize) cap a user-set `read_size` (storage-compact-read-path)? It is the common cause of K153 / K154, although the Compact read path itself never uses it.
- K154 extension on 32-bit, with the same root cause and no UB (array-frontend-compaction). With a user `read_size` of 2-4 GiB and chunk dims below 2^32, compaction panics before any storage check can return an Err:
  - A 1-D chunk of 2^31..2^32-1 u8 elements hits "capacity exceeds isize::MAX" in `AlignedBytes::reserve` (compact.rs:258-260).
  - For a multi-dim chunk whose product passes 2^32, the usize product in `default_strides` overflows in debug (compact.rs:262, util/mod.rs:150). In release it wraps, and `check_region_size` then returns an Err.
  - A K154 fix that converts u64 to usize with checks would cover these.
- 64-bit (storage-compact-params): a user `read_size` such as (2^40, 2^40) makes compaction size its chunk buffer at up to `read_size` bytes (compact.rs:258-260). Compacting a large lazy view then aborts or panics with capacity overflow instead of returning an Err. Same root cause; not listed in K153 / K154; not run.

From batch7-3, "32-bit, alignment and test infrastructure":

- On 32-bit, `read_data_impl` materializes the pull output (up to isize::MAX bytes) before `check_region_size(index.size(), state_size)` can fail. Moving the state-size check before `materialize` would make the failure cheap. Long-standing, and only reached by unsplit reads (reduction-driver).
- The REQUIRE_ALIGNED = true paths (armv7 / wasm), including the staged-output scatter, were checked only by reasoning. Nothing in CI or in this environment runs them (pipeline-driver).
- bools.rs has no active Rust tests: its `test_reduction!` blocks for all / any have been commented out since before 6dbeb15 and reference the removed multi-dtype All / Any. The kernels are covered only by doctests and the Python tests, so a regression would pass CI (reduction-variance-bools-custom).
- reduction-variance-bools-custom also asked whether the 32-bit test at common.rs:2398-2407 still compiles. It does not: this is now K165.

From batch7-5, "32-bit platforms":

- On 32-bit CPython (x86 / armv7 / win32 wheels), `slice_unpack` (util.rs:26-30) raises IndexError "cannot slice a dim of length N on this platform" for any slice on a dim longer than `2**31-1`, even `a[0:1]` or `jix.slice(a, slice(0, 2))` on a lazily broadcast dim, while `a[5]` and `a[..., :]` work. The K29 write-up suggested extracting the bounds as `Option<i64>`; the fix chose to reject. Is the over-rejection intended? Argued from code only (py-core-read-path).

From batch7-6, "32-bit, alignment-required targets and unproven coverage":

- armv7 (REQUIRE_ALIGNED) staging with a fully collapsed region (concept-degenerate-shapes):
  - The case: staging rule (a), with the all-size-1 sentinel and its faked strides.
  - The staged-output scatter then uses `inner_strides[0] = itemsize`.
  - Argued correct for length 1, but nobody has run it on hardware.
- 32-bit empty regions (concept-degenerate-shapes):
  - `check_ranges` / `check_region_size` reject empty regions whose zeros-as-1 product exceeds isize::MAX, e.g. `[0, 2^31, 2^31]` u8.
  - So `to_ndarray` of a valid empty array errors where numpy can create it.
  - This is the intended K81 / K120 behavior. Should empty regions be exempt?
- Not done: running the composition fuzz on i686 in release with 4-byte dtypes, which covers the 32-bit seams with REQUIRE_ALIGNED=false. The sizes would need to be much larger to reach the truncation sites. (concept-composition)
- Not proven: whether the pipeline's broadcast staging (`fill_contiguous`) is actually reached for odd-itemsize Map / MapMultiple elements. Experiment `_3` passes, but `src/` was not instrumented to show that the staged branch ran rather than the strided fallback. (util-nd-copier)

From the #106 / #107 scan, "Read-size cap, tiles and compaction chunks (K185)":

- **Fix scope.** Options:
  - cap the weighted-dim target in `scale_read_shape` at isize::MAX bytes / itemsize;
  - clamp `ReadSize.max` to isize::MAX / 2;
  - check `chunk_bytes` in `compact_into_builder_dyn` before the reserve, then shrink the chunk or return Err.

  Shrinking or capping also turns the K153 reduction Err into a successful zero-copy read. (array-frontend-read-paths, array-frontend-compaction)
- **64-bit analog:** a read_size >= 2^62 gives a tile over isize::MAX bytes and a capacity-overflow panic in `alloc_out_buf`. This was argued, not run. The storage hunter did not treat it as a bug, because it needs arrays far beyond any real memory. (array-frontend-read-paths, storage-compact-params)
- **The compaction chunk follows the source spec's read_size** (compact.rs:223), not the compaction params. So `compact_with(params.read_size(..))` and `jix.compact(params={'read_size': ...})` cannot avoid the panic. Is that intended? (array-frontend-compaction)
- **`KNOWN.md`'s interim K154 status** says "a chunk near isize::MAX bytes" panics. The measured chunk / tile is about 2 * isize::MAX, so the status should name the 2x weighted growth as the cause. (array-frontend-compaction)

### Read path, read cache and performance

From batch7-1, "Read cache: efficiency and depth":

- Should identity Slice / Roll / Flip skip entering their own cache scope, given that they advertise the inner's ids? Raised by storage-core-buf-contract, array-frontend-read-cache and concept-read-contract.
- In the static Rust API, element-wise ops fuse through `read_as_elementwise_pipeline` and never reach `read_cached`. So a repeated op (xy in `xy * xy`, asserted to be in `arrays_to_cache` at storage/compact.rs:960) never hits. Only leaves and ops behind a `read_data` boundary benefit. Is that intended (array-frontend-read-cache)?
- `read_cached_impl` is `#[inline(never)]` and adds a stack frame per op level on type-erased chains. Does it lower the K116 depth limits measured before #100 (array-frontend-read-cache)?
- Broadcast and PermuteDims / RemoveDim cache-scope and copy choices lose caching opportunities but never change values (shape-ops-forwarders).

From batch7-1, "Copy-op performance and consistency":

- A 1-D or innermost-dim flip copies element by element. Worth a perf note if a benchmark shows a large gap against NumPy (shape-ops-copy-ops).
- jix-py `repeat` / `tile` with repeats == 1 skip the NDIM_MAX check. This is harmless, and the restriction itself is documented (shape-ops-copy-ops).

From batch7-2, "Read-path performance (no value impact)":

- A stepped Slice over a Plain inner, read in push mode (`to_ndarray`, `to_ndarray_sub`, `to_buf_strided_into`), takes the general path instead of the box view. In debug it took 1.22 s, against 51 ms for a pull and 4.8 ms for step 1. The K77 todo item could be widened: in push mode, the fast path could pull the box and copy it into `out` (shape-ops-slice-reshape; not measured in release).
- A non-identity step-1 Slice clears PLAIN_READ (slice.rs:225-228), so `Slice(Slice(Plain))` loses the plain box fast path and `small_read`. Is that intended (shape-ops-slice-reshape)?
- Should the identity Slice skip its own cache scope, as identity Flip / Roll already do (slice.rs:136 vs 222-224)? shape-ops-slice-reshape raised this again after batch7-1.
- Stack's in-place fast path checks the array shape (stack.rs:203-204), while Concatenate's checks the request shape. Align them (shape-ops-join).
- Concatenate's `repeats_across_inners = false` assumes members are read at different regions. Members are actually read at local coordinates, so the same storage inside two members could hit the cache (shape-ops-join).

From batch7-3, "Lane counts, staging and stack use (K163 / K164 / K30 family)":

- Should broadcast staging rule (c) (pipeline.rs:486-497) be limited to elements that actually get a wider contiguous loop (`MAX_ITEMSIZE <= S::u8s::LEN`, or a cap on `chunk_len_max * itemsize`)? And should a huge staging buffer go back to the context's BufferPool at all? Today it stays cached there for the context's lifetime (pipeline-driver).
- Fix direction for K164 (pipeline-driver): should fixed-size sequences report `MAX_ITEMSIZE = N * D::MAX_ITEMSIZE`, the size of the `[T; N]` the closure receives? Or should the lane count also be capped by the total bytes per `read_bulk` call? Either choice affects the K30 lane formula.
- Large fixed-size sequences stay stack-heavy even at 4 lanes: about 330 B per array in release and 2.3 KiB in debug, from the inline `[D; N]` pipelines. Should an K164 fix also route large N through the heap (Vec) path, or document a practical N limit for `[Array<S>; N]` (pipeline-plumbing)?
- LLVM does not share stack slots across the per-SIMD-level arms that `fearless_simd::dispatch!` inlines into `inner_loop`: the measured extra stack is about the sum over levels, not the max. This multiplies every lane-sized buffer in the K30 / K72 family. Would making `inner_loop_per_level` `#[inline(never)]` per level shrink every pipeline's frame (pipeline-plumbing)?
- pipeline.rs:695: the non-contiguous lane formula uses `size_of::<T>()` of the output, not MAX_ITEMSIZE. A deep pipeline with wide intermediate values and a narrow output was not measured (pipeline-driver).

From batch7-3, "Read cache: misses, memory and depth":

- Broadcast and InsertDim keep their inner's cache ids without opening a cache scope, although they read the inner at a different region. A storage reached through two paths at different regions within one scope therefore misses or thrashes on every read. Values stay correct; is this only extra reads and memory, or can it break something (pipeline-nodes, reduction-driver; someone covering the params.rs cache ids should check)?
- Should K116's notes record that the read cache halves the depth limit in debug builds (Python dev extension 837 vs 1654 levels; Rust debug 828 vs 1685; release about 2.5% lower)? This answers batch7-1's open question (concept-read-cache).
- Memory retention: an expression with k shared subexpressions pins k region buffers per piece, each up to `read_size.max` = L2/2. jix-py caches one ReadContext per Python Array, so repeated squaring (`y = y * y` k times) leaves about k * L2/2 bytes held by that Array object. This is a design trade-off against exponential uncached time; not measured (concept-read-cache).
- Repeated shape-op subexpressions are never cached: `t = (t + t).permute_dims(..)` nested n times still reads the base 2^n times. The context doc calls this intended. Should a shape op that is reached twice get a cache id of its own (concept-read-cache)?

From batch7-6, "Performance":

- A tiny inherited `read_size` makes numpy() very slow (dynamic-python-differential):
  - A lazy view inherits its leaves' `read_size`. With a tiny one (e.g. `compact(..., params={'read_size': 1})`), numpy() / `to_buf_strided_into` splits the read into pieces through `to_buf_strided_slow`.
  - Each piece re-evaluates every nested broadcast reduction. The read cache never holds them, because each is reached only once in the expression.
  - Example: `dynamic_py_8.py` seed 2361, shape (5,3,2,2,5) f64. compact() took 2.2 s; numpy() was still running after more than 5 minutes.
  - Is the 100x+ gap between the two read paths acceptable?
- A large explicit block may be decompressed many times (concept-composition):
  - No block cache exists, although CLAUDE.md says `ReadContext` carries an optional one.
  - `read_shape_heuristic` / `scale_read_shape` (`util/mod.rs:487-497`) shrink the read tile below the block when the block is bigger than `read_size.max` (default L2/2). So a 32 MiB block read in ~1 MiB tiles is decompressed about 32 times.
  - The read_size docs describe this trade-off. Is it pathological? Not measured.
- Concatenate disables caching for ids repeated across members (`concatenate.rs:155-160`), yet `concatenate((a.view(), a.view()))` reads `a` at the same region twice. Stack has no single-member forwarding path, so a pull read of one stacked slice always materializes. Is either worth changing? (util-nd-arr-sequence)
- An identity Slice returns its inner's spec, cache ids included, but still enters its own cache scope (`slice.rs:137`, `:222`), unlike identity Flip and Roll. So in `slice_identity(x) + x`, `x` is read twice. Values are unaffected. (concept-composition)

From the #106 / #107 scan, "ReadTiling classification (K187)":

- **ZeroCopy for ops whose pull is zero-copy only conditionally.** The storage hunter found only the stepped Slice conditional; Plain, Scalar, Broadcast, SubDtype, Transmute, PermuteDims, Insert/RemoveDim and Any are unconditional views. The read-paths hunter, who owns `slice.rs` / K156, should confirm the fix choice. (storage-compact-params)
- **Ops above such a Slice:** Flip / Tile / Repeat / fused pipelines also skip tiling and fill a region-sized temporary. As far as the hunter saw, this is performance only, with no wrong values. (array-frontend-read-paths)

From the #106 / #107 scan, "Read entries on empty, huge regions (K191)":

- **Should `to_buf_slice` / `to_buf_strided_into` reject such regions on 64-bit** to match the pull entries? The verifier judged the split intended (section 4). Consider renaming `read_entries_agree_on_an_empty_region_with_huge_extents`, or noting in its doc that it is a 32-bit test, since its name suggests a cross-target contract. (array-frontend-read-paths)

From the #106 / #107 scan, "Leftovers of earlier fixes (performance, armv7)":

- **K163:** rule (a) in `compute_need_staging` (pipeline.rs:479-484) still stages a stride-0 operand of any width when REQUIRE_ALIGNED is set and the base is misaligned. That affects armv7 and the Rust API only. No safe-API way to get such a base was found, so it is unconfirmed. (shape-ops-join)
- **K163, performance:** when a wide (> 32-byte) broadcast is left unstaged, narrow broadcast operands are still staged although the pipeline stays strided. (shape-ops-join)
- **K164:** the tuple sequence impl (arr_sequence.rs:679) still takes the max item size, not the sum (a few KiB at most). Counting N also lowers the contiguous lane count for fixed-size sequences: 8 f32 arrays on AVX2 go from 64 to 8 lanes, so `map_multiple` over `[Array; N]` may be slower. Not measured. (shape-ops-join)

### Contracts, invariants and documentation

From batch7-1, "Read contract and API hardening":

- `ArrayStorage::read_as_elementwise_pipeline` is public (doc-hidden) and takes a user-built `Index` (`Index::new` does not check the shape), so it skips the entry-point checks. Should it be pub(crate) / sealed, or should the contract say leaves must re-check (array-frontend-read-paths)?
- `check_out_buf_impl` ignores the stride of len-1 dims, so `to_buf_strided_into` forwards arbitrary strides there. Repeat (K36), the Slice fast path (K78), tile, roll, flip and reshape were checked. Not yet audited: the PermuteDims/InsertDim stride remaps, reduction outs and the pipeline's output-layout picking (array-frontend-read-paths).
- Latent: the pipeline driver now collapses a length-0 dim to 1 when every operand has stride 0 there (pipeline.rs:201-209, 325-333). A zero-size push read with a 0 out stride would run the kernel once into the caller's out. No producer is known today (concept-read-contract).
- Compaction (array/compact.rs:253-273) runs `set_len` on an uninitialized `AlignedBytes` and builds a `&mut [u8]` over it before the push read fills it. Is that accepted? array-frontend-compaction (batch 2) should confirm (storage-core-buf-contract).

From batch7-2, "Docs and safety contracts":

- Plain gap bytes (storage-core-leaf-backends): `Plain::read_data` builds a `&[u8]` over the whole strided span, including the gap bytes between elements.
  - The Safety sections of `Plain::new` and `plain_ndarray_ptr` (plain.rs:97-108, 402-412) require the gap bytes to be in one allocation and not written. They do not require them to be initialized.
  - No code path reads a gap byte. Whether a reference over uninitialized gap bytes is itself UB is an open question in Rust.
  - Should the docs also require initialized gap bytes, next to K111 / K140?
- Errors sections (storage-core-leaf-backends):
  - `Plain::new` omits dims > i64::MAX.
  - `plain_ndarray_ref` / `_view` list only ndim and negative strides, yet a valid broadcast f64 view of more than 2^61 elements fails `check_shape_overflow`.
  - The limit is intended library-wide, but these constructors do not document it.
- `tune`'s docs say InvalidArgument "if a block dim is 0". But a 0 in a non-fixed dim of a partially fixed explicit `block_shape` (e.g. [0, 64] with fixed [false, true]) is silently rescaled. This is harmless; the docs overstate the check (storage-compact-params).

From batch7-3, "Safety contracts":

- `materialize_pipeline_out_buf` builds a writable PoolBufMut with aliasing 0 strides through `from_pool`, whose Safety section forbids aliasing strides. It becomes read-only only after a successful run, so on an Err it stays writable in the slot. Nothing can observe it today. Should `from_pool`'s contract be relaxed to allow this, or should the buffer be made read-only before the run (pipeline-nodes)?

From batch7-4, "Safety contracts and the public surface":

- SubDtype push (sub_dtype.rs:105) and every pull consumer rely on no storage building a zero-size Index through `Index::new_unchecked`. That is only debug_asserted (index.rs:45). K153 / K154 cover the 32-bit truncations to zero. The roughly 20 `new_unchecked` sites in shape ops, reductions and compaction were not audited for 64-bit zero-size paths. A zero-size Index under SubDtype push would make `get_unchecked` read out of bounds (select-transmute-subdtype).
- `Dtype::new_struct_borrowed_unchecked` (dtype.rs:624) is a public, doc-hidden `unsafe fn` used by `derive(Dtyped)`, and it has no `# Safety` section. SubDtype relies on the invariants it skips: field offset + size <= itemsize, and fields tiling the element. Should the contract be documented, even if the fn is meant for the macro only (select-transmute-subdtype)?
- `PoolBuf::as_slice` / `as_mut_slice` (buf_pool.rs:108-117) build `&[u8]` / `&mut [u8]` over the whole pool capacity, including bytes never written. Select, SubDtype push and NdCopier wrap these slices. Miri accepts this today, but Rust's rules have not settled whether such references are valid. This affects the whole crate (select-transmute-subdtype).
- `pub use util::*` also exports the doc-hidden `bench_util` at the crate root, as `jix::bench_util` besides `jix::__private::bench_util`. The Safety section of `nd_copy` does not require `shape.len() == src_strides.len() == dst_strides.len()` or `shape.len() <= 8`. Whether a mismatch panics or is UB was not checked; it is reachable only through the unsafe fn (types-dims-errors-root).
- The doc-hidden public `ArrayStorage::read_as_elementwise_pipeline` accepts a user-built `Index` (`Index::new` checks no shape). It is safe only because every leaf validates the index first and the returned pipeline cannot be used outside the crate. Should it check the shape itself, or become pub(crate) (types-dims-errors-root)?

From batch7-4, "Errors and their documentation":

- When a push read fails with an ArithmeticStatus error, should `to_buf_strided_slow_dyn` (read.rs:540-556) first read the remaining pieces, so that `out` ends up fully written, as it does in the pipeline (pipeline.rs:310)? Or should `to_buf_strided_into` / `to_buf_slice` / `numpy(out=)` document that `out` is unspecified after an Err (concept-arith-semantics; K169)?
- The Errors sections of `to_ndarray_sub`, `to_buf_slice`, `to_buf_strided` and `to_buf_strided_into` do not mention `ErrorKind::Arithmetic`. Yet all four return it for a lazy view with integer division by zero or a negative integer power (types-dims-errors-root; covered by K169's suggested fix).
- With more than 8 ranges, `check_ranges` checks ndim before comparing lengths. So all four read entry points return TooManyDimensions, where their docs promise InvalidIndex for a wrong number of ranges. Should the docs or the order of the checks change (types-dims-errors-root)?
- The `ErrorKind::Arithmetic` doc (error.rs:75-76) says "hit a result it can't represent", yet MIN / -1 also has no representation and wraps silently. The public `ElementwisePipeline::read_bulk` docs (pipeline.rs:46-48) link to the pub(crate) `ArithmeticErrorKind` (concept-arith-semantics).

From batch7-5, "Internal invariants and dtype conversion":

- `read_layout_order` must be a permutation of 0..ndim (array.rs:570-578, util.rs:145-177). A duplicate makes `PyArray_Transpose` raise, and an out-of-range entry panics at `drop_dims[dim]` / `np_dim[dim]`. Only its length is debug_asserted (params.rs:791). Should the permutation itself be asserted (py-core-read-path)?
- A gap in the K143 fix: `dtype_from_numpy` sorts fields by offset with a stable sort, so a zero-size field at the same offset as a non-empty field is accepted or rejected depending on numpy's names order ("field b is at offset 0, expected 4"). Sorting by (offset, itemsize) would fix it; very rare input (py-core-dtype-surface).
- Latent: `dtype_from_numpy` picks a scalar kind from (descr.kind, itemsize), never from the type number. A third-party numpy user dtype that reports kind 'f' / 'i' / 'u' / 'c' with a standard itemsize but a different encoding would be read without error. No concrete instance found; ml_dtypes uses kind 'V' (py-core-dtype-surface).

From batch7-6, "Documentation and invariants":

- Stale NdCopier docs (util-nd-copier):
  - The comment at `nd_copy.rs:94-95` and the NdCopier type doc (`:6-13`) still say NdIterUnordered drops unit dims.
  - Since c28c62a the pre-pass does it for 0 or 1 long dims, and it skips the stride / shape length check there.
  - A `debug_assert_eq` on the lengths at the top of `copy()` would restore the check.
- `fill_contiguous` (`nd_copy.rs:441`) is a `pub(crate) unsafe fn` with no Safety section. Its typed arms read `*src` even when `n == 0`, while the untyped arm returns early. Should the contract (n, src, dst, overlap) be documented before a second caller appears? (util-nd-copier)
- An undocumented invariant (concept-composition):
  - "`spec().flags().is_compact()` implies `as_compact().is_some()`" is documented nowhere, yet `MaybeCompact::as_compact` unwraps on it (`maybe_compact.rs:106`).
  - A new forwarder that keeps its inner's spec but the default `as_compact()` would panic in `maybe_compact().write_to()`.
  - Should it be documented on `ArrayStorage::as_compact`?
- Should the docs say a map_multiple closure must be pure? (util-nd-arr-sequence)
  - MapMultiple, like every fused pipeline, computes a position only once along dims where every operand has stride 0 (`pick_output_layout`).
  - So a side-effecting `map_multiple` closure over broadcast inputs runs fewer times than the logical element count.
  - The closure is only bounded by `Fn`, and the docs do not say it must be pure.
- The PRIMER / context docs assume fearless_simd 1.1.0, but `jix/Cargo.lock` resolves 1.2.0. (dynamic-rust-differential)
  - In release, 1.2.0's software `mul_add_precise` (SSE2 / SSE4.2) agreed with the scalar fn and hardware FMA on every input class, on x86_64 and i686.
  - The NEON and Fallback paths remain unexercised.

### Params and archives

From batch7-2, "Compaction params semantics":

- Is the chunk-size source intended (array-frontend-compaction)? Compaction chunks follow the SOURCE spec's `read_size`, never the caller's `params.read_size` (compact.rs:219). `compact_ndarray_with` always uses the default, while `compact_fn_with` / `compact_ndarray_ptr` use the caller's. This affects only performance and memory, but it is inconsistent.
- Should `tune`'s padded-shape and block-size checks run only when blocks are actually built, that is in `compact_with`, `write_to` and archive reads (storage-compact-params)? Scalar::new and Plain::new compute an auto block shape only to discard it (K161). A fix could build their spec without `tune`, or skip the padded check when the flags are not those of a compact storage.
- Two usability traps follow the documented inheritance; they are worth a maintainer opinion (storage-compact-params):
  - All-fixed flags with no `block_shape`, on a source derived from Plain or Scalar, give 1-element blocks (the K121 granularity).
  - A tiny all-fixed source block makes `compact()` of a broadcast produce millions of tiny blocks.

From batch7-5, "Archive I/O":

- Should file-like positions be computed without `tell()` at all (`seek(SeekFrom::Current(-buffered))`)? Then a seekable reader with an inconsistent `tell()` also works, and the K177 panic goes away without validating `tell()` (py-core-archive-params).
- For K178: decide "created by this call" from the open itself (create_new first, then fall back to opening the existing file), resolve the path to an absolute one before detaching, truncate through the fd (`set_len(0)`) before any unlink, and unlink only if the path still names the same dev / inode. Core `write_to_file` needs the same change (py-core-archive-params).

From batch7-6, "Archive parameters":

- `Array::read_from` and the other archive readers ignore a reader-side `block_shape` of any length, as documented. But a `block_shape_fixed_dims` of the wrong length returns Err ("ndim does not match block_shape_fixed_dims length"). Should the mask be ignored too, since its block shape is? The probe was the now-deleted `jix/tests/hunt_2026_11_16_batch7_6__dynamic_rust_differential_10.rs`. (dynamic-rust-differential)

From the #106 / #107 scan, "Archive format compatibility and versioning (K184)":

- **Is breaking pre-#106 compatibility intended for 0.0.x?** `todo.md` still lists "document archive compatibility".
  - If yes, the format still needs a version marker or a fresh field number, so the next change fails with a clear "unsupported version" instead of a prost wire-type error.
  - If no, `reserved 2;` plus a new field number for Semver fixes both directions.
  - The verifier did not check whether the PR skipped the buf breaking-change job with the `schema-skip-breaking` label. (codec-archive-archive-io)
- **`lib_version()` drops Cargo build metadata** (there is no CARGO_PKG_VERSION_BUILD), so `lib_version_matches_cargo` would fail for a `+meta` version. Cosmetic today. (codec-archive-archive-io)

From the #106 / #107 scan, "File-like readers and writers" (#108 fixed K188):

- **`read_array(file_like)` now requires SEEK_END** (for `stream_len`) **and nonzero SEEK_CUR** (for the K177 restore). Is that the intended minimum contract? If so, the docstring should say so. Also, when the restore seek fails, the decoded array is discarded and the stream is left after the read-ahead. (py-core-archive-params)
- **`write_array` to a file opened in 'ab'** detects append mode only in finalize. By then the header, locations and TOC are already appended, and nothing truncates them on the file-like path. Is that trailing garbage acceptable? (codec-archive-archive-io)

From the #106 / #107 scan, "Params semantics (K190 and nearby)":

- **Codec params:** inherit them per key (merge the source's EncoderParams with the explicitly set fields)? Or document, in the Python `compact` / `write_array` docs and the Rust `level()` / `filters()` docs, that setting any codec key resets the others? A test should pin it either way. (py-core-archive-params)
- **`compact_with(ArrayParams::new().block_size(X))` on a source with an all-fixed block shape** (any Compact built with an explicit block_shape) ignores X, with no error. `tune` rescales only non-fixed dims. The docs say a compact source keeps its block shape by default, so this is arguably intended; it needs a decision or a doc line on `block_size`. (storage-compact-params)
- **`tune`'s doc** says it fails with InvalidArgument "if a block dim is 0", but a 0 in a non-fixed dim is silently rescaled. Doc nit. (storage-compact-params)

### Numerics and SIMD

From batch7-3, "Semantics and consistency":

- bool8 Max / Min / Reduce pass a non-canonical true byte (e.g. 2) through, while All / Any normalize to 0 / 1. Is that intended? Still open since batch6 (reduction-variance-bools-custom).
- K108 complex variant: for complex data whose mean difference overflows in one component, `delta * Complex(r, 0)` makes both mean components NaN via inf * 0, one merge level earlier than for real data. A K108 fix should cover complex too, e.g. by not scaling a complex delta through a complex multiply (reduction-variance-bools-custom).
- MapMultiple reports a shape mismatch as InvalidArgument but zero arrays as InvalidShapeOperation, while Op2 and Stack use their own kinds. The error kinds of multi-input constructors are inconsistent; cosmetic (pipeline-plumbing).

From batch7-4, "SIMD dependency and level coverage":

- fearless_simd now resolves to 1.2.0 (div-rem, arith-pow-unary, cmp-minmax-classify).
  - Cargo.toml says `fearless_simd = "1.1"` and the per-crate locks are gitignored, so wheels may build against any 1.x.
  - On the SSE2, SSE4.2 and Fallback levels, 1.2.0's `mul_add_precise_f32x4` / `_f64x2` are software FMAs: round-to-odd through f64 for f32, and Graillat-Muller for f64, with a scalar fallback outside 2^-400..2^400.
  - They run in every strided float divide_trunc / floor / euclid / remainder read on x86, and in every such read on armv7 and ppc64le.
  - A 2^18-pair comparison agreed with hardware FMA. But in-tree tests cover these levels with only 64 values, and only on the host's levels (K151).
  - Should the R8 assumptions (wrap, saturate, unordered ne) be re-checked for 1.2.0, or the version pinned?
- SIMD-vs-scalar agreement was verified only on x86 levels. Still unexercised: the NEON cast chains, NEON saturating narrows / truncates, and the native f16 arithmetic on aarch64+fp16 (concept-arith-semantics).
- Maximum / Minimum on aarch64: should the sign of zero for mixed signed zeros at least not depend on the element's position (SIMD body vs N=1 tail), even though the docs allow either (cmp-minmax-classify)?

From batch7-4, "Float accuracy and rounding policy":

- Should f16 Pow be correctly rounded? A fix needs a correct single f64 -> f16 rounding, and `half::f16::from_f64` does not provide one (K71; with F16C, half's `f64_to_f16` itself goes through f32 first). numpy has the same misround, so this is a policy call (arith-pow-unary; K171).
- f32 ** i32 goes through f64, while f32 ** i8 / u8 / i16 / u16 use f32 powf (arith.rs:358-368). So the same exponent value can round differently by an ulp depending on its dtype. Should the narrow exponent arms use the f64 path too (arith-pow-unary, concept-arith-semantics)?
- Past `EXACT_LIMIT`, the residual of `div_rem_trunc` (div_rem.rs:404-407) is not `a - q*b` when `qt - 1.0` rounds back to `qt`: the fma result is negative and `copysign(a)` flips it. Is it worth a comment, so no future change relies on that residual's sign (div-rem)?
- [SUPERSEDED by batch7-5 K169 / K175: such inputs run in f32, not f16] `jix.isclose` on bool / u8 input computes in f16 (the first Safe float in the table), so tolerances are rounded to f16. Should integer inputs go to f32 / f64 instead (cmp-minmax-classify)?

From batch7-6, "SIMD bit-exactness contract":

- Signaling NaNs in `Floor` / `Ceil` (dynamic-rust-differential):
  - The AVX2 / AVX-512 bulk body returns a quieted NaN, but the scalar fn returns the signaling NaN unchanged. Example: f32 0xffab4161 becomes 0xffeb4161.
  - The scalar fn also runs for the N=1 tail and for strided reads at the SSE2 baseline. So an element's quiet bit depends on its position in the array, which breaks the pipeline's "SIMD == scalar, bit for bit" contract.
  - Seen 14 + 114 times in ~59M comparisons on x86_64 release; not seen on i686 musl.
  - Should the contract exempt NaN payloads explicitly, or should the scalar floor / ceil quiet signaling NaNs?

### Python API semantics

From batch7-4, "Python scalar operands":

- Is it intended that every Python op rejects out-of-range Python ints with OverflowError, while numpy 2 compares them exactly (`u8_arr < 300` -> all True, `u64_arr > -1` -> all True) (cmp-minmax-classify)? The [2**63, 2**64) case is pinned as intended (K170).
- `where()` with a scalar bool condition returns the selected operand and skips the other branch (jix-py select.rs:68-75). With an array condition (a 0-d jix array included), core Select evaluates both branches, and an error in the unselected branch raises. Is that difference intended (concept-arith-semantics)?

From batch7-5, "Python ints and scalar vs list inputs (K170)":

- `jix.asarray(2**63)` and `jix.compact(2**63)` without `dtype=` raise OverflowError ("out of bounds for int64", operand.rs:55), while `jix.asarray([2**63])` gives uint64, as NumPy does for both. Likewise `jix.sum(2**63)` raises but `jix.sum([2**63])` works. Same root cause as K170, but a new trigger inside `asarray` itself. Should the bare-int path follow NumPy like the list path, or does the K170 decision cover it? (py-core-read-path, py-core-dtype-surface, py-core-archive-params, py-ops-dispatch-promotion, py-ops-arith-wrappers, py-ops-cmp-bitwise-select)
- Lists skip the Python-int policy, because numpy converts them into typed arrays first: `jix.equal(i8_arr, [1000])` works but `jix.equal(i8_arr, 1000)` raises, and `jix.add(u64_arr, [2**63])` and `concatenate([u, [2**63]])` succeed (py-ops-cmp-bitwise-select, py-ops-arith-wrappers).
- Other edges near K170: `roll` raises OverflowError from its i64 parameter with a different message (py-core-dtype-surface), and `log(base=2**63)` is accepted because base is a float parameter (py-ops-arith-wrappers).

From batch7-5, "Dispatch and promotion policy":

- Power: should the (float, i32) slot win for a Python int exponent of any size (K181), or should dispatch try the (float, float) slot when the int does not fit i32? The same question applies to (int, u32) vs (int, int64) for integer bases with exponents `>= 2**32` (py-ops-dispatch-promotion).
- isclose: should integer and bool inputs compute in f64, as numpy does? Today the tolerances round to f32, e.g. `isclose(u8[1], u8[2], rtol=0, atol=0.99999999)` -> True (py-ops-cmp-bitwise-select; K175). py-ops-arith-wrappers guessed the rounding concern might apply to the Rust ApproxEq API; it does not, because core takes typed tolerances.
- `bitwise_rotate_left` / `_right` accept only bool / u8 / u16 / u32 amounts, so the most common numpy integer arrays (`np.arange` -> int64) raise TypeError, while the shifts accept them. This is documented; should signed amounts with a range check be accepted (py-ops-cmp-bitwise-select)?
- Cosmetic: for a Python int amount, rotate's error message shows the pre-cast dtype, e.g. "does not support operands with dtypes [bool, u32]" for `rotl(True, 1)` (py-ops-cmp-bitwise-select).

From batch7-5, "where() semantics":

- Should a 0-d jix bool Array get the same scalar shortcut as a 0-d numpy array or `np.bool_` (that means reading its one element), or should the docstring say that only Python / numpy scalars short-circuit (py-ops-dispatch-promotion, py-ops-arith-wrappers, py-core-dtype-surface, py-core-read-path; K179)?
- `where(cond, x, x)` never reads `cond`, so an integer error inside `cond` is skipped, while `where(cond, x, x + 0)` raises. Should the docstring say that the unread branch or condition is never evaluated (py-core-dtype-surface)?

From batch7-5, "NumPy protocol surface":

- `np.sum(a)`, `np.mean(a)`, `np.max(a)` etc. on a `jix.Array`: NumPy's `_wrapreduction` calls `a.sum(axis=None, out=None)` via getattr, which probably raises TypeError on the unknown `axis` keyword. Not tested. Now that `__array__` exists, users may expect these to work (py-core-read-path).

From batch7-6, "NumPy protocol surface":

- How should K183 be fixed? (dynamic-python-differential)
  - Option 1: accept NumPy keyword aliases (`axis`, `out=None`, `keepdims`, `dtype=None`) on the reduction methods. `_wrapreduction` prefers `getattr(obj, 'sum')` for any non-ndarray. So accepting the aliases, or renaming the methods, is the only way to keep both the jix signatures and `np.sum` working.
  - Option 2: define `__array_function__`, converting via `__array__` or raising a clear error.
- `reversed(z)` raises TypeError "jix.Array is not a sequence", while `list(z)` iterates through `__getitem__`. `x in z` on n-d raises ValueError, which K172's notes already mention. Both have the same root cause: no `__iter__` / `__contains__`. Should the K172 fix also add `__reversed__` (or `__iter__`) so the sequence protocols agree? (dynamic-python-differential)
- Some 0-d calls raise where numpy returns a result:
  - `jix.argmax` / `argmin(a0)` and `jix.roll(a0, k)` raise "dim must be specified for arrays with ndim != 1".
  - `jix.tile(a0, n)` raises.
  - Probably intended (batch 6's argmax dim=None question), but nothing documents it for roll / tile. (concept-degenerate-shapes)
- var / std with `ddof >= n` return NaN where NumPy returns inf for a nonzero spread, e.g. `jix.var([1.0, 3.0], ddof=2)`. The Rust docs state it (`variance.rs:73`, `:301`), but the Python docstrings do not. Is that gap intentional? (dynamic-python-differential)

From the #106 / #107 scan, "Python error classes and messages":

- **Core error kinds without their own mapping become RuntimeError** (`jix-py/src/util.rs:90-102`), for example InvalidShapeOperation and InvalidArgument. So these raise RuntimeError where numpy raises ValueError:
  - `jix.flip(x, dim=(0, 0))`;
  - concatenate / stack with mismatched shapes;
  - duplicate dims in permute_dims / sum;
  - squeeze of a non-1 dim;
  - reshape to a wrong size.

  Is that intended after #106's "better errors"? (shape-ops-join)
- **Concatenate's error messages** say "cannot stack arrays of different shapes/dtypes" (concatenate.rs:103, :110). Cosmetic. (shape-ops-join)

### Tooling, test infrastructure and review gaps

From batch7-2, "Test infrastructure":

- i686 debug builds panic in `NdCopier::scalar_fn::<u64>` (the nd_copy.rs:117 debug_assert: align_of is 4, the dtype alignment is 8) on every push copy of an 8-byte, 8-aligned dtype, e.g. a Plain f64 read through `permute_dims`. This is K8 (pilot F008 point 4) and still open. Until it is fixed, i686 experiments need `--release` or 4-byte dtypes. Raised by storage-core-leaf-backends; array-frontend-compaction hit it too.

From batch7-4, "Tooling":

- Under `cfg(miri)` the lib emits unused-import warnings (context.rs:1 `UnsafeCell`, codec/mod.rs:11). They are harmless, but a future Miri CI step with `-D warnings` would fail (select-transmute-subdtype).

From batch7-5, "Bookkeeping and stubs":

- K76 no longer reproduces after #105 (`rotl(64, 1)` -> int64 128, `rotl(64, u32_arr)` -> int64 [128, 256]; pinned by test_bitwise.py:248-265), but `KNOWN.md` and `todo.md:17` still list it as open (py-ops-dispatch-promotion, py-ops-cmp-bitwise-select).
- `remainder` (div_rem.rs:163) and `Array.remainder` (array.rs:989) use a string annotation in `#[pyo3(signature = ...)]`, which CLAUDE.md says to avoid. It probably resolves only because divide's `RoundingMode` INPUT_TYPE already imports `typing.Literal` into the stub. Check the generated `jix.pyi` (py-ops-arith-wrappers, py-core-dtype-surface).

From the #106 / #107 scan, "Review gaps":

- **jix-py GIL detach by element cost:** the read entry points run without the GIL and write into numpy buffers, and read-paths did not review that. py-core-archive-params checked that the detached paths touch no Python objects and that the heuristic cannot overflow. A dedicated look at the read-path side is still open. (array-frontend-read-paths)

### From the second scan of #106 / #107

ReadTiling and the single-pass read (K198; #108 fixed K192, K197 and the identity Slice / Flip / Roll part of K198):
- K198: should `&dyn StorageBase` forward `read_as_elementwise_pipeline`, or demote its tiling with `forwarded()`? The hunter prefers forwarding the pipeline, as the smart-pointer impls in ptr.rs do.

32-bit region checks (K193, K194):
- K193 and K194 share a root: `check_region_size` runs on pull reads that return zero-stride or existing-memory views, which allocate nothing. Should those pulls skip the check on 32-bit, which would fix both? Or should the single-pass decision (read.rs:458) and the stepped-Slice box check account for the input itemsizes, for example by carrying a maximum leaf itemsize in the spec?
- Still unexecuted: K193 through the x86 / armv7 Python wheels, and the batch7-5 32-bit slice over-rejection ("any slice on a dim longer than 2**31-1 raises IndexError"). Both need an i686 or armv7 CPython build of the extension.

Python index and shape arguments (K195; #108 fixed K196 and K200):
- K195 and the batch7-5 32-bit slice question could share one fix: read start / stop / step from the slice object as Python ints (or Option<i64>), instead of relying on `PySlice_Unpack` and the `Py_ssize_t::try_from(length)` guard. The maintainers should decide whether strict bounds or clamping is the contract for bounds beyond Py_ssize_t.
- #108 rejects bool shape entries in reshape / broadcast (K200). Should the `read_size` / `block_shape` params, which take u64 / u32, reject bool too? numpy rejects bool in shapes but accepts it for repeats / shift.

numpy dtype metadata (where; #127 fixed K199):
- where / stack / concatenate of plain numpy arrays, and `jix.asarray` without `dtype=`, drop numpy dtype metadata and struct titles. jix arrays made with `asarray(dtype=)` keep them through the same ops. This is consistent across paths, but users lose titles silently. Is it intended?
- `where()` takes the result's numpy dtype from x only:
  - `where(c, 0, xm)` and `where(c, plain_i4_arr, xm)` drop y's metadata.
  - `where(c, xm, 0)` and the scalar shortcut `where(False, 0, xm)` keep it.

  #107 added `test_where_broadcast_keeps_numpy_dtype`. Should the dtype be merged from both branches, or kept only when x and y agree?

Python boundary, other:
- #107's `advise_huge_pages` is reached only from `Array::to_ndarray_sub` (read.rs:226). jix-py's numpy() allocates through numpy, so Python never gets the huge-page advice. Is that intended?
- The `LazyLock` around `advise_huge_pages` calls `std::env::var` (page_size.rs:17) on whatever thread first reads 4 MiB or more. That races with a concurrent C-level `setenv` in the same process. Rust API only; Python cannot reach it today.
- Free-threaded builds should be checked on 3.14t, together with K152. The point to confirm is that no jix-py internal state races: the frozen PyArray with its Mutex cache, the LazyLock dispatch tables and the PyOnceLock init.

Verification baselines:
- The pre-#106 baselines of K194 and K198 are argued from the `a7b0656` source (`with_cleared_flags`, and the `plain_read`-only single read), not from a rebuilt binary. Only K193 was confirmed against a build of `a7b0656` (i686, 4/4 pass).

### From run 2026-12-10-scan-129-1

#### Concurrency, locks and snapshot semantics (K207, K210, K211)

- Are torn reads of tiled lazy views over a mutable array (K211) intended? (lock-ptr-any)
  - If they are, the StorageRwLock docs and the Python mutable-array docs should say that one read of a view is not a snapshot.
  - The writer-preferring starvation of tiled readers may also deserve a note: each tile queues behind every pending write.
- Is the outcome of writing to a StorageRwLock array while a lazy view of it is being read documented? Cases: a `map` closure that writes it, or a Python `write()` callback during write_to or compaction. (context-cache)
  - Op results cached within one scope give snapshot semantics per region, but the reads are not atomic across chunks.
  - jix-py's docs (array.rs:628, :928) forbid modifying the array from another thread during the call. They do not cover same-thread writes from callbacks.
- `write_array` / compact of a mutable Plain, or of a tiled lazy view of a mutable array, takes the lock once per chunk. A concurrent `__setitem__` can then yield a file or copy that mixes old and new data, while a mutable Compact is written under one read lock and is atomic. Is that difference intended? (write-api-plain-py)
- std documents that `RwLock::read` "might panic" when the current thread already holds the lock. Some paths take a second read guard on the same thread: a write_to callback that reads the array, or code that keeps a StorageVariantRef or `info` and reads again. On Linux these deadlock only when a writer is waiting; on the macOS / Windows wheels (queue-based rwlock) they might panic instead. Not verified. (lock-ptr-any)
- The K207 fix likely needs the compact branch of `Array::write_to` to release the lock before any user I/O (copy the block bytes, or stream from a snapshot). Should `write_to(file-like)` of a `may_lock` array also detach the GIL while acquiring the lock? (lock-ptr-any)
- A same-thread write while a `downcast_variant_ref` guard is alive deadlocks, because std RwLock's write has no same-thread check. (methods-write) This is K207 / K210's area. K210's write-up notes that turning this case into an Err needs per-thread reader tracking.
- A `write()` callback that reads the same mutable Compact self-deadlocks if another thread waits to write it. (write-api-plain-py) This is K207's `callback_read` case.

#### Aliasing and the Python boundary

- jix-py reads numpy-backed Plain arrays (`plain_from_numpy` -> plain/read.rs:42) and `__setitem__` sources with the GIL released. Another Python thread writing the same numpy array, at any element and not only in gaps, is then a data race on a live `&[u8]`. Is this accepted (numpy's C code has the same race) and documented anywhere? `plain_from_numpy` does not establish `PlainBase::new`'s Safety requirement ("none of it is written while the array is read") for writable numpy arrays. (construct-read)
- Interaction with K109. For a mutable Compact, `PyWriter::write` may hand Python a memoryview that points straight into the lock-protected `block_data`, since BufWriter passes large writes through. A view kept past `release()` (K109) then outlives the read lock, and a later Compact write can free that memory (a `shrink_data` repack, or Vec growth). Worth adding to K109's notes. (write-api-plain-py)

#### Contracts and documentation of the Plain / StorageMut API

- Should `PlainBase::new`'s Safety section forbid overlapping or broadcast elements for `PlainDataMut` owners, as `plain_ndarray_ptr_mut` does? Or should write.rs reject them, as `check_out_buf_impl` and `as_ndarray_mut` do? Today's state contradicts `from_slice_mut`'s documented contract (K208, K209). (methods-write)
- K201: should the fix also guard `plain_ndarray_ref` (immutable)? `as_ptr` never un-shares, so it is fine today. Should a test pin `plain_ndarray_ref_mut` on a shared ArcArray and on a CowArray view? (construct-read)
- K204 in release builds is argued, not run: does any ndarray 0.17 method (`invert_axis`, a negative-step slice, `merge_axes`) do real pointer arithmetic with the negative length-1 stride? The hunter found only an isize::MIN negation overflow, which panics in debug and wraps in release. (methods-write)
- `StorageMut::write_data_fn`'s Safety section says nothing about the `spec` argument. (lock-ptr-any) Partly answered by compact-write: a spec with a different ndim panics cleanly before any mutation and is not UB, so only the doc wording remains.
- Map closures have no Send / Sync bound and can capture `&Context` and an array behind a RefCell. A nested write with the same Context can therefore run inside the source read of an outer `assign_array` / `assign_ndarray_ptr`. Is any `&mut` into the Context held across the `data()` call? (write-api-plain-py) Partly answered:
  - compact-write: the Encoder borrows the compressor only inside `compress()`, and nested cache scopes are restored on exit.
  - context-cache: no user callback runs while the UnsafeCell `&mut` is held.
- Pull results are inconsistent. An op with a cache id returns a read-only buffer on a miss (`into_shared`), while a storage without one returns a writable `PoolBufMut`. The docs allow "may be read-only"; should callers rely on writability anywhere? (context-cache)
- `bug-hunt/context/array-frontend.md` says scalar-operand ops (#117) have no cache id. In fact they wrap Op1, which creates its own id. This is harmless, but the doc should be fixed so later hunts are not misled. (context-cache)

#### Compact writes, archives and repacking (K205, K206)

- Should `shrink_data` be best effort, skipping unreadable locations and keeping their original (offset, len)? Or should it run before the commit, so that its failure leaves the write unapplied? The second option makes a write to a valid block fail permanently for a table with one bad block. (compact-write)
- Should Strict validation reject duplicate or overlapping block locations? Or should `to_owned` / `write_content` bound their output (e.g. `try_reserve` with an Err), so that a small file cannot force an N x D copy? jix never writes such files, so rejecting them at load looks cheap. (compact-write)

#### 32-bit sizes

- K203 in release builds on other chains: what does a zero-size Index do in a Compact leaf? For example, an archive written on 64-bit with a 2^32 dim, read on 32-bit and then passed to `to_plain`. What about reductions and reshape? Only broadcast and element-wise chains were probed: the broadcast chain returned the Err cleanly, and the element-wise chain panicked. (construct-read)
- Compact writes allocate `block_buf` (block_len) and `compressed_buf` unconditionally, even when every chunk is written in place. With max-size 1 GiB blocks on 32-bit, together with K185's 2-block chunk growth, this makes writes infeasible. Is that acceptable, or should the K185 fix (clamp the grown chunk) also cover compact.rs:950-977? (compact-write)

#### Buffer pool

- When a cache scope ends (`to_buf_strided_checked`), is a Shared pull result that write.rs still holds safe from being returned to the pool twice, once by the scope and once by write.rs's `return_buf_strided`? The hunter did not follow `BufferPool::return_shared`'s refcount handling. (methods-write)

### From run 2026-12-10-scan-129-2

#### Read params and target block size in compaction, archives and pickle (K212, K213, K215)

- `params.rs:164` and `array/compact.rs:31` say "The new array also keeps the source's read size". Is that meant to override `tune`'s one-block minimum when the size kept is only the source's machine default? If so: (clone-pickle)
  - `compact_ndarray_with` (`construct.rs:108`), archive reads and unpickling should do the same.
  - Pickle should always store `read_size`. Today `pickle.rs:29-32` compares it with the process default, which is not what the reader produces.
- Should arrays read from an archive carry the L1-derived target block size instead of the stored block's byte size (`archive/array.rs:533-539`)? Alternatively, pickle could store the target `block_size` next to `block_shape_fixed_dims`. (clone-pickle; K213)
- Is it intended that `assign_array(.., None)` follows read semantics, taking the read params of the array being read (the source), while `assign_ndarray_ptr` uses the target's? (compaction-write; K215)
  - If yes, only the doc at `write.rs:153-155` needs fixing.
  - If no, the Compact write could take its chunk size from the target spec instead of the context.
- Should `Scalar::new` take `ReadParams` again? Since `c705a54` it always uses `CompactParams::default`, so a `read_size` set on a context-free scalar operand is silently ignored. (erasure-forwarders)
- `read_data_slow` allocates a full-block pooled tmp buffer (up to 1 GiB), even when every block of a multi-block read decodes straight into `out`. (compact-read-path)
  - On 32-bit, the `params.rs:24` suspicion (read-size cap of 2^30-1, below a 1 GiB block) may make reads of arrays with max-size blocks decode the same block once per piece. That would be the K212 mechanism.
  - Not measured.

#### Concurrency and snapshot semantics (K214)

- Should K214 be folded into K211 as new sites, or kept separate? (compaction-write)
  - The new sites are the compaction loop, `write_to` of a mutable Plain, and writes from a mutable source into a Compact target.
  - A K211 fix in `to_buf_strided_checked` would not cover these chunk loops.
  - The cheap fix for compaction and `write_to` is to hold the variant read guard for the whole operation, as `copy.copy` and `write_to` of a Compact already do.

#### Contracts and documentation of the storage traits

- Can a push-mode read hit the cache at all, with `OutBuf::set` taking the push branch over cached Shared data? (read-contract)
  - Pushes never fill the cache, and shape-op cache scopes hide an outer cache, so the branch looks dead.
  - If it is meant to stay, a test that reaches it would help.
- The docs of `StorageMut::write_data_fn` do not require `spec` to have the target's ndim. Should the contract say so? scan-129-1 asked the same question. (read-contract)
  - Compact's `write_data_fn_impl` indexes `spec.block_shape()[dim]`, with only a `debug_assert_eq` on the length.
  - Through the public unsafe API, a spec with fewer dims gives a safe index panic and one with more dims gives odd chunking. Neither is UB.
- The `StorageMut` Safety section does not say that a pulled source buffer must have exactly `index.ndim()` strides, although the Plain write relies on it. All in-crate closures meet it. One line in the doc would close the gap for direct callers of the unsafe API. (read-contract)
- `CompactBase::new` only debug-asserts that the spec's block shape matches the table's `block_size` / `nblocks` (`compact.rs:223-234`). (compact-read-path)
  - A cheap `ensure!` would turn a future geometry mismatch into an Err. Without it, a matching `block_size` with a different shape gives wrong data.
  - In a release build today, a mismatch can only give `InvalidBufferSize` or an index panic, never UB.
- `to_plain` and `to_ndarray_sub` assume that the push read fully covers their uninitialized allocation, at strides built from `read_layout_order`. (read-paths)
  - This holds only if `read_layout_order` is a permutation of 0..ndim, and that is only debug-asserted.
  - Every construction the hunter checked yields a permutation. Should it be validated in release builds too?
- `Array::get` with more than `NDIM_MAX` indices returns `TooManyDimensions`, but its doc lists only the wrong-ndim and out-of-bounds errors. A doc nit. (read-paths)

#### Uninitialized memory

- Three places build a `&mut [u8]` over uninitialized memory before the push read fills it: (read-paths)
  - `to_plain`, with `slice::from_raw_parts_mut` over a fresh `PlainDataOwned` allocation;
  - `to_ndarray_sub`, with `cast_slice_mut` over a `Vec<MaybeUninit<T>>`;
  - the pool buffers.
- Miri accepts all three. Whether this is acceptable is still the open item at `bug-hunt/report/REPORT.md:587-593`.

#### Python surface: Scalar operands and NumPy dtypes

- Should a Scalar's plain variant count as a plain array for `numpy(copy=None/False)`? `jix.asarray(5).numpy(copy=False)` now returns a zero-copy, read-only array with all strides 0, while the docs say only plain arrays come back as views. This is harmless but undocumented. (erasure-forwarders)
- `Scalar::downcast_variant_ref` rebuilds and tunes a spec on every call. Is that cost acceptable in jix-py, where `numpy()`, `__copy__` and pickle call it on hot paths? (erasure-forwarders)
- `jix.compact` never passes a user NumPy descr on to its result, and pickling a Compact does not store one. `copy.copy` and Plain pickles do (through `copy_numpy_dtype_from` / the `dtype` param). (clone-pickle)
  - Probably harmless given K176.
  - Not checked for struct descrs with titles or metadata.

#### 32-bit

- K216 was reproduced in Rust on i686. Its Python 32-bit path is argued from the code only: `a[...] = 0` through the `__setitem__` fast path, on a mutable compact array over 2 GiB. (compaction-write)
- `to_owned` reserves the sum of the block lengths with `Vec::with_capacity`. If the data section of a valid mmap'd archive exceeds `isize::MAX`, this panics with 'capacity overflow' instead of returning an Err. Not tested on i686, where mapping more than 2 GiB is unlikely. (clone-pickle)

### From run 2026-12-10-scan-129-3

#### Read sizing, memory bounds and read-size inheritance (K218, K212, K213)

- **K218's fix is a design choice** (types-error-root). The options:
  - size read tiles by the widest itemsize in the storage chain, e.g. with a `max_itemsize` in `ArraySpec`, as the element-wise pipeline does with `MAX_ITEMSIZE`;
  - have `SubDtype` read its parent in read-size-bounded pieces at the parent itemsize. This also covers K193 / K194 on 32-bit.
  - Narrowing casts and comparisons over Tiled leaves follow the same pattern, with ratios <= 16. Someone who owns `read.rs` / `sub_dtype.rs` should decide.
- **K212's fix needs a decision** (storage-compact-params). The options:
  1. unpickling applies `ReadParams::default()` when `read_size` is absent;
  2. pickle always stores `read_size` for compact arrays;
  3. `tune` raises the read size on every path, inherited read params included. This changes what `compact_with` keeps from the source, which is documented as "keeps the source's read size".
- `tune` raises the read size to the target `block_size` (L1d or the `block_size` param, `params.rs:482-494`). When the block shape was auto-computed with padding constraints, that is not the actual block bytes, so the raised min can exceed the real block. This is harmless but inconsistent with the "at least one block" doc. If K212's fix keeps or extends the raise, it should use the actual block bytes. (storage-compact-params)
- Is it intended that pickling drops the spec's `block_size`, and that `tune` in `read_body` floors the read size at the block bytes? (codec-archive-array-format-dtype)
  - If yes, `test_pickle_roundtrip` should say so for large blocks.
  - If not, pickle should always carry `block_size` and `read_size`.
  - The K213 verifier judged it not intended, since pickle deliberately extends the archive with in-memory params. The maintainers still need to pick the fix.
- 32-bit pull mode: `materialize` (`reduction/common.rs:388`) allocates the whole output before the state-size check at `:530` can fail. The in-tree test `var_state_buffer_must_fit_in_memory_on_32_bit` allocates about 716 MB and then gets Err. Not a bug, but moving the check before `materialize` would avoid the wasted allocation. (reduction-driver)

#### 32-bit size checks (K185 / K193 family, K216)

- The K185 pattern in `storage/compact.rs` `write_data_fn_impl` (`:948-967`): `scale_read_shape` can grow a write chunk to `2 * max_chunk` blocks, and `check_region_size` then runs on it. So a 32-bit write with exactly 1 GiB blocks could fail with a spurious "does not fit in memory". (codec-archive-codec-pipeline; scan-129-1 raised the same point)
  - Not filed: `compressed_buf` (~1 GiB) and `block_buf` (1 GiB) are allocated before that check, so a real 32-bit run would most likely hit a genuine OOM first.
  - A storage-compact owner should confirm the order and decide whether this belongs under K185.
- `storage/compact.rs:946` and `:984` compute `nblocks = product::<u64>() as usize` and `nblocks * size_of::<NewLoc>()` unchecked. This is probably unreachable on 32-bit, since `nblocks` is bounded by the `blocks_loc` table, which is in memory. Not verified. (types-error-root)

#### Latent hardening: invariants held only by debug_asserts or by today's callers

- Stale pipeline operands (pipeline-nodes):
  - `ElementwisePipelineImpl::to_buf` takes `&mut self`, but returns the operand pool buffers to the Context at the end (`pipeline.rs:316-318`). This leaves a stale `base_ptr` (`current_ptr` is nulled).
  - A second `to_buf` on the same pipeline would read freed or reused pool memory. This is unreachable today: every caller builds a fresh pipeline per call, and the trait is `pub(crate)`.
  - Should `to_buf` consume `self`, or should `return_buf_to` null `base_ptr` and assert on reuse?
- Aliased writable buffer on the Err path (pipeline-nodes):
  - In pull mode, `materialize_pipeline_out_buf` hands out a writable `StridedBuf::from_pool` whose len > 1 dims can have stride 0. This breaks `from_pool`'s documented no-aliasing contract until `make_readonly_if_aliasing` runs after a successful `to_buf` (`pipeline.rs:115-117`).
  - On the Err path the writable aliased buffer stays in the slot. Every current caller drops it.
  - Add a `debug_assert`, or make the buffer read-only on the Err path too?
- Tile containment in the reduction driver (reduction-driver):
  - `common.rs:590-596` rests only on `debug_assert`s plus the partition property of `NdIter`'s block extension, and so do `Index::new_unchecked` (`:599`) and the unchecked `get_unchecked_mut` (`:611`).
  - The hunter proved and tested that this holds today.
  - Should it become a cheap release assert, since a violation would be an out-of-bounds state write?
- `Array::get` (`read.rs:596-615`) (types-error-root):
  - It builds its `Index` with `Index::new` and never checks it against the shape. It relies on every storage's `read_data` running `check_out_buf` / `check_get_range`, which all current impls do.
  - PRIMER section 2 says storages may rely on entry-point checks.
  - Should the contract make leaf checks mandatory, or should `get()` call `check_region`?
- Shared cache ids (reduction-driver):
  - `StorageRwLock::new` copies the inner storage's cache ids into its spec, and a `CompactView` from `downcast_variant_ref` shares the Compact's id. So a push read through the lock can hit a cache entry made by a direct pull of the view in the same expression.
  - The hunter believes this is safe, because the variant ref holds the read lock while it is alive.
  - Worth confirming that no other path exposes a lock-free alias with the same cache id.

#### API consistency, error kinds and docs

- `Select` takes its codec only from `x` and `y` (`select.rs:88`), so `where(cond_compact_bitshuffle, x_plain, y_plain).compact()` uses the default codec. The `CompactParams` and `Array::compact` docs say a lazy view takes "the codec of the first compact array it reads". This is probably deliberate, since a bool mask's codec should not apply to the data; decide and document. (storage-compact-params)
- `Clamp::new` (`min_max.rs`) runs neither `check_shape_overflow` nor `check_dtype_size_nonzero`, unlike Op1 / Op2 / Map. The hunter judged it harmless: the itemsize is the same as the input's, and only built-in numeric types implement it. Is the inconsistency intended? (pipeline-nodes)
- A crafted file can make `tune` reject it: block bytes > 2^30, itemsize 0, or a shape * itemsize overflow. `read_body` reports these as InvalidArgument / UnsupportedDtype / InvalidShapeOperation. Should it map them to `ErrorKind::InvalidArchive` instead? (codec-archive-array-format-dtype)
- A `#[derive(Dtyped)]` packed struct whose fields all have align 1 round-trips through a file with `is_aligned` flipped from false to true. `Dtype::eq` ignores the flag, so only NumPy's `align` flag changes. Acceptable (K176 vicinity)? (codec-archive-array-format-dtype)
- `Decoder::decode` creates its DCtx with `zstd::bulk::Decompressor::new().unwrap()` (`codec/mod.rs:262`), so a zstd malloc failure panics (PanicException in Python). `Encoder::compress` maps the same failure to `CodecError`. Trivial, and reachable only under memory pressure. (codec-archive-codec-pipeline)
- `CodecParams::level` accepts any i8. zstd silently clamps 23..127 to 22, but the unclamped value is stored in the table and written to archives. Harmless, but the API never says that levels above 22 are clamped. (codec-archive-codec-pipeline)

### From run 2026-12-11-scan-129-4

#### Struct dtypes and the cached NumPy descr (K219)

- Is the field reordering (the `dtype_from_numpy` sort from #93) meant to be user-visible?
  - If yes, `Array.__array__(dtype=...)` should at least cast struct dtypes by field name.
  - If no, keep the source descr: cache it when wrapping or compacting a NumPy struct array, as
    `asarray(dtype=)` already does.
  - The same mechanism drops field titles; it is unchecked whether NumPy's `result_type` then
    rejects comparisons. (read-view)
- Should `Operand::from_any` cache the input NumPy dtype on the PyArray it creates
  (`set_numpy_dtype_if_missing`)? (operand-cast)

#### `__setitem__` semantics (K221, K223, K225, K226)

- K223: should the "a Python int into a float slot is unchecked" rule, pinned for ops at
  test_type_promotion.py:531, also apply to `__setitem__`?
  - If yes, document it at array.rs:942.
  - If no, range-check an untyped int against F16 in `cast_safe`. (operand-cast)
- K225: is NumPy's stripping of leading unit dims in scope for jix assignment?
  - The same applies to `m[...] = np.ones((1, 2, 3))` and to `z[()] = np.array([9])` on a 0-d
    target.
  - Either way, should the error be a ValueError with a message naming the user's shapes rather
    than the InsertDim'd intermediate? (mutation-pickle, dispatch-promotion, operand-cast)
- K226: may the results of a no-op op on a mutable array stay mutable aliases?
  - Several `is a` identities are pinned by tests: test_arith.py:103-111, test_complex.py:81-82,
    test_select.py:51/64, test_as_array.py:54.
  - If they may not, these ops need a non-mutable wrapper. A bare `PyArray::new(arr.clone())` is
    still mutable, because `as_mutable` downcasts the shared storage. (dtype-surface)

#### Aliasing, concurrency and unsafe hardening

- The setitem fast path (array.rs:980-983) checks `broadcast_strides` against `out_shape` but
  writes over `index`. The two agree only because `parse_index` builds both from the same ranges.
  Add a debug_assert, or derive `out_shape` from `index`, to protect the unsafe write against
  future callers? (dispatch-promotion)
- A NumPy value read in the detached fast path (`assign_ndarray_ptr`) is not protected against
  concurrent writes from another Python thread while the GIL is released. This is carried over
  from scan-129-1. (mutation-pickle)
- K109's memoryview can expose a mutable Compact's block data to Python, and feeding it to
  `__setitem__` of the same array breaks the no-overlap precondition of `assign_ndarray_ptr`. The
  K109 fix should also cover this path. (mutation-pickle)
- `numpy(copy=None)` on a `jix.asarray(writable_np)` source returns a read-only view, but Python
  can still write the source during a detached jix read (the K152-family Plain contract). Should
  the docs say so? (read-view)
- Pickle reduce now hands NumPy a read-only view of jix memory. So protocol-5 out-of-band
  PickleBuffers alias the jix Plain, and with `mutable=False`, `_unpickle_array` wraps them
  zero-copy. This looks harmless (both sides are read-only) but is undocumented. Add a sentence or
  a test? (read-view)
- Concurrent `write_array(path, append=True)` from two threads or processes uses no O_APPEND and
  no lock. The writers overwrite each other while both report success. Worse, a failing writer's
  revert (`remove_file` / `set_len`) can destroy the other writer's archive. Is that explicitly
  out of contract? (archive-params)

#### Resource limits

- Should the K116 recursion fix also cover `shares_storage_impl` / `visit_storages_impl` in
  misc.rs? It segfaults at about 30000 levels in debug. (mutation-pickle)
- `copy.copy` of a shaped array with Scalar storage (e.g. from the `jix.where` scalar shortcut)
  makes a dense Plain, turning O(1) memory into O(n). `to_plain` then aborts the process through
  `handle_alloc_error` on OOM instead of raising MemoryError, and so do `plain()` and the mutable
  unpickle copy. Meanwhile `copy.copy` of a broadcast view raises TypeError. Is that intended?
  (mutation-pickle)
- `dtype_from_numpy` expands a shared sub-dtype DAG into a tree, at 2^depth cost (1.8 s at depth
  18 in debug, capped only by DTYPE_NESTING_MAX = 32). Is a guard needed only if NumPy descrs can
  come from an untrusted source? (dtype-surface)

#### Error types and API consistency

- In `resolve_array_params`, more than 4 filters or more than 8 block_shape dims raise
  RuntimeError. An unknown filter or codec raises ValueError, and so does jix-py's own
  `check_ndim`. Intended, like the pinned compression-level RuntimeError? (archive-params)
- `jix.compact(np_arr, params={'read_size': r})` no longer uses `r` for the compaction pass
  itself (it did at c705a54). The output is identical and the docstring scopes read_size to the
  result. Is that the intended way to limit compaction memory? (archive-params)
- `binary_op_builtin` opts out only for None, str and `__array_ufunc__ = None`. So `a == b'x'`
  and `a == object()` raise TypeError ("Unsupported dtype: S1" / "O"), while `a == 'x'` returns
  False. Should bytes and object values opt out too? (dtype-surface)

### From run 2026-12-11-scan-129-5

#### Lock poisoning (K228)

- Should `StorageRwLock::element_type_change` ignore poisoning
  (`into_inner().unwrap_or_else(PoisonError::into_inner)`), as a re-tag that never touches the
  data could? Or should the `into_typed` / `element_type_change` docs, and `into_typed_dyn`'s
  "infallible", list the poisoned-lock InternalError? (pipeline-plumbing)
- If the source read panics during a write (e.g. a release-mode panic in a lazy op used as the
  right-hand side of `__setitem__` or `assign_array`), the target StorageRwLock stays poisoned
  for good, although the Compact and Plain write paths leave the data consistent. Is permanent
  poisoning intended, or should the poison be cleared after an Err / unwind that leaves the data
  intact? No panic reachable in this scan demonstrates it. (concept-mutation-aliasing)

#### Unsafe hardening and aliasing

- Should the typed-uninit-reference class (compact.rs:988, scalar.rs:102; K229) be fixed with
  `MaybeUninit` or raw writes, as K124 was for `Vec<T>`, or be documented as accepted next to
  the u8 pattern (F016 in `bug-hunt/context/util-memory.md`), which covers only `&mut [u8]`? (util-memory-helpers)
- context.rs:381 `.unwrap()` in `read_cached_impl` assumes every nested cache scope entered in
  `read_fn` was exited. `CacheScopeGuard` guarantees it today, including on unwind, but a future
  `enter_cache_scope` without the guard (or a `mem::forget`) would panic. Return an
  InternalError or skip caching instead? (concept-threads-send-sync)
- std's futex RwLock lets a waiting writer block new readers, so a recursive same-thread read of
  one StorageRwLock deadlocks against a writer waiting on another thread. Today only the Compact
  `write_to` holding its variant guard across a user `Write` (K207 family) does this. Should
  `StorageRwLock::read` also refuse a recursive read from a thread that already holds a read
  guard, as it refuses reads from the writing thread? (concept-threads-send-sync)
- jix-py PyWriter hands Python a memoryview over a mutable Compact's live `block_data`. A
  file-like `write()` that keeps a derived view (K109) and then mutates the array (append
  realloc, or `shrink_data` -> `to_owned`) leaves the view dangling. Please confirm the K109 fix
  covers this. (concept-mutation-aliasing)
- On a free-threaded build, another Python thread mutating a NumPy source while `__setitem__`
  reads it with the GIL released is a data race on NumPy-owned memory. It is documented as the
  user's responsibility (as_array docs); is that enough? (concept-mutation-aliasing)

#### Unsealed scalar op traits

- The `jix::scalar` op traits (Add, Sub, Mul, Div, RemainderTrunc, ...) are pub and not sealed.
  A user impl with a large `Copy` scalar (e.g. a 64 KiB `Big`) makes `ScalarKernel::apply_bulk`
  put `[Big; N]` on the stack (N up to 512 lanes; MAX_ITEMSIZE does not count the scalar,
  op2_scalar.rs:52, :74): about 8 MiB, a stack-overflow abort, not UB. Should the traits be
  sealed, or `ScalarKernel` pass the scalar by reference? (elementwise-ops-div-rem,
  elementwise-ops-arith-unary-rounding)

#### SIMD levels and float bit-exactness

- The div_rem SIMD bodies have never run on NEON or the Fallback level (armv7 / ppc64le
  wheels). A run of `div_rem_simd_bodies_all_levels` on an aarch64 host would settle it.
  (elementwise-ops-div-rem)
- Bit-exactness at SSE4.2 / AVX2 (and NEON / Fallback) was only argued from the fearless_simd
  source. The in-tree `simd_bodies_all_levels` tests compare with `same_value`, which treats +0
  and -0 as equal. Switching `assert_same_elements` for floats (test_util.rs:1415) to a
  to_bits-or-both-NaN comparison would check every level's signed zeros in CI.
  (elementwise-ops-arith-unary-rounding)
- On SSE2, f64 floor / ceil return a signaling NaN unchanged where std quiets it, so the quiet
  bit can differ by CPU level and by element position (SIMD body vs scalar tail). Allowed by
  the "modulo NaN payload" contract (P1); confirm it stays acceptable.
  (elementwise-ops-arith-unary-rounding)

#### Performance and read params

- Each Compact `set()` costs about 20 us even on a 1024-block array, against 0.3 us for `get()`
  (release). That suggests a per-write fixed cost (thread context, encoder or zstd compressor
  setup) beyond K230's O(nblocks) scan. Not profiled. (concept-mutation-aliasing)
- A user closure (map / compact_fn / a write source) that calls `StorageBase::read_data`
  directly with the outer Context shares the outer cache scope's map and can evict its entries
  for the same cache id: correct, but it silently defeats the cache. Acceptable, or should the
  direct trait entry point open its own scope? (concept-threads-send-sync)
- MapMultiple and Op2 take the shared spec part (block_size, read_params) from operand 0 only;
  for a swapped comparison Op2 that is the swapped operand. Harmless for values; is the
  read_params choice intended? Related to K215. (pipeline-plumbing)

#### 32-bit targets

- K185 pattern at a new site: in the Compact write path (compact.rs:964-976) the chunk shape can
  grow to about 2x max_chunk for weighted source dims, so `check_region_size` can spuriously
  fail for blocks of 1 GiB or more. Impractical; fold into K185? (util-memory-helpers)
- `new_locs_len = nblocks * size_of::<NewLoc>()` (20 bytes per entry on i686) cannot wrap but
  can exceed isize::MAX and panic in allocate when one write touches more than about 1e8
  blocks. Impractical; noted only. (util-memory-helpers)

### From run 2026-12-11-scan-129-6

**Scalar ops and pipeline assumptions**
- (bitwise-cast) Should the scalar traits be sealed, or should the scalar storages require `T == S::Item`? The alternative is to count `size_of::<scalar>()` in `Op1Pipeline::MAX_ITEMSIZE` for `ScalarKernel`. Today the API accepts user scalar types other than the item type, but the pipeline assumes it never sees one (K231).
- (bitwise-cast) Python dtype vs NumPy 2: `jix.bitwise_right_shift(int8_arr, np.int64(9))` returns int8, where NumPy 2 (NEP 50) gives int64. The values agree; the dtype was not checked. This may be deliberate scalar-weakness handling (py-ops domain).

**Dtype construction and the derive contract**
- (dtype-core) Should the running-offset rule apply to zero-sized fields? Or should they be allowed at any offset in [0, itemsize]?
  - A fix for K232 could sort zero-sized fields first among equal offsets in `from_fields` and jix-py/src/dtype.rs:215.
  - Should `new_struct`, which keeps the caller's order, relax too?
- (dtype-core) `Dtype::new_struct_borrowed_unchecked` is `pub const unsafe` (doc-hidden) and has no `# Safety` section. Now that `DtypeField` is a public struct anyone can build, should it be documented, or narrowed to the derive?
- (dtype-core) Should `dtype_from_numpy` cap the total number of fields or leaf paths (say a few hundred thousand), not only the nesting depth? Zero-sized struct fields make the field count the only unbounded dimension of a dtype (K233, K236).
- (derive-dims) An attribute macro placed after `#[derive(Dtyped)]` expands after the derive has run. Such a macro could rewrite a field type to another of the same size (e.g. u8 -> bool), leaving an unsafe impl whose DTYPE does not match the field, which is UB on read. Is this an accepted proc-macro trust boundary, or should the derive cross-check field types against the final struct? (Untested.)
- (derive-dims) storage/scalar.rs:128 `transmute_copy::<T, T2>` is the only dtype-gated transmute without the `const { assert!(size_of::<T>() == size_of::<T2>()) }` that op1 / op2 / map / min_max have. Should it get the assert for consistency? It is sound under D1, but an out-of-bounds read if a user impl breaks D1.
- (derive-dims) The Safety text (dtype.rs:1212-1214) says a zero-sized dtype has no shape, while `set_shape` accepts one (tests near dtype.rs:2060 / 2068). Which of the two should change?

**Buffer, layout and cache invariants**
- (select) `strides_for_layout_order` (jix/src/util/mod.rs:173) only debug-asserts the length of the layout order, not that it is a permutation. Select's pull-mode materialize relies on every input spec carrying a valid permutation. No path that breaks this was found. Worth an invariant check in `ArraySpec` construction (params.rs:869-882)?
- (pool) `check_out_buf_impl` (jix/src/storage/buf.rs, around 446-451) bounds an out buffer by the pool buffer's full capacity, not by the region it was pulled for. Whether a held pull result is accepted as `out` for a larger region therefore depends on pool history. It stays memory-safe. Is that nondeterminism intended?
- (pool) Not fully traced: can a lock-wrapped `StorageAnyMut` / `StorageRwLock` carry a persistent `ArrayCacheId` that survives a mutation within one cache scope? A grep found no `ArrayCacheId` use in the wrappers.

**Python API semantics and NumPy parity**
- (select) `where(c, a, a)` returns `a` itself, which may be mutable. Is that covered by K226 (which lists `where(True, ..)`), or does it need its own entry?
- (select) `jix.imag` on a non-complex array raises, while `jix.real` returns the input and NumPy returns zeros for imag. Is this intended?
- (dynamic) Should K224 be widened? The same root cause (untyped Python ints read as i64, jix-py/src/ops/common/operand.rs:53-57) makes `a[1] = 2**63`, `2**64 - 1`, `2**64` or `-(2**63) - 1` raise OverflowError on float32/float64/complex64/complex128 targets. NumPy stores the rounded value, and the docstring promises OverflowError only for out-of-range values. Widen K224's note, or file separately?
- (dynamic) NumPy struct dtype titles and metadata are dropped on a round trip through jix. Is this intended?
- (dynamic) Comments in jix-py/python/tests/test_arith.py around lines 310 and 802 say a debug build panics on unsigned underflow. Nothing panics on the current debug build, so the comments look stale.

**Locking docs**
- (dynamic) The Python `__setitem__` docstring warns about the cross-array deadlock: writing a from b while another thread writes b from a. The Rust docs for `StorageRwLock` (jix/src/storage/lock.rs:15-25), `assign_array` and `write_data_fn` do not. The hang is confirmed in Python. Is the Rust doc gap worth an entry?

**Performance**
- (dynamic) When a user explicitly sets a read size below one block (CompactParams or read_params), lazy shape-op reads such as flip decode each block about block_bytes / read_size times: 1.1 s against 3 ms. Should tune's one-block floor (the K212 mechanism) also apply to explicitly set read sizes?

**Platform coverage**
- (bitwise-cast) No one has run the aarch64/NEON cast and shift bulk bodies; they were checked only by reading the fearless_simd 1.3.0 sources (the K151 gap). An aarch64 run of the bitwise-cast differential, with a loop over the Neon level, would close it.
  - The differential was `jix/tests/hunt_2026_12_11_scan_129_6__elementwise_ops_bitwise_cast_1.rs`, deleted in this cleanup, so it would need to be rewritten.

### From run 2026-12-11-scan-129-7

**Out-buffer and allocation checks**
- (shape-ops-forwarders) `check_out_buf_impl` (jix/src/storage/buf.rs:420-437) and the jix-py `out=` check (jix-py/src/array.rs:336-351) reject some valid non-overlapping interleaved layouts.
  - Example: shape [3, 2], byte strides [2, 3], itemsize 1. The offsets are all distinct, but both dim orders fail the nested-span test, which gives InvalidArgument "out buffer strides ... overlap".
  - This contradicts `to_buf_strided_into`'s docs ("holding the region at its strides without overlap").
  - The hunter argued this from the code and did not run it.
  - Should the docs say "nested layouts only"?
- (shape-ops-forwarders) `alloc_out_buf` (buf.rs:463-467) and `strides_for_layout_order` (util/mod.rs:182-185) multiply `shape * itemsize` unchecked.
  - On 64-bit, only the current tiling and `ReadTiling` structure keeps an internal materializing pull below 2^64 bytes.
  - A future op that pulls its input untiled at a wider itemsize than the one the top-level read was checked at would get an undersized allocation.
  - Use `checked_mul`, or a `debug_assert`?

**Element types and platforms**
- (reduction-fold-loops) A zero-sized `Dtyped` element type divides by zero in a const:
  - The divisions are `S::u8s::LEN / size_of::<K::State>()` at common.rs:872 and `128 / size_of::<T>()` at pipeline.rs:711.
  - As a result, `reduce_unordered(..).to_ndarray()` and the element-wise pipeline fail to compile (post-monomorphization), instead of returning the runtime UnsupportedDtype that `check_dtype_size_nonzero` gives.
  - This is a general "ZST element types are unsupported" design question. It was not compiled, because a non-compiling repro breaks every test target.
- (reduction-fold-loops) The fold loops have never run on armv7, where REQUIRE_ALIGNED is true. The alignment argument for `item_layout` and `State` holds from reading only, and a cross-compiled armv7 test run would settle it.

**Python exception types and messages**
- (py-ops-reductions) `jix.sum(a, dim=2**31)` raises OverflowError (from the i32 extraction in `Dim`), while `dim=9` raises ValueError, so code that catches ValueError for bad dims misses the first case. Should `Dim` raise ValueError?
- (py-ops-shape-ops) `jix.flatten` / `reshape(-1)` of a lazy array with more than `i64::MAX` elements (e.g. `jix.broadcast(x0d, (2**62, 2))`) raises RuntimeError from core's `check_shape_overflow`, not the ValueError that reshape's own checks raise. Is that intended?
- (py-ops-shape-ops) When an index item's `__index__` raises (OverflowError for 2**63, or any custom exception), the error is reported as IndexError "only integers, slices ... are valid indices". The original exception is swallowed, and for 2**63 the message is misleading because the item is an integer. This is a message nit left over from the K196 fix.

**Python docstrings and stubs**
- (py-ops-arith-wrappers) `remainder` (div_rem.rs:164) and `Array.remainder` (array.rs:1277) use the string annotation `"Literal['trunc', 'floor', 'euclid']"` in `#[pyo3(signature = ...)]`.
  - Per CLAUDE.md, the generated jix.pyi then probably uses `Literal` without importing it. `divide` avoids this by using RoundingMode's `INPUT_TYPE`.
  - Unconfirmed: checking it needs `maturin generate-stubs`, which may rebuild the extension.
- (py-ops-shape-ops) Repeat and Tile reject an 8-d input with "requires ndim < NDIM_MAX" whenever `repeats != 1`, while `repeats == 1` succeeds through the Python early return. The cap is documented and tested in core (repeat.rs:43, :280, :378) but not in the Python docstrings. Should `jix.repeat` / `jix.tile` mention it?
- (py-ops-reductions) The NaN result of `var` / `std` for `n - ddof <= 0` (REPORT.md:756) is still missing from the Python docstrings (reduction.rs:395-473), although the Rust docs state it.

**NumPy parity and API semantics**
- (py-ops-arith-wrappers) `jix.imag` / `isnan` / `isinf` / `isfinite` raise TypeError on real or integer input, while `jix.real` returns the input itself. NumPy returns zeros or False. Is the real / imag asymmetry intended? scan-129-6 asked the same about imag.
- (py-ops-cmp-bitwise-select) The NumPy dtype of a `where()` result depends on the path taken.
  - The scalar-condition and `x is y` returns keep the selected operand's cached NumPy dtype.
  - The Select path always copies x's dtype and never y's.
  - So `where(False, x, y_with_metadata)` keeps y's metadata, while `where(all_false_array, x, y_with_metadata)` drops it.
  - Should the result prefer y's cached dtype when x has none?
- (py-ops-cmp-bitwise-select) isclose rounds `rtol` / `atol` to the operand precision (`cast_tol` has no range or direction control). In f16, `atol=3e-8` becomes 5.96e-8, which admits `|a - b| = 5.96e-8 > atol`. NumPy 2 does the same under NEP 50. If the documented formula is meant literally, the fix is to compare the tolerance terms in f64 or to round them down.

### From run 2026-12-11-scan-129-8

**Platforms and SIMD levels not run here**
- (pipeline-driver) The REQUIRE_ALIGNED = true paths (armv7, ppc64le, wasm32) were checked by reading only. A qemu or cross run of the pipeline tests with misaligned Plain views would settle them.
- (elementwise-ops-cmp-minmax-classify) On NEON, fearless_simd's vector float max / min (vmaxq / vminq) treat -0 as less than +0, while the scalar `a > b ? a : b` returns b for any +-0 pair.
  - So on aarch64, maximum / minimum of +-0 depends on whether an element lands in a SIMD body or the scalar tail.
  - The docs allow either zero, but the result depends on position, on that platform only.
  - Not run: no aarch64 machine here.
- (elementwise-ops-cmp-minmax-classify, pipeline-simd) The AVX2 bool-output path (`map_masks_to_bools`) runs at the pipeline level only on hosts with AVX2 but not AVX-512.
  - It is used by comparisons, is_nan / is_finite / is_infinite and casts to bool8.
  - The SIMD level cannot be forced through the public API, so only the kernel-level `simd_bodies_all_levels` tests cover it.
  - A pipeline-level run on an AVX2-only host would close the gap.

**Pipeline staging and stack use**
- (pipeline-driver) Should staging of a stride-0 input, by the strided rule or for alignment, keep one aligned element at stride 0 instead of chunk_len_max copies?
  - That would remove K238's allocation.
  - The input would then lose CONTIGUOUS, which is the trade-off that the 32-byte broadcast cap encodes.
- (shape-ops-join) The tuple `ElementwisePipelineTuple::MAX_ITEMSIZE` (arr_sequence.rs:688) takes the max of the members' MAX_ITEMSIZE, while the `[Array<S>; N]` impl uses `N * size_of::<Item>()`.
  - This has no practical effect, since strided lanes are capped at 4.
  - A 12-member map_multiple overflows a 2 MiB thread only with elements of about 40 KiB or more (K72 / K231 family).
  - Worth a second look only if wide-element stack use is ever bounded systematically.

**Block shape and read params inherited by compaction (K213 family)**
- (shape-ops-copy-ops) Is Repeat's fixed-block scaling (repeat.rs:68-74) meant to reach compaction at all (K239)? The options are:
  - clear the fixed flag as Tile does;
  - keep the scaled length as a read hint but un-fix it;
  - cap it at the target block_size.
- (shape-ops-join) Concatenate / Stack `spec()` takes the shared part (block_size, read_params) from member 0 only, while the dynamic part combines every member.
  - This is a performance hint whose pathological case is K213.
  - Is member 0 a deliberate choice, rather than e.g. the largest member's read params?

**Performance (linear, not reported)**
- (shape-ops-slice-reshape) A stepped Slice read in push mode (to_ndarray, to_buf_strided_into, compact, write_to) always takes the per-position general path, even over a ZeroCopy inner, where one pull of the bounding box plus one copy would do.
  - It is 3.5x slower than the pull path: 35 ms against 10 ms for 4M f64 at step 2, release.
  - Worth adding to the K77 todo item?
- (shape-ops-copy-ops) A Flip of the innermost dim runs one NdCopier call per element. In release builds:
  - a 1-D flip of 8M i32 takes 63 ms, against 12.7 ms for a copy;
  - flip(1) of 8192x1024 takes 165 ms, against 13.7 ms for flip(0).

  Should Flip copy whole reversed rows with a negative-direction inner loop, or is this accepted?

**Caching**
- (shape-ops-slice-reshape) K198's note "not measured: ident.view() + ident.view()" is partly answered.
  - With a Map leaf, `m + m` evaluates the map twice whether the operands are direct views or identity Slices, because fused pipelines do not cache.
  - So the identity Slice's own cache scope (since #108) changes nothing there.
  - Pull-based consumers such as Select or reductions over an identity Slice of a cached op were not measured.

**Float rounding and test strength**
- (pipeline-simd) The SIMD body tests are weak (not a bug):
  - `same_value` (`==`) treats +0.0 and -0.0 as equal.
  - bool8 is compared with its normalizing `PartialEq`, so a non-canonical TRUE byte would pass.
  - `simd_test_values(0)` against `simd_test_values(5)` form almost no equal pairs, so the true lanes of Equal and the false lanes of NotEqual go almost untested.

  A sign-of-zero or 0xFF-byte regression in a SIMD body would get through.
- (pipeline-simd) In jix/src/ops/reduction/variance.rs:199-205, `welford_update_bulk` multiplies by `1/count` when all N lane counts are equal and N > 1, but divides by count otherwise, including in the N = 1 tail.
  - The same element can therefore round differently (up to about 1 ulp in mean / var), depending on lane grouping and position.
  - It looks like the K150 family; the owner of the reduction unit should decide whether it is intended.
- (elementwise-ops-cmp-minmax-classify) f16 `a - b` goes through f32 and is rounded twice (to f32, then to f16).
  - Near a tolerance boundary this can flip an approx_eq result by one ulp.
  - Not a defect; it explains the near-boundary mismatches in the f16 differential.

**Mutation**
- (pipeline-driver) StorageAnyMut caches its spec at construction (`AnyMetadata::new`).
  - Whether a later in-place write can make that snapshot stale (e.g. codec / tiling / cache-id fields) was not checked.
  - It belongs to the storage-any / mutation units.

### From run 2026-12-11-scan-129-9

**User reduction kernels: what may a State be?**
- (reduction-variance-bools-custom) Which fix for K240?
  - (a) A kernel opt-in const, so only internal kernels with padding-free numeric states share the output buffer. This keeps the Mean<int> i64-in-f64 win.
  - (b) A no-uninit bound on `Mean::State` / `Variance::State`.
  - (c) Sealing the scalar reduction traits.
  - Should K169's "No UB" note be amended either way?
- (reduction-variance-bools-custom) Should a zero-sized State or element type be supported, by guarding common.rs:872 with `max(1)` (K241), or rejected with a clear compile-time message?
  - In the element-wise pipeline, scan-129-7 also named the `128 / size_of::<T>()` at pipeline.rs:711. That division is guarded by `if size_of::<T>() == 0` at :708.
  - The contiguous branch at :702 divides by `P::MAX_ITEMSIZE`, which is zero only for an all-zero-sized pipeline. No public constructor builds one. Not checked.
- (reduction-variance-bools-custom) The public traits also let a State carry a Drop type. The engine never drops states left in buffers on Err or panic, which is a leak and is documented. But a Drop State in the push buffer leaves dangling pointer bytes in user memory after an Err. Not UB as far as the hunter can tell; worth a look together with K240.

**Reduction semantics and docs**
- (reduction-arith-minmax) jix's sum and mean of all -0.0 return -0.0 at every length and axis, while NumPy 2.5.4 returns +0.0. The context doc says the complex seed (-0.0, +0.0) matches NumPy bit for bit, but with NumPy 2.5.4 that holds for the imaginary part only: `np.sum([-0.0-0.0j])` is (+0, +0), while jix gives (-0, +0). Should the "matches NumPy" wording in the Intentional behaviors section be narrowed? This is a documentation question, not a bug.
- (reduction-arith-minmax) The Rust Mean doc (arith.rs:520-521) and the Python docstring do not say that the i64 / u64 means convert each item to f64, which loses precision past 2^53: `mean([2**62+1, -2**62])` is 0.0, not 0.5. NumPy behaves the same, so this is at most a doc addition.

**Archive I/O on Python file-likes**
- (codec-archive-archive-io) Python `read_array` on a file-like computes the available bytes with `seek(0, 2)` even when `len` is given, so seekable streams without SEEK_END support, such as `gzip.GzipFile`, raise ValueError. The old stream_len had the same limitation. Is that intended?
- (codec-archive-archive-io) The stream position after a read_array call needs documenting:
  - When read_array fails on a file-like, the BufReader's read-ahead is not sought back, so the stream is left at an unspecified position.
  - On success, a failed seek-back turns an array that was already read into an error.
- (codec-archive-archive-io) Level 0 is stored the same way as a pre-#128 archive and reads back as 3. If a level getter is ever added, a round trip will visibly change 0 into 3.
- (codec-archive-archive-io) The version.rs lib_version strings from the file go unescaped into read_body error messages, so a hostile archive controls part of the error text. Cosmetic.

**32-bit sizing**
- (util-nd-iter-ordered) Should the K185 fix (clamp the grown chunk bytes to isize::MAX) go into scale_read_shape rather than array/compact.rs? Only there does it also cover the #124 Compact write chunk at storage/compact.rs:956-975, which has the same `2 * max_chunk` doubling for weighted (broadcast) sources.

**Internal robustness and doc nits**
- (util-nd-copier) `Staging::fill_from` (ops/elementwise/pipeline.rs:544-559) stores n = usize::MAX for a stride-0 fill, so a later call with the same source pointer skips the refill whatever n it asks for.
  - This is safe today only because every fill that actually happens is the first chunk of a run, which is always `chunk_len_max` long.
  - If chunking ever starts at an offset or varies the run length, a later fill would read stale or uninitialized pool bytes.
  - Storing the real n would keep today's behavior and remove that risk.
- (util-nd-copier) The docs at nd_copy.rs:6-13 and 94-95 still say NdIterUnordered drops unit dims for every copy, but the pre-pass now does that when at most one dim is long. Doc only. A `debug_assert_eq` of the stride and shape slice lengths at the top of `copy()` would restore the length check the pre-pass dropped (batch7-6 suggested the same).
- (util-nd-iter-ordered) Cleanup only:
  - IdxIter (nd.rs:222-245) is dead code (`#[allow(unused)]`).
  - The doc comment of `with_logical_global_index_ext` (nd.rs:481) names the plain strides extension instead of the logical-index one.

**Python boundary: threads, the GIL and locks**
- (concept-python-boundary) Free-threaded CPython: plain_from_numpy / from_any and _unpickle_array read the NumPy dtype, shape, strides and data pointer in separate steps, without a critical section on the ndarray. A concurrent resize or `.dtype` / `.shape` reassignment could give an inconsistent view. This is the K152 family and needs a 3.13t build to confirm.
- (concept-python-boundary) A PyWriter memoryview released while another thread still touches the exposed buffer: is this fully covered by K109, or should the free-threaded variant be a separate entry?
- (concept-python-boundary) numpy()'s no-detach fast path now covers SinglePass compact reads with cost <= 4096, so small zstd decompressions run with the GIL held. This is correct, since may_lock still forces a detach, but it limits throughput for many small reads from threads. Is it intended?
- (concept-python-boundary) After a panicking write poisons the StorageRwLock, every read and write of that mutable array errors from then on, and `copy.copy` fails too. Is it intended that Python has no way to recover, such as replacing the storage from a pickle or copy?
- (concept-python-boundary) Pickling a Scalar-backed broadcast result such as `jix.where(True, 7, big)` goes through `numpy(copy=None).tobytes()`, which materializes the full broadcast shape. A Scalar could pickle as (value, shape) instead. NumPy behaves the same; should this be filed as a performance note?

### From run 2026-12-25-fixcheck-1

Locking and concurrency

- K242: add a global lock order, or document the multi-array deadlock? One option is to sort `lock_tree`'s locks by address and have `assign_array` take the target write lock in the same order, or before the source scope. The crossed-writes caveat covers neither the reader/reader cycle nor the reader/assign cycle.
- K207: KNOWN says the write()-mutates residual is documented, but no user-facing doc exists; only the doc(hidden) `StorageVariantRef` mentions it. Is a doc commit missing from main?
- K211 / K214: the doc commit the status names is not on main, and todo.md has no entry. #134 made reads snapshots, so the status should read "fixed by #134" rather than "documented".

Unsafe API contracts and docs

- The jix-py `numpy()` docstring says another thread "must not modify" `out`. `to_buf_strided_into`'s Safety section forbids any other access, concurrent reads included. Should the docstring say "must not access"? This predates #133.
- `to_buf_strided_into` with a read-only `out` (built by `StridedBuf::from_raw_parts`) panics in `data_mut`. It is not UB. Should it return an Err, or be listed under Panics?
- A push read no longer checks that its destination holds the region; `check_out_buf_impl` checks only that elements do not overlap. That is consistent with the unsafe contract, but it puts all bounds responsibility on the callers. jix-py derives shape and strides from the numpy array, so it is fine there.
- The Errors docs of `plain_ndarray_ref_mut`, `plain_ndarray_view_mut` and `plain_ndarray` omit the overlap InvalidArgument. ndarray accepts interleaved disjoint layouts through unsafe `from_shape_ptr`, and jix would reject those.

Plain storage

- K243 / K209: which fix is wanted?
  - (a) make `to_plain` and Clone accept empty arrays: allocate 0 bytes and skip the max(1) byte cap when a dim is 0;
  - (b) cap bytes rather than elements in `PlainBase::new` / `plain_ndarray`, so that Clone's `expect` can never fire.

Kernels and reductions

- K247 / K231: treat the debug-only overflow of chained scalar ops like K72 (wont-fix in debug)? If not, counting `size_of::<T2>()` in `Op1Pipeline::MAX_ITEMSIZE` (op1.rs:113) would bound the lanes per pipeline.
- K254 / K238: was it deliberate to leave the alignment staging rule (pipeline.rs:488-490) out of the fix? A real armv7 run would confirm the simulation.
- K240 / K241: `type State = ()` is now a compile error. Is that intended, or should jix implement Dtyped for `()`?
- K229: promote the block-count `debug_assert` at compact/write.rs:265 to an assert?

Tiling and read sizes

- K218: with big explicit blocks, each compressed block is decoded about block_bytes / (2 * read_size.max) times. One 16 MiB block took 7.9 s against 0.5 s, and the cost grows linearly with block size. Should the piece size be floored at one parent block, or does the memory bound win?
- K248: the 32-bit Python variant (`Any(Op(Any(SubDtype)))`, read untiled by `numpy()`) is argued from the code but could not be run, because there is no 32-bit Python here.
- K64: the remaining pipeline variant (`neg(broadcast)` materializes) needs its own todo entry if K64 is to be closed fully.

Archive and compaction

- K251: should `compact_ndarray_ptr` and `compact_fn_with` drop their early `tune` too, or should the read-size floor apply to inherited read params? K212's wont-fix and the K213 change point in different directions.
- K213: pickle still drops an explicitly set block_size. Is that meant to stay?
- Minimal validation: write_to, pickle or copy of an array with overlapping locations can blow up memory, and the Python `read_array` docstring does not warn about it.
- `to_owned`'s `.sum::<u64>()` is unchecked and wraps only past 2^32 blocks. Use a saturating sum so the try_reserve path cannot be bypassed?
- K252: when an explicit length is given, should `ArchiveReader::new` check `start + total_size` against i64::MAX, rather than the stream end?

Testing, CI and bookkeeping

- K203 (and K187 / K194): there is no regression test, and CI never runs i686 or armv7. Add a 32-bit CI leg, or `cfg(target_pointer_width = "32")` tests?
- `bug-hunt/report/repros/repro_k208.rs` and `repro_k209.rs` now exercise caller UB. Replace them with the `plain_ndarray_ptr_mut` port (which returns Err(InvalidArgument)) and with the K243 empty-array trigger.

### From run 2026-12-25-fixcheck-2

#### Archive format and filter layouts

- K255 fix design (codec-archive-codec-pipeline): main still says version 0.1.1 and writes the same filter list as 0.1.1, so `lib_version` cannot tell legacy files apart. Options:
  - a wire-format marker, e.g. a new field, or filter kinds with the new layout semantics;
  - a version bump before release, with files of `lib_version <= 0.1.1` read with legacy layouts (array dtype for every filter, no ndim < 8 rule). This would break files written by unreleased main.
- `Encoder::encode` never checks `data.len()` against the layout's byte count (only `len % itemsize`). A `debug_assert` at codec/mod.rs:181 would be cheap (codec-archive-codec-pipeline; related to K258).
- The split-plane bound on incompressible data at the maximum block size (65535 planes of a 1 GiB block, or planes over 128 KiB) was argued from compress_bound's per-plane slack and never run (codec-archive-codec-pipeline).
- Verifier note on K257, not reproduced: the same `read_body` -> `Self::new` path probably returns InvalidArgument (from tune) for a file block over 1 GiB, and UnsupportedDtype for an empty struct dtype. Re-kinding errors in `read_body` would cover these too.

#### SIMD levels and dependency versions

- K266: should `decode_within_blocks` use `u8x16::swizzle_dyn_precise`, or an allowlist of levels? Measure precise's cost on SSE4.2 / AVX2 / NEON against the current reliance on unspecified behavior (codec-archive-filter-kernels).
- The NEON (aarch64 wheel) and WASM levels of the Delta and byte-shuffle kernels were checked only by reading the fearless_simd source. A CI or qemu run of `codec::delta::tests::simd_agrees_with_reference_all_levels` on aarch64 would close this; K151 is wontfix for host-only levels (codec-archive-filter-kernels).
- CLAUDE.md says Cargo.lock files are gitignored per crate, but `jix-py/Cargo.lock` and `jix/schema/Cargo.lock` are tracked; `.gitignore` lists only `jix/Cargo.lock` and `jix-macros/Cargo.lock`. That doc mismatch matters for which fearless_simd a build resolves (codec-archive-filter-kernels).

#### Locks and Context

- K259: is a nested read on the same Context (e.g. a map closure that captures `&Context`) meant to be supported, or should Context's docs say it must not be reused inside a read it is running? Either way, lock_scope's doc ("inside the scope of an outer read on the same context, which holds the locks") overstates what happens (storage-mutation-lock-scope).
- std documents that `RwLock::read` "might panic when called if the lock is already held by the current thread". Public Rust paths can take a recursive read lock on one thread: holding `info()` / `downcast_variant_ref()` of a mutable array while reading it, or a map closure reading with `None` the array its outer read holds. Should this be documented next to the write-side caveat (lock.rs:34-36)? On Linux it only hangs if a writer is queued (K244), but other platforms may panic (storage-mutation-lock-scope).

#### Dtypes and the derive

- Rust users cannot `into_typed` a Python-written archive of a default (packed) NumPy struct to the `#[repr(C)]` derived type of the same layout, because core `==` compares alignment by design. They must call `transmute_elements_dyn(T::DTYPE)` first, and only `Dtype::is_equivalent`'s doc says so. Should into_typed's `# Errors` section point there? This is the maintainers' call (fixcheck-dtype-derive).
- K260: should NumPy field titles be rejected like out-of-order fields (the K219 approach), or kept through the cached descr? A file round trip can never keep titles (fixcheck-dtype-derive).
- jix-macros/tests/derive_external.rs:264-266 still says generic `#[repr(C)]` structs do not compile; `Pair<T>` in the same file shows they do. Stale comment, doc-only (fixcheck-dtype-derive).

#### Python surface

- K267: should inner-shape `__setitem__` accept a jix Array of the base dtype, as it accepts the same data as NumPy? `jix.asarray(np, dtype=inner)` and `jix.cast` to an inner-shape dtype still raise TypeError (K221 Notes). Gap or scope: a maintainer decision (fixcheck-python-surface).
- K262: someone with an x86 or armv7 wheel should run `scratch/fixcheck_python_surface_k195_32bit.py`, `repros/K262.py` and `test_slice_huge_bounds_raise_for_a_dim_of_length_maxsize` (which uses n + 1 = 2**31). All are expected to fail there (fixcheck-python-surface).
- K223: `f16_arr < 70000`, `==` and `!=` now raise OverflowError; before the fix, and in NumPy, they returned the mathematically correct result. That matches the pinned int-array policy (`u8_arr < 300` raises), but is it also wanted for float16, where the old inf conversion compared correctly (fixcheck-python-surface)?

#### 32-bit sizes

- K265: should a 32-bit build accept 1 GiB blocks at all? Compaction and Compact writes into them need about 4 GiB of scratch. Options: cap `BLOCK_SIZE_BYTES_MAX` on 32-bit, skip the gather buffer when every block compresses in place, or allocate fallibly and return Err. Reading a 1 GiB-block archive on 32-bit (block tmp + decoder filter tmp, about 2 GiB) was not tested (fixcheck-sizes-params).
- `plain_ndarray_ptr` / `plain_ndarray_ptr_mut` have no Errors section; only `PlainBase::new` documents the "more than isize::MAX elements" InvalidShapeOperation that K161's Plain variant now hits. Doc gap only (fixcheck-sizes-params).
- K185's `compact_with_1_gib_read_size_does_not_panic` was not re-run on i686. Whether a 2047 MiB contiguous allocation succeeds on armv7 (3 GiB of user space) is untested (fixcheck-sizes-params).

### From run 2026-12-25-scan-135-1

#### Locks and the lock scope

- **K268, nested locks (array-frontend-context-cache).** Is a lock nested by value meant to be supported? Examples: `StorageRwLock<StorageRwLock<S>>`, `StorageRwLock<Box<StorageRwLock<S>>>`, or a `StorageRwLock` over a `StorageAnyMut` that erases a `StorageRwLock`.
  - If yes, release the guards in reverse insertion order.
  - If not, `StorageRwLock::new` could reject an inner spec that already has `may_lock`. That would also rule out legitimate compositions.
- **K268, aliasing model (array-frontend-context-cache).** K268 was run under Tree Borrows only; Stacked Borrows presumably rejects it too. Natively only atomics collide, which is why it is rated medium.
- **K269, scope width (concept-lock-scope).** Should a lock scope cover only the leaves a region reads, keeping the per-array snapshot? Options: lock lazily on the first `read_data` in the scope, or pass per-region dependency info. Is any of the current behavior intended?
  - O(N) work per read;
  - untouched poisoned leaves failing the read;
  - untouched arrays joining K242 / K244 cycles.
- **Poisoned arrays in jix-py (concept-lock-scope).** On a poisoned mutable array, jix-py misreports the poison:
  - `block_shape` returns None, because `downcast_variant_ref` maps poison to None (lock.rs:162);
  - `copy.copy` / pickle raise TypeError naming the storage `RwLock<<locked>>`, because `info()` maps poison to a "locked" name (lock.rs:156).
  - It is reachable from Python only through a Rust panic under a write lock.

#### Context reentrancy

- **Nested use of a running read's Context (array-frontend-context-cache).** Map / Map2 closures have no Send / Sync bound and can capture `&Context`. So user code can nest reads, or an `assign_array`, on the context of the running read.
  - Lock-wise that is K244 / K259.
  - Cache-wise the nesting is LIFO-safe, and a racing same-id insert returns the stale entry.
  - Worth keeping in the regression tests if `lock_scope` or `read_cached` is restructured.
- **Not verified (concept-lock-scope):** whether the Compact encoder / decoder UnsafeCells and the BufferPool are reentrant-safe when a nested write runs between pipeline chunks of an outer read on the same Context.

#### StridedBuf and pool buffers

- **K271, pointer stability (storage-core-stridedbuf).** Should `StridedBuf::data_ptr` / `data_ptr_mut` promise Vec-like aliasing stability? The fix looks trivial and would make Staging-style code elsewhere less fragile:
  - derive the pointer from `Buffer::as_ptr()` / `as_mut_ptr()`, with an `offset <= capacity` assert;
  - have `is_contiguous` read `self.strides` without calling `data()`.
- **Empty pool outs (storage-core-stridedbuf).** `to_buf_strided` can return a writable 0-capacity pool buffer (`alloc_empty`, all-0 strides). Reused as `out` for an all-length-1 region, it passes `check_out_buf_impl` and writes through a dangling pointer. That is documented caller UB since #133, but the pool arm knows its capacity and could reject the buffer cheaply. Should pool-backed outs keep a size check?
- **Slices over pool bytes (array-frontend-context-cache).** `Buffer::as_slice` / `as_mut_slice` still build `&[u8]` / `&mut [u8]` over pool bytes that may be uninitialized, e.g. in `StridedBuf::data()` and the codec temp buffers. Pre-existing and the accepted F016 pattern of K229, so not reported.

#### Codec and filter invariants

- **One layout per filter (storage-compact-read, storage-mutation-compact-write).** `Encoder::new` / `Decoder::new` only `debug_assert` this (codec/mod.rs:150, 326), and decode zips filters with layouts. In release, a mismatch silently applies a prefix of the chain and breaks the decoder's buffer parity (wrong bytes, no error). No path builds one today; a release assert would be cheap insurance.
- **Empty DimPermute (storage-compact-construct-clone).** Archive read drops an explicit empty DimPermute (archive/block.rs:343-344). Take a 0-d array with filters `[DimPermute([]), ByteShuffle]`:
  - across pickle, or `write_to` / `read_from`, its `compression_filters()` and its re-pickled bytes change (108 vs 104 bytes);
  - `copy.copy` keeps the filter;
  - values are unaffected.
  - Is this an intended normalization, or should the writer drop the filter too, so that pickling twice gives the same bytes?
- **Padding of written blocks (storage-mutation-compact-write).** A block written in place keeps its stored padding bytes, while the gathered path zeroes them (write.rs:191-209 vs 242-244). Harmless for reads. But `write_to` copies blocks verbatim, so a written archive's padding depends on the chunk geometry of earlier writes.
- **The spec passed to write_data_fn (storage-mutation-compact-write).** `StorageMut::write_data_fn` documents `spec` only as "the spec of the source". Compact's write relies on it having the target's ndim, but checks that only with a `debug_assert` (write.rs:101), and a mismatch panics. Should the docs require the same ndim, or should the write ignore a mismatched spec and seed from its own block shape?

#### Memory pressure and 32-bit

- **32-bit read side of K265 (storage-compact-read).** tune accepts 1 GiB blocks on every target. A single-element read of such an archive allocates:
  - a full-block tmp (read.rs:195);
  - the Decoder's tmp of the same size (codec/mod.rs:341, with any filter);
  - maybe bit-shuffle scratch.
  - On i686 / armv7 that likely aborts instead of returning Err. K265 names only compaction and the write path. Not run.
- **Second K205 trigger (storage-mutation-compact-write).** K205's notes do not list it. `shrink_data`'s `to_owned` uses a fallible `try_reserve_exact`, so a repack that fails under memory pressure makes an applied write return Err, and every later write too. Meanwhile `append_block_data`'s `extend_from_slice` is infallible and aborts. Should both be fallible? Should the repack be decided before the commit (the K205 / K230 fix)?
- **K270 note (storage-compact-read).** `BlockTable::to_owned` first scans every location (`data_len`, construct.rs:84-86) and then copies. So a huge mmapped table costs two full passes over page-cache-backed memory before any error. Probably acceptable.
- **Scalar materialized on copy and pickle (storage-compact-construct-clone).** Scalar storage (e.g. `jix.where(True, 2.5, a)`) exposes a 0-stride plain variant, so pickle and `copy.copy` fully materialize it:
  - an 8-byte value of shape (1000, 1000) pickles to 8 MB;
  - huge broadcast shapes would abort in `to_plain` instead of raising.
  - Is this intended, or should Scalar raise TypeError or keep a compact representation? It predates #130-#135, so it was not reported.

### From run 2026-12-25-scan-135-2

#### Allocation failure

- **Pickling a large compact may abort:** `reduce_array` writes a compact pickle into a `Cursor<Vec<u8>>` (pickle.rs:46-47), and Vec growth is infallible. Pickling a compact whose compressed size exceeds free memory therefore probably aborts like K272 instead of raising. K270's notes say pickle returns Err in its scenario. Not verified: it needs a ~200 MB incompressible archive plus a tight RLIMIT_AS. (py-core-mutation-pickle)

#### Locks and concurrency in `__setitem__`

- **Guard order:** the fast path (jix-py/src/array.rs:994-1001) calls `downcast_variant_ref()` before testing `may_lock`. For another mutable value, this briefly takes that value's read lock. It is harmless today, but testing may_lock first avoids the wait. Reorder? (storage-mutation-write-api-plain-py; also noted by py-core-mutation-pickle)
- **Concurrent writes to the value:** `assign_ndarray_ptr`'s Safety section requires that the source is not written during the call. The NumPy-value fast path runs detached, so another Python thread can break this. Is that accepted, as for K152 and the `asarray` note, or should the `__setitem__` docstring say so, as `numpy(out=)` does? (both mutation hunters)
- **Dependency listing:** `shares_storage_impl` compares only storage data addresses. It relies on every storage listing all its inputs in `info().dependencies()`. Should a debug check or test enforce that for every op that sets may_lock? (storage-mutation-write-api-plain-py)

#### Python error types and messages

- **ValueError vs RuntimeError:** `InvalidArgument` / `TooManyDimensions` map to RuntimeError (util.rs:125). So params errors that jix-py raises as ValueError elsewhere (e.g. `check_ndim`) come back as RuntimeError when core detects them: a 9-dim block_shape, a delta dim out of range, or a compression level out of i8. Is the split deliberate? (py-core-archive-params)
- **K267 family:** a jix value with an inner-shape dtype and a smaller int kind, e.g. `(i2,(2,3))` into an `(i4,(2,3))` mutable array, raises a TypeError showing the Rust Debug dtype form. The same data as NumPy is accepted. Will a K267 fix route jix values through the NumPy-style path and cover this too? (storage-mutation-write-api-plain-py)
- **`a[...] += a`:** this goes through numpy's NotImplemented fallback to `__radd__` and raises ValueError ("depends on this array"). That is consistent with the documented rejection of `a[...] = a + 1`, but surprising for an augmented assignment that the K227 fix steers users toward. Add a note next to K250? (py-core-mutation-pickle)

#### Writing archives

- **Partial archives on file-likes:** `write_array` to a file-like leaves a partial archive (everything flushed before the error) and does not restore the stream position. The path branch truncates or removes the file instead. This predates #132 and is undocumented. Is it intended? (py-core-archive-params)
- **Relative-path cleanup:** #131 removed the `std::path::absolute` in `Array::write_to_file` (archive/array.rs:280-292). A failed write now unlinks the file by its relative path, so a cwd change by another thread during a long write removes a same-named file elsewhere. Python `write_array` is not affected. It needs the codec-archive unit. (py-core-archive-params, concept-filter-layouts)

#### Archive format and filters

- **Empty dim-permute dropped:** a 0-d array compacted with `filters=[dim-permute []]` round-trips with `compression_filters()` changed from `[DimPermute([])]` to `[]`. The data is identical. Intended? (util-memory-arrayvec-bitmap-permutation-cache)
- **Trivial split / merge forms:** codec.proto's RearrangeFilter example calls `merge_counts = [1, 1, 1]` (and all-1 `split_counts`) equivalent to empty. The reader (archive/block.rs:336-342) rejects every non-empty split/merge field with InvalidArchive, so a proto-conformant file from another writer is refused. Should the reader accept the trivial forms, or should the proto stop calling them equivalent? (concept-filter-layouts)
- **Filter count check:** `filters.len() <= MAX_FILTERS` (archive/block.rs:311-315) runs before empty permutes are dropped. A header with 5 entries, one of them an empty rearrange, is rejected. Edge case only. (concept-filter-layouts)
- **K256 trigger:** K256 is also reachable from Python through binary-op broadcasting. With a7 a 7-dim array with filters [byte-shuffle, bit-shuffle], `a7 + b8` fails in `compact()`, `write_array` and pickle. Add it to K256's triggers? (concept-filter-layouts)

#### Docs

- **Which ops reset filters:** the Python `compact` docstring (jix-py/src/array.rs:2058-2061) says only ops that change the number of dims reset dim-naming filters. PermuteDims, a same-ndim Reshape and keepdim reductions reset them too, as the Rust CompactParams docs say. (concept-filter-layouts)
- **Delta on raw bits:** the Python Delta docs never say that the difference is taken on raw bits, per byte for itemsizes other than 2/4/8 (e.g. complex128). Only the Rust docs and codec.proto say so. (concept-filter-layouts)

#### Hardening and latent hazards

- **Layout order rank:** `strides_for_layout_order` (util/mod.rs:168) and the spec builders check `read_layout_order.ndim() == ndim` only with `debug_assert`. In release, a mismatch would give overlapping strides, i.e. wrong values with no error. No current op produces one. Hard assert or Result? (storage-compact-params)
- **DimsArg consistency:** `DimsArg` (jix/src/ops/dims_arg.rs) is public and unsealed. `InsertDim::new` calls `len()` twice, so a hostile impl gets a panic but no UB there. Nobody has checked whether remove_dim, flip or the reductions depend on `len()` / `get()` being consistent in unsafe code. (util-memory-arrayvec-bitmap-permutation-cache)
- **Zero cache size:** Linux `parse_size` in cpu_cache.rs accepts 0, while macOS rejects it. It is unreachable on real hardware, but if it were reached every auto block would have 1 element. Reject 0 on Linux too? (util-memory-arrayvec-bitmap-permutation-cache)
- **ReadParams floor:** ReadParams copied by `inherit_unset_from_spec` still have no floor (K212, known). Only confirmed unchanged. (storage-compact-params)

### From run 2026-12-25-scan-135-3

#### Archive format and reading

- **Filter count check:** it counts raw entries (block.rs:311-315). A foreign file with 5 entries, one of them an empty Rearrange (a no-op per the spec), is rejected as "too many filters" although it holds 4 filters. Count only effective filters? (codec-archive-archive-io; scan-135-2 raised it too)
- **Identity split / merge forms:** block.proto says empty split_counts / merge_counts mean one axis per dim. jix rejects an explicit identity split / merge (`[1, 1]`) combined with a permute as "only a permute is supported". Accept it as equivalent to the permute alone? (codec-archive-archive-io; scan-135-2 raised it too)
- **K275 fix choice:** clamp the end position to at least the TOC end, or have Strict reject sections that start before the TOC end? The latter would also forbid sections that overlap the headers, which the context doc lists as trusted / not validated. (codec-archive-archive-io)

#### Filters and inherited codec params

- **K256 fix:** it should re-validate (or reset) the whole inherited chain against the new block ndim. Special-casing 8-dim results is not enough (K278). (dynamic-codec-differential)
- **Over-eager reset:** `update_filters_on_shape_op` resets the chain to [ByteShuffle] whenever any Delta / DimPermute is present, even when that filter refers to post-BitShuffle bytes rather than array dims (e.g. [BitShuffle, Delta{0}]). It only costs compression ratio, so it was not reported. (dynamic-codec-differential)

#### SIMD coverage

- **Levels below AVX-512:** Delta and byte-shuffle SIMD were exercised only at AVX-512. The K266 swizzle-0x80 reliance and the AVX2 / SSE4.2 / NEON paths have no dynamic coverage from this run. The suggestion is a scratch-crate run that forces each fearless_simd level through the hunter's Delta sweep (`delta_paths_sweep`, in a scratch test deleted at the end of this run, so it must be rewritten). scan-135-2's concept-filter-layouts did run Delta on Fallback and SSE2 to AVX-512, but not byte shuffle or NEON. (dynamic-codec-differential)

#### Allocation limits and fallibility

- **K277 fix choice:** should `BufferPool::allocate` return Result? That would fix K277 and the `handle_alloc_error` abort just below the band together, as K272 suggests for to_plain. Or should check_alloc_size / check_region_size bound the bytes by `isize::MAX - (max(cache_line, alignment) - 1)`? (util-memory-buffer-pool-noalias)
- **pick_output_layout overflow:** pick_output_layout (ops/elementwise/pipeline.rs:935) multiplies the element product by itemsize without a check. Can an internal pull of an elementwise op pass usize::MAX elements (e.g. a reduction tile over a long broadcast), which would overflow in debug builds? Not checked. (util-memory-buffer-pool-noalias)
- **single_read item count:** to_buf_strided_into's single_read check computes nitems with an unchecked `.product::<usize>()` over `out.shape()`. It overflows only for an invalid `out` (caller UB). Harden it with checked_mul? (array-frontend-read-paths)

#### Buffer pool and read-path internals

- **return_buf trusts the alignment:** `Buffer::new` is safe and visible crate-wide, and return_buf picks the free list by `buf.alignment()`. Should return_buf debug_assert an alignment of at least the cache line, or be documented as accepting only pool-made buffers? (util-memory-buffer-pool-noalias)
- **alloc_empty:** it returns a writable 0-byte PoolBufMut with zero strides. Should its doc say that it must not be the push target of a non-empty region? (array-frontend-read-paths)
- **numpy(out=) detach decision:** jix-py `numpy(out=)` decides on detaching with its own `read_tiling <= SinglePass`. A PullSinglePass storage then takes the Tiled path and is detached, which is safe. Intended, or should it mirror the core's push threshold explicitly? (array-frontend-read-paths)

#### Unsafe code and Tree Borrows

- **Tiled pieces into a caller slice:** no Miri run covers to_buf_strided_slow_dyn writing pieces through `view_mut_with_offset` into a push out borrowed from a caller slice (to_buf_slice). Given K271's pattern, it is worth one targeted run_miri.py pass. (array-frontend-read-paths)
- **Zero-sized PtrNoalias:** the Tree Borrows soundness of the zero-sized `PtrNoalias` / `PtrMutNoalias` plus `bytes_offset` accesses with active protectors rests on the #133 Miri runs and one interleaved-halves test. Nobody re-derived it independently. (storage-plain-construct-read)
- **plain_from_numpy itemsize:** jix-py `plain_from_numpy` (operand.rs) does not check that the NumPy itemsize equals the jix base dtype's. Every current caller ensures it, but a new caller could build a PlainBase whose element extent does not match the buffer. Should it assert this itself? (storage-plain-construct-read)

#### Dtype canonical forms

- **Equivalent-dtype target:** `transmute_dtype_to_equivalent` (jix-py dtype_promote.rs:180-211) picks its target by top-level alignment only. When those tie but nested alignments differ, `concatenate([x, y])` and `concatenate([y, x])` get dtypes that are equivalent but not `==`. The values are correct. Make the target canonical, e.g. the most aligned at every level? (types-dtype-core)
- **Canonical `is_aligned`:** equal dtypes can differ in `is_aligned`. A derived `repr(C, packed)` struct of 1-aligned fields gives false, while new_struct / from_fields gives true, so `dtype_to_numpy` exports align=True for only one of them. Make `is_aligned` canonical (true whenever alignment == max field alignment)? (types-dtype-core)

### From run 2026-12-25-scan-135-4

#### Archive format and file writing

- **Fix scope for K280 (codec-archive-array-format-dtype):** `write_to_file` (core) and `write_array` (jix-py) both unlink by path without checking that the path still names the file they created (dev / inode), as the K178 advice in bug-hunt/report/REPORT.md suggests. Another process that renames or replaces the file during a long write still gets its file deleted on error, even with an absolute path. Should the K280 fix also do the inode check, or remove the file through the open fd's directory?
- **is_aligned after a round trip (codec-archive-array-format-dtype):** a derived `#[repr(C, packed)]` struct whose fields are all u8 has `is_aligned() == false`, but `true` after an archive round trip. `==` and `into_typed` are unaffected. jix-py's `dtype_to_numpy` passes `is_aligned()` as NumPy's align flag, so the NumPy dtype's `isalignedstruct` can change after a write / read. Harmless for byte layouts. Worth normalizing?

#### Buffer contracts and safety invariants

- **Push span check (pipeline-nodes):** since #133, `check_out_buf_impl` (storage/buf.rs:494-536) no longer checks that a push destination's span fits its allocation. Soundness rests on the unsafe constructors (`to_buf_strided_into`, `StridedBuf::from_raw_parts_mut`) and on jix-py's own `numpy(out=)` validation. Add a debug_assert on the span length, to catch a future safe caller that forgets to check?
- **Overlap check docs (shape-ops-copy-ops):** `check_out_buf_impl`'s `disjoint_span` uses saturating arithmetic, so strides that wrap usize when multiplied (e.g. length 3 at stride 2^63) pass the overlap check. Only the unsafe `to_buf_strided_into` reaches it, so it is not a soundness hole. Its docs currently imply full overlap detection: worth a note.
- **Pull mode on Err (pipeline-nodes):** materializing in pull mode can return Err after a writable pool buffer is already in the caller's slot (`materialize_pipeline_out_buf`, then `to_buf` failing). Every current caller drops the slot on Err. Make that a documented invariant of `OutBuf` pull mode?
- **Layout invariants (util-memory-helpers):** `strides_for_layout_order` and `alloc_out_buf` rely on (1) `read_layout_order.ndim() == shape.len()` in every spec, checked only by debug_asserts (array/mod.rs:393-394), and (2) every storage constructor calling `check_shape_overflow` on 64-bit. Both hold today. Add a release check or a doc note, so a future op that forgets either cannot produce aliasing strides on a writable pool buffer or an under-sized allocation?
- **Shared temps (shape-ops-copy-ops):** Tile case C, Flip and Repeat never get a Shared (cached) temp from their direct inner pull, so only ops without a cache scope exercise that case. If a later change lets a scoped op pull its direct input from an enclosing scope, its `return_buf_strided` of a Shared buffer relies on `Arc::into_inner` returning None while the cache holds a clone. That holds today.
- **SendSync contract (util-memory-helpers):** `SendSync::new` is a `pub(crate) unsafe fn` with no `# Safety` section. Both uses are sound, but the contract (the pointee is safe to share and send while the owner kept next to it is alive) is not written down.

#### Float semantics and docs

- **Scalar commutative mapping (pipeline-nodes):** `define_op2_scalar!` builds `scalar op array` as `array op scalar` for Add / Mul / BitAnd / BitOr / BitXor. That is exact for every built-in dtype, but on x86 the NaN payload of NaN + NaN comes from the other operand, and only when both are NaN with different payloads. Acceptable, given that NumPy guarantees no payload either?
- **Max / Min of one element (reduction-arith-minmax):** over a length-1 stream they return the item unchanged, so `max([-NaN])` keeps the sign and payload while `max([-NaN, -NaN])` returns the canonical `NAN`. The Maximum trait docs promise "always the type's NAN constant", and the Max docs say it matches the element-wise op. Deterministic and very low impact. Should the docs say so?
- **Complex Sum seed (reduction-arith-minmax):** the Sum trait doc says `init()` returns -0.0 for floating-point types. For complex it returns (-0.0, +0.0), so a one-element complex sum turns an imaginary -0.0 into +0.0, also with `dims=[]`. The context doc calls this intended and NumPy-compatible (batch5), but the trait docs do not mention it.

#### Python bindings

- **PyPy slice fields (py-core-read-view):** `slice_unpack` (util.rs:40-47) reads the raw PySliceObject start / stop fields, and pyo3-ffi 0.30.1 exposes the struct for PyPy with no cfg guard. Nobody could confirm that PyPy's header lays the fields out in CPython's start, stop, step order. If it does not, `a[0::1]` raises IndexError and `a[0:2**70]` silently selects to the end. Someone with a PyPy build should run `a[::1]`, `a[1:]` and `a[0:2**70]` on a short dim.
- **GIL on small compact reads (py-core-read-view, = K282):** is it intended that small single-pass reads of a Compact / CompactMmap array run with the GIL held although they decode, or page in, whole blocks? If so, fix the class docstring (array.rs:174-175). If not, `should_detach` could count block bytes for SinglePass compact leaves.

### From run 2026-12-25-scan-135-5

#### Buffer contracts and safety invariants

- **Writable pull buffers (storage-core-read-contract):** should `to_buf_strided` hand users a writable StridedBuf at all? On an empty region it returns `alloc_empty`, a writable 0-byte pool buffer with all-zero strides: `data_ptr_mut()` returns Some, and passed back as `out` for an all-length-1 region it passes `check_out_buf_impl` (length-1 dims are skipped) and gets itemsize bytes written out of bounds. That is caller UB under `to_buf_strided_into`'s Safety section, but users cannot learn a pull buffer's size. Making pull results read-only, or returning a read-only empty buffer, would close it.
- **InsertDim pull relabel (shape-ops-forwarders):** it puts stride 0 on a possibly writable PoolBufMut without `make_readonly`. Harmless because the inserted dims have extent 1, but the invariant "a writable buffer never has aliasing strides" holds only implicitly at this site. Intended?
- **is_contiguous (shape-ops-join):** storage/buf.rs:304 calls `data()` only to read the strides. For a PoolBufMut that builds a `&[u8]` over the whole, possibly uninitialized, pool buffer, and it is a K271-style shared retag that freezes a live write pointer from an earlier `data_mut()`. No current caller holds one there; reading `self.strides` directly would remove both concerns.
- **Buffer::as_slice / as_mut_slice (storage-core-read-contract):** they span the whole pool capacity, uninitialized bytes included (compact/write.rs, pipeline staging). Sound under Tree Borrows? Belongs to the stridedbuf unit (K124 / K229 / K271 class).

#### Layout-order ndim invariant (raised by 3 hunters)

- storage-core-read-contract, reduction-driver and shape-ops-forwarders all note that `read_layout_order.ndim() == shape.len()` is checked only by debug_asserts (`strides_for_layout_order`, util/mod.rs:168, and `ArraySpecDynamic::new`). Every current spec holds it, but in release a future inconsistent spec would give aliasing or wrong strides in `alloc_out_buf` / `materialize` and every forwarder (a shorter order), an indexing panic (a longer one), or an out-of-bounds `is_reduced` index after the DimPermutation unwrap in ReductionOp::new (common.rs:202-209). Suggested: a release assert, an `assert_unchecked` with a documented invariant, or an identity fallback in ReductionOp::new. scan-135-2 and scan-135-4 (util-memory-helpers) raised the same point, so it is worth deciding once.

#### Stack depth with wide user types

- **Variance / Mean pairwise recursion (reduction-variance-bools-custom, K72 family, not measured):** `fold_pairwise` (PREFER_TREE_MERGE = true) recurses about log2(run_len / 2048) times whatever the State size, and each `#[inline(never)]` frame keeps at least the `left` State. A user Variance or Mean impl with a small T and a State near the 64 KiB Itemsize cap, read with a large read size (the 8 MiB default on Apple Silicon, or `set_read_size`), could need about 1.5-3 MiB of stack and abort on a 2 MiB thread. Reduce is not affected. Someone with a release build could check; capping the recursion or using fewer leaves for large States would close it.
- **MapMultiple over a tuple ArraySequence (shape-ops-join, K231 / K247 family):** arr_sequence.rs:688 takes MAX_ITEMSIZE as the max of the members', not the size of the whole tuple item, while the `[Array<S>; N]` impl counts N * size_of::<Item>. It is a lane-count heuristic, so it affects stack use and speed only (about narrays x 8 SIMD vectors for 12 members); it could matter for very wide user element types. Not tried.

#### Performance

- **Stepped Slice push over a ZeroCopy inner (shape-ops-slice-reshape):** on 64-bit, e.g. `to_ndarray` of `plain.slice(step 2)`, the push goes through the general path with one inner read_data per output position of the stepped dims, while a pull takes the bounding-box view. Pulling the box and copying it with one NdCopier call would be far cheaper. The location is K77's, but K77's text only covers non-plain inners: should it mention plain inners too?
- **Repeated members in Stack / Concatenate (shape-ops-join):** push reads are never cached, so `stack([x, x])` or `concatenate((x, x))` of an op node computes x once per member, even though Stack merges x's cache id. Speed only.

#### API surface

- **DimsArg (shape-ops-forwarders):** public and unsealed. A user impl whose `len()` does not match what it yields reaches only asserts or ArrayVec bounds (a panic, not UB, as far as the hunter could see). Should it be sealed?

#### Docs, comments and tests

- **Context-doc correction (reduction-driver):** bug-hunt/context/reduction.md says Mean widens f16 -> f32, f32 -> f64, Complex<f32> -> Complex<f64>. In the code (arith.rs `impl_mean!`) only the State widens; the Output keeps the input width, as the Mean docstring says. So Mean<f32> / Mean<f16> / Mean<Complex<f32>> never fold into `out`; only the integer, bool8, f64 and Complex<f64> Means do.
- **Reshape constructor scan comment (shape-ops-slice-reshape):** reshape.rs:57-69 (no advance on a match, no length check) maps two new dims to one orig dim when a length-1 new dim sits next to a dim with the same logical stride, so both inherit that dim's block-shape and fixed-dim hints. Hints only, and `one_to_one` keeps the layout order safe, but the comment's claim that the scan "preserves the ordering invariant" does not hold for that case.
- **Test coverage of var / std / all / any (reduction-variance-bools-custom):** there are no Rust property tests (the bools.rs `test_reduction!` blocks are commented out; variance.rs has only concrete tests with n <= 32) and the Python tests use tiny arrays. The Welford lane / SIMD bulk path, the pairwise tree, cross-tile Variance merges and the all / any lane folds are barely exercised in CI.
- **K108 (reduction-variance-bools-custom):** still open and unchanged at variance.rs:98-106 and 130-154, including the complex `delta * Complex(r, 0)` cross-term.

#### Verification gaps

- **NdCopier (shape-ops-forwarders):** read only up to line 140; its 0-source-stride handling (Broadcast push, Repeat's p dim) was verified by the randomized and Miri tests, not by reading the dim-coalescing code.
- **Release builds:** no hunter ran a release build; the wide-State stack question above needs one.

## 7. Fix check

The items branch `bug-fix` marked fixed, documented or given a TODO, checked at main `e74c976` by the two fix-check runs (`2026-12-25-fixcheck-1`, `-2`): the item's repro re-run at `e74c976`, and its fix commit read for completeness and for new bugs. Verdicts: fixed (the repro passes and the commit covers the defect), fixed-incomplete (part of the defect remains: a new item), fixed-with-regression (the fix added a new defect: a new item), not-fixed, documented / documented-inaccurate (for doc fixes), todo-present. The fixed items are dropped from `KNOWN.md`; the evidence column is the fix-check unit's own summary.

| # | K-id | status on branch bug-fix | on main | verdict at e74c976 | new items | evidence (run) |
|--:|------|--------------------------|---------|--------------------|-----------|----------------|
| 1 | K237 | fixed | e8989fa (#132) | fixed | - | K237.py at HEAD: all OK. jix.log(x, base=nan / np.float32(nan)) and the f32 / f16 / int arrays and the Array.log method all raise ValueError 'log base must be a positive number other than 1, got NaN'. base=inf is still accepted (intended). The check `!(base > 0.0 && base != 1.0)` at jix-py/src/ops/elementwise/exp_log.rs:161 runs before dispatch. test_log_invalid_base now includes nan. (fixcheck-2) |
| 2 | K241 | fixed | e8989fa (#132) | fixed | - | repro_k241 ported, because `State = ()` is now rejected by the K240 bound (E0277): ZState {} derived. 4 passed: var of a zero-sized-state kernel = 8.0; Sum::new with zero-sized Output returns Err(UnsupportedDtype); var over dims 0, 1 and (0,1) of 3x5, over a permuted view, and over 3x200000 (many tiles), all with correct counts; Reduce over a zero-sized element type monomorphizes and compiles (no public constructor makes such an array: transmute_elements to a ZST panics). (fixcheck-1) |
| 3 | K201 | fixed | e8989fa (#132) | fixed | - | Re-ran repro_k201 at HEAD (copy jix/tests/hunt_2026_12_25_fixcheck_1__fixcheck_plain_k201.rs, deleted after; only change: unused_unsafe warnings, since the fn is safe now). 3/3 pass: ArcArray read [0..2] -> [0, 3]; CowArray after write [20, 30, 4, 6]; full read [0, 3, 6, 9] with plain strides [4] = ndarray strides [1] after the un-share. More variants in hunt_..._4.rs all pass: shared ArcArray viewing more than half (make_mut path; the kept clone stays untouched), shared 2-d stepped-sliced and transposed ArcArray (to_owned path), non-contiguous 2-d CowArray view (the original ndarray stays untouched), empty shared ArcArray. (fixcheck-1) |
| 4 | K234 | fixed | e8989fa (#132) | fixed | - | repro_k234 copied to jix/tests: 2/2 pass. Scratch test _1 compiles more forms and checks each DTYPE against Dtype::new_struct: a where clause with two predicates and a trailing comma, an empty `where`, generic Pair<T>, generic packed GPacked<T>, const-generic ConstG<N>, a packed struct inside an aligned one, nested generics with array fields. Every DTYPE equals its new_struct rebuild and its itemsize equals size_of. An archive round trip plus into_typed of the nested derived type works. (fixcheck-2) |
| 5 | K235 | fixed | e8989fa (#132) | fixed-incomplete | K261 | repro_k235 copied to jix/tests: 2/2 pass (a const and a static named fields_size in scope). A scratch derive with `type usize = u64;` in the module fails with E0308 'expected `usize`, found `u64`' at the derive. (fixcheck-2) |
| 6 | K239 | fixed | e8989fa (#132) | fixed | - | repro_k239 at HEAD: 2 pass. Explicit [64, 64] repeat 256 compacts to [192, 64] (49152 B; it was [16384, 64]) with a one-element read of 0.26 ms. The archive-loaded repeat 64 gives [192, 64] (it was [9216, 64]), the same as in-memory. K239.py OK: repeat and tile both give (192, 64) for repeat 16 and 256 and for the archive-loaded array. (fixcheck-2) |
| 7 | K232 | fixed by 51 (zero-sized fields are rejected) | e8989fa (#132) | fixed | - | The baseline is unchanged: repro_k232 fails 0/2 and K232.py exits 1, because every case now errors with "struct dtype field `z` is zero-sized, which is not supported". This is a deliberate rejection, and both field orders now give the same error. Scratch test _5: from_fields and new_struct reject an empty field, or an empty struct with inner shape [3], at positions 0, 1 and 2. A struct of only an empty field is rejected, and so are set_shape([0]), set_shape([2,0]) and new_struct with shape [0]. Scratch test _4 builds archives with edited BlockTableHeader dtypes and decodes them with read_from (Strict). Every case errors: an empty-struct field at the start, middle or end, an empty struct with shape [3], a u8 field of shape [0], a struct of only an empty field, a struct field of shape [0], and a top-level shape [0]. Python: np.dtype([]) fields (list and fields-dict forms) and '(0,)u1' fields are rejected (test_zero_sized_field_is_rejected). Arrays of top-level zero-sized dtypes raise TypeError. (fixcheck-2) |
| 8 | K203 | fixed (returns an error) | e8989fa (#132) | fixed | - | Re-ran repro_k203 with bug-hunt/tools/cargo-i686 (debug): 2/2 pass. It also passes natively. More i686 variants in hunt_..._3.rs, all Err(InvalidShapeOperation): broadcast to [2^32, 5], [2^32+3, 5], [2^33, 5], [5*2^32, 5], the same with `+ 1i32`, a 1-d u8 broadcast to those dims, and [2^31] u8, which fits usize but not isize::MAX bytes. Also: [0, 2^32] on i686 -> Err, consistent with Plain's element cap that counts zeros as 1 (intentional). (fixcheck-1) |
| 9 | K204 | fixed | e8989fa (#132) | fixed | - | Re-ran repro_k204 natively: 2/2 pass (as_ndarray and as_ndarray_mut over u8 [1, 3] with len-1 strides usize::MAX and 1<<63). In-crate test as_ndarray_of_a_length_1_dim_with_a_huge_stride passes. as_ndarray of a read-only broadcast view ([4, 3], strides [0, 4]) still works (hunt_..._1.rs). (fixcheck-1) |
| 10 | K238 | fixed (no strided staging of a broadcast over 32 bytes) | e8989fa (#132) | fixed-incomplete | K254 | repro_k238: passes. Largest alloc 65536 B for both 3- and 4-contiguous + broadcast [u8; 16384] (was 134217728 B). Scratch crate with REQUIRE_ALIGNED forced true, 2-leaf map with a misaligned [u32; 4096] packed-struct field broadcast: largest alloc 134217728 B (8192 copies); the same test on the real x86_64 crate: 65536 B. (fixcheck-1) |
| 11 | K231 | fixed (a scalar over 256 bytes is applied per element) | e8989fa (#132) | fixed-incomplete | K247 | repro_k231: 5 passed (rhs_scalar_2k, lhs_scalar_2k, rhs_scalar_8k_on_8mib_thread and both controls; previously SIGABRT). Stack probe (scratch/fixcheck_kernels_k231_probe.rs): release, a single 256 B scalar op 256-512 KiB and chains of 4 / 8 the same; debug, a single op 512 KiB-1 MiB, chain3_256 overflows 2 MiB (2-3 MiB needed), chain4_256 2-4 MiB, chain8_256 4-8 MiB; >256 B scalars <= 256 KiB in debug and <= 64 KiB in release. (fixcheck-1) |
| 12 | K210 | wont-fix, documented (the same-thread read check is dropped too, like std's RwLock) | e8989fa (#132) | documented | - | repro_k210.rs at HEAD: both tests time out (hang), as expected. lock.rs:34-36 documents that reading or writing the array from a write's source may deadlock, with the `a.assign_array(&[0], &(a.clone() + 1), None)` example. (fixcheck-1) |
| 14 | K190 | documented | e8989fa (#132) | documented-inaccurate | K264 | K190.py at HEAD still fails, as expected for a documented (not changed) behavior: 4 MISMATCH lines. jix-py/src/archive.rs:224-228 now carries the exception, but names only codec / compression_level / filters ('the other two'). scratch/fixcheck_python_surface_k190.py shows split_byte_planes is in the same reset group: 'level only: matches doc (split inherited): False / matches split reset: True'; 'split only: matches doc (level 19 inherited): False / matches level reset: True'. (fixcheck-2) |
| 16 | K189 | fixed | e8989fa (#132) | fixed | - | bug-hunt/tools/cargo-i686 test --test (copy of repro_k189) --include-ignored: 2 passed; 'Err kind InvalidArchive: section size 2147487744 is too large' and 'section size 2147483652 is too large' (was a capacity-overflow panic). (fixcheck-1) |
| 17 | K222 | fixed | e8989fa (#132) | fixed | K252 | Copy of repro_k222: the reader at 2^63 -> Err (pass). The straddling write now returns Err(InvalidArgument 'unexpected stream positions ... an archive must end before i64::MAX') instead of panicking. The repro expected a round trip, but rejecting it is the maintainers' choice; my port asserting Err passes. K222.py: PASS (reader end=2**63 and writer tell=2**64-1 both raise RuntimeError). (fixcheck-1) |
| 18 | K198 | fixed (the &dyn StorageBase impl is removed) | e8989fa (#132) | fixed | - | repro_k198 no longer compiles ('the trait bound `&dyn StorageBase: StorageBase` is not satisfied'): that is the fix. I ported the &dyn case to the public type-erased paths and ran it: 1 passed. 'into_any tiling=Tiled peak temporary=131168 bytes'; 'into_any dyn typed tiling=Tiled 131168'; 'into_typed_dyn typed tiling=Fusable peak temporary=0 bytes'; identity slice / flip / roll Tiled 131168; fused 0 (region 16777216). (fixcheck-1) |
| 19 | K215 | fixed (uses the target's read params) | e8989fa (#132) | fixed | - | repro_k215 at HEAD: pass ('largest allocation: Some(Context::new_for_array(&a)): 622592 B, None: 1245184 B'; it was 4194304 B before). K215.py: 'value read_size 4096: 5584 KiB, value read_size 2**28: 5584 KiB' (it was 71228 KiB). (fixcheck-2) |
| 20 | K216 | fixed (check dropped) | e8989fa (#132) | fixed | - | i686 at HEAD: repro_k216 -> assign_array Ok, assign_ndarray(broadcast view) Ok(()), assign_ndarray_ptr(0 stride) Ok(()), test ok (139 s). repro_k216_b: 3 passed (200 s). (fixcheck-2) |
| 21 | K179 | documented | e8989fa (#132) | documented | - | K179.py at HEAD (run from scratch/): where(False / np.False_ / np.array(False), a // b, a) -> value (7, 8, 9); where(jix.asarray(False) / jix.compact(np.array(False)) / np.array([False]) / jix 1-d bool, ...) -> ArithmeticError; where(b != 0, a // b, 0) -> ArithmeticError; a // where(b != 0, b, 1) -> (3, 8, 3). The repro's A/B FAIL lines are expected, since the behavior was kept on purpose. The docstring at jix-py/src/ops/elementwise/select.rs:17-23 states exactly these outcomes: Python bool, NumPy bool scalar or 0-d NumPy array skip the other operand, a 0-d jix array does not, both are otherwise read in full, and it gives the guard idiom and its workaround. It matches the code at select.rs:64-88. (fixcheck-2) |
| 25 | K223 | fixed (a Python int past the f16 range raises, in ops too) | 8924410 (#133) | fixed | - | K223.py at HEAD: PASS (70000, 65520, -70000, 2**40 raise OverflowError; 65519 stores 65504; compact and plain). scratch/fixcheck_python_surface_k223b.py: for every int in [65000, 66000] and [-66000, -65000], plus 2**24+-1, 2**53+1 and -2**63, both a[0] = v and (f16_zero + v) raise exactly when np.float16(v) is inf, and otherwise store np.float16(v): 0 mismatches in 2007 values. fixcheck_python_surface_k223.py: add, radd, sub, mul, div, rdiv, floordiv, rem, maximum, minimum, clamp(max=), clip(-v, v), where (x and y), lt, eq, ne and isclose all raise at /v/ >= 65520 and agree with NumPy at 65504 / 65519. pow is unaffected (the int exponent goes to i32, K181). asarray(v, dtype=f16) and cast(v, f16) give inf like NumPy, the same as for a Python float. Python floats into f16 raise as before (70000.0, 1e-8). f32 / f64 / complex64 / complex128 with 2**62 behave as before. (fixcheck-2) |
| 27 | K230 | TODO in the code | e8989fa (#132) | todo-present | K269 | repro_k230 still fails: per-set 53.6 us at 1024 blocks vs 1524 us at 262144 blocks (28.4x). K230.py: 20.1x. The TODO is at jix/src/storage/compact/write.rs:292, the first line of shrink_data: 'keep a running count of the used bytes, this sum makes every write O(nblocks)'. (fixcheck-1) |
| 28 | K205 | TODO in the code | e8989fa (#132) | todo-present | - | repro_k205 still fails: 'write 5 to block 0: Err(InvalidArchive "Block 7 is out of the data bounds"), element 0: 1004 -> 1005'. K205.py: writes 5-7 raise but are applied. The TODO is at jix/src/storage/compact/write.rs:50-52, directly above `self.blocks.shrink_data()` after the commit. (fixcheck-1) |
| 29 | K217 | documented | e8989fa (#132) | documented | K253 | repro_k217 still panics at construct.rs:323 'Failed to clone Compact storage: InvalidArchive Block 7 is out of the data bounds', while clone_compact returns Err. The rustdoc on `impl Clone for Compact` (construct.rs:313-320) has a # Panics section naming Minimal validation and pointing to clone_compact. (fixcheck-1) |
| 30 | K229 | fixed (both sites write through MaybeUninit) | e8989fa (#132) | fixed | - | repro_k229 (copied to jix/tests/hunt_..._k229.rs): 3 passed (compact_write_new_locs_table, scalar_push_fast_path_into_select_out, scalar_push_fast_path_into_uninit_ndarray). Python fixcheck_kernels_k229.py (jix.where(cond, 1, 2), __setitem__ on mutable compact 1-D and 2-D) prints 'K229 python OK'. I read the e8989fa and 8924410 diffs of compact/write.rs and scalar.rs. (fixcheck-1) |
| 31 | K208 | fixed (the writable Plain constructors reject overlap; a Safety rule of PlainBase::new) | e8989fa (#132) | fixed | - | Original repro_k208 at HEAD: control passes, overlap test FAILS. It panics in ndarray impl_raw_views.rs:297 'The strides must not allow any element to be referenced by two different indices', inside as_ndarray_mut. Expected: the repro builds PlainBase::new(PlainDataViewMut, overlapping strides), which the new Safety section forbids (caller UB), so it no longer tests valid input. I ported it minimally to the checked `plain_ndarray_ptr_mut`: [3,2]/[4,8], [3,2]/[0,4] and [2,3]/[8,4] -> Err(InvalidArgument); the disjoint control writes [1,2,3,4,0,0]. A brute force (hunt_..._1.rs) covered 348,660 layouts: ndim 0-3, lens 0-3, byte strides {0..9,12}, itemsize 1-4. plain_ndarray_ptr_mut accepts a layout iff ndarray's dim_stride_overlap rule (in bytes) does; no accepted layout has overlapping elements (6,572 disjoint interleaved layouts are rejected, which is conservative, as documented); plain_ndarray_ptr and PlainBase::new(PlainDataView) accept all of them. Same result on i686. Also OK: len-1 dims with stride 0 / usize::MAX are accepted and writes land correctly; 0-d write; empty with null data and 0 strides accepted; 8-dim dense accepted, a tie rejected; ndarray broadcast views via plain_ndarray_view/ref accepted. (fixcheck-1) |
| 31 | K209 | fixed (the writable Plain constructors reject overlap; a Safety rule of PlainBase::new) | e8989fa (#132) | fixed-incomplete | K243 | Original repro_k209 at HEAD still panics at methods.rs:573 'Failed to clone Plain storage'. That is expected: it uses PlainBase::new(PlainDataOwned, broadcast strides), now a Safety violation. The overlap route is closed: plain_owned rejects [3,2]/[0,4] (in-crate test writable_plain_rejects_overlapping_elements passes). New trigger through SAFE code (hunt_..._2.rs): Array::plain_ndarray(Array2::<i16>::zeros((0, 1<<62))).clone() panics at methods.rs:573:15. to_plain on the same array returns Err('read region of size [0, 4611686018427387904] with itemsize 2 does not fit in memory'). Same on i686 with (0, 1<<30). (fixcheck-1) |
| 32 | K220 | fixed | e8989fa (#132) | fixed | - | K220.py at HEAD: setitem / shares at depth 12-18 take 0.001-0.002 s, flat (was doubling per level, 1.05 s at 18). 30 Newton steps: setitem 0.0019 s, shares 0.0003 s (was: did not finish in 30 s). scratch/fixcheck_python_surface_k220.py, 60 Newton steps: shares(x, a) True, shares(x, b) False, where b is an equal but distinct mutable array; a[...] = x raises ValueError, b[...] = x and t[...] = x work. Further cases, all correct and in ms: a target reached only at level 20 of a 40-level doubling DAG; readonly views; slices of the same mutable array; a stack DAG with 8 references per level; two asarray wrappers of one NumPy array (False, intended). (fixcheck-2) |
| 33 | K206 | fixed (Strict checks the sum of block lengths; to_owned uses try_reserve; nothing else needs try_reserve) | e8989fa (#132) | fixed | K270 | repro_k206 (all 3 tests, including the ignored 4 MB case): Strict now rejects with 'their lengths add up to 41943040 / 400000000000 bytes, more than the 20480 / 2000000 bytes of block data section'. K206.py exits 1 only because read_array (strict) raises RuntimeError outside the script's try block, which is correct behavior. A Minimal read of the same file gives clone_compact -> Err('does not fit in memory') instead of an abort. (fixcheck-1) |
| 34 | K212 | pickle always stores read_size; no floor | e8989fa (#132) | fixed | - | K212_b.py: pickle, copy and deepcopy all keep {'read_size': (131072, 1048576), ...} and the f32 sums are identical for 7 seeds. fixcheck_archive_compact_2.py: read_size is kept by pickle for a compact array with a custom size, a mutable compact, a plain array and a big-block compact. repro_k212 still fails only on the wont-fix assertion (compact_with (131072, 1048576) vs archive round trip (16777216, 16777216)). (fixcheck-1) |
| 35 | K213 | fixed (an unset block_size is always the L1 size; compact_ndarray_with no longer tunes first) | e8989fa (#132) | fixed-with-regression | K251 | repro_k213: 2/2 pass ('original [12288], clone [12288], read back [12288]'; 'compact_ndarray_with [12288], plain.compact_with [12288]'). K213.py: OK (pickle and read_array blocks (12288,) / (1536, 8), archive 3374 / 3528 bytes). Ported K213_b (fixcheck_archive_compact_1.py): auto block shape agrees; an explicit block_size of 1 MiB is dropped by pickle (stack(16) compacts to (4, 1000, 3) vs (16, 1000, 3)), as the Status acknowledges. (fixcheck-1) |
| 37 | K195 | fixed | e8989fa (#132) | fixed-incomplete | K262 | K195.py at HEAD: all 8 out-of-bounds slices on a dim of length 9223372036854775807 raise IndexError ('slice bound ... is out of bounds for a dim of size ...'), and __getitem__ big[2**100:] raises too (was: accepted). scratch/fixcheck_python_surface_k195.py ran every start/stop/step combination of 25 bounds (huge, n+-k, M+-k, negatives to -2**100, __index__ objects, numpy ints, steps None/1/-1/2) on dims of length M, M-1, M-2: 0 value mismatches against a strict reference. The new pytest test passes. (fixcheck-2) |
| 38 | K161 | fixed (ArraySpecOwned::new_uncompressed, no tune for Plain / Scalar) | e8989fa (#132) | fixed | - | repro_k161 at HEAD: control_broadcast_of_same_shape_is_accepted ok, scalar_of_huge_lazy_shape_is_accepted ok; zero_stride_plain_of_huge_shape_is_accepted FAILS with 'Shape [8589934588, 2147483649] has too many elements'. K161.py PASS: y + 1, y * 2, y == 7 and jix.maximum(y, 3) all read correctly. New test scalar.rs shape_that_no_block_layout_pads_without_overflow covers [A, B, 1] and [0, 2^32-1, 2^32+1]. (fixcheck-2) |
| 40 | K187 | fixed | e8989fa (#132) | fixed | - | repro_k187 on i686 (bug-hunt/tools/cargo-i686): 3 passed. 'pull: max alloc 8 B, 22us' (was 262148 B, 196 ms); '!s2 to_ndarray: max alloc 48 B' (was 262148 B); '[u32; 16] pull of 2 items: max alloc 128 B, 83us' (was 67108928 B, 3.16 s). (fixcheck-1) |
| 41 | K194 | fixed (SubDtype reads in pieces on 32-bit when the parent region does not fit) | e8989fa (#132) | fixed-incomplete | K248 | repro_k194 on i686: 4 passed, but its pull prints 'pull: Ok([134217728])', i.e. a view into a materialized 128 MiB box. My i686 test jix/tests/hunt_2026_12_25_fixcheck_1__fixcheck_tiling_1.rs: 2-element pull 'max alloc 134217729 B, 1.16s'; element-wise leaf 134217729 B, 1.10 s; permuted variant 134217729 B, 1.15 s; control (stepped parent) 116 B, 46 us; x86_64: 2 B, 29 us. fixcheck_tiling_5.rs (step 2^30) under ulimit -v 1000000: 'memory allocation of 1073741825 bytes failed', SIGABRT (exit 134). (fixcheck-1) |
| 43 | K185 | fixed (hard max on the 2x growth in scale_read_shape) | e8989fa (#132) | fixed | K265 | Code: scale_read_shape gained hard_max_nitems (util/mod.rs:472, :509); compaction passes isize::MAX / block_bytes (compact.rs:238) and so does the Compact write (compact/write.rs:115); a new unit test checks the cap. i686 at HEAD: sum_over_long_broadcast_1_gib_read_size -> Ok(2147483653) and sum_over_long_broadcast_clamped_read_size -> Ok(4294967301), both pass. compact_with_default_read_size_1_gib_blocks_does_not_panic run alone -> 'memory allocation of 1073741824 bytes failed', SIGABRT; strace shows chunk 1 GiB, gather 1 GiB and compress-bound 1.004 GiB mapped, then the encoder filter tmp (codec/mod.rs:194) getting ENOMEM. A non-broadcast Compact source into 1 GiB blocks aborts identically (scratch fixcheck_sizes_params_1_i686.rs). (fixcheck-2) |
| 45 | K221 | fixed | c42b5a3 (#134) | fixed-incomplete | K263, K267 | K221.py at HEAD: all 12 writes ok (compact and plain: m[...] = m.numpy(), m[0] = m[0], np arrays, broadcast, m[...] = 0). scratch/fixcheck_python_surface_k221.py compared 1240 writes with NumPy: inner (2,), (2,3), (3,), (1,) and a 0-d target; regions ..., int, slice, empty slice, 2-d mixes; every value shape that broadcasts, with swapped-stride and 0-stride variants; Python/NumPy scalars, 0-d arrays, lists; compact and plain. Every result equals NumPy's, except: extra leading size-1 dims (K225, decided), lists and np.int64 (typed i64, not safe for i32, as for plain i32 targets), floats (unsafe), and both-raise cases. fixcheck_python_surface_k221b.py: a struct dtype with an inner-shape field works, including 0-d broadcast and an aligned-equivalent value. An inner-shape dtype over a struct base works, including (1,)->(2,) broadcast. f16 inner: 65519 ok, 65520 / -70000 OverflowError. Bool inner, F-order, strided-inner and unaligned values are correct; negative-stride and big-endian values are rejected as elsewhere. (fixcheck-2) |
| 46 | K226 | fixed (Array.readonly(), used by the no-op shortcuts) | e8989fa (#132) | fixed | - | K226.py PASS (all 21 cases have r.mutable False). My sweep fixcheck_locks_python_io_2.py over reductions, shape no-ops, where, min/max, clip, rint/conj/positive, broadcast, tile/repeat/roll/flip, byteswap, abs, real and reshape found nothing (BAD: []); only the intended asarray/cast keep the array mutable. Readonly views keep may_lock: a read waits detached with no GIL deadlock (fixcheck_locks_python_io_10.py PASS). `a[...] = <no-op view of a>` raises ValueError and does not deadlock. (fixcheck-1) |
| 47 | K227 | fixed (in-place operators raise on every array) | e8989fa (#132) | fixed | K250 | fixcheck_locks_python_io_1.py: `a += 1` raises TypeError for mutable and immutable arrays, `__ipow__` raises, a function doing `x += 1` leaves m unchanged, and `w[...] += 1` / `w[0] += 5` work. K227.py exits 1 only because it predates the fix (an uncaught TypeError in add_one). (fixcheck-1) |
| 49 | K219 | fixed (fields not in offset order are rejected) | e8989fa (#132) | fixed | K260 | K219.py now stops at jix.asarray(v) with 'ValueError: Unsupported struct dtype: its fields are not in offset order'. The repro tests the old accept-and-swap path, and that input is now rejected on purpose. scratch/fixcheck_dtype_derive_2.py: asarray / compact of v, with or without dtype=v.dtype, asarray(x, dtype=v.dtype), cast(x, v.dtype), out-of-order fields nested in an in-order struct or inside a subarray field, and __setitem__ of a reordered value all raise that ValueError. Overlap, partial overlap, end padding, a gap at the start and align=True internal padding are rejected by check_fields with clear messages. numpy(out=np.empty(3, v.dtype)) raises ValueError. np.asarray(jix_arr, dtype=v.dtype) matches NumPy's own np.asarray(x, dtype=v.dtype): [(1.0, 0), (2.0, 1), (3.0, 2)], NumPy's positional rule. (fixcheck-2) |
| 50 | K176 | fixed (Dtype::is_equivalent in jix-py casts and promotion) | c42b5a3 (#134) | fixed | - | K176.py at HEAD: all 5 checks ok, 'OK' (asarray(x, dtype=A), cast(y, P), concatenate, stack, where). Variants in scratch/fixcheck_dtype_derive_1.py, debug build, all ok: nested struct whose inner field is packed in one dtype and aligned in the other (concat / stack / where / cast); a packed NumPy buffer at a misaligned address (ptr % 4 == 1), plain and strided [::2], concatenated / where'd / stacked / cast / compacted with aligned data, byte-exact, no misaligned-access panic; __setitem__ into compact and plain mutable arrays in both directions; stack of P, A, P; subarray-of-struct fields (P,(2,)) vs (A,(2,)). Different names, field kinds or subarray shapes still raise TypeError. fixcheck_dtype_derive_5.py: t[...] = jix.cast(t, A) on a mutable packed t is refused with ValueError, so the transmute keeps may_lock. (fixcheck-2) |
| 51 | K233 | fixed (zero-sized fields are rejected everywhere; no derive depth check) | e8989fa (#132) | fixed | - | K233.py: depth 14 and depth 20 are each refused in 0.001 s, RSS +3 MiB, with ValueError '... field `a` is zero-sized ...', 'PASS: the DAG dtype is refused cleanly'. The non-zero-leaf DAG in scratch/fixcheck_dtype_derive_4.py (k levels of {a: d, b: d} over u1) scales with the itemsize, not exponentially: k=10 (1 KiB) asarray 0.015 s; k=12 0.024 s; k=14 0.111 s; k=15 (32 KiB) asarray 0.214 s, numpy() 0.175 s. (fixcheck-2) |
| 51 | K236 | fixed (zero-sized fields are rejected everywhere; no derive depth check) | e8989fa (#132) | fixed | - | repro_k236 does not compile (E0080: 'Dtyped can not be derived for `Z1` because its field `a` is zero-sized'), as the fix intends. Ported with 1-byte leaves (Z0 { v: u8 }, doubling to Z15): Top::DTYPE == Top::DTYPE takes 8.2 ms and into_typed 7.9 ms for a 32769-byte element in the debug build. That is linear in the element bytes, no longer exponential in the number of type definitions. The N33 test still fails ('nested 34 levels', write_to Err), as the status says it would. K236.py: jix.asarray now raises ValueError (field zero-sized). (fixcheck-2) |
| 52 | K109 | fixed (write() gets bytes) | e8989fa (#132) | fixed | - | K109.py PASS: all 15 kept views equal the written bytes, and the children exit 0. PyWriter passes PyBytes::new(py, buf). No other PyMemoryView use remains in jix-py. (fixcheck-1) |
| 53 | K207 | fixed (detached write, PyWriter attaches per call) | e8989fa (#132) | fixed-incomplete | K245 | K207.py: three_threads PASS, ctl_* PASS, callback_write TIMEOUT, callback_read TIMEOUT. repro_k207.rs: 5 s deadlock timeout. Five GIL variants (fixcheck_locks_python_io_9.py) PASS. (fixcheck-1) |
| 54 | K211 | documented, open in todo.md (hold the read lock for the whole read) | c42b5a3 (#134) | fixed-with-regression | K242, K244, K259 | repro_k211.rs: concurrent_write_tears_add_and_sub ok ((a+0) mixed 0, (a-a) nonzero 0), sub_of_same_array ok (10859 reads, 44784 writes, 0 nonzero). Port port_tiled_view_read_is_a_snapshot ok (the write did not land during the read). The original tiled_view test now hangs (exit 124), because the snapshot blocks the writer. K211.py PASS. (fixcheck-1) |
| 54 | K214 | documented, open in todo.md (hold the read lock for the whole read) | c42b5a3 (#134) | fixed-with-regression | K242, K244 | repro_k214.rs: all 7 tests pass, none torn (compact of a mutable plain/compact, write_to of a plain, assign_array into a compact, controls). K214.py PASS, all 10 cases untorn. (fixcheck-1) |
| 56 | K218 | fixed (tiles a parent pull over 8x the read size) | e8989fa (#132) | fixed-with-regression | K249 | repro_k218 natively: 3 passed. Peak heap 151648 B (single pass), 196704 B (tiled), 164271 B (compact) for a 16 MiB parent region. K218.py from scratch/: exit 0, 'field: n=65536 parent region 256.1 MiB, output 65536 B, maxrss grew 0.6 MiB'. Piecewise correctness tests fixcheck_tiling_2.rs: 9/9 on x86_64 and on i686. Overflow test fixcheck_tiling_3.rs: 'panicked at src/ops/sub_dtype.rs:124:25: attempt to multiply with overflow'; Python debug extension: PanicException. Cost test fixcheck_tiling_4.rs: with one explicit 16 MiB block, reading the 64 KiB of labels takes 7.88 s vs 0.51 s for the whole 16 MiB parent (15.6x); with blocks of 16 or 1024 records the times are equal. (fixcheck-1) |
| 57 | K240 | fixed (reduction States are Dtyped; the engine evaluates the State's DTYPE) | e8989fa (#132) | fixed | - | The original repro_k240 no longer compiles: E0277 `(u32, u16): Dtyped` (intended rejection). A port with an explicit padding field (`St2 { a: u32, b: u16, _pad: u16 }`) passes both tests natively; buffer after the failed read / caught panic = [2, 0, 0, 0, 0, 0, 0, 0] (all initialized). A generic derived padded state `PadSt<u16>` as Variance::State fails to compile: error[E0080] 'Dtyped can not be derived for `PadSt` because it has padding bytes' while instantiating Dtype::new_ref::<PadSt<u16>> at reduction/common.rs:245 (scratch/fixcheck_kernels_k240_generic_padded_state_compile_fail.rs). A new test of the packed ArgState argmax / argmin (u8, i16, u64, f32, f64 with NaN, bool8; 37x1031; dims 0 and 1; read sizes 3 / 17 / 1000 / 1M items, so many tiles and cells) matches a reference. (fixcheck-1) |
| 60 | K116 | fixed (an op fails at a storage tree depth of 8,000) | not on main | not-fixed | - | No depth limit on main. grep -rni 'depth/8000/too deep' over jix/src and jix-py/src finds only struct-dtype nesting (dtype.rs:689-697, archive/block.rs:127, jix-py dtype.rs:193). The fix commit is not among the #132 subjects, and `git log --all` has no matching commit. todo.md:13 still lists 'deep type-erased op chains ... overflow the stack'. repro_k116 deep_chain_read (n=10,000, 8 MiB thread): the 10,000-op chain builds without error, then 'thread <unknown> has overflowed its stack / fatal runtime error: stack overflow, aborting' (SIGABRT). Scratch copy bug-hunt/runs/2026-12-25-fixcheck-1/scratch/fixcheck_tiling_k116.py (debug extension): 'build n=9000: exit=0 built 9000 ops, no error'; read n=1000 exit=0 [1001.0, 1002.0]; read n=3000 / 5000 / 9000 exit=-11 (SIGSEGV); drop n=10000 exit=0. I did not run deep_chain_drop (100,000) or K116.py as written (K158 memory). (fixcheck-1) |
| 61 | K64 | fixed (ReadTiling::PullSinglePass: a broadcast pull is one read) | 8924410 (#133) | fixed | - | repro_k64 copied to jix/tests and run natively: 3 passed, 1 failed, 1 ignored. 'broadcast Array::to_buf_strided pull strides: [0, 0], 13.129us' (was [16384, 4], ~100-220 ms); 'plain_scalar pull strides: [0, 0], broadcast pull strides: [0, 0]'; permuted Plain 'same memory as source: true'. The ignored pull_of_huge_broadcast (1 TiB), run alone under ulimit -v 8000000: 'storage().read_data pull strides: [0, 0] ... ok' (was abort 'memory allocation of 1099511627776 bytes failed'). Still failing: pull_of_large_neg_broadcast_keeps_zero_strides ('neg Array::to_buf_strided pull strides: [16384, 4], 249.85ms'), the pipeline variant the status leaves open. In-tree pull_of_a_broadcast_compact_is_a_view (4 TiB) and read_tiling_of_expressions pass. (fixcheck-1) |
| 66 | K111 | fixed (only elements are accessed; unsafe code follows Tree Borrows; `to_buf_strided_into` is unsafe) | 8924410 (#133) | fixed | K246 | Baseline: repro_k111.rs did not compile at HEAD (E0133: to_buf_strided_into is now unsafe). I copied it to jix/tests/hunt_2026_12_25_fixcheck_1__fixcheck_tree_borrows_k111.rs and wrapped the one call in unsafe{}. All 3 tests pass natively. K111.py at HEAD: all 3 cases print shares_memory=False may_share_memory=True accepted=True with correct values, exit 0. The single Miri run (Tree Borrows, run_miri.py --all-features --test hunt_2026_12_25_fixcheck_1__fixcheck_tree_borrows_1 -- --exact interleaved_spans_all_paths) runs all 3 K111 repro cases first and prints 'K111 repro 1+2 ok' and 'K111 repro 3 ok'. The same test then covered 18 more interleaved-span paths while a third interleaved column set was written by another thread, ending 'test result: ok. 1 passed', exit 0. The paths: a push into a borrowed strided out through plain, map, add, flip, roll, concatenate, tile, repeat, reshape, permute_dims, insert/remove_dim, stepped slice, max reduction, and a tiled compact read; pull reads; Plain write; Compact assign. The run did use Miri: the codec's cfg(miri) zstd stand-in path was taken. A copy of the test is at /tmp/claude-0/s/947294418716/scratchpad/fixcheck_tree_borrows_miri_test.rs and the log at /tmp/claude-0/s/947294418716/scratchpad/miri_tb1.log. (fixcheck-1) |
| 66 | K202 | fixed (only elements are accessed; unsafe code follows Tree Borrows; `to_buf_strided_into` is unsafe) | 8924410 (#133) | fixed | K271 | repro_k202.rs, copied unchanged to jix/tests/hunt_2026_12_25_fixcheck_1__fixcheck_tree_borrows_k202.rs, passes natively. K202.py at HEAD prints 'shares_memory(even, odd) = False', 'values correct: True', exit 0. The Miri Tree Borrows run executes the K202 repro: assign_ndarray into a Plain target from the left half while a scoped thread fills the right half. It prints 'K202 repro (plain target) ok'. It also prints 'K202 variant (compact target) ok' for the same pattern with a Compact target. Later in the same test, assign_ndarray and assign_array into a PlainViewMut, and compact assign_ndarray, read from one interleaved column set while another thread writes a different one, with no data race reported. The whole test passes under Miri (exit 0). (fixcheck-1) |
