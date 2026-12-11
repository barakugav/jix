# jix bug hunt - consolidated report

- Date: 2026-12-11. This report unions every scan so far and keeps only the issues still open at main `24f9902` (#129): the 2026-10/11 scans (14 runs over main after #84-#107) and the 2026-12 scans (9 runs over the code #108-#129 added or changed). 69 items: 28 from the first scans, 41 new.
- Re-check: the 36 items the previous report kept (at `c705a54`, #107) were re-checked at `24f9902` on 2026-12-10 (run `2026-12-10-reverify-129`) by re-running each repro: Rust repros ported to the #108-#113 API where it broke them (a `Ported to main 24f9902` line in their header says so), i686 for the 32-bit items. 27 still reproduce, 4 of them narrowed by #108-#129 (K161, K185, K190, K198: see the `Narrowed at #129` line of each write-up); K152 (plausible) is still argued from code #108-#129 did not change; 8 were fixed by #108 or #127 and dropped (K133, K186, K188, K192, K196, K197, K199, K200; K186.py still flags one f16 row, where jix agrees with NumPy: the atol rounds to f16 inf). Each new item (K201-K241) was re-run by hand at `24f9902` right after its run; the `Consolidated:` line of its write-up gives the result.
- Scope: the first 14 runs (pilot, trial2, batch3-batch6, after #84-#92) ran each of the 60 hunter units once; the six 6-unit batches of batch 7 (after #105) re-ran the 36 units over code new or changed in #94-#105; two 6-unit scans covered #106 / #107. For #108-#129 the context docs in `bug-hunt/context/` were regenerated first (run `2026-12-10-map-129`), then nine 6-unit scans (`2026-12-10-scan-129-1` to `2026-12-11-scan-129-9`, 54 hunter units) covered every file #108-#129 changed: the Plain rework and the mutation API with `StorageRwLock` (#124-#127), the storage trait renames and erasure, the `CompactParams` / `ReadParams` split, the Array front end and read context, scalar ops (#117), the buffer pool rewrite (#110), the dtype core and the `Dtyped` derive, the archive format, the pipeline and SIMD layer, every op family and reduction, and the Python bindings. Section 1 lists the runs and section 5 their units.
- Process: each run went Hunt, then Dedup, then Verify (an adversarial verifier per finding, which first tried to refute it, then built a repro), then Report; severity follows the table in `bug-hunt/PRIMER.md`. Every finding was then triaged into `KNOWN.md`. The consolidations dropped every entry fixed by #86-#129 (160, plus K154, merged into K185) and the 11 judged intended (they stay in `KNOWN.md` so later runs do not re-file them), and kept the 69 below. Every finding of the 2026-12 scans was confirmed; none was refuted or judged intended.
- IDs are the stable `KNOWN.md` ids (Kn), shared with `KNOWN.md` and the `[CONFIRMED in <run> as Kn]` tags in `bug-hunt/context/`. Each write-up keeps the text of its run; its `Consolidated:` line names the run and the run's own finding id, the re-check result and the current location. Line numbers inside a write-up are at its run's commit (`c705a54` or earlier for K8-K200, `24f9902` for K201-K241); the location column below is at `24f9902`.
- What is in this directory:
  - `findings/Kn.md`: one write-up per item (K108's was written for the first report: it was found by hand while rebasing, not by a hunter).
  - `repros/`: Rust repros `repro_kn*.rs` (integration tests: copy into `jix/tests/` to run), Python repros `Kn.py`, Miri logs `Kn_miri.log`, the jix 0.0.7 archive and the jix 0.0.7 CLI source that K184's repros use, and K241's guard patch. All `repro_k*.rs` compile at `24f9902` except the three compile-fail repros (K234, K235, K241), which compile once their bug is fixed. Paths and F-ids inside the repros were rewritten to the new names; the per-ID list is at the end of section 2.
  - Not kept: the run directories (their reports, the write-ups of fixed or intended findings, and the hunters' scratch). Write-ups still cite some scratch files and hunter tests (`scratch/...`, `jix/tests/hunt_*.rs`, `<scratch>/...`); those were never committed.

## 1. Summary

| verdict | count |
|---------|------:|
| confirmed | 68 |
| plausible | 1 |
| refuted | 0 (not listed, see section 4) |
| intended | 0 (not listed, see section 4) |
| unverified | 0 |

| severity (confirmed + plausible) | count | IDs |
|----------|------:|-----|
| critical | 0 | - |
| high | 5 | K109, K111, K201, K202, K240 |
| medium | 14 | K8, K69, K71, K77, K116, K184, K203, K204, K206, K207, K212, K218, K219, K220 |
| low | 50 | K64, K72, K108, K150, K151, K158, K161, K176, K179, K181, K183, K185, K187, K189, K190, K193, K194, K195, K198, K205, K208, K209, K210, K211, K213, K214, K215, K216, K217, K221, K222, K223, K224, K225, K226, K227, K228, K229, K230, K231, K232, K233, K234, K235, K236, K237, K238, K239, K241, K152 |

By category:
- questionable-semantics: 25 (K212, K64, K150, K176, K179, K181, K183, K190, K195, K208, K210, K211, K213, K214, K215, K221, K223, K224, K225, K226, K227, K232, K236, K237, K239).
- resource: 12 (K116, K206, K218, K220, K72, K158, K187, K198, K230, K231, K233, K238).
- error-handling: 6 (K161, K185, K193, K194, K205, K216).
- memory-safety: 6 (K109, K111, K201, K202, K229, K152).
- panic: 5 (K203, K189, K209, K217, K228).
- other: 4 (K207, K234, K235, K241).
- wrong-result: 3 (K71, K219, K108).
- pathological-performance: 2 (K69, K77).
- compatibility: 1 (K184).
- overflow: 1 (K222).
- portability: 1 (K8).
- test-coverage: 1 (K151).
- unsafe-precondition: 1 (K204).
- unsound-api: 1 (K240).

Reachability:
- Python API only: 17 (K109, K152, K176, K179, K181, K183, K195, K219, K220, K221, K223, K224, K225, K226, K227, K233, K237). K207 needs a Python file-like for all but its reentrant variant.
- Public Rust API only (not from Python): 13 (K201, K204, K208, K209, K210, K217, K228, K231, K234, K235, K238, K240, K241). Of these, K201, K204, K208 and K209 need an unsafe constructor (`plain_ndarray_ref_mut`, `plain_ndarray_ptr*`, `PlainBase::new`) called with its Safety section fully met; K231, K240 and K241 need a user impl of a public scalar or reduction trait; K234, K235 and K241 are compile-time only.
- 32-bit targets only: 8 (K8, K185, K187, K189, K193, K194, K203, K216; K8 is i686 Linux, the rest any 32-bit target, including the x86 / armv7 wheels).
- Debug builds only: K72. Free-threaded Python only: K152. Test infrastructure only (no library defect): K151.
- The rest reach through the public Rust API and, mostly, through Python as well.

Runs (all found items, and which of them are still open):

| run | code | units | findings | still open |
|-----|------|------:|---------:|------------|
| 2026-10-21-pilot | main before #85 | 4 | 13 | K8 |
| 2026-10-22-trial2 | after #86 | 8 | 26 (+2 intended) | - |
| 2026-10-23-batch3 | after #87 | 8 | 22 (+2 intended) | K64 |
| 2026-10-24-batch4 | after #90 | 8 | 18 | K69, K71, K72, K77 |
| 2026-10-27-batch5 | after #91 | 12 | 23 | - |
| 2026-10-29-batch6 | after #92 | 20 | 42 (+2 intended) | K109, K111, K116, K150, K151, K152 |
| 2026-11-15-batch7-1 | after #105 | 6 | 7 | K158, K154 -> K185 |
| 2026-11-15-batch7-2 | after #105 | 6 | 3 | K161 |
| 2026-11-15-batch7-3 | after #105 | 6 | 5 | - |
| 2026-11-15-batch7-4 | after #105 | 6 | 1 (+3 intended) | - |
| 2026-11-15-batch7-5 | after #105 | 6 | 10 (+1 intended) | K176, K179, K181 |
| 2026-11-16-batch7-6 | after #105 | 6 | 1 | K183 |
| (by hand, while rebasing) | after #92 | - | 2 | K108 |
| 2026-11-16-scan-106-107 | after #107 | 6 | 7 (+1 intended) | K184, K185, K187, K189, K190 |
| 2026-11-17-scan-106-107-b | after #107 | 6 | 9 | K193, K194, K195, K198 |
| 2026-12-10-scan-129-1 | after #129 | 6 | 11 | K201, K202, K203, K204, K205, K206, K207, K208, K209, K210, K211 |
| 2026-12-10-scan-129-2 | after #129 | 6 | 6 | K212, K213, K214, K215, K216, K217 |
| 2026-12-10-scan-129-3 | after #129 | 6 | 4 (3 also found by scan-129-2) | K218 (and K212, K213, K216 again) |
| 2026-12-11-scan-129-4 | after #129 | 6 | 9 | K219, K220, K221, K222, K223, K224, K225, K226, K227 |
| 2026-12-11-scan-129-5 | after #129 | 6 | 3 | K228, K229, K230 |
| 2026-12-11-scan-129-6 | after #129 | 6 | 6 | K231, K232, K233, K234, K235, K236 |
| 2026-12-11-scan-129-7 | after #129 | 6 | 1 | K237 |
| 2026-12-11-scan-129-8 | after #129 | 6 | 2 | K238, K239 |
| 2026-12-11-scan-129-9 | after #129 | 6 | 2 | K240, K241 |

Two runs without a hunt are not in the table: `2026-12-10-map-129` regenerated the context docs for #108-#129, and `2026-12-10-reverify-129` re-checked the 36 items of the previous report (see the header).

Themes:
- High severity (5): the old K109 (`write_array(a, file_like)` lets pure Python keep views of freed Rust memory) and K111 (slices over whole strided spans alias element-disjoint views) are unchanged at #129, and K202 is K111's root cause at a new #124 site (`assign_ndarray` and the Python `__setitem__` fast path: a data race from safe code, under Miri). K201: `plain_ndarray_ref_mut` takes an `ArcArray` / `CowArray`'s strides before un-sharing it, so the view walks a new allocation at stale strides (out-of-bounds read and write). K240: a user `Variance` / `Mean` whose State has padding leaves uninitialized bytes in the caller's buffer after a failed or panicking push read. K229 (latent) and K152 (free-threaded only) are the rest of the memory-safety items.
- The mutation API of #124-#127 accounts for 20 of the 41 new items: K201, K202 and K229 above, and the rest of the write path. Rust: an Err after the write committed (K205), overlapping destination strides (K208), reads under a concurrent write that are not snapshots (K211, K214), a same-thread write that deadlocks (K210), a poisoned lock that breaks `into_typed` (K228), read params taken from the source (K215), O(nblocks) work per small write (K230), the 32-bit broadcast write (K216). Python: `write_array` waits on a mutable array's read lock with the GIL held (K207, medium), `shares_storage` walks every path of the storage DAG (K220, medium), and `__setitem__` / ops on mutable arrays disagree with their docs or NumPy (K221, K223, K224, K225, K226, K227).
- Public traits a user may implement and the derive: the scalar-op and reduction traits are not sealed, and user impls break the kernels' assumptions (K231 stack overflow, K240 uninitialized bytes, K241 compile error for a zero-sized State); `#[derive(Dtyped)]` breaks on a where clause (K234) or a `fields_size` item (K235) and allows over-deep nesting (K236).
- Dtype conversion: a NumPy struct dtype whose fields are not in offset order comes back re-sorted, so `np.asarray(a, dtype=src.dtype)` swaps field values (K219, medium); a zero-sized field at a shared offset is rejected (K232); a dtype DAG expands into a tree (K233, K236); reading a narrow struct field pulls at the parent itemsize (K218, medium). Struct dtype identity (K176) and the i686 alignment (K8) are unchanged.
- Block and read sizes inherited by a result: `compact_with` / `jix.compact` keep a read size below one block (K212, medium), archive-loaded and unpickled arrays keep their stored block size in later compactions (K213), `Repeat` multiplies a fixed block dim (K239), and a broadcast input is staged at 8192 x its itemsize (K238). Read amplification from the first scans is unchanged: split / merge reshapes and stepped slices read one element or row at a time (K69, K77), pulls of broadcasts copy (K64), `&dyn StorageBase` reads untiled (K198).
- Untrusted or unusual archives and clones: Strict validation accepts overlapping block locations, so copies of a small archive abort on an allocation (K206, medium); Minimal-validated archives make `Clone` panic (K217) and writes fail after commit (K205); stream positions >= 2^63 overflow (K222); K184 (medium, jix 0.0.7 archive compatibility) is unchanged.
- 32-bit size arithmetic: `to_plain` casts a u64 dim to usize unchecked (K203, medium: a panic), and K185, K187, K189, K193, K194, K216 fail or over-read on valid input. CI tests only x86_64.
- Older resource and semantics items, unchanged at #129: deep op chains recurse (K116) and copy cache-id sets (K158); wide elements overflow a debug stack (K72); K190 (codec params reset each other, now documented except in `jix.write_array`), K179 (where() reads unselected branches), K181 (power()'s i32 limit), K183 (numpy reductions on a jix.Array), K195 (huge slice bounds), K150 (host-dependent float sums), K71 / K108 (f16 rounding, var NaN).
- Also: K204 (medium: the safe `as_ndarray` hands ndarray a byte stride >= 2^63 as a negative stride, for a storage the unsafe constructors built as documented), K209 (`Clone` of an owned Plain panics where `to_plain` returns Err), K237 (`jix.log` accepts base NaN), K161 (Python scalar operands on a lazy array of ~2^63 elements), K151 (SIMD-level test coverage).

## 2. Findings

Sorted by severity, then confirmed before plausible, then by ID. Locations are at main `24f9902` (#129).

| ID | severity | verdict | category | title | location | write-up |
|----|----------|---------|----------|-------|----------|----------|
| K109 | high | confirmed | memory-safety | PyWriter::write hands write() a memoryview over Rust memory; derived views (b[:], memoryview(b), b.cast, np.frombuffer(b), PickleBuffer(b)) survive release() and outlive the buffer - use-after-free from pure Python | `jix-py/src/archive.rs:455` | [K109](findings/K109.md) |
| K111 | high | confirmed | memory-safety | Plain::read_data (and jix-py numpy(out=)) take a &[u8] / &mut [u8] over the whole strided span, gap bytes included, so element-disjoint views whose spans interleave alias each other: UB from safe Rust and from Python (Miri) | `jix/src/storage/plain/read.rs:42` | [K111](findings/K111.md) |
| K201 | high | confirmed | memory-safety | plain_ndarray_ref_mut takes the ndarray strides before as_mut_ptr(), which may un-share an ArcArray / CowArray into a new C-layout allocation; the PlainViewMut walks it at the stale strides (OOB read/write, wrong values) | `jix/src/storage/plain/construct.rs:343` | [K201](findings/K201.md) |
| K202 | high | confirmed | memory-safety | K111 root cause at a new #124 site: Array::assign_ndarray / assign_ndarray_ptr (and the Python __setitem__ fast path) take a &[u8] over the source's whole strided span, gaps included, so safe code gets a data race (UB under Miri) | `jix/src/array/write.rs:135` | [K202](findings/K202.md) |
| K240 | high | confirmed | unsound-api | A user `Variance` / `Mean` impl whose State has padding (or a `MaybeUninit` field) leaves uninitialized bytes in the caller's `&mut [u8]` after a failed or panicking push read: safe code reading its own buffer is UB | `jix/src/ops/reduction/common.rs:514` | [K240](findings/K240.md) |
| K8 | medium | confirmed | portability | i686 Linux: alignment hard-coded to 8 for f64/i64/u64/c128, but the ABI says 4; Python dtype conversion fails and derived-struct archives cannot be read back | `jix/src/dtype.rs:1001` | [K8](findings/K8.md) |
| K69 | medium | confirmed | pathological-performance | Reshape reads every split/merge reshape (flatten, [N]->[a,b], block-aligned splits) one element at a time, decompressing a whole block per element: 400-5000x slower reads | `jix/src/ops/shape_ops/reshape.rs:284` | [K69](findings/K69.md) |
| K71 | medium | confirmed | wrong-result | K28 fix is incomplete: f64 -> f16 via half::f16::from_f64 (no_std software fallback) still mis-rounds on every shipped target except macOS arm64, about 8x as often as the pre-fix f32 double rounding | `jix/src/ops/elementwise/cast.rs:54` | [K71](findings/K71.md) |
| K77 | medium | confirmed | pathological-performance | A stepped Slice over a non-plain inner makes one inner read per output position of the stepped dims, decompressing whole blocks each time: step-2 slices read 200-1500x slower than the whole array | `jix/src/ops/shape_ops/slice.rs:184` | [K77](findings/K77.md) |
| K116 | medium | confirmed | resource | Deep type-erased op chains (every Python op result) recurse once per op level on read and on drop: `x = x + 1` in a loop overflows the native stack (Python SIGSEGV from ~2k levels with the debug extension, ~7k in release; drop from ~30-50k) | `jix/src/storage/core_trait.rs:109` | [K116](findings/K116.md) |
| K184 | medium | confirmed | compatibility | #106 reused FileMetadata field 2 (uint64 varint -> Semver message), so archives written by jix 0.0.7 fail to decode on current main, and 0.0.7 cannot read new archives | `jix/schema/proto/jix/v1/structure.proto:7` | [K184](findings/K184.md) |
| K203 | medium | confirmed | panic | 32-bit: Array::to_plain casts the u64 shape to usize unchecked (read.rs:693), so a dim that is a non-zero multiple of 2^32 becomes a zero-size Index: debug_assert panic in debug builds, 'step != 0' panic in the release element-wise pipeline, instead of InvalidShapeOperation | `jix/src/array/read.rs:693` | [K203](findings/K203.md) |
| K204 | medium | confirmed | unsafe-precondition | as_ndarray / as_ndarray_mut pass a length-1 dim's byte stride >= 2^63 to ndarray as a negative isize stride for 1-byte element types (debug panic in ndarray; from_shape_ptr's non-negative-strides precondition broken in release) | `jix/src/storage/plain/methods.rs:467` | [K204](findings/K204.md) |
| K206 | medium | confirmed | resource | Strict validation accepts overlapping/duplicate block locations, and BlockTable::to_owned / write_content copy each block separately, so copy.copy / clone_compact / pickle of a small, fully readable archive abort on an nblocks x data_len allocation | `jix/src/storage/block.rs:232` | [K206](findings/K206.md) |
| K207 | medium | confirmed | other | write_array/write_to to a Python file-like waits for a mutable array's read lock with the GIL held and keeps that lock while Python write() runs: 3 ordinary threads freeze the interpreter, and a write() callback that touches the array deadlocks | `jix/src/archive/array.rs:365` | [K207](findings/K207.md) |
| K212 | medium | confirmed | questionable-semantics | compact_with / jix.compact keep the source's default read size below one block (tune's one-block floor is skipped), so lazy reads of a large-block result decode each block block_bytes / read_size.max times (quadratic in block size), and a pickle round trip changes read_size, `__reduce__` and f32 sums | `jix/src/storage/params.rs:348` | [K212](findings/K212.md) |
| K218 | medium | confirmed | resource | Reading a narrow struct field is sized at the field itemsize, but SubDtype pulls each pass from its compact or lazy parent at the parent itemsize. Each pass allocates the read size times the itemsize ratio (up to 65535x): 64 KiB of labels from 4097-byte records allocates 256 MiB, and compacting the field view has the same problem. | `jix/src/array/read.rs:468` | [K218](findings/K218.md) |
| K219 | medium | confirmed | wrong-result | A NumPy struct dtype whose fields are not in offset order comes back re-sorted, so `np.asarray(a, dtype=src.dtype)` silently swaps field values | `jix-py/src/dtype.rs:215` | [K219](findings/K219.md) |
| K220 | medium | confirmed | resource | `shares_storage_impl` walks every path of the storage DAG instead of every node: `t[...] = x` and `jix.shares_storage` take 2^n time (uninterruptible) on shared sub-expressions | `jix-py/src/misc.rs:67` | [K220](findings/K220.md) |
| K64 | low | confirmed | questionable-semantics | Pull reads (to_buf_strided) of a large Broadcast or element-wise pipeline region go to the splitting slow path and materialize the whole region, where the storage itself returns an O(1) 0-stride view (the permute-over-Plain case is fixed in #106) | `jix/src/array/read.rs:467` | [K64](findings/K64.md) |
| K72 | low | confirmed | resource | Debug builds: reduce_unordered over wide Dtyped elements overflows a 2 MiB thread stack and aborts: the one-cell fold inlines every lane-count arm into one frame (7.8-8.9 MiB); release builds are fixed since #91 | `jix/src/ops/reduction/common.rs:799` | [K72](findings/K72.md) |
| K108 | low | confirmed | wrong-result | var/std of finite data whose deviations overflow returns NaN for 3+ elements (var([1e308, -1e308, 0.0]) = NaN, numpy inf) - the K84 fix partly reverts K67 | `jix/src/ops/reduction/variance.rs:126` | [K108](findings/K108.md) |
| K150 | low | confirmed | questionable-semantics | Float reductions depend on the host's detected CPU cache sizes (and SIMD level): the same numpy array, or the same .jix file, sums to different f32 values on machines with different L1d/L2 | `jix/src/storage/params.rs:43` | [K150](findings/K150.md) |
| K151 | low | confirmed | test-coverage | SIMD level coverage: for_each_simd_level! skips the levels the host lacks without saying so, and level-dependent driver code (pipeline lane count, reduction folds, update_bulk fallbacks) runs only at the host's Level::new() level | `jix/src/util/test_util.rs:1328` | [K151](findings/K151.md) |
| K158 | low | confirmed | resource | Every element-wise op deep-copies the cache-id set of everything below it (#100), so a left-deep lazy chain of n ops holds about n^2/2 ids: memory grows quadratically with chain depth (about 120 MB at 4000 ops, 740 MB at 10000) | `jix/src/storage/params.rs:912` | [K158](findings/K158.md) |
| K161 | low | confirmed | error-handling | Scalar::new runs tune's padded-shape check on an auto block shape it then overwrites with all-ones, so from Python `y + 1` (any Python scalar operand) on a valid lazy array of ~2^63+ elements raises InvalidShapeOperation while `y + y` works | `jix/src/storage/scalar.rs:51` | [K161](findings/K161.md) |
| K176 | low | confirmed | questionable-semantics | Layout-identical numpy struct dtypes (default vs `align=True`) become unequal jix dtypes, so cast / concatenate / stack / where between them raise TypeError, while jix's own `.dtype ==` and numpy(`out=`) treat them as the same | `jix-py/src/dtype.rs:130` | [K176](findings/K176.md) |
| K179 | low | confirmed | questionable-semantics | `where()` raises ArithmeticError for an integer error in an element it does not select, but only for some spellings of a 0-d condition (Python bool, numpy scalar or numpy 0-d skip the other branch; a jix 0-d array reads it), and numpy's guard idiom `where(b != 0, a // b, 0)` always raises; neither is documented | `jix-py/src/ops/elementwise/select.rs:72` | [K179](findings/K179.md) |
| K181 | low | confirmed | questionable-semantics | `power()` with a float base rejects a Python int exponent outside i32 ("out of bounds for i32"), though the result dtype is float either way and the later (float, float) slot holds it; every other op accepts any i64 int next to a float array | `jix-py/src/ops/elementwise/arith.rs:524` | [K181](findings/K181.md) |
| K183 | low | confirmed | questionable-semantics | NumPy reductions (`np.sum` / `mean` / `max` / `min` / `prod` / `std` / `var` / `all` / `any`, `np.squeeze(axis=)`) raise "Array.sum() got an unexpected keyword argument 'axis'" on a `jix.Array`, while `np.argmax` / `nanmax` / `median` / `average` / `round` work via `__array__` | `jix-py/src/array.rs:1609` | [K183](findings/K183.md) |
| K185 | low | confirmed | error-handling | 32-bit: compaction to 1 GiB target blocks at the default read size grows its chunk to two blocks (2 GiB) and fails with a spurious 'does not fit in memory' InvalidShapeOperation, although a one-block chunk would fit | `jix/src/array/compact.rs:218` | [K185](findings/K185.md) |
| K187 | low | confirmed | resource | 32-bit: a stepped Slice is classified ReadTiling::ZeroCopy even when its K156 fallback materializes the region, so an outer stepped Slice pulls its whole bounding box from it. A pull of 2 elements allocates and reads O(step) elements | `jix/src/ops/shape_ops/slice.rs:105` | [K187](findings/K187.md) |
| K189 | low | confirmed | panic | 32-bit: Owned::read_section checks a section's element count against usize, not its byte size against isize::MAX. A block_data or blocks_loc section over 2 GiB therefore panics with "capacity overflow" in Vec::resize, after 1 GiB or 1.5 GiB has been read, instead of returning Err | `jix/src/archive/block.rs:418` | [K189](findings/K189.md) |
| K190 | low | confirmed | questionable-semantics | Setting one codec key (compression_level, codec or filters) resets the other two to their defaults: documented since #108 for CompactParams, compact_with and jix.compact, but the jix.write_array docstring still promises that unset keys are inherited | `jix-py/src/archive.rs:231` | [K190](findings/K190.md) |
| K193 | low | confirmed | error-handling | 32-bit: since #106 a ZeroCopy / Fusable / SinglePass read is not tiled, so a narrowing op over broadcast leaves (a struct field, map or cast to a smaller type, a comparison) fails with a spurious 'does not fit in memory' Err, because each leaf checks the whole region at its own wider itemsize | `jix/src/array/read.rs:468` | [K193](findings/K193.md) |
| K194 | low | confirmed | error-handling | 32-bit: a stepped Slice over a SubDtype checks its zero-copy bounding box at the field itemsize, but the SubDtype pulls that box from its parent at the parent itemsize, so a 2-element pull fails with InvalidShapeOperation instead of taking #107's K156 fallback | `jix/src/ops/shape_ops/slice.rs:156` | [K194](findings/K194.md) |
| K195 | low | confirmed | questionable-semantics | A dim of length exactly `PY_SSIZE_T_MAX` accepts out-of-range slice bounds: `PySlice_Unpack` clamps them to the dim length, so `a[2**100:]` / `a[n+1:]` return empty and `a[5:2**100]` / `a[0:n+1]` select to the end instead of raising IndexError | `jix-py/src/util.rs:36` | [K195](findings/K195.md) |
| K198 | low | confirmed | resource | `&dyn StorageBase` passes its inner's ReadTiling::Fusable through without forwarding read_as_elementwise_pipeline, so a parent element-wise op reads untiled and pulls a temporary the size of the whole region | `jix/src/storage/ptr.rs:88` | [K198](findings/K198.md) |
| K205 | low | confirmed | error-handling | Compact write returns Err after it was committed when the post-commit repack (shrink_data -> to_owned) fails on an out-of-bounds block location (Minimal-validated archive); every later write does the same and the garbage is never reclaimed | `jix/src/storage/compact.rs:911` | [K205](findings/K205.md) |
| K208 | low | confirmed | questionable-semantics | Plain write_data_fn wraps overlapping / 0-stride destination strides (allowed by PlainBase::new for PlainDataMut owners) in from_slice_mut against its no-alias contract and writes them in dst-stride order, while as_ndarray_mut and push check_out_buf reject the same strides | `jix/src/storage/plain/write.rs:34` | [K208](findings/K208.md) |
| K209 | low | confirmed | panic | Clone of an owned Plain panics ('Failed to clone Plain storage') when its dense copy exceeds isize::MAX bytes (PlainDataOwned with broadcast/overlapping strides via unsafe PlainBase::new), while to_plain on the same array returns Err | `jix/src/storage/plain/methods.rs:591` | [K209](findings/K209.md) |
| K210 | low | confirmed | questionable-semantics | StorageRwLock::write() has no same-thread check, so a write issued while the same thread already writes the array (e.g. from a map closure in the write's source) deadlocks, where the same nested read returns InvalidArgument | `jix/src/storage/lock.rs:87` | [K210](findings/K210.md) |
| K211 | low | confirmed | questionable-semantics | One read of a lazy view over a mutable array is not a snapshot: StorageRwLock locks per read_data call, so a tiled or multi-operand view (a + 0, a - a) mixes data from before and after a concurrent write (undocumented), and a busy writer starves such reads | `jix/src/storage/lock.rs:134` | [K211](findings/K211.md) |
| K213 | low | confirmed | questionable-semantics | Arrays read from an archive or unpickled target their stored block's byte size in later compactions, so compacting a broadcast of a small one makes one-element blocks (25 MB archive vs 3.4 KB, ~50x slower), unlike the in-memory original and copy.copy; compact_ndarray_with disagrees with compact_with the same way | `jix/src/archive/array.rs:534` | [K213](findings/K213.md) |
| K214 | low | confirmed | questionable-semantics | compact(), write_to of a non-Compact mutable array, and a write into a Compact target read a DIRECT (non-lazy) mutable array one chunk per lock, so the copy is torn by a concurrent write; to_ndarray / numpy / copy / pickle are snapshots | `jix/src/array/compact.rs:266` | [K214](findings/K214.md) |
| K215 | low | confirmed | questionable-semantics | assign_array(.., None) takes its context's read params from the source, not the target as its doc says, so the target's read size is ignored when the Compact write's chunk buffer is sized (Rust and Python a[idx] = jix_value) | `jix/src/array/write.rs:206` | [K215](findings/K215.md) |
| K216 | low | confirmed | error-handling | 32-bit: assign_ndarray / assign_ndarray_ptr (and the Python a[...] = scalar fast path) reject a broadcast write into a Compact array over isize::MAX bytes with 'does not fit in memory', while assign_array of the same broadcast source works | `jix/src/array/write.rs:111` | [K216](findings/K216.md) |
| K217 | low | confirmed | panic | Clone of a Compact read with ArchiveValidation::Minimal panics ('Failed to clone Compact storage') on an out-of-bounds block location, while reads of that block and clone_compact return Err | `jix/src/storage/compact.rs:617` | [K217](findings/K217.md) |
| K221 | low | confirmed | questionable-semantics | A mutable array with an inner-shape dtype rejects every NumPy value and Python scalar in `__setitem__`, even its own `.numpy()` data | `jix-py/src/ops/elementwise/casting.rs:154` | [K221](findings/K221.md) |
| K222 | low | confirmed | overflow | Archive read/write do unchecked arithmetic on stream positions: a position >= 2^63 panics in debug builds instead of returning Err / raising | `jix/src/archive/common.rs:123` | [K222](findings/K222.md) |
| K223 | low | confirmed | questionable-semantics | `__setitem__` writes +-inf for a Python int beyond the f16 range, though its docstring promises OverflowError | `jix-py/src/ops/common/operand.rs:447` | [K223](findings/K223.md) |
| K224 | low | confirmed | questionable-semantics | `a[i] = 2**63` on a uint64 mutable array raises "out of bounds for int64" although the value fits (new trigger of K170) | `jix-py/src/ops/common/operand.rs:53` | [K224](findings/K224.md) |
| K225 | low | confirmed | questionable-semantics | `__setitem__` rejects a value with extra leading length-1 dims (`a[1] = np.ones((1, 3))`) with a RuntimeError naming intermediate dim counts | `jix-py/src/array.rs:989` | [K225](findings/K225.md) |
| K226 | low | confirmed | questionable-semantics | No-op shortcuts of Python ops return the mutable input itself, so writing the "result" silently mutates the source | `jix-py/src/array.rs:1364 (and about 20 early returns)` | [K226](findings/K226.md) |
| K227 | low | confirmed | questionable-semantics | Augmented assignment (`a += x`, ...) on a mutable Array never writes it; it rebinds `a` to a read-only lazy view | `jix-py/src/array.rs:1168` | [K227](findings/K227.md) |
| K228 | low | confirmed | panic | `into_typed::<TypeDyn>()` fails and `into_typed_dyn()` panics on an `Array<StorageRwLock<S>>` whose lock a panicking write poisoned, though both are documented as always succeeding | `jix/src/storage/lock.rs:180` | [K228](findings/K228.md) |
| K229 | low | confirmed | memory-safety | The Compact write path (NewLoc table, compact.rs:988) and the Scalar push fast path (scalar.rs:102) build typed `&mut [T]` over uninitialized memory via `cast_slice_mut` (K124 class, latent, no uninit read) | `jix/src/storage/compact.rs:988` | [K229](findings/K229.md) |
| K230 | low | confirmed | resource | Every Compact write sums all block locations in `shrink_data`, so a one-element `set` or small assign costs O(nblocks) | `jix/src/storage/block.rs:438` | [K230](findings/K230.md) |
| K231 | low | confirmed | resource | Scalar-op kernels splat the scalar into `[T; N]` with N sized for the array element only: a 1-2 KiB user scalar type overflows the stack and aborts | `jix/src/ops/elementwise/op2_scalar.rs:52 (Lhs :74)` | [K231](findings/K231.md) |
| K232 | low | confirmed | questionable-semantics | `Dtype::from_fields` / jix-py `dtype_from_numpy` reject a valid struct layout when a zero-sized field follows a non-zero-sized field at the same offset | `jix/src/dtype.rs:507 (jix-py/src/dtype.rs:215)` | [K232](findings/K232.md) |
| K233 | low | confirmed | resource | `dtype_from_numpy` expands a NumPy struct dtype DAG into one jix Dtype per leaf path: 42 entries -> 7 s / +421 MiB, deeper -> OOM abort | `jix-py/src/dtype.rs:211` | [K233](findings/K233.md) |
| K234 | low | confirmed | other | `#[derive(Dtyped)]` emits a second `where` keyword, so a struct with a where clause cannot derive Dtyped | `jix-macros/src/lib.rs:221 (217-224)` | [K234](findings/K234.md) |
| K235 | low | confirmed | other | `#[derive(Dtyped)]` binds an unhygienic local `fields_size`; a const/static/unit struct of that name breaks the derive (E0005 / E0530) | `jix-macros/src/lib.rs:158` | [K235](findings/K235.md) |
| K236 | low | confirmed | questionable-semantics | `#[derive(Dtyped)]` emits DTYPEs nested beyond the 32-level limit, against Dtyped's Safety contract; shared zero-sized sub-dtypes make Dtype walks exponential | `jix-macros/src/lib.rs:169 (169-176)` | [K236](findings/K236.md) |
| K237 | low | confirmed | questionable-semantics | `jix.log` accepts `base=NaN` (the check `base <= 0.0 \|\| base == 1.0` is false for NaN) and returns all-NaN instead of the documented ValueError | `jix-py/src/ops/elementwise/exp_log.rs:161` | [K237](findings/K237.md) |
| K238 | low | confirmed | resource | The strided-input staging rule also stages a broadcast input of any itemsize, filling an `8192 * itemsize` scratch buffer with copies of one element (128 MiB for a 16 KiB element, up to 512 MiB). The broadcast staging rule caps itemsize at 32 bytes. | `jix/src/ops/elementwise/pipeline.rs:497` | [K238](findings/K238.md) |
| K239 | low | confirmed | questionable-semantics | Repeat scales a fixed block dim by the repeat count and keeps it fixed, so compacting a repeat view of an array with an explicit or archive-loaded block shape gives blocks `repeats`x the source's (up to 1 GiB), slowing every random read of the result; Tile / Broadcast / Reshape un-fix such a dim | `jix/src/ops/shape_ops/repeat.rs:71` | [K239](findings/K239.md) |
| K241 | low | confirmed | other | Reading a reduction whose kernel has a zero-sized State (user `Variance` / `Mean` with `State = ()`, user `Sum` with a zero-sized Output, `Reduce` over a zero-sized type) fails to compile: unguarded const division by `size_of::<K::State>()` in `fold_one_cell_per_simd` | `jix/src/ops/reduction/common.rs:872` | [K241](findings/K241.md) |
| K152 | low | plausible | memory-safety | Free-threaded builds: numpy(out=) validates out's shape/strides in one read but writes using a second read (array.rs:617/653), and plain_from_numpy reads ndim, shape and strides separately (operand.rs:424/465/471). A concurrent `.shape=` or `.strides=` becomes an out-of-bounds write or read, or a PanicException. | `jix-py/src/array.rs:257` | [K152](findings/K152.md) |

### Bugs

**K109** (high; Python).
#107 documents that the buffer release is best effort; the use-after-free is still reachable.
`jix.write_array(a, file_like)` passes the user's `write()` a read-only memoryview over Rust memory. That memory is the compact array's own block data, the BufWriter buffer, or the reused compressed-block buffer. Afterwards jix calls `release()` on the view and ignores any error.
- Slices, `memoryview(b)`, `b.cast()` and `np.frombuffer(b)` survive `release()`.
- `PickleBuffer(b)` makes `release()` fail, and the failure is ignored.

So pure Python can later read freed or reused heap memory: stale bytes, then SIGSEGV in the repro. It is high rather than critical because the writer must break the io convention that `write()` touches `b` only during the call. CPython's BufferedWriter has the same hazard (bpo-15994).
Fix: pass `PyBytes::new(py, buf)`, which costs one memcpy of at most one block. At minimum, propagate a failed `release()` and document the restriction.

**K111** (high; safe Rust and Python; UB shown with Miri).
`Plain::read_data` builds a `&[u8]` over the whole strided span of a view, gap bytes included (plain.rs:458-468). jix-py `numpy(out=)` builds a `&mut [u8]` over the whole span of `out` (array.rs:651). Two views that share no element but whose spans interleave then alias under noalias pointers. Examples:
- `multi_slice_mut` in safe Rust.
- `jix.asarray(x[:, 0]).numpy(out=x[:, 1])` in Python, where `np.shares_memory` is False.

Miri (Stacked Borrows) reports UB for code with no `unsafe`. Values are correct today, and no miscompile is known. K31 (intended) covers only an `out` that overlaps memory the array reads.
Fix: give `StridedBuf` raw-pointer variants for borrowed external memory and stop building references over whole spans. Alternatively, stage non-contiguous external inputs and outs through pool buffers.

**K201** (high; Rust, unsafe fn used as documented).
`plain_ndarray_ref_mut` reads the ndarray's strides before calling `as_mut_ptr()`. For a shared `ArcArray` view (covering at most half its data) or any `CowArray` view, that call un-shares into a fresh C-order copy, so the `PlainViewMut` walks the smaller buffer at the old strides. The result is wrong values and heap out-of-bounds reads and writes; Miri reports a dangling `&[u8]` at `plain/read.rs:42`.
Fix: call `as_mut_ptr()` first, or forward to `plain_ndarray_view_mut(arr.view_mut())`. `plain_ndarray_view_mut` and `plain_ndarray` are not affected.

**K202** (high; safe Rust and Python).
`assign_ndarray_ptr_unchecked` wraps the source in `StridedBuf::from_raw_parts`, which makes a `&[u8]` over the source's whole strided span, gap bytes included. With a `split_at` / `multi_slice_mut` source, safe code on another thread may write those gaps. Miri reports this as a data race at `buf.rs:76`; the values stay correct. The same applies to the Python `a[...] = x[:, ::2]` fast path.
Fix: include it in the K111 fix (a raw-pointer `StridedBuf` for borrowed memory). Also add the span rule to the Safety section of `assign_ndarray_ptr`, which today constrains only the items.

**K240** (high; public Rust API only).
- **Cause:** `state_in_out_buf` (common.rs:514-520) checks only the State's size and alignment against the output dtype. When they match, the states are written as typed `MaybeUninit<K::State>` values straight into the caller's push buffer, which makes their padding uninitialized. An inner Err (the `?` at common.rs:601) or an unwind out of a user kernel method then skips `finalize_states`, so the caller's `&mut [u8]` keeps the raw states.
- **Repro:** Miri reports `memory is uninitialized at [0x6..0x7]` when the caller reads its own stack buffer. A native run cannot see it: the test passes and prints `[2, 0, 0, 0, 0, 0, 170, 170]`.
- **Not K169:** K169 ("unspecified, no UB") holds only for the built-in States, which have no padding.
- **Fix:** fold states into the caller's buffer only when the State cannot hold uninitialized bytes, and use the tmp state buffer otherwise. That can be a kernel opt-in const or a `Dtyped` / NoUninit-style bound. Other options are sealing the traits, making them `unsafe`, or a drop guard that finalizes or zeroes the buffer on the error and unwind paths.
- **Origin:** the code dates from 49167e0d / c28c62a6, so this is not a #108-#129 regression.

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

**K184 (medium, compatibility; a #106 regression, not yet released).**
- **Cause:** `structure.proto:7` gives field 2 to `Semver lib_version`, a length-delimited message. Field 2 used to be `uint64 lib_version_semver`, a varint that every writer since 0.0.5 stored as non-zero. prost rejects the wire-type mismatch.
- **Effect on reads:** every public read path (`read_from*`, mmap, `jix.read_array`) fails on a 0.0.7 archive. The `InvalidArchive` error looks like corruption, because #106's "(archive written by X, read by Y)" suffix wraps only `read_body`. A real 0.0.7 binary also fails on every new file. Both formats call themselves "jix 0.0.7".
- **Fix (verified with real binaries):** `reserved 2; reserved "lib_version_semver"; Semver lib_version = 3;`.
- **Repros:**
  - `repro_k184.rs` embeds the 113-byte file a real 0.0.7 build wrote. Its control, which re-encodes only field 2, loads.
  - `K184.py` also checks the reverse direction.
  - The fixture is `K184_written_by_jix_0.0.7.jix`.

**K203** (medium; 32-bit only; Rust, and Python by argument).
`to_plain` converts the u64 dims with `as usize` before any check, a regression from #123. A dim that is a non-zero multiple of 2^32 becomes a zero-size `Index`. Debug builds hit the `Index::new_unchecked` debug_assert; release builds panic with `step != 0` in the element-wise pipeline. The correct result is an `InvalidShapeOperation` error. No memory error was found.
Fix: `usize::try_from` or `check_ranges` before building the index, as every other read entry point does.

**K204** (medium; Rust, unsafe constructor then a safe accessor).
`as_ndarray` / `as_ndarray_mut` keep a length-1 dim's byte stride whenever it is a multiple of the itemsize. The docs say that stride "may be anything", so for 1-byte elements a stride >= 2^63 can reach ndarray, which reads it as a negative isize. ndarray then panics in debug builds; in release builds `from_shape_ptr`'s non-negative-strides precondition is broken, with no UB demonstrated.
Fix: normalize the strides of len <= 1 dims before the divisibility test, as `strides_from_ndarray` does.

**K206** (medium; Python with default settings, and Rust).
Strict validation accepts duplicate and overlapping block locations. `BlockTable::to_owned` reserves the sum of all lengths with an infallible `Vec::with_capacity`, and `write_content` writes every block separately. So `copy.copy`, `deepcopy`, `pickle`, `write_array` or `clone_compact` of a 4.4 MB file that reads back correctly aborts on a 400 GB allocation. On 32-bit it panics instead.
Fix: in Strict validation, bound each location's length by the compress bound, or reject overlap. Make `to_owned` fallible (`try_reserve`).

**K207** (medium; Python, plus a reentrant Rust variant).
`Array::write_to` keeps a mutable compact array's read guard across the user's `write()` calls, and jix-py's file-like branch waits for that lock with the GIL held. With a writer queued, three ordinary threads freeze the whole interpreter. A `write()` callback that writes the array deadlocks on its own thread, and one that reads it deadlocks once another thread waits to write.
Fix: detach the GIL in the file-like branch and re-attach inside `PyWriter`, or copy the blocks out before calling Python. Add the same-thread check of K210.

**K218** (medium; Rust and Python; new).
Top-level reads and compaction size each pass in items of the output dtype (`read.rs:468-473`, `:533-537`, `array/compact.rs:221-225`). But `SubDtype::read_data` pulls the same region from its parent at the parent itemsize (`ops/sub_dtype.rs:108`), and a Compact, CompactMmap or lazy parent materializes that pull in one buffer. So each pass allocates the read size times the itemsize ratio:
- the Rust repro peaks at 16 MiB of heap for a 4 KiB output;
- in the Python repro, RSS grows by 256 MiB for a 64 KiB label column.

Plain parents are not affected, because their pull is a zero-copy view.
Fix, one of:
- let `SubDtype` tile its parent pull at `read_size.nitems(parent_itemsize)` when the parent is not ZeroCopy. This also covers compaction, and writes that read the view.
- carry the widest per-item byte count of the tree in the spec, and use it to size reads and compaction chunks.

**K219** (medium, wrong-result).
- `dtype_from_numpy` sorts struct fields by offset, as core `check_fields` requires. Only
  `jix.asarray(v, dtype=...)` caches the user's descr.
- `jix.asarray(v)`, `jix.compact(v)`, `.compact()`, `.plain()` of those, and even
  `jix.compact(v, dtype=v.dtype)` report the re-sorted dtype, despite the documented "the input
  dtype is preserved".
- `Array.__array__` then casts by field position. So for `v = x[["b", "a"]]`,
  `np.asarray(jix.compact(v), dtype=v.dtype)` silently writes each field's values into the other
  field, with b's floats truncated to ints.
- Fix: keep the source descr (cache it on wrap, carry it through `jix.compact` / `.compact()`),
  and/or assign by field name in `__array__`.
- Repro: `repros/K219.py`.

**K220** (medium, resource).
- `visit_storages_impl` (jix-py/src/misc.rs:67-83) recurses into `dependencies()` with no
  visited set. On a DAG with shared sub-expressions, e.g. 30 Newton steps `x = 0.5 * (x + a / x)`,
  it takes about 2^n steps, while reading `x` takes about 1 ms through the read cache.
- Every `t[...] = x` whose value is built from a mutable array, and every `jix.shares_storage`,
  is affected. Measured on the debug build: time doubles per level, 1.05 s at n=18, no result
  within 30 s at n=30.
- The walk runs inside `py.detach`, so Ctrl-C does not stop it.
- Fix: a visited-address set per walk (skip ZST addresses).
- Repro: `repros/K220.py`.

**K72** (low; Rust only).
Release builds were fixed in #91; debug builds (including the dev Python extension) still abort.
The one-cell reduction fold keeps 16 (strided) or at least 8 (contiguous) lanes of items and states on the stack, whatever the element width. `reduce_unordered` over 65000-byte elements needs 2.1-5.7 MiB of stack and aborts (SIGABRT) on a 2 MiB thread; the multi-cell control needs 396 KiB.
This is the K30 defect, whose fix did not touch reduction.rs. Debug builds abort with elements of only 4-8 KiB.
Fix: cap the lane count by bytes on both paths.

**K108** (low; Rust and Python).
`var([1e308, -1e308, 0.0])` and `var([1e308]*40 + [-1e308]*40)` return NaN; numpy returns inf, and so did jix before #92 (K67). Welford's running mean overflows to -inf on the second item, so the mean and m2 become NaN, and since the K84 fix `finalize` keeps a NaN m2 as NaN to serve NaN / inf inputs. The #107 fix of K166 scales Chan's merge but does not touch Welford's update.
Fix: track a "saw a non-finite input" flag in the state and map a NaN m2 to +inf when it is clear.

**K158** (low; all targets; Python and Rust `into_any` chains).
Since #100 every element-wise op `Arc::make_mut`s the `arrays_to_cache_potentially` set it shares with its input (params.rs:834, :880), deep-copying it. A left-deep chain of n ops, such as `x = x + 1` in a Python loop, therefore holds about n^2/2 ids: about 120 MB at 4000 ops and 740 MB at 10000. Shape ops that call `with_cache_scope` reset the set.

Fix: share the structure, compute `arrays_to_cache` once at read time, or cap the set (it only steers the cache).

**K161** (low; all targets; Python with any scalar operand; Rust only through the doc-hidden `__private::Scalar::new` or the unsafe `plain_ndarray_ptr` with zero strides).
*Narrowed at #129:* the Plain part is gone (`PlainBase::new`, #125, now rejects more than isize::MAX elements up front with a documented error), and Rust `array + scalar` (#117, `Op2Scalar`) builds no Scalar and works. What remains: Python scalar operands, which still go through `Scalar::new` (jix-py/src/ops/common/operand.rs:194-213).
- Cause: `Scalar::new` and `Plain::new` build their spec through `into_spec` -> `tune`. The padded-shape check (params.rs:379-388) tests an auto block shape that both constructors overwrite with all-ones on the next line.
- Trigger: `y = jix.broadcast(x, (8589934588, 2**31 + 1))`. The element product fits u64, and Broadcast accepts the shape.
- What happens:
  - `y + 1`, `y * 2`, `y == 7` and `jix.maximum(y, 3)` raise "padded to block_shape [1, 49152] has too many items".
  - `y + y` reads back correctly.
  - There are no wrong values and no panic.
  - Compaction re-tunes with the real block shape anyway, so the check in the leaf constructors protects nothing.
- Fix, either of:
  - Skip the block-geometry checks for `plain_read` leaves.
  - Tune these leaves with an all-ones block that is fixed in every dim, then reset the fixed flags (K121's `combine_block_layout` relies on them).

**K185 (low, panic, 32-bit; #107's K153 / K154 fix is incomplete).**
*Narrowed at #129:* #108 fixed the reductions and the 1 GiB read-size compaction; no capacity-overflow panic remains. What remains: compaction to 1 GiB target blocks at the default read size still grows its chunk to two blocks and now fails cleanly with a spurious 'does not fit in memory' InvalidShapeOperation, although a one-block chunk would fit.
- **Cause:** #107 clamps `ReadSize.max` to isize::MAX. But `scale_read_shape` (`util/mod.rs:505-509`) lets dims that Broadcast / Tile weight FULL grow to `2 * max`. Compaction floors `max_chunk` at one target block, so with 1 GiB blocks the chunk doubles to 2 GiB even at the default read size.
- **Effect:**
  - `compact_with` panics in `chunk_buf.reserve` (compact.rs:264, raw.rs:33).
  - `sum` over a long broadcast returns a spurious "read region ... does not fit in memory" Err. The same sum with a 512 MiB read size succeeds.
- **Relation to KNOWN:** this refines K154's open remainder (the cause is the 2x growth) and reopens K153's path.
- **Repro:** `repro_k185.rs` (i686 only).

**K187 (low, resource, 32-bit, Rust API only).**
- **Cause:** since #106 a stepped Slice forwards its inner's ReadTiling, so a stepped Slice over Plain / Scalar / Broadcast is classified ZeroCopy. #107's K156 fallback makes it materialize when its bounding box fails `check_region_size`.
- **Effect:**
  - An outer stepped Slice trusts the flag (slice.rs:161) and pulls the whole box, `(n-1)*step+1` elements.
  - On i686 a 2-element pull allocated 256 KiB in one test and 64 MiB in another; the slowest took 3.6 s.
  - Values are correct, and push reads are unaffected.
  - Before #106, stepped Slices cleared their flags.
- **Fix:** do not classify a stepped Slice as ZeroCopy on 32-bit.
- **Repro:** `repro_k187.rs` uses a tracking allocator. It fails on i686 and passes on x86_64.

**K189 (low, panic, 32-bit).**
- **Cause:** `Owned::read_section` (block.rs:394-395) checks the element count `section.size / size_of::<T>()` against usize, not the byte size against isize::MAX.
- **Effect:** for a file over 2 GiB (a real archive from a 64-bit host, or a sparse file), the doubling `Vec::resize` (block.rs:404) panics with "capacity overflow". By then it has read 1 GiB (block_data) or 1.5 GiB (blocks_loc). Python gets a `PanicException`.
- **Fix:**
  - Reject sections over isize::MAX bytes with the existing "section size ... is too large" error.
  - Grow with `try_reserve`, as `BlockLocation::alloc_table` already does.
- **Repro:** `repro_k189.rs` (i686; ignored on 64-bit).

**K193** (low; Rust on 32-bit, Python on the x86 / armv7 wheels argued; #106 regression).
- **Defect.** A narrowing op over broadcast leaves is now one untiled `read_data`. Examples: a struct field, a map or cast to a smaller type, a comparison. Each leaf's `check_out_buf` checks region * leaf itemsize against isize::MAX (buf.rs:359, broadcast.rs:130). That check runs even for 0-stride pull views, which allocate nothing. The read fails with "read region ... does not fit in memory", although the result is only 32-256 MiB.
- **Evidence.** The same test file passes 4/4 at `a7b0656` on i686.
- **Fix.** Check only memory that is really needed, for example the Broadcast's inner region. Alternatively, tile when nitems * max leaf itemsize > isize::MAX.
- **Repro:** `repros/repro_2026_11_17_scan_106_107_b__f002.rs` (i686).

**K194** (low; Rust API on 32-bit only; #106 meets #107's K156 fallback).
- **Defect.** The stepped Slice's bounding-box check (slice.rs:153-160) runs at the field itemsize. Since #106 the SubDtype is ZeroCopy and pulls that box from its parent at the parent's 16-byte itemsize, so the parent's check fails. A 2-element pull returns InvalidShapeOperation instead of taking the general fallback.
- **Evidence.** The push read of the same view works. There is no 64-bit analogue.
- **Fix.** On 32-bit, do not classify a narrowing SubDtype as ZeroCopy. Or check the box at the largest itemsize in the view chain. K187's suggested fix does not cover this case.
- **Repro:** `repros/repro_2026_11_17_scan_106_107_b__f003.rs` (i686).

**K198** (low; Rust API; #106 regression).
*Narrowed at #129:* #108 fixed the identity Slice / Flip / Roll. What remains is `&dyn StorageBase` (was `&dyn ArrayStorage`), which still keeps Fusable without forwarding the pipeline (the smart-pointer impls in ptr.rs do forward it).
- **Defect.** The identity Slice / Flip / Roll and `impl ArrayStorage for &dyn ArrayStorage` return their inner's spec unchanged, so an element-wise inner stays Fusable. They do not forward `read_as_elementwise_pipeline`, so a parent op takes the default whole-region pull into a temporary (core_trait.rs:113-125), and nothing tiles the read.
- **Evidence.** A 16 MiB region needs a 16 MiB temporary, against 128 KiB through a non-identity view.
- **Fix.** Forward the pipeline in the identity case (preferred), or demote the tiling with `forwarded()` as Any and Transmute do.
- **Repro:** `repros/repro_2026_11_17_scan_106_107_b__f007.rs`.

**K205** (low; needs an archive read with Minimal validation).
A Compact write commits the new block locations and then calls `shrink_data`. Its `to_owned` fails on an out-of-bounds location that Minimal validation let in. The write then returns Err although it was applied; every later write does the same, and the garbage is never reclaimed.
Fix: make the repack best effort, or decide and run it before the commit.

**K209** (low; Rust, unsafe constructor).
`impl Clone for Plain` calls `expect` on `to_plain`, which returns Err when the dense copy exceeds isize::MAX bytes. `PlainBase::new` accepts a `PlainDataOwned` storage with broadcast or overlapping strides, and for such a storage the safe `clone()` panics while `to_plain()` returns Err.
Fix: same root cause as K208. Either forbid overlap for `PlainDataMut` owners (which also closes K208), or document the panic.

**K216** (low; 32-bit only; Rust, and Python from the code).
On 32-bit, `assign_ndarray_ptr_unchecked` checks the size of the whole destination region (`write.rs:111`). It does not need to: a Compact write reads its source chunk by chunk, and a 0-stride source is only one item. So `assign_ndarray`, `assign_ndarray_ptr` and Python's `a[...] = scalar` fast path fail with "does not fit in memory" on a broadcast write into a Compact region over 2 GiB. `assign_array` with the same source succeeds.
Fix: drop the whole-region check, or check only the source's strided span.
Found again by run 2026-12-10-scan-129-3 (F004, repro repro_k216_b.rs).

**K217** (low; Rust only; needs `ArchiveValidation::Minimal`).
`impl Clone for Compact` is `to_owned().expect(..)`. `BlockTable::to_owned` returns Err for a block location outside the data section, and Minimal validation lets such a location in. So `Array::clone` panics, while reads of that block and `clone_compact` return Err. In Python, `__copy__` and pickle raise an error instead.
Fix: carry the bad location over (for example as an out-of-bounds sentinel), or copy the table verbatim when the repack fails. At the very least, document the panic.

**K222** (low, overflow).
- `ArchiveReader::new` (common.rs:123) and `BlockArchiveWriter` (block.rs:164, :214, :218,
  :232, :238) do unchecked `u64` / `as i64` arithmetic on stream positions.
- A std `Cursor` set to position 2^63, an honest sparse device straddling 2^63, or a lying
  Python file-like panics ("attempt to subtract/add with overflow") in debug builds instead of
  returning Err / raising. Release wraps, which is exact for consistent `Seek` impls.
- Also, jix-py sends `SeekFrom::Start(n)` to Python as `n as i64` (archive.rs:398, :515). So even
  an honest file-like at 2^63 - 8 gets a negative seek and raises ValueError.
- Fix: checked arithmetic, and reject positions > i64::MAX.
- Repros: `repros/repro_k222.rs` (2 tests; fail in debug, pass with
  `--release`) and `repros/K222.py`.

**K228** (low, panic). `StorageRwLock::element_type_change` (lock.rs:180-184, new in #127)
unwraps the lock with `self.into_inner()?`, which turns poison into `InternalError`. After a
write whose source panicked (e.g. a panicking `map` closure passed to `assign_array`),
`into_typed::<TypeDyn>()` returns Err and `into_typed_dyn()` ("Infallible sugar") panics,
against into_type.rs:169-188 and core_trait.rs:151-156; the inner storage is dropped either way.
Rust API only (`Array<StorageRwLock<S>>`, `Box<StorageRwLock<S>>`). Fix: take the storage out
with `unwrap_or_else(PoisonError::into_inner)` and carry the poison into the new wrapper (or
clear it). Repro: `repros/repro_k228.rs` (2 tests, both fail).

**K229** (low, memory-safety, latent). compact.rs:986-988 (new in #124) casts a freshly
`alloc`ed pool buffer to `&mut [NewLoc]` before writing any entry, and the `Scalar::read_data`
push fast path (scalar.rs:101-102) makes `&mut [T]` over the `Array::uninit` buffer of
`to_ndarray` or a fresh pool buffer from `Select`. `cast_slice_mut` checks only size and
alignment, so this violates `from_raw_parts_mut`'s "initialized" precondition; no uninitialized
byte is read today, and full coverage of the NewLoc table rests only on a `debug_assert`
(:1120). Reachable from Rust (`set` / `assign_*` on Compact, `Scalar`, `select`) and Python
(`__setitem__` on a mutable compact, `jix.where` with scalars). Fix: `Vec::with_capacity` +
`push` (plus a real count assert) for the table, raw-pointer or `MaybeUninit` writes in Scalar.
Repro: `repros/repro_k229.rs` (3 tests, pass natively and under default
Miri; they are the regression tests for the fix).

**K230** (low, resource). Every successful Compact write calls `BlockTable::shrink_data`
(compact.rs:911), which sums `len()` over the whole `blocks_loc` table (block.rs:438-448), so a
one-element `set` costs O(nblocks) and filling an array element by element is quadratic.
Measured with `block_shape=[16]`: 17.6 us per set at 1024 blocks vs 176 us at 262144 (release),
52.7 vs 1239 us (debug); callgrind puts 98.9% of the set instructions in `shrink_data`; `get`
stays flat. It matters mainly with small user block shapes or arrays near 10^5 blocks. Fix: keep
a running `used_bytes` in `BlockTable<Owned>` (deciding the repack before the commit would also
address K205). Repros: `repros/repro_k230.rs` and `repros/K230.py` (both
fail).

**K231** (low; Rust API only).
- **Cause:** `ScalarKernel::apply_bulk` builds `[self.scalar; N]` on every bulk call, but `Op1Pipeline::MAX_ITEMSIZE` (op1.rs:113) counts only the array element. A u8 array therefore runs 512 lanes on AVX-512.
- **Trigger:** a user impl of a public, unsealed scalar trait for a wide type, e.g. `impl jix::scalar::BitAnd<Table> for u8` with a 2 KiB `Table`, then `a & table`.
- **Effect:** the stack overflows and the process aborts.
  - On the 2 MiB test thread: debug builds from 1 KiB, release builds from 2 KiB.
  - On an 8 MiB thread: 8 KiB aborts in both.
- **Controls:** the same type as an Op2 array operand works, and so does the same scalar against a u64 array.
- **Related:** same family as K72 / K164.
- **Fix:** count the scalar's size in MAX_ITEMSIZE.
- **Repro:** `repros/repro_k231.rs`

**K233** (low; Python).
- **Cause:** `dtype_from_numpy_nested` converts every field entry separately and does not memoize. A NumPy dtype that reuses one sub-dtype object becomes an owned tree with one node per leaf path.
- **Why nothing stops it:** with zero-sized empty-struct fields, the 32-level nesting cap still allows 2^31 paths.
- **Measured (debug build):** depth 20, a 42-entry dtype on a 4-byte array.
  - `jix.asarray` takes 7.3 s and +421 MiB; `numpy()` costs about the same again.
  - Deeper dtypes abort out of memory instead of raising `MemoryError`.
- **Reach:** every Python dtype conversion (asarray, `dtype=`, NumPy operands, unpickling). It needs a deliberately built DAG; `.npy` and `.jix` dtypes are trees.
- **Fix:** cap the total node count with a ValueError, or memoize by descr.
- **Repro:** `repros/K233.py`

**K234** (low; compile time).
- **Cause:** the derive writes a literal `where`, then splices `split_for_impl()`'s where clause, which prints its own `where`.
- **Trigger:** any struct with a where clause, e.g. `#[repr(transparent)] struct W<T>(T) where T: Copy;`, which is the only generic shape the derive supports. It fails with "cannot define duplicate `where` clauses on an item".
- **Workaround:** write the bounds inline.
- **Fix:** splice only the struct's predicates, and add a where-clause newtype to derive_external.rs.
- **Repro (compile-fail):** `repros/repro_k234.rs`

**K235** (low; compile time).
- **Cause:** the generated `let fields_size = ...;` uses call-site spans.
- **Trigger:** a `const`, `static`, or unit/tuple struct named `fields_size` in the user's module. It turns the `let` into a refutable constant pattern (E0005) or a forbidden shadow (E0530), so a valid struct fails to derive.
- **Likelihood:** low, since the item must have a lowercase name that the lints flag.
- **Fix:** inline the sum into the assert, or use `Span::mixed_site()`, and extend the hygiene test.
- **Repro (compile-fail):** `repros/repro_k235.rs`

**K238** (low; public Rust API only). `compute_need_staging` (pipeline.rs:497) stages every non-contiguous input once at least 4 inputs, and at least half of them, are contiguous. A broadcast leaf (inner stride 0) is never contiguous, so `Staging::new` (:528-534) allocates `min(inner_len, 8192) * itemsize` bytes and `fill_from` (:556-559) fills them with copies of the one element, while the dedicated broadcast rule (:506-513) stages only itemsizes <= 32.
Repro: 4 contiguous u8 inputs plus a broadcast `[u8; 16384]` give a largest single allocation of 134217728 B (128 MiB), against 65536 B with 3 contiguous inputs, on every read. Values are correct and there is no UB (`Itemsize` is u16). The alignment rule (:494-496) sizes a misaligned wide broadcast the same way on REQUIRE_ALIGNED targets (argued from the code only).
Fix: exclude 0-stride inputs from the strided rule (`&& inner_strides[i] != 0`), or give every staged 0-stride input the same itemsize cap or a byte budget.

**K241** (low; public Rust API only).
- **Cause:** the lane-count const block computes `prev_power_of_two(S::u8s::LEN / size_of::<K::State>())` (common.rs:872) with no zero guard. `lane_bytes`, at :876, guards the same size with `const_max(.., 1)`. Any program that reads such a reduction is rejected with `error[E0080]: attempt to divide 16_usize by zero`, once per SIMD level (Sse2, Sse4_2, Avx2, Avx512).
- **Fix check:** guarding line 872 alone (`repros/K241_guard.diff`) makes the repro build and pass, including multi-cell, permuted and many-tile var / std checks. So the runtime engine already handles a zero-sized state.
- **Relation to scan-129-7:** that run's reduction-fold-loops hunter raised this division as a design question but did not compile it.

**K152** (low, plausible; free-threaded Python wheels only).
`numpy(out=)` validates `out`'s shape and strides, then re-reads the strides and the data pointer from the live ndarray (array.rs:617, 653). `plain_from_numpy` reads ndim, shape and strides separately. On 3.14t/3.15t, another thread doing `out.shape = ...` concurrently could turn this into an out-of-bounds write or read, or a PanicException. Not run: no free-threaded interpreter was available. Taking a snapshot only narrows the window, because numpy's own metadata setters are racy.
Fix: snapshot shape, strides and pointer once and use the snapshot. Document that such arrays must not be reshaped concurrently.

### Questionable semantics

**K212** (medium; Rust and Python).
`compact_with` inherits the source's read size (`params.rs:348`) before `tune` runs. `tune` raises the read size to at least one block only when the read params are unset, so `jix.compact(np_array)` with a large block keeps the default read size, (128 KiB, 1 MiB) here.
- Lazy reads then decode each block about block_bytes / read_size.max times: 3.2x slower at 4 MiB blocks, 21x at 32 MiB, and about 1000x projected at 1 GiB.
- `compact_ndarray_with`, archive reads and unpickling do apply the floor. So a pickle round trip changes the read size, the `__reduce__` args and, through K150, f32 sums.

Fix: apply the floor to inherited read params too, and have `reduce_array` always store `read_size`.
Found again independently by run 2026-12-10-scan-129-3 (F002; repros repro_k212_b.rs and K212_b.py: 13x slower lazy reads at a 16 MiB block, and compact_ndarray_with and compact_with disagree on f32 sums).

**K64** (low; Rust only).
Partly fixed: #106 removed the todo.md item and a permuted Plain view now stays a view, but a Broadcast or an element-wise pipeline is still materialized (repro_k64).
- `to_ndarray_buf` pull mode bypasses splitting only for `plain_read` storages. Large pulls of broadcast, permute, slice and pipeline views therefore copy the whole region, and a huge broadcast aborts. `read_data(None)` returns an O(1) view for the same region. Values are correct.
- Fix: propagate a "pull is a view" flag, or collapse broadcast dims in the slow path. At least document the behavior.

**K150** (low; Rust and Python).
`tune` derives `read_size` from the host's detected L1d/L2 sizes, and archives do not store it. The reduction driver tiles by `read_size`, which also sets how the float additions are grouped. So the same array, or the same .jix file, sums to f32 values up to 4 ulps apart on hosts with different caches. This was shown with faked sysfs cache sizes under `unshare`. The SIMD lane count is a second source, argued from the code.
Fix: group the float additions independently of the I/O tiling, in fixed chunks keyed by stream position. Otherwise, document that float reductions depend on the host.

**K176** (low, confirmed; Python only, also hits Rust-written files). `dtype_from_numpy` copies numpy's alignment, so a default struct (alignment 1) and the same fields with `align=True` (alignment 4) differ under core `Dtype::eq`. jix-py's `cast_impl` (casting.rs:56) and `promotion_target` (dtype_promote.rs:177) then raise TypeError for cast / concatenate / stack / where, while `.dtype ==` and numpy(`out=`) call them the same. `#[derive(Dtyped)]` picks the aligned layout, so a Rust-written `.jix` cannot be combined with a default numpy dtype of the same fields. Fix: add a "same layout" test in jix-py with a `transmute_elements_dyn` retag, and keep core `eq` (`into_typed` soundness depends on it).

**K179** (low, confirmed; Python only). The #95 shortcut in `where` skips the unselected operand only when the condition is a Python bool, a numpy bool scalar or a 0-d numpy array. A 0-d jix Array, or any array condition, builds core Select, which reads both branches, so an integer error in an element the condition does not select raises ArithmeticError. numpy's guard idiom `where(b != 0, a // b, 0)` therefore always raises, and no docstring says so. Fix: docs first, with the workaround `a // where(b != 0, b, 1)`; optionally treat a 0-d jix bool array as a scalar.

**K181** (low, confirmed; Python only). For a float base the Pow table lists (float, i32) before (float, float), an untyped Python int always passes the Safe check into i32, and dispatch does not fall through on a range error. So `f64_arr ** 2**31` raises "out of bounds for i32" although the result is float either way, while every other op accepts any i64 Python int next to a float array. Fix: send an untyped int exponent outside i32 to the (float, float) slot when the base is a float, or at least document the limit and pin it with a test.

**K183** (low, confirmed; Python only).
- Location: `jix-py/src/array.rs:1320` is the `#[pyo3(signature)]` of `sum`; the write-up cites the `fn` line, 1321. The other methods with the same mismatch:

  | method | line |
  |--------|-----:|
  | `all` | 1266 |
  | `any` | 1277 |
  | `max` | 1287 |
  | `min` | 1297 |
  | `mean` | 1331 |
  | `prod` | 1341 |
  | `std` | 1351 |
  | `var` | 1362 |
  | `squeeze` | 1442 |

- What goes wrong:
  - These methods take jix keywords (`dim`, `keepdim`, `ddof`).
  - For any object that is not an ndarray, NumPy's fromnumeric calls the method of the same name with NumPy keywords, through `_wrapreduction` or, for `mean` / `std` / `var` / `squeeze`, directly. Neither path falls back on a TypeError.
  - So `np.sum(z)` raises a TypeError, even with no axis. The error names a jix method the user never called.
- What still works: functions that go through `_wrapfunc` (`np.argmax`, `np.round`, `np.clip`) or through `asarray` (`np.nanmax`, `np.median`, `np.average`) fall back to `__array__`. So `np.max` fails while `np.nanmax` works.
- Fix options (pick one, then add a `test_array_protocol.py` case for it):
  - Define `__array_function__`.
  - Accept NumPy aliases: `axis`, `keepdims`, and `out` / `dtype` / `where` only at their defaults.
  - At least, document that `np.*` reductions are unsupported.

**K190 (low, questionable-semantics; dates from #55, not a regression).**
*Narrowed at #129:* #108 documented the group reset for `CompactParams::codec` / `level` / `filters`, `compact_with` and `jix.compact`; the behavior is unchanged. What remains is `jix.write_array`, whose params docstring still promises that unset keys are inherited.
- **Cause:** `ArrayParams::codec`, `level` and `filters` each seed the whole `EncoderParams` group from its defaults. `inherit_unset_from_storage` (params.rs:232-233) inherits the group only when it is wholly unset.
- **Effect:**
  - `jix.compact(src, params={"compression_level": 3})` brings byte-shuffle back on a source that had no filters. In the trigger the output got 57x smaller.
  - `filters=` on a level-19 source drops the level to 3, and the output got 39% larger.
  - Data still round-trips.
- **Docs:** the Python `compact` / `write_array` docs and the Rust `compact_with` doc promise per-key inheritance. Only `ArrayParams::codec`'s doc mentions the reset.
- **Decision needed:** either inherit per key, or document the group reset everywhere and pin it with a test.
- **Repros:** `repro_k190.rs` and `K190.py`.

**K195** (low; Python; reported by 2 hunters).
- **Defect.** `slice_unpack` relies on `PySlice_Unpack`, which clamps explicit bounds to `PY_SSIZE_T_MAX`. On a dim of length exactly `sys.maxsize`, the clamped bound equals the length and passes the strict check, so `b[2**100:]` is empty and `b[5:2**100]` selects to the end. This breaks the contract that `test_slice_huge_bounds_raise` pins. On the 32-bit wheels the length is 2**31-1, a plausible lazy broadcast.
- **Fix.** Read `slice.start` / `slice.stop` directly as Python ints.
- **Repro:** `repros/K195.py`.

**K208** (low; Rust, unsafe constructor; latent hazard).
Plain `write_data_fn` wraps the storage's strides in `StridedBuf::from_slice_mut`, whose contract forbids overlap, even when `PlainBase::new` allowed overlapping or 0 strides. It writes last-writer-wins in `NdIterUnordered` order. `as_ndarray_mut` and push `check_out_buf` reject the same strides. Miri is clean today, but any change that relies on the documented `from_slice_mut` contract would turn this into UB.
Fix: reject an overlapping written region in `write.rs`, or forbid overlap in `PlainBase::new`'s Safety section.

**K210** (low; Rust only).
`StorageRwLock::read()` returns InvalidArgument when the current thread already holds the write lock, but `write()` has no such check. A nested write, for example from a `map` closure in a write's source, deadlocks forever with the write lock held, and every other thread then blocks on the array.
Fix: add the same writer-token check to `write()`.

**K211** (low; Rust and Python).
`StorageRwLock::read_data` locks per call, so a tiled or multi-operand lazy view (`a + 0`, `a - a`) takes the lock once per tile and per leaf. One read of such a view can mix data from before and after a concurrent write, and `a - a` can come back non-zero, while `a.numpy()` stays atomic. A busy writer also slows such reads by orders of magnitude (31 ms to 43.7 s).
Fix: none of this is documented. At least document it, or hold the guard for the whole top-level read.

**K213** (low; Python and Rust).
An archive read, and so an unpickle, sets the target block size to the stored block's byte size, clamped to the array. Later compactions scale the dims an op unfixes toward that target. Compacting a broadcast of a small array that was read back then makes one-element blocks: a 25 MB archive instead of 3.4 KB, and about 50x slower compaction. The original and `copy.copy` keep normal blocks, and `compact_ndarray_with` disagrees with `compact_with` the same way. The results are correct.
Fix: in `tune`, keep the cache-derived default target when the caller set none (or set it in `read_body`). Drop the early `tune` in `compact_ndarray_with`.
The pickle part was found again by run 2026-12-10-scan-129-3 (F003, repro K213_b.py), which adds that a `block_size` the user set explicitly is dropped too: `__reduce__` pickles `read_size` and the fixed dims, never the spec's `block_size`.

**K214** (low; Rust and Python).
Three operations read a direct mutable array with one `read_data` call, and so one read lock, per chunk:
- compaction;
- `write_to` of a mutable Plain;
- a write into a Compact target.

std's `RwLock` lets a waiting writer in before each new reader, so a busy writer lands between every chunk. The copy then mixes many writes: 64 distinct values from 64 chunks. `to_ndarray`, `numpy`, `plain`, `copy.copy`, and `write_to` / pickle of a Compact are snapshots. Nothing documents the difference.
Fix: document it next to K211, or hold the variant read guard for the whole operation, as `write_to` of a Compact already does.

**K215** (low; Rust and Python).
The doc of `assign_array(.., None)` says the context gets "the parameters of the array", that is, the target's. The code builds it from the source's read params instead (`write.rs:206`), and that read size sets the size of the Compact target's write chunk. A target whose read size was lowered to limit memory can then get one chunk as large as the whole region:
- Rust: 4 MiB allocated instead of 0.6 MiB.
- Python: peak RSS grows by 71228 KiB instead of 5672 KiB.

The fast path for NumPy values uses the target's read params. The written values are correct.
Fix: use the target's read params, or document that the source's are used.

**K221** (low).
- NumPy always expands a sub-array dtype into trailing dims, so every NumPy value and list
  reaches `cast_safe` as the base dtype and fails the exact-equality check against an inner-shape
  target. `cast_safe` also refuses all scalars for such a target. Examples that fail:
  `m[...] = m.numpy()`, `m[0] = m[0]`, `m[...] = 0` (clean TypeError).
- Only a jix array of the identical dtype is accepted. `plain_from_numpy` already has the
  trailing-dims folding logic (operand.rs:472-507), but only the unpickling path reaches it.
  `jix.asarray(np_arr, dtype=inner_dtype)` has the same gap.
- Repro: `repros/K221.py`.

**K223** (low).
- `check_int_in_bounds` treats F16 as always in bounds, and `check_float_in_bounds` skips ints.
  So `a[0] = 70000` on an f16 mutable array stores inf with no error, while `a[0] = 70000.0`
  raises OverflowError.
- This breaks the `__setitem__` docstring's OverflowError promise (array.rs:942). The same rule
  on the op path is pinned as intended (test_type_promotion.py:531-534), so a fix in `cast_safe`
  alone would keep that behavior.
- Repro: `repros/K223.py`.

**K224** (low).
- `Operand::from_any` extracts every Python int as i64, so `a[0] = 2**63` (up to `2**64 - 1`)
  on a uint64 mutable array raises "out of bounds for int64" before the uint64 range check runs.
- The same `__setitem__` accepts `np.uint64(2**63)`, `np.asarray(2**63)` and `a[0:1] = [2**63]`.
- This is K170's root cause, but K170's rationale (no target dtype) does not apply here: the
  target dtype is fixed. Track it with K170.
- Repro: `repros/K224.py`.

**K225** (low).
- Neither the fast path (`broadcast_strides`) nor the slow path (array.rs:989-1000) strips extra
  leading size-1 dims. The slow path even re-inserts the dropped integer-index dim, so
  `a[1] = np.ones((1, 3))` fails with "broadcast new_shape has 2 dims but array has 3 dims".
- The value is exactly the core write region, and `b[1] + np.ones((1, 3))` is accepted.
- Nothing is written on failure.
- Repro: `repros/K225.py`.

**K226** (low).
- int `floor` / `ceil` / `round`, `clamp()`, identity shape ops (including 1-d `.T` and
  `flatten`), `+a`, `abs(uint)`, `real`, `byteswap(u8)` and `where(True, ..)` return the input
  `PyArray` itself. On a mutable input, `r[...] = v` therefore writes the source. The same op on
  another dtype or shape returns a read-only view: `t = x.T; t[0] = 1` mutates a 1-d `x` but
  raises for a 2-d one.
- This contradicts the `Array.mutable` docstring and the shape ops' "lazy view" return docs.
- The same-dtype `cast` / `asarray` alias is intended and is excluded.
- Repro: `repros/K226.py` (21 cases).

**K227** (low).
- `PyArray` has all binary dunders but no `__iadd__` family. So `a += 1` on a mutable array
  rebinds `a` to a non-mutable lazy view and leaves the storage and all aliases unchanged.
  `def f(x): x += 1` is a silent no-op, and a later `a[i] = v` raises "not mutable".
- The obvious workaround `a[...] = a + 1` is refused by the self-dependency check. Only
  `a[...] += 1` (a NumPy round trip) or `.plain()` works.
- Repro: `repros/K227.py`.

**K232** (low).
- **Cause:** `from_fields` sorts by offset only, and the sort is stable. jix-py's `dtype_from_numpy` sorts the same way.
- **Effect:** a zero-sized field listed after the non-zero field at its offset fails `check_fields` with a false "fields must be given in offset order, and padding ... not supported". The other order is accepted.
- **From Python:** NumPy's own fields-dict form `{'a': ('<i4', 0), 'z': (np.dtype([]), 0)}` is rejected by `jix.asarray`.
- **Impact:** a spurious rejection only, with no wrong values.
- **Fix:** sort by `(offset, itemsize)` in both places.
- **Repros:** `repros/repro_k232.rs`, `repros/K232.py`

**K236** (low).
- **Contract part:**
  - The derive builds DTYPE with `new_struct_borrowed_unchecked` and never checks the 32-level nesting limit. The `Dtyped` Safety text (dtype.rs:1212) requires a dtype that `new_struct` accepts.
  - A 34-level derived struct works in memory and fails only at `write_to`.
  - The limit is not documented anywhere public; the Dtype docs promise "arbitrary nesting".
- **Walk part:**
  - `PartialEq`, `nesting_depth`, `Debug` and `to_proto` visit every field path.
  - When derived or NumPy dtypes share zero-sized sub-dtypes, each `==` / `into_typed` costs 2^k: 0.47 s at k=22 in a debug build.
- **Impact:** no UB.
- **Doc note:** the Safety text also says a zero-sized dtype has no shape, but `new_struct` and `set_shape` accept one.
- **Repros:** `repros/repro_k236.rs`, `repros/K236.py`
The walk part overlaps K233: both cost one step per field path of a dtype DAG (K236.py hits the same conversion cost as K233.py), so one fix (a node cap plus a pointer-equality shortcut in `fields_eq`) covers both. It is the dtype version of K220.

**K237** (low; Python API; `jix.log` and `Array.log`, which forwards to the same function at jix-py/src/array.rs:1838).
- **Cause:** the check `if base <= 0.0 || base == 1.0` rejects the bad range instead of accepting the good one. Both comparisons are false for NaN, so NaN passes. It then takes the generic arm (exp_log.rs:141-147), where `ln_base = NaN` turns every element into NaN, for f16 / f32 / f64 / int inputs alike.
- **Why it counts:** the docstring (:85) and the error message say the base must be "a positive number other than 1". The check was added as a bug fix in #92 (df2f918). It rejects every other base whose `ln` is NaN or 0, such as negative finite bases and `-inf`. NaN is the only such base that gets through.
- **Impact:** small, because `math.log(x, nan)` is also nan and the result is visibly NaN. `base=inf` is a valid positive number, matches `math.log`, and is not part of this finding.
- **Fix:** use `if !(base > 0.0 && base != 1.0)` (or add `base.is_nan() ||`). Also add `float("nan")` to the parameters of `test_log_invalid_base` (jix-py/python/tests/test_exp_log.py:99-102), which today are only `[1.0, 0.0, -0.0, -2.0]`.
- **Repro:** `repros/K237.py`, re-run while writing this report. The controls raise, all 6 NaN-base cases return all-NaN arrays, and the script exits 1.

**K239** (low; Rust and Python API). `Repeat::new` (repeat.rs:67-74) sets `block_shape[dim] = inner_block * repeats` and keeps the dim's fixed flag. `compact()` / `compact_with` / `write_to` inherit fixed dims as they are (params.rs:320-349), and `tune` never rescales an all-fixed shape (params.rs:401, :428). So whenever the source has an explicit or archive-loaded block shape, the compacted blocks are `repeats` times larger, up to 1 GiB.
This contradicts the CompactParams docs (params.rs:211-213, :225) and the sibling ops: Tile, Broadcast and Reshape un-fix a resized dim. The same `repeat(64).compact()` gives [192, 64] blocks in memory but [9216, 64] after a write / read round trip. A one-element read at repeats 256 takes 18-25 ms, against 0.3 ms for tile.
Fix: clear the fixed flag on the repeated dim, as Tile and Broadcast do. The scaled length can stay as a read hint.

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

**K151** (low; Rust tests and CI).
`for_each_simd_level!` silently skips the levels the host lacks. Driver code whose behavior depends on the level runs only at the level `Level::new()` picks: the pipeline lane count, the reduction folds, and the SSE-only fallback in Product's `update_bulk`. CI has one x86_64 leg and no `--cfg disable_dispatch_*` override. `SimdTestValues` pairs only 9 of 81 integer and 26 of 676 float edge pairs. Dumps from native AVX-512 and from AVX2 under valgrind differ only by the documented reassociation of mean.
Fix: report the skipped levels (or fail on request), add CI legs with `disable_dispatch_*`, and pair more edge values.

### Re-running a repro

Each repro asserts the correct behavior, so it fails while its bug is present (unless its header says otherwise), and its control tests pass.

- Rust (`repro_kn.rs`): copy it to `jix/tests/`, run `cargo test --manifest-path jix/Cargo.toml --all-features --test repro_kn -- --nocapture --test-threads=1` from the repo root, then delete the copy (`jix/tests/repro_*.rs` is gitignored). Several tests are `#[ignore]`d, run in a child process, or must be run one at a time with `--exact <test>` because they abort or crash the process (K72, K231, K206); the header of each file says how to run them.
- Compile-fail repros (K234, K235, K241): the same command fails to compile while the bug exists (K234: duplicate `where`; K235: E0530 / E0005; K241: E0080, divide by zero) and compiles and passes once it is fixed. `K241_guard.diff` is the guard the verifier tried; with it, `K241_with_guard_scratch.rs` compiles and passes.
- 32-bit items (K8, K185, K187, K189, K193, K194, K203, K216): the same with `bug-hunt/tools/cargo-i686 test ...` in place of `cargo test` (K189 needs `-- --include-ignored`).
- Miri: `python jix/run_miri.py --all-features --test repro_kn -- --exact <test>` from the repo root, with the repro copied into `jix/tests/`. K111 (`safe_plain_push_out_inside_input_span`), K202 and K240 (`failed_read_leaves_buffer_initialized`) show their UB only under Miri; K201 also fails natively, and Miri names its out-of-bounds access. `Kn_miri.log` is the log of the verifier's Miri run (K202, K208, K240). Miri is slow on these tests: run one test at a time.
- Python (`Kn.py`): after `maturin develop` in `jix-py`, run `.venv/bin/python -I bug-hunt/report/repros/Kn.py` (exit status 1 while the bug exists). K184.py's reverse check (jix 0.0.7 reading a new archive) runs only with `JIX_0_0_7_CLI` set; `repros/K184_oldjix_cli/README.md` says how to build it. K202.py prints correct values natively (the race shows only under Miri).

Repros per ID (original name in its run -> name here):

- K8 (run 2026-10-21-pilot F008): F008.py -> K8.py; repro_2026_10_21_pilot__f008.rs -> repro_k8.rs (ported).
- K64 (run 2026-10-23-batch3 F024): repro_2026_10_23_batch3__f024.rs -> repro_k64.rs (ported).
- K69 (run 2026-10-24-batch4 F004): F004.py -> K69.py; repro_2026_10_24_batch4__f004.rs -> repro_k69.rs (ported).
- K71 (run 2026-10-24-batch4 F006): F006.py -> K71.py; repro_2026_10_24_batch4__f006.rs -> repro_k71.rs.
- K72 (run 2026-10-24-batch4 F007): repro_2026_10_24_batch4__f007.rs -> repro_k72.rs (ported).
- K77 (run 2026-10-24-batch4 F012): repro_2026_10_24_batch4__f012.rs -> repro_k77.rs (ported).
- K108: repro_k108.rs (new).
- K109 (run 2026-10-29-batch6 F001): F001.py -> K109.py.
- K111 (run 2026-10-29-batch6 F003): F003.py -> K111.py; repro_2026_10_29_batch6__f003.rs -> repro_k111.rs (ported).
- K116 (run 2026-10-29-batch6 F008): F008.py -> K116.py; repro_2026_10_29_batch6__f008.rs -> repro_k116.rs.
- K150 (run 2026-10-29-batch6 F042): F042.py -> K150.py; repro_2026_10_29_batch6__f042.rs -> repro_k150.rs (ported).
- K151 (run 2026-10-29-batch6 F043): F043.py -> K151.py.
- K152 (run 2026-10-29-batch6 F044): F044.py -> K152.py.
- K158 (run 2026-11-15-batch7-1 F006): F006.py -> K158.py; repro_2026_11_15_batch7_1__f006.rs -> repro_k158.rs.
- K161 (run 2026-11-15-batch7-2 F002): F002.py -> K161.py; repro_2026_11_15_batch7_2__f002.rs -> repro_k161.rs.
- K176 (run 2026-11-15-batch7-5 F005): F005.py -> K176.py.
- K179 (run 2026-11-15-batch7-5 F008): F008.py -> K179.py.
- K181 (run 2026-11-15-batch7-5 F012): F012.py -> K181.py.
- K183 (run 2026-11-16-batch7-6 F001): F001.py -> K183.py.
- K184 (run 2026-11-16-scan-106-107 F001): F001.py -> K184.py; F001_written_by_jix_0.0.7.jix -> K184_written_by_jix_0.0.7.jix; repro_2026_11_16_scan_106_107__f001.rs -> repro_k184.rs; scratch/f001-old/oldjix-cli -> K184_oldjix_cli/ (source only).
- K185 (run 2026-11-16-scan-106-107 F002): repro_2026_11_16_scan_106_107__f002.rs -> repro_k185.rs.
- K187 (run 2026-11-16-scan-106-107 F004): repro_2026_11_16_scan_106_107__f004.rs -> repro_k187.rs.
- K189 (run 2026-11-16-scan-106-107 F006): repro_2026_11_16_scan_106_107__f006.rs -> repro_k189.rs.
- K190 (run 2026-11-16-scan-106-107 F007): F007.py -> K190.py; repro_2026_11_16_scan_106_107__f007.rs -> repro_k190.rs.
- K193 (run 2026-11-17-scan-106-107-b F002): repro_2026_11_17_scan_106_107_b__f002.rs -> repro_k193.rs.
- K194 (run 2026-11-17-scan-106-107-b F003): repro_2026_11_17_scan_106_107_b__f003.rs -> repro_k194.rs.
- K195 (run 2026-11-17-scan-106-107-b F004): F004.py -> K195.py.
- K198 (run 2026-11-17-scan-106-107-b F007): repro_2026_11_17_scan_106_107_b__f007.rs -> repro_k198.rs.
- K201 (run 2026-12-10-scan-129-1 F001): repro_2026_12_10_scan_129_1__f001.rs -> repro_k201.rs.
- K202 (run 2026-12-10-scan-129-1 F002): F002.py -> K202.py; F002_miri.log -> K202_miri.log; repro_2026_12_10_scan_129_1__f002.rs -> repro_k202.rs.
- K203 (run 2026-12-10-scan-129-1 F003): repro_2026_12_10_scan_129_1__f003.rs -> repro_k203.rs.
- K204 (run 2026-12-10-scan-129-1 F004): repro_2026_12_10_scan_129_1__f004.rs -> repro_k204.rs.
- K205 (run 2026-12-10-scan-129-1 F005): F005.py -> K205.py; repro_2026_12_10_scan_129_1__f005.rs -> repro_k205.rs.
- K206 (run 2026-12-10-scan-129-1 F006): F006.py -> K206.py; repro_2026_12_10_scan_129_1__f006.rs -> repro_k206.rs.
- K207 (run 2026-12-10-scan-129-1 F007): F007.py -> K207.py; repro_2026_12_10_scan_129_1__f007.rs -> repro_k207.rs.
- K208 (run 2026-12-10-scan-129-1 F008): F008_miri.log -> K208_miri.log; repro_2026_12_10_scan_129_1__f008.rs -> repro_k208.rs.
- K209 (run 2026-12-10-scan-129-1 F009): repro_2026_12_10_scan_129_1__f009.rs -> repro_k209.rs.
- K210 (run 2026-12-10-scan-129-1 F010): repro_2026_12_10_scan_129_1__f010.rs -> repro_k210.rs.
- K211 (run 2026-12-10-scan-129-1 F011): F011.py -> K211.py; repro_2026_12_10_scan_129_1__f011.rs -> repro_k211.rs.
- K212 (run 2026-12-10-scan-129-2 F001): F001.py -> K212.py; repro_2026_12_10_scan_129_2__f001.rs -> repro_k212.rs; F002.py -> K212_b.py (run 2026-12-10-scan-129-3); repro_2026_12_10_scan_129_3__f002.rs -> repro_k212_b.rs (run 2026-12-10-scan-129-3).
- K213 (run 2026-12-10-scan-129-2 F002): F002.py -> K213.py; repro_2026_12_10_scan_129_2__f002.rs -> repro_k213.rs; F003.py -> K213_b.py (run 2026-12-10-scan-129-3).
- K214 (run 2026-12-10-scan-129-2 F003): F003.py -> K214.py; repro_2026_12_10_scan_129_2__f003.rs -> repro_k214.rs.
- K215 (run 2026-12-10-scan-129-2 F004): F004.py -> K215.py; repro_2026_12_10_scan_129_2__f004.rs -> repro_k215.rs.
- K216 (run 2026-12-10-scan-129-2 F005): repro_2026_12_10_scan_129_2__f005.rs -> repro_k216.rs; repro_2026_12_10_scan_129_3__f004.rs -> repro_k216_b.rs (run 2026-12-10-scan-129-3).
- K217 (run 2026-12-10-scan-129-2 F006): repro_2026_12_10_scan_129_2__f006.rs -> repro_k217.rs.
- K218 (run 2026-12-10-scan-129-3 F001): F001.py -> K218.py; repro_2026_12_10_scan_129_3__f001.rs -> repro_k218.rs.
- K219 (run 2026-12-11-scan-129-4 F001): F001.py -> K219.py.
- K220 (run 2026-12-11-scan-129-4 F002): F002.py -> K220.py.
- K221 (run 2026-12-11-scan-129-4 F003): F003.py -> K221.py.
- K222 (run 2026-12-11-scan-129-4 F004): F004.py -> K222.py; repro_2026_12_11_scan_129_4__f004.rs -> repro_k222.rs.
- K223 (run 2026-12-11-scan-129-4 F005): F005.py -> K223.py.
- K224 (run 2026-12-11-scan-129-4 F006): F006.py -> K224.py.
- K225 (run 2026-12-11-scan-129-4 F007): F007.py -> K225.py.
- K226 (run 2026-12-11-scan-129-4 F008): F008.py -> K226.py.
- K227 (run 2026-12-11-scan-129-4 F009): F009.py -> K227.py.
- K228 (run 2026-12-11-scan-129-5 F001): repro_2026_12_11_scan_129_5__f001.rs -> repro_k228.rs.
- K229 (run 2026-12-11-scan-129-5 F002): repro_2026_12_11_scan_129_5__f002.rs -> repro_k229.rs.
- K230 (run 2026-12-11-scan-129-5 F003): F003.py -> K230.py; repro_2026_12_11_scan_129_5__f003.rs -> repro_k230.rs.
- K231 (run 2026-12-11-scan-129-6 F001): repro_2026_12_11_scan_129_6__f001.rs -> repro_k231.rs.
- K232 (run 2026-12-11-scan-129-6 F002): F002.py -> K232.py; repro_2026_12_11_scan_129_6__f002.rs -> repro_k232.rs.
- K233 (run 2026-12-11-scan-129-6 F003): F003.py -> K233.py.
- K234 (run 2026-12-11-scan-129-6 F004): repro_2026_12_11_scan_129_6__f004.rs -> repro_k234.rs.
- K235 (run 2026-12-11-scan-129-6 F005): repro_2026_12_11_scan_129_6__f005.rs -> repro_k235.rs.
- K236 (run 2026-12-11-scan-129-6 F006): F006.py -> K236.py; repro_2026_12_11_scan_129_6__f006.rs -> repro_k236.rs.
- K237 (run 2026-12-11-scan-129-7 F001): F001.py -> K237.py.
- K238 (run 2026-12-11-scan-129-8 F001): repro_2026_12_11_scan_129_8__f001.rs -> repro_k238.rs.
- K239 (run 2026-12-11-scan-129-8 F002): F002.py -> K239.py; repro_2026_12_11_scan_129_8__f002.rs -> repro_k239.rs.
- K240 (run 2026-12-11-scan-129-9 F001): F001_miri.log -> K240_miri.log; repro_2026_12_11_scan_129_9__f001.rs -> repro_k240.rs.
- K241 (run 2026-12-11-scan-129-9 F002): F002_guard.diff -> K241_guard.diff; F002_with_guard_scratch.rs -> K241_with_guard_scratch.rs; repro_2026_12_11_scan_129_9__f002.rs -> repro_k241.rs.

## 3. Unverified findings

None. K108 was found by hand, not by a hunter, so no verifier saw it; its repro, written for the first report, reproduces it at `24f9902`.

## 4. Refuted and intended

Not listed: this report keeps only open items. Each run's refuted findings and the hunters' discarded hypotheses were in its own report, which was not kept; the lessons from them are folded into `bug-hunt/context/*.md` ("Intentional behaviors" and the `[RULED OUT in <run>: ...]` tags) and `bug-hunt/README.md`. The 11 findings judged intended stay in `KNOWN.md` as `intended` entries so later runs skip them: K27, K31, K60, K65, K126, K145, K169 (documented in #107), K170, K171, K182, K191. The 2026-12 scans had no refuted or intended findings: all 44 were confirmed, 3 of them as duplicates of earlier findings of the same scans (K212, K213, K216).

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

Totals: 162 hunter runs (60 units once, 36 of them again after #105, 12 over #106 / #107, 54 over #108-#129), 464 agents, about 464M input-token equivalents (the cost table is in `bug-hunt/README.md`). The 2026-12 scans alone: 54 hunter units, 123 agents, about 143M.

What the 2026-12 scans left out: three util units with only trivial changes in #108-#129 did not run (util-memory-arrayvec-bitmap-cache, util-nd-iter-unordered, and util-nd-arr-sequence outside the ranges shape-ops-join read). Their ~80 changed lines were checked by hand at `24f9902`: import and rustfmt changes, `OnceLock` -> `LazyLock` in cpu_cache.rs, a `needs_drop` guard in `ArrayVec::drop`, and `FnMut` -> `FuncMut` in the NdIterUnordered walks. The files #108-#129 deleted (maybe_compact.rs, plain.rs, any.rs, archive/util.rs) were split or removed, and their successors were in run units. dynamic-rust-differential and most concept units (all but concept-mutation-aliasing, concept-threads-send-sync and concept-python-boundary) did not run again.

Differential testing in batch 7 (main after #105), all with 0 mismatches: about 190k random Rust op chains (debug, release, i686 release), 13k shape-op chains per element type, about 1.18G bit-for-bit SIMD-level kernel comparisons in release (SSE2 / SSE4.2 / AVX2 / AVX-512, fearless_simd 1.2.0, x86_64 and i686), 160k composition chains, a 36k-case nd_copy fuzz, about 400k Python degenerate-shape checks and 25k random Python ops against NumPy 2.5.4. The scan of #106 / #107 added, also clean: 3000 random compactions and 12000 random lazy expressions through every read entry, an 800-case Stack / Concatenate differential (x86_64 and i686), a 3000-mix `tune` fuzz and an archive truncation sweep at every length; the second scan added a 9000-chain Python shape-op differential, a 14x14 dtype-pair promotion check against `np.result_type`, push-completeness checks of 17 ops into C / F / strided `out=` and a 6-thread GIL-detach stress test.

The 2026-12 scans added, all clean (no mismatch beyond a listed item): about 3,900 random Python writes over 14 dtypes and 12 target constructions, 8-thread write stress (30k-85k writes per run, no torn snapshot) and about 160k random Python op chains, reductions and mixed-dtype ops against NumPy; a 59,171-check exhaustive getitem / setitem differential and 11 shape ops against NumPy; 20,000 Rust op chains read four ways (sub-read, pull, push into padded destinations, through the cache; x86_64 and i686 debug), 40,000 flip / roll / tile / repeat / permute chains, 20k slices and 20k reshapes against ndarray (x86_64 and i686), 4,000 writes per dtype for 10 dtypes plus 0-d and 5-8-dim writes (x86_64 and i686), and 6,000 strided / permuted / broadcast reduction trials with live `assert_unchecked` checks; bit-exact kernels: about 41k f32 / f64 division pairs and every finite f16 dividend (x86_64 debug and release, i686 release), all f32 and 64M f64 floor / ceil / round values, about 120k SIMD values at AVX-512 and stride-3 SSE2, 4M f32 and 4M f16 `ApproxEq` cases against an f64 reference (3 f32 differences near 1e-38, where `rtol * max` underflows to a subnormal: ordinary float rounding), a Python cast differential over 11x11 dtypes and a shift / bitwise differential (nothing beyond K170).

Never covered, on any run: NEON / aarch64 and armv7 (REQUIRE_ALIGNED) builds, fearless_simd's Fallback level, free-threaded Python, the release Python extension, Python on a 32-bit target, and shapes beyond 2^32 on 64-bit. Multi-threaded Python ran only as stress tests on a GIL build of CPython 3.13 (the GIL-detach sites, mutable-array writes and readers). Miri ran only a few tests per run (it is slow on this code), and the SSE4.2 / AVX2 levels only through the in-tree `simd_bodies_all_levels` tests. Areas only reasoned about: armv7 staging with fully collapsed regions, whether the pipeline's staged `fill_contiguous` branch runs for odd-itemsize elements, and the 32-bit edge cases of the util memory helpers.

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
