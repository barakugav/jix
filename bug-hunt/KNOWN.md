# Known issues

Issues already reported and still open, or deliberately left as-is. Hunters skip these; the dedup
stage drops findings that match one. Add an entry when you triage a finding (open, won't fix,
intended) so later runs do not report it again. When an issue is fixed, re-run its repro, then
remove the entry (or mark it `fixed in <commit/PR>` until the next consolidation): a fixed issue
that comes back is a regression and should be reported again.

IDs are stable and never reused: K1-K183 were assigned by the 2026-10/11 scans, K184-K200 by the
two scans of #106 / #107, K201-K241 by the nine 2026-12 scans of #108-#129, and K242-K284 by the
fix-check runs 2026-12-25-fixcheck-1 / -2 and the scans 2026-12-25-scan-135-1 to -5 at main
e74c976 (#135). The fixed ones were dropped when the scans were consolidated into `report/` (last
at main e74c976, #135, which dropped the 45 items found fixed there: see `report/REPORT.md`
section 7), so the next new entry is K285.

Format: one entry per issue.

```
## K<n>: <one-line title>
- Status: open | fixed in <commit/PR> | wont-fix | intended - <why>
- Location: <file:line>
- Notes: <what exactly is known; which triggers are covered>
```

## K8: i686 Linux: alignment hard-coded to 8 for f64/i64/u64/c128 while the ABI says 4
- Status: open, tracked in todo.md (decided on 2026-12-12); was: open, tracked in todo.md: i686 is a known gap (found in run 2026-10-21-pilot as F008); still open at main 24f9902 (#129)
- Location: jix/src/dtype.rs:1001 (ScalarKind::alignment); jix-py/src/dtype.rs:75-79 (exact (itemsize, alignment) check), :222 (debug assert); jix/src/dtype.rs:652 (new_struct rejection); jix/src/util/nd_copy.rs:117 (debug assert)
- Notes: bug-hunt/report/findings/K8.md; repros: K8.py, repro_k8.rs in bug-hunt/report/repros/.

## K27: Complex division uses num-complex's unscaled textbook formula: NaN/inf/0 or ~1e-5 relative error for finite operands with |divisor| beyond sqrt(MAX) or below sqrt(MIN_POSITIVE)
- Status: intended - textbook division is accepted, like the num-complex one (found in run 2026-10-22-trial2 as F014, medium)
- Location: jix/src/ops/op2.rs:781
- Notes: run 2026-10-22-trial2 F014 (its write-up was not kept: only open items were kept when the scans were consolidated). See K74 (run 2026-10-24-batch4 F009: same formula in the complex mean).

## K31: Python numpy(out=x) never checks that x overlaps a buffer the array reads: &mut [u8] over memory a live &[u8] input covers (UB) and order-dependent wrong values, also without any explicit asarray
- Status: intended - documented in c009869 (#87): out= must not overlap any numpy array in the lazy chain (found in run 2026-10-22-trial2 as F018, medium)
- Location: jix/src/storage/elementwise_pipeline.rs:280
- Notes: run 2026-10-22-trial2 F018 (its write-up was not kept: only open items were kept when the scans were consolidated). See K111 (run 2026-10-29-batch6 F003: element-disjoint views whose spans interleave also alias).

## K60: jix.power(x, 2) / x ** 2 is routed to Square and silently drops the float Overflow report that the jix.power docstring promises (f16/f32/f64)
- Status: intended - x ** 2 on floats is a plain square, without the Pow overflow report (found in run 2026-10-23-batch3 as F019, low)
- Location: jix-py/src/ops/op2.rs:688
- Notes: run 2026-10-23-batch3 F019 (its write-up was not kept: only open items were kept when the scans were consolidated).

## K65: power with a u64 exponent promotes to float64 (integer exponent slots stop at u32)
- Status: intended (run 2026-10-23-batch3 F023; pinned by test_power_promotes_uint64_exponent_to_float64)
- Location: jix/src/ops/op2.rs:1173
- Notes: doc nit - the #81 docstring rewrite dropped the explicit u64-exponent sentence.

## K69: Reshape reads every split/merge reshape (flatten, [N]->[a,b], block-aligned splits) one element at a time, decompressing a whole block per element: 400-5000x slower reads
- Status: open, tracked in todo.md (decided on 2026-12-12); was: open, tracked in todo.md as a performance item, not a bug (found in run 2026-10-24-batch4 as F004, medium); still open at main 24f9902 (#129)
- Location: jix/src/ops/shape_ops/reshape.rs:284-301 (same_logical_stride scan gives up at the first unmatched dim), :341-374 (one inner read per unmatched-dim position)
- Notes: bug-hunt/report/findings/K69.md; repros: K69.py, repro_k69.rs in bug-hunt/report/repros/.

## K71: f64 -> f16 via half::f16::from_f64 (no_std software fallback) still mis-rounds on every shipped target except macOS arm64, about 8x as often as the pre-K28-fix double rounding through f32
- Status: open, tracked in todo.md (decided on 2026-12-12); was: open (found in run 2026-10-24-batch4 as F006, medium); still open at main 24f9902 (#129)
- Location: jix/src/ops/elementwise/cast.rs:54 (f16::from_f64), :578; jix/Cargo.toml half with default-features = false; jix-py/src/ops/common/operand.rs:400-415 (check_float_in_bounds uses the same cast)
- Notes: bug-hunt/report/findings/K71.md; repros: K71.py, repro_k71.rs in bug-hunt/report/repros/. Incomplete K28 fix. The in-tree test is gated to aarch64 and the property oracle calls the same function. Still open at 7ebac4c (#104): jix/src/ops/elementwise/cast.rs:55 still uses f16::from_f64.

## K72: reduce_unordered over wide Dtyped elements overflows a 2 MiB thread stack and aborts: the one-cell reduction fold keeps 16 (strided) / 8 (contiguous) lanes of T whatever the element width
- Status: wont-fix in debug builds - decided on 2026-12-12; release builds were fixed in 691e11b (#91). open; fixed in release builds in 691e11b (#91), debug builds still abort. On on branch bug-fix (2026-12-12) the 'all arms inlined into one frame' theory below was checked and refuted: marking fold_one_cell_impl inline(never) in debug builds does not change the repro; was: fixed in release builds in 691e11b (#91); debug builds still abort (found in run 2026-10-24-batch4 as F007, low); still open at main 24f9902 (#129)
- Location: jix/src/ops/reduction/common.rs:799 (ONE_CELL_LANES = 16), :860-875 (lane choice), :895-960 (fold_one_cell_impl / fold_pairwise keep LANES items and states of T on the stack)
- Notes: bug-hunt/report/findings/K72.md; repros: repro_k72.rs in bug-hunt/report/repros/. The K30 defect in the reduction fold, which the K30 fix did not touch. After #91 the repro passes with --release (652 KiB for both one-cell cases, the multi-cell control 396 KiB), but debug builds now need 7.8 MiB (contiguous) / 8.9 MiB (strided), up from 2.1-5.7 MiB: `dispatch_lanes!` in fold_one_cell_per_simd (reduction.rs:852-860) matches on the const lane count and all ten `#[inline(always)]` arms (1..512 lanes) are probably inlined into one frame, which debug builds do not prune.

## K77: A stepped Slice over a non-plain inner makes one inner read per output position of the stepped dims, decompressing whole blocks each time: step-2 slices read 200-2100x slower than the whole array
- Status: open, tracked in todo.md (decided on 2026-12-12); was: open, tracked in todo.md as a performance item, not a bug (found in run 2026-10-24-batch4 as F012, medium); still open at main 24f9902 (#129)
- Location: jix/src/ops/shape_ops/slice.rs:184-215 (general path: one inner read per stepped output position)
- Notes: bug-hunt/report/findings/K77.md; repros: repro_k77.rs in bug-hunt/report/repros/. Same read-amplification pattern as K69 (F004).

## K108: var/std of finite data whose deviations overflow returns NaN again for 3+ elements (var([1e308, -1e308, 0.0]) = NaN, numpy inf) - the K84 fix partly reverts K67
- Status: open, tracked in todo.md (decided on 2026-12-12); was: open (found while rebasing onto df2f918 (#92)); still open at main 24f9902 (#129)
- Location: jix/src/ops/reduction/variance.rs:126-151 (merge_states: delta = b.mean - a.mean and the m2 cross-term overflow to inf / inf - inf = NaN), :94-102 (update), :153-154 (finalize maps only m2 < 0 to inf, not NaN)
- Notes: #92 maps only `m2 < 0.0` to +inf and keeps a NaN m2 as NaN (the K84 fix). Welford can also reach a NaN m2 from finite input: for [1e308, -1e308, 0.0] the mean becomes -inf after the second item, then `0.0 - (-inf)` and `-inf + inf` make mean and m2 NaN. So `var([1e308, -1e308, 0.0])` and `var([1e308]*40 + [-1e308]*40)` return NaN (two of the six K67 repro tests fail again, the K67 repro of run 2026-10-24-batch4 (not kept; bug-hunt/report/repros/repro_k108.rs is the current repro)), while numpy gives inf; before #92 they gave inf. The sign of m2 cannot tell this from a NaN / inf input (K84), so the fix needs another signal, e.g. a flag in the state for a non-finite input. Still open at 7ebac4c (#104): jix/src/ops/reduction/variance.rs:156 is unchanged.

## K116: Deep type-erased op chains (every Python op result) recurse once per op level on read and on drop: `x = x + 1` in a loop overflows the native stack (Python SIGSEGV from ~2k levels with the debug extension, ~7k in release; drop from ~30-50k)
- Status: open at main e74c976: the fix commit is not on main and jix/src has no depth limit (run 2026-12-25-fixcheck-1); was: fixed on branch bug-fix (2026-12-13): 'Fail an op that makes a lazy chain too deep to read without overflowing the stack' (a depth limit of 8,000 in the spec; debug builds can still overflow below it); was: open, tracked in todo.md (decided on 2026-12-12); was: open, acknowledged in todo.md (#93) (found in run 2026-10-29-batch6 as F008, medium); still open at main 24f9902 (#129)
- Location: jix/src/storage/core_trait.rs:109 (default read_as_elementwise_pipeline pulls read_data); jix/src/storage/any/immutable.rs:87 (StorageAny::read_data forwards, no pipeline override; nested Arc drop); jix/src/ops/into_type.rs:96
- Notes: bug-hunt/report/findings/K116.md; repros: K116.py, repro_k116.rs in bug-hunt/report/repros/.

## K126: jix.log(f16, base) for a valid base near 1 rounds a finite result to +-inf with no Overflow report (no warning, no error under over='raise'); jix.divide on the same quotient and the f16 exp/tan/power kernels do report it
- Status: intended since e6ef7ee (#95): errstate is removed and float errors are never reported (found in run 2026-10-29-batch6 as F018, low)
- Location: jix-py/src/ops/op1.rs:369
- Notes: run 2026-10-29-batch6 F018 (its write-up was not kept: only open items were kept when the scans were consolidated). K107 covered the f16 multiplier overflowing, not the result; K106 fixed the same narrowing for the f16 unary kernels. Re-checked on 6dbeb15: jix.log(f16, base=1.0001) still overflows to inf with no Overflow report.

## K145: Float add/sub/mul/square and sum/prod/mean never report invalid/over, while divide reports the same conditions; under default modes inf/inf raises but inf-inf, 0*inf and sum([inf,-inf]) are silent NaN
- Status: intended since e6ef7ee (#95): errstate is removed and float errors are never reported (found in run 2026-10-29-batch6 as F037, low)
- Location: jix/src/ops/op2.rs:590
- Notes: run 2026-10-29-batch6 F037 (its write-up was not kept: only open items were kept when the scans were consolidated). Answers the batch3 / batch5 question on float Overflow / Invalid reporting.

## K150: Float reductions depend on the host's detected CPU cache sizes (and SIMD level): the same numpy array, or the same .jix file, sums to different f32 values on machines with different L1d/L2
- Status: wont-fix - decided on 2026-12-12; was: open (found in run 2026-10-29-batch6 as F042, low); still open at main 24f9902 (#129)
- Location: jix/src/storage/params.rs:43-51 (ReadSize::default from cpu_cache::cache_sizes, process-global), :492-496 (tune floors it at block_size), :404 (block_size = L1d); jix/src/ops/reduction/common.rs:464 (reduction tiles by context.read_size())
- Notes: bug-hunt/report/findings/K150.md; repros: K150.py, repro_k150.rs in bug-hunt/report/repros/. Answers the pilot's question on host-dependent float results. Re-checked on 6dbeb15: still host-dependent.

## K151: SIMD level coverage: for_each_simd_level! skips the levels the host lacks without saying so, and level-dependent driver code (pipeline lane count, reduction folds, update_bulk fallbacks) runs only at the host's Level::new() level
- Status: wont-fix - decided on 2026-12-12; was: open (found in run 2026-10-29-batch6 as F043, low); still open at main 24f9902 (#129)
- Location: jix/src/util/test_util.rs:1328-1358 (for_each_simd_level!); jix/src/ops/elementwise/pipeline.rs:679-681; jix/src/ops/reduction/common.rs:840-844, 1103, 1121, 1253, 1262
- Notes: bug-hunt/report/findings/K151.md; repros: K151.py in bug-hunt/report/repros/. Test infrastructure only.

## K152: Free-threaded builds: numpy(out=) validates out's shape/strides in one read but writes using a second read (array.rs:617/653), and plain_from_numpy reads ndim, shape and strides separately (operand.rs:424/465/471). A concurrent `.shape=` or `.strides=` becomes an out-of-bounds write or read, or a PanicException.
- Status: wont-fix (2026-12-14): a race on NumPy's own metadata setters. NumPy does not make ndarray thread-safe, its own functions read the shape and strides many times, and it deprecated setting `strides` (2.3) and `shape` (2.5); reading the layout once in jix would only narrow the window, since that one read can still be torn; was: open, plausible (found in run 2026-10-29-batch6 as F044, low); not re-testable at main 24f9902 (#129), see Notes
- Location: jix-py/src/array.rs:257 (check_output_array validates one read), :778-779 (np_arr.strides() re-read), :809-817 (span + data pointer re-read, &mut [u8]), :826-835 (detached write); jix-py/src/ops/common/operand.rs:470-518 (plain_from_numpy reads ndim, shape, strides separately)
- Notes: bug-hunt/report/findings/K152.md; repros: K152.py in bug-hunt/report/repros/. Plausible: argued from the code; needs a free-threaded build. At #129 (re-check 2026-12-10): not testable here (no free-threaded build); by code reading the pattern is unchanged (check_output_array validates one read, numpy() re-reads strides and the data pointer; plain_from_numpy reads ndim / shape / strides separately).

## K158: Every element-wise op deep-copies (Arc::make_mut) the cache-id set it shares with its input, so a left-deep lazy chain of n ops holds about n^2/2 ids: memory grows quadratically with chain depth (~120 MB at 4000 ops, ~740 MB at 10000; `x = x + 1` in a Python loop)
- Status: open, tracked in todo.md (decided on 2026-12-12); was: open (found in run 2026-11-15-batch7-1 as F006, low); still open at main 24f9902 (#129)
- Location: jix/src/storage/params.rs:912-934 (ArraySpecDynamic::add_cache_id, Arc::make_mut at :919/:930), :936-975 (add_cache_ids_from_impl, make_mut at :960)
- Notes: bug-hunt/report/findings/K158.md; repros: K158.py, repro_k158.rs in bug-hunt/report/repros/ (Rust and Python). Regression from #100 (per-node cache-id sets). Shape ops that call with_cache_scope reset the set. K116 bounds the readable depth (~7k ops in release). Re-checked: Rust ratio 15.2 for 4x depth; Python +117 MB vs +9 MB.

## K169: After an integer ArithmeticError, the caller's push destination (numpy(out=), to_buf_slice, to_buf_strided_into) holds a host-dependent mix of results, old bytes and raw reduction states (int mean leaves i64 partial sums read as f64 bits; where() leaves x where cond picks y), and no Errors / Raises section mentions ErrorKind::Arithmetic or the destination's state
- Status: intended - documented in c705a54 (#107): a read that fails leaves the destination buffer unspecified (found in run 2026-11-15-batch7-4 as F004, low)
- Location: jix/src/array/read.rs:556
- Notes: bug-hunt/report/findings/K169.md; repros: K169.py, repro_k169.rs in bug-hunt/report/repros/ (Rust and Python). Every push consumer that fills out in several steps propagates the first Err with `?`: the slow-path piece loop (read.rs:555, cut by host cache sizes, cf. K150), reductions with states in out (reduction/common.rs:479, :563), Select (select.rs:142), Concatenate (concatenate.rs:320). Only the fused pipeline writes the whole region before returning Err (pipeline.rs:310). to_ndarray / numpy() without out are unaffected. No UB. Suggested fix: docs - list Arithmetic in the Errors / Raises sections of the read entry points and state that out is unspecified after any error. The repros assert numpy's full-write behavior, so they stay red after a docs-only fix. Re-checked on x86_64: Rust 3/3 fail (2113536 of 4194304 written; out[..4] as i64 = [96010, 99850, 95990, 99830]; out[..3] = [1, 2, 3]), F004.py checks A/B/C FAIL.

## K170: Python ops reject an untyped Python int in [2**63, 2**64) with OverflowError even next to a uint64 operand (jix.add(u64_arr, 2**63)), where numpy accepts it; jix.asarray(2**63, dtype=np.uint64) accepts the same int since the K96 fix
- Status: intended since dbb99e2 (#85, "Raise OverflowError for a Python int outside int64") (found in run 2026-11-15-batch7-4 as F001, low)
- Location: jix-py/src/ops/common/operand.rs:55
- Notes: no write-up; run 2026-11-15-batch7-4, section 4 of its report (not kept) and the verifier's scratch script (not kept). Pinned by test_python_int_outside_int64_raises (jix-py/python/tests/test_type_promotion.py:520-528), whose docstring states the numpy difference; the error names the value and np.uint64(...) works. Left for the maintainers: the asarray-vs-op inconsistency (both pinned by tests). Do not re-report. The __setitem__ trigger, where a target dtype holds the value, is K224 (2026-12-11-scan-129-4).

## K171: f16 ** x is computed in f32 (f64 for i32 exponents) and rounded to f16, so 7 of 319,445 results near an f16 midpoint come out 1 ulp off (max error 0.500055 ulp); f16 exp / log / sin / cos misround at a similar rate
- Status: intended - "computed in f32, rounded back to f16" is the f16 design (found in run 2026-11-15-batch7-4 as F002, low)
- Location: jix/src/ops/elementwise/arith.rs:380
- Notes: no write-up; run 2026-11-15-batch7-4, section 4 of its report (not kept) and the verifier's scratch script (not kept). Pinned by the property-test oracle at arith.rs:980-987 and test_type_promotion.py:707; numpy 2.x returns the same values. A correctly rounded fix needs a correct f64 -> f16 rounding, which is the open K71. Do not re-report.

## K179: where() reads both branches, so an integer error in an element it does not select raises ArithmeticError, except for some spellings of a 0-d condition (Python bool, numpy bool scalar, 0-d numpy array skip the other branch; a 0-d jix array reads it); numpy's guard idiom where(b != 0, a // b, 0) always raises, and neither is documented
- Status: documented in e8989fa (#132), verified at main e74c976 (run 2026-12-25-fixcheck-2); was: fixed (documented) on branch bug-fix (2026-12-12): 'Document which where() conditions skip reading the unselected operand'; was: open (found in run 2026-11-15-batch7-5 as F008, low); still open at main 24f9902 (#129)
- Location: jix-py/src/ops/elementwise/select.rs:72-79 (Python-scalar condition shortcut skips the other branch; a 0-d jix array does not take it), :17-22 (docstring); jix/src/ops/elementwise/select.rs (Select reads both branches)
- Notes: bug-hunt/report/findings/K179.md; repros: K179.py in bug-hunt/report/repros/. Settles batch 7-4's question (c). Related to K169 (the same eager reads). The scalar shortcut is from #95; core Array::select has no shortcut. rounding_mode trunc / euclid, % and negative integer powers behave the same. Suggested fix: docs first (workaround a // where(b != 0, b, 1)); optionally take the shortcut for a 0-d jix bool array too. Re-checked: F008.py checks A and B FAIL.

## K181: power() with a float base rejects a Python int exponent outside i32 (f64_arr ** 2**31 -> OverflowError "out of bounds for i32") although the result is float either way and the later (float, float) slot holds it; every other op accepts any i64 Python int next to a float array
- Status: open, tracked in todo.md (decided on 2026-12-12); was: open (found in run 2026-11-15-batch7-5 as F012, low); still open at main 24f9902 (#129)
- Location: jix-py/src/ops/elementwise/arith.rs:524-550 (Pow table: first float slot (f64, i32) picked for a Python int); jix-py/src/ops/common/operand.rs:152-162 (Operand::cast -> check_int_in_bounds), :432-458
- Notes: bug-hunt/report/findings/K181.md; repros: K181.py in bug-hunt/report/repros/. The Pow table lists (float, i32) before (float, float), an untyped Python int passes the Safe check into i32, and dispatch_args does not fall through on a range error. The integer-base case (int64_arr ** 2**32 -> "out of bounds for u32") is intended, like the pinned power(int_arr, -1). Suggested fix: send an untyped int exponent outside i32 to (float, float) for a float base, or document and pin the limit. Re-checked: F012.py 5 checks FAIL (2**31, -2**31 - 1, f32 base, np.float64 base, 10**10).

## K182: subtract(bool_arr, python_int) picks int8 (first match in the i8-first bool-subtract table), so b - 200 raises OverflowError instead of using a wider dtype
- Status: intended - follows the deliberate i8-first ordering of dbb99e2 ("Subtract two bools as int8"), with first-match-then-raise for an int that does not fit documented in test_type_promotion.py:430-452 (refuted in run 2026-11-15-batch7-5 as F010, low)
- Location: jix-py/src/ops/elementwise/arith.rs:319
- Notes: no write-up; run 2026-11-15-batch7-5, section 4 of its report (not kept) and the verifier's scratch script (not kept). Pinned by the docstring (arith.rs:316-317) and test_arith.py:665-672. The u8 slot the hunter proposed would silently give b - 1 -> [0, 255]. Do not re-report.

## K183: numpy fromnumeric reductions on a jix.Array (np.sum / prod / max / amax / min / amin / mean / std / var / all / any, and np.squeeze(axis=)) raise "Array.sum() got an unexpected keyword argument 'axis'", while np.argmax / nanmax / median / average / round / cumsum / sort work through __array__
- Status: wont-fix - decided on 2026-12-12 (torch fails the same way); was: open (found in run 2026-11-16-batch7-6 as F001, low); still open at main 24f9902 (#129)
- Location: jix-py/src/array.rs:1609-1610 (sum, signature (dim=None, *, keepdim=false)); same mismatch at all 1555, any 1566, max 1576, min 1586, mean 1620, prod 1630, std 1640, var 1651, squeeze 1731
- Notes: bug-hunt/report/findings/K183.md; repros: K183.py in bug-hunt/report/repros/. numpy calls the same-named method of any non-ndarray with numpy keywords (`_wrapreduction`, `mean`, `std`, `var`, `squeeze` have no TypeError fallback; `_wrapfunc` does), and jix's methods take `(dim=None, *, keepdim=False[, ddof])`; same mismatch at all 1266, any 1277, max 1287, min 1297, mean 1331, prod 1341, std 1351, var 1362, squeeze 1442. Raises even with no axis given, naming a method the user never called. Nothing silently wrong; np.squeeze(z) returns a lazy jix.Array. Not a regression: #94's `__array__` made the sibling functions work, which is what makes the surface inconsistent; jix-py/docs/module.md:14 says the library is NumPy-compatible and no doc or test says np.* reductions are unsupported. np.ptp raises the deliberate `__array_ufunc__ = None` error instead (ufunc reduce on the object). Suggested fix: an `__array_function__` that converts via `__array__`, or numpy keyword aliases on these methods (axis / keepdims, out / dtype / where only at their defaults), or at least documentation; add a test to test_array_protocol.py. Re-checked: F001.py 13 failures (numpy 2.5.4), 5 controls ok; np.reshape / transpose / swapaxes / clip / take / trace also return ndarrays via the `_wrapfunc` fallback.

## K184: #106 reused FileMetadata field 2 of the archive schema (uint64 varint -> Semver message), so archives written by jix 0.0.7 fail to decode on current main (InvalidArchive, worded like corruption) and jix 0.0.7 cannot read new archives; both call themselves 0.0.7
- Status: intended - decided on 2026-12-12: archive compatibility is guaranteed only since 0.1.0; was: open (found in run 2026-11-16-scan-106-107 as F001, medium); still open at main 24f9902 (#129)
- Location: jix/schema/proto/jix/v1/structure.proto:7 (FileMetadata field 2 reused)
- Notes: bug-hunt/report/findings/K184.md; repros: repro_k184.rs, K184.py (fixture K184_written_by_jix_0.0.7.jix; the reverse check needs the K184_oldjix_cli build) in bug-hunt/report/repros/. A #106 regression, unreleased so far, so the fix is free: `reserved 2; reserved "lib_version_semver"; Semver lib_version = 3;` (verified with real 0.0.7 and current binaries). The "(archive written by X, read by Y)" suffix wraps only read_body, so the metadata decode error does not say which version wrote the file.

## K190: Setting one codec key (compression_level, codec or filters) resets the other two to their defaults: documented since #108 for CompactParams, compact_with and jix.compact, but the jix.write_array docstring still promises that unset keys are inherited
- Status: documented in e8989fa (#132), incomplete at main e74c976: see K264 (run 2026-12-25-fixcheck-2); was: documented on branch bug-fix (2026-12-12): 'Document that write_array resets the other codec keys when one is set'; was: open (found in run 2026-11-16-scan-106-107 as F007, low); narrowed at main 24f9902 (#129), see Notes
- Location: jix-py/src/archive.rs:231 (write_array docstring still says 'Unset keys are inherited from the source array' with no exception); behavior: jix/src/storage/params.rs:261-300 (codec / level / filters setters)
- Notes: bug-hunt/report/findings/K190.md; repros: repro_k190.rs, K190.py in bug-hunt/report/repros/. Dates from #55, not a #106 / #107 regression. ArrayParams::codec / level / filters each seed the whole EncoderParams group from defaults, and inherit_unset_from_storage inherits the group only when wholly unset; only ArrayParams::codec's doc mentions the reset. Data still round-trips. Decision needed: inherit per key, or document the group reset everywhere and pin it with a test. At #129 (re-check 2026-12-10): behavior unchanged; #108 documented the group reset at CompactParams::codec / level / filters (params.rs:261, 276, 294), Array::compact_with (array/compact.rs:62-64) and jix.compact (jix-py/src/array.rs:1958-1961). Only jix.write_array's docstring (jix-py/src/archive.rs:231) still promises inheritance; the repros assert inheritance and still fail.

## K191: 64-bit: for an empty region whose non-zero extents exceed isize::MAX bytes, the push read entries (to_buf_slice, to_buf_strided_into) return Ok while the pull and ndarray entries (to_buf_strided, to_ndarray_sub) return InvalidShapeOperation
- Status: intended - each entry's error docs state this split (the push entries list the size error only on a 32-bit target), #107 made it deliberately ('Bound the region size of pull reads on every target'), and an empty push touches no memory (judged intended in run 2026-11-16-scan-106-107 as F008, low)
- Location: jix/src/array/read.rs:293
- Notes: run 2026-11-16-scan-106-107 F008 (its write-up and repro were not kept: only open items are kept in bug-hunt/report/). The trigger needs more than 8 EiB of extents; the in-tree test read_entries_agree_on_an_empty_region_with_huge_extents is the 32-bit K157 test, not a cross-target contract. Do not re-report.

## K193: 32-bit: since #106 a ZeroCopy / Fusable / SinglePass read is not tiled, so a narrowing op over broadcast leaves (a struct field, a map or cast to a smaller type, a comparison) fails with a spurious 'does not fit in memory' Err: each leaf checks the whole region at its own wider itemsize
- Status: wont-fix - decided on 2026-12-12: failing there is acceptable; was: open (found in run 2026-11-17-scan-106-107-b as F002, low); still open at main 24f9902 (#129)
- Location: jix/src/array/read.rs:468-473 (ZeroCopy / Fusable / SinglePass reads skip tiling), jix/src/storage/buf.rs:381 (check_out_buf runs check_region_size at the leaf itemsize in pull mode too), jix/src/ops/shape_ops/broadcast.rs:133
- Notes: bug-hunt/report/findings/K193.md; repros in bug-hunt/report/repros/: repro_k193.rs (i686). A #106 regression, confirmed against a build of a7b0656 (4/4 pass there). Same family as K185 / K187: check_out_buf (buf.rs:359, broadcast.rs:130) checks region * leaf itemsize even for 0-stride pull views that allocate nothing. Fix: check only memory that is really allocated, or tile when nitems * max leaf itemsize > isize::MAX (one fix may also cover K194).

## K205: Compact write returns Err after it was committed when the post-commit repack (shrink_data -> to_owned) fails on an out-of-bounds block location, and every later write then does the same (applied, but Err)
- Status: open, a TODO in the code since e8989fa (#132), verified at main e74c976 (run 2026-12-25-fixcheck-1); was: open, a TODO in the code on branch bug-fix (2026-12-12): 'Add a TODO on a Compact write that fails after it was applied'; was: open (found in run 2026-12-10-scan-129-1 as F005, low)
- Location: jix/src/storage/compact.rs:911 (shrink_data after the commit at :1125-1127); jix/src/storage/block.rs:438-448, :233
- Notes: bug-hunt/report/findings/K205.md; repros in bug-hunt/report/repros/: K205.py, repro_k205.rs. Needs an archive read with ArchiveValidation::Minimal (Python validation="minimal", mutable=True); Strict rejects the location. Breaks the "a failed write changes nothing" contract; the garbage is never reclaimed. No wrong data. Fix: repack before the commit, or make a failed repack non-fatal.

## K210: StorageRwLock::write() has no same-thread check, so a write issued while the same thread already writes the array deadlocks, where the same nested read returns InvalidArgument
- Status: wont-fix, documented in e8989fa (#132), verified at main e74c976 (run 2026-12-25-fixcheck-1); was: wont-fix, documented on branch bug-fix (2026-12-14): 'Document that locking a mutable array again from the thread mutating it may deadlock, like std's RwLock' (the same-thread read check is dropped too); was: open (found in run 2026-12-10-scan-129-1 as F010, low)
- Location: jix/src/storage/lock.rs:87-112 (blocking self.storage.write() at :110; read() checks at :63-71)
- Notes: bug-hunt/report/findings/K210.md; repros in bug-hunt/report/repros/: repro_k210.rs. Public Rust API (a map closure or any code run inside a write's source read). Not from Python (__setitem__ rejects values that depend on the target); the Python write() callback case is K207.

## K217: Clone of a Compact read with ArchiveValidation::Minimal panics ("Failed to clone Compact storage") when a block location is out of the data bounds, while reads of that block and clone_compact return Err
- Status: wont-fix, documented in e8989fa (#132), verified at main e74c976; the doc misses a case: see K253 (run 2026-12-25-fixcheck-1); was: wont-fix, documented on branch bug-fix (2026-12-12): 'Document that cloning a corrupt archive read with Minimal validation may panic'; was: open (found in run 2026-12-10-scan-129-2 as F006, low)
- Location: jix/src/storage/compact.rs:615-619 (expect on to_owned); jix/src/storage/block.rs:257-261 (same expect in Clone for BlockTable<Owned>), :226-249
- Notes: bug-hunt/report/findings/K217.md; repros in bug-hunt/report/repros/: repro_k217.rs. Public Rust API only; Python copy / deepcopy / pickle use clone_compact / write_to and raise. The Compact counterpart of K209; same to_owned as K206 and same bad location as K205. Was a suspicion in bug-hunt/context/storage-compact.md.

## K224: a[i] = 2**63 on a uint64 mutable array raises "out of bounds for int64" although the value fits the dtype
- Status: wont-fix - decided on 2026-12-12; was: open (found in run 2026-12-11-scan-129-4 as F006, low)
- Location: jix-py/src/ops/common/operand.rs:53-57; jix-py/src/array.rs:942, :965-967; jix-py/src/ops/elementwise/casting.rs:148-169
- Notes: bug-hunt/report/findings/K224.md; repros in bug-hunt/report/repros/: K224.py. The K170 root cause (untyped Python ints are extracted as i64) at a new trigger: K170 is intended for ops, where promotion chooses the result dtype, but __setitem__ has a target dtype that holds the value, and its docstring promises a value-based check.

## K225: __setitem__ rejects a value with more dims than the written region even when the extra dims are leading 1s (a[1] = np.ones((1, 3)) on a (2, 3) array), with a RuntimeError naming dim counts the user never wrote
- Status: intended - decided on 2026-12-12: not a bug; was: open (found in run 2026-12-11-scan-129-4 as F007, low)
- Location: jix-py/src/array.rs:989 (related :990-1000); jix-py/src/ops/common/broadcast.rs:121
- Notes: bug-hunt/report/findings/K225.md; repros in bug-hunt/report/repros/: K225.py. Python only. numpy accepts it, and jix's own binary-op broadcasting accepts the shapes. The array is unchanged after the error.

## K228: into_typed::<TypeDyn>() fails and into_typed_dyn() panics on an Array<StorageRwLock<S>> whose lock a panicking write poisoned, though both are documented as always succeeding
- Status: wont-fix - decided on 2026-12-12: acceptable; was: open (found in run 2026-12-11-scan-129-5 as F001, low)
- Location: jix/src/storage/lock.rs:180-184 (element_type_change unwraps the lock with into_inner()?); jix/src/ops/into_type.rs:169-189; jix/src/storage/core_trait.rs:151-156
- Notes: bug-hunt/report/findings/K228.md; repros in bug-hunt/report/repros/: repro_k228.rs. Rust API only: Array<Arc<StorageRwLock<S>>> re-tags through the IntoType wrapper (never locks) and jix-py re-tags through StorageAny. The inner storage is dropped either way. Fix: take the storage with unwrap_or_else(PoisonError::into_inner) and carry (or clear) the poison, or document the InternalError. Whether a poison should outlive a write that left the data intact is an open question.

## K230: Every Compact write sums all block locations in shrink_data, so a one-element set or a small assign costs O(nblocks) and filling an array element by element is quadratic
- Status: open, a TODO in the code since e8989fa (#132), verified at main e74c976 (run 2026-12-25-fixcheck-1); was: open, a TODO in the code on branch bug-fix (2026-12-12): 'Add a TODO on the O(nblocks) cost of every Compact write'; was: open (found in run 2026-12-11-scan-129-5 as F003, low)
- Location: jix/src/storage/block.rs:438-448 (the blocks_loc sum at :439-443), called after every successful write at jix/src/storage/compact.rs:911
- Notes: bug-hunt/report/findings/K230.md; repros in bug-hunt/report/repros/: K230.py, repro_k230.rs. Performance only. With block_shape=[16]: 17.6 us per set at 1024 blocks vs 176 us at 262144 (release); get stays flat. Matters mainly with small user block shapes or arrays near 10^5 blocks. Same call site as K205, different defect. Fix: keep a running used-bytes count in BlockTable<Owned> (deciding the repack before the commit would also address K205). A per-write fixed cost of about 20 us (vs 0.3 us per get) was noticed but not profiled.

## K242: #134 regression: a read holds the read locks of every mutable array in its tree, taken in DFS order with no global order (and assign_array holds the source locks while it waits for the target write lock), so `a + b` / `b + a` readers or `a[...] = b` plus plain writers deadlock
- Status: open (found in run 2026-12-25-fixcheck-1 as F001, medium)
- Location: jix/src/storage/lock.rs:416
- Notes: bug-hunt/report/findings/K242.md; repros in bug-hunt/report/repros/: K242.py, repro_k242.rs. Regression of #134, the fix of K211 / K214; all 4 Rust tests deadlock at HEAD and pass on the pre-#134 tree (8924410). Related: K211, K214.

## K243: K209 fix incomplete: Clone of an empty owned Plain (from the safe Array::plain_ndarray) panics when its non-zero dims times the itemsize exceed isize::MAX bytes
- Status: open (found in run 2026-12-25-fixcheck-1 as F002, medium)
- Location: jix/src/storage/plain/methods.rs:573
- Notes: bug-hunt/report/findings/K243.md; repros in bug-hunt/report/repros/: repro_k243.rs. The K209 fix (reject overlapping strides) does not make to_plain infallible: PlainBase::new caps elements, to_plain caps bytes, a 0 dim counted as 1 by both. On i686 (0, 1 << 30) triggers it. Rust API only. Related: K209.

## K244: Since #134, user code run during a read (map closures, the Write sink of write_to / Python write() of write_array on a non-compact source) runs under the read locks, so writing the array from it, or reading it while a writer is queued, hangs (finished before #134; undocumented)
- Status: open (found in run 2026-12-25-fixcheck-1 as F003, low)
- Location: jix/src/array/compact.rs:183
- Notes: bug-hunt/report/findings/K244.md; repros in bug-hunt/report/repros/: K244.py, repro_k244.rs. Regression of #134 (K211 / K214 fix): finished before #134. Undocumented. Related: K211, K214.

## K245: K207 residual is wider than its status and undocumented: a write() of write_array / write_to that only READS the array hangs behind a queued writer; since #134 this also reaches lazy views, mutable Plain and every mutable array in the written tree
- Status: open (found in run 2026-12-25-fixcheck-1 as F004, low)
- Location: jix-py/src/archive.rs:258
- Notes: bug-hunt/report/findings/K245.md; repros in bug-hunt/report/repros/: K245.py, repro_k245.rs. Residual of the K207 fix; KNOWN said 'documented' but no user-facing doc mentions it. #134 widened it to lazy views, mutable Plain sources and every mutable array in the written tree. Related: K207.

## K246: K111 fix incomplete (doc only): compact_ndarray_ptr's Safety still requires the whole strided span (gaps included), while plain_ndarray_ptr, which it calls, requires only the elements
- Status: open (found in run 2026-12-25-fixcheck-1 as F005, low)
- Location: jix/src/array/construct.rs:127
- Notes: bug-hunt/report/findings/K246.md; repros in bug-hunt/report/repros/: repro_k246.rs. Doc only (K111 fix, #133): stricter than needed, no UB; a Miri Tree Borrows run of the gap-writer case passes. Related: K111.

## K247: K231 fix limits the scalar splat per op, not per pipeline: in debug builds 3 chained scalar ops with a 256 B scalar overflow a 2 MiB thread and abort
- Status: open (found in run 2026-12-25-fixcheck-1 as F006, low)
- Location: jix/src/ops/elementwise/op2_scalar.rs:86
- Notes: bug-hunt/report/findings/K247.md; repros in bug-hunt/report/repros/: repro_k247.rs. K231 fix (#132) caps the scalar's own size at 256 B, not N * size; release builds are fine. Needs a user trait impl for a wide type. Related: K231.

## K248: K194 fix incomplete: on 32-bit a SubDtype stays ZeroCopy but materializes the whole region, so a stepped Slice over it pulls its bounding box: 128 MiB for 2 elements at step 2^27, up to 2 GiB - 1 B (and an abort) at larger steps
- Status: open (found in run 2026-12-25-fixcheck-1 as F007, low)
- Location: jix/src/ops/sub_dtype.rs:78
- Notes: bug-hunt/report/findings/K248.md; repros in bug-hunt/report/repros/: repro_k248.rs. 32-bit only. K194 fix (#132) removed the spurious error but not the ZeroCopy classification the write-up names as root cause. Related: K194.

## K249: SubDtype's K218 tiling threshold `8 * read_size.nitems(inner_itemsize).1` overflows u64 for a 1-byte parent and a read size max >= 2^61: debug panics, release with a max near 2^61 recurses forever and aborts
- Status: open (found in run 2026-12-25-fixcheck-1 as F008, medium)
- Location: jix/src/ops/sub_dtype.rs:124
- Notes: bug-hunt/report/findings/K249.md; repros in bug-hunt/report/repros/: K249.py, repro_k249.rs. Regression of the K218 fix (#132). ReadSize::new clamps max only to 2^62 - 1. Related: K218.

## K250: K227 fix gap: the in-place-operator TypeError recommends `a[...] = a op b`, but __setitem__ always rejects that statement with ValueError
- Status: open (found in run 2026-12-25-fixcheck-1 as F009, low)
- Location: jix-py/src/array.rs:2354
- Notes: bug-hunt/report/findings/K250.md; repros in bug-hunt/report/repros/: K250.py. Gap in the K227 fix (#132). Related: K227.

## K251: K213 fix regression: compact_ndarray_with lost tune's one-block read-size floor, but compact_ndarray_ptr ("same as compact_ndarray_with") and compact_fn_with keep it, so the same data and params give different read sizes, f32 sums and lazy-read speed
- Status: open (found in run 2026-12-25-fixcheck-1 as F010, low)
- Location: jix/src/array/construct.rs:107
- Notes: bug-hunt/report/findings/K251.md; repros in bug-hunt/report/repros/: repro_k251.rs. Regression of the K213 fix (#132): only compact_ndarray_with dropped its early tune. Related: K213.

## K252: K222 fix gap: write_to only checks that the block data starts at or before i64::MAX, so it writes archives that read_from rejects; read_from also rejects an explicit-len archive far below i64::MAX when the stream has a byte past i64::MAX
- Status: open (found in run 2026-12-25-fixcheck-1 as F011, low)
- Location: jix/src/archive/block.rs:179
- Notes: bug-hunt/report/findings/K252.md; repros in bug-hunt/report/repros/: K252.py, repro_k252.rs. Gap in the K222 fix (#132). Related: K222.

## K253: K217's # Panics doc on Clone for Compact is incomplete: Clone also panics when to_owned's new try_reserve_exact fails, e.g. on a Minimal archive with overlapping in-bounds block locations
- Status: open (found in run 2026-12-25-fixcheck-1 as F012, low)
- Location: jix/src/storage/compact/construct.rs:313
- Notes: bug-hunt/report/findings/K253.md; repros in bug-hunt/report/repros/: repro_k253.rs. K217's Panics doc (#132) covers only out-of-bounds locations. Related: K217.

## K254: K238 fix incomplete: on REQUIRE_ALIGNED targets the alignment staging rule still fills 8192 copies of a misaligned wide broadcast (up to 512 MiB per operand per read); a 1-leaf map is enough
- Status: open (found in run 2026-12-25-fixcheck-1 as F013, low)
- Location: jix/src/ops/elementwise/pipeline.rs:488
- Notes: bug-hunt/report/findings/K254.md; repros in bug-hunt/report/repros/: repro_k254.rs. REQUIRE_ALIGNED targets only (armv7); reproduced in a scratch crate with REQUIRE_ALIGNED forced true. The K238 fix (#132) covers the strided rule, not the alignment rule. Related: K238.

## K255: #131 changed what a filter after a ByteShuffle / BitShuffle works on, with no archive format change: jix 0.1.0 / 0.1.1 archives with a multi-filter chain now read back as wrong values with Ok, and 8-dim ones fail to load
- Status: open (found in run 2026-12-25-fixcheck-2 as F001, high)
- Location: jix/src/codec/filter.rs:180
- Notes: bug-hunt/report/findings/K255.md; repros in bug-hunt/report/repros/: K255.py, repro_k255.rs. Regression of #131 (2efb80e): compute_filters_input_layout gives a filter after a non-last ByteShuffle or a BitShuffle a u8 layout; no archive version gate, main still reports 0.1.1. The default [ByteShuffle] chain is unaffected. Breaks the compatibility guarantee of lib.rs:365-367. Related: K184.

## K256: Shape ops reset only the Delta / DimPermute filters, but a non-last ByteShuffle also needs a block of fewer than 8 dims, so compact() / write_to of a valid 8-dim view of a 7-dim [ByteShuffle, BitShuffle] array fails with InvalidArgument
- Status: open (found in run 2026-12-25-fixcheck-2 as F002, low)
- Location: jix/src/codec/mod.rs:120
- Notes: bug-hunt/report/findings/K256.md; repros in bug-hunt/report/repros/: K256.py, repro_k256.rs. New in #131: the same pipeline worked before #131; the view itself reads correctly. Wider trigger (k non-last ByteShuffles fail from n + k - 1 = 8 dims): K278.

## K257: An archive whose filter chain does not fit its block shape (Delta dim >= ndim, DimPermute of the wrong rank, a filter after a ByteShuffle of an 8-dim block) fails with ErrorKind::InvalidArgument, not InvalidArchive
- Status: open (found in run 2026-12-25-fixcheck-2 as F003, low)
- Location: jix/src/codec/filter.rs:199
- Notes: bug-hunt/report/findings/K257.md; repros in bug-hunt/report/repros/: repro_k257.rs. New in #131 (Delta / DimPermute / byte-plane checks run on archive filters with InvalidArgument).

## K258: Delta checks only src.len() == dst.len(), not the length against its layout: a mismatched buffer makes decode return with dst bytes never written (all of them when shorter than one chunk), unlike dim_permute's release assert (latent, crate-internal)
- Status: open (found in run 2026-12-25-fixcheck-2 as F004, low)
- Location: jix/src/codec/delta.rs:132
- Notes: bug-hunt/report/findings/K258.md; repros in bug-hunt/report/repros/: K258_internal.rs. Latent, crate-internal (#131 / #135): no public path breaks the precondition today; for in-memory tables it rests on a debug_assert (construct.rs:236-240). Same class as K240 (Ok over uninitialized pool memory).

## K259: K211 fix gap: a read nested in another read on the same Context skips its own lock scope, so a mutable array outside the outer tree is locked once per read_data call and the nested read (or nested assign_array copy) is torn by a concurrent write
- Status: open (found in run 2026-12-25-fixcheck-2 as F005, low)
- Location: jix/src/storage/lock.rs:379
- Notes: bug-hunt/report/findings/K259.md; repros in bug-hunt/report/repros/: repro_k259.rs. Gap in the #134 lock scope (needs_lock_scope skips when the context's lock map is non-empty). Memory-safe, Rust only (jix-py never passes a Context). Related: K211.

## K260: NumPy struct field titles are accepted and silently dropped: asarray(x) / compact(x) / compact(x, dtype=T) return an untitled dtype != T, while asarray(x, dtype=T) keeps T (K219 fix gap)
- Status: open (found in run 2026-12-25-fixcheck-2 as F006, low)
- Location: jix-py/src/dtype.rs:198
- Notes: bug-hunt/report/findings/K260.md; repros in bug-hunt/report/repros/: K260.py. Values are not corrupted; the dtype is not preserved. Related: K219.

## K261: #[derive(Dtyped)] writes the primitive usize as a bare name at the call site, so a user type named usize in scope makes a valid named-field struct fail to compile (a K235 sibling the K235 fix did not cover)
- Status: open (found in run 2026-12-25-fixcheck-2 as F007, low)
- Location: jix-macros/src/lib.rs:147
- Notes: bug-hunt/report/findings/K261.md; repros in bug-hunt/report/repros/: repro_k261.rs. Same class as K235, whose fix removed only the fields_size binding; fix is ::core::primitive::usize. The repro does not compile while the bug exists, so never leave it in jix/tests. Related: K235.

## K262: K195 fix incomplete on 32-bit: slice bounds in [2**31, 2**63) are still accepted (clamped to the end) on a dim of length sys.maxsize = 2**31 - 1
- Status: open (found in run 2026-12-25-fixcheck-2 as F008, low)
- Location: jix-py/src/util.rs:48
- Notes: bug-hunt/report/findings/K262.md; repros in bug-hunt/report/repros/: K262.py. 32-bit wheels only; argued from code (no 32-bit Python available). Related: K195.

## K263: K221 fix incomplete: __setitem__ of an inner-shape dtype array rejects any NumPy value with more than 8 dims, so m[...] = m.numpy() fails when outer + inner ndim > 8
- Status: open (found in run 2026-12-25-fixcheck-2 as F009, low)
- Location: jix-py/src/array.rs:967
- Notes: bug-hunt/report/findings/K263.md; repros in bug-hunt/report/repros/: K263.py. Clean ValueError, array unchanged. Related: K221.

## K264: K190 doc fix incomplete: write_array's docstring leaves split_byte_planes out of the codec keys that reset each other
- Status: open (found in run 2026-12-25-fixcheck-2 as F010, low)
- Location: jix-py/src/archive.rs:226
- Notes: bug-hunt/report/findings/K264.md; repros in bug-hunt/report/repros/: K264.py. #131 had added split_byte_planes to the group before the K190 doc fix in #132. Related: K190.

## K265: 32-bit: tune accepts 1 GiB blocks on every target, but compacting into one holds four ~1 GiB buffers, so the process aborts on allocation failure instead of returning Err; the K185 1-GiB-block repro can therefore never pass
- Status: open (found in run 2026-12-25-fixcheck-2 as F011, low)
- Location: jix/src/array/compact.rs:253
- Notes: bug-hunt/report/findings/K265.md; repros in bug-hunt/report/repros/: repro_k265.rs. 32-bit only. Not a K185 gap: the K185 chunk cap is correct; it is why the K185 1-GiB-block repro still aborts. The Compact write path has the same layout (argued from code). Related: K185.

## K266: Delta decode for lags of 16 bytes or less relies on swizzle index 0x80 giving zero, which fearless_simd leaves to the platform, and only a denylist of levels (emulates_swizzles) guards it (latent: unreachable with fearless_simd 1.4.0)
- Status: open (found in run 2026-12-25-fixcheck-2 as F012, low)
- Location: jix/src/codec/delta.rs:322
- Notes: bug-hunt/report/findings/K266.md; repros in bug-hunt/report/repros/: K266_internal.rs. Latent: every fearless_simd 1.4.0 level is correct; jix requires fearless_simd = "1.4" with no committed lock, and Level is non_exhaustive. A copy using swizzle_dyn_precise passes on every level.

## K267: K221 sibling gap: __setitem__ of an inner-shape dtype array refuses a jix Array value of the base dtype (even a 0-d one), while the same data as NumPy or a Python scalar is accepted
- Status: open (found in run 2026-12-25-fixcheck-2 as F013, low)
- Location: jix-py/src/array.rs:960
- Notes: bug-hunt/report/findings/K267.md; repros in bug-hunt/report/repros/: K267.py. The docstring promises anything jix.asarray() accepts; the error prints the Rust Debug form of the dtype. Related: K221.

## K268: #134 regression: LockScope::drop releases the held read guards in hash order, so with a StorageRwLock nested by value in another the outer guard can be released first, and a writer then holds a protected &mut over the inner lock while the reader still unlocks it (UB under Tree Borrows, Miri)
- Status: open (found in run 2026-12-25-scan-135-1 as F001, medium)
- Location: jix/src/storage/lock.rs:332
- Notes: bug-hunt/report/findings/K268.md; repros in bug-hunt/report/repros/: K268_miri.log, repro_k268.rs. Regression of #134 (c42b5a3): before it guards were released LIFO. Shows only under Miri with Tree Borrows (MIRIFLAGS=-Zmiri-preemption-rate=1; keep it the only test in its file, lock ids come from a process-wide counter); only std RwLock's own atomics collide, StorageMut is sealed so no user code runs under the &mut, Rust only. Fix: release inner before outer (reverse acquisition order). Related: K242.

## K269: #134 lock scope read-locks every mutable array in the read's tree, even ones the region never reads. A single-element read of a stack/concatenate of N mutable arrays costs O(N), a poisoned untouched array fails the read, and the read waits for writers of untouched arrays
- Status: open (found in run 2026-12-25-scan-135-1 as F002, low)
- Location: jix/src/storage/lock.rs:416
- Notes: bug-hunt/report/findings/K269.md; repros in bug-hunt/report/repros/: K269.py, repro_k269.rs. Regression of #134 (c42b5a3): before it only the leaves a region reached were locked; the repro passes on the pre-#134 tree (8924410). Lowered from medium at verification, following K230. Related: K242, K230.

## K270: BlockTable::to_owned reserves the location-table copy with an infallible Vec::with_capacity right after the fallible data reservation, so clone_compact / Python copy.copy / deepcopy of an mmapped array abort the process (SIGABRT) when the memory left fits the data copy but not the table, where write_to / pickle return Err
- Status: open (found in run 2026-12-25-scan-135-1 as F003, low)
- Location: jix/src/storage/compact/construct.rs:98
- Notes: bug-hunt/report/findings/K270.md; repros in bug-hunt/report/repros/: K270.py, repro_k270.rs. Incomplete K206 fix (#132): only the data reservation in BlockTable::to_owned became fallible, not the table reservation on the next line. The Rust repro aborts the process while the bug exists (a global allocator refuses large single allocations). Related: K206.

## K271: A write pointer from data_ptr_mut() on a pool-backed StridedBuf is frozen by any later data_ptr() under Tree Borrows; the same code on a borrowed StridedBuf is fine
- Status: open (found in run 2026-12-25-scan-135-1 as F004, low)
- Location: jix/src/storage/buf.rs:279
- Notes: bug-hunt/report/findings/K271.md; repros in bug-hunt/report/repros/: repro_k271.rs. Pre-existing in the pool arms of StridedBuf (the same code is at 24f9902); #133 made only the borrowed arms pointer-based, so the two kinds of arm now differ under Tree Borrows. Passes natively, fails only under Miri. Latent hazard of a public raw-pointer API. Related: K202.

## K272: Array::to_plain aborts the process (handle_alloc_error) when the allocator fails below isize::MAX. Python .plain(), copy.copy / copy.deepcopy of a Plain and unpickling a mutable Plain kill the interpreter, where numpy() raises MemoryError
- Status: open (found in run 2026-12-25-scan-135-2 as F001, low)
- Location: jix/src/storage/plain/data.rs:60
- Notes: bug-hunt/report/findings/K272.md; repros in bug-hunt/report/repros/: K272.py, repro_k272.rs. PlainDataOwned::alloc already returns Result but calls handle_alloc_error on a null pointer; to_plain checks only check_alloc_size (isize::MAX). numpy() on the same array raises MemoryError. to_ndarray aborts the same way (an abort on OOM is the Rust default). The Rust repro installs a global allocator that refuses allocations over 1 GiB. Fix: return Err on null, map it to MemoryError in jix-py. Related: K270, K265.

## K273: The # Errors sections of PlainBase::new, plain_ndarray_ptr and plain_ndarray_ptr_mut leave out the InvalidArgument returned for a null data pointer on a non-empty shape (doc only)
- Status: open (found in run 2026-12-25-scan-135-2 as F002, low)
- Location: jix/src/storage/plain/construct.rs:36
- Notes: bug-hunt/report/findings/K273.md; repros in bug-hunt/report/repros/: repro_k273.rs. Doc only, unsafe Rust API: plain_ndarray_ptr and compact_ndarray_ptr have no # Errors section; plain_ndarray_ptr_mut lists only the overlap error. A null pointer is accepted for an empty shape.

## K274: Filter options skip the params TypeError wrapping: an out-of-range delta dim or dim-permute dims entry raises a bare OverflowError that names neither the filter nor the option
- Status: open (found in run 2026-12-25-scan-135-2 as F003, low)
- Location: jix-py/src/array.rs:2316
- Notes: bug-hunt/report/findings/K274.md; repros in bug-hunt/report/repros/: K274.py. New in #131: top-level params keys go through extract_arg!, the filter options a bare .extract(py)? (array.rs:2316 dim as u8, :2320 dims as Vec<usize>). Input still rejected; nothing written wrongly.

## K275: A crafted archive with its sections before the TOC moves the stream back to its own start after a successful read, so a read-until-EOF loop of read_from / jix.read_array never ends
- Status: open (found in run 2026-12-25-scan-135-3 as F001, low)
- Location: jix/src/archive/block.rs:373
- Notes: bug-hunt/report/findings/K275.md; repros in bug-hunt/report/repros/: K275.py, repro_k275.rs. read_content seeks to the largest end of the two TOC sections (block.rs:373-381) and ignores the TOC end it already reached; sections are only checked to lie inside the archive (common.rs:288-298). Crafted or foreign files only; each call is bounded; Strict does not catch it. Fix: seek to max(TOC end, section ends), or reject under Strict a section that starts before the TOC end.

## K276: Dtype::new_struct_borrowed_unchecked is a pub const unsafe fn with no # Safety section. The Dtyped trait text covers it only inside a Dtyped impl, so a struct dtype built directly and passed to the safe transmute_elements_dyn makes SubDtype read out of bounds
- Status: open (found in run 2026-12-25-scan-135-3 as F002, low)
- Location: jix/src/dtype.rs:668
- Notes: bug-hunt/report/findings/K276.md; repros in bug-hunt/report/repros/: K276_miri.log, repro_k276.rs. Doc-hidden constructor that skips check_fields; the safe transmute_elements_dyn / Transmute::new_array check only the itemsize, so a {x: u32 @ 4} dtype of itemsize 4 makes dtype_sub_field read past every element (Miri: UB in NdCopier from SubDtype::read_data, sub_dtype.rs:149). Needs user unsafe code; Python cannot reach it. A manual unsafe impl Dtyped with a field past the end is user error (it breaks the Dtyped contract).

## K277: BufferPool::allocate unwraps Layout::from_size_align at cache-line alignment, so a pull read within CACHE_LINE_SIZE - 1 bytes of isize::MAX passes check_alloc_size and then panics with LayoutError instead of returning Err
- Status: open (found in run 2026-12-25-scan-135-3 as F003, low)
- Location: jix/src/util/buf_pool.rs:46
- Notes: bug-hunt/report/findings/K277.md; repros in bug-hunt/report/repros/: repro_k277.rs. check_alloc_size admits up to isize::MAX bytes but the pool raises the alignment to the cache line and unwraps the Layout; triggers: a tile of a 1-element compact (Tile case C), a 0-stride PlainView behind StorageRwLock. x86_64 and i686; on 32-bit a 63-byte window at 2 GiB. Related: K272.

## K278: A K256 trigger the entry does not cover: each extra non-last ByteShuffle lowers the ndim at which an inherited chain fails. So compact() / write_to of a valid 6-dim view of a 5-dim [ByteShuffle x3, BitShuffle] array (or a 7-dim view of a 6-dim [ByteShuffle x2, BitShuffle] array) returns InvalidArgument
- Status: open (found in run 2026-12-25-scan-135-3 as F004, low)
- Location: jix/src/codec/mod.rs:120
- Notes: bug-hunt/report/findings/K278.md; repros in bug-hunt/report/repros/: K278.py, repro_k278.rs. Same root cause as K256 (update_filters_on_shape_op resets only chains with a Delta or DimPermute): a chain with k leading non-last ByteShuffles is valid only on blocks with n + k - 1 < 8 dims, so a correct K256 fix must handle every k, not only 8-dim blocks. Related: K256.

## K279: Strict validation rejects archives whose block ranges overlap or share bytes (e.g. deduplicated blocks), which the ContiguousV1 comment in block.proto does not forbid
- Status: intended - the deliberate K206 fix (e8989fa, #132): jix never writes shared ranges, Minimal reads such files correctly, and the ArchiveValidation docs say not to rely on any specific check (found in run 2026-12-25-scan-135-3 as F005, low)
- Location: jix/src/archive/block.rs:428
- Notes: no write-up (intended at verification). Pinned by overlapping_block_locations_fail_strict_validation (archive/array.rs:816). What is left is docs only: block.proto's ContiguousV1 comment does not state the non-overlap rule, and the ArchiveValidation example does not mention the sum check.

## K280: write_to_file deletes its partial archive by the caller's relative path (#131 dropped std::path::absolute). If the cwd changes during the write, the cleanup unlinks an unrelated same-named file and leaves the partial archive behind
- Status: open (found in run 2026-12-25-scan-135-4 as F001, low)
- Location: jix/src/archive/array.rs:286
- Notes: bug-hunt/report/findings/K280.md; repros in bug-hunt/report/repros/: repro_k280.rs. Regression of #131 (2efb80e), which removed the std::path::absolute before File::create_new / remove_file. A cwd change mid-write (another thread, or a map closure) deletes a same-named file in the new cwd and leaves the partial archive behind. The Python write_array still resolves the path (jix-py/src/archive.rs:283). Fix: restore the absolute path.

## K281: read_body leaves the itemsize, shape-bytes and block-bytes checks to tune, so malformed archives fail with UnsupportedDtype / InvalidShapeOperation / InvalidArgument instead of InvalidArchive (new K257 triggers)
- Status: open (found in run 2026-12-25-scan-135-4 as F002, low)
- Location: jix/src/archive/array.rs:537
- Notes: bug-hunt/report/findings/K281.md; repros in bug-hunt/report/repros/: K281.py, repro_k281.rs. Same class as K257 with three more triggers: an itemsize of 0 (an empty struct dtype, which Dtype::from_proto accepts), shape * itemsize over u64, a block over 2^30 bytes; they fail in tune with UnsupportedDtype / InvalidShapeOperation / InvalidArgument. Every read is a clean Err; in Python only the empty-struct case changes the class (TypeError instead of RuntimeError). Fix with K257. Related: K257.

## K282: numpy() / a[i] / item() keep the GIL for small (<= 512 B) reads of Compact / CompactMmap arrays, yet each read decodes whole blocks, so other Python threads freeze for a full block decode
- Status: open (found in run 2026-12-25-scan-135-4 as F003, low)
- Location: jix-py/src/array.rs:823
- Notes: bug-hunt/report/findings/K282.md; repros in bug-hunt/report/repros/: K282.py. should_detach keeps the GIL for SinglePass reads of <= 4096 cost units not may_lock; since #108 (31beb00) that includes Compact / CompactMmap, which decode whole blocks (about 106 ms for one 8 MiB block in a debug build, tens of us with the default block in release). Contradicts the class docstring 'Reads release the GIL while decompressing' (array.rs:174-175). No lock risk (may_lock forces a detach).

## K283: The needs_drop assert that guards UnsafeCopy<ArrayVec<Filter, 4>> is commented out, so a future Filter variant with heap data would compile silently and every CodecParams clone would double-free it (latent)
- Status: open (found in run 2026-12-25-scan-135-4 as F004, low)
- Location: jix/src/codec/filter.rs:67
- Notes: bug-hunt/report/findings/K283.md; repros in bug-hunt/report/repros/: K283_internal.rs. Latent: UnsafeCopy::clone is a ptr::read byte copy; the const assert !needs_drop::<Filter>() in filters2unsafecopy has been commented out since #131, and Filter is non_exhaustive. A scratch crate with a Vec-holding variant compiles and double-frees on the first CodecParams clone. Fix: an item-level const assert, or clone the at most 4 filters.

## K284: write_data_fn's Safety section does not forbid a source from writing past its sub-region, and since #133 nothing rejects it: a read of a larger Index into the OutBuf overflows Compact's chunk buffer
- Status: open (found in run 2026-12-25-scan-135-5 as F001, low)
- Location: jix/src/storage/core_trait.rs:214
- Notes: bug-hunt/report/findings/K284.md; repros in bug-hunt/report/repros/: K284_miri.log, repro_k284.rs. Gap of #133 (8924410): it removed the run-time check that a push destination holds the region and moved that precondition into to_buf_strided_into's Safety section, not into write_data_fn's (or read_data's push doc, core_trait.rs:74-75). A source that reads a larger in-bounds Index into its OutBuf writes past Compact's pooled chunk buffer (compact/write.rs:220-233): Ok, then SIGSEGV / SIGABRT; Miri: UB at compact/read.rs:134. Only user unsafe code reaches it; library callers and Python read exactly the sub-region. Lowered from medium at verification (like K276). Fix: state it in the Safety section, or have OutBuf::push carry its region size so check_out_buf / OutBuf::set reject a mismatch. Related: K276.
