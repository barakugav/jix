# Known issues

Issues already reported and still open, or deliberately left as-is. Hunters skip these; the dedup
stage drops findings that match one. Add an entry when you triage a finding (open, won't fix,
intended) so later runs do not report it again. When an issue is fixed, re-run its repro, then
remove the entry (or mark it `fixed in <commit/PR>` until the next consolidation): a fixed issue
that comes back is a regression and should be reported again.

IDs are stable and never reused: K1-K183 were assigned by the 2026-10/11 scans, K184-K200 by the
two scans of #106 / #107 and K201-K241 by the nine 2026-12 scans of #108-#129. The fixed ones
were dropped when the scans were consolidated into `report/` (last at main 24f9902, #129, which
dropped K133, K186, K188, K192, K196, K197, K199 and K200), so the next new entry is K242.

Format: one entry per issue.

```
## K<n>: <one-line title>
- Status: open | fixed in <commit/PR> | wont-fix | intended - <why>
- Location: <file:line>
- Notes: <what exactly is known; which triggers are covered>
```

## K8: i686 Linux: alignment hard-coded to 8 for f64/i64/u64/c128 while the ABI says 4
- Status: open, tracked in todo.md: i686 is a known gap (found in run 2026-10-21-pilot as F008); still open at main 24f9902 (#129)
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

## K64: Array::to_ndarray_buf pull mode copies the whole region for large reads of lazy views (broadcast, permute/slice over Plain, collapsed pipelines) that read_data(None) returns in O(1); a huge broadcast aborts
- Status: open, acknowledged in todo.md (#90): "pull mode to_ndarray_buf splits large reads of O(1) lazy views and copies the whole region" (found in run 2026-10-23-batch3 as F024, low), which dropped its todo.md line: the permute-over-Plain case no longer copies, but Broadcast and element-wise pipelines still materialize the whole region; still open at main 24f9902 (#129)
- Location: jix/src/array/read.rs:467-478 (to_buf_strided_checked: a non-SinglePass read above read_size.min goes to to_buf_strided_slow, which materializes the whole region in pull mode)
- Notes: bug-hunt/report/findings/K64.md; repros: repro_k64.rs in bug-hunt/report/repros/.

## K65: power with a u64 exponent promotes to float64 (integer exponent slots stop at u32)
- Status: intended (run 2026-10-23-batch3 F023; pinned by test_power_promotes_uint64_exponent_to_float64)
- Location: jix/src/ops/op2.rs:1173
- Notes: doc nit - the #81 docstring rewrite dropped the explicit u64-exponent sentence.

## K69: Reshape reads every split/merge reshape (flatten, [N]->[a,b], block-aligned splits) one element at a time, decompressing a whole block per element: 400-5000x slower reads
- Status: open, tracked in todo.md as a performance item, not a bug (found in run 2026-10-24-batch4 as F004, medium); still open at main 24f9902 (#129)
- Location: jix/src/ops/shape_ops/reshape.rs:284-301 (same_logical_stride scan gives up at the first unmatched dim), :341-374 (one inner read per unmatched-dim position)
- Notes: bug-hunt/report/findings/K69.md; repros: K69.py, repro_k69.rs in bug-hunt/report/repros/.

## K71: f64 -> f16 via half::f16::from_f64 (no_std software fallback) still mis-rounds on every shipped target except macOS arm64, about 8x as often as the pre-K28-fix double rounding through f32
- Status: open (found in run 2026-10-24-batch4 as F006, medium); still open at main 24f9902 (#129)
- Location: jix/src/ops/elementwise/cast.rs:54 (f16::from_f64), :578; jix/Cargo.toml half with default-features = false; jix-py/src/ops/common/operand.rs:400-415 (check_float_in_bounds uses the same cast)
- Notes: bug-hunt/report/findings/K71.md; repros: K71.py, repro_k71.rs in bug-hunt/report/repros/. Incomplete K28 fix. The in-tree test is gated to aarch64 and the property oracle calls the same function. Still open at 7ebac4c (#104): jix/src/ops/elementwise/cast.rs:55 still uses f16::from_f64.

## K72: reduce_unordered over wide Dtyped elements overflows a 2 MiB thread stack and aborts: the one-cell reduction fold keeps 16 (strided) / 8 (contiguous) lanes of T whatever the element width
- Status: fixed in release builds in 691e11b (#91); debug builds still abort (found in run 2026-10-24-batch4 as F007, low); still open at main 24f9902 (#129)
- Location: jix/src/ops/reduction/common.rs:799 (ONE_CELL_LANES = 16), :860-875 (lane choice), :895-960 (fold_one_cell_impl / fold_pairwise keep LANES items and states of T on the stack)
- Notes: bug-hunt/report/findings/K72.md; repros: repro_k72.rs in bug-hunt/report/repros/. The K30 defect in the reduction fold, which the K30 fix did not touch. After #91 the repro passes with --release (652 KiB for both one-cell cases, the multi-cell control 396 KiB), but debug builds now need 7.8 MiB (contiguous) / 8.9 MiB (strided), up from 2.1-5.7 MiB: `dispatch_lanes!` in fold_one_cell_per_simd (reduction.rs:852-860) matches on the const lane count and all ten `#[inline(always)]` arms (1..512 lanes) are probably inlined into one frame, which debug builds do not prune.

## K77: A stepped Slice over a non-plain inner makes one inner read per output position of the stepped dims, decompressing whole blocks each time: step-2 slices read 200-2100x slower than the whole array
- Status: open, tracked in todo.md as a performance item, not a bug (found in run 2026-10-24-batch4 as F012, medium); still open at main 24f9902 (#129)
- Location: jix/src/ops/shape_ops/slice.rs:184-215 (general path: one inner read per stepped output position)
- Notes: bug-hunt/report/findings/K77.md; repros: repro_k77.rs in bug-hunt/report/repros/. Same read-amplification pattern as K69 (F004).

## K108: var/std of finite data whose deviations overflow returns NaN again for 3+ elements (var([1e308, -1e308, 0.0]) = NaN, numpy inf) - the K84 fix partly reverts K67
- Status: open (found while rebasing onto df2f918 (#92)); still open at main 24f9902 (#129)
- Location: jix/src/ops/reduction/variance.rs:126-151 (merge_states: delta = b.mean - a.mean and the m2 cross-term overflow to inf / inf - inf = NaN), :94-102 (update), :153-154 (finalize maps only m2 < 0 to inf, not NaN)
- Notes: #92 maps only `m2 < 0.0` to +inf and keeps a NaN m2 as NaN (the K84 fix). Welford can also reach a NaN m2 from finite input: for [1e308, -1e308, 0.0] the mean becomes -inf after the second item, then `0.0 - (-inf)` and `-inf + inf` make mean and m2 NaN. So `var([1e308, -1e308, 0.0])` and `var([1e308]*40 + [-1e308]*40)` return NaN (two of the six K67 repro tests fail again, the K67 repro of run 2026-10-24-batch4 (not kept; bug-hunt/report/repros/repro_k108.rs is the current repro)), while numpy gives inf; before #92 they gave inf. The sign of m2 cannot tell this from a NaN / inf input (K84), so the fix needs another signal, e.g. a flag in the state for a non-finite input. Still open at 7ebac4c (#104): jix/src/ops/reduction/variance.rs:156 is unchanged.

## K109: PyWriter::write hands write() a memoryview over Rust memory; derived views (b[:], memoryview(b), b.cast, np.frombuffer(b), PickleBuffer(b)) survive release() and outlive the buffer - use-after-free from pure Python
- Status: open: the #93 fix does not cover it (found in run 2026-10-29-batch6 as F001, high); c705a54 (#107) only documents it ("Document that write_array's buffer release is best effort"); still open at main 24f9902 (#129)
- Location: jix-py/src/archive.rs:455-482 (PyWriter::write: PyMemoryView_FromMemory over the Rust buf, then memoryview.release())
- Notes: bug-hunt/report/findings/K109.md; repros: K109.py in bug-hunt/report/repros/. #93 calls memoryview.release() after write() and raises if it fails, but slices (b[:]) and np.frombuffer(b) register with the shared managed buffer, not as exports of b, so release() succeeds, write_array returns normally, and the views still read freed memory: re-run on 6dbeb15, 19 of 20 stale views changed and the child processes segfault. A fix needs the memory to outlive every view, e.g. pass bytes, or an object that owns the buffer. Still open at 7ebac4c (#104): jix-py/src/archive.rs:455-490 is unchanged.

## K111: Plain::read_data (and jix-py numpy(out=)) take a &[u8] / &mut [u8] over the whole strided span, gap bytes included, so element-disjoint views whose spans interleave alias each other: UB from safe Rust and from Python (Miri)
- Status: open, acknowledged in todo.md (#93) (found in run 2026-10-29-batch6 as F003, high); still open at main 24f9902 (#129)
- Location: jix/src/storage/plain/read.rs:42 (PlainBase::read_data span slice); jix-py/src/array.rs:809-835 (numpy(out=) &mut [u8] over out's span); jix/src/storage/buf.rs:92-104 (from_raw_parts_mut)
- Notes: bug-hunt/report/findings/K111.md; repros: K111.py, repro_k111.rs in bug-hunt/report/repros/. Extends K31 (intended: out must not overlap) to element-disjoint views and to the safe Rust API. Miri reports UB; values are correct today. The same root cause at assign_ndarray / assign_ndarray_ptr / __setitem__ is K202 (2026-12-10-scan-129-1).

## K116: Deep type-erased op chains (every Python op result) recurse once per op level on read and on drop: `x = x + 1` in a loop overflows the native stack (Python SIGSEGV from ~2k levels with the debug extension, ~7k in release; drop from ~30-50k)
- Status: open, acknowledged in todo.md (#93) (found in run 2026-10-29-batch6 as F008, medium); still open at main 24f9902 (#129)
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
- Status: open (found in run 2026-10-29-batch6 as F042, low); still open at main 24f9902 (#129)
- Location: jix/src/storage/params.rs:43-51 (ReadSize::default from cpu_cache::cache_sizes, process-global), :492-496 (tune floors it at block_size), :404 (block_size = L1d); jix/src/ops/reduction/common.rs:464 (reduction tiles by context.read_size())
- Notes: bug-hunt/report/findings/K150.md; repros: K150.py, repro_k150.rs in bug-hunt/report/repros/. Answers the pilot's question on host-dependent float results. Re-checked on 6dbeb15: still host-dependent.

## K151: SIMD level coverage: for_each_simd_level! skips the levels the host lacks without saying so, and level-dependent driver code (pipeline lane count, reduction folds, update_bulk fallbacks) runs only at the host's Level::new() level
- Status: open (found in run 2026-10-29-batch6 as F043, low); still open at main 24f9902 (#129)
- Location: jix/src/util/test_util.rs:1328-1358 (for_each_simd_level!); jix/src/ops/elementwise/pipeline.rs:679-681; jix/src/ops/reduction/common.rs:840-844, 1103, 1121, 1253, 1262
- Notes: bug-hunt/report/findings/K151.md; repros: K151.py in bug-hunt/report/repros/. Test infrastructure only.

## K152: Free-threaded builds: numpy(out=) validates out's shape/strides in one read but writes using a second read (array.rs:617/653), and plain_from_numpy reads ndim, shape and strides separately (operand.rs:424/465/471). A concurrent `.shape=` or `.strides=` becomes an out-of-bounds write or read, or a PanicException.
- Status: open, plausible (found in run 2026-10-29-batch6 as F044, low); not re-testable at main 24f9902 (#129), see Notes
- Location: jix-py/src/array.rs:257 (check_output_array validates one read), :778-779 (np_arr.strides() re-read), :809-817 (span + data pointer re-read, &mut [u8]), :826-835 (detached write); jix-py/src/ops/common/operand.rs:470-518 (plain_from_numpy reads ndim, shape, strides separately)
- Notes: bug-hunt/report/findings/K152.md; repros: K152.py in bug-hunt/report/repros/. Plausible: argued from the code; needs a free-threaded build. At #129 (re-check 2026-12-10): not testable here (no free-threaded build); by code reading the pattern is unchanged (check_output_array validates one read, numpy() re-reads strides and the data pointer; plain_from_numpy reads ndim / shape / strides separately).

## K158: Every element-wise op deep-copies (Arc::make_mut) the cache-id set it shares with its input, so a left-deep lazy chain of n ops holds about n^2/2 ids: memory grows quadratically with chain depth (~120 MB at 4000 ops, ~740 MB at 10000; `x = x + 1` in a Python loop)
- Status: open (found in run 2026-11-15-batch7-1 as F006, low); still open at main 24f9902 (#129)
- Location: jix/src/storage/params.rs:912-934 (ArraySpecDynamic::add_cache_id, Arc::make_mut at :919/:930), :936-975 (add_cache_ids_from_impl, make_mut at :960)
- Notes: bug-hunt/report/findings/K158.md; repros: K158.py, repro_k158.rs in bug-hunt/report/repros/ (Rust and Python). Regression from #100 (per-node cache-id sets). Shape ops that call with_cache_scope reset the set. K116 bounds the readable depth (~7k ops in release). Re-checked: Rust ratio 15.2 for 4x depth; Python +117 MB vs +9 MB.

## K161: Scalar::new runs tune's padded-shape check on an auto block shape it then overwrites with all-ones, so from Python `y + 1` (any Python scalar operand) on a valid lazy array of ~2^63+ elements raises InvalidShapeOperation while `y + y` works
- Status: open (found in run 2026-11-15-batch7-2 as F002, low); narrowed at main 24f9902 (#129), see Notes
- Location: jix/src/storage/scalar.rs:51-56 (Scalar::new runs CompactParams::default().into_spec, then overwrites the block shape); jix/src/storage/params.rs:472-479 (padded-shape check); jix-py/src/ops/common/operand.rs:194-213 (Python scalar operands still go through Scalar::new)
- Notes: bug-hunt/report/findings/K161.md; repros: K161.py, repro_k161.rs in bug-hunt/report/repros/ (Rust and Python). Side effect of the K101 fix. Python: any scalar operand; Rust: only through the doc-hidden __private::Scalar::new or unsafe plain_ndarray_ptr with zero strides. Also hits empty shapes like (0, 2**32 - 1, 2**32 + 1). No wrong values. Re-checked on x86_64: 2 Rust tests fail, Python 4 of 4 scalar ops raise. At #129 (re-check 2026-12-10): the Plain part changed - PlainBase::new (#125) now rejects more than isize::MAX elements up front with a documented 'too many elements' error (jix/src/storage/plain/construct.rs:82-92); Rust array + scalar (#117 AddScalar etc.) does not use Scalar::new and works; Python scalar operands still go through Scalar::new (jix-py/src/ops/common/operand.rs:194-213), so the Python trigger is unchanged.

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

## K176: Layout-identical numpy struct dtypes (default vs align=True, or a Rust #[derive(Dtyped)] file vs a default numpy dtype) become unequal jix dtypes, so cast / concatenate / stack / where between them raise TypeError, while .dtype == and numpy(out=) treat them as the same
- Status: open (found in run 2026-11-15-batch7-5 as F005, low); still open at main 24f9902 (#129)
- Location: jix-py/src/dtype.rs:130 and :217 (numpy's alignment passed to Dtype::new_struct, so align=True vs default give unequal jix dtypes); jix-py/src/ops/elementwise/casting.rs:56-63; jix-py/src/ops/common/dispatch.rs:172
- Notes: bug-hunt/report/findings/K176.md; repros: K176.py in bug-hunt/report/repros/. dtype_from_numpy copies numpy's alignment (1 for every non-align=True struct), and core Dtype::eq compares alignment; jix-py cast_impl (casting.rs:56) and promotion_target (dtype_promote.rs:177) then refuse. Keep core eq (into_typed soundness depends on it); add a jix-py "same layout" test with a transmute_elements_dyn retag. Re-checked: F005.py 5 TypeErrors (asarray(dtype=), cast, concatenate, stack, where).

## K179: where() reads both branches, so an integer error in an element it does not select raises ArithmeticError, except for some spellings of a 0-d condition (Python bool, numpy bool scalar, 0-d numpy array skip the other branch; a 0-d jix array reads it); numpy's guard idiom where(b != 0, a // b, 0) always raises, and neither is documented
- Status: open (found in run 2026-11-15-batch7-5 as F008, low); still open at main 24f9902 (#129)
- Location: jix-py/src/ops/elementwise/select.rs:72-79 (Python-scalar condition shortcut skips the other branch; a 0-d jix array does not take it), :17-22 (docstring); jix/src/ops/elementwise/select.rs (Select reads both branches)
- Notes: bug-hunt/report/findings/K179.md; repros: K179.py in bug-hunt/report/repros/. Settles batch 7-4's question (c). Related to K169 (the same eager reads). The scalar shortcut is from #95; core Array::select has no shortcut. rounding_mode trunc / euclid, % and negative integer powers behave the same. Suggested fix: docs first (workaround a // where(b != 0, b, 1)); optionally take the shortcut for a 0-d jix bool array too. Re-checked: F008.py checks A and B FAIL.

## K181: power() with a float base rejects a Python int exponent outside i32 (f64_arr ** 2**31 -> OverflowError "out of bounds for i32") although the result is float either way and the later (float, float) slot holds it; every other op accepts any i64 Python int next to a float array
- Status: open (found in run 2026-11-15-batch7-5 as F012, low); still open at main 24f9902 (#129)
- Location: jix-py/src/ops/elementwise/arith.rs:524-550 (Pow table: first float slot (f64, i32) picked for a Python int); jix-py/src/ops/common/operand.rs:152-162 (Operand::cast -> check_int_in_bounds), :432-458
- Notes: bug-hunt/report/findings/K181.md; repros: K181.py in bug-hunt/report/repros/. The Pow table lists (float, i32) before (float, float), an untyped Python int passes the Safe check into i32, and dispatch_args does not fall through on a range error. The integer-base case (int64_arr ** 2**32 -> "out of bounds for u32") is intended, like the pinned power(int_arr, -1). Suggested fix: send an untyped int exponent outside i32 to (float, float) for a float base, or document and pin the limit. Re-checked: F012.py 5 checks FAIL (2**31, -2**31 - 1, f32 base, np.float64 base, 10**10).

## K182: subtract(bool_arr, python_int) picks int8 (first match in the i8-first bool-subtract table), so b - 200 raises OverflowError instead of using a wider dtype
- Status: intended - follows the deliberate i8-first ordering of dbb99e2 ("Subtract two bools as int8"), with first-match-then-raise for an int that does not fit documented in test_type_promotion.py:430-452 (refuted in run 2026-11-15-batch7-5 as F010, low)
- Location: jix-py/src/ops/elementwise/arith.rs:319
- Notes: no write-up; run 2026-11-15-batch7-5, section 4 of its report (not kept) and the verifier's scratch script (not kept). Pinned by the docstring (arith.rs:316-317) and test_arith.py:665-672. The u8 slot the hunter proposed would silently give b - 1 -> [0, 255]. Do not re-report.

## K183: numpy fromnumeric reductions on a jix.Array (np.sum / prod / max / amax / min / amin / mean / std / var / all / any, and np.squeeze(axis=)) raise "Array.sum() got an unexpected keyword argument 'axis'", while np.argmax / nanmax / median / average / round / cumsum / sort work through __array__
- Status: open (found in run 2026-11-16-batch7-6 as F001, low); still open at main 24f9902 (#129)
- Location: jix-py/src/array.rs:1609-1610 (sum, signature (dim=None, *, keepdim=false)); same mismatch at all 1555, any 1566, max 1576, min 1586, mean 1620, prod 1630, std 1640, var 1651, squeeze 1731
- Notes: bug-hunt/report/findings/K183.md; repros: K183.py in bug-hunt/report/repros/. numpy calls the same-named method of any non-ndarray with numpy keywords (`_wrapreduction`, `mean`, `std`, `var`, `squeeze` have no TypeError fallback; `_wrapfunc` does), and jix's methods take `(dim=None, *, keepdim=False[, ddof])`; same mismatch at all 1266, any 1277, max 1287, min 1297, mean 1331, prod 1341, std 1351, var 1362, squeeze 1442. Raises even with no axis given, naming a method the user never called. Nothing silently wrong; np.squeeze(z) returns a lazy jix.Array. Not a regression: #94's `__array__` made the sibling functions work, which is what makes the surface inconsistent; jix-py/docs/module.md:14 says the library is NumPy-compatible and no doc or test says np.* reductions are unsupported. np.ptp raises the deliberate `__array_ufunc__ = None` error instead (ufunc reduce on the object). Suggested fix: an `__array_function__` that converts via `__array__`, or numpy keyword aliases on these methods (axis / keepdims, out / dtype / where only at their defaults), or at least documentation; add a test to test_array_protocol.py. Re-checked: F001.py 13 failures (numpy 2.5.4), 5 controls ok; np.reshape / transpose / swapaxes / clip / take / trace also return ndarrays via the `_wrapfunc` fallback.

## K184: #106 reused FileMetadata field 2 of the archive schema (uint64 varint -> Semver message), so archives written by jix 0.0.7 fail to decode on current main (InvalidArchive, worded like corruption) and jix 0.0.7 cannot read new archives; both call themselves 0.0.7
- Status: open (found in run 2026-11-16-scan-106-107 as F001, medium); still open at main 24f9902 (#129)
- Location: jix/schema/proto/jix/v1/structure.proto:7 (FileMetadata field 2 reused)
- Notes: bug-hunt/report/findings/K184.md; repros: repro_k184.rs, K184.py (fixture K184_written_by_jix_0.0.7.jix; the reverse check needs the K184_oldjix_cli build) in bug-hunt/report/repros/. A #106 regression, unreleased so far, so the fix is free: `reserved 2; reserved "lib_version_semver"; Semver lib_version = 3;` (verified with real 0.0.7 and current binaries). The "(archive written by X, read by Y)" suffix wraps only read_body, so the metadata decode error does not say which version wrote the file.

## K185: 32-bit: compaction to 1 GiB target blocks at the default read size grows its chunk to two blocks (2 GiB) and fails with a spurious 'does not fit in memory' InvalidShapeOperation, although a one-block chunk would fit
- Status: open (found in run 2026-11-16-scan-106-107 as F002, low); narrowed at main 24f9902 (#129), see Notes
- Location: jix/src/array/compact.rs:218-242 (chunk_shape_in_blocks scaled by scale_read_shape up to 2 * max_chunk, then check_region_size)
- Notes: bug-hunt/report/findings/K185.md; repros: repro_k185.rs (i686 only) in bug-hunt/report/repros/. The remainder of K154 (whose out-of-bounds read #107 fixed; K154 is merged here) and of K153's path. Growth at util/mod.rs:505-509; the panic at array/compact.rs:264 -> util/aligned_vec/raw.rs:33. With 1 GiB blocks it happens at the default read size. Fix: clamp the grown tile / chunk bytes to isize::MAX, or check before reserving and return an Err. At #129 (re-check 2026-12-10): #108 ('keep 32-bit read tiles and compaction chunks under isize::MAX bytes') fixed the 'capacity overflow' panic and the reductions over long broadcasts; what remains is the compaction chunk grown to 2 * max_chunk by scale_read_shape, now a clean but spurious Err.

## K187: 32-bit: a stepped Slice keeps its inner's ReadTiling::ZeroCopy (#106) even when its K156 fallback (#107) materializes the region, so an outer stepped Slice pulls the whole bounding box from it: a pull of 2 elements allocates and reads O(step) elements
- Status: open (found in run 2026-11-16-scan-106-107 as F004, low); still open at main 24f9902 (#129)
- Location: jix/src/ops/shape_ops/slice.rs:105 (Slice forwards ZeroCopy via read_tiling().forwarded()), :156-182 (an outer stepped Slice trusts ZeroCopy and pulls its whole bounding box from the inner one), :184-215 (the inner Slice's general path materializes that box)
- Notes: bug-hunt/report/findings/K187.md; repros: repro_k187.rs (tracking allocator; fails on i686, passes on x86_64) in bug-hunt/report/repros/. Values are correct and push reads are unaffected; before #106 stepped Slices cleared their flags. Fix: do not classify a stepped Slice as ZeroCopy when its box can fail check_region_size (32-bit).

## K189: 32-bit: Owned::read_section checks a section's element count against usize, not its byte size against isize::MAX, so a block_data or blocks_loc section over 2 GiB panics with 'capacity overflow' in Vec::resize after reading 1-1.5 GiB, instead of returning Err
- Status: open (found in run 2026-11-16-scan-106-107 as F006, low); still open at main 24f9902 (#129)
- Location: jix/src/archive/block.rs:418-419 (len checked with usize::try_from of the element count, not bytes against isize::MAX), :426-433 (chunked Vec::resize panics once the byte size passes isize::MAX)
- Notes: bug-hunt/report/findings/K189.md; repros: repro_k189.rs (i686; ignored on 64-bit, run with --include-ignored) in bug-hunt/report/repros/. Reachable with a real archive from a 64-bit host or a sparse file; Python gets a PanicException. Fix: reject sections over isize::MAX bytes with the existing 'section size ... is too large' error and grow with try_reserve, as BlockLocation::alloc_table does.

## K190: Setting one codec key (compression_level, codec or filters) resets the other two to their defaults: documented since #108 for CompactParams, compact_with and jix.compact, but the jix.write_array docstring still promises that unset keys are inherited
- Status: open (found in run 2026-11-16-scan-106-107 as F007, low); narrowed at main 24f9902 (#129), see Notes
- Location: jix-py/src/archive.rs:231 (write_array docstring still says 'Unset keys are inherited from the source array' with no exception); behavior: jix/src/storage/params.rs:261-300 (codec / level / filters setters)
- Notes: bug-hunt/report/findings/K190.md; repros: repro_k190.rs, K190.py in bug-hunt/report/repros/. Dates from #55, not a #106 / #107 regression. ArrayParams::codec / level / filters each seed the whole EncoderParams group from defaults, and inherit_unset_from_storage inherits the group only when wholly unset; only ArrayParams::codec's doc mentions the reset. Data still round-trips. Decision needed: inherit per key, or document the group reset everywhere and pin it with a test. At #129 (re-check 2026-12-10): behavior unchanged; #108 documented the group reset at CompactParams::codec / level / filters (params.rs:261, 276, 294), Array::compact_with (array/compact.rs:62-64) and jix.compact (jix-py/src/array.rs:1958-1961). Only jix.write_array's docstring (jix-py/src/archive.rs:231) still promises inheritance; the repros assert inheritance and still fail.

## K191: 64-bit: for an empty region whose non-zero extents exceed isize::MAX bytes, the push read entries (to_buf_slice, to_buf_strided_into) return Ok while the pull and ndarray entries (to_buf_strided, to_ndarray_sub) return InvalidShapeOperation
- Status: intended - each entry's error docs state this split (the push entries list the size error only on a 32-bit target), #107 made it deliberately ('Bound the region size of pull reads on every target'), and an empty push touches no memory (judged intended in run 2026-11-16-scan-106-107 as F008, low)
- Location: jix/src/array/read.rs:293
- Notes: run 2026-11-16-scan-106-107 F008 (its write-up and repro were not kept: only open items are kept in bug-hunt/report/). The trigger needs more than 8 EiB of extents; the in-tree test read_entries_agree_on_an_empty_region_with_huge_extents is the 32-bit K157 test, not a cross-target contract. Do not re-report.

## K193: 32-bit: since #106 a ZeroCopy / Fusable / SinglePass read is not tiled, so a narrowing op over broadcast leaves (a struct field, a map or cast to a smaller type, a comparison) fails with a spurious 'does not fit in memory' Err: each leaf checks the whole region at its own wider itemsize
- Status: open (found in run 2026-11-17-scan-106-107-b as F002, low); still open at main 24f9902 (#129)
- Location: jix/src/array/read.rs:468-473 (ZeroCopy / Fusable / SinglePass reads skip tiling), jix/src/storage/buf.rs:381 (check_out_buf runs check_region_size at the leaf itemsize in pull mode too), jix/src/ops/shape_ops/broadcast.rs:133
- Notes: bug-hunt/report/findings/K193.md; repros in bug-hunt/report/repros/: repro_k193.rs (i686). A #106 regression, confirmed against a build of a7b0656 (4/4 pass there). Same family as K185 / K187: check_out_buf (buf.rs:359, broadcast.rs:130) checks region * leaf itemsize even for 0-stride pull views that allocate nothing. Fix: check only memory that is really allocated, or tile when nitems * max leaf itemsize > isize::MAX (one fix may also cover K194).

## K194: 32-bit: a stepped Slice over a SubDtype checks its zero-copy bounding box at the field itemsize, but the SubDtype (ZeroCopy since #106) pulls that box from its parent at the parent itemsize, so a 2-element pull fails with InvalidShapeOperation instead of taking #107's K156 fallback
- Status: open (found in run 2026-11-17-scan-106-107-b as F003, low); still open at main 24f9902 (#129)
- Location: jix/src/ops/shape_ops/slice.rs:156-163 (bounding box checked at the field itemsize, then the ZeroCopy fast path is taken), jix/src/ops/sub_dtype.rs:74 (pulled_view keeps ZeroCopy), :106-108 (SubDtype pulls the box from its parent, whose check runs at the parent itemsize 16)
- Notes: bug-hunt/report/findings/K194.md; repros in bug-hunt/report/repros/: repro_k194.rs (i686). #106's ReadTiling meets #107's K156 fallback; K187's suggested fix does not cover it. The push read of the same view works; no 64-bit analogue. Fix: do not classify a narrowing SubDtype as ZeroCopy on 32-bit, or check the box at the largest itemsize in the view chain.

## K195: A dim of length exactly PY_SSIZE_T_MAX accepts out-of-range slice bounds: PySlice_Unpack clamps them to the dim length, so a[2**100:] / a[n+1:] return empty and a[5:2**100] / a[0:n+1] select to the end instead of raising IndexError
- Status: open (found in run 2026-11-17-scan-106-107-b as F004, low); still open at main 24f9902 (#129)
- Location: jix-py/src/util.rs:36-45 (PySlice_Unpack clamps out-of-range bounds to PY_SSIZE_T_MAX, which then equals the dim length)
- Notes: bug-hunt/report/findings/K195.md; repros in bug-hunt/report/repros/: K195.py. Older code, not a #106 / #107 regression; breaks the contract test_slice_huge_bounds pins for shorter dims. A 32-bit variant (a dim of length 2**31 - 1) is argued from code. Fix: read slice.start / slice.stop as Python ints instead of PySlice_Unpack (one fix could also cover K196 and batch 7-5's 32-bit slice question).

## K198: `&dyn StorageBase` passes its inner's ReadTiling::Fusable through without forwarding read_as_elementwise_pipeline, so a parent element-wise op reads untiled and pulls a temporary the size of the whole region
- Status: open (found in run 2026-11-17-scan-106-107-b as F007, low); narrowed at main 24f9902 (#129), see Notes
- Location: jix/src/storage/ptr.rs:88-126 (impl StorageBase for &dyn StorageBase forwards spec() unchanged, keeping Fusable, but does not forward read_as_elementwise_pipeline; the default in jix/src/storage/core_trait.rs:109 pulls the whole region)
- Notes: bug-hunt/report/findings/K198.md; repros in bug-hunt/report/repros/: repro_k198.rs. A #106 regression (argued from the a7b0656 source). A 16 MiB region needs a 16 MiB temporary, against 128 KiB through a non-identity view. Fix: forward the pipeline in the identity case (preferred), or demote the tiling with forwarded() as Any and Transmute do. Not measured: ident.view() + ident.view() (the identity Slice's own cache scope may compute the inner twice). At #129 (re-check 2026-12-10): identity Slice / Flip / Roll fixed in #108 (Slice forwards Fusable as SinglePass, Flip uses pulled_copy, Roll pushed_pieces); the &dyn StorageBase impl in jix/src/storage/ptr.rs still forwards spec() unchanged without the pipeline (the &S / Box / Rc / Arc impls there do forward it): 16 MiB temporary for a 16 MiB region.

## K201: plain_ndarray_ref_mut takes the ndarray strides before as_mut_ptr(), which may un-share an ArcArray / CowArray into a new C-layout allocation; the PlainViewMut then walks it at the stale strides (heap OOB read and write, wrong values)
- Status: open (found in run 2026-12-10-scan-129-1 as F001, high)
- Location: jix/src/storage/plain/construct.rs:343-344 (strides taken before as_mut_ptr); jix/src/storage/plain/read.rs:42, jix/src/storage/plain/write.rs:31-37 (the accesses)
- Notes: bug-hunt/report/findings/K201.md; repros in bug-hunt/report/repros/: repro_k201.rs. Public Rust API only (the unsafe constructor with its Safety section fully met). Miri reports the OOB access; a native run reads and writes the wrong elements. ndarray documents taking the strides after as_mut_ptr. Fix: call as_mut_ptr first, then read the strides.

## K202: K111 root cause at a #124 / #127 site: assign_ndarray / assign_ndarray_ptr (and the Python __setitem__ fast path) wrap the source in a &[u8] over its whole strided span, gap bytes included: a data race on a live shared reference from safe Rust
- Status: open (found in run 2026-12-10-scan-129-1 as F002, high)
- Location: jix/src/array/write.rs:135-140 (StridedBuf::from_raw_parts over the source span); jix/src/storage/buf.rs:75-76; jix-py/src/array.rs:976-985 (__setitem__ fast path)
- Notes: bug-hunt/report/findings/K202.md; repros in bug-hunt/report/repros/: K202.py, K202_miri.log, repro_k202.rs. Same root cause as K111, at sites K111 does not list; kept as its own entry so a K111 fix that only touches plain/read.rs is not taken for this one. Miri reports UB with an ArrayViewMut half from split_at written by another thread; values are correct today (the Python repro only shows that).

## K203: 32-bit: Array::to_plain casts the u64 shape to usize before any check, so a dim that is a multiple of 2^32 becomes a zero-size Index and the read panics (debug_assert in debug, step != 0 in the release element-wise pipeline) instead of returning InvalidShapeOperation
- Status: open (found in run 2026-12-10-scan-129-1 as F003, medium)
- Location: jix/src/array/read.rs:693 (the cast), :696-697, :714; jix/src/storage/index.rs:45; jix/src/ops/elementwise/pipeline.rs:388
- Notes: bug-hunt/report/findings/K203.md; repros in bug-hunt/report/repros/: repro_k203.rs. A #123 regression (to_plain went through to_ndarray, whose check_ranges rejected it). Python Array.plain() on the i686 / armv7 wheels (argued from the code). Reproduced with bug-hunt/tools/cargo-i686, debug and release; passes on x86_64.

## K204: as_ndarray / as_ndarray_mut pass a length-1 dim's byte stride >= 2^63 to ndarray as a negative isize element stride for 1-byte element types (debug panic inside ndarray; its from_shape_ptr precondition broken in release)
- Status: open (found in run 2026-12-10-scan-129-1 as F004, medium)
- Location: jix/src/storage/plain/methods.rs:466-468 (stride conversion), :479 (ArrayView::from_shape_ptr), :510 and :538 (as_ndarray_mut)
- Notes: bug-hunt/report/findings/K204.md; repros in bug-hunt/report/repros/: repro_k204.rs. Needs a storage from the unsafe plain_ndarray_ptr(_mut) / PlainBase::new with their Safety sections met (a len-1 stride is documented as "may be anything"); not reachable from Python or the ndarray constructors, which normalize len-1 strides. No UB demonstrated. Fix: map every len-1 stride to 0.

## K205: Compact write returns Err after it was committed when the post-commit repack (shrink_data -> to_owned) fails on an out-of-bounds block location, and every later write then does the same (applied, but Err)
- Status: open (found in run 2026-12-10-scan-129-1 as F005, low)
- Location: jix/src/storage/compact.rs:911 (shrink_data after the commit at :1125-1127); jix/src/storage/block.rs:438-448, :233
- Notes: bug-hunt/report/findings/K205.md; repros in bug-hunt/report/repros/: K205.py, repro_k205.rs. Needs an archive read with ArchiveValidation::Minimal (Python validation="minimal", mutable=True); Strict rejects the location. Breaks the "a failed write changes nothing" contract; the garbage is never reclaimed. No wrong data. Fix: repack before the commit, or make a failed repack non-fatal.

## K206: Strict validation accepts overlapping / duplicate block locations, and BlockTable::to_owned and the archive writer copy each block separately, so copy.copy / clone_compact / pickle / write_to of a small, fully readable archive abort on an nblocks x data_len allocation
- Status: open (found in run 2026-12-10-scan-129-1 as F006, medium)
- Location: jix/src/storage/block.rs:226-249 (to_owned; infallible Vec::with_capacity at :232); jix/src/archive/block.rs:355-371 (Strict check), :57-75 (write_content)
- Notes: bug-hunt/report/findings/K206.md; repros in bug-hunt/report/repros/: K206.py, repro_k206.rs. Python: jix.read_array with the default strict validation, then copy.copy / copy.deepcopy / pickle.dumps: a 4.4 MB file asks for 400 GB (SIGABRT). On 32-bit the usize::try_from(..).unwrap() at :232 panics. Was a suspicion in bug-hunt/context/storage-compact.md.

## K207: write_array / write_to to a Python file-like waits for a mutable array's read lock with the GIL held and keeps that lock while the Python write() runs: three ordinary threads freeze the interpreter, and a write() callback that touches the array deadlocks
- Status: open (found in run 2026-12-10-scan-129-1 as F007, medium)
- Location: jix-py/src/archive.rs:318-324 (file-like branch never detaches); jix/src/archive/array.rs:365-379 (variant read guard held across write_content / flush)
- Notes: bug-hunt/report/findings/K207.md; repros in bug-hunt/report/repros/: K207.py, repro_k207.rs. Breaks the "never wait on a storage lock with the GIL held" rule (CLAUDE.md). The reentrant variant (a Write impl that writes the array) also hangs from Rust, see K210. pickle.rs and array.rs avoid the pattern.

## K208: Plain write_data_fn wraps overlapping / 0-stride destination strides in StridedBuf::from_slice_mut (breaking its contract) and writes them last-writer-wins in dst-stride order, while as_ndarray_mut and push check_out_buf reject the same strides
- Status: open (found in run 2026-12-10-scan-129-1 as F008, low)
- Location: jix/src/storage/plain/write.rs:31-37; jix/src/storage/buf.rs:117-125 (from_slice_mut contract)
- Notes: bug-hunt/report/findings/K208.md; repros in bug-hunt/report/repros/: K208_miri.log, repro_k208.rs. Only through unsafe PlainBase::new with a PlainDataMut owner and overlapping strides, which its Safety section does not forbid. Latent: Miri is clean today. Same root cause as K209 (overlapping strides allowed for a mutable owner).

## K209: Clone of an owned Plain panics ("Failed to clone Plain storage") when its dense copy does not fit in memory (a PlainDataOwned storage with broadcast / overlapping strides), while to_plain on the same array returns an Err
- Status: open (found in run 2026-12-10-scan-129-1 as F009, low)
- Location: jix/src/storage/plain/methods.rs:588-593 (expect on to_plain)
- Notes: bug-hunt/report/findings/K209.md; repros in bug-hunt/report/repros/: repro_k209.rs. Only through unsafe PlainBase::new (+ PlainDataOwned::from_raw_parts) with overlapping strides, Safety sections met; not reachable from Python (copy / plain() / pickle go through to_plain and raise). Same root cause as K208.

## K210: StorageRwLock::write() has no same-thread check, so a write issued while the same thread already writes the array deadlocks, where the same nested read returns InvalidArgument
- Status: open (found in run 2026-12-10-scan-129-1 as F010, low)
- Location: jix/src/storage/lock.rs:87-112 (blocking self.storage.write() at :110; read() checks at :63-71)
- Notes: bug-hunt/report/findings/K210.md; repros in bug-hunt/report/repros/: repro_k210.rs. Public Rust API (a map closure or any code run inside a write's source read). Not from Python (__setitem__ rejects values that depend on the target); the Python write() callback case is K207.

## K211: One read of a lazy view over a mutable array is not a snapshot: StorageRwLock locks per read_data call, so a tiled or multi-operand view mixes data from before and after a concurrent write (undocumented), and a busy writer starves such reads
- Status: open (found in run 2026-12-10-scan-129-1 as F011, low)
- Location: jix/src/storage/lock.rs:134-145 (read lock per read_data call); jix/src/array/read.rs:468-480, :554-568 (one read per tile)
- Notes: bug-hunt/report/findings/K211.md; repros in bug-hunt/report/repros/: K211.py, repro_k211.rs. Python: a + 0 or a - a read in one thread while another does a[...] = ...; a direct read of a with to_ndarray / numpy / plain / copy / pickle is atomic, but compact / write_to of a mutable Plain / a write into a Compact target are not (K214, 2026-12-10-scan-129-2). Either document it or hold the read lock across one top-level read.

## K212: compact_with / jix.compact keep the source's default read size below one block (tune's one-block floor is skipped), so lazy reads of a large-block result decode each block block_bytes / read_size.max times (quadratic in the block size), and a pickle round trip changes read_size, __reduce__ and f32 sums
- Status: open (found in run 2026-12-10-scan-129-2 as F001, medium; again in run 2026-12-10-scan-129-3 as F002 (and the read-size half of F003))
- Location: jix/src/storage/params.rs:348-349 (inherit_unset_from_spec copies read_size before the floor at :492-496); jix/src/array/compact.rs:185-186; jix/src/archive/array.rs:533-539; jix-py/src/pickle.rs:29-32, :113-116
- Notes: bug-hunt/report/findings/K212.md; repros in bug-hunt/report/repros/: K212.py, repro_k212.rs. Python: jix.compact(x, block_shape=...) with large blocks, then a lazy read; pickle.loads(pickle.dumps(a)) changes read_size and so f32 sums (the K150 mechanism, 0.125 on a sum of ~-1.9e6). compact_ndarray_with tunes first and gets the floor. Fix together with K213 (both come from compact_with inheriting params from the source spec). Found again independently in 2026-12-10-scan-129-3 (F002, repros repro_k212_b.rs and K212_b.py: 13x slower lazy reads at a 16 MiB block; compact_ndarray_with and compact_with disagree on f32 sums).

## K213: Arrays read from an archive or unpickled target their stored block's byte size in later compactions, so compacting a broadcast of a small one makes one-element blocks (25 MB archive instead of 3.4 KB, ~50x slower), unlike the in-memory original and copy.copy; compact_ndarray_with disagrees with compact_with the same way
- Status: open (found in run 2026-12-10-scan-129-2 as F002, low; pickle part again in run 2026-12-10-scan-129-3 as F003)
- Location: jix/src/archive/array.rs:533-539 (read_body: fixed block shape, block_size None); jix/src/storage/params.rs:402-406, :481-491 (tune sets block_size to the fixed shape's own size), :347
- Notes: bug-hunt/report/findings/K213.md; repros in bug-hunt/report/repros/: K213.py, repro_k213.rs. Python: pickle.loads or jix.read_array, then jix.compact of a broadcast / tile / stack / concat view. Results are correct. Does not touch the intended rule that archive-loaded arrays keep all block dims fixed, only the block_size target they pass on. See K212. The pickle part was found again in 2026-12-10-scan-129-3 as F003 (repro K213_b.py), which adds that a block_size the user set explicitly is dropped too: __reduce__ pickles read_size and the fixed dims but never the spec's block_size (jix-py/src/pickle.rs:28-47).

## K214: compact(), write_to of a non-Compact mutable array, and a write into a Compact target read a direct (non-lazy) mutable array one chunk per lock, so the copy is torn by a concurrent write, while to_ndarray / numpy / copy / pickle are snapshots
- Status: open (found in run 2026-12-10-scan-129-2 as F003, low)
- Location: jix/src/array/compact.rs:259-272 (one read_data_push per chunk); jix/src/storage/lock.rs:141-144; jix/src/archive/array.rs:365-379, :399; jix/src/storage/compact.rs:1086 with jix/src/array/write.rs:211-222
- Notes: bug-hunt/report/findings/K214.md; repros in bug-hunt/report/repros/: K214.py, repro_k214.rs. Same root cause as K211 (a lock per read_data call) at sites K211 does not cover: chunk loops over the lock itself, so a K211 fix in to_buf_strided_checked would not reach them. Python: a.compact() / jix.write_array / b[...] = a while another thread writes a.

## K215: assign_array(.., None) takes its context's read params from the source, not from the target as its doc says, so the target's read size is ignored when a write's buffers are sized
- Status: open (found in run 2026-12-10-scan-129-2 as F004, low)
- Location: jix/src/array/write.rs:206 (doc at :153-155; assign_ndarray_ptr / set use the target's at :117-127); jix/src/storage/compact.rs:959-977
- Notes: bug-hunt/report/findings/K215.md; repros in bug-hunt/report/repros/: K215.py, repro_k215.rs. Python: a[idx] = <jix array> on a mutable array (slow path, jix-py/src/array.rs:1004), while the fast path for a NumPy value uses the target's params. Was a suspicion in bug-hunt/context/array-frontend.md.

## K216: 32-bit: assign_ndarray / assign_ndarray_ptr (and the Python a[...] = scalar fast path) reject a broadcast write into a Compact array over isize::MAX bytes with 'does not fit in memory', while assign_array of the same broadcast source works
- Status: open (found in run 2026-12-10-scan-129-2 as F005, low; again in run 2026-12-10-scan-129-3 as F004)
- Location: jix/src/array/write.rs:111 (check_region_size on the whole region); jix/src/error/mod.rs:440-445; jix/src/storage/compact.rs:972-975 (the write bounds its own chunk)
- Notes: bug-hunt/report/findings/K216.md; repros in bug-hunt/report/repros/: repro_k216.rs. The K185 / K193 family (32-bit size checks on memory never allocated) at a new site; K193's fix does not cover it. Reproduced with bug-hunt/tools/cargo-i686; the Python path is argued from the code. Found again in 2026-12-10-scan-129-3 as F004 (repro repro_k216_b.rs).

## K217: Clone of a Compact read with ArchiveValidation::Minimal panics ("Failed to clone Compact storage") when a block location is out of the data bounds, while reads of that block and clone_compact return Err
- Status: open (found in run 2026-12-10-scan-129-2 as F006, low)
- Location: jix/src/storage/compact.rs:615-619 (expect on to_owned); jix/src/storage/block.rs:257-261 (same expect in Clone for BlockTable<Owned>), :226-249
- Notes: bug-hunt/report/findings/K217.md; repros in bug-hunt/report/repros/: repro_k217.rs. Public Rust API only; Python copy / deepcopy / pickle use clone_compact / write_to and raise. The Compact counterpart of K209; same to_owned as K206 and same bad location as K205. Was a suspicion in bug-hunt/context/storage-compact.md.

## K218: Reads of a narrow struct field are sized at the field itemsize, but SubDtype pulls each pass from its compact or lazy parent at the parent itemsize, so each pass allocates the read size times the itemsize ratio (up to 65535x): 64 KiB of labels from 4097-byte records allocates 256 MiB, and compacting the field view does the same
- Status: open (found in run 2026-12-10-scan-129-3 as F001, medium)
- Location: jix/src/array/read.rs:468-473 (single-pass decision at the output itemsize), :533-537 (tile shape); jix/src/ops/sub_dtype.rs:108 (the parent pull), :72-74; jix/src/array/compact.rs:221-225 (compaction chunks)
- Notes: bug-hunt/report/findings/K218.md; repros in bug-hunt/report/repros/: K218.py, repro_k218.rs. Python: jix.dtype_sub_field(a, name).numpy() or jix.compact of it; a tiny .jix file of constant wide records drives a GiB-range allocation (OOM abort) when one narrow field is read. With the default read size a pass is about read_size.min / field_itemsize items: 512 MiB per pass at 4 KiB records, 8 GiB at 64 KiB. The 64-bit memory side of the K193 / K194 family (a leaf pulled at a wider itemsize than the read was sized for).

## K219: A NumPy struct dtype whose fields are not in offset order comes back from jix with the fields re-sorted (asarray, compact, plain, even compact(dtype=src.dtype)), so np.asarray(a, dtype=src.dtype) silently swaps the field values
- Status: open (found in run 2026-12-11-scan-129-4 as F001, medium)
- Location: jix-py/src/dtype.rs:215 (dtype_from_numpy sorts fields by offset); jix-py/src/array.rs:433-440, :2047-2075; jix-py/src/ops/as_array.rs:74-77
- Notes: bug-hunt/report/findings/K219.md; repros in bug-hunt/report/repros/: K219.py. Python only. Only jix.asarray(v, dtype=...) caches the user's descr; __array__ then casts by field position, so for v = x[["b", "a"]] each field gets the other's values (floats truncated to ints). Fix: keep the source descr through asarray / compact, and / or assign by field name in __array__.

## K220: shares_storage_impl walks every path of the storage DAG instead of every node, so t[...] = x and jix.shares_storage take 2^n time (uninterruptible: the walk runs detached) on values with shared sub-expressions, while reading x stays linear
- Status: open (found in run 2026-12-11-scan-129-4 as F002, medium)
- Location: jix-py/src/misc.rs:67-83 (visit_storages_impl, no visited set); :41-58; jix-py/src/array.rs:969-974 (the __setitem__ self-dependency check)
- Notes: bug-hunt/report/findings/K220.md; repros in bug-hunt/report/repros/: K220.py. Python: 30 Newton steps x = 0.5 * (x + a / x) over a mutable a make t[...] = x never return (1.05 s at n=18 on the debug build, doubling per level). Fix: a visited-address set per walk (skip ZST addresses).

## K221: A mutable array with an inner-shape dtype rejects every NumPy value and Python scalar in __setitem__ (TypeError "Cannot safely cast"), even its own .numpy() data
- Status: open (found in run 2026-12-11-scan-129-4 as F003, low)
- Location: jix-py/src/ops/elementwise/casting.rs:148-169 (cast_safe: exact-equality arms at :154-156, Scalar => false at :157); jix-py/src/ops/common/operand.rs:85, :149, :472-507
- Notes: bug-hunt/report/findings/K221.md; repros in bug-hunt/report/repros/: K221.py. Python only. The inner-shape folding branch already exists (operand.rs:472-507) but only pickle uses it; jix.asarray(..., dtype=) / jix.cast have the same gap.

## K222: Archive read / write do unchecked arithmetic on stream positions: a position >= 2^63 (or an archive straddling 2^63) panics with an overflow in debug builds instead of returning Err / raising; release wraps
- Status: open (found in run 2026-12-11-scan-129-4 as F004, low)
- Location: jix/src/archive/common.rs:123; jix/src/archive/block.rs:164, :214, :218, :232, :238; jix-py/src/archive.rs:398, :515 (SeekFrom::Start(n) sent as n as i64)
- Notes: bug-hunt/report/findings/K222.md; repros in bug-hunt/report/repros/: K222.py, repro_k222.rs. Rust: any Read + Seek, including a std Cursor positioned at 2^63; Python: a file-like whose seek() / tell() report such positions. Release builds wrap (exact for consistent Seek impls). Was a suspicion (archive/common.rs:123) in bug-hunt/context/codec-archive.md.

## K223: Array.__setitem__ writes +-inf for a Python int beyond the f16 range (|v| >= 65520) with no error, though its docstring promises OverflowError and the same value as a Python float raises
- Status: open (found in run 2026-12-11-scan-129-4 as F005, low)
- Location: jix-py/src/ops/common/operand.rs:447 (check_int_in_bounds treats F16 as always in bounds); jix-py/src/ops/elementwise/casting.rs:166; jix-py/src/array.rs:942 (the docstring)
- Notes: bug-hunt/report/findings/K223.md; repros in bug-hunt/report/repros/: K223.py. Python only. The op path (f16 array + 70000 -> inf) is pinned as intended (test_type_promotion.py:531-534); the __setitem__ docstring promises OverflowError for an out-of-range value.

## K224: a[i] = 2**63 on a uint64 mutable array raises "out of bounds for int64" although the value fits the dtype
- Status: open (found in run 2026-12-11-scan-129-4 as F006, low)
- Location: jix-py/src/ops/common/operand.rs:53-57; jix-py/src/array.rs:942, :965-967; jix-py/src/ops/elementwise/casting.rs:148-169
- Notes: bug-hunt/report/findings/K224.md; repros in bug-hunt/report/repros/: K224.py. The K170 root cause (untyped Python ints are extracted as i64) at a new trigger: K170 is intended for ops, where promotion chooses the result dtype, but __setitem__ has a target dtype that holds the value, and its docstring promises a value-based check.

## K225: __setitem__ rejects a value with more dims than the written region even when the extra dims are leading 1s (a[1] = np.ones((1, 3)) on a (2, 3) array), with a RuntimeError naming dim counts the user never wrote
- Status: open (found in run 2026-12-11-scan-129-4 as F007, low)
- Location: jix-py/src/array.rs:989 (related :990-1000); jix-py/src/ops/common/broadcast.rs:121
- Notes: bug-hunt/report/findings/K225.md; repros in bug-hunt/report/repros/: K225.py. Python only. numpy accepts it, and jix's own binary-op broadcasting accepts the shapes. The array is unchanged after the error.

## K226: No-op shortcuts of Python ops (floor / ceil / round on ints, clamp(), identity shape ops including 1-d .T and flatten, +a, abs(uint), real, byteswap(u8), where(True, ..)) return the mutable input itself, so writing the "result" silently mutates the source, while the same op on another dtype or shape returns a read-only view
- Status: open (found in run 2026-12-11-scan-129-4 as F008, low)
- Location: jix-py/src/ops/common/operand.rs:246-251 (into_py_array hands back the input); the early returns in jix-py/src/ops/elementwise/rounding.rs:33, :67, :104, min_max.rs:153, shape_ops.rs:88, :442, :521, :626, :767, :883, :1032, :1093, :1149, :1214
- Notes: bug-hunt/report/findings/K226.md; repros in bug-hunt/report/repros/: K226.py. Python only. jix.asarray(a, dtype=a.dtype) / jix.cast(a, a.dtype) returning a mutable alias is intended (test_same_storage_is_mutable); the same-object returns of +a, abs(uint), byteswap(1-byte), where(scalar) and real are documented with "is a", but not that the alias stays mutable. Was a suspicion in bug-hunt/context/py-ops.md.

## K227: Augmented assignment (a += x, -=, ..., >>=) on a mutable Array never writes it: with no in-place dunders, Python rebinds a to a read-only lazy view, leaving the storage and every alias unchanged
- Status: open (found in run 2026-12-11-scan-129-4 as F009, low)
- Location: jix-py/src/array.rs:1160-1497 (binary dunders, no __iadd__ ... __irshift__)
- Notes: bug-hunt/report/findings/K227.md; repros in bug-hunt/report/repros/: K227.py. Python only. numpy users expect a += 1 to write in place; a[...] = a + 1 is rejected as self-dependent, so there is no one-line in-place update. Fix: implement the in-place dunders for mutable arrays (stage the value), or document the rebinding.

## K228: into_typed::<TypeDyn>() fails and into_typed_dyn() panics on an Array<StorageRwLock<S>> whose lock a panicking write poisoned, though both are documented as always succeeding
- Status: open (found in run 2026-12-11-scan-129-5 as F001, low)
- Location: jix/src/storage/lock.rs:180-184 (element_type_change unwraps the lock with into_inner()?); jix/src/ops/into_type.rs:169-189; jix/src/storage/core_trait.rs:151-156
- Notes: bug-hunt/report/findings/K228.md; repros in bug-hunt/report/repros/: repro_k228.rs. Rust API only: Array<Arc<StorageRwLock<S>>> re-tags through the IntoType wrapper (never locks) and jix-py re-tags through StorageAny. The inner storage is dropped either way. Fix: take the storage with unwrap_or_else(PoisonError::into_inner) and carry (or clear) the poison, or document the InternalError. Whether a poison should outlive a write that left the data intact is an open question.

## K229: Typed &mut [T] over uninitialized memory via cast_slice_mut: the Compact write path's NewLoc table (compact.rs:986-988) and the Scalar push fast path (scalar.rs:101-102) (K124 class, latent)
- Status: open (found in run 2026-12-11-scan-129-5 as F002, low)
- Location: jix/src/storage/compact.rs:986-988 (new in #124; coverage of the table rests on a debug_assert at :1120); jix/src/storage/scalar.rs:101-102 (over the Array::uninit of to_ndarray, read.rs:192-222, or a fresh pool buffer from Select, select.rs:143-144)
- Notes: bug-hunt/report/findings/K229.md; repros in bug-hunt/report/repros/: repro_k229.rs. The repro passes natively and under default Miri (regression tests for the fix). No uninitialized byte is read today (every NewLoc slot is written before the read-back, the Scalar loop only writes, no drop glue). Reachable from Python too (__setitem__ on a mutable compact, jix.where with scalars). Fix: Vec::with_capacity + push with a real count assert for the table; raw-pointer or MaybeUninit writes in Scalar. Only typed (non-u8) references count; &mut [u8] over pool memory is the accepted F016 pattern.

## K230: Every Compact write sums all block locations in shrink_data, so a one-element set or a small assign costs O(nblocks) and filling an array element by element is quadratic
- Status: open (found in run 2026-12-11-scan-129-5 as F003, low)
- Location: jix/src/storage/block.rs:438-448 (the blocks_loc sum at :439-443), called after every successful write at jix/src/storage/compact.rs:911
- Notes: bug-hunt/report/findings/K230.md; repros in bug-hunt/report/repros/: K230.py, repro_k230.rs. Performance only. With block_shape=[16]: 17.6 us per set at 1024 blocks vs 176 us at 262144 (release); get stays flat. Matters mainly with small user block shapes or arrays near 10^5 blocks. Same call site as K205, different defect. Fix: keep a running used-bytes count in BlockTable<Owned> (deciding the repack before the commit would also address K205). A per-write fixed cost of about 20 us (vs 0.3 us per get) was noticed but not profiled.

## K231: Scalar-op kernels splat the scalar into [T; N] with N sized for the array element only, so a wide user scalar type (1-2 KiB) overflows the stack and aborts the process (K72 / K164 family)
- Status: open (found in run 2026-12-11-scan-129-6 as F001, low)
- Location: jix/src/ops/elementwise/op2_scalar.rs:52 (Rhs `[self.scalar; N]`), :74 (Lhs); jix/src/ops/elementwise/op1.rs:113 (Op1Pipeline MAX_ITEMSIZE counts only the output and the input array element)
- Notes: bug-hunt/report/findings/K231.md; repros in bug-hunt/report/repros/: repro_k231.rs. Rust API only: needs a user impl of a public, unsealed jix::scalar op trait for a wide local type (e.g. BitAnd<Table> for u8). A u8 array runs 512 lanes on AVX-512; on a 2 MiB thread debug builds abort from a 1 KiB scalar and release builds from 2 KiB, and 8 KiB aborts on an 8 MiB thread. The same value as an Op2 array operand, or the same scalar against a u64 array, works. Fix: count the scalar's size in MAX_ITEMSIZE. Was a note in bug-hunt/context/pipeline.md ("harmless while scalar type == item type").

## K232: Dtype::from_fields and jix-py dtype_from_numpy reject a valid struct layout when a zero-sized field shares its offset with a non-zero-sized field listed before it (offset-only stable sort)
- Status: open (found in run 2026-12-11-scan-129-6 as F002, low)
- Location: jix/src/dtype.rs:507 (sort key), :707-717 (check_fields); jix-py/src/dtype.rs:215
- Notes: bug-hunt/report/findings/K232.md; repros in bug-hunt/report/repros/: K232.py, repro_k232.rs. A spurious rejection only ("fields must be given in offset order, and padding between fields is not supported"); the same fields with the zero-sized one first are accepted, and no value is ever wrong. From Python, NumPy's own fields-dict form {'a': ('<i4', 0), 'z': (np.dtype([]), 0)} is rejected by jix.asarray. Fix: sort by (offset, itemsize) in both places.

## K233: dtype_from_numpy expands a NumPy struct dtype that reuses one sub-dtype object (a DAG) into one jix Dtype per leaf path: with zero-sized struct fields a 42-entry dtype makes jix.asarray of a 4-byte array take 7 s and +421 MiB, and deeper ones abort out of memory
- Status: open (found in run 2026-12-11-scan-129-6 as F003, low)
- Location: jix-py/src/dtype.rs:211 (dtype_from_numpy_nested converts every field entry, no memoization; the only cap is the 32-level nesting check at :193); jix-py/src/dtype.rs:45 (dtype_to_numpy rebuilds one NumPy dtype per node)
- Notes: bug-hunt/report/findings/K233.md; repros in bug-hunt/report/repros/: K233.py. Python only, and needs a deliberately built DAG of empty structs (.npy and .jix dtypes are trees; NumPy itself is exponential in time on it, not in memory). Reaches every Python dtype conversion (jix.asarray, dtype=, NumPy operands, unpickling); numpy() pays the same again. Fix: cap the total node count with a ValueError, or memoize by descr. The dtype version of K220; shares the per-path walk with K236, so one fix (a node cap plus a pointer-equality shortcut in fields_eq) covers both.

## K234: #[derive(Dtyped)] emits a second where keyword for a struct with its own where clause, so such a struct (e.g. a generic repr(transparent) newtype W<T>(T) where T: Copy) cannot derive Dtyped
- Status: open (found in run 2026-12-11-scan-129-6 as F004, low)
- Location: jix-macros/src/lib.rs:217-224 (a literal `where` at :221, then split_for_impl's where clause, which prints its own)
- Notes: bug-hunt/report/findings/K234.md; repros in bug-hunt/report/repros/: repro_k234.rs. Compile error only ("cannot define duplicate `where` clauses on an item"), also for a non-generic struct with a where clause. The repro does not compile while the bug exists, so never leave it in jix/tests (it breaks every test target). Workaround: write the bounds inline. Fix: splice only the struct's predicates, and add a where-clause newtype to jix-macros/tests/derive_external.rs. Was a suspicion in bug-hunt/context/types.md.

## K235: #[derive(Dtyped)] binds an unhygienic local fields_size, so a const, static or unit / tuple struct named fields_size in the user's scope makes a valid struct fail to compile (E0005 / E0530)
- Status: open (found in run 2026-12-11-scan-129-6 as F005, low)
- Location: jix-macros/src/lib.rs:158 (the generated `let fields_size = ...;` has call-site spans)
- Notes: bug-hunt/report/findings/K235.md; repros in bug-hunt/report/repros/: repro_k235.rs. Compile error only, and unlikely (the item needs a lowercase name that the lints flag). The repro does not compile while the bug exists, so never leave it in jix/tests. Fix: inline the sum into the assert or use Span::mixed_site(), and extend the hygiene test (jix-macros/tests/derive_external.rs:78-116). Was a suspicion in bug-hunt/context/types.md.

## K236: #[derive(Dtyped)] emits DTYPEs nested beyond DTYPE_NESTING_MAX (32), against Dtyped's own Safety contract (write_to then fails at run time), and shared zero-sized sub-dtypes make every Dtype walk (==, nesting_depth, Debug, to_proto) exponential
- Status: open (found in run 2026-12-11-scan-129-6 as F006, low)
- Location: jix-macros/src/lib.rs:169-176 (new_struct_borrowed_unchecked, no nesting check); jix/src/dtype.rs:1212-1214 (Safety text); jix/src/dtype.rs:948-975 (PartialEq / fields_eq), :768-776 (nesting_depth); jix/src/archive/block.rs:124-128 (the write-time check)
- Notes: bug-hunt/report/findings/K236.md; repros in bug-hunt/report/repros/: K236.py, repro_k236.rs. No UB: no unsafe code relies on the depth. A 34-level derived struct works in memory and fails only at write_to; the limit is pub(crate) and undocumented (the Dtype docs promise "arbitrary nesting"). Walk part: with k doubling zero-sized structs each == (every check_dtype gate, into_typed) costs 2^k, 0.47 s at k=22 in a debug build, also from Python through NumPy dtypes (see K233). The Safety text also says a zero-sized dtype has no shape, but new_struct and set_shape accept one. Fix: check the nesting in the derive's const block (or relax the Safety text), and pointer-compare shared sub-dtypes in the walks. Was a suspicion in bug-hunt/context/types.md.

## K237: jix.log accepts base=NaN (its check `base <= 0.0 || base == 1.0` is false for NaN) and returns all-NaN instead of the documented ValueError
- Status: open (found in run 2026-12-11-scan-129-7 as F001, low)
- Location: jix-py/src/ops/elementwise/exp_log.rs:161 (the check); :141-147 (the generic arm, ln_base = NaN); jix-py/src/array.rs:1838 (Array.log forwards to it)
- Notes: bug-hunt/report/findings/K237.md; repros in bug-hunt/report/repros/: K237.py. Python only; f16 / f32 / f64 / int inputs alike. The docstring and the error message say the base must be "a positive number other than 1", and the check (a #92 bug fix) rejects every other base whose ln is NaN or 0. Small impact: math.log(x, nan) is nan too and the result is visibly NaN. base=inf is a valid positive base (matches math.log) and not part of this entry. Fix: `if !(base > 0.0 && base != 1.0)`, and add nan to test_log_invalid_base (jix-py/python/tests/test_exp_log.py:99-102).

## K238: The element-wise pipeline's strided-input staging rule also stages a broadcast (0-stride) input of any itemsize, filling an 8192 * itemsize scratch buffer with copies of one element (128 MiB for a 16 KiB element), while the broadcast staging rule caps itemsize at 32 bytes
- Status: open (found in run 2026-12-11-scan-129-8 as F001, low)
- Location: jix/src/ops/elementwise/pipeline.rs:497 (compute_need_staging, the strided rule); :506-513 (the broadcast rule with its <= 32 cap); :528-534 (Staging::new sizes chunk_len_max * itemsize); :556-559 (the stride-0 fill)
- Notes: bug-hunt/report/findings/K238.md; repros in bug-hunt/report/repros/: repro_k238.rs. Rust API only: needs at least 4 contiguous leaf inputs (and half of them) plus a wide broadcast leaf in one fused pipeline; Python's fused ops have at most 3 leaves. Memory only: values are correct and there is no UB (Itemsize is u16, so at most 512 MiB). The alignment rule (:494-496) sizes a misaligned wide broadcast the same way on REQUIRE_ALIGNED targets (argued from the code only). Fix: exclude 0-stride inputs from the strided rule, or give every staged 0-stride input the same itemsize cap or a byte budget.

## K239: Repeat scales a fixed block dim by the repeat count and keeps it fixed, so compacting a repeat view of an array with an explicit or archive-loaded block shape gives blocks repeats times the source's (up to 1 GiB) and slows every random read of the result; Tile, Broadcast and Reshape un-fix such a dim
- Status: open (found in run 2026-12-11-scan-129-8 as F002, low)
- Location: jix/src/ops/shape_ops/repeat.rs:67-74 (block_shape[dim] = inner_block * repeats, fixed flag kept); jix/src/storage/params.rs:320-349 (compaction inherits fixed dims), :401, :428 (tune never rescales an all-fixed shape)
- Notes: bug-hunt/report/findings/K239.md; repros in bug-hunt/report/repros/: K239.py, repro_k239.rs. Rust and Python. Values are correct. Contradicts the CompactParams docs (params.rs:205-213, :223-226) and the sibling ops (tile.rs:84-88, broadcast.rs:84-90, reshape.rs:86-87). The same repeat(64).compact() gives (192, 64) blocks in memory but (9216, 64) after a write / read round trip, because archive-loaded block shapes are fixed (related to K213, a different defect). Fix: clear the fixed flag on the repeated dim, as Tile and Broadcast do; the scaled length can stay as a hint.

## K240: A user Variance / Mean impl whose State has padding (or a MaybeUninit field) leaves uninitialized bytes in the caller's &mut [u8] after a failed or panicking push read: safe code reading its own buffer is UB
- Status: open (found in run 2026-12-11-scan-129-9 as F001, high)
- Location: jix/src/ops/reduction/common.rs:514-528 (state_in_out_buf checks only the State's size and alignment, then folds typed MaybeUninit<State> values into the caller's out); :601 (the `?` that skips finalize_states); :848-853, :1153-1162 (the typed writes); jix/src/ops/reduction/variance.rs:36-42, arith.rs:234-238 (public, safe, unsealed traits with a free `type State`)
- Notes: bug-hunt/report/findings/K240.md; repros in bug-hunt/report/repros/: K240_miri.log, repro_k240.rs. Rust API only (Python cannot implement the traits); the built-in kernels' States have no padding and are not affected. Trigger: a State of the output's size and alignment with padding, e.g. (u32, u16) for an 8-byte output, plus a push read that returns Err after at least one tile (an integer ArithmeticError, a corrupt block, a lock refusal) or a kernel method that panics and is caught. Natively the repro passes (the buffer shows [2, 0, 0, 0, 0, 0, 170, 170]); only Miri shows the UB, as a read of uninitialized bytes [0x6..0x7] of the caller's buffer. Not covered by K169 (intended: the destination is unspecified after an error, no UB), which holds only for States without padding. Old code (49167e0d / c28c62a6), not a #108-#129 regression. Fix: fold into out only when the State cannot hold uninitialized bytes (an opt-in kernel const or a Dtyped / NoUninit-style bound) and use the tmp state buffer otherwise; or seal / make the traits unsafe; or finalize or zero out on the error and unwind paths.

## K241: Reading a reduction whose kernel has a zero-sized State (user Variance / Mean with State = (), user Sum with a zero-sized Output, Reduce over a zero-sized type) fails to compile: an unguarded const division by size_of::<K::State>() in fold_one_cell_per_simd
- Status: open (found in run 2026-12-11-scan-129-9 as F002, low)
- Location: jix/src/ops/reduction/common.rs:872 (prev_power_of_two(S::u8s::LEN / size_of::<K::State>()); :876 guards the same size with const_max(.., 1))
- Notes: bug-hunt/report/findings/K241.md; repros in bug-hunt/report/repros/: K241_guard.diff, K241_with_guard_scratch.rs, repro_k241.rs. Compile error only (error[E0080]: attempt to divide 16_usize by zero, once per SIMD level), Rust API only. The repro does not compile while the bug exists, so never leave it in jix/tests. Guarding line 872 alone (F002_guard.diff) makes it build and pass, so the runtime engine already handles a zero-sized state. Same unsealed-trait root as K240: the engine assumes a user State behaves like the crate's own.
