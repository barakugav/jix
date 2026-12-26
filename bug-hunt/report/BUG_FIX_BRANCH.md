# Branch bug-fix: status of the 69 items

Checked at main `e74c976` (#135) on 2026-12-25: see `REPORT.md` section 7 for the verdict on each
item below (fixed, incomplete, with a regression, ...) and the new items each one led to. The
`findings/` write-ups of the items fixed since were dropped with them.

The numbers are the ones used while working on the branch (easiest to hardest); the K-ids are the
`KNOWN.md` / `findings/` ids. Number 26 is unused.

| # | K-id | status |
|--:|------|--------|
| 1 | K237 | fixed |
| 2 | K241 | fixed |
| 3 | K201 | fixed |
| 4 | K234 | fixed |
| 5 | K235 | fixed |
| 6 | K239 | fixed |
| 7 | K232 | fixed by 51 (zero-sized fields are rejected) |
| 8 | K203 | fixed (returns an error) |
| 9 | K204 | fixed |
| 10 | K238 | fixed (no strided staging of a broadcast over 32 bytes) |
| 11 | K231 | fixed (a scalar over 256 bytes is applied per element) |
| 12 | K210 | wont-fix, documented (the same-thread read check is dropped too, like std's RwLock) |
| 13 | K228 | wont-fix |
| 14 | K190 | documented |
| 15 | K184 | intended (compatibility only since 0.1.0) |
| 16 | K189 | fixed |
| 17 | K222 | fixed |
| 18 | K198 | fixed (the &dyn StorageBase impl is removed) |
| 19 | K215 | fixed (uses the target's read params) |
| 20 | K216 | fixed (check dropped) |
| 21 | K179 | documented |
| 22 | K181 | in todo.md |
| 23 | K108 | in todo.md |
| 24 | K224 | wont-fix |
| 25 | K223 | fixed (a Python int past the f16 range raises, in ops too) |
| 27 | K230 | TODO in the code |
| 28 | K205 | TODO in the code |
| 29 | K217 | documented |
| 30 | K229 | fixed (both sites write through MaybeUninit) |
| 31 | K208, K209 | fixed (the writable Plain constructors reject overlap; a Safety rule of PlainBase::new) |
| 32 | K220 | fixed |
| 33 | K206 | fixed (Strict checks the sum of block lengths; to_owned uses try_reserve; nothing else needs try_reserve) |
| 34 | K212 | pickle always stores read_size; no floor |
| 35 | K213 | fixed (an unset block_size is always the L1 size; compact_ndarray_with no longer tunes first) |
| 36 | K225 | not a bug |
| 37 | K195 | fixed |
| 38 | K161 | fixed (ArraySpecOwned::new_uncompressed, no tune for Plain / Scalar) |
| 39 | K72 | wont-fix in debug builds |
| 40 | K187 | fixed |
| 41 | K194 | fixed (SubDtype reads in pieces on 32-bit when the parent region does not fit) |
| 42 | K193 | wont-fix |
| 43 | K185 | fixed (hard max on the 2x growth in scale_read_shape) |
| 44 | K71 | in todo.md |
| 45 | K221 | fixed |
| 46 | K226 | fixed (Array.readonly(), used by the no-op shortcuts) |
| 47 | K227 | fixed (in-place operators raise on every array) |
| 48 | K183 | wont-fix (torch fails the same way) |
| 49 | K219 | fixed (fields not in offset order are rejected) |
| 50 | K176 | fixed (Dtype::is_equivalent in jix-py casts and promotion) |
| 51 | K233, K236 | fixed (zero-sized fields are rejected everywhere; no derive depth check) |
| 52 | K109 | fixed (write() gets bytes) |
| 53 | K207 | fixed (detached write, PyWriter attaches per call) |
| 54 | K211, K214 | documented, open in todo.md (hold the read lock for the whole read) |
| 55 | K152 | wont-fix (a race on NumPy's own shape/strides setters, which NumPy does not protect and has deprecated) |
| 56 | K218 | fixed (tiles a parent pull over 8x the read size) |
| 57 | K240 | fixed (reduction States are Dtyped; the engine evaluates the State's DTYPE) |
| 58 | K8 | in todo.md |
| 59 | K158 | in todo.md |
| 60 | K116 | fixed (an op fails at a storage tree depth of 8,000) |
| 61 | K64 | fixed (ReadTiling::PullSinglePass: a broadcast pull is one read) |
| 62 | K150 | wont-fix |
| 63 | K151 | wont-fix |
| 64 | K77 | in todo.md |
| 65 | K69 | in todo.md |
| 66 | K111, K202 | fixed (only elements are accessed; unsafe code follows Tree Borrows; `to_buf_strided_into` is unsafe) |

## Changes that may affect performance (not benchmarked)

- 56 (SubDtype): every read compares the region with 8x the read size at the parent itemsize. A
  field of a struct more than 8x wider than the field, read in big regions, is now read in pieces;
  pieces that cut through compressed blocks decode those blocks more than once. The 8x threshold is
  a guess.
- 31 (plain_ndarray_ptr_mut, plain_owned): building a writable Plain (`plain_ndarray*_mut`,
  `plain_ndarray`, `to_plain`, `plain()`, clones) walks its dims once to check for overlap: O(ndim)
  per construction, using the layout order already sorted for the spec.
- 6 (Repeat): a compaction of a repeat view now scales the repeated dim like Tile does, so its
  block shape changes (smaller blocks where the source had a fixed block shape).
- 19 (assign_array): the write chunk is sized by the target's read size instead of the source's.
- 40 (Slice): the stepped bounding-box fast path reads the inner's spec on every read instead of
  its own flags. On 32-bit a stepped Slice is now SinglePass, so parents stop tiling through it.
- 32 (shares_storage): one HashSet insert per storage node on every `__setitem__` whose value may
  lock and every `jix.shares_storage`.
- 45 (`__setitem__`): an inner-shape dtype target now goes through NumPy (cast, broadcast,
  ascontiguousarray), a copy of the value.
- 37 (slice_unpack): one extra integer compare per slice item; `PySlice_Unpack` is kept.
- 12 (StorageRwLock write): one extra relaxed atomic load per write.
- 10 (element-wise staging): a broadcast input wider than 32 bytes is no longer staged when 4+
  inputs are contiguous, so such a pipeline runs the strided loop instead of the contiguous one.
- 11 (ScalarKernel): a scalar operand over 256 bytes is applied one element at a time, with no
  bulk (SIMD) call.
- 46 (no-op shortcuts): on a mutable array the result is a new StorageAny over the same storage, one
  more virtual call per read.
- 50 (casts and promotion): an operand whose dtype differs only in alignment is wrapped in a
  Transmute.
- 52 (write_array to a file-like): one memcpy of every buffer handed to write().
- 53 (write_array to a file-like): one GIL attach per write() / seek() / tell() / flush() call.
- 33 (Strict archive validation): a second O(nblocks) pass over the block locations.
- 41, 43: 32-bit only.
- 38 (Plain / Scalar construction): the spec is built directly, without tune's block heuristic,
  so building one (every Python scalar operand) gets slightly cheaper.
- 57 (argmin / argmax): the state is a packed `ArgState { index: u64, value: T }` instead of a
  `(u64, T)` tuple, so the states in memory are unaligned for T under 8 bytes.
- 61 (Array::to_buf_strided pull): a broadcast (or a permute / unit-step slice of one) over a
  non-view inner is read in one pull instead of in pieces; a stepped Slice over a non-view, Select
  and StorageRwLock over such an inner are Tiled now.
- 35 (default block_size): a compaction of a view of an archive-read, unpickled or
  compact_ndarray_with array scales its blocks toward the L1 size instead of the stored block's
  size, so its blocks change; the default read size floor is the larger of the L1 size and the real
  block bytes.
- 66 (StridedBuf / PtrNoalias): the inner loops take one pointer per noalias argument instead of
  a pointer and a slice length; the release IR keeps `noalias` on all 113 inner-loop definitions.
  A contiguous push into a borrowed destination builds its slice of the region on each read. A
  push read no longer checks that its destination holds the region.
- 60 (storage tree depth): every op constructor takes the max depth of its inputs and checks it,
  O(inputs) per op. A lazy chain over 7,999 levels deep (about 4,000 Python ops) now fails, so
  long op loops must compact now and then.
- Not a bug-hunt item: #[derive(Dtyped)] failed to compile for a generic struct with named fields
  (needed by 57); fixed in its own commit.
