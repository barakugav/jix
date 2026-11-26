use std::cell::Cell;
use std::cmp::Reverse;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;

use fearless_simd::{Level as SimdLevel, Simd, SimdBase};

use crate::dtype::{Alignment, Dtype, Dtyped, Itemsize};
use crate::error::{ArithmeticStatus, Result};
use crate::storage::{Index, OutBuf, OutBufInner, StridedBuf, StridedBufBytes, write_out_buf_slot};
use crate::util::buf_pool::PoolBuf;
use crate::util::{
    ArrayExt, DimBitmap, Func, NdCopier, NdIterUnordered, NdIterUnorderedDyn, PtrExt, PtrMutExt,
    PtrMutNoalias, PtrNoalias, REQUIRE_ALIGNED, array_from_fn_inline, const_min,
    default_strides_slice, fill_contiguous, prev_power_of_two, strided_span_bytes,
};
use crate::{DimArray, DimIdx, ReadContext, dim_arr};

/// A lazy pipeline of element-wise operations over a rectangular region.
///
/// Returned by [`StorageBase::read_as_elementwise_pipeline`](crate::StorageBase::read_as_elementwise_pipeline).
/// Used internally; users rarely need it.
#[allow(private_bounds)]
pub trait ElementwisePipeline<T>: ElementwisePipelineImpl<T> {}

pub(crate) trait ElementwisePipelineImpl<T> {
    /// The number of leaf operands the pipeline reads from, if known at compile time.
    const N_OPERANDS: Option<usize>;

    /// The largest element size, in bytes, of all the values the pipeline reads and computes: its
    /// leaves, every intermediate node and its output. Sizes the lanes of [`inner_loop`].
    const MAX_ITEMSIZE: usize;

    /// The inner loops compiled for the pipeline: the [`and`](InnerLoops::and) of its kernels'.
    const INNER_LOOPS: InnerLoops;

    /// The leaf operands the pipeline reads from.
    fn operands<'s>(&'s self) -> impl Iterator<Item = &'s Operand<'s>> + 's;

    /// Read `N` elements at `offset` from the pipeline.
    ///
    /// A node reads `N` elements from each of its children at the same `offset` and combines them.
    /// Nothing is advanced: every leaf holds the base of the run its cursor was set to, and
    /// derives the address from `offset`, so the whole tree shares the caller's loop counter.
    ///
    /// `CONTIGUOUS` promises `inner_stride == dtype.itemsize()` for every operand the pipeline
    /// reads, letting the step fold into a compile-time constant.
    ///
    /// A kernel that hits an [`ArithmeticErrorKind`](crate::error::ArithmeticErrorKind) returns a
    /// fallback value for the element and ORs the error's flag into `status`; it never panics or
    /// returns early. Nodes pass `status` down to their children as is.
    ///
    /// # Safety
    ///
    /// Every operand's `current_ptr` must be aligned for its dtype when [`REQUIRE_ALIGNED`] is
    /// set, and elements `offset..offset + N` at `inner_stride` must be in bounds of the buffer
    /// it points into.
    unsafe fn read_bulk<const N: usize, const CONTIGUOUS: bool, S: Simd>(
        &self,
        offset: usize,
        status: &mut ArithmeticStatus,
        simd: S,
    ) -> [T; N];

    #[inline(always)]
    fn to_buf(
        &mut self,
        index: &Index<'_>,
        context: &ReadContext,
        out: OutBuf<'_, '_>,
    ) -> Result<()>
    where
        T: Dtyped,
        Self: Sized,
    {
        let is_pull = out.is_pull();
        let out = materialize_pipeline_out_buf(
            index,
            &mut self.operands(),
            Dtype::new_ref::<T>(),
            context,
            out,
        );

        let to_buf_fn = const {
            #[allow(clippy::type_complexity)]
            let mut to_buf_fn: Option<
                fn(&Self, &Index<'_>, &mut StridedBuf<'_>, &ReadContext) -> Result<()>,
            > = None;

            if let Some(n_operands) = Self::N_OPERANDS {
                let n_operands = 1 + n_operands; // +1 for output
                to_buf_fn = match n_operands {
                    1 => Some(to_buf_impl::<_, _, 1>),
                    2 => Some(to_buf_impl::<_, _, 2>),
                    3 => Some(to_buf_impl::<_, _, 3>),
                    4 => Some(to_buf_impl::<_, _, 4>),
                    5 => Some(to_buf_impl::<_, _, 5>),
                    6 => Some(to_buf_impl::<_, _, 6>),
                    7 => Some(to_buf_impl::<_, _, 7>),
                    8 => Some(to_buf_impl::<_, _, 8>),
                    9 => Some(to_buf_impl::<_, _, 9>),
                    10 => Some(to_buf_impl::<_, _, 10>),
                    11 => Some(to_buf_impl::<_, _, 11>),
                    12 => Some(to_buf_impl::<_, _, 12>),
                    13 => Some(to_buf_impl::<_, _, 13>),
                    14 => Some(to_buf_impl::<_, _, 14>),
                    15 => Some(to_buf_impl::<_, _, 15>),
                    16 => Some(to_buf_impl::<_, _, 16>),
                    _ => None,
                }
            };

            match to_buf_fn {
                Some(to_buf_fn) => to_buf_fn,
                None => to_buf_impl_dyn,
            }
        };

        to_buf_fn(self, index, out, context)?;

        if is_pull {
            make_readonly_if_aliasing(index, out);
        }
        Ok(())
    }
}
impl<P, T> ElementwisePipeline<T> for P where P: ElementwisePipelineImpl<T> {}

/// Which inner loop variants are compiled for a kernel, or for a pipeline of kernels.
///
/// Every variant is a full copy of the fused pipeline body, so each one costs build time and binary
/// size. A variant a pipeline does not ask for is never instantiated: the engine picks the loop of
/// a run in an `if const` on these flags, so a variant left out is never referenced. Its runs go
/// to another variant that can take them, at worst the strided loop, which is always compiled and
/// handles any layout.
///
/// A kernel declares the variants that pay off for it, and a pipeline compiles a variant only if
/// all its kernels ask for it ([`and`](Self::and)). One expensive scalar kernel, e.g. a libm call
/// per element, dominates the cost of the whole fused body, so the fast loops buy little once one
/// is in the chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InnerLoops {
    /// Compile a loop for runs whose inputs and output are all contiguous.
    pub(crate) contiguous: bool,
    /// Compile a loop for runs with a contiguous output but strided inputs, e.g. a transposed or
    /// sliced input read into a freshly allocated output.
    pub(crate) gather: bool,
    /// Compile a loop for runs with contiguous inputs but a strided output. The output's strides
    /// pick the iteration order, so this takes a destination strided along every dim, such as a
    /// `stack` along the last dim, or a strided `out=` from Python.
    pub(crate) scatter: bool,
    /// Compile the all-contiguous loop for every SIMD level and pick one at runtime, rather than
    /// only for the baseline level. Has no effect without [`contiguous`](Self::contiguous); the
    /// other loops are always compiled for the baseline level alone.
    pub(crate) simd_dispatch: bool,
}

impl InnerLoops {
    /// Every variant.
    pub(crate) const ALL: Self = Self {
        contiguous: true,
        gather: true,
        scatter: true,
        simd_dispatch: true,
    };

    /// Every variant but [`scatter`](Self::scatter), whose runs are rare: what a kernel gets unless
    /// it says otherwise. For unary kernels that are vectorized, by hand or by the compiler.
    pub(crate) const DEFAULT: Self = Self {
        scatter: false,
        ..Self::ALL
    };

    /// The all-contiguous loop, at every SIMD level, plus the strided loop. Runs that are only
    /// partly contiguous take the strided loop. For binary kernels, as numpy does.
    pub(crate) const CONTIGUOUS: Self = Self {
        gather: false,
        ..Self::DEFAULT
    };

    /// The strided loop alone: kernels whose scalar cost per element dwarfs the gain of
    /// contiguous reads and wider vectors, like a libm call.
    pub(crate) const STRIDED: Self = Self {
        contiguous: false,
        gather: false,
        scatter: false,
        simd_dispatch: false,
    };

    /// The variants both `self` and `other` ask for, for a node and its children.
    pub(crate) const fn and(self, other: Self) -> Self {
        Self {
            contiguous: self.contiguous && other.contiguous,
            gather: self.gather && other.gather,
            scatter: self.scatter && other.scatter,
            simd_dispatch: self.simd_dispatch && other.simd_dispatch,
        }
    }

    /// The [`and`](Self::and) of all of `loops`.
    pub(crate) const fn and_all(loops: &[Self]) -> Self {
        let mut res = Self::ALL;
        let mut i = 0;
        while i < loops.len() {
            res = res.and(loops[i]);
            i += 1;
        }
        res
    }
}

type InnerLoopFn<T, P> = fn(&P, PtrMutNoalias<T>, usize, usize, &mut ArithmeticStatus);

/// The inner loop for a run of the given layout, out of the variants `P` compiles.
#[inline(always)]
#[allow(clippy::collapsible_if)] // keep each `if const` alone, for the variant check to stand out
fn select_inner_loop<T, P>(layout: RunLayout) -> InnerLoopFn<T, P>
where
    T: Dtyped,
    P: ElementwisePipelineImpl<T>,
{
    // Each variant is behind an `if const`, so one left out is never instantiated, even in a
    // debug build.
    let RunLayout {
        inputs_contiguous,
        output_contiguous,
    } = layout;
    if const { P::INNER_LOOPS.contiguous } {
        if inputs_contiguous && output_contiguous {
            return inner_loop::<_, _, true, true>;
        }
    }
    if const { P::INNER_LOOPS.gather } {
        if output_contiguous {
            return inner_loop::<_, _, false, true>;
        }
    }
    if const { P::INNER_LOOPS.scatter } {
        if inputs_contiguous {
            return inner_loop::<_, _, true, false>;
        }
    }
    inner_loop::<_, _, false, false>
}

fn to_buf_impl<T, P, const N_OPERANDS: usize>(
    pipeline: &P,
    index: &Index<'_>,
    out: &mut StridedBuf<'_>,
    context: &ReadContext,
) -> Result<()>
where
    T: Dtyped,
    P: ElementwisePipelineImpl<T>,
{
    let out_operand = Operand::new_output(out, Dtype::new_ref::<T>());
    let operands = {
        let mut operand_iter = std::iter::once(&out_operand).chain(pipeline.operands());
        let operands = array_from_fn_inline::<_, N_OPERANDS>(|_| operand_iter.next().unwrap());
        debug_assert!(operand_iter.next().is_none());
        operands
    };

    to_buf_type_erased(
        operands,
        index,
        context,
        const { P::INNER_LOOPS },
        &|dst: PtrMutNoalias<'_, u8>,
          dst_stride: usize,
          len: usize,
          layout: RunLayout,
          status: &mut ArithmeticStatus| {
            select_inner_loop::<T, P>(layout)(pipeline, dst.cast(), dst_stride, len, status)
        },
    )
}

// like `to_buf_impl`, but the number of operands is not known at compile time.
fn to_buf_impl_dyn<T, P>(
    pipeline: &P,
    index: &Index<'_>,
    out: &mut StridedBuf<'_>,
    context: &ReadContext,
) -> Result<()>
where
    T: Dtyped,
    P: ElementwisePipelineImpl<T>,
{
    let out_operand = Operand::new_output(out, Dtype::new_ref::<T>());
    let operands = std::iter::once(&out_operand)
        .chain(pipeline.operands())
        .collect::<Vec<_>>();

    to_buf_type_erased_dyn(
        &operands,
        index,
        context,
        const { P::INNER_LOOPS },
        &|dst: PtrMutNoalias<'_, u8>,
          dst_stride: usize,
          len: usize,
          layout: RunLayout,
          status: &mut ArithmeticStatus| {
            select_inner_loop::<T, P>(layout)(pipeline, dst.cast(), dst_stride, len, status)
        },
    )
}

#[inline(never)]
fn to_buf_type_erased<const N_OPERANDS: usize>(
    operands: [&Operand<'_>; N_OPERANDS],
    index: &Index<'_>,
    context: &ReadContext,
    loops: InnerLoops,
    inner_loop: &InnerLoop<'_>,
) -> Result<()> {
    let strides = operands.map_inline_ref(|operand| operand.strides());
    let shape = dim_arr(index.ndim(), |d| {
        let len = index.size()[d];
        let is_real_dim = strides.iter().any(|s| s[d] != 0);
        if is_real_dim {
            len
        } else {
            1 // degenerated dim, all operands have stride zero
        }
    });
    let shape = shape.as_ref();
    debug_assert!(!shape.contains(&0));
    let out_operand = operands[0];
    let output_dtype = out_operand.dtype;
    let is_output_operand = |op_i: usize| op_i == 0;
    let layouts = operands.map_inline_ref(|operand| {
        let dtype = operand.dtype;
        (dtype.itemsize(), dtype.alignment())
    });

    let iter = NdIterUnordered::new(shape, strides, layouts);
    let chunk_len_max = iter.inner_len().min(Staging::BUFFER_SIZE);

    let mut need_staging = [false; N_OPERANDS];
    compute_need_staging(
        &mut need_staging,
        &iter.inner_strides(),
        iter.is_contiguous(),
        &operands,
        &layouts,
        iter.is_strides_aligned(),
        iter.inner_len(),
        loops,
    );
    let mut staging = array_from_fn_inline::<_, N_OPERANDS>(|i| {
        need_staging[i].then(|| Staging::new(context, operands[i].dtype, chunk_len_max))
    });

    // A staged operand is read (or written) straight out of its scratch buffer, so it is
    // contiguous whatever the original strides say.
    let operand_contiguous = |i: usize| iter.is_contiguous()[i] || staging[i].is_some();
    let run_layout = RunLayout {
        inputs_contiguous: (1..N_OPERANDS).all(&operand_contiguous),
        output_contiguous: operand_contiguous(0),
    };

    let mut status = ArithmeticStatus::default();
    iter.foreach_inner_1d(|offsets, len, inner_strides| {
        for pos in (0..len).step_by(chunk_len_max) {
            let chunk_len = chunk_len_max.min(len - pos);

            // Point every cursor at this chunk
            for (op_i, operand) in operands.iter().enumerate() {
                let chunk_src = unsafe {
                    operand
                        .base_ptr()
                        .add(offsets[op_i] + pos * inner_strides[op_i])
                };
                match &mut staging[op_i] {
                    None => operand.set_cursor(chunk_src, inner_strides[op_i]),
                    Some(staging) => {
                        if !is_output_operand(op_i) {
                            unsafe {
                                staging.fill_from(
                                    chunk_src,
                                    chunk_len,
                                    inner_strides[op_i],
                                    operand.dtype,
                                )
                            };
                        }
                        operand.set_cursor(
                            staging.buf.as_mut_slice().as_mut_ptr(),
                            layouts[op_i].0 as usize,
                        );
                    }
                }
            }

            let dst_stride = out_operand.inner_stride.get();
            let dst = unsafe {
                PtrMutNoalias::new(
                    out_operand.current_ptr.get().cast_mut(),
                    strided_span_bytes(&[chunk_len], &[dst_stride], layouts[0].0 as usize),
                )
            };
            let mut iteration_status = ArithmeticStatus::default();
            inner_loop.call((
                dst,
                dst_stride,
                chunk_len,
                run_layout,
                &mut iteration_status,
            ));
            status |= iteration_status;

            if let Some(staging) = &staging[0] {
                // Scatter the chunk just written back out of the destination's scratch buffer.
                let offset = offsets[0] + pos * inner_strides[0];
                unsafe {
                    staging.write_to(
                        out_operand.base_ptr().add(offset),
                        chunk_len,
                        inner_strides[0],
                        output_dtype,
                    )
                };
            }
        }
    });
    for staging in staging.into_iter().flatten() {
        context.return_buf(staging.buf);
    }
    for operand in operands {
        operand.return_buf_to(context);
    }

    status.into_result()
}

// Identical to `to_buf_type_erased`, but the number of operands is not known at compile time.
#[inline(never)]
fn to_buf_type_erased_dyn(
    operands: &[&Operand<'_>],
    index: &Index<'_>,
    context: &ReadContext,
    loops: InnerLoops,
    inner_loop: &InnerLoop<'_>,
) -> Result<()> {
    let strides = operands
        .iter()
        .map(|operand| operand.strides())
        .collect::<Vec<_>>();
    let shape = dim_arr(index.ndim(), |d| {
        let len = index.size()[d];
        let is_real_dim = strides.iter().any(|s| s[d] != 0);
        if is_real_dim {
            len
        } else {
            1 // degenerated dim, all operands have stride zero
        }
    });
    let shape = shape.as_ref();
    debug_assert!(!shape.contains(&0));
    let out_operand = operands[0];
    let output_dtype = out_operand.dtype;
    let is_output_operand = |op_i: usize| op_i == 0;
    let layouts = operands
        .iter()
        .map(|operand| {
            let dtype = operand.dtype;
            (dtype.itemsize(), dtype.alignment())
        })
        .collect::<Vec<_>>();

    let iter = NdIterUnorderedDyn::new(shape, &strides, &layouts);
    let chunk_len_max = iter.inner_len().min(Staging::BUFFER_SIZE);

    let mut need_staging = vec![false; operands.len()];
    compute_need_staging(
        &mut need_staging,
        &iter.inner_strides(),
        iter.is_contiguous(),
        operands,
        &layouts,
        iter.is_strides_aligned(),
        iter.inner_len(),
        loops,
    );
    let mut staging = operands
        .iter()
        .zip(&need_staging)
        .map(|(operand, &need_staging)| {
            need_staging.then(|| Staging::new(context, operand.dtype, chunk_len_max))
        })
        .collect::<Vec<_>>();

    // A staged operand is read (or written) straight out of its scratch buffer, so it is
    // contiguous whatever the original strides say.
    let operand_contiguous = |i: usize| iter.is_contiguous()[i] || staging[i].is_some();
    let run_layout = RunLayout {
        inputs_contiguous: (1..operands.len()).all(&operand_contiguous),
        output_contiguous: operand_contiguous(0),
    };

    let mut status = ArithmeticStatus::default();
    iter.foreach_inner_1d(|offsets, len, inner_strides| {
        for pos in (0..len).step_by(chunk_len_max) {
            let chunk_len = chunk_len_max.min(len - pos);

            // Point every cursor at this chunk
            for (op_i, operand) in operands.iter().enumerate() {
                let chunk_src = unsafe {
                    operand
                        .base_ptr()
                        .add(offsets[op_i] + pos * inner_strides[op_i])
                };
                match &mut staging[op_i] {
                    None => operand.set_cursor(chunk_src, inner_strides[op_i]),
                    Some(staging) => {
                        if !is_output_operand(op_i) {
                            unsafe {
                                staging.fill_from(
                                    chunk_src,
                                    chunk_len,
                                    inner_strides[op_i],
                                    operand.dtype,
                                )
                            };
                        }
                        operand.set_cursor(
                            staging.buf.as_mut_slice().as_mut_ptr(),
                            layouts[op_i].0 as usize,
                        );
                    }
                }
            }

            let dst_stride = out_operand.inner_stride.get();
            let dst = unsafe {
                PtrMutNoalias::new(
                    out_operand.current_ptr.get().cast_mut(),
                    strided_span_bytes(&[chunk_len], &[dst_stride], layouts[0].0 as usize),
                )
            };
            let mut iteration_status = ArithmeticStatus::default();
            inner_loop.call((
                dst,
                dst_stride,
                chunk_len,
                run_layout,
                &mut iteration_status,
            ));
            status |= iteration_status;

            if let Some(staging) = &staging[0] {
                // Scatter the chunk just written back out of the destination's scratch buffer.
                let offset = offsets[0] + pos * inner_strides[0];
                unsafe {
                    staging.write_to(
                        out_operand.base_ptr().add(offset),
                        chunk_len,
                        inner_strides[0],
                        output_dtype,
                    )
                };
            }
        }
    });
    for staging in staging.into_iter().flatten() {
        context.return_buf(staging.buf);
    }
    for operand in operands {
        operand.return_buf_to(context);
    }

    status.into_result()
}

/// Whether to stage the non-contiguous *input* operands, on top of the ones staged for alignment.
fn stage_strided_inputs(is_contiguous: &[bool]) -> bool {
    let is_contiguous = &is_contiguous[1..]; // ignore index 0 - output operand
    let n_inputs = is_contiguous.len();
    let n_contiguous = is_contiguous.iter().filter(|&&c| c).count();

    /// The number of already-contiguous inputs that makes staging the rest worth it.
    ///
    /// A single non-contiguous operand turns `inputs_contiguous` off for the *whole* pipeline.
    /// Copying the odd one out into scratch buys that back for all the others, at the price of one
    /// extra pass over it. So the win grows with the number of operands that get their wide read
    /// back while the cost stays at one pass, and it only turns positive once enough of them are
    /// already contiguous.
    const STAGE_MIN_CONTIGUOUS_INPUTS: usize = 4;

    n_contiguous >= STAGE_MIN_CONTIGUOUS_INPUTS && n_contiguous >= n_inputs / 2
}

/// The shortest inner run, in elements, worth filling a broadcast input's scratch buffer for.
const STAGE_BROADCAST_MIN_LEN: usize = 64;

/// Which operands to copy through a scratch buffer: the misaligned ones where [`REQUIRE_ALIGNED`],
/// and, when the pipeline has a contiguous loop for them to reach, the ones whose staging turns the
/// run contiguous.
#[allow(clippy::too_many_arguments)]
fn compute_need_staging(
    need_staging: &mut [bool],
    inner_strides: &[usize],
    is_contiguous: &[bool],
    operands: &[&Operand],
    layouts: &[(Itemsize, Alignment)],
    is_strides_aligned: &[bool],
    inner_len: usize,
    loops: InnerLoops,
) {
    let n_operands = need_staging.len();
    let is_output_operand = |op_i: usize| op_i == 0;
    let stage_strided = loops.contiguous && stage_strided_inputs(is_contiguous);
    for i in 0..n_operands {
        let need_staging_unaligned = REQUIRE_ALIGNED
            && !(is_strides_aligned[i]
                && (operands[i].base_ptr() as usize).is_multiple_of(layouts[i].1.as_usize()));
        let need_staging_strided = stage_strided && !is_output_operand(i) && !is_contiguous[i];

        need_staging[i] = need_staging_unaligned || need_staging_strided
    }

    // A broadcast input has a zero inner stride: it repeats one element along the run, which no
    // contiguous loop can read, so a single one sends the whole pipeline down the strided loop. Filling
    // a scratch buffer with that element makes it contiguous again. That only buys the contiguous loop
    // if every other operand is contiguous or staged already.
    let is_broadcast = |i: usize| !is_output_operand(i) && inner_strides[i] == 0;
    let stage = loops.contiguous
        && inner_len >= STAGE_BROADCAST_MIN_LEN
        && (0..n_operands).all(|i| is_broadcast(i) || is_contiguous[i] || need_staging[i]);
    if stage {
        for (i, need_staging) in need_staging.iter_mut().enumerate() {
            *need_staging |= is_broadcast(i) && layouts[i].0 as usize <= 32;
        }
    }

    // A pipeline that leaves out the scatter loop runs contiguous inputs into a strided output
    // through the strided loop. Writing the run into a scratch buffer and scattering it from there
    // takes the contiguous loop instead, for one extra pass over the output. That pays off for a
    // narrow output, whose contiguous loop stores many elements per vector, but for a wide one the
    // scatter costs about what the strided loop's own stores do.
    let inputs_contiguous = (1..n_operands).all(|i| is_contiguous[i] || need_staging[i]);
    if loops.contiguous
        && !loops.scatter
        && inputs_contiguous
        && !(is_contiguous[0] || need_staging[0])
        && inner_len >= STAGE_SCATTER_MIN_LEN
        && layouts[0].0 as usize <= STAGE_SCATTER_MAX_ITEMSIZE
    {
        need_staging[0] = true;
    }
}

/// The shortest inner run, in elements, worth staging the output for, see `compute_need_staging`.
const STAGE_SCATTER_MIN_LEN: usize = 64;
/// The widest output element, in bytes, worth staging for, see `compute_need_staging`.
const STAGE_SCATTER_MAX_ITEMSIZE: usize = 2;

/// A temporary buffer used to stage a chunk of an operand's data during a pipeline run.
struct Staging {
    buf: PoolBuf,
    copier: NdCopier,

    // last (src, n, stride) used to fill the buffer
    filled_with: Option<(NonNull<u8>, usize, usize)>,
}

impl Staging {
    const BUFFER_SIZE: usize = 8192;

    fn new(context: &ReadContext, dtype: &Dtype, chunk_len_max: usize) -> Self {
        Self {
            buf: context.allocate_buf(chunk_len_max * dtype.itemsize() as usize, dtype.alignment()),
            copier: NdCopier::new(dtype),
            filled_with: None,
        }
    }

    /// Copy `n` elements from `src` into the scratch buffer, stepping `stride` bytes per element.
    ///
    /// # Safety
    ///
    /// `src` must point at the chunk's first element with `n` elements at `stride` in bounds behind
    /// it, in an allocation distinct from the scratch buffer, and the buffer must hold `n` elements
    /// of `dtype`.
    #[inline]
    unsafe fn fill_from(&mut self, src: *const u8, n: usize, stride: usize, dtype: &Dtype) {
        #[allow(clippy::collapsible_if)]
        if let Some((prev_src, prev_n, prev_stride)) = self.filled_with {
            if prev_src.as_ptr().cast_const() == src && prev_n >= n && prev_stride == stride {
                return;
            }
        }
        let filled_with_n = if stride > 0 { n } else { usize::MAX };
        let src_non_null = NonNull::new(src as *mut u8).unwrap();
        self.filled_with = Some((src_non_null, filled_with_n, stride));

        let itemsize = dtype.itemsize() as usize;
        if stride == 0 {
            // fast path for broadcast
            unsafe { fill_contiguous(src, self.buf.as_mut_slice().as_mut_ptr(), n, itemsize) };
            return;
        }

        let src_span = n.saturating_sub(1) * stride + itemsize;
        // SAFETY: the caller vouches for `n` elements at `stride` behind `src`.
        let src = unsafe { PtrNoalias::new(src, src_span) };
        // SAFETY: the two buffers are distinct allocations, per the caller.
        unsafe {
            self.copier.copy(
                src,
                PtrMutNoalias::from_slice(self.buf.as_mut_slice()),
                &[n],
                &[stride],
                &[itemsize],
                dtype,
            )
        };
    }

    /// Copy `n` elements from the scratch buffer into `dst`, stepping `stride` bytes per element.
    ///
    /// # Safety
    ///
    /// `dst` must point at the chunk's first element with `n` elements at `stride` in bounds behind
    /// it, in an allocation distinct from the scratch buffer, and the buffer must hold `n` elements
    /// of `dtype`.
    #[inline]
    unsafe fn write_to(&self, dst: *mut u8, n: usize, stride: usize, dtype: &Dtype) {
        let itemsize = dtype.itemsize() as usize;
        let dst_span = n.saturating_sub(1) * stride + itemsize;
        // SAFETY: the caller vouches for `n` elements at `stride` behind `dst`.
        let dst = unsafe { PtrMutNoalias::new(dst, dst_span) };
        // SAFETY: the two buffers are distinct allocations, per the caller.
        unsafe {
            self.copier.copy(
                PtrNoalias::from_slice(self.buf.as_slice()),
                dst,
                &[n],
                &[itemsize],
                &[stride],
                dtype,
            )
        };
    }
}

#[inline(always)]
fn inner_loop_impl<
    T,
    const LANES: usize,
    const IN_CONTIGUOUS: bool,
    const OUT_CONTIGUOUS: bool,
    S: Simd,
>(
    pipeline: &impl ElementwisePipelineImpl<T>,
    dst: PtrMutNoalias<T>,
    dst_stride: usize,
    len: usize,
    status: &mut ArithmeticStatus,
    simd: S,
) where
    T: Dtyped,
{
    // A pipeline that leaves out a contiguous variant runs its contiguous runs through a strided
    // one, so only a contiguous variant can assume anything about the stride.
    if OUT_CONTIGUOUS {
        unsafe { std::hint::assert_unchecked(dst_stride == size_of::<T>()) };
    }
    let dst = dst.as_mut_ptr();
    if REQUIRE_ALIGNED {
        debug_assert!(dst.is_aligned());
    }

    let mut loop_status = ArithmeticStatus::default();

    let body_limit = len - len % LANES;
    let mut i = 0;
    while i < body_limit {
        let chunk =
            unsafe { pipeline.read_bulk::<LANES, IN_CONTIGUOUS, _>(i, &mut loop_status, simd) };
        if OUT_CONTIGUOUS {
            unsafe {
                dst.add(i)
                    .cast::<[T; LANES]>()
                    .write_maybe_aligned::<REQUIRE_ALIGNED>(chunk)
            };
        } else {
            #[allow(clippy::needless_range_loop)]
            for k in 0..LANES {
                unsafe {
                    dst.byte_add((i + k) * dst_stride)
                        .write_maybe_aligned::<REQUIRE_ALIGNED>(chunk[k])
                };
            }
        }
        i += LANES;
    }
    while i < len {
        let [val] = unsafe { pipeline.read_bulk::<1, IN_CONTIGUOUS, _>(i, &mut loop_status, simd) };
        if OUT_CONTIGUOUS {
            unsafe { dst.add(i).write_maybe_aligned::<REQUIRE_ALIGNED>(val) };
        } else {
            unsafe {
                dst.byte_add(i * dst_stride)
                    .write_maybe_aligned::<REQUIRE_ALIGNED>(val)
            };
        }
        i += 1;
    }
    *status |= loop_status;
}

#[inline(never)]
fn inner_loop<T, P, const IN_CONTIGUOUS: bool, const OUT_CONTIGUOUS: bool>(
    pipeline: &P,
    dst: PtrMutNoalias<T>,
    dst_stride: usize,
    len: usize,
    status: &mut ArithmeticStatus,
) where
    T: Dtyped,
    P: ElementwisePipelineImpl<T>,
{
    if const { IN_CONTIGUOUS && OUT_CONTIGUOUS && P::INNER_LOOPS.simd_dispatch } {
        fearless_simd::dispatch!(SimdLevel::new(), simd => inner_loop_per_level::<_, _, IN_CONTIGUOUS, OUT_CONTIGUOUS, _>(pipeline, dst, dst_stride, len, status, simd));
    } else {
        crate::scalar::simd::dispatch_baseline!(simd => inner_loop_per_level::<_, _, IN_CONTIGUOUS, OUT_CONTIGUOUS, _>(pipeline, dst, dst_stride, len, status, simd));
    }
}

#[inline(always)]
fn inner_loop_per_level<
    T: Dtyped,
    P: ElementwisePipelineImpl<T>,
    const IN_CONTIGUOUS: bool,
    const OUT_CONTIGUOUS: bool,
    S: Simd,
>(
    pipeline: &P,
    dst: PtrMutNoalias<T>,
    dst_stride: usize,
    len: usize,
    status: &mut ArithmeticStatus,
    simd: S,
) {
    let lanes = const {
        let lanes = if IN_CONTIGUOUS && OUT_CONTIGUOUS && P::MAX_ITEMSIZE <= S::u8s::LEN {
            let per_vector = prev_power_of_two(S::u8s::LEN / P::MAX_ITEMSIZE);
            let used_simd_registers = if cfg!(target_arch = "x86") { 4 } else { 8 };
            used_simd_registers * per_vector
        } else {
            const STRIDED_LANES: usize = 4;
            let lanes = {
                if size_of::<T>() == 0 {
                    1024
                } else {
                    (128 / size_of::<T>()).next_power_of_two()
                }
            };
            const_min(lanes, STRIDED_LANES)
        };
        assert!(lanes.is_power_of_two() && lanes <= 512);
        lanes
    };
    macro_rules! dispatch_lanes {
        ($($lanes:literal)*) => {
            match lanes {
                $($lanes => inner_loop_impl::<T, $lanes, IN_CONTIGUOUS, OUT_CONTIGUOUS, _>(
                    pipeline,
                    dst,
                    dst_stride,
                    len,
                    status,
                    simd,
                ),)*
                _ => unreachable!(),
            }
        };
    }
    dispatch_lanes!(1 2 4 8 16 32 64 128 256 512);
}

/// Which operands of a run are contiguous, to pick its inner loop by.
#[derive(Clone, Copy)]
struct RunLayout {
    inputs_contiguous: bool,
    output_contiguous: bool,
}
type InnerLoop<'a> = dyn for<'b> Func<
        (
            PtrMutNoalias<'b, u8>,
            usize,
            usize,
            RunLayout,
            &'b mut ArithmeticStatus,
        ),
        Output = (),
    > + 'a;

/// One region a pipeline reads - or writes - plus the cursor it is walked through.
///
/// An operand holds the whole region it covers but never decides *where* in it to read:
/// [`to_buf`](ElementwisePipelineImpl::to_buf) owns the iteration order. Before each run of
/// [`read_bulk`](ElementwisePipelineImpl::read_bulk) calls it points `current_ptr` at the run's
/// first element and sets `inner_stride` to the byte step between consecutive elements;
/// `read_bulk` then reads element `offset` at `offset * inner_stride` bytes past `current_ptr`.
pub(crate) struct Operand<'a> {
    base_ptr: *mut u8,
    strides: DimArray<usize>,
    /// The pool buffer behind an input operand, kept until [`return_buf_to`](Self::return_buf_to)
    /// gives it back to the pool; empty for the output. In a `Cell` so `return_buf_to` can take it
    /// through the shared references `to_buf` hands out, and in a `ManuallyDrop` so only the
    /// out-of-line `Drop` of `Operand` drops it.
    buf: Cell<ManuallyDrop<StridedBufBytes>>,
    /// `base_ptr` may point into memory borrowed for `'a`.
    _data: PhantomData<&'a [u8]>,
    dtype: &'a Dtype,

    /// The first element of the current run: null until `to_buf` positions it.
    pub(crate) current_ptr: Cell<*const u8>,
    /// Byte step between consecutive elements of the current run.
    pub(crate) inner_stride: Cell<usize>,
}
impl<'a> Operand<'a> {
    #[inline(never)]
    pub(crate) fn new_input(mut data: StridedBuf<'a>, dtype: &'a Dtype) -> Self {
        // An input is only read, and a shared view stays valid when moved into the cell below.
        data.make_readonly();
        let base_ptr = data.data_ptr().cast_mut();
        let strides = DimArray::from_slice(data.strides()).unwrap();
        Self::new_impl(base_ptr, strides, data.into_bytes(), dtype)
    }

    #[inline(never)]
    pub(crate) fn new_output(out: &'a mut StridedBuf<'_>, dtype: &'a Dtype) -> Self {
        let base_ptr = out.data_ptr_mut().unwrap();
        let strides = DimArray::from_slice(out.strides()).unwrap();
        Self::new_impl(base_ptr, strides, StridedBufBytes::default(), dtype)
    }

    #[inline]
    fn new_impl(
        base_ptr: *mut u8,
        strides: DimArray<usize>,
        buf: StridedBufBytes,
        dtype: &'a Dtype,
    ) -> Self {
        Self {
            base_ptr,
            strides,
            buf: Cell::new(ManuallyDrop::new(buf)),
            _data: PhantomData,
            dtype,
            // Both cursor fields are set by `to_buf` before every run; there is nothing to read
            // here until then.
            current_ptr: Cell::new(std::ptr::null()),
            inner_stride: Cell::new(0),
        }
    }

    #[inline]
    fn strides(&self) -> &[usize] {
        self.strides.as_ref()
    }

    #[inline]
    fn base_ptr(&self) -> *mut u8 {
        self.base_ptr
    }

    /// Point the cursor at the first of a run of elements `inner_stride` bytes apart.
    #[inline]
    fn set_cursor(&self, ptr: *const u8, inner_stride: usize) {
        self.current_ptr.set(ptr);
        self.inner_stride.set(inner_stride);
    }

    /// Gives the input buffer back to `context`'s pool. The operand's pointers dangle from here on.
    #[inline]
    fn return_buf_to(&self, context: &ReadContext) {
        self.current_ptr.set(std::ptr::null());
        ManuallyDrop::into_inner(self.buf.take()).return_to(&context.buffer_pool);
    }
}

impl Drop for Operand<'_> {
    // Out of line, so dropping an operand in the pipeline-generic code is a single call.
    #[inline(never)]
    fn drop(&mut self) {
        drop(ManuallyDrop::into_inner(self.buf.take()));
    }
}

pub(crate) struct OperandTyped<'a, T> {
    operand: Operand<'a>,
    _phantom: PhantomData<T>,
}

impl<'a, T> OperandTyped<'a, T> {
    /// Create a new input operand from a region of bytes.
    ///
    /// # Safety
    ///
    /// The `data` must be a valid view of `dtype` elements, and the `dtype` must match `T::DTYPE`.
    #[inline]
    pub(crate) unsafe fn new_input(data: StridedBuf<'a>, dtype: &'a Dtype) -> Self {
        Self {
            operand: Operand::new_input(data, dtype),
            _phantom: PhantomData,
        }
    }
}

impl<T: Dtyped> ElementwisePipelineImpl<T> for OperandTyped<'_, T> {
    const N_OPERANDS: Option<usize> = Some(1);
    const MAX_ITEMSIZE: usize = size_of::<T>();
    const INNER_LOOPS: InnerLoops = InnerLoops::ALL;

    #[inline]
    fn operands<'s>(&'s self) -> impl Iterator<Item = &'s Operand<'s>> + 's {
        std::iter::once(&self.operand)
    }

    #[inline(always)]
    unsafe fn read_bulk<const N: usize, const CONTIGUOUS: bool, S: fearless_simd::Simd>(
        &self,
        offset: usize,
        _status: &mut ArithmeticStatus,
        _simd: S,
    ) -> [T; N] {
        let base = self.operand.current_ptr.get().cast::<T>();
        debug_assert!(!base.is_null());
        if REQUIRE_ALIGNED {
            debug_assert!(base.is_aligned());
        }

        if CONTIGUOUS {
            debug_assert_eq!(self.operand.inner_stride.get(), size_of::<T>());
            unsafe {
                base.add(offset)
                    .cast::<[T; N]>()
                    .read_maybe_aligned::<REQUIRE_ALIGNED>()
            }
        } else {
            let stride = self.operand.inner_stride.get();
            let base = unsafe { base.byte_add(offset * stride) };
            array_from_fn_inline(|k| unsafe {
                base.byte_add(k * stride)
                    .read_maybe_aligned::<REQUIRE_ALIGNED>()
            })
        }
    }
}

#[inline(never)]
fn materialize_pipeline_out_buf<'o, 'b, 's>(
    index: &Index<'_>,
    operands: &mut dyn Iterator<Item = &'s Operand<'s>>,
    output_dtype: &Dtype,
    context: &ReadContext,
    out: OutBuf<'o, 'b>,
) -> &'o mut StridedBuf<'b> {
    let slot = match out.0 {
        OutBufInner::Push(out) => return out,
        OutBufInner::Pull(slot) => slot,
    };
    let shape = index.size();
    let itemsize = output_dtype.itemsize() as usize;
    let (strides, real_dims) = pick_output_layout(operands, shape, itemsize);
    let nitems = (0..shape.len())
        .map(|d| if real_dims.get(d) { shape[d] } else { 1 })
        .product::<usize>();
    let buf = context.allocate_buf(nitems * itemsize, output_dtype.alignment());
    write_out_buf_slot(slot, unsafe { StridedBuf::from_pool(buf, strides) })
}

#[inline(never)]
fn pick_output_layout<'s>(
    operands: &mut dyn Iterator<Item = &'s Operand<'s>>,
    shape: &[usize],
    itemsize: usize,
) -> (DimArray<usize>, DimBitmap) {
    let ndim = shape.len();
    let small = ndim <= 1 || shape.iter().product::<usize>() * itemsize <= 4096;

    let mut real_dims = (0..ndim).map(|d| shape[d] <= 1).collect::<DimBitmap>();
    let mut dim_order: Option<DimArray<DimIdx>> = None;
    let mut dim_order_agreed = true;
    for operand in operands {
        let strides = operand.strides();
        debug_assert_eq!(strides.len(), ndim);
        #[allow(clippy::needless_range_loop)]
        for d in 0..ndim {
            if strides[d] != 0 {
                real_dims.set(d, true);
            }
        }
        if small || !dim_order_agreed {
            continue;
        }
        let mut operand_order = dim_arr(ndim, |d| d as DimIdx);
        operand_order.sort_by_key(|&d| {
            let d = d as usize;
            let ignore_dim = shape[d] <= 1 || strides[d] == 0;
            Reverse(if ignore_dim { usize::MAX } else { strides[d] })
        });
        match &dim_order {
            None => dim_order = Some(operand_order),
            Some(order) if *order == operand_order => {}
            Some(_) => dim_order_agreed = false,
        }
    }

    let out_shape = dim_arr(ndim, |d| if real_dims.get(d) { shape[d] } else { 1 });
    let mut strides = match dim_order.filter(|_| dim_order_agreed) {
        Some(dim_order) => {
            let mut strides = dim_arr(ndim, |_| itemsize);
            let mut stride = itemsize;
            for &d in dim_order.iter().rev() {
                let d = d as usize;
                strides[d] = stride;
                stride *= out_shape[d];
            }
            strides
        }
        None => default_strides_slice(out_shape.as_ref(), itemsize),
    };
    for d in 0..ndim {
        if !real_dims.get(d) {
            strides[d] = 0;
        }
    }
    (strides, real_dims)
}

/// Makes a pull buffer read-only if a stride-0 dim of length > 1 makes its elements alias.
#[inline(never)]
fn make_readonly_if_aliasing(index: &Index<'_>, out: &mut StridedBuf<'_>) {
    if (index.size().iter().zip(out.strides())).any(|(&n, &s)| s == 0 && n > 1) {
        out.make_readonly();
    }
}

pub(crate) const fn n_operands_sum(counts: &[Option<usize>]) -> Option<usize> {
    let mut total = 0;
    let mut i = 0;
    while i < counts.len() {
        match counts[i] {
            Some(n) => total += n,
            None => return None,
        }
        i += 1;
    }
    Some(total)
}

/// The largest of `sizes`, for [`MAX_ITEMSIZE`](ElementwisePipelineImpl::MAX_ITEMSIZE).
pub(crate) const fn max_itemsize(sizes: &[usize]) -> usize {
    let mut max = 0;
    let mut i = 0;
    while i < sizes.len() {
        if sizes[i] > max {
            max = sizes[i];
        }
        i += 1;
    }
    max
}

pub(crate) const fn n_operands_mul(count: Option<usize>, n: usize) -> Option<usize> {
    match count {
        Some(count) => Some(count * n),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::*;
    use crate::storage::{ArrayStorageExt, Index, split_ranges};
    use crate::util::{array_from_fn_inline, strided_span_bytes};
    use crate::{Array, CompactArray, StorageBase};

    // ---------------------------------------------------------------------------
    // Harness
    // ---------------------------------------------------------------------------

    /// An over-aligned byte buffer whose element 0 sits `misalign` bytes in, so a region can be
    /// forced onto the unaligned (and, where [`REQUIRE_ALIGNED`], staged) path.
    struct Bytes {
        backing: Vec<u64>,
        misalign: usize,
    }
    impl Bytes {
        fn new(len: usize, misalign: usize) -> Self {
            Self {
                backing: vec![0u64; (len + misalign).div_ceil(8) + 1],
                misalign,
            }
        }
        fn ptr(&self) -> *const u8 {
            unsafe { self.backing.as_ptr().cast::<u8>().add(self.misalign) }
        }
        fn ptr_mut(&mut self) -> *mut u8 {
            unsafe { self.backing.as_mut_ptr().cast::<u8>().add(self.misalign) }
        }
        fn get<T: Copy>(&self, byte_offset: usize) -> T {
            unsafe { self.ptr().add(byte_offset).cast::<T>().read_unaligned() }
        }
        fn set<T: Copy>(&mut self, byte_offset: usize, value: T) {
            unsafe {
                self.ptr_mut()
                    .add(byte_offset)
                    .cast::<T>()
                    .write_unaligned(value)
            };
        }
    }

    /// Byte strides for a row-major array whose backing shape is `shape[d] * mult[d]`, sampling one
    /// logical element every `mult[d]` slots along dim `d`. `mult[d] == 0` broadcasts dim `d`.
    fn strided_strides(shape: &[usize], mult: &[usize], itemsize: usize) -> Vec<usize> {
        let ndim = shape.len();
        let backing = (0..ndim)
            .map(|d| shape[d] * mult[d].max(1))
            .collect::<Vec<_>>();
        let mut cstr = vec![0usize; ndim];
        let mut acc = itemsize;
        for d in (0..ndim).rev() {
            cstr[d] = acc;
            acc *= backing[d];
        }
        (0..ndim).map(|d| cstr[d] * mult[d]).collect()
    }

    /// The byte offset of every logical element of `shape`, in row-major order.
    fn offsets(shape: &[usize], strides: &[usize]) -> Vec<usize> {
        let ndim = shape.len();
        let mut out = Vec::new();
        if shape.contains(&0) {
            return out;
        }
        let mut idx = vec![0usize; ndim];
        loop {
            out.push((0..ndim).map(|d| idx[d] * strides[d]).sum::<usize>());
            let mut d = ndim;
            loop {
                if d == 0 {
                    return out;
                }
                d -= 1;
                idx[d] += 1;
                if idx[d] < shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
    }

    /// Run `lhs + rhs` over `shape` through `to_buf` and compare against a plain element-wise
    /// reference. `mults` / `misaligns` are `[dst, lhs, rhs]`; `push` selects the `out=` mode.
    #[track_caller]
    fn check_add(shape: &[usize], mults: [&[usize]; 3], misaligns: [usize; 3], push: bool) {
        type T = u32;
        let itemsize = size_of::<T>();
        let strides: [Vec<usize>; 3] =
            std::array::from_fn(|i| strided_strides(shape, mults[i], itemsize));
        let offs: [Vec<usize>; 3] = std::array::from_fn(|i| offsets(shape, &strides[i]));
        let nitems = offs[0].len();

        let mut bufs: [Bytes; 3] = std::array::from_fn(|i| {
            Bytes::new(
                strided_span_bytes(shape, &strides[i], itemsize),
                misaligns[i],
            )
        });
        // Only the elements a *broadcast* source actually exposes get a value; every logical
        // element then reads whichever backing slot its stride lands on.
        for (k, (&lhs_off, &rhs_off)) in offs[1].iter().zip(&offs[2]).enumerate() {
            bufs[1].set::<T>(lhs_off, k as T * 7 + 1);
            bufs[2].set::<T>(rhs_off, k as T * 13 + 5);
        }
        let expected = (0..nitems)
            .map(|k| bufs[1].get::<T>(offs[1][k]) + bufs[2].get::<T>(offs[2][k]))
            .collect::<Vec<T>>();

        let [dst, lhs, rhs] = &mut bufs;

        let shape_u64 = shape.iter().map(|&s| s as u64).collect::<Vec<_>>();
        let lhs_array: Array<crate::storage::PlainView<'_, T>> = unsafe {
            Array::plain_ndarray_ptr(lhs.ptr(), &shape_u64, &strides[1], T::DTYPE).unwrap()
        };
        let rhs_array: Array<crate::storage::PlainView<'_, T>> = unsafe {
            Array::plain_ndarray_ptr(rhs.ptr(), &shape_u64, &strides[2], T::DTYPE).unwrap()
        };

        let context = ReadContext::default();
        let start = vec![0; shape.len()];
        let index = Index::new(&start, shape).unwrap();

        // ---------------------------------------------------------------------------
        // A hand-written binary node over two `OperandTyped` leaves - the shape a real op takes.
        // It compiles the inner loops `INNER_LOOPS_VARIANTS[V]` asks for.
        // ---------------------------------------------------------------------------
        struct AddNode<P1, P2, const V: usize> {
            lhs: P1,
            rhs: P2,
        }
        impl<
            T: Dtyped + std::ops::Add<Output = T>,
            P1: ElementwisePipelineImpl<T>,
            P2: ElementwisePipelineImpl<T>,
            const V: usize,
        > ElementwisePipelineImpl<T> for AddNode<P1, P2, V>
        {
            const N_OPERANDS: Option<usize> = Some(2);
            const MAX_ITEMSIZE: usize =
                max_itemsize(&[size_of::<T>(), P1::MAX_ITEMSIZE, P2::MAX_ITEMSIZE]);
            const INNER_LOOPS: InnerLoops =
                InnerLoops::and_all(&[INNER_LOOPS_VARIANTS[V], P1::INNER_LOOPS, P2::INNER_LOOPS]);

            fn operands<'s>(&'s self) -> impl Iterator<Item = &'s Operand<'s>> + 's {
                self.lhs.operands().chain(self.rhs.operands())
            }
            #[inline(always)]
            unsafe fn read_bulk<const N: usize, const CONTIGUOUS: bool, S: fearless_simd::Simd>(
                &self,
                offset: usize,
                status: &mut ArithmeticStatus,
                simd: S,
            ) -> [T; N] {
                let lhs = unsafe { self.lhs.read_bulk::<N, CONTIGUOUS, _>(offset, status, simd) };
                let rhs = unsafe { self.rhs.read_bulk::<N, CONTIGUOUS, _>(offset, status, simd) };
                array_from_fn_inline(|i| lhs[i] + rhs[i])
            }
        }

        macro_rules! check_variants {
            ($($v:literal)*) => {$(
                if !cfg!(miri) || MIRI_INNER_LOOPS_VARIANTS.contains(&$v) {
                    let mut node = AddNode::<_, _, $v> {
                        lhs: lhs_array
                            .storage
                            .read_as_elementwise_pipeline::<T>(&index, &context)
                            .unwrap(),
                        rhs: rhs_array
                            .storage
                            .read_as_elementwise_pipeline::<T>(&index, &context)
                            .unwrap(),
                    };
                    let variant = INNER_LOOPS_VARIANTS[$v];
                    if push {
                        // Overwrite the previous variant's result, so one that skips an element
                        // fails.
                        for &off in &offs[0] {
                            dst.set::<T>(off, T::MAX);
                        }
                        {
                            let mut out = unsafe {
                                StridedBuf::from_raw_parts_mut(
                                    dst.ptr_mut(),
                                    shape,
                                    &strides[0],
                                    itemsize,
                                )
                            };
                            node.to_buf(&index, &context, OutBuf::push(&mut out))
                                .unwrap();
                        }
                        let got = (0..nitems)
                            .map(|k| dst.get::<T>(offs[0][k]))
                            .collect::<Vec<T>>();
                        assert_eq!(
                            got, expected,
                            "shape={shape:?} strides={strides:?} {variant:?}"
                        );
                    } else {
                        let mut buf = None;
                        node.to_buf(&index, &context, OutBuf::pull(&mut buf))
                            .unwrap();
                        let buf = buf.unwrap();
                        // The buffer picks its own layout, so walk it by its own strides.
                        let got = offsets(shape, buf.strides())
                            .into_iter()
                            .map(|off| unsafe {
                                buf.data_ptr().add(off).cast::<T>().read_unaligned()
                            })
                            .collect::<Vec<T>>();
                        assert_eq!(
                            got, expected,
                            "shape={shape:?} strides={strides:?} {variant:?}"
                        );
                    }
                }
            )*};
        }
        check_variants!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
    }

    /// Every combination of the [`InnerLoops`] flags.
    const INNER_LOOPS_VARIANTS: [InnerLoops; 16] = {
        let mut variants = [InnerLoops::STRIDED; 16];
        let mut i = 0;
        while i < 16 {
            variants[i] = InnerLoops {
                contiguous: i & 1 != 0,
                gather: i & 2 != 0,
                scatter: i & 4 != 0,
                simd_dispatch: i & 8 != 0,
            };
            i += 1;
        }
        variants
    };
    /// The [`INNER_LOOPS_VARIANTS`] Miri checks, being slow: the presets.
    const MIRI_INNER_LOOPS_VARIANTS: [usize; 4] = [0, 9, 11, 15];

    #[test]
    fn inner_loops_variants_cover_the_presets() {
        assert_eq!(INNER_LOOPS_VARIANTS[0], InnerLoops::STRIDED);
        assert_eq!(INNER_LOOPS_VARIANTS[9], InnerLoops::CONTIGUOUS);
        assert_eq!(INNER_LOOPS_VARIANTS[11], InnerLoops::DEFAULT);
        assert_eq!(INNER_LOOPS_VARIANTS[15], InnerLoops::ALL);
    }

    // ---------------------------------------------------------------------------
    // Tests
    // ---------------------------------------------------------------------------

    #[test]
    fn contiguous_c_order() {
        for push in [false, true] {
            check_add(&[3, 4], [&[1, 1]; 3], [0; 3], push);
        }
    }

    #[test]
    fn strided_operands_split_the_inner_run() {
        // Gaps along the inner dim stop the coalescing, so every operand keeps its own inner
        // stride and the non-contiguous inner loop runs.
        for push in [false, true] {
            check_add(&[3, 4], [&[1, 2], &[2, 3], &[1, 1]], [0; 3], push);
        }
    }

    #[test]
    fn misaligned_operands() {
        // A 1-byte base offset makes u32 reads unaligned - read in place where the target allows
        // it, through a scratch buffer where it does not. One operand at a time, then all three.
        for push in [false, true] {
            check_add(&[3, 4], [&[1, 1]; 3], [1, 0, 0], push);
            check_add(&[3, 4], [&[1, 1]; 3], [0, 1, 0], push);
            check_add(&[3, 4], [&[1, 1]; 3], [0, 0, 1], push);
            check_add(&[3, 4], [&[1, 1]; 3], [1, 1, 1], push);
            // Unaligned *and* strided: a gather, where it runs, has to honor the source stride.
            check_add(&[3, 4], [&[1, 2], &[2, 3], &[1, 1]], [1, 1, 1], push);
        }
    }

    #[test]
    fn broadcast_operand() {
        // A 0 stride repeats one element along the dim, both for a direct read and for a gather
        // into scratch.
        for push in [false, true] {
            check_add(&[3, 4], [&[1, 1], &[0, 1], &[1, 0]], [0; 3], push);
            check_add(&[3, 4], [&[1, 1], &[0, 1], &[1, 0]], [0, 1, 1], push);
        }
    }

    #[test]
    fn broadcast_input_filled_into_scratch() {
        // A run of at least `STAGE_BROADCAST_MIN_LEN` with every other operand contiguous: the
        // broadcast input is filled into scratch. A run longer than one chunk reuses the first fill.
        let long = if cfg!(miri) { 8200 } else { 20000 };
        for push in [false, true] {
            for n in [STAGE_BROADCAST_MIN_LEN, 100, long] {
                check_add(&[3, n], [&[1, 1], &[1, 0], &[1, 1]], [0; 3], push);
                check_add(&[3, n], [&[1, 1], &[1, 1], &[1, 0]], [0; 3], push);
                check_add(&[3, n], [&[1, 1], &[1, 1], &[1, 0]], [1, 1, 1], push);
                // Both inputs broadcast: in push mode the destination still walks the axis.
                check_add(&[3, n], [&[1, 1], &[1, 0], &[1, 0]], [0; 3], push);
            }
            // Just short of the threshold, and next to a strided input: no fill, same result.
            check_add(
                &[3, STAGE_BROADCAST_MIN_LEN - 1],
                [&[1, 1], &[1, 1], &[1, 0]],
                [0; 3],
                push,
            );
            check_add(&[3, 100], [&[1, 1], &[1, 2], &[1, 0]], [0; 3], push);
        }
    }

    #[test]
    fn single_element_input_filled_once() {
        // A zero stride along every axis, over rows that do not coalesce (the other operands skip
        // every second row): a single fill serves every run.
        for push in [false, true] {
            check_add(&[4, 100], [&[2, 1], &[0, 0], &[2, 1]], [0; 3], push);
            check_add(&[4, 100], [&[2, 1], &[2, 1], &[0, 0]], [0, 1, 1], push);
        }
    }

    #[test]
    fn contiguous_inputs_into_a_strided_output() {
        // An output strided along every dim, `out[:, ::2]`, from contiguous inputs: the run a
        // scatter loop takes. Without one, a narrow output goes through scratch for the contiguous
        // loop, once the run is long enough, and a wide one through the strided loop.
        use core::ops::{Add, Neg};

        use crate::Storage;

        fn read_into_every_other_column<S>(array: &Array<S>) -> Vec<S::Item>
        where
            S: Storage<Item: Default>,
        {
            let (rows, cols) = (array.shape()[0] as usize, array.shape()[1] as usize);
            let itemsize = size_of::<S::Item>();
            let mut dst = vec![S::Item::default(); rows * cols * 2];
            {
                // SAFETY: `dst` holds `rows` rows of `2 * cols` items.
                let mut out = unsafe {
                    StridedBuf::from_raw_parts_mut(
                        dst.as_mut_ptr().cast::<u8>(),
                        &[rows, cols],
                        &[2 * cols * itemsize, 2 * itemsize],
                        itemsize,
                    )
                };
                let index = [0..rows as u64, 0..cols as u64];
                array.to_buf_strided_into(&index, &mut out, None).unwrap();
            }
            dst.into_iter().step_by(2).collect()
        }

        for cols in [STAGE_SCATTER_MIN_LEN - 1, 100, 9000] {
            let a = ndarray::Array2::from_shape_fn((3, cols), |(i, j)| (i * cols + j) as i16 - 150);
            let b = ndarray::Array2::from_shape_fn((3, cols), |(i, j)| (i * 7 + j * 3) as i16);
            macro_rules! plain {
                ($x:expr) => {
                    Array::plain_ndarray_ref(&$x).unwrap()
                };
            }

            // Narrow outputs: a binary kernel, a unary one, and a `bool8` out of wider inputs.
            let got = read_into_every_other_column(&plain!(a).add(plain!(b)));
            let expected = a.iter().zip(&b).map(|(&x, &y)| x.wrapping_add(y));
            assert_eq!(got, expected.collect::<Vec<_>>());
            let got = read_into_every_other_column(&plain!(a).neg());
            let expected = a.iter().map(|&x| x.wrapping_neg());
            assert_eq!(got, expected.collect::<Vec<_>>());
            let af = a.mapv(f32::from);
            let bf = b.mapv(f32::from);
            let got = read_into_every_other_column(&plain!(af).less(plain!(bf)));
            let expected = af.iter().zip(&bf).map(|(&x, &y)| x < y);
            assert_eq!(
                got.iter().map(|&x| x.into()).collect::<Vec<bool>>(),
                expected.collect::<Vec<_>>()
            );

            // A wide output stays on the strided loop.
            let got = read_into_every_other_column(&plain!(af).add(plain!(bf)));
            let expected = af.iter().zip(&bf).map(|(&x, &y)| x + y);
            assert_eq!(got, expected.collect::<Vec<_>>());
        }
    }

    #[test]
    fn broadcast_input_among_several() {
        // One broadcast input among three, for an operand count known at compile time (a tuple)
        // and one only known at runtime (a `Vec`).
        use crate::ops::map_multiple;
        use crate::util::assert_array_matches;

        let (rows, cols) = (3usize, 100usize);
        let a = ndarray::Array2::from_shape_fn((rows, cols), |(i, j)| (i * cols + j) as i32);
        let b = ndarray::Array2::from_shape_fn((rows, cols), |(i, j)| (i * 7 + j * 3) as i32);
        let col = ndarray::Array2::from_shape_fn((rows, 1), |(i, _)| 1000 * (i as i32 + 1));
        let expected = ndarray::Array2::from_shape_fn((rows, cols), |(i, j)| {
            a[[i, j]] + col[[i, 0]] * b[[i, j]]
        });
        let shape = [rows as u64, cols as u64];
        let plain = |x| Array::plain_ndarray_ref(x).unwrap().broadcast(&shape);

        let tuple = (plain(&a), plain(&col), plain(&b));
        let got = map_multiple(tuple, |(x, c, y): (i32, i32, i32)| x + c * y);
        assert_array_matches(&got, &expected);

        let vec = vec![plain(&a), plain(&col), plain(&b)];
        let got = map_multiple(vec, |xs: &[i32]| xs[0] + xs[1] * xs[2]);
        assert_array_matches(&got, &expected);
    }

    #[test]
    fn inner_run_longer_than_one_chunk() {
        // Longer than `Staging::BUFFER_SIZE`, so a run is processed in several chunks and the cursors have to
        // pick up where the previous chunk left off. Miri walks every element by hand, so there it
        // only gets the misaligned case, and only just past the boundary.
        let long = if cfg!(miri) { 8200 } else { 20000 };
        for push in [false, true] {
            check_add(&[long], [&[1]; 3], [1, 1, 1], push);
            if !cfg!(miri) {
                check_add(&[long], [&[1]; 3], [0; 3], push);
                check_add(&[3, long], [&[1, 2]; 3], [1, 1, 1], push);
            }
        }
    }

    #[test]
    fn scalar_and_size_one_dims() {
        for push in [false, true] {
            check_add(&[], [&[]; 3], [0; 3], push);
            check_add(&[], [&[]; 3], [1, 1, 1], push);
            check_add(&[1, 5, 1], [&[1, 1, 1]; 3], [0; 3], push);
        }
    }

    #[test]
    fn out_layout_follows_the_operands() {
        type T = u32;
        let itemsize = size_of::<T>();
        let dtype = T::DTYPE;

        // 64 * 64 * 4 = 16 KiB, comfortably over 4096.
        let big = [64usize, 64];
        let c_strides = crate::util::default_strides_slice(&big, itemsize);
        let f_strides = [itemsize, itemsize * big[0]];
        let data = vec![0u8; big[0] * big[1] * itemsize];
        let operand = |strides: &[usize]| {
            // SAFETY: both layouts are dense over `big`, and `data` is sized for exactly that.
            let buf = unsafe { StridedBuf::from_raw_parts(data.as_ptr(), &big, strides, itemsize) };
            Operand::new_input(buf, &dtype)
        };

        let pick = |ops: &[Operand<'_>], shape: &[usize]| {
            pick_output_layout(&mut ops.iter(), shape, itemsize).0
        };

        // Every operand F-ordered -> so is the output.
        let f_ops = [operand(&f_strides), operand(&f_strides)];
        assert_eq!(pick(&f_ops, &big).as_ref(), &f_strides);

        // Every operand C-ordered -> C order, same as before the layout matching.
        let c_ops = [operand(c_strides.as_ref()), operand(c_strides.as_ref())];
        assert_eq!(pick(&c_ops, &big).as_ref(), c_strides.as_ref());

        // Operands that disagree -> fall back to C order.
        let mixed = [operand(c_strides.as_ref()), operand(&f_strides)];
        assert_eq!(pick(&mixed, &big).as_ref(), c_strides.as_ref());

        // No operands at all -> nothing walks any dim, so the whole region collapses to one
        // element and every stride is zero.
        assert_eq!(pick(&[], &big).as_ref(), &[0, 0]);

        // Small outputs stay C-ordered whatever the operands look like: 8 * 8 * 4 = 256 bytes.
        let small = [8usize, 8];
        let small_c = crate::util::default_strides_slice(&small, itemsize);
        let small_f = [itemsize, itemsize * small[0]];
        let small_data = vec![0u8; small[0] * small[1] * itemsize];
        let small_op = |strides: &[usize]| {
            // SAFETY: both layouts are dense over `small`, and `small_data` is sized for that.
            let buf = unsafe {
                StridedBuf::from_raw_parts(small_data.as_ptr(), &small, strides, itemsize)
            };
            Operand::new_input(buf, &dtype)
        };
        let small_ops = [small_op(&small_f), small_op(&small_f)];
        assert_eq!(pick(&small_ops, &small).as_ref(), small_c.as_ref());
    }

    #[test]
    fn out_layout_collapses_dims_no_operand_walks() {
        type T = u32;
        let itemsize = size_of::<T>();
        let dtype = T::DTYPE;

        let shape = [64usize, 64];
        let data = vec![0u8; shape[0] * shape[1] * itemsize];
        let pick = |strides: &[usize]| {
            // SAFETY: every layout used here stays inside `data`, sized for the full shape.
            let buf =
                unsafe { StridedBuf::from_raw_parts(data.as_ptr(), &shape, strides, itemsize) };
            let ops = [Operand::new_input(buf, &dtype)];
            let (strides, real_dims) = pick_output_layout(&mut ops.iter(), &shape, itemsize);
            (
                strides.as_ref().to_vec(),
                real_dims.into_iter().collect::<Vec<_>>(),
            )
        };

        // Broadcast along dim 0: the output holds one row, with a zero stride down dim 0, and
        // dim 1 is packed as if the shape were [1, 64].
        assert_eq!(pick(&[0, itemsize]), (vec![0, itemsize], vec![false, true]));
        // Broadcast along dim 1 instead.
        assert_eq!(pick(&[itemsize, 0]), (vec![itemsize, 0], vec![true, false]));
        // Broadcast along both: a single element.
        assert_eq!(pick(&[0, 0]), (vec![0, 0], vec![false, false]));
        // Nothing broadcast -> nothing collapses.
        assert_eq!(
            pick(&[itemsize * 64, itemsize]),
            (vec![itemsize * 64, itemsize], vec![true, true])
        );
    }

    #[test]
    fn out_layout_ignores_dims_the_operand_does_not_walk() {
        type T = u32;
        let itemsize = size_of::<T>();
        let dtype = T::DTYPE;

        let shape = [64usize, 64];
        let c_strides = crate::util::default_strides_slice(&shape, itemsize);
        let f_strides = [itemsize, itemsize * shape[0]];
        let data = vec![0u8; shape[0] * shape[1] * itemsize];
        // Two operands: the first is broadcast along one dim, the second walks both so no dim
        // collapses and the layout question is really about the dim *order*.
        let pick = |broadcast: &[usize], dense: &[usize]| {
            // SAFETY: every layout used here stays inside `data`, sized for the full shape.
            let buf = |strides: &[usize]| unsafe {
                StridedBuf::from_raw_parts(data.as_ptr(), &shape, strides, itemsize)
            };
            let ops = [
                Operand::new_input(buf(broadcast), &dtype),
                Operand::new_input(buf(dense), &dtype),
            ];
            let (strides, real_dims) = pick_output_layout(&mut ops.iter(), &shape, itemsize);
            assert!(real_dims.all());
            strides
        };

        // Broadcast along dim 0. Dim 1 is the only one the first operand walks, so it belongs
        // innermost - C order, not the F order a raw sort by stride would pick for a 0.
        assert_eq!(
            pick(&[0, itemsize], c_strides.as_ref()).as_ref(),
            c_strides.as_ref()
        );
        // Broadcast along dim 1 instead: now dim 0 is the walked one, so it goes innermost.
        assert_eq!(pick(&[itemsize, 0], &f_strides).as_ref(), &f_strides);

        // An extent-1 dim carries no preference either, whatever stride it happens to hold, so a
        // junk stride there must not flip the layout of the dims that do matter.
        let shape1 = [1usize, 64, 64];
        let c_strides1 = crate::util::default_strides_slice(&shape1, itemsize);
        // SAFETY: dim 0 has extent 1, so its stride is never stepped; the rest is dense in `data`.
        let buf = unsafe {
            StridedBuf::from_raw_parts(
                data.as_ptr(),
                &shape1,
                &[1, itemsize * 64, itemsize],
                itemsize,
            )
        };
        let ops = [Operand::new_input(buf, &dtype)];
        assert_eq!(
            pick_output_layout(&mut ops.iter(), &shape1, itemsize)
                .0
                .as_ref(),
            c_strides1.as_ref()
        );
    }

    #[test]
    fn prop_matches_elementwise_reference() {
        // Random ranks, extents, per-operand gaps/broadcasts and base misalignments: whatever dim
        // order, coalescing, staging and chunking `to_buf` picks, the result must be the plain
        // element-wise sum.
        use proptest::prelude::*;
        use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

        let strategy = (0usize..=3).prop_flat_map(|ndim| {
            (
                prop::collection::vec(1usize..=4, ndim),
                prop::collection::vec(1usize..=2, ndim), // dst must not broadcast
                prop::collection::vec(0usize..=2, ndim),
                prop::collection::vec(0usize..=2, ndim),
                prop::collection::vec(0usize..=1, 3),
                any::<bool>(),
            )
        });
        let mut seed = [0u8; 32];
        seed[..8].copy_from_slice(&0x1E4Fu64.to_le_bytes());
        TestRunner::new_with_rng(
            Config {
                cases: if cfg!(miri) { 16 } else { 256 },
                failure_persistence: None,
                ..Config::default()
            },
            TestRng::from_seed(RngAlgorithm::ChaCha, &seed),
        )
        .run(&strategy, |(shape, m0, m1, m2, misaligns, push)| {
            let misaligns = [misaligns[0], misaligns[1], misaligns[2]];
            check_add(&shape, [&m0, &m1, &m2], misaligns, push);
            Ok(())
        })
        .unwrap();
    }

    // ---------------------------------------------------------------------------
    // End to end: real storage chains driven through the pipeline
    // ---------------------------------------------------------------------------

    /// Run `storage` through the element-wise pipeline over `index` and return the elements in
    /// row-major order, both in pull mode and pushed into a strided destination.
    #[track_caller]
    fn pipeline_elements<S, T>(storage: &S, index: &[Range<u64>]) -> Vec<T>
    where
        S: StorageBase,
        T: Dtyped + std::fmt::Debug + PartialEq,
    {
        let context = ReadContext::default();
        let shape = index
            .iter()
            .map(|r| (r.end - r.start) as usize)
            .collect::<Vec<_>>();
        let nitems = shape.iter().product::<usize>();
        let itemsize = size_of::<T>();
        let (start, size) = split_ranges(index);
        let index = Index::new(&start, &size).unwrap();

        // Pull mode picks its own layout - and collapses any dim no operand walks to a single
        // element with a zero stride - so read the result back through the strides it hands out.
        let pulled = {
            let mut buf = None;
            storage
                .read_as_elementwise_pipeline::<T>(&index, &context)
                .unwrap()
                .to_buf(&index, &context, OutBuf::pull(&mut buf))
                .unwrap();
            let buf = buf.unwrap();
            offsets(&shape, buf.strides())
                .into_iter()
                .map(|off| unsafe { buf.data_ptr().add(off).cast::<T>().read_unaligned() })
                .collect::<Vec<T>>()
        };

        // Push into a destination with a gap along every dim, so the walk cannot coalesce it into
        // one contiguous run and the strided write path runs too.
        let mults = vec![2usize; shape.len()];
        let dst_strides = strided_strides(&shape, &mults, itemsize);
        let mut dst = Bytes::new(strided_span_bytes(&shape, &dst_strides, itemsize), 0);
        {
            let mut out = unsafe {
                StridedBuf::from_raw_parts_mut(dst.ptr_mut(), &shape, &dst_strides, itemsize)
            };
            storage
                .read_as_elementwise_pipeline::<T>(&index, &context)
                .unwrap()
                .to_buf(&index, &context, OutBuf::push(&mut out))
                .unwrap();
        }
        let pushed = offsets(&shape, &dst_strides)
            .into_iter()
            .map(|off| dst.get::<T>(off))
            .collect::<Vec<T>>();

        assert_eq!(pulled.len(), nitems);
        assert_eq!(pulled, pushed, "pull and push modes disagree");
        pulled
    }

    /// The elements `read_data` produces for the same region - the reference every pipeline run is
    /// checked against.
    fn read_data_elements<S, T>(storage: &S, index: &[Range<u64>]) -> Vec<T>
    where
        S: StorageBase,
        T: Dtyped,
    {
        let context = ReadContext::default();
        let shape = index
            .iter()
            .map(|r| (r.end - r.start) as usize)
            .collect::<Vec<_>>();
        let (start, size) = split_ranges(index);
        let buf = storage
            .read_data_pull(&Index::new(&start, &size).unwrap(), &context)
            .unwrap();
        offsets(&shape, buf.strides())
            .into_iter()
            .map(|off| unsafe { buf.data_ptr().add(off).cast::<T>().read_unaligned() })
            .collect::<Vec<T>>()
    }

    fn full_index(shape: &[u64]) -> Vec<Range<u64>> {
        shape.iter().map(|&s| 0..s).collect()
    }

    /// What the pipeline built for `storage` declares as its operand count, and how many operands
    /// it actually walks: one per separate leaf, a direct measure of how far the chain fused.
    fn operand_counts<S, T>(storage: &S, index: &[Range<u64>]) -> (Option<usize>, usize)
    where
        S: StorageBase,
        T: Dtyped,
    {
        fn declared<T, P: ElementwisePipelineImpl<T>>(_pipeline: &P) -> Option<usize> {
            P::N_OPERANDS
        }
        let context = ReadContext::default();
        let (start, size) = split_ranges(index);
        let pipeline = storage
            .read_as_elementwise_pipeline::<T>(&Index::new(&start, &size).unwrap(), &context)
            .unwrap();
        (declared::<T, _>(&pipeline), pipeline.operands().count())
    }

    /// How many operands the pipeline walks, checking `N_OPERANDS` against it along the way - so
    /// every `operand_count` assertion below also pins down the declared constant.
    #[track_caller]
    fn operand_count<S, T>(storage: &S, index: &[Range<u64>]) -> usize
    where
        S: StorageBase,
        T: Dtyped,
    {
        let (declared, walked) = operand_counts::<S, T>(storage, index);
        assert!(
            declared.is_none_or(|n| n == walked),
            "N_OPERANDS is {declared:?} but operands() yields {walked}"
        );
        walked
    }

    #[test]
    fn source_default_matches_read_data() {
        // The default `read_as_elementwise_pipeline`: a storage that does not
        // decompose reads its region once and presents itself as a single operand.
        let nd = ndarray::Array2::from_shape_fn((5, 7), |(i, j)| (i * 7 + j) as f32);
        let arr = Array::compact_ndarray(&nd).unwrap();
        let index = full_index(arr.storage.shape());
        assert_eq!(
            pipeline_elements::<_, f32>(&arr.storage, &index),
            read_data_elements::<_, f32>(&arr.storage, &index),
        );
    }

    #[test]
    fn op1_and_op2_chains_match_read_data() {
        use core::ops::{Add, Mul, Neg};

        // A fresh pair of arrays per chain: `Array<Compact<..>>` owns its blocks and is not `Clone`.
        let a = || {
            let nd = ndarray::Array2::from_shape_fn((6, 9), |(i, j)| (i * 9 + j) as f32);
            Array::compact_ndarray(&nd).unwrap()
        };
        let b = || {
            let nd = ndarray::Array2::from_shape_fn((6, 9), |(i, j)| (i as f32) - (j as f32) * 0.5);
            Array::compact_ndarray(&nd).unwrap()
        };

        // Op1 over one leaf, Op2 over two, and Op1/Op2 stacked - three leaves under three nodes,
        // which only fuses into one pass if every node keeps its inputs as separate operands.
        let op1 = a().neg();
        let op2 = a().add(b());
        let nested = a().add(b()).neg().mul(a());

        // The whole point: each op keeps its inputs as separate operands, so a chain of n leaves
        // is walked as n operands in a single pass rather than collapsing into one buffered read.
        let index = full_index(&[6u64, 9]);
        assert_eq!(operand_count::<_, f32>(&op1.storage, &index), 1);
        assert_eq!(operand_count::<_, f32>(&op2.storage, &index), 2);
        assert_eq!(operand_count::<_, f32>(&nested.storage, &index), 3);

        for index in [vec![0..6, 0..9], vec![1..5, 2..8]] {
            assert_eq!(
                pipeline_elements::<_, f32>(&op1.storage, &index),
                read_data_elements::<_, f32>(&op1.storage, &index),
                "op1 index={index:?}"
            );
            assert_eq!(
                pipeline_elements::<_, f32>(&op2.storage, &index),
                read_data_elements::<_, f32>(&op2.storage, &index),
                "op2 index={index:?}"
            );
            assert_eq!(
                pipeline_elements::<_, f32>(&nested.storage, &index),
                read_data_elements::<_, f32>(&nested.storage, &index),
                "nested index={index:?}"
            );
        }
    }

    #[test]
    fn op2_over_a_plain_strided_view_stays_zero_copy() {
        use core::ops::Add;

        // `Plain` lends a view of its own buffer, so each leaf keeps the source strides - here a
        // reversed-dim view, whose operand is strided but never copied.
        let nd_a = ndarray::Array2::from_shape_fn((4, 6), |(i, j)| (i * 6 + j) as i32);
        let nd_b = ndarray::Array2::from_shape_fn((4, 6), |(i, j)| (i as i32) * 100 + j as i32);
        let nd_b_t = nd_b.t();
        let a = Array::plain_ndarray_ref(&nd_a).unwrap();
        let b = Array::plain_ndarray_ref(&nd_b_t).unwrap();
        let sum = a.add(b.permute_dims(&[1, 0]));
        let index = full_index(sum.storage.shape());
        assert_eq!(
            pipeline_elements::<_, i32>(&sum.storage, &index),
            read_data_elements::<_, i32>(&sum.storage, &index),
        );

        // Both operands point straight into the two ndarrays: nothing was copied, and the
        // permuted one contributes its remapped strides rather than a repacked buffer.
        let context = ReadContext::default();
        let (start, size) = split_ranges(&index);
        let pipeline = sum
            .storage
            .read_as_elementwise_pipeline::<i32>(&Index::new(&start, &size).unwrap(), &context)
            .unwrap();
        let sources = [
            nd_a.as_ptr().cast::<u8>() as usize,
            nd_b.as_ptr().cast::<u8>() as usize,
        ];
        let operand_ptrs = pipeline
            .operands()
            .map(|operand| operand.base_ptr() as usize)
            .collect::<Vec<_>>();
        assert_eq!(operand_ptrs.len(), 2);
        for (&ptr, &src) in operand_ptrs.iter().zip(&sources) {
            let span = nd_a.len() * size_of::<i32>();
            assert!(
                (src..src + span).contains(&ptr),
                "operand at {ptr:#x} is a copy, not a view into {src:#x}"
            );
        }
    }

    #[test]
    fn op2_dtype_mismatch_is_rejected() {
        use core::ops::Add;

        let nd = ndarray::Array1::from_vec(vec![1.0f32, 2.0, 3.0]);
        let sum = Array::compact_ndarray(&nd)
            .unwrap()
            .add(Array::compact_ndarray(&nd).unwrap());
        let index = full_index(sum.storage.shape());
        let context = ReadContext::default();
        let (start, size) = split_ranges(&index);
        assert!(
            sum.storage
                .read_as_elementwise_pipeline::<i64>(&Index::new(&start, &size).unwrap(), &context)
                .is_err()
        );
    }

    /// An `Array` broadcasting one `f32` across a 4x5 region.
    fn scalar_4x5(value: f32) -> Array<crate::storage::scalar::Scalar<f32>> {
        Array::from_storage(crate::storage::scalar::Scalar::new(value, &[4, 5]).unwrap())
    }

    #[test]
    fn scalar_pipeline_has_no_operands() {
        // A `Scalar` has nothing to walk, so it contributes zero operands and the destination alone
        // drives the walk - both standalone and as one side of an `Op2`.
        use core::ops::Add;

        let scalar = scalar_4x5(7.0);
        let index = full_index(scalar.storage.shape());
        assert_eq!(operand_count::<_, f32>(&scalar.storage, &index), 0);
        assert_eq!(
            pipeline_elements::<_, f32>(&scalar.storage, &index),
            vec![7.0f32; 20],
        );

        let nd = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (i * 5 + j) as f32);
        let sum = Array::compact_ndarray(&nd).unwrap().add(scalar_4x5(7.0));
        assert_eq!(operand_count::<_, f32>(&sum.storage, &index), 1);
        assert_eq!(
            pipeline_elements::<_, f32>(&sum.storage, &index),
            read_data_elements::<_, f32>(&sum.storage, &index),
        );
    }

    /// `read_data` in pull mode, as `(strides, elements)` read back through those strides.
    fn pull_strides_and_elements<S, T>(storage: &S, index: &[Range<u64>]) -> (Vec<usize>, Vec<T>)
    where
        S: StorageBase,
        T: Dtyped,
    {
        let context = ReadContext::default();
        let shape = index
            .iter()
            .map(|r| (r.end - r.start) as usize)
            .collect::<Vec<_>>();
        let (start, size) = split_ranges(index);
        let buf = storage
            .read_data_pull(&Index::new(&start, &size).unwrap(), &context)
            .unwrap();
        let elements = offsets(&shape, buf.strides())
            .into_iter()
            .map(|off| unsafe { buf.data_ptr().add(off).cast::<T>().read_unaligned() })
            .collect::<Vec<T>>();
        (buf.strides().to_vec(), elements)
    }

    #[test]
    fn pull_collapses_broadcast_dims() {
        // A `Neg` over a [1, 1] input broadcast to [4, 5]: no operand steps along either dim, so
        // the pull computes one element and hands the region back with all-zero strides rather
        // than writing the same value 20 times.
        use core::ops::Neg;

        let nd = ndarray::Array2::from_shape_fn((1, 1), |_| 3.0f32);
        let neg = Array::compact_ndarray(&nd)
            .unwrap()
            .broadcast(&[4, 5])
            .neg();
        let index = full_index(neg.storage.shape());

        let (strides, elements) = pull_strides_and_elements::<_, f32>(&neg.storage, &index);
        assert_eq!(strides, vec![0, 0]);
        assert_eq!(elements, vec![-3.0f32; 20]);
    }

    #[test]
    fn pull_collapses_only_the_broadcast_dim() {
        // Broadcast along dim 1 alone: dim 0 is still walked, so only dim 1 collapses.
        use core::ops::Neg;

        let nd = ndarray::Array2::from_shape_fn((4, 1), |(i, _)| i as f32);
        let neg = Array::compact_ndarray(&nd)
            .unwrap()
            .broadcast(&[4, 5])
            .neg();
        let index = full_index(neg.storage.shape());

        let (strides, elements) = pull_strides_and_elements::<_, f32>(&neg.storage, &index);
        assert_eq!(strides, vec![size_of::<f32>(), 0]);
        let expected = (0..4).flat_map(|i| [-(i as f32); 5]).collect::<Vec<_>>();
        assert_eq!(elements, expected);
    }

    #[test]
    fn pull_collapses_a_scalar_only_pipeline() {
        // A `Scalar` contributes no operands at all, so every dim collapses.
        use core::ops::Neg;

        let neg = scalar_4x5(7.0).neg();
        let index = full_index(neg.storage.shape());

        let (strides, elements) = pull_strides_and_elements::<_, f32>(&neg.storage, &index);
        assert_eq!(strides, vec![0, 0]);
        assert_eq!(elements, vec![-7.0f32; 20]);
    }

    #[test]
    fn pull_keeps_dims_any_operand_walks() {
        // One side broadcast, the other not: the walked side keeps every dim real.
        use core::ops::Add;

        let lhs = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (i * 5 + j) as f32);
        let rhs = ndarray::Array2::from_shape_fn((1, 1), |_| 100.0f32);
        let sum = Array::compact_ndarray(&lhs)
            .unwrap()
            .add(Array::compact_ndarray(&rhs).unwrap().broadcast(&[4, 5]));
        let index = full_index(sum.storage.shape());

        let (strides, elements) = pull_strides_and_elements::<_, f32>(&sum.storage, &index);
        assert!(strides.iter().all(|&s| s != 0), "{strides:?}");
        let expected = (0..20).map(|k| k as f32 + 100.0).collect::<Vec<_>>();
        assert_eq!(elements, expected);
    }

    #[test]
    fn push_never_collapses() {
        // The caller owns the destination in push mode, so every element of it gets written even
        // when nothing walks the dim.
        use core::ops::Neg;

        let nd = ndarray::Array2::from_shape_fn((1, 1), |_| 3.0f32);
        let neg = Array::compact_ndarray(&nd)
            .unwrap()
            .broadcast(&[4, 5])
            .neg();
        let index = full_index(neg.storage.shape());

        let itemsize = size_of::<f32>();
        let shape = [4usize, 5];
        let strides = crate::util::default_strides_slice(&shape, itemsize);
        let mut dst = Bytes::new(20 * itemsize, 0);
        let context = ReadContext::default();
        {
            let mut out = unsafe {
                StridedBuf::from_raw_parts_mut(dst.ptr_mut(), &shape, strides.as_ref(), itemsize)
            };
            let (start, size) = split_ranges(&index);
            neg.storage
                .read_data_push(&Index::new(&start, &size).unwrap(), &context, &mut out)
                .unwrap();
        }
        let written = (0..20)
            .map(|k| dst.get::<f32>(k * itemsize))
            .collect::<Vec<_>>();
        assert_eq!(written, vec![-3.0f32; 20]);
    }

    #[test]
    fn where_pipeline_keeps_three_operands() {
        let nd_c = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| {
            crate::scalar::bool8::from((i + j) % 2 == 0)
        });
        let nd_x = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (i * 5 + j) as i32);
        let nd_y = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| -((i * 5 + j) as i32));
        let selected = Array::compact_ndarray(&nd_c).unwrap().select(
            Array::compact_ndarray(&nd_x).unwrap(),
            Array::compact_ndarray(&nd_y).unwrap(),
        );
        let index = full_index(selected.storage.shape());
        assert_eq!(operand_count::<_, i32>(&selected.storage, &index), 3);
        assert_eq!(
            pipeline_elements::<_, i32>(&selected.storage, &index),
            read_data_elements::<_, i32>(&selected.storage, &index),
        );
    }

    #[test]
    fn into_type_forwards_the_pipeline() {
        // A pure re-tag, so it must hand the inner pipeline through untouched rather than fall back
        // to buffering it into one operand.
        use core::ops::Add;

        let nd_a = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (i * 5 + j) as f32);
        let nd_b = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (j * 4 + i) as f32);
        let sum = Array::compact_ndarray(&nd_a)
            .unwrap()
            .add(Array::compact_ndarray(&nd_b).unwrap());
        let index = full_index(sum.storage.shape());
        let expected = read_data_elements::<_, f32>(&sum.storage, &index);

        let re_typed = crate::ops::IntoType::<_, crate::TypeDyn>::new_array(sum).unwrap();
        assert_eq!(operand_count::<_, f32>(&re_typed.storage, &index), 2);
        assert_eq!(
            pipeline_elements::<_, f32>(&re_typed.storage, &index),
            expected
        );
    }

    // ---------------------------------------------------------------------------
    // Array sequences: every array of the sequence keeps its own operands
    // ---------------------------------------------------------------------------

    /// Three 4x5 `Compact` arrays with distinct contents.
    fn three_arrays() -> [CompactArray<i32>; 3] {
        std::array::from_fn(|k| {
            let nd = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| {
                (i * 5 + j) as i32 * (k as i32 + 1)
            });
            Array::compact_ndarray(&nd).unwrap()
        })
    }

    #[test]
    fn map_multiple_keeps_one_operand_per_array() {
        // One operand per array in the sequence, for each `ArraySequence` shape: a fixed-length
        // array, a `Vec`, a borrowed slice, and a heterogeneous tuple.
        let index = full_index(&[4u64, 5]);

        let fixed = crate::ops::map_multiple(three_arrays(), |xs: [i32; 3]| xs[0] + xs[1] + xs[2]);
        assert_eq!(operand_count::<_, i32>(&fixed.storage, &index), 3);
        assert_eq!(
            pipeline_elements::<_, i32>(&fixed.storage, &index),
            read_data_elements::<_, i32>(&fixed.storage, &index),
        );

        let owned = crate::ops::map_multiple(
            three_arrays().into_iter().collect::<Vec<_>>(),
            |xs: &[i32]| xs.iter().sum::<i32>(),
        );
        assert_eq!(operand_count::<_, i32>(&owned.storage, &index), 3);
        assert_eq!(
            pipeline_elements::<_, i32>(&owned.storage, &index),
            read_data_elements::<_, i32>(&owned.storage, &index),
        );

        let arrays = three_arrays();
        let borrowed = crate::ops::map_multiple(&arrays[..], |xs: &[i32]| xs.iter().sum::<i32>());
        assert_eq!(operand_count::<_, i32>(&borrowed.storage, &index), 3);
        assert_eq!(
            pipeline_elements::<_, i32>(&borrowed.storage, &index),
            read_data_elements::<_, i32>(&borrowed.storage, &index),
        );

        let fixed_ref = crate::ops::map_multiple(&arrays, |xs: [i32; 3]| xs[0] * 2 - xs[2]);
        assert_eq!(operand_count::<_, i32>(&fixed_ref.storage, &index), 3);
        assert_eq!(
            pipeline_elements::<_, i32>(&fixed_ref.storage, &index),
            read_data_elements::<_, i32>(&fixed_ref.storage, &index),
        );
    }

    #[test]
    fn map_multiple_over_a_tuple_of_mixed_dtypes() {
        let index = full_index(&[4u64, 5]);
        let nd_i = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (i * 5 + j) as i32);
        let nd_f = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (i as f32) - (j as f32) * 0.25);
        let nd_b = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| {
            crate::scalar::bool8::from((i + j) % 2 == 0)
        });
        let mixed = crate::ops::map_multiple(
            (
                Array::compact_ndarray(&nd_i).unwrap(),
                Array::compact_ndarray(&nd_f).unwrap(),
                Array::compact_ndarray(&nd_b).unwrap(),
            ),
            |(x, y, flag): (i32, f32, crate::scalar::bool8)| {
                if flag.into() { x as f32 + y } else { y }
            },
        );
        assert_eq!(operand_count::<_, f32>(&mixed.storage, &index), 3);
        assert_eq!(
            pipeline_elements::<_, f32>(&mixed.storage, &index),
            read_data_elements::<_, f32>(&mixed.storage, &index),
        );
    }

    #[test]
    fn map_multiple_fuses_with_the_ops_below_it() {
        // Each sequence element is itself an `Op2`, so the sequence must hand *both* of each
        // element's operands through: 3 arrays x 2 leaves = 6 operands in one pass.
        use core::ops::Add;

        let index = full_index(&[4u64, 5]);
        let sums = three_arrays().map(|arr| {
            let nd = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (j * 4 + i) as i32);
            arr.add(Array::compact_ndarray(&nd).unwrap())
        });
        let mapped = crate::ops::map_multiple(sums, |xs: [i32; 3]| xs[0] ^ xs[1] ^ xs[2]);
        assert_eq!(operand_count::<_, i32>(&mapped.storage, &index), 6);
        assert_eq!(
            pipeline_elements::<_, i32>(&mapped.storage, &index),
            read_data_elements::<_, i32>(&mapped.storage, &index),
        );
    }

    /// The declared `N_OPERANDS` for a pipeline over `storage`.
    #[track_caller]
    fn declared_n_operands<S, T>(storage: &S, index: &[Range<u64>]) -> Option<usize>
    where
        S: StorageBase,
        T: Dtyped,
    {
        operand_counts::<S, T>(storage, index).0
    }

    /// The declared `MAX_ITEMSIZE` for a pipeline over `storage`.
    fn declared_max_itemsize<S, T>(storage: &S, index: &[Range<u64>]) -> usize
    where
        S: StorageBase,
        T: Dtyped,
    {
        fn declared<T, P: ElementwisePipelineImpl<T>>(_pipeline: &P) -> usize {
            P::MAX_ITEMSIZE
        }
        let context = ReadContext::default();
        let (start, size) = split_ranges(index);
        let pipeline = storage
            .read_as_elementwise_pipeline::<T>(&Index::new(&start, &size).unwrap(), &context)
            .unwrap();
        declared::<T, _>(&pipeline)
    }

    #[test]
    fn max_itemsize_is_the_widest_value_in_the_pipeline() {
        use core::ops::Add;

        let index = full_index(&[4u64, 5]);
        let arr = || {
            let nd = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (i * 5 + j) as i64);
            Array::compact_ndarray(&nd).unwrap()
        };

        let leaf = arr();
        assert_eq!(declared_max_itemsize::<_, i64>(&leaf.storage, &index), 8);

        // Narrowing: the i64 inputs and sum are wider than the output.
        let narrowed = arr().add(arr()).cast::<i32>();
        assert_eq!(
            declared_max_itemsize::<_, i32>(&narrowed.storage, &index),
            8
        );

        // Widening: the output is the widest.
        let widened = arr().cast::<i8>().cast::<i16>();
        assert_eq!(declared_max_itemsize::<_, i16>(&widened.storage, &index), 8);
        let widened = scalar_4x5(1.0).cast::<f64>();
        assert_eq!(declared_max_itemsize::<_, f64>(&widened.storage, &index), 8);

        let mixed = Array::compact_ndarray(&ndarray::Array2::from_elem(
            (4, 5),
            crate::scalar::bool8::TRUE,
        ))
        .unwrap()
        .select(arr().cast::<i16>(), arr().cast::<i16>());
        assert_eq!(declared_max_itemsize::<_, i16>(&mixed.storage, &index), 8);

        let mapped = crate::ops::map_multiple(
            [arr().cast::<i16>(), arr().cast::<i16>()],
            |xs: [i16; 2]| xs[0] as i8,
        );
        assert_eq!(declared_max_itemsize::<_, i8>(&mapped.storage, &index), 8);
    }

    /// The declared `INNER_LOOPS` for a pipeline over `storage`.
    fn declared_inner_loops<S, T>(storage: &S) -> InnerLoops
    where
        S: StorageBase,
        T: Dtyped,
    {
        fn declared<T, P: ElementwisePipelineImpl<T>>(_pipeline: &P) -> InnerLoops {
            P::INNER_LOOPS
        }
        let context = ReadContext::default();
        let (start, size) = split_ranges(&full_index(storage.shape()));
        let pipeline = storage
            .read_as_elementwise_pipeline::<T>(&Index::new(&start, &size).unwrap(), &context)
            .unwrap();
        declared::<T, _>(&pipeline)
    }

    #[test]
    fn inner_loops_and() {
        let (all, default, contiguous, strided) = (
            InnerLoops::ALL,
            InnerLoops::DEFAULT,
            InnerLoops::CONTIGUOUS,
            InnerLoops::STRIDED,
        );
        assert_eq!(all.and(all), all);
        assert_eq!(all.and(default), default);
        assert_eq!(default.and(contiguous), contiguous);
        assert_eq!(contiguous.and(default), contiguous);
        assert_eq!(contiguous.and(strided), strided);
        assert_eq!(InnerLoops::and_all(&[]), all);
        assert_eq!(InnerLoops::and_all(&[all, contiguous, default]), contiguous);
        assert_eq!(InnerLoops::and_all(&[all, strided, contiguous]), strided);

        let no_dispatch = InnerLoops {
            simd_dispatch: false,
            ..all
        };
        let only_scatter = InnerLoops {
            scatter: true,
            ..strided
        };
        assert_eq!(
            no_dispatch.and(only_scatter),
            InnerLoops {
                contiguous: false,
                gather: false,
                scatter: true,
                simd_dispatch: false,
            }
        );
    }

    #[test]
    fn inner_loops_are_the_and_of_the_kernels() {
        use core::ops::{Add, Neg};

        let (all, default, contiguous, strided) = (
            InnerLoops::ALL,
            InnerLoops::DEFAULT,
            InnerLoops::CONTIGUOUS,
            InnerLoops::STRIDED,
        );
        let arr = || {
            let nd = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (i * 5 + j) as f32);
            Array::compact_ndarray(&nd).unwrap()
        };
        let cond = || {
            let nd = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| {
                crate::scalar::bool8::from((i + j) % 2 == 0)
            });
            Array::compact_ndarray(&nd).unwrap()
        };
        macro_rules! check {
            ($array:expr, $T:ty, $expected:expr) => {
                assert_eq!(
                    declared_inner_loops::<_, $T>(&$array.storage),
                    $expected,
                    "{}",
                    stringify!($array)
                );
            };
        }

        // Leaves ask for nothing, so a pipeline is as wide as its kernels.
        check!(arr(), f32, all);
        check!(scalar_4x5(1.0), f32, all);
        check!(arr().neg(), f32, default);
        check!(arr().cast::<f64>(), f64, default);
        check!(arr().map(|x| x * 2.0), f32, default);

        // Binary kernels leave out the gather loop, libm kernels everything but the strided one.
        check!(arr().add(arr()), f32, contiguous);
        check!(arr().greater(arr()), crate::scalar::bool8, contiguous);
        check!(arr().pow(arr()), f32, strided);
        check!(arr().exp(), f32, strided);
        check!(arr().log10(), f32, strided);

        // A binary kernel with a scalar operand keeps the binary kernel's loops.
        check!(arr() + 2.0f32, f32, contiguous);
        check!(2.0f32 - arr(), f32, contiguous);

        // A node gets the variants all of its kernels ask for.
        check!(arr().add(arr()).neg(), f32, contiguous);
        check!(arr().neg().add(arr().neg()), f32, contiguous);
        check!(arr().add(arr()).sin(), f32, strided);
        check!(arr().add(arr().ln()), f32, strided);
        check!(arr().cast::<f64>().neg(), f64, default);
        check!(arr().clamp(arr(), arr()), f32, contiguous);
        check!(arr().clamp(arr().cos(), arr()), f32, strided);
        check!(cond().select(arr(), arr()), f32, contiguous);
        check!(arr().less(arr()).select(arr().tan(), arr()), f32, strided);

        // Sequences: the variants every array's pipeline asks for.
        let f = |xs: [f32; 2]| xs[0] + xs[1];
        check!(crate::ops::map_multiple([arr(), arr()], f), f32, default);
        check!(
            crate::ops::map_multiple([arr().exp(), arr().exp()], f),
            f32,
            strided
        );
        let f = |(x, y): (f32, f32)| x + y;
        check!(
            crate::ops::map_multiple((arr(), arr().neg()), f),
            f32,
            default
        );
        check!(
            crate::ops::map_multiple((arr(), arr().add(arr())), f),
            f32,
            contiguous
        );
        check!(
            crate::ops::map_multiple((arr().atan(), arr()), f),
            f32,
            strided
        );
        let f = |xs: &[f32]| xs[0];
        check!(
            crate::ops::map_multiple(vec![arr(), arr()], f),
            f32,
            default
        );
        check!(
            crate::ops::map_multiple(vec![arr().asin()], f),
            f32,
            strided
        );
    }

    #[test]
    fn n_operands_is_known_unless_a_sequence_length_is_not() {
        use core::ops::{Add, Mul, Neg};

        let index = full_index(&[4u64, 5]);
        let compact = || {
            let nd = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| (i * 5 + j) as i32);
            Array::compact_ndarray(&nd).unwrap()
        };
        let flags = || {
            let nd = ndarray::Array2::from_shape_fn((4, 5), |(i, j)| {
                crate::scalar::bool8::from((i + j) % 2 == 0)
            });
            Array::compact_ndarray(&nd).unwrap()
        };

        // Anything built from a fixed set of operands knows its count statically.
        let scalar = scalar_4x5(1.0);
        assert_eq!(
            declared_n_operands::<_, f32>(&scalar.storage, &index),
            Some(0)
        );

        let leaf = compact();
        assert_eq!(
            declared_n_operands::<_, i32>(&leaf.storage, &index),
            Some(1)
        );

        let op1 = compact().neg();
        assert_eq!(declared_n_operands::<_, i32>(&op1.storage, &index), Some(1));

        let op2 = compact().add(compact());
        assert_eq!(declared_n_operands::<_, i32>(&op2.storage, &index), Some(2));

        let nested = compact().add(compact()).neg().mul(compact());
        assert_eq!(
            declared_n_operands::<_, i32>(&nested.storage, &index),
            Some(3)
        );

        let selected = flags().select(compact(), compact());
        assert_eq!(
            declared_n_operands::<_, i32>(&selected.storage, &index),
            Some(3)
        );

        // `map_multiple` multiplies the per-array count through a fixed-length sequence...
        let fixed = crate::ops::map_multiple(three_arrays(), |xs: [i32; 3]| xs[0] + xs[1] + xs[2]);
        assert_eq!(
            declared_n_operands::<_, i32>(&fixed.storage, &index),
            Some(3)
        );

        let fused = crate::ops::map_multiple(
            three_arrays().map(|arr| arr.add(compact())),
            |xs: [i32; 3]| xs[0] ^ xs[1] ^ xs[2],
        );
        assert_eq!(
            declared_n_operands::<_, i32>(&fused.storage, &index),
            Some(6)
        );

        // ...and sums the per-element counts through a tuple: 1 + 1 + 2.
        let tuple = crate::ops::map_multiple(
            (compact(), compact().neg(), compact().add(compact())),
            |(a, b, c): (i32, i32, i32)| a + b + c,
        );
        assert_eq!(
            declared_n_operands::<_, i32>(&tuple.storage, &index),
            Some(4)
        );

        // A `Vec` or slice sequence only knows its length at runtime, and that `None` propagates
        // up through every node above it.
        let owned = crate::ops::map_multiple(
            three_arrays().into_iter().collect::<Vec<_>>(),
            |xs: &[i32]| xs.iter().sum::<i32>(),
        );
        assert_eq!(operand_counts::<_, i32>(&owned.storage, &index), (None, 3));

        let arrays = three_arrays();
        let borrowed = crate::ops::map_multiple(&arrays[..], |xs: &[i32]| xs.iter().sum::<i32>());
        assert_eq!(
            operand_counts::<_, i32>(&borrowed.storage, &index),
            (None, 3)
        );

        let above = borrowed.neg().add(compact());
        assert_eq!(operand_counts::<_, i32>(&above.storage, &index), (None, 4));
    }

    #[test]
    fn wide_static_sequence() {
        // `to_buf`'s dispatch table instantiates `to_buf_impl::<_, N>` for operand counts up to
        // sixteen (the destination included) and hands anything wider to `to_buf_impl_dyn`. Both
        // sides of that boundary are reachable with a count known at compile time, so walk each:
        // fifteen leaves plus the destination is the last const-generic arm, sixteen overflows it.
        fn leaves<const N: usize>() -> [CompactArray<i32>; N] {
            std::array::from_fn(|k| {
                let nd = ndarray::Array1::from_shape_fn(6, |i| (i + k) as i32);
                Array::compact_ndarray(&nd).unwrap()
            })
        }
        // Leaf `k` holds `i + k`, so element `i` of an `n`-leaf sum is `n * i + n * (n - 1) / 2`.
        let expected = |n: usize| {
            (0..6)
                .map(|i| (n * i + n * (n - 1) / 2) as i32)
                .collect::<Vec<i32>>()
        };
        let index = full_index(&[6u64]);

        // 15 + 1 output = 16: the widest count with its own instantiation.
        let mapped =
            crate::ops::map_multiple(leaves::<15>(), |xs: [i32; 15]| xs.iter().sum::<i32>());
        assert_eq!(
            operand_counts::<_, i32>(&mapped.storage, &index),
            (Some(15), 15)
        );
        assert_eq!(
            mapped.to_ndarray().unwrap(),
            ndarray::Array1::from(expected(15))
        );

        // 16 + 1 output = 17: past the table, so the runtime-count walk runs even though
        // `N_OPERANDS` is `Some`.
        let mapped =
            crate::ops::map_multiple(leaves::<16>(), |xs: [i32; 16]| xs.iter().sum::<i32>());
        assert_eq!(
            operand_counts::<_, i32>(&mapped.storage, &index),
            (Some(16), 16)
        );
        assert_eq!(
            mapped.to_ndarray().unwrap(),
            ndarray::Array1::from(expected(16))
        );
    }

    #[test]
    fn stage_strided_inputs_needs_enough_contiguous_inputs() {
        // Entry 0 is the output and never counts. Below the threshold the extra pass is not worth
        // it; at or above it, and with something left to stage, it is.
        let f = |flags: &[bool]| stage_strided_inputs(flags);
        assert!(!f(&[true, false])); // 1 input, none contiguous
        assert!(!f(&[true, true, false, false])); // 1 of 2 - below the threshold
        assert!(!f(&[true, true, true, true, false])); // 3 of 4 - still below
        assert!(f(&[true, true, true, true, true, false])); // 4 of 5 - pays off
        assert!(f(&[true, false, true, true, true, true, false])); // 4 of 6, two to stage
        assert!(f(&[false, true, true, true, true, false])); // the output's own flag is ignored
    }

    #[test]
    fn staged_for_contiguity_matches_the_unstaged_result() {
        // Six inputs, five of them contiguous: the odd one out is copied into scratch so the rest
        // keep their wide read. Run the same sum with the strided operand gapped, broadcast, and
        // contiguous - every shape has to produce the plain element-wise answer.
        type T = i32;
        const N_IN: usize = 6;
        const LEN: usize = 300;

        for odd_gap in [2usize, 0, 1] {
            let gaps: [usize; N_IN] =
                std::array::from_fn(|k| if k + 1 == N_IN { odd_gap } else { 1 });
            let backings =
                gaps.map_inline(|gap| (0..LEN * gap.max(1)).map(|i| i as T).collect::<Vec<T>>());
            let arrays = array_from_fn_inline::<_, N_IN>(|k| {
                let arr: Array<crate::storage::PlainView<'_, T>> = unsafe {
                    Array::plain_ndarray_ptr(
                        backings[k].as_ptr().cast::<u8>(),
                        &[LEN as u64][..],
                        &[gaps[k] * size_of::<T>()][..],
                        T::DTYPE,
                    )
                }
                .unwrap();
                arr
            });
            let expected = (0..LEN)
                .map(|i| (0..N_IN).map(|k| backings[k][i * gaps[k]]).sum::<T>())
                .collect::<Vec<T>>();

            let summed = crate::ops::map_multiple(arrays, |xs: [T; N_IN]| xs.iter().sum::<T>());
            assert_eq!(
                summed.to_ndarray().unwrap(),
                ndarray::Array1::from(expected),
                "odd_gap={odd_gap}"
            );
        }
    }

    #[test]
    fn wide_sequence() {
        // A `Vec` of arrays has no compile-time count, so the chain is walked by `to_buf_impl_dyn`,
        // which is unbounded: a hundred leaves plus the destination is a hundred and one operands.
        let n = 100usize;
        let arrays = (0..n)
            .map(|k| {
                let nd = ndarray::Array1::from_shape_fn(6, |i| (i + k) as i32);
                Array::compact_ndarray(&nd).unwrap()
            })
            .collect::<Vec<_>>();
        let mapped = crate::ops::map_multiple(arrays, |xs: &[i32]| xs.iter().sum::<i32>());
        let index = full_index(mapped.storage.shape());
        assert_eq!(operand_counts::<_, i32>(&mapped.storage, &index), (None, n));

        // Array `k` holds `i + k`, so element `i` sums to `100 * i + 4950`.
        assert_eq!(
            mapped.to_ndarray().unwrap(),
            ndarray::Array1::from_iter((0..6).map(|i| 100 * i + 4950))
        );
    }

    #[test]
    fn operand_counts_combine() {
        assert_eq!(n_operands_sum(&[Some(2), Some(3), Some(0)]), Some(5));
        assert_eq!(n_operands_sum(&[Some(2), None]), None);
        assert_eq!(n_operands_sum(&[]), Some(0));
        assert_eq!(n_operands_mul(Some(3), 4), Some(12));
        assert_eq!(n_operands_mul(None, 4), None);
    }
}
