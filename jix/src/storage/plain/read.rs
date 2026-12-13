use std::marker::PhantomData;

use crate::dtype::Dtype;
use crate::element_type::check_element_type;
use crate::error::Result;
use crate::storage::{
    ArraySpec, ArrayStorageInfo, Index, OutBuf, OutBufInner, PlainBase, PlainData,
    PlainStorageMethods, StridedBuf, check_out_buf, write_out_buf_slot,
};
use crate::{Context, ElementType, StorageBase};

impl<A: PlainData, ET> crate::util::Sealed for PlainBase<A, ET> {}
impl<A, ET> StorageBase for PlainBase<A, ET>
where
    A: PlainData,
    ET: ElementType,
{
    type ElementType = ET;

    #[inline(always)]
    fn read_data<'a>(
        &'a self,
        index: &Index<'_>,
        _context: &Context,
        out: OutBuf<'_, 'a>,
    ) -> Result<()> {
        let dtype = self.dtype();
        check_out_buf(&out, self.shape(), index, dtype.itemsize() as usize)?;

        let offset = std::iter::zip(index.start(), self.strides.as_ref())
            .map(|(&start, &stride)| start as usize * stride)
            .sum::<usize>();
        let src = unsafe { self.data.as_ptr().add(offset) };

        match out.0 {
            OutBufInner::Pull(slot) => {
                _ = write_out_buf_slot(slot, unsafe {
                    StridedBuf::from_ptr(src, self.strides.clone())
                })
            }
            OutBufInner::Push(out) => unsafe {
                out.copy_from(src, self.strides.as_ref(), index.size(), dtype)
            },
        }
        Ok(())
    }

    #[inline(always)]
    fn shape(&self) -> &[u64] {
        &self.shape
    }
    #[inline(always)]
    fn dtype(&self) -> &Dtype {
        &self.dtype
    }
    #[inline]
    fn spec(&self) -> ArraySpec<'_> {
        self.spec.as_ref()
    }

    fn info(&self) -> ArrayStorageInfo<'_> {
        ArrayStorageInfo::new("Plain")
    }

    fn downcast_variant_ref(&self) -> Option<crate::storage::StorageVariantRef<'_>> {
        // Re-tagging to `TypeDyn` never fails
        let view = self.plain_view().element_type_change().unwrap();
        Some(crate::storage::StorageVariantRef::plain(view))
    }

    type ElementTypeChange<NewET: ElementType> = PlainBase<A, NewET>;
    #[inline]
    fn element_type_change<NewET: ElementType>(self) -> Result<Self::ElementTypeChange<NewET>> {
        check_element_type::<NewET>(&self.dtype)?;
        Ok(PlainBase {
            allocation: self.allocation,
            data: self.data,
            shape: self.shape,
            strides: self.strides,
            dtype: self.dtype,
            element_type: PhantomData,
            spec: self.spec,
        })
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use ndarray::{ArrayD, Ix3, array, s};

    use crate::scalar::bool8;
    use crate::storage::Plain;
    use crate::{Array, Context, TypeDyn};

    /// Reading an empty region whose start sits at the end of a dim must not compute an
    /// out-of-bounds pointer, even though the resulting slice is empty.
    #[test]
    fn read_empty_subrange_at_end_of_dim() {
        let nd = ndarray::Array3::<i32>::from_shape_vec((2, 3, 4), (0..24).collect()).unwrap();
        let a = Array::plain_ndarray(nd).unwrap();
        // `2..2` is the whole of dim 0, so the start offset alone runs to the end of the
        // allocation; the non-zero start on dim 2 then pushes it past.
        let got = a.to_ndarray_sub::<Ix3>(&[2..2, 0..3, 1..4]).unwrap();
        assert_eq!(got.shape(), &[0, 3, 3]);
        assert_eq!(got.len(), 0);
    }

    #[test]
    fn owned_1d_read_i32() {
        let nd = array![10i32, 20, 30];
        let got = Array::plain_ndarray(nd.clone())
            .unwrap()
            .to_ndarray()
            .unwrap();
        assert_eq!(got, nd);
    }

    #[test]
    fn owned_2d_read_i32() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let got = Array::plain_ndarray(nd.clone())
            .unwrap()
            .to_ndarray()
            .unwrap();
        assert_eq!(got, nd);
    }

    #[test]
    fn owned_2d_subregion_read() {
        let nd = array![[1i32, 2, 3], [4, 5, 6], [7, 8, 9]];
        let got = Array::plain_ndarray(nd.clone())
            .unwrap()
            .to_ndarray_sub(&[1..3, 0..2])
            .unwrap();
        assert_eq!(got, array![[4i32, 5], [7, 8]]);
    }

    #[test]
    fn owned_with_an_offset_reads_the_offset_data() {
        let nd = array![[1i32, 2, 3], [4, 5, 6], [7, 8, 9]].slice_move(s![1.., 1..]);
        let got = Array::plain_ndarray(nd).unwrap().to_ndarray().unwrap();
        assert_eq!(got, array![[5i32, 6], [8, 9]]);
    }

    #[test]
    fn owned_round_trips_through_type_dyn() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let a: Array<Plain<TypeDyn>> = Array::plain_ndarray(nd.clone()).unwrap().into_typed_dyn();
        assert_eq!(a.into_typed::<i32>().unwrap().to_ndarray().unwrap(), nd);
    }

    #[test]
    fn owned_3d_read_f32() {
        let vals = (0..24).map(|x| x as f32).collect::<Vec<_>>();
        let nd = ArrayD::from_shape_vec(vec![2, 3, 4], vals.clone()).unwrap();
        let got = Array::plain_ndarray(nd.clone())
            .unwrap()
            .to_ndarray()
            .unwrap();
        assert_eq!(got, nd);
    }

    #[test]
    fn owned_read_f64() {
        let nd = array![[1.0f64, 2.0], [3.0, 4.0]];
        let got = Array::plain_ndarray(nd.clone())
            .unwrap()
            .to_ndarray()
            .unwrap();
        assert_eq!(got, nd);
    }

    #[test]
    fn owned_read_bool() {
        let nd = array![[bool8::TRUE, bool8::FALSE], [bool8::FALSE, bool8::TRUE]];
        let got = Array::plain_ndarray(nd.clone())
            .unwrap()
            .to_ndarray()
            .unwrap();
        assert_eq!(got, nd);
    }

    // Non-contiguous (transposed) array - column-major strides
    #[test]
    fn owned_non_contiguous_transposed() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let transposed = nd.clone().reversed_axes(); // shape [3,2], strides swapped
        let got = Array::plain_ndarray(transposed.clone())
            .unwrap()
            .to_ndarray()
            .unwrap();
        assert_eq!(got, transposed);
    }

    #[test]
    fn view_1d_read_i32() {
        let nd = array![10i32, 20, 30];
        let a = Array::plain_ndarray_ref(&nd).unwrap();
        let got = a.to_ndarray().unwrap();
        assert_eq!(got, nd);
    }

    #[test]
    fn view_2d_read_i32() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let a = Array::plain_ndarray_ref(&nd).unwrap();
        let got = a.to_ndarray().unwrap();
        assert_eq!(got, nd);
    }

    #[test]
    fn view_2d_subregion_read() {
        let nd = array![[1i32, 2, 3], [4, 5, 6], [7, 8, 9]];
        let a = Array::plain_ndarray_ref(&nd).unwrap();
        let got = a.to_ndarray_sub(&[1..3, 1..3]).unwrap();
        assert_eq!(got, array![[5i32, 6], [8, 9]]);
    }

    #[test]
    fn view_non_contiguous_slice() {
        // Take every-other column via an ndarray slice.
        let nd = array![[1i32, 2, 3, 4], [5, 6, 7, 8]];
        let sliced = nd.slice(s![.., ..;2]); // columns 0 and 2: [[1,3],[5,7]]
        let a = Array::plain_ndarray_ref(&sliced).unwrap();
        let got = a.to_ndarray().unwrap();
        assert_eq!(got, array![[1i32, 3], [5, 7]]);
    }

    #[test]
    fn view_transposed_read() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let t = nd.t(); // shape [3, 2]
        let a = Array::plain_ndarray_ref(&t).unwrap();
        let got = a.to_ndarray().unwrap();
        // t[[0,0]]=1, t[[0,1]]=4, t[[1,0]]=2, t[[1,1]]=5, t[[2,0]]=3, t[[2,1]]=6
        assert_eq!(got, array![[1i32, 4], [2, 5], [3, 6]]);
    }

    #[test]
    fn max_over_plain_2d() {
        let nd = array![[1i32, 5, 3], [4, 2, 6]];
        let got = Array::plain_ndarray(nd)
            .unwrap()
            .max(0)
            .to_ndarray()
            .unwrap();
        assert_eq!(got, array![4i32, 5, 6]);
    }

    #[test]
    fn sum_over_plain_2d() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let got = Array::plain_ndarray(nd)
            .unwrap()
            .sum(1)
            .to_ndarray()
            .unwrap();
        assert_eq!(got, array![6i64, 15]);
    }

    // Force the strided read/scatter path (`nd_iter_unordered` in storage/mod.rs): a tiny read window plus
    // an inner dim wider than it makes the read split so each block lands strided in the output.
    // Unique element values mean any mis-scatter (wrong dst position) shows up as a mismatch.
    #[test]
    fn strided_scatter_path_negation() {
        use std::ops::Neg;

        let vals = (0..4 * 10).collect::<Vec<i32>>();
        let nd = ArrayD::from_shape_vec(vec![4, 10], vals).unwrap();
        // for i32: a 4..8 item window, narrower than the 10-wide inner dim
        let mut a = Array::plain_ndarray(nd.clone()).unwrap();
        a.read_params_mut().set_read_size((16, 32));

        let got = a.view().neg().to_ndarray().unwrap();
        let expected = nd.mapv(|x: i32| -x);
        assert_eq!(got, expected);
    }

    // Same as `strided_scatter_path_negation`, with the read window set on the context instead of
    // the array.
    #[test]
    fn strided_scatter_path_negation_context_read_size() {
        use std::ops::Neg;

        let vals = (0..4 * 10).collect::<Vec<i32>>();
        let nd = ArrayD::from_shape_vec(vec![4, 10], vals).unwrap();
        let a = Array::plain_ndarray(nd.clone()).unwrap();
        let mut context = Context::new_for_array(&a).unwrap();
        context.read_params_mut().set_read_size((16, 32));

        let neg = a.view().neg();
        let mut got = vec![0i32; 4 * 10];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr().cast::<u8>(), got.len() * 4) };
        neg.to_buf_slice(&[0..4, 0..10], bytes, Some(&context))
            .unwrap();
        let expected = nd.mapv(|x: i32| -x).into_raw_vec_and_offset().0;
        assert_eq!(got, expected);
    }

    /// A `Plain` view may start off its dtype's alignment: a read lends the caller's own bytes,
    /// and every consumer either re-strides the view without reading it or copies it through
    /// `NdCopier`, which handles unaligned source and destination. This walks a deliberately
    /// 1-byte-offset `i32` view through each of those consumers - Miri checks the alignment of
    /// every access.
    #[test]
    fn misaligned_view_reads_through_every_consumer() {
        let (rows, cols) = (4usize, 5);
        let nitems = rows * cols;
        let itemsize = size_of::<i32>();
        let expected = (0..nitems).map(|k| k as i32 * 3 - 7).collect::<Vec<i32>>();

        // An over-aligned backing buffer with element 0 one byte in, so neither the base pointer
        // nor `base + k * itemsize` is 4-byte aligned.
        let mut backing = vec![0u64; (nitems * itemsize + 1).div_ceil(8) + 1];
        let base = unsafe { backing.as_mut_ptr().cast::<u8>().add(1) };
        assert!(!(base as usize).is_multiple_of(itemsize));
        for (k, &v) in expected.iter().enumerate() {
            unsafe { base.byte_add(k * itemsize).cast::<i32>().write_unaligned(v) };
        }

        let strides = [cols * itemsize, itemsize];
        let make = || unsafe {
            Array::plain_ndarray_ptr(
                base.cast_const(),
                &[rows as u64, cols as u64],
                &strides,
                <i32 as crate::dtype::Dtyped>::DTYPE,
            )
            .unwrap()
        };
        fn as_vec(nd: ndarray::Array2<i32>) -> Vec<i32> {
            nd.iter().copied().collect()
        }
        /// The `rows x cols` sub-block of a row-major `all`, in row-major order.
        fn sub(
            all: &[i32],
            cols: usize,
            rows: std::ops::Range<usize>,
            cs: std::ops::Range<usize>,
        ) -> Vec<i32> {
            rows.flat_map(|r| cs.clone().map(move |c| all[r * cols + c]))
                .collect()
        }

        // Straight materialization, and a sub-range of it.
        let arr = make();
        assert_eq!(as_vec(arr.to_ndarray().unwrap()), expected);
        assert_eq!(
            as_vec(arr.to_ndarray_sub(&[1..3, 1..4]).unwrap()),
            sub(&expected, cols, 1..3, 1..4)
        );

        // Shape ops: a re-strided lend (slice), a broadcast, and a copying one (flip).
        assert_eq!(
            as_vec(make().slice((.., 1..3)).to_ndarray().unwrap()),
            sub(&expected, cols, 0..rows, 1..3)
        );
        assert_eq!(
            as_vec(make().flip(0).to_ndarray().unwrap()),
            (0..rows)
                .rev()
                .flat_map(|r| sub(&expected, cols, r..r + 1, 0..cols))
                .collect::<Vec<i32>>()
        );

        // An elementwise op chain, which walks the view through the pipeline.
        use core::ops::{Add, Neg};
        assert_eq!(
            as_vec(make().neg().add(make()).to_ndarray().unwrap()),
            vec![0i32; nitems]
        );

        // A reduction, which pushes tiles of the view into its own scratch.
        let row_sums = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| expected[r * cols + c] as i64)
                    .sum::<i64>()
            })
            .collect::<Vec<i64>>();
        assert_eq!(
            make().sum(1).to_ndarray().unwrap(),
            ndarray::Array1::from(row_sums)
        );

        // And compressing it, which reads the view chunk by chunk into aligned block buffers.
        assert_eq!(
            as_vec(make().compact().unwrap().to_ndarray().unwrap()),
            expected
        );
    }

    // The views below share no element, but their spans interleave. Jix only accesses the
    // elements, so another view may hold the bytes between them: run under Miri to check.

    #[test]
    fn read_into_an_element_disjoint_view_inside_the_span() {
        // Column 0 spans bytes [0, 9), which holds row 1 at bytes 5..8
        let mut big = ndarray::Array2::<u8>::from_shape_fn((3, 4), |(r, c)| (r * 4 + c) as u8);
        let (mut row, col) = big.multi_slice_mut((s![1, 1..4], s![.., 0]));
        let a = Array::plain_ndarray_ref(&col).unwrap();
        let out = row.as_slice_mut().unwrap();
        a.to_buf_slice(&[0..3], out, None).unwrap();
        assert_eq!(out, &[0u8, 4, 8]);
        (a.map(|x: u8| x + 1))
            .to_buf_slice(&[0..3], out, None)
            .unwrap();
        assert_eq!(out, &[1u8, 5, 9]);
    }

    #[test]
    fn read_into_an_interleaved_strided_destination() {
        // Column 0 into column 1 of the same buffer, as jix-py's `numpy(out=x[:, 1])` does
        let mut x = (0..12).collect::<Vec<u8>>();
        let base = x.as_mut_ptr();
        let dtype = <u8 as crate::dtype::Dtyped>::DTYPE;
        let a = unsafe {
            Array::<crate::storage::PlainView<'_, TypeDyn>>::plain_ndarray_ptr(
                base,
                &[3],
                &[4],
                dtype,
            )
        }
        .unwrap();
        unsafe {
            let mut out =
                crate::storage::StridedBuf::from_raw_parts_mut(base.add(1), &[3], &[4], 1);
            a.to_buf_strided_into(&[0..3], &mut out, None).unwrap();
        }
        drop(a);
        assert_eq!(x, [0u8, 0, 2, 3, 4, 4, 6, 7, 8, 8, 10, 11]);
    }

    #[test]
    fn read_and_write_halves_of_a_split_from_two_threads() {
        let mut nd = ndarray::Array2::<i32>::from_shape_fn((2, 4), |(i, j)| (i * 4 + j) as i32);
        let (left, right) = nd.view_mut().split_at(ndarray::Axis(1), 2);
        let mut right = Array::plain_ndarray_view_mut(right).unwrap();
        let left = Array::plain_ndarray_ref(&left).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(move || right.assign_ndarray(&[0, 0], &array![[-1, -2], [-3, -4]]));
            assert_eq!(left.to_ndarray().unwrap(), array![[0, 1], [4, 5]]);
        });
        assert_eq!(nd, array![[0, 1, -1, -2], [4, 5, -3, -4]]);
    }
}
