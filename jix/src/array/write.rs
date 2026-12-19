use std::ops::Range;

use crate::error::{Result, check_ndim, check_ranges, check_region, ensure};
use crate::storage::params::ReadTiling;
use crate::storage::plain::strides_from_ndarray;
use crate::storage::{Index, StorageMut, StridedBuf, check_out_buf, split_ranges};
use crate::{Array, Context, NDIM_MAX, Storage, StorageBase, dim_arr};

impl<S: StorageMut> Array<S> {
    /// Write `data` into the region of the array that starts at `offset` and has the shape of
    /// `data`, like `a[offset..offset + data.shape()] = data`.
    ///
    /// # Arguments
    ///
    /// - `offset` - the start of the region, one per dimension.
    /// - `data` - the items to write, with as many dimensions as this array.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let mut a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6]])?;
    /// a.assign_ndarray(&[0, 1], &array![[20, 30], [50, 60]])?;
    /// assert_eq!(a.to_ndarray()?, array![[1, 20, 30], [4, 50, 60]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    pub fn assign_ndarray<R, D>(
        &mut self,
        offset: &[u64],
        data: &ndarray::ArrayBase<R, D>,
    ) -> Result<()>
    where
        S: Storage,
        R: ndarray::Data<Elem = S::Item>,
        D: ndarray::Dimension,
    {
        check_ndim(data.ndim())?;
        let size = data.shape();
        check_region(self.shape(), offset, size)?;
        let strides = strides_from_ndarray::<R::Elem>(size, data.strides())?;
        let ptr = data.as_ptr().cast::<u8>();
        unsafe { self.assign_ndarray_ptr_unchecked(offset, size, ptr, &strides, None) }
    }

    /// Write the region `index` of the array from the items at `ptr`.
    ///
    /// The raw-pointer version of [`assign_ndarray`](Self::assign_ndarray).
    ///
    /// # Arguments
    ///
    /// - `index` - one half-open range (`start..end`) per dimension, within the array bounds.
    /// - `ptr` - the first item of the region.
    /// - `strides` - the strides of the source data, one per dimension, in bytes.
    /// - `context` - context carrying reusable buffers, codec state, etc. `None`
    ///   creates one for this call, with the parameters of the array; pass the same one to
    ///   many writes to reuse its buffers and its compressor (see [`Context`]).
    ///
    /// # Safety
    ///
    /// For every position `p` of the region, counted from its start, the item at
    /// `ptr + sum(p[d] * strides[d])` must be valid to read as an item of the array's
    /// [`dtype`](Self::dtype). The items must lie in one allocation, and none of their bytes may
    /// overlap the memory of the array, or be written during the call.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let mut a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6]])?;
    /// // A column-major 2x2 source: 4 bytes down a column, 8 bytes across a row.
    /// let src = [10i32, 40, 20, 50];
    /// unsafe { a.assign_ndarray_ptr(&[0..2, 0..2], src.as_ptr().cast(), &[4, 8], None)? };
    /// assert_eq!(a.to_ndarray()?, array![[10, 20, 3], [40, 50, 6]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    pub unsafe fn assign_ndarray_ptr(
        &mut self,
        index: &[Range<u64>],
        ptr: *const u8,
        strides: &[usize],
        context: Option<&Context>,
    ) -> Result<()> {
        check_ranges(self.shape(), index)?;
        let (start, size) = split_ranges(index);
        unsafe { self.assign_ndarray_ptr_unchecked(&start, &size, ptr, strides, context) }
    }

    // Like [`assign_ndarray_ptr`](Self::assign_ndarray_ptr), for a region checked against the
    // shape of the array.
    unsafe fn assign_ndarray_ptr_unchecked(
        &mut self,
        start: &[u64],
        size: &[usize],
        ptr: *const u8,
        strides: &[usize],
        context: Option<&Context>,
    ) -> Result<()> {
        ensure!(
            strides.len() == size.len(),
            InvalidArgument,
            "Data has {} strides but the array has {} dimensions",
            strides.len(),
            size.len()
        );
        let dtype = self.dtype().clone();
        let itemsize = dtype.itemsize() as usize;
        if size.contains(&0) {
            return Ok(());
        }
        let index = unsafe { Index::new_unchecked(start, size) };

        let thread_ctx;
        let context = match context {
            Some(context) => context,
            None => {
                let spec = self.storage.spec();
                let needs_decompressor = spec.flags().read_tiling() != ReadTiling::ZeroCopy;
                thread_ctx =
                    Context::thread_ctx_with(spec.read_params().clone(), needs_decompressor);
                thread_ctx.as_ref()
            }
        };

        unsafe {
            self.storage
                .write_data_fn(&index, context, None, |sub_idx, context, out| {
                    let offset = std::iter::zip(sub_idx.start(), strides)
                        .map(|(&start, &stride)| start as usize * stride)
                        .sum::<usize>();
                    let src = StridedBuf::from_raw_parts(
                        ptr.add(offset),
                        sub_idx.size(),
                        strides,
                        itemsize,
                    );
                    out.set(src, sub_idx, &dtype, context)
                })
        }
    }

    /// Write the array `data`, into the region of the array that starts at
    /// `offset` and has the shape of `data`, like `a[offset..offset + data.shape()] = data`.
    ///
    /// # Arguments
    ///
    /// - `offset` - the start of the region, one per dimension.
    /// - `data` - an array of the same dtype, with as many dimensions as this one.
    /// - `context` - context carrying reusable buffers, codec state, etc. `None`
    ///   creates one for this call, with the parameters of the array; pass the same one to
    ///   many writes to reuse its buffers and its compressor (see [`Context`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let mut a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6]])?;
    /// let b = Array::compact_ndarray(&array![[10i32, 20], [30, 40]])?;
    /// // Write a lazy pipeline, computed one piece at a time.
    /// a.assign_array(&[0, 1], &(b.view() * 2), None)?;
    /// assert_eq!(a.to_ndarray()?, array![[1, 20, 40], [4, 60, 80]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    pub fn assign_array<S2: StorageBase>(
        &mut self,
        offset: &[u64],
        data: &Array<S2>,
        context: Option<&Context>,
    ) -> Result<()> {
        let dtype = data.dtype();
        ensure!(
            dtype == self.dtype(),
            InvalidArgument,
            "Cannot assign an array of dtype {dtype} to an array of dtype {}",
            self.dtype()
        );
        let shape = data.shape();
        check_region(self.shape(), offset, shape)?;
        // TODO: cut a region with dims larger than usize into pieces
        ensure!(
            shape.iter().all(|&n| usize::try_from(n).is_ok()),
            InvalidShapeOperation,
            "Cannot assign an array of shape {shape:?}, a dim does not fit in usize"
        );
        let size = dim_arr(shape.len(), |d| shape[d] as usize);
        if size.contains(&0) {
            return Ok(());
        }
        let index = unsafe { Index::new_unchecked(offset, &size) };

        let spec = data.storage.spec();
        let thread_ctx;
        let context = match context {
            Some(context) => context,
            None => {
                let target_spec = self.storage.spec();
                let needs_decompressor = target_spec.flags().read_tiling() != ReadTiling::ZeroCopy
                    || spec.flags().read_tiling() != ReadTiling::ZeroCopy;
                let read_params = target_spec.read_params().clone();
                thread_ctx = Context::thread_ctx_with(read_params, needs_decompressor);
                thread_ctx.as_ref()
            }
        };

        let _lock_scope = context.lock_scope(&data.storage)?;
        unsafe {
            let itemsize = dtype.itemsize() as usize;
            self.storage.write_data_fn(
                &index,
                context,
                Some(&spec),
                move |sub_idx, context, out| {
                    check_out_buf(&out, shape, sub_idx, itemsize)?;
                    data.to_buf_strided_checked(sub_idx, out, Some(context))
                },
            )
        }
    }

    /// Write a single element at `index`.
    ///
    /// On a [`Compact`](crate::storage::Compact) array, each call decodes and encodes again the
    /// whole block of the element, so use [`assign_ndarray`](Self::assign_ndarray) to write many
    /// elements in bulk.
    ///
    /// # Examples
    ///
    /// ```
    /// use jix::Array;
    /// use ndarray::array;
    ///
    /// let mut a = Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6]])?;
    /// a.set(&[1, 2], 60)?;
    /// assert_eq!(a.to_ndarray()?, array![[1i32, 2, 3], [4, 5, 60]]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    pub fn set(&mut self, index: &[u64], value: S::Item) -> Result<()>
    where
        S: Storage,
    {
        check_ndim(index.len())?;
        let size = &[1; NDIM_MAX][..index.len()];
        check_region(self.shape(), index, size)?;
        let ptr = (&raw const value).cast::<u8>();
        let (size, strides) = (size, &[0; NDIM_MAX][..index.len()]);
        unsafe { self.assign_ndarray_ptr_unchecked(index, size, ptr, strides, None) }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::ops::Range;

    use ndarray::{Array2, Array3, ArrayD, ShapeBuilder, Slice, array, s};
    use proptest::prelude::*;

    use crate::error::{ErrorKind, Result};
    use crate::storage::{ArchiveValidation, CompactParams};
    use crate::util::{
        ScalarStrategy, array_strategy_from_shape, assert_array_matches, carray_strategy_any,
        sub_range_strategy,
    };
    use crate::{Array, Context};

    fn kind(r: Result<()>) -> ErrorKind {
        r.unwrap_err().kind()
    }

    #[test]
    fn set_writes_one_element() {
        let mut a = Array::plain_ndarray(Array2::<i32>::zeros((2, 3))).unwrap();
        a.set(&[1, 2], 7).unwrap();
        a.set(&[0, 0], -1).unwrap();
        assert_eq!(a.to_ndarray().unwrap(), array![[-1, 0, 0], [0, 0, 7]]);

        assert_eq!(kind(a.set(&[2, 0], 1)), ErrorKind::InvalidIndex);
        assert_eq!(kind(a.set(&[0, u64::MAX], 1)), ErrorKind::InvalidIndex);
        assert_eq!(kind(a.set(&[0], 1)), ErrorKind::InvalidIndex);
        assert_eq!(a.to_ndarray().unwrap(), array![[-1, 0, 0], [0, 0, 7]]);
    }

    #[test]
    fn assign_ndarray_writes_the_region() {
        let mut a = Array::plain_ndarray(Array2::<i32>::zeros((4, 5))).unwrap();
        a.assign_ndarray(&[1, 2], &array![[1, 2, 3], [4, 5, 6]])
            .unwrap();
        assert_eq!(
            a.to_ndarray().unwrap(),
            array![
                [0, 0, 0, 0, 0],
                [0, 0, 1, 2, 3],
                [0, 0, 4, 5, 6],
                [0, 0, 0, 0, 0]
            ]
        );
    }

    #[test]
    fn assign_ndarray_strided_source_and_destination() {
        // A Fortran-order destination and a transposed, sliced source.
        let mut expected = Array3::<i64>::zeros((3, 4, 5).f());
        let mut a = Array::plain_ndarray(expected.clone()).unwrap();
        let src = Array3::from_shape_fn((5, 3, 4), |(i, j, k)| (i * 100 + j * 10 + k) as i64);
        let src = src.slice(s![..;2, .., 1..]).permuted_axes([1, 2, 0]); // shape [3, 3, 3]

        a.assign_ndarray(&[0, 1, 2], &src).unwrap();
        expected.slice_mut(s![.., 1..4, 2..5]).assign(&src);
        assert_eq!(a.to_ndarray().unwrap(), expected);

        a.assign_ndarray(&[2, 3, 0], &array![[[-1, -2, -3]]])
            .unwrap();
        expected
            .slice_mut(s![2..3, 3..4, 0..3])
            .assign(&array![[[-1, -2, -3]]]);
        assert_eq!(a.to_ndarray().unwrap(), expected);
    }

    #[test]
    fn assign_ndarray_from_a_view_whose_gaps_another_thread_writes() {
        // The left half spans bytes [0, 24), which holds the right half's elements at [8, 16)
        let mut nd = Array2::<i32>::from_shape_fn((2, 4), |(i, j)| (i * 4 + j) as i32);
        let (left, mut right) = nd.view_mut().split_at(ndarray::Axis(1), 2);
        let mut a = Array::plain_ndarray(Array2::<i32>::zeros((2, 2))).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(move || right.fill(-1));
            a.assign_ndarray(&[0, 0], &left).unwrap();
        });
        assert_eq!(a.to_ndarray().unwrap(), array![[0, 1], [4, 5]]);
        assert_eq!(nd, array![[0, 1, -1, -1], [4, 5, -1, -1]]);
    }

    #[test]
    fn assign_ndarray_empty_data_is_a_no_op() {
        let mut a = Array::plain_ndarray(Array2::<u8>::ones((2, 3))).unwrap();
        a.assign_ndarray(&[1, 1], &Array2::<u8>::zeros((0, 2)))
            .unwrap();
        assert_eq!(a.to_ndarray().unwrap(), Array2::<u8>::ones((2, 3)));
    }

    #[test]
    fn assign_ndarray_errors() {
        let mut a = Array::plain_ndarray(Array2::<u8>::zeros((2, 3))).unwrap();
        // Out of bounds
        let data = Array2::<u8>::ones((2, 2));
        assert_eq!(
            kind(a.assign_ndarray(&[1, 1], &data)),
            ErrorKind::InvalidIndex
        );
        // Offset ndim differs from the data
        let data = Array2::<u8>::ones((1, 1));
        assert_eq!(kind(a.assign_ndarray(&[0], &data)), ErrorKind::InvalidIndex);
        // Data ndim differs from the array
        let data = ArrayD::<u8>::ones(vec![1, 1, 1]);
        assert_eq!(
            kind(a.assign_ndarray(&[0, 0, 0], &data)),
            ErrorKind::InvalidIndex
        );
        // Negative strides
        let data = array![[1u8, 2]];
        let data = data.slice(s![.., ..;-1]);
        assert_eq!(
            kind(a.assign_ndarray(&[0, 0], &data)),
            ErrorKind::InvalidArgument
        );
        assert_eq!(a.to_ndarray().unwrap(), Array2::<u8>::zeros((2, 3)));
    }

    #[test]
    fn assign_array_writes_a_lazy_pipeline() {
        let nd = Array2::from_shape_fn((6, 7), |(i, j)| (i * 7 + j) as i32);
        let params = CompactParams::new().block_shape(&[2, 3]).unwrap();
        let za = Array::compact_ndarray_with(&nd, params).unwrap();
        let src = za.view() + Array::plain_ndarray(nd.clone()).unwrap();
        let mut a = Array::plain_ndarray(Array2::<i32>::zeros((8, 9))).unwrap();
        let mut expected = Array2::<i32>::zeros((8, 9));

        // A small read size reads the source in many pieces.
        let mut context = Context::new().unwrap();
        context.read_params_mut().set_read_size((16, 32));
        a.assign_array(&[1, 2], &src, Some(&context)).unwrap();
        expected.slice_mut(s![1..7, 2..9]).assign(&(&nd * 2));
        assert_eq!(a.to_ndarray().unwrap(), expected);

        a.assign_array(&[0, 0], &za, None).unwrap();
        expected.slice_mut(s![0..6, 0..7]).assign(&nd);
        assert_eq!(a.to_ndarray().unwrap(), expected);
    }

    #[test]
    fn assign_array_errors() {
        let mut a = Array::plain_ndarray(Array2::<i32>::zeros((2, 3))).unwrap();
        let ones = Array::plain_ndarray(Array2::<i32>::ones((2, 2))).unwrap();
        assert_eq!(
            kind(a.assign_array(&[1, 1], &ones, None)),
            ErrorKind::InvalidIndex
        );
        assert_eq!(
            kind(a.assign_array(&[0], &ones, None)),
            ErrorKind::InvalidIndex
        );
        let floats = Array::plain_ndarray(Array2::<f32>::ones((1, 1))).unwrap();
        assert_eq!(
            kind(a.assign_array(&[0, 0], &floats, None)),
            ErrorKind::InvalidArgument
        );
        assert_eq!(a.to_ndarray().unwrap(), Array2::<i32>::zeros((2, 3)));
    }

    /// `expected` with `src` written into `region`.
    fn assigned(expected: &ArrayD<i32>, region: &[Range<u64>], src: &ArrayD<i32>) -> ArrayD<i32> {
        let mut expected = expected.clone();
        expected
            .slice_each_axis_mut(|axis| {
                let range = &region[axis.axis.index()];
                Slice::from(range.start as usize..range.end as usize)
            })
            .assign(src);
        expected
    }

    proptest! {
        // A write into a compact or plain array, of a source of any storage and layout, and any
        // read size, matches writing into an ndarray.
        #[test]
        fn prop_assign_array_matches_ndarray(
            ((dst_nd, dst), region, (src_nd, src), read_size, to_plain) in
                carray_strategy_any::<i32>()
                    .prop_flat_map(|(nd, a)| {
                        let shape = nd.shape().iter().map(|&n| n as u64).collect::<Vec<_>>();
                        (Just((nd, a)), sub_range_strategy(&shape))
                    })
                    .prop_flat_map(|(dst, region)| {
                        let size = region.iter().map(|r| (r.end - r.start) as usize).collect();
                        let src = array_strategy_from_shape(Just(size), i32::any_strategy());
                        (Just(dst), Just(region), src, (1u64..600, 1u64..600), any::<bool>())
                    })
        ) {
            let offset = region.iter().map(|r| r.start).collect::<Vec<_>>();
            let expected = assigned(&dst_nd, &region, &src_nd);
            let mut context = Context::new().unwrap();
            let (a, b) = read_size;
            context.read_params_mut().set_read_size((a.min(b), a.max(b)));

            if to_plain {
                let mut dst = dst.to_plain().unwrap();
                dst.assign_array(&offset, &src, Some(&context)).unwrap();
                assert_array_matches(&dst, &expected);
            } else {
                let mut dst = dst;
                dst.assign_array(&offset, &src, Some(&context)).unwrap();
                assert_array_matches(&dst, &expected);
                // The rewritten blocks round-trip through a fresh compaction too.
                assert_array_matches(&dst.compact().unwrap(), &expected);
            }
        }

        // The same, for an ndarray source in any memory order.
        #[test]
        fn prop_assign_ndarray_matches_ndarray(
            ((dst_nd, dst), region, src_nd, to_plain, reversed) in
                carray_strategy_any::<i32>()
                    .prop_flat_map(|(nd, a)| {
                        let shape = nd.shape().iter().map(|&n| n as u64).collect::<Vec<_>>();
                        (Just((nd, a)), sub_range_strategy(&shape))
                    })
                    .prop_flat_map(|(dst, region)| {
                        let size = region.iter().map(|r| (r.end - r.start) as usize).collect();
                        let src = crate::util::ndarray_strategy_generic(
                            Just(size),
                            i32::any_strategy(),
                        );
                        (Just(dst), Just(region), src, any::<bool>(), any::<bool>())
                    })
        ) {
            let offset = region.iter().map(|r| r.start).collect::<Vec<_>>();
            let expected = assigned(&dst_nd, &region, &src_nd);
            // A Fortran-order copy of the source, read through its strides
            let src = if reversed {
                let mut f = ArrayD::zeros(src_nd.raw_dim().f());
                f.assign(&src_nd);
                f
            } else {
                src_nd
            };

            if to_plain {
                let mut dst = dst.to_plain().unwrap();
                dst.assign_ndarray(&offset, &src).unwrap();
                assert_array_matches(&dst, &expected);
            } else {
                let mut dst = dst;
                dst.assign_ndarray(&offset, &src).unwrap();
                assert_array_matches(&dst, &expected);
            }
        }
    }

    #[test]
    fn assign_array_into_an_array_read_from_an_archive() {
        let nd = Array2::from_shape_fn((7, 9), |(i, j)| (i * 9 + j) as i32);
        let params = CompactParams::new().block_shape(&[3, 4]).unwrap();
        let mut buf = Cursor::new(Vec::new());
        let original = Array::compact_ndarray_with(&nd, params.clone()).unwrap();
        original.write_to(&mut buf, params).unwrap();
        let mut a = Array::read_from(
            Cursor::new(buf.into_inner()),
            None,
            ArchiveValidation::default(),
        )
        .unwrap();

        // An untyped array takes a source of its dtype only.
        let src = Array::plain_ndarray(Array2::<i32>::from_elem((2, 5), -1)).unwrap();
        a.assign_array(&[2, 3], &src, None).unwrap();
        let floats = Array::plain_ndarray(Array2::<f32>::ones((1, 1))).unwrap();
        assert_eq!(
            kind(a.assign_array(&[0, 0], &floats, None)),
            ErrorKind::InvalidArgument
        );

        let mut expected = nd;
        expected.slice_mut(s![2..4, 3..8]).fill(-1);
        let a = a.into_typed::<i32>().unwrap();
        assert_eq!(a.to_ndarray().unwrap(), expected);
        assert_eq!(a.block_shape(), &[3, 4]);
    }

    #[test]
    #[cfg_attr(miri, ignore)] // zstd
    fn a_write_keeps_its_compressor_in_the_context() {
        let nd = Array2::from_shape_fn((6, 6), |(i, j)| (i * 6 + j) as i32);
        let params = CompactParams::new().block_shape(&[3, 3]).unwrap();
        let mut a = Array::compact_ndarray_with(&nd, params).unwrap();
        let context = Context::new().unwrap();
        let src = Array::plain_ndarray(Array2::<i32>::zeros((2, 2))).unwrap();
        assert!(unsafe { &*context.compressor.get() }.is_none());
        a.assign_array(&[1, 1], &src, Some(&context)).unwrap();
        assert!(unsafe { &*context.compressor.get() }.is_some());

        // A write into a plain array compresses nothing.
        let mut plain = Array::plain_ndarray(nd).unwrap();
        let context = Context::new().unwrap();
        plain.assign_array(&[1, 1], &src, Some(&context)).unwrap();
        assert!(unsafe { &*context.compressor.get() }.is_none());
    }

    #[test]
    fn write_through_a_dyn_storage() {
        use crate::dtype::Dtyped;
        use crate::storage::{Index, StorageMut, StridedBuf};

        // Write the row [7, 8] into row 1, through the trait object
        fn write_row(storage: &mut dyn StorageMut) {
            let src = [7i32, 8];
            let index = Index::new(&[1, 0], &[1, 2]).unwrap();
            let context = Context::new().unwrap();
            let mut data = |sub_idx: &Index<'_>,
                            context: &Context,
                            out: crate::storage::OutBuf<'_, '_>| {
                let ptr = unsafe { src.as_ptr().add(sub_idx.start()[1] as usize) };
                let src =
                    unsafe { StridedBuf::from_raw_parts(ptr.cast(), sub_idx.size(), &[8, 4], 4) };
                out.set(src, sub_idx, &i32::DTYPE, context)
            };
            unsafe { storage.write_data_fn_dyn(&index, &context, None, &mut data) }.unwrap();
        }

        let nd = array![[1i32, 2], [3, 4]];
        let mut a = Array::compact_ndarray(&nd).unwrap();
        write_row(&mut a.storage);
        assert_eq!(a.to_ndarray().unwrap(), array![[1, 2], [7, 8]]);
        let mut a = Array::plain_ndarray(nd).unwrap();
        write_row(&mut a.storage);
        assert_eq!(a.to_ndarray().unwrap(), array![[1, 2], [7, 8]]);
    }
}
