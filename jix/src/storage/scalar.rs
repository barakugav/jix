use std::mem::MaybeUninit;

use crate::dtype::{Dtype, Dtyped};
use crate::error::{Result, check_dtype, check_get_range, check_ndim};
use crate::ops::{ElementwisePipeline, ElementwisePipelineImpl, Operand};
use crate::storage::params::{ArraySpecFlags, ArraySpecOwned, ReadTiling};
use crate::storage::{
    ArraySpec, ArrayStorageInfo, Index, OutBuf, OutBufInner, PlainView, StorageBase,
    StorageVariantRef, StridedBuf, check_out_buf, write_out_buf_slot,
};
use crate::util::{cast_slice, cast_slice_mut, dim_arr};
use crate::{Array, Context, DimDyn, Dimension, TypeDyn};

/// Storage that broadcasts a single scalar value across an arbitrary shape: a zero-copy
/// constant array. A 0-D `Scalar` (empty `shape`) is a plain scalar value.
///
/// # Examples
///
/// ```
/// use jix::Array;
/// # use jix::__private::Scalar;
/// use ndarray::array;
///
/// let arr = Array::compact_ndarray(&array![[1.0f32, 2.0], [3.0, 4.0]])?;
///
/// let scalar_arr = Array::from_storage(Scalar::new(5.0f32, &[2, 2])?);
/// let result = (arr * scalar_arr).to_ndarray()?;
/// assert_eq!(result, array![[5.0f32, 10.0], [15.0, 20.0]]);
/// # Ok::<(), jix::Error>(())
/// ```
#[derive(Clone)]
pub struct Scalar<T> {
    data: T,
    shape: DimDyn,
    spec: ArraySpecOwned,
}
impl<T> Scalar<T> {
    /// Create a `Scalar` storage that broadcasts `data` across `shape`, which may be empty (0-D).
    ///
    /// # Errors
    ///
    /// Returns an error if `shape.len()` exceeds the maximum supported number
    /// of dimensions, if a dim of `shape` exceeds `i64::MAX` or its byte size
    /// overflows `u64`, or if `T` has a zero itemsize.
    pub fn new(data: T, shape: &[u64]) -> Result<Self>
    where
        T: Dtyped,
    {
        check_ndim(shape.len())?;
        let shape = DimDyn::from_slice(shape);

        let mut spec = ArraySpecOwned::new_uncompressed(
            &shape.0,
            &T::DTYPE,
            ArraySpecFlags::new().with_read_tiling(ReadTiling::ZeroCopy),
        )?;
        // Reading a scalar element is free, and it broadcasts over every dimension.
        spec.dynamic_mut().element_cost = 0.0;

        Ok(Self { data, shape, spec })
    }

    /// Get the (singular) value of this storage.
    #[inline(always)]
    pub fn data(&self) -> &T {
        &self.data
    }
}

impl<T> crate::util::Sealed for Scalar<T> {}
impl<T> StorageBase for Scalar<T>
where
    T: Dtyped,
{
    type ElementType = T;

    #[inline]
    fn read_data<'a>(
        &'a self,
        index: &Index<'_>,
        _context: &Context,
        out: OutBuf<'_, 'a>,
    ) -> Result<()> {
        check_out_buf(&out, self.shape(), index, self.dtype().itemsize() as usize)?;
        let ndim = index.ndim();
        let dtype = T::DTYPE;

        match out.0 {
            // Lend a single-element view with all-zero strides: every position reads the same byte.
            OutBufInner::Pull(slot) => {
                let src = unsafe { cast_slice::<T, u8>(std::slice::from_ref(&self.data)) };
                write_out_buf_slot(slot, unsafe {
                    StridedBuf::from_slice(src, dim_arr(ndim, |_| 0usize))
                });
            }
            OutBufInner::Push(out) => {
                let read_shape = index.size();
                if out.is_contiguous_aligned(read_shape, &dtype) {
                    // Fill the region in one tight loop.
                    let region_len = read_shape.iter().product::<usize>() * size_of::<T>();
                    let (out_buf, _) = out.data_mut();
                    let items = unsafe { std::slice::from_raw_parts_mut(out_buf, region_len) };
                    for item in unsafe { cast_slice_mut::<u8, MaybeUninit<T>>(items) } {
                        item.write(self.data);
                    }
                } else {
                    // Write the scalar to each strided output position
                    let src = unsafe { cast_slice::<T, u8>(std::slice::from_ref(&self.data)) };
                    let src_strides = dim_arr(ndim, |_| 0usize);
                    unsafe {
                        out.copy_from(src.as_ptr(), src_strides.as_ref(), read_shape, &dtype)
                    };
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn read_as_elementwise_pipeline<'a, T2>(
        &'a self,
        index: &Index<'_>,
        _context: &Context,
    ) -> Result<impl ElementwisePipeline<T2> + use<'a, T2, T>>
    where
        T2: Dtyped,
    {
        check_dtype(&T2::DTYPE, &T::DTYPE)?;
        check_get_range(self.shape(), index)?;
        // SAFETY: `check_dtype` accepted `T` and `T2` as the same dtype.
        let value = unsafe { std::mem::transmute_copy::<T, T2>(&self.data) };

        struct Constant<T>(T);
        impl<T: Dtyped> ElementwisePipelineImpl<T> for Constant<T> {
            // The value lives in the node, so there is nothing to walk.
            const N_OPERANDS: Option<usize> = Some(0);
            const MAX_ITEMSIZE: usize = size_of::<T>();

            #[inline]
            fn operands<'s>(&'s self) -> impl Iterator<Item = &'s Operand<'s>> + 's {
                std::iter::empty()
            }

            #[inline(always)]
            unsafe fn read_bulk<const N: usize, const CONTIGUOUS: bool, S: fearless_simd::Simd>(
                &self,
                _offset: usize,
                _status: &mut crate::error::ArithmeticStatus,
                _simd: S,
            ) -> [T; N] {
                [self.0; N]
            }
        }

        Ok(Constant(value))
    }

    #[inline(always)]
    fn shape(&self) -> &[u64] {
        self.shape.as_slice()
    }
    #[inline(always)]
    fn dtype(&self) -> &Dtype {
        Dtype::new_ref::<T>()
    }
    #[inline]
    fn spec(&self) -> ArraySpec<'_> {
        self.spec.as_ref()
    }

    fn info(&self) -> ArrayStorageInfo<'_> {
        ArrayStorageInfo::new("Scalar")
    }

    fn downcast_variant_ref(&self) -> Option<StorageVariantRef<'_>> {
        // A plain view of the one value, with every stride 0
        let data = (&raw const self.data).cast::<u8>();
        let strides = dim_arr(self.shape.ndim(), |_| 0);
        let view = unsafe {
            Array::<PlainView<'_, TypeDyn>>::plain_ndarray_ptr(
                data,
                self.shape.as_slice(),
                &strides,
                T::DTYPE,
            )
        };
        // Fails only for a shape with too many elements for a plain array
        Some(StorageVariantRef::plain(view.ok()?.into_storage()))
    }

    crate::ops::impl_element_type_change_default!();
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use crate::__private::Scalar;
    use crate::dtype::Dtyped;
    use crate::error::Result;
    use crate::storage::{Index, StorageExt};
    use crate::util::{DimArray, StorageExtTests};
    use crate::{Array, Context, StorageBase};

    pub fn plain_scalar<T>(value: T, shape: &[u64]) -> Result<Array<Scalar<T>>>
    where
        T: Dtyped,
    {
        Ok(Array::from_storage(Scalar::new(value, shape)?))
    }

    #[test]
    fn shape_that_no_block_layout_pads_without_overflow() {
        // A * B fits u64 with less than B to spare, so padding B by one item would overflow, and
        // an odd B has no power-of-two block. A scalar has no blocks to pad to.
        let b = (1u64 << 31) + 1;
        let a = u64::MAX / b;
        for shape in [[a, b, 1], [0, (1 << 32) - 1, (1 << 32) + 1]] {
            let s = plain_scalar(7u8, &shape).unwrap();
            assert_eq!(s.storage().spec().block_shape().as_slice(), &[1, 1, 1]);
        }
    }

    #[test]
    fn push_fills_only_the_region() {
        // A destination whose bytes run past the region (a sub-view of a larger buffer, like the
        // ones ops hand to inner reads): the bytes after the region must stay untouched.
        use crate::storage::StridedBuf;

        let a = plain_scalar(5i32, &[3, 4]).unwrap();
        let ctx = Context::default();
        let mut dst = [-1i32; 12];
        {
            let bytes = unsafe { crate::util::cast_slice_mut::<i32, u8>(&mut dst) };
            // Rows 1..3 of a 3x4 row-major buffer, starting at row 1.
            let mut out = unsafe {
                StridedBuf::from_slice_mut(
                    &mut bytes[16..],
                    DimArray::from_slice(&[16, 4]).unwrap(),
                )
            };
            a.storage()
                .read_data_push(&Index::new(&[0, 0], &[2, 4]).unwrap(), &ctx, &mut out)
                .unwrap();
        }
        assert_eq!(dst, [-1, -1, -1, -1, 5, 5, 5, 5, 5, 5, 5, 5]);

        let mut dst = [-1i32; 12];
        {
            let bytes = unsafe { crate::util::cast_slice_mut::<i32, u8>(&mut dst) };
            // Row 0 only, in a destination spanning all three rows.
            let mut out = unsafe {
                StridedBuf::from_slice_mut(bytes, DimArray::from_slice(&[16, 4]).unwrap())
            };
            a.storage()
                .read_data_push(&Index::new(&[0, 0], &[1, 4]).unwrap(), &ctx, &mut out)
                .unwrap();
        }
        assert_eq!(dst, [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1]);
    }

    // -----------------------------------------------------------------------
    // plain_scalar - shape [N]
    // -----------------------------------------------------------------------

    #[test]
    fn broadcast_1d_shape() {
        let a = plain_scalar(5i32, &[4]).unwrap();
        assert_eq!(a.shape(), &[4u64]);
    }

    #[test]
    fn broadcast_1d_read_i32() {
        let got = plain_scalar(5i32, &[4]).unwrap().to_ndarray().unwrap();
        assert_eq!(got, array![5i32, 5, 5, 5]);
    }

    #[test]
    fn broadcast_2d_shape() {
        let a = plain_scalar(1u8, &[3, 4]).unwrap();
        assert_eq!(a.shape(), &[3u64, 4]);
    }

    #[test]
    fn broadcast_2d_read_u8() {
        let got = plain_scalar(9u8, &[2, 3]).unwrap().to_ndarray().unwrap();
        assert_eq!(got, array![[9u8, 9, 9], [9, 9, 9]]);
    }

    #[test]
    fn broadcast_2d_subregion_read() {
        let got = plain_scalar(42i32, &[5, 5])
            .unwrap()
            .to_ndarray_sub(&[1..3, 2..4])
            .unwrap();
        assert_eq!(got, array![[42i32, 42], [42, 42]]);
    }

    #[test]
    fn broadcast_3d_read_f32() {
        let got = plain_scalar(1.5f32, &[2, 3, 4])
            .unwrap()
            .to_ndarray()
            .unwrap();
        assert_eq!(
            got,
            ndarray::Array::from_shape_vec([2, 3, 4], vec![1.5f32; 24]).unwrap()
        );
    }

    // -----------------------------------------------------------------------
    // reduction on top of Scalar storage
    // -----------------------------------------------------------------------

    #[test]
    fn max_of_broadcast_scalar() {
        // max of a constant array is the constant itself
        let got = plain_scalar(7.0f64, &[3, 4])
            .unwrap()
            .max(0)
            .to_ndarray()
            .unwrap();
        assert_eq!(got, array![7.0f64, 7.0, 7.0, 7.0]);
    }

    #[test]
    fn sum_of_broadcast_scalar_i32() {
        // sum of [2,2,2] (3 rows, broadcast) over dim 0 = [6,6,6,6] as i64
        let got = plain_scalar(2i32, &[3, 4])
            .unwrap()
            .sum(0)
            .to_ndarray()
            .unwrap();
        assert_eq!(got, array![6i64, 6, 6, 6]);
    }

    #[test]
    fn clone_scalar() {
        let a = crate::Array::from_storage(Scalar::new(5i32, &[2, 3]).unwrap());
        let b = a.clone();
        assert_eq!(b.to_ndarray().unwrap(), array![[5, 5, 5], [5, 5, 5]]);
    }

    #[test]
    fn scalar_is_a_broadcast_plain_view() {
        let a = Array::from_storage(Scalar::new(5i32, &[2, 3]).unwrap());
        let variant = a.storage().downcast_variant_ref().unwrap();
        let view = Array::from_storage(variant.as_plain().unwrap());
        assert_eq!(view.strides(), &[0, 0]);
        let view = view.into_typed::<i32>().unwrap();
        assert_eq!(view.to_ndarray().unwrap(), array![[5, 5, 5], [5, 5, 5]]);
        assert!(!a.storage().is_compact_variant());

        let a = Array::from_storage(Scalar::new(2.5f64, &[]).unwrap());
        let variant = a.storage().downcast_variant_ref().unwrap();
        let view = Array::from_storage(variant.as_plain().unwrap());
        let view = view.into_typed::<f64>().unwrap();
        assert_eq!(view.to_ndarray().unwrap(), ndarray::arr0(2.5));

        // Too many elements for a plain array
        let a = Array::from_storage(Scalar::new(1u8, &[1 << 40, 1 << 23]).unwrap());
        assert!(!a.storage().is_plain_variant());
    }
}
