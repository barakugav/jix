use crate::Context;
use crate::error::{Result, check_get_range};
use crate::storage::{
    ArraySpec, ElementType, Index, OutBuf, Plain, PlainBase, PlainDataMut, StorageMut, StridedBuf,
};
use crate::util::{dim_arr, strided_span_bytes};

impl<A: PlainDataMut, ET: ElementType> StorageMut for PlainBase<A, ET> {
    unsafe fn write_data_fn<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        _spec: Option<&ArraySpec<'_>>,
        mut data: impl FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()>
    where
        Self: Sized,
    {
        check_get_range(&self.shape, index)?;
        let size = index.size();

        // Read the whole region first, so a failed read leaves the data as it was
        let start = dim_arr(index.ndim(), |_| 0);
        let sub_index = unsafe { Index::new_unchecked(&start, size) };
        let mut slot = None;
        data(&sub_index, context, OutBuf::pull(&mut slot))?;
        let src = slot.expect("a pull read puts its buffer in the slot");

        let offset = std::iter::zip(index.start(), &self.strides)
            .map(|(&start, &stride)| start as usize * stride)
            .sum::<usize>();
        let span = strided_span_bytes(size, &self.strides, self.dtype.itemsize() as usize);
        let mut dst = unsafe {
            let dst_ptr = self.data.as_ptr().add(offset);
            let dst_slice = std::slice::from_raw_parts_mut(dst_ptr, span);
            StridedBuf::from_slice_mut(dst_slice, self.strides.clone())
        };
        let (src_data, src_strides) = src.data();
        unsafe { dst.copy_from(src_data, src_strides, size, &self.dtype) };
        context.return_buf_strided(src);
        Ok(())
    }

    unsafe fn write_data_fn_dyn<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        spec: Option<&ArraySpec<'_>>,
        data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()> {
        unsafe { self.write_data_fn(index, context, spec, data) }
    }
}

impl<ET: ElementType> StorageMut for Plain<ET> {
    unsafe fn write_data_fn<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        spec: Option<&ArraySpec<'_>>,
        data: impl FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()>
    where
        Self: Sized,
    {
        unsafe { self.0.write_data_fn(index, context, spec, data) }
    }

    unsafe fn write_data_fn_dyn<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        spec: Option<&ArraySpec<'_>>,
        data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()> {
        unsafe { self.0.write_data_fn_dyn(index, context, spec, data) }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Array, Context};

    #[test]
    fn a_failed_write_changes_nothing() {
        use crate::storage::{Index, StorageMut};

        let nd = ndarray::Array2::from_shape_fn((3, 4), |(i, j)| (i * 4 + j) as i32);
        let mut a = Array::plain_ndarray(nd.clone()).unwrap();
        let src = Array::plain_ndarray(-&nd).unwrap();
        let context = Context::new().unwrap();
        let index = unsafe { Index::new_unchecked(&[1, 1], &[2, 3]) };
        // Fails after reading the whole source
        let res = unsafe {
            a.storage
                .write_data_fn(&index, &context, None, |sub_idx, context, out| {
                    src.to_buf_strided_checked(sub_idx, out, Some(context))?;
                    crate::error::bail!(InvalidArgument, "write fails")
                })
        };
        assert!(res.is_err());
        assert_eq!(a.to_ndarray().unwrap(), nd);
    }

    #[test]
    fn write_through_a_mut_view() {
        use ndarray::array;

        use crate::TypeDyn;
        use crate::dtype::Dtyped;
        use crate::storage::{PlainBase, PlainDataViewMut};

        // A view of the middle two columns
        let mut nd = ndarray::Array2::<i32>::zeros((3, 4));
        let data = unsafe { nd.as_mut_ptr().add(1) }.cast::<u8>();
        let storage = unsafe {
            PlainBase::<_, TypeDyn>::new(
                PlainDataViewMut::new(),
                data,
                &[3, 2],
                &[16, 4],
                i32::DTYPE,
            )
        }
        .unwrap();
        let mut a = Array::from_storage(storage).into_typed::<i32>().unwrap();
        a.assign_ndarray(&[1, 0], &array![[1i32, 2], [3, 4]])
            .unwrap();
        drop(a);
        assert_eq!(nd, array![[0, 0, 0, 0], [0, 1, 2, 0], [0, 3, 4, 0]]);
    }
}
