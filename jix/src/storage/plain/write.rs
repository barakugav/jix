use crate::Context;
use crate::error::{Result, check_get_range};
use crate::storage::{ArraySpec, ElementType, Index, OutBuf, Plain, StorageMut, StridedBuf};
use crate::util::{dim_arr, strided_span_bytes};

impl<ET: ElementType> StorageMut for Plain<ET> {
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
        let plain = &mut self.0;
        check_get_range(&plain.shape, index)?;
        let size = index.size();

        // Read the whole region first, so a failed read leaves the data as it was
        let start = dim_arr(index.ndim(), |_| 0);
        let sub_index = unsafe { Index::new_unchecked(&start, size) };
        let mut slot = None;
        data(&sub_index, context, OutBuf::pull(&mut slot))?;
        let src = slot.expect("a pull read puts its buffer in the slot");

        let offset = std::iter::zip(index.start(), &plain.strides)
            .map(|(&start, &stride)| start as usize * stride)
            .sum::<usize>();
        let span = strided_span_bytes(size, &plain.strides, plain.dtype.itemsize() as usize);
        let mut dst = unsafe {
            let dst_ptr = plain.data.as_ptr().add(offset);
            let dst_slice = std::slice::from_raw_parts_mut(dst_ptr, span);
            StridedBuf::from_slice_mut(dst_slice, plain.strides.clone())
        };
        let (src_data, src_strides) = src.data();
        unsafe { dst.copy_from(src_data, src_strides, size, &plain.dtype) };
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
}
