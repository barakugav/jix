use std::marker::PhantomData;

use crate::array::storage_read_data_tiled;
use crate::element_type::check_element_type;
use crate::ops::prelude::*;
use crate::storage::params::ReadSize;

/// Extracts one named field from a struct dtype array.
///
/// The input array must have a struct dtype with a field named `sub_field`. The output has the
/// dtype of that field and the same shape as the input.
///
/// The result is a lazy view.
///
/// This struct is the bare storage implementation, the operation is also available as
/// [`Array::dtype_sub_field()`](crate::Array::dtype_sub_field).
///
/// # Examples
/// ```rust
/// use jix::Array;
/// use ndarray::array;
///
/// #[derive(Copy, Clone, jix::dtype::Dtyped)]
/// #[repr(C)]
/// struct Point {
///     x: i32,
///     y: i32,
/// }
///
/// let pts = array![
///     Point { x: 1, y: 10 },
///     Point { x: 2, y: 20 },
///     Point { x: 3, y: 30 },
/// ];
/// let za = Array::compact_ndarray(&pts)?;
/// let xs = za.dtype_sub_field::<i32>("x").to_ndarray()?;
/// assert_eq!(xs, array![1, 2, 3]);
/// # Ok::<(), jix::Error>(())
/// ```
pub struct SubDtype<S, ET> {
    array: S,
    dtype: Dtype,
    element_type: PhantomData<ET>,
    sub_field_offset: Itemsize,
    spec: ArraySpecDynamic,
}
impl<S, ET> SubDtype<S, ET>
where
    S: StorageBase,
    ET: ElementType,
{
    /// Constructs a [`SubDtype`] storage. See the struct docs for semantics and examples.
    pub fn new(array: S, sub_field: &str) -> Result<Self> {
        let src_dtype = array.dtype();
        ensure!(
            src_dtype.shape().is_empty(),
            UnsupportedDtype,
            "Can only take sub-field of a struct dtype with non-custom shape, but got dtype {src_dtype}"
        );
        let sub_field_spec = src_dtype
            .fields()
            .and_then(|fields| fields.iter().find(|f| f.name == sub_field))
            .map(|f| (f.offset, &f.dtype));
        ensure!(
            sub_field_spec.is_some(),
            UnsupportedDtype,
            "dtype {src_dtype} does not have a field named '{sub_field}'"
        );
        let (offset, dtype) = sub_field_spec.unwrap();
        check_dtype_size_nonzero(dtype)?;

        check_element_type::<ET>(dtype)?;
        let inner_spec = array.spec();
        let mut spec = inner_spec.dynamic().clone();
        spec.flags = ArraySpecFlags::new()
            .with_read_tiling(inner_spec.read_tiling().pulled_view())
            .with_may_lock(inner_spec.may_lock());
        Ok(Self {
            dtype: dtype.clone(),
            element_type: PhantomData,
            sub_field_offset: offset,
            array,
            spec,
        })
    }

    /// Constructs an array with [`SubDtype`] storage. See the storage struct docs for
    /// semantics and examples.
    pub fn new_array(array: Array<S>, sub_field: &str) -> Result<Array<Self>> {
        Self::new(array.into_storage(), sub_field).map(Array::from_storage)
    }
}
impl<S, ET> crate::util::Sealed for SubDtype<S, ET> {}
impl<S, ET> StorageBase for SubDtype<S, ET>
where
    S: StorageBase,
    ET: ElementType,
{
    type ElementType = ET;

    #[inline]
    fn read_data<'a>(
        &'a self,
        index: &Index<'_>,
        context: &Context,
        out: OutBuf<'_, 'a>,
    ) -> Result<()> {
        check_out_buf(&out, self.shape(), index, self.dtype().itemsize() as usize)?;
        let dst_dtype = self.dtype();

        let inner_spec = self.array.spec();
        if inner_spec.flags().read_tiling() != ReadTiling::ZeroCopy {
            // Readers request to read a region sized by this array itemsize, and we would prefer
            // to just forward this read to the inner array, but when the inner's dtype is much
            // larger we split it to smaller reads.
            let read_size = context.read_size();
            let inner_itemsize = self.array.dtype().itemsize();
            let nitems = index.size().iter().product::<usize>() as u64;
            if nitems > 8 * read_size.nitems(inner_itemsize).1 {
                let scale =
                    |bytes: u64| bytes / inner_itemsize as u64 * dst_dtype.itemsize() as u64;
                let read_size = ReadSize::new(scale(read_size.min), scale(read_size.max));
                return storage_read_data_tiled(self, index, context, out, read_size);
            }
        }

        let tmp = self.array.read_data_pull(index, context)?;

        match out.0 {
            OutBufInner::Pull(slot) => {
                write_out_buf_slot(slot, unsafe {
                    tmp.with_offset(self.sub_field_offset as usize)
                });
            }
            OutBufInner::Push(out) => {
                let out_shape = index.size();
                debug_assert!(!out_shape.contains(&0));
                let (tmp_buf, src_strides) = tmp.data();
                let src = unsafe { tmp_buf.get_unchecked(self.sub_field_offset as usize..) };

                let (out_buf, out_strides) = out.data_mut();
                let copier = NdCopier::new(dst_dtype);
                unsafe {
                    copier.copy(
                        PtrNoalias::from_slice(src),
                        PtrMutNoalias::from_slice(out_buf),
                        out_shape,
                        src_strides,
                        out_strides,
                        dst_dtype,
                    )
                };
                context.return_buf_strided(tmp);
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn shape(&self) -> &[u64] {
        self.array.shape()
    }
    #[inline(always)]
    fn dtype(&self) -> &Dtype {
        &self.dtype
    }
    #[inline]
    fn spec(&self) -> ArraySpec<'_> {
        self.array.spec().with_dynamic_spec(&self.spec)
    }
    fn info(&self) -> ArrayStorageInfo<'_> {
        ArrayStorageInfo::new_deps("SubDtype", [&self.array])
    }

    type ElementTypeChange<NewET: ElementType> = SubDtype<S, NewET>;
    #[inline]
    fn element_type_change<NewET: ElementType>(self) -> Result<Self::ElementTypeChange<NewET>> {
        check_element_type::<NewET>(&self.dtype)?;
        Ok(SubDtype {
            array: self.array,
            dtype: self.dtype,
            element_type: PhantomData,
            sub_field_offset: self.sub_field_offset,
            spec: self.spec,
        })
    }
}

impl<S: StorageBase> Array<S> {
    /// Returns a view of one named field of a struct dtype. See [`SubDtype`] for details and
    /// examples.
    ///
    /// # Panics
    ///
    /// Panics if the array dtype is not a struct dtype, has an inner shape or has no field with the
    /// given name, or if the field dtype is zero-sized or not `T` (in case `T` is not
    /// [`TypeDyn`](crate::TypeDyn)).
    #[track_caller]
    pub fn dtype_sub_field<T>(self, sub_field: &str) -> Array<SubDtype<S, T>>
    where
        T: Dtyped,
    {
        SubDtype::new_array(self, sub_field).unwrap()
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use ndarray::array;

    use crate::dtype::Dtyped;
    use crate::storage::{Index, StorageExt};
    use crate::{Array, TypeDyn};

    #[test]
    fn field_of_a_wide_struct_is_read_in_pieces() {
        #[derive(Copy, Clone, crate::dtype::Dtyped)]
        #[dtyped(crate = "crate")]
        #[repr(C)]
        struct Record {
            label: u32,
            payload: [u8; 1020],
        }
        let records = (0..100u32).map(|label| Record {
            label,
            payload: [7; 1020],
        });
        let mut a = Array::compact_ndarray(&ndarray::Array1::from_iter(records)).unwrap();
        // 4 records per read, the 100 labels are one read at their own itemsize
        a.read_params_mut().set_read_size((1024, 4096));
        let labels = a.dtype_sub_field::<u32>("label");
        let expected = ndarray::Array1::from_iter(0..100u32);
        assert_eq!(labels.to_ndarray().unwrap(), expected);
        assert_eq!(labels.compact().unwrap().to_ndarray().unwrap(), expected);
    }

    #[derive(Copy, Clone, PartialEq, Debug, crate::dtype::Dtyped)]
    #[dtyped(crate = "crate")]
    #[repr(C)]
    struct Pair {
        x: i32,
        y: i32,
    }

    #[test]
    fn rejects_invalid_index() {
        let pts = ndarray::Array2::from_shape_fn((2, 3), |(i, j)| Pair {
            x: i as i32,
            y: j as i32,
        });
        let compact = Array::compact_ndarray(&pts).unwrap();
        let plain = Array::plain_ndarray_ref(&pts).unwrap();
        crate::util::assert_read_rejects_invalid_index(
            compact.view().dtype_sub_field::<i32>("y").storage(),
        );
        crate::util::assert_read_rejects_invalid_index(
            plain.view().dtype_sub_field::<i32>("x").storage(),
        );
    }

    #[test]
    fn basic_field_extraction() {
        let pts = ndarray::array![
            Pair { x: 1, y: 10 },
            Pair { x: 2, y: 20 },
            Pair { x: 3, y: 30 },
        ];
        let za = Array::compact_ndarray(&pts).unwrap();
        let xs = za.view().dtype_sub_field::<i32>("x").to_ndarray().unwrap();
        let ys = za.view().dtype_sub_field::<i32>("y").to_ndarray().unwrap();
        assert_eq!(xs, array![1, 2, 3]);
        assert_eq!(ys, array![10, 20, 30]);
    }

    #[test]
    fn pull_returns_zero_copy_field_view() {
        use crate::Context;

        let pts = ndarray::array![
            Pair { x: 1, y: 10 },
            Pair { x: 2, y: 20 },
            Pair { x: 3, y: 30 },
        ];
        let za = Array::compact_ndarray(&pts).unwrap();
        let field = za.dtype_sub_field::<i32>("y");
        let ctx = Context::default();

        // Pull path (out = None) must return a strided view of the inner buffer, not a copy.
        let view = field
            .storage()
            .read_data_pull(&Index::new(&[0], &[3]).unwrap(), &ctx)
            .unwrap();
        // The give-away that it is zero-copy: the stride is the inner struct's stride (8 bytes),
        // not the field-packed stride (4) that a materialized copy would carry.
        assert_eq!(view.strides(), &[std::mem::size_of::<Pair>()]);

        // Reading each element through the stride yields the `y` field.
        let base = view.data_ptr();
        let stride = view.strides()[0];
        let ys: Vec<i32> = (0..3)
            .map(|i| unsafe { base.add(i * stride).cast::<i32>().read_unaligned() })
            .collect();
        assert_eq!(ys, vec![10, 20, 30]);

        // An empty pull must not panic on the sub-field shift.
        let empty = field.to_buf_strided(&[0..0], None).unwrap();
        assert_eq!(empty.strides().len(), 1);
    }

    #[test]
    fn error_not_struct_dtype() {
        let a = Array::compact_ndarray(&ndarray::array![1i32, 2, 3]).unwrap();
        assert!(super::SubDtype::<_, TypeDyn>::new_array(a, "x").is_err());
    }

    #[test]
    fn error_field_not_found() {
        let pts = ndarray::array![Pair { x: 1, y: 10 }];
        let za = Array::compact_ndarray(&pts).unwrap();
        assert!(super::SubDtype::<_, TypeDyn>::new_array(za, "z").is_err());
    }

    proptest::proptest! {
        #[test]
        fn proptest_sub_fields(
            pairs in proptest::collection::vec(
                (proptest::num::i32::ANY, proptest::num::i32::ANY),
                1usize..=100,
            )
        ) {
            let pair_structs: Vec<Pair> = pairs.iter().map(|&(x, y)| Pair { x, y }).collect();
            let n = pair_structs.len();
            let nd = ndarray::Array::from_shape_vec([n], pair_structs).unwrap();
            let za = Array::compact_ndarray(&nd).unwrap();
            let expected_x = ndarray::Array::from_shape_vec([n],
                pairs.iter().map(|&(x, _)| x).collect::<Vec<_>>(),
            ).unwrap();
            let expected_y = ndarray::Array::from_shape_vec([n],
                pairs.iter().map(|&(_, y)| y).collect::<Vec<_>>(),
            ).unwrap();
            crate::util::assert_array_matches(&za.view().dtype_sub_field::<i32>("x"), &expected_x);
            crate::util::assert_array_matches(&za.view().dtype_sub_field::<i32>("y"), &expected_y);
        }
    }

    #[test]
    fn zero_itemsize_field_is_rejected() {
        // A struct may legally carry a zero-sized field, and `SubDtype` hands that field's dtype back
        // verbatim. The resulting view reuses the inner's spec, so it never passes through
        // `CompactParams::tune` - the check has to live in `SubDtype::new`.
        #[derive(Copy, Clone, PartialEq, Debug, crate::dtype::Dtyped)]
        #[dtyped(crate = "crate")]
        #[repr(C)]
        struct Empty {}

        #[derive(Copy, Clone, PartialEq, Debug, crate::dtype::Dtyped)]
        #[dtyped(crate = "crate")]
        #[repr(C)]
        struct WithEmpty {
            nothing: Empty,
            value: i32,
        }

        assert_eq!(Empty::DTYPE.itemsize(), 0);
        let items = ndarray::array![
            WithEmpty {
                nothing: Empty {},
                value: 1
            },
            WithEmpty {
                nothing: Empty {},
                value: 2
            },
        ];
        let za = Array::compact_ndarray(&items).unwrap();

        let err = crate::ops::SubDtype::<_, TypeDyn>::new_array(za.view(), "nothing")
            .map(|_| ())
            .unwrap_err();
        assert_eq!(err.kind(), crate::error::ErrorKind::UnsupportedDtype);

        // The sibling field of a real size is still fine.
        let values = za
            .view()
            .dtype_sub_field::<i32>("value")
            .to_ndarray()
            .unwrap();
        assert_eq!(values, array![1, 2]);
    }
}
