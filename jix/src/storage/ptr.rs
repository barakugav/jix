use std::rc::Rc;
use std::sync::Arc;

use crate::dtype::{Dtype, Dtyped};
use crate::error::Result;
use crate::ops::ElementwisePipeline;
use crate::storage::{
    ArraySpec, ArrayStorageInfo, Index, OutBuf, StorageBase, StorageMut, StorageVariantRef,
};
use crate::{Context, ElementType, TypeDyn};

macro_rules! impl_array_storage_smart_ptr {
    (<$($gen:tt),*>, $Ptr:ty) => {
        impl_array_storage_smart_ptr!(<$($gen),*>, $Ptr, {
            crate::ops::impl_element_type_change_default!();
        });
    };
    (<$($gen:tt),*>, $Ptr:ty, { $($change_items:tt)* }) => {
        impl<$($gen),*> StorageBase for $Ptr where S: StorageBase {
            type ElementType = S::ElementType;

            #[inline(always)]
            fn read_data<'a>(
                &'a self,
                index: &Index<'_>,
                context: &Context,
                out: OutBuf<'_, 'a>,
            ) -> Result<()> {
                (**self).read_data(index, context, out)
            }

            #[allow(refining_impl_trait)]
            #[inline(always)]
            fn read_as_elementwise_pipeline<'a, T>(
                &'a self,
                index: &Index<'_>,
                context: &Context,
            ) -> Result<impl ElementwisePipeline<T> + use<'a, T, S>>
            where
                T: Dtyped,
            {
                (**self).read_as_elementwise_pipeline(index, context)
            }

            #[inline(always)]
            fn shape(&self) -> &[u64] {
                (**self).shape()
            }

            #[inline(always)]
            fn dtype(&self) -> &Dtype {
                (**self).dtype()
            }

            #[inline]
            fn spec(&self) -> ArraySpec<'_> {
                (**self).spec()
            }

            fn info(&self) -> ArrayStorageInfo<'_> {
                (**self).info()
            }

            #[inline]
            fn downcast_variant_ref(&self) -> Option<StorageVariantRef<'_>> {
                (**self).downcast_variant_ref()
            }

            $($change_items)*
        }
    };
}
impl_array_storage_smart_ptr!(<'s, S>, &'s S);
impl_array_storage_smart_ptr!(<'s, S>, &'s mut S);
impl_array_storage_smart_ptr!(<S>, Box<S>, {
    type ElementTypeChange<NewET: ElementType> = Box<S::ElementTypeChange<NewET>>;

    #[inline]
    fn element_type_change<NewET: ElementType>(
        self,
    ) -> Result<Self::ElementTypeChange<NewET>> {
        (*self).element_type_change().map(Box::new)
    }
});
impl_array_storage_smart_ptr!(<S>, Rc<S>);
impl_array_storage_smart_ptr!(<S>, Arc<S>);

impl StorageBase for &dyn StorageBase {
    type ElementType = TypeDyn;

    #[inline(always)]
    fn read_data<'a>(
        &'a self,
        index: &Index<'_>,
        context: &Context,
        out: OutBuf<'_, 'a>,
    ) -> Result<()> {
        (**self).read_data(index, context, out)
    }

    #[inline(always)]
    fn shape(&self) -> &[u64] {
        (**self).shape()
    }

    #[inline(always)]
    fn dtype(&self) -> &Dtype {
        (**self).dtype()
    }

    #[inline]
    fn spec(&self) -> ArraySpec<'_> {
        (**self).spec()
    }

    fn info(&self) -> ArrayStorageInfo<'_> {
        (**self).info()
    }

    #[inline]
    fn downcast_variant_ref(&self) -> Option<StorageVariantRef<'_>> {
        (**self).downcast_variant_ref()
    }

    crate::ops::impl_element_type_change_default!();
}

macro_rules! impl_storage_mut_ptr {
    (<$($gen:tt),*>, $Ptr:ty) => {
        impl<$($gen),*> StorageMut for $Ptr where S: StorageMut {
            #[inline]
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
                unsafe { (**self).write_data_fn(index, context, spec, data) }
            }

            #[inline]
            unsafe fn write_data_fn_dyn<'a>(
                &mut self,
                index: &Index<'_>,
                context: &Context,
                spec: Option<&ArraySpec<'_>>,
                data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
            ) -> Result<()> {
                unsafe { (**self).write_data_fn_dyn(index, context, spec, data) }
            }
        }
    };
}
impl_storage_mut_ptr!(<'s, S>, &'s mut S);
impl_storage_mut_ptr!(<S>, Box<S>);

/// Mutations through a shared pointer are possible if &S is mutable, e.g. a
/// [`StorageRwLock`](crate::storage::StorageRwLock).
macro_rules! impl_storage_mut_shared_ptr {
    (<$($gen:tt),*>, $Ptr:ty) => {
        impl<$($gen),*> StorageMut for $Ptr
        where
            S: StorageBase,
            for<'s> &'s S: StorageMut,
        {
            #[inline]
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
                let mut storage: &S = self;
                unsafe { storage.write_data_fn(index, context, spec, data) }
            }

            #[inline]
            unsafe fn write_data_fn_dyn<'a>(
                &mut self,
                index: &Index<'_>,
                context: &Context,
                spec: Option<&ArraySpec<'_>>,
                data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
            ) -> Result<()> {
                let mut storage: &S = self;
                unsafe { storage.write_data_fn_dyn(index, context, spec, data) }
            }
        }
    };
}
impl_storage_mut_shared_ptr!(<S>, Rc<S>);
impl_storage_mut_shared_ptr!(<S>, Arc<S>);
impl_storage_mut_shared_ptr!(<'p, S>, &'p Rc<S>);
impl_storage_mut_shared_ptr!(<'p, S>, &'p Arc<S>);
impl_storage_mut_shared_ptr!(<'p, S>, &'p Box<S>);
impl_storage_mut_shared_ptr!(<'p, 't, S>, &'p &'t S);

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::Arc;

    use ndarray::{Ix2, array};

    use crate::Array;
    use crate::storage::{Compact, Storage, StorageMut, StorageRwLock};

    fn assert_mutable<S: StorageMut + Storage<Item = i32>>(mut a: Array<S>) {
        a.set(&[0, 1], 7).unwrap();
        a.assign_ndarray(&[1, 0], &array![[8i32, 9]]).unwrap();
        assert_eq!(a.to_ndarray::<Ix2>().unwrap(), array![[1, 7, 3], [8, 9, 6]]);
    }

    fn compact() -> Compact<i32> {
        Array::compact_ndarray(&array![[1i32, 2, 3], [4, 5, 6]])
            .unwrap()
            .into_storage()
    }

    fn locked() -> StorageRwLock<Compact<i32>> {
        StorageRwLock::new(compact())
    }

    #[test]
    fn storage_mut_ptrs() {
        let mut storage = compact();
        assert_mutable(Array::from_storage(&mut storage));
        assert_eq!(
            Array::from_storage(storage).to_ndarray::<Ix2>().unwrap(),
            array![[1, 7, 3], [8, 9, 6]]
        );
        assert_mutable(Array::from_storage(Box::new(compact())));
        assert_mutable(Array::from_storage(Box::new(locked())));
    }

    #[test]
    fn storage_mut_shared_ptrs() {
        assert_mutable(Array::from_storage(Rc::new(locked())));
        assert_mutable(Array::from_storage(Arc::new(locked())));
        assert_mutable(Array::from_storage(Rc::new(Rc::new(locked()))));
        assert_mutable(Array::from_storage(Arc::new(Arc::new(locked()))));
        assert_mutable(Array::from_storage(Arc::new(Box::new(locked()))));
        let lock = locked();
        assert_mutable(Array::from_storage(Arc::new(&lock)));

        // a view of a shared array is mutable as the array is, and the mutation is shared
        let rc = Array::from_storage(Rc::new(locked()));
        assert_mutable(rc.view());
        let arc = Array::from_storage(Arc::new(locked()));
        assert_mutable(arc.view());
        assert_eq!(
            arc.to_ndarray::<Ix2>().unwrap(),
            array![[1, 7, 3], [8, 9, 6]]
        );
        let boxed = Array::from_storage(Box::new(locked()));
        assert_mutable(boxed.view());
        let borrowed = Array::from_storage(&lock);
        assert_mutable(borrowed.view());
    }
}
