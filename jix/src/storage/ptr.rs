use std::rc::Rc;
use std::sync::Arc;

use crate::dtype::{Dtype, Dtyped};
use crate::error::Result;
use crate::ops::ElementwisePipeline;
use crate::storage::{
    ArraySpec, ArrayStorageImpl, ArrayStorageInfo, Index, OutBuf, StorageBase, StorageMut,
    StorageVariantRef,
};
use crate::{Context, ElementType, TypeDyn};

macro_rules! impl_array_storage_smart_ptr {
    (<$($gen:tt),*>, $Ptr:ty) => {
        impl_array_storage_smart_ptr!(<$($gen),*>, $Ptr, {
            crate::ops::impl_element_type_change_default!();
        });
    };
    (<$($gen:tt),*>, $Ptr:ty, { $($change_items:tt)* }) => {
        impl<$($gen),*> ArrayStorageImpl for $Ptr where S: StorageBase {}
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

impl ArrayStorageImpl for &dyn StorageBase {}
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

macro_rules! impl_storage_mut_shared_ptr {
    ($Ptr:ident) => {
        impl<S> StorageMut for $Ptr<S>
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
impl_storage_mut_shared_ptr!(Rc);
impl_storage_mut_shared_ptr!(Arc);
