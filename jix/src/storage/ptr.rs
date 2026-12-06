use std::rc::Rc;
use std::sync::Arc;

use crate::dtype::{Dtype, Dtyped};
use crate::error::Result;
use crate::ops::ElementwisePipeline;
use crate::storage::{ArraySpec, ArrayStorageInfo, Index, OutBuf, StorageBase};
use crate::{Context, ElementType};

macro_rules! impl_array_storage_smart_ptr {
    (<$($gen:tt),*>, $Ptr:ty) => {
        impl_array_storage_smart_ptr!(<$($gen),*>, $Ptr, {
            crate::ops::impl_element_type_change_default!();
        });
    };
    (<$($gen:tt),*>, $Ptr:ty, { $($change_items:tt)* }) => {
        impl<$($gen),*> crate::storage::ArrayStorageImpl for $Ptr where S: StorageBase {}
        impl<$($gen),*> StorageBase for $Ptr where S: StorageBase {
            type ElementType = S::ElementType;

            #[inline(always)]
            fn read_data<'a>(
                &'a self,
                index: &crate::storage::Index<'_>,
                context: &crate::Context,
                out: OutBuf<'_, 'a>,
            ) -> crate::error::Result<()> {
                (**self).read_data(index, context, out)
            }

            #[allow(refining_impl_trait)]
            #[inline(always)]
            fn read_as_elementwise_pipeline<'a, T>(
                &'a self,
                index: &crate::storage::Index<'_>,
                context: &crate::Context,
            ) -> crate::error::Result<impl ElementwisePipeline<T> + use<'a, T, S>>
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
            fn dtype(&self) -> &crate::dtype::Dtype {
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
            fn downcast_variant_ref(&self) -> Option<crate::storage::StorageVariantRef<'_>> {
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
    ) -> crate::error::Result<Self::ElementTypeChange<NewET>> {
        (*self).element_type_change().map(Box::new)
    }
});
impl_array_storage_smart_ptr!(<S>, Rc<S>);
impl_array_storage_smart_ptr!(<S>, Arc<S>);

impl crate::storage::ArrayStorageImpl for &dyn StorageBase {}
impl StorageBase for &dyn StorageBase {
    type ElementType = crate::TypeDyn;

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
    fn downcast_variant_ref(&self) -> Option<crate::storage::StorageVariantRef<'_>> {
        (**self).downcast_variant_ref()
    }

    crate::ops::impl_element_type_change_default!();
}
