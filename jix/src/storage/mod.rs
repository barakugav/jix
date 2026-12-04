//! Storage backends for [`Array`](crate::Array).
//!
//! Every `Array<S>` is backed by a storage `S` implementing [`StorageBase`], which exposes three
//! main things: the array's shape, its element dtype, and [`read_data`](StorageBase::read_data),
//! which reads any rectangular sub-region as a [`StridedBuf`] - a borrowed view, a freshly
//! materialized buffer, or bytes written into a caller-supplied destination. All other operations
//! are built on these three.
//!
//! # Storage implementations
//!
//! The primary storages are block-compressed:
//! - [`Compact`] - heap-allocated
//! - [`CompactMmap`] - memory-mapped file
//!
//! [`Plain`] (owned) and [`PlainView`] (borrowed) are zero-copy views into a contiguous or strided
//! in-memory buffer, so uncompressed data can be combined with compact arrays.
//!
//! Operations on `Array` produce lazy views whose storage wraps the original and applies
//! the transformation at read time. These are defined in [`jix::ops`](crate::ops) and include shape
//! operations (`Reshape`, `Slice`, `PermuteDims`, `Broadcast`, ...), element-wise operations
//! (`Neg`, `Add`, `Exp`, `Cast`, ...), reductions (`Sum`, `Mean`, ...), etc.
//!
//! # Element types
//!
//! Every storage carries its compile-time element type as the associated type
//! **[`ElementType`]**: either the element type itself, e.g. `f32` (known at compile time), or
//! [`TypeDyn`] (only known at runtime, e.g. for arrays loaded from disk). The number of dims is
//! always a runtime property, read from [`shape`](StorageBase::shape).
//!
//! [`Storage`] is a shorthand for `StorageBase<ElementType = T>`. All
//! element-wise operations require it, so the compiler can dispatch to the correct scalar
//! implementation.
//!
//! Arrays built from typed sources (e.g. [`Array::compact_ndarray`](crate::Array::compact_ndarray))
//! are typed. Arrays loaded from disk carry [`TypeDyn`]; call
//! [`Array::into_typed::<T>()`](crate::Array::into_typed) to assert the expected element
//! type and regain compile-time tracking.

mod core_trait;
pub use core_trait::StorageVariantRef; // StorageVariantRef is doc(hidden), keep in a separate `pub use`
pub(crate) use core_trait::{ArrayStorageExt, ArrayStorageImpl};
pub use core_trait::{Storage, StorageBase, StorageMut};

mod compact;
pub use compact::*;

pub(crate) mod plain;
pub use plain::{Plain, PlainBase, PlainStorageMethods, PlainStorageMethodsMut, PlainView};

pub(crate) mod params;
pub use params::ArraySpec; // ArraySpec is doc(hidden), keep in a separate `pub use`
pub use params::{CompactParams, ReadParams, StorageReadParamsMut};

pub use crate::archive::ArchiveValidation;
pub use crate::codec::{Codec, Filter};

mod any;
pub use any::*;

pub use crate::util::{ArraySequence, ArraySequenceElementType, ArraySequenceTyped};

pub(crate) mod block;
pub use block::BlockSize;

pub(crate) mod cache_id;

pub(crate) mod scalar;

mod buf;
pub use buf::*;

mod index;
pub use index::Index;
pub(crate) use index::split_ranges;

mod info;
pub use info::*;

use std::rc::Rc;
use std::sync::Arc;

use crate::dtype::{Dtype, Dtyped};
use crate::error::Result;
use crate::ops::ElementwisePipeline;
use crate::{Context, ElementType, TypeDyn};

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

macro_rules! impl_array_storage_forward {
    (<$($generics:tt),* $(,)?>) => {
        crate::storage::impl_array_storage_forward!('a, T, <$($generics),*>);
    };

    ($lifetime:tt, $T:ident, <$($generics:tt),* $(,)?>) => {
        #[inline(always)]
        fn read_data<'rd>(
            &'rd self,
            index: &crate::storage::Index<'_>,
            context: &crate::Context,
            out: crate::storage::OutBuf<'_, 'rd>,
        ) -> crate::error::Result<()> {
            self.0.read_data(index, context, out)
        }

        #[allow(refining_impl_trait)]
        #[inline(always)]
        fn read_as_elementwise_pipeline<$lifetime, $T>(
            &$lifetime self,
            index: &crate::storage::Index<'_>,
            context: &crate::Context,
        ) -> crate::error::Result<impl crate::ops::ElementwisePipeline<$T> + use<$lifetime, $T, $($generics),*>>
        where
            $T: crate::dtype::Dtyped,
        {
            self.0.read_as_elementwise_pipeline(index, context)
        }

        #[inline(always)]
        fn shape(&self) -> &[u64] {
            self.0.shape()
        }
        #[inline(always)]
        fn dtype(&self) -> &crate::dtype::Dtype {
            self.0.dtype()
        }
        #[inline(always)]
        fn spec(&self) -> crate::storage::ArraySpec<'_> {
            self.0.spec()
        }
        #[inline]
        fn downcast_variant_ref(
            &self,
        ) -> Option<crate::storage::StorageVariantRef<'_>> {
            self.0.downcast_variant_ref()
        }
    };
}
pub(crate) use impl_array_storage_forward;

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::Arc;

    use ndarray::array;

    use crate::Array;

    #[test]
    fn smart_ptr_storage() {
        let nd = array![[1.0f32, -2.0, 3.0], [4.0, 5.0, -6.0]];
        let compact = || Array::compact_ndarray(&nd).unwrap().into_storage();
        let expected = &nd + &nd.mapv(|x| -x * 2.0);

        let boxed = Array::from_storage(Box::new(compact()));
        let rc = Array::from_storage(Rc::new(compact()));
        let arc = Array::from_storage(Arc::new(compact()));

        assert_eq!(boxed.to_ndarray().unwrap(), nd);
        assert_eq!(rc.to_ndarray().unwrap(), nd);
        assert_eq!(arc.to_ndarray().unwrap(), nd);

        let res = (boxed + (-rc).map(|x| x * 2.0f32)).to_ndarray().unwrap();
        assert_eq!(res, expected);
        assert_eq!(arc.shape(), &[2, 3]);

        let boxed: Array<Box<crate::storage::Compact<crate::TypeDyn>>> =
            Array::from_storage(Box::new(compact())).into_typed_dyn();
        let typed = boxed.into_typed::<f32>().unwrap();
        assert_eq!(typed.to_ndarray().unwrap(), nd);
    }
}
