use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;

use super::StorageAny;
use super::immutable::StorageStatic;
use super::repr::{AnyHeader, alloc_storage_any, drop_storage_any};
use crate::dtype::Dtype;
use crate::element_type::check_element_type;
use crate::error::Result;
use crate::storage::{ArraySpec, ArrayStorageInfo, Index, OutBuf, StorageMut};
use crate::{Context, Dimension, ElementType, StorageBase, TypeDyn};

/// A type-erased storage that can be written in place: any [`StorageMut`] behind an owning
/// pointer, with reads and writes forwarded to it dynamically.
///
/// Like [`StorageAny`], but owned like a `Box` instead of shared like
/// an `Arc`: it can't be cloned, so it can always be written. Use
/// [`ArrayAnyMut`](crate::ArrayAnyMut) (the alias `Array<StorageAnyMut<ET>>`); convert an array
/// with [`Array::into_any_mut`](crate::Array::into_any_mut).
pub struct StorageAnyMut<ET = TypeDyn> {
    // Points to the storage, in an allocation laid out as for `StorageAny`
    storage: NonNull<dyn StorageMutStatic>,
    element_type: PhantomData<ET>,
}

// type alias for `StorageMut + std::any::Any`
trait StorageMutStatic: StorageStatic + StorageMut {}
impl<S: StorageMut + std::any::Any + Send + Sync> StorageMutStatic for S {}

impl<ET> StorageAnyMut<ET> {
    pub(crate) fn new<S>(storage: S) -> Self
    where
        S: StorageMut<ElementType = ET> + std::any::Any + Send + Sync + 'static,
    {
        // As in StorageAny::new, keep the code here minimal
        let storage = ManuallyDrop::new(storage); // will be moved bytewise into the allocation
        Self {
            storage: alloc_storage_any(&*storage).cast::<S>(),
            element_type: PhantomData,
        }
    }

    #[inline(always)]
    fn header(&self) -> &AnyHeader {
        unsafe { &*AnyHeader::from_storage(self.storage.as_ptr()) }
    }

    #[inline(always)]
    fn storage(&self) -> &(dyn StorageMut + Send + Sync) {
        unsafe { self.storage.as_ref() }
    }

    #[inline(always)]
    fn storage_mut(&mut self) -> &mut (dyn StorageMut + Send + Sync) {
        unsafe { self.storage.as_mut() }
    }

    /// The erased storage as [`Any`](std::any::Any), which allows downcasing to concrete types.
    ///
    /// ```
    /// use jix::Array;
    /// use jix::storage::{Compact, Plain};
    ///
    /// let a = Array::compact_ndarray(&ndarray::array![1i32, 2, 3])?.into_any_mut();
    /// assert!(a.storage().as_std_any().downcast_ref::<Compact<i32>>().is_some());
    /// assert!(a.storage().as_std_any().downcast_ref::<Plain<i32>>().is_none());
    /// # Ok::<(), jix::Error>(())
    /// ```
    pub fn as_std_any(&self) -> &dyn std::any::Any {
        unsafe { self.storage.as_ref() }
    }

    /// Converts into a [`StorageAny`], which can be cloned but not written, keeping the same
    /// allocation.
    ///
    /// ```
    /// use jix::{Array, ArrayAny};
    /// use ndarray::array;
    ///
    /// let mut a = Array::compact_ndarray(&array![1i32, 2, 3])?.into_any_mut();
    /// a.set(&[0], 10)?;
    /// let b: ArrayAny<i32> = Array::from_storage(a.into_storage().into_immutable());
    /// assert_eq!(b.clone().to_ndarray()?, array![10, 2, 3]);
    /// # Ok::<(), jix::Error>(())
    /// ```
    pub fn into_immutable(self) -> StorageAny<ET> {
        let this = ManuallyDrop::new(self);
        // SAFETY: owned by `this` alone, so the refcount is still 1 as written by
        // `alloc_storage_any`
        unsafe { StorageAny::from_storage_ptr(this.storage) }
    }
}

impl<ET> Drop for StorageAnyMut<ET> {
    #[inline]
    fn drop(&mut self) {
        unsafe { drop_storage_any(self.storage) };
    }
}

// SAFETY: owned like a `Box`, and the metadata and the storage are `Send + Sync`
unsafe impl<ET: Send> Send for StorageAnyMut<ET> {}
unsafe impl<ET: Sync> Sync for StorageAnyMut<ET> {}

impl<ET> crate::storage::ArrayStorageImpl for StorageAnyMut<ET> {}
impl<ET: ElementType> StorageBase for StorageAnyMut<ET> {
    type ElementType = ET;

    #[inline(always)]
    fn read_data<'a>(
        &'a self,
        index: &Index<'_>,
        context: &Context,
        out: OutBuf<'_, 'a>,
    ) -> Result<()> {
        self.storage().read_data(index, context, out)
    }

    #[inline(always)]
    fn shape(&self) -> &[u64] {
        self.header().metadata.shape.as_slice()
    }

    #[inline(always)]
    fn dtype(&self) -> &Dtype {
        &self.header().metadata.dtype
    }

    #[inline]
    fn spec(&self) -> ArraySpec<'_> {
        self.header().metadata.spec.as_ref()
    }

    fn info(&self) -> ArrayStorageInfo<'_> {
        let storage: &dyn StorageBase = self.storage();
        ArrayStorageInfo::new_deps("AnyMut", [storage])
    }

    #[inline]
    fn downcast_variant_ref(&self) -> Option<crate::storage::StorageVariantRef<'_>> {
        self.storage().downcast_variant_ref()
    }

    type ElementTypeChange<NewET: ElementType> = StorageAnyMut<NewET>;
    #[inline]
    fn element_type_change<NewET: ElementType>(self) -> Result<Self::ElementTypeChange<NewET>> {
        check_element_type::<NewET>(self.dtype())?;
        let this = ManuallyDrop::new(self);
        Ok(StorageAnyMut {
            storage: this.storage,
            element_type: PhantomData,
        })
    }
}

impl<ET: ElementType> StorageMut for StorageAnyMut<ET> {
    #[inline]
    unsafe fn write_data_fn<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        spec: Option<&ArraySpec<'_>>,
        mut data: impl FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()>
    where
        Self: Sized,
    {
        unsafe {
            self.storage_mut()
                .write_data_fn_dyn(index, context, spec, &mut data)
        }
    }

    #[inline]
    unsafe fn write_data_fn_dyn<'a>(
        &mut self,
        index: &Index<'_>,
        context: &Context,
        spec: Option<&ArraySpec<'_>>,
        data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()> {
        unsafe {
            self.storage_mut()
                .write_data_fn_dyn(index, context, spec, data)
        }
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Ix2, array};

    use super::StorageAnyMut;
    use crate::storage::{ArrayStorageExt, Compact, Plain};
    use crate::{Array, StorageBase};

    #[test]
    fn any_mut_is_a_fat_pointer_with_a_niche() {
        assert_eq!(size_of::<StorageAnyMut>(), 2 * size_of::<usize>());
        assert_eq!(
            size_of::<Option<StorageAnyMut>>(),
            size_of::<StorageAnyMut>()
        );
    }

    #[test]
    fn any_mut_into_immutable_keeps_the_allocation() {
        let mut a = Array::compact_ndarray(&array![1i32, 2, 3])
            .unwrap()
            .into_any_mut();
        a.set(&[0], 10).unwrap();
        let ptr = std::ptr::from_ref(a.storage().as_std_any()).cast::<u8>();
        let b = Array::from_storage(a.into_storage().into_immutable());
        assert_eq!(
            std::ptr::from_ref(b.storage().as_std_any()).cast::<u8>(),
            ptr
        );
        assert!(
            b.storage()
                .as_std_any()
                .downcast_ref::<Compact<i32>>()
                .is_some()
        );
        assert_eq!(b.storage().info().name(), "Any");
        assert_eq!(b.shape(), [3]);

        // shared by clones, dropped by the last one
        let c = b.clone();
        drop(b);
        assert_eq!(c.to_ndarray().unwrap(), array![10i32, 2, 3]);
        let c = c.into_typed_dyn().into_typed::<i32>().unwrap();
        std::thread::spawn(move || drop(c)).join().unwrap();

        // through an erased element type
        let a = Array::plain_ndarray(array![1.0f32, 2.0])
            .unwrap()
            .into_any_mut()
            .into_typed_dyn();
        let b = Array::from_storage(a.into_storage().into_immutable());
        assert!(
            b.storage()
                .as_std_any()
                .downcast_ref::<Plain<f32>>()
                .is_some()
        );
        let b = b.into_typed::<f32>().unwrap();
        assert_eq!(b.to_ndarray().unwrap(), array![1.0f32, 2.0]);
    }

    #[test]
    fn any_mut_writes_in_place() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let src = Array::compact_ndarray(&array![[10i32, 20], [30, 40]]).unwrap();
        let expected = array![[1i32, 10, 20], [4, 30, 40]];

        let mut a = Array::compact_ndarray(&nd).unwrap().into_any_mut();
        assert_eq!(a.shape(), [2, 3]);
        a.assign_array(&[0, 1], &src, None).unwrap();
        assert_eq!(a.to_ndarray::<Ix2>().unwrap(), expected);
        a.set(&[1, 0], 7).unwrap();
        a.assign_ndarray(&[0, 0], &array![[8i32]]).unwrap();
        assert!(a.storage().as_compact().is_some());
        assert_eq!(a.storage().info().name(), "AnyMut");
        assert_eq!(a.to_ndarray().unwrap(), array![[8i32, 10, 20], [7, 30, 40]]);

        // a plain array is written in its own memory
        let a = Array::plain_ndarray(nd.clone()).unwrap();
        let ptr = a.data_ptr();
        let mut a = a.into_any_mut();
        a.assign_array(&[0, 1], &src, None).unwrap();
        let view = Array::from_storage(a.storage().as_plain().unwrap());
        assert_eq!(view.data_ptr(), ptr);
        assert_eq!(a.to_ndarray::<Ix2>().unwrap(), expected);

        // through an erased element type, keeping the allocation
        let mut a = Array::compact_ndarray(&nd)
            .unwrap()
            .into_any_mut()
            .into_typed_dyn();
        let ptr = a.storage().storage.cast::<u8>();
        a.assign_array(&[0, 1], &src.view().into_typed_dyn(), None)
            .unwrap();
        let mut a = a.into_typed::<i32>().unwrap();
        assert_eq!(a.storage().storage.cast::<u8>(), ptr);
        assert_eq!(a.to_ndarray::<Ix2>().unwrap(), expected);
        a.set(&[0, 0], 9).unwrap();
        assert_eq!(a.to_ndarray::<Ix2>().unwrap()[[0, 0]], 9);
        assert!(a.into_typed_dyn().into_typed::<f32>().is_err());
    }

    #[test]
    fn any_mut_erased_again_and_across_threads() {
        let nd = array![1i32, 2, 3];
        let compact = || Array::compact_ndarray(&nd).unwrap();

        // erased again, writable or read-only
        let mut a = compact().into_any_mut().into_any_mut();
        a.set(&[0], 10).unwrap();
        let b = a.into_any();
        assert_eq!(b.clone().to_ndarray().unwrap(), array![10i32, 2, 3]);
        assert!(b.is_compact());

        // read through a lazy view, then written again
        let mut a = compact().into_any_mut();
        assert_eq!((a.view() + 1).to_ndarray().unwrap(), array![2i32, 3, 4]);
        a.set(&[2], 30).unwrap();

        // moved to another thread, written and dropped there
        let a = std::thread::spawn(move || {
            a.set(&[1], 20).unwrap();
            a
        })
        .join()
        .unwrap();
        assert_eq!(a.to_ndarray().unwrap(), array![1i32, 20, 30]);
        std::thread::spawn(move || drop(a)).join().unwrap();

        // the metadata of every element type, as in `StorageAny`
        let a = Array::compact_ndarray(&array![[1.0f64, 2.0]]).unwrap();
        let (shape, dtype) = (a.shape().to_vec(), a.dtype().clone());
        let a = a.into_any_mut().into_typed_dyn();
        assert_eq!(a.shape(), shape);
        assert_eq!(a.dtype(), &dtype);
    }
}
