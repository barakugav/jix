use std::alloc::Layout;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::dtype::Dtype;
use crate::element_type::check_element_type;
use crate::error::Result;
use crate::storage::params::ArraySpecOwned;
use crate::storage::{ArraySpec, ArrayStorageInfo, Index, OutBuf};
use crate::{DimDyn, Dimension, ElementType, ReadContext, StorageBase, TypeDyn};

/// A type-erased storage: any storage behind a reference-counted pointer, with reads forwarded to
/// it dynamically.
///
/// Only the storage type is erased, the element type `ET` is kept. Cloning shares the storage,
/// like `Arc`. Use [`ArrayAny`](crate::ArrayAny) (the alias `Array<StorageAny<ET>>`) to hold
/// arrays of different storage types in one collection, such as a `Vec<ArrayAny<f32>>`; convert
/// an array with [`Array::into_any`](crate::Array::into_any).
pub struct StorageAny<ET = TypeDyn> {
    // Points to the storage. The header is right before it, in the same allocation, see
    // `alloc_layout`.
    storage: NonNull<dyn StorageBase + Send + Sync>,
    element_type: PhantomData<ET>,
}

struct AnyHeader {
    refcount: AtomicUsize,
    metadata: AnyMetadata,
}
struct AnyMetadata {
    shape: DimDyn,
    dtype: Dtype,
    spec: ArraySpecOwned,
}
impl<ET> StorageAny<ET> {
    pub(crate) fn new<S>(storage: S) -> Self
    where
        S: StorageBase<ElementType = ET> + std::any::Any + Send + Sync + 'static,
    {
        // Keep the code here minimal, as it is in a generic function with S, and it gets compiled
        // many many times. Most of the logic should be in alloc_storage_any
        let storage = ManuallyDrop::new(storage); // will be moved bytewise into the allocation
        let ptr = alloc_storage_any(&*storage).cast::<S>() as *mut (dyn StorageBase + Send + Sync);
        Self {
            storage: unsafe { NonNull::new_unchecked(ptr) },
            element_type: PhantomData,
        }
    }

    #[inline(always)]
    fn header(&self) -> &AnyHeader {
        unsafe { &*AnyHeader::from_storage(self.storage.as_ptr()) }
    }

    #[inline(always)]
    fn storage(&self) -> &(dyn StorageBase + Send + Sync) {
        unsafe { self.storage.as_ref() }
    }
}
/// The allocation behind a [`StorageAny`] is `{padding, header, storage}`: the padding goes before
/// the header, so the header ends where the storage starts, at a constant offset from it whatever
/// the storage's alignment.
///
/// Returns the allocation's layout and the storage's offset in it.
fn alloc_layout(storage: Layout) -> (Layout, usize) {
    Layout::new::<AnyHeader>().extend(storage).unwrap()
}
/// Copies `storage` into a new allocation, bytewise, writes the header before it, and returns
/// a pointer to the storage. The caller should treat `storage` as moved.
#[inline(never)]
fn alloc_storage_any(storage: &(dyn StorageBase + Send + Sync)) -> *mut u8 {
    let (layout, offset) = alloc_layout(Layout::for_value(storage));
    let header = AnyHeader {
        refcount: AtomicUsize::new(1),
        metadata: AnyMetadata::new(storage),
    };
    unsafe {
        let base = std::alloc::alloc(layout);
        if base.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        let dst = base.add(offset);
        let src = (storage as *const dyn StorageBase).cast::<u8>();
        std::ptr::copy_nonoverlapping(src, dst, size_of_val(storage));
        AnyHeader::from_storage(dst).write(header);
        dst
    }
}
impl<ET> Drop for StorageAny<ET> {
    #[inline]
    fn drop(&mut self) {
        // As in Arc::drop: release our writes to the last owner, which acquires them all
        if self.header().refcount.fetch_sub(1, Ordering::Release) == 1 {
            unsafe { drop_storage_any(self.storage) };
        }
    }
}
/// Drops a `StorageAny` allocation, including its header and storage, and frees the memory.
///
/// Starts with the acquire fence that pairs with the release decrements of the other owners.
///
/// # Safety
///
/// `storage` points to a storage allocated by [`alloc_storage_any`], its refcount just dropped to
/// zero, and no reference to it is left.
#[inline(never)]
unsafe fn drop_storage_any(storage: NonNull<dyn StorageBase + Send + Sync>) {
    std::sync::atomic::fence(Ordering::Acquire);
    unsafe {
        let (layout, offset) = alloc_layout(Layout::for_value(storage.as_ref()));
        let storage = storage.as_ptr();
        std::ptr::drop_in_place(AnyHeader::from_storage(storage));
        std::ptr::drop_in_place(storage);
        std::alloc::dealloc(storage.cast::<u8>().sub(offset), layout);
    }
}
impl<ET> Clone for StorageAny<ET> {
    #[inline]
    fn clone(&self) -> Self {
        // As in Arc::clone, the new reference is made from an existing one, so no ordering is needed
        let old_count = self.header().refcount.fetch_add(1, Ordering::Relaxed);
        if old_count > isize::MAX as usize {
            std::process::abort();
        }
        Self {
            storage: self.storage,
            element_type: PhantomData,
        }
    }
}

impl AnyHeader {
    /// The header of the allocation `storage` is in.
    ///
    /// # Safety
    ///
    /// `storage` points to a storage allocated by [`alloc_storage_any`].
    #[inline(always)]
    unsafe fn from_storage<T: ?Sized>(storage: *mut T) -> *mut Self {
        unsafe { storage.cast::<u8>().sub(size_of::<Self>()).cast() }
    }
}
impl AnyMetadata {
    fn new(storage: &dyn StorageBase) -> Self {
        let mut spec = storage.spec().to_owned();

        // A parent can't fuse through the erased storage, it reads it with `read_data`
        let flags = &mut spec.dynamic_mut().flags;
        *flags = flags.with_read_tiling(flags.read_tiling().forwarded());

        Self {
            shape: DimDyn::from_slice(storage.shape()),
            dtype: storage.dtype().clone(),
            spec,
        }
    }
}

impl<ET> crate::storage::ArrayStorageImpl for StorageAny<ET> {}
impl<ET: ElementType> StorageBase for StorageAny<ET> {
    type ElementType = ET;

    #[inline(always)]
    fn read_data<'a>(
        &'a self,
        index: &Index<'_>,
        context: &ReadContext,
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
        ArrayStorageInfo::new_deps("Any", [self.storage()])
    }

    #[inline]
    fn downcast_variant_ref(&self) -> Option<crate::storage::StorageVariantRef<'_>> {
        self.storage().downcast_variant_ref()
    }

    type ElementTypeChange<NewET: ElementType> = StorageAny<NewET>;
    #[inline]
    fn element_type_change<NewET: ElementType>(self) -> Result<Self::ElementTypeChange<NewET>> {
        check_element_type::<NewET>(self.dtype())?;
        let this = ManuallyDrop::new(self);
        Ok(StorageAny {
            storage: this.storage,
            element_type: PhantomData,
        })
    }
}

// SAFETY: the header is shared like an `Arc` would share it: the count is atomic, and the metadata and
// the storage are `Send + Sync`.
unsafe impl<ET: Send> Send for StorageAny<ET> {}
unsafe impl<ET: Sync> Sync for StorageAny<ET> {}
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AnyMetadata>();
};

#[cfg(test)]
mod tests {
    use std::alloc::Layout;
    use std::io::Cursor;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ndarray::{ArrayD, Axis, Ix1, Ix2, IxDyn, array, s};

    use super::{AnyHeader, StorageAny, alloc_layout};
    use crate::dtype::Dtyped;
    use crate::storage::{
        ArchiveValidation, ArrayStorageExt, Compact, CompactParams, PlainArrayMethods,
    };
    use crate::{Array, ArrayAny, StorageBase};

    fn small() -> Array<Compact<f32>> {
        Array::compact_ndarray(&array![1.0f32, 2.0, 3.0]).unwrap()
    }

    /// Checks where the storage and the header of `a` are, then reads `a` and a clone of it.
    fn check_any(a: ArrayAny<f32>, expected: &[f32]) {
        let storage = a.storage().storage;
        let (align, size) = unsafe {
            (
                align_of_val(storage.as_ref()),
                size_of_val(storage.as_ref()),
            )
        };
        let addr = storage.as_ptr().cast::<u8>().addr();
        assert_eq!(addr % align, 0);

        let (layout, offset) = alloc_layout(Layout::for_value(unsafe { storage.as_ref() }));
        let base = addr - offset;
        assert_eq!(base % layout.align(), 0);
        assert!(offset + size <= layout.size());
        let header = unsafe { AnyHeader::from_storage(storage.as_ptr()).addr() };
        assert_eq!(header % align_of::<AnyHeader>(), 0);
        assert!(header >= base);
        assert_eq!(header + size_of::<AnyHeader>(), addr);

        let expected = ndarray::Array1::from(expected.to_vec());
        let b = a.clone();
        assert_eq!(a.to_ndarray::<Ix1>().unwrap(), expected);
        drop(a);
        assert_eq!(b.to_ndarray::<Ix1>().unwrap(), expected);
    }

    struct DropCounter(Arc<AtomicUsize>);
    impl DropCounter {
        fn touch(&self) {}
    }
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// An erased `[1, 2, 3]` and the number of times its storage was dropped.
    fn tracked() -> (ArrayAny<f32>, Arc<AtomicUsize>) {
        let drops = Arc::new(AtomicUsize::new(0));
        let counter = DropCounter(drops.clone());
        let a = small().map(move |v: f32| {
            counter.touch();
            v
        });
        (a.into_any(), drops)
    }

    fn load(drops: &AtomicUsize) -> usize {
        drops.load(Ordering::Relaxed)
    }

    #[test]
    fn any_is_a_fat_pointer_with_a_niche() {
        assert_eq!(size_of::<StorageAny>(), 2 * size_of::<usize>());
        assert_eq!(size_of::<Option<StorageAny>>(), size_of::<StorageAny>());
    }

    #[test]
    fn any_shared_between_clones_and_threads() {
        let a = small().into_any();
        let b = a.clone();
        drop(a);
        let c = b.clone().into_typed_dyn().into_typed::<f32>().unwrap();
        std::thread::scope(|s| {
            s.spawn(|| assert_eq!(c.to_ndarray().unwrap(), array![1.0f32, 2.0, 3.0]));
        });
        drop(c);
        assert_eq!(b.to_ndarray().unwrap(), array![1.0f32, 2.0, 3.0]);
    }

    #[test]
    fn any_storage_alignments() {
        macro_rules! check_align {
            ($($align:literal)*) => {$({
                #[derive(Clone, Copy)]
                #[repr(align($align))]
                struct Aligned(f32);
                impl Aligned {
                    fn get(self) -> f32 {
                        self.0
                    }
                }
                let x = Aligned(1.0);
                // a method call captures all of `x`, not just the `f32` field
                let a = small().map(move |v: f32| v + x.get());
                assert!(align_of_val(a.storage()) >= $align);
                check_any(a.into_any(), &[2.0, 3.0, 4.0]);
            })*};
        }
        check_align!(1 2 4 8 16 32 64 128 256 4096);
    }

    #[test]
    fn any_storage_sizes() {
        fn check<const N: usize>() {
            let bytes = [1u8; N];
            let a = small().map(move |v: f32| v + bytes.len() as f32);
            assert!(size_of_val(a.storage()) >= N);
            let n = N as f32;
            check_any(a.into_any(), &[1.0 + n, 2.0 + n, 3.0 + n]);
        }
        check::<0>();
        check::<1>();
        check::<7>();
        check::<8>();
        check::<9>();
        check::<63>();
        check::<64>();
        check::<65>();
        check::<4096>();
        check::<65536>();
    }

    #[test]
    fn any_metadata_matches_the_storage() {
        fn check<T: Dtyped + PartialEq + std::fmt::Debug>(shape: &[usize], f: impl Fn(usize) -> T) {
            let mut i = 0;
            let nd = ArrayD::from_shape_simple_fn(IxDyn(shape), || {
                i += 1;
                f(i)
            });
            let a = Array::compact_ndarray(&nd).unwrap();
            let (shape, dtype) = (a.shape().to_vec(), a.dtype().clone());
            let a = a.into_any();
            assert_eq!(a.shape(), shape);
            assert_eq!(a.dtype(), &dtype);
            let a = a.into_typed_dyn();
            assert_eq!(a.shape(), shape);
            assert_eq!(a.dtype(), &dtype);
            assert_eq!(
                a.into_typed::<T>().unwrap().to_ndarray::<IxDyn>().unwrap(),
                nd
            );
        }
        let shapes: &[&[usize]] = &[
            &[],
            &[0],
            &[3],
            &[2, 3],
            &[2, 0, 4],
            &[1, 2, 1, 2, 1, 2, 1, 2],
        ];
        for shape in shapes {
            check(shape, |i| i as u8);
            check(shape, |i| -(i as i16));
            check(shape, |i| i as u32);
            check(shape, |i| i as i64);
            check(shape, |i| i as f32 / 4.0);
            check(shape, |i| i as f64 / 8.0);
        }
    }

    #[test]
    fn any_dropped_once_after_the_last_clone() {
        let (a, drops) = tracked();
        drop(a);
        assert_eq!(load(&drops), 1);

        // the original dropped first, then the clones in either order
        for reverse in [false, true] {
            let (a, drops) = tracked();
            let mut clones = (0..5).map(|_| a.clone()).collect::<Vec<_>>();
            drop(a);
            if reverse {
                clones.reverse();
            }
            while let Some(c) = clones.pop() {
                assert_eq!(load(&drops), 0);
                assert_eq!(c.to_ndarray().unwrap(), array![1.0f32, 2.0, 3.0]);
                drop(c);
            }
            assert_eq!(load(&drops), 1);
        }

        // clones of clones, the original dropped last
        let (a, drops) = tracked();
        let b = a.clone();
        let c = b.clone();
        let d = c.clone();
        drop((b, d, c));
        assert_eq!(load(&drops), 0);
        drop(a);
        assert_eq!(load(&drops), 1);
    }

    #[test]
    fn any_clones_dropped_across_threads() {
        let (a, drops) = tracked();
        std::thread::scope(|s| {
            for _ in 0..4 {
                let a = a.clone();
                s.spawn(move || {
                    let clones = (0..8).map(|_| a.clone()).collect::<Vec<_>>();
                    assert_eq!(clones[3].to_ndarray().unwrap(), array![1.0f32, 2.0, 3.0]);
                });
            }
        });
        assert_eq!(load(&drops), 0);
        drop(a);
        assert_eq!(load(&drops), 1);

        // the last owner is another thread
        let (a, drops) = tracked();
        let b = a.clone();
        drop(a);
        std::thread::spawn(move || drop(b)).join().unwrap();
        assert_eq!(load(&drops), 1);
    }

    #[test]
    fn any_element_type_change_keeps_the_allocation() {
        let (a, drops) = tracked();
        let ptr = a.storage().storage.cast::<u8>();
        let a = a.into_typed_dyn();
        assert_eq!(a.storage().storage.cast::<u8>(), ptr);
        let a = a.into_typed::<f32>().unwrap();
        assert_eq!(a.storage().storage.cast::<u8>(), ptr);
        assert_eq!(load(&drops), 0);
        assert_eq!(a.to_ndarray().unwrap(), array![1.0f32, 2.0, 3.0]);

        // a failed change drops its own reference only
        assert!(a.clone().into_typed::<i32>().is_err());
        assert!(a.clone().into_typed_dyn().into_typed::<f64>().is_err());
        assert_eq!(load(&drops), 0);
        assert_eq!(a.to_ndarray().unwrap(), array![1.0f32, 2.0, 3.0]);
        assert!(a.into_typed::<u32>().is_err());
        assert_eq!(load(&drops), 1);
    }

    #[test]
    fn any_of_any() {
        let (a, drops) = tracked();
        let nested = a.clone().into_any();
        assert_eq!(nested.shape(), a.shape());
        drop(a);
        let nested2 = nested.clone().into_any().into_typed_dyn().into_any();
        drop(nested);
        assert_eq!(load(&drops), 0);
        let nested2 = nested2.into_typed::<f32>().unwrap();
        assert_eq!(nested2.to_ndarray().unwrap(), array![1.0f32, 2.0, 3.0]);
        drop(nested2);
        assert_eq!(load(&drops), 1);
    }

    #[test]
    fn any_reads_through_ops() {
        let nd = array![[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let a = Array::compact_ndarray(&nd).unwrap().into_any();
        let read = |b: ArrayAny<f32>| b.to_ndarray::<Ix2>().unwrap();
        assert_eq!(read(a.clone()), nd);
        assert_eq!(
            a.to_ndarray_sub::<Ix2>(&[0..2, 1..3]).unwrap(),
            nd.slice(s![.., 1..3])
        );
        assert_eq!(
            a.to_ndarray_sub::<Ix2>(&[1..2, 0..1]).unwrap(),
            nd.slice(s![1..2, 0..1])
        );
        assert_eq!(
            a.clone().slice((1..2, ..)).to_ndarray::<Ix2>().unwrap(),
            nd.slice(s![1..2, ..])
        );
        assert_eq!(
            a.clone().permute_dims(&[1, 0]).to_ndarray::<Ix2>().unwrap(),
            nd.t()
        );
        assert_eq!(
            a.clone().reshape(&[3, 2]).to_ndarray::<Ix2>().unwrap(),
            array![[1.0f32, 2.0], [3.0, 4.0], [5.0, 6.0]]
        );
        assert_eq!(
            (a.clone() + a.clone()).to_ndarray::<Ix2>().unwrap(),
            &nd + &nd
        );
        assert_eq!(
            a.clone().map(|x: f32| x * 2.0).to_ndarray::<Ix2>().unwrap(),
            &nd * 2.0
        );
        assert_eq!(
            a.clone().sum(0usize).to_ndarray::<Ix1>().unwrap(),
            nd.sum_axis(Axis(0))
        );
        // an op over erased arrays, erased again
        assert_eq!(read((a.clone() * a.clone()).into_any()), &nd * &nd);
        assert_eq!(read(a.clone().into_any().into_any()), nd);
    }

    #[test]
    fn any_of_plain() {
        let nd = array![[1u16, 2], [3, 4]];
        let a = Array::plain_ndarray(nd.clone()).unwrap();
        let ptr = a.as_ptr();
        let a = a.into_any();
        assert_eq!(a.to_ndarray::<Ix2>().unwrap(), nd);
        assert_eq!(
            a.clone().slice((.., 1..2)).to_ndarray::<Ix2>().unwrap(),
            nd.slice(s![.., 1..2])
        );
        assert!(a.storage().as_compact().is_none());

        // `as_plain` sees through the erasure and an identity slice, not through a real slice
        let view = Array::from_storage(a.storage().as_plain().unwrap());
        assert_eq!(view.as_ptr(), ptr);
        assert_eq!(
            view.into_typed::<u16>()
                .unwrap()
                .to_ndarray::<Ix2>()
                .unwrap(),
            nd
        );
        let full = a.clone().slice((.., 0..2));
        assert!(full.storage().as_plain().is_some());
        assert!(a.slice((.., 1..2)).storage().as_plain().is_none());
    }

    #[test]
    fn any_forwards_as_compact_and_info() {
        let a = small().into_any();
        assert!(a.storage().as_compact().is_some());
        assert!(a.storage().as_plain().is_none());
        assert!(a.is_compact());
        let info = a.storage().info();
        assert_eq!(info.name(), "Any");
        assert_eq!(info.dependencies().len(), 1);

        let m = small().map(|x: f32| x).into_any();
        assert!(m.storage().as_compact().is_none());
        assert!(!m.is_compact());
    }

    #[test]
    fn any_compacts_and_writes() {
        let (a, drops) = tracked();
        assert_eq!(
            a.compact().unwrap().to_ndarray().unwrap(),
            array![1.0f32, 2.0, 3.0]
        );
        let mut buf = Cursor::new(Vec::new());
        a.write_to(&mut buf, CompactParams::default()).unwrap();
        drop(a);
        assert_eq!(load(&drops), 1);
        buf.set_position(0);
        let b = Array::read_from(buf, None, ArchiveValidation::Strict).unwrap();
        assert_eq!(
            b.into_typed::<f32>().unwrap().to_ndarray().unwrap(),
            array![1.0f32, 2.0, 3.0]
        );
    }

    #[test]
    fn any_many_mixed_storages() {
        let (tracked_a, drops) = tracked();
        let mut arrays = Vec::new();
        for i in 0..24 {
            let a = match i % 4 {
                0 => small().into_any(),
                1 => tracked_a.clone(),
                2 => small().map(move |v: f32| v + 0.0 * i as f32).into_any(),
                _ => Array::plain_ndarray(array![1.0f32, 2.0, 3.0])
                    .unwrap()
                    .into_any(),
            };
            arrays.push(a);
        }
        drop(tracked_a);
        // drop every other one, then the rest from the back
        let mut i = 0;
        arrays.retain(|_| {
            i += 1;
            i % 2 == 0
        });
        for a in arrays.iter().rev() {
            assert_eq!(a.to_ndarray().unwrap(), array![1.0f32, 2.0, 3.0]);
        }
        assert_eq!(load(&drops), 0);
        while arrays.pop().is_some() {}
        assert_eq!(load(&drops), 1);
    }
}
