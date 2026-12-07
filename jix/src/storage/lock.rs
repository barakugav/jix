use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::dtype::Dtype;
use crate::error::{Result, ensure, error};
use crate::storage::params::{ArraySpecOwned, ReadTiling};
use crate::storage::{
    ArraySpec, ArrayStorageInfo, Index, OutBuf, StorageExt, StorageMut, StorageVariantRef,
    check_out_buf,
};
use crate::{Context, DimDyn, Dimension, ElementType, StorageBase};

/// A storage behind a read-write lock, so it can be shared and still be written in place.
///
/// Share it with an `Arc`: the clones of an `Array<Arc<StorageRwLock<S>>>` all see the writes made
/// through any one of them, as do the lazy views built on them. Reads take the read lock and copy
/// the region out, they never hand back a view into the storage. Writes take the write lock.
///
/// The shape, dtype and spec are copied out of the storage when it is wrapped. The storage can
/// only be written in place, never replaced, so they stay valid.
///
/// [`info`](StorageBase::info) and [`downcast_variant_ref`](StorageBase::downcast_variant_ref)
/// hold the read lock while their result is alive, so the storage can be borrowed through them.
pub struct StorageRwLock<S> {
    storage: RwLock<S>,

    shape: DimDyn,
    dtype: Dtype,
    spec: ArraySpecOwned,

    // The `thread_token` of the thread holding the write lock, or 0
    writer: AtomicUsize,
}
impl<S: StorageBase> StorageRwLock<S> {
    /// Wrap `storage` in a read-write lock.
    pub fn new(storage: S) -> Self {
        let mut spec = storage.spec().to_owned();

        let flags = &mut spec.dynamic_mut().flags;
        *flags = flags
            .with_may_lock(true)
            // Nothing is borrowed through the lock, a pull copies the region into a new buffer
            .with_read_tiling(flags.read_tiling().forwarded().max(ReadTiling::SinglePass));

        Self {
            shape: DimDyn::from_slice(storage.shape()),
            dtype: storage.dtype().clone(),
            spec,
            storage: RwLock::new(storage),
            writer: AtomicUsize::new(0),
        }
    }

    /// Unwrap the storage.
    ///
    /// Fails if a write panicked while holding the lock.
    pub fn into_inner(self) -> Result<S> {
        self.storage.into_inner().map_err(|_| poisoned())
    }

    fn read(&self) -> Result<RwLockReadGuard<'_, S>> {
        // Only this thread can have stored its own token
        ensure!(
            self.writer.load(Ordering::Relaxed) != thread_token(),
            InvalidArgument,
            "an array can't be read while the same thread writes it"
        );
        self.storage.read().map_err(|_| poisoned())
    }

    /// The read lock, with the storage borrowed for as long as the lock itself is, for a result
    /// that borrows the storage and keeps the guard.
    ///
    /// # Safety
    ///
    /// The storage must not be used after the guard is dropped.
    unsafe fn read_unbound(&self) -> Result<(&S, StorageGuard<'_>)> {
        let guard = self.read()?;
        // The storage stays in place while the guard is alive
        let storage: *const S = &*guard;
        let storage = unsafe { &*storage };
        Ok((storage, StorageGuard::new(guard)))
    }

    fn write(&self) -> Result<impl AsMut<S>> {
        struct WriteGuard<'a, S> {
            storage: RwLockWriteGuard<'a, S>,
            writer: &'a AtomicUsize,
        }
        impl<'a, S> WriteGuard<'a, S> {
            fn new(storage: RwLockWriteGuard<'a, S>, writer: &'a AtomicUsize) -> Self {
                writer.store(thread_token(), Ordering::Relaxed);
                Self { storage, writer }
            }
        }
        impl<S> Drop for WriteGuard<'_, S> {
            fn drop(&mut self) {
                self.writer.store(0, Ordering::Relaxed);
            }
        }
        impl<S> AsMut<S> for WriteGuard<'_, S> {
            #[inline]
            fn as_mut(&mut self) -> &mut S {
                &mut self.storage
            }
        }

        let storage = self.storage.write().map_err(|_| poisoned())?;
        Ok(WriteGuard::new(storage, &self.writer))
    }
}

fn poisoned() -> crate::Error {
    error!(
        InternalError,
        "the array lock is poisoned, a write panicked"
    )
}

/// A nonzero id of the current thread.
/// Unique among the running threads. New threads can reuse dead thread's ids.
fn thread_token() -> usize {
    // TODO: consider std::thread::current_id() + ThreadId::as_u64() when it stabilize, need to measure performance
    thread_local!(static TOKEN: u8 = const { 0 });
    TOKEN.with(|token| (token as *const u8).addr())
}

impl<S> crate::util::Sealed for StorageRwLock<S> {}
impl<S: StorageBase> StorageBase for StorageRwLock<S> {
    type ElementType = S::ElementType;

    fn read_data<'a>(
        &'a self,
        index: &Index<'_>,
        context: &Context,
        out: OutBuf<'_, 'a>,
    ) -> Result<()> {
        check_out_buf(&out, self.shape(), index, self.dtype.itemsize() as usize)?;
        let storage = self.read()?;
        let layout_order = self.spec().read_layout_order();
        let out = out.materialize(context, index.size(), &self.dtype, layout_order);
        storage.read_data_push(index, context, &mut out.view_mut())
    }

    #[inline(always)]
    fn shape(&self) -> &[u64] {
        self.shape.as_slice()
    }

    #[inline(always)]
    fn dtype(&self) -> &Dtype {
        &self.dtype
    }

    #[inline]
    fn spec(&self) -> ArraySpec<'_> {
        self.spec.as_ref()
    }

    fn info(&self) -> ArrayStorageInfo<'_> {
        // SAFETY: the info keeps the guard, and protect its dependencies while it is alive
        match unsafe { self.read_unbound() } {
            Ok((storage, guard)) => {
                ArrayStorageInfo::new_deps("RwLock", [storage]).with_guard(guard)
            }
            // A poisoned lock, or this thread writes the storage
            Err(_) => ArrayStorageInfo::new("RwLock<<locked>>"),
        }
    }

    fn downcast_variant_ref(&self) -> Option<StorageVariantRef<'_>> {
        // SAFETY: the variant keeps the guard, and protect the compact/plain views into the inner storage
        let (storage, guard) = unsafe { self.read_unbound() }.ok()?;
        Some(storage.downcast_variant_ref()?.with_guard(guard))
    }

    type ElementTypeChange<NewET: ElementType> = StorageRwLock<S::ElementTypeChange<NewET>>;
    fn element_type_change<NewET: ElementType>(self) -> Result<Self::ElementTypeChange<NewET>> {
        Ok(StorageRwLock::new(
            self.into_inner()?.element_type_change()?,
        ))
    }
}

macro_rules! impl_storage_mut_rw_lock {
    (<$($gen:tt),*>, $Ptr:ty) => {
        impl<$($gen),*> StorageMut for $Ptr where S: StorageMut {
            #[inline]
            unsafe fn write_data_fn<'a>(
                &mut self,
                index: &Index<'_>,
                context: &Context,
                spec: Option<&ArraySpec<'_>>,
                data: impl FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
            ) -> Result<()> {
                unsafe { self.write()?.as_mut().write_data_fn(index, context, spec, data) }
            }

            #[inline]
            unsafe fn write_data_fn_dyn<'a>(
                &mut self,
                index: &Index<'_>,
                context: &Context,
                spec: Option<&ArraySpec<'_>>,
                data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
            ) -> Result<()> {
                unsafe { self.write()?.as_mut().write_data_fn_dyn(index, context, spec, data) }
            }
        }
    };
}
impl_storage_mut_rw_lock!(<S>, StorageRwLock<S>);
impl_storage_mut_rw_lock!(<'s, S>, &'s StorageRwLock<S>);

/// A type-erased value that keeps a borrow of a storage valid, e.g. a lock guard, dropped with
/// the [`ArrayStorageInfo`] or [`StorageVariantRef`](crate::storage::StorageVariantRef) holding it.
///
/// We use some tricks to keep this struct 8 bytes, instead of using Box<dyn Any> (which takes 16).
pub(crate) struct StorageGuard<'a> {
    // Points to a `GuardBox<T>`, which starts with its drop function
    ptr: NonNull<u8>,
    // Not `Send` or `Sync`, as a lock guard may not be
    _marker: PhantomData<(&'a (), *mut ())>,
}
#[repr(C)]
struct GuardBox<T> {
    drop_fn: GuardDropFn,
    value: T,
}
type GuardDropFn = unsafe fn(NonNull<u8>);
impl<'a> StorageGuard<'a> {
    pub(crate) fn new<T: 'a>(value: T) -> Self {
        // `ptr` is the pointer of a `StorageGuard` made from a `T`, dropped only once.
        unsafe fn drop_guard_box<T>(ptr: NonNull<u8>) {
            drop(unsafe { Box::from_raw(ptr.cast::<GuardBox<T>>().as_ptr()) });
        }
        let value = Box::new(GuardBox {
            drop_fn: drop_guard_box::<T>,
            value,
        });
        Self {
            ptr: NonNull::from(Box::leak(value)).cast(),
            _marker: PhantomData,
        }
    }

    /// One guard holding `inner` (if any) and then `outer`, dropping `inner` first, for a borrow
    /// made under `inner` of a storage borrowed under `outer`.
    pub(crate) fn chain(inner: Option<Self>, outer: Self) -> Self {
        match inner {
            None => outer,
            // A tuple drops its fields in order
            Some(inner) => Self::new((inner, outer)),
        }
    }
}
impl Drop for StorageGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: the box starts with its drop function (`repr(C)`), and is dropped only here
        unsafe { (self.ptr.cast::<GuardDropFn>().read())(self.ptr) }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    use ndarray::{Ix2, array};

    use super::StorageGuard;
    use super::StorageRwLock;
    use crate::error::ErrorKind;
    use crate::storage::{ArchiveValidation, CompactParams, CompactStorageMethods};
    use crate::{Array, StorageBase};

    #[test]
    fn rw_lock_shared_writes() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let shared =
            |a: Array<_>| Array::from_storage(Arc::new(StorageRwLock::new(a.into_storage())));
        for mut a in [
            shared(Array::compact_ndarray(&nd).unwrap().into_any_mut()),
            shared(Array::plain_ndarray(nd.clone()).unwrap().into_any_mut()),
        ] {
            let b = a.clone();
            let view = b.clone().reshape(&[3, 2]) * 10;
            assert_eq!(b.shape(), [2, 3]);
            assert_eq!(b.storage().info().name(), "RwLock");

            a.set(&[0, 0], 7).unwrap();
            a.assign_ndarray(&[1, 1], &array![[8i32, 9]]).unwrap();
            let expected = array![[7i32, 2, 3], [4, 8, 9]];
            assert_eq!(b.to_ndarray::<Ix2>().unwrap(), expected);
            assert_eq!((b.clone() + 1).to_ndarray().unwrap(), &expected + 1);
            assert_eq!(
                view.to_ndarray().unwrap(),
                array![[70i32, 20], [30, 40], [80, 90]]
            );

            // reading the array while the same thread writes it fails, without deadlocking
            let err = a.assign_array(&[0, 0], &(b.clone() + 1), None).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidArgument);
            assert!(err.message().contains("same thread"), "{err:?}");
            assert_eq!(b.to_ndarray::<Ix2>().unwrap(), expected);
        }

        // the lock itself, unwrapped and changed element type
        let a = Array::from_storage(StorageRwLock::new(
            Array::compact_ndarray(&nd).unwrap().into_storage(),
        ));
        let mut a = a.into_typed_dyn().into_typed::<i32>().unwrap();
        a.set(&[1, 2], 0).unwrap();
        let inner = Array::from_storage(a.into_storage().into_inner().unwrap());
        assert_eq!(inner.to_ndarray().unwrap(), array![[1i32, 2, 3], [4, 5, 0]]);
    }

    #[test]
    fn rw_lock_across_threads() {
        let nd = ndarray::Array1::<i64>::zeros(64);
        let a = Array::compact_ndarray(&nd).unwrap().into_storage();
        let a = Array::from_storage(Arc::new(StorageRwLock::new(a)));

        std::thread::scope(|scope| {
            for t in 0..4u64 {
                let mut a = a.clone();
                scope.spawn(move || {
                    for i in 0..16 {
                        a.set(&[t * 16 + i], (t * 16 + i) as i64).unwrap();
                        // every element is either still zero or its own index
                        let read = a.to_ndarray::<ndarray::Ix1>().unwrap();
                        assert!(
                            read.iter()
                                .enumerate()
                                .all(|(j, &x)| x == 0 || x == j as i64)
                        );
                    }
                });
            }
        });
        assert_eq!(
            a.to_ndarray().unwrap(),
            ndarray::Array1::from_iter(0..64i64)
        );
    }

    #[test]
    fn rw_lock_variant_and_info_hold_the_lock() {
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let params = CompactParams::new().block_shape(&[1, 3]).unwrap();
        let compact = Array::compact_ndarray_with(&nd, params).unwrap();
        let a = Array::from_storage(Arc::new(StorageRwLock::new(compact.into_storage())));
        assert!(a.is_compact());

        let variant = a.storage().downcast_variant_ref().unwrap();
        assert_eq!(variant.as_compact().unwrap().block_shape(), &[1, 3]);
        assert!(variant.as_plain().is_none());

        // a writer waits until the variant is dropped
        let (tx, rx) = mpsc::channel();
        let mut b = a.clone();
        let writer = std::thread::spawn(move || {
            b.set(&[0, 0], 10).unwrap();
            tx.send(()).unwrap();
        });
        assert!(rx.recv_timeout(Duration::from_millis(50)).is_err());
        drop(variant);
        rx.recv().unwrap();
        writer.join().unwrap();

        let info = a.storage().info();
        assert_eq!(info.name(), "RwLock");
        let [dep] = info.dependencies() else {
            panic!("{}", info.dependencies().len())
        };
        assert_eq!(dep.info().name(), "Compact");
        drop(info);

        // written with the blocks of the compact storage, under the lock
        let mut buf = Cursor::new(Vec::new());
        a.write_to(&mut buf, CompactParams::default()).unwrap();
        buf.set_position(0);
        let b = Array::read_from(buf, None, ArchiveValidation::Strict).unwrap();
        assert_eq!(b.block_shape(), &[1, 3]);
        assert_eq!(
            b.into_typed::<i32>().unwrap().to_ndarray().unwrap(),
            array![[10i32, 2, 3], [4, 5, 6]]
        );
    }

    #[test]
    fn rw_lock_nested_and_plain() {
        let nd = array![1u16, 2, 3];
        let plain = Array::plain_ndarray(nd.clone()).unwrap();
        let ptr = plain.data_ptr();
        let inner = StorageRwLock::new(plain.into_storage());
        let a = Array::from_storage(Arc::new(StorageRwLock::new(inner)));

        let variant = a.storage().downcast_variant_ref().unwrap();
        let view = Array::from_storage(variant.as_plain().unwrap());
        assert_eq!(view.data_ptr(), ptr);
        assert!(variant.as_compact().is_none());
        drop(variant);

        let info = a.storage().info();
        assert_eq!(
            info.dependencies()[0].info().dependencies()[0]
                .info()
                .name(),
            "Plain"
        );
        drop(info);

        // nothing to downcast, the lock is released at once
        let mut m = Array::from_storage(StorageRwLock::new(
            Array::compact_ndarray(&nd).unwrap().into_storage(),
        ));
        let m2 = Array::from_storage(Arc::new(StorageRwLock::new(
            (Array::compact_ndarray(&nd).unwrap() + 1u16)
                .into_any()
                .into_storage(),
        )));
        assert!(m2.storage().downcast_variant_ref().is_none());
        m.set(&[0], 7).unwrap();
        assert_eq!(m.to_ndarray().unwrap(), array![7u16, 2, 3]);
    }

    #[test]
    fn rw_lock_may_lock_flag() {
        fn may_lock<S: StorageBase>(a: Array<S>) -> bool {
            a.storage().spec().flags().may_lock()
        }
        let nd = array![[1i32, 2, 3], [4, 5, 6]];
        let plain = || Array::plain_ndarray(nd.clone()).unwrap();
        let a = Array::from_storage(Arc::new(StorageRwLock::new(plain().into_storage())));
        assert!(!may_lock(plain()));
        assert!(!may_lock(plain() + 1));
        assert!(may_lock(a.clone()));
        assert!(may_lock(a.clone().into_any()));
        assert!(may_lock(plain() + a.clone()));
        assert!(may_lock(a.clone().sum(0)));
        assert!(may_lock(a.clone().slice((..1, 1..3))));
        assert!(may_lock(a.flip(0)));
    }

    #[test]
    fn rw_lock_guard_is_one_word() {
        assert_eq!(size_of::<Option<StorageGuard>>(), size_of::<usize>());
    }

    #[test]
    fn rw_lock_guard_is_not_send_or_sync() {
        // `_` is ambiguous, and fails to compile, if the guard is `Send` or `Sync`
        trait AmbiguousIfSendOrSync<A> {
            fn check() {}
        }
        impl<T: ?Sized> AmbiguousIfSendOrSync<()> for T {}
        impl<T: ?Sized + Send> AmbiguousIfSendOrSync<u8> for T {}
        impl<T: ?Sized + Sync> AmbiguousIfSendOrSync<u16> for T {}
        <StorageGuard<'static> as AmbiguousIfSendOrSync<_>>::check();
    }
}
