use std::cell::UnsafeCell;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::marker::PhantomData;
use std::num::NonZero;
use std::ptr::NonNull;
use std::sync::atomic::AtomicU64;
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::dtype::Dtype;
use crate::error::{Result, error};
use crate::storage::params::ArraySpecOwned;
use crate::storage::{
    ArraySpec, ArrayStorageInfo, Index, OutBuf, StorageExt, StorageMut, StorageVariantRef,
    check_out_buf,
};
use crate::util::hash::FxHasher;
use crate::{Context, DimDyn, Dimension, ElementType, StorageBase};

static STORAGE_ID: AtomicU64 = AtomicU64::new(1);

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
///
/// Like [`std::sync::RwLock`], locking it again from the thread that holds the write lock may
/// deadlock or panic: a write must not read its source from the array it writes, e.g.
/// `a.assign_array(&[0], &(a.clone() + 1), None)`, nor write it again.
pub struct StorageRwLock<S> {
    storage: RwLock<S>,

    shape: DimDyn,
    dtype: Dtype,
    spec: ArraySpecOwned,
    id: NonZero<u64>,
}
impl<S: StorageBase> StorageRwLock<S> {
    /// Wrap `storage` in a read-write lock.
    pub fn new(storage: S) -> Self {
        let mut spec = storage.spec().to_owned();

        let flags = &mut spec.dynamic_mut().flags;
        *flags = flags
            .with_may_lock(true)
            // Nothing is borrowed through the lock, a pull copies the region into a new buffer
            .with_read_tiling(flags.read_tiling().pushed());

        Self {
            shape: DimDyn::from_slice(storage.shape()),
            dtype: storage.dtype().clone(),
            spec,
            storage: RwLock::new(storage),
            id: NonZero::new(STORAGE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                .unwrap(),
        }
    }

    /// Unwrap the storage.
    ///
    /// Fails if a write panicked while holding the lock.
    pub fn into_inner(self) -> Result<S> {
        self.storage.into_inner().map_err(|_| poisoned())
    }

    #[inline]
    fn storage_id(&self) -> u64 {
        self.id.get()
    }

    fn read(&self) -> Result<RwLockReadGuard<'_, S>> {
        self.storage.read().map_err(|_| poisoned())
    }

    fn write(&self) -> Result<RwLockWriteGuard<'_, S>> {
        self.storage.write().map_err(|_| poisoned())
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
}

fn poisoned() -> crate::Error {
    error!(
        InternalError,
        "the array lock is poisoned, a write panicked"
    )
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
        let guard;
        let storage = match context.get_lock_read_guard(self.storage_id()) {
            // SAFETY: the context holds the read lock until the read that took it ends, after
            // this call
            Some(storage) => unsafe { &*storage.cast::<S>() },
            None => {
                guard = self.read()?;
                &*guard
            }
        };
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
            // A poisoned lock
            Err(_) => ArrayStorageInfo::new("RwLock<<locked>>"),
        }
    }

    fn downcast_variant_ref(&self) -> Option<StorageVariantRef<'_>> {
        // SAFETY: the variant keeps the guard, and protect the compact/plain views into the inner storage
        let (storage, guard) = unsafe { self.read_unbound() }.ok()?;
        Some(storage.downcast_variant_ref()?.with_guard(guard))
    }

    fn lock(&self, context: &Context, token: &mut LockToken) -> Result<bool> {
        let key = self.storage_id();
        if context.get_lock_read_guard(key).is_some() {
            return Ok(true); // already locked
        }
        // SAFETY: the context drops the guard when the read ends, before the storage can be
        // dropped, and uses the storage only until then
        let (storage, guard) = unsafe { self.read_unbound() }?;
        unsafe { context.insert_lock_read_guard(key, (storage as *const S).cast(), guard) };
        lock_tree(storage, context, token)?;
        Ok(true)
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
                unsafe { self.write()?.write_data_fn(index, context, spec, data) }
            }

            #[inline]
            unsafe fn write_data_fn_dyn<'a>(
                &mut self,
                index: &Index<'_>,
                context: &Context,
                spec: Option<&ArraySpec<'_>>,
                data: &mut dyn FnMut(&Index<'_>, &Context, OutBuf<'_, 'a>) -> Result<()>,
            ) -> Result<()> {
                unsafe { self.write()?.write_data_fn_dyn(index, context, spec, data) }
            }
        }
    };
}
impl_storage_mut_rw_lock!(<S>, StorageRwLock<S>);
impl_storage_mut_rw_lock!(<'s, S>, &'s StorageRwLock<S>);

/// A token proving that the caller is allowed to take the locks of a storage with
/// [`StorageBase::lock`].
///
/// Can only be created internally.
#[doc(hidden)]
pub struct LockToken {
    /// The storages already walked, so a sub-expression used many times in a storage tree is
    /// walked once, not once per path to it (exponential in the depth of a tree like
    /// `x = x + x`, repeated).
    visited: HashSet<*const dyn StorageBase, BuildHasherDefault<FxHasher>>,
}
impl LockToken {
    /// A token to take the locks of a storage with [`StorageBase::lock`].
    ///
    /// The locks are kept in the context, as guards with their lifetime erased plus pointers into
    /// the locked storages, until the lock scope of the context ends. They are valid as long as
    /// the storages are: every lock is reached from the storage `lock` is called on, through
    /// impls that only forward to the storages they own, and a storage behind another lock can't
    /// be replaced while its read lock is held.
    ///
    /// # Safety
    ///
    /// Only call `lock` with it inside a [`LockScope`], on a storage that outlives the scope.
    #[inline]
    pub(crate) unsafe fn new() -> Self {
        Self {
            visited: HashSet::default(),
        }
    }

    /// Mark `storage` as walked, and return whether it wasn't already.
    fn visit(&mut self, storage: &dyn StorageBase) -> bool {
        if size_of_val(storage) == 0 {
            return true; // zero-sized storages may share an address
        }
        // The pointer and vtable tell apart a storage from its first field, at the same address.
        // Only compared, never dereferenced, so its lifetime can be erased.
        let ptr = unsafe {
            std::mem::transmute::<*const (dyn StorageBase + '_), *const dyn StorageBase>(storage)
        };
        self.visited.insert(ptr)
    }
}

/// The read locks a [`Context`] holds for the read in progress, see [`LockScope`]. Allocated by
/// the first read that locks.
#[derive(Default)]
pub(crate) struct LockedArrays(UnsafeCell<Option<Box<LockedArraysMap>>>);
impl LockedArrays {
    #[inline(always)]
    pub(crate) fn get(&self) -> *mut Option<Box<LockedArraysMap>> {
        self.0.get()
    }
}
impl Drop for LockedArrays {
    #[inline]
    fn drop(&mut self) {
        if let Some(map) = self.0.get_mut().take() {
            do_drop(map);
        }
        #[inline(never)]
        fn do_drop(map: Box<LockedArraysMap>) {
            drop(map);
        }
    }
}

#[derive(Default)]
pub(crate) struct LockedArraysMap {
    /// The read guards of the open scope, by the key of the lock, with a pointer to the storage
    /// each one guards. Empty outside a scope.
    read: HashMap<u64, (*const (), StorageGuard<'static>), BuildHasherDefault<FxHasher>>,
}
// SAFETY: it holds guards only while a lock scope is open, which borrows the context and so keeps
// it on the thread that took the locks (a `Context` is not `Sync`)
unsafe impl Send for LockedArraysMap {}

/// Holds the read locks of a storage in a [`Context`] for one read, released when dropped, so the
/// many `read_data` calls of the read see the same data. See [`Context::lock_scope`].
pub(crate) struct LockScope<'a> {
    /// The context whose locks to release, `None` if this scope took none.
    context: Option<&'a Context>,
    storage_lifetime: PhantomData<&'a ()>,
}
impl<'a> LockScope<'a> {
    fn new(
        context: &'a Context,
        #[allow(unused)] storage: &'a (impl StorageBase + ?Sized),
    ) -> Self {
        Self {
            context: Some(context),
            storage_lifetime: PhantomData,
        }
    }

    fn new_empty() -> Self {
        Self {
            context: None,
            storage_lifetime: PhantomData,
        }
    }
}
impl Drop for LockScope<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(context) = self.context {
            do_drop(context);
        }

        #[inline(never)]
        fn do_drop(context: &Context) {
            // SAFETY: no other borrow of the field is alive. Dropping a guard only releases its
            // lock, it doesn't touch the context.
            let locked = unsafe { &mut *context.locked_arrays.get() };
            if let Some(locked) = locked {
                locked.read.clear();
            }
        }
    }
}

impl Context {
    /// Take the read locks of `storage` (see [`StorageBase::lock`]) and hold them in the context
    /// until the returned scope is dropped.
    ///
    /// Does nothing if `storage` has no locks, or inside the scope of an outer read on the same
    /// context, which holds the locks.
    ///
    /// The scope borrows `storage` (the `'a` shared with the context), so it can't be dropped,
    /// nor moved, while the scope holds its locks. Never leak the scope (e.g. with
    /// [`std::mem::forget`]): the borrow would end while the context still holds the locks.
    #[inline]
    pub(crate) fn lock_scope<'a>(
        &'a self,
        storage: &'a (impl StorageBase + ?Sized),
    ) -> Result<LockScope<'a>> {
        if !self.needs_lock_scope(&storage.spec()) {
            Ok(LockScope::new_empty())
        } else {
            self.lock_scope_slow(storage)
        }
    }
    #[inline(never)]
    fn lock_scope_slow<'a>(
        &'a self,
        storage: &'a (impl StorageBase + ?Sized),
    ) -> Result<LockScope<'a>> {
        // Created first, so the locks taken are released on error
        let scope = LockScope::new(self, storage);
        // SAFETY: inside this scope, which borrows `storage` until it is dropped
        let mut token = unsafe { LockToken::new() };
        if !storage.lock(self, &mut token)? {
            for dep in storage.info().dependencies() {
                lock_tree(*dep, self, &mut token)?;
            }
        }
        Ok(scope)
    }

    /// Whether a read of a storage with `spec` needs a [`LockScope`]: it has locks, and no scope
    /// of an outer read is open.
    #[inline]
    pub(crate) fn needs_lock_scope(&self, spec: &ArraySpec<'_>) -> bool {
        let locked = unsafe { &*self.locked_arrays.get() };
        spec.flags().may_lock() && locked.as_ref().is_none_or(|locked| locked.read.is_empty())
    }

    #[inline]
    fn get_lock_read_guard(&self, lock_id: u64) -> Option<*const ()> {
        let locked = unsafe { (*self.locked_arrays.get()).as_ref() }?;
        locked.read.get(&lock_id).map(|(storage, _)| *storage)
    }

    /// Hold the read guard of the lock with the key `lock`, over `storage`, until the lock scope
    /// ends.
    ///
    /// # Safety
    ///
    /// The guard and `storage` must stay valid until the lock scope ends: the lock must be one of
    /// the storage the scope borrows.
    unsafe fn insert_lock_read_guard(
        &self,
        lock: u64,
        storage: *const (),
        guard: StorageGuard<'_>,
    ) {
        // SAFETY: the caller keeps it valid until the scope drops it
        let guard =
            unsafe { std::mem::transmute::<StorageGuard<'_>, StorageGuard<'static>>(guard) };
        let locked = unsafe { &mut *self.locked_arrays.get() };
        let prev = locked
            .get_or_insert_default()
            .read
            .insert(lock, (storage, guard));
        debug_assert!(prev.is_none());
    }
}

/// Take the read locks of `storage` and its dependencies, see [`StorageBase::lock`].
fn lock_tree(storage: &dyn StorageBase, context: &Context, token: &mut LockToken) -> Result<()> {
    if !storage.spec().flags().may_lock()
        || !token.visit(storage)
        || storage.lock(context, token)?
    {
        return Ok(());
    }
    for dep in storage.info().dependencies() {
        lock_tree(*dep, context, token)?;
    }
    Ok(())
}

/// A type-erased value that keeps a borrow of a storage valid, e.g. a lock guard, dropped with
/// the [`ArrayStorageInfo`] or [`StorageVariantRef`] holding it.
///
/// We use some tricks to keep this struct 8 bytes, instead of using `Box<dyn Any>` (which takes 16).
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
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    use ndarray::{Array1, Ix2, array};

    use super::{StorageGuard, StorageRwLock};
    use crate::storage::{ArchiveValidation, CompactParams, CompactStorageMethods};
    use crate::{Array, ArrayAny, StorageBase};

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
    fn rw_lock_one_read_is_a_snapshot() {
        // A write sent in the middle of one read waits until the read ends, even when the read
        // runs in many pieces
        fn read_during_write(read: impl FnOnce(ArrayAny<i32>) -> Array1<i32>) -> Array1<i32> {
            let n = 1024;
            let params = CompactParams::new().block_shape(&[64]).unwrap();
            let mut c = Array::compact_ndarray_with(&Array1::<i32>::zeros(n), params).unwrap();
            c.read_params_mut().set_read_size((16, 64));
            let a = Array::from_storage(Arc::new(StorageRwLock::new(c.into_storage())));

            let (tx, rx) = mpsc::channel();
            let mut w = a.clone();
            let writer = std::thread::spawn(move || {
                rx.recv().unwrap();
                w.assign_ndarray(&[0], &Array1::<i32>::ones(n)).unwrap();
            });
            let started = AtomicBool::new(false);
            let view = a.clone().map(move |x: i32| {
                if !started.swap(true, Ordering::Relaxed) {
                    tx.send(()).unwrap();
                    // time for the writer to write between two pieces, if it can
                    std::thread::sleep(Duration::from_millis(50));
                }
                x
            });
            let got = read(view.into_any());
            writer.join().unwrap();
            assert_eq!(a.to_ndarray().unwrap(), Array1::<i32>::ones(n));
            got
        }
        let zeros = Array1::<i32>::zeros(1024);

        assert_eq!(read_during_write(|v| v.to_ndarray().unwrap()), zeros);
        assert_eq!(
            read_during_write(|v| v.compact().unwrap().to_ndarray().unwrap()),
            zeros
        );
        let into_compact = |v: ArrayAny<i32>| {
            let params = CompactParams::new().block_shape(&[64]).unwrap();
            let mut b = Array::compact_ndarray_with(&Array1::<i32>::ones(1024), params).unwrap();
            b.assign_array(&[0], &v, None).unwrap();
            b.to_ndarray().unwrap()
        };
        assert_eq!(read_during_write(into_compact), zeros);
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
