use std::cell::{Cell, RefCell, UnsafeCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use crate::codec::{CodecParams, Decoder, Encoder, FilterLayout};
use crate::dtype::{Alignment, Dtype};
use crate::error::Result;
use crate::storage::cache_id::{ArrayCacheId, ArrayCacheIdMap, ArrayCacheIdSet};
use crate::storage::params::{ReadParams, ReadSize};
use crate::storage::{Index, OutBuf, OutBufInner, StridedBuf, write_out_buf_slot};
use crate::util::Buffer;
use crate::util::buf_pool::BufferPool;
use crate::util::{DimArray, Func, SliceExt};
use crate::{Array, DimDyn, StorageBase};

/// A context with reusable buffers and a long-lived decoder instance.
///
/// Pass one `Context` to many successive reads (the `to_buf_*` methods of [`Array`] take one):
/// it saves allocating scratch buffers on every read, a cost that matters most for small reads.
/// Reads without one, and the other read methods, create one per call with the read parameters of
/// the array, borrowing the decompressor of the current thread (see [`Context::thread_ctx`]).
/// The read parameters of a context override the ones of the array.
///
/// `Context` is `!Sync`: for concurrent reads, create one per thread.
///
/// # Obtaining a `Context`
///
/// The preferred way is [`Context::new_for_array`], which picks up the read parameters of the
/// array, such as its read size (see [`ReadParams`]):
///
/// ```
/// use jix::{Array, Context};
/// use ndarray::array;
///
/// let za = Array::compact_ndarray(&array![1i32, 2, 3, 4])?;
///
/// // new_for_array() takes the read size of the array.
/// let ctx = Context::new_for_array(&za)?;
/// // Reuse it, and its scratch buffers, for many reads.
/// for start in 0..3 {
///     let mut out = [0u8; 8];
///     za.to_buf_slice(&[start..start + 2], &mut out, Some(&ctx))?;
///     assert_eq!(out[0] as u64, start + 1);
/// }
/// # Ok::<(), jix::Error>(())
/// ```
///
/// A context made by [`new`](Context::new), [`new_for_array`](Context::new_for_array) or
/// [`default`](Context::default) creates its own decompressor on its first block read, and
/// keeps it until dropped. [`Context::thread_ctx`] borrows the one of the current thread
/// instead. Likewise a context creates a compressor on its first block write (see e.g.
/// [`Array::assign_array`]) and keeps it until dropped.
///
/// `Context::default()` creates a context independent of any array:
/// ```
/// use jix::{Array, Context};
/// use ndarray::array;
///
/// let za = Array::compact_ndarray(&array![42i32, 17, 6, 99, 51])?;
/// let mut out = [0u8; 4];
/// za.to_buf_slice(&[2..3], &mut out, Some(&Context::default()))?;
/// assert_eq!(out, [6, 0, 0, 0]);
/// # Ok::<(), jix::Error>(())
/// ```
pub struct Context {
    pub(crate) buffer_pool: BufferPool,

    pub(crate) compressor: UnsafeCell<Option<Box<(zstd::bulk::Compressor<'static>, i32)>>>,
    pub(crate) decompressor: UnsafeCell<Option<zstd::bulk::Decompressor<'static>>>,

    read_cache: RefCell<Option<Box<ContextReadCacheFields>>>,
    /// Equals `read_cache.cache.is_some()`.
    ///
    /// Stored independently so it can be checked quickly without borrowing `read_cache`.
    read_cache_enabled: Cell<bool>,

    read_params: ReadParams,
}
#[derive(Default)]
struct ContextReadCacheFields {
    /// The read cache of the current cache scope, `None` if the scope has no arrays to cache.
    cache: Option<Cache>,
    /// Reusable cache maps for cache scopes.
    #[allow(clippy::vec_box)]
    temp_cache_maps: Vec<Box<CacheMap>>,
}

impl Context {
    /// Creates a new `Context` with the default read parameters, set them with
    /// [`read_params_mut`](Self::read_params_mut).
    ///
    /// Prefer [`Context::new_for_array`] over calling this directly - it uses the read
    /// parameters of the array.
    #[inline]
    pub fn new() -> Result<Self> {
        Ok(Self::new_with(ReadParams::default()))
    }

    /// Creates a new `Context` with the [read parameters](Array::read_params) of `array`,
    /// e.g. its read size.
    pub fn new_for_array(array: &Array<impl StorageBase>) -> Result<Self> {
        Ok(Self::new_with(array.read_params().clone()))
    }

    /// Creates a new `Context` with `read_params`.
    #[inline]
    pub(crate) fn new_with(read_params: ReadParams) -> Self {
        Self {
            buffer_pool: BufferPool::new(),

            decompressor: UnsafeCell::new(None),
            compressor: UnsafeCell::new(None),

            read_cache: RefCell::new(None),
            read_cache_enabled: Cell::new(false),

            read_params,
        }
    }

    /// A context with the default read parameters, borrowing the decompressor of the current
    /// thread until the returned handle is dropped.
    ///
    /// The read methods of [`Array`] create one like it, with the read parameters of the array,
    /// when given no context. The thread keeps its decompressor between reads, so its setup is paid
    /// once per thread. The scratch buffers are freed with the handle, so an idle thread holds no
    /// large allocation.
    ///
    /// Pass the handle to many reads to also reuse its scratch buffers, without creating a second
    /// decompressor. While it is alive, the other reads of the thread find no decompressor to
    /// borrow and create their own.
    ///
    /// Set its read parameters with `context.as_mut().read_params_mut()`.
    #[inline]
    pub fn thread_ctx() -> impl AsRef<Context> + AsMut<Context> {
        Self::thread_ctx_with(ReadParams::default(), true)
    }

    /// A read context with `read_params`, borrowing the decompressor and (EXPERIMENTAL) the
    /// scratch buffers of the current thread until the returned handle is dropped.
    ///
    /// `needs_thread_state` is false for the zero-copy reads, which need neither: their context
    /// then never touches the thread-local.
    #[inline]
    pub(crate) fn thread_ctx_with(
        read_params: ReadParams,
        needs_thread_state: bool,
    ) -> impl AsRef<Context> + AsMut<Context> {
        let (decompressor, buffer_pool) = if needs_thread_state {
            THREAD_CTX
                .try_with(|state| {
                    // EXPERIMENTAL: start from the scratch buffers the previous thread context
                    // left behind, see `set_thread_pool_retain_bytes`.
                    let buffer_pool = if POOL_RETAIN_BYTES.load(Relaxed) > 0 {
                        state.buffer_pool.take()
                    } else {
                        None
                    };
                    (state.decompressor.take(), buffer_pool)
                })
                .unwrap_or_default()
        } else {
            (None, None)
        };
        ThreadCtx(Context {
            decompressor: UnsafeCell::new(decompressor),
            buffer_pool: buffer_pool.unwrap_or_else(BufferPool::new),
            ..Context::new_with(read_params)
        })
    }

    /// The read parameters of the reads using this context, e.g. the read size.
    ///
    /// [`Context::new_for_array`] starts from the array's
    /// [`read_params`](crate::Array::read_params), [`Context::default()`] from the default
    /// ones.
    #[inline]
    pub fn read_params(&self) -> &ReadParams {
        &self.read_params
    }

    /// Mutable access to the read parameters, see [`read_params`](Self::read_params).
    #[inline]
    pub fn read_params_mut(&mut self) -> &mut ReadParams {
        &mut self.read_params
    }

    #[inline]
    pub(crate) fn read_size(&self) -> ReadSize {
        self.read_params.read_size
    }

    #[inline]
    pub(crate) fn decoder<'a>(
        &'a self,
        params: &'a CodecParams,
        filters_input_layout: &'a [FilterLayout<'a>],
    ) -> Decoder<'a> {
        Decoder::new(self, params, filters_input_layout)
    }

    #[inline]
    pub(crate) fn encoder<'a>(
        &'a self,
        params: &'a CodecParams,
        filters_input_layout: &'a [FilterLayout<'a>],
    ) -> Encoder<'a> {
        Encoder::new(self, params, filters_input_layout)
    }

    #[inline]
    pub(crate) fn allocate_buf(&self, size: usize, alignment: Alignment) -> Buffer {
        self.buffer_pool.allocate(size, alignment)
    }

    #[inline]
    pub(crate) fn return_buf(&self, buf: Buffer) {
        self.buffer_pool.return_buf(buf);
    }

    #[inline]
    pub(crate) fn return_buf_strided(&self, buf: StridedBuf<'_>) {
        buf.return_to(&self.buffer_pool);
    }
}
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<Context>();
};

impl Default for Context {
    #[inline]
    fn default() -> Self {
        Self::new().unwrap()
    }
}

struct ThreadLocalState {
    decompressor: Cell<Option<zstd::bulk::Decompressor<'static>>>,
    /// EXPERIMENTAL: the scratch buffers kept between thread contexts, see
    /// [`set_thread_pool_retain_bytes`].
    buffer_pool: Cell<Option<BufferPool>>,
}
thread_local! {
    static THREAD_CTX: ThreadLocalState = const { ThreadLocalState {
        decompressor: Cell::new(None),
        buffer_pool: Cell::new(None),
    } };
}

/// EXPERIMENTAL: see [`set_thread_pool_retain_bytes`]. Global rather than per thread, so that
/// with it off a thread context touches the thread-local exactly as before.
static POOL_RETAIN_BYTES: AtomicUsize = AtomicUsize::new(0);

/// EXPERIMENTAL (a hack to measure buffer reuse, not a design): sets how many bytes of scratch
/// buffers each thread keeps between the reads that create their own context ([`Array::get`],
/// [`Array::to_ndarray`], the `to_buf_*` methods given `None`, ...).
///
/// `0`, the default, keeps none: every such read allocates its scratch buffers anew, as on main.
/// Otherwise, when a thread context is dropped, its buffer pool is kept in the thread (its
/// buffers trimmed to at most `bytes` in total), and the next thread context starts from it.
/// Zero-copy reads, such as a `get` of a plain array, allocate nothing and are left as on main.
pub fn set_thread_pool_retain_bytes(bytes: usize) {
    POOL_RETAIN_BYTES.store(bytes, Relaxed);
    if bytes == 0 {
        let _ = THREAD_CTX.try_with(|state| drop(state.buffer_pool.take()));
    }
}
#[repr(transparent)]
struct ThreadCtx(Context);
impl AsRef<Context> for ThreadCtx {
    #[inline]
    fn as_ref(&self) -> &Context {
        &self.0
    }
}
impl AsMut<Context> for ThreadCtx {
    #[inline]
    fn as_mut(&mut self) -> &mut Context {
        &mut self.0
    }
}
impl Drop for ThreadCtx {
    #[inline]
    fn drop(&mut self) {
        // EXPERIMENTAL: keep the scratch buffers for the next thread context. A read that
        // allocated none, like a zero-copy one, leaves the pool empty and the thread-local alone.
        let keep_buffer_pool =
            POOL_RETAIN_BYTES.load(Relaxed) > 0 && !self.0.buffer_pool.is_empty();
        if self.0.decompressor.get_mut().is_some() || keep_buffer_pool {
            return_thread_state(&mut self.0, keep_buffer_pool);

            #[inline(never)]
            fn return_thread_state(context: &mut Context, keep_buffer_pool: bool) {
                let decompressor = context.decompressor.get_mut().take();
                let buffer_pool = keep_buffer_pool.then(|| {
                    let buffer_pool =
                        std::mem::replace(&mut context.buffer_pool, BufferPool::new());
                    buffer_pool.trim_to(POOL_RETAIN_BYTES.load(Relaxed));
                    buffer_pool
                });
                let _ = THREAD_CTX.try_with(|state| {
                    if decompressor.is_some() {
                        state.decompressor.replace(decompressor);
                    }
                    if buffer_pool.is_some() {
                        state.buffer_pool.replace(buffer_pool);
                    }
                });
            }
        }
    }
}

struct Cache {
    arrays_to_cache: Arc<ArrayCacheIdSet>,
    map: Box<CacheMap>,
}
type CacheMap = ArrayCacheIdMap<CacheEntry>;
struct CacheEntry {
    start: DimArray<u64>,
    size: DimArray<usize>,

    data: Arc<Buffer>,
    offset: usize,
    strides: DimArray<usize>,
}

pub(crate) struct CacheScope {
    pub(crate) arrays_to_cache: Option<Arc<ArrayCacheIdSet>>,
}
impl CacheScope {
    #[inline]
    pub(crate) fn enter<'a>(&self, context: &'a Context) -> CacheScopeGuard<'a> {
        context.cache_scope(&self.arrays_to_cache)
    }
}
pub(crate) struct CacheScopeGuard<'a> {
    context: &'a Context,
    /// The read cache of the enclosing scope, hidden from the reads in the scope and restored when
    /// it ends. `None` if the scope changes nothing, as neither it nor the enclosing scope uses
    /// the read cache.
    prev: Option<Option<Cache>>,
}

impl Drop for CacheScopeGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(prev) = self.prev.take() {
            self.context.exit_cache_scope(prev);
        }
    }
}

impl Context {
    /// Read the region `index` of the storage `id` into `out` with `read`, through the read cache
    /// if `id` is one of the arrays to cache of the current cache scope.
    #[inline(always)]
    pub(crate) fn read_cached<'a>(
        &self,
        id: ArrayCacheId,
        index: &Index<'_>,
        dtype: &Dtype,
        out: OutBuf<'_, 'a>,
        read: impl Fn(OutBuf<'_, 'a>) -> Result<()>,
    ) -> Result<()> {
        if !self.read_cache_enabled() {
            return read(out);
        }
        self.read_cached_impl(id, index, dtype, out, &read)
    }

    #[inline(never)]
    fn read_cached_impl<'a>(
        &self,
        id: ArrayCacheId,
        index: &Index<'_>,
        dtype: &Dtype,
        out: OutBuf<'_, 'a>,
        read_fn: &dyn for<'b> Func<(OutBuf<'b, 'a>,), Output = Result<()>>,
    ) -> Result<()> {
        let mut cache_guard = self.read_cache.borrow_mut();
        // Check if cache is enabled for this array ID
        let cache = cache_guard
            .as_mut()
            .and_then(|fields| fields.cache.as_mut())
            .filter(|c| c.arrays_to_cache.contains(id));
        let Some(cache) = cache else {
            drop(cache_guard); // before calling unknown `read()`
            return read_fn.call((out,));
        };
        // Search for a matching cache entry for this array ID and index
        if let Some(entry) = cache.map.get(id) {
            if entry.start.as_slice() == index.start() && entry.size.as_slice() == index.size() {
                let buf = entry.data.clone();
                let buf = unsafe {
                    StridedBuf::from_shared(buf, entry.strides.clone()).with_offset(entry.offset)
                };
                drop(cache_guard);
                // return the cached buffer itself if this is a pull read, or a copy in push mode.
                return out.set(buf, index, dtype, self);
            } else {
                // Evict before reading, so the read can reuse the buffer.
                if out.is_pull()
                    && let Some(stale) = cache.map.remove(id)
                {
                    self.buffer_pool.return_shared(stale.data);
                }
            }
        }

        drop(cache_guard); // before calling unknown `read()`
        let slot = match out.0 {
            // user provided an output buffer, we can't hold a ref to it in cache
            OutBufInner::Push(_) => return read_fn.call((out,)),
            OutBufInner::Pull(slot) => slot,
        };
        read_fn.call((OutBuf::pull(slot),))?;
        let buf = slot
            .take()
            .expect("a pull read puts its buffer in the slot");
        let (data, offset, strides) = match buf.into_shared() {
            Ok(parts) => parts,
            Err(buf) => {
                write_out_buf_slot(slot, buf); // A view of memory outside the pool is not cached.
                return Ok(());
            }
        };
        let buf = data.clone();
        write_out_buf_slot(slot, unsafe {
            StridedBuf::from_shared(buf, strides.clone()).with_offset(offset)
        });
        let entry = CacheEntry {
            start: index.start().to_dim_vec::<DimDyn>(),
            size: index.size().to_dim_vec::<DimDyn>(),
            data,
            offset,
            strides,
        };
        let stale = self
            .read_cache
            .borrow_mut()
            .as_mut()
            .and_then(|fields| fields.cache.as_mut())
            .unwrap()
            .map
            .insert(id, entry);
        if let Some(stale) = stale {
            self.buffer_pool.return_shared(stale.data);
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn cache_scope(
        &self,
        arrays_to_cache: &Option<Arc<ArrayCacheIdSet>>,
    ) -> CacheScopeGuard<'_> {
        let prev = (self.read_cache_enabled() || arrays_to_cache.is_some())
            .then(|| self.enter_cache_scope(arrays_to_cache));
        CacheScopeGuard {
            context: self,
            prev,
        }
    }

    #[inline(never)]
    fn enter_cache_scope(&self, arrays_to_cache: &Option<Arc<ArrayCacheIdSet>>) -> Option<Cache> {
        let mut fields = self.read_cache.borrow_mut();
        let fields = fields.get_or_insert_default();
        let cache = arrays_to_cache.as_ref().map(|ids| {
            let map = fields.temp_cache_maps.pop().unwrap_or_default();
            debug_assert!(map.is_empty());
            Cache {
                arrays_to_cache: ids.clone(),
                map,
            }
        });
        self.read_cache_enabled.set(cache.is_some());
        std::mem::replace(&mut fields.cache, cache)
    }

    #[inline(never)]
    fn exit_cache_scope(&self, prev: Option<Cache>) {
        self.read_cache_enabled.set(prev.is_some());
        let mut fields = self.read_cache.borrow_mut();
        let fields = fields.as_mut().expect("a cache scope was entered");
        let ended = std::mem::replace(&mut fields.cache, prev);
        if let Some(mut ended) = ended {
            ended
                .map
                .clear_with(|entry| self.buffer_pool.return_shared(entry.data));
            fields.temp_cache_maps.push(ended.map);
        }
    }

    #[inline(always)]
    fn read_cache_enabled(&self) -> bool {
        let enabled = self.read_cache_enabled.get();
        debug_assert!(
            enabled
                == (self.read_cache.borrow().as_ref()).is_some_and(|fields| fields.cache.is_some())
        );
        enabled
    }
}

pub(crate) mod tests {
    #[allow(unused)]
    pub(crate) fn context_read_cache_len(context: &super::Context) -> usize {
        match context
            .read_cache
            .borrow()
            .as_ref()
            .and_then(|fields| fields.cache.as_ref())
        {
            Some(cache) => cache.map.keys().count(),
            None => 0,
        }
    }
}

#[cfg(test)]
mod thread_ctx_tests {
    use super::THREAD_CTX;
    use crate::storage::ReadParams;
    use crate::{Array, Context};

    #[test]
    fn contexts_take_the_read_params() {
        let mut a = Array::plain_ndarray(ndarray::Array1::<i32>::zeros(100)).unwrap();
        a.read_params_mut().set_read_size((64, 128));

        assert_eq!(
            Context::new().unwrap().read_params(),
            &ReadParams::default()
        );
        assert_eq!(
            Context::thread_ctx().as_ref().read_params(),
            &ReadParams::default()
        );
        assert_eq!(Context::default().read_params(), &ReadParams::default());

        let mut context = Context::new_for_array(&a).unwrap();
        assert_eq!(context.read_params(), a.read_params());
        context.read_params_mut().set_read_size((16, 32));
        assert_eq!(context.read_params().read_size(), (16, 32));
        assert_eq!(a.read_params().read_size(), (64, 128));
    }

    #[test]
    fn thread_ctx_lends_the_thread_decompressor() {
        let has_thread_decompressor = || {
            THREAD_CTX.with(|state| {
                let decompressor = state.decompressor.take();
                let has = decompressor.is_some();
                state.decompressor.set(decompressor);
                has
            })
        };
        let a = Array::compact_ndarray(&ndarray::Array1::<i32>::from_elem(1000, 7)).unwrap();

        // The first read creates the decompressor and hands it to the thread.
        assert!(!has_thread_decompressor());
        a.to_ndarray::<ndarray::Ix1>().unwrap();
        assert!(has_thread_decompressor());
        {
            let mut context = Context::thread_ctx();
            assert!(!has_thread_decompressor());
            assert!(context.as_mut().decompressor.get_mut().is_some());
            // A nested context finds none to borrow, and keeps the thread's when it is dropped.
            let mut inner = Context::thread_ctx();
            assert!(inner.as_mut().decompressor.get_mut().is_none());
        }
        assert!(has_thread_decompressor());
    }
}
