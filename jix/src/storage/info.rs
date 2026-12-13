use crate::StorageBase;
use crate::storage::StorageGuard;
use crate::util::arrayvec::ArrayVec;

/// Introspection metadata for a [`StorageBase`], returned by
/// [`StorageBase::info`](crate::StorageBase::info).
///
/// Pairs a short human-readable name for the storage node with references to the storages it
/// depends on. Chaining these across a lazy pipeline yields a tree describing the whole operation.
#[doc(hidden)]
pub struct ArrayStorageInfo<'a> {
    name: &'a str,
    dependencies: ArrayDependencies<'a>,
    // Keeps the dependencies valid, e.g. a lock guard. Declared last, so it is dropped last
    guard: Option<StorageGuard<'a>>,
}
impl<'a> ArrayStorageInfo<'a> {
    #[inline]
    pub(crate) fn new(name: &'a str) -> Self {
        Self {
            name,
            dependencies: ArrayDependencies::Inline(ArrayVec::new()),
            guard: None,
        }
    }
    #[inline]
    fn new_deps_inline(name: &'a str, deps: &[&'a dyn StorageBase]) -> Self {
        debug_assert!(deps.len() <= INLINE_DEPS_CAPACITY);
        let mut deps_vec = ArrayVec::new();
        for dep in deps.iter() {
            deps_vec.push(*dep);
        }
        Self {
            name,
            dependencies: ArrayDependencies::Inline(deps_vec),
            guard: None,
        }
    }
    #[inline]
    pub(crate) fn new_deps<const N: usize>(name: &'a str, deps: [&'a dyn StorageBase; N]) -> Self {
        if N <= INLINE_DEPS_CAPACITY {
            Self::new_deps_inline(name, &deps)
        } else {
            Self {
                name,
                dependencies: ArrayDependencies::Vec(deps.to_vec()),
                guard: None,
            }
        }
    }

    #[inline]
    pub(crate) fn new_deps_dyn(name: &'a str, deps: Vec<&'a dyn StorageBase>) -> Self {
        if deps.len() <= INLINE_DEPS_CAPACITY {
            Self::new_deps_inline(name, &deps)
        } else {
            Self {
                name,
                dependencies: ArrayDependencies::Vec(deps),
                guard: None,
            }
        }
    }

    pub(crate) fn with_guard(mut self, guard: StorageGuard<'a>) -> Self {
        self.guard = Some(StorageGuard::chain(self.guard.take(), guard));
        self
    }

    /// The short, human-readable name of this storage node (e.g. `"Compact"`, `"Slice"`).
    pub fn name(&self) -> &'a str {
        self.name
    }

    /// The storages this node reads from, in argument order. Empty for leaf storages.
    pub fn dependencies(&self) -> &[&'_ dyn StorageBase] {
        match &self.dependencies {
            ArrayDependencies::Inline(deps) => deps.as_slice(),
            ArrayDependencies::Vec(deps) => deps.as_slice(),
        }
    }
}
pub(crate) enum ArrayDependencies<'a> {
    Inline(ArrayVec<&'a dyn StorageBase, INLINE_DEPS_CAPACITY>),
    Vec(Vec<&'a dyn StorageBase>),
}
const INLINE_DEPS_CAPACITY: usize = 2;
