use std::{collections::HashSet, ops::ControlFlow};

use jix_core::StorageBase;
use pyo3::prelude::*;

use crate::array::PyArray;

/// Whether two arrays share storage: one reads the other, or both read a common array.
///
/// Unlike `numpy.shares_memory`, this compares jix storages, not memory: two arrays created from
/// the same NumPy array, e.g. by two calls of [`jix.asarray()`][jix.asarray], don't share storage.
///
/// Args:
///     a: An array.
///     b: An array.
///
/// Returns:
///     `True` if `a` and `b` are both jix arrays and share storage.
///
/// Examples:
///     ```python
///     import jix
///
///     a = jix.compact([1, 2, 3])
///     b = jix.compact([1, 2, 3])
///     assert jix.shares_storage(a, a + 1)
///     assert jix.shares_storage(a + 1, (a + b).sum())
///     assert not jix.shares_storage(a, b)
///     assert not jix.shares_storage(a, a.compact())
///     ```
#[pyfunction]
pub fn shares_storage(py: Python<'_>, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> bool {
    let (Ok(a), Ok(b)) = (a.cast::<PyArray>(), b.cast::<PyArray>()) else {
        return false;
    };
    let (a, b) = (&a.get().arr, &b.get().arr);
    py.detach(|| shares_storage_impl(a.storage(), b.storage()))
}

// call in py.detach context
pub(crate) fn shares_storage_impl(a: &dyn StorageBase, b: &dyn StorageBase) -> bool {
    // Collect the nodes of `a` first, so its locks are released before the locks of `b` are taken
    let mut storages = HashSet::new();
    visit_storages::<()>(a, &mut |storage| {
        let storage_addr = (storage as *const dyn StorageBase).addr();
        storages.insert(storage_addr);
        ControlFlow::Continue(())
    });
    visit_storages(b, &mut |storage| {
        let storage_addr = (storage as *const dyn StorageBase).addr();
        if storages.contains(&storage_addr) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })
    .is_some()
}

/// Visits `storage` and the storages it depends on
fn visit_storages<T>(
    storage: &dyn StorageBase,
    f: &mut dyn FnMut(&dyn StorageBase) -> ControlFlow<T>,
) -> Option<T> {
    visit_storages_impl(storage, f).break_value()
}
fn visit_storages_impl<T>(
    storage: &dyn StorageBase,
    f: &mut dyn FnMut(&dyn StorageBase) -> ControlFlow<T>,
) -> ControlFlow<T> {
    #[allow(clippy::collapsible_if)]
    if std::mem::size_of_val(storage) != 0 {
        if let ControlFlow::Break(val) = f(storage) {
            return ControlFlow::Break(val);
        }
    }
    for &dep in storage.info().dependencies() {
        if let ControlFlow::Break(val) = visit_storages_impl(dep, f) {
            return ControlFlow::Break(val);
        }
    }
    ControlFlow::Continue(())
}
