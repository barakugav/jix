// K228: re-tagging an Array<StorageRwLock<S>> as TypeDyn fails (into_typed) or panics
// (into_typed_dyn) once a panicking write has poisoned the lock, although both are documented to
// always succeed for TypeDyn (jix/src/ops/into_type.rs:169-189, jix/src/storage/core_trait.rs:151-156).
// The tests assert the documented behavior, so they fail while the bug exists.
use jix::storage::{Compact, StorageRwLock};
use jix::{Array, TypeDyn};
use ndarray::array;

/// An `Array<StorageRwLock<Compact<i32>>>` whose lock was poisoned by a write whose source panicked.
fn poisoned_array() -> Array<StorageRwLock<Compact<i32>>> {
    let compact = Array::compact_ndarray(&array![1i32, 2, 3, 4]).unwrap();
    let mut a = Array::from_storage(StorageRwLock::new(compact.into_storage()));
    let src = Array::compact_ndarray(&array![10i32, 20]).unwrap();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let panicking = src.view().map(|x: i32| -> i32 {
            if x == 20 {
                panic!("source panics");
            }
            x
        });
        let _ = a.assign_array(&[1], &panicking, None);
    }));
    assert!(r.is_err(), "the write source was expected to panic");
    a
}

#[test]
fn into_typed_type_dyn_after_poison() {
    let a = poisoned_array();
    let r = a.into_typed::<TypeDyn>();
    // Documented: "Always succeeds for `ET = TypeDyn`."
    assert!(
        r.is_ok(),
        "into_typed::<TypeDyn> failed: {:?}",
        r.err().map(|e| e.to_string())
    );
}

#[test]
fn into_typed_dyn_after_poison() {
    let a = poisoned_array();
    // Documented: "Infallible sugar for into_typed::<TypeDyn>()". Panics while the bug exists.
    let d = a.into_typed_dyn();
    assert_eq!(d.shape(), &[4]);
}
