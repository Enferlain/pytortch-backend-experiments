use alloc::sync::Arc;
use core::{
    any::{Any, TypeId},
    hash::{Hash, Hasher},
};
use cubecl_common::hash::{StableHash, StableHasher};

/// The comptime arguments that tell apart kernels of one type, held as a value of any type that
/// can be compared, hashed and printed.
#[derive(Clone)]
pub struct Info {
    value: Arc<dyn Keyable>,
    type_id: TypeId,
    stable_hash: StableHash,
}

impl Info {
    /// Comptime arguments compared, hashed and printed as `value` is.
    ///
    /// Computes the value's [`StableHash`] once at construction so subsequent
    /// [`Hash`] lookups and inequality checks run in O(1) without re-walking
    /// large comptime structures.
    pub fn new<T: 'static + PartialEq + Eq + Hash + core::fmt::Debug + Send + Sync>(
        value: T,
    ) -> Self {
        let mut hasher = StableHasher::new();
        value.hash(&mut hasher);
        let stable_hash = hasher.finalize();
        Self {
            value: Arc::new(value),
            type_id: TypeId::of::<T>(),
            stable_hash,
        }
    }
}

impl core::fmt::Debug for Info {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.value.fmt(f)
    }
}

impl PartialEq for Info {
    fn eq(&self, other: &Self) -> bool {
        self.type_id == other.type_id
            && self.stable_hash == other.stable_hash
            && (Arc::ptr_eq(&self.value, &other.value) || self.value.dyn_eq(other.value.as_ref()))
    }
}

impl Eq for Info {}

impl Hash for Info {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.type_id.hash(state);
        state.write_u128(self.stable_hash);
    }
}

/// What can be held behind a `dyn` and still compared, hashed and printed, so values of
/// different types can be keys of one collection.
trait Keyable: core::fmt::Debug + Send + Sync {
    fn dyn_eq(&self, other: &dyn Keyable) -> bool;
    fn as_any(&self) -> &dyn Any;
}

impl<T: 'static + PartialEq + Eq + Hash + core::fmt::Debug + Send + Sync> Keyable for T {
    fn dyn_eq(&self, other: &dyn Keyable) -> bool {
        other
            .as_any()
            .downcast_ref::<T>()
            .is_some_and(|other| self == other)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct CountingKey {
        value: u32,
        hash_calls: Arc<AtomicUsize>,
    }

    impl PartialEq for CountingKey {
        fn eq(&self, other: &Self) -> bool {
            self.value == other.value
        }
    }

    impl Eq for CountingKey {}

    impl Hash for CountingKey {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.hash_calls.fetch_add(1, Ordering::Relaxed);
            self.value.hash(state);
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct CollidingKey(u32);

    impl Hash for CollidingKey {
        fn hash<H: Hasher>(&self, state: &mut H) {
            0u64.hash(state);
        }
    }

    #[test]
    fn equal_values_are_equal_infos() {
        assert_eq!(Info::new(1u32), Info::new(1u32));
    }

    #[test]
    fn values_of_different_types_are_different_infos() {
        assert_ne!(Info::new(1u32), Info::new(1u64));
    }

    #[test]
    fn equal_values_hash_equal() {
        let state = std::collections::hash_map::RandomState::new();

        assert_eq!(
            core::hash::BuildHasher::hash_one(&state, Info::new(1u32)),
            core::hash::BuildHasher::hash_one(&state, Info::new(1u32))
        );
    }

    #[test]
    fn an_info_prints_its_value() {
        assert_eq!(alloc::format!("{:?}", Info::new("a")), "\"a\"");
    }

    #[test]
    fn info_hashes_underlying_value_once_on_construction() {
        let calls = Arc::new(AtomicUsize::new(0));
        let info = Info::new(CountingKey {
            value: 42,
            hash_calls: Arc::clone(&calls),
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        let state = std::collections::hash_map::RandomState::new();
        let h1 = core::hash::BuildHasher::hash_one(&state, &info);
        let h2 = core::hash::BuildHasher::hash_one(&state, info.clone());
        assert_eq!(h1, h2);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn info_equality_checks_value_on_hash_collision() {
        let a = Info::new(CollidingKey(1));
        let b = Info::new(CollidingKey(2));
        assert_eq!(a.stable_hash, b.stable_hash);
        assert_ne!(a, b);
        assert_eq!(a, Info::new(CollidingKey(1)));
    }
}
