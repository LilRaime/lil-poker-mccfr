/*!
 * Strategy Fallback Engine and In-Memory Lookup Index.
 */

pub mod heuristic;
pub mod index;
pub mod lookup;

use std::collections::HashMap;

use crate::game::config::HOLDEM_NUM_ACTIONS;

pub use heuristic::{
    FallbackRequest, get_holdem_fallback_strategy, get_postflop_fallback_by_bucket,
};
pub use index::{StrategyIndexBuilder, StrategyLookupIndex};
pub use lookup::{
    lookup_strategy_hierarchical, lookup_strategy_hierarchical_emd_owned,
    lookup_strategy_hierarchical_owned, lookup_strategy_hierarchical_owned_with_stack,
    lookup_strategy_hierarchical_with_stack, lookup_strategy_source_hierarchical_with_stack,
    lookup_strategy_source_stack_interpolated, lookup_strategy_stack_interpolated,
};

/** Action-probability slice conversion for strategy storage values (`[f64; 8]`, `[f32; 8]`, `Vec<f64>`). */
pub trait StrategyProbSlice {
    fn copy_to_action_array(&self) -> [f64; HOLDEM_NUM_ACTIONS];
}

impl StrategyProbSlice for [f64; HOLDEM_NUM_ACTIONS] {
    #[inline]
    fn copy_to_action_array(&self) -> [f64; HOLDEM_NUM_ACTIONS] {
        *self
    }
}

impl StrategyProbSlice for [f32; HOLDEM_NUM_ACTIONS] {
    #[inline]
    fn copy_to_action_array(&self) -> [f64; HOLDEM_NUM_ACTIONS] {
        let mut out = [0.0; HOLDEM_NUM_ACTIONS];
        for (dst, &src) in out.iter_mut().zip(self.iter()) {
            *dst = f64::from(src);
        }
        out
    }
}

impl StrategyProbSlice for Vec<f64> {
    #[inline]
    fn copy_to_action_array(&self) -> [f64; HOLDEM_NUM_ACTIONS] {
        let mut out = [0.0; HOLDEM_NUM_ACTIONS];
        for (dst, &src) in out.iter_mut().zip(self.iter()) {
            *dst = src;
        }
        out
    }
}

/** Abstract blueprint lookup source shared by string `HashMap` tables and hashed `CompactStrategy`. */
pub trait StrategySource: Sync {
    fn lookup_key(&self, key: &str) -> Option<[f64; HOLDEM_NUM_ACTIONS]>;

    fn lookup_hash(&self, hash: u64) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        let _ = hash;
        None
    }

    fn prefers_hash_lookup(&self) -> bool {
        false
    }

    fn is_emd(&self) -> bool {
        false
    }

    fn emd_abstraction(&self) -> Option<&crate::cfr::abstraction::EmdAbstraction> {
        None
    }

    fn is_empty(&self) -> bool;
}

impl<V, S> StrategySource for HashMap<String, V, S>
where
    V: StrategyProbSlice + Sync,
    S: std::hash::BuildHasher + Sync,
{
    #[inline]
    fn lookup_key(&self, key: &str) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        self.get(key).map(StrategyProbSlice::copy_to_action_array)
    }

    #[inline]
    fn is_empty(&self) -> bool {
        HashMap::is_empty(self)
    }
}

/** Zero-cost adapter exposing any generic `&HashMap<String, V>` (`V: AsRef<[f64]>`) as `StrategySource`. */
pub struct RefStrategyMap<'a, V: AsRef<[f64]> + Sync>(pub &'a HashMap<String, V>);

impl<V: AsRef<[f64]> + Sync> StrategySource for RefStrategyMap<'_, V> {
    #[inline]
    fn lookup_key(&self, key: &str) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        self.0.get(key).map(|v| {
            let mut out = [0.0; HOLDEM_NUM_ACTIONS];
            for (dst, &src) in out.iter_mut().zip(v.as_ref().iter()) {
                *dst = src;
            }
            out
        })
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<S: StrategySource + Send + Sync + ?Sized> StrategySource for std::sync::Arc<S> {
    #[inline]
    fn lookup_key(&self, key: &str) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        (**self).lookup_key(key)
    }

    #[inline]
    fn lookup_hash(&self, hash: u64) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        (**self).lookup_hash(hash)
    }

    #[inline]
    fn prefers_hash_lookup(&self) -> bool {
        (**self).prefers_hash_lookup()
    }

    #[inline]
    fn is_emd(&self) -> bool {
        (**self).is_emd()
    }

    fn emd_abstraction(&self) -> Option<&crate::cfr::abstraction::EmdAbstraction> {
        (**self).emd_abstraction()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        (**self).is_empty()
    }
}
