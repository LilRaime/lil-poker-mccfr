/*! Thread-Local L2-Resident SoA Delta Cache and Prefetch Helpers for Hold'em MCCFR Training */

use crate::{
    cfr::{
        flat_table::{FLAT_REGRET_SCALE, FlatInfosetTable},
        node::SCALE_F64,
    },
    game::config::HOLDEM_NUM_ACTIONS,
};

const HOT_BATCH_FLUSH_INTERVAL: u64 = 2048;
const REGRET_BATCH_SLOTS: usize = 2048;
const STRAT_BATCH_SLOTS: usize = 1024;

#[inline(always)]
pub(super) fn prefetch_read_t0(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    /* SAFETY: Hardware `_mm_prefetch` with `_MM_HINT_T0` is a pure CPU cache-line hint that
     * never faults or dereferences on any x86-64 target, and callers pass valid slice pointers. */
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr.cast::<i8>());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/** Structure-of-Arrays direct-mapped L2-resident delta cache (`32 B` i32 regret rows / `64 B` i64 strat rows). */
struct SlotDeltaCache<T: Copy + Default, const SLOTS: usize> {
    slot_tags: Box<[u32]>,
    deltas: Box<[[T; HOLDEM_NUM_ACTIONS]]>,
    dirty: Vec<u16>,
}

impl<T: Copy + Default, const SLOTS: usize> SlotDeltaCache<T, SLOTS> {
    fn new() -> Self {
        assert!(SLOTS.is_power_of_two() && SLOTS <= usize::from(u16::MAX) + 1);
        Self {
            slot_tags: vec![u32::MAX; SLOTS].into_boxed_slice(),
            deltas: vec![[T::default(); HOLDEM_NUM_ACTIONS]; SLOTS].into_boxed_slice(),
            dirty: Vec::with_capacity(SLOTS.min(1024)),
        }
    }

    #[cold]
    #[inline(never)]
    fn evict_slot<F>(
        tag_ref: &mut u32,
        row: &mut [T; HOLDEM_NUM_ACTIONS],
        slot_u32: u32,
        ci: usize,
        dirty: &mut Vec<u16>,
        evict: F,
    ) where
        F: FnOnce(usize, &[T; HOLDEM_NUM_ACTIONS]),
    {
        if *tag_ref != u32::MAX {
            evict(*tag_ref as usize, row);
            *row = [T::default(); HOLDEM_NUM_ACTIONS];
        } else {
            dirty.push(ci as u16);
        }
        *tag_ref = slot_u32;
    }

    #[inline(always)]
    fn acquire_line<F>(&mut self, slot_idx: usize, evict: F) -> &mut [T; HOLDEM_NUM_ACTIONS]
    where
        F: FnOnce(usize, &[T; HOLDEM_NUM_ACTIONS]),
    {
        let slot_u32 = slot_idx as u32;
        let ci = slot_idx & (SLOTS - 1);
        let tag_ref = &mut self.slot_tags[ci];
        if *tag_ref != slot_u32 {
            Self::evict_slot(
                tag_ref,
                &mut self.deltas[ci],
                slot_u32,
                ci,
                &mut self.dirty,
                evict,
            );
        }
        &mut self.deltas[ci]
    }

    #[inline]
    fn flush_with_prefetch<P, F>(&mut self, prefetch_slot: P, mut apply: F)
    where
        P: Fn(usize) -> *const u8,
        F: FnMut(usize, &[T; HOLDEM_NUM_ACTIONS]),
    {
        const PREFETCH_AHEAD: usize = 8;
        let len = self.dirty.len();
        for pos in 0..len {
            if pos + PREFETCH_AHEAD < len {
                let p_ci = self.dirty[pos + PREFETCH_AHEAD] as usize;
                let p_slot = self.slot_tags[p_ci] as usize;
                prefetch_read_t0(prefetch_slot(p_slot));
            }
            let ci = self.dirty[pos] as usize;
            let slot_idx = self.slot_tags[ci] as usize;
            apply(slot_idx, &self.deltas[ci]);
            self.slot_tags[ci] = u32::MAX;
            self.deltas[ci] = [T::default(); HOLDEM_NUM_ACTIONS];
        }
        self.dirty.clear();
    }
}

/** Thread-local L2-resident SoA delta cache eliminating atomic contention on hot Preflop, Flop, and River slots. */
pub(super) struct HotBatchBuffer {
    regret: SlotDeltaCache<i32, REGRET_BATCH_SLOTS>,
    strat: SlotDeltaCache<i64, STRAT_BATCH_SLOTS>,
}

impl HotBatchBuffer {
    fn new() -> Self {
        Self {
            regret: SlotDeltaCache::new(),
            strat: SlotDeltaCache::new(),
        }
    }

    #[inline]
    pub(super) fn record_regret_mask(
        &mut self,
        slot_idx: usize,
        actions: &[u8],
        explored_mask: u8,
        action_utils: &[f64; HOLDEM_NUM_ACTIONS],
        node_util: f64,
        table: &FlatInfosetTable,
    ) {
        let delta_row = self.regret.acquire_line(slot_idx, |evict_idx, d| {
            table.add_regret_deltas(evict_idx, d)
        });
        for (i, &act) in actions.iter().enumerate() {
            if (explored_mask & (1u8 << i)) != 0 {
                let delta_f = (action_utils[i] - node_util) * FLAT_REGRET_SCALE;
                let delta = delta_f.round_ties_even().clamp(-1e9, 1e9) as i32;
                let slot = &mut delta_row[act as usize];
                *slot = slot.saturating_add(delta);
            }
        }
    }

    #[inline]
    pub(super) fn record_strategy(
        &mut self,
        slot_idx: usize,
        actions: &[u8],
        legal_probs: &[f64; HOLDEM_NUM_ACTIONS],
        weight: f64,
        table: &FlatInfosetTable,
    ) {
        let delta_row = self.strat.acquire_line(slot_idx, |evict_idx, d| {
            table.add_strat_deltas(evict_idx, d)
        });
        let scale_w = weight * SCALE_F64;
        for (i, &act) in actions.iter().enumerate() {
            let delta = (legal_probs[i] * scale_w) as i64;
            delta_row[act as usize] += delta;
        }
    }

    #[inline]
    fn flush(&mut self, table: &FlatInfosetTable) {
        self.regret.flush_with_prefetch(
            |s| table.slot_ptr(s),
            |slot, delta| table.add_regret_deltas(slot, delta),
        );
        self.strat.flush_with_prefetch(
            |s| table.strat_slot_ptr(s),
            |slot, delta| table.add_strat_deltas(slot, delta),
        );
    }
}

/** RAII guard persisting thread-local delta caches across Rayon subchunks and flushing deterministically on drop. */
pub(super) struct HotBatchGuard<'a> {
    pub(super) buf: HotBatchBuffer,
    table: &'a FlatInfosetTable,
    enabled: bool,
    ops_since_flush: u64,
}

impl<'a> HotBatchGuard<'a> {
    pub(super) fn new(table: &'a FlatInfosetTable, enabled: bool) -> Self {
        Self {
            buf: HotBatchBuffer::new(),
            table,
            enabled,
            ops_since_flush: 0,
        }
    }

    #[inline(always)]
    pub(super) fn maybe_periodic_flush(&mut self, eps: u64) {
        if self.enabled {
            self.ops_since_flush += eps;
            if self.ops_since_flush >= HOT_BATCH_FLUSH_INTERVAL {
                self.buf.flush(self.table);
                self.ops_since_flush = 0;
            }
        }
    }
}

impl Drop for HotBatchGuard<'_> {
    fn drop(&mut self) {
        if self.enabled {
            self.buf.flush(self.table);
        }
    }
}
