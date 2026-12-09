/*!
 * Cache-line-aligned (`64 B`), lock-free Structure-of-Arrays (SoA) open-addressing infoset table
 * for parallel Hold'em MCCFR/DCFR training.
 *
 * Separates hot regret accumulators (`RegretSlot`, 64 B) from opponent-only strategy sums
 * (`StratSlot`, 64 B) and cold key strings (`DashMap`), eliminating per-lookup shard `RwLock`
 * atomic traffic and `Box<InfosetNode>` pointer chasing while keeping an unbounded overflow
 * `DashMap` fallback if linear probing ever exceeds `MAX_PROBE`.
 */

use dashmap::DashMap;
use rayon::prelude::*;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering};

use crate::{
    cfr::{
        InfosetNode,
        abstraction::strip_stack_prefix,
        node::{REGRET_FLOOR_I64, SCALE_F64},
        train_state::StackTag,
    },
    game::config::{HOLDEM_NUM_ACTIONS, NUM_PREFLOP_BUCKETS},
};

/** Fast 64-bit SplitMix mixer for pre-hashed FNV-1a `u64` keys (avoids 20-cycle SipHash-1-3 on every lookup). */
#[derive(Default)]
pub struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        let mut x = i;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        self.0 = x;
    }
}

pub type FastU64BuildHasher = BuildHasherDefault<FastU64Hasher>;

pub struct InfosetEntry {
    pub key: String,
    pub node: Box<InfosetNode>,
}

/** Maximum linear-probe distance in the flat open-addressing table before spilling to overflow. */
pub const MAX_PROBE: usize = 64;
const DISCOUNT_CHUNK: usize = 4096;
/** Sum of geometric preflop action lengths up to depth 4 (`1 + 5 + 5^2 + 5^3 + 5^4 = 781`). */
pub(crate) const PF_SEQ_CACHE_STRIDE: usize = 1 + 5 + 25 + 125 + 625;
const PF_SLOT_CACHE_LEN: usize = StackTag::COUNT * NUM_PREFLOP_BUCKETS * PF_SEQ_CACHE_STRIDE;

#[repr(C, align(64))]
pub(crate) struct RegretSlot {
    pub(crate) hash: AtomicU64,
    pub(crate) regret_sum: [AtomicI64; HOLDEM_NUM_ACTIONS],
    pub(crate) _pad: AtomicU64,
}

#[repr(C, align(64))]
pub(crate) struct StratSlot {
    pub(crate) strategy_sum: [AtomicI64; HOLDEM_NUM_ACTIONS],
    pub(crate) _pad: [u64; 2],
}

const _: () = assert!(std::mem::size_of::<RegretSlot>() == 64);
const _: () = assert!(std::mem::size_of::<StratSlot>() == 64);

/** Marker trait for `#[repr(C)]` atomic slot types whose all-zero bit pattern is valid.
 *
 * # Safety
 * Implementors must be valid when zero-initialized. */
unsafe trait Zeroable {}
unsafe impl Zeroable for RegretSlot {}
unsafe impl Zeroable for StratSlot {}

#[inline(always)]
fn non_zero_tag(hash: u64) -> u64 {
    if hash == 0 { 1 } else { hash }
}

/** Mixes a 64-bit infoset hash into a slot index before masking by capacity. */
#[inline(always)]
pub fn slot_index_mix(hash: u64) -> usize {
    let mut x = hash;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (x ^ (x >> 31)) as usize
}

#[cfg(target_os = "linux")]
fn hint_hugepage_region(raw: *mut u8, size: usize) {
    if size < 64 * 1024 * 1024 {
        return;
    }
    /* SAFETY: POSIX `sysconf(_SC_PAGESIZE)` is a read-only process configuration query. */
    let raw_ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = if raw_ps > 0 { raw_ps as usize } else { 4096 };
    let start = raw as usize;
    let end = start.saturating_add(size);
    let aligned_start = start.next_multiple_of(page_size);
    let aligned_end = end - (end % page_size);
    if aligned_end > aligned_start {
        /* SAFETY: `[aligned_start, aligned_end)` lies strictly inside the allocated
         * `[start, end)` region and is page-aligned for `MADV_HUGEPAGE`. */
        unsafe {
            let _ = libc::madvise(
                aligned_start as *mut libc::c_void,
                aligned_end - aligned_start,
                libc::MADV_HUGEPAGE,
            );
        }
    }
}

fn alloc_zeroed_slice<T: Zeroable>(len: usize) -> Box<[T]> {
    assert!(
        len > 0 && std::mem::size_of::<T>() > 0 && std::mem::align_of::<T>() == 64,
        "slice length and 64-byte cache-line slot alignment must be valid"
    );
    let layout = std::alloc::Layout::array::<T>(len).expect("valid aligned slice layout");
    /* SAFETY: `T` (`RegretSlot` / `StratSlot`) is `#[repr(C, align(64))]` composed solely of
     * `AtomicU64`, `AtomicI64`, and `[u64; 2]`, so an all-zero bit pattern is valid and `layout`
     * matches `[T; len]` with non-zero size. Allocated via global allocator and owned uniquely by `Box<[T]>`. */
    unsafe {
        let raw = std::alloc::alloc_zeroed(layout);
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        #[cfg(target_os = "linux")]
        hint_hugepage_region(raw, layout.size());
        let slice_ptr = std::ptr::slice_from_raw_parts_mut(raw.cast::<T>(), len);
        Box::from_raw(slice_ptr)
    }
}

/** Handle to an infoset slot stored either in the flat SoA table or the overflow map. */
pub enum NodeRef<'a> {
    Flat(usize),
    Overflow(&'a InfosetNode),
}

/** Cache-line aligned lock-free open-addressing infoset table with overflow storage. */
pub struct FlatInfosetTable {
    regret_slots: Box<[RegretSlot]>,
    strat_slots: Box<[StratSlot]>,
    pf_slot_cache: Box<[AtomicU32]>,
    mask: usize,
    keys: DashMap<usize, (u64, String), FastU64BuildHasher>,
    overflow: DashMap<u64, InfosetEntry, FastU64BuildHasher>,
}

impl FlatInfosetTable {
    /** Allocates a flat infoset table with `capacity` rounded to a power of two and `shard_amount` key shards. */
    pub fn new(capacity: usize, shard_amount: usize) -> Self {
        let cap = capacity.clamp(65_536, 16_777_216).next_power_of_two();
        let map_shards = shard_amount.clamp(64, 4096).next_power_of_two();
        let pf_cache: Vec<AtomicU32> = (0..PF_SLOT_CACHE_LEN)
            .map(|_| AtomicU32::new(u32::MAX))
            .collect();

        Self {
            regret_slots: alloc_zeroed_slice::<RegretSlot>(cap),
            strat_slots: alloc_zeroed_slice::<StratSlot>(cap),
            pf_slot_cache: pf_cache.into_boxed_slice(),
            mask: cap - 1,
            keys: DashMap::with_capacity_and_hasher_and_shard_amount(
                (cap / 2).min(2_097_152),
                FastU64BuildHasher::default(),
                map_shards,
            ),
            overflow: DashMap::with_capacity_and_hasher_and_shard_amount(
                1024,
                FastU64BuildHasher::default(),
                64,
            ),
        }
    }

    /** Returns the total number of stored infosets (flat table plus overflow). */
    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len() + self.overflow.len()
    }

    /** Returns true when no infosets have been inserted. */
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /** Returns the power-of-two index bitmask (`capacity - 1`). */
    #[inline]
    pub fn slot_mask(&self) -> usize {
        self.mask
    }

    /** Returns the number of infosets currently stored in the overflow map. */
    #[inline]
    pub fn overflow_len(&self) -> usize {
        self.overflow.len()
    }

    #[inline(always)]
    pub(crate) fn get_or_insert_preflop<H, F>(
        &self,
        cache_idx: usize,
        compute_hash: H,
        make_key: F,
    ) -> NodeRef<'_>
    where
        H: FnOnce() -> u64,
        F: FnOnce() -> String,
    {
        let cached = self.pf_slot_cache[cache_idx].load(Ordering::Relaxed);
        if cached != u32::MAX {
            return NodeRef::Flat(cached as usize);
        }
        let node = self.get_or_insert(compute_hash(), make_key);
        if let NodeRef::Flat(slot_idx) = node {
            self.pf_slot_cache[cache_idx].store(slot_idx as u32, Ordering::Relaxed);
        }
        node
    }

    /** Looks up an existing infoset slot by `hash` or initializes it atomically. */
    #[inline(always)]
    pub fn get_or_insert<F>(&self, hash: u64, make_key: F) -> NodeRef<'_>
    where
        F: FnOnce() -> String,
    {
        let tag = non_zero_tag(hash);
        let mut idx = slot_index_mix(tag) & self.mask;

        for _ in 0..MAX_PROBE {
            let slot = &self.regret_slots[idx];
            let cur = slot.hash.load(Ordering::Relaxed);
            if cur == tag {
                return NodeRef::Flat(idx);
            }
            if cur == 0 {
                match slot
                    .hash
                    .compare_exchange(0, tag, Ordering::AcqRel, Ordering::Relaxed)
                {
                    Ok(_) => {
                        let key = make_key();
                        self.keys.insert(idx, (hash, key));
                        return NodeRef::Flat(idx);
                    }
                    Err(actual) if actual == tag => {
                        return NodeRef::Flat(idx);
                    }
                    Err(_) => {}
                }
            }
            idx = (idx + 1) & self.mask;
        }

        self.get_or_insert_overflow(hash, make_key)
    }

    #[cold]
    fn get_or_insert_overflow<F>(&self, hash: u64, make_key: F) -> NodeRef<'_>
    where
        F: FnOnce() -> String,
    {
        if let Some(entry) = self.overflow.get(&hash) {
            let ptr = std::ptr::from_ref::<InfosetNode>(&*entry.node);
            /* SAFETY: `self.overflow` is strictly append-only while `&self` is borrowed (entries
             * are never removed or overwritten), and `Box<InfosetNode>` pins the heap allocation
             * across `DashMap` bucket resizes; all subsequent mutations go through `AtomicI64`. */
            return NodeRef::Overflow(unsafe { &*ptr });
        }
        let entry = self.overflow.entry(hash).or_insert_with(|| InfosetEntry {
            key: make_key(),
            node: Box::new(InfosetNode::new(HOLDEM_NUM_ACTIONS)),
        });
        let ptr = std::ptr::from_ref::<InfosetNode>(&*entry.node);
        /* SAFETY: Same pinned `Box<InfosetNode>` + append-only + atomic interior invariant. */
        NodeRef::Overflow(unsafe { &*ptr })
    }

    /** Computes current regret-matched legal action probabilities and fills `out_raw_regrets`. */
    #[inline(always)]
    pub fn legal_strategy_and_regrets_buf(
        &self,
        node: &NodeRef<'_>,
        legal_actions: &[u8],
        out_probs: &mut [f64; HOLDEM_NUM_ACTIONS],
        out_raw_regrets: &mut [i64; HOLDEM_NUM_ACTIONS],
    ) {
        match *node {
            NodeRef::Flat(idx) => {
                let slot = &self.regret_slots[idx];
                let n = legal_actions.len();
                let mut total = 0.0f64;
                for i in 0..n {
                    let raw = slot.regret_sum[legal_actions[i] as usize].load(Ordering::Relaxed);
                    out_raw_regrets[i] = raw;
                    let r = raw.max(0) as f64;
                    out_probs[i] = r;
                    total += r;
                }
                if total > 0.0 {
                    let inv = 1.0 / total;
                    for item in out_probs.iter_mut().take(n) {
                        *item *= inv;
                    }
                } else {
                    let uniform = 1.0 / n as f64;
                    for item in out_probs.iter_mut().take(n) {
                        *item = uniform;
                    }
                }
            }
            NodeRef::Overflow(n_ref) => {
                n_ref.get_legal_strategy_buf(legal_actions, out_probs);
                for (i, &act) in legal_actions.iter().enumerate() {
                    out_raw_regrets[i] = n_ref.get_raw_regret(act as usize);
                }
            }
        }
    }

    /** Zero-division integer regret-matching opponent action sampler (56-bit fixed-point precision). */
    #[inline]
    pub(crate) fn sample_legal_action_fast(
        &self,
        node: &NodeRef<'_>,
        legal_actions: &[u8],
        rand_u64: u64,
    ) -> usize {
        let n = legal_actions.len();
        let mut pos = [0u64; HOLDEM_NUM_ACTIONS];
        let mut total = 0u128;
        match *node {
            NodeRef::Flat(idx) => {
                let slot = &self.regret_slots[idx];
                for i in 0..n {
                    let r = slot.regret_sum[legal_actions[i] as usize]
                        .load(Ordering::Relaxed)
                        .max(0) as u64;
                    pos[i] = r;
                    total += u128::from(r);
                }
            }
            NodeRef::Overflow(n_ref) => {
                for i in 0..n {
                    let r = n_ref.get_raw_regret(legal_actions[i] as usize).max(0) as u64;
                    pos[i] = r;
                    total += u128::from(r);
                }
            }
        }
        let r56 = u128::from(rand_u64 >> 8);
        if total == 0 {
            return ((r56 * (n as u128)) >> 56) as usize;
        }
        let target = (r56 * total) >> 56;
        let mut acc = 0u128;
        for (i, &r) in pos.iter().enumerate().take(n) {
            acc += u128::from(r);
            if target < acc {
                return i;
            }
        }
        n.saturating_sub(1)
    }

    /** Applies regret updates for all explored legal actions in `node`. */
    #[inline(always)]
    pub fn update_regrets_explored(
        &self,
        node: &NodeRef<'_>,
        actions: &[u8],
        explored: [bool; HOLDEM_NUM_ACTIONS],
        action_utils: &[f64; HOLDEM_NUM_ACTIONS],
        node_util: f64,
        is_dcfr: bool,
    ) {
        match *node {
            NodeRef::Flat(idx) => {
                let slot = &self.regret_slots[idx];
                if is_dcfr {
                    for (i, &act) in actions.iter().enumerate() {
                        if explored[i] {
                            let delta = ((action_utils[i] - node_util) * SCALE_F64) as i64;
                            if delta != 0 {
                                slot.regret_sum[act as usize].fetch_add(delta, Ordering::Relaxed);
                            }
                        }
                    }
                } else {
                    for (i, &act) in actions.iter().enumerate() {
                        if explored[i] {
                            let delta = ((action_utils[i] - node_util) * SCALE_F64) as i64;
                            let atom = &slot.regret_sum[act as usize];
                            let mut old = atom.load(Ordering::Relaxed);
                            loop {
                                let new = (old + delta).max(0);
                                match atom.compare_exchange_weak(
                                    old,
                                    new,
                                    Ordering::Relaxed,
                                    Ordering::Relaxed,
                                ) {
                                    Ok(_) => break,
                                    Err(actual) => old = actual,
                                }
                            }
                        }
                    }
                }
            }
            NodeRef::Overflow(n_ref) => {
                let mut regrets = [0.0f64; HOLDEM_NUM_ACTIONS];
                for (i, &act) in actions.iter().enumerate() {
                    if explored[i] {
                        regrets[act as usize] = action_utils[i] - node_util;
                    }
                }
                if is_dcfr {
                    n_ref.update_regrets_linear(&regrets);
                } else {
                    n_ref.update_regrets_cfr_plus(&regrets);
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn accumulate_legal_strategy(
        &self,
        node: &NodeRef<'_>,
        actions: &[u8],
        legal_probs: &[f64; HOLDEM_NUM_ACTIONS],
        weight: f64,
    ) {
        match *node {
            NodeRef::Flat(idx) => {
                let strat = &self.strat_slots[idx];
                let scale_w = weight * SCALE_F64;
                for (i, &act) in actions.iter().enumerate() {
                    let delta = (legal_probs[i] * scale_w) as i64;
                    if delta != 0 {
                        strat.strategy_sum[act as usize].fetch_add(delta, Ordering::Relaxed);
                    }
                }
            }
            NodeRef::Overflow(n_ref) => {
                let mut full = [0.0f64; HOLDEM_NUM_ACTIONS];
                for (i, &act) in actions.iter().enumerate() {
                    full[act as usize] = legal_probs[i];
                }
                n_ref.accumulate_strategy(&full, weight);
            }
        }
    }

    #[inline]
    pub(crate) fn add_regret_deltas(
        &self,
        slot_idx: usize,
        regret_delta: &[i64; HOLDEM_NUM_ACTIONS],
    ) {
        let r_slot = &self.regret_slots[slot_idx];
        for (a, &rd) in regret_delta.iter().enumerate() {
            if rd != 0 {
                r_slot.regret_sum[a].fetch_add(rd, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub(crate) fn add_strat_deltas(
        &self,
        slot_idx: usize,
        strat_delta: &[i64; HOLDEM_NUM_ACTIONS],
    ) {
        let s_slot = &self.strat_slots[slot_idx];
        for (a, &sd) in strat_delta.iter().enumerate() {
            if sd != 0 {
                s_slot.strategy_sum[a].fetch_add(sd, Ordering::Relaxed);
            }
        }
    }

    #[inline(always)]
    fn discount_slot_pair(
        r_slot: &RegretSlot,
        s_slot: &StratSlot,
        pos_disc: f64,
        neg_disc: f64,
        strat_disc: f64,
        do_strat: bool,
    ) {
        for a in 0..HOLDEM_NUM_ACTIONS {
            let r = r_slot.regret_sum[a].load(Ordering::Relaxed);
            if r != 0 {
                let disc = if r > 0 {
                    (r as f64 * pos_disc) as i64
                } else {
                    (r as f64 * neg_disc) as i64
                };
                r_slot.regret_sum[a].store(disc.max(REGRET_FLOOR_I64), Ordering::Relaxed);
            }
            if do_strat {
                let s = s_slot.strategy_sum[a].load(Ordering::Relaxed);
                if s != 0 {
                    let s_d = (s as f64 * strat_disc) as i64;
                    s_slot.strategy_sum[a].store(s_d.max(0), Ordering::Relaxed);
                }
            }
        }
    }

    pub(crate) fn discount_all(
        &self,
        pos_disc: f64,
        neg_disc: f64,
        strat_disc: f64,
        short_stacks_only: bool,
    ) {
        let do_strat = (strat_disc - 1.0).abs() > 1e-9;
        if short_stacks_only {
            self.regret_slots
                .par_chunks(DISCOUNT_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, r_chunk)| {
                    let base = chunk_idx * DISCOUNT_CHUNK;
                    for (offset, r_slot) in r_chunk.iter().enumerate() {
                        if r_slot.hash.load(Ordering::Relaxed) == 0 {
                            continue;
                        }
                        let idx = base + offset;
                        let is_short = self
                            .keys
                            .get(&idx)
                            .is_some_and(|e| !strip_stack_prefix(&e.value().1).0.is_empty());
                        if is_short {
                            Self::discount_slot_pair(
                                r_slot,
                                &self.strat_slots[idx],
                                pos_disc,
                                neg_disc,
                                strat_disc,
                                do_strat,
                            );
                        }
                    }
                });
        } else {
            self.regret_slots
                .par_chunks(DISCOUNT_CHUNK)
                .zip(self.strat_slots.par_chunks(DISCOUNT_CHUNK))
                .for_each(|(r_chunk, s_chunk)| {
                    for (r_slot, s_slot) in r_chunk.iter().zip(s_chunk.iter()) {
                        if r_slot.hash.load(Ordering::Relaxed) == 0 {
                            continue;
                        }
                        Self::discount_slot_pair(
                            r_slot, s_slot, pos_disc, neg_disc, strat_disc, do_strat,
                        );
                    }
                });
        }

        if !self.overflow.is_empty() {
            self.overflow.iter().par_bridge().for_each(|entry| {
                if short_stacks_only && strip_stack_prefix(&entry.value().key).0.is_empty() {
                    return;
                }
                entry.value().node.discount(pos_disc, neg_disc, strat_disc);
            });
        }
    }

    pub(crate) fn insert_raw_state(
        &mut self,
        hash: u64,
        key: String,
        regrets: &[i64; HOLDEM_NUM_ACTIONS],
        strategies: &[i64; HOLDEM_NUM_ACTIONS],
    ) {
        let tag = non_zero_tag(hash);
        let mut idx = slot_index_mix(tag) & self.mask;

        for _ in 0..MAX_PROBE {
            let slot = &self.regret_slots[idx];
            let cur = slot.hash.load(Ordering::Acquire);
            if cur == tag {
                for a in 0..HOLDEM_NUM_ACTIONS {
                    slot.regret_sum[a].store(regrets[a], Ordering::Relaxed);
                    self.strat_slots[idx].strategy_sum[a].store(strategies[a], Ordering::Relaxed);
                }
                self.keys.insert(idx, (hash, key));
                return;
            }
            if cur == 0 {
                for a in 0..HOLDEM_NUM_ACTIONS {
                    slot.regret_sum[a].store(regrets[a], Ordering::Relaxed);
                    self.strat_slots[idx].strategy_sum[a].store(strategies[a], Ordering::Relaxed);
                }
                slot.hash.store(tag, Ordering::Release);
                self.keys.insert(idx, (hash, key));
                return;
            }
            idx = (idx + 1) & self.mask;
        }

        let mut entry = self.overflow.entry(hash).or_insert_with(|| InfosetEntry {
            key: key.clone(),
            node: Box::new(InfosetNode::new(HOLDEM_NUM_ACTIONS)),
        });
        entry.key = key;
        entry.node.set_raw_state(regrets, strategies);
    }

    pub(crate) fn insert_warm_probs(&mut self, hash: u64, key: String, probs: &[f64]) {
        let mut r = [0i64; HOLDEM_NUM_ACTIONS];
        let mut s = [0i64; HOLDEM_NUM_ACTIONS];
        for (i, &p) in probs.iter().take(HOLDEM_NUM_ACTIONS).enumerate() {
            r[i] = ((p * 200.0) * SCALE_F64) as i64;
            s[i] = ((p * 100.0) * SCALE_F64) as i64;
        }
        self.insert_raw_state(hash, key, &r, &s);
    }

    pub(crate) fn for_each_average<F>(&self, mut visit: F)
    where
        F: FnMut(&str, [f64; HOLDEM_NUM_ACTIONS]),
    {
        self.for_each_average_with_hash(|_, key, avg| visit(key, avg));
    }

    pub(crate) fn for_each_average_with_hash<F>(&self, mut visit: F)
    where
        F: FnMut(u64, &str, [f64; HOLDEM_NUM_ACTIONS]),
    {
        for entry in &self.keys {
            let idx = *entry.key();
            let (orig_hash, ref key_str) = *entry.value();
            let strat_slot = &self.strat_slots[idx];
            let mut sums = [0.0f64; HOLDEM_NUM_ACTIONS];
            let mut total = 0.0f64;
            for (a, item) in sums.iter_mut().enumerate() {
                let val = (strat_slot.strategy_sum[a].load(Ordering::Relaxed) as f64 / SCALE_F64)
                    .max(0.0);
                *item = val;
                total += val;
            }
            if total > 0.0 {
                let inv = 1.0 / total;
                for item in &mut sums {
                    *item *= inv;
                }
            } else {
                /* Fall back to positive regret-matching when strategy_sum is zero (e.g. delayed burn-in/RBP) */
                let regret_slot = &self.regret_slots[idx];
                let mut reg_total = 0.0f64;
                for (a, item) in sums.iter_mut().enumerate() {
                    let r = (regret_slot.regret_sum[a].load(Ordering::Relaxed) as f64).max(0.0);
                    *item = r;
                    reg_total += r;
                }
                if reg_total > 0.0 {
                    let inv = 1.0 / reg_total;
                    for item in &mut sums {
                        *item *= inv;
                    }
                } else {
                    let u = 1.0 / HOLDEM_NUM_ACTIONS as f64;
                    sums = [u; HOLDEM_NUM_ACTIONS];
                }
            }
            visit(orig_hash, key_str, sums);
        }

        for entry in &self.overflow {
            let avg_vec = entry.value().node.get_average_strategy();
            let mut arr = [0.0f64; HOLDEM_NUM_ACTIONS];
            for (a, &v) in avg_vec.iter().take(HOLDEM_NUM_ACTIONS).enumerate() {
                arr[a] = v;
            }
            visit(*entry.key(), &entry.value().key, arr);
        }
    }

    pub(crate) fn try_for_each_raw_entry<E, F>(&self, mut visit: F) -> Result<usize, E>
    where
        F: FnMut(
            u64,
            &str,
            &[i64; HOLDEM_NUM_ACTIONS],
            &[i64; HOLDEM_NUM_ACTIONS],
        ) -> Result<(), E>,
    {
        let mut count = 0usize;
        for entry in &self.keys {
            let idx = *entry.key();
            let (orig_hash, ref key_str) = *entry.value();
            let mut r = [0i64; HOLDEM_NUM_ACTIONS];
            let mut s = [0i64; HOLDEM_NUM_ACTIONS];
            for a in 0..HOLDEM_NUM_ACTIONS {
                r[a] = self.regret_slots[idx].regret_sum[a].load(Ordering::Relaxed);
                s[a] = self.strat_slots[idx].strategy_sum[a].load(Ordering::Relaxed);
            }
            visit(orig_hash, key_str, &r, &s)?;
            count += 1;
        }
        for entry in &self.overflow {
            let (r, s) = entry.value().node.get_raw_state();
            visit(*entry.key(), &entry.value().key, &r, &s)?;
            count += 1;
        }
        Ok(count)
    }
}
