/*! Parallel External Sampling MCCFR Solver for 52-Card Texas Hold'em with Card Abstraction. */

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use crate::{
    cfr::{
        flat_table::{FlatInfosetTable, NodeRef},
        node::SCALE_F64,
        train_state::{EpisodeCtx, deal_9_cards},
    },
    game::config::{
        BIG_BLIND, CALL_CHECK, FOLD, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN, STACK_SIZE,
    },
};

pub use crate::cfr::train_state::{StepResult, TrainState};
pub use crate::game::config::HOLDEM_NUM_ACTIONS;

const PARALLEL_CHUNK_ITERS: u64 = 2048;
const RBP_POT_REGRET_MULT_SCALED: i64 = (SCALE_F64 * 3.5) as i64;
const HOT_BATCH_FLUSH_INTERVAL: u64 = 256;
const REGRET_BATCH_SLOTS: usize = 1024;
const STRAT_BATCH_SLOTS: usize = 512;

#[derive(Clone, Copy)]
struct TraversalParams {
    updating_player: usize,
    weight: f64,
    allow_prune: bool,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct DeltaLine {
    slot_idx: u32,
    _pad: u32,
    delta: [i64; HOLDEM_NUM_ACTIONS],
}

const _: () = assert!(std::mem::size_of::<DeltaLine>() == 64);

struct SlotDeltaCache<const SLOTS: usize> {
    lines: Box<[DeltaLine]>,
    dirty: Vec<u16>,
}

impl<const SLOTS: usize> SlotDeltaCache<SLOTS> {
    fn new() -> Self {
        assert!(SLOTS.is_power_of_two() && SLOTS <= usize::from(u16::MAX) + 1);
        let empty = DeltaLine {
            slot_idx: u32::MAX,
            _pad: 0,
            delta: [0; HOLDEM_NUM_ACTIONS],
        };
        Self {
            lines: vec![empty; SLOTS].into_boxed_slice(),
            dirty: Vec::with_capacity(SLOTS.min(1024)),
        }
    }

    #[cold]
    #[inline(never)]
    fn evict_slot<F>(line: &mut DeltaLine, slot_u32: u32, ci: usize, dirty: &mut Vec<u16>, evict: F)
    where
        F: FnOnce(usize, &[i64; HOLDEM_NUM_ACTIONS]),
    {
        if line.slot_idx != u32::MAX {
            evict(line.slot_idx as usize, &line.delta);
            line.delta = [0; HOLDEM_NUM_ACTIONS];
        } else {
            dirty.push(ci as u16);
        }
        line.slot_idx = slot_u32;
    }

    #[inline]
    fn acquire_line<F>(&mut self, slot_idx: usize, evict: F) -> &mut [i64; HOLDEM_NUM_ACTIONS]
    where
        F: FnOnce(usize, &[i64; HOLDEM_NUM_ACTIONS]),
    {
        let slot_u32 = slot_idx as u32;
        let ci = slot_idx & (SLOTS - 1);
        let line = &mut self.lines[ci];
        if line.slot_idx != slot_u32 {
            Self::evict_slot(line, slot_u32, ci, &mut self.dirty, evict);
        }
        &mut line.delta
    }

    #[inline]
    fn flush<F>(&mut self, mut apply: F)
    where
        F: FnMut(usize, &[i64; HOLDEM_NUM_ACTIONS]),
    {
        for &ci in &self.dirty {
            let line = &mut self.lines[ci as usize];
            apply(line.slot_idx as usize, &line.delta);
            line.slot_idx = u32::MAX;
            line.delta = [0; HOLDEM_NUM_ACTIONS];
        }
        self.dirty.clear();
    }
}

/** Thread-local L2-resident direct-mapped delta cache eliminating per-node atomic contention on hot slots. */
struct HotBatchBuffer {
    regret: SlotDeltaCache<REGRET_BATCH_SLOTS>,
    strat: SlotDeltaCache<STRAT_BATCH_SLOTS>,
}

impl HotBatchBuffer {
    fn new() -> Self {
        Self {
            regret: SlotDeltaCache::new(),
            strat: SlotDeltaCache::new(),
        }
    }

    #[inline]
    fn record_regret(
        &mut self,
        slot_idx: usize,
        actions: &[u8],
        explored: [bool; HOLDEM_NUM_ACTIONS],
        action_utils: &[f64; HOLDEM_NUM_ACTIONS],
        node_util: f64,
        table: &FlatInfosetTable,
    ) {
        let delta_row = self.regret.acquire_line(slot_idx, |evict_idx, d| {
            table.add_regret_deltas(evict_idx, d)
        });
        for (i, &act) in actions.iter().enumerate() {
            if explored[i] {
                let delta = ((action_utils[i] - node_util) * SCALE_F64) as i64;
                delta_row[act as usize] += delta;
            }
        }
    }

    #[inline]
    fn record_strategy(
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
        self.regret
            .flush(|slot, delta| table.add_regret_deltas(slot, delta));
        self.strat
            .flush(|slot, delta| table.add_strat_deltas(slot, delta));
    }
}

pub struct HoldemMCCFRSolver {
    pub(super) table: Arc<FlatInfosetTable>,
    pub rich_history: bool,
    pub pruning: bool,
    pub dcfr: bool,
    pub dcfr_neg_floor: f64,
    pub strategy_delay_frac: f64,
    pub strat_interval: u64,
    pub stack_size: i32,
    pub multi_stack: bool,
    pub short_stacks_only: bool,
    pub board_texture: bool,
    pub extended_abstraction: bool,
    pub global_iterations: AtomicU64,
}

#[derive(Clone, Copy)]
struct IterWeightSchedule {
    is_dcfr: bool,
    warmup: u64,
    train_iters_after_warmup: f64,
    strategy_delay_end: u64,
    strat_interval: u64,
}

struct TrainProgressStats {
    done: u64,
    iterations: u64,
    width: usize,
    batch_count: u64,
    train_start: std::time::Instant,
    batch_start: std::time::Instant,
}

fn format_duration_secs(s: f64) -> String {
    let secs = s as u64;
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m{:02}s", secs / 60, secs % 60)
    } else {
        format!("{}h{:02}m", secs / 3600, (secs % 3600) / 60)
    }
}

impl Default for HoldemMCCFRSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl HoldemMCCFRSolver {
    pub fn new() -> Self {
        Self::with_config(false, true, true)
    }

    pub fn with_config(rich_history: bool, pruning: bool, dcfr: bool) -> Self {
        Self::with_options(rich_history, pruning, dcfr, 4_194_304, 4096)
    }

    pub fn with_options(
        rich_history: bool,
        pruning: bool,
        dcfr: bool,
        capacity: usize,
        shard_amount: usize,
    ) -> Self {
        HoldemMCCFRSolver {
            table: Arc::new(FlatInfosetTable::new(capacity, shard_amount)),
            rich_history,
            pruning,
            dcfr,
            dcfr_neg_floor: 0.0,
            strategy_delay_frac: 0.0,
            strat_interval: 1,
            stack_size: STACK_SIZE,
            multi_stack: false,
            short_stacks_only: false,
            board_texture: false,
            extended_abstraction: false,
            global_iterations: AtomicU64::new(0),
        }
    }

    pub fn with_dcfr_neg_floor(mut self, floor: f64) -> Self {
        self.dcfr_neg_floor = floor.clamp(0.0, 1.0);
        self
    }

    /** Delays strategy-sum accumulation for the initial fraction (`0.0..=0.5`) of total iterations. */
    pub fn with_strategy_delay_frac(mut self, frac: f64) -> Self {
        self.strategy_delay_frac = if frac.is_finite() {
            frac.clamp(0.0, 0.5)
        } else {
            0.0
        };
        self
    }

    /** Sets Pluribus-style strategy-sum subsampling interval `1..=64` (default `1` = every iteration). */
    pub fn with_strat_interval(mut self, interval: u64) -> Self {
        self.strat_interval = interval.clamp(1, 64);
        self
    }

    /** Returns true when `deal_pair_idx` should accumulate opponent `strategy_sum` under `strat_interval`. */
    #[inline(always)]
    pub fn should_accumulate_strategy(deal_pair_idx: u64, strat_interval: u64) -> bool {
        if strat_interval <= 1 {
            return true;
        }
        let x = deal_pair_idx.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (x ^ (x >> 33)).is_multiple_of(strat_interval)
    }

    pub fn with_stack_size(mut self, stack_size: i32) -> Self {
        self.stack_size = stack_size.max(BIG_BLIND * 2);
        self
    }

    pub fn with_multi_stack(mut self, multi_stack: bool) -> Self {
        self.multi_stack = multi_stack;
        self
    }

    pub fn with_short_stacks_only(mut self, short_stacks_only: bool) -> Self {
        self.short_stacks_only = short_stacks_only;
        self
    }

    pub fn with_board_texture(mut self, board_texture: bool) -> Self {
        self.board_texture = board_texture;
        self
    }

    pub fn with_extended_abstraction(mut self, extended_abstraction: bool) -> Self {
        self.extended_abstraction = extended_abstraction;
        if extended_abstraction {
            self.multi_stack = true;
            self.board_texture = true;
        }
        self
    }

    pub fn num_infosets(&self) -> usize {
        self.table.len()
    }

    /** Run iterations of parallel Bucketed External Sampling MCCFR */
    pub fn train(&self, iterations: u64, threads: usize, log_every: u64) {
        self.train_with_checkpoint(iterations, threads, log_every, 0, |_, _| {});
    }

    /** Run iterations of parallel Bucketed External Sampling MCCFR with optional checkpointing */
    pub fn train_with_checkpoint<F>(
        &self,
        iterations: u64,
        threads: usize,
        log_every: u64,
        checkpoint_every: u64,
        mut on_checkpoint: F,
    ) where
        F: FnMut(u64, &HoldemMCCFRSolver),
    {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(8 * 1024 * 1024)
            .build_global()
            .unwrap_or(());

        let is_dcfr = self.dcfr;
        let repair_short_only =
            self.short_stacks_only || std::env::var("LIL_REPAIR_SHORT_STACKS").is_ok();
        let base_iters = self.global_iterations.load(AtomicOrdering::Relaxed);
        let total_target = base_iters + iterations;
        let dcfr_epoch = (total_target / 20).clamp(50_000, 10_000_000);
        let chunk_size = match (log_every, checkpoint_every) {
            (0, 0) => iterations.min(dcfr_epoch),
            (0, c) => c.min(dcfr_epoch),
            (l, 0) => l.min(dcfr_epoch),
            (l, c) => l.min(c).min(dcfr_epoch),
        }
        .max(1);
        let width = iterations.to_string().len();
        let mut done = 0u64;
        let mut last_checkpoint = 0u64;
        let mut last_log = 0u64;
        let mut last_discount_epoch = base_iters / dcfr_epoch;
        let train_start = std::time::Instant::now();
        let warmup = (total_target / 20).clamp(1_000, 500_000);
        let schedule = IterWeightSchedule {
            is_dcfr,
            warmup,
            train_iters_after_warmup: (total_target.saturating_sub(warmup).max(1)) as f64,
            strategy_delay_end: ((total_target as f64) * self.strategy_delay_frac).round() as u64,
            strat_interval: self.strat_interval.clamp(1, 64),
        };
        let run_seed_base = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0xcafe_babe_dead_beef, |d| d.as_nanos() as u64);

        while done < iterations {
            let batch_end = (done + chunk_size).min(iterations);
            let batch_count = batch_end - done;
            let num_subchunks = batch_count.div_ceil(PARALLEL_CHUNK_ITERS);
            let batch_start = std::time::Instant::now();

            (0..num_subchunks).into_par_iter().for_each_init(
                HotBatchBuffer::new,
                |hot_batch, sub_idx| {
                    let rel_start = sub_idx * PARALLEL_CHUNK_ITERS;
                    let rel_end = (rel_start + PARALLEL_CHUNK_ITERS).min(batch_count);
                    let start_global = base_iters + done + rel_start;
                    let end_global = base_iters + done + rel_end;
                    let rng_seed = run_seed_base
                        ^ start_global.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ sub_idx.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    let mut rng = SmallRng::seed_from_u64(rng_seed);
                    let mut local_eps = 0u64;

                    let mut g_idx = start_global;
                    while g_idx < end_global {
                        let deal_pair_idx = g_idx / 2;
                        let ep_stack = self.select_episode_stack(deal_pair_idx, repair_short_only);
                        let (hole, runout) = deal_9_cards(&mut rng);
                        let ep = EpisodeCtx::new_with_mode(
                            hole,
                            runout,
                            ep_stack,
                            self.extended_abstraction,
                        );
                        let root = TrainState::new_hand(ep.stack_size);
                        let accum_strat = Self::should_accumulate_strategy(
                            deal_pair_idx,
                            schedule.strat_interval,
                        );

                        if (g_idx & 1) == 0 && g_idx + 1 < end_global {
                            for p in 0..2usize {
                                self.run_traversal_step(
                                    &root,
                                    &ep,
                                    (p, g_idx + p as u64, accum_strat),
                                    schedule,
                                    hot_batch,
                                    &mut rng,
                                );
                            }
                            g_idx += 2;
                            local_eps += 2;
                        } else {
                            let p = (g_idx & 1) as usize;
                            self.run_traversal_step(
                                &root,
                                &ep,
                                (p, g_idx, accum_strat),
                                schedule,
                                hot_batch,
                                &mut rng,
                            );
                            g_idx += 1;
                            local_eps += 1;
                        }
                        if is_dcfr && (local_eps & (HOT_BATCH_FLUSH_INTERVAL - 1)) == 0 {
                            hot_batch.flush(&self.table);
                        }
                    }
                    if is_dcfr {
                        hot_batch.flush(&self.table);
                    }
                },
            );

            done = batch_end;
            let cur_global = base_iters + done;
            self.global_iterations
                .store(cur_global, AtomicOrdering::Relaxed);

            let cur_epoch = cur_global / dcfr_epoch;
            let should_discount = cur_epoch > last_discount_epoch
                || (base_iters == 0 && done == iterations && last_discount_epoch == 0);
            if is_dcfr && should_discount {
                last_discount_epoch = cur_epoch.max(1);
                self.apply_dcfr_epoch_discount(last_discount_epoch, repair_short_only);
            }

            if log_every > 0 && (done - last_log >= log_every || done == iterations) {
                last_log = done;
                self.log_training_progress(&TrainProgressStats {
                    done,
                    iterations,
                    width,
                    batch_count,
                    train_start,
                    batch_start,
                });
            }

            if checkpoint_every > 0
                && done < iterations
                && (done - last_checkpoint >= checkpoint_every)
            {
                last_checkpoint = done;
                on_checkpoint(done, self);
            }
        }
    }

    #[inline(always)]
    fn select_episode_stack(&self, deal_pair_idx: u64, repair_short_only: bool) -> i32 {
        if self.extended_abstraction {
            if repair_short_only {
                match deal_pair_idx % 3 {
                    0 => BIG_BLIND * 15,
                    1 => BIG_BLIND * 25,
                    _ => BIG_BLIND * 45,
                }
            } else {
                match deal_pair_idx % 20 {
                    0..=2 => BIG_BLIND * 15,
                    3..=6 => BIG_BLIND * 25,
                    7..=11 => BIG_BLIND * 45,
                    _ => STACK_SIZE,
                }
            }
        } else if repair_short_only {
            match deal_pair_idx % 2 {
                0 => BIG_BLIND * 15,
                _ => BIG_BLIND * 30,
            }
        } else if self.multi_stack {
            match deal_pair_idx % 4 {
                0 => BIG_BLIND * 15,
                1 => BIG_BLIND * 30,
                _ => STACK_SIZE,
            }
        } else {
            self.stack_size
        }
    }

    #[inline(always)]
    fn run_traversal_step(
        &self,
        root: &TrainState,
        ep: &EpisodeCtx,
        step: (usize, u64, bool),
        schedule: IterWeightSchedule,
        hot_batch: &mut HotBatchBuffer,
        rng: &mut SmallRng,
    ) {
        let (updating_player, global_idx, accum_strat) = step;
        let base_w = Self::iter_weight(
            schedule.is_dcfr,
            global_idx,
            schedule.warmup,
            schedule.train_iters_after_warmup,
            schedule.strategy_delay_end,
        );
        let weight = if accum_strat && base_w > 0.0 {
            base_w * (schedule.strat_interval as f64)
        } else {
            0.0
        };
        let allow_prune =
            self.pruning && global_idx >= schedule.warmup && rng.random::<f64>() < 0.95;
        let params = TraversalParams {
            updating_player,
            weight,
            allow_prune,
        };
        self.traverse_fast(root, ep, params, hot_batch, rng);
    }

    fn apply_dcfr_epoch_discount(&self, epoch: u64, repair_short_only: bool) {
        let ep_f = epoch as f64;
        let e_alpha = ep_f.powf(1.5);
        let pos_disc = e_alpha / (e_alpha + 1.0);
        let neg_disc = (ep_f / (ep_f + 1.0)).max(self.dcfr_neg_floor);
        let strat_disc = (ep_f / (ep_f + 1.0)).powi(2);
        self.table
            .discount_all(pos_disc, neg_disc, strat_disc, repair_short_only);
    }

    fn log_training_progress(&self, stats: &TrainProgressStats) {
        let elapsed = stats.train_start.elapsed().as_secs_f64();
        let batch_secs = stats.batch_start.elapsed().as_secs_f64().max(1e-9);
        let iter_per_s = stats.batch_count as f64 / batch_secs;
        let remaining = stats.iterations - stats.done;
        let eta_secs = remaining as f64 / iter_per_s;
        let pct = stats.done as f64 / stats.iterations as f64 * 100.0;
        let width = stats.width;
        let done = stats.done;
        let iterations = stats.iterations;
        eprintln!(
            "  [{done:>width$}/{iterations} | {pct:5.1}%]  infosets={:>7}  speed={:.0}k/s  elapsed={}  eta={}",
            self.table.len(),
            iter_per_s / 1000.0,
            format_duration_secs(elapsed),
            format_duration_secs(eta_secs),
        );
    }

    /** Computes the strategy-accumulation weight for iteration `global_idx`. */
    #[inline(always)]
    pub fn iter_weight(
        is_dcfr: bool,
        global_idx: u64,
        warmup: u64,
        after_warmup: f64,
        strategy_delay_end: u64,
    ) -> f64 {
        if global_idx < strategy_delay_end {
            0.0
        } else if is_dcfr {
            1.0
        } else if global_idx < warmup {
            (global_idx + 1) as f64 / (warmup as f64 * 100.0)
        } else {
            (global_idx - warmup + 1) as f64 / after_warmup
        }
    }

    #[inline(always)]
    fn eval_step(
        &self,
        step_res: StepResult,
        ep: &EpisodeCtx,
        params: TraversalParams,
        hot_batch: &mut HotBatchBuffer,
        rng: &mut SmallRng,
    ) -> f64 {
        match step_res {
            StepResult::Continue(child) => self.traverse_fast(&child, ep, params, hot_batch, rng),
            StepResult::FoldWin {
                loser_contrib,
                loser,
            } => {
                let c = loser_contrib as f64;
                if params.updating_player == loser {
                    -c
                } else {
                    c
                }
            }
            StepResult::Showdown { contributions } => {
                let outcome = ep.showdown_outcome();
                let pot = contributions[0] + contributions[1];
                if outcome > 0 {
                    if params.updating_player == 0 {
                        (pot - contributions[0]) as f64
                    } else {
                        -(contributions[1] as f64)
                    }
                } else if outcome < 0 {
                    if params.updating_player == 0 {
                        -(contributions[0] as f64)
                    } else {
                        (pot - contributions[1]) as f64
                    }
                } else {
                    0.0
                }
            }
        }
    }

    fn traverse_fast(
        &self,
        state: &TrainState,
        ep: &EpisodeCtx,
        params: TraversalParams,
        hot_batch: &mut HotBatchBuffer,
        rng: &mut SmallRng,
    ) -> f64 {
        let mut actions = [0u8; HOLDEM_NUM_ACTIONS];
        let n = state.legal_actions_buf(ep.stack_size, &mut actions);
        if n == 0 {
            return 0.0;
        }

        let curr_player = state.current_player as usize;
        let bucket = ep.get_bucket(state.round, curr_player);
        let tex_char = if self.board_texture && state.round == ROUND_FLOP {
            Some(ep.get_flop_texture())
        } else if self.extended_abstraction && state.round == ROUND_TURN {
            Some(ep.get_turn_texture())
        } else {
            None
        };

        let rich_hist = self.rich_history;
        let node = if let Some(pf_cache_idx) = state.preflop_cache_idx(bucket, ep.stack_tag) {
            self.table.get_or_insert_preflop(
                pf_cache_idx,
                || state.infoset_hash_tagged(bucket, None, ep.stack_tag),
                || {
                    state.format_infoset_key_tagged(
                        ep.pf_name[curr_player],
                        bucket,
                        None,
                        ep.stack_tag,
                        rich_hist,
                    )
                },
            )
        } else {
            let hash = state.infoset_hash_tagged(bucket, tex_char, ep.stack_tag);
            self.table.get_or_insert(hash, || {
                state.format_infoset_key_tagged(
                    ep.pf_name[curr_player],
                    bucket,
                    tex_char,
                    ep.stack_tag,
                    rich_hist,
                )
            })
        };

        if curr_player != params.updating_player && params.weight == 0.0 {
            let chosen_idx =
                self.table
                    .sample_legal_action_fast(&node, &actions[..n], rng.random::<u64>());
            let chosen_act = actions[chosen_idx];
            let step_res = state.step(chosen_act, ep.stack_size, ep.is_wet_flop, rich_hist);
            return self.eval_step(step_res, ep, params, hot_batch, rng);
        }

        let mut legal_probs = [0.0f64; HOLDEM_NUM_ACTIONS];
        let mut raw_regrets = [0i64; HOLDEM_NUM_ACTIONS];
        self.table.legal_strategy_and_regrets_buf(
            &node,
            &actions[..n],
            &mut legal_probs,
            &mut raw_regrets,
        );

        let hot_batchable = self.dcfr && state.round == ROUND_PREFLOP;

        if curr_player == params.updating_player {
            let mut action_utils = [0.0f64; HOLDEM_NUM_ACTIONS];
            let mut node_util = 0.0f64;
            let mut explored = [true; HOLDEM_NUM_ACTIONS];

            let pot_scaled = i64::from(state.contributions[0] + state.contributions[1])
                * RBP_POT_REGRET_MULT_SCALED;
            let r_thresh_scaled = -pot_scaled.max(ep.stack_floor_scaled);
            let opp_all_in = state.contributions[1 - curr_player] >= ep.stack_size;
            let can_prune_node = params.allow_prune && self.dcfr && state.round < ROUND_RIVER;

            for i in 0..n {
                let act = actions[i];
                if can_prune_node
                    && act != FOLD
                    && legal_probs[i] < 0.005
                    && raw_regrets[i] < r_thresh_scaled
                    && !(act == CALL_CHECK && opp_all_in)
                {
                    explored[i] = false;
                    continue;
                }

                let step_res = state.step(act, ep.stack_size, ep.is_wet_flop, rich_hist);
                let u = self.eval_step(step_res, ep, params, hot_batch, rng);
                action_utils[i] = u;
                node_util += legal_probs[i] * u;
            }

            if hot_batchable && let NodeRef::Flat(slot_idx) = node {
                hot_batch.record_regret(
                    slot_idx,
                    &actions[..n],
                    explored,
                    &action_utils,
                    node_util,
                    &self.table,
                );
            } else {
                self.table.update_regrets_explored(
                    &node,
                    &actions[..n],
                    explored,
                    &action_utils,
                    node_util,
                    self.dcfr,
                );
            }
            node_util
        } else {
            let chosen_idx = sample_action_buf(&legal_probs[..n], rng);
            let chosen_act = actions[chosen_idx];

            if params.weight > 0.0 {
                if hot_batchable && let NodeRef::Flat(slot_idx) = node {
                    hot_batch.record_strategy(
                        slot_idx,
                        &actions[..n],
                        &legal_probs,
                        params.weight,
                        &self.table,
                    );
                } else {
                    self.table.accumulate_legal_strategy(
                        &node,
                        &actions[..n],
                        &legal_probs,
                        params.weight,
                    );
                }
            }

            let step_res = state.step(chosen_act, ep.stack_size, ep.is_wet_flop, rich_hist);
            self.eval_step(step_res, ep, params, hot_batch, rng)
        }
    }
}

#[inline(always)]
pub(crate) fn sample_action_buf(probs: &[f64], rng: &mut SmallRng) -> usize {
    let r: f64 = rng.random();
    let mut cumulative = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cumulative += p;
        if r < cumulative {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}
