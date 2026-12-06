/*! Parallel External Sampling MCCFR Solver for 52-Card Texas Hold'em with Card Abstraction. */

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use crate::{
    cfr::{
        flat_table::{FastU64BuildHasher, FlatInfosetTable, NodeRef},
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

#[derive(Clone, Copy)]
struct TraversalParams {
    updating_player: usize,
    weight: f64,
    allow_prune: bool,
}

const PREFLOP_BATCH_FLUSH_INTERVAL: u64 = 64;

/** Thread-local preflop delta accumulator reducing shared atomic cache-line bouncing under high thread counts. */
struct PreflopBatchBuffer {
    entries: std::collections::HashMap<
        u64,
        ([i64; HOLDEM_NUM_ACTIONS], [i64; HOLDEM_NUM_ACTIONS]),
        FastU64BuildHasher,
    >,
}

impl PreflopBatchBuffer {
    fn with_capacity(cap: usize) -> Self {
        Self {
            entries: std::collections::HashMap::with_capacity_and_hasher(
                cap,
                FastU64BuildHasher::default(),
            ),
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
    ) {
        let entry = self
            .entries
            .entry(slot_idx as u64)
            .or_insert(([0; HOLDEM_NUM_ACTIONS], [0; HOLDEM_NUM_ACTIONS]));
        for (i, &act) in actions.iter().enumerate() {
            if explored[i] {
                let delta = ((action_utils[i] - node_util) * SCALE_F64) as i64;
                entry.0[act as usize] += delta;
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
    ) {
        let entry = self
            .entries
            .entry(slot_idx as u64)
            .or_insert(([0; HOLDEM_NUM_ACTIONS], [0; HOLDEM_NUM_ACTIONS]));
        let scale_w = weight * SCALE_F64;
        for (i, &act) in actions.iter().enumerate() {
            let delta = (legal_probs[i] * scale_w) as i64;
            entry.1[act as usize] += delta;
        }
    }

    #[inline]
    fn flush(&mut self, table: &FlatInfosetTable) {
        for (slot, (r_delta, s_delta)) in self.entries.drain() {
            table.add_batched_deltas(slot as usize, &r_delta, &s_delta);
        }
    }
}

pub struct HoldemMCCFRSolver {
    pub(super) table: Arc<FlatInfosetTable>,
    pub rich_history: bool,
    pub pruning: bool,
    pub dcfr: bool,
    pub dcfr_neg_floor: f64,
    pub strategy_delay_frac: f64,
    pub stack_size: i32,
    pub multi_stack: bool,
    pub short_stacks_only: bool,
    pub board_texture: bool,
    pub extended_abstraction: bool,
    pub global_iterations: AtomicU64,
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
        let train_iters_after_warmup = (total_target.saturating_sub(warmup).max(1)) as f64;
        let strategy_delay_end = ((total_target as f64) * self.strategy_delay_frac).round() as u64;
        let run_seed_base = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0xcafe_babe_dead_beef, |d| d.as_nanos() as u64);

        while done < iterations {
            let batch_end = (done + chunk_size).min(iterations);
            let batch_count = batch_end - done;
            let num_subchunks = batch_count.div_ceil(PARALLEL_CHUNK_ITERS);
            let batch_start = std::time::Instant::now();

            (0..num_subchunks).into_par_iter().for_each(|sub_idx| {
                let rel_start = sub_idx * PARALLEL_CHUNK_ITERS;
                let rel_end = (rel_start + PARALLEL_CHUNK_ITERS).min(batch_count);
                let start_global = base_iters + done + rel_start;
                let end_global = base_iters + done + rel_end;
                let rng_seed = run_seed_base
                    ^ start_global.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ sub_idx.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                let mut rng = SmallRng::seed_from_u64(rng_seed);
                let mut pf_batch = PreflopBatchBuffer::with_capacity(256);
                let mut local_eps = 0u64;

                let mut g_idx = start_global;
                while g_idx < end_global {
                    let deal_pair_idx = g_idx / 2;
                    let ep_stack = if self.extended_abstraction {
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
                    };

                    let (hole, runout) = deal_9_cards(&mut rng);
                    let ep = EpisodeCtx::new_with_mode(
                        hole,
                        runout,
                        ep_stack,
                        self.extended_abstraction,
                    );
                    let root = TrainState::new_hand(ep.stack_size);

                    if (g_idx & 1) == 0 && g_idx + 1 < end_global {
                        for p in 0..2usize {
                            let cur_g = g_idx + p as u64;
                            let weight = Self::iter_weight(
                                is_dcfr,
                                cur_g,
                                warmup,
                                train_iters_after_warmup,
                                strategy_delay_end,
                            );
                            let allow_prune =
                                self.pruning && cur_g >= warmup && rng.random::<f64>() < 0.95;
                            let params = TraversalParams {
                                updating_player: p,
                                weight,
                                allow_prune,
                            };
                            self.traverse_fast(&root, &ep, params, &mut pf_batch, &mut rng);
                        }
                        g_idx += 2;
                        local_eps += 2;
                    } else {
                        let p = (g_idx & 1) as usize;
                        let weight = Self::iter_weight(
                            is_dcfr,
                            g_idx,
                            warmup,
                            train_iters_after_warmup,
                            strategy_delay_end,
                        );
                        let allow_prune =
                            self.pruning && g_idx >= warmup && rng.random::<f64>() < 0.95;
                        let params = TraversalParams {
                            updating_player: p,
                            weight,
                            allow_prune,
                        };
                        self.traverse_fast(&root, &ep, params, &mut pf_batch, &mut rng);
                        g_idx += 1;
                        local_eps += 1;
                    }
                    if is_dcfr && (local_eps & (PREFLOP_BATCH_FLUSH_INTERVAL - 1)) == 0 {
                        pf_batch.flush(&self.table);
                    }
                }
                if is_dcfr {
                    pf_batch.flush(&self.table);
                }
            });

            done = batch_end;
            let cur_global = base_iters + done;
            self.global_iterations
                .store(cur_global, AtomicOrdering::Relaxed);

            let cur_epoch = cur_global / dcfr_epoch;
            let should_discount = cur_epoch > last_discount_epoch
                || (base_iters == 0 && done == iterations && last_discount_epoch == 0);
            if is_dcfr && should_discount {
                last_discount_epoch = cur_epoch.max(1);
                let epoch = last_discount_epoch as f64;
                let e_alpha = epoch.powf(1.5);
                let pos_disc = e_alpha / (e_alpha + 1.0);
                let neg_disc = (epoch / (epoch + 1.0)).max(self.dcfr_neg_floor);
                let strat_disc = (epoch / (epoch + 1.0)).powi(2);
                self.table
                    .discount_all(pos_disc, neg_disc, strat_disc, repair_short_only);
            }

            if log_every > 0 && (done - last_log >= log_every || done == iterations) {
                last_log = done;
                let elapsed = train_start.elapsed().as_secs_f64();
                let batch_secs = batch_start.elapsed().as_secs_f64().max(1e-9);
                let iter_per_s = batch_count as f64 / batch_secs;
                let remaining = iterations - done;
                let eta_secs = remaining as f64 / iter_per_s;
                let pct = done as f64 / iterations as f64 * 100.0;

                let fmt_secs = |s: f64| -> String {
                    let s = s as u64;
                    if s < 60 {
                        format!("{s}s")
                    } else if s < 3600 {
                        format!("{}m{:02}s", s / 60, s % 60)
                    } else {
                        format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
                    }
                };

                eprintln!(
                    "  [{done:>width$}/{iterations} | {pct:5.1}%]  infosets={:>7}  speed={:.0}k/s  elapsed={}  eta={}",
                    self.table.len(),
                    iter_per_s / 1000.0,
                    fmt_secs(elapsed),
                    fmt_secs(eta_secs),
                );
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
        pf_batch: &mut PreflopBatchBuffer,
        rng: &mut SmallRng,
    ) -> f64 {
        match step_res {
            StepResult::Continue(child) => self.traverse_fast(&child, ep, params, pf_batch, rng),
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
        pf_batch: &mut PreflopBatchBuffer,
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

        let mut legal_probs = [0.0f64; HOLDEM_NUM_ACTIONS];
        let mut raw_regrets = [0i64; HOLDEM_NUM_ACTIONS];
        self.table.legal_strategy_and_regrets_buf(
            &node,
            &actions[..n],
            &mut legal_probs,
            &mut raw_regrets,
        );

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
                let u = self.eval_step(step_res, ep, params, pf_batch, rng);
                action_utils[i] = u;
                node_util += legal_probs[i] * u;
            }

            if self.dcfr
                && state.round == ROUND_PREFLOP
                && let NodeRef::Flat(slot_idx) = node
            {
                pf_batch.record_regret(slot_idx, &actions[..n], explored, &action_utils, node_util);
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
                if self.dcfr
                    && state.round == ROUND_PREFLOP
                    && let NodeRef::Flat(slot_idx) = node
                {
                    pf_batch.record_strategy(slot_idx, &actions[..n], &legal_probs, params.weight);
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
            self.eval_step(step_res, ep, params, pf_batch, rng)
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
