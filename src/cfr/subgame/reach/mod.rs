/*!
 * Explicit Bayesian reach distribution for opponent's private hole cards.
 */

mod blueprint_probe;
mod carryover;
mod context;
mod postflop;
mod preflop;

pub use carryover::{
    CachedStreetCfv, CachedStreetReach, SolvedStreetPosterior, StreetActionPosterior,
};
pub use context::ReachRequest;

use std::collections::HashMap;

use rand::RngExt;

use crate::{
    cfr::{
        StrategySource,
        abstraction::texture::{FastBoardSummary, compute_board_summary},
        fallback::RefStrategyMap,
    },
    game::{
        config::{ROUND_FLOP, ROUND_RIVER, ROUND_TURN},
        holdem::{Card, Rank, Suit},
    },
};
use blueprint_probe::{StreetBpLikelihood, precompute_street_bp_table};
use context::{ReachContext, extract_reach_context, find_monotone_suit};
use postflop::{flop_likelihood, monotone_texture_multiplier, river_likelihood, turn_likelihood};
use preflop::{precompute_preflop_prior_table, style_width_multiplier};

pub const NUM_HOLE_COMBOS: usize = 1326;

/** Canonical bijective index (`0..1326`) for an unordered pair of 0..51 card IDs. */
#[inline(always)]
pub fn combo_index_from_ids(id0: u8, id1: u8) -> usize {
    let i0 = id0 as usize;
    let i1 = id1 as usize;
    let (a, b) = if i0 < i1 { (i0, i1) } else { (i1, i0) };
    a * (103 - a) / 2 + (b - a - 1)
}

/** Canonical bijective index (`0..1326`) for an unordered two-card hole hand. */
#[inline(always)]
pub fn combo_index(c0: Card, c1: Card) -> usize {
    let id0 = (c0.rank as u8) * 4 + (c0.suit as u8);
    let id1 = (c1.rank as u8) * 4 + (c1.suit as u8);
    combo_index_from_ids(id0, id1)
}

#[derive(Debug, Clone)]
pub struct OpponentReachDistribution {
    pub combos: Vec<[Card; 2]>,
    pub weights: Vec<f64>,
    pub cdf: Vec<f64>,
    pub total_weight: f64,
}

fn finalize_distribution(
    combos: Vec<[Card; 2]>,
    weights: Vec<f64>,
    sum_w: f64,
) -> OpponentReachDistribution {
    let mut cdf = Vec::with_capacity(weights.len());
    let mut running = 0.0f64;
    let inv_sum = if sum_w > 1e-12 {
        1.0 / sum_w
    } else {
        1.0 / weights.len() as f64
    };
    for &w in &weights {
        running += w * inv_sum;
        cdf.push(running.min(1.0));
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }

    OpponentReachDistribution {
        combos,
        weights,
        cdf,
        total_weight: sum_w,
    }
}

impl OpponentReachDistribution {
    pub fn build<H: crate::cfr::abstraction::HistoryActions + ?Sized>(
        req: &ReachRequest<'_>,
        history: &H,
    ) -> Self {
        Self::build_with_source::<H, RefStrategyMap<'_, Vec<f64>>>(req, history, None)
    }

    /** Target-player reach distribution builder accepting any `StrategySource` (string map or compact table). */
    pub fn build_with_source<
        H: crate::cfr::abstraction::HistoryActions + ?Sized,
        S: StrategySource + ?Sized,
    >(
        req: &ReachRequest<'_>,
        history: &H,
        strategy_source: Option<&S>,
    ) -> Self {
        use crate::cfr::abstraction::{preflop_bucket, preflop_strength_tier};

        let rem_len = req.remaining_deck.len();
        if rem_len < 2 {
            let dummy = if rem_len == 1 {
                [req.remaining_deck[0], req.remaining_deck[0]]
            } else {
                [
                    Card::new(Rank::Ace, Suit::Spades),
                    Card::new(Rank::King, Suit::Spades),
                ]
            };
            return Self {
                combos: vec![dummy],
                weights: vec![1.0],
                cdf: vec![1.0],
                total_weight: 1.0,
            };
        }

        let num_combos = rem_len * (rem_len - 1) / 2;
        let mut combos = Vec::with_capacity(num_combos);
        let mut weights = Vec::with_capacity(num_combos);
        let extracted = extract_reach_context(req, history);
        let ctx = &extracted.ctx;
        let pf_priors = if let Some(override_priors) = req.preflop_prior_override {
            *override_priors
        } else {
            precompute_preflop_prior_table(strategy_source, req.target_player, ctx)
        };

        let flop_active = req.board.len() >= 3 && (req.round >= ROUND_TURN || ctx.has_flop_actions);
        let turn_active =
            req.board.len() >= 4 && (req.round >= ROUND_RIVER || ctx.has_turn_actions);
        let river_active =
            req.round >= ROUND_RIVER && req.board.len() >= 5 && ctx.has_river_actions;

        let flop_summary = if flop_active {
            compute_board_summary(&req.board[..3])
        } else {
            FastBoardSummary::EMPTY
        };
        let turn_summary = if turn_active {
            compute_board_summary(&req.board[..4])
        } else {
            FastBoardSummary::EMPTY
        };
        let river_summary = if river_active {
            compute_board_summary(&req.board[..5])
        } else {
            FastBoardSummary::EMPTY
        };

        let flop_bp: Option<StreetBpLikelihood> = if flop_active {
            precompute_street_bp_table(
                strategy_source,
                ROUND_FLOP,
                req.board,
                history,
                &extracted.flop_indexed,
                req.eff_stack_bb,
            )
        } else {
            None
        };
        let turn_bp: Option<StreetBpLikelihood> = if turn_active {
            precompute_street_bp_table(
                strategy_source,
                ROUND_TURN,
                req.board,
                history,
                &extracted.turn_indexed,
                req.eff_stack_bb,
            )
        } else {
            None
        };
        let river_bp: Option<StreetBpLikelihood> = if river_active {
            precompute_street_bp_table(
                strategy_source,
                ROUND_RIVER,
                req.board,
                history,
                &extracted.river_indexed,
                req.eff_stack_bb,
            )
        } else {
            None
        };
        let mut sum_w = 0.0f64;

        for i in 0..rem_len {
            for j in (i + 1)..rem_len {
                let cand = [req.remaining_deck[i], req.remaining_deck[j]];
                let (pf_idx, _) = preflop_bucket(cand[0], cand[1]);

                let pf_weight = pf_priors[pf_idx];
                let flop_weight = flop_likelihood(
                    cand,
                    req.board,
                    req.round,
                    ctx,
                    flop_bp.as_ref(),
                    flop_summary,
                );
                let turn_weight = turn_likelihood(
                    cand,
                    req.board,
                    req.round,
                    ctx,
                    turn_bp.as_ref(),
                    turn_summary,
                );
                let river_weight = river_likelihood(
                    cand,
                    req.board,
                    req.round,
                    ctx,
                    river_bp.as_ref(),
                    river_summary,
                );
                let texture_mult = monotone_texture_multiplier(cand, ctx);

                let base_w = (pf_weight * flop_weight * turn_weight * river_weight * texture_mult)
                    .max(1e-5f64);
                let tier = preflop_strength_tier(pf_idx);
                let style_mult =
                    style_width_multiplier(tier, req.opp_vpip, req.opp_pfr, ctx.opp_raised_pf);
                let w = (base_w * style_mult).max(1e-5f64);

                combos.push(cand);
                weights.push(w);
                sum_w += w;
            }
        }

        finalize_distribution(combos, weights, sum_w)
    }

    #[inline(always)]
    pub fn sample<R: rand::Rng>(&self, rng: &mut R) -> [Card; 2] {
        if self.combos.is_empty() {
            return [
                Card::new(Rank::Ace, Suit::Spades),
                Card::new(Rank::King, Suit::Spades),
            ];
        }
        if self.combos.len() == 1 {
            return self.combos[0];
        }
        let r: f64 = rng.random();
        let idx = self
            .cdf
            .partition_point(|&w| w < r)
            .min(self.combos.len() - 1);
        self.combos[idx]
    }

    pub fn top_combos(&self, n: usize) -> Vec<([Card; 2], f64)> {
        let mut indexed: Vec<(usize, f64)> = self.weights.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed
            .into_iter()
            .take(n)
            .map(|(i, w)| {
                (
                    self.combos[i],
                    if self.total_weight > 0.0 {
                        w / self.total_weight
                    } else {
                        0.0
                    },
                )
            })
            .collect()
    }

    pub fn effective_combos(&self) -> usize {
        self.combos.len()
    }

    /** Export normalized weights into a fixed 1326-combo table for cross-street carryover. */
    pub fn to_cached_reach(
        &self,
        round: u8,
        target_player: usize,
        board: &[Card],
    ) -> CachedStreetReach {
        self.to_cached_reach_inner(round, target_player, board, None)
    }

    /** Export normalized weights tagged with the current street action count so cross-street
     * carryover invalidates cleanly if closing actions occur after caching. */
    pub fn to_cached_reach_at_action(
        &self,
        round: u8,
        target_player: usize,
        board: &[Card],
        round_actions_len: usize,
    ) -> CachedStreetReach {
        self.to_cached_reach_inner(round, target_player, board, Some(round_actions_len))
    }

    fn to_cached_reach_inner(
        &self,
        round: u8,
        target_player: usize,
        board: &[Card],
        round_actions_len: Option<usize>,
    ) -> CachedStreetReach {
        let mut weights = Box::new([1e-5f64; NUM_HOLE_COMBOS]);
        let inv = if self.total_weight > 1e-12 {
            1.0 / self.total_weight
        } else {
            1.0
        };
        for (&combo, &w) in self.combos.iter().zip(self.weights.iter()) {
            if combo[0] != combo[1] {
                weights[combo_index(combo[0], combo[1])] = (w * inv).max(1e-6);
            }
        }
        let mut board_prefix = [Card::default(); 5];
        let board_len = board.len().min(5);
        board_prefix[..board_len].copy_from_slice(&board[..board_len]);
        CachedStreetReach {
            round,
            target_player,
            board_prefix,
            board_len,
            round_actions_len,
            weights,
        }
    }

    /** Target-player reach distribution builder avoiding active-street actor inversion.
     * `target_player`: seat (0=SB, 1=BB) whose hand distribution is built.
     * `active_player`: seat currently about to act at the root node. */
    pub fn build_with_strategy<
        H: crate::cfr::abstraction::HistoryActions + ?Sized,
        V: AsRef<[f64]> + Sync,
    >(
        req: &ReachRequest<'_>,
        history: &H,
        strategy_map: Option<&HashMap<String, V>>,
    ) -> Self {
        let adapted = strategy_map.map(RefStrategyMap);
        Self::build_with_source(req, history, adapted.as_ref())
    }

    /** Build posterior reach distribution carrying forward earlier-street weights (`Flop -> Turn -> River`)
     * when `prior_reach` matches the same hand and board prefix without stale prior-street actions. */
    pub fn build_with_prior<
        H: crate::cfr::abstraction::HistoryActions + ?Sized,
        V: AsRef<[f64]> + Sync,
    >(
        req: &ReachRequest<'_>,
        history: &H,
        strategy_map: Option<&HashMap<String, V>>,
        prior_reach: Option<&CachedStreetReach>,
    ) -> Self {
        let adapted = strategy_map.map(RefStrategyMap);
        Self::build_with_source_prior(req, history, adapted.as_ref(), prior_reach)
    }

    /** Carries forward earlier-street posterior reach weights using any `StrategySource`. */
    pub fn build_with_source_prior<
        H: crate::cfr::abstraction::HistoryActions + ?Sized,
        S: StrategySource + ?Sized,
    >(
        req: &ReachRequest<'_>,
        history: &H,
        strategy_source: Option<&S>,
        prior_reach: Option<&CachedStreetReach>,
    ) -> Self {
        let Some(prev) = prior_reach else {
            return Self::build_with_source(req, history, strategy_source);
        };
        let prev_round_stale = prev.round >= ROUND_FLOP
            && prev.round_actions_len.is_some_and(|saved| {
                history.actions_in_round((prev.round - 1) as usize).len() != saved
            });
        let rem_len = req.remaining_deck.len();
        if rem_len < 2
            || prev_round_stale
            || prev.round >= req.round
            || Some(prev.target_player) != req.target_player
            || prev.board_len < 3
            || req.board.len() < prev.board_len
            || req.board[..prev.board_len] != prev.board_prefix[..prev.board_len]
        {
            return Self::build_with_source(req, history, strategy_source);
        }

        let num_combos = rem_len * (rem_len - 1) / 2;
        let mut combos = Vec::with_capacity(num_combos);
        let mut weights = Vec::with_capacity(num_combos);
        let extracted = extract_reach_context(req, history);
        let ctx = &extracted.ctx;
        let prev_monotone = find_monotone_suit(&prev.board_prefix[..prev.board_len]).is_some();

        let update_turn = prev.round < ROUND_TURN
            && req.round >= ROUND_TURN
            && req.board.len() >= 4
            && (req.round >= ROUND_RIVER || ctx.has_turn_actions);
        let update_river = prev.round < ROUND_RIVER
            && req.round >= ROUND_RIVER
            && req.board.len() >= 5
            && ctx.has_river_actions;

        let turn_summary = if update_turn {
            compute_board_summary(&req.board[..4])
        } else {
            FastBoardSummary::EMPTY
        };
        let river_summary = if update_river {
            compute_board_summary(&req.board[..5])
        } else {
            FastBoardSummary::EMPTY
        };
        let turn_bp = if update_turn {
            precompute_street_bp_table(
                strategy_source,
                ROUND_TURN,
                req.board,
                history,
                &extracted.turn_indexed,
                req.eff_stack_bb,
            )
        } else {
            None
        };
        let river_bp = if update_river {
            precompute_street_bp_table(
                strategy_source,
                ROUND_RIVER,
                req.board,
                history,
                &extracted.river_indexed,
                req.eff_stack_bb,
            )
        } else {
            None
        };
        let mut sum_w = 0.0f64;

        for i in 0..rem_len {
            for j in (i + 1)..rem_len {
                let cand = [req.remaining_deck[i], req.remaining_deck[j]];
                let mut w = prev.weights[combo_index(cand[0], cand[1])].max(1e-6);
                if update_turn {
                    w *= turn_likelihood(
                        cand,
                        req.board,
                        req.round,
                        ctx,
                        turn_bp.as_ref(),
                        turn_summary,
                    );
                }
                if update_river {
                    w *= river_likelihood(
                        cand,
                        req.board,
                        req.round,
                        ctx,
                        river_bp.as_ref(),
                        river_summary,
                    );
                }
                if !prev_monotone && ctx.monotone_suit.is_some() {
                    w *= monotone_texture_multiplier(cand, ctx);
                }
                let final_w = w.max(1e-5f64);
                combos.push(cand);
                weights.push(final_w);
                sum_w += final_w;
            }
        }

        finalize_distribution(combos, weights, sum_w)
    }
}
