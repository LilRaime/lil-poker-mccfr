/*!
 * Explicit Bayesian reach distribution for opponent's private hole cards.
 */

mod postflop;
mod preflop;

use crate::{
    cfr::{
        StrategySource,
        abstraction::texture::{FastBoardSummary, compute_board_summary},
        fallback::RefStrategyMap,
    },
    game::{
        config::{CALL_CHECK, NUM_PREFLOP_BUCKETS, RAISE_MIN, ROUND_FLOP, ROUND_RIVER, ROUND_TURN},
        holdem::{Card, Rank, Suit},
    },
};
use rand::RngExt;
use std::collections::HashMap;

use postflop::{
    StreetBpLikelihood, flop_likelihood, monotone_texture_multiplier, precompute_street_bp_table,
    river_likelihood, turn_likelihood,
};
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

/** Persistent posterior combo distribution from an earlier street within the same hand. */
#[derive(Debug, Clone)]
pub struct CachedStreetReach {
    pub round: u8,
    pub target_player: usize,
    pub board_prefix: [Card; 5],
    pub board_len: usize,
    pub round_actions_len: Option<usize>,
    pub weights: Box<[f64; NUM_HOLE_COMBOS]>,
}

/** Persistent opponent counterfactual values (in chips, `f64::NAN` if unmapped) from an earlier street. */
#[derive(Debug, Clone)]
pub struct CachedStreetCfv {
    pub round: u8,
    pub target_player: usize,
    pub board_prefix: [Card; 5],
    pub board_len: usize,
    pub transition_pot: i32,
    pub transition_stack: i32,
    pub cfvs: Box<[f64; NUM_HOLE_COMBOS]>,
}

#[derive(Debug, Clone)]
pub struct StreetActionPosterior {
    pub suffix: [u8; 4],
    pub suffix_len: u8,
    pub hero_mults: Vec<f64>,
    pub opp_mults: Vec<f64>,
    pub opp_cfvs: Vec<f64>,
    pub transition_pot: i32,
    pub transition_stack: i32,
}

/** Exact solved current-street bucket posteriors cached for cross-street Flop -> Turn -> River projection. */
#[derive(Debug, Clone)]
pub struct SolvedStreetPosterior {
    pub round: u8,
    pub my_player: usize,
    pub board_prefix: [Card; 5],
    pub board_len: usize,
    pub root_actions_len: usize,
    pub hero_combo_bucket: Box<[u8; NUM_HOLE_COMBOS]>,
    pub opp_combo_bucket: Box<[u8; NUM_HOLE_COMBOS]>,
    pub hero_base_weights: Box<[f64; NUM_HOLE_COMBOS]>,
    pub opp_base_weights: Box<[f64; NUM_HOLE_COMBOS]>,
    pub paths: Vec<StreetActionPosterior>,
}

impl SolvedStreetPosterior {
    /** Projects exact solved single-street likelihood multipliers onto the next street's 1326-combo prior. */
    pub fn project_for_next_street<H: crate::cfr::abstraction::HistoryActions + ?Sized>(
        &self,
        req: &ReachRequest<'_>,
        history: &H,
    ) -> Option<CachedStreetReach> {
        let target_player = req.target_player?;
        if req.round <= self.round
            || self.board_len < 3
            || req.board.len() < self.board_len
            || req.board[..self.board_len] != self.board_prefix[..self.board_len]
        {
            return None;
        }
        let is_hero = if target_player == self.my_player {
            true
        } else if target_player == 1 - self.my_player {
            false
        } else {
            return None;
        };

        let prev_acts = history.actions_in_round((self.round - 1) as usize);
        if prev_acts.len() <= self.root_actions_len {
            return None;
        }
        let suffix = &prev_acts[self.root_actions_len..];
        let matched = self.paths.iter().find(|p| {
            let n = p.suffix_len as usize;
            p.suffix[..n] == *suffix
        })?;

        let (combo_bucket, base_weights, mults) = if is_hero {
            (
                &self.hero_combo_bucket,
                &self.hero_base_weights,
                matched.hero_mults.as_slice(),
            )
        } else {
            (
                &self.opp_combo_bucket,
                &self.opp_base_weights,
                matched.opp_mults.as_slice(),
            )
        };

        let mut weights = Box::new([1e-5f64; NUM_HOLE_COMBOS]);
        let mut sum = 0.0f64;
        for idx in 0..NUM_HOLE_COMBOS {
            let b = combo_bucket[idx] as usize;
            let mult = if b < mults.len() {
                mults[b].max(0.08)
            } else {
                1.0
            };
            let w = (base_weights[idx] * mult).max(1e-6);
            weights[idx] = w;
            sum += w;
        }
        if sum > 1e-12 {
            let inv = 1.0 / sum;
            for w in weights.iter_mut() {
                *w = (*w * inv).max(1e-6);
            }
        }

        Some(CachedStreetReach {
            round: self.round,
            target_player,
            board_prefix: self.board_prefix,
            board_len: self.board_len,
            round_actions_len: Some(prev_acts.len()),
            weights,
        })
    }

    /**
     * Projects exact solved prior-street opponent counterfactual values onto the next
     * street's 1326-combo table for continual re-solving safe gadget initialization.
     */
    pub fn project_opp_cfv_for_next_street<H: crate::cfr::abstraction::HistoryActions + ?Sized>(
        &self,
        req: &ReachRequest<'_>,
        history: &H,
        cur_pot: i32,
        cur_stack: i32,
    ) -> Option<CachedStreetCfv> {
        let target_player = req.target_player?;
        if target_player != 1 - self.my_player
            || req.round <= self.round
            || self.board_len < 3
            || req.board.len() < self.board_len
            || req.board[..self.board_len] != self.board_prefix[..self.board_len]
        {
            return None;
        }
        let prev_acts = history.actions_in_round((self.round - 1) as usize);
        if prev_acts.len() <= self.root_actions_len {
            return None;
        }
        let suffix = &prev_acts[self.root_actions_len..];
        let matched = self.paths.iter().find(|p| {
            let n = p.suffix_len as usize;
            p.suffix[..n] == *suffix
        })?;
        if matched.opp_cfvs.is_empty() || matched.transition_pot <= 0 {
            return None;
        }
        let pot_diff = (cur_pot - matched.transition_pot).abs() as f64;
        if pot_diff > (matched.transition_pot as f64) * 0.35 {
            return None;
        }
        let stack_diff = (cur_stack - matched.transition_stack).abs() as f64;
        if stack_diff > (matched.transition_stack.max(1) as f64) * 0.25 {
            return None;
        }

        let scale = cur_pot as f64 / matched.transition_pot as f64;
        let mut cfvs = Box::new([f64::NAN; NUM_HOLE_COMBOS]);
        let mut any_valid = false;
        for idx in 0..NUM_HOLE_COMBOS {
            let b = self.opp_combo_bucket[idx] as usize;
            if b < matched.opp_cfvs.len() && matched.opp_cfvs[b].is_finite() {
                cfvs[idx] = matched.opp_cfvs[b] * scale;
                any_valid = true;
            }
        }
        any_valid.then_some(CachedStreetCfv {
            round: self.round,
            target_player,
            board_prefix: self.board_prefix,
            board_len: self.board_len,
            transition_pot: matched.transition_pot,
            transition_stack: matched.transition_stack,
            cfvs,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ReachRequest<'a> {
    pub remaining_deck: &'a [Card],
    pub board: &'a [Card],
    pub round: u8,
    pub target_player: Option<usize>,
    pub active_player: Option<usize>,
    pub opp_vpip: Option<f64>,
    pub opp_pfr: Option<f64>,
    pub opp_aggression: Option<f64>,
    pub opp_overbet_value_rate: Option<f64>,
    pub opp_small_bet_bluff_rate: Option<f64>,
    pub facing_bet_pot_ratio: Option<f64>,
    pub eff_stack_bb: Option<i32>,
    pub preflop_prior_override: Option<&'a [f64; NUM_PREFLOP_BUCKETS]>,
}

impl Default for ReachRequest<'_> {
    fn default() -> Self {
        Self {
            remaining_deck: &[],
            board: &[],
            round: ROUND_FLOP,
            target_player: None,
            active_player: None,
            opp_vpip: None,
            opp_pfr: None,
            opp_aggression: None,
            opp_overbet_value_rate: None,
            opp_small_bet_bluff_rate: None,
            facing_bet_pot_ratio: None,
            eff_stack_bb: None,
            preflop_prior_override: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OpponentReachDistribution {
    pub combos: Vec<[Card; 2]>,
    pub weights: Vec<f64>,
    pub cdf: Vec<f64>,
    pub total_weight: f64,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ReachContext {
    pub opp_raised_pf: bool,
    pub opp_called_pf: bool,
    pub opp_3bet_pf: bool,
    pub opp_limped_pf: bool,
    pub max_opp_raise_flop: u8,
    pub opp_raised_flop: bool,
    pub opp_called_flop: bool,
    pub max_opp_raise_turn: u8,
    pub opp_raised_turn: bool,
    pub opp_called_turn: bool,
    pub max_opp_raise_river: u8,
    pub opp_raised_river: bool,
    pub flop_board_paired: bool,
    pub turn_board_paired: bool,
    pub river_board_paired: bool,
    pub monotone_suit: Option<Suit>,
    pub has_flop_actions: bool,
    pub has_turn_actions: bool,
    pub has_river_actions: bool,
    pub bluff_mult: f64,
    pub overbet_value_rate: Option<f64>,
    pub small_bet_bluff_rate: Option<f64>,
    pub facing_bet_pot_ratio: Option<f64>,
}

struct ExtractedReachContext {
    ctx: ReachContext,
    flop_indexed: Vec<(usize, u8)>,
    turn_indexed: Vec<(usize, u8)>,
    river_indexed: Vec<(usize, u8)>,
}

fn collect_target_indexed_actions(
    actions: &[u8],
    street: u8,
    round: u8,
    target_player: Option<usize>,
    active_player: Option<usize>,
) -> Vec<(usize, u8)> {
    let Some(tp) = target_player else {
        return actions.iter().copied().enumerate().collect();
    };
    actions
        .iter()
        .enumerate()
        .filter(|&(idx, _)| {
            if street == round {
                match active_player {
                    Some(ap) if tp == ap => (actions.len() - idx).is_multiple_of(2),
                    _ => (actions.len() - 1 - idx).is_multiple_of(2),
                }
            } else {
                (1 - idx % 2) == tp || actions.len() == 1
            }
        })
        .map(|(idx, &a)| (idx, a))
        .collect()
}

fn is_prefix_paired(board: &[Card], len: usize) -> bool {
    if board.len() < len {
        return false;
    }
    let mut rc = [0u8; 13];
    for c in &board[..len] {
        rc[c.rank as usize] += 1;
    }
    rc.iter().any(|&cnt| cnt >= 2)
}

fn find_monotone_suit(board: &[Card]) -> Option<Suit> {
    let mut suit_counts = [0u8; 4];
    for c in board {
        suit_counts[c.suit as usize] += 1;
    }
    suit_counts
        .iter()
        .enumerate()
        .find(|&(_, &cnt)| cnt >= 3)
        .map(|(s_idx, _)| match s_idx {
            0 => Suit::Clubs,
            1 => Suit::Diamonds,
            2 => Suit::Hearts,
            _ => Suit::Spades,
        })
}

fn extract_reach_context<H: crate::cfr::abstraction::HistoryActions + ?Sized>(
    req: &ReachRequest<'_>,
    history: &H,
) -> ExtractedReachContext {
    let board = req.board;
    let round = req.round;
    let target_player = req.target_player;
    let active_player = req.active_player;
    let opp_aggression = req.opp_aggression;
    let (opp_raised_pf, opp_called_pf, opp_3bet_pf, opp_limped_pf) = if let Some(tp) = target_player
    {
        let actions = history.actions_in_round(0);
        let opp_actions: Vec<u8> = actions
            .iter()
            .enumerate()
            .filter(|(idx, _)| idx % 2 == tp)
            .map(|(_, &a)| a)
            .collect();
        let opp_raised = opp_actions.iter().any(|&a| a >= RAISE_MIN);
        let opp_called = opp_actions.contains(&CALL_CHECK);

        let mut is_3bet = false;
        for (idx, &a) in actions.iter().enumerate() {
            if idx % 2 == tp && a >= RAISE_MIN {
                let prior_raises = actions[..idx].iter().filter(|&&pa| pa >= RAISE_MIN).count();
                if prior_raises >= 1 {
                    is_3bet = true;
                    break;
                }
            }
        }
        if opp_actions.iter().filter(|&&a| a >= RAISE_MIN).count() >= 2 {
            is_3bet = true;
        }
        let total_pf_raises = actions.iter().filter(|&&a| a >= RAISE_MIN).count();
        let is_limped =
            total_pf_raises == 0 && (opp_called || actions.iter().all(|&a| a == CALL_CHECK));
        (opp_raised, opp_called, is_3bet, is_limped)
    } else {
        let actions = history.actions_in_round(0);
        let total_pf_raises = actions.iter().filter(|&&a| a >= RAISE_MIN).count();
        let opp_raised = actions.iter().any(|&a| a >= RAISE_MIN);
        let opp_called = actions.contains(&CALL_CHECK);
        (
            opp_raised,
            opp_called,
            total_pf_raises >= 2,
            total_pf_raises == 0 && actions.iter().all(|&a| a == CALL_CHECK),
        )
    };

    let collect_street = |round_idx: usize, street_round: u8| {
        let acts = collect_target_indexed_actions(
            history.actions_in_round(round_idx),
            street_round,
            round,
            target_player,
            active_player,
        );
        let max_raise = acts
            .iter()
            .map(|&(_, a)| a)
            .filter(|&a| a >= RAISE_MIN)
            .max()
            .unwrap_or(0);
        (acts, max_raise)
    };
    let (flop_indexed, max_opp_raise_flop) = collect_street(1, ROUND_FLOP);
    let (turn_indexed, max_opp_raise_turn) = collect_street(2, ROUND_TURN);
    let (river_indexed, max_opp_raise_river) = collect_street(3, ROUND_RIVER);

    let flop_street_had_bet = history.actions_in_round(1).iter().any(|&a| a >= RAISE_MIN);
    let turn_street_had_bet = history.actions_in_round(2).iter().any(|&a| a >= RAISE_MIN);
    let opp_called_flop = flop_street_had_bet && flop_indexed.iter().any(|&(_, a)| a == CALL_CHECK);
    let opp_called_turn = turn_street_had_bet && turn_indexed.iter().any(|&(_, a)| a == CALL_CHECK);

    let ctx = ReachContext {
        opp_raised_pf,
        opp_called_pf,
        opp_3bet_pf,
        opp_limped_pf,
        max_opp_raise_flop,
        opp_raised_flop: max_opp_raise_flop >= RAISE_MIN,
        opp_called_flop,
        max_opp_raise_turn,
        opp_raised_turn: max_opp_raise_turn >= RAISE_MIN,
        opp_called_turn,
        max_opp_raise_river,
        opp_raised_river: max_opp_raise_river >= RAISE_MIN,
        flop_board_paired: is_prefix_paired(board, 3),
        turn_board_paired: is_prefix_paired(board, 4),
        river_board_paired: is_prefix_paired(board, 5),
        monotone_suit: find_monotone_suit(board),
        has_flop_actions: !flop_indexed.is_empty(),
        has_turn_actions: !turn_indexed.is_empty(),
        has_river_actions: !river_indexed.is_empty(),
        bluff_mult: opp_aggression.unwrap_or(1.0).clamp(0.30, 4.5),
        overbet_value_rate: req.opp_overbet_value_rate,
        small_bet_bluff_rate: req.opp_small_bet_bluff_rate,
        facing_bet_pot_ratio: req.facing_bet_pot_ratio,
    };
    ExtractedReachContext {
        ctx,
        flop_indexed,
        turn_indexed,
        river_indexed,
    }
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
