/*! Purified Action Sampling and Orchestration Pipeline */
use super::exploit::ExploitRequest;
use super::guards::GuardSet;
use super::icm::icm_adjusted_pot_odds;
pub use super::short_stack::ShortStackRequest;
use super::tracker::OpponentTracker;
use crate::game::{
    config::{
        ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_MIN, ROUND_FLOP,
        ROUND_PREFLOP, ROUND_TURN,
    },
    holdem::{Card, RoundHistory},
};
use rand::{Rng, RngExt};

/** Origin model or engine that produced the raw action probability distribution. */
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DecisionSource {
    #[default]
    Blueprint,
    Fallback,
    Subgame,
    PreflopHu,
    Preflop6Max,
    MultiwayCfr,
    MultiwayMc,
    ShortStackNash,
    CommitRescue,
}

impl DecisionSource {
    /** Compact identifier logged in `[GAME] src=...` and `tracing` telemetry. */
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Blueprint => "bp",
            Self::Fallback => "fallback",
            Self::Subgame => "subgame",
            Self::PreflopHu => "pfhu",
            Self::Preflop6Max => "pf6",
            Self::MultiwayCfr => "mw3",
            Self::MultiwayMc => "mw_mc",
            Self::ShortStackNash => "nash",
            Self::CommitRescue => "rescue",
        }
    }
}

/** Component that ultimately determined the final submitted action. */
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DecisionMaker {
    #[default]
    Source,
    Exploit,
    Guard,
    CommitGuard,
}

#[derive(Debug, Clone, Copy)]
pub struct PolicyRequest<'a> {
    pub raw_probs: &'a [f64],
    pub legal_actions: &'a [u8],
    pub bucket: usize,
    pub round: u8,
    pub to_call: i32,
    pub pot: i32,
    pub hole: Option<&'a [Card; 2]>,
    pub board: Option<&'a [Card]>,
    pub active_opponents: usize,
    pub seat_position: Option<u8>,
    pub table_bb: i32,
    pub my_chips: i32,
    pub opp_chips: Option<i32>,
    pub from_subgame: bool,
    pub from_preflop_6max: bool,
    pub from_preflop_hu: bool,
    pub source: DecisionSource,
    pub my_player: Option<usize>,
    pub history: Option<&'a [RoundHistory; 4]>,
    pub icm_bubble_factor: Option<f64>,
}

impl Default for PolicyRequest<'_> {
    fn default() -> Self {
        Self {
            raw_probs: &[],
            legal_actions: &[],
            bucket: 0,
            round: ROUND_FLOP,
            to_call: 0,
            pot: 0,
            hole: None,
            board: None,
            active_opponents: 1,
            seat_position: None,
            table_bb: BIG_BLIND,
            my_chips: 0,
            opp_chips: None,
            from_subgame: false,
            from_preflop_6max: false,
            from_preflop_hu: false,
            source: DecisionSource::Blueprint,
            my_player: None,
            history: None,
            icm_bubble_factor: None,
        }
    }
}

/** Structured diagnostic trace of a purified action decision */
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecisionTrace {
    pub bucket: usize,
    pub round: u8,
    pub pot_odds_bps: u16,
    pub raw_top_action: u8,
    pub final_action: u8,
    pub used_subgame: bool,
    pub used_preflop_6max: bool,
    pub used_preflop_hu: bool,
    pub source: DecisionSource,
    pub decision_maker: DecisionMaker,
    pub raw_probs_bps: [u16; HOLDEM_NUM_ACTIONS],
    pub guard_reasons: GuardSet,
}

impl DecisionTrace {
    /** Compact identifier for the component that ultimately decided the action (`dec=...`). */
    #[inline]
    pub const fn decision_maker_str(self) -> &'static str {
        match self.decision_maker {
            DecisionMaker::Source => self.source.as_str(),
            DecisionMaker::Exploit => "exploit",
            DecisionMaker::Guard => "guard",
            DecisionMaker::CommitGuard => "commit_guard",
        }
    }
}

struct GuardedProbResult {
    probs_buf: [f64; HOLDEM_NUM_ACTIONS],
    raw_norm_buf: [f64; HOLDEM_NUM_ACTIONS],
    adj_norm_buf: [f64; HOLDEM_NUM_ACTIONS],
    n_legal: usize,
    pot_odds: f64,
    bb: i32,
    eff_my_chips: i32,
    reasons: GuardSet,
}

impl OpponentTracker {
    /** Evaluates normalized post-guard action probabilities without sampling (used by LBR & diagnostics). */
    pub fn guarded_action_probs(&self, req: &PolicyRequest<'_>) -> [f64; HOLDEM_NUM_ACTIONS] {
        let mut out = [0.0f64; HOLDEM_NUM_ACTIONS];
        let res = self.compute_guarded_legal_probs(req);
        let (probs_buf, n_legal, bb, eff_my_chips) =
            (res.probs_buf, res.n_legal, res.bb, res.eff_my_chips);
        let max_nash_bb = if req.from_preflop_6max || req.from_preflop_hu {
            7
        } else {
            12
        };
        if req.round == ROUND_PREFLOP
            && eff_my_chips > 0
            && eff_my_chips <= bb * max_nash_bb
            && let Some((short_act, _)) =
                self.select_short_stack_preflop_action(&ShortStackRequest {
                    bucket: req.bucket,
                    to_call: req.to_call,
                    pot: req.pot,
                    active_opponents: req.active_opponents,
                    seat_position: req.seat_position,
                    table_bb: bb,
                    my_chips: eff_my_chips,
                    opp_chips: req.opp_chips,
                    legal_actions: &req.legal_actions[..n_legal],
                    icm_bubble_factor: req.icm_bubble_factor,
                })
        {
            out[short_act as usize] = 1.0;
            return out;
        }
        let sum: f64 = probs_buf[..n_legal].iter().sum();
        if sum > 1e-12 {
            let inv = 1.0 / sum;
            for (i, &a) in req.legal_actions.iter().take(n_legal).enumerate() {
                out[a as usize] = probs_buf[i] * inv;
            }
        } else if req.legal_actions[..n_legal].contains(&CALL_CHECK) {
            out[CALL_CHECK as usize] = 1.0;
        } else if let Some(&first) = req.legal_actions[..n_legal].first() {
            out[first as usize] = 1.0;
        }
        out
    }

    fn compute_guarded_legal_probs(&self, req: &PolicyRequest<'_>) -> GuardedProbResult {
        let bb = if req.table_bb > 0 {
            req.table_bb
        } else {
            BIG_BLIND
        };
        let eff_allin_threshold = (bb * self.guard_tuning.shove_allin_bb_mult).max(1);
        let active_opponents = req.active_opponents.max(1);
        let adjusted_probs = self.adjust_strategy_stack(&ExploitRequest {
            blueprint_probs: req.raw_probs,
            legal_actions: req.legal_actions,
            bucket: req.bucket,
            round: req.round,
            to_call: req.to_call,
            table_bb: bb,
        });

        let mut probs_buf = [0.0f64; HOLDEM_NUM_ACTIONS];
        let mut raw_norm_buf = [0.0f64; HOLDEM_NUM_ACTIONS];
        let mut adj_norm_buf = [0.0f64; HOLDEM_NUM_ACTIONS];
        let n_legal = req.legal_actions.len().min(HOLDEM_NUM_ACTIONS);
        let mut adj_legal_sum = 0.0f64;
        let probs = &mut probs_buf[..n_legal];
        for (i, &a) in req.legal_actions.iter().take(n_legal).enumerate() {
            let p = adjusted_probs
                .get(a as usize)
                .copied()
                .unwrap_or(0.0)
                .max(0.0);
            probs[i] = p;
            adj_norm_buf[i] = p;
            adj_legal_sum += p;
        }
        if adj_legal_sum > 1e-12 {
            let inv = 1.0 / adj_legal_sum;
            for v in &mut adj_norm_buf[..n_legal] {
                *v *= inv;
            }
        }

        let mut raw_legal_sum = 0.0f64;
        for (i, &a) in req.legal_actions.iter().take(n_legal).enumerate() {
            let p = req
                .raw_probs
                .get(a as usize)
                .copied()
                .unwrap_or(0.0)
                .max(0.0);
            raw_norm_buf[i] = p;
            raw_legal_sum += p;
        }
        if raw_legal_sum > 1e-12 {
            let inv = 1.0 / raw_legal_sum;
            for v in &mut raw_norm_buf[..n_legal] {
                *v *= inv;
            }
        }
        let raw_fold_prob = if raw_legal_sum > 1e-12 && req.legal_actions[..n_legal].contains(&FOLD)
        {
            req.raw_probs
                .get(FOLD as usize)
                .copied()
                .unwrap_or(0.0)
                .max(0.0)
                / raw_legal_sum
        } else {
            0.0
        };

        let total_pot = req.pot + req.to_call;
        let raw_pot_odds = if total_pot > 0 {
            req.to_call as f64 / total_pot as f64
        } else {
            1.0
        };
        let pot_odds = if req.to_call > 0
            && let Some(bf) = req.icm_bubble_factor
            && bf > 1.01
        {
            icm_adjusted_pot_odds(raw_pot_odds, bf)
        } else {
            raw_pot_odds
        };
        let mut reasons = GuardSet::EMPTY;
        let is_three_flush = has_three_flush(req.board);
        let eff_my_chips = effective_remaining_chips(req.my_chips, req.opp_chips, req.to_call);

        /* Priority Pipeline (Tier 1 Soft Shifts -> Tier 2 Hard Raise Caps -> Multiway -> Tier 3 Terminal Fold / Pot-Commit) */
        self.apply_preflop_and_postflop_guards(
            probs,
            super::guards::GuardInput {
                legal_actions: &req.legal_actions[..n_legal],
                bucket: req.bucket,
                round: req.round,
                to_call: req.to_call,
                pot: req.pot,
                hole: req.hole,
                board: req.board,
                active_opponents,
                seat_position: req.seat_position,
                bb,
                my_chips: eff_my_chips,
                eff_allin_threshold,
                pot_odds,
                is_three_flush,
                from_subgame: req.from_subgame,
                from_preflop_6max: req.from_preflop_6max,
                from_preflop_hu: req.from_preflop_hu,
                raw_fold_prob,
                my_player: req.my_player,
                history: req.history,
            },
            &mut reasons,
        );
        GuardedProbResult {
            probs_buf,
            raw_norm_buf,
            adj_norm_buf,
            n_legal,
            pot_odds,
            bb,
            eff_my_chips,
            reasons,
        }
    }

    /** Contextual purified action sampling with opponent exploitation and guard pipeline */
    pub fn select_action<R: Rng>(&self, req: &PolicyRequest<'_>, rng: &mut R) -> u8 {
        self.select_action_traced(req, rng).0
    }

    /** Contextual purified action sampling that also returns a structured `DecisionTrace` */
    pub fn select_action_traced<R: Rng>(
        &self,
        req: &PolicyRequest<'_>,
        rng: &mut R,
    ) -> (u8, DecisionTrace) {
        let raw_top_action = top_legal_action(req.raw_probs, req.legal_actions);
        let mut res = self.compute_guarded_legal_probs(req);
        let n_legal = res.n_legal;
        let legal_slice = &req.legal_actions[..n_legal];
        let guard_sum: f64 = res.probs_buf[..n_legal].iter().sum();
        let mut guard_norm_buf = [0.0f64; HOLDEM_NUM_ACTIONS];
        if guard_sum > 1e-12 {
            let inv = 1.0 / guard_sum;
            for (dst, &p) in guard_norm_buf[..n_legal]
                .iter_mut()
                .zip(res.probs_buf[..n_legal].iter())
            {
                *dst = p * inv;
            }
        }
        let probs = &mut res.probs_buf[..n_legal];

        let deep_allin_purify = res.eff_my_chips > res.bb * 35
            && req.to_call < res.eff_my_chips
            && req.pot * 3 < res.eff_my_chips;
        let heavy_turn_river_fold_purify = req.round >= ROUND_TURN && req.to_call >= res.bb * 10;
        let mut chosen = purify_and_sample(
            probs,
            legal_slice,
            deep_allin_purify,
            heavy_turn_river_fold_purify,
            rng,
        );
        let sampled_before_post = chosen;
        if req.my_player.is_some() || req.history.is_some() {
            self.apply_post_selection_guards(
                req,
                res.eff_my_chips,
                res.bb,
                &mut chosen,
                &mut res.reasons,
            );
        }

        let source = if req.source != DecisionSource::Blueprint {
            req.source
        } else if req.from_subgame {
            DecisionSource::Subgame
        } else if req.from_preflop_6max {
            DecisionSource::Preflop6Max
        } else if req.from_preflop_hu {
            DecisionSource::PreflopHu
        } else {
            DecisionSource::Blueprint
        };
        let decision_maker = if chosen != sampled_before_post {
            DecisionMaker::Guard
        } else {
            let pos = legal_slice.iter().position(|&a| a == chosen);
            let (raw_p, adj_p, guard_p) = pos.map_or((0.0, 0.0, 0.0), |i| {
                (res.raw_norm_buf[i], res.adj_norm_buf[i], guard_norm_buf[i])
            });
            if !res.reasons.is_empty()
                && ((adj_p < 0.05 && guard_p >= 0.15)
                    || (guard_p - adj_p >= 0.25 && guard_p >= adj_p * 2.0))
            {
                DecisionMaker::Guard
            } else if (raw_p < 0.05 && adj_p >= 0.15)
                || (adj_p - raw_p >= 0.25 && adj_p >= raw_p * 2.0)
            {
                DecisionMaker::Exploit
            } else {
                DecisionMaker::Source
            }
        };

        let mut raw_probs_bps = [0u16; HOLDEM_NUM_ACTIONS];
        for (dst, &p) in raw_probs_bps.iter_mut().zip(req.raw_probs.iter()) {
            *dst = (p.clamp(0.0, 1.0) * 10_000.0).round() as u16;
        }
        let trace = DecisionTrace {
            bucket: req.bucket,
            round: req.round,
            pot_odds_bps: (res.pot_odds.clamp(0.0, 1.0) * 10_000.0).round() as u16,
            raw_top_action,
            final_action: chosen,
            used_subgame: req.from_subgame,
            used_preflop_6max: req.from_preflop_6max,
            used_preflop_hu: req.from_preflop_hu,
            source,
            decision_maker,
            raw_probs_bps,
            guard_reasons: res.reasons,
        };
        (chosen, trace)
    }
}

fn top_legal_action(raw_probs: &[f64], legal_actions: &[u8]) -> u8 {
    legal_actions
        .iter()
        .copied()
        .max_by(|&a, &b| {
            let pa = raw_probs.get(a as usize).copied().unwrap_or(0.0);
            let pb = raw_probs.get(b as usize).copied().unwrap_or(0.0);
            pa.partial_cmp(&pb).unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(CALL_CHECK)
}

fn has_three_flush(board: Option<&[Card]>) -> bool {
    board.is_some_and(|b| {
        let mut sc = [0u8; 4];
        for c in b {
            sc[c.suit as usize] += 1;
        }
        sc.iter().any(|&cnt| cnt >= 3)
    })
}

fn purify_and_sample<R: Rng>(
    probs: &mut [f64],
    legal_actions: &[u8],
    deep_allin_purify: bool,
    heavy_turn_river_fold_purify: bool,
    rng: &mut R,
) -> u8 {
    /* Pre-clamp normalization & deep all-in noise trim */
    let pre_sum: f64 = probs.iter().sum();
    if pre_sum > 1e-12 {
        for p in probs.iter_mut() {
            *p /= pre_sum;
        }
    }
    let max_prob = probs.iter().copied().fold(0.0f64, f64::max);
    if deep_allin_purify && max_prob >= 0.45 {
        for (i, p) in probs.iter_mut().enumerate() {
            if legal_actions[i] == ALL_IN && *p < 0.08 {
                *p = 0.0;
            }
        }
    }

    /* Hierarchical (split-invariant) macro clamping & T=0.85 sharpening over Fold / Call / Raise-Group
     * so splitting aggression across 5-6 raise sizings never depresses total raise frequency. */
    let mut p_fold = 0.0f64;
    let mut p_call = 0.0f64;
    let mut p_raise = 0.0f64;
    let mut has_big_raise = false;
    for (i, &p) in probs.iter().enumerate() {
        let a = legal_actions[i];
        if a == FOLD {
            p_fold += p;
        } else if a == CALL_CHECK {
            p_call += p;
        } else if a >= RAISE_MIN {
            p_raise += p;
            if p >= 0.025 {
                has_big_raise = true;
            }
        }
    }

    if heavy_turn_river_fold_purify && p_fold >= 0.88 && p_call <= 0.10 && p_raise < 0.05 {
        p_call = 0.0;
        for (i, p) in probs.iter_mut().enumerate() {
            if legal_actions[i] == CALL_CHECK {
                *p = 0.0;
            }
        }
    }

    let macro_max = p_fold.max(p_call).max(p_raise);
    if macro_max > 0.20 {
        if p_fold < 0.025 {
            p_fold = 0.0;
            for (i, p) in probs.iter_mut().enumerate() {
                if legal_actions[i] == FOLD {
                    *p = 0.0;
                }
            }
        }
        if p_call < 0.025 {
            p_call = 0.0;
            for (i, p) in probs.iter_mut().enumerate() {
                if legal_actions[i] == CALL_CHECK {
                    *p = 0.0;
                }
            }
        }
        if p_raise < 0.025 {
            p_raise = 0.0;
            for (i, p) in probs.iter_mut().enumerate() {
                if legal_actions[i] >= RAISE_MIN {
                    *p = 0.0;
                }
            }
        } else if has_big_raise {
            for (i, p) in probs.iter_mut().enumerate() {
                if legal_actions[i] >= RAISE_MIN && *p < 0.025 {
                    *p = 0.0;
                }
            }
        }
    }

    let temp_inv = 1.18;
    let w_fold = if p_fold > 0.0 {
        p_fold.powf(temp_inv)
    } else {
        0.0
    };
    let w_call = if p_call > 0.0 {
        p_call.powf(temp_inv)
    } else {
        0.0
    };
    let w_raise = if p_raise > 0.0 {
        p_raise.powf(temp_inv)
    } else {
        0.0
    };

    let mut q_sum = 0.0f64;
    if w_raise > 0.0 {
        let inv_pr = 1.0 / p_raise;
        for (i, p) in probs.iter_mut().enumerate() {
            if legal_actions[i] >= RAISE_MIN && *p > 0.0 {
                let q = (*p * inv_pr).powf(temp_inv);
                *p = q;
                q_sum += q;
            }
        }
    }
    let raise_scale = if q_sum > 1e-12 { w_raise / q_sum } else { 0.0 };
    for (i, p) in probs.iter_mut().enumerate() {
        let a = legal_actions[i];
        if a == FOLD {
            *p = w_fold;
        } else if a == CALL_CHECK {
            *p = w_call;
        } else if a >= RAISE_MIN {
            *p *= raise_scale;
        } else if *p > 0.0 {
            *p = p.powf(temp_inv);
        }
    }

    let sum: f64 = probs.iter().sum();
    if sum > 1e-12 {
        let inv_sum = 1.0 / sum;
        let r: f64 = rng.random();
        let mut cum = 0.0;
        let mut picked = legal_actions.last().copied().unwrap_or(CALL_CHECK);
        for (i, &p) in probs.iter().enumerate() {
            cum += p * inv_sum;
            if r < cum {
                picked = legal_actions[i];
                break;
            }
        }
        picked
    } else if let Some(&c) = legal_actions.iter().find(|&&a| a == CALL_CHECK) {
        c
    } else {
        *legal_actions.first().unwrap_or(&CALL_CHECK)
    }
}

/** Effective remaining chips hero can play for, distinguishing unknown opponent stack (None) from all-in (Some(0)) */
#[inline]
pub fn effective_remaining_chips(my_chips: i32, opp_chips: Option<i32>, to_call: i32) -> i32 {
    match opp_chips {
        Some(opp) if my_chips > 0 => my_chips.min(opp.max(0) + to_call.max(0)),
        _ => my_chips,
    }
}
