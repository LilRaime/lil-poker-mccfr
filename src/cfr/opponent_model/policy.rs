/*! Purified Action Sampling and Orchestration Pipeline */
use super::exploit::ExploitRequest;
use super::guards::{GuardId, GuardSet};
use super::icm::icm_adjusted_pot_odds;
use super::tracker::OpponentTracker;
use crate::{
    cfr::abstraction::{
        PreflopHand, nash_call_shove_max_bb, nash_open_push_max_bb, preflop_strength_tier,
    },
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN,
            RAISE_POT, ROUND_FLOP, ROUND_PREFLOP,
        },
        holdem::{Card, RoundHistory},
    },
};
use rand::{Rng, RngExt};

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
            my_player: None,
            history: None,
            icm_bubble_factor: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ShortStackRequest<'a> {
    pub bucket: usize,
    pub to_call: i32,
    pub pot: i32,
    pub active_opponents: usize,
    pub seat_position: Option<u8>,
    pub table_bb: i32,
    pub my_chips: i32,
    pub opp_chips: Option<i32>,
    pub legal_actions: &'a [u8],
    pub icm_bubble_factor: Option<f64>,
}

impl Default for ShortStackRequest<'_> {
    fn default() -> Self {
        Self {
            bucket: 0,
            to_call: 0,
            pot: 0,
            active_opponents: 1,
            seat_position: None,
            table_bb: BIG_BLIND,
            my_chips: 0,
            opp_chips: None,
            legal_actions: &[],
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
    pub raw_probs_bps: [u16; HOLDEM_NUM_ACTIONS],
    pub guard_reasons: GuardSet,
}

impl OpponentTracker {
    /** Evaluates normalized post-guard action probabilities without sampling (used by LBR & diagnostics). */
    pub fn guarded_action_probs(&self, req: &PolicyRequest<'_>) -> [f64; HOLDEM_NUM_ACTIONS] {
        let mut out = [0.0f64; HOLDEM_NUM_ACTIONS];
        let (probs_buf, n_legal, _, bb, eff_my_chips, _) = self.compute_guarded_legal_probs(req);
        if req.round == ROUND_PREFLOP
            && eff_my_chips > 0
            && eff_my_chips <= bb * 12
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

    fn compute_guarded_legal_probs(
        &self,
        req: &PolicyRequest<'_>,
    ) -> ([f64; HOLDEM_NUM_ACTIONS], usize, f64, i32, i32, GuardSet) {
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
        let n_legal = req.legal_actions.len().min(HOLDEM_NUM_ACTIONS);
        let probs = &mut probs_buf[..n_legal];
        for (i, &a) in req.legal_actions.iter().take(n_legal).enumerate() {
            probs[i] = adjusted_probs
                .get(a as usize)
                .copied()
                .unwrap_or(0.0)
                .max(0.0);
        }

        let raw_legal_sum: f64 = req
            .legal_actions
            .iter()
            .take(n_legal)
            .map(|&a| {
                req.raw_probs
                    .get(a as usize)
                    .copied()
                    .unwrap_or(0.0)
                    .max(0.0)
            })
            .sum();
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
                raw_fold_prob,
            },
            &mut reasons,
        );
        (probs_buf, n_legal, pot_odds, bb, eff_my_chips, reasons)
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
        let (mut probs_buf, n_legal, pot_odds, bb, eff_my_chips, mut reasons) =
            self.compute_guarded_legal_probs(req);
        let probs = &mut probs_buf[..n_legal];

        let deep_allin_purify =
            eff_my_chips > bb * 35 && req.to_call < eff_my_chips && req.pot * 3 < eff_my_chips;
        let mut chosen =
            purify_and_sample(probs, &req.legal_actions[..n_legal], deep_allin_purify, rng);
        if req.my_player.is_some() || req.history.is_some() {
            self.apply_post_selection_guards(req, eff_my_chips, bb, &mut chosen, &mut reasons);
        }

        let mut raw_probs_bps = [0u16; HOLDEM_NUM_ACTIONS];
        for (dst, &p) in raw_probs_bps.iter_mut().zip(req.raw_probs.iter()) {
            *dst = (p.clamp(0.0, 1.0) * 10_000.0).round() as u16;
        }
        let trace = DecisionTrace {
            bucket: req.bucket,
            round: req.round,
            pot_odds_bps: (pot_odds.clamp(0.0, 1.0) * 10_000.0).round() as u16,
            raw_top_action,
            final_action: chosen,
            used_subgame: req.from_subgame,
            used_preflop_6max: req.from_preflop_6max,
            raw_probs_bps,
            guard_reasons: reasons,
        };
        (chosen, trace)
    }

    /** Unified <= 12 BB Nash Push/Fold preflop engine shared by live play and simulation.
     * Returns `Some((action, reason_id))` when stack <= 12 BB preflop, else `None`. */
    pub fn select_short_stack_preflop_action(
        &self,
        req: &ShortStackRequest<'_>,
    ) -> Option<(u8, GuardId)> {
        let bb = if req.table_bb > 0 {
            req.table_bb
        } else {
            BIG_BLIND
        };
        let eff_chips = effective_remaining_chips(req.my_chips, req.opp_chips, req.to_call);
        if eff_chips <= 0 || eff_chips > bb * 12 {
            return None;
        }
        let active_opponents = req.active_opponents.max(1);
        let pf_tier = preflop_strength_tier(req.bucket);
        let profile = self.tactical_profile();
        let is_maniac = profile.is_known_maniac || profile.is_extreme_shove_bot;
        let shove_action = if req.legal_actions.contains(&ALL_IN) {
            Some(ALL_IN)
        } else if req.legal_actions.contains(&RAISE_POT) {
            Some(RAISE_POT)
        } else if req.legal_actions.contains(&RAISE_HALF_POT) {
            Some(RAISE_HALF_POT)
        } else if req.legal_actions.contains(&RAISE_MIN) {
            Some(RAISE_MIN)
        } else {
            None
        };
        let seat_pos = req.seat_position.unwrap_or_else(|| {
            if req.to_call <= bb / 2 {
                4
            } else {
                super::multiway::approx_seat_from_opponents(active_opponents)
            }
        });
        let has_call_check = req.legal_actions.contains(&CALL_CHECK);
        let bf = req.icm_bubble_factor.unwrap_or(1.0).max(1.0);
        let raw_open_push = nash_open_push_max_bb(req.bucket, active_opponents);
        let raw_call_bb = nash_call_shove_max_bb(req.bucket, active_opponents, is_maniac);
        let max_open_push_bb = if bf > 1.05 {
            (f64::from(raw_open_push) / bf.powf(0.35)).round() as i32
        } else {
            raw_open_push
        };
        let max_call_bb = if bf > 1.05 {
            (f64::from(raw_call_bb) / bf.sqrt()).round() as i32
        } else {
            raw_call_bb
        };
        let raw_pot_odds = req.to_call as f64 / (req.pot + req.to_call).max(1) as f64;
        let eff_pot_odds = if bf > 1.05 && req.to_call > 0 {
            icm_adjusted_pot_odds(raw_pot_odds, bf)
        } else {
            raw_pot_odds
        };
        let ctx = ShortStackCtx {
            bucket: req.bucket,
            to_call: req.to_call,
            pot: req.pot,
            active_opponents,
            seat_pos,
            bb,
            my_chips: eff_chips,
            pf_tier,
            max_open_push_bb,
            max_call_bb,
            is_maniac,
            pot_odds: eff_pot_odds,
            call_only_allin: req.to_call > 0 && req.to_call >= eff_chips,
            shove_action,
            call_action: if has_call_check { CALL_CHECK } else { ALL_IN },
            can_call: has_call_check || req.legal_actions.contains(&ALL_IN),
            can_fold: req.legal_actions.contains(&FOLD),
            has_call_check,
        };

        if ctx.pf_tier <= 3 {
            decide_short_stack_premium(&ctx)
        } else if ctx.pf_tier <= 5 {
            decide_short_stack_mid_tier(&ctx)
        } else {
            decide_short_stack_low_tier(&ctx)
        }
    }
}

struct ShortStackCtx {
    bucket: usize,
    to_call: i32,
    pot: i32,
    active_opponents: usize,
    seat_pos: u8,
    bb: i32,
    my_chips: i32,
    pf_tier: u8,
    max_open_push_bb: i32,
    max_call_bb: i32,
    is_maniac: bool,
    pot_odds: f64,
    call_only_allin: bool,
    shove_action: Option<u8>,
    call_action: u8,
    can_call: bool,
    can_fold: bool,
    has_call_check: bool,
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

fn decide_short_stack_premium(c: &ShortStackCtx) -> Option<(u8, GuardId)> {
    if c.call_only_allin && c.can_call {
        Some((c.call_action, GuardId::ShortStackNashPush))
    } else if let Some(sa) = c.shove_action {
        Some((sa, GuardId::ShortStackNashPush))
    } else if c.can_call {
        Some((c.call_action, GuardId::ShortStackNashPush))
    } else {
        None
    }
}

fn decide_short_stack_mid_tier(c: &ShortStackCtx) -> Option<(u8, GuardId)> {
    let pf = PreflopHand(c.bucket);
    let is_multiway_unopened =
        c.active_opponents >= 2 && c.to_call > 0 && c.to_call <= c.bb && c.pot <= c.bb * 2;
    if c.to_call == 0 {
        if pf.is_pair_or_suited_ace_broadway()
            && let Some(sa) = c.shove_action
        {
            return Some((sa, GuardId::ShortStackBbIsoPush));
        }
        if c.has_call_check {
            return Some((CALL_CHECK, GuardId::ShortStackBbFreeCheck));
        }
    } else if is_multiway_unopened {
        if c.pf_tier <= super::multiway::max_open_tier_6max(c.seat_pos)
            && c.my_chips <= c.max_open_push_bb * c.bb
            && let Some(sa) = c.shove_action
        {
            return Some((sa, GuardId::ShortStackNashPush));
        }
        if c.can_fold {
            return Some((FOLD, GuardId::ShortStackFold));
        }
    } else if c.to_call <= c.bb / 2 && c.pot <= c.bb * 2 && c.my_chips <= c.max_open_push_bb * c.bb
    {
        if let Some(sa) = c.shove_action {
            return Some((sa, GuardId::ShortStackNashPush));
        }
    } else if c.to_call <= c.bb && c.pot <= c.bb * 4 {
        if (pf.is_pair_or_suited_ace_broadway() || (c.pf_tier == 4 && c.my_chips <= c.bb * 7))
            && let Some(sa) = c.shove_action
        {
            return Some((sa, GuardId::ShortStackBb3BetShove));
        }
        if c.can_call
            && (c.active_opponents == 1 || (c.pot >= c.bb * 3 && c.to_call * 4 <= c.my_chips))
        {
            return Some((c.call_action, GuardId::ShortStackBbFlatCall));
        }
        if c.can_fold {
            return Some((FOLD, GuardId::ShortStackFold));
        }
    } else if if c.active_opponents == 1 {
        c.pot_odds <= 0.33
            || c.my_chips <= c.bb * 2
            || (c.to_call <= c.max_call_bb * c.bb && (c.pf_tier <= 5 || c.is_maniac))
    } else {
        let non_blind_offsuit_mw = c.seat_pos <= 3 && pf.is_offsuit();
        c.my_chips <= c.bb * 2
            || (c.pot_odds <= 0.33 && c.to_call * 3 < c.my_chips)
            || (!non_blind_offsuit_mw && c.to_call <= c.max_call_bb * c.bb && c.pf_tier <= 4)
    } {
        if c.active_opponents >= 2
            && c.to_call * 2 >= c.my_chips
            && !c.call_only_allin
            && let Some(sa) = c.shove_action
        {
            return Some((sa, GuardId::ShortStackNashPush));
        }
        if c.can_call {
            return Some((c.call_action, GuardId::ShortStackPricedInCall));
        }
    } else if c.can_fold {
        return Some((FOLD, GuardId::ShortStackFold));
    }
    None
}

fn decide_short_stack_low_tier(c: &ShortStackCtx) -> Option<(u8, GuardId)> {
    let pf = PreflopHand(c.bucket);
    let is_hu_sb_open = c.active_opponents == 1 && c.to_call <= c.bb / 2 && c.pot <= c.bb * 2;
    let is_multiway_unopened =
        c.active_opponents >= 2 && c.to_call > 0 && c.to_call <= c.bb && c.pot <= c.bb * 2;
    if is_multiway_unopened {
        if c.pf_tier <= super::multiway::max_open_tier_6max(c.seat_pos)
            && c.my_chips <= c.max_open_push_bb * c.bb
            && let Some(sa) = c.shove_action
        {
            return Some((sa, GuardId::ShortStackNashPush));
        }
        if c.can_fold {
            return Some((FOLD, GuardId::ShortStackFold));
        }
        return None;
    }
    if c.to_call > 0
        && c.to_call <= c.bb / 2
        && c.pot <= c.bb * 2
        && (c.my_chips <= c.max_open_push_bb * c.bb
            || (c.active_opponents == 1 && c.my_chips <= c.bb * 2)
            || (c.active_opponents == 1
                && c.my_chips <= c.bb * 3
                && c.bucket != PreflopHand::SEVEN_TWO_O))
    {
        if let Some(sa) = c.shove_action {
            return Some((sa, GuardId::ShortStackNashPush));
        }
    } else if c.to_call > 0
        && ((!is_hu_sb_open
            && c.pot_odds <= 0.28
            && c.pf_tier <= 6
            && (c.active_opponents == 1 || (c.pot > c.bb * 2 && c.to_call * 4 <= c.my_chips)))
            || (c.active_opponents == 1
                && !is_hu_sb_open
                && c.to_call <= c.bb
                && c.pot <= c.bb * 3
                && c.pot_odds <= 0.28
                && (c.pf_tier <= 7 || (c.my_chips <= c.bb * 7 && c.bucket < PreflopHand::T7O)))
            || (!is_hu_sb_open
                && c.pot_odds <= 0.22
                && (c.pf_tier <= 6 || c.to_call <= c.bb * 2)
                && (c.active_opponents == 1 || (c.pot > c.bb * 2 && c.to_call * 4 <= c.my_chips)))
            || c.my_chips <= c.bb * 2
            || (c.is_maniac && c.to_call <= c.max_call_bb * c.bb && c.pf_tier <= 6))
    {
        if c.can_call {
            return Some((c.call_action, GuardId::ShortStackPricedInCall));
        }
    } else if c.to_call == 0 && c.has_call_check {
        return Some((CALL_CHECK, GuardId::ShortStackBbFreeCheck));
    } else if is_hu_sb_open && pf.is_pair_or_suited() && c.pf_tier <= 7 && !c.is_maniac {
        return None;
    } else if c.can_fold {
        return Some((FOLD, GuardId::ShortStackFold));
    }
    None
}
