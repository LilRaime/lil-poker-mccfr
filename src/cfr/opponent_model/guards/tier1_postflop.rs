/*! Priority Tier 1 (Postflop): Value Sizing Shifts, Check-Raises & River Nut Blocker Bluffs */
use super::super::tracker::OpponentTracker;
use super::context::GuardContext;
use super::guard_id::{GuardId, GuardSet};
use super::helpers::{action_idx, apply_pot_commit_rescue, first_action_idx, split_mass_between};
use crate::{
    cfr::abstraction::{
        BUCKET_FLUSH_MIN, BUCKET_OVERPAIR_MIN, BUCKET_TRIPS_MIN, BoardFlushTexture, PostflopBucket,
        detect_board_texture,
    },
    game::config::{
        ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT, ROUND_FLOP,
        ROUND_RIVER, ROUND_TURN,
    },
};

impl OpponentTracker {
    pub(super) fn apply_tier1_soft_boosts(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.profile.is_passive_station && self.is_guard_enabled(GuardId::PassiveStationBoost) {
            reasons.insert(GuardId::PassiveStationBoost);
            Self::apply_passive_station_boost(probs, ctx);
        }

        apply_pot_commit_rescue(self, probs, ctx, reasons, GuardId::PotCommitEarly, true);
        self.apply_preflop_steal_and_trap(probs, ctx, reasons);
        self.apply_river_nut_blocker_bluff(probs, ctx, reasons);
        self.apply_flop_wet_set_value(probs, ctx, reasons);
        self.apply_flop_value_check_raise(probs, ctx, reasons);
        self.apply_polarized_value_and_draw_sizing(probs, ctx, reasons);
        self.apply_river_thin_value_boost(probs, ctx, reasons);
        self.apply_low_spr_strong_hand_value_floor(probs, ctx, reasons);
    }

    fn apply_low_spr_strong_hand_value_floor(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let is_low_spr_strong = ctx.my_chips > 0
            && ctx.pot > 0
            && ctx.my_chips * 20 <= ctx.pot * 13
            && ctx.bucket >= 46
            && !(ctx.is_three_flush && ctx.bucket < BUCKET_FLUSH_MIN)
            && !(ctx.is_paired_board && ctx.bucket < BUCKET_OVERPAIR_MIN);
        let is_3bet_pot_flop_overpair_plus = ctx.round == ROUND_FLOP
            && ctx.pot >= ctx.bb * 12
            && !ctx.is_three_flush
            && ctx.bucket >= BUCKET_OVERPAIR_MIN;
        if ctx.is_preflop
            || ctx.to_call != 0
            || ctx.is_four_board_danger
            || (!is_low_spr_strong && !is_3bet_pot_flop_overpair_plus)
            || !self.is_guard_enabled(GuardId::PostNutValueFloor)
        {
            return;
        }
        let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) else {
            return;
        };
        if is_low_spr_strong {
            if probs[c_i] <= 0.25 {
                return;
            }
            if let Some(t_i) = first_action_idx(
                ctx.legal_actions,
                &[ALL_IN, RAISE_HALF_POT, RAISE_THIRD_POT],
            ) {
                let shift = (probs[c_i] - 0.10).max(0.0) * 0.85;
                if shift > 0.0 {
                    reasons.insert(GuardId::PostNutValueFloor);
                    probs[c_i] -= shift;
                    probs[t_i] += shift;
                }
            }
        } else if probs[c_i] > 0.35
            && let Some(t_i) = first_action_idx(ctx.legal_actions, &[RAISE_THIRD_POT, RAISE_MIN])
        {
            let shift = (probs[c_i] - 0.15).max(0.0) * 0.75;
            if shift > 0.0 {
                reasons.insert(GuardId::PostNutValueFloor);
                probs[c_i] -= shift;
                probs[t_i] += shift;
            }
        }
    }

    fn apply_river_nut_blocker_bluff(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if !ctx.has_river_nut_blocker || !self.is_guard_enabled(GuardId::RiverNutBlockerBluff) {
            return;
        }
        let Some(r_i) = first_action_idx(ctx.legal_actions, &[RAISE_THIRD_POT, RAISE_MIN]) else {
            return;
        };
        reasons.insert(GuardId::RiverNutBlockerBluff);
        probs[r_i] = (probs[r_i] * 1.65).max(0.25);
        if let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) {
            probs[c_i] *= 0.65;
        }
        if let Some(f_i) = action_idx(ctx.legal_actions, FOLD) {
            probs[f_i] *= 0.50;
        }
    }

    fn apply_flop_wet_set_value(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.round != ROUND_FLOP
            || ctx.to_call != 0
            || !ctx.post_bucket.is_set_or_trips_redraw()
            || !self.is_guard_enabled(GuardId::FlopWetSetValue)
        {
            return;
        }
        let is_wet_flop = ctx.board.is_some_and(|b| {
            let t = detect_board_texture(b);
            t.flush_texture != BoardFlushTexture::Rainbow || t.is_connected
        });
        if !is_wet_flop {
            return;
        }
        let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) else {
            return;
        };
        if probs[c_i] <= 0.40 {
            return;
        }
        let has_target =
            first_action_idx(ctx.legal_actions, &[RAISE_THIRD_POT, RAISE_HALF_POT]).is_some();
        if has_target {
            let shift = probs[c_i] * 0.65;
            probs[c_i] -= shift;
            split_mass_between(
                probs,
                ctx.legal_actions,
                shift,
                RAISE_THIRD_POT,
                RAISE_HALF_POT,
                0.50,
            );
            reasons.insert(GuardId::FlopWetSetValue);
        }
    }

    fn apply_flop_value_check_raise(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let pb = ctx.post_bucket;
        let is_aggro_opp = ctx.profile.is_known_maniac
            || ctx.profile.is_overbet_bluffer
            || ctx.profile.is_hyper_aggressor;
        let is_frequent_cbettor = self.flop_cbet_opps >= 4 && self.flop_cbet_freq() >= 0.65;
        let eligible_hand = ctx.bucket >= 48
            || (ctx.bucket >= 47 && !ctx.is_paired_board)
            || pb.is_combo_draw()
            || (pb.is_nut_or_combo_draw()
                && ctx.to_call <= ctx.bb * 4
                && ctx.pot_odds <= 0.30
                && !ctx.is_paired_board)
            || (is_frequent_cbettor && ctx.bucket >= 46 && !ctx.is_paired_board)
            || (is_aggro_opp && pb.as_u8() >= PostflopBucket::DRY_WEAK_TOP_PAIR);
        if ctx.round != ROUND_FLOP
            || ctx.to_call <= 0
            || ctx.is_allin_call
            || ctx.is_three_flush
            || ctx.pot_odds > 0.34
            || (ctx.pot >= ctx.bb * 22 && ctx.bucket < BUCKET_OVERPAIR_MIN)
            || !eligible_hand
            || !self.is_guard_enabled(GuardId::FlopValueCheckRaise)
        {
            return;
        }
        let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) else {
            return;
        };
        let Some(r_i) = first_action_idx(ctx.legal_actions, &[RAISE_THIRD_POT, RAISE_MIN]) else {
            return;
        };
        if probs[c_i] > 0.50 {
            let shift_frac = if is_aggro_opp || is_frequent_cbettor || pb.is_nut_or_combo_draw() {
                0.45
            } else {
                0.40
            };
            let shift = probs[c_i] * shift_frac;
            probs[c_i] -= shift;
            probs[r_i] += shift;
            reasons.insert(GuardId::FlopValueCheckRaise);
        }
    }

    fn apply_polarized_value_and_draw_sizing(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.is_preflop
            || ctx.to_call != 0
            || ctx.is_four_board_danger
            || ctx.is_three_flush
            || !self.is_guard_enabled(GuardId::PostPolarizedValueSizing)
        {
            return;
        }
        let pb = ctx.post_bucket;
        if ctx.round == ROUND_FLOP
            && !ctx.profile.is_passive_station
            && (pb.is_nut_or_combo_draw() || (pb.is_non_nut_draw() && ctx.pot < ctx.bb * 8))
            && let Some(hp_i) =
                first_action_idx(ctx.legal_actions, &[RAISE_HALF_POT, RAISE_THIRD_POT])
        {
            let mut shifted = 0.0f64;
            if let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK)
                && probs[c_i] > 0.35
            {
                let s = probs[c_i] * 0.40;
                probs[c_i] -= s;
                shifted += s;
            }
            if let Some(m_i) = action_idx(ctx.legal_actions, RAISE_MIN)
                && m_i != hp_i
            {
                let s = probs[m_i] * 0.40;
                probs[m_i] -= s;
                shifted += s;
            }
            if shifted > 0.0 {
                probs[hp_i] += shifted;
                reasons.insert(GuardId::PostPolarizedValueSizing);
            }
            return;
        }
        let turn_river_eligible = !ctx.from_subgame
            && ctx.round >= ROUND_TURN
            && !pb.is_board_chop_or_idiot_straight()
            && (ctx.bucket >= BUCKET_TRIPS_MIN
                || (!ctx.is_paired_board
                    && !ctx.is_dangerous_board
                    && pb.as_u8() >= PostflopBucket::CLEAN_TWO_PAIR_MIN))
            && (!ctx.is_dangerous_board
                || pb.as_u8() >= PostflopBucket::CLEAN_UNPAIRED_STRAIGHT_MIN);
        if turn_river_eligible && let Some(hp_i) = action_idx(ctx.legal_actions, RAISE_HALF_POT) {
            let mut shifted = 0.0f64;
            if let Some(m_i) = action_idx(ctx.legal_actions, RAISE_MIN) {
                let frac = if ctx.round == ROUND_RIVER
                    && ctx.bucket >= BUCKET_TRIPS_MIN
                    && !ctx.is_dangerous_board
                {
                    0.65
                } else {
                    0.45
                };
                let s = probs[m_i] * frac;
                probs[m_i] -= s;
                shifted += s;
            }
            if let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK)
                && probs[c_i] > 0.30
            {
                let s = probs[c_i] * 0.30;
                probs[c_i] -= s;
                shifted += s;
            }
            if shifted > 0.0 {
                probs[hp_i] += shifted;
                reasons.insert(GuardId::PostPolarizedValueSizing);
            }
        }
    }

    fn apply_river_thin_value_boost(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.round != ROUND_RIVER
            || ctx.to_call != 0
            || ctx.profile.is_passive_station
            || ctx.is_three_flush
            || ctx.is_four_board_danger
            || !self.is_guard_enabled(GuardId::RiverThinValueBet)
        {
            return;
        }
        let pb = ctx.post_bucket;
        let is_clean_mid_pair = pb.is_clean_mid_pair()
            && !ctx.is_paired_board
            && !ctx.is_dangerous_board
            && ctx.pot <= ctx.bb * 16;
        let is_strong_tp_or_two_pair = pb.is_thin_value_tp_or_two_pair()
            && (!ctx.is_paired_board || ctx.bucket >= BUCKET_OVERPAIR_MIN)
            && (!ctx.is_dangerous_board || ctx.bucket >= BUCKET_OVERPAIR_MIN)
            && ctx.pot <= ctx.bb * 24;
        if !is_clean_mid_pair && !is_strong_tp_or_two_pair {
            return;
        }
        let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) else {
            return;
        };
        let target_idx = if is_strong_tp_or_two_pair {
            first_action_idx(ctx.legal_actions, &[RAISE_THIRD_POT, RAISE_MIN])
        } else {
            action_idx(ctx.legal_actions, RAISE_MIN)
        };
        let Some(r_i) = target_idx else {
            return;
        };
        let check_thresh = if is_strong_tp_or_two_pair { 0.45 } else { 0.50 };
        let shift_frac = if is_strong_tp_or_two_pair { 0.50 } else { 0.45 };
        if probs[c_i] > check_thresh {
            let shift = probs[c_i] * shift_frac;
            probs[c_i] -= shift;
            probs[r_i] += shift;
            reasons.insert(GuardId::RiverThinValueBet);
        }
    }
}
