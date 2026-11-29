/*! Priority Tier 1: Soft Value / Sizing Shifts, Button Steals & River Nut Blocker Bluffs */
use super::super::tracker::OpponentTracker;
use super::context::GuardContext;
use super::guard_id::{GuardId, GuardSet};
use super::helpers::{action_idx, apply_pot_commit_rescue, drain_action_frac, first_action_idx};
use crate::cfr::abstraction::{
    BUCKET_FLUSH_MIN, BUCKET_OVERPAIR_MIN, BUCKET_TRIPS_MIN, BoardFlushTexture, PostflopBucket,
    detect_board_texture, nash_open_push_max_bb, preflop_strength_tier,
};
use crate::game::config::{
    ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT, ROUND_FLOP, ROUND_RIVER,
    ROUND_TURN,
};

impl OpponentTracker {
    pub(super) fn apply_tier1_soft_boosts(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.is_passive_station && self.is_guard_enabled(GuardId::PassiveStationBoost) {
            reasons.insert(GuardId::PassiveStationBoost);
            Self::apply_passive_station_boost(probs, ctx);
        }

        apply_pot_commit_rescue(self, probs, ctx, reasons, GuardId::PotCommitEarly, true);
        self.apply_preflop_steal_and_trap(probs, ctx, reasons);
        self.apply_river_nut_blocker_bluff(probs, ctx, reasons);
        self.apply_capped_range_initiative_stabs(probs, ctx, reasons);
        self.apply_flop_wet_set_value(probs, ctx, reasons);
        self.apply_flop_value_check_raise(probs, ctx, reasons);
        self.apply_polarized_value_and_draw_sizing(probs, ctx, reasons);
        self.apply_river_thin_value_boost(probs, ctx, reasons);
        self.apply_low_spr_strong_hand_value_floor(probs, ctx, reasons);
    }

    fn apply_preflop_steal_and_trap(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if !ctx.is_preflop {
            return;
        }
        let effective_hyper_agg = ctx.is_hyper_aggressor && !ctx.is_passive_postflop_aggressor;
        let max_steal_tier = if effective_hyper_agg {
            if ctx.active_opponents == 1 { 5 } else { 3 }
        } else if ctx.active_opponents == 1 {
            6
        } else if ctx.active_opponents == 2 {
            4
        } else {
            3
        };
        let steal_max_call = ctx.bb / 2;
        let pf_tier_now = preflop_strength_tier(ctx.bucket);

        if (10..=19).contains(&ctx.eff_stack_bb)
            && ctx.to_call > 0
            && ctx.to_call <= steal_max_call
            && ctx.is_hyper_aggressor
            && pf_tier_now <= 5
            && ctx.bucket >= 4
            && nash_open_push_max_bb(ctx.bucket, ctx.active_opponents) + 2 >= ctx.eff_stack_bb
            && self.is_guard_enabled(GuardId::PfButtonSteal)
        {
            if let Some(ai_i) = action_idx(ctx.legal_actions, ALL_IN) {
                reasons.insert(GuardId::PfButtonSteal);
                let mut shifted = 0.0f64;
                for (i, &a) in ctx.legal_actions.iter().enumerate() {
                    if a == CALL_CHECK || (RAISE_MIN..ALL_IN).contains(&a) {
                        let s = probs[i] * 0.85;
                        probs[i] -= s;
                        shifted += s;
                    }
                }
                probs[ai_i] += shifted;
            }
        } else if (20..=45).contains(&ctx.eff_stack_bb)
            && ctx.to_call > 0
            && ctx.to_call <= steal_max_call
            && ctx.is_hyper_aggressor
            && pf_tier_now == 1
            && (ctx.bucket <= 1 || (ctx.bucket == 2 && self.smoothed_pfr() >= 0.45))
            && self.is_guard_enabled(GuardId::PfSbAggressorTrap)
        {
            Self::apply_sb_aggressor_limp_trap(probs, ctx, reasons);
        } else {
            if self.is_guard_enabled(GuardId::PfButtonSteal) {
                Self::compact_hu_sb_open_sizing(probs, ctx);
            }
            if ctx.to_call <= steal_max_call
                && pf_tier_now <= max_steal_tier
                && self.is_guard_enabled(GuardId::PfButtonSteal)
            {
                self.apply_sb_button_steal_shift(probs, ctx, pf_tier_now, reasons);
            } else if ctx.active_opponents == 1
                && ctx.to_call > steal_max_call
                && ctx.to_call <= ctx.bb * 3
                && (10..=20).contains(&ctx.eff_stack_bb)
                && (pf_tier_now <= 2
                    || (pf_tier_now == 3 && (ctx.is_hyper_aggressor || ctx.eff_stack_bb <= 16)))
                && self.is_guard_enabled(GuardId::PfButtonSteal)
            {
                Self::apply_short_3bet_resteal_shove(probs, ctx, reasons);
            } else if ctx.active_opponents == 1
                && ctx.to_call > steal_max_call
                && ctx.to_call <= ctx.bb * 3
                && self.faced_3bet_count >= 3
                && self.fold_to_3bet_ratio() > 0.60
                && (2..=4).contains(&pf_tier_now)
                && self.is_guard_enabled(GuardId::PfButtonSteal)
            {
                Self::apply_fold_to_3bet_exploit(probs, ctx, reasons);
            } else if ctx.active_opponents == 1
                && ctx.to_call > steal_max_call
                && ctx.to_call <= ctx.bb * 3
                && ctx.eff_stack_bb > 20
                && self.total_hands >= 8
                && (self.smoothed_pfr() >= 0.42
                    || (self.sb_total_hands >= 5 && self.sb_pfr_ratio() >= 0.58))
                && (self.faced_3bet_count < 3 || self.fold_to_3bet_ratio() >= 0.30)
                && (pf_tier_now <= 3
                    || ((22..=24).contains(&ctx.bucket)
                        && (self.smoothed_pfr() >= 0.44
                            || (self.sb_total_hands >= 5 && self.sb_pfr_ratio() >= 0.58)))
                    || (self.sb_total_hands >= 6
                        && self.sb_pfr_ratio() >= 0.68
                        && pf_tier_now == 4
                        && ctx.bucket <= 55))
                && self.is_guard_enabled(GuardId::PfButtonSteal)
            {
                self.apply_hu_linear_bb_3bet(probs, ctx, reasons);
            }
        }
    }

    fn compact_hu_sb_open_sizing(probs: &mut [f64], ctx: &GuardContext<'_>) {
        if ctx.active_opponents != 1
            || ctx.to_call == 0
            || ctx.to_call > ctx.bb / 2
            || ctx.pot > ctx.bb * 2
            || ctx.eff_stack_bb <= 15
            || ctx.is_passive_station
        {
            return;
        }
        let Some(min_i) = action_idx(ctx.legal_actions, RAISE_MIN) else {
            return;
        };
        let mut shifted = 0.0f64;
        for (i, &a) in ctx.legal_actions.iter().enumerate() {
            if a == RAISE_THIRD_POT || a == RAISE_HALF_POT {
                shifted += probs[i];
                probs[i] = 0.0;
            }
        }
        probs[min_i] += shifted;
    }

    fn apply_sb_aggressor_limp_trap(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) else {
            return;
        };
        reasons.insert(GuardId::PfSbAggressorTrap);
        let mut shifted = 0.0f64;
        for (i, &a) in ctx.legal_actions.iter().enumerate() {
            if a >= RAISE_MIN {
                shifted += probs[i] * 0.85;
                probs[i] *= 0.15;
            } else if a == FOLD && probs[i] > 0.05 {
                shifted += probs[i] * 0.70;
                probs[i] *= 0.30;
            }
        }
        probs[c_i] += shifted;
    }

    fn apply_sb_button_steal_shift(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        pf_tier_now: u8,
        reasons: &mut GuardSet,
    ) {
        let fold_idx = action_idx(ctx.legal_actions, FOLD);
        let call_idx = action_idx(ctx.legal_actions, CALL_CHECK);
        let Some(r_i) = first_action_idx(ctx.legal_actions, &[RAISE_MIN, RAISE_THIRD_POT]) else {
            return;
        };
        /* Only intervene when the raw strategy is overly passive or SB holds Tier <= 4 (or deep Tier 5/6 HU); leave strong blueprint raises untouched. */
        let passive_mass = fold_idx.map_or(0.0, |i| probs[i]) + call_idx.map_or(0.0, |i| probs[i]);
        let is_deep_hu_tier6_sb = ctx.active_opponents == 1
            && pf_tier_now == 6
            && ctx.eff_stack_bb > 15
            && (!ctx.is_hyper_aggressor || ctx.is_passive_postflop_aggressor);
        let force_sb_open_tier = ctx.to_call > 0
            && (pf_tier_now <= 4
                || (pf_tier_now == 5 && ctx.eff_stack_bb > 15)
                || is_deep_hu_tier6_sb);
        if !(force_sb_open_tier
            || passive_mass > 0.55
            || ctx.is_passive_station
            || ctx.is_tight_passive_bb)
        {
            return;
        }
        reasons.insert(GuardId::PfButtonSteal);
        if let Some(f_i) = fold_idx
            && probs[f_i] > 0.05
        {
            probs[r_i] += probs[f_i] * 0.85;
            probs[f_i] *= 0.15;
        }
        if ctx.to_call > 0 {
            if let Some(c_i) = call_idx {
                let limp_shift = if ctx.active_opponents == 1
                    && ctx.eff_stack_bb > 15
                    && (pf_tier_now <= 5 || is_deep_hu_tier6_sb)
                {
                    1.0
                } else if pf_tier_now <= 3 {
                    0.98
                } else if pf_tier_now == 4 || (pf_tier_now == 5 && ctx.eff_stack_bb > 15) {
                    0.95
                } else {
                    0.55
                };
                let shifted = probs[c_i] * limp_shift;
                probs[r_i] += shifted;
                probs[c_i] -= shifted;
            }
            if (10..=19).contains(&ctx.eff_stack_bb)
                && ctx.bucket >= 4
                && nash_open_push_max_bb(ctx.bucket, ctx.active_opponents) >= ctx.eff_stack_bb
                && let Some(ai_i) = action_idx(ctx.legal_actions, ALL_IN)
            {
                let s = probs[r_i] * 0.55;
                probs[r_i] -= s;
                probs[ai_i] += s;
            }
        } else if let Some(c_i) = call_idx {
            let allow_tier6_iso = ctx.active_opponents == 1
                && ctx.is_frequent_sb_limper
                && ctx.eff_stack_bb > 12
                && pf_tier_now == 6
                && (ctx.bucket <= 117
                    || matches!(ctx.bucket, 125 | 134 | 141 | 148 | 154 | 159 | 163));
            let limp_shift = if pf_tier_now <= 3 {
                0.55
            } else if pf_tier_now <= 5 && ctx.is_frequent_sb_limper {
                0.50
            } else if pf_tier_now <= 5 && self.sb_total_hands >= 4 && self.sb_limp_ratio() > 0.25 {
                0.40
            } else if allow_tier6_iso {
                0.35
            } else {
                0.0
            };
            if limp_shift > 0.0 {
                let shifted = probs[c_i] * limp_shift;
                probs[r_i] += shifted;
                probs[c_i] -= shifted;
            }
        }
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

    fn apply_short_3bet_resteal_shove(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let Some(ai_i) = action_idx(ctx.legal_actions, ALL_IN) else {
            return;
        };
        reasons.insert(GuardId::PfButtonSteal);
        let mut shifted = 0.0f64;
        for (i, &a) in ctx.legal_actions.iter().enumerate() {
            if a == RAISE_MIN || a == RAISE_THIRD_POT {
                let s = probs[i] * 0.70;
                probs[i] -= s;
                shifted += s;
            } else if a == CALL_CHECK && ctx.eff_stack_bb <= 16 {
                let s = probs[i] * 0.45;
                probs[i] -= s;
                shifted += s;
            }
        }
        probs[ai_i] += shifted;
    }

    fn apply_fold_to_3bet_exploit(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let Some(r_i) = first_action_idx(ctx.legal_actions, &[RAISE_MIN, RAISE_THIRD_POT]) else {
            return;
        };
        reasons.insert(GuardId::PfButtonSteal);
        probs[r_i] += drain_action_frac(probs, ctx.legal_actions, CALL_CHECK, 0.30)
            + drain_action_frac(probs, ctx.legal_actions, FOLD, 0.25);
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

    fn apply_capped_range_initiative_stabs(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.is_preflop
            || ctx.active_opponents != 1
            || ctx.to_call != 0
            || ctx.is_passive_station
            || ctx.is_sticky_caller
            || ctx.is_four_board_danger
            || !self.is_guard_enabled(GuardId::PostCappedRangeStab)
        {
            return;
        }
        let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) else {
            return;
        };
        if ctx.round == ROUND_FLOP
            && ctx.is_hu_srp_ip_cbet
            && ctx.pot <= ctx.bb * 6
            && !ctx.is_three_flush
            && (self.flop_cbet_faced < 3 || self.smoothed_flop_fold_to_cbet() >= 0.34)
            && (ctx.bucket >= PostflopBucket::STRONG_OVERCARDS_MIN as usize
                || (ctx.is_paired_board && ctx.bucket >= 4))
            && probs[c_i] > 0.40
            && let Some(m_i) = action_idx(ctx.legal_actions, RAISE_MIN)
        {
            let shift = probs[c_i] * 0.50;
            probs[c_i] -= shift;
            probs[m_i] += shift;
            reasons.insert(GuardId::PostCappedRangeStab);
        } else if ctx.round == ROUND_TURN
            && ctx.is_hu_turn_ip_delayed
            && ctx.pot <= ctx.bb * 6
            && !ctx.is_three_flush
            && ctx.bucket >= PostflopBucket::STRONG_OVERCARDS_MIN as usize
            && (self.total_actions() < 8 || self.smoothed_fold_ratio() >= 0.30)
            && probs[c_i] > 0.45
            && let Some(t_i) = first_action_idx(ctx.legal_actions, &[RAISE_THIRD_POT, RAISE_MIN])
        {
            let shift = probs[c_i] * 0.45;
            probs[c_i] -= shift;
            probs[t_i] += shift;
            reasons.insert(GuardId::PostCappedRangeStab);
        } else if ctx.round == ROUND_RIVER
            && ctx.turn_checked_through
            && ctx.pot <= ctx.bb * 10
            && !(ctx.is_paired_board && ctx.pot >= ctx.bb * 8)
            && (ctx.my_chips == 0 || ctx.my_chips > ctx.pot * 2)
            && ctx.post_bucket.is_pure_rag_air()
            && (self.total_actions() < 8 || self.smoothed_fold_ratio() >= 0.30)
            && probs[c_i] > 0.50
        {
            let target_idx = if ctx.is_paired_board || ctx.pot < ctx.bb * 8 {
                first_action_idx(ctx.legal_actions, &[RAISE_THIRD_POT, RAISE_MIN])
            } else {
                first_action_idx(ctx.legal_actions, &[RAISE_MIN, RAISE_THIRD_POT])
            };
            if let Some(t_i) = target_idx {
                let shift = probs[c_i] * 0.42;
                probs[c_i] -= shift;
                probs[t_i] += shift;
                reasons.insert(GuardId::PostCappedRangeStab);
            }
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
        let tp_idx = action_idx(ctx.legal_actions, RAISE_THIRD_POT);
        let hp_idx = action_idx(ctx.legal_actions, RAISE_HALF_POT);
        let shift = probs[c_i] * 0.65;
        match (tp_idx, hp_idx) {
            (Some(t_i), Some(h_i)) => {
                reasons.insert(GuardId::FlopWetSetValue);
                probs[c_i] -= shift;
                probs[t_i] += shift * 0.50;
                probs[h_i] += shift * 0.50;
            }
            (Some(t_i), None) => {
                reasons.insert(GuardId::FlopWetSetValue);
                probs[c_i] -= shift;
                probs[t_i] += shift;
            }
            (None, Some(h_i)) => {
                reasons.insert(GuardId::FlopWetSetValue);
                probs[c_i] -= shift;
                probs[h_i] += shift;
            }
            (None, None) => {}
        }
    }

    fn apply_hu_linear_bb_3bet(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let Some(r_i) = first_action_idx(ctx.legal_actions, &[RAISE_THIRD_POT, RAISE_MIN]) else {
            return;
        };
        let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) else {
            return;
        };
        let shift_frac = if self.sb_total_hands >= 6 && self.sb_pfr_ratio() >= 0.68 {
            0.50
        } else {
            0.35
        };
        let shift = probs[c_i] * shift_frac;
        if shift > 0.01 {
            reasons.insert(GuardId::PfButtonSteal);
            probs[c_i] -= shift;
            probs[r_i] += shift;
        }
    }

    fn apply_flop_value_check_raise(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let pb = ctx.post_bucket;
        let is_aggro_opp = ctx.is_known_maniac || ctx.is_overbet_bluffer || ctx.is_hyper_aggressor;
        let eligible_hand = ctx.bucket >= 48
            || (ctx.bucket >= 47 && !ctx.is_paired_board)
            || pb.is_combo_draw()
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
            let shift = probs[c_i] * 0.40;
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
            && !ctx.is_passive_station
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
        let turn_river_eligible = ctx.round >= ROUND_TURN
            && !(ctx.is_paired_board && ctx.bucket < BUCKET_TRIPS_MIN)
            && (!ctx.is_dangerous_board
                || pb.as_u8() >= PostflopBucket::CLEAN_UNPAIRED_STRAIGHT_MIN)
            && !pb.is_board_chop_or_idiot_straight()
            && (ctx.bucket >= BUCKET_TRIPS_MIN
                || (!ctx.is_paired_board
                    && !ctx.is_dangerous_board
                    && pb.as_u8() >= PostflopBucket::CLEAN_TWO_PAIR_MIN));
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
            || ctx.is_passive_station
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
