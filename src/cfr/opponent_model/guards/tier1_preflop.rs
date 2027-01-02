/*! Priority Tier 1 (Preflop): Button Steals, Short-Stack Traps & Linear 3-Bets */
use super::{
    context::GuardContext,
    guard_id::{GuardId, GuardSet},
    helpers::{action_idx, drain_action_frac, drain_where_to, first_action_idx, zero_and_sum},
};
use crate::{
    cfr::{
        abstraction::{PreflopHand, nash_open_push_max_bb, preflop_strength_tier},
        opponent_model::tracker::OpponentTracker,
    },
    game::config::{ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT},
};

impl OpponentTracker {
    pub(super) fn apply_preflop_steal_and_trap(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if !ctx.is_preflop {
            return;
        }
        let effective_hyper_agg =
            ctx.profile.is_hyper_aggressor && !ctx.is_passive_postflop_aggressor;
        let max_steal_tier = if effective_hyper_agg {
            if ctx.active_opponents == 1 {
                if ctx.profile.is_extreme_shove_bot {
                    4
                } else {
                    5
                }
            } else {
                3
            }
        } else if ctx.active_opponents == 1 {
            6
        } else if ctx.active_opponents == 2 {
            4
        } else {
            3
        };
        let steal_max_call = ctx.bb / 2;
        let pf_tier_now = preflop_strength_tier(ctx.bucket);

        let pf = ctx.preflop_hand;
        if (10..=19).contains(&ctx.eff_stack_bb)
            && ctx.to_call > 0
            && ctx.to_call <= steal_max_call
            && ctx.profile.is_hyper_aggressor
            && pf_tier_now <= 5
            && ctx.bucket >= PreflopHand::TT
            && nash_open_push_max_bb(ctx.bucket, ctx.active_opponents) + 2 >= ctx.eff_stack_bb
            && self.is_guard_enabled(GuardId::PfButtonSteal)
        {
            if drain_where_to(probs, ctx.legal_actions, ALL_IN, |_, a, _| {
                if a == CALL_CHECK || (RAISE_MIN..ALL_IN).contains(&a) {
                    0.85
                } else {
                    0.0
                }
            }) {
                reasons.insert(GuardId::PfButtonSteal);
            }
        } else if (25..=40).contains(&ctx.eff_stack_bb)
            && ctx.to_call > 0
            && ctx.to_call <= steal_max_call
            && ctx.profile.is_hyper_aggressor
            && pf_tier_now == 1
            && pf.is_aa_or_kk()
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
                    || (pf_tier_now == 3
                        && (ctx.profile.is_hyper_aggressor || ctx.eff_stack_bb <= 16)))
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
                && (ctx.eff_stack_bb > 20 || pf_tier_now <= 2)
                && !(ctx.eff_stack_bb <= 24
                    && ctx.to_call * 2 >= ctx.bb * 3
                    && pf_tier_now >= 3
                    && pf.is_offsuit())
                && self.total_hands >= 8
                && self.sb_total_hands >= 6
                && self.sb_pfr_ratio() >= 0.65
                && (pf_tier_now <= 3
                    || ((pf_tier_now == 4 && ctx.bucket <= PreflopHand::T9S)
                        || pf.is_suited_wheel_ace()
                        || pf.is_bb_3bet_suited_connector()))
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
            || ctx.eff_stack_bb > 25
            || ctx.profile.is_passive_station
        {
            return;
        }
        let Some(min_i) = action_idx(ctx.legal_actions, RAISE_MIN) else {
            return;
        };
        probs[min_i] += zero_and_sum(probs, ctx.legal_actions, |a| {
            a == RAISE_THIRD_POT || a == RAISE_HALF_POT
        });
    }

    fn apply_sb_aggressor_limp_trap(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if drain_where_to(probs, ctx.legal_actions, CALL_CHECK, |_, a, p| {
            if a >= RAISE_MIN {
                0.85
            } else if a == FOLD && p > 0.05 {
                0.70
            } else {
                0.0
            }
        }) {
            reasons.insert(GuardId::PfSbAggressorTrap);
        }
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
        /* Preserve converged v7_20b HU SB mixed equilibrium vs neutral/balanced opponents;
         * intervene only for tight/passive/station exploits, BB limper ISOs, short-stack
         * push/raises, or overly passive Tier 1-2 premiums. */
        let passive_mass = fold_idx.map_or(0.0, |i| probs[i]) + call_idx.map_or(0.0, |i| probs[i]);
        let is_short_nash_sb = ctx.to_call > 0
            && (10..=19).contains(&ctx.eff_stack_bb)
            && ctx.bucket >= PreflopHand::TT
            && nash_open_push_max_bb(ctx.bucket, ctx.active_opponents) >= ctx.eff_stack_bb;
        let should_trigger = if ctx.to_call > 0 {
            ctx.profile.is_tight_passive_bb
                || ctx.profile.is_passive_station
                || (pf_tier_now <= 2
                    && (passive_mass > 0.55 || call_idx.is_some_and(|i| probs[i] > 0.05)))
                || is_short_nash_sb
        } else {
            ctx.profile.is_frequent_sb_limper
                || (self.sb_total_hands >= 4 && self.sb_limp_ratio() > 0.25)
                || ctx.profile.is_passive_station
        };
        if !should_trigger {
            return;
        }
        let is_deep_hu_tier6_sb = ctx.active_opponents == 1
            && pf_tier_now == 6
            && ctx.eff_stack_bb > 15
            && (!ctx.profile.is_hyper_aggressor || ctx.is_passive_postflop_aggressor);
        reasons.insert(GuardId::PfButtonSteal);
        if (pf_tier_now <= 4 || ctx.profile.is_tight_passive_bb || ctx.profile.is_passive_station)
            && let Some(f_i) = fold_idx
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
                && ctx.bucket >= PreflopHand::TT
                && nash_open_push_max_bb(ctx.bucket, ctx.active_opponents) >= ctx.eff_stack_bb
                && let Some(ai_i) = action_idx(ctx.legal_actions, ALL_IN)
            {
                let s = probs[r_i] * 0.55;
                probs[r_i] -= s;
                probs[ai_i] += s;
            }
        } else if let Some(c_i) = call_idx {
            let allow_tier6_iso = ctx.active_opponents == 1
                && ctx.profile.is_frequent_sb_limper
                && ctx.eff_stack_bb > 12
                && pf_tier_now == 6
                && ctx.preflop_hand.is_limp_punish_candidate();
            let limp_shift = if pf_tier_now <= 3 {
                0.55
            } else if pf_tier_now <= 5 && ctx.profile.is_frequent_sb_limper {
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

    fn apply_short_3bet_resteal_shove(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if drain_where_to(probs, ctx.legal_actions, ALL_IN, |_, a, _| {
            if a == RAISE_MIN || a == RAISE_THIRD_POT {
                0.70
            } else if a == CALL_CHECK && ctx.eff_stack_bb <= 16 {
                0.45
            } else {
                0.0
            }
        }) {
            reasons.insert(GuardId::PfButtonSteal);
        }
    }

    fn apply_fold_to_3bet_exploit(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let Some(r_i) = first_action_idx(ctx.legal_actions, &[RAISE_MIN, RAISE_THIRD_POT]) else {
            return;
        };
        let shifted = drain_action_frac(probs, ctx.legal_actions, CALL_CHECK, 0.30)
            + drain_action_frac(probs, ctx.legal_actions, FOLD, 0.25);
        if shifted > 0.0 {
            probs[r_i] += shifted;
            reasons.insert(GuardId::PfButtonSteal);
        }
    }

    fn apply_hu_linear_bb_3bet(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let sizing_order: &[u8] = if ctx.eff_stack_bb > 0 && ctx.eff_stack_bb <= 35 {
            &[RAISE_MIN, RAISE_THIRD_POT]
        } else {
            &[RAISE_THIRD_POT, RAISE_MIN]
        };
        let Some(r_i) = first_action_idx(ctx.legal_actions, sizing_order) else {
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
}
