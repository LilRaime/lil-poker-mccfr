/*! Priority Tier 2A: Preflop Open/Steal Discipline & Guard Orchestration */
mod caps;
mod defense;

use super::{
    context::GuardContext,
    guard_id::{GuardId, GuardSet},
    helpers::{
        action_idx, first_action_idx, force_action, shift_action_to, shift_where_to_check_floor,
    },
};
use crate::{
    cfr::{
        abstraction::{PreflopHand, nash_open_push_max_bb, preflop_strength_tier},
        opponent_model::tracker::OpponentTracker,
    },
    game::config::{ALL_IN, CALL_CHECK, FOLD, RAISE_MIN, RAISE_THIRD_POT},
};

impl OpponentTracker {
    pub(super) fn apply_preflop_discipline_guard(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let pf_tier = preflop_strength_tier(ctx.bucket);
        if !Self::apply_sb_open_discipline(probs, ctx, pf_tier, reasons) {
            Self::apply_preflop_facing_raise_discipline(probs, ctx, pf_tier, reasons);
        }
        Self::apply_preflop_pair_and_jam_caps(probs, ctx, pf_tier, reasons);
    }

    fn apply_sb_open_discipline(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        pf_tier: u8,
        reasons: &mut GuardSet,
    ) -> bool {
        let is_sb_open = ctx.active_opponents == 1
            && ctx.to_call > 0
            && ctx.to_call <= ctx.bb / 2
            && ctx.pot <= ctx.bb * 2;
        let max_nash_bb = ctx.effective_nash_call_bb;
        let short_nash_call_ok = (ctx.is_allin_call
            || !ctx.can_raise
            || (ctx.is_short_stack && ctx.to_call >= ctx.bb * 6))
            && ctx.to_call > 0
            && ctx.to_call <= max_nash_bb * ctx.bb
            && pf_tier <= 5;

        let pf = ctx.preflop_hand;
        let allow_hu_bb_tier6_iso = ctx.active_opponents == 1
            && ctx.profile.is_frequent_sb_limper
            && ctx.eff_stack_bb > 12
            && pf_tier == 6
            && pf.is_limp_punish_candidate();

        if ctx.to_call == 0 && pf_tier >= 6 && !allow_hu_bb_tier6_iso {
            if shift_where_to_check_floor(probs, ctx.legal_actions, |a| a >= RAISE_MIN, 0.95) {
                reasons.insert(GuardId::PfDisciplineGuard);
            }
            true
        } else if short_nash_call_ok {
            shift_action_to(probs, ctx.legal_actions, FOLD, &[CALL_CHECK, ALL_IN]);
            true
        } else if is_sb_open
            && !ctx.profile.is_tight_passive_bb
            && ((ctx.profile.is_extreme_shove_bot && pf_tier >= 6)
                || (ctx.eff_stack_bb <= 35
                    && ctx.profile.is_known_maniac
                    && (pf_tier == 8
                        || (pf_tier == 7
                            && ctx.bucket >= PreflopHand::Q5O
                            && ctx.eff_stack_bb <= 25))))
            && nash_open_push_max_bb(ctx.bucket, ctx.active_opponents) < ctx.eff_stack_bb
        {
            if force_action(probs, ctx.legal_actions, FOLD) {
                reasons.insert(GuardId::PfDisciplineGuard);
            }
            true
        } else if is_sb_open
            && ctx.profile.is_hyper_aggressor
            && pf_tier == 6
            && ctx.eff_stack_bb > 15
        {
            reasons.insert(GuardId::PfDisciplineGuard);
            if let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) {
                let limp_w = probs[c_i];
                probs[c_i] = 0.0;
                if (pf.is_playable_offsuit_broadway_or_better()
                    || ctx.is_passive_postflop_aggressor)
                    && let Some(r_i) =
                        first_action_idx(ctx.legal_actions, &[RAISE_MIN, RAISE_THIRD_POT])
                {
                    probs[r_i] += limp_w;
                } else if let Some(f_i) = action_idx(ctx.legal_actions, FOLD) {
                    probs[f_i] += limp_w;
                }
            }
            if !pf.is_playable_offsuit_broadway_or_better()
                && !ctx.is_passive_postflop_aggressor
                && let Some(r_i) = action_idx(ctx.legal_actions, RAISE_MIN)
                && let Some(f_i) = action_idx(ctx.legal_actions, FOLD)
            {
                let cut = probs[r_i] * 0.35;
                probs[r_i] -= cut;
                probs[f_i] += cut;
            }
            true
        } else if is_sb_open && pf_tier >= 7 {
            reasons.insert(GuardId::PfDisciplineGuard);
            Self::apply_sb_trash_steal_or_fold(probs, ctx, pf_tier);
            true
        } else {
            false
        }
    }

    fn apply_sb_trash_steal_or_fold(probs: &mut [f64], ctx: &GuardContext<'_>, pf_tier: u8) {
        let sb_steal_frac = if ctx.profile.is_tight_passive_bb {
            Some(if pf_tier == 7 { 0.85 } else { 0.70 })
        } else if ctx.profile.is_soft_passive_bb && pf_tier == 7 {
            Some(0.65)
        } else {
            None
        };
        let pf = ctx.preflop_hand;
        if let Some(steal_frac) = sb_steal_frac {
            if let Some(r_i) = first_action_idx(ctx.legal_actions, &[RAISE_MIN, RAISE_THIRD_POT]) {
                let mut shifted = 0.0f64;
                if let Some(f_i) = action_idx(ctx.legal_actions, FOLD) {
                    let s = probs[f_i] * steal_frac;
                    probs[f_i] -= s;
                    shifted += s;
                }
                if let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) {
                    let c_w = probs[c_i];
                    let s = c_w * steal_frac;
                    probs[c_i] = 0.0;
                    shifted += s;
                    if let Some(f_i) = action_idx(ctx.legal_actions, FOLD) {
                        probs[f_i] += c_w - s;
                    }
                }
                probs[r_i] += shifted;
            }
        } else if ctx.profile.is_extreme_shove_bot
            || (ctx.profile.is_ultra_sticky_bb && pf_tier == 8)
            || (ctx.profile.is_known_maniac
                && (ctx.bucket >= PreflopHand::J6O
                    || (ctx.eff_stack_bb <= 25 && ctx.bucket >= PreflopHand::QJO)))
            || (pf_tier == 8
                && !(ctx.active_opponents == 1
                    && !ctx.profile.is_known_maniac
                    && pf.is_hu_sb_steal_t8_offsuit()))
        {
            force_action(probs, ctx.legal_actions, FOLD);
        } else if !ctx.profile.is_passive_station {
            let is_playable_hu_steal =
                ctx.active_opponents == 1 && pf.is_hu_sb_playable_steal_hand();
            let is_short_suited_hu_open = ctx.active_opponents == 1
                && ctx.eff_stack_bb <= 15
                && pf.is_suited()
                && pf_tier == 7;
            if let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) {
                let limp_w = probs[c_i];
                probs[c_i] = 0.0;
                let steal_share = if is_short_suited_hu_open {
                    0.90
                } else if is_playable_hu_steal && pf_tier == 7 {
                    0.85
                } else if is_playable_hu_steal {
                    0.50
                } else {
                    0.35
                };
                if let Some(r_i) =
                    first_action_idx(ctx.legal_actions, &[RAISE_MIN, RAISE_THIRD_POT])
                {
                    probs[r_i] += limp_w * steal_share;
                }
                if let Some(f_i) = action_idx(ctx.legal_actions, FOLD) {
                    probs[f_i] += limp_w * (1.0 - steal_share);
                }
            }
            if is_playable_hu_steal
                && let (Some(f_i), Some(r_i)) = (
                    action_idx(ctx.legal_actions, FOLD),
                    first_action_idx(ctx.legal_actions, &[RAISE_MIN, RAISE_THIRD_POT]),
                )
            {
                let fold_shift = if is_short_suited_hu_open {
                    0.85
                } else if pf_tier == 7 {
                    0.55
                } else {
                    0.25
                };
                let s = probs[f_i] * fold_shift;
                probs[f_i] -= s;
                probs[r_i] += s;
            }
        }
    }
}
