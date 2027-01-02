/*! Priority Tier 2A: Preflop Defense Facing Opens, 3-Bets & Heavy Bets */
use crate::{
    cfr::{
        abstraction::PreflopHand,
        opponent_model::{
            guards::{
                context::GuardContext,
                guard_id::{GuardId, GuardSet},
                helpers::{action_idx, first_action_idx, force_fold_min, zero_and_sum},
            },
            tracker::OpponentTracker,
        },
    },
    game::config::{ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN},
};

impl OpponentTracker {
    pub(super) fn apply_preflop_facing_raise_discipline(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        pf_tier: u8,
        reasons: &mut GuardSet,
    ) {
        if ctx.to_call > 0 && pf_tier >= 7 {
            Self::apply_facing_raise_trash_discipline(probs, ctx, pf_tier, reasons);
        } else if ctx.to_call >= ctx.bb
            && ctx.to_call < ctx.bb * 3
            && (pf_tier == 6 || ctx.preflop_hand.is_offsuit_mid_ace())
        {
            Self::apply_facing_raise_tier6_small_bet_discipline(probs, ctx, pf_tier, reasons);
        } else {
            Self::apply_facing_raise_heavy_bet_discipline(probs, ctx, pf_tier, reasons);
        }
    }

    fn apply_facing_raise_trash_discipline(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        pf_tier: u8,
        reasons: &mut GuardSet,
    ) {
        let pf = ctx.preflop_hand;
        reasons.insert(GuardId::PfDisciplineGuard);
        let shifted = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_MIN);
        let is_hu_small_open = ctx.active_opponents == 1
            && ctx.to_call <= ctx.bb * 2
            && ctx.pot <= ctx.bb * 4
            && ctx.pot_odds <= 0.33
            && pf_tier == 7
            && ctx.bucket < PreflopHand::T7O;
        let is_hu_min_open_playable_t8 = ctx.active_opponents == 1
            && ctx.to_call * 4 <= ctx.bb * 5
            && ctx.pot <= ctx.bb * 4
            && ctx.pot_odds <= 0.28
            && pf.is_hu_min_open_playable_t8();
        let is_offsuit_trash_vs_3bet =
            ctx.pot >= ctx.bb * 6 && ctx.to_call >= ctx.bb * 2 && pf.is_offsuit();
        if is_hu_small_open {
            if let Some(c_i) = first_action_idx(ctx.legal_actions, &[CALL_CHECK, ALL_IN]) {
                probs[c_i] += shifted;
                if ctx.pot_odds <= 0.32
                    && let Some(f_i) = action_idx(ctx.legal_actions, FOLD)
                {
                    let defend_frac = if ctx.pot_odds <= 0.26 { 0.80 } else { 0.65 };
                    let defend = probs[f_i] * defend_frac;
                    probs[f_i] -= defend;
                    probs[c_i] += defend;
                }
            }
        } else if !is_offsuit_trash_vs_3bet
            && (ctx.pot_odds <= 0.22
                || (ctx.pot_odds <= 0.26 && pf_tier <= 7)
                || (ctx.active_opponents == 1 && ctx.pot_odds <= 0.28 && pf_tier == 7)
                || is_hu_min_open_playable_t8)
        {
            if let Some(c_i) = first_action_idx(ctx.legal_actions, &[CALL_CHECK, ALL_IN]) {
                probs[c_i] += shifted;
                if (is_hu_min_open_playable_t8
                    || (ctx.active_opponents == 1 && ctx.pot_odds <= 0.28 && pf_tier == 7))
                    && let Some(f_i) = action_idx(ctx.legal_actions, FOLD)
                {
                    let defend = probs[f_i] * 0.55;
                    probs[f_i] -= defend;
                    probs[c_i] += defend;
                }
            }
        } else if ctx.to_call > ctx.bb / 2
            && (pf_tier == 8 || ctx.pot_odds > 0.28 || is_offsuit_trash_vs_3bet)
        {
            force_fold_min(probs, ctx.legal_actions, shifted, 0.98);
        } else if let Some(f_i) = action_idx(ctx.legal_actions, FOLD) {
            probs[f_i] += shifted;
        }
    }

    fn apply_facing_raise_tier6_small_bet_discipline(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        pf_tier: u8,
        reasons: &mut GuardSet,
    ) {
        let pf = ctx.preflop_hand;
        reasons.insert(GuardId::PfDisciplineGuard);
        let is_hu_srp_t6_playable = ctx.active_opponents == 1
            && ctx.pot < ctx.bb * 6
            && pf_tier == 6
            && ctx.bucket <= PreflopHand::T2O;
        let shifted = if is_hu_srp_t6_playable {
            zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_HALF_POT)
        } else {
            zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_MIN)
        };
        let is_hu_connected_tier6_defend = ctx.active_opponents == 1
            && ctx.pot < ctx.bb * 6
            && ctx.to_call <= ctx.bb * 2
            && ctx.pot_odds <= 0.31
            && pf.is_connected_offsuit_tier6();
        let is_low_offsuit_tier6_vs_3bet = pf_tier == 6
            && pf.is_low_offsuit_tier6()
            && ctx.pot >= ctx.bb * 6
            && ctx.to_call >= ctx.bb * 2
            && !ctx.profile.is_extreme_shove_bot;
        if is_low_offsuit_tier6_vs_3bet
            || (pf_tier == 6
                && pf.is_low_offsuit_tier6()
                && ctx.pot_odds > 0.295
                && !is_hu_connected_tier6_defend)
        {
            force_fold_min(probs, ctx.legal_actions, shifted, 0.95);
        } else if let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) {
            probs[c_i] += shifted;
            if is_hu_connected_tier6_defend && let Some(f_i) = action_idx(ctx.legal_actions, FOLD) {
                let defend = probs[f_i] * 0.60;
                probs[f_i] -= defend;
                probs[c_i] += defend;
            }
        }
    }

    fn apply_facing_raise_heavy_bet_discipline(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        pf_tier: u8,
        reasons: &mut GuardSet,
    ) {
        let pf = ctx.preflop_hand;
        if ctx.to_call >= ctx.bb * 3 && pf_tier >= 6 {
            reasons.insert(GuardId::PfDisciplineGuard);
            let shifted = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_MIN);
            let allow_hu_t6_open_defend = ctx.active_opponents == 1
                && pf_tier == 6
                && ctx.pot < ctx.bb * 6
                && ctx.to_call <= ctx.bb * 3;
            if allow_hu_t6_open_defend {
                if let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) {
                    probs[c_i] += shifted;
                }
            } else if ctx.pot_odds > 0.28 && !ctx.profile.is_extreme_shove_bot {
                force_fold_min(probs, ctx.legal_actions, shifted, 0.95);
            } else if let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) {
                probs[c_i] += shifted;
            }
        } else if ctx.to_call >= ctx.bb * 6 && ctx.pot_odds > 0.36 && pf_tier >= 4 {
            let max_nash_bb = ctx.effective_nash_call_bb;
            let nash_ok =
                (ctx.is_allin_call || !ctx.can_raise) && ctx.to_call <= max_nash_bb * ctx.bb;
            let defer_to_hu_shove_defense = ctx.active_opponents == 1
                && (((ctx.is_allin_call || !ctx.can_raise || ctx.is_short_stack)
                    && ((ctx.profile.is_extreme_shove_bot && pf_tier <= 5)
                        || (ctx.profile.is_known_maniac && pf_tier == 4)))
                    || ((ctx.profile.is_extreme_shove_bot || ctx.profile.is_known_maniac)
                        && pf_tier == 4
                        && !pf.is_suited_connector_tier4()));
            if !nash_ok && !defer_to_hu_shove_defense {
                reasons.insert(GuardId::PfDisciplineGuard);
                let shifted = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_MIN);
                force_fold_min(probs, ctx.legal_actions, shifted, 0.95);
            }
        } else if !ctx.is_allin_call
            && ctx.pot >= ctx.bb * 15
            && !ctx.profile.is_extreme_shove_bot
            && !(ctx.active_opponents == 1
                && ctx.profile.is_known_maniac
                && pf_tier == 5
                && ctx.pot_odds <= 0.30)
            && ((ctx.to_call >= ctx.bb * 5 && ctx.pot_odds > 0.18 && pf_tier >= 5)
                || (ctx.to_call >= ctx.bb * 6
                    && ctx.pot_odds >= 0.24
                    && pf_tier == 4
                    && pf.is_offsuit()
                    && !ctx.profile.is_known_maniac))
        {
            reasons.insert(GuardId::PfDisciplineGuard);
            let shifted = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_MIN);
            force_fold_min(probs, ctx.legal_actions, shifted, 0.95);
        } else if !ctx.is_allin_call
            && !ctx.profile.is_extreme_shove_bot
            && ctx.my_chips > 0
            && ctx.eff_stack_bb <= 30
            && ctx.to_call >= ctx.bb * 5
            && ctx.to_call * 4 >= ctx.my_chips
            && ctx.pot_odds >= 0.33
            && pf_tier >= 5
            && pf.is_offsuit()
        {
            reasons.insert(GuardId::PfDisciplineGuard);
            let shifted = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_MIN);
            force_fold_min(probs, ctx.legal_actions, shifted, 0.95);
        }
    }
}
