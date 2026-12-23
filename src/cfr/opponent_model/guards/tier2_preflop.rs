/*! Priority Tier 2A: Preflop Open/Raise Discipline & Stack-Commit Guards */
use super::super::tracker::OpponentTracker;
use super::context::GuardContext;
use super::guard_id::{GuardId, GuardSet};
use super::helpers::{
    action_idx, first_action_idx, force_action, force_fold_min, shift_action_to,
    shift_where_to_check_floor, split_mass_between, split_mass_with_small_raise, zero_and_sum,
};
use crate::{
    cfr::abstraction::{PreflopHand, nash_open_push_max_bb, preflop_strength_tier},
    game::config::{ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT},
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

    fn apply_preflop_facing_raise_discipline(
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

    fn apply_preflop_pair_and_jam_caps(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        pf_tier: u8,
        reasons: &mut GuardSet,
    ) {
        Self::apply_preflop_pair_setmine_guard(probs, ctx, reasons);
        Self::apply_preflop_open_jam_cap(probs, ctx, pf_tier, reasons);
        Self::apply_preflop_deep_3bet_caps(probs, ctx, pf_tier, reasons);
    }

    fn apply_preflop_pair_setmine_guard(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        /* Small/mid pocket pairs (99..22) facing an open raise: set-mine with 66..22,
         * and preserve HU BB 3-bets with mid pairs (99..77) while rescuing vs small opens. */
        if !(ctx.to_call >= ctx.bb && ctx.preflop_hand.is_low_pair()) {
            return;
        }
        reasons.insert(GuardId::PfDisciplineGuard);
        let allow_hu_mid_pair_3bet = ctx.active_opponents == 1
            && ctx.preflop_hand.is_mid_pair()
            && ctx.to_call <= ctx.bb * 3;
        if !allow_hu_mid_pair_3bet {
            let mut shifted = 0.0f64;
            for (i, &a) in ctx.legal_actions.iter().enumerate() {
                if a >= RAISE_THIRD_POT {
                    shifted += probs[i];
                    probs[i] = 0.0;
                } else if a == RAISE_MIN && probs[i] > 0.05 {
                    shifted += probs[i] - 0.05;
                    probs[i] = 0.05;
                }
            }
            if shifted > 0.0 {
                let can_call = ctx.pot_odds <= 0.36
                    && (ctx.to_call <= ctx.bb * 5
                        || (ctx.bucket == PreflopHand::NINES
                            && ctx.active_opponents == 1
                            && ctx.to_call <= ctx.bb * 15));
                let target = if can_call { CALL_CHECK } else { FOLD };
                if let Some(t_i) = action_idx(ctx.legal_actions, target) {
                    probs[t_i] += shifted;
                }
            }
        }
        if ctx.active_opponents == 1
            && ctx.to_call <= ctx.bb * 3
            && ctx.pot_odds <= 0.40
            && let (Some(f_i), Some(c_i)) = (
                action_idx(ctx.legal_actions, FOLD),
                action_idx(ctx.legal_actions, CALL_CHECK),
            )
            && probs[f_i] > 0.0
        {
            probs[c_i] += probs[f_i];
            probs[f_i] = 0.0;
        }
    }

    fn apply_preflop_open_jam_cap(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        pf_tier: u8,
        reasons: &mut GuardSet,
    ) {
        if ctx.eff_stack_bb > 20
            && (ctx.to_call <= ctx.bb
                || (ctx.to_call <= ctx.bb * 4
                    && (ctx.bucket >= PreflopHand::JJ || ctx.active_opponents >= 2)))
        {
            let targets: &[u8] = if ctx.to_call > ctx.bb && pf_tier >= 4 {
                &[CALL_CHECK, RAISE_MIN]
            } else {
                &[RAISE_THIRD_POT, RAISE_MIN, CALL_CHECK]
            };
            if shift_action_to(probs, ctx.legal_actions, ALL_IN, targets) > 0.0 {
                reasons.insert(GuardId::PfDisciplineGuard);
            }
        }
        if ctx.eff_stack_bb > 20
            && !ctx.is_allin_call
            && !ctx.is_preflop_commit_call
            && (pf_tier >= 4
                || (pf_tier >= 3
                    && (ctx.profile.is_known_maniac || ctx.profile.is_extreme_shove_bot)))
        {
            let target = if pf_tier <= 3 || (ctx.pot_odds <= 0.34 && pf_tier <= 4) {
                CALL_CHECK
            } else {
                FOLD
            };
            if shift_action_to(probs, ctx.legal_actions, ALL_IN, &[target, CALL_CHECK]) > 0.0 {
                reasons.insert(GuardId::PfDisciplineGuard);
            }
        }
    }

    fn apply_preflop_deep_3bet_caps(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        pf_tier: u8,
        reasons: &mut GuardSet,
    ) {
        Self::apply_preflop_single_open_3bet_caps(probs, ctx, pf_tier, reasons);
        Self::apply_preflop_deep_4bet_allin_caps(probs, ctx, pf_tier, reasons);
        Self::apply_preflop_commit_push_or_fold(probs, ctx, pf_tier, reasons);
    }

    fn apply_preflop_single_open_3bet_caps(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        pf_tier: u8,
        reasons: &mut GuardSet,
    ) {
        let is_facing_single_open = ctx.to_call >= ctx.bb
            && ((ctx.to_call <= ctx.bb * 3 && ctx.pot < ctx.bb * 6)
                || (ctx.to_call <= ctx.bb * 4
                    && ctx.pot < ctx.bb * 7
                    && ctx.pot - ctx.to_call <= ctx.bb * 3));
        if !is_facing_single_open {
            return;
        }
        if ctx.my_chips > 0 && ctx.eff_stack_bb <= 20 && pf_tier <= 2 {
            let s = zero_and_sum(probs, ctx.legal_actions, |a| {
                a == RAISE_THIRD_POT || a == RAISE_HALF_POT
            });
            if s > 0.0
                && let Some(t_i) = first_action_idx(ctx.legal_actions, &[ALL_IN, RAISE_MIN])
            {
                reasons.insert(GuardId::PfDisciplineGuard);
                probs[t_i] += s;
            }
        } else if ctx.my_chips > 0 && ctx.eff_stack_bb <= 22 && pf_tier >= 3 {
            let cap_min = pf_tier >= 4 && ctx.to_call >= ctx.bb * 3;
            let s = zero_and_sum(probs, ctx.legal_actions, |a| {
                a == RAISE_THIRD_POT || a == RAISE_HALF_POT || (cap_min && a == RAISE_MIN)
            });
            if s > 0.0 {
                reasons.insert(GuardId::PfDisciplineGuard);
                if pf_tier >= 4 {
                    if let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) {
                        probs[c_i] += s;
                    }
                } else {
                    split_mass_between(probs, ctx.legal_actions, s, CALL_CHECK, RAISE_MIN, 0.70);
                }
            }
        } else if ctx.my_chips > 0 && ctx.eff_stack_bb <= 35 {
            let cap_all_3bets = pf_tier >= 4 && ctx.to_call >= ctx.bb * 3;
            let cap_third = (pf_tier >= 4 && ctx.to_call >= ctx.bb * 2)
                || (pf_tier >= 3 && ctx.to_call >= ctx.bb * 3);
            let s = zero_and_sum(probs, ctx.legal_actions, |a| {
                a == RAISE_HALF_POT
                    || (cap_third && a == RAISE_THIRD_POT)
                    || (cap_all_3bets && a == RAISE_MIN)
            });
            if s > 0.0 {
                reasons.insert(GuardId::PfDisciplineGuard);
                if cap_all_3bets {
                    if let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) {
                        probs[c_i] += s;
                    }
                } else if pf_tier <= 3 {
                    if let Some(m_i) = first_action_idx(ctx.legal_actions, &[RAISE_MIN, CALL_CHECK])
                    {
                        probs[m_i] += s;
                    }
                } else {
                    split_mass_between(probs, ctx.legal_actions, s, RAISE_MIN, CALL_CHECK, 0.50);
                }
            }
        } else if ctx.eff_stack_bb > 25
            && pf_tier >= 5
            && let Some(hp_i) = action_idx(ctx.legal_actions, RAISE_HALF_POT)
        {
            let s = probs[hp_i];
            if s > 0.0 {
                reasons.insert(GuardId::PfDisciplineGuard);
                probs[hp_i] = 0.0;
                split_mass_with_small_raise(probs, ctx.legal_actions, s, 0.50);
            }
        }
    }

    fn apply_preflop_deep_4bet_allin_caps(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        pf_tier: u8,
        reasons: &mut GuardSet,
    ) {
        if ctx.eff_stack_bb > 35
            && !ctx.is_allin_call
            && ctx.to_call > ctx.bb * 4
            && pf_tier == 2
            && ctx.bucket >= PreflopHand::TT
            && let Some(ai_i) = action_idx(ctx.legal_actions, ALL_IN)
        {
            let s = probs[ai_i];
            if s > 0.0 {
                reasons.insert(GuardId::PfDisciplineGuard);
                probs[ai_i] = 0.0;
                split_mass_between(
                    probs,
                    ctx.legal_actions,
                    s,
                    RAISE_THIRD_POT,
                    CALL_CHECK,
                    0.50,
                );
            }
        }
        if ctx.eff_stack_bb > 40
            && !ctx.is_allin_call
            && !ctx.is_preflop_commit_call
            && ctx.to_call > ctx.bb * 4
            && pf_tier >= 3
        {
            let fallback = if pf_tier >= 7 { FOLD } else { CALL_CHECK };
            if shift_action_to(
                probs,
                ctx.legal_actions,
                ALL_IN,
                &[fallback, CALL_CHECK, FOLD],
            ) > 0.0
            {
                reasons.insert(GuardId::PfDisciplineGuard);
            }
        }
        if !ctx.is_allin_call
            && ctx.eff_stack_bb >= 25
            && ctx.bucket == 6
            && ctx.to_call >= ctx.bb * 9
            && ctx.my_chips > 0
            && ctx.to_call * 10 >= ctx.my_chips * 3
            && ctx.pot_odds >= 0.35
            && !ctx.profile.is_known_maniac
            && let (Some(c_i), Some(f_i)) = (
                action_idx(ctx.legal_actions, CALL_CHECK),
                action_idx(ctx.legal_actions, FOLD),
            )
            && probs[c_i] > 0.0
        {
            reasons.insert(GuardId::PfDisciplineGuard);
            probs[f_i] += probs[c_i];
            probs[c_i] = 0.0;
        }
    }

    fn apply_preflop_commit_push_or_fold(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        pf_tier: u8,
        reasons: &mut GuardSet,
    ) {
        if !(ctx.is_preflop_commit_call && ctx.pot >= ctx.bb * 15 && ctx.to_call >= ctx.bb * 6) {
            return;
        }
        let raw_nash_call = ctx.effective_nash_call_bb;
        let push_rescue = pf_tier <= 2
            || (pf_tier == 3
                && (ctx.bucket <= 7
                    || ctx.profile.is_known_maniac
                    || ctx.profile.is_extreme_shove_bot))
            || ((ctx.profile.is_extreme_shove_bot || ctx.profile.is_known_maniac)
                && ctx.active_opponents == 1
                && pf_tier == 4
                && !ctx.preflop_hand.is_suited_connector_tier4()
                && ctx.eff_stack_bb <= 40)
            || (ctx.eff_stack_bb <= 22 && pf_tier <= 4 && ctx.eff_stack_bb <= raw_nash_call);
        if push_rescue {
            if let Some(ai_i) = action_idx(ctx.legal_actions, ALL_IN) {
                let shifted = zero_and_sum(probs, ctx.legal_actions, |a| {
                    a == CALL_CHECK || (RAISE_MIN..ALL_IN).contains(&a)
                });
                if shifted > 0.0 {
                    reasons.insert(GuardId::PfDisciplineGuard);
                    probs[ai_i] += shifted;
                }
            }
        } else if ctx.pot_odds > 0.22 {
            reasons.insert(GuardId::PfDisciplineGuard);
            let shifted = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_MIN);
            force_fold_min(probs, ctx.legal_actions, shifted, 0.95);
        }
    }
}
