/*! Priority Tier 2A: Preflop Pocket-Pair Set-Mining, Open-Jam & Deep 3-Bet/4-Bet Caps */
use crate::{
    cfr::{
        abstraction::PreflopHand,
        opponent_model::{
            guards::{
                context::GuardContext,
                guard_id::{GuardId, GuardSet},
                helpers::{
                    action_idx, first_action_idx, force_fold_min, shift_action_to,
                    split_mass_between, split_mass_with_small_raise, zero_and_sum,
                },
            },
            tracker::OpponentTracker,
        },
    },
    game::config::{ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT},
};

impl OpponentTracker {
    pub(super) fn apply_preflop_pair_and_jam_caps(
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
