/*! Shared Zero-Cost Guard Action Helpers & Cross-Tier Safety Invariants */
use super::{
    context::GuardContext,
    guard_id::{GuardId, GuardSet},
};
use crate::{
    cfr::{
        abstraction::{
            BUCKET_FLUSH_MIN, BUCKET_HIGH_CARD_MAX, BUCKET_SECOND_NUT_FLUSH,
            BUCKET_STRONG_DRAW_MIN, BUCKET_TOP_PAIR_MIN, BUCKET_TRIPS_MIN, BUCKET_TWO_PAIR_MIN,
            BUCKET_WEAK_PAIR_MIN, PostflopBucket,
        },
        opponent_model::tracker::OpponentTracker,
    },
    game::config::{
        ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET, RAISE_POT,
        RAISE_THIRD_POT, ROUND_FLOP, ROUND_RIVER, ROUND_TURN,
    },
};

#[inline]
pub(in crate::cfr::opponent_model) fn action_idx(legal: &[u8], action: u8) -> Option<usize> {
    legal.iter().position(|&a| a == action)
}

#[inline]
pub(in crate::cfr::opponent_model) fn first_action_idx(
    legal: &[u8],
    candidates: &[u8],
) -> Option<usize> {
    for &c in candidates {
        if let Some(idx) = action_idx(legal, c) {
            return Some(idx);
        }
    }
    None
}

#[inline]
pub(in crate::cfr::opponent_model) fn force_action(
    probs: &mut [f64],
    legal: &[u8],
    action: u8,
) -> bool {
    let Some(idx) = action_idx(legal, action) else {
        return false;
    };
    for p in probs.iter_mut() {
        *p = 0.0;
    }
    probs[idx] = 1.0;
    true
}

#[inline]
pub(in crate::cfr::opponent_model) fn zero_and_sum(
    probs: &mut [f64],
    legal: &[u8],
    pred: impl Fn(u8) -> bool,
) -> f64 {
    let mut shifted = 0.0f64;
    for (i, &a) in legal.iter().enumerate() {
        if pred(a) {
            shifted += probs[i];
            probs[i] = 0.0;
        }
    }
    shifted
}

#[inline]
pub(in crate::cfr::opponent_model) fn drain_action_frac(
    probs: &mut [f64],
    legal: &[u8],
    action: u8,
    frac: f64,
) -> f64 {
    let Some(idx) = action_idx(legal, action) else {
        return 0.0;
    };
    let shift = probs[idx] * frac;
    probs[idx] -= shift;
    shift
}

#[inline]
pub(in crate::cfr::opponent_model) fn drain_where_frac(
    probs: &mut [f64],
    legal: &[u8],
    mut frac_for: impl FnMut(usize, u8, f64) -> f64,
) -> f64 {
    let mut shifted = 0.0f64;
    for (i, &a) in legal.iter().enumerate() {
        let frac = frac_for(i, a, probs[i]);
        if frac > 0.0 {
            let shift = probs[i] * frac;
            probs[i] -= shift;
            shifted += shift;
        }
    }
    shifted
}

#[inline]
pub(super) fn shift_action_to(probs: &mut [f64], legal: &[u8], from: u8, targets: &[u8]) -> f64 {
    let Some(f_i) = action_idx(legal, from) else {
        return 0.0;
    };
    let removed = probs[f_i];
    if removed <= 0.0 {
        return 0.0;
    }
    probs[f_i] = 0.0;
    if let Some(t_i) = first_action_idx(legal, targets) {
        probs[t_i] += removed;
    }
    removed
}

#[inline]
pub(super) fn shift_where_to(
    probs: &mut [f64],
    legal: &[u8],
    pred: impl Fn(u8) -> bool,
    targets: &[u8],
) -> bool {
    let shifted = zero_and_sum(probs, legal, pred);
    if shifted <= 0.0 {
        return false;
    }
    if let Some(t_i) = first_action_idx(legal, targets) {
        probs[t_i] += shifted;
    }
    true
}

#[inline]
pub(super) fn shift_where_to_check_floor(
    probs: &mut [f64],
    legal: &[u8],
    pred: impl Fn(u8) -> bool,
    min_check: f64,
) -> bool {
    let shifted = zero_and_sum(probs, legal, pred);
    let mut changed = shifted > 0.0;
    if let Some(c_i) = action_idx(legal, CALL_CHECK) {
        let new_c = (probs[c_i] + shifted).max(min_check);
        if new_c > probs[c_i] {
            changed = true;
        }
        probs[c_i] = new_c;
    }
    changed
}

#[inline]
pub(super) fn split_mass_with_small_raise(
    probs: &mut [f64],
    legal: &[u8],
    mass: f64,
    small_raise_frac: f64,
) {
    if mass <= 0.0 {
        return;
    }
    if let Some(r_i) = first_action_idx(legal, &[RAISE_THIRD_POT, RAISE_MIN]) {
        split_mass_between(probs, legal, mass, legal[r_i], CALL_CHECK, small_raise_frac);
    } else if let Some(c_i) = action_idx(legal, CALL_CHECK) {
        probs[c_i] += mass;
    }
}

#[inline]
pub(super) fn drain_where_to(
    probs: &mut [f64],
    legal: &[u8],
    target: u8,
    frac_for: impl FnMut(usize, u8, f64) -> f64,
) -> bool {
    let Some(t_i) = action_idx(legal, target) else {
        return false;
    };
    let shifted = drain_where_frac(probs, legal, frac_for);
    if shifted > 0.0 {
        probs[t_i] += shifted;
        true
    } else {
        false
    }
}

/** Splits `mass` between `first` (`first_frac`) and `second` (`1 - first_frac`), or puts all on whichever exists. */
#[inline]
pub(super) fn split_mass_between(
    probs: &mut [f64],
    legal: &[u8],
    mass: f64,
    first: u8,
    second: u8,
    first_frac: f64,
) {
    if mass <= 0.0 {
        return;
    }
    match (action_idx(legal, first), action_idx(legal, second)) {
        (Some(i1), Some(i2)) => {
            probs[i1] += mass * first_frac;
            probs[i2] += mass * (1.0 - first_frac);
        }
        (Some(i1), None) => probs[i1] += mass,
        (None, Some(i2)) => probs[i2] += mass,
        (None, None) => {}
    }
}

/** Ensures `FOLD` has probability at least `min_fold` while keeping any excess mass shifted into fold. */
#[inline]
pub(super) fn force_fold_min(
    probs: &mut [f64],
    legal: &[u8],
    mut shifted: f64,
    min_fold: f64,
) -> bool {
    let Some(f_i) = action_idx(legal, FOLD) else {
        return false;
    };
    let prev_f = probs[f_i];
    if let Some(c_i) = action_idx(legal, CALL_CHECK) {
        shifted += probs[c_i];
        probs[c_i] = 0.0;
    }
    let next_f = (prev_f + shifted).max(min_fold);
    probs[f_i] = next_f;
    next_f > prev_f || shifted > 0.0
}

#[inline]
pub(super) fn river_nut_blocker_allowed(pot: i32, bb: i32, my_chips: i32) -> bool {
    pot <= bb * 12 || (my_chips > 0 && my_chips * 4 <= pot * 3)
}

/** Cap extreme > 3x pot `ALL_IN` shoves for ALL hands when effective stack is known */
pub(super) fn apply_overbet_allin_cap(
    tracker: &OpponentTracker,
    probs: &mut [f64],
    ctx: &GuardContext<'_>,
    reasons: &mut GuardSet,
) {
    if ctx.my_chips <= 0
        || ctx.is_allin_call
        || !tracker.is_guard_enabled(GuardId::PostOverbetAllinCap)
    {
        return;
    }
    let rem_after_call = ctx.rem_after_call;
    let pot_after_call = (ctx.pot + ctx.to_call).max(1);
    let is_extreme_overbet =
        rem_after_call > pot_after_call * ctx.tuning.overbet_allin_cap_pot_mult;
    let is_deep_one_pair_jam = ctx.round <= ROUND_TURN
        && ctx.bucket < BUCKET_TWO_PAIR_MIN
        && rem_after_call >= ctx.bb * 25
        && rem_after_call > (pot_after_call * 3) / 2;
    let is_monotone_flop_bare_one_pair_jam = ctx.round == ROUND_FLOP
        && ctx.is_three_flush
        && ctx.bucket < BUCKET_TWO_PAIR_MIN
        && !ctx.post_bucket.has_one_pair_redraw()
        && rem_after_call >= ctx.bb * 20
        && rem_after_call * 10 > pot_after_call * 11;
    let is_river_one_pair_jam = ctx.round == ROUND_RIVER
        && ctx.to_call == 0
        && ctx.bucket < BUCKET_TWO_PAIR_MIN
        && rem_after_call > pot_after_call;
    let is_four_flush_non_nut_jam = ctx.round >= ROUND_TURN
        && ctx.is_four_flush_board
        && ctx.bucket <= BUCKET_SECOND_NUT_FLUSH
        && rem_after_call > pot_after_call;
    if !is_extreme_overbet
        && !is_deep_one_pair_jam
        && !is_monotone_flop_bare_one_pair_jam
        && !is_river_one_pair_jam
        && !is_four_flush_non_nut_jam
    {
        return;
    }
    let targets: &[u8] = if ctx.to_call == 0 {
        if ctx.is_four_flush_board {
            if ctx.bucket >= BUCKET_FLUSH_MIN {
                &[RAISE_THIRD_POT, RAISE_MIN, CALL_CHECK]
            } else {
                &[CALL_CHECK]
            }
        } else if ctx.bucket < BUCKET_TRIPS_MIN && ctx.is_wet_or_paired_board() {
            &[RAISE_THIRD_POT, CALL_CHECK]
        } else if is_deep_one_pair_jam || is_river_one_pair_jam {
            if ctx.bucket >= BUCKET_TOP_PAIR_MIN {
                &[RAISE_HALF_POT, RAISE_THIRD_POT, CALL_CHECK]
            } else {
                &[RAISE_THIRD_POT, RAISE_MIN, CALL_CHECK]
            }
        } else {
            &[RAISE_POT, RAISE_HALF_POT, RAISE_THIRD_POT, CALL_CHECK]
        }
    } else if ctx.bucket >= BUCKET_TRIPS_MIN && !ctx.is_four_board_danger {
        &[RAISE_POT, RAISE_HALF_POT, RAISE_THIRD_POT, CALL_CHECK]
    } else {
        &[CALL_CHECK]
    };
    if shift_action_to(probs, ctx.legal_actions, ALL_IN, targets) > 0.0 {
        reasons.insert(GuardId::PostOverbetAllinCap);
    }
}

/** River bluff discipline: no A/K-high showdown-value bets, no 25% micro-bluff into paired
 * rivers, and no 125% overbet on paired river with weak/medium pairs (28..=43). */
pub(super) fn apply_river_bluff_cap(
    tracker: &OpponentTracker,
    probs: &mut [f64],
    ctx: &GuardContext<'_>,
    strip_half_and_allin_for_air: bool,
    reasons: &mut GuardSet,
) {
    if ctx.round != ROUND_RIVER
        || ctx.to_call != 0
        || !tracker.is_guard_enabled(GuardId::PostRiverBluffCap)
    {
        return;
    }
    let pb = ctx.post_bucket;
    if pb.is_unpaired() {
        if ctx.has_river_nut_blocker && !ctx.profile.is_passive_station {
            return;
        }
        let check_p = action_idx(ctx.legal_actions, CALL_CHECK).map_or(0.0, |i| probs[i]);
        let is_clean_subgame_rag_bluff = ctx.from_subgame
            && ctx.is_clean_board()
            && !ctx.is_dangerous_board
            && !ctx.profile.is_passive_station
            && !ctx.profile.is_sticky_caller
            && pb.is_pure_rag_air();
        let is_high_conviction_clean_subgame_bluff = ctx.from_subgame
            && ctx.is_clean_board()
            && !ctx.is_dangerous_board
            && !ctx.profile.is_passive_station
            && !ctx.profile.is_sticky_caller
            && pb.is_high_card()
            && check_p <= 0.15;
        if shift_where_to(
            probs,
            ctx.legal_actions,
            |a| {
                (strip_half_and_allin_for_air
                    && if is_clean_subgame_rag_bluff || is_high_conviction_clean_subgame_bluff {
                        a >= RAISE_OVERBET
                    } else {
                        a >= RAISE_HALF_POT
                    })
                    || (ctx.profile.is_passive_station && a >= RAISE_MIN)
                    || ((PostflopBucket::SHOWDOWN_HIGH_CARD_MIN..=BUCKET_HIGH_CARD_MAX as u8)
                        .contains(&pb.as_u8())
                        && !ctx.has_river_nut_blocker
                        && !is_high_conviction_clean_subgame_bluff
                        && a >= RAISE_MIN)
                    || (ctx.is_paired_board
                        && pb.is_high_card()
                        && !ctx.has_river_nut_blocker
                        && a == RAISE_MIN)
            },
            &[CALL_CHECK],
        ) {
            reasons.insert(GuardId::PostRiverBluffCap);
        }
    } else {
        if ctx.from_subgame
            && ctx.my_chips > 0
            && ctx.my_chips * 4 <= ctx.pot
            && !ctx.is_four_board_danger
        {
            return;
        }
        let is_low_spr_value_exempt = ctx.my_chips > 0
            && !ctx.is_four_board_danger
            && ((ctx.bucket >= BUCKET_TWO_PAIR_MIN && ctx.my_chips * 4 <= ctx.pot * 3)
                || (ctx.bucket < BUCKET_TWO_PAIR_MIN
                    && ctx.my_chips * 2 <= ctx.pot
                    && !ctx.is_paired_board
                    && !ctx.is_three_flush));
        let on_pair_danger_board =
            ctx.is_paired_board || ctx.is_four_board_danger || ctx.is_three_flush;
        let weak_tp_capped = on_pair_danger_board
            && pb.in_range(
                BUCKET_WEAK_PAIR_MIN as u8,
                PostflopBucket::DRY_WEAK_TOP_PAIR,
            );
        let strong_tp_capped = !(ctx.profile.is_passive_station && ctx.is_clean_board())
            && !is_low_spr_value_exempt
            && pb.in_range(
                PostflopBucket::STRONG_DRY_TOP_PAIR_MIN,
                PostflopBucket::RIVER_DANGEROUS_OVERBET_CAP_MAX,
            )
            && (ctx.is_four_board_danger || (ctx.is_three_flush && ctx.is_paired_board));
        let is_low_spr_paired_flush_thin_tp = ctx.is_three_flush
            && ctx.is_paired_board
            && ctx.my_chips > 0
            && ctx.my_chips * 2 <= ctx.pot * 3
            && pb.in_range(
                BUCKET_WEAK_PAIR_MIN as u8,
                PostflopBucket::DRY_WEAK_TOP_PAIR,
            );
        if is_low_spr_paired_flush_thin_tp {
            let shifted = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_THIRD_POT);
            if shifted > 0.0 {
                reasons.insert(GuardId::PostRiverBluffCap);
                split_mass_between(
                    probs,
                    ctx.legal_actions,
                    shifted,
                    CALL_CHECK,
                    RAISE_MIN,
                    0.70,
                );
            }
        } else if weak_tp_capped || strong_tp_capped {
            let shifted = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_HALF_POT);
            if shifted > 0.0 {
                reasons.insert(GuardId::PostRiverBluffCap);
                let call_share = if strong_tp_capped
                    && ctx.from_subgame
                    && ctx.bucket >= BUCKET_TWO_PAIR_MIN
                    && ctx.is_four_straight_board
                    && !ctx.is_four_flush_board
                {
                    0.0
                } else if strong_tp_capped {
                    0.20
                } else if ctx.is_four_board_danger {
                    0.65
                } else {
                    0.35
                };
                split_mass_between(
                    probs,
                    ctx.legal_actions,
                    shifted,
                    CALL_CHECK,
                    RAISE_THIRD_POT,
                    call_share,
                );
            }
        } else if ctx.bucket < BUCKET_TWO_PAIR_MIN
            && !is_low_spr_value_exempt
            && (ctx.my_chips == 0 || ctx.my_chips > ctx.pot)
        {
            let capped = if pb.as_u8() <= PostflopBucket::DRY_WEAK_TOP_PAIR
                && !ctx.profile.is_passive_station
            {
                shift_where_to(
                    probs,
                    ctx.legal_actions,
                    |a| a >= RAISE_POT,
                    &[RAISE_THIRD_POT, CALL_CHECK],
                )
            } else {
                shift_where_to(
                    probs,
                    ctx.legal_actions,
                    |a| a >= RAISE_OVERBET,
                    &[RAISE_HALF_POT, RAISE_THIRD_POT, CALL_CHECK],
                )
            };
            if capped {
                reasons.insert(GuardId::PostRiverBluffCap);
            }
        }
    }
}

#[inline]
pub(in crate::cfr::opponent_model) fn apply_pot_commit_rescue(
    tracker: &OpponentTracker,
    probs: &mut [f64],
    ctx: &GuardContext<'_>,
    reasons: &mut GuardSet,
    guard_id: GuardId,
    include_draw_15: bool,
) {
    if ctx.to_call <= 0
        || (include_draw_15 && !ctx.allow_pot_commit_rescue)
        || !(ctx.pot_odds <= ctx.tuning.pot_commit_early_odds
            || (include_draw_15
                && ctx.pot_odds <= ctx.tuning.pot_commit_draw_odds
                && (ctx.is_preflop || ctx.bucket >= BUCKET_STRONG_DRAW_MIN))
            || ctx.never_fold_postflop)
        || !tracker.is_guard_enabled(guard_id)
    {
        return;
    }
    if shift_action_to(probs, ctx.legal_actions, FOLD, &[CALL_CHECK, ALL_IN]) > 0.0 {
        reasons.insert(guard_id);
    }
}

/** Whether an opponent is either a showdown-confirmed bluffer or an extreme postflop overbet
 * spammer facing a non-massive (`< 45 BB`) river bet where sub-top-pair bluff-catching is valid. */
#[inline]
pub(super) fn allow_sub_tp_river_overbet_catch(
    tracker: &OpponentTracker,
    ctx: &GuardContext<'_>,
) -> bool {
    ctx.profile.is_overbet_bluffer
        && ((tracker.postflop_overbet_ratio() >= 0.55
            && tracker.smoothed_raise_ratio() >= 0.42
            && ctx.to_call < ctx.bb * 45)
            || (tracker.showdown_bluff_count >= 2 && tracker.showdown_bluff_rate() >= 0.35))
}
