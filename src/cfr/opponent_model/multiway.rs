/*! Multi-Way Table Adaptation (3 to 6 Active Players: Range Tightening & Bluff Damping) */
use super::{
    guards::{GuardContext, action_idx, drain_where_frac, force_action, zero_and_sum},
    tracker::OpponentTracker,
};
use crate::{
    cfr::abstraction::{
        BUCKET_OVERPAIR_MIN, BUCKET_SECOND_NUT_FLUSH, BUCKET_STRONG_FLUSH_MIN, BUCKET_TOP_PAIR_MIN,
        BUCKET_TRIPS_MIN, BUCKET_TWO_PAIR_MIN, PostflopBucket, PreflopHand, preflop_strength_tier,
    },
    game::config::{CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_POT, ROUND_RIVER},
};

/** Approximate 6-max seat position (`0=UTG`, `1=MP`, `2=CO`, `3=BTN`) from active opponent count. */
#[inline]
pub(super) fn approx_seat_from_opponents(active_opponents: usize) -> u8 {
    match active_opponents {
        5.. => 0,
        4 => 1,
        3 => 2,
        _ => 3,
    }
}

/** 6-Max Positional Preflop Open-Raise Chart:
 * Maps `seat_position` (0=UTG, 1=MP, 2=CO, 3=BTN, 4=SB, 5=BB) to maximum playable open tier. */
pub fn max_open_tier_6max(seat_pos: u8) -> u8 {
    match seat_pos {
        0 => 3, /* UTG: ~15% VPIP (premiums, medium/high pairs, strong suited broadways) */
        1 => 4, /* MP:  ~20% VPIP */
        2 => 5, /* CO:  ~28% VPIP */
        3 => 6, /* BTN: ~42% VPIP */
        4 => 5, /* SB:  ~32% VPIP */
        _ => 5, /* BB:  defend/iso */
    }
}

impl OpponentTracker {
    pub(super) fn apply_multiway_adaptation(probs: &mut [f64], ctx: &GuardContext<'_>) -> bool {
        if ctx.active_opponents < 2 {
            return false;
        }

        let extra_opps = (ctx.active_opponents - 1).min(5) as i32;
        let fold_idx = action_idx(ctx.legal_actions, FOLD);
        let call_idx = action_idx(ctx.legal_actions, CALL_CHECK);

        if ctx.is_preflop {
            Self::apply_multiway_preflop(probs, ctx, extra_opps, fold_idx, call_idx)
        } else {
            Self::apply_multiway_postflop(probs, ctx, extra_opps, fold_idx, call_idx)
        }
    }

    fn apply_multiway_preflop(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        extra_opps: i32,
        fold_idx: Option<usize>,
        call_idx: Option<usize>,
    ) -> bool {
        let pf_tier = preflop_strength_tier(ctx.bucket);
        let is_offsuit = PreflopHand(ctx.bucket).is_offsuit();
        let seat_pos = ctx
            .seat_position
            .unwrap_or_else(|| approx_seat_from_opponents(ctx.active_opponents));
        let pos_max_tier = max_open_tier_6max(seat_pos);

        if pf_tier > pos_max_tier
            && ctx.to_call <= ctx.bb
            && ctx.pot_odds > ctx.tuning.multiway_open_fold_pot_odds
        {
            /* Tight positional preflop discipline in early/middle 6-max seats: fold below chart */
            force_action(probs, ctx.legal_actions, FOLD)
        } else if pf_tier >= 6 || (pf_tier == 5 && is_offsuit && ctx.active_opponents >= 2) {
            /* Pure trash, steal-tier, or weak offsuit in multi-way pot:
             * never raise and never open-limp; fold to any bet unless priced in from BB (pot_odds <= 0.22)! */
            let removed_raise = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_MIN);
            let mut changed = removed_raise > 0.0;
            if ctx.to_call > 0 {
                if ctx.pot_odds <= 0.22 && pf_tier <= 7 {
                    if let Some(c_i) = call_idx {
                        probs[c_i] += removed_raise;
                    }
                } else if let Some(f_i) = fold_idx {
                    let call_w = call_idx.map_or(0.0, |ci| probs[ci]);
                    if call_w > 0.0 {
                        changed = true;
                    }
                    if let Some(ci) = call_idx {
                        probs[ci] = 0.0;
                    }
                    let new_f = (probs[f_i] + removed_raise + call_w).max(0.95);
                    if new_f > probs[f_i] {
                        changed = true;
                    }
                    probs[f_i] = new_f;
                }
            } else if let Some(c_i) = call_idx {
                let new_c = (probs[c_i] + removed_raise).max(0.95);
                if new_c > probs[c_i] {
                    changed = true;
                }
                probs[c_i] = new_c;
            }
            changed
        } else if pf_tier == 5 || (pf_tier == 4 && is_offsuit && ctx.active_opponents >= 3) {
            Self::apply_multiway_preflop_speculative(
                probs, ctx, extra_opps, is_offsuit, fold_idx, call_idx,
            )
        } else if (pf_tier == 2
            && is_offsuit
            && ctx.to_call >= ctx.bb * 7
            && ctx.pot >= ctx.bb * 10
            && !ctx.profile.is_known_maniac
            && !ctx.profile.is_overbet_bluffer)
            || ((pf_tier == 3 || pf_tier == 4) && ctx.to_call >= ctx.bb * 4)
        {
            /* Tier 2 offsuit facing heavy multi-way 3-bet or Tier 3-4 facing heavy multi-way action:
             * suppress 4-bet shoves, fold offsuit Tier 3-4 hands in 4+ way pots. */
            let shifted_raise = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_HALF_POT);
            let mut changed = shifted_raise > 0.0;
            if shifted_raise > 0.0
                && let Some(c_i) = call_idx
            {
                probs[c_i] += shifted_raise;
            }
            if pf_tier >= 3
                && is_offsuit
                && ctx.active_opponents >= 3
                && ctx.pot_odds > 0.26
                && let Some(f_i) = fold_idx
                && let Some(c_i) = call_idx
                && probs[c_i] > 0.0
            {
                probs[f_i] += probs[c_i] * 0.70;
                probs[c_i] *= 0.30;
                changed = true;
            }
            changed
        } else {
            false
        }
    }

    fn apply_multiway_preflop_speculative(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        extra_opps: i32,
        is_offsuit: bool,
        fold_idx: Option<usize>,
        call_idx: Option<usize>,
    ) -> bool {
        /* Speculative Tier 5 (or offsuit Tier 4 in 4+ way) in multi-way: do not 3-bet bluff;
         * shift removed raise weight into FOLD for offsuit hands so we don't open-limp offsuit hands! */
        let raise_damp = 0.40_f64.powi(extra_opps);
        let mut shifted = drain_where_frac(probs, ctx.legal_actions, |_, a, _| {
            if a >= RAISE_MIN {
                if ctx.to_call > ctx.bb {
                    1.0
                } else {
                    1.0 - raise_damp
                }
            } else {
                0.0
            }
        });
        let mut changed = shifted > 0.0;
        if ctx.to_call > ctx.bb * 3 && ctx.pot_odds > 0.25 {
            /* Facing a large preflop raise multi-way with Tier 5 -> fold */
            if let Some(f_i) = fold_idx {
                if let Some(c_i) = call_idx {
                    if probs[c_i] > 0.0 {
                        changed = true;
                    }
                    shifted += probs[c_i] * 0.80;
                    probs[c_i] *= 0.20;
                }
                let new_f = (probs[f_i] + shifted).max(0.85);
                if new_f > probs[f_i] {
                    changed = true;
                }
                probs[f_i] = new_f;
            }
        } else if is_offsuit && ctx.to_call >= ctx.bb && ctx.pot_odds > 0.25 {
            /* Never open-limp offsuit speculative hands in multi-way: shift damped raises into fold */
            if let Some(f_i) = fold_idx {
                probs[f_i] += shifted;
            }
        } else if let Some(c_i) = call_idx {
            probs[c_i] += shifted;
        }
        changed
    }

    fn apply_multiway_postflop(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        extra_opps: i32,
        fold_idx: Option<usize>,
        call_idx: Option<usize>,
    ) -> bool {
        let pb = ctx.post_bucket;
        let mut changed = if pb.is_air_or_weak_draw() || pb.is_crushed_or_three_flush_bottom_pair()
        {
            Self::apply_multiway_postflop_air(probs, ctx, extra_opps, fold_idx, call_idx)
        } else if pb.is_strong_draw() {
            Self::apply_multiway_postflop_draws(probs, ctx, extra_opps, fold_idx, call_idx)
        } else if (30..55).contains(&ctx.bucket) {
            Self::apply_multiway_postflop_one_pair(probs, ctx, fold_idx, call_idx)
        } else {
            false
        };

        if Self::apply_multiway_four_flush_and_shove(probs, ctx, call_idx) {
            changed = true;
        }
        changed
    }

    fn apply_multiway_postflop_air(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        extra_opps: i32,
        fold_idx: Option<usize>,
        call_idx: Option<usize>,
    ) -> bool {
        /* 1) Pure air or board-pair air (bucket < 15 || bucket == 28 || bucket == 29):
         *    Fold equity across N opponents drops as p^N -> suppress multi-way bluffs! */
        let bluff_damp = 0.20_f64.powi(extra_opps);
        let mut shifted = drain_where_frac(probs, ctx.legal_actions, |_, a, _| {
            if a >= RAISE_HALF_POT || (a >= RAISE_MIN && ctx.to_call > 0) {
                1.0
            } else if a >= RAISE_MIN {
                1.0 - bluff_damp
            } else {
                0.0
            }
        });
        let mut changed = shifted > 0.0;
        if ctx.to_call > 0 {
            if let Some(f_i) = fold_idx {
                if let Some(c_i) = call_idx {
                    if probs[c_i] > 0.0 {
                        changed = true;
                    }
                    shifted += probs[c_i];
                    probs[c_i] = 0.0;
                }
                let new_f = (probs[f_i] + shifted).max(0.95);
                if new_f > probs[f_i] {
                    changed = true;
                }
                probs[f_i] = new_f;
            }
        } else if let Some(c_i) = call_idx {
            probs[c_i] += shifted;
        }
        changed
    }

    fn apply_multiway_postflop_draws(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        extra_opps: i32,
        fold_idx: Option<usize>,
        call_idx: Option<usize>,
    ) -> bool {
        /* 2) Draws (15..=27): Great multi-way implied odds when calling cheap bets,
         *    poor fold equity when semi-bluff raising into multiple players. */
        let semibluff_damp = 0.35_f64.powi(extra_opps);
        let shifted = drain_where_frac(probs, ctx.legal_actions, |_, a, _| {
            if a >= RAISE_POT || (a >= RAISE_MIN && ctx.to_call > 0) {
                1.0
            } else if a >= RAISE_MIN {
                1.0 - semibluff_damp
            } else {
                0.0
            }
        });
        if shifted <= 0.0 {
            return false;
        }
        if ctx.to_call > 0
            && ctx.pot_odds > 0.32
            && ctx.post_bucket.as_u8() < PostflopBucket::FLUSH_OESD_COMBO_DRAW_MIN
        {
            /* Non-nut draw facing expensive multi-way bet -> fold */
            if let Some(f_i) = fold_idx {
                probs[f_i] += shifted;
            }
        } else if let Some(c_i) = call_idx {
            probs[c_i] += shifted;
        }
        true
    }

    fn apply_multiway_postflop_one_pair(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        fold_idx: Option<usize>,
        call_idx: Option<usize>,
    ) -> bool {
        /* 3) One-Pair & Low/Mid Overpair hands (30..55) in multi-way pots:
         *    Pot control! Avoid bloating pots or stacking off with a single pair against multiple opponents. */
        let mut shifted = drain_where_frac(probs, ctx.legal_actions, |_, a, _| {
            if a >= RAISE_POT || (a == RAISE_HALF_POT && ctx.bucket < BUCKET_OVERPAIR_MIN) {
                1.0
            } else if a >= RAISE_MIN
                && (ctx.to_call > 0
                    || ctx.post_bucket.as_u8() < PostflopBucket::GOOD_DRY_TOP_PAIR_MIN)
            {
                0.75
            } else {
                0.0
            }
        });
        let mut changed = shifted > 0.0;
        if ctx.to_call > 0
            && ((ctx.bucket < BUCKET_TOP_PAIR_MIN && ctx.pot_odds >= 0.18)
                || (ctx.post_bucket.as_u8() <= PostflopBucket::VULNERABLE_TOP_PAIR_MAX
                    && ctx.pot_odds >= 0.26)
                || (ctx.bucket < BUCKET_OVERPAIR_MIN
                    && ctx.pot_odds >= 0.28
                    && ctx.active_opponents >= 3))
        {
            if let Some(f_i) = fold_idx {
                if let Some(c_i) = call_idx {
                    if probs[c_i] > 0.0 {
                        changed = true;
                    }
                    let cd = probs[c_i] * ctx.tuning.low_spr_bluff_suppress_ratio;
                    probs[c_i] -= cd;
                    shifted += cd;
                }
                probs[f_i] += shifted;
            }
        } else if let Some(c_i) = call_idx {
            probs[c_i] += shifted;
        }
        changed
    }

    fn apply_multiway_four_flush_and_shove(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        call_idx: Option<usize>,
    ) -> bool {
        /* 4) Multi-way 4-Flush Board & Cold-Shove Defense (all buckets):
         *    - On a 4-flush board against multiple opponents, anything weaker than 2nd-Nut Flush (bucket < 82)
         *      must NEVER bet/raise, and must fold to any meaningful bet (>= 4 BB or pot_odds >= 0.18).
         *    - Facing a massive multi-way shove (to_call >= 15 BB and pot_odds > 0.18), require at least
         *      Trips/Set (bucket >= 65) on clean boards or Strong Flush/Full House (bucket >= 80) on 3-flush boards! */
        if ctx.is_four_flush_board && ctx.bucket < BUCKET_SECOND_NUT_FLUSH {
            let shifted = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_MIN);
            let mut changed = shifted > 0.0;
            if ctx.to_call > 0 && (ctx.to_call >= ctx.bb * 4 || ctx.pot_odds >= 0.18) {
                if force_action(probs, ctx.legal_actions, FOLD) {
                    changed = true;
                }
            } else if let Some(c_i) = call_idx {
                let new_c = (probs[c_i] + shifted).max(0.95);
                if new_c > probs[c_i] {
                    changed = true;
                }
                probs[c_i] = new_c;
            }
            changed
        } else if ctx.to_call >= ctx.bb * 15 && ctx.pot_odds > 0.18 {
            let fold_multiway_shove = if ctx.round == ROUND_RIVER {
                ctx.bucket < BUCKET_TRIPS_MIN
                    || (ctx.is_three_flush && ctx.bucket < BUCKET_STRONG_FLUSH_MIN)
            } else {
                ctx.bucket < BUCKET_TWO_PAIR_MIN && !ctx.post_bucket.is_multiway_nut_draw()
            };
            fold_multiway_shove && force_action(probs, ctx.legal_actions, FOLD)
        } else {
            false
        }
    }
}
