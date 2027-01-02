/*! Priority Tier 2B: Postflop Hard Raise Caps, Draw Odds & Pot Control */
use super::{
    context::GuardContext,
    guard_id::{GuardId, GuardSet},
    helpers::{
        action_idx, apply_overbet_allin_cap, apply_river_bluff_cap, force_action, shift_action_to,
        shift_where_to, shift_where_to_check_floor, split_mass_between,
        split_mass_with_small_raise, zero_and_sum,
    },
    shared_postflop::{
        apply_shared_turn_draw_odds_fold, apply_shared_turn_river_free_pot_control,
        is_turn_overpriced_air,
    },
};
use crate::{
    cfr::{
        abstraction::{
            BUCKET_FLUSH_MIN, BUCKET_OVERPAIR_MIN, BUCKET_SECOND_NUT_FLUSH, BUCKET_STRAIGHT_MIN,
            BUCKET_STRONG_FLUSH_MIN, BUCKET_TRIPS_MIN, BUCKET_TWO_PAIR_MIN, BUCKET_WEAK_PAIR_MIN,
            PostflopBucket,
        },
        opponent_model::tracker::OpponentTracker,
    },
    game::config::{
        ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_POT, RAISE_THIRD_POT,
        ROUND_FLOP, ROUND_RIVER, ROUND_TURN,
    },
};

impl OpponentTracker {
    pub(super) fn apply_tier2_postflop_caps_and_pot_control(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.is_preflop {
            return;
        }
        apply_overbet_allin_cap(self, probs, ctx, reasons);
        apply_river_bluff_cap(self, probs, ctx, false, reasons);
        self.apply_allin_bluff_and_air_gutshot_guards(probs, ctx, reasons);
        self.apply_turn_draw_odds_guard(probs, ctx, reasons);
        self.apply_free_pot_control_caps(probs, ctx, reasons);
        self.apply_facing_bet_pot_control_caps(probs, ctx, reasons);
        self.apply_straight_flush_and_river_overbet_caps(probs, ctx, reasons);
    }

    fn apply_allin_bluff_and_air_gutshot_guards(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let pb = ctx.post_bucket;
        if pb.as_u8() < PostflopBucket::FLUSH_OESD_COMBO_DRAW_MIN
            && !(ctx.round == ROUND_FLOP && pb.is_nut_or_combo_draw())
            && self.is_guard_enabled(GuardId::PostAllinBluffCap)
            && shift_action_to(
                probs,
                ctx.legal_actions,
                ALL_IN,
                &[RAISE_POT, RAISE_HALF_POT, RAISE_THIRD_POT, CALL_CHECK],
            ) > 0.0
        {
            reasons.insert(GuardId::PostAllinBluffCap);
        }

        if (pb.is_air_or_weak_draw() || pb.is_crushed_or_three_flush_bottom_pair())
            && !ctx.has_priced_turn_one_card_fd
            && self.is_guard_enabled(GuardId::PostAirGutshotGuard)
        {
            if let Some(ai_i) = action_idx(ctx.legal_actions, ALL_IN)
                && probs[ai_i] > 0.0
            {
                probs[ai_i] = 0.0;
                reasons.insert(GuardId::PostAirGutshotGuard);
            }
            if ctx.to_call > 0 && (pb.is_air_or_weak_draw() || pb.is_crushed_pair()) {
                let raise_p: f64 = ctx
                    .legal_actions
                    .iter()
                    .enumerate()
                    .filter(|&(_, &a)| (RAISE_MIN..ALL_IN).contains(&a))
                    .map(|(i, _)| probs[i])
                    .sum();
                let is_flop_subgame_bluff_raise = ctx.from_subgame
                    && ctx.round == ROUND_FLOP
                    && ctx.active_opponents == 1
                    && !ctx.is_three_flush
                    && (!ctx.is_paired_board || ctx.to_call <= ctx.bb * 2)
                    && !ctx.profile.is_passive_station
                    && pb.is_air_or_weak_draw()
                    && ctx.pot_odds <= 0.30
                    && ctx.raw_fold_prob < 0.30
                    && raise_p >= 0.35
                    && (ctx.my_chips <= 0 || ctx.to_call * 3 < ctx.my_chips);
                if is_flop_subgame_bluff_raise {
                    return;
                }
                let shifted_raise = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_MIN);
                let is_flop_subgame_priced_float = ctx.from_subgame
                    && ctx.round == ROUND_FLOP
                    && ctx.active_opponents == 1
                    && !ctx.is_three_flush
                    && (!ctx.is_paired_board
                        || ctx.to_call <= ctx.bb * 4
                        || (ctx.pot_odds <= 0.27
                            && ctx.raw_fold_prob <= 0.15
                            && pb.as_u8() >= PostflopBucket::STRONG_OVERCARDS_MIN))
                    && !ctx.profile.is_passive_station
                    && (pb.is_air_or_weak_draw() || pb.is_crushed_pair())
                    && ctx.pot_odds <= 0.32
                    && ctx.raw_fold_prob <= 0.35
                    && (ctx.my_chips <= 0 || ctx.to_call * 3 < ctx.my_chips);
                let is_flop_small_overcard_float = ctx.round == ROUND_FLOP
                    && ctx.active_opponents == 1
                    && !ctx.is_three_flush
                    && ((ctx.to_call <= ctx.bb * 4
                        && ctx.pot_odds <= 0.31
                        && pb.as_u8() >= PostflopBucket::STRONG_OVERCARDS_MIN
                        && pb.is_air_or_weak_draw())
                        || (ctx.to_call <= ctx.bb * 9
                            && ctx.pot_odds <= 0.28
                            && pb.as_u8() >= PostflopBucket::GUTSHOT_ONE_OVER_OR_BDFD_MIN
                            && pb.is_air_or_weak_draw()
                            && (ctx.my_chips <= 0 || ctx.to_call * 5 < ctx.my_chips))
                        || (ctx.profile.is_overbet_bluffer
                            && ((pb.as_u8() >= PostflopBucket::STRONG_ACE_KING_MIN
                                && ctx.pot_odds <= 0.32)
                                || (pb.as_u8() >= PostflopBucket::GUTSHOT_TWO_OVER_MIN
                                    && ctx.pot_odds <= 0.34))
                            && (ctx.my_chips <= 0 || ctx.to_call * 4 < ctx.my_chips)));
                let is_flop_float = is_flop_small_overcard_float || is_flop_subgame_priced_float;
                let overpriced = !is_flop_float
                    && ((ctx.round < ROUND_RIVER
                        && ctx.to_call >= ctx.bb * 2
                        && ctx.pot_odds >= 0.25)
                        || is_turn_overpriced_air(ctx)
                        || (ctx.round == ROUND_FLOP
                            && ctx.to_call >= ctx.bb
                            && ctx.pot_odds > 0.12
                            && (pb.is_high_card() || pb.is_crushed_pair())));
                if overpriced && force_action(probs, ctx.legal_actions, FOLD) {
                    reasons.insert(GuardId::PostAirGutshotGuard);
                } else if !overpriced && shifted_raise > 0.0 {
                    let target = if ctx.pot_odds <= 0.16 || is_flop_float {
                        CALL_CHECK
                    } else {
                        FOLD
                    };
                    if let Some(t_i) = action_idx(ctx.legal_actions, target) {
                        probs[t_i] += shifted_raise;
                        reasons.insert(GuardId::PostAirGutshotGuard);
                    }
                }
            }
        }
    }

    fn is_clean_subgame_flop_draw_semibluff(probs: &[f64], ctx: &GuardContext<'_>) -> bool {
        if !(ctx.from_subgame
            && ctx.round == ROUND_FLOP
            && ctx.to_call > 0
            && !ctx.is_three_flush
            && !ctx.is_paired_board
            && ctx.pot_odds <= 0.42
            && ctx.post_bucket.is_non_nut_draw())
        {
            return false;
        }
        let non_allin_raise: f64 = ctx
            .legal_actions
            .iter()
            .enumerate()
            .filter(|&(_, &a)| (RAISE_MIN..ALL_IN).contains(&a))
            .map(|(i, _)| probs[i])
            .sum();
        non_allin_raise >= 0.50
    }

    fn apply_turn_draw_odds_guard(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let pb = ctx.post_bucket;
        if ctx.round == ROUND_FLOP
            && !ctx.profile.is_overbet_bluffer
            && !Self::is_clean_subgame_flop_draw_semibluff(probs, ctx)
            && ctx.to_call >= ctx.bb * 4
            && pb.is_non_nut_draw()
            && self.is_guard_enabled(GuardId::FlopDrawOddsFold)
        {
            let max_flop_draw_odds = if pb.as_u8() <= PostflopBucket::STRAIGHT_DRAW_MAX {
                0.34
            } else {
                0.38
            };
            if ctx.pot_odds > max_flop_draw_odds && force_action(probs, ctx.legal_actions, FOLD) {
                reasons.insert(GuardId::FlopDrawOddsFold);
                return;
            }
        }
        apply_shared_turn_draw_odds_fold(self, probs, ctx, reasons);
    }

    fn apply_free_pot_control_caps(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let pb = ctx.post_bucket;
        if ctx.round == ROUND_FLOP
            && ctx.to_call == 0
            && self.is_guard_enabled(GuardId::PostPotControlCap)
        {
            let is_clean_hu_flop_subgame = ctx.from_subgame
                && ctx.active_opponents == 1
                && ctx.is_clean_board()
                && !ctx.profile.is_passive_station
                && !ctx.profile.is_sticky_caller
                && ctx.pot >= ctx.bb * 8;
            let clean_hu_3bet_cbet = ctx.active_opponents == 1
                && !ctx.profile.is_sticky_caller
                && !ctx.profile.is_passive_station
                && !ctx.is_three_flush
                && (ctx.my_chips == 0 || ctx.my_chips > ctx.pot);
            let allow_compact_hu_3bet_cbet = !is_clean_hu_flop_subgame
                && clean_hu_3bet_cbet
                && ctx.pot >= ctx.bb * 8
                && pb.is_air_or_weak_draw();
            let air_cap_blocked = if clean_hu_3bet_cbet {
                !allow_compact_hu_3bet_cbet && pb.as_u8() < PostflopBucket::STRONG_OVERCARDS_MIN
            } else {
                pb.is_air_or_weak_draw()
            };
            let compact_hu_3bet_mid_pair = clean_hu_3bet_cbet
                && ctx.pot >= ctx.bb * 10
                && pb.in_range(
                    PostflopBucket::MID_UNDERPAIR_MIN,
                    PostflopBucket::DRY_MID_OR_UNDERPAIR_MAX,
                );
            let should_cap_flop = !is_clean_hu_flop_subgame
                && ((air_cap_blocked && ctx.pot >= ctx.bb * 8)
                    || (!compact_hu_3bet_mid_pair
                        && pb.in_range(
                            BUCKET_WEAK_PAIR_MIN as u8,
                            PostflopBucket::DRY_MID_OR_UNDERPAIR_MAX,
                        )
                        && ctx.pot >= ctx.bb * 10)
                    || (ctx.profile.is_sticky_caller && pb.is_high_card()));
            let mut changed = false;
            if allow_compact_hu_3bet_cbet {
                let oversized = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_HALF_POT);
                if oversized > 0.0 {
                    changed = true;
                    split_mass_with_small_raise(probs, ctx.legal_actions, oversized, 0.50);
                }
            } else if compact_hu_3bet_mid_pair {
                changed |= shift_where_to(
                    probs,
                    ctx.legal_actions,
                    |a| a >= RAISE_HALF_POT,
                    &[RAISE_MIN, RAISE_THIRD_POT, CALL_CHECK],
                );
            } else if should_cap_flop {
                let floor = if ctx.profile.is_sticky_caller && ctx.pot < ctx.bb * 8 {
                    0.90
                } else {
                    0.95
                };
                changed |=
                    shift_where_to_check_floor(probs, ctx.legal_actions, |a| a >= RAISE_MIN, floor);
            } else if ctx.from_subgame && ctx.pot < ctx.bb * 8 && pb.is_high_card() {
                let cap_min_act = if pb.is_pure_rag_air() {
                    RAISE_HALF_POT
                } else {
                    RAISE_POT
                };
                let oversized = zero_and_sum(probs, ctx.legal_actions, |a| a >= cap_min_act);
                if oversized > 0.0 {
                    changed = true;
                    split_mass_with_small_raise(probs, ctx.legal_actions, oversized, 0.50);
                }
            }
            if ctx.pot >= ctx.bb * 8 && pb.is_non_nut_draw() {
                let oversized = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_HALF_POT);
                if oversized > 0.0 {
                    changed = true;
                    split_mass_with_small_raise(probs, ctx.legal_actions, oversized, 0.50);
                }
            }
            let is_monotone_flop_bare_one_pair = ctx.is_three_flush
                && ctx.bucket >= BUCKET_WEAK_PAIR_MIN
                && ctx.bucket < BUCKET_TWO_PAIR_MIN
                && !pb.has_one_pair_redraw()
                && (ctx.my_chips == 0
                    || (ctx.my_chips >= ctx.bb * 20 && ctx.my_chips * 10 > ctx.pot * 11));
            if is_monotone_flop_bare_one_pair {
                let oversized = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_HALF_POT);
                if oversized > 0.0 {
                    changed = true;
                    split_mass_with_small_raise(probs, ctx.legal_actions, oversized, 0.70);
                }
            }
            if changed {
                reasons.insert(GuardId::PostPotControlCap);
            }
        }

        apply_shared_turn_river_free_pot_control(self, probs, ctx, reasons);
    }

    fn apply_facing_bet_pot_control_caps(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let pb = ctx.post_bucket;
        /* Pair + Strong Draw Defense on Flop & Turn (bucket 33 or 38) */
        if ctx.round < ROUND_RIVER
            && ctx.to_call > 0
            && pb.has_pair_redraw()
            && ctx.pot_odds <= 0.35
            && !ctx.is_three_flush
            && let (Some(f_i), Some(c_i)) = (
                action_idx(ctx.legal_actions, FOLD),
                action_idx(ctx.legal_actions, CALL_CHECK),
            )
        {
            let shift = probs[f_i] * 0.85;
            probs[f_i] -= shift;
            probs[c_i] = (probs[c_i] + shift).max(0.80);
        }

        /* Flop facing a significant bet: call only with weak/medium pairs & bare draws instead of check-raising */
        let flop_pair_cap_max = if ctx.profile.is_known_maniac
            || ctx.profile.is_overbet_bluffer
            || ctx.profile.is_hyper_aggressor
            || (self.flop_cbet_opps >= 4 && self.flop_cbet_freq() >= 0.65)
        {
            PostflopBucket::STRONG_DRY_TOP_PAIR_MIN as usize
        } else {
            PostflopBucket::GOOD_DRY_TOP_PAIR_MIN as usize
        };
        let keep_sg_draw = Self::is_clean_subgame_flop_draw_semibluff(probs, ctx);
        let clean_subgame_flop_overpair = ctx.from_subgame
            && ctx.bucket >= BUCKET_OVERPAIR_MIN
            && !ctx.is_three_flush
            && !ctx.is_paired_board
            && !ctx.is_four_board_danger;
        let clean_subgame_flop_maniac_tp = ctx.from_subgame
            && ctx.profile.is_known_maniac
            && ctx.is_clean_board()
            && !ctx.is_dangerous_board
            && ctx.to_call < ctx.bb * 15
            && ctx.pot_odds <= 0.38
            && pb.as_u8() >= PostflopBucket::STRONG_DRY_TOP_PAIR_MIN;
        if ctx.round == ROUND_FLOP
            && (((BUCKET_WEAK_PAIR_MIN..=flop_pair_cap_max).contains(&ctx.bucket)
                && !clean_subgame_flop_maniac_tp
                && ctx.to_call >= ctx.bb * 2
                && ctx.pot_odds >= 0.24)
                || (pb.is_non_nut_draw()
                    && !keep_sg_draw
                    && ctx.to_call > 0
                    && (ctx.to_call >= ctx.bb * 4 || ctx.pot_odds >= 0.30))
                || (ctx.to_call >= ctx.bb * 8
                    && ctx.pot >= ctx.bb * 18
                    && ctx.bucket < BUCKET_TWO_PAIR_MIN
                    && !clean_subgame_flop_overpair
                    && !clean_subgame_flop_maniac_tp
                    && !keep_sg_draw)
                || (ctx.to_call > 0
                    && ctx.pot >= ctx.bb * 22
                    && (ctx.my_chips == 0 || ctx.my_chips >= ctx.to_call + ctx.bb * 18)
                    && ctx.bucket < BUCKET_OVERPAIR_MIN))
            && self.is_guard_enabled(GuardId::PostPotControlCap)
            && shift_where_to(probs, ctx.legal_actions, |a| a >= RAISE_MIN, &[CALL_CHECK])
        {
            reasons.insert(GuardId::PostPotControlCap);
        }

        /* Turn/River facing a bet: never probe-raise or check-raise with marginal hands or non-straights on 4-board danger */
        if ((ctx.round == ROUND_TURN
            && ((ctx.bucket < BUCKET_OVERPAIR_MIN && !pb.is_combo_draw())
                || (pb.as_u8() < PostflopBucket::CLEAN_TWO_PAIR_MIN
                    && (ctx.to_call >= ctx.bb * 4 || ctx.is_paired_board || ctx.is_three_flush))))
            || (ctx.round >= ROUND_TURN
                && ctx.is_four_board_danger
                && ctx.bucket < BUCKET_STRAIGHT_MIN))
            && ctx.to_call > 0
            && self.is_guard_enabled(GuardId::PostPotControlCap)
        {
            let shifted = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_MIN);
            if shifted > 0.0
                && let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK)
            {
                probs[c_i] += shifted;
                reasons.insert(GuardId::PostPotControlCap);
            }
        }
    }

    fn apply_straight_flush_and_river_overbet_caps(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.round != ROUND_RIVER {
            return;
        }
        let pb = ctx.post_bucket;
        let allow_free_station_value = ctx.to_call == 0
            && ctx.profile.is_passive_station
            && !(ctx.is_three_flush && ctx.is_paired_board)
            && !ctx.is_four_flush_board;
        if ctx.is_dominated_river_straight
            && ctx.to_call > 0
            && !ctx.is_allin_call
            && (ctx.is_four_straight_board || ctx.to_call >= ctx.bb * 4)
            && self.is_guard_enabled(GuardId::PostPairedFlushStraightCap)
        {
            if shift_where_to(probs, ctx.legal_actions, |a| a >= RAISE_MIN, &[CALL_CHECK]) {
                reasons.insert(GuardId::PostPairedFlushStraightCap);
            }
        } else if pb.is_board_chop_or_idiot_straight()
            && (ctx.is_four_straight_board || ctx.is_four_flush_board)
            && self.is_guard_enabled(GuardId::PostPairedFlushStraightCap)
        {
            let changed = if ctx.to_call > 0 {
                shift_where_to(
                    probs,
                    ctx.legal_actions,
                    |a| a >= RAISE_HALF_POT,
                    &[CALL_CHECK],
                )
            } else {
                shift_where_to(
                    probs,
                    ctx.legal_actions,
                    |a| a >= RAISE_POT,
                    &[RAISE_THIRD_POT, CALL_CHECK],
                )
            };
            if changed {
                reasons.insert(GuardId::PostPairedFlushStraightCap);
            }
        } else if pb.is_non_idiot_straight()
            && !allow_free_station_value
            && (ctx.is_four_flush_board || (ctx.is_three_flush && ctx.is_paired_board))
            && self.is_guard_enabled(GuardId::PostPairedFlushStraightCap)
        {
            let is_aggro_opp = ctx.profile.is_known_maniac || ctx.profile.is_overbet_bluffer;
            if ctx.to_call == 0 {
                let shifted = if is_aggro_opp && !ctx.is_four_flush_board {
                    zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_POT)
                } else {
                    zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_HALF_POT)
                };
                if shifted > 0.0 {
                    let target_bet = if is_aggro_opp && !ctx.is_four_flush_board {
                        RAISE_HALF_POT
                    } else {
                        RAISE_THIRD_POT
                    };
                    split_mass_between(
                        probs,
                        ctx.legal_actions,
                        shifted,
                        target_bet,
                        CALL_CHECK,
                        0.70,
                    );
                    reasons.insert(GuardId::PostPairedFlushStraightCap);
                }
            } else {
                let cap_limit = if is_aggro_opp && !ctx.is_four_flush_board {
                    RAISE_POT
                } else {
                    RAISE_HALF_POT
                };
                if (ctx.is_four_flush_board || ctx.to_call >= ctx.bb * 8)
                    && shift_where_to(probs, ctx.legal_actions, |a| a >= cap_limit, &[CALL_CHECK])
                {
                    reasons.insert(GuardId::PostPairedFlushStraightCap);
                }
            }
        } else if pb.in_range(
            BUCKET_WEAK_PAIR_MIN as u8,
            PostflopBucket::TRIPS_OR_SET_FLUSH_REDRAW,
        ) && self.is_guard_enabled(GuardId::PostRiverOverbetCap)
        {
            Self::cap_dangerous_river_overbets(probs, ctx, allow_free_station_value, reasons);
        } else if ctx.is_four_flush_board
            && ctx.to_call >= ctx.bb * 6
            && pb.in_range(BUCKET_FLUSH_MIN as u8, BUCKET_SECOND_NUT_FLUSH as u8)
            && self.is_guard_enabled(GuardId::PostPairedFlushStraightCap)
            && shift_where_to(
                probs,
                ctx.legal_actions,
                |a| {
                    if ctx.bucket >= BUCKET_STRONG_FLUSH_MIN {
                        a >= RAISE_POT
                    } else {
                        a >= RAISE_HALF_POT
                    }
                },
                &[CALL_CHECK],
            )
        {
            reasons.insert(GuardId::PostPairedFlushStraightCap);
        }
    }

    fn cap_dangerous_river_overbets(
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        allow_free_station_value: bool,
        reasons: &mut GuardSet,
    ) {
        let is_dangerous =
            ctx.is_dangerous_board || ctx.is_three_flush || ctx.is_three_straight_board;
        let cap_paired_river_non_trips = ctx.is_paired_board
            && ctx.bucket < BUCKET_TRIPS_MIN
            && ctx.to_call >= ctx.bb * 4
            && ctx.pot_odds >= 0.20;
        if !is_dangerous && !cap_paired_river_non_trips {
            return;
        }
        let is_aggro_opp = ctx.profile.is_known_maniac || ctx.profile.is_overbet_bluffer;
        if ctx.to_call > 0 {
            let aggro_strong_value_exempt = is_aggro_opp
                && !ctx.is_four_board_danger
                && (ctx.bucket >= BUCKET_TRIPS_MIN
                    || (ctx.post_bucket.as_u8() >= PostflopBucket::CLEAN_TWO_PAIR_MIN
                        && !ctx.is_three_flush
                        && !ctx.is_paired_board));
            if !aggro_strong_value_exempt
                && (cap_paired_river_non_trips
                    || ctx.post_bucket.as_u8() < PostflopBucket::CLEAN_TWO_PAIR_MIN
                    || ctx.to_call >= ctx.bb * 4)
                && shift_where_to(probs, ctx.legal_actions, |a| a >= RAISE_MIN, &[CALL_CHECK])
            {
                reasons.insert(GuardId::PostRiverOverbetCap);
            }
        } else if is_dangerous
            && ctx.to_call == 0
            && !allow_free_station_value
            && ctx.post_bucket.as_u8() <= PostflopBucket::RIVER_DANGEROUS_OVERBET_CAP_MAX
        {
            let changed = if ctx.bucket >= BUCKET_TWO_PAIR_MIN && !ctx.is_four_board_danger {
                if is_aggro_opp {
                    shift_where_to(
                        probs,
                        ctx.legal_actions,
                        |a| a >= RAISE_POT,
                        &[RAISE_HALF_POT, RAISE_THIRD_POT, RAISE_MIN, CALL_CHECK],
                    )
                } else {
                    shift_where_to(
                        probs,
                        ctx.legal_actions,
                        |a| a >= RAISE_HALF_POT,
                        &[RAISE_THIRD_POT, RAISE_MIN, CALL_CHECK],
                    )
                }
            } else if ctx.is_three_flush || ctx.is_four_board_danger {
                shift_where_to_check_floor(
                    probs,
                    ctx.legal_actions,
                    |a| a >= RAISE_HALF_POT,
                    ctx.tuning.river_dangerous_check_floor,
                )
            } else {
                shift_where_to(
                    probs,
                    ctx.legal_actions,
                    |a| a >= RAISE_HALF_POT,
                    &[RAISE_THIRD_POT, CALL_CHECK],
                )
            };
            if changed {
                reasons.insert(GuardId::PostRiverOverbetCap);
            }
        }
    }
}
