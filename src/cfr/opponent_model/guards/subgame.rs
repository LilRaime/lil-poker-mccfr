/*! `SubgameSolver` Turn/River (`round >= 3`) Essential Safety Invariants */
use super::super::tracker::OpponentTracker;
use super::context::GuardContext;
use super::guard_id::{GuardId, GuardSet};
use super::helpers::{
    action_idx, allow_sub_tp_river_overbet_catch, apply_overbet_allin_cap, apply_pot_commit_rescue,
    apply_river_bluff_cap, first_action_idx, force_action, shift_action_to, zero_and_sum,
};
use super::shared_postflop::{
    apply_shared_turn_draw_odds_fold, apply_shared_turn_river_free_pot_control,
    has_three_plus_overcards, is_turn_commit_underpair_fold, is_turn_heavy_mid_pair_fold,
    is_turn_overpriced_air, is_turn_paired_or_flush_underpair_fold,
    is_unpaired_third_or_worse_pair,
};
use crate::{
    cfr::abstraction::{
        BUCKET_FLUSH_MIN, BUCKET_OVERPAIR_MIN, BUCKET_SECOND_NUT_FLUSH, BUCKET_STRAIGHT_MAX,
        BUCKET_STRAIGHT_MIN, BUCKET_TOP_PAIR_MIN, BUCKET_TRIPS_MIN, BUCKET_TWO_PAIR_MIN,
        BUCKET_WEAK_PAIR_MIN, PostflopBucket,
    },
    game::config::{
        ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT, ROUND_RIVER,
        ROUND_TURN,
    },
};

impl OpponentTracker {
    pub(super) fn apply_subgame_postflop_guards(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        apply_overbet_allin_cap(self, probs, ctx, reasons);
        self.apply_subgame_reraise_cap(probs, ctx, reasons);
        if ctx.post_bucket.is_air_or_weak_draw()
            && self.is_guard_enabled(GuardId::PostAllinBluffCap)
        {
            if shift_action_to(probs, ctx.legal_actions, ALL_IN, &[CALL_CHECK]) > 0.0 {
                reasons.insert(GuardId::PostAllinBluffCap);
            }
        } else if self.is_guard_enabled(GuardId::PostAllinBluffCap)
            && (ctx.bucket < 25 || (ctx.is_paired_board && ctx.bucket < BUCKET_WEAK_PAIR_MIN))
            && (ctx.my_chips == 0 || ctx.my_chips * 4 > ctx.pot * 3)
        {
            let targets: &[u8] = if ctx.to_call > 0 {
                &[CALL_CHECK]
            } else {
                &[RAISE_THIRD_POT, RAISE_MIN, CALL_CHECK]
            };
            if shift_action_to(probs, ctx.legal_actions, ALL_IN, targets) > 0.0 {
                reasons.insert(GuardId::PostAllinBluffCap);
            }
        }
        apply_river_bluff_cap(self, probs, ctx, true, reasons);
        apply_shared_turn_river_free_pot_control(self, probs, ctx, reasons);
        self.apply_subgame_nut_value_floor(probs, ctx, reasons);
        self.apply_subgame_air_and_draw_odds_fold(probs, ctx, reasons);
        self.apply_subgame_four_board_fold(probs, ctx, reasons);
        self.apply_subgame_shove_defense(probs, ctx, reasons);
        self.apply_subgame_barrel_fold(probs, ctx, reasons);
        self.apply_subgame_overbet_bluff_catch(probs, ctx, reasons);
        apply_pot_commit_rescue(self, probs, ctx, reasons, GuardId::PotCommitTerminal, false);
    }

    fn apply_subgame_air_and_draw_odds_fold(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.to_call <= 0 || ctx.never_fold_postflop {
            return;
        }
        let pb = ctx.post_bucket;
        if (pb.is_air_or_weak_draw() || pb.is_crushed_pair())
            && !ctx.has_priced_turn_one_card_fd
            && self.is_guard_enabled(GuardId::PostAirGutshotGuard)
        {
            let overpriced_air = is_turn_overpriced_air(ctx)
                || (ctx.round == ROUND_RIVER
                    && ctx.to_call >= ctx.bb * 2
                    && ((ctx.pot_odds >= 0.18 && (pb.is_pure_rag_air() || pb.is_crushed_pair()))
                        || (ctx.pot_odds >= 0.28 && pb.is_high_card())));
            if overpriced_air && force_action(probs, ctx.legal_actions, FOLD) {
                reasons.insert(GuardId::PostAirGutshotGuard);
                return;
            }
        }
        apply_shared_turn_draw_odds_fold(self, probs, ctx, reasons);
    }

    fn apply_subgame_shove_defense(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.to_call <= 0
            || ctx.never_fold_postflop
            || !self.is_guard_enabled(GuardId::ShoveDefenseFold)
        {
            return;
        }
        let is_subgame_shove =
            (ctx.is_allin_call && ctx.to_call >= ctx.bb * 5 && ctx.pot_odds >= 0.22)
                || (ctx.round == ROUND_RIVER && ctx.to_call >= ctx.bb * 12 && ctx.pot_odds >= 0.30)
                || (ctx.round == ROUND_TURN && ctx.to_call >= ctx.bb * 12 && ctx.pot_odds >= 0.30);
        if !is_subgame_shove {
            return;
        }
        let pre_pot = (ctx.pot - ctx.to_call).max(1);
        let pb = ctx.post_bucket;
        let is_clean_moderate_river = !ctx.is_paired_board
            && !ctx.is_three_flush
            && !ctx.is_four_board_danger
            && !ctx.is_dangerous_board
            && ctx.to_call < ctx.bb * 25;
        let river_one_pair_floor = if ctx.is_dry_short_spr_river_bet
            || (is_clean_moderate_river && ctx.raw_fold_prob < 0.45)
        {
            PostflopBucket::CLEAN_MID_PAIR_MIN as usize
        } else if is_clean_moderate_river {
            BUCKET_TOP_PAIR_MIN
        } else {
            PostflopBucket::DRY_WEAK_TOP_PAIR as usize
        };
        let is_extreme_overbet_jam =
            ctx.to_call >= ctx.bb * 20 && (ctx.to_call >= pre_pot * 3 || ctx.pot_odds >= 0.44);
        let is_river_one_pair_jam = ctx.round == ROUND_RIVER
            && !ctx.profile.is_overbet_bluffer
            && ((!ctx.profile.is_known_maniac && ctx.bucket < river_one_pair_floor)
                || (pb.as_u8() <= PostflopBucket::BOTTOM_PAIR_REDRAW
                    && ctx.to_call >= ctx.bb * 10
                    && ctx.pot_odds >= 0.25)
                || (ctx.is_paired_board
                    && ctx.bucket < BUCKET_OVERPAIR_MIN
                    && ctx.to_call >= ctx.bb * 15
                    && ctx.pot_odds >= 0.23
                    && !(ctx.profile.is_known_maniac && ctx.bucket >= BUCKET_TOP_PAIR_MIN)
                    && !(ctx.bucket >= 42
                        && !ctx.is_allin_call
                        && ctx.to_call < ctx.bb * 25
                        && ctx.pot_odds <= 0.36)));
        let is_turn_structural_weak_jam = ctx.round == ROUND_TURN
            && !pb.is_strong_draw()
            && ((ctx.is_three_flush && ctx.bucket < BUCKET_TOP_PAIR_MIN)
                || ((pb.as_u8() <= PostflopBucket::DRY_WEAK_BOTTOM_PAIR_MAX
                    || (!ctx.profile.is_overbet_bluffer
                        && pb.as_u8() <= PostflopBucket::BOTTOM_PAIR_REDRAW))
                    && ctx.to_call >= ctx.bb * 10
                    && ctx.pot_odds >= 0.25)
                || (ctx.to_call >= ctx.bb * 28
                    && ctx.pot_odds >= 0.36
                    && ctx.bucket < BUCKET_TOP_PAIR_MIN
                    && !pb.has_pair_redraw()));
        let exempt_paired_turn_tp = ctx.is_paired_board
            && ctx.bucket >= 42
            && !ctx.is_allin_call
            && ctx.pot_odds <= 0.36
            && (ctx.my_chips == 0 || ctx.to_call * 2 < ctx.my_chips)
            && !is_extreme_overbet_jam;
        let clean_turn_mid_continue = !ctx.is_paired_board
            && !ctx.is_three_flush
            && !ctx.is_four_board_danger
            && !ctx.is_allin_call
            && ctx.to_call < ctx.bb * 20
            && ctx.pot_odds <= 0.36
            && (ctx.my_chips == 0 || ctx.to_call * 2 < ctx.my_chips)
            && pb.as_u8() >= PostflopBucket::CLEAN_MID_PAIR_MIN
            && ctx.raw_fold_prob < 0.45;
        let is_turn_one_pair_jam = is_turn_structural_weak_jam
            || (ctx.round == ROUND_TURN
                && !pb.is_strong_draw()
                && !ctx.profile.is_overbet_bluffer
                && ((is_extreme_overbet_jam
                    && pb.as_u8() < PostflopBucket::VULNERABLE_TWO_PAIR_MAX)
                    || (ctx.is_paired_board
                        && pb.as_u8() < PostflopBucket::HIGH_VULNERABLE_OVERPAIR
                        && !exempt_paired_turn_tp
                        && !(ctx.profile.is_known_maniac && ctx.bucket >= BUCKET_TOP_PAIR_MIN))
                    || (ctx.is_three_flush
                        && !ctx.profile.is_known_maniac
                        && (ctx.bucket < BUCKET_TOP_PAIR_MIN
                            || (ctx.bucket <= BUCKET_OVERPAIR_MIN
                                && (ctx.is_allin_call || ctx.to_call >= ctx.bb * 18))))
                    || (!ctx.profile.is_known_maniac
                        && !exempt_paired_turn_tp
                        && !clean_turn_mid_continue
                        && ctx.bucket < BUCKET_TOP_PAIR_MIN
                        && (!pb.has_pair_redraw() || ctx.pot_odds >= 0.44))
                    || (!ctx.profile.is_known_maniac
                        && !exempt_paired_turn_tp
                        && ctx.to_call >= ctx.bb * 20
                        && ctx.pot_odds >= 0.30
                        && ctx.pot >= ctx.bb * 30
                        && pb.as_u8() <= PostflopBucket::DRY_WEAK_TOP_PAIR
                        && !pb.has_pair_redraw())));
        let is_river_heavy_weak_pair_jam = ctx.round == ROUND_RIVER
            && ctx.to_call >= ctx.bb * 25
            && ctx.pot_odds >= 0.32
            && ctx.bucket < BUCKET_TOP_PAIR_MIN
            && !allow_sub_tp_river_overbet_catch(self, ctx);
        let is_river_dangerous_two_pair_overbet_jam = ctx.round == ROUND_RIVER
            && !ctx.profile.is_overbet_bluffer
            && !ctx.profile.is_known_maniac
            && (ctx.is_three_flush || ctx.is_dangerous_board)
            && pb.as_u8() < PostflopBucket::CLEAN_TWO_PAIR_MIN
            && ctx.to_call >= ctx.bb * 20
            && ctx.to_call >= pre_pot * 2
            && ctx.pot_odds >= 0.38;
        let mut is_trash = is_river_one_pair_jam
            || is_turn_one_pair_jam
            || is_river_heavy_weak_pair_jam
            || is_river_dangerous_two_pair_overbet_jam;
        if !is_trash
            && !ctx.profile.is_overbet_bluffer
            && self.is_guard_enabled(GuardId::RangeEquityShoveFold)
        {
            is_trash = self.is_range_equity_shove_trash(ctx, reasons);
        }
        if is_trash && force_action(probs, ctx.legal_actions, FOLD) {
            reasons.insert(GuardId::ShoveDefenseFold);
        }
    }

    fn apply_subgame_reraise_cap(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.to_call <= 0
            || ctx.is_allin_call
            || !self.is_guard_enabled(GuardId::PostSubgameReraiseCap)
        {
            return;
        }
        let pb = ctx.post_bucket;
        let cap_one_pair = ctx.bucket < BUCKET_TWO_PAIR_MIN
            && (ctx.round == ROUND_TURN
                || ctx.bucket < BUCKET_TOP_PAIR_MIN
                || ctx.is_paired_board
                || ctx.is_three_flush
                || ctx.is_four_board_danger
                || ctx.to_call * 3 >= ctx.pot * 2
                || ctx.to_call >= ctx.bb * 2
                || ctx.pot_odds >= 0.20);
        let cap_four_board_non_straight =
            ctx.round >= ROUND_TURN && ctx.is_four_board_danger && ctx.bucket < BUCKET_STRAIGHT_MIN;
        let cap_three_flush_non_flush = ctx.is_three_flush
            && ctx.pot_odds >= 0.16
            && ctx.bucket < BUCKET_FLUSH_MIN
            && !pb.has_trips_flush_redraw();
        let cap_dangerous_river_non_nut = ctx.round == ROUND_RIVER
            && (ctx.is_dangerous_board || ctx.is_three_flush || ctx.is_three_straight_board)
            && pb.in_range(
                BUCKET_WEAK_PAIR_MIN as u8,
                PostflopBucket::TRIPS_OR_SET_FLUSH_REDRAW,
            )
            && (pb.as_u8() < PostflopBucket::CLEAN_TWO_PAIR_MIN || ctx.to_call >= ctx.bb * 4);
        let cap_deep_bottom_two_pair = ctx.round == ROUND_TURN
            && pb.is_vulnerable_two_pair()
            && ctx.my_chips > ctx.bb * 55
            && ctx.to_call >= ctx.bb * 5
            && !ctx.profile.is_known_maniac
            && !ctx.profile.is_overbet_bluffer;
        let cap_four_flush_non_nut = ctx.round >= ROUND_TURN
            && ctx.is_four_flush_board
            && (ctx.bucket < BUCKET_SECOND_NUT_FLUSH
                || (ctx.bucket == BUCKET_SECOND_NUT_FLUSH
                    && (ctx.to_call >= ctx.bb * 4 || ctx.pot_odds >= 0.25)));
        let cap_paired_three_flush_non_nut = ctx.round >= ROUND_TURN
            && ctx.is_paired_board
            && ctx.is_three_flush
            && (ctx.bucket <= PostflopBucket::GOOD_TWO_CARD_FLUSH as usize
                || (ctx.bucket == BUCKET_SECOND_NUT_FLUSH
                    && (ctx.to_call >= ctx.bb * 4 || ctx.pot_odds >= 0.24)));
        let cap_paired_river_non_trips = ctx.round == ROUND_RIVER
            && ctx.is_paired_board
            && ctx.bucket < BUCKET_TRIPS_MIN
            && ctx.to_call >= ctx.bb * 4
            && ctx.pot_odds >= 0.20;
        let cap_dominated_river_straight = ctx.is_dominated_river_straight
            && (ctx.is_four_straight_board || ctx.to_call >= ctx.bb * 4 || ctx.pot >= ctx.bb * 10);
        if !cap_one_pair
            && !cap_four_board_non_straight
            && !cap_three_flush_non_flush
            && !cap_dangerous_river_non_nut
            && !cap_deep_bottom_two_pair
            && !cap_four_flush_non_nut
            && !cap_paired_three_flush_non_nut
            && !cap_paired_river_non_trips
            && !cap_dominated_river_straight
        {
            return;
        }
        let shifted = zero_and_sum(probs, ctx.legal_actions, |a| a >= RAISE_MIN);
        if shifted > 0.0 {
            reasons.insert(GuardId::PostSubgameReraiseCap);
            let primary = if pb.is_air_or_weak_draw() || pb.is_crushed_pair() {
                FOLD
            } else {
                CALL_CHECK
            };
            if let Some(t_i) = first_action_idx(ctx.legal_actions, &[primary, CALL_CHECK, FOLD]) {
                probs[t_i] += shifted;
            }
        }
    }

    fn apply_subgame_nut_value_floor(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let pb = ctx.post_bucket;
        let is_river_nut = ctx.round == ROUND_RIVER
            && ((pb.as_u8() >= PostflopBucket::CLEAN_UNPAIRED_STRAIGHT_MIN
                && !(ctx.is_paired_board && ctx.bucket <= BUCKET_STRAIGHT_MAX)
                && !(ctx.is_four_flush_board && ctx.bucket <= BUCKET_STRAIGHT_MAX))
                || (pb.is_trips_or_set() && !ctx.is_four_board_danger && !ctx.is_dangerous_board));
        let is_low_spr_two_pair_plus = ctx.round >= ROUND_TURN
            && pb.as_u8() >= 60
            && !(ctx.is_paired_board && ctx.bucket < BUCKET_TRIPS_MIN)
            && !ctx.is_four_board_danger
            && ctx.my_chips > 0
            && ctx.my_chips * 5 <= ctx.pot * 6;
        let is_three_flush_two_pair_plus = ctx.round >= ROUND_TURN
            && ctx.is_three_flush
            && !ctx.is_four_board_danger
            && ctx.bucket >= BUCKET_TWO_PAIR_MIN
            && ctx.bucket < BUCKET_FLUSH_MIN
            && !(ctx.is_paired_board && ctx.bucket < BUCKET_TRIPS_MIN);
        let is_paired_river_trips_value = ctx.round == ROUND_RIVER
            && pb.is_trips_or_set()
            && ctx.is_paired_board
            && !ctx.is_three_flush
            && !ctx.is_four_board_danger
            && ctx.is_dangerous_board;
        if ctx.to_call != 0 || !self.is_guard_enabled(GuardId::PostNutValueFloor) {
            return;
        }
        let Some(c_i) = action_idx(ctx.legal_actions, CALL_CHECK) else {
            return;
        };
        if is_three_flush_two_pair_plus {
            if probs[c_i] <= 0.45 {
                return;
            }
            if let Some(t_i) = first_action_idx(ctx.legal_actions, &[RAISE_THIRD_POT, RAISE_MIN]) {
                let shift = (probs[c_i] - 0.25).max(0.0) * 0.65;
                if shift > 0.0 {
                    reasons.insert(GuardId::PostNutValueFloor);
                    probs[c_i] -= shift;
                    probs[t_i] += shift;
                }
            }
            return;
        }
        if is_paired_river_trips_value {
            if probs[c_i] <= 0.35 {
                return;
            }
            let targets: &[u8] = if ctx.bucket >= 67 {
                &[RAISE_HALF_POT, RAISE_THIRD_POT]
            } else {
                &[RAISE_THIRD_POT, RAISE_MIN]
            };
            if let Some(t_i) = first_action_idx(ctx.legal_actions, targets) {
                let shift = (probs[c_i] - 0.15).max(0.0) * 0.75;
                if shift > 0.0 {
                    reasons.insert(GuardId::PostNutValueFloor);
                    probs[c_i] -= shift;
                    probs[t_i] += shift;
                }
            }
            return;
        }
        if (!is_river_nut && !is_low_spr_two_pair_plus)
            || (ctx.is_three_flush && ctx.bucket < BUCKET_FLUSH_MIN)
        {
            return;
        }
        let (check_thresh, keep_floor, shift_frac) = if is_river_nut {
            (0.20, 0.08, 0.88)
        } else {
            (0.35, 0.15, 0.75)
        };
        if probs[c_i] <= check_thresh {
            return;
        }
        let target_idx = if ctx.is_four_straight_board {
            first_action_idx(ctx.legal_actions, &[RAISE_THIRD_POT, RAISE_MIN])
        } else {
            first_action_idx(ctx.legal_actions, &[RAISE_HALF_POT, RAISE_THIRD_POT])
        };
        if let Some(t_i) = target_idx {
            let shift = (probs[c_i] - keep_floor).max(0.0) * shift_frac;
            if shift > 0.0 {
                reasons.insert(GuardId::PostNutValueFloor);
                probs[c_i] -= shift;
                probs[t_i] += shift;
            }
        }
    }

    fn apply_subgame_four_board_fold(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.to_call <= 0
            || ctx.never_fold_postflop
            || !self.is_guard_enabled(GuardId::ShoveDefenseFold)
        {
            return;
        }
        let fold_four_flush = ctx.is_four_flush_board
            && ((ctx.bucket <= BUCKET_STRAIGHT_MAX
                && ((ctx.round == ROUND_RIVER && ctx.to_call >= ctx.bb && ctx.pot_odds >= 0.20)
                    || (ctx.round == ROUND_TURN
                        && ctx.to_call >= ctx.bb * 3
                        && ctx.pot_odds >= 0.28)))
                || (ctx.round == ROUND_RIVER
                    && ctx.bucket == BUCKET_FLUSH_MIN
                    && !ctx.profile.is_overbet_bluffer
                    && ctx.to_call >= ctx.bb * 4
                    && ctx.pot_odds >= 0.25));
        let fold_four_straight = ctx.is_four_straight_board
            && ((ctx.round == ROUND_RIVER
                && ctx.bucket < BUCKET_STRAIGHT_MIN
                && ctx.to_call >= ctx.bb * 4
                && ctx.pot_odds >= 0.30
                && (ctx.bucket <= BUCKET_TOP_PAIR_MIN || !ctx.profile.is_overbet_bluffer))
                || (ctx.round == ROUND_TURN
                    && ctx.bucket < BUCKET_TWO_PAIR_MIN
                    && ctx.to_call >= ctx.bb * 4
                    && ctx.pot_odds >= 0.26));
        if (fold_four_flush || fold_four_straight) && force_action(probs, ctx.legal_actions, FOLD) {
            reasons.insert(GuardId::ShoveDefenseFold);
        }
    }

    fn apply_subgame_barrel_fold(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.to_call <= 0
            || ctx.never_fold_postflop
            || !self.is_guard_enabled(GuardId::PostBarrelFold)
        {
            return;
        }
        let pb = ctx.post_bucket;
        let fold_river_barrel = ctx.round == ROUND_RIVER
            && ctx.to_call >= ctx.bb * 4
            && ctx.pot_odds >= 0.24
            && ((pb.as_u8() <= PostflopBucket::DRY_WEAK_BOTTOM_PAIR_MAX
                && !allow_sub_tp_river_overbet_catch(self, ctx))
                || (ctx.is_three_flush
                    && ctx.bucket < BUCKET_TOP_PAIR_MIN
                    && !ctx.profile.is_overbet_bluffer
                    && !ctx.profile.is_known_maniac
                    && ctx.to_call >= ctx.bb * 5
                    && ctx.pot_odds >= 0.25)
                || (ctx.profile.is_tight_passive_postflop && ctx.bucket <= BUCKET_TOP_PAIR_MIN)
                || (ctx.profile.is_tight_passive_postflop
                    && ctx.is_paired_board
                    && ctx.is_dangerous_board
                    && pb.as_u8() <= PostflopBucket::VULNERABLE_TOP_PAIR_MAX
                    && ctx.to_call >= ctx.bb * 10));
        let fold_turn_barrel = ctx.round == ROUND_TURN
            && !pb.is_strong_draw()
            && ((ctx.to_call >= ctx.bb * 5
                && ctx.pot_odds >= 0.28
                && ((pb.as_u8() <= PostflopBucket::DRY_WEAK_BOTTOM_PAIR_MAX
                    && !ctx.profile.is_overbet_bluffer)
                    || ((pb.as_u8() <= PostflopBucket::DRY_WEAK_BOTTOM_PAIR_MAX
                        || (!ctx.profile.is_overbet_bluffer
                            && !ctx.profile.is_known_maniac
                            && pb.as_u8() <= PostflopBucket::BOTTOM_PAIR_REDRAW))
                        && ctx.to_call >= ctx.bb * 10
                        && ctx.pot_odds >= 0.30)
                    || (ctx.is_three_flush
                        && ctx.bucket < BUCKET_TOP_PAIR_MIN
                        && ctx.to_call >= ctx.bb * 6
                        && ctx.pot_odds >= 0.30)
                    || (pb.as_u8() <= PostflopBucket::CLEAN_MID_PAIR_MIN
                        && !ctx.profile.is_overbet_bluffer
                        && !ctx.profile.is_known_maniac
                        && ctx.to_call >= ctx.bb * 12
                        && ctx.pot_odds >= 0.36)
                    || (pb.is_bare_weak_underpair()
                        && has_three_plus_overcards(ctx.hole, ctx.board)
                        && ctx.my_chips > 0
                        && ctx.to_call * 5 >= ctx.my_chips * 2)))
                || (!pb.has_pair_redraw()
                    && is_unpaired_third_or_worse_pair(ctx.hole, ctx.board, ctx.is_paired_board)
                    && (!ctx.profile.is_overbet_bluffer
                        || (ctx.to_call >= ctx.bb * 8
                            && ctx.pot_odds >= 0.38
                            && !allow_sub_tp_river_overbet_catch(self, ctx)))
                    && !ctx.profile.is_known_maniac
                    && ctx.to_call >= ctx.bb * 5
                    && ctx.pot_odds >= 0.25)
                || (ctx.is_paired_board
                    && ctx.is_three_flush
                    && pb.as_u8() == PostflopBucket::PAIRED_FLUSH_TP_BUCKET
                    && !ctx.profile.is_overbet_bluffer
                    && ctx.to_call >= ctx.bb * 4
                    && ctx.pot_odds >= 0.24));
        let fold_turn_low_pfr_barrel = ctx.round == ROUND_TURN
            && ctx.profile.is_low_pfr_aggressor
            && pb.in_range(
                BUCKET_WEAK_PAIR_MIN as u8,
                PostflopBucket::HEAVY_TURN_MID_PAIR_MAX,
            )
            && pb.as_u8() != PostflopBucket::BOTTOM_PAIR_REDRAW
            && ctx.to_call >= ctx.bb * 4
            && ctx.pot_odds >= 0.25;
        let rem_after_call = ctx.my_chips.saturating_sub(ctx.to_call);
        let new_pot_after_call = ctx.pot + ctx.to_call;
        let fold_turn_pot_commit_trap = ctx.round == ROUND_TURN
            && !ctx.is_allin_call
            && ctx.my_chips > ctx.to_call
            && pb.in_range(
                BUCKET_WEAK_PAIR_MIN as u8,
                PostflopBucket::CLEAN_MID_PAIR_MIN,
            )
            && pb.as_u8() != PostflopBucket::BOTTOM_PAIR_REDRAW
            && !ctx.profile.is_overbet_bluffer
            && !ctx.profile.is_known_maniac
            && ctx.to_call >= ctx.bb * 6
            && ctx.pot_odds >= 0.25
            && rem_after_call * 4 < new_pot_after_call;
        if (fold_river_barrel
            || fold_turn_barrel
            || is_turn_paired_or_flush_underpair_fold(ctx)
            || is_turn_commit_underpair_fold(ctx)
            || is_turn_heavy_mid_pair_fold(ctx)
            || fold_turn_low_pfr_barrel
            || fold_turn_pot_commit_trap)
            && force_action(probs, ctx.legal_actions, FOLD)
        {
            reasons.insert(GuardId::PostBarrelFold);
        }
    }

    fn apply_subgame_overbet_bluff_catch(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if !ctx.profile.is_overbet_bluffer
            || ctx.to_call <= 0
            || ctx.is_four_board_danger
            || (ctx.round == ROUND_TURN && ctx.is_three_flush && ctx.bucket < BUCKET_TOP_PAIR_MIN)
            || !self.is_guard_enabled(GuardId::OverbetBluffCatch)
        {
            return;
        }
        let pb = ctx.post_bucket;
        let is_overbet_sizing = ctx.to_call * 10 > (ctx.pot - ctx.to_call).max(1) * 12;
        let is_priced_in_river_catch = ctx.round == ROUND_RIVER
            && ctx.pot_odds <= 0.26
            && ctx.to_call >= ctx.bb * 4
            && pb.as_u8() >= PostflopBucket::THREE_FLUSH_BOTTOM_PAIR;
        let is_short_allin_river_catch = ctx.round == ROUND_RIVER
            && ctx.is_allin_call
            && ctx.pot_odds <= 0.33
            && pb.as_u8() >= 34
            && !ctx.is_paired_board
            && !ctx.is_three_flush;
        if ctx.raw_fold_prob >= 0.90
            && ctx.bucket < BUCKET_TOP_PAIR_MIN
            && !is_priced_in_river_catch
            && !is_short_allin_river_catch
        {
            return;
        }
        let min_bluff_catch_bucket = if is_priced_in_river_catch {
            PostflopBucket::THREE_FLUSH_BOTTOM_PAIR as usize
        } else if ctx.round == ROUND_TURN
            && !pb.has_pair_redraw()
            && ((ctx.to_call >= ctx.bb * 28 && ctx.pot_odds >= 0.36)
                || has_three_plus_overcards(ctx.hole, ctx.board)
                || (is_unpaired_third_or_worse_pair(ctx.hole, ctx.board, ctx.is_paired_board)
                    && ctx.to_call >= ctx.bb * 8
                    && ctx.pot_odds >= 0.38)
                || (ctx.my_chips > 0 && ctx.to_call * 5 >= ctx.my_chips * 2))
        {
            BUCKET_TOP_PAIR_MIN
        } else if ctx.round == ROUND_TURN && !pb.has_pair_redraw() && ctx.to_call >= ctx.bb * 8 {
            34
        } else if ctx.round == ROUND_RIVER
            && ctx.to_call >= ctx.bb * 20
            && ctx.pot_odds >= 0.32
            && !allow_sub_tp_river_overbet_catch(self, ctx)
        {
            BUCKET_TOP_PAIR_MIN
        } else if ctx.round == ROUND_RIVER
            && ctx.to_call >= ctx.bb * 10
            && ctx.pot_odds >= 0.28
            && !allow_sub_tp_river_overbet_catch(self, ctx)
        {
            34
        } else {
            PostflopBucket::THREE_FLUSH_BOTTOM_PAIR as usize
        };
        if ctx.bucket < min_bluff_catch_bucket
            || (!is_overbet_sizing && !is_priced_in_river_catch && !is_short_allin_river_catch)
        {
            return;
        }
        if let (Some(f_i), Some(c_i)) = (
            action_idx(ctx.legal_actions, FOLD),
            action_idx(ctx.legal_actions, CALL_CHECK),
        ) && probs[f_i] > 0.35
        {
            reasons.insert(GuardId::OverbetBluffCatch);
            let s = probs[f_i] * 0.75;
            probs[f_i] -= s;
            probs[c_i] += s;
        }
    }
}
