/*! `SubgameSolver` Turn/River (`round >= 3`) Essential Safety Invariants */
mod barrel_defense;
mod defense;
mod shove_defense;

use super::{
    context::GuardContext,
    guard_id::{GuardId, GuardSet},
    helpers::{
        action_idx, apply_overbet_allin_cap, apply_pot_commit_rescue, apply_river_bluff_cap,
        first_action_idx, shift_action_to, shift_where_to,
    },
    shared_postflop::apply_shared_turn_river_free_pot_control,
};
use crate::{
    cfr::{
        abstraction::{
            BUCKET_FLUSH_MIN, BUCKET_FULL_HOUSE_MIN, BUCKET_OVERPAIR_MIN, BUCKET_SECOND_NUT_FLUSH,
            BUCKET_STRAIGHT_MAX, BUCKET_STRAIGHT_MIN, BUCKET_TOP_PAIR_MIN, BUCKET_TRIPS_MIN,
            BUCKET_TWO_PAIR_MIN, BUCKET_WEAK_PAIR_MIN, PostflopBucket,
        },
        opponent_model::tracker::OpponentTracker,
    },
    game::config::{
        ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_POT, RAISE_THIRD_POT,
        ROUND_RIVER, ROUND_TURN,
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
            && (ctx.post_bucket.as_u8() < PostflopBucket::FLUSH_OESD_COMBO_DRAW_MIN
                || (ctx.is_paired_board && ctx.bucket < BUCKET_WEAK_PAIR_MIN))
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
        let allow_clean_turn_strong_raise = ctx.round == ROUND_TURN
            && ctx.is_clean_board()
            && !ctx.is_dangerous_board
            && !ctx.profile.is_passive_station
            && ctx.to_call < ctx.bb * 12
            && ctx.pot_odds < 0.34
            && (ctx.bucket >= BUCKET_OVERPAIR_MIN || pb.is_combo_draw());
        let allow_clean_turn_tptk_raise = ctx.round == ROUND_TURN
            && ctx.is_clean_board()
            && !ctx.is_dangerous_board
            && !ctx.profile.is_passive_station
            && ctx.to_call <= ctx.bb * 6
            && ctx.pot_odds <= 0.26
            && pb.as_u8() >= PostflopBucket::TOP_PAIR_TOP_KICKER_MIN;
        let allow_clean_river_one_pair_raise = ctx.round == ROUND_RIVER
            && ctx.is_clean_board()
            && !ctx.is_dangerous_board
            && ((ctx.bucket >= BUCKET_OVERPAIR_MIN
                && ctx.to_call < ctx.bb * 10
                && ctx.pot_odds <= 0.28)
                || (pb.as_u8() >= PostflopBucket::TOP_PAIR_TOP_KICKER_MIN
                    && ctx.to_call <= ctx.bb * 6
                    && ctx.pot_odds <= 0.22));
        let allow_maniac_value_raise = ctx.profile.is_known_maniac
            && ctx.is_clean_board()
            && !ctx.is_dangerous_board
            && ctx.to_call < ctx.bb * 25
            && ctx.pot_odds <= 0.38
            && pb.as_u8() >= PostflopBucket::STRONG_DRY_TOP_PAIR_MIN;
        let allow_clean_one_pair_raise = allow_clean_turn_strong_raise
            || allow_clean_turn_tptk_raise
            || allow_clean_river_one_pair_raise
            || allow_maniac_value_raise;
        let cap_one_pair = !allow_clean_one_pair_raise
            && ctx.bucket < BUCKET_TWO_PAIR_MIN
            && (ctx.round == ROUND_TURN
                || ctx.bucket < BUCKET_TOP_PAIR_MIN
                || ctx.is_wet_or_paired_board()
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
        let call_p = action_idx(ctx.legal_actions, CALL_CHECK).map_or(0.0, |i| probs[i]);
        let fold_p = action_idx(ctx.legal_actions, FOLD).map_or(0.0, |i| probs[i]);
        let solver_bluff_raise_not_call = ctx.bucket < BUCKET_TOP_PAIR_MIN
            && (ctx.round == ROUND_RIVER || ctx.pot_odds >= 0.35)
            && call_p <= 0.10
            && fold_p >= call_p
            && fold_p > 0.0;
        let primary =
            if pb.is_air_or_weak_draw() || pb.is_crushed_pair() || solver_bluff_raise_not_call {
                FOLD
            } else {
                CALL_CHECK
            };
        if primary == CALL_CHECK
            && ctx.my_chips > 0
            && ctx.rem_after_call <= (ctx.bb * 2).max(ctx.to_call / 10)
        {
            return;
        }
        if shift_where_to(
            probs,
            ctx.legal_actions,
            |a| a >= RAISE_MIN,
            &[primary, CALL_CHECK, FOLD],
        ) {
            reasons.insert(GuardId::PostSubgameReraiseCap);
        }
    }

    fn apply_subgame_nut_value_floor(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        let pb = ctx.post_bucket;
        let is_weak_trips_board_boat = ctx.is_trips_board && ctx.bucket <= BUCKET_FULL_HOUSE_MIN;
        let is_river_nut = ctx.round == ROUND_RIVER
            && !is_weak_trips_board_boat
            && ((pb.as_u8() >= PostflopBucket::CLEAN_UNPAIRED_STRAIGHT_MIN
                && !(ctx.is_paired_board && ctx.bucket <= BUCKET_STRAIGHT_MAX)
                && !(ctx.is_four_flush_board && ctx.bucket < BUCKET_SECOND_NUT_FLUSH))
                || (pb.is_trips_or_set() && !ctx.is_four_board_danger && !ctx.is_dangerous_board));
        let is_low_spr_two_pair_plus = ctx.round >= ROUND_TURN
            && !is_weak_trips_board_boat
            && pb.as_u8() >= PostflopBucket::TOP_TWO_PAIR_MIN
            && !(ctx.is_paired_board && ctx.bucket < BUCKET_TRIPS_MIN)
            && !ctx.is_four_board_danger
            && ctx.my_chips > 0
            && ctx.my_chips * 5 <= ctx.pot * 6;
        let is_three_flush_two_pair_plus = ctx.round >= ROUND_TURN
            && ctx.is_three_flush
            && !ctx.is_four_board_danger
            && ctx.bucket >= BUCKET_TWO_PAIR_MIN
            && ctx.bucket < BUCKET_FLUSH_MIN
            && !(ctx.is_paired_board && pb.as_u8() < PostflopBucket::TRIPS_TOP_KICKER_MIN);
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
            if probs[c_i] <= 0.45
                || (ctx.round == ROUND_RIVER && ctx.is_paired_board && probs[c_i] >= 0.90)
            {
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
            let targets: &[u8] = if pb.as_u8() >= PostflopBucket::TRIPS_TOP_KICKER_MIN {
                &[RAISE_POT, RAISE_HALF_POT, RAISE_THIRD_POT]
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
            first_action_idx(
                ctx.legal_actions,
                &[RAISE_POT, RAISE_HALF_POT, RAISE_THIRD_POT],
            )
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
}
