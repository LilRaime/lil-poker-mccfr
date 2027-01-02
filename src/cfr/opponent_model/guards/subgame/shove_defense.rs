/*! Turn/River `SubgameSolver` Shove & Extreme Overbet Defense Guards */

use crate::{
    cfr::{
        abstraction::{
            BUCKET_OVERPAIR_MIN, BUCKET_TOP_PAIR_MIN, BUCKET_TRIPS_MIN, BUCKET_TWO_PAIR_MIN,
            PostflopBucket,
        },
        opponent_model::{
            guards::{
                context::GuardContext,
                guard_id::{GuardId, GuardSet},
                helpers::{allow_sub_tp_river_overbet_catch, force_action},
                shared_postflop::is_unpaired_third_or_worse_pair,
            },
            tracker::OpponentTracker,
        },
    },
    game::config::{FOLD, ROUND_RIVER, ROUND_TURN},
};

impl OpponentTracker {
    pub(super) fn apply_subgame_shove_defense(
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
        let pre_pot = (ctx.pot - ctx.to_call).max(1);
        let is_extreme_overbet_jam =
            ctx.to_call >= ctx.bb * 20 && (ctx.to_call >= pre_pot * 2 || ctx.pot_odds >= 0.44);
        let is_subgame_shove =
            (ctx.is_allin_call && ctx.to_call >= ctx.bb * 5 && ctx.pot_odds >= 0.22)
                || is_extreme_overbet_jam
                || (ctx.round == ROUND_TURN
                    && ctx.is_three_flush
                    && ctx.to_call >= ctx.bb * 18
                    && ctx.pot_odds >= 0.30)
                || (ctx.round == ROUND_TURN
                    && ctx.to_call >= ctx.bb * 20
                    && ctx.pot_odds >= 0.30
                    && ctx.pot >= ctx.bb * 30
                    && ctx.post_bucket.as_u8() <= PostflopBucket::DRY_WEAK_TOP_PAIR)
                || (ctx.round >= ROUND_TURN
                    && ctx.to_call >= ctx.bb * 15
                    && ctx.pot_odds >= 0.30
                    && (ctx.bucket < BUCKET_TOP_PAIR_MIN || ctx.raw_fold_prob >= 0.25));
        if !is_subgame_shove {
            return;
        }
        let mut is_trash = self.is_subgame_river_shove_trash(ctx, pre_pot, is_extreme_overbet_jam)
            || Self::is_subgame_turn_shove_trash(ctx, pre_pot, is_extreme_overbet_jam);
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

    fn is_subgame_river_shove_trash(
        &self,
        ctx: &GuardContext<'_>,
        pre_pot: i32,
        is_extreme_overbet_jam: bool,
    ) -> bool {
        if ctx.round != ROUND_RIVER {
            return false;
        }
        let pb = ctx.post_bucket;
        let is_clean_moderate_river =
            ctx.is_clean_board() && !ctx.is_dangerous_board && ctx.to_call < ctx.bb * 25;
        let is_affordable_paired_river_catch = ctx.is_paired_board
            && !ctx.is_three_flush
            && !ctx.is_four_board_danger
            && !ctx.profile.is_tight_passive_postflop
            && ctx.to_call < ctx.bb * 15
            && ctx.to_call * 4 <= pre_pot * 5
            && ctx.pot_odds <= 0.36
            && ctx.raw_fold_prob < 0.20;
        let is_clean_non_overbet_river_call = ctx.is_clean_board()
            && !ctx.is_dangerous_board
            && !ctx.is_allin_call
            && !is_extreme_overbet_jam
            && ctx.to_call * 10 <= pre_pot * 11
            && ctx.pot_odds <= 0.35
            && ctx.raw_fold_prob < 0.20;
        let is_clean_priced_subgame_river_call = ctx.is_clean_board()
            && !ctx.is_dangerous_board
            && !is_extreme_overbet_jam
            && ctx.to_call <= pre_pot
            && ctx.pot_odds <= 0.30
            && ctx.raw_fold_prob <= 0.10;
        let river_one_pair_floor = if (is_affordable_paired_river_catch
            && ctx.to_call <= pre_pot
            && ctx.pot_odds <= 0.29
            && ctx.raw_fold_prob < 0.10)
            || is_clean_priced_subgame_river_call
        {
            PostflopBucket::WEAK_UNDERPAIR_MIN as usize
        } else if is_affordable_paired_river_catch {
            PostflopBucket::MID_UNDERPAIR_MIN as usize
        } else if ctx.is_dry_short_spr_river_bet
            || is_clean_non_overbet_river_call
            || (is_clean_moderate_river && ctx.raw_fold_prob < 0.45)
        {
            PostflopBucket::CLEAN_MID_PAIR_MIN as usize
        } else if is_clean_moderate_river {
            BUCKET_TOP_PAIR_MIN
        } else {
            PostflopBucket::DRY_WEAK_TOP_PAIR as usize
        };
        let is_confident_paired_river_tp = ctx.is_paired_board
            && !ctx.is_three_flush
            && !ctx.is_four_board_danger
            && !ctx.profile.is_tight_passive_postflop
            && !is_extreme_overbet_jam
            && pb.as_u8() >= PostflopBucket::PAIRED_FLUSH_TP_BUCKET
            && ctx.to_call * 20 <= pre_pot * 23
            && ctx.pot_odds <= 0.36
            && ctx.raw_fold_prob < 0.20;
        let is_river_one_pair_jam = !ctx.profile.is_overbet_bluffer
            && ((!ctx.profile.is_known_maniac
                && !is_confident_paired_river_tp
                && ctx.bucket < river_one_pair_floor)
                || (pb.as_u8() <= PostflopBucket::BOTTOM_PAIR_REDRAW
                    && ctx.to_call >= ctx.bb * 10
                    && ctx.pot_odds >= 0.25)
                || (ctx.is_paired_board
                    && !is_confident_paired_river_tp
                    && ctx.bucket < BUCKET_OVERPAIR_MIN
                    && ctx.to_call >= ctx.bb * 15
                    && ctx.pot_odds >= 0.23
                    && !(ctx.profile.is_known_maniac
                        && !is_extreme_overbet_jam
                        && (ctx.bucket >= BUCKET_TOP_PAIR_MIN
                            || (pb.as_u8() >= PostflopBucket::CLEAN_MID_PAIR_MIN
                                && ctx.to_call <= pre_pot
                                && ctx.pot_odds <= 0.30
                                && ctx.raw_fold_prob <= 0.10)))
                    && !(pb.as_u8() >= PostflopBucket::VULNERABLE_TOP_PAIR_MID_MIN
                        && !ctx.is_allin_call
                        && ctx.to_call < ctx.bb * 25
                        && ctx.pot_odds <= 0.36)));
        let is_paired_river_extreme_one_pair_jam = ctx.is_paired_board
            && !ctx.profile.is_overbet_bluffer
            && is_extreme_overbet_jam
            && ctx.bucket < BUCKET_TWO_PAIR_MIN
            && ctx.to_call >= ctx.bb * 25
            && !allow_sub_tp_river_overbet_catch(self, ctx);
        let is_river_heavy_weak_pair_jam = ctx.to_call >= ctx.bb * 25
            && ctx.pot_odds >= 0.32
            && ctx.bucket < BUCKET_TOP_PAIR_MIN
            && !(is_clean_non_overbet_river_call
                && ctx.bucket >= PostflopBucket::CLEAN_MID_PAIR_MIN as usize)
            && !(is_clean_priced_subgame_river_call
                && ctx.bucket >= PostflopBucket::WEAK_UNDERPAIR_MIN as usize)
            && !allow_sub_tp_river_overbet_catch(self, ctx);
        let is_river_dangerous_two_pair_overbet_jam = !ctx.profile.is_overbet_bluffer
            && !ctx.profile.is_known_maniac
            && (ctx.is_three_flush || ctx.is_dangerous_board)
            && pb.as_u8() < PostflopBucket::CLEAN_TWO_PAIR_MIN
            && ctx.to_call >= ctx.bb * 20
            && ctx.to_call >= pre_pot * 2
            && ctx.pot_odds >= 0.38;
        let is_river_extreme_overbet_capped_hand = !ctx.profile.is_overbet_bluffer
            && ctx.to_call >= ctx.bb * 40
            && ctx.to_call >= pre_pot * 4
            && ctx.pot_odds >= 0.44
            && ((ctx.is_paired_board && pb.as_u8() < PostflopBucket::TRIPS_TOP_KICKER_MIN)
                || (!ctx.is_paired_board && ctx.bucket < BUCKET_TRIPS_MIN));
        is_river_one_pair_jam
            || is_paired_river_extreme_one_pair_jam
            || is_river_heavy_weak_pair_jam
            || is_river_dangerous_two_pair_overbet_jam
            || is_river_extreme_overbet_capped_hand
    }

    fn is_subgame_turn_shove_trash(
        ctx: &GuardContext<'_>,
        pre_pot: i32,
        is_extreme_overbet_jam: bool,
    ) -> bool {
        if ctx.round != ROUND_TURN
            || ctx.post_bucket.is_strong_draw()
            || ctx.has_priced_turn_one_card_fd
        {
            return false;
        }
        let pb = ctx.post_bucket;
        let is_turn_structural_weak_jam = (ctx.is_three_flush && ctx.bucket < BUCKET_TOP_PAIR_MIN)
            || ((pb.as_u8() <= PostflopBucket::DRY_WEAK_BOTTOM_PAIR_MAX
                || (!ctx.profile.is_overbet_bluffer
                    && pb.as_u8() <= PostflopBucket::BOTTOM_PAIR_REDRAW))
                && ctx.to_call >= ctx.bb * 10
                && ctx.pot_odds >= 0.25)
            || (ctx.to_call >= ctx.bb * 28
                && ctx.pot_odds >= 0.36
                && ctx.bucket < BUCKET_TOP_PAIR_MIN
                && !pb.has_pair_redraw())
            || (!ctx.profile.is_overbet_bluffer
                && ctx.is_allin_call
                && ctx.to_call >= ctx.bb * 20
                && ctx.to_call > pre_pot
                && ctx.pot_odds >= 0.34
                && ctx.bucket < BUCKET_TOP_PAIR_MIN
                && !pb.has_pair_redraw()
                && is_unpaired_third_or_worse_pair(ctx.hole, ctx.board, ctx.is_paired_board));
        let exempt_paired_turn_tp = ctx.is_paired_board
            && pb.as_u8() >= PostflopBucket::VULNERABLE_TOP_PAIR_MID_MIN
            && !ctx.is_allin_call
            && ctx.pot_odds <= 0.36
            && (ctx.my_chips == 0 || ctx.to_call * 2 < ctx.my_chips)
            && !is_extreme_overbet_jam;
        let priced_paired_turn_subgame_call = ctx.is_paired_board
            && !ctx.is_four_board_danger
            && !is_extreme_overbet_jam
            && !ctx.profile.is_tight_passive_postflop
            && ctx.to_call <= pre_pot
            && ctx.raw_fold_prob < 0.15
            && if ctx.is_three_flush {
                ctx.bucket >= BUCKET_OVERPAIR_MIN && ctx.pot_odds <= 0.27
            } else {
                (ctx.bucket >= BUCKET_OVERPAIR_MIN && ctx.pot_odds <= 0.30)
                    || (ctx.bucket >= BUCKET_TOP_PAIR_MIN && ctx.pot_odds <= 0.28)
            };
        let clean_turn_mid_continue = ctx.is_clean_board()
            && !ctx.is_allin_call
            && !is_extreme_overbet_jam
            && ctx.to_call <= pre_pot
            && ctx.pot_odds <= 0.34
            && (ctx.my_chips == 0 || ctx.to_call * 2 < ctx.my_chips)
            && pb.as_u8() >= PostflopBucket::CLEAN_MID_PAIR_MIN
            && ((ctx.to_call < ctx.bb * 20 && ctx.raw_fold_prob < 0.45)
                || ctx.raw_fold_prob < 0.25);
        let clean_turn_short_opp_allin_continue = ctx.is_clean_board()
            && !ctx.is_dangerous_board
            && ctx.is_allin_call
            && !is_extreme_overbet_jam
            && ctx.to_call < ctx.bb * 18
            && ctx.to_call <= pre_pot
            && ctx.pot_odds <= 0.32
            && pb.as_u8() >= PostflopBucket::CLEAN_MID_PAIR_MIN
            && ctx.raw_fold_prob < 0.15;
        let preserve_clean_turn_mid =
            clean_turn_mid_continue || clean_turn_short_opp_allin_continue;
        is_turn_structural_weak_jam
            || (!ctx.profile.is_overbet_bluffer
                && ((is_extreme_overbet_jam
                    && pb.as_u8() < PostflopBucket::VULNERABLE_TWO_PAIR_MAX)
                    || (ctx.is_paired_board
                        && pb.as_u8() < PostflopBucket::HIGH_VULNERABLE_OVERPAIR
                        && !exempt_paired_turn_tp
                        && !priced_paired_turn_subgame_call
                        && !(ctx.profile.is_known_maniac
                            && ctx.bucket >= BUCKET_TOP_PAIR_MIN
                            && !is_extreme_overbet_jam))
                    || (ctx.is_three_flush
                        && !ctx.profile.is_known_maniac
                        && (ctx.bucket < BUCKET_TOP_PAIR_MIN
                            || (ctx.bucket <= BUCKET_OVERPAIR_MIN
                                && (ctx.is_allin_call || ctx.to_call >= ctx.bb * 18))))
                    || (!ctx.profile.is_known_maniac
                        && !exempt_paired_turn_tp
                        && !preserve_clean_turn_mid
                        && ctx.bucket < BUCKET_TOP_PAIR_MIN
                        && (!pb.has_pair_redraw() || ctx.pot_odds >= 0.44))
                    || (!ctx.profile.is_known_maniac
                        && !exempt_paired_turn_tp
                        && !(clean_turn_mid_continue
                            && !ctx.is_allin_call
                            && ctx.to_call * 2 < ctx.my_chips)
                        && ctx.to_call >= ctx.bb * 20
                        && ctx.pot_odds >= 0.30
                        && ctx.pot >= ctx.bb * 30
                        && pb.as_u8() <= PostflopBucket::DRY_WEAK_TOP_PAIR
                        && !pb.has_pair_redraw())))
    }
}
