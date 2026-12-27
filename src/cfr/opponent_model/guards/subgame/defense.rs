/*! Turn/River `SubgameSolver` Defense Guards: Air/Draw Odds, Shoves, Barrels & Overbet Bluff-Catching */

use super::super::super::tracker::OpponentTracker;
use super::super::context::GuardContext;
use super::super::guard_id::{GuardId, GuardSet};
use super::super::helpers::{action_idx, allow_sub_tp_river_overbet_catch, force_action};
use super::super::shared_postflop::{
    apply_shared_turn_draw_odds_fold, has_three_plus_overcards, is_turn_commit_underpair_fold,
    is_turn_heavy_mid_pair_fold, is_turn_overpriced_air, is_turn_paired_or_flush_underpair_fold,
    is_unpaired_third_or_worse_pair,
};
use crate::{
    cfr::abstraction::{
        BUCKET_FLUSH_MIN, BUCKET_OVERPAIR_MIN, BUCKET_STRAIGHT_MAX, BUCKET_STRAIGHT_MIN,
        BUCKET_TOP_PAIR_MIN, BUCKET_TRIPS_MIN, BUCKET_TWO_PAIR_MIN, BUCKET_WEAK_PAIR_MIN,
        PostflopBucket,
    },
    game::{
        config::{CALL_CHECK, FOLD, NUM_SUITS, ROUND_RIVER, ROUND_TURN},
        holdem::Card,
    },
};

#[inline]
fn is_river_subgame_showdown_catch(ctx: &GuardContext<'_>) -> bool {
    ctx.round == ROUND_RIVER
        && ctx.post_bucket.is_high_card()
        && ctx.post_bucket.as_u8() >= PostflopBucket::SHOWDOWN_HIGH_CARD_MIN
        && ctx.pot_odds <= 0.34
        && ctx.raw_fold_prob < 0.25
}

#[inline]
fn is_turn_subgame_priced_float(ctx: &GuardContext<'_>) -> bool {
    let pb = ctx.post_bucket;
    let pre_pot = (ctx.pot - ctx.to_call).max(1);
    let base_priced_float = ctx.to_call <= ctx.bb * 6
        && ctx.pot_odds <= 0.27
        && ctx.raw_fold_prob <= 0.25
        && (pb.is_crushed_pair() || pb.as_u8() >= PostflopBucket::GUTSHOT_ONE_OVER_OR_BDFD_MIN);
    let ten_out_gutshot_call = pb.as_u8() >= PostflopBucket::GUTSHOT_TWO_OVER_MIN
        && !ctx.is_allin_call
        && ctx.to_call <= pre_pot
        && (ctx.my_chips == 0 || ctx.to_call * 3 < ctx.my_chips)
        && ctx.pot_odds <= 0.25
        && ctx.raw_fold_prob <= 0.26;
    ctx.round == ROUND_TURN
        && !ctx.is_three_flush
        && !ctx.is_paired_board
        && !ctx.is_four_board_danger
        && !ctx.profile.is_passive_station
        && (base_priced_float || ten_out_gutshot_call)
}

#[inline]
fn is_river_subgame_maniac_crushed_pair_catch(ctx: &GuardContext<'_>) -> bool {
    let pre_pot = (ctx.pot - ctx.to_call).max(1);
    let flush_odds_ok = if ctx.is_three_flush {
        ctx.pot_odds <= 0.26 && ctx.raw_fold_prob <= 0.10
    } else {
        ctx.pot_odds <= 0.28 && ctx.raw_fold_prob <= 0.25
    };
    ctx.round == ROUND_RIVER
        && ctx.post_bucket.is_crushed_pair()
        && (ctx.profile.is_known_maniac || ctx.profile.is_overbet_bluffer)
        && !ctx.is_four_flush_board
        && !ctx.is_paired_board
        && !ctx.is_allin_call
        && ctx.to_call <= pre_pot
        && ctx.to_call < ctx.bb * 15
        && flush_odds_ok
}

#[inline]
fn count_higher_unseen_four_flush_cards(
    hole: Option<&[Card; 2]>,
    board: Option<&[Card]>,
) -> Option<u32> {
    let (hole, board) = hole.zip(board)?;
    let mut suit_counts = [0u8; NUM_SUITS];
    let mut suit_masks = [0u16; NUM_SUITS];
    for c in board {
        let s = c.suit as usize;
        suit_counts[s] += 1;
        suit_masks[s] |= 1u16 << (c.rank as usize);
    }
    let flush_suit = suit_counts.iter().position(|&cnt| cnt >= 4)?;
    let hero_rank = hole
        .iter()
        .filter(|c| c.suit as usize == flush_suit)
        .map(|c| c.rank as usize)
        .max()?;
    if hero_rank >= 12 {
        return Some(0);
    }
    let higher_mask = 0x1FFFu16 & !((1u16 << (hero_rank + 1)) - 1);
    Some((higher_mask & !suit_masks[flush_suit]).count_ones())
}

impl OpponentTracker {
    pub(super) fn apply_subgame_air_and_draw_odds_fold(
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
            let overpriced_air = !is_river_subgame_showdown_catch(ctx)
                && !is_river_subgame_maniac_crushed_pair_catch(ctx)
                && !is_turn_subgame_priced_float(ctx)
                && (is_turn_overpriced_air(ctx)
                    || (ctx.round == ROUND_RIVER
                        && ctx.to_call >= ctx.bb * 2
                        && ((ctx.pot_odds >= 0.18
                            && (pb.is_pure_rag_air() || pb.is_crushed_pair()))
                            || (ctx.pot_odds >= 0.28 && pb.is_high_card()))));
            if overpriced_air && force_action(probs, ctx.legal_actions, FOLD) {
                reasons.insert(GuardId::PostAirGutshotGuard);
                return;
            }
        }
        apply_shared_turn_draw_odds_fold(self, probs, ctx, reasons);
    }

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
                && !pb.has_pair_redraw());
        let exempt_paired_turn_tp = ctx.is_paired_board
            && pb.as_u8() >= PostflopBucket::VULNERABLE_TOP_PAIR_MID_MIN
            && !ctx.is_allin_call
            && ctx.pot_odds <= 0.36
            && (ctx.my_chips == 0 || ctx.to_call * 2 < ctx.my_chips)
            && !is_extreme_overbet_jam;
        let clean_turn_mid_continue = ctx.is_clean_board()
            && !ctx.is_allin_call
            && !is_extreme_overbet_jam
            && ctx.to_call <= pre_pot
            && ctx.pot_odds <= 0.34
            && (ctx.my_chips == 0 || ctx.to_call * 2 < ctx.my_chips)
            && pb.as_u8() >= PostflopBucket::CLEAN_MID_PAIR_MIN
            && ((ctx.to_call < ctx.bb * 20 && ctx.raw_fold_prob < 0.45)
                || ctx.raw_fold_prob < 0.25);
        is_turn_structural_weak_jam
            || (!ctx.profile.is_overbet_bluffer
                && ((is_extreme_overbet_jam
                    && pb.as_u8() < PostflopBucket::VULNERABLE_TWO_PAIR_MAX)
                    || (ctx.is_paired_board
                        && pb.as_u8() < PostflopBucket::HIGH_VULNERABLE_OVERPAIR
                        && !exempt_paired_turn_tp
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
                        && !clean_turn_mid_continue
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

    pub(super) fn apply_subgame_four_board_fold(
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
        let is_high_conv_small_four_flush_call =
            ctx.to_call < ctx.bb * 12 && ctx.pot_odds <= 0.285 && ctx.raw_fold_prob <= 0.02;
        let is_strong_subgame_four_flush_call = ctx.round == ROUND_RIVER
            && ctx.bucket == BUCKET_FLUSH_MIN
            && !ctx.is_allin_call
            && ctx.to_call <= pre_pot
            && ctx.pot_odds <= 0.34
            && ctx.to_call < ctx.bb * 20
            && ctx.raw_fold_prob < 0.15
            && (is_high_conv_small_four_flush_call
                || count_higher_unseen_four_flush_cards(ctx.hole, ctx.board)
                    .is_some_and(|higher| higher <= 3));
        let fold_four_flush = ctx.is_four_flush_board
            && ((ctx.bucket <= BUCKET_STRAIGHT_MAX
                && ((ctx.round == ROUND_RIVER && ctx.to_call >= ctx.bb && ctx.pot_odds >= 0.20)
                    || (ctx.round == ROUND_TURN
                        && ctx.to_call >= ctx.bb * 3
                        && ctx.pot_odds >= 0.28)))
                || (ctx.round == ROUND_RIVER
                    && ctx.bucket == BUCKET_FLUSH_MIN
                    && ((!ctx.profile.is_overbet_bluffer
                        && !is_strong_subgame_four_flush_call
                        && ctx.to_call >= ctx.bb * 4
                        && ctx.pot_odds >= 0.25)
                        || (ctx.to_call >= ctx.bb * 20
                            && (ctx.to_call >= pre_pot * 2 || ctx.pot_odds >= 0.40)))));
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

    pub(super) fn apply_subgame_barrel_fold(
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
        let is_clean_river_subgame_call = ctx.is_clean_board()
            && !ctx.is_dangerous_board
            && !ctx.profile.is_tight_passive_postflop
            && ctx.to_call <= ctx.bb * 8
            && ctx.pot_odds <= 0.27
            && ctx.raw_fold_prob < 0.20
            && pb.as_u8() >= PostflopBucket::MID_UNDERPAIR_MIN;
        let pre_pot = (ctx.pot - ctx.to_call).max(1);
        let exempt_three_flush_river_mid_pair = pb.as_u8() >= PostflopBucket::MID_UNDERPAIR_MIN
            && !ctx.is_four_flush_board
            && !ctx.is_allin_call
            && ctx.to_call <= pre_pot
            && ctx.pot_odds <= 0.30
            && ctx.raw_fold_prob < 0.10;
        let is_clean_river_maniac_bottom_pair_catch = ctx.is_clean_board()
            && ctx.profile.is_known_maniac
            && !ctx.is_allin_call
            && pb.as_u8() >= PostflopBucket::THREE_FLUSH_BOTTOM_PAIR
            && ctx.to_call <= pre_pot
            && ctx.to_call < ctx.bb * 15
            && ctx.pot_odds <= 0.31
            && ctx.raw_fold_prob <= 0.25;
        let fold_river_barrel = ctx.round == ROUND_RIVER
            && ctx.to_call >= ctx.bb * 4
            && ctx.pot_odds >= 0.24
            && ((pb.as_u8() <= PostflopBucket::DRY_WEAK_BOTTOM_PAIR_MAX
                && !is_clean_river_subgame_call
                && !is_clean_river_maniac_bottom_pair_catch
                && !is_river_subgame_showdown_catch(ctx)
                && !is_river_subgame_maniac_crushed_pair_catch(ctx)
                && !allow_sub_tp_river_overbet_catch(self, ctx))
                || (ctx.is_three_flush
                    && !exempt_three_flush_river_mid_pair
                    && (pb.as_u8() < PostflopBucket::COUNTERFEITED_TOP_PAIR
                        || (pb.is_counterfeited_top_pair()
                            && (ctx.is_allin_call
                                || ctx.pot_odds >= 0.31
                                || ctx.raw_fold_prob >= 0.25)))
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
                    && ctx.raw_fold_prob >= 0.15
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
            && ctx.rem_after_call * 4 < new_pot_after_call;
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

    pub(super) fn apply_subgame_overbet_bluff_catch(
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
            && pb.as_u8() >= PostflopBucket::MID_UNDERPAIR_MIN
            && !ctx.is_paired_board
            && !ctx.is_three_flush;
        let unconfirmed_early_overbet =
            self.postflop_bets_total < 4 && self.showdown_bluff_count == 0;
        if unconfirmed_early_overbet && ctx.raw_fold_prob >= 0.70 {
            return;
        }
        if ctx.raw_fold_prob >= 0.90
            && (ctx.bucket < BUCKET_TOP_PAIR_MIN
                || (ctx.is_paired_board && ctx.bucket < BUCKET_TRIPS_MIN)
                || (ctx.is_paired_board && ctx.is_three_flush && ctx.bucket < BUCKET_FLUSH_MIN)
                || ctx.raw_fold_prob >= 0.95)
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
            PostflopBucket::MID_UNDERPAIR_MIN as usize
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
            PostflopBucket::MID_UNDERPAIR_MIN as usize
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
