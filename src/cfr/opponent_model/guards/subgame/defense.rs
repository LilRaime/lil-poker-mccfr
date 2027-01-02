/*! Turn/River `SubgameSolver` Defense Guards: Air/Draw Odds, Four-Board Danger & Overbet Bluff-Catching */

use crate::{
    cfr::{
        abstraction::{
            BUCKET_FLUSH_MIN, BUCKET_STRAIGHT_MAX, BUCKET_STRAIGHT_MIN, BUCKET_TOP_PAIR_MIN,
            BUCKET_TRIPS_MIN, BUCKET_TWO_PAIR_MIN, BUCKET_WEAK_PAIR_MIN, PostflopBucket,
            detect_draws_detailed,
        },
        opponent_model::{
            guards::{
                context::GuardContext,
                guard_id::{GuardId, GuardSet},
                helpers::{action_idx, allow_sub_tp_river_overbet_catch, force_action},
                shared_postflop::{
                    apply_shared_turn_draw_odds_fold, has_three_plus_overcards,
                    is_turn_overpriced_air, is_unpaired_third_or_worse_pair,
                },
            },
            tracker::OpponentTracker,
        },
    },
    game::{
        config::{CALL_CHECK, FOLD, NUM_SUITS, ROUND_RIVER, ROUND_TURN},
        holdem::Card,
    },
};

#[inline]
pub(super) fn is_river_subgame_showdown_catch(ctx: &GuardContext<'_>) -> bool {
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
pub(super) fn is_river_subgame_maniac_crushed_pair_catch(ctx: &GuardContext<'_>) -> bool {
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
        && (!ctx.is_allin_call || (ctx.to_call * 2 <= pre_pot && ctx.pot_odds <= 0.26))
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
        let has_turn_four_straight_redraw = ctx.round == ROUND_TURN
            && !ctx.is_allin_call
            && ctx.to_call <= pre_pot
            && ctx.pot_odds <= 0.31
            && ctx.raw_fold_prob <= 0.15
            && ctx.hole.zip(ctx.board).is_some_and(|(h, b)| {
                let d = detect_draws_detailed(h, b);
                (ctx.bucket >= BUCKET_TOP_PAIR_MIN && (d.is_straight_draw || d.is_flush_draw))
                    || (ctx.bucket >= BUCKET_WEAK_PAIR_MIN && d.is_straight_draw && d.is_flush_draw)
            });
        let fold_four_straight = ctx.is_four_straight_board
            && ((ctx.round == ROUND_RIVER
                && ctx.bucket < BUCKET_STRAIGHT_MIN
                && ctx.to_call >= ctx.bb * 4
                && ctx.pot_odds >= 0.30
                && (ctx.bucket <= BUCKET_TOP_PAIR_MIN || !ctx.profile.is_overbet_bluffer))
                || (ctx.round == ROUND_TURN
                    && ctx.bucket < BUCKET_TWO_PAIR_MIN
                    && !has_turn_four_straight_redraw
                    && ctx.to_call >= ctx.bb * 4
                    && ctx.pot_odds >= 0.26));
        if (fold_four_flush || fold_four_straight) && force_action(probs, ctx.legal_actions, FOLD) {
            reasons.insert(GuardId::ShoveDefenseFold);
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
