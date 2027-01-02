/*! Turn/River `SubgameSolver` Barrel Defense Guard */

use super::defense::{is_river_subgame_maniac_crushed_pair_catch, is_river_subgame_showdown_catch};
use crate::{
    cfr::{
        abstraction::{BUCKET_TOP_PAIR_MIN, BUCKET_WEAK_PAIR_MIN, PostflopBucket},
        opponent_model::{
            guards::{
                context::GuardContext,
                guard_id::{GuardId, GuardSet},
                helpers::{allow_sub_tp_river_overbet_catch, force_action},
                shared_postflop::{
                    has_three_plus_overcards, is_turn_commit_underpair_fold,
                    is_turn_heavy_mid_pair_fold, is_turn_paired_or_flush_underpair_fold,
                    is_unpaired_third_or_worse_pair,
                },
            },
            tracker::OpponentTracker,
        },
    },
    game::config::{FOLD, ROUND_RIVER, ROUND_TURN},
};

impl OpponentTracker {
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
            && ((ctx.pot_odds <= 0.30 && ctx.raw_fold_prob < 0.10)
                || (ctx.to_call < ctx.bb * 15
                    && ctx.pot_odds <= 0.34
                    && ctx.raw_fold_prob <= 0.02));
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
                                || ctx.to_call > pre_pot
                                || ctx.pot_odds >= 0.35
                                || (ctx.pot_odds >= 0.31 && ctx.raw_fold_prob >= 0.15)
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
}
