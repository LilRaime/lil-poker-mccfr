/*! Priority Tier 2A: All-In / Heavy-Bet Shove Detection and Defense */
use super::{
    context::GuardContext,
    guard_id::{GuardId, GuardSet},
    helpers::{action_idx, allow_sub_tp_river_overbet_catch, first_action_idx, force_action},
};
use crate::{
    cfr::{
        abstraction::{
            BUCKET_FLUSH_MIN, BUCKET_OVERPAIR_MIN, BUCKET_STRAIGHT_MIN, BUCKET_STRONG_DRAW_MIN,
            BUCKET_TOP_PAIR_MIN, BUCKET_TRIPS_MIN, BUCKET_WEAK_PAIR_MIN, PostflopBucket,
            PreflopHand, calculate_range_equity, preflop_strength_tier,
        },
        opponent_model::tracker::OpponentTracker,
    },
    game::config::{ALL_IN, CALL_CHECK, FOLD, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN},
};

impl OpponentTracker {
    pub(super) fn apply_tier2_preflop_and_shove_defense(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) {
        if ctx.is_preflop && self.is_guard_enabled(GuardId::PfDisciplineGuard) {
            Self::apply_preflop_discipline_guard(probs, ctx, reasons);
        }

        let (is_shove_faced, is_stack_commit_draw_bet) = Self::detect_shove_faced(ctx);
        if is_shove_faced && self.is_guard_enabled(GuardId::ShoveDefenseFold) {
            self.apply_shove_defense_fold(probs, ctx, is_stack_commit_draw_bet, reasons);
        }
    }

    fn detect_shove_faced(ctx: &GuardContext<'_>) -> (bool, bool) {
        let is_substantial_bet = ctx.to_call >= ctx.bb * 4;
        let is_stack_commit_draw_bet = (ctx.round == ROUND_FLOP || ctx.round == ROUND_TURN)
            && ctx.my_chips > 0
            && ctx.to_call >= ctx.bb * 4
            && ctx.pot_odds >= 0.34
            && (ctx.to_call * 5 >= ctx.my_chips * 2
                || (ctx.my_chips - ctx.to_call) * 3 <= (ctx.pot + ctx.to_call) * 2);
        let pre_pot = (ctx.pot - ctx.to_call).max(1);
        let skip_non_allin_pf_tier3_4bet = ctx.round == ROUND_PREFLOP
            && !ctx.is_allin_call
            && ctx.can_raise
            && ctx.to_call < ctx.eff_allin_threshold
            && ctx.pot_odds < 0.36
            && preflop_strength_tier(ctx.bucket) <= 3
            && ctx.raw_fold_prob < 0.35;
        let is_shove_faced = ctx.pot_odds > 0.18
            && ((ctx.is_allin_call
                && ctx.to_call >= ctx.bb * 5
                && (ctx.pot_odds >= 0.28 || (ctx.round >= ROUND_TURN && ctx.pot_odds >= 0.22)))
                || (is_stack_commit_draw_bet
                    && ctx.post_bucket.in_range(
                        BUCKET_STRONG_DRAW_MIN as u8,
                        PostflopBucket::BARE_NUT_FLUSH_DRAW_MAX,
                    ))
                || (is_substantial_bet
                    && (ctx.to_call >= ctx.eff_allin_threshold
                        || (!ctx.can_raise && ctx.to_call >= ctx.bb * 5 && ctx.pot_odds >= 0.28)
                        || (!skip_non_allin_pf_tier3_4bet
                            && ctx.round == ROUND_PREFLOP
                            && ctx.to_call >= ctx.bb * 10
                            && (ctx.my_chips == 0
                                || ctx.to_call * 5 >= ctx.my_chips * 2
                                || ctx.to_call >= ctx.bb * 20))
                        || (ctx.round >= ROUND_TURN
                            && ctx.to_call >= ctx.bb * 15
                            && ctx.pot_odds >= 0.30
                            && (ctx.bucket < BUCKET_TOP_PAIR_MIN
                                || ctx.to_call >= pre_pot * 2
                                || ctx.raw_fold_prob >= 0.25))
                        || (ctx.round == ROUND_TURN
                            && ctx.is_three_flush
                            && ctx.is_paired_board
                            && (ctx.post_bucket.is_unpaired()
                                || ctx.post_bucket.is_bare_weak_underpair())
                            && ctx.pot_odds >= 0.24)
                        || (ctx.round == ROUND_FLOP && ctx.to_call >= ctx.bb * 20))));
        (is_shove_faced, is_stack_commit_draw_bet)
    }

    fn apply_shove_defense_fold(
        &self,
        probs: &mut [f64],
        ctx: &GuardContext<'_>,
        is_stack_commit_draw_bet: bool,
        reasons: &mut GuardSet,
    ) {
        if ctx.is_preflop {
            Self::apply_preflop_shove_rescue(probs, ctx);
        }

        let mut is_trash = if ctx.is_preflop {
            Self::is_preflop_shove_trash(ctx)
        } else if ctx.round == ROUND_RIVER {
            self.is_river_shove_trash(ctx)
        } else {
            Self::is_turn_flop_shove_trash(ctx, is_stack_commit_draw_bet)
        };

        if !ctx.is_preflop && !is_trash && self.is_guard_enabled(GuardId::RangeEquityShoveFold) {
            is_trash = self.is_range_equity_shove_trash(ctx, reasons);
        }

        if is_trash && force_action(probs, ctx.legal_actions, FOLD) {
            reasons.insert(GuardId::ShoveDefenseFold);
        }
    }

    fn apply_preflop_shove_rescue(probs: &mut [f64], ctx: &GuardContext<'_>) {
        let pf_tier = preflop_strength_tier(ctx.bucket);
        let max_nash_bb = ctx.effective_nash_call_bb;
        let is_genuine_shove_or_short = ctx.is_allin_call
            || !ctx.can_raise
            || ctx.eff_stack_bb <= 18
            || (ctx.my_chips > 0 && ctx.to_call * 2 >= ctx.my_chips);
        let within_nash_rescue = ctx.to_call <= max_nash_bb * ctx.bb
            && ctx.to_call < ctx.bb * 40
            && (pf_tier <= 3
                || (is_genuine_shove_or_short
                    && (pf_tier <= 5
                        || ctx.profile.is_known_maniac
                        || ctx.profile.is_extreme_shove_bot)));

        let pf = ctx.preflop_hand;
        let should_rescue = if ctx.to_call >= ctx.bb * 40 {
            pf.is_aa_or_kk()
                || (ctx.profile.is_extreme_shove_bot && pf_tier <= 3)
                || (ctx.profile.is_known_maniac
                    && (pf_tier <= 2 || (ctx.active_opponents == 1 && pf_tier <= 3)))
        } else {
            (pf_tier <= 1
                || within_nash_rescue
                || (is_genuine_shove_or_short
                    && ctx.profile.is_extreme_shove_bot
                    && pf_tier <= 6
                    && ctx.pot_odds <= 0.46
                    && ctx.to_call < ctx.bb * 15))
                && ctx.to_call < ctx.eff_allin_threshold * 2
        };
        if should_rescue && let Some(f_i) = action_idx(ctx.legal_actions, FOLD) {
            let f_w = probs[f_i];
            probs[f_i] = 0.0;
            let prefers_shove = ctx.is_preflop_commit_call && ctx.can_raise;
            let order: &[u8] = if prefers_shove {
                &[ALL_IN, CALL_CHECK]
            } else {
                &[CALL_CHECK, ALL_IN]
            };
            if let Some(t_i) = first_action_idx(ctx.legal_actions, order) {
                probs[t_i] += f_w;
            }
        }
    }

    fn is_preflop_shove_trash(ctx: &GuardContext<'_>) -> bool {
        let pf = ctx.preflop_hand;
        let pf_tier = preflop_strength_tier(ctx.bucket);
        let max_call_bb = ctx.effective_nash_call_bb;
        let extreme_shove_callable =
            pf_tier <= 3 || (pf_tier == 4 && !pf.is_suited_connector_tier4());
        if ctx.pot_odds <= 0.22 || (ctx.pot_odds <= 0.26 && pf_tier <= 7) {
            false
        } else if ctx.to_call >= ctx.bb * 40 {
            if ctx.profile.is_extreme_shove_bot {
                !extreme_shove_callable
            } else if ctx.profile.is_known_maniac {
                if ctx.active_opponents == 1 {
                    pf_tier > 3
                } else {
                    pf_tier > 2
                }
            } else if ctx.active_opponents >= 2 {
                !pf.is_aa_or_kk()
            } else {
                let tier2_deep_hu_call = pf_tier <= 2
                    && ctx.bucket != PreflopHand::NINES
                    && ctx.pot_odds <= 0.42
                    && ctx.raw_fold_prob < 0.25;
                !pf.is_premium_shove_call_hu() && !tier2_deep_hu_call
            }
        } else if ctx.to_call >= ctx.eff_allin_threshold {
            if ctx.profile.is_extreme_shove_bot {
                !extreme_shove_callable
            } else if ctx.profile.is_known_maniac {
                if ctx.active_opponents == 1 {
                    !extreme_shove_callable
                } else {
                    pf_tier > 2
                }
            } else if ctx.active_opponents == 1 {
                let tier2_hu_defend = pf_tier == 2
                    && ctx.bucket != PreflopHand::NINES
                    && ctx.to_call <= ctx.bb * 34
                    && ctx.raw_fold_prob < 0.35;
                pf_tier > 1 && !pf.is_jj_or_aqs() && !tier2_hu_defend
            } else {
                pf_tier > 1
            }
        } else if ctx.to_call >= ctx.bb * 12 {
            if (ctx.profile.is_extreme_shove_bot && extreme_shove_callable)
                || (ctx.profile.is_known_maniac
                    && ctx.active_opponents == 1
                    && extreme_shove_callable)
                || (ctx.active_opponents == 1
                    && pf_tier <= 3
                    && ctx.pot_odds <= 0.36
                    && ctx.raw_fold_prob < 0.35
                    && !ctx.is_allin_call)
            {
                false
            } else {
                ctx.to_call > max_call_bb * ctx.bb
            }
        } else if ctx.to_call <= max_call_bb * ctx.bb && pf_tier <= 5 {
            false
        } else if ctx.profile.is_extreme_shove_bot && ctx.pot_odds <= 0.46 {
            pf_tier > 6
        } else if ctx.profile.is_known_maniac {
            pf_tier > 5
        } else {
            pf_tier >= 5
        }
    }

    fn is_river_shove_trash(&self, ctx: &GuardContext<'_>) -> bool {
        let min_river_shove_bucket = if ctx.profile.is_overbet_bluffer {
            if ctx.to_call >= ctx.bb * 25
                && ctx.pot_odds >= 0.32
                && !allow_sub_tp_river_overbet_catch(self, ctx)
            {
                BUCKET_TOP_PAIR_MIN
            } else if ctx.pot_odds <= 0.26 {
                PostflopBucket::THREE_FLUSH_BOTTOM_PAIR as usize
            } else {
                PostflopBucket::MID_UNDERPAIR_MIN as usize
            }
        } else if ctx.profile.is_known_maniac {
            if !ctx.is_four_board_danger
                && ((!ctx.is_paired_board && !ctx.is_three_flush) || ctx.to_call < ctx.bb * 30)
            {
                PostflopBucket::CLEAN_MID_PAIR_MIN as usize
            } else {
                BUCKET_TOP_PAIR_MIN
            }
        } else if ctx.hole.is_some() && ctx.board.is_some() {
            let is_clean_moderate_river =
                ctx.is_clean_board() && !ctx.is_dangerous_board && ctx.to_call < ctx.bb * 25;
            if ctx.is_dry_short_spr_river_bet
                || (is_clean_moderate_river && ctx.raw_fold_prob < 0.45)
            {
                PostflopBucket::CLEAN_MID_PAIR_MIN as usize
            } else if is_clean_moderate_river {
                BUCKET_TOP_PAIR_MIN
            } else {
                PostflopBucket::DRY_WEAK_TOP_PAIR as usize
            }
        } else {
            PostflopBucket::HIGH_VULNERABLE_OVERPAIR as usize
        };
        ctx.bucket < min_river_shove_bucket
            || (ctx.to_call >= ctx.bb * 25
                && ctx.pot_odds >= 0.35
                && !ctx.profile.is_known_maniac
                && !ctx.profile.is_overbet_bluffer
                && (ctx.is_paired_board || ctx.is_three_flush)
                && ctx.post_bucket.as_u8() <= PostflopBucket::RIVER_DANGEROUS_OVERBET_CAP_MAX)
            || (ctx.is_four_flush_board && ctx.bucket <= BUCKET_FLUSH_MIN)
            || (ctx.is_four_straight_board && ctx.bucket < BUCKET_STRAIGHT_MIN)
    }

    fn is_turn_flop_shove_trash(ctx: &GuardContext<'_>, is_stack_commit_draw_bet: bool) -> bool {
        let pb = ctx.post_bucket;
        let is_strong_draw = pb.is_strong_draw();
        let draw_can_call_shove = is_strong_draw
            && if is_stack_commit_draw_bet {
                let flop_combo_ok = ctx.round == ROUND_FLOP
                    && ((pb.is_combo_draw() && ctx.pot_odds <= 0.41)
                        || (pb.as_u8() >= PostflopBucket::FLUSH_OESD_COMBO_DRAW_MIN
                            && ctx.pot_odds <= 0.45)
                        || (ctx.from_subgame
                            && pb.is_combo_draw()
                            && ctx.raw_fold_prob <= 0.15
                            && ctx.pot_odds <= 0.44));
                flop_combo_ok
                    || (pb.is_nut_or_combo_draw() && ctx.pot_odds <= 0.34)
                    || (pb.in_range(
                        PostflopBucket::FLUSH_OESD_COMBO_DRAW_MIN,
                        BUCKET_WEAK_PAIR_MIN as u8 - 1,
                    ) && ctx.pot_odds <= 0.38)
            } else if ctx.round == ROUND_TURN {
                (pb.is_combo_draw() && ctx.pot_odds <= 0.31 && !ctx.is_three_flush)
                    || (pb.is_nut_combo_or_pair_nfd() && ctx.pot_odds <= 0.40)
                    || (pb.is_bare_nut_flush_draw() && ctx.pot_odds <= 0.22)
            } else {
                let simple_draw_odds_ok = ctx.pot_odds <= 0.30 || ctx.to_call < ctx.bb * 15;
                let premium_draw = pb.as_u8() >= PostflopBucket::NUT_DRAW_MIN;
                (pb.is_combo_draw() && ctx.pot_odds <= 0.41)
                    || (pb.as_u8() >= PostflopBucket::FLUSH_OESD_COMBO_DRAW_MIN
                        && ctx.pot_odds <= 0.45)
                    || (!ctx.is_three_flush
                        && (premium_draw || simple_draw_odds_ok)
                        && ctx.pot_odds <= 0.35)
                    || ((pb.is_bare_nut_flush_draw()
                        || pb.as_u8() >= PostflopBucket::FLUSH_OESD_COMBO_DRAW_MIN)
                        && ctx.pot_odds <= 0.35)
            };

        if draw_can_call_shove || ctx.has_priced_turn_one_card_fd {
            false
        } else if ctx.profile.is_known_maniac || ctx.profile.is_overbet_bluffer {
            if ctx.is_three_flush {
                let flop_clean_mid_ok = ctx.round == ROUND_FLOP
                    && ctx.pot_odds < 0.36
                    && pb.as_u8() >= PostflopBucket::CLEAN_MID_PAIR_MIN;
                ctx.bucket < BUCKET_TOP_PAIR_MIN && !flop_clean_mid_ok
            } else {
                let min_b = if ctx.profile.is_overbet_bluffer {
                    if ctx.round == ROUND_FLOP {
                        if ctx.to_call >= ctx.bb * 25 && ctx.pot_odds >= 0.36 {
                            PostflopBucket::DRY_MID_OR_UNDERPAIR_MAX as usize
                        } else {
                            PostflopBucket::DRY_WEAK_BOTTOM_PAIR_MAX as usize
                        }
                    } else if ctx.to_call >= ctx.bb * 28
                        && ctx.pot_odds >= 0.36
                        && !pb.has_pair_redraw()
                    {
                        BUCKET_TOP_PAIR_MIN
                    } else {
                        PostflopBucket::MID_UNDERPAIR_MIN as usize
                    }
                } else if ctx.round == ROUND_FLOP
                    && !(ctx.to_call >= ctx.bb * 25 && ctx.pot_odds >= 0.36)
                {
                    PostflopBucket::DRY_WEAK_BOTTOM_PAIR_MAX as usize
                } else if ctx.to_call >= ctx.bb * 30 && ctx.pot_odds >= 0.40 {
                    PostflopBucket::CLEAN_MID_PAIR_MIN as usize
                } else {
                    PostflopBucket::MID_UNDERPAIR_MIN as usize
                };
                ctx.bucket < min_b
                    || (ctx.round == ROUND_TURN
                        && ctx.is_paired_board
                        && pb.as_u8() < PostflopBucket::VULNERABLE_TOP_PAIR_MID_MIN
                        && ctx.to_call >= ctx.bb * 25
                        && !ctx.profile.is_overbet_bluffer)
            }
        } else {
            let exempt_paired_turn_tp = ctx.is_paired_board
                && pb.as_u8() >= PostflopBucket::VULNERABLE_TOP_PAIR_MID_MIN
                && !ctx.is_allin_call
                && ctx.pot_odds <= 0.36
                && (ctx.my_chips == 0 || ctx.to_call * 2 < ctx.my_chips);
            let clean_turn_mid_continue = ctx.round == ROUND_TURN
                && ctx.is_clean_board()
                && !ctx.is_allin_call
                && ctx.to_call < ctx.bb * 25
                && ctx.pot_odds <= 0.38
                && (ctx.my_chips == 0 || ctx.to_call * 2 < ctx.my_chips)
                && pb.as_u8() >= PostflopBucket::CLEAN_MID_PAIR_MIN
                && ctx.raw_fold_prob
                    < if ctx.to_call >= ctx.bb * 20 {
                        0.35
                    } else {
                        0.45
                    };
            (ctx.is_three_flush
                && (ctx.bucket < BUCKET_TOP_PAIR_MIN
                    || (ctx.bucket <= BUCKET_OVERPAIR_MIN
                        && (ctx.is_allin_call || ctx.to_call >= ctx.bb * 18))))
                || (ctx.round == ROUND_TURN
                    && ctx.is_paired_board
                    && !exempt_paired_turn_tp
                    && pb.as_u8() < PostflopBucket::HIGH_VULNERABLE_OVERPAIR)
                || (!clean_turn_mid_continue
                    && ctx.bucket < BUCKET_TOP_PAIR_MIN
                    && !(ctx.round == ROUND_TURN && pb.has_pair_redraw() && ctx.pot_odds < 0.44))
                || (ctx.round == ROUND_TURN
                    && pb.in_range(
                        BUCKET_TOP_PAIR_MIN as u8,
                        PostflopBucket::STRONG_DRY_TOP_PAIR_MIN,
                    )
                    && (ctx.is_four_board_danger
                        || (ctx.is_dangerous_board
                            && ctx.to_call >= ctx.bb * 25
                            && ctx.pot_odds >= 0.38)))
        }
    }

    pub(super) fn is_range_equity_shove_trash(
        &self,
        ctx: &GuardContext<'_>,
        reasons: &mut GuardSet,
    ) -> bool {
        let (Some(h), Some(b)) = (ctx.hole, ctx.board) else {
            return false;
        };
        if b.len() < 3 {
            return false;
        }
        let obs_vpip = if self.total_hands >= 6 {
            self.smoothed_vpip()
        } else {
            0.50
        };
        let heavy_range = ctx.pot_odds >= 0.36
            && ctx.to_call >= ctx.bb * 12
            && !ctx.profile.is_known_maniac
            && !ctx.profile.is_overbet_bluffer;
        let range_eq = calculate_range_equity(h, b, obs_vpip, heavy_range, ctx.active_opponents);
        let eq_margin = if ctx.round == ROUND_RIVER { 0.06 } else { 0.08 };
        if range_eq + eq_margin < ctx.pot_odds && ctx.bucket < BUCKET_TRIPS_MIN {
            reasons.insert(GuardId::RangeEquityShoveFold);
            true
        } else {
            false
        }
    }
}
