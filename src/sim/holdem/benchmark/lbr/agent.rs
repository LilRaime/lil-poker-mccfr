/*! Adaptive 1-Step Bayesian LBR Opponent and Bot Policy Driver. */

use rand::rngs::SmallRng;

use super::super::super::strategy::find_strategy_or_fallback_source;
use super::equity::compute_win_prob;
use super::{ComboEntry, LbrConfig, NUM_POSTFLOP_EXTENDED_BUCKETS, NUM_PREFLOP_BUCKETS, card_bit};
use crate::{
    cfr::{
        OpponentTracker, PFHU_ALL_IN, PfHuActionMapRequest, PolicyRequest, PreflopHuLine,
        PreflopHuModel, ShortStackRequest, StrategyLookupIndex, StrategySource, SubgameContext,
        SubgameRequest, SubgameSolver,
        abstraction::{postflop_equity_bucket, preflop_bucket},
        fallback::{
            FallbackRequest, get_holdem_fallback_strategy,
            lookup_strategy_source_hierarchical_with_stack,
        },
        subgame::NUM_HOLE_COMBOS,
    },
    game::{
        config::{
            BIG_BLIND, CALL_CHECK, HOLDEM_NUM_ACTIONS, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER,
            ROUND_TURN, SMALL_BLIND, STACK_SIZE,
        },
        holdem::{Card, FOLD as H_FOLD, TexasHoldemGame},
    },
};

pub(super) struct LbrContext<'a, S: StrategySource + ?Sized> {
    pub(super) combos: &'a [ComboEntry; NUM_HOLE_COMBOS],
    pub(super) cfg: &'a LbrConfig<'a>,
    pub(super) strategy: Option<&'a S>,
    pub(super) strategy_index: Option<&'a StrategyLookupIndex>,
    pub(super) solver: Option<&'a SubgameSolver>,
    pub(super) preflop_hu: Option<&'a PreflopHuModel>,
}

impl<S: StrategySource + ?Sized> LbrContext<'_, S> {
    fn try_preflop_hu_probs(
        &self,
        game: &TexasHoldemGame,
        bot_player: usize,
        hole: [Card; 2],
        to_call: i32,
    ) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        if game.round != ROUND_PREFLOP {
            return None;
        }
        let pf_hu = self.preflop_hu?;
        if pf_hu.is_empty() {
            return None;
        }
        let eff_stack_bb = (game.stack_size / BIG_BLIND.max(1)).max(1);
        let cur_my_chips = (game.stack_size - game.contributions[bot_player]).max(0);
        let mut line = PreflopHuLine::from_round_history(game.history[0].as_slice());
        if to_call > 0
            && to_call * 100 >= cur_my_chips.max(1) * 55
            && to_call >= BIG_BLIND * 10
            && let Some(r_idx) = line.last_raiser_index()
        {
            line.set_action(r_idx, PFHU_ALL_IN);
        }
        let hand_169 = preflop_bucket(hole[0], hole[1]).0;
        let probs5 = pf_hu.lookup_interpolated(eff_stack_bb, bot_player as u8, hand_169, &line)?;
        let opp = 1 - bot_player;
        Some(PreflopHuModel::map_probs_to_holdem_actions(
            &PfHuActionMapRequest {
                probs5,
                line: &line,
                to_call,
                current_bet: game.contributions[opp],
                bb: BIG_BLIND,
                eff_chips: cur_my_chips,
                hand_169,
            },
        ))
    }

    fn bot_raw_probs_fast(
        &self,
        game: &TexasHoldemGame,
        hole: [Card; 2],
        legal: &[u8],
        to_call: i32,
        pot: i32,
    ) -> [f64; HOLDEM_NUM_ACTIONS] {
        let eff_stack_bb = (game.stack_size / BIG_BLIND.max(1)).max(1);
        if let Some(strat) = self.strategy {
            if let Some(arr) = lookup_strategy_source_hierarchical_with_stack(
                strat,
                &hole,
                &game.board,
                game.round,
                &game.history,
                eff_stack_bb,
            ) {
                return arr;
            }
            if let Some(idx) = self.strategy_index {
                let v = idx.get_blended_fallback(&FallbackRequest {
                    hole,
                    board: &game.board,
                    round: game.round,
                    to_call,
                    pot,
                    legal,
                    ..Default::default()
                });
                let mut arr = [0.0; HOLDEM_NUM_ACTIONS];
                let n = v.len().min(HOLDEM_NUM_ACTIONS);
                arr[..n].copy_from_slice(&v[..n]);
                return arr;
            }
            let v = find_strategy_or_fallback_source(
                strat,
                &hole,
                &game.board,
                game.round,
                to_call,
                pot,
                legal,
            );
            let mut arr = [0.0; HOLDEM_NUM_ACTIONS];
            let n = v.len().min(HOLDEM_NUM_ACTIONS);
            arr[..n].copy_from_slice(&v[..n]);
            return arr;
        }
        get_holdem_fallback_strategy(&FallbackRequest {
            hole,
            board: &game.board,
            round: game.round,
            to_call,
            pot,
            legal,
            ..Default::default()
        })
    }

    fn bot_policy_probs_for_hand(
        &self,
        game: &TexasHoldemGame,
        bot_player: usize,
        hole: [Card; 2],
        bucket: usize,
        tracker: &OpponentTracker,
    ) -> [f64; HOLDEM_NUM_ACTIONS] {
        let legal = game.legal_actions();
        if legal.is_empty() {
            return [0.0; HOLDEM_NUM_ACTIONS];
        }
        let lbr_player = 1 - bot_player;
        let to_call = (game.contributions[lbr_player] - game.contributions[bot_player]).max(0);
        let pot = game.contributions[0] + game.contributions[1];
        let my_chips = (game.stack_size - game.contributions[bot_player]).max(0);
        let opp_chips = (game.stack_size - game.contributions[lbr_player]).max(0);
        let pf_hu_raw = self.try_preflop_hu_probs(game, bot_player, hole, to_call);
        let used_preflop_hu = pf_hu_raw.is_some();
        let raw =
            pf_hu_raw.unwrap_or_else(|| self.bot_raw_probs_fast(game, hole, &legal, to_call, pot));
        tracker.guarded_action_probs(&PolicyRequest {
            raw_probs: &raw,
            legal_actions: &legal,
            bucket,
            round: game.round,
            to_call,
            pot,
            hole: Some(&hole),
            board: Some(&game.board),
            my_chips,
            opp_chips: Some(opp_chips),
            from_subgame: false,
            from_preflop_hu: used_preflop_hu,
            my_player: Some(bot_player),
            history: Some(&game.history),
            ..Default::default()
        })
    }

    fn compute_bot_bucket_policy_cache(
        &self,
        game: &TexasHoldemGame,
        bot_player: usize,
        blocked_mask: u64,
        weights: &[f64; NUM_HOLE_COMBOS],
        tracker: &OpponentTracker,
    ) -> Vec<[f64; HOLDEM_NUM_ACTIONS]> {
        let cap = if game.round == ROUND_PREFLOP {
            NUM_PREFLOP_BUCKETS
        } else {
            NUM_POSTFLOP_EXTENDED_BUCKETS
        };
        let mut cache = vec![[0.0f64; HOLDEM_NUM_ACTIONS]; cap];
        let mut filled = vec![false; cap];
        for c in self.combos {
            if weights[c.idx] <= 0.0 || (c.mask & blocked_mask) != 0 {
                continue;
            }
            let hole = [c.c0, c.c1];
            let bucket = if game.round == ROUND_PREFLOP {
                preflop_bucket(c.c0, c.c1).0
            } else {
                postflop_equity_bucket(&hole, &game.board)
            };
            if bucket < cap && !filled[bucket] {
                cache[bucket] =
                    self.bot_policy_probs_for_hand(game, bot_player, hole, bucket, tracker);
                filled[bucket] = true;
            }
        }
        cache
    }

    fn update_weights_on_bot_action(
        &self,
        game_before: &TexasHoldemGame,
        (bot_player, chosen_act): (usize, u8),
        blocked_mask: u64,
        weights: &mut [f64; NUM_HOLE_COMBOS],
        tracker: &OpponentTracker,
    ) {
        let cache = self.compute_bot_bucket_policy_cache(
            game_before,
            bot_player,
            blocked_mask,
            weights,
            tracker,
        );
        let mut sum = 0.0f64;
        for c in self.combos {
            if weights[c.idx] <= 0.0 || (c.mask & blocked_mask) != 0 {
                weights[c.idx] = 0.0;
                continue;
            }
            let bucket = if game_before.round == ROUND_PREFLOP {
                preflop_bucket(c.c0, c.c1).0
            } else {
                postflop_equity_bucket(&[c.c0, c.c1], &game_before.board)
            };
            let p = cache
                .get(bucket)
                .map_or(1e-4, |probs| probs[chosen_act as usize].max(1e-4));
            weights[c.idx] *= p;
            sum += weights[c.idx];
        }
        if sum > 1e-12 {
            let inv = 1.0 / sum;
            for w in weights.iter_mut() {
                *w *= inv;
            }
        }
    }

    fn choose_lbr_action(
        &self,
        game: &TexasHoldemGame,
        lbr_player: usize,
        bot_weights: &[f64; NUM_HOLE_COMBOS],
        bot_tracker: &OpponentTracker,
        rng: &mut SmallRng,
    ) -> u8 {
        let legal = game.legal_actions();
        if legal.len() <= 1 {
            return legal.first().copied().unwrap_or(H_FOLD);
        }
        let bot_player = 1 - lbr_player;
        let to_call = (game.contributions[bot_player] - game.contributions[lbr_player]).max(0);
        let pot = game.contributions[0] + game.contributions[1];
        let bot_rem = (game.stack_size - game.contributions[bot_player]).max(0);

        let lbr_hole = game.hole[lbr_player];
        let mut blocked = card_bit(lbr_hole[0]) | card_bit(lbr_hole[1]);
        for &bc in &game.board {
            blocked |= card_bit(bc);
        }

        let mc_rollouts = self.cfg.mc_rollouts;
        let call_wp =
            compute_win_prob(game, lbr_player, self.combos, bot_weights, mc_rollouts, rng);
        let mut best_act = legal[0];
        let mut best_ev = f64::NEG_INFINITY;

        for &act in &legal {
            let ev = if act == H_FOLD {
                0.0
            } else if act == CALL_CHECK {
                call_wp * ((pot + to_call) as f64) - (to_call as f64)
            } else {
                let next_game = game.apply_action(act);
                let raw_added =
                    (next_game.contributions[lbr_player] - game.contributions[lbr_player]).max(0);
                if next_game.is_terminal() || next_game.current_player() != bot_player {
                    let eff_added = raw_added.min(bot_rem);
                    call_wp * ((pot + eff_added) as f64) - (eff_added as f64)
                } else {
                    let bot_to_call = (next_game.contributions[lbr_player]
                        - next_game.contributions[bot_player])
                        .max(0);
                    let cache = self.compute_bot_bucket_policy_cache(
                        &next_game,
                        bot_player,
                        blocked,
                        bot_weights,
                        bot_tracker,
                    );
                    let mut p_fold = 0.0f64;
                    let mut p_cont_sum = 0.0f64;
                    let mut w_cont = [0.0f64; NUM_HOLE_COMBOS];
                    for c in self.combos {
                        let w = bot_weights[c.idx];
                        if w <= 0.0 || (c.mask & blocked) != 0 {
                            continue;
                        }
                        let bucket = if next_game.round == ROUND_PREFLOP {
                            preflop_bucket(c.c0, c.c1).0
                        } else {
                            postflop_equity_bucket(&[c.c0, c.c1], &next_game.board)
                        };
                        let fold_p = cache
                            .get(bucket)
                            .map_or(0.0, |probs| probs[H_FOLD as usize]);
                        let cont_p = (1.0 - fold_p).clamp(0.0, 1.0);
                        p_fold += w * fold_p;
                        let cw = w * cont_p;
                        w_cont[c.idx] = cw;
                        p_cont_sum += cw;
                    }
                    let p_cont = p_cont_sum.clamp(0.0, 1.0);
                    if p_cont <= 1e-9 {
                        pot as f64
                    } else {
                        let inv = 1.0 / p_cont;
                        for w in w_cont.iter_mut() {
                            *w *= inv;
                        }
                        let cont_wp = compute_win_prob(
                            &next_game,
                            lbr_player,
                            self.combos,
                            &w_cont,
                            mc_rollouts,
                            rng,
                        );
                        let eff_my_added = raw_added.min(bot_rem);
                        let eff_opp_call = bot_to_call.min(bot_rem);
                        p_fold * (pot as f64)
                            + (1.0 - p_fold)
                                * (cont_wp * ((pot + eff_my_added + eff_opp_call) as f64)
                                    - (eff_my_added as f64))
                    }
                }
            };
            if ev > best_ev {
                best_ev = ev;
                best_act = act;
            }
        }
        best_act
    }

    fn execute_bot_turn(
        &self,
        game: &TexasHoldemGame,
        bot_player: usize,
        subgame_ctx: &mut SubgameContext,
        tracker: &OpponentTracker,
        rng: &mut SmallRng,
    ) -> u8 {
        let legal = game.legal_actions();
        let lbr_player = 1 - bot_player;
        let to_call = (game.contributions[lbr_player] - game.contributions[bot_player]).max(0);
        let pot = game.contributions[0] + game.contributions[1];
        let cur_my_chips = (game.stack_size - game.contributions[bot_player]).max(0);
        let cur_opp_chips = (game.stack_size - game.contributions[lbr_player]).max(0);

        let used_subgame = self.cfg.enable_subgame_search
            && (game.round >= ROUND_TURN
                || (game.round == ROUND_FLOP && pot >= self.cfg.subgame_flop_trigger_pot));
        let hole = game.hole[bot_player];
        let pf_hu_raw = self.try_preflop_hu_probs(game, bot_player, hole, to_call);
        let used_preflop_hu = pf_hu_raw.is_some();
        let raw_probs: [f64; HOLDEM_NUM_ACTIONS] = if let Some(p) = pf_hu_raw {
            p
        } else if used_subgame && let Some(s) = self.solver {
            let subgame_contribs = if game.stack_size != STACK_SIZE {
                let scale = STACK_SIZE as f64 / game.stack_size.max(1) as f64;
                [
                    ((game.contributions[0] as f64 * scale).round() as i32)
                        .clamp(SMALL_BLIND, STACK_SIZE),
                    ((game.contributions[1] as f64 * scale).round() as i32)
                        .clamp(SMALL_BLIND, STACK_SIZE),
                ]
            } else {
                game.contributions
            };
            let mut req = SubgameRequest {
                hole,
                board: &game.board,
                round: game.round,
                my_player: bot_player,
                contributions: subgame_contribs,
                raises_this_round: game.raises_this_round,
                ..Default::default()
            }
            .with_tracker(tracker);
            if let Some(pf_hu) = self.preflop_hu
                && !game.history[0].is_empty()
            {
                let eff_stack_bb = (game.stack_size / BIG_BLIND.max(1)).max(1);
                let hu_line = PreflopHuLine::from_round_history(game.history[0].as_slice());
                req.opp_preflop_priors = pf_hu.compute_player_reach_priors(
                    eff_stack_bb,
                    1 - bot_player,
                    &hu_line,
                    false,
                );
                req.hero_preflop_priors =
                    pf_hu.compute_player_reach_priors(eff_stack_bb, bot_player, &hu_line, true);
            }
            s.solve_with_source_arr(&req, &game.history, self.strategy, Some(subgame_ctx))
        } else {
            self.bot_raw_probs_fast(game, hole, &legal, to_call, pot)
        };

        let bucket = if game.round == ROUND_PREFLOP {
            preflop_bucket(hole[0], hole[1]).0
        } else {
            postflop_equity_bucket(&hole, &game.board)
        };

        let max_nash_bb = if used_preflop_hu { 7 } else { 12 };
        if game.round == ROUND_PREFLOP
            && cur_my_chips > 0
            && cur_my_chips <= BIG_BLIND * max_nash_bb
            && let Some((short_act, _)) =
                tracker.select_short_stack_preflop_action(&ShortStackRequest {
                    bucket,
                    to_call,
                    pot,
                    my_chips: cur_my_chips,
                    opp_chips: Some(cur_opp_chips),
                    legal_actions: &legal,
                    ..Default::default()
                })
        {
            return short_act;
        }

        tracker.select_action(
            &PolicyRequest {
                raw_probs: &raw_probs,
                legal_actions: &legal,
                bucket,
                round: game.round,
                to_call,
                pot,
                hole: Some(&hole),
                board: Some(&game.board),
                my_chips: cur_my_chips,
                opp_chips: Some(cur_opp_chips),
                from_subgame: used_subgame,
                from_preflop_hu: used_preflop_hu,
                my_player: Some(bot_player),
                history: Some(&game.history),
                ..Default::default()
            },
            rng,
        )
    }

    pub(super) fn play_single_lbr_hand(
        &self,
        mut game: TexasHoldemGame,
        bot_player: usize,
        rng: &mut SmallRng,
    ) -> (f64, usize) {
        let lbr_player = 1 - bot_player;
        let lbr_hole = game.hole[lbr_player];
        let mut blocked = card_bit(lbr_hole[0]) | card_bit(lbr_hole[1]);
        let mut bot_weights = [0.0f64; NUM_HOLE_COMBOS];
        let mut init_sum = 0.0f64;
        for c in self.combos {
            if (c.mask & blocked) == 0 {
                bot_weights[c.idx] = 1.0;
                init_sum += 1.0;
            }
        }
        if init_sum > 0.0 {
            let inv = 1.0 / init_sum;
            for w in bot_weights.iter_mut() {
                *w *= inv;
            }
        }

        let mut tracker = OpponentTracker::new();
        tracker.set_exploit_factor(self.cfg.exploit_factor);
        tracker.set_disabled_guard_set(self.cfg.disabled_guards);
        tracker.set_guard_tuning(self.cfg.guard_tuning);
        let mut subgame_ctx = SubgameContext::new();
        let mut last_board_len = 0usize;

        while !game.is_terminal() {
            while last_board_len < game.board.len() {
                blocked |= card_bit(game.board[last_board_len]);
                last_board_len += 1;
            }
            let cp = game.current_player();
            if cp == bot_player {
                let act = self.execute_bot_turn(&game, bot_player, &mut subgame_ctx, &tracker, rng);
                self.update_weights_on_bot_action(
                    &game,
                    (bot_player, act),
                    blocked,
                    &mut bot_weights,
                    &tracker,
                );
                game = game.apply_action(act);
            } else {
                let act = self.choose_lbr_action(&game, lbr_player, &bot_weights, &tracker, rng);
                game = game.apply_action(act);
            }
        }

        let lbr_ret = game.get_returns()[lbr_player];
        let max_round = (game.round.clamp(ROUND_PREFLOP, ROUND_RIVER) - 1) as usize;
        (lbr_ret, max_round)
    }
}
