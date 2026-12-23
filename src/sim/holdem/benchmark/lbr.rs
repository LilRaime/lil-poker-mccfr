/*!
 * Local Best Response (LBR, Lisý & Bowling 2017) Exploitability Benchmark.
 *
 * Measures a lower bound on full-agent exploitability (blueprint + optional real-time
 * SubgameSolver + tactical guard pipeline) in milli-big-blinds per hand (`mbb/hand`)
 * against an adaptive 1-step Bayesian opponent that maintains an exact 1326-combo posterior.
 */

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

use super::super::compact::CompactStrategy;
use super::super::strategy::find_strategy_or_fallback_source;
use super::deal_cards_prefix;
use crate::{
    cfr::{
        GuardSet, GuardTuning, OpponentTracker, PFHU_ALL_IN, PfHuActionMapRequest, PolicyRequest,
        PreflopHuLine, PreflopHuModel, ShortStackRequest, StrategyLookupIndex, StrategySource,
        SubgameContext, SubgameRequest, SubgameSolver,
        abstraction::{postflop_equity_bucket, preflop_bucket},
        fallback::{
            FallbackRequest, get_holdem_fallback_strategy,
            lookup_strategy_hierarchical_owned_with_stack,
        },
        subgame::{NUM_HOLE_COMBOS, combo_index},
    },
    game::{
        config::{
            BIG_BLIND, BIG_BLIND_F64, CALL_CHECK, DEFAULT_SUBGAME_ITERATIONS, HOLDEM_NUM_ACTIONS,
            NUM_COMMUNITY_CARDS, NUM_HOLE_CARDS, NUM_PLAYERS, ROUND_FLOP, ROUND_PREFLOP,
            ROUND_RIVER, ROUND_TURN, SMALL_BLIND, STACK_SIZE, SUBGAME_FLOP_TRIGGER_POT,
        },
        holdem::{ALL_52_CARDS, Card, FOLD as H_FOLD, TexasHoldemGame, evaluate_7cards},
    },
    sim::SimStats,
};

const CARDS_PER_DEAL: usize = NUM_PLAYERS * NUM_HOLE_CARDS + NUM_COMMUNITY_CARDS;
const NUM_POSTFLOP_EXTENDED_BUCKETS: usize = 112;
const NUM_PREFLOP_BUCKETS: usize = 169;

/** Configuration for the Local Best Response (`LBR`) exploitability lower-bound evaluator. */
#[derive(Debug, Clone, Copy)]
pub struct LbrConfig<'a> {
    pub strategy_path: &'a str,
    pub deals: u64,
    pub mc_rollouts: usize,
    pub enable_subgame_search: bool,
    pub exploit_factor: f64,
    pub stack_size: i32,
    pub seed: Option<u64>,
    pub disabled_guards: GuardSet,
    pub guard_tuning: GuardTuning,
    pub subgame_iterations: usize,
    pub subgame_flop_trigger_pot: i32,
    pub preflop_hu_path: Option<&'a str>,
    pub disable_preflop_hu: bool,
    pub quiet: bool,
}

impl Default for LbrConfig<'_> {
    fn default() -> Self {
        Self {
            strategy_path: "",
            deals: 200,
            mc_rollouts: 48,
            enable_subgame_search: false,
            exploit_factor: 0.70,
            stack_size: STACK_SIZE,
            seed: Some(2026),
            disabled_guards: GuardSet::EMPTY,
            guard_tuning: GuardTuning::default(),
            subgame_iterations: DEFAULT_SUBGAME_ITERATIONS,
            subgame_flop_trigger_pot: SUBGAME_FLOP_TRIGGER_POT,
            preflop_hu_path: None,
            disable_preflop_hu: false,
            quiet: false,
        }
    }
}

/** Exploitability lower bound and breakdown produced by [`run_holdem_lbr_benchmark`]. */
#[derive(Debug, Clone, Copy, Default)]
pub struct LbrResult {
    pub total_deals: u64,
    pub total_hands: u64,
    pub exploitability_mbb: f64,
    pub se_mbb: f64,
    pub exploitability_bb100: f64,
    pub ci_95_mbb: (f64, f64),
    pub lbr_sb_mbb: f64,
    pub lbr_bb_mbb: f64,
    pub per_street_ev_chips: [f64; 4],
}

#[derive(Clone, Copy)]
struct ComboEntry {
    c0: Card,
    c1: Card,
    mask: u64,
    idx: usize,
}

#[inline(always)]
fn card_bit(c: Card) -> u64 {
    1u64 << ((c.suit as u32) * 13 + (c.rank as u32))
}

fn build_combo_table() -> [ComboEntry; NUM_HOLE_COMBOS] {
    let mut table = [ComboEntry {
        c0: ALL_52_CARDS[0],
        c1: ALL_52_CARDS[1],
        mask: 0,
        idx: 0,
    }; NUM_HOLE_COMBOS];
    let mut k = 0usize;
    for (i, &c0) in ALL_52_CARDS.iter().enumerate() {
        for &c1 in &ALL_52_CARDS[(i + 1)..] {
            let idx = combo_index(c0, c1);
            table[k] = ComboEntry {
                c0,
                c1,
                mask: card_bit(c0) | card_bit(c1),
                idx,
            };
            k += 1;
        }
    }
    table
}

struct LbrContext<'a, S: StrategySource + ?Sized> {
    combos: &'a [ComboEntry; NUM_HOLE_COMBOS],
    cfg: &'a LbrConfig<'a>,
    strategy: Option<&'a S>,
    strategy_index: Option<&'a StrategyLookupIndex>,
    solver: Option<&'a SubgameSolver>,
    preflop_hu: Option<&'a PreflopHuModel>,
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
            if let Some(arr) = lookup_strategy_hierarchical_owned_with_stack(
                |k| strat.lookup_key(k),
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

    fn play_single_lbr_hand(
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

fn compute_win_prob(
    game: &TexasHoldemGame,
    lbr_player: usize,
    combos: &[ComboEntry; NUM_HOLE_COMBOS],
    weights: &[f64; NUM_HOLE_COMBOS],
    mc_rollouts: usize,
    rng: &mut SmallRng,
) -> f64 {
    let lbr_hole = game.hole[lbr_player];
    let mut blocked = card_bit(lbr_hole[0]) | card_bit(lbr_hole[1]);
    for &bc in &game.board {
        blocked |= card_bit(bc);
    }

    if game.round == ROUND_RIVER && game.board.len() >= 5 {
        let hero_score = evaluate_7cards(&lbr_hole, &game.board[..5]);
        let mut win_w = 0.0f64;
        let mut total_w = 0.0f64;
        for c in combos {
            let w = weights[c.idx];
            if w <= 0.0 || (c.mask & blocked) != 0 {
                continue;
            }
            let opp_score = evaluate_7cards(&[c.c0, c.c1], &game.board[..5]);
            total_w += w;
            match hero_score.cmp(&opp_score) {
                std::cmp::Ordering::Greater => win_w += w,
                std::cmp::Ordering::Equal => win_w += 0.5 * w,
                std::cmp::Ordering::Less => {}
            }
        }
        return if total_w > 1e-12 {
            (win_w / total_w).clamp(0.0, 1.0)
        } else {
            0.5
        };
    }

    let mut active_indices = Vec::with_capacity(256);
    let mut cdf = Vec::with_capacity(256);
    let mut total_w = 0.0f64;
    for (pos, c) in combos.iter().enumerate() {
        let w = weights[c.idx];
        if w > 0.0 && (c.mask & blocked) == 0 {
            total_w += w;
            active_indices.push(pos);
            cdf.push(total_w);
        }
    }
    if active_indices.is_empty() || total_w <= 1e-12 {
        return 0.5;
    }

    let need_board = 5usize.saturating_sub(game.board.len());
    let mut rem_cards = [ALL_52_CARDS[0]; 52];
    let mut rem_len = 0usize;
    for &c in &ALL_52_CARDS {
        if (card_bit(c) & blocked) == 0 {
            rem_cards[rem_len] = c;
            rem_len += 1;
        }
    }
    if rem_len < need_board + 2 {
        return 0.5;
    }

    let mut board_5 = [ALL_52_CARDS[0]; 5];
    let cur_b_len = game.board.len().min(5);
    board_5[..cur_b_len].copy_from_slice(&game.board[..cur_b_len]);

    let trials = mc_rollouts.max(16);
    let mut win_sum = 0.0f64;
    for _ in 0..trials {
        let r = rng.random::<f64>() * total_w;
        let pick_pos = cdf
            .partition_point(|&v| v < r)
            .min(active_indices.len() - 1);
        let opp_c = combos[active_indices[pick_pos]];
        let opp_hole = [opp_c.c0, opp_c.c1];

        let mut filled = 0usize;
        let mut attempts = 0usize;
        while filled < need_board && attempts < 64 {
            attempts += 1;
            let card = rem_cards[rng.random_range(0..rem_len)];
            let dup_hole = card == opp_hole[0] || card == opp_hole[1];
            let dup_board = board_5[cur_b_len..cur_b_len + filled].contains(&card);
            if !dup_hole && !dup_board {
                board_5[cur_b_len + filled] = card;
                filled += 1;
            }
        }
        if filled < need_board {
            win_sum += 0.5;
            continue;
        }
        let hero_score = evaluate_7cards(&lbr_hole, &board_5);
        let opp_score = evaluate_7cards(&opp_hole, &board_5);
        match hero_score.cmp(&opp_score) {
            std::cmp::Ordering::Greater => win_sum += 1.0,
            std::cmp::Ordering::Equal => win_sum += 0.5,
            std::cmp::Ordering::Less => {}
        }
    }
    (win_sum / trials as f64).clamp(0.0, 1.0)
}

/** Runs parallel deterministic Local Best Response exploitability evaluation from disk strategy path. */
pub fn run_holdem_lbr_benchmark(cfg: &LbrConfig<'_>) -> LbrResult {
    let loaded = CompactStrategy::load_any_if_exists(cfg.strategy_path);
    let strategy = loaded.as_ref().map(|(s, _)| s);
    let strategy_index = loaded.as_ref().map(|(_, idx)| idx);
    run_holdem_lbr_benchmark_preloaded(cfg, strategy, strategy_index)
}

/** Runs parallel deterministic Local Best Response exploitability evaluation with a preloaded model. */
pub fn run_holdem_lbr_benchmark_preloaded<S: StrategySource>(
    cfg: &LbrConfig<'_>,
    strategy: Option<&S>,
    strategy_index: Option<&StrategyLookupIndex>,
) -> LbrResult {
    let deals = cfg.deals.max(1);
    let stack_size = cfg.stack_size.max(BIG_BLIND * 2);
    let base_seed = cfg.seed.unwrap_or(2026);
    let combos = build_combo_table();
    let solver = cfg.enable_subgame_search.then(|| {
        SubgameSolver::new(cfg.subgame_iterations)
            .with_stack_size(stack_size)
            .with_threads(1)
    });
    let preflop_hu = if cfg.disable_preflop_hu {
        None
    } else if let Some(p) = cfg.preflop_hu_path {
        PreflopHuModel::load_if_exists(p)
    } else {
        PreflopHuModel::load_default()
    };

    let ctx = LbrContext {
        combos: &combos,
        cfg,
        strategy,
        strategy_index,
        solver: solver.as_ref(),
        preflop_hu: preflop_hu.as_ref(),
    };

    let deal_outcomes: Vec<(f64, f64, [f64; 4])> = (0..deals)
        .into_par_iter()
        .map(|deal_idx| {
            let mut rng = SmallRng::seed_from_u64(
                base_seed.wrapping_add((deal_idx + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let deck = deal_cards_prefix(&mut rng, CARDS_PER_DEAL);
            let hole_a = [deck[0], deck[1]];
            let hole_b = [deck[2], deck[3]];
            let runout = &deck[4..CARDS_PER_DEAL];

            let mut street_ev = [0.0f64; 4];
            let g0 = TexasHoldemGame::new_dealt_with_stack(hole_a, hole_b, runout, stack_size);
            let (lbr_as_bb, st0) = ctx.play_single_lbr_hand(g0, 0, &mut rng);
            street_ev[st0] += lbr_as_bb;

            let g1 = TexasHoldemGame::new_dealt_with_stack(hole_a, hole_b, runout, stack_size);
            let (lbr_as_sb, st1) = ctx.play_single_lbr_hand(g1, 1, &mut rng);
            street_ev[st1] += lbr_as_sb;
            (lbr_as_bb, lbr_as_sb, street_ev)
        })
        .collect();

    let mut dup_stats = SimStats::default();
    let mut sb_stats = SimStats::default();
    let mut bb_stats = SimStats::default();
    let mut street_ev_sum = [0.0f64; 4];
    for (lbr_bb, lbr_sb, st_ev) in deal_outcomes {
        dup_stats.record((lbr_bb + lbr_sb) * 0.5);
        bb_stats.record(lbr_bb);
        sb_stats.record(lbr_sb);
        for (dst, &s) in street_ev_sum.iter_mut().zip(st_ev.iter()) {
            *dst += s;
        }
    }

    let exploitability_bb100 = dup_stats.bb_per_100(BIG_BLIND_F64);
    let se_bb100 = dup_stats.se_bb_per_100(BIG_BLIND_F64);
    let exploitability_mbb = exploitability_bb100 * 10.0;
    let se_mbb = se_bb100 * 10.0;
    let ci_95_mbb = (
        exploitability_mbb - 1.96 * se_mbb,
        exploitability_mbb + 1.96 * se_mbb,
    );
    let lbr_sb_mbb = sb_stats.bb_per_100(BIG_BLIND_F64) * 10.0;
    let lbr_bb_mbb = bb_stats.bb_per_100(BIG_BLIND_F64) * 10.0;
    let total_hands = deals * 2;
    let mut per_street_ev_chips = [0.0f64; 4];
    for (dst, &s) in per_street_ev_chips.iter_mut().zip(street_ev_sum.iter()) {
        *dst = s / total_hands as f64;
    }

    if !cfg.quiet {
        let mode_label = if cfg.enable_subgame_search {
            "Enabled"
        } else {
            "Blueprint+Guards"
        };
        let rollouts = cfg.mc_rollouts;
        let (ci_lo, ci_hi) = ci_95_mbb;
        let (pf_ev, f_ev, t_ev, r_ev) = (
            per_street_ev_chips[0],
            per_street_ev_chips[1],
            per_street_ev_chips[2],
            per_street_ev_chips[3],
        );
        println!("============================================================");
        println!("   🎯  Local Best Response (LBR) Exploitability Bound       ");
        println!("============================================================");
        println!("Deals / Hands       : {deals} duplicate deals ({total_hands} hands)");
        println!("Subgame Search      : {mode_label} | MC Rollouts: {rollouts}");
        if let Some(ref pf_hu) = preflop_hu {
            println!(
                "HU Preflop CFR      : Active ({} infosets, stacks={:?})",
                pf_hu.len(),
                pf_hu.stacks_bb()
            );
        } else {
            println!("HU Preflop CFR      : Disabled (Blueprint + Guards)");
        }
        println!(
            "LBR Exploitability  : {exploitability_mbb:+.1} mbb/hand (±{se_mbb:.1}) [{exploitability_bb100:+.2} bb/100]"
        );
        println!("95% Confidence Int. : [{ci_lo:+.1}, {ci_hi:+.1}] mbb/hand");
        println!("Positional LBR Gain : SB {lbr_sb_mbb:+.1} mbb/h | BB {lbr_bb_mbb:+.1} mbb/h");
        println!(
            "Street Attribution  : PF {pf_ev:+.2} | F {f_ev:+.2} | T {t_ev:+.2} | R {r_ev:+.2} chips/hand"
        );
        println!("============================================================\n");
    }

    LbrResult {
        total_deals: deals,
        total_hands,
        exploitability_mbb,
        se_mbb,
        exploitability_bb100,
        ci_95_mbb,
        lbr_sb_mbb,
        lbr_bb_mbb,
        per_street_ev_chips,
    }
}
