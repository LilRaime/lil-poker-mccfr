/*!
 * Subgame Convergence and Local Counterfactual Best-Response Diagnostics.
 */

use super::root::finalize_root_strategy;
use super::sampled::{build_iteration_state, compute_root_hash, compute_subgame_seed};
use super::solver::{
    SubgameContext, SubgameRequest, SubgameSolver, cache_reach_ranges, is_exact_street_eligible,
    try_solve_exact,
};
use super::traversal::{ReadOnlySubgameStore, TraversalCtx, filter_subgame_legal_actions_buf};
use crate::{
    cfr::{StrategySource, abstraction::HistoryActions},
    game::config::{BIG_BLIND, HOLDEM_NUM_ACTIONS, ROUND_TURN},
};
use rand::SeedableRng;
use rand::rngs::SmallRng;

/** Diagnostic report measuring root convergence and local counterfactual best-response gap. */
#[derive(Debug, Clone, Copy, Default)]
pub struct SubgameExploitabilityReport {
    pub root_ev_chips: f64,
    pub best_response_ev_chips: f64,
    pub root_regret_bb: f64,
    pub root_probs: [f64; HOLDEM_NUM_ACTIONS],
    pub root_action_evs: [f64; HOLDEM_NUM_ACTIONS],
    pub root_legal: [u8; HOLDEM_NUM_ACTIONS],
    pub root_legal_len: usize,
    pub iterations: usize,
    pub solve_ms: f64,
}

fn build_convergence_report(
    action_evs: &[f64; HOLDEM_NUM_ACTIONS],
    root_probs: &[f64; HOLDEM_NUM_ACTIONS],
    legal: &[u8],
    iterations: usize,
    solve_ms: f64,
) -> SubgameExploitabilityReport {
    let mut best_response_ev_chips = f64::NEG_INFINITY;
    let mut prob_sum = 0.0f64;
    let mut root_legal = [0u8; HOLDEM_NUM_ACTIONS];
    let root_legal_len = legal.len().min(HOLDEM_NUM_ACTIONS);
    root_legal[..root_legal_len].copy_from_slice(&legal[..root_legal_len]);
    for &a in legal {
        let ev = action_evs[a as usize];
        if ev > best_response_ev_chips {
            best_response_ev_chips = ev;
        }
        prob_sum += root_probs[a as usize].max(0.0);
    }
    let mut root_ev_chips = 0.0f64;
    for &a in legal {
        let ev = action_evs[a as usize];
        let w = if prob_sum > 1e-12 {
            root_probs[a as usize].max(0.0) / prob_sum
        } else {
            1.0 / legal.len().max(1) as f64
        };
        root_ev_chips += w * ev;
    }
    let root_regret_bb =
        (best_response_ev_chips - root_ev_chips).max(0.0) / BIG_BLIND.max(1) as f64;
    SubgameExploitabilityReport {
        root_ev_chips,
        best_response_ev_chips,
        root_regret_bb,
        root_probs: *root_probs,
        root_action_evs: *action_evs,
        root_legal,
        root_legal_len,
        iterations,
        solve_ms,
    }
}

impl SubgameSolver {
    /** Evaluates empirical counterfactual best-response gap at the subgame root after solving. */
    pub fn evaluate_root_convergence<H: HistoryActions + ?Sized, S: StrategySource + ?Sized>(
        &self,
        req: &SubgameRequest<'_>,
        history: &H,
        strategy_source: Option<&S>,
        ctx: Option<&mut SubgameContext>,
    ) -> SubgameExploitabilityReport {
        const EVAL_SAMPLES: usize = 512;

        let mut local_ctx;
        let ctx_ref = match ctx {
            Some(c) => c,
            None => {
                local_ctx = SubgameContext::new();
                &mut local_ctx
            }
        };

        let saved_opp_reach = ctx_ref.last_opp_reach.clone();
        let saved_hero_reach = ctx_ref.last_hero_reach.clone();
        let saved_posterior = ctx_ref.last_solved_posterior.clone();
        let effective_iterations = self.compute_budget(req.round, req.contributions, req.my_player);

        if is_exact_street_eligible(req) {
            let solve_start = std::time::Instant::now();
            ctx_ref.clear();
            let Some(prepared) = self.prepare_subgame_state(req, history, strategy_source, ctx_ref)
            else {
                return SubgameExploitabilityReport {
                    iterations: effective_iterations,
                    solve_ms: solve_start.elapsed().as_secs_f64() * 1_000.0,
                    ..Default::default()
                };
            };
            cache_reach_ranges(ctx_ref, req, history, &prepared);
            if let Some(exact) = try_solve_exact(self, req, &prepared, true) {
                if exact.solved_posterior.is_some() {
                    ctx_ref.last_solved_posterior = exact.solved_posterior;
                }
                let iter_ctx = prepared.iter_ctx(req);
                let legal = &exact.root_legal[..exact.root_legal_len];
                let root_probs = finalize_root_strategy(
                    Some(exact.root_strategy),
                    prepared.blueprint_root_opt.as_ref(),
                    &iter_ctx,
                    prepared.to_call,
                    prepared.pot,
                    legal,
                    true,
                );
                let solve_ms = solve_start.elapsed().as_secs_f64() * 1_000.0;
                return build_convergence_report(
                    &exact.root_action_evs,
                    &root_probs,
                    legal,
                    prepared.effective_iterations,
                    solve_ms,
                );
            }
            /* Restore prior reach state before falling back to generic path */
            ctx_ref.last_opp_reach = saved_opp_reach.clone();
            ctx_ref.last_hero_reach = saved_hero_reach.clone();
            ctx_ref.last_solved_posterior = saved_posterior.clone();
        }

        let solve_start = std::time::Instant::now();
        let root_probs = self.solve_with_source_arr(req, history, strategy_source, Some(ctx_ref));
        let solve_ms = solve_start.elapsed().as_secs_f64() * 1_000.0;

        let eval_ctx_reach = SubgameContext {
            last_opp_reach: saved_opp_reach,
            last_hero_reach: saved_hero_reach,
            last_solved_posterior: saved_posterior,
            ..SubgameContext::new()
        };
        let Some(prepared) =
            self.prepare_subgame_state(req, history, strategy_source, &eval_ctx_reach)
        else {
            return SubgameExploitabilityReport {
                iterations: effective_iterations,
                solve_ms,
                ..Default::default()
            };
        };

        let root_hash = compute_root_hash(req, history);
        let seed = compute_subgame_seed(req.hole, req.board, req.round, req.contributions);
        let iter_ctx = prepared.iter_ctx(req);
        let mut ro_store = ReadOnlySubgameStore::Local(&ctx_ref.nodes);

        let mut action_ev_sum = [0.0f64; HOLDEM_NUM_ACTIONS];
        let mut eval_rng = SmallRng::seed_from_u64(seed ^ 0xA5A5_5A5A_1234_5678);
        let need_river_buckets = req.round >= ROUND_TURN || prepared.effective_max_depth >= 2;
        let (sample_game0, _, _) =
            build_iteration_state(&iter_ctx, false, need_river_buckets, &mut eval_rng);
        let mut legal_buf = [0u8; HOLDEM_NUM_ACTIONS];
        let legal_len =
            filter_subgame_legal_actions_buf(&sample_game0, req.my_player, &mut legal_buf);
        let legal = &legal_buf[..legal_len];
        if legal.is_empty() {
            return SubgameExploitabilityReport {
                iterations: effective_iterations,
                solve_ms,
                ..Default::default()
            };
        }

        let mut eval_rng = SmallRng::seed_from_u64(seed ^ 0xA5A5_5A5A_1234_5678);
        for _ in 0..EVAL_SAMPLES {
            let (game, precomputed_buckets, precomputed_ext_river) =
                build_iteration_state(&iter_ctx, false, need_river_buckets, &mut eval_rng);
            let eval_ctx = TraversalCtx {
                start_round: req.round,
                effective_max_depth: prepared.effective_max_depth,
                root_hash,
                my_player: req.my_player,
                opp_prior_bias: prepared.opp_prior_bias,
                opp_profile: req.opp_profile,
                updating_player: req.my_player,
                weight: 0.0,
                precomputed_buckets,
                precomputed_ext_river,
            };
            for &a in legal {
                let next_game = game.apply_action(a);
                action_ev_sum[a as usize] +=
                    self.cfr_traverse(&next_game, &eval_ctx, &mut ro_store, &mut eval_rng);
            }
        }

        let mut avg_action_evs = [0.0f64; HOLDEM_NUM_ACTIONS];
        for &a in legal {
            avg_action_evs[a as usize] = action_ev_sum[a as usize] / EVAL_SAMPLES as f64;
        }
        build_convergence_report(
            &avg_action_evs,
            &root_probs,
            legal,
            prepared.effective_iterations,
            solve_ms,
        )
    }
}
