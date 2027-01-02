/*!
 * Sampled Depth-Limited CFR+ Fallback Solver, Iteration State Builder, and Seed Utilities.
 */

use std::collections::HashMap;

use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rayon::prelude::*;

use super::{
    root::make_warm_root,
    solver::{
        BuildIdentityHasher, OppStreetProfile, SubgameContext, SubgameIterContext, SubgameNodeMap,
        SubgameRequest, SubgameSolver,
    },
    traversal::{SubgameNodeStore, TraversalCtx},
};
use crate::{
    cfr::{
        InfosetNode,
        abstraction::{
            HistoryActions, hash_holdem_infoset_key, hash_holdem_infoset_key_with_bucket,
            postflop_equity_bucket, postflop_equity_bucket_with_score, postflop_extended_bucket,
            postflop_extended_bucket_from_base,
        },
    },
    game::{
        config::{
            HOLDEM_NUM_ACTIONS, NUM_CARDS_DECK, NUM_COMMUNITY_CARDS, ROUND_FLOP, ROUND_RIVER,
            ROUND_TURN,
        },
        holdem::{ALL_52_CARDS, Board, Card, DeckRemaining, TexasHoldemGame, evaluate_7cards},
    },
};

pub(super) struct SubgameRunParams {
    pub(super) root_hash: u64,
    pub(super) opp_prior_bias: Option<(f64, f64)>,
    pub(super) opp_profile: Option<OppStreetProfile>,
    pub(super) effective_iterations: usize,
    pub(super) effective_max_depth: u8,
    pub(super) eff_threads: usize,
    pub(super) seed: u64,
}

/** Sample one iteration's hole cards, board runout, and precomputed street buckets.
 * - On Hero's update (`sample_hero_from_range == false`): 50% exact `*ctx.hole` for dense root
 *   convergence, 50% Bayesian `hero_reach`.
 * - On Opponent's update (`sample_hero_from_range == true`): ALWAYS sample from `hero_reach`
 *   so Opponent never learns a clairvoyant best response to Hero's exact private cards! */
pub(super) fn build_iteration_state(
    ctx: &SubgameIterContext<'_>,
    sample_hero_from_range: bool,
    need_river_buckets: bool,
    rng: &mut SmallRng,
) -> (TexasHoldemGame, [[u8; 2]; 3], [u8; 2]) {
    let mut opp_hole = ctx.reach_dist.sample(rng);
    let hero_hole = if sample_hero_from_range {
        if let Some(hr) = ctx.hero_reach_opt {
            let mut chosen = *ctx.hole;
            for _ in 0..8 {
                let cand = hr.sample(rng);
                if !cand.contains(&opp_hole[0]) && !cand.contains(&opp_hole[1]) {
                    chosen = cand;
                    break;
                }
            }
            chosen
        } else {
            *ctx.hole
        }
    } else {
        if opp_hole.contains(&ctx.hole[0]) || opp_hole.contains(&ctx.hole[1]) {
            let mut resolved = false;
            for _ in 0..8 {
                let cand = ctx.reach_dist.sample(rng);
                if !cand.contains(&ctx.hole[0]) && !cand.contains(&ctx.hole[1]) {
                    opp_hole = cand;
                    resolved = true;
                    break;
                }
            }
            if !resolved
                && let Some(&cand) = ctx.reach_dist.combos.iter().find(|c| {
                    !c.contains(&ctx.hole[0])
                        && !c.contains(&ctx.hole[1])
                        && !ctx.board.contains(&c[0])
                        && !ctx.board.contains(&c[1])
                })
            {
                opp_hole = cand;
            }
        }
        *ctx.hole
    };

    let (p0_hole, p1_hole) = if ctx.my_player == 0 {
        (hero_hole, opp_hole)
    } else {
        (opp_hole, hero_hole)
    };

    let num_board_missing = NUM_COMMUNITY_CARDS.saturating_sub(ctx.board.len());
    let mut full_board_5 = [ALL_52_CARDS[0]; NUM_COMMUNITY_CARDS];
    for (i, &c) in ctx.board.iter().take(NUM_COMMUNITY_CARDS).enumerate() {
        full_board_5[i] = c;
    }

    let deck_remaining = if num_board_missing > 0 {
        let mut deck_rem_cards = [ALL_52_CARDS[0]; NUM_CARDS_DECK];
        let mut rem_count = 0;
        for &c in ctx.board_only_deck {
            if c != opp_hole[0] && c != opp_hole[1] && c != hero_hole[0] && c != hero_hole[1] {
                deck_rem_cards[rem_count] = c;
                rem_count += 1;
            }
        }
        let deal_count = num_board_missing.min(rem_count);
        for i in 0..deal_count {
            let j = rng.random_range(i..rem_count);
            deck_rem_cards.swap(i, j);
            full_board_5[ctx.board.len() + i] = deck_rem_cards[i];
        }
        DeckRemaining::from_slice(&deck_rem_cards[..deal_count])
    } else {
        DeckRemaining::from_slice(&[])
    };

    let s0 = evaluate_7cards(&p0_hole, &full_board_5);
    let s1 = evaluate_7cards(&p1_hole, &full_board_5);
    let b_flop = if ctx.round <= ROUND_FLOP {
        [
            postflop_equity_bucket(&p0_hole, &full_board_5[..3]) as u8,
            postflop_equity_bucket(&p1_hole, &full_board_5[..3]) as u8,
        ]
    } else {
        [0, 0]
    };
    let b_turn = if ctx.round <= ROUND_TURN {
        [
            postflop_equity_bucket(&p0_hole, &full_board_5[..4]) as u8,
            postflop_equity_bucket(&p1_hole, &full_board_5[..4]) as u8,
        ]
    } else {
        [0, 0]
    };
    let (b_river, precomputed_ext_river) = if need_river_buckets {
        let r0 = postflop_equity_bucket_with_score(&p0_hole, &full_board_5[..5], s0);
        let r1 = postflop_equity_bucket_with_score(&p1_hole, &full_board_5[..5], s1);
        (
            [r0 as u8, r1 as u8],
            [
                postflop_extended_bucket_from_base(r0, &p0_hole, &full_board_5[..5], s0) as u8,
                postflop_extended_bucket_from_base(r1, &p1_hole, &full_board_5[..5], s1) as u8,
            ],
        )
    } else {
        ([0, 0], [0, 0])
    };
    let precomputed_buckets = [b_flop, b_turn, b_river];

    let showdown_outcome = s0.cmp(&s1) as i8;
    let is_wet_flop = full_board_5[0].suit == full_board_5[1].suit
        || full_board_5[1].suit == full_board_5[2].suit
        || full_board_5[0].suit == full_board_5[2].suit;

    let game = TexasHoldemGame {
        hole: [p0_hole, p1_hole],
        board: Board::from_slice(ctx.board),
        deck_remaining,
        history: *ctx.hist_rounds,
        contributions: ctx.contributions,
        current_player: ctx.my_player,
        round: ctx.round,
        raises_this_round: ctx.raises_this_round,
        stack_size: ctx.stack_size,
        terminal: false,
        returns: [0.0, 0.0],
        showdown_outcome,
        is_wet_flop,
    };

    (game, precomputed_buckets, precomputed_ext_river)
}

impl SubgameSolver {
    fn run_worker_iterations<S: SubgameNodeStore>(
        &self,
        iter_ctx: &SubgameIterContext<'_>,
        params: &SubgameRunParams,
        num_iters: usize,
        player_offset: usize,
        mut store: S,
        rng: &mut SmallRng,
    ) {
        let need_river_buckets = iter_ctx.round >= ROUND_TURN || params.effective_max_depth >= 2;
        let burn_in = if num_iters >= 20 { num_iters / 5 } else { 0 };
        for iter_idx in 0..num_iters {
            let updating_player = (iter_idx + player_offset) % 2;
            let sample_hero_from_range =
                updating_player != iter_ctx.my_player || ((iter_idx / 2) % 2) == 1;
            let (game, precomputed_buckets, precomputed_ext_river) =
                build_iteration_state(iter_ctx, sample_hero_from_range, need_river_buckets, rng);
            let weight = if iter_idx >= burn_in {
                (iter_idx - burn_in + 1) as f64
            } else {
                0.0
            };

            let traversal_ctx = TraversalCtx {
                start_round: iter_ctx.round,
                effective_max_depth: params.effective_max_depth,
                root_hash: params.root_hash,
                my_player: iter_ctx.my_player,
                opp_prior_bias: params.opp_prior_bias,
                opp_profile: params.opp_profile,
                updating_player,
                weight,
                precomputed_buckets,
                precomputed_ext_river,
            };
            self.cfr_traverse(&game, &traversal_ctx, &mut store, rng);
        }
    }

    pub(super) fn run_cfr_iterations(
        &self,
        iter_ctx: &SubgameIterContext<'_>,
        params: &SubgameRunParams,
        blueprint_root_opt: Option<&[f64; HOLDEM_NUM_ACTIONS]>,
        ctx: &mut SubgameContext,
    ) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        /* Run local CFR+ iterations:
         * - When updating Opponent: always sample Hero from hero_reach (no hole-card leak!).
         * - When updating Hero: alternate exact *hole (dense root convergence) and hero_reach. */
        if params.eff_threads > 1 && params.effective_iterations >= 600 {
            let num_threads = params.eff_threads.min(8);
            let iters_per_thread = params.effective_iterations.div_ceil(num_threads);
            let worker_maps: Vec<SubgameNodeMap> = (0..num_threads)
                .into_par_iter()
                .map(|t_id| {
                    let t_seed = params
                        .seed
                        .wrapping_add((t_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                        .wrapping_add(0x517c_c1b7_2722_0a95);
                    let mut t_rng = SmallRng::seed_from_u64(t_seed);
                    let mut local_nodes =
                        HashMap::with_capacity_and_hasher(256, BuildIdentityHasher);
                    if t_id == 0
                        && let Some(bp_probs) = blueprint_root_opt
                    {
                        local_nodes.insert(params.root_hash, make_warm_root(bp_probs));
                    }
                    self.run_worker_iterations(
                        iter_ctx,
                        params,
                        iters_per_thread,
                        t_id,
                        &mut local_nodes,
                        &mut t_rng,
                    );
                    local_nodes
                })
                .collect();

            for map in worker_maps {
                for (hash, node) in map {
                    if let Some(existing) = ctx.nodes.get(&hash) {
                        existing.merge_from(&node);
                    } else {
                        ctx.nodes.insert(hash, node);
                    }
                }
            }

            ctx.nodes
                .get(&params.root_hash)
                .map(InfosetNode::get_average_strategy_arr)
        } else {
            let mut rng = SmallRng::seed_from_u64(params.seed);
            if let Some(bp_probs) = blueprint_root_opt {
                ctx.nodes.insert(params.root_hash, make_warm_root(bp_probs));
            }
            self.run_worker_iterations(
                iter_ctx,
                params,
                params.effective_iterations,
                0,
                &mut ctx.nodes,
                &mut rng,
            );
            ctx.nodes
                .get(&params.root_hash)
                .map(InfosetNode::get_average_strategy_arr)
        }
    }
}

pub(super) fn compute_root_hash<H: HistoryActions + ?Sized>(
    req: &SubgameRequest<'_>,
    history: &H,
) -> u64 {
    if req.round == ROUND_RIVER {
        let root_ext = postflop_extended_bucket(&req.hole, req.board) as u8;
        hash_holdem_infoset_key_with_bucket(&req.hole, root_ext, req.round, history)
    } else {
        hash_holdem_infoset_key(&req.hole, req.board, req.round, history)
    }
}

pub(super) fn compute_subgame_seed(
    hole: [Card; 2],
    board: &[Card],
    round: u8,
    contributions: [i32; 2],
) -> u64 {
    /* High-entropy board- and chip-sensitive PRNG seed */
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for c in hole {
        seed = seed
            .wrapping_mul(31)
            .wrapping_add(((c.rank as u64) << 3) | (c.suit as u64));
    }
    for &c in board {
        seed = seed
            .wrapping_mul(37)
            .wrapping_add(((c.rank as u64) << 3) | (c.suit as u64));
    }
    seed ^= (contributions[0] as u64).wrapping_shl(16) ^ (contributions[1] as u64);
    seed ^ (round as u64).wrapping_shl(32)
}
