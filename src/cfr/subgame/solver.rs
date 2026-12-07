/*!
 * Real-Time Subgame Search (Subgame Solving) for Texas Hold'em.
 * Solves depth-limited subgame online at Turn/River nodes during live play.
 */

use super::flop::solve_exact_flop;
use super::reach::OpponentReachDistribution;
use super::river::solve_exact_river;
use super::root::{
    build_reach_ranges, build_root_legal_actions, build_subgame_decks, compute_opp_prior_bias,
    extract_hist_rounds, finalize_root_strategy, lookup_blueprint_root, make_warm_root,
};
use super::traversal::{
    ReadOnlySubgameStore, SubgameNodeStore, TraversalCtx, filter_subgame_legal_actions_buf,
};
use super::turn::solve_exact_turn;
use crate::{
    cfr::{
        InfosetNode, StrategySource,
        abstraction::{
            hash_holdem_infoset_key, hash_holdem_infoset_key_with_bucket, postflop_equity_bucket,
            postflop_equity_bucket_with_score, postflop_extended_bucket,
            postflop_extended_bucket_from_base,
        },
        fallback::RefStrategyMap,
    },
    game::{
        config::{
            BIG_BLIND, CALL_CHECK, DEFAULT_SUBGAME_ITERATIONS, HOLDEM_NUM_ACTIONS, NUM_CARDS_DECK,
            NUM_COMMUNITY_CARDS, NUM_ROUNDS, ROUND_FLOP, ROUND_RIVER, ROUND_TURN, STACK_SIZE,
            SUBGAME_BET_PRESSURE, SUBGAME_POT_LG, SUBGAME_POT_MD, SUBGAME_POT_SM, SUBGAME_POT_XS,
        },
        holdem::{ALL_52_CARDS, Card, TexasHoldemGame},
    },
};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use std::collections::HashMap;

pub(super) struct SubgameIterContext<'a> {
    pub(super) hole: &'a [Card; 2],
    pub(super) board: &'a [Card],
    pub(super) round: u8,
    pub(super) hist_rounds: &'a [crate::game::holdem::RoundHistory; NUM_ROUNDS],
    pub(super) contributions: [i32; 2],
    pub(super) raises_this_round: u8,
    pub(super) my_player: usize,
    pub(super) stack_size: i32,
    pub(super) board_only_deck: &'a [Card],
    pub(super) reach_dist: &'a OpponentReachDistribution,
    pub(super) hero_reach_opt: Option<&'a OpponentReachDistribution>,
}

/** Sample one iteration's hole cards, board runout, and precomputed street buckets.
 * - On Hero's update (`sample_hero_from_range == false`): 50% exact `*ctx.hole` for dense root
 *   convergence, 50% Bayesian `hero_reach`.
 * - On Opponent's update (`sample_hero_from_range == true`): ALWAYS sample from `hero_reach`
 *   so Opponent never learns a clairvoyant best response to Hero's exact private cards! */
fn build_iteration_state(
    ctx: &SubgameIterContext<'_>,
    sample_hero_from_range: bool,
    need_river_buckets: bool,
    rng: &mut SmallRng,
) -> (TexasHoldemGame, [[u8; 2]; 3], [u8; 2]) {
    let opp_hole = ctx.reach_dist.sample(rng);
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
        crate::game::holdem::DeckRemaining::from_slice(&deck_rem_cards[..deal_count])
    } else {
        crate::game::holdem::DeckRemaining::from_slice(&[])
    };

    let s0 = crate::game::holdem::evaluate_7cards(&p0_hole, &full_board_5);
    let s1 = crate::game::holdem::evaluate_7cards(&p1_hole, &full_board_5);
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
        board: crate::game::holdem::Board::from_slice(ctx.board),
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

#[derive(Debug, Clone, Copy)]
pub struct SubgameSolver {
    pub num_iterations: usize,
    pub adaptive: bool,
    pub threads: usize,
    pub max_depth_streets: u8,
    pub stack_size: i32,
}

/** Street-level opponent behavioral frequencies for fine-grained `SubgameSolver` node-locking. */
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OppStreetProfile {
    pub flop_fold_to_cbet: Option<f64>,
    pub turn_fold_to_barrel: Option<f64>,
    pub river_fold_to_bet: Option<f64>,
    pub postflop_raise_rate: Option<f64>,
    pub overbet_freq: Option<f64>,
    pub overbet_value_rate: Option<f64>,
    pub small_bet_bluff_rate: Option<f64>,
}

/** Zero-overhead hasher for pre-hashed 64-bit FNV-1a infoset keys. */
#[derive(Default)]
pub struct IdentityHasher(u64);

impl std::hash::Hasher for IdentityHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x100_0000_01b3) ^ (b as u64);
        }
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

/** BuildHasher producing `IdentityHasher` for pre-hashed `u64` node maps. */
#[derive(Default, Clone, Copy)]
pub struct BuildIdentityHasher;

impl std::hash::BuildHasher for BuildIdentityHasher {
    type Hasher = IdentityHasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        IdentityHasher(0)
    }
}

/** Single-threaded subgame node table keyed by pre-hashed 64-bit FNV-1a infoset keys. */
pub type SubgameNodeMap = HashMap<u64, InfosetNode, BuildIdentityHasher>;

/** Reusable context holding allocated `InfosetNode` maps and cross-street posterior ranges. */
#[derive(Default)]
pub struct SubgameContext {
    pub nodes: SubgameNodeMap,
    pub last_opp_reach: Option<super::reach::CachedStreetReach>,
    pub last_hero_reach: Option<super::reach::CachedStreetReach>,
}

impl SubgameContext {
    pub fn new() -> Self {
        SubgameContext {
            nodes: HashMap::with_capacity_and_hasher(512, BuildIdentityHasher),
            last_opp_reach: None,
            last_hero_reach: None,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    /** Clears both node table and cached posterior ranges when transitioning to a new hand. */
    #[inline]
    pub fn reset_hand(&mut self) {
        self.clear();
        self.last_opp_reach = None;
        self.last_hero_reach = None;
    }
}

#[derive(Debug, Clone)]
pub struct SubgameRequest<'a> {
    pub hole: [Card; 2],
    pub board: &'a [Card],
    pub round: u8,
    pub my_player: usize,
    pub contributions: [i32; 2],
    pub raises_this_round: u8,
    pub opp_vpip: Option<f64>,
    pub opp_pfr: Option<f64>,
    pub opp_aggression: Option<f64>,
    pub opp_profile: Option<OppStreetProfile>,
}

impl Default for SubgameRequest<'_> {
    fn default() -> Self {
        Self {
            hole: [Card::default(); 2],
            board: &[],
            round: ROUND_TURN,
            my_player: 0,
            contributions: [BIG_BLIND, BIG_BLIND],
            raises_this_round: 0,
            opp_vpip: None,
            opp_pfr: None,
            opp_aggression: None,
            opp_profile: None,
        }
    }
}

impl Default for SubgameSolver {
    fn default() -> Self {
        Self::new(DEFAULT_SUBGAME_ITERATIONS)
    }
}

impl SubgameSolver {
    pub fn new(num_iterations: usize) -> Self {
        let default_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .min(4);
        SubgameSolver {
            num_iterations,
            adaptive: true,
            threads: default_threads,
            max_depth_streets: 2,
            stack_size: STACK_SIZE,
        }
    }

    pub fn with_stack_size(mut self, stack_size: i32) -> Self {
        self.stack_size = stack_size.max(BIG_BLIND * 2);
        self
    }

    pub fn with_adaptive(mut self, adaptive: bool) -> Self {
        self.adaptive = adaptive;
        self
    }

    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    pub fn with_max_depth_streets(mut self, max_depth_streets: u8) -> Self {
        self.max_depth_streets = max_depth_streets.max(1);
        self
    }

    /** Computes dynamic iteration budget based on pot size, street, and bet pressure */
    pub fn compute_budget(&self, round: u8, contributions: [i32; 2], my_player: usize) -> usize {
        if !self.adaptive {
            return self.num_iterations;
        }

        let pot = contributions[0] + contributions[1];
        let opp = 1 - my_player;
        let to_call = (contributions[opp] - contributions[my_player]).max(0);

        let mut mult = 1.0f64;

        /* Pot scaling: big pots require higher precision to avoid costly mistakes */
        if pot >= SUBGAME_POT_LG {
            mult *= 2.2;
        } else if pot >= SUBGAME_POT_MD {
            mult *= 1.6;
        } else if pot >= SUBGAME_POT_SM {
            mult *= 1.25;
        } else if pot <= SUBGAME_POT_XS {
            mult *= 0.55;
        }

        /* Street scaling: River has zero chance nodes -> can solve to high precision */
        if round >= ROUND_RIVER {
            mult *= 1.35;
        } else if round == ROUND_TURN {
            mult *= 1.1;
        } else if round == ROUND_FLOP && pot < BIG_BLIND * 8 && to_call == 0 {
            /* Fast SRP flop subgames (4..8 BB): keep live latency compact with depth-1 continuation */
            mult *= 0.90;
        }

        /* Bet pressure scaling: facing large bets or all-in requires deeper branch exploration */
        if to_call >= SUBGAME_BET_PRESSURE {
            mult *= 1.25;
        }

        let dynamic_iters = (self.num_iterations as f64 * mult).round() as usize;
        let min_bound = (self.num_iterations / 3).max(100).min(self.num_iterations);
        let max_bound = (self.num_iterations * 3).max(6000);
        dynamic_iters.clamp(min_bound, max_bound)
    }

    /** Solves subgame rooted at the given request state into a fixed action array without allocating. */
    pub fn solve_arr<H: crate::cfr::abstraction::HistoryActions + ?Sized>(
        &self,
        req: &SubgameRequest<'_>,
        history: &H,
        ctx: Option<&mut SubgameContext>,
    ) -> [f64; HOLDEM_NUM_ACTIONS] {
        self.solve_with_source_arr::<H, RefStrategyMap<'_, Vec<f64>>>(req, history, None, ctx)
    }

    /** Solves subgame rooted at the given request state without an external strategy table. */
    pub fn solve<H: crate::cfr::abstraction::HistoryActions + ?Sized>(
        &self,
        req: &SubgameRequest<'_>,
        history: &H,
        ctx: Option<&mut SubgameContext>,
    ) -> Vec<f64> {
        self.solve_arr(req, history, ctx).to_vec()
    }

    /** Solves subgame with optional blueprint-informed reach ranges from any `StrategySource`. */
    pub fn solve_with_source_arr<
        H: crate::cfr::abstraction::HistoryActions + ?Sized,
        S: StrategySource + ?Sized,
    >(
        &self,
        req: &SubgameRequest<'_>,
        history: &H,
        strategy_source: Option<&S>,
        ctx: Option<&mut SubgameContext>,
    ) -> [f64; HOLDEM_NUM_ACTIONS] {
        let mut local_ctx;
        let ctx = match ctx {
            Some(c) => c,
            None => {
                local_ctx = SubgameContext::new();
                &mut local_ctx
            }
        };
        ctx.clear();

        let seed = compute_subgame_seed(req.hole, req.board, req.round, req.contributions);
        let mut rng = SmallRng::seed_from_u64(seed);

        let (remaining_deck, board_only_deck) = build_subgame_decks(req.hole, req.board);
        if remaining_deck.len() < 2 {
            let mut uniform = [0.0; HOLDEM_NUM_ACTIONS];
            uniform[CALL_CHECK as usize] = 1.0;
            return uniform;
        }

        let effective_iterations = self.compute_budget(req.round, req.contributions, req.my_player);
        let (reach_dist, hero_reach) = build_reach_ranges(
            req,
            history,
            strategy_source,
            &remaining_deck,
            &board_only_deck,
            ctx,
        );
        let cur_round_act_len = history
            .actions_in_round((req.round.saturating_sub(1)) as usize)
            .len();
        ctx.last_opp_reach = Some(reach_dist.to_cached_reach_at_action(
            req.round,
            1 - req.my_player,
            req.board,
            cur_round_act_len,
        ));
        ctx.last_hero_reach = Some(hero_reach.to_cached_reach_at_action(
            req.round,
            req.my_player,
            req.board,
            cur_round_act_len,
        ));

        let root_hash = if req.round == ROUND_RIVER {
            let root_ext = postflop_extended_bucket(&req.hole, req.board) as u8;
            hash_holdem_infoset_key_with_bucket(&req.hole, root_ext, req.round, history)
        } else {
            hash_holdem_infoset_key(&req.hole, req.board, req.round, history)
        };
        let eff_stack_bb = self.stack_size / BIG_BLIND.max(1);
        let blueprint_root_opt = lookup_blueprint_root(
            strategy_source,
            req.hole,
            req.board,
            req.round,
            history,
            eff_stack_bb,
        );

        let hist_rounds = extract_hist_rounds(history);
        let available_threads =
            std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let eff_stack = self
            .stack_size
            .max(req.contributions[0])
            .max(req.contributions[1]);
        let iter_ctx = SubgameIterContext {
            hole: &req.hole,
            board: req.board,
            round: req.round,
            hist_rounds: &hist_rounds,
            contributions: req.contributions,
            raises_this_round: req.raises_this_round,
            my_player: req.my_player,
            stack_size: eff_stack,
            board_only_deck: &board_only_deck,
            reach_dist: &reach_dist,
            hero_reach_opt: Some(&hero_reach),
        };
        let root_pot = req.contributions[0] + req.contributions[1];
        let effective_max_depth = if req.round == ROUND_FLOP && root_pot < BIG_BLIND * 8 {
            self.max_depth_streets.min(1)
        } else {
            self.max_depth_streets
        };
        let run_params = SubgameRunParams {
            root_hash,
            opp_prior_bias: compute_opp_prior_bias(req.opp_vpip, req.opp_pfr),
            opp_profile: req.opp_profile,
            effective_iterations,
            effective_max_depth,
            eff_threads: self.threads.min(available_threads),
            seed,
        };
        let (to_call, pot, legal_buf, legal_len) = build_root_legal_actions(
            req.contributions,
            req.my_player,
            req.round,
            eff_stack,
            req.raises_this_round,
        );
        if req.round == ROUND_RIVER
            && req.board.len() == NUM_COMMUNITY_CARDS
            && let Some(exact) = solve_exact_river(
                &iter_ctx,
                run_params.opp_prior_bias,
                run_params.opp_profile,
                blueprint_root_opt.as_ref(),
                effective_iterations,
                false,
            )
        {
            return finalize_root_strategy(
                Some(exact.root_strategy),
                blueprint_root_opt.as_ref(),
                &iter_ctx,
                to_call,
                pot,
                &exact.root_legal[..exact.root_legal_len],
                true,
            );
        }
        if req.round == ROUND_TURN
            && req.board.len() == 4
            && let Some(exact_turn) = solve_exact_turn(
                &iter_ctx,
                run_params.opp_prior_bias,
                run_params.opp_profile,
                blueprint_root_opt.as_ref(),
                effective_max_depth,
                effective_iterations,
                false,
            )
        {
            return finalize_root_strategy(
                Some(exact_turn.root_strategy),
                blueprint_root_opt.as_ref(),
                &iter_ctx,
                to_call,
                pot,
                &exact_turn.root_legal[..exact_turn.root_legal_len],
                true,
            );
        }
        if req.round == ROUND_FLOP
            && req.board.len() == 3
            && let Some(exact_flop) = solve_exact_flop(
                &iter_ctx,
                run_params.opp_prior_bias,
                run_params.opp_profile,
                blueprint_root_opt.as_ref(),
                effective_max_depth,
                effective_iterations,
                false,
            )
        {
            return finalize_root_strategy(
                Some(exact_flop.root_strategy),
                blueprint_root_opt.as_ref(),
                &iter_ctx,
                to_call,
                pot,
                &exact_flop.root_legal[..exact_flop.root_legal_len],
                true,
            );
        }

        let solved_strategy = self.run_cfr_iterations(
            &iter_ctx,
            &run_params,
            blueprint_root_opt.as_ref(),
            ctx,
            &mut rng,
        );

        finalize_root_strategy(
            solved_strategy,
            blueprint_root_opt.as_ref(),
            &iter_ctx,
            to_call,
            pot,
            &legal_buf[..legal_len],
            false,
        )
    }

    /** Solves subgame with optional blueprint-informed reach ranges into a fixed stack array. */
    pub fn solve_with_strategy_arr<
        H: crate::cfr::abstraction::HistoryActions + ?Sized,
        V: AsRef<[f64]> + Sync,
    >(
        &self,
        req: &SubgameRequest<'_>,
        history: &H,
        strategy_map: Option<&HashMap<String, V>>,
        ctx: Option<&mut SubgameContext>,
    ) -> [f64; HOLDEM_NUM_ACTIONS] {
        let adapted = strategy_map.map(RefStrategyMap);
        self.solve_with_source_arr(req, history, adapted.as_ref(), ctx)
    }

    /** Solves subgame with optional blueprint-informed reach ranges and `AsRef<[f64]>` strategy table. */
    pub fn solve_with_strategy<
        H: crate::cfr::abstraction::HistoryActions + ?Sized,
        V: AsRef<[f64]> + Sync,
    >(
        &self,
        req: &SubgameRequest<'_>,
        history: &H,
        strategy_map: Option<&HashMap<String, V>>,
        ctx: Option<&mut SubgameContext>,
    ) -> Vec<f64> {
        self.solve_with_strategy_arr(req, history, strategy_map, ctx)
            .to_vec()
    }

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

    fn run_cfr_iterations(
        &self,
        iter_ctx: &SubgameIterContext<'_>,
        params: &SubgameRunParams,
        blueprint_root_opt: Option<&[f64; HOLDEM_NUM_ACTIONS]>,
        ctx: &mut SubgameContext,
        rng: &mut SmallRng,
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
                .map(super::super::node::InfosetNode::get_average_strategy_arr)
        } else {
            if let Some(bp_probs) = blueprint_root_opt {
                ctx.nodes.insert(params.root_hash, make_warm_root(bp_probs));
            }
            self.run_worker_iterations(
                iter_ctx,
                params,
                params.effective_iterations,
                0,
                &mut ctx.nodes,
                rng,
            );
            ctx.nodes
                .get(&params.root_hash)
                .map(super::super::node::InfosetNode::get_average_strategy_arr)
        }
    }

    /** Evaluates empirical counterfactual best-response gap at the subgame root after solving. */
    pub fn evaluate_root_convergence<
        H: crate::cfr::abstraction::HistoryActions + ?Sized,
        S: StrategySource + ?Sized,
    >(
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
        let effective_iterations = self.compute_budget(req.round, req.contributions, req.my_player);
        let eff_stack = self
            .stack_size
            .max(req.contributions[0])
            .max(req.contributions[1]);
        let (to_call, pot, _legal_buf, _legal_len) = build_root_legal_actions(
            req.contributions,
            req.my_player,
            req.round,
            eff_stack,
            req.raises_this_round,
        );
        let hist_rounds = extract_hist_rounds(history);
        let opp_prior_bias = compute_opp_prior_bias(req.opp_vpip, req.opp_pfr);

        let root_pot = req.contributions[0] + req.contributions[1];
        let effective_max_depth = if req.round == ROUND_FLOP && root_pot < BIG_BLIND * 8 {
            self.max_depth_streets.min(1)
        } else {
            self.max_depth_streets
        };
        let is_exact_eligible = (req.round == ROUND_RIVER
            && req.board.len() == NUM_COMMUNITY_CARDS)
            || (req.round == ROUND_TURN && req.board.len() == 4)
            || (req.round == ROUND_FLOP && req.board.len() == 3);
        if is_exact_eligible {
            let solve_start = std::time::Instant::now();
            ctx_ref.clear();
            let (remaining_deck, board_only_deck) = build_subgame_decks(req.hole, req.board);
            if remaining_deck.len() < 2 {
                return SubgameExploitabilityReport {
                    iterations: effective_iterations,
                    solve_ms: solve_start.elapsed().as_secs_f64() * 1_000.0,
                    ..Default::default()
                };
            }
            let (reach_dist, hero_reach) = build_reach_ranges(
                req,
                history,
                strategy_source,
                &remaining_deck,
                &board_only_deck,
                ctx_ref,
            );
            let cur_round_act_len = history
                .actions_in_round((req.round.saturating_sub(1)) as usize)
                .len();
            ctx_ref.last_opp_reach = Some(reach_dist.to_cached_reach_at_action(
                req.round,
                1 - req.my_player,
                req.board,
                cur_round_act_len,
            ));
            ctx_ref.last_hero_reach = Some(hero_reach.to_cached_reach_at_action(
                req.round,
                req.my_player,
                req.board,
                cur_round_act_len,
            ));
            let eff_stack_bb = self.stack_size / BIG_BLIND.max(1);
            let blueprint_root_opt = lookup_blueprint_root(
                strategy_source,
                req.hole,
                req.board,
                req.round,
                history,
                eff_stack_bb,
            );
            let iter_ctx = SubgameIterContext {
                hole: &req.hole,
                board: req.board,
                round: req.round,
                hist_rounds: &hist_rounds,
                contributions: req.contributions,
                raises_this_round: req.raises_this_round,
                my_player: req.my_player,
                stack_size: eff_stack,
                board_only_deck: &board_only_deck,
                reach_dist: &reach_dist,
                hero_reach_opt: Some(&hero_reach),
            };
            let exact_res = if req.round == ROUND_RIVER {
                solve_exact_river(
                    &iter_ctx,
                    opp_prior_bias,
                    req.opp_profile,
                    blueprint_root_opt.as_ref(),
                    effective_iterations,
                    true,
                )
            } else if req.round == ROUND_TURN {
                solve_exact_turn(
                    &iter_ctx,
                    opp_prior_bias,
                    req.opp_profile,
                    blueprint_root_opt.as_ref(),
                    effective_max_depth,
                    effective_iterations,
                    true,
                )
            } else {
                solve_exact_flop(
                    &iter_ctx,
                    opp_prior_bias,
                    req.opp_profile,
                    blueprint_root_opt.as_ref(),
                    effective_max_depth,
                    effective_iterations,
                    true,
                )
            };
            if let Some(exact) = exact_res {
                let legal = &exact.root_legal[..exact.root_legal_len];
                let root_probs = finalize_root_strategy(
                    Some(exact.root_strategy),
                    blueprint_root_opt.as_ref(),
                    &iter_ctx,
                    to_call,
                    pot,
                    legal,
                    true,
                );
                let solve_ms = solve_start.elapsed().as_secs_f64() * 1_000.0;
                return build_exact_convergence_report(
                    &exact.root_action_evs,
                    &root_probs,
                    legal,
                    effective_iterations,
                    solve_ms,
                );
            }
            /* Restore prior reach state before falling back to generic path */
            ctx_ref.last_opp_reach = saved_opp_reach.clone();
            ctx_ref.last_hero_reach = saved_hero_reach.clone();
        }

        let solve_start = std::time::Instant::now();
        let root_probs = self.solve_with_source_arr(req, history, strategy_source, Some(ctx_ref));
        let solve_ms = solve_start.elapsed().as_secs_f64() * 1_000.0;

        let (remaining_deck, board_only_deck) = build_subgame_decks(req.hole, req.board);
        if remaining_deck.len() < 2 {
            return SubgameExploitabilityReport {
                iterations: effective_iterations,
                solve_ms,
                ..Default::default()
            };
        }

        let eval_ctx_reach = SubgameContext {
            last_opp_reach: saved_opp_reach,
            last_hero_reach: saved_hero_reach,
            ..SubgameContext::new()
        };
        let (reach_dist, hero_reach) = build_reach_ranges(
            req,
            history,
            strategy_source,
            &remaining_deck,
            &board_only_deck,
            &eval_ctx_reach,
        );

        let root_hash = if req.round == ROUND_RIVER {
            let root_ext = postflop_extended_bucket(&req.hole, req.board) as u8;
            hash_holdem_infoset_key_with_bucket(&req.hole, root_ext, req.round, history)
        } else {
            hash_holdem_infoset_key(&req.hole, req.board, req.round, history)
        };
        let root_pot = req.contributions[0] + req.contributions[1];
        let effective_max_depth = if req.round == ROUND_FLOP && root_pot < BIG_BLIND * 8 {
            self.max_depth_streets.min(1)
        } else {
            self.max_depth_streets
        };
        let seed = compute_subgame_seed(req.hole, req.board, req.round, req.contributions);
        let iter_ctx = SubgameIterContext {
            hole: &req.hole,
            board: req.board,
            round: req.round,
            hist_rounds: &hist_rounds,
            contributions: req.contributions,
            raises_this_round: req.raises_this_round,
            my_player: req.my_player,
            stack_size: eff_stack,
            board_only_deck: &board_only_deck,
            reach_dist: &reach_dist,
            hero_reach_opt: Some(&hero_reach),
        };
        let mut ro_store = ReadOnlySubgameStore::Local(&ctx_ref.nodes);

        let mut action_ev_sum = [0.0f64; HOLDEM_NUM_ACTIONS];
        let mut eval_rng = SmallRng::seed_from_u64(seed ^ 0xA5A5_5A5A_1234_5678);
        let need_river_buckets = req.round >= ROUND_TURN || effective_max_depth >= 2;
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
                effective_max_depth,
                root_hash,
                my_player: req.my_player,
                opp_prior_bias,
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

        let mut best_response_ev_chips = f64::NEG_INFINITY;
        let mut prob_sum = 0.0f64;
        for &a in legal {
            let ev = action_ev_sum[a as usize] / EVAL_SAMPLES as f64;
            if ev > best_response_ev_chips {
                best_response_ev_chips = ev;
            }
            prob_sum += root_probs[a as usize].max(0.0);
        }

        let mut root_ev_chips = 0.0f64;
        for &a in legal {
            let ev = action_ev_sum[a as usize] / EVAL_SAMPLES as f64;
            let w = if prob_sum > 1e-12 {
                root_probs[a as usize].max(0.0) / prob_sum
            } else {
                1.0 / legal.len() as f64
            };
            root_ev_chips += w * ev;
        }
        let root_regret_bb =
            (best_response_ev_chips - root_ev_chips).max(0.0) / BIG_BLIND.max(1) as f64;

        SubgameExploitabilityReport {
            root_ev_chips,
            best_response_ev_chips,
            root_regret_bb,
            root_probs,
            iterations: effective_iterations,
            solve_ms,
        }
    }
}

/** Diagnostic report measuring root convergence and local counterfactual best-response gap. */
#[derive(Debug, Clone, Copy, Default)]
pub struct SubgameExploitabilityReport {
    pub root_ev_chips: f64,
    pub best_response_ev_chips: f64,
    pub root_regret_bb: f64,
    pub root_probs: [f64; HOLDEM_NUM_ACTIONS],
    pub iterations: usize,
    pub solve_ms: f64,
}

struct SubgameRunParams {
    root_hash: u64,
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
    effective_iterations: usize,
    effective_max_depth: u8,
    eff_threads: usize,
    seed: u64,
}

fn build_exact_convergence_report(
    action_evs: &[f64; HOLDEM_NUM_ACTIONS],
    root_probs: &[f64; HOLDEM_NUM_ACTIONS],
    legal: &[u8],
    iterations: usize,
    solve_ms: f64,
) -> SubgameExploitabilityReport {
    let mut best_response_ev_chips = f64::NEG_INFINITY;
    let mut prob_sum = 0.0f64;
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
        iterations,
        solve_ms,
    }
}

fn compute_subgame_seed(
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
