/*!
 * Real-Time Subgame Search (Subgame Solving) for Texas Hold'em.
 * Solves depth-limited subgame online at Turn/River nodes during live play.
 */

pub use super::diagnostics::SubgameExploitabilityReport;
use std::collections::HashMap;

use super::{
    exact_common::{ExactSolveParams, ExactSolveResult},
    flop::solve_exact_flop,
    reach::{OpponentReachDistribution, SolvedStreetPosterior},
    river::solve_exact_river,
    root::{
        build_reach_ranges, build_root_legal_actions, build_subgame_decks, compute_opp_prior_bias,
        extract_hist_rounds, finalize_root_strategy, lookup_blueprint_root,
    },
    sampled::{SubgameRunParams, compute_root_hash, compute_subgame_seed},
    turn::solve_exact_turn,
};
use crate::{
    cfr::{InfosetNode, StrategySource, abstraction::HistoryActions, fallback::RefStrategyMap},
    game::{
        config::{
            BIG_BLIND, CALL_CHECK, DEFAULT_SUBGAME_ITERATIONS, HOLDEM_NUM_ACTIONS,
            NUM_COMMUNITY_CARDS, NUM_PREFLOP_BUCKETS, NUM_ROUNDS, ROUND_FLOP, ROUND_RIVER,
            ROUND_TURN, STACK_SIZE, SUBGAME_BET_PRESSURE, SUBGAME_POT_LG, SUBGAME_POT_MD,
            SUBGAME_POT_SM, SUBGAME_POT_XS,
        },
        holdem::{Card, RoundHistory},
    },
};

pub(super) struct SubgameIterContext<'a> {
    pub(super) hole: &'a [Card; 2],
    pub(super) board: &'a [Card],
    pub(super) round: u8,
    pub(super) hist_rounds: &'a [RoundHistory; NUM_ROUNDS],
    pub(super) contributions: [i32; 2],
    pub(super) raises_this_round: u8,
    pub(super) my_player: usize,
    pub(super) stack_size: i32,
    pub(super) board_only_deck: &'a [Card],
    pub(super) reach_dist: &'a OpponentReachDistribution,
    pub(super) hero_reach_opt: Option<&'a OpponentReachDistribution>,
}

pub(super) struct PreparedSubgameState {
    pub(super) board_only_deck: Vec<Card>,
    pub(super) reach_dist: OpponentReachDistribution,
    pub(super) hero_reach: OpponentReachDistribution,
    pub(super) prior_opp_cfv: Option<super::reach::CachedStreetCfv>,
    pub(super) hist_rounds: [RoundHistory; NUM_ROUNDS],
    pub(super) blueprint_root_opt: Option<[f64; HOLDEM_NUM_ACTIONS]>,
    pub(super) eff_stack: i32,
    pub(super) effective_iterations: usize,
    pub(super) effective_max_depth: u8,
    pub(super) opp_prior_bias: Option<(f64, f64)>,
    pub(super) to_call: i32,
    pub(super) pot: i32,
    pub(super) legal_buf: [u8; HOLDEM_NUM_ACTIONS],
    pub(super) legal_len: usize,
}

impl PreparedSubgameState {
    pub(super) fn iter_ctx<'a>(&'a self, req: &'a SubgameRequest<'a>) -> SubgameIterContext<'a> {
        SubgameIterContext {
            hole: &req.hole,
            board: req.board,
            round: req.round,
            hist_rounds: &self.hist_rounds,
            contributions: req.contributions,
            raises_this_round: req.raises_this_round,
            my_player: req.my_player,
            stack_size: self.eff_stack,
            board_only_deck: &self.board_only_deck,
            reach_dist: &self.reach_dist,
            hero_reach_opt: Some(&self.hero_reach),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SubgameSolver {
    pub num_iterations: usize,
    pub adaptive: bool,
    pub threads: usize,
    pub max_depth_streets: u8,
    pub stack_size: i32,
    pub safe_gadget: bool,
    pub max_solve_ms: Option<u64>,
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
    /** Optional root-level Restricted Nash Response mixture weight `p` in `[0.0, 0.85]`. */
    pub rnr_confidence: Option<f64>,
}

impl OppStreetProfile {
    /** Returns `true` when any observed posterior deviates from its GTO prior by at least `0.03`. */
    pub fn has_significant_deviation(self) -> bool {
        let deviates =
            |opt: Option<f64>, prior: f64| opt.is_some_and(|v| (v - prior).abs() >= 0.03);
        deviates(self.flop_fold_to_cbet, 0.42)
            || deviates(self.turn_fold_to_barrel, 0.40)
            || deviates(self.river_fold_to_bet, 0.38)
            || deviates(self.postflop_raise_rate, 0.22)
            || deviates(self.overbet_freq, 0.12)
            || deviates(self.overbet_value_rate, 0.55)
            || deviates(self.small_bet_bluff_rate, 0.25)
    }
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
    pub last_solved_posterior: Option<SolvedStreetPosterior>,
}

impl SubgameContext {
    pub fn new() -> Self {
        SubgameContext {
            nodes: HashMap::with_capacity_and_hasher(512, BuildIdentityHasher),
            last_opp_reach: None,
            last_hero_reach: None,
            last_solved_posterior: None,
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
        self.last_solved_posterior = None;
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
    pub opp_preflop_priors: Option<[f64; NUM_PREFLOP_BUCKETS]>,
    pub hero_preflop_priors: Option<[f64; NUM_PREFLOP_BUCKETS]>,
    pub icm_bubble_factor: Option<f64>,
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
            opp_preflop_priors: None,
            hero_preflop_priors: None,
            icm_bubble_factor: None,
        }
    }
}

impl SubgameRequest<'_> {
    /** Populates opponent reach priors and street profile fields from an `OpponentTracker`. */
    pub fn with_tracker(mut self, tracker: &crate::cfr::OpponentTracker) -> Self {
        let (opp_vpip, opp_pfr) = tracker.observed_subgame_vpip_pfr();
        self.opp_vpip = opp_vpip;
        self.opp_pfr = opp_pfr;
        self.opp_aggression = tracker.subgame_bluff_multiplier();
        self.opp_profile = tracker.subgame_street_profile();
        self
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
            safe_gadget: true,
            max_solve_ms: None,
        }
    }

    pub fn with_max_solve_ms(mut self, max_solve_ms: Option<u64>) -> Self {
        self.max_solve_ms = max_solve_ms;
        self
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

    pub fn with_safe_gadget(mut self, safe_gadget: bool) -> Self {
        self.safe_gadget = safe_gadget;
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

    pub(super) fn compute_effective_max_depth(&self, req: &SubgameRequest<'_>) -> u8 {
        let root_pot = req.contributions[0] + req.contributions[1];
        if req.round == ROUND_FLOP && root_pot < BIG_BLIND * 8 {
            self.max_depth_streets.min(1)
        } else {
            self.max_depth_streets
        }
    }

    pub(super) fn prepare_subgame_state<H: HistoryActions + ?Sized, S: StrategySource + ?Sized>(
        &self,
        req: &SubgameRequest<'_>,
        history: &H,
        strategy_source: Option<&S>,
        ctx: &SubgameContext,
    ) -> Option<PreparedSubgameState> {
        let (remaining_deck, board_only_deck) = build_subgame_decks(req.hole, req.board);
        if remaining_deck.len() < 2 {
            return None;
        }

        let effective_iterations = self.compute_budget(req.round, req.contributions, req.my_player);
        let eff_stack_bb = self.stack_size / BIG_BLIND.max(1);
        let (reach_dist, hero_reach) = build_reach_ranges(
            req,
            history,
            strategy_source,
            &board_only_deck,
            ctx,
            eff_stack_bb,
        );
        let blueprint_root_opt = lookup_blueprint_root(
            strategy_source,
            req.hole,
            req.board,
            req.round,
            history,
            eff_stack_bb,
        );
        let hist_rounds = extract_hist_rounds(history);
        let eff_stack = self
            .stack_size
            .max(req.contributions[0])
            .max(req.contributions[1]);
        let (to_call, pot, legal_buf, legal_len) = build_root_legal_actions(
            req.contributions,
            req.my_player,
            req.round,
            eff_stack,
            req.raises_this_round,
        );
        let opp_cfv_req = super::reach::ReachRequest {
            remaining_deck: &board_only_deck,
            board: req.board,
            round: req.round,
            target_player: Some(1 - req.my_player),
            active_player: Some(req.my_player),
            ..Default::default()
        };
        let prior_opp_cfv = ctx
            .last_solved_posterior
            .as_ref()
            .and_then(|p| p.project_opp_cfv_for_next_street(&opp_cfv_req, history, pot, eff_stack));

        Some(PreparedSubgameState {
            board_only_deck,
            reach_dist,
            hero_reach,
            prior_opp_cfv,
            hist_rounds,
            blueprint_root_opt,
            eff_stack,
            effective_iterations,
            effective_max_depth: self.compute_effective_max_depth(req),
            opp_prior_bias: compute_opp_prior_bias(req.opp_vpip, req.opp_pfr),
            to_call,
            pot,
            legal_buf,
            legal_len,
        })
    }

    /** Solves subgame rooted at the given request state into a fixed action array without allocating. */
    pub fn solve_arr<H: HistoryActions + ?Sized>(
        &self,
        req: &SubgameRequest<'_>,
        history: &H,
        ctx: Option<&mut SubgameContext>,
    ) -> [f64; HOLDEM_NUM_ACTIONS] {
        self.solve_with_source_arr::<H, RefStrategyMap<'_, Vec<f64>>>(req, history, None, ctx)
    }

    /** Solves subgame rooted at the given request state without an external strategy table. */
    pub fn solve<H: HistoryActions + ?Sized>(
        &self,
        req: &SubgameRequest<'_>,
        history: &H,
        ctx: Option<&mut SubgameContext>,
    ) -> Vec<f64> {
        self.solve_arr(req, history, ctx).to_vec()
    }

    /** Solves subgame with optional blueprint-informed reach ranges from any `StrategySource`. */
    pub fn solve_with_source_arr<H: HistoryActions + ?Sized, S: StrategySource + ?Sized>(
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
        let deadline = self
            .max_solve_ms
            .map(|ms| std::time::Instant::now() + std::time::Duration::from_millis(ms));

        let Some(prepared) = self.prepare_subgame_state(req, history, strategy_source, ctx) else {
            let mut uniform = [0.0; HOLDEM_NUM_ACTIONS];
            uniform[CALL_CHECK as usize] = 1.0;
            return uniform;
        };
        cache_reach_ranges(ctx, req, history, &prepared);

        let iter_ctx = prepared.iter_ctx(req);
        if let Some(exact) = try_solve_exact(self, req, &prepared, false, deadline) {
            if exact.solved_posterior.is_some() {
                ctx.last_solved_posterior = exact.solved_posterior;
            }
            return finalize_root_strategy(
                Some(exact.root_strategy),
                prepared.blueprint_root_opt.as_ref(),
                &iter_ctx,
                prepared.to_call,
                prepared.pot,
                &exact.root_legal[..exact.root_legal_len],
                true,
            );
        }

        let seed = compute_subgame_seed(req.hole, req.board, req.round, req.contributions);
        let available_threads =
            std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let run_params = SubgameRunParams {
            root_hash: compute_root_hash(req, history),
            opp_prior_bias: prepared.opp_prior_bias,
            opp_profile: req.opp_profile,
            effective_iterations: prepared.effective_iterations,
            effective_max_depth: prepared.effective_max_depth,
            eff_threads: self.threads.min(available_threads),
            seed,
        };

        let solved_strategy = self.run_cfr_iterations(
            &iter_ctx,
            &run_params,
            prepared.blueprint_root_opt.as_ref(),
            ctx,
        );

        finalize_root_strategy(
            solved_strategy,
            prepared.blueprint_root_opt.as_ref(),
            &iter_ctx,
            prepared.to_call,
            prepared.pot,
            &prepared.legal_buf[..prepared.legal_len],
            false,
        )
    }

    /** Solves subgame with optional blueprint-informed reach ranges and `AsRef<[f64]>` strategy table. */
    pub fn solve_with_strategy<H: HistoryActions + ?Sized, V: AsRef<[f64]> + Sync>(
        &self,
        req: &SubgameRequest<'_>,
        history: &H,
        strategy_map: Option<&HashMap<String, V>>,
        ctx: Option<&mut SubgameContext>,
    ) -> Vec<f64> {
        self.solve_with_strategy_arr(req, history, strategy_map, ctx)
            .to_vec()
    }

    /** Solves subgame with optional blueprint-informed reach ranges into a fixed stack array. */
    pub fn solve_with_strategy_arr<H: HistoryActions + ?Sized, V: AsRef<[f64]> + Sync>(
        &self,
        req: &SubgameRequest<'_>,
        history: &H,
        strategy_map: Option<&HashMap<String, V>>,
        ctx: Option<&mut SubgameContext>,
    ) -> [f64; HOLDEM_NUM_ACTIONS] {
        let adapted = strategy_map.map(RefStrategyMap);
        self.solve_with_source_arr(req, history, adapted.as_ref(), ctx)
    }
}

pub(super) fn cache_reach_ranges<H: HistoryActions + ?Sized>(
    ctx: &mut SubgameContext,
    req: &SubgameRequest<'_>,
    history: &H,
    prepared: &PreparedSubgameState,
) {
    let cur_round_act_len = history
        .actions_in_round((req.round.saturating_sub(1)) as usize)
        .len();
    ctx.last_opp_reach = Some(prepared.reach_dist.to_cached_reach_at_action(
        req.round,
        1 - req.my_player,
        req.board,
        cur_round_act_len,
    ));
    ctx.last_hero_reach = Some(prepared.hero_reach.to_cached_reach_at_action(
        req.round,
        req.my_player,
        req.board,
        cur_round_act_len,
    ));
}

pub(super) fn is_exact_street_eligible(req: &SubgameRequest<'_>) -> bool {
    (req.round == ROUND_RIVER && req.board.len() == NUM_COMMUNITY_CARDS)
        || (req.round == ROUND_TURN && req.board.len() == 4)
        || (req.round == ROUND_FLOP && req.board.len() == 3)
}

pub(super) fn try_solve_exact(
    solver: &SubgameSolver,
    req: &SubgameRequest<'_>,
    prepared: &PreparedSubgameState,
    compute_root_evs: bool,
    deadline: Option<std::time::Instant>,
) -> Option<ExactSolveResult> {
    let available_threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let params = ExactSolveParams {
        opp_prior_bias: prepared.opp_prior_bias,
        opp_profile: req.opp_profile,
        blueprint_root_opt: prepared.blueprint_root_opt.as_ref(),
        effective_max_depth: prepared.effective_max_depth,
        effective_iterations: prepared.effective_iterations,
        threads: solver.threads.min(available_threads),
        safe_gadget: solver.safe_gadget,
        compute_root_evs,
        prior_opp_cfv: prepared.prior_opp_cfv.as_ref(),
        icm_bf: req.icm_bubble_factor.unwrap_or(1.0).clamp(1.0, 4.0),
        deadline,
    };
    let iter_ctx = prepared.iter_ctx(req);
    if req.round == ROUND_RIVER && req.board.len() == NUM_COMMUNITY_CARDS {
        solve_exact_river(&iter_ctx, &params)
    } else if req.round == ROUND_TURN && req.board.len() == 4 {
        solve_exact_turn(&iter_ctx, &params)
    } else if req.round == ROUND_FLOP && req.board.len() == 3 {
        solve_exact_flop(&iter_ctx, &params)
    } else {
        None
    }
}
