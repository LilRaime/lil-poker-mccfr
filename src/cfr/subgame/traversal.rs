/*!
 * Depth-Limited CFR+ Subgame Tree Traversal (Shared Parallel & Local Single-Thread)
 * and Fast 7-Card Showdown Leaf Rollout Evaluation.
 */

use super::leaf::{
    NUM_CONTINUATION_POLICIES, compute_leaf_policy_hash, create_leaf_policy_node,
    evaluate_policy_best_response, sample_policy_4,
};
use super::solver::{OppStreetProfile, SharedSubgameNodeMap, SubgameNodeMap, SubgameSolver};
use crate::{
    cfr::{
        InfosetNode,
        abstraction::{
            BUCKET_TOP_PAIR_MIN, BUCKET_TRIPS_MIN, BUCKET_WEAK_PAIR_MIN, fnv1a_combine,
            hash_holdem_infoset_key, hash_holdem_infoset_key_with_bucket,
        },
        fallback::{
            FallbackRequest, get_holdem_fallback_strategy, get_postflop_fallback_by_bucket,
        },
        node::MAX_ACTIONS,
    },
    game::{
        config::{
            ALL_IN, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_MIN, ROUND_FLOP, ROUND_PREFLOP,
            ROUND_RIVER, ROUND_TURN,
        },
        holdem::TexasHoldemGame,
    },
};
use rand::RngExt;
use rand::rngs::SmallRng;
use rand::seq::IndexedRandom;

/** Zero-overhead node storage abstraction over thread-local `HashMap` and parallel `DashMap`. */
pub(super) trait SubgameNodeStore {
    fn get_or_init_strategy_buf<F>(&mut self, hash: u64, init: F, out: &mut [f64; MAX_ACTIONS])
    where
        F: FnOnce() -> InfosetNode;

    fn get_or_init_leaf_strategy_buf<F>(
        &mut self,
        hash: u64,
        init: F,
        accumulate_weight: Option<f64>,
        out: &mut [f64; MAX_ACTIONS],
    ) where
        F: FnOnce() -> InfosetNode;

    fn update_regrets(&mut self, hash: u64, regrets: &[f64]);

    fn accumulate_strategy(&mut self, hash: u64, strategy: &[f64], weight: f64);
}

impl SubgameNodeStore for &SharedSubgameNodeMap {
    #[inline]
    fn get_or_init_strategy_buf<F>(&mut self, hash: u64, init: F, out: &mut [f64; MAX_ACTIONS])
    where
        F: FnOnce() -> InfosetNode,
    {
        if let Some(node) = self.get(&hash) {
            node.get_strategy_buf(out);
        } else {
            let node = self.entry(hash).or_insert_with(init);
            node.get_strategy_buf(out);
        }
    }

    #[inline]
    fn get_or_init_leaf_strategy_buf<F>(
        &mut self,
        hash: u64,
        init: F,
        accumulate_weight: Option<f64>,
        out: &mut [f64; MAX_ACTIONS],
    ) where
        F: FnOnce() -> InfosetNode,
    {
        if let Some(node) = self.get(&hash) {
            node.get_strategy_buf(out);
            if let Some(w) = accumulate_weight {
                node.accumulate_strategy(&out[..NUM_CONTINUATION_POLICIES], w);
            }
        } else {
            let node = self.entry(hash).or_insert_with(init);
            node.get_strategy_buf(out);
            if let Some(w) = accumulate_weight {
                node.accumulate_strategy(&out[..NUM_CONTINUATION_POLICIES], w);
            }
        }
    }

    #[inline]
    fn update_regrets(&mut self, hash: u64, regrets: &[f64]) {
        if let Some(node) = self.get(&hash) {
            node.update_regrets_cfr_plus(regrets);
        }
    }

    #[inline]
    fn accumulate_strategy(&mut self, hash: u64, strategy: &[f64], weight: f64) {
        if let Some(node) = self.get(&hash) {
            node.accumulate_strategy(strategy, weight);
        }
    }
}

impl SubgameNodeStore for &mut SubgameNodeMap {
    #[inline]
    fn get_or_init_strategy_buf<F>(&mut self, hash: u64, init: F, out: &mut [f64; MAX_ACTIONS])
    where
        F: FnOnce() -> InfosetNode,
    {
        let node = self.entry(hash).or_insert_with(init);
        node.get_strategy_buf(out);
    }

    #[inline]
    fn get_or_init_leaf_strategy_buf<F>(
        &mut self,
        hash: u64,
        init: F,
        accumulate_weight: Option<f64>,
        out: &mut [f64; MAX_ACTIONS],
    ) where
        F: FnOnce() -> InfosetNode,
    {
        let node = self.entry(hash).or_insert_with(init);
        node.get_strategy_buf(out);
        if let Some(w) = accumulate_weight {
            node.accumulate_strategy(&out[..NUM_CONTINUATION_POLICIES], w);
        }
    }

    #[inline]
    fn update_regrets(&mut self, hash: u64, regrets: &[f64]) {
        if let Some(node) = self.get_mut(&hash) {
            node.update_regrets_cfr_plus(regrets);
        }
    }

    #[inline]
    fn accumulate_strategy(&mut self, hash: u64, strategy: &[f64], weight: f64) {
        if let Some(node) = self.get_mut(&hash) {
            node.accumulate_strategy(strategy, weight);
        }
    }
}

/** Read-only view over a solved `SubgameContext` node store for root convergence checks. */
pub(super) enum ReadOnlySubgameStore<'a> {
    Local(&'a SubgameNodeMap),
    Shared(&'a SharedSubgameNodeMap),
}

impl ReadOnlySubgameStore<'_> {
    #[inline]
    fn lookup_avg(&self, hash: u64) -> Option<[f64; MAX_ACTIONS]> {
        match self {
            Self::Local(m) => m.get(&hash).map(InfosetNode::get_average_strategy_arr),
            Self::Shared(m) => m.get(&hash).map(|r| r.value().get_average_strategy_arr()),
        }
    }
}

impl SubgameNodeStore for ReadOnlySubgameStore<'_> {
    #[inline]
    fn get_or_init_strategy_buf<F>(&mut self, hash: u64, init: F, out: &mut [f64; MAX_ACTIONS])
    where
        F: FnOnce() -> InfosetNode,
    {
        if let Some(avg) = self.lookup_avg(hash) {
            *out = avg;
        } else {
            init().get_strategy_buf(out);
        }
    }

    #[inline]
    fn get_or_init_leaf_strategy_buf<F>(
        &mut self,
        hash: u64,
        init: F,
        _accumulate_weight: Option<f64>,
        out: &mut [f64; MAX_ACTIONS],
    ) where
        F: FnOnce() -> InfosetNode,
    {
        if let Some(avg) = self.lookup_avg(hash) {
            *out = avg;
        } else {
            init().get_strategy_buf(out);
        }
    }

    #[inline]
    fn update_regrets(&mut self, _hash: u64, _regrets: &[f64]) {}

    #[inline]
    fn accumulate_strategy(&mut self, _hash: u64, _strategy: &[f64], _weight: f64) {}
}

/** Light regret-matching prior weight for newly expanded subgame child nodes.
 * Strong enough to steer initial opponent/range play away from uniform 1/6 noise,
 * yet small enough that CFR+ chip regrets override it within a few iterations. */
pub(super) const CHILD_PRIOR_REGRET_WEIGHT: f64 = 25.0;

#[inline]
pub(super) fn compute_subgame_key_hash(
    game: &TexasHoldemGame,
    start_round: u8,
    cur_p: usize,
    precomputed_buckets: [[u8; 2]; 3],
    precomputed_ext_river: [u8; 2],
) -> u64 {
    let mut h = if game.round == ROUND_RIVER {
        let bucket = precomputed_ext_river[cur_p];
        hash_holdem_infoset_key_with_bucket(&game.hole[cur_p], bucket, game.round, &game.history)
    } else if (ROUND_FLOP..ROUND_RIVER).contains(&game.round) {
        let bucket = precomputed_buckets[(game.round - 2) as usize][cur_p];
        hash_holdem_infoset_key_with_bucket(&game.hole[cur_p], bucket, game.round, &game.history)
    } else {
        hash_holdem_infoset_key(&game.hole[cur_p], &game.board, game.round, &game.history)
    };
    /* Mix every intermediate prior street (e.g. Flop and Turn in 2-street Flop subgames)
     * so distinct lines leading into the same Turn/River never alias in the node table. */
    if game.round > start_round && (ROUND_PREFLOP..=ROUND_RIVER).contains(&start_round) {
        for s in start_round..game.round {
            h = fnv1a_combine(h, b'|');
            for &a in game.history[(s - 1) as usize].as_slice() {
                h = fnv1a_combine(h, a);
            }
        }
    }
    h
}

#[inline]
fn normalize_legal_strategy(raw: &[f64], legal: &[u8]) -> [f64; HOLDEM_NUM_ACTIONS] {
    let mut norm = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut sum = 0.0f64;
    for &a in legal {
        let idx = a as usize;
        let p = raw.get(idx).copied().unwrap_or(0.0).max(0.0);
        norm[idx] = p;
        sum += p;
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for &a in legal {
            norm[a as usize] *= inv;
        }
    } else if !legal.is_empty() {
        let u = 1.0 / legal.len() as f64;
        for &a in legal {
            norm[a as usize] = u;
        }
    }
    norm
}

#[inline]
pub(super) fn filter_subgame_legal_actions_buf(
    game: &TexasHoldemGame,
    cur_p: usize,
    buf: &mut [u8; HOLDEM_NUM_ACTIONS],
) -> usize {
    let mut len = game.legal_actions_buf(buf);
    let legal = &buf[..len];
    if legal.contains(&ALL_IN) && legal.iter().any(|&a| (RAISE_MIN..ALL_IN).contains(&a)) {
        let opp = 1 - cur_p;
        let to_call = (game.contributions[opp] - game.contributions[cur_p]).max(0);
        let pot = (game.contributions[0] + game.contributions[1]).max(1);
        let rem_stack = (game.stack_size - game.contributions[cur_p]).max(0);
        let rem_after_call = (rem_stack - to_call).max(0);
        let pot_after_call = pot + to_call;
        if rem_after_call > pot_after_call * 3
            && let Some(pos) = buf[..len].iter().position(|&a| a == ALL_IN)
        {
            buf.copy_within(pos + 1..len, pos);
            len -= 1;
        }
    }
    len
}

#[inline]
pub(super) fn compute_opponent_node_lock_multipliers(
    game: &TexasHoldemGame,
    facing_bet: bool,
    postflop_bucket: Option<usize>,
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
) -> (f64, f64) {
    let (mut fold_m, mut raise_m) = opp_prior_bias.unwrap_or((1.0, 1.0));
    if let Some(prof) = opp_profile {
        if facing_bet {
            let street_fold = match game.round {
                ROUND_FLOP => prof.flop_fold_to_cbet.map(|f| (f / 0.42).clamp(0.75, 1.55)),
                ROUND_TURN => prof
                    .turn_fold_to_barrel
                    .map(|f| (f / 0.40).clamp(0.75, 1.60)),
                ROUND_RIVER => prof.river_fold_to_bet.map(|f| (f / 0.38).clamp(0.70, 1.65)),
                _ => None,
            };
            if let Some(sf) = street_fold {
                fold_m = sf;
            }
        }
        if let Some(r_rate) = prof.postflop_raise_rate {
            let agg_m = (r_rate / 0.22).clamp(0.75, 1.30);
            raise_m = if opp_prior_bias.is_some() {
                (raise_m + agg_m) * 0.5
            } else {
                agg_m
            };
        }
        if prof.overbet_freq.is_some_and(|f| f >= 0.35) {
            raise_m = raise_m.clamp(1.15, 1.35);
        }
        if game.round == ROUND_RIVER
            && postflop_bucket.is_some_and(|b| b < BUCKET_WEAK_PAIR_MIN)
            && prof.overbet_value_rate.is_some_and(|vr| vr >= 0.75)
        {
            raise_m *= 0.65;
        }
    }
    (fold_m, raise_m)
}

#[inline]
pub(super) fn apply_opponent_node_lock_weights(
    strategy: &mut [f64; HOLDEM_NUM_ACTIONS],
    facing_bet: bool,
    postflop_bucket: Option<usize>,
    fold_m: f64,
    raise_m: f64,
    legal: &[u8],
) {
    if (fold_m - 1.0).abs() <= 1e-6 && (raise_m - 1.0).abs() <= 1e-6 {
        return;
    }

    let mut shifted_fold = false;
    if facing_bet && legal.contains(&FOLD) && legal.contains(&CALL_CHECK) {
        if fold_m > 1.10 && postflop_bucket.is_none_or(|b| b < BUCKET_TOP_PAIR_MIN) {
            let shift_frac = ((fold_m - 1.0) * 0.42).clamp(0.0, 0.38);
            let shifted = strategy[CALL_CHECK as usize] * shift_frac;
            strategy[CALL_CHECK as usize] -= shifted;
            strategy[FOLD as usize] += shifted;
            shifted_fold = true;
        } else if fold_m < 0.90 {
            let shift_frac = ((1.0 - fold_m) * 0.35).clamp(0.0, 0.28);
            let shifted = strategy[FOLD as usize] * shift_frac;
            strategy[FOLD as usize] -= shifted;
            strategy[CALL_CHECK as usize] += shifted;
            shifted_fold = true;
        }
    }
    if facing_bet && !shifted_fold {
        strategy[FOLD as usize] *= fold_m;
    }
    for r in RAISE_MIN..=ALL_IN {
        strategy[r as usize] *= raise_m;
    }
    let s: f64 = legal.iter().map(|&a| strategy[a as usize]).sum();
    if s > 1e-9 {
        let inv = 1.0 / s;
        for &a in legal {
            strategy[a as usize] *= inv;
        }
    }
}

#[inline]
fn apply_opponent_node_lock(
    strategy: &mut [f64; HOLDEM_NUM_ACTIONS],
    game: &TexasHoldemGame,
    cur_p: usize,
    ctx: &TraversalCtx,
    legal: &[u8],
) {
    if cur_p == ctx.my_player
        || cur_p == ctx.updating_player
        || (ctx.opp_prior_bias.is_none() && ctx.opp_profile.is_none())
    {
        return;
    }
    let opp = 1 - cur_p;
    let to_call = (game.contributions[opp] - game.contributions[cur_p]).max(0);
    let postflop_bucket = if (ROUND_FLOP..=ROUND_RIVER).contains(&game.round) {
        Some(ctx.precomputed_buckets[(game.round - 2) as usize][cur_p] as usize)
    } else {
        None
    };
    let (fold_m, raise_m) = compute_opponent_node_lock_multipliers(
        game,
        to_call > 0,
        postflop_bucket,
        ctx.opp_prior_bias,
        ctx.opp_profile,
    );
    apply_opponent_node_lock_weights(
        strategy,
        to_call > 0,
        postflop_bucket,
        fold_m,
        raise_m,
        legal,
    );
}

#[inline]
pub(super) fn create_prior_infoset_node(
    game: &TexasHoldemGame,
    cur_p: usize,
    ctx: &TraversalCtx,
    legal: &[u8],
) -> InfosetNode {
    let my_player = ctx.my_player;
    let opp_prior_bias = ctx.opp_prior_bias;
    let opp_profile = ctx.opp_profile;
    let precomputed_buckets = ctx.precomputed_buckets;
    let opp = 1 - cur_p;
    let to_call = (game.contributions[opp] - game.contributions[cur_p]).max(0);
    let pot = game.contributions[0] + game.contributions[1];
    let postflop_bucket = if (ROUND_FLOP..=ROUND_RIVER).contains(&game.round) {
        Some(precomputed_buckets[(game.round - 2) as usize][cur_p] as usize)
    } else {
        None
    };
    let mut prior = if let Some(bucket) = postflop_bucket {
        get_postflop_fallback_by_bucket(bucket, game.round, to_call, pot, legal)
    } else {
        get_holdem_fallback_strategy(&FallbackRequest {
            hole: game.hole[cur_p],
            board: &game.board,
            round: game.round,
            to_call,
            pot,
            legal,
            ..Default::default()
        })
    };
    /* Dampen call/raise prior weights when facing >2x pot jams with non-trips hands
     * so SubgameSolver does not hallucinate call-EV for massive overbet shoves. */
    if let Some(bucket) = postflop_bucket
        && to_call > 0
        && legal.contains(&FOLD)
        && bucket < BUCKET_TRIPS_MIN
    {
        let pre_bet_pot = (pot - to_call).max(1);
        if to_call > pre_bet_pot * 2 {
            let mut added_fold = 0.0f64;
            if legal.contains(&CALL_CHECK) {
                let old_c = prior[CALL_CHECK as usize];
                let new_c = old_c * 0.35;
                added_fold += old_c - new_c;
                prior[CALL_CHECK as usize] = new_c;
            }
            for r in RAISE_MIN..=ALL_IN {
                if legal.contains(&r) {
                    let old_r = prior[r as usize];
                    let new_r = old_r * 0.25;
                    added_fold += old_r - new_r;
                    prior[r as usize] = new_r;
                }
            }
            prior[FOLD as usize] += added_fold;
            let s: f64 = legal.iter().map(|&a| prior[a as usize]).sum();
            if s > 1e-9 {
                for &a in legal {
                    prior[a as usize] /= s;
                }
            }
        }
    }
    /* Stat-informed opponent street-level node-locking prior bias */
    if cur_p != my_player {
        let (fold_m, raise_m) = compute_opponent_node_lock_multipliers(
            game,
            to_call > 0,
            postflop_bucket,
            opp_prior_bias,
            opp_profile,
        );
        if (fold_m - 1.0).abs() > 1e-6 || (raise_m - 1.0).abs() > 1e-6 {
            prior[FOLD as usize] *= fold_m;
            for r in RAISE_MIN..=ALL_IN {
                prior[r as usize] *= raise_m;
            }
            let s: f64 = legal.iter().map(|&a| prior[a as usize]).sum();
            if s > 1e-9 {
                for &a in legal {
                    prior[a as usize] /= s;
                }
            }
        }
    }
    let node = InfosetNode::new(HOLDEM_NUM_ACTIONS);
    let mut init_regrets = [0.0f64; HOLDEM_NUM_ACTIONS];
    for i in 0..HOLDEM_NUM_ACTIONS {
        init_regrets[i] = prior[i] * CHILD_PRIOR_REGRET_WEIGHT;
    }
    node.update_regrets_cfr_plus(&init_regrets);
    node
}

pub(super) struct TraversalCtx {
    pub start_round: u8,
    pub effective_max_depth: u8,
    pub root_hash: u64,
    pub my_player: usize,
    pub opp_prior_bias: Option<(f64, f64)>,
    pub opp_profile: Option<OppStreetProfile>,
    pub updating_player: usize,
    pub weight: f64,
    pub precomputed_buckets: [[u8; 2]; 3],
    pub precomputed_ext_river: [u8; 2],
}

impl SubgameSolver {
    fn eval_multi_policy_leaf<S: SubgameNodeStore>(
        &self,
        game: &TexasHoldemGame,
        ctx: &TraversalCtx,
        nodes: &mut S,
        rng: &mut SmallRng,
    ) -> f64 {
        let me = ctx.updating_player;
        let opp = 1 - me;
        let opp_hash = compute_leaf_policy_hash(
            game,
            ctx.start_round,
            opp,
            ctx.precomputed_buckets,
            ctx.precomputed_ext_river,
        );
        let mut opp_strat = [0.0f64; MAX_ACTIONS];
        nodes.get_or_init_leaf_strategy_buf(
            opp_hash,
            || create_leaf_policy_node(ctx, game, opp),
            Some(ctx.weight),
            &mut opp_strat,
        );
        let opp_pol = sample_policy_4(&opp_strat, rng);

        let my_hash = compute_leaf_policy_hash(
            game,
            ctx.start_round,
            me,
            ctx.precomputed_buckets,
            ctx.precomputed_ext_river,
        );
        let mut my_strat = [0.0f64; MAX_ACTIONS];
        nodes.get_or_init_leaf_strategy_buf(
            my_hash,
            || create_leaf_policy_node(ctx, game, me),
            None,
            &mut my_strat,
        );

        let (node_util, regrets) = evaluate_policy_best_response(game, me, opp_pol, &my_strat, ctx);
        nodes.update_regrets(my_hash, &regrets);
        node_util
    }

    pub(super) fn cfr_traverse<S: SubgameNodeStore>(
        &self,
        game: &TexasHoldemGame,
        ctx: &TraversalCtx,
        nodes: &mut S,
        rng: &mut SmallRng,
    ) -> f64 {
        if game.is_terminal() {
            return game.get_returns()[ctx.updating_player];
        }

        /* Depth-limited Pluribus-style multi-policy continuation leaf evaluation */
        if game.round > ctx.start_round
            && (game.round - ctx.start_round) >= ctx.effective_max_depth
            && game.history[(game.round - 1) as usize].is_empty()
        {
            return self.eval_multi_policy_leaf(game, ctx, nodes, rng);
        }

        let cur_p = game.current_player();
        let mut legal_buf = [0u8; HOLDEM_NUM_ACTIONS];
        let legal_len = filter_subgame_legal_actions_buf(game, cur_p, &mut legal_buf);
        let legal = &legal_buf[..legal_len];
        if legal.is_empty() {
            return game.get_returns()[ctx.updating_player];
        }

        let key_hash = compute_subgame_key_hash(
            game,
            ctx.start_round,
            cur_p,
            ctx.precomputed_buckets,
            ctx.precomputed_ext_river,
        );

        let mut raw_strategy = [0.0f64; MAX_ACTIONS];
        nodes.get_or_init_strategy_buf(
            key_hash,
            || create_prior_infoset_node(game, cur_p, ctx, legal),
            &mut raw_strategy,
        );
        let mut strategy = normalize_legal_strategy(&raw_strategy, legal);
        apply_opponent_node_lock(&mut strategy, game, cur_p, ctx, legal);

        if cur_p == ctx.updating_player {
            let mut util = [0.0f64; HOLDEM_NUM_ACTIONS];
            let mut node_util = 0.0f64;

            for &a in legal {
                let next_game = game.apply_action(a);
                let action_util = self.cfr_traverse(&next_game, ctx, nodes, rng);
                util[a as usize] = action_util;
                node_util += strategy[a as usize] * action_util;
            }

            let mut regrets = [0.0f64; HOLDEM_NUM_ACTIONS];
            for &a in legal {
                regrets[a as usize] = util[a as usize] - node_util;
            }

            nodes.update_regrets(key_hash, &regrets);
            if key_hash == ctx.root_hash {
                nodes.accumulate_strategy(key_hash, &strategy, ctx.weight);
            }

            node_util
        } else {
            if key_hash != ctx.root_hash {
                nodes.accumulate_strategy(key_hash, &strategy, ctx.weight);
            }
            let sampled_a = sample_action(&strategy, legal, rng);
            let next_game = game.apply_action(sampled_a);
            self.cfr_traverse(&next_game, ctx, nodes, rng)
        }
    }
}

pub(super) fn sample_action(strategy: &[f64], legal: &[u8], rng: &mut SmallRng) -> u8 {
    let mut total = 0.0f64;
    for &a in legal {
        total += strategy[a as usize];
    }

    if total <= 0.0 {
        return legal.choose(rng).copied().unwrap_or(CALL_CHECK);
    }

    let r: f64 = rng.random();
    let mut sum = 0.0f64;
    for &a in legal {
        sum += strategy[a as usize] / total;
        if r <= sum {
            return a;
        }
    }

    legal.last().copied().unwrap_or(CALL_CHECK)
}
