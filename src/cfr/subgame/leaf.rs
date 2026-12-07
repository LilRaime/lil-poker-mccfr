/*! Depth-Limited Pluribus-Style Multi-Policy Continuation Leaf Evaluation */

use rand::RngExt;
use rand::rngs::SmallRng;

use super::traversal::{
    CHILD_PRIOR_REGRET_WEIGHT, TraversalCtx, compute_opponent_node_lock_multipliers,
    compute_subgame_key_hash,
};
use crate::{
    cfr::{
        InfosetNode,
        abstraction::{
            BUCKET_RIVER_NUT_FLUSH_BLOCKER_AIR, BUCKET_RIVER_NUT_STRAIGHT_BLOCKER_AIR,
            BUCKET_STRONG_DRAW_MIN, BUCKET_TOP_PAIR_MIN, BUCKET_TWO_PAIR_MIN, BUCKET_WEAK_PAIR_MIN,
        },
        node::MAX_ACTIONS,
    },
    game::{
        config::{NUM_COMMUNITY_CARDS, ROUND_FLOP, ROUND_RIVER, ROUND_TURN},
        holdem::{TexasHoldemGame, evaluate_7cards},
    },
};

/** Number of Pluribus-style continuation policies at depth-limited Flop/Turn leaves. */
pub(super) const NUM_CONTINUATION_POLICIES: usize = 4;
const POLICY_BALANCED: usize = 0;
const POLICY_TIGHT_FOLD: usize = 1;
const POLICY_STATION_CALL: usize = 2;
const POLICY_AGGRESSIVE: usize = 3;
const LEAF_POLICY_HASH_SALT: u64 = 0x4C45_4146_504F_4C59;

#[inline]
pub(super) fn compute_leaf_policy_hash(
    game: &TexasHoldemGame,
    start_round: u8,
    player: usize,
    precomputed_buckets: [[u8; 2]; 3],
    precomputed_ext_river: [u8; 2],
) -> u64 {
    compute_subgame_key_hash(
        game,
        start_round,
        player,
        precomputed_buckets,
        precomputed_ext_river,
    ) ^ LEAF_POLICY_HASH_SALT
}

#[inline]
pub(super) fn create_leaf_policy_node(
    ctx: &TraversalCtx,
    game: &TexasHoldemGame,
    player: usize,
) -> InfosetNode {
    let mut priors = [0.20f64; NUM_CONTINUATION_POLICIES];
    priors[POLICY_BALANCED] = 0.40;
    if player != ctx.my_player {
        let (fold_m, raise_m) = compute_opponent_node_lock_multipliers(
            game,
            true,
            None,
            ctx.opp_prior_bias,
            ctx.opp_profile,
        );
        if fold_m > 1.15 {
            priors[POLICY_TIGHT_FOLD] += 0.35;
        } else if fold_m < 0.85 {
            priors[POLICY_STATION_CALL] += 0.35;
        }
        if raise_m > 1.20 {
            priors[POLICY_AGGRESSIVE] += 0.35;
        }
    }
    let sum: f64 = priors.iter().sum();
    let mut init_regrets = [0.0f64; MAX_ACTIONS];
    for i in 0..NUM_CONTINUATION_POLICIES {
        init_regrets[i] = (priors[i] / sum) * CHILD_PRIOR_REGRET_WEIGHT;
    }
    let node = InfosetNode::new(NUM_CONTINUATION_POLICIES);
    node.update_regrets_cfr_plus(&init_regrets[..NUM_CONTINUATION_POLICIES]);
    node
}

#[inline(always)]
pub(super) fn sample_policy_4(strat: &[f64; MAX_ACTIONS], rng: &mut SmallRng) -> usize {
    let r: f64 = rng.random();
    let mut cum = 0.0f64;
    for (i, &p) in strat.iter().enumerate().take(NUM_CONTINUATION_POLICIES) {
        cum += p;
        if r <= cum {
            return i;
        }
    }
    NUM_CONTINUATION_POLICIES - 1
}

#[inline]
pub(super) fn evaluate_policy_best_response(
    game: &TexasHoldemGame,
    me: usize,
    opp_pol: usize,
    my_strat: &[f64; MAX_ACTIONS],
    ctx: &TraversalCtx,
) -> (f64, [f64; NUM_CONTINUATION_POLICIES]) {
    let mut util = [0.0f64; NUM_CONTINUATION_POLICIES];
    let mut node_util = 0.0f64;
    for my_pol in 0..NUM_CONTINUATION_POLICIES {
        let (p0_pol, p1_pol) = if me == 0 {
            (my_pol, opp_pol)
        } else {
            (opp_pol, my_pol)
        };
        let u = evaluate_continuation_leaf_payoff(
            game,
            me,
            ctx.precomputed_buckets,
            ctx.precomputed_ext_river,
            p0_pol,
            p1_pol,
        );
        util[my_pol] = u;
        node_util += my_strat[my_pol] * u;
    }
    let mut regrets = [0.0f64; NUM_CONTINUATION_POLICIES];
    for i in 0..NUM_CONTINUATION_POLICIES {
        regrets[i] = util[i] - node_util;
    }
    (node_util, regrets)
}

#[inline]
pub(super) fn leaf_policy_propensities(
    b_base: usize,
    b_ext: usize,
    round: u8,
    pol: usize,
) -> (f64, f64) {
    let (mut bet_p, fold_p): (f64, f64) = if b_base >= BUCKET_TWO_PAIR_MIN {
        match pol {
            POLICY_TIGHT_FOLD => (0.45, 0.10),
            POLICY_STATION_CALL => (0.50, 0.01),
            POLICY_AGGRESSIVE => (0.88, 0.02),
            _ => (0.72, 0.02),
        }
    } else if b_base >= BUCKET_TOP_PAIR_MIN {
        match pol {
            POLICY_TIGHT_FOLD => (0.20, 0.35),
            POLICY_STATION_CALL => (0.22, 0.08),
            POLICY_AGGRESSIVE => (0.72, 0.12),
            _ => (0.50, 0.16),
        }
    } else if round < ROUND_RIVER
        && (BUCKET_STRONG_DRAW_MIN..BUCKET_WEAK_PAIR_MIN).contains(&b_base)
    {
        match pol {
            POLICY_TIGHT_FOLD => (0.12, 0.42),
            POLICY_STATION_CALL => (0.18, 0.10),
            POLICY_AGGRESSIVE => (0.70, 0.14),
            _ => (0.35, 0.20),
        }
    } else if b_base >= BUCKET_WEAK_PAIR_MIN {
        match pol {
            POLICY_TIGHT_FOLD => (0.06, 0.70),
            POLICY_STATION_CALL => (0.08, 0.18),
            POLICY_AGGRESSIVE => (0.32, 0.38),
            _ => (0.14, 0.45),
        }
    } else {
        match pol {
            POLICY_TIGHT_FOLD => (0.05, 0.88),
            POLICY_STATION_CALL => (0.08, 0.55),
            POLICY_AGGRESSIVE => (0.48, 0.62),
            _ => (0.16, 0.72),
        }
    };
    if round >= ROUND_RIVER
        && (BUCKET_RIVER_NUT_FLUSH_BLOCKER_AIR..=BUCKET_RIVER_NUT_STRAIGHT_BLOCKER_AIR)
            .contains(&b_ext)
    {
        bet_p = (bet_p + 0.08).min(0.95);
    }
    (bet_p, fold_p)
}

/** Zero-sum Pluribus-style continuation leaf evaluator across `(p0_pol, p1_pol)` pairs.
 * Captures future betting & fold-equity realization (IP 1.08x vs OOP 0.92x), strong-draw
 * implied odds on Turn (`15..=27`), and extended nut-blocker bluffing propensities. */
#[inline]
pub(super) fn evaluate_continuation_leaf_payoff(
    game: &TexasHoldemGame,
    updating_player: usize,
    precomputed_buckets: [[u8; 2]; 3],
    precomputed_ext_river: [u8; 2],
    p0_pol: usize,
    p1_pol: usize,
) -> f64 {
    let ret0 = evaluate_leaf_rollout(game, 0);
    let max_c = game.contributions[0].max(game.contributions[1]);
    let eff_rem = (game.stack_size - max_c).max(0) as f64;
    if eff_rem <= 1.0 || !(ROUND_FLOP..=ROUND_RIVER).contains(&game.round) {
        return if updating_player == 0 { ret0 } else { -ret0 };
    }

    let c0 = game.contributions[0] as f64;
    let pot = (game.contributions[0] + game.contributions[1]) as f64;
    let street_idx = (game.round - 2) as usize;
    let b0_base = precomputed_buckets[street_idx][0] as usize;
    let b1_base = precomputed_buckets[street_idx][1] as usize;
    let (b0_ext, b1_ext) = if game.round >= ROUND_RIVER {
        (
            precomputed_ext_river[0] as usize,
            precomputed_ext_river[1] as usize,
        )
    } else {
        (b0_base, b1_base)
    };

    let (bet0, fold0) = leaf_policy_propensities(b0_base, b0_ext, game.round, p0_pol);
    let (bet1, fold1) = leaf_policy_propensities(b1_base, b1_ext, game.round, p1_pol);

    let street_mult = if game.round <= ROUND_TURN { 1.25 } else { 1.0 };
    let base_bet_size = (pot * 0.55).min(eff_rem * 0.70);
    let showdown_sign = if ret0 > 0.0 {
        1.0
    } else if ret0 < 0.0 {
        -1.0
    } else {
        0.0
    };

    /* P0 (SB/BTN = IP) bets with position realization multiplier 1.08x */
    let eff_bet0 = bet0 * 1.08 * 0.48 * street_mult;
    let ip_delta =
        eff_bet0 * (fold1 * ((pot - c0) - ret0) + (1.0 - fold1) * showdown_sign * base_bet_size);

    /* P1 (BB = OOP) leads/bets with remaining frequency `(1 - 0.5*bet0)` and OOP 0.92x multiplier */
    let eff_bet1 = bet1 * (1.0 - 0.5 * bet0) * 0.92 * 0.48 * street_mult;
    let oop_delta =
        eff_bet1 * (fold0 * (-c0 - ret0) + (1.0 - fold0) * showdown_sign * base_bet_size);

    /* Turn strong-draw implied odds when hitting vs a made hand */
    let implied = if game.round < ROUND_RIVER {
        let impl_scale = (pot * 0.35).min(eff_rem * 0.45);
        if (BUCKET_STRONG_DRAW_MIN..BUCKET_WEAK_PAIR_MIN).contains(&b0_base)
            && b1_base >= BUCKET_WEAK_PAIR_MIN
            && ret0 > 0.0
        {
            impl_scale * (1.0 - fold1)
        } else if (BUCKET_STRONG_DRAW_MIN..BUCKET_WEAK_PAIR_MIN).contains(&b1_base)
            && b0_base >= BUCKET_WEAK_PAIR_MIN
            && ret0 < 0.0
        {
            -(impl_scale * (1.0 - fold0))
        } else {
            0.0
        }
    } else {
        0.0
    };

    let min_ev = -c0 - eff_rem;
    let max_ev = (pot - c0) + eff_rem;
    let ev_p0 = (ret0 + ip_delta + oop_delta + implied).clamp(min_ev, max_ev);
    if updating_player == 0 { ev_p0 } else { -ev_p0 }
}

#[inline]
fn evaluate_leaf_rollout(game: &TexasHoldemGame, updating_player: usize) -> f64 {
    let outcome = if game.showdown_outcome != i8::MIN {
        game.showdown_outcome
    } else {
        let mut full_board = game.board;
        let mut deck_rem = game.deck_remaining;
        while full_board.len() < NUM_COMMUNITY_CARDS && !deck_rem.is_empty() {
            full_board.push(deck_rem.deal_one());
        }
        let s0 = evaluate_7cards(&game.hole[0], &full_board);
        let s1 = evaluate_7cards(&game.hole[1], &full_board);
        s0.cmp(&s1) as i8
    };
    let pot = game.contributions[0] + game.contributions[1];
    let ret0 = if outcome > 0 {
        (pot - game.contributions[0]) as f64
    } else if outcome < 0 {
        -(game.contributions[0] as f64)
    } else {
        0.0
    };
    if updating_player == 0 { ret0 } else { -ret0 }
}
