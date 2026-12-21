/*!
 * Native zero-dependency hot-path microbenchmarks for `lil-poker-mccfr`.
 *
 * Measures:
 * 1. `evaluate_7cards` bitwise 7-card hand evaluation throughput.
 * 2. Postflop board texture & abstraction bucketing throughput.
 * 3. `InfosetNode` regret matching & CFR+ updates.
 * 4. `CompactStrategy::get_by_hash` vs `HashMap<String, [f32; 6]>::get` runtime lookups.
 * 5. `FlatInfosetTable` warm-hit lookup, regret matching & DCFR regret update.
 * 6. `OpponentReachDistribution::build` Bayesian 3-street range posterior construction.
 * 7. `SubgameSolver::solve_arr` depth-limited River, Flop SRP & Turn 2-Street CFR+ solvers.
 */

use std::collections::HashMap;
use std::hint::black_box;
use std::time::Instant;

use rand::SeedableRng;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;

use lil_poker_mccfr::{
    cfr::{
        FlatInfosetTable, InfosetNode, OpponentReachDistribution, ReachRequest, SubgameContext,
        SubgameRequest, SubgameSolver,
        abstraction::{
            detect_board_texture, hash_from_infoset_key_str, postflop_equity_bucket,
            postflop_extended_bucket,
        },
    },
    game::{
        config::{
            BIG_BLIND, CALL_CHECK, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT,
            ROUND_FLOP, ROUND_RIVER, ROUND_TURN,
        },
        holdem::{ALL_52_CARDS, Card, Rank, RoundHistory, Suit, evaluate_7cards},
    },
    sim::CompactStrategy,
};

fn bench_case<F: FnMut()>(name: &str, samples: usize, iters_per_sample: usize, mut f: F) {
    /* Warmup pass to stabilize CPU caches and branch predictors. */
    for _ in 0..(iters_per_sample / 4).max(1) {
        f();
    }

    let mut timings_ns = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..iters_per_sample {
            f();
        }
        let elapsed_ns = start.elapsed().as_nanos() as f64;
        timings_ns.push(elapsed_ns / iters_per_sample as f64);
    }

    timings_ns.sort_by(f64::total_cmp);
    let median = timings_ns[samples / 2];
    let p95_idx = ((samples as f64) * 0.95).ceil() as usize;
    let p95 = timings_ns[p95_idx.min(samples - 1)];
    let mean = timings_ns.iter().sum::<f64>() / samples as f64;
    println!(
        "{name:<40} median: {median:9.2} ns/op | p95: {p95:9.2} ns/op | mean: {mean:9.2} ns/op"
    );
}

fn generate_deals(count: usize, seed: u64) -> Vec<([Card; 2], [Card; 5])> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut deck = ALL_52_CARDS;
    let mut deals = Vec::with_capacity(count);
    for _ in 0..count {
        deck.shuffle(&mut rng);
        deals.push((
            [deck[0], deck[1]],
            [deck[2], deck[3], deck[4], deck[5], deck[6]],
        ));
    }
    deals
}

fn main() {
    let deals = generate_deals(1024, 0xBEEF_CAFE_1234_5678);

    /* 1. Bitwise 7-card evaluator */
    let mut idx = 0usize;
    bench_case("evaluate_7cards", 30, 50_000, || {
        let (hole, board) = &deals[idx & 1023];
        idx = idx.wrapping_add(1);
        black_box(evaluate_7cards(black_box(hole), black_box(board)));
    });

    /* 2. Postflop abstraction & board texture */
    let mut abs_idx = 0usize;
    bench_case("postflop_abstraction_river", 25, 2_000, || {
        let (hole, board) = &deals[abs_idx & 1023];
        abs_idx = abs_idx.wrapping_add(1);
        let tex = detect_board_texture(black_box(board));
        let b = postflop_equity_bucket(black_box(hole), black_box(board));
        let ext = postflop_extended_bucket(black_box(hole), black_box(board));
        black_box((tex, b, ext));
    });

    /* 3. InfosetNode regret matching + CFR+ */
    let node = InfosetNode::new(HOLDEM_NUM_ACTIONS);
    let legal = [0u8, 1, 2, 4, 5];
    let regrets = [-15.0f64, 42.0, 12.5, 0.0, 18.0, -5.0];
    let mut probs = [0.0f64; HOLDEM_NUM_ACTIONS];
    bench_case("infoset_node_cfr_plus", 30, 50_000, || {
        node.get_legal_strategy_buf(black_box(&legal), &mut probs);
        node.update_regrets_cfr_plus(black_box(&regrets));
        black_box(probs);
    });

    /* 4. Runtime strategy lookup: CompactStrategy::get_by_hash vs HashMap::get */
    let mut strat_map: HashMap<String, [f64; HOLDEM_NUM_ACTIONS]> = HashMap::with_capacity(8192);
    let mut keys: Vec<String> = Vec::with_capacity(8192);
    let mut hashes: Vec<u64> = Vec::with_capacity(8192);
    let act_tokens = ["c", "r", "t", "h", "p", "o", "a", "f"];
    for i in 0..8192usize {
        let bucket = i % 88;
        let p1 = act_tokens[(i / 88) % act_tokens.len()];
        let p2 = act_tokens[(i / 528) % act_tokens.len()];
        let a = act_tokens[(i / 3168) % act_tokens.len()];
        let key = format!("P:{p1}{p2}|F:B{bucket}/{a}");
        hashes.push(hash_from_infoset_key_str(&key));
        keys.push(key.clone());
        strat_map.insert(key, [0.1, 0.4, 0.15, 0.1, 0.1, 0.08, 0.04, 0.03]);
    }
    let compact = CompactStrategy::from_string_map(&strat_map);

    let mut h_idx = 0usize;
    bench_case("compact_strategy_get_by_hash", 30, 50_000, || {
        let h = hashes[h_idx & 8191];
        h_idx = h_idx.wrapping_add(1);
        black_box(compact.get_by_hash(black_box(h)));
    });

    let mut m_idx = 0usize;
    bench_case("hashmap_strategy_get", 30, 50_000, || {
        let k = &keys[m_idx & 8191];
        m_idx = m_idx.wrapping_add(1);
        black_box(strat_map.get(black_box(k.as_str())));
    });

    /* 5. FlatInfosetTable warm-hit lookup + regret matching + DCFR update */
    let flat_table = FlatInfosetTable::new(65_536, 64);
    for (h, k) in hashes.iter().zip(keys.iter()) {
        black_box(flat_table.get_or_insert(*h, || k.clone()));
    }
    let explored = [true, true, true, false, true, false, false, false];
    let action_utils = [0.0f64, 14.5, 9.2, 0.0, 18.0, 0.0, 0.0, 0.0];
    let mut flat_probs = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut raw_regrets = [0i64; HOLDEM_NUM_ACTIONS];
    let mut f_idx = 0usize;
    bench_case("flat_table_dcfr_hit_update", 30, 50_000, || {
        let h = hashes[f_idx & 8191];
        f_idx = f_idx.wrapping_add(1);
        let node_ref = flat_table.get_or_insert(black_box(h), String::new);
        flat_table.legal_strategy_and_regrets_buf(
            &node_ref,
            black_box(&legal),
            &mut flat_probs,
            &mut raw_regrets,
        );
        flat_table.update_regrets_explored(
            &node_ref,
            black_box(&legal),
            explored,
            black_box(&action_utils),
            12.0,
            true,
        );
        black_box((flat_probs, raw_regrets));
    });

    /* 6. OpponentReachDistribution::build 3-street Bayesian posterior */
    let river_board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::King, Suit::Clubs),
        Card::new(Rank::Nine, Suit::Diamonds),
        Card::new(Rank::Four, Suit::Spades),
        Card::new(Rank::Two, Suit::Hearts),
    ];
    let river_hole = [
        Card::new(Rank::Ace, Suit::Spades),
        Card::new(Rank::Queen, Suit::Spades),
    ];
    let remaining_deck: Vec<Card> = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|c| !river_hole.contains(c) && !river_board.contains(c))
        .collect();
    let reach_history = [
        RoundHistory::from_slice(&[RAISE_MIN, CALL_CHECK]),
        RoundHistory::from_slice(&[CALL_CHECK, RAISE_THIRD_POT, CALL_CHECK]),
        RoundHistory::from_slice(&[CALL_CHECK, RAISE_HALF_POT, CALL_CHECK]),
        RoundHistory::from_slice(&[RAISE_HALF_POT]),
    ];
    let reach_req = ReachRequest {
        remaining_deck: &remaining_deck,
        board: &river_board,
        round: ROUND_RIVER,
        target_player: Some(1),
        active_player: Some(0),
        opp_vpip: Some(0.32),
        opp_pfr: Some(0.24),
        opp_aggression: Some(1.4),
        opp_overbet_value_rate: None,
        opp_small_bet_bluff_rate: None,
        facing_bet_pot_ratio: None,
        eff_stack_bb: None,
        preflop_prior_override: None,
    };
    let (reach_samples, reach_iters) = if cfg!(debug_assertions) {
        (4, 10)
    } else {
        (20, 200)
    };
    bench_case(
        "opponent_reach_build_river",
        reach_samples,
        reach_iters,
        || {
            black_box(OpponentReachDistribution::build(
                black_box(&reach_req),
                black_box(&reach_history),
            ));
        },
    );

    let mut reach_bp_map: HashMap<String, [f64; HOLDEM_NUM_ACTIONS]> = HashMap::with_capacity(512);
    for b in 0..112usize {
        let p = (b as f64 / 111.0).clamp(0.05, 0.90);
        let row = [
            0.05,
            (1.0 - p) * 0.65,
            0.10,
            0.10,
            p * 0.6,
            p * 0.25,
            0.05,
            0.02,
        ];
        reach_bp_map.insert(format!("P:rc|F:B{b:02}d/c"), row);
        reach_bp_map.insert(format!("P:rc|F:crc|T:B{b:02}c/c"), row);
        reach_bp_map.insert(format!("R:B{b:02}/"), row);
    }
    let reach_compact = CompactStrategy::from_string_map(&reach_bp_map);
    bench_case(
        "opponent_reach_build_river_compact",
        reach_samples,
        reach_iters,
        || {
            black_box(OpponentReachDistribution::build_with_source(
                black_box(&reach_req),
                black_box(&reach_history),
                Some(&reach_compact),
            ));
        },
    );

    /* 7. Depth-limited SubgameSolver River, Flop SRP & Turn 2-Street solve_arr */
    let solver = SubgameSolver::new(200).with_adaptive(false).with_threads(1);
    let mut ctx = SubgameContext::new();
    let history = [RoundHistory::new(); 4];
    let req = SubgameRequest {
        hole: river_hole,
        board: &river_board,
        round: ROUND_RIVER,
        my_player: 0,
        contributions: [BIG_BLIND * 4, BIG_BLIND * 4],
        raises_this_round: 0,
        opp_vpip: Some(0.28),
        opp_pfr: Some(0.20),
        opp_aggression: Some(1.4),
        opp_profile: None,
        ..Default::default()
    };
    bench_case("subgame_solver_river_200_iters", 10, 5, || {
        black_box(solver.solve_arr(black_box(&req), black_box(&history), Some(&mut ctx)));
    });

    let exact_solver = SubgameSolver::new(2500)
        .with_adaptive(false)
        .with_threads(1);
    let (exact_samples, exact_iters) = if cfg!(debug_assertions) {
        (2, 1)
    } else {
        (8, 2)
    };

    let flop_board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::Ten, Suit::Spades),
        Card::new(Rank::Four, Suit::Clubs),
    ];
    let flop_history = [
        RoundHistory::from_slice(&[RAISE_MIN, CALL_CHECK]),
        RoundHistory::new(),
        RoundHistory::new(),
        RoundHistory::new(),
    ];
    let flop_req = SubgameRequest {
        hole: [
            Card::new(Rank::Ace, Suit::Clubs),
            Card::new(Rank::King, Suit::Spades),
        ],
        board: &flop_board,
        round: ROUND_FLOP,
        my_player: 0,
        contributions: [BIG_BLIND * 2, BIG_BLIND * 2],
        raises_this_round: 0,
        opp_vpip: None,
        opp_pfr: None,
        opp_aggression: None,
        opp_profile: None,
        ..Default::default()
    };
    bench_case(
        "subgame_solver_flop_srp",
        exact_samples,
        exact_iters,
        || {
            ctx.reset_hand();
            black_box(exact_solver.solve_arr(
                black_box(&flop_req),
                black_box(&flop_history),
                Some(&mut ctx),
            ));
        },
    );

    let turn_board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::Ten, Suit::Spades),
        Card::new(Rank::Four, Suit::Clubs),
        Card::new(Rank::Two, Suit::Spades),
    ];
    let turn_history = [
        RoundHistory::from_slice(&[RAISE_MIN, CALL_CHECK]),
        RoundHistory::from_slice(&[CALL_CHECK, RAISE_THIRD_POT, CALL_CHECK]),
        RoundHistory::new(),
        RoundHistory::new(),
    ];
    let turn_req = SubgameRequest {
        hole: [
            Card::new(Rank::Ace, Suit::Clubs),
            Card::new(Rank::King, Suit::Spades),
        ],
        board: &turn_board,
        round: ROUND_TURN,
        my_player: 0,
        contributions: [BIG_BLIND * 6, BIG_BLIND * 6],
        raises_this_round: 0,
        opp_vpip: None,
        opp_pfr: None,
        opp_aggression: None,
        opp_profile: None,
        ..Default::default()
    };
    bench_case(
        "subgame_solver_turn_2street",
        exact_samples,
        exact_iters,
        || {
            ctx.reset_hand();
            black_box(exact_solver.solve_arr(
                black_box(&turn_req),
                black_box(&turn_history),
                Some(&mut ctx),
            ));
        },
    );

    let exact_solver_mt = SubgameSolver::new(2500)
        .with_adaptive(false)
        .with_threads(4);
    bench_case(
        "subgame_solver_turn_2street_mt",
        exact_samples,
        exact_iters,
        || {
            ctx.reset_hand();
            black_box(exact_solver_mt.solve_arr(
                black_box(&turn_req),
                black_box(&turn_history),
                Some(&mut ctx),
            ));
        },
    );
}
