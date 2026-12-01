/*!
 * Native zero-dependency hot-path microbenchmarks for `lil-poker-mccfr`.
 *
 * Measures:
 * 1. `evaluate_7cards` bitwise 7-card hand evaluation throughput.
 * 2. Postflop board texture & abstraction bucketing throughput.
 * 3. `InfosetNode` regret matching & CFR+ updates.
 * 4. `CompactStrategy::get_by_hash` vs `HashMap<String, [f32; 6]>::get` runtime lookups.
 * 5. `SubgameSolver::solve_arr` depth-limited river CFR+ subgame resolution.
 */

use std::collections::HashMap;
use std::hint::black_box;
use std::time::Instant;

use rand::SeedableRng;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;

use lil_poker_mccfr::{
    cfr::{
        InfosetNode, SubgameContext, SubgameRequest, SubgameSolver,
        abstraction::{
            detect_board_texture, hash_from_infoset_key_str, postflop_equity_bucket,
            postflop_extended_bucket,
        },
    },
    game::{
        config::{BIG_BLIND, HOLDEM_NUM_ACTIONS, ROUND_RIVER},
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
    let act_tokens = ["c", "r", "t", "h", "a", "f"];
    for i in 0..8192usize {
        let bucket = i % 88;
        let p1 = act_tokens[(i / 88) % act_tokens.len()];
        let p2 = act_tokens[(i / 528) % act_tokens.len()];
        let a = act_tokens[(i / 3168) % act_tokens.len()];
        let key = format!("P:{p1}{p2}|F:B{bucket}/{a}");
        hashes.push(hash_from_infoset_key_str(&key));
        keys.push(key.clone());
        strat_map.insert(key, [0.1, 0.5, 0.2, 0.1, 0.05, 0.05]);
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

    /* 5. Depth-limited SubgameSolver river solve_arr */
    let solver = SubgameSolver::new(200).with_adaptive(false).with_threads(1);
    let mut ctx = SubgameContext::new();
    let river_board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::King, Suit::Clubs),
        Card::new(Rank::Nine, Suit::Diamonds),
        Card::new(Rank::Four, Suit::Spades),
        Card::new(Rank::Two, Suit::Hearts),
    ];
    let history = [RoundHistory::new(); 4];
    let req = SubgameRequest {
        hole: [
            Card::new(Rank::Ace, Suit::Spades),
            Card::new(Rank::Queen, Suit::Spades),
        ],
        board: &river_board,
        round: ROUND_RIVER,
        my_player: 0,
        contributions: [BIG_BLIND * 4, BIG_BLIND * 4],
        raises_this_round: 0,
        opp_vpip: Some(0.28),
        opp_pfr: Some(0.20),
        opp_aggression: Some(1.4),
        opp_profile: None,
    };
    bench_case("subgame_solver_river_200_iters", 10, 5, || {
        black_box(solver.solve_arr(black_box(&req), black_box(&history), Some(&mut ctx)));
    });
}
