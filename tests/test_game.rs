#[path = "common/cards.rs"]
mod cards_helper;

use cards_helper::{board, hole};
use lil_poker_mccfr::{
    cfr::{StrategyLookupIndex, abstraction::preflop_bucket},
    game::{
        card::{Card as LeducCard, Rank as LeducRank, Suit as LeducSuit},
        config::{
            BIG_BLIND, PREFLOP_OPEN_HALF_TOTAL, PREFLOP_OPEN_MIN_TOTAL, PREFLOP_OPEN_THIRD_TOTAL,
            ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN, SMALL_BLIND, STACK_SIZE,
        },
        holdem::{
            ALL_IN, CALL_CHECK, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET, RAISE_POT,
            RAISE_THIRD_POT, TexasHoldemGame, compute_action_contribution,
        },
        leduc::LeducGame,
    },
    sim::{
        EloTournamentConfig, HoldemBenchmarkConfig, HoldemStrategy, OppSpot, OpponentArchetype,
        SimStats, run_holdem_benchmark_preloaded, run_holdem_elo_tournament,
        sample_archetype_action, sample_opponent_action,
    },
};
use rand::SeedableRng;
use rand::rngs::SmallRng;
use std::collections::HashMap;

#[test]
fn test_holdem_game_actions_and_transitions() {
    let mut rng = SmallRng::seed_from_u64(42);
    let mut game = TexasHoldemGame::new_random(&mut rng);
    assert_eq!(game.round, 1);
    assert_eq!(game.board.len(), 0);

    let legal = game.legal_actions();
    assert!(!legal.is_empty());

    /* Check preflop call */
    game = game.apply_action(CALL_CHECK);
    assert!(!game.is_terminal());

    /* Preflop check finishes round 1, deals flop (3 cards) */
    game = game.apply_action(CALL_CHECK);
    assert_eq!(game.round, 2);
    assert_eq!(game.board.len(), 3);

    /* Flop check-check deals turn (4 cards) */
    game = game.apply_action(CALL_CHECK);
    game = game.apply_action(CALL_CHECK);
    assert_eq!(game.round, 3);
    assert_eq!(game.board.len(), 4);

    /* Turn check-check deals river (5 cards) */
    game = game.apply_action(CALL_CHECK);
    game = game.apply_action(CALL_CHECK);
    assert_eq!(game.round, 4);
    assert_eq!(game.board.len(), 5);

    /* River check-check leads to showdown */
    game = game.apply_action(CALL_CHECK);
    game = game.apply_action(CALL_CHECK);
    assert!(game.is_terminal());
}

#[test]
fn test_holdem_raise_third_pot_and_all_in() {
    let mut rng = SmallRng::seed_from_u64(42);
    let game = TexasHoldemGame::new_random(&mut rng);
    let legal = game.legal_actions();
    assert!(legal.contains(&RAISE_THIRD_POT));
    assert!(legal.contains(&RAISE_HALF_POT));
    assert!(legal.contains(&RAISE_MIN));
    assert!(
        !legal.contains(&ALL_IN),
        "Deep 100 BB unopened preflop must prune >4x pot ALL_IN shoves"
    );

    /* Short-stack 20 BB game (2000 chips) keeps ALL_IN legal from preflop */
    let short_game = TexasHoldemGame::new_random_with_stack(&mut rng, 2000);
    let short_legal = short_game.legal_actions();
    assert!(short_legal.contains(&ALL_IN));

    let g1 = short_game.apply_action(RAISE_THIRD_POT);
    assert_eq!(g1.contributions[0], PREFLOP_OPEN_THIRD_TOTAL);

    let g2 = g1.apply_action(ALL_IN);
    assert_eq!(g2.contributions[1], 2000);

    let g3 = g2.apply_action(CALL_CHECK);
    assert_eq!(g3.contributions[0], 2000);
    assert_eq!(g3.contributions[1], 2000);
    assert_eq!(g3.board.len(), 5);
    assert!(g3.is_terminal());
    let ret = g3.get_returns();
    assert_eq!(ret[0] + ret[1], 0.0);
    assert_eq!(game.stack_size, STACK_SIZE);
}

#[test]
fn test_holdem_new_dealt_duplicate() {
    let hole0 = hole("As Ah");
    let hole1 = hole("Ks Kh");
    let runout = board("Qd Jc Th 2s 3d");

    let g1 = TexasHoldemGame::new_dealt(hole0, hole1, &runout);
    let g2 = TexasHoldemGame::new_dealt(hole1, hole0, &runout);

    assert_eq!(g1.hole[0], hole0);
    assert_eq!(g1.hole[1], hole1);
    assert_eq!(g2.hole[0], hole1);
    assert_eq!(g2.hole[1], hole0);

    /* Transition both through check/calls to river */
    let mut g1_end = g1;
    while !g1_end.is_terminal() {
        g1_end = g1_end.apply_action(CALL_CHECK);
    }
    let mut g2_end = g2;
    while !g2_end.is_terminal() {
        g2_end = g2_end.apply_action(CALL_CHECK);
    }

    /* Both boards must be identical queen-jack-ten-two-three */
    assert_eq!(g1_end.board.len(), 5);
    assert_eq!(g2_end.board.len(), 5);
    for (i, &c) in runout.iter().enumerate() {
        assert_eq!(g1_end.board[i], c);
        assert_eq!(g2_end.board[i], c);
    }

    /* In g1, AA (seat 0) beats KK (seat 1) */
    assert!(g1_end.get_returns()[0] > 0.0);
    /* In g2, AA (seat 1) beats KK (seat 0) */
    assert!(g2_end.get_returns()[1] > 0.0);
    /* Duplicate symmetry: returns sum to zero across identical plays */
    assert_eq!(g1_end.get_returns()[0], g2_end.get_returns()[1]);
}

#[test]
fn test_geometric_street_aware_bet_sizing() {
    let mut rng = SmallRng::seed_from_u64(42);
    let mut game = TexasHoldemGame::new_random(&mut rng);

    /* Preflop: P0 calls, P1 checks -> Flop (round 2). Pot = 2 * BIG_BLIND */
    game = game.apply_action(CALL_CHECK);
    game = game.apply_action(CALL_CHECK);
    assert_eq!(game.round, 2);
    assert_eq!(
        game.current_player(),
        1,
        "BB (player 1) must act first postflop"
    );
    let flop_pot = game.contributions[0] + game.contributions[1];
    assert_eq!(flop_pot, BIG_BLIND * 2);

    /* On Flop: P1 checks, P0 checks -> Turn (round 3). */
    game = game.apply_action(CALL_CHECK);
    game = game.apply_action(CALL_CHECK);
    assert_eq!(game.round, 3);
    assert_eq!(
        game.current_player(),
        1,
        "BB (player 1) must act first on Turn"
    );

    /* On Turn: RAISE_HALF_POT = 75%, RAISE_POT = 100%, RAISE_OVERBET = 135% */
    let turn_pot = game.contributions[0] + game.contributions[1];
    let turn_half = game.apply_action(RAISE_HALF_POT);
    assert_eq!(
        turn_half.contributions[1] - game.contributions[1],
        (turn_pot * 3 / 4).max(BIG_BLIND),
        "Turn RAISE_HALF_POT must be 75% pot"
    );
    let turn_pot_bet = game.apply_action(RAISE_POT);
    assert_eq!(
        turn_pot_bet.contributions[1] - game.contributions[1],
        turn_pot.max(BIG_BLIND),
        "Turn RAISE_POT must be 100% pot"
    );
    let turn_g = game.apply_action(RAISE_OVERBET);
    assert_eq!(
        turn_g.contributions[1] - game.contributions[1],
        (turn_pot * 27 / 20).max(BIG_BLIND),
        "Turn RAISE_OVERBET must be 135% pot overbet"
    );

    /* P1 and P0 transition to River (round 4) */
    game = game.apply_action(CALL_CHECK);
    game = game.apply_action(CALL_CHECK);
    assert_eq!(game.round, 4);
    assert_eq!(
        game.current_player(),
        1,
        "BB (player 1) must act first on River"
    );
    let river_pot = game.contributions[0] + game.contributions[1];

    /* On River: P1 applies RAISE_OVERBET (polarized 150% pot overbet) */
    let river_g = game.apply_action(RAISE_OVERBET);
    let river_bet = river_g.contributions[1] - game.contributions[1];
    assert_eq!(
        river_bet,
        (river_pot * 3 / 2).max(BIG_BLIND),
        "River RAISE_OVERBET must be 150% pot overbet"
    );

    /* Preflop 3.5x 3-bet via RAISE_THIRD_POT against 2.25x open (225 -> 787 total) */
    let pf_game = TexasHoldemGame::new_random(&mut rng);
    let pf_open = pf_game.apply_action(RAISE_MIN);
    assert_eq!(pf_open.contributions[0], 225);
    let pf_3bet = pf_open.apply_action(RAISE_THIRD_POT);
    assert_eq!(pf_3bet.contributions[1], 787);

    /* Strict monotonicity across all preflop/postflop spots (dry & wet, opening & raising) */
    let cases = [
        ([50, 100], 0, ROUND_PREFLOP, 0, false),
        ([225, 100], 1, ROUND_PREFLOP, 1, false),
        ([225, 787], 0, ROUND_PREFLOP, 2, false),
        ([600, 600], 1, ROUND_FLOP, 0, false),
        ([600, 600], 1, ROUND_FLOP, 0, true),
        ([600, 1000], 0, ROUND_FLOP, 1, false),
        ([600, 1000], 0, ROUND_FLOP, 1, true),
        ([1200, 1200], 1, ROUND_TURN, 0, false),
        ([1200, 2000], 0, ROUND_TURN, 1, false),
        ([2000, 2000], 1, ROUND_RIVER, 0, false),
        ([2000, 3200], 0, ROUND_RIVER, 1, false),
    ];
    for (contribs, p, round, raises, wet) in cases {
        let (c_min, _) =
            compute_action_contribution(RAISE_MIN, contribs, p, round, raises, STACK_SIZE, wet);
        let (c_third, _) = compute_action_contribution(
            RAISE_THIRD_POT,
            contribs,
            p,
            round,
            raises,
            STACK_SIZE,
            wet,
        );
        let (c_half, _) = compute_action_contribution(
            RAISE_HALF_POT,
            contribs,
            p,
            round,
            raises,
            STACK_SIZE,
            wet,
        );
        assert!(
            c_min < c_third && c_third < c_half,
            "Non-monotonic sizing at round={round} raises={raises} wet={wet}: min={c_min}, third={c_third}, half={c_half}"
        );
    }
}

#[test]
fn test_preflop_2_25bb_open_raise() {
    let mut rng = SmallRng::seed_from_u64(42);
    let game = TexasHoldemGame::new_random(&mut rng);

    /* Initially P0 = Small Blind (50), P1 = Big Blind (100) */
    assert_eq!(game.contributions[0], SMALL_BLIND);
    assert_eq!(game.contributions[1], BIG_BLIND);

    /* P0 opens with RAISE_MIN -> commits 2.25x BB = 225; THIRD -> 3.0x = 300; HALF -> 3.5x = 350 */
    let g1 = game.apply_action(RAISE_MIN);
    assert_eq!(g1.contributions[0], PREFLOP_OPEN_MIN_TOTAL);
    assert_eq!(g1.contributions[0], 225);
    assert_eq!(game.apply_action(RAISE_THIRD_POT).contributions[0], 300);
    assert_eq!(
        game.apply_action(RAISE_HALF_POT).contributions[0],
        PREFLOP_OPEN_HALF_TOTAL
    );

    /* P1 faces 225 chips: MIN = 3.0x (675), THIRD = 3.5x (787), HALF = 4.25x (956) */
    let g2 = g1.apply_action(RAISE_MIN);
    assert_eq!(g2.contributions[1], 675);
    assert_eq!(g1.apply_action(RAISE_THIRD_POT).contributions[1], 787);
    assert_eq!(g1.apply_action(RAISE_HALF_POT).contributions[1], 956);

    /* P0 faces 787 3-bet: MIN = 2.1x (1652), THIRD = 2.4x (1888), HALF = 2.8x (2203) */
    let g3 = g1.apply_action(RAISE_THIRD_POT);
    assert_eq!(g3.apply_action(RAISE_MIN).contributions[0], 1652);
    assert_eq!(g3.apply_action(RAISE_THIRD_POT).contributions[0], 1888);
    assert_eq!(g3.apply_action(RAISE_HALF_POT).contributions[0], 2203);
}

#[test]
fn test_holdem_game_short_stack_parameterization() {
    /* 15 BB short-stack match: each player starts with 1500 chips */
    let h0 = hole("As Ah");
    let h1 = hole("Kc Kd");
    let runout = board("2c 5d 9s Jh 3h");

    let game = TexasHoldemGame::new_dealt_with_stack(h0, h1, &runout, 1500);
    assert_eq!(game.stack_size, 1500);
    assert_eq!(game.contributions, [SMALL_BLIND, BIG_BLIND]);

    let shoved = game.apply_action(ALL_IN);
    assert_eq!(
        shoved.contributions[0], 1500,
        "15 BB shove must commit 1500, not 10_000"
    );

    let called = shoved.apply_action(CALL_CHECK);
    assert!(called.terminal);
    assert_eq!(called.contributions, [1500, 1500]);
    assert_eq!(called.returns[0], 1500.0);
    assert_eq!(called.returns[1], -1500.0);
}

#[test]
fn test_overbet_aggro_archetype_and_stack_aware_self_lookup() {
    let mut rng = SmallRng::seed_from_u64(777);
    let mut game = TexasHoldemGame::new_random(&mut rng);
    game = game.apply_action(RAISE_MIN);
    game = game.apply_action(CALL_CHECK);
    let cp = game.current_player();

    /* Overbet Aggro should produce legal actions and frequent postflop aggression when checked to */
    let mut raises = 0usize;
    for _ in 0..40 {
        let act =
            sample_opponent_action(OpponentArchetype::OverbetAggro, None, &game, cp, &mut rng);
        assert!(game.legal_actions().contains(&act));
        if act >= RAISE_MIN {
            raises += 1;
        }
    }
    assert!(
        raises >= 30,
        "OVERBET_AGGRO should frequently c-bet/donk flop when checked to, got {raises}/40 raises"
    );

    /* Stack-aware `self` lookup at 15 BB must read `S15|P:...` keys instead of 100 BB keys */
    let h0 = hole("As Ks");
    let h1 = hole("Qh Jh");
    let runout = board("2c 5d 9c 3s 4h");
    let short_game = TexasHoldemGame::new_dealt_with_stack(h0, h1, &runout, 1500);
    let (_, pf_name) = preflop_bucket(h0[0], h0[1]);
    let mut strat: HoldemStrategy = HashMap::new();
    strat.insert(
        format!("S15|P:{pf_name}/"),
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    );
    strat.insert(
        format!("P:{pf_name}/"),
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );

    let act_self = sample_opponent_action(
        OpponentArchetype::SelfPlay,
        Some(&strat),
        &short_game,
        0,
        &mut rng,
    );
    assert_eq!(
        act_self, ALL_IN,
        "15 BB `self` archetype must read S15| stack-prefixed blueprint branch"
    );

    /* Shared `sample_archetype_action` must return legal actions for every archetype preflop & postflop */
    let full_legal = [
        ALL_IN,
        RAISE_HALF_POT,
        RAISE_THIRD_POT,
        RAISE_MIN,
        CALL_CHECK,
        0,
    ];
    let check_legal = [RAISE_HALF_POT, RAISE_THIRD_POT, RAISE_MIN, CALL_CHECK];
    let mut arch_rng = SmallRng::seed_from_u64(2026);
    for arch in [
        OpponentArchetype::Tag,
        OpponentArchetype::CallingStation,
        OpponentArchetype::Maniac,
        OpponentArchetype::Rock,
        OpponentArchetype::ShoveBot,
        OpponentArchetype::Trapper,
        OpponentArchetype::OverbetAggro,
        OpponentArchetype::SelfPlay,
        OpponentArchetype::Random,
    ] {
        let pf_act = sample_archetype_action(
            arch,
            &OppSpot {
                round: ROUND_PREFLOP,
                hole: &h0,
                board: &[],
                legal: &full_legal,
                to_call: BIG_BLIND,
                pot: BIG_BLIND * 3,
            },
            &mut arch_rng,
        );
        assert!(
            full_legal.contains(&pf_act),
            "illegal preflop action for {arch:?}"
        );

        let post_act = sample_archetype_action(
            arch,
            &OppSpot {
                round: ROUND_FLOP,
                hole: &h1,
                board: &runout[..3],
                legal: &check_legal,
                to_call: 0,
                pot: BIG_BLIND * 6,
            },
            &mut arch_rng,
        );
        assert!(
            check_legal.contains(&post_act),
            "illegal postflop action for {arch:?}"
        );
    }

    /* 8-action street filter & clamped-raise dedup verification */
    let mut pf_game = TexasHoldemGame::new_dealt_with_stack(h0, h1, &runout, 10_000);
    let pf_legal = pf_game.legal_actions();
    assert!(!pf_legal.contains(&RAISE_POT));
    assert!(!pf_legal.contains(&RAISE_OVERBET));
    assert!(pf_legal.contains(&RAISE_HALF_POT));
    assert!(!pf_legal.contains(&ALL_IN));

    pf_game = pf_game.apply_action(CALL_CHECK);
    pf_game = pf_game.apply_action(CALL_CHECK);
    let flop_legal = pf_game.legal_actions();
    assert!(flop_legal.contains(&RAISE_POT));
    assert!(!flop_legal.contains(&RAISE_OVERBET));

    pf_game = pf_game.apply_action(CALL_CHECK);
    pf_game = pf_game.apply_action(CALL_CHECK);
    let turn_legal = pf_game.legal_actions();
    assert!(turn_legal.contains(&RAISE_POT));
    assert!(turn_legal.contains(&RAISE_OVERBET));

    /* After a turn bet (raises == 1), RAISE_POT stays legal while RAISE_OVERBET is filtered out */
    pf_game = pf_game.apply_action(RAISE_MIN);
    let turn_vs_bet = pf_game.legal_actions();
    assert!(turn_vs_bet.contains(&RAISE_POT));
    assert!(!turn_vs_bet.contains(&RAISE_OVERBET));

    /* Tiny stack (2.0 BB): clamped non-allin raises strictly above contribution must dedup into ALL_IN only */
    let short_legal = TexasHoldemGame::new_dealt_with_stack(h0, h1, &runout, 200).legal_actions();
    let short_raises: Vec<u8> = short_legal
        .into_iter()
        .filter(|&a| a >= RAISE_MIN)
        .collect();
    assert_eq!(short_raises, vec![ALL_IN]);
}

#[test]
fn test_leduc_showdown_returns_and_sim_stats_metrics_and_preloaded_benchmark() {
    let j_c = LeducCard {
        rank: LeducRank::Jack,
        suit: LeducSuit::Club,
    };
    let j_d = LeducCard {
        rank: LeducRank::Jack,
        suit: LeducSuit::Diamond,
    };
    let k_c = LeducCard {
        rank: LeducRank::King,
        suit: LeducSuit::Club,
    };
    let k_d = LeducCard {
        rank: LeducRank::King,
        suit: LeducSuit::Diamond,
    };
    let q_c = LeducCard {
        rank: LeducRank::Queen,
        suit: LeducSuit::Club,
    };

    /* Pair beats high card; higher rank beats lower rank; identical rank splits pot */
    assert_eq!(
        LeducGame::showdown_returns(j_c, k_c, j_d, [3, 3]),
        [3.0, -3.0]
    );
    assert_eq!(
        LeducGame::showdown_returns(k_c, j_c, q_c, [5, 5]),
        [5.0, -5.0]
    );
    assert_eq!(
        LeducGame::showdown_returns(k_c, k_d, q_c, [4, 4]),
        [0.0, 0.0]
    );

    /* SimStats BB/100, SE BB/100, and 95% CI + zero/single-sample edge cases */
    let empty_stats = SimStats::new();
    assert_eq!(empty_stats.bb_per_100(100.0), 0.0);
    assert_eq!(empty_stats.se_bb_per_100(100.0), 0.0);
    assert_eq!(empty_stats.ci_95_bb100(100.0), (0.0, 0.0));

    let mut single_stats = SimStats::new();
    single_stats.record(50.0);
    assert!((single_stats.bb_per_100(100.0) - 50.0).abs() < 1e-9);
    assert_eq!(single_stats.se_bb_per_100(100.0), 0.0);

    let mut stats = SimStats::new();
    for x in [100.0, -100.0, 200.0, 0.0] {
        stats.record(x);
    }
    let avg_bb100 = stats.bb_per_100(100.0);
    let se_bb100 = stats.se_bb_per_100(100.0);
    let (ci_lo, ci_hi) = stats.ci_95_bb100(100.0);
    assert!((avg_bb100 - 50.0).abs() < 1e-9);
    assert!(se_bb100.is_finite() && se_bb100 > 0.0);
    assert!((ci_lo - (avg_bb100 - 1.96 * se_bb100)).abs() < 1e-9);
    assert!((ci_hi - (avg_bb100 + 1.96 * se_bb100)).abs() < 1e-9);

    /* run_holdem_benchmark_preloaded deterministic duplicate run */
    let empty_strat: lil_poker_mccfr::sim::holdem::HoldemStrategy = HashMap::new();
    let idx = StrategyLookupIndex::build_from_map(&empty_strat);
    let res = run_holdem_benchmark_preloaded(
        &HoldemBenchmarkConfig {
            total_episodes: 4,
            duplicate_mode: true,
            opp_archetype: OpponentArchetype::Tag,
            quiet: true,
            seed: Some(42),
            ..Default::default()
        },
        Some(&empty_strat),
        Some(&idx),
        None,
    );
    assert_eq!(res.total_deals, 4);
    assert_eq!(res.total_hands, 8);
    assert_eq!(res.deal_net_chips.len(), 4);
    assert!(res.win_rate_bb100.is_finite() && res.se_bb100.is_finite());

    let res2 = run_holdem_benchmark_preloaded(
        &HoldemBenchmarkConfig {
            total_episodes: 4,
            duplicate_mode: true,
            opp_archetype: OpponentArchetype::Tag,
            quiet: true,
            seed: Some(42),
            ..Default::default()
        },
        Some(&empty_strat),
        Some(&idx),
        None,
    );
    assert_eq!(res2.deal_net_chips, res.deal_net_chips);
    assert!((res2.win_rate_bb100 - res.win_rate_bb100).abs() < 1e-12);
}

#[test]
fn test_elo_tournament_is_order_invariant_and_self_symmetric() {
    struct TempFileGuard(std::path::PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let pid = std::process::id();
    let dir = std::env::temp_dir();
    let file_a = TempFileGuard(dir.join(format!("lil_poker_elo_a_{pid}.json")));
    let file_b = TempFileGuard(dir.join(format!("lil_poker_elo_b_{pid}.json")));
    std::fs::write(
        &file_a.0,
        r#"{"P:AA/":[0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0],"P:KK/":[0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0],"P:AKo/":[0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0]}"#,
    )
    .expect("write temp strategy A");
    std::fs::write(
        &file_b.0,
        r#"{"P:AA/":[0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0],"P:KK/":[0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0],"P:AKo/":[0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0]}"#,
    )
    .expect("write temp strategy B");

    let path_a = file_a.0.to_string_lossy().to_string();
    let path_b = file_b.0.to_string_lossy().to_string();

    /* Self-match must be exactly zero-edge and 1500.0 Elo for both entries */
    let self_entries = run_holdem_elo_tournament(&EloTournamentConfig {
        model_paths: &[path_a.clone(), path_a.clone()],
        deals_per_pair: 8,
        exploit_factor: 0.0,
        base_seed: Some(42),
        quiet: true,
        ..Default::default()
    });
    assert_eq!(self_entries.len(), 2);
    for entry in &self_entries {
        assert!(
            entry.avg_bb100.abs() < 1e-12,
            "expected zero self-play edge, got {}",
            entry.avg_bb100
        );
        assert!(
            (entry.rating - 1500.0).abs() < 1e-9,
            "expected 1500.0 self-play Elo, got {}",
            entry.rating
        );
    }

    /* Order [A, B] vs [B, A] must yield identical ratings and edges per model path */
    let ab_paths = [path_a.clone(), path_b.clone()];
    let ba_paths = [path_b.clone(), path_a.clone()];
    let entries_ab = run_holdem_elo_tournament(&EloTournamentConfig {
        model_paths: &ab_paths,
        deals_per_pair: 8,
        exploit_factor: 0.0,
        base_seed: Some(42),
        quiet: true,
        ..Default::default()
    });
    let entries_ba = run_holdem_elo_tournament(&EloTournamentConfig {
        model_paths: &ba_paths,
        deals_per_pair: 8,
        exploit_factor: 0.0,
        base_seed: Some(42),
        quiet: true,
        ..Default::default()
    });
    assert_eq!(entries_ab.len(), 2);
    assert_eq!(entries_ba.len(), 2);

    for p in [&path_a, &path_b] {
        let e1 = entries_ab
            .iter()
            .find(|e| &e.path == p)
            .expect("missing model in [A, B]");
        let e2 = entries_ba
            .iter()
            .find(|e| &e.path == p)
            .expect("missing model in [B, A]");
        assert!(
            (e1.avg_bb100 - e2.avg_bb100).abs() < 1e-12,
            "order mismatch avg_bb100 for {p}: {} vs {}",
            e1.avg_bb100,
            e2.avg_bb100
        );
        assert!(
            (e1.rating - e2.rating).abs() < 1e-9,
            "order mismatch rating for {p}: {} vs {}",
            e1.rating,
            e2.rating
        );
    }
}
