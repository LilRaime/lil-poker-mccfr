use super::{combo_weight, remaining_deck_excluding};
use lil_poker_mccfr::{
    cfr::{
        OppStreetProfile, OpponentReachDistribution, ReachRequest, SubgameContext, SubgameRequest,
        SubgameSolver, fallback::get_postflop_fallback_by_bucket,
    },
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT,
            SMALL_BLIND, SUBGAME_BET_PRESSURE, SUBGAME_FLOP_TRIGGER_POT, SUBGAME_POT_LG,
        },
        holdem::{Card, Rank, Suit},
    },
};

#[test]
fn test_subgame_solver_adaptive_budget() {
    let solver = SubgameSolver::new(2000);
    assert!(solver.adaptive);

    /* 1. Small pot on flop -> scaled down for rapid response */
    let small_budget = solver.compute_budget(2, [SMALL_BLIND, SMALL_BLIND], 0);
    assert!(
        small_budget < 2000,
        "Small pot should use less than base budget, got {small_budget}"
    );

    /* 2. Big pot on river -> scaled up for maximum precision */
    let big_river_budget = solver.compute_budget(4, [SUBGAME_POT_LG / 2, SUBGAME_POT_LG / 2], 0);
    assert!(
        big_river_budget > 2000,
        "Big river pot should exceed base budget, got {big_river_budget}"
    );
    assert!(
        big_river_budget >= 4000,
        "Big river pot should get >= 4000 iters, got {big_river_budget}"
    );

    /* 3. Facing bet -> precision boost */
    let facing_bet_budget =
        solver.compute_budget(3, [SUBGAME_BET_PRESSURE, SUBGAME_BET_PRESSURE * 2], 0);
    let passive_budget = solver.compute_budget(3, [SUBGAME_BET_PRESSURE, SUBGAME_BET_PRESSURE], 0);
    assert!(
        facing_bet_budget > passive_budget,
        "Facing bet budget ({facing_bet_budget}) should exceed passive budget ({passive_budget})"
    );

    /* 4. Non-adaptive solver should always return base iterations */
    let fixed_solver = solver.with_adaptive(false);
    assert_eq!(fixed_solver.compute_budget(4, [500, 500], 0), 2000);
    assert_eq!(fixed_solver.compute_budget(2, [10, 10], 0), 2000);
}

fn assert_turn_nut_straight_subgame(threads: usize) {
    let hole = [
        Card::new(Rank::Ace, Suit::Spades),
        Card::new(Rank::King, Suit::Spades),
    ];
    let board = [
        Card::new(Rank::Queen, Suit::Hearts),
        Card::new(Rank::Jack, Suit::Hearts),
        Card::new(Rank::Ten, Suit::Clubs),
        Card::new(Rank::Two, Suit::Diamonds),
    ];
    let history_dummy = [vec![1u8, 2u8], vec![1u8], vec![], vec![]];

    let solver = SubgameSolver::new(400).with_threads(threads);
    assert_eq!(solver.threads, threads);

    let probs = solver.solve(
        &SubgameRequest {
            hole,
            board: &board,
            contributions: [200, 240],
            raises_this_round: 1,
            ..Default::default()
        },
        &history_dummy,
        None,
    );
    assert_eq!(probs.len(), 6);
    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-4,
        "Subgame probs (threads={threads}) must sum to 1.0, got {sum}"
    );
    /* Nut straight in position facing small bet should have very low fold probability */
    assert!(
        probs[FOLD as usize] < 0.15,
        "Nut straight should rarely fold (threads={threads}), got fold prob {}",
        probs[FOLD as usize]
    );
}

#[test]
fn test_subgame_solver_multithreaded() {
    assert_turn_nut_straight_subgame(4);
}

#[test]
fn test_subgame_solver_single_threaded() {
    assert_turn_nut_straight_subgame(1);
}

#[test]
fn test_bet_size_aware_reach_and_depth_limited_subgame() {
    let card = |rank, suit| Card { rank, suit };
    let hole = [card(Rank::Ace, Suit::Spades), card(Rank::Ace, Suit::Hearts)];
    /* Paired board: 7d 7c 3s */
    let board = [
        card(Rank::Seven, Suit::Diamonds),
        card(Rank::Seven, Suit::Clubs),
        card(Rank::Three, Suit::Spades),
    ];
    let used = [hole[0], hole[1], board[0], board[1], board[2]];
    let remaining = remaining_deck_excluding(&used);

    /* Opponent shoves ALL_IN (5) on Flop vs min-bets RAISE_MIN (2) */
    let hist_min = [vec![2u8, 1u8], vec![2u8], vec![], vec![]];
    let hist_shove = [vec![2u8, 1u8], vec![5u8], vec![], vec![]];

    let dist_min = OpponentReachDistribution::build(
        &ReachRequest {
            remaining_deck: &remaining,
            board: &board,
            round: 2,
            target_player: Some(0),
            active_player: Some(1),
            ..Default::default()
        },
        &hist_min,
    );
    let dist_shove = OpponentReachDistribution::build(
        &ReachRequest {
            remaining_deck: &remaining,
            board: &board,
            round: 2,
            target_player: Some(0),
            active_player: Some(1),
            ..Default::default()
        },
        &hist_shove,
    );

    /* Unimproved King-Ten offsuit on 7-7-3 board must be treated as air (not One Pair),
     * and weighted even lower against an ALL_IN shove than against a min-bet */
    let w_kt_min = combo_weight(
        &dist_min,
        card(Rank::King, Suit::Spades),
        card(Rank::Ten, Suit::Hearts),
    );
    let w_kt_shove = combo_weight(
        &dist_shove,
        card(Rank::King, Suit::Spades),
        card(Rank::Ten, Suit::Hearts),
    );
    assert!(
        w_kt_shove < w_kt_min,
        "All-in shove must polarize air weight lower ({w_kt_shove}) than min-bet ({w_kt_min})"
    );

    /* Depth-limited subgame solver with max_depth_streets = 1 */
    let solver = SubgameSolver::new(200).with_max_depth_streets(1);
    assert_eq!(solver.max_depth_streets, 1);
    let probs = solver.solve(
        &SubgameRequest {
            hole,
            board: &board,
            round: 2,
            my_player: 1,
            contributions: [300, 200],
            raises_this_round: 1,
            ..Default::default()
        },
        &hist_min,
        None,
    );
    let sum: f64 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-4);
}

#[test]
fn test_subgame_child_prior_and_symmetric_hero_reach() {
    let legal = [
        FOLD,
        CALL_CHECK,
        RAISE_MIN,
        RAISE_THIRD_POT,
        RAISE_HALF_POT,
        ALL_IN,
    ];
    /* Strong postflop bucket facing zero bet should put zero mass on FOLD and favor betting/checking */
    let strong_prior = get_postflop_fallback_by_bucket(70, 3, 0, 1000, &legal);
    assert_eq!(strong_prior[FOLD as usize], 0.0);
    assert!(
        strong_prior[RAISE_THIRD_POT as usize] + strong_prior[RAISE_HALF_POT as usize]
            > strong_prior[CALL_CHECK as usize],
        "Strong postflop bucket prior must favor value-betting over pure check: {strong_prior:?}"
    );

    /* Weak postflop bucket facing a full pot bet should favor FOLD over ALL_IN */
    let air_prior = get_postflop_fallback_by_bucket(2, 3, 1000, 1000, &legal);
    assert!(
        air_prior[FOLD as usize] > air_prior[ALL_IN as usize] * 5.0,
        "Weak postflop bucket facing a full-pot bet must fold far more than jam: {air_prior:?}"
    );

    /* Now solve a Turn subgame with symmetric 50/50 hero_reach sampling under a modest budget */
    let hero_hole = [
        Card::new(Rank::Ace, Suit::Spades),
        Card::new(Rank::King, Suit::Spades),
    ];
    let board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::King, Suit::Clubs),
        Card::new(Rank::Seven, Suit::Diamonds),
        Card::new(Rank::Two, Suit::Spades),
    ];
    let history = [vec![1u8, 1u8], vec![1u8, 1u8], vec![], vec![]];

    let solver = SubgameSolver::new(250);
    let mut ctx = SubgameContext::new();
    let probs = solver.solve(
        &SubgameRequest {
            hole: hero_hole,
            board: &board,
            contributions: [2000, 2000],
            ..Default::default()
        },
        &history,
        Some(&mut ctx),
    );

    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-6,
        "Solver probs must sum to 1.0, got {sum}"
    );
    let value_bet_prob = probs[RAISE_MIN as usize]
        + probs[RAISE_THIRD_POT as usize]
        + probs[RAISE_HALF_POT as usize]
        + probs[ALL_IN as usize];
    assert!(
        probs[FOLD as usize] < 0.01
            && value_bet_prob > 0.45
            && value_bet_prob > probs[CALL_CHECK as usize]
            && (1..=5usize).map(|i| probs[i]).sum::<f64>() > 0.99,
        "Top two pair checked to on Turn should never fold and lean toward value betting: {probs:?}"
    );
}

#[test]
fn test_subgame_filters_extreme_overbet_allin() {
    let hole_flush = [
        Card::new(Rank::Four, Suit::Diamonds),
        Card::new(Rank::Ten, Suit::Diamonds),
    ];
    let board_flush = [
        Card::new(Rank::Ace, Suit::Diamonds),
        Card::new(Rank::Three, Suit::Clubs),
        Card::new(Rank::Nine, Suit::Diamonds),
        Card::new(Rank::Seven, Suit::Diamonds),
    ];
    let history = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![CALL_CHECK],
        vec![],
    ];
    let solver = SubgameSolver::new(200).with_stack_size(10000);
    let probs = solver.solve(
        &SubgameRequest {
            hole: hole_flush,
            board: &board_flush,
            contributions: [200, 200],
            ..Default::default()
        },
        &history,
        None,
    );
    assert!(
        probs[ALL_IN as usize] < 1e-6,
        "SubgameSolver must filter extreme >3x pot ALL_IN shoves from tree/root: {probs:?}"
    );
    assert!(
        probs[RAISE_THIRD_POT as usize] + probs[RAISE_HALF_POT as usize] > 0.30,
        "Turn flush should value-bet with standard sizing instead of checking/shoving: {probs:?}"
    );
}

#[test]
fn test_subgame_street_profile_node_locking_and_carryover() {
    let hole = [
        Card::new(Rank::Ten, Suit::Clubs),
        Card::new(Rank::Nine, Suit::Clubs),
    ];
    let board_flop = [
        Card::new(Rank::King, Suit::Spades),
        Card::new(Rank::Seven, Suit::Diamonds),
        Card::new(Rank::Two, Suit::Hearts),
    ];
    let board_turn = [
        board_flop[0],
        board_flop[1],
        board_flop[2],
        Card::new(Rank::Jack, Suit::Clubs),
    ];
    let board_river = [
        board_turn[0],
        board_turn[1],
        board_turn[2],
        board_turn[3],
        Card::new(Rank::Four, Suit::Diamonds),
    ];
    let hist_flop = [vec![RAISE_MIN, CALL_CHECK], vec![], vec![], vec![]];
    let hist_river = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![RAISE_THIRD_POT, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
    ];

    /* 1. Context carries posterior 1326-combo reach from Flop -> River and clears cleanly on reset_hand */
    let solver = SubgameSolver::new(150);
    let mut ctx = SubgameContext::new();
    let _ = solver.solve(
        &SubgameRequest {
            hole,
            board: &board_flop,
            round: 2,
            contributions: [800, 800],
            ..Default::default()
        },
        &hist_flop,
        Some(&mut ctx),
    );
    assert_eq!(ctx.last_opp_reach.as_ref().map(|r| r.round), Some(2));
    let _ = solver.solve(
        &SubgameRequest {
            hole,
            board: &board_river,
            round: 4,
            contributions: [1400, 1400],
            ..Default::default()
        },
        &hist_river,
        Some(&mut ctx),
    );
    assert_eq!(ctx.last_opp_reach.as_ref().map(|r| r.round), Some(4));
    ctx.reset_hand();
    assert!(ctx.last_opp_reach.is_none() && ctx.last_hero_reach.is_none());

    /* 2. Node-locking with OppStreetProfile: bluff with missed T9s more often vs over-folding River nit */
    let nl_solver = SubgameSolver::new(400).with_threads(1);
    let high_fold_prof = OppStreetProfile {
        river_fold_to_bet: Some(0.90),
        postflop_raise_rate: Some(0.08),
        ..Default::default()
    };
    let station_prof = OppStreetProfile {
        river_fold_to_bet: Some(0.05),
        postflop_raise_rate: Some(0.15),
        ..Default::default()
    };

    let p_vs_folder = nl_solver.solve(
        &SubgameRequest {
            hole,
            board: &board_river,
            round: 4,
            contributions: [1400, 1400],
            opp_profile: Some(high_fold_prof),
            ..Default::default()
        },
        &hist_river,
        None,
    );
    let p_vs_station = nl_solver.solve(
        &SubgameRequest {
            hole,
            board: &board_river,
            round: 4,
            contributions: [1400, 1400],
            opp_profile: Some(station_prof),
            ..Default::default()
        },
        &hist_river,
        None,
    );
    let bet_folder: f64 = p_vs_folder[2..=5].iter().sum();
    let bet_station: f64 = p_vs_station[2..=5].iter().sum();
    assert!(
        bet_folder > bet_station,
        "Node-locking against 90% river folder should bet missed bluff ({bet_folder:.3}) more often than vs 5% folder ({bet_station:.3})"
    );
}

#[test]
fn test_subgame_multi_policy_continuation_leaves_and_srp_flop() {
    assert_eq!(SUBGAME_FLOP_TRIGGER_POT, BIG_BLIND * 8);

    let board_flop = [
        Card::new(Rank::Nine, Suit::Spades),
        Card::new(Rank::Six, Suit::Spades),
        Card::new(Rank::Two, Suit::Diamonds),
    ];
    let nfd_overcards = [
        Card::new(Rank::Ace, Suit::Spades),
        Card::new(Rank::King, Suit::Spades),
    ];
    let air_hand = [
        Card::new(Rank::Seven, Suit::Clubs),
        Card::new(Rank::Three, Suit::Hearts),
    ];
    let hist_srp_flop = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK],
        vec![],
        vec![],
    ];

    /* 1. SRP Flop (5 BB pot = [250, 250]): NFD + two overcards facing small flop bet must continue
     * more often than pure air under depth-limited multi-policy continuation leaves */
    let srp_solver = SubgameSolver::new(300).with_threads(1);
    let p_nfd = srp_solver.solve(
        &SubgameRequest {
            hole: nfd_overcards,
            board: &board_flop,
            round: 2,
            my_player: 0,
            contributions: [250, 400],
            raises_this_round: 1,
            ..Default::default()
        },
        &hist_srp_flop,
        None,
    );
    let p_air = srp_solver.solve(
        &SubgameRequest {
            hole: air_hand,
            board: &board_flop,
            round: 2,
            my_player: 0,
            contributions: [250, 400],
            raises_this_round: 1,
            ..Default::default()
        },
        &hist_srp_flop,
        None,
    );
    assert!((p_nfd.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    assert!(p_nfd.iter().all(|x| x.is_finite()));
    assert!(
        p_nfd[FOLD as usize] < 0.08 && p_nfd[FOLD as usize] < p_air[FOLD as usize],
        "NFD+2OC on SRP flop must rarely fold ({:.3}) and fold less than air ({:.3})",
        p_nfd[FOLD as usize],
        p_air[FOLD as usize]
    );

    /* 2. Turn depth-1 multi-policy continuation leaf with extended nut-flush-blocker river cutoff
     * remains finite and normalized in both single-thread and multi-thread runs */
    let turn_board = [
        Card::new(Rank::King, Suit::Spades),
        Card::new(Rank::Nine, Suit::Spades),
        Card::new(Rank::Four, Suit::Spades),
        Card::new(Rank::Seven, Suit::Clubs),
    ];
    let blocker_hand = [
        Card::new(Rank::Ace, Suit::Spades),
        Card::new(Rank::Two, Suit::Diamonds),
    ];
    let hist_turn = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
        vec![],
    ];
    for threads in [1usize, 4usize] {
        let turn_solver = SubgameSolver::new(250)
            .with_threads(threads)
            .with_max_depth_streets(1);
        let p_turn = turn_solver.solve(
            &SubgameRequest {
                hole: blocker_hand,
                board: &turn_board,
                round: 3,
                my_player: 0,
                contributions: [800, 800],
                ..Default::default()
            },
            &hist_turn,
            None,
        );
        assert!((p_turn.iter().sum::<f64>() - 1.0).abs() < 1e-6);
        assert!(p_turn.iter().all(|x| x.is_finite()));
    }
}

#[test]
fn test_flop_two_street_depth_limited_differentiation() {
    let board_flop = [
        Card::new(Rank::King, Suit::Spades),
        Card::new(Rank::Nine, Suit::Hearts),
        Card::new(Rank::Four, Suit::Clubs),
    ];
    let strong_hand = [
        Card::new(Rank::King, Suit::Hearts),
        Card::new(Rank::King, Suit::Diamonds),
    ];
    let air_hand = [
        Card::new(Rank::Six, Suit::Diamonds),
        Card::new(Rank::Two, Suit::Spades),
    ];
    let hist_open = [vec![RAISE_MIN, CALL_CHECK], vec![], vec![], vec![]];
    let hist_bet = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![RAISE_HALF_POT],
        vec![],
        vec![],
    ];
    let solver = SubgameSolver::new(240).with_max_depth_streets(2);

    let p_strong = solver.solve(
        &SubgameRequest {
            hole: strong_hand,
            board: &board_flop,
            round: 2,
            my_player: 0,
            contributions: [800, 800],
            ..Default::default()
        },
        &hist_open,
        None,
    );
    let p_air = solver.solve(
        &SubgameRequest {
            hole: air_hand,
            board: &board_flop,
            round: 2,
            my_player: 0,
            contributions: [800, 1400],
            raises_this_round: 1,
            ..Default::default()
        },
        &hist_bet,
        None,
    );

    assert!((p_strong.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    assert!((p_air.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    assert!(p_strong.iter().all(|x| x.is_finite()) && p_air.iter().all(|x| x.is_finite()));
    let l1: f64 = p_strong
        .iter()
        .zip(p_air.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        l1 > 0.25,
        "2-street flop depth-limited solve should differentiate value vs air facing bet (L1={l1:.3})"
    );
}

#[test]
fn test_subgame_root_convergence_diagnostics() {
    let river_board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::Ten, Suit::Spades),
        Card::new(Rank::Four, Suit::Clubs),
        Card::new(Rank::Two, Suit::Spades),
        Card::new(Rank::Seven, Suit::Diamonds),
    ];
    let hole = [
        Card::new(Rank::Ace, Suit::Spades),
        Card::new(Rank::King, Suit::Clubs),
    ];
    let hist = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![],
        vec![],
        vec![RAISE_THIRD_POT],
    ];
    let solver = SubgameSolver::new(200).with_adaptive(false);
    let mut ctx = SubgameContext::new();
    let req = SubgameRequest {
        hole,
        board: &river_board,
        round: 4,
        my_player: 1,
        contributions: [800, 400],
        raises_this_round: 1,
        ..Default::default()
    };
    let report = solver
        .evaluate_root_convergence::<_, std::collections::HashMap<String, Vec<f64>>>(
            &req,
            &hist,
            None,
            Some(&mut ctx),
        );
    assert_eq!(report.iterations, 200);
    assert!(report.root_ev_chips.is_finite());
    assert!(report.best_response_ev_chips.is_finite());
    assert!(report.best_response_ev_chips >= report.root_ev_chips - 1e-6);
    assert!(report.root_regret_bb >= 0.0 && report.root_regret_bb.is_finite());
    assert!(report.solve_ms >= 0.0 && report.solve_ms.is_finite());

    /* Exact deterministic River solver checks: determinism, air fold vs pot bet, TPTK defense */
    let river_solver = SubgameSolver::new(800).with_adaptive(false);
    let air_hole = [
        Card::new(Rank::Queen, Suit::Spades),
        Card::new(Rank::Jack, Suit::Spades),
    ];
    let air_hist = [vec![RAISE_MIN, CALL_CHECK], vec![], vec![RAISE_MIN], vec![]];
    let air_req = SubgameRequest {
        hole: air_hole,
        board: &river_board,
        round: 4,
        my_player: 1,
        contributions: [BIG_BLIND * 10, BIG_BLIND * 5],
        raises_this_round: 1,
        opp_vpip: Some(0.35),
        opp_pfr: Some(0.25),
        opp_aggression: Some(1.5),
        opp_profile: None,
    };
    let probs1 = river_solver.solve(&air_req, &air_hist, None);
    let probs2 = river_solver.solve(&air_req, &air_hist, None);
    for (a, b) in probs1.iter().zip(probs2.iter()) {
        assert!(
            (a - b).abs() < 1e-12,
            "Exact River solve must be deterministic"
        );
    }
    assert!(
        probs1[FOLD as usize] > 0.85,
        "River air QsJs vs pot bet must fold > 0.85, got {:.3} ({probs1:?})",
        probs1[FOLD as usize]
    );
    let air_report = river_solver
        .evaluate_root_convergence::<_, std::collections::HashMap<String, Vec<f64>>>(
            &air_req, &air_hist, None, None,
        );
    assert!(
        air_report.root_regret_bb < 1.0,
        "Exact River air root regret must be < 1.0 BB, got {:.3}",
        air_report.root_regret_bb
    );

    let tptk_req = SubgameRequest { hole, ..air_req };
    let probs_tptk = river_solver.solve(&tptk_req, &air_hist, None);
    assert!(
        probs_tptk[FOLD as usize] < 0.25,
        "River TPTK AsKc vs pot bet must fold < 0.25, got {:.3} ({probs_tptk:?})",
        probs_tptk[FOLD as usize]
    );
    let tptk_report = river_solver
        .evaluate_root_convergence::<_, std::collections::HashMap<String, Vec<f64>>>(
            &tptk_req, &air_hist, None, None,
        );
    assert!(
        tptk_report.root_regret_bb < 1.5,
        "Exact River TPTK root regret must be < 1.5 BB, got {:.3}",
        tptk_report.root_regret_bb
    );

    /* Exact deterministic Turn 2-street solver checks: bit-identical determinism & low regret */
    let turn_board = &river_board[..4];
    let turn_solver = SubgameSolver::new(1600).with_adaptive(false);
    let turn_req = SubgameRequest {
        hole,
        board: turn_board,
        round: 3,
        my_player: 0,
        contributions: [400, 400],
        raises_this_round: 0,
        ..Default::default()
    };
    let turn_hist = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
        vec![],
    ];
    let tp1 = turn_solver.solve(&turn_req, &turn_hist, None);
    let tp2 = turn_solver.solve(&turn_req, &turn_hist, None);
    for (a, b) in tp1.iter().zip(tp2.iter()) {
        assert!(
            (a - b).abs() < 1e-12,
            "Exact Turn solve must be deterministic"
        );
    }
    let turn_report = turn_solver
        .evaluate_root_convergence::<_, std::collections::HashMap<String, Vec<f64>>>(
            &turn_req, &turn_hist, None, None,
        );
    assert!(
        turn_report.root_regret_bb < 1.0,
        "Exact Turn root regret must be < 1.0 BB, got {:.3}",
        turn_report.root_regret_bb
    );

    /* Multi-threaded Flop solver must produce bit-identical deterministic results across runs */
    let flop_board = &river_board[..3];
    let mt_flop_solver = SubgameSolver::new(800).with_adaptive(false).with_threads(4);
    let flop_req = SubgameRequest {
        hole,
        board: flop_board,
        round: 2,
        my_player: 0,
        contributions: [250, 250],
        raises_this_round: 0,
        ..Default::default()
    };
    let flop_hist = [vec![RAISE_MIN, CALL_CHECK], vec![], vec![], vec![]];
    let fp1 = mt_flop_solver.solve(&flop_req, &flop_hist, None);
    let fp2 = mt_flop_solver.solve(&flop_req, &flop_hist, None);
    for (a, b) in fp1.iter().zip(fp2.iter()) {
        assert!(
            (a - b).abs() < 1e-12,
            "Parallel/exact Flop solve must be deterministic across runs"
        );
    }

    /* Exact deterministic Flop SRP and Flop 3-Bet root convergence must be < 1.0 BB */
    let srp_flop_board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::Ten, Suit::Spades),
        Card::new(Rank::Four, Suit::Clubs),
    ];
    let srp_req = SubgameRequest {
        hole,
        board: &srp_flop_board,
        round: 2,
        my_player: 0,
        contributions: [250, 250],
        raises_this_round: 0,
        ..Default::default()
    };
    let three_bet_flop_board = [
        Card::new(Rank::Ten, Suit::Diamonds),
        Card::new(Rank::Eight, Suit::Spades),
        Card::new(Rank::Two, Suit::Diamonds),
    ];
    let tb_req = SubgameRequest {
        hole: [
            Card::new(Rank::Queen, Suit::Diamonds),
            Card::new(Rank::Jack, Suit::Diamonds),
        ],
        board: &three_bet_flop_board,
        round: 2,
        my_player: 0,
        contributions: [900, 900],
        raises_this_round: 0,
        ..Default::default()
    };
    let flop_exact_solver = SubgameSolver::new(2500).with_adaptive(false);
    for (req_f, hist_f, label) in [
        (
            &srp_req,
            &[vec![RAISE_MIN, CALL_CHECK], vec![], vec![], vec![]],
            "Flop SRP",
        ),
        (
            &tb_req,
            &[
                vec![RAISE_MIN, RAISE_THIRD_POT, CALL_CHECK],
                vec![],
                vec![],
                vec![],
            ],
            "Flop 3-Bet",
        ),
    ] {
        let rep = flop_exact_solver
            .evaluate_root_convergence::<_, std::collections::HashMap<String, Vec<f64>>>(
                req_f, hist_f, None, None,
            );
        assert!(
            rep.root_regret_bb < 1.0,
            "Exact {label} root regret must be < 1.0 BB, got {:.3}",
            rep.root_regret_bb
        );
    }

    /* Card-removal blocker effect on 3-spade river differentiates As blocker from non-blocker Ac */
    let flush_river = [
        Card::new(Rank::King, Suit::Spades),
        Card::new(Rank::Nine, Suit::Spades),
        Card::new(Rank::Four, Suit::Spades),
        Card::new(Rank::Seven, Suit::Hearts),
        Card::new(Rank::Three, Suit::Diamonds),
    ];
    let blocker_req = SubgameRequest {
        hole: [
            Card::new(Rank::Ace, Suit::Spades),
            Card::new(Rank::Two, Suit::Diamonds),
        ],
        board: &flush_river,
        round: 4,
        my_player: 0,
        contributions: [600, 600],
        raises_this_round: 0,
        ..Default::default()
    };
    let non_blocker_req = SubgameRequest {
        hole: [
            Card::new(Rank::Ace, Suit::Clubs),
            Card::new(Rank::Two, Suit::Diamonds),
        ],
        ..blocker_req
    };
    let b_hist = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
    ];
    let p_blk = river_solver.solve(&blocker_req, &b_hist, None);
    let p_noblk = river_solver.solve(&non_blocker_req, &b_hist, None);
    let l1_blk: f64 = p_blk
        .iter()
        .zip(p_noblk.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        (p_blk.iter().sum::<f64>() - 1.0).abs() < 1e-6 && l1_blk > 1e-4,
        "Nut flush blocker As2d must differ from Ac2d on 3-spade river (L1={l1_blk:.5})"
    );
}
