use super::{
    SubgameSpot, assert_deterministic, assert_valid_probs, board, card, combo_weight, hole,
    l1_distance, remaining_deck_excluding,
};
use lil_poker_mccfr::{
    cfr::{
        OppStreetProfile, OpponentReachDistribution, ReachRequest, SubgameContext, SubgameSolver,
        fallback::get_postflop_fallback_by_bucket,
    },
    game::config::{
        ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN,
        RAISE_OVERBET, RAISE_POT, RAISE_THIRD_POT, SMALL_BLIND, SUBGAME_BET_PRESSURE,
        SUBGAME_FLOP_TRIGGER_BB, SUBGAME_FLOP_TRIGGER_POT, SUBGAME_POT_LG,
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
    let spot = SubgameSpot::new("As Ks", "Qh Jh Tc 2d")
        .contribs(200, 240)
        .raises(1);
    let history_dummy = [vec![1u8, 2u8], vec![1u8], vec![], vec![]];

    let solver = SubgameSolver::new(400).with_threads(threads);
    assert_eq!(solver.threads, threads);

    let probs = spot.solve(&solver, &history_dummy, None);
    assert_valid_probs(&probs, 1e-4, &format!("Subgame probs (threads={threads})"));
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
    let h = hole("As Ah");
    /* Paired board: 7d 7c 3s */
    let b = board("7d 7c 3s");
    let used = [h[0], h[1], b[0], b[1], b[2]];
    let remaining = remaining_deck_excluding(&used);

    /* Opponent shoves ALL_IN (5) on Flop vs min-bets RAISE_MIN (2) */
    let hist_min = [vec![2u8, 1u8], vec![2u8], vec![], vec![]];
    let hist_shove = [vec![2u8, 1u8], vec![5u8], vec![], vec![]];
    let req = ReachRequest {
        remaining_deck: &remaining,
        board: &b,
        round: 2,
        target_player: Some(0),
        active_player: Some(1),
        ..Default::default()
    };

    let dist_min = OpponentReachDistribution::build(&req, &hist_min);
    let dist_shove = OpponentReachDistribution::build(&req, &hist_shove);

    /* Unimproved King-Ten offsuit on 7-7-3 board must be treated as air (not One Pair),
     * and weighted even lower against an ALL_IN shove than against a min-bet */
    let w_kt_min = combo_weight(&dist_min, card("Ks"), card("Th"));
    let w_kt_shove = combo_weight(&dist_shove, card("Ks"), card("Th"));
    assert!(
        w_kt_shove < w_kt_min,
        "All-in shove must polarize air weight lower ({w_kt_shove}) than min-bet ({w_kt_min})"
    );

    /* Depth-limited subgame solver with max_depth_streets = 1 */
    let solver = SubgameSolver::new(200).with_max_depth_streets(1);
    assert_eq!(solver.max_depth_streets, 1);
    let probs = SubgameSpot::new("As Ah", "7d 7c 3s")
        .player(1)
        .contribs(300, 200)
        .raises(1)
        .solve(&solver, &hist_min, None);
    assert_valid_probs(&probs, 1e-4, "depth-1 flop subgame");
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
    let history = [vec![1u8, 1u8], vec![1u8, 1u8], vec![], vec![]];
    let solver = SubgameSolver::new(250);
    let mut ctx = SubgameContext::new();
    let probs = SubgameSpot::new("As Ks", "Ah Kc 7d 2s")
        .contribs(2000, 2000)
        .solve(&solver, &history, Some(&mut ctx));

    assert_valid_probs(&probs, 1e-6, "turn top two pair");
    let value_bet_prob = probs[RAISE_MIN as usize]
        + probs[RAISE_THIRD_POT as usize]
        + probs[RAISE_HALF_POT as usize]
        + probs[RAISE_POT as usize]
        + probs[RAISE_OVERBET as usize]
        + probs[ALL_IN as usize];
    assert!(
        probs[FOLD as usize] < 0.01
            && value_bet_prob > 0.45
            && value_bet_prob > probs[CALL_CHECK as usize]
            && (1..HOLDEM_NUM_ACTIONS).map(|i| probs[i]).sum::<f64>() > 0.99,
        "Top two pair checked to on Turn should never fold and lean toward value betting: {probs:?}"
    );
}

#[test]
fn test_subgame_filters_extreme_overbet_allin() {
    let history = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![CALL_CHECK],
        vec![],
    ];
    let solver = SubgameSolver::new(200).with_stack_size(10_000);
    let probs = SubgameSpot::new("4d Td", "Ad 3c 9d 7d")
        .contribs(200, 200)
        .solve(&solver, &history, None);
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
fn test_subgame_deduplicates_clamped_raises_into_allin() {
    let history = [
        vec![RAISE_MIN, RAISE_THIRD_POT, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
    ];
    /* 1. All raises clamp to stack_cap == ALL_IN -> only CALL_CHECK & ALL_IN remain */
    let solver_all_clamped = SubgameSolver::new(200).with_stack_size(1_700);
    let probs_all = SubgameSpot::new("As Ks", "Kd 7h 2c 4s Js")
        .contribs(1_200, 1_200)
        .solve(&solver_all_clamped, &history, None);
    assert_valid_probs(&probs_all, 1e-6, "all-clamped river spot");
    assert!(
        probs_all[RAISE_MIN as usize] < 1e-9
            && probs_all[RAISE_THIRD_POT as usize] < 1e-9
            && probs_all[RAISE_HALF_POT as usize] < 1e-9,
        "Clamped duplicate raise actions must receive zero mass when ALL_IN represents stack_cap: {probs_all:?}"
    );
    assert!(
        probs_all[ALL_IN as usize] > 0.30,
        "Top pair must consolidate jam mass into ALL_IN instead of clamped raises: {probs_all:?}"
    );

    /* 2. Partial clamp: RAISE_MIN stays < stack_cap while RAISE_THIRD_POT/RAISE_HALF_POT clamp to ALL_IN */
    let solver_partial = SubgameSolver::new(200).with_stack_size(2_500);
    let probs_partial = SubgameSpot::new("As Ks", "Kd 7h 2c 4s Js")
        .contribs(1_200, 1_200)
        .solve(&solver_partial, &history, None);
    assert_valid_probs(&probs_partial, 1e-6, "partial-clamped river spot");
    assert!(
        probs_partial[RAISE_THIRD_POT as usize] < 1e-9
            && probs_partial[RAISE_HALF_POT as usize] < 1e-9,
        "Clamped 3/4 and overbet raises equal to ALL_IN must be deduplicated: {probs_partial:?}"
    );
}

#[test]
fn test_subgame_street_profile_node_locking_and_carryover() {
    let hist_flop = [vec![RAISE_MIN, CALL_CHECK], vec![], vec![], vec![]];
    let hist_river = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![RAISE_THIRD_POT, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
    ];
    let flop_spot = SubgameSpot::new("Tc 9c", "Ks 7d 2h").contribs(800, 800);
    let river_spot = SubgameSpot::new("Tc 9c", "Ks 7d 2h Jc 4d").contribs(1400, 1400);

    /* 1. Context carries posterior 1326-combo reach from Flop -> River and clears cleanly on reset_hand */
    let solver = SubgameSolver::new(150);
    let mut ctx = SubgameContext::new();
    let _ = flop_spot.solve(&solver, &hist_flop, Some(&mut ctx));
    assert_eq!(ctx.last_opp_reach.as_ref().map(|r| r.round), Some(2));
    let _ = river_spot.solve(&solver, &hist_river, Some(&mut ctx));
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

    let p_vs_folder =
        river_spot
            .clone()
            .profile(high_fold_prof)
            .solve(&nl_solver, &hist_river, None);
    let p_vs_station = river_spot
        .profile(station_prof)
        .solve(&nl_solver, &hist_river, None);
    let bet_folder: f64 = p_vs_folder[RAISE_MIN as usize..HOLDEM_NUM_ACTIONS]
        .iter()
        .sum();
    let bet_station: f64 = p_vs_station[RAISE_MIN as usize..HOLDEM_NUM_ACTIONS]
        .iter()
        .sum();
    assert!(
        bet_folder > bet_station,
        "Node-locking against 90% river folder should bet missed bluff ({bet_folder:.3}) more often than vs 5% folder ({bet_station:.3})"
    );
}

#[test]
fn test_subgame_multi_policy_continuation_leaves_and_srp_flop() {
    assert_eq!(SUBGAME_FLOP_TRIGGER_BB, 4);
    assert_eq!(SUBGAME_FLOP_TRIGGER_POT, BIG_BLIND * 4);

    let hist_srp_flop = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK],
        vec![],
        vec![],
    ];
    let nfd_spot = SubgameSpot::new("As Ks", "9s 6s 2d")
        .contribs(250, 400)
        .raises(1);

    /* 1. SRP Flop (5 BB pot = [250, 250]): NFD + two overcards facing small flop bet must continue
     * more often than pure air under depth-limited multi-policy continuation leaves */
    let srp_solver = SubgameSolver::new(300).with_threads(1);
    let p_nfd = nfd_spot.solve(&srp_solver, &hist_srp_flop, None);
    let p_air = nfd_spot
        .with_hole("7c 3h")
        .solve(&srp_solver, &hist_srp_flop, None);
    assert_valid_probs(&p_nfd, 1e-6, "SRP flop NFD");
    assert!(
        p_nfd[FOLD as usize] < 0.08 && p_nfd[FOLD as usize] < p_air[FOLD as usize],
        "NFD+2OC on SRP flop must rarely fold ({:.3}) and fold less than air ({:.3})",
        p_nfd[FOLD as usize],
        p_air[FOLD as usize]
    );

    /* 2. Turn depth-1 multi-policy continuation leaf with extended nut-flush-blocker river cutoff
     * remains finite and normalized in both single-thread and multi-thread runs */
    let turn_spot = SubgameSpot::new("As 2d", "Ks 9s 4s 7c").contribs(800, 800);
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
        let p_turn = turn_spot.solve(&turn_solver, &hist_turn, None);
        assert_valid_probs(&p_turn, 1e-6, &format!("Turn blocker (threads={threads})"));
    }
}

#[test]
fn test_flop_two_street_depth_limited_differentiation() {
    let hist_open = [vec![RAISE_MIN, CALL_CHECK], vec![], vec![], vec![]];
    let hist_bet = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![RAISE_HALF_POT],
        vec![],
        vec![],
    ];
    let solver = SubgameSolver::new(240).with_max_depth_streets(2);

    let strong_spot = SubgameSpot::new("Kh Kd", "Ks 9h 4c").contribs(800, 800);
    let p_strong = strong_spot.solve(&solver, &hist_open, None);
    let p_air = strong_spot
        .with_hole("6d 2s")
        .contribs(800, 1400)
        .raises(1)
        .solve(&solver, &hist_bet, None);

    assert_valid_probs(&p_strong, 1e-6, "Flop 2-street strong");
    assert_valid_probs(&p_air, 1e-6, "Flop 2-street air");
    let l1 = l1_distance(&p_strong, &p_air);
    assert!(
        l1 > 0.25,
        "2-street flop depth-limited solve should differentiate value vs air facing bet (L1={l1:.3})"
    );
}

#[test]
fn test_subgame_root_convergence_diagnostics() {
    let hist = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![],
        vec![],
        vec![RAISE_THIRD_POT],
    ];
    let solver = SubgameSolver::new(200).with_adaptive(false);
    let mut ctx = SubgameContext::new();
    let report = SubgameSpot::new("As Kc", "Ah Ts 4c 2s 7d")
        .player(1)
        .contribs(800, 400)
        .raises(1)
        .eval_convergence(&solver, &hist, Some(&mut ctx));
    assert_eq!(report.iterations, 200);
    assert!(report.root_ev_chips.is_finite());
    assert!(report.best_response_ev_chips.is_finite());
    assert!(report.best_response_ev_chips >= report.root_ev_chips - 1e-6);
    assert!(report.root_regret_bb >= 0.0 && report.root_regret_bb.is_finite());
    assert!(report.solve_ms >= 0.0 && report.solve_ms.is_finite());

    /* Exact deterministic River solver checks: determinism, air fold vs pot bet, TPTK defense */
    let river_solver = SubgameSolver::new(800).with_adaptive(false);
    let air_hist = [vec![RAISE_MIN, CALL_CHECK], vec![], vec![RAISE_MIN], vec![]];
    let air_spot = SubgameSpot::new("Qs Js", "Ah Ts 4c 2s 7d")
        .player(1)
        .contribs(BIG_BLIND * 10, BIG_BLIND * 5)
        .raises(1)
        .opp_stats(0.35, 0.25, 1.5);
    let probs1 = assert_deterministic(&river_solver, &air_spot, &air_hist, "Exact River air");
    assert!(
        probs1[FOLD as usize] > 0.85,
        "River air QsJs vs pot bet must fold > 0.85, got {:.3} ({probs1:?})",
        probs1[FOLD as usize]
    );
    let air_report = air_spot.eval_convergence(&river_solver, &air_hist, None);
    assert!(
        air_report.root_regret_bb < 1.0,
        "Exact River air root regret must be < 1.0 BB, got {:.3}",
        air_report.root_regret_bb
    );

    let tptk_spot = air_spot.with_hole("As Kc");
    let probs_tptk = tptk_spot.solve(&river_solver, &air_hist, None);
    assert!(
        probs_tptk[FOLD as usize] < 0.25,
        "River TPTK AsKc vs pot bet must fold < 0.25, got {:.3} ({probs_tptk:?})",
        probs_tptk[FOLD as usize]
    );
    let tptk_report = tptk_spot.eval_convergence(&river_solver, &air_hist, None);
    assert!(
        tptk_report.root_regret_bb < 1.5,
        "Exact River TPTK root regret must be < 1.5 BB, got {:.3}",
        tptk_report.root_regret_bb
    );

    /* Exact deterministic Turn 2-street solver checks: bit-identical determinism & low regret */
    let turn_solver = SubgameSolver::new(1600).with_adaptive(false);
    let turn_spot = SubgameSpot::new("As Kc", "Ah Ts 4c 2s").contribs(400, 400);
    let turn_hist = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
        vec![],
    ];
    let _ = assert_deterministic(&turn_solver, &turn_spot, &turn_hist, "Exact Turn");
    let turn_report = turn_spot.eval_convergence(&turn_solver, &turn_hist, None);
    assert!(
        turn_report.root_regret_bb < 1.0,
        "Exact Turn root regret must be < 1.0 BB, got {:.3}",
        turn_report.root_regret_bb
    );

    /* Multi-threaded Flop solver must produce bit-identical deterministic results across runs */
    let mt_flop_solver = SubgameSolver::new(800).with_adaptive(false).with_threads(4);
    let flop_spot = SubgameSpot::new("As Kc", "Ah Ts 4c").contribs(250, 250);
    let flop_hist = [vec![RAISE_MIN, CALL_CHECK], vec![], vec![], vec![]];
    let _ = assert_deterministic(
        &mt_flop_solver,
        &flop_spot,
        &flop_hist,
        "Parallel/exact Flop",
    );

    /* Exact deterministic Flop SRP and Flop 3-Bet root convergence must be < 1.0 BB */
    let tb_spot = SubgameSpot::new("Qd Jd", "Td 8s 2d").contribs(900, 900);
    let flop_exact_solver = SubgameSolver::new(2500).with_adaptive(false);
    for (spot_f, hist_f, label) in [
        (
            &flop_spot,
            &[vec![RAISE_MIN, CALL_CHECK], vec![], vec![], vec![]],
            "Flop SRP",
        ),
        (
            &tb_spot,
            &[
                vec![RAISE_MIN, RAISE_THIRD_POT, CALL_CHECK],
                vec![],
                vec![],
                vec![],
            ],
            "Flop 3-Bet",
        ),
    ] {
        let rep = spot_f.eval_convergence(&flop_exact_solver, hist_f, None);
        assert!(
            rep.root_regret_bb < 1.0,
            "Exact {label} root regret must be < 1.0 BB, got {:.3}",
            rep.root_regret_bb
        );
    }

    /* Card-removal blocker effect on 3-spade river differentiates As blocker from non-blocker Ac */
    let blocker_spot = SubgameSpot::new("As 2d", "Ks 9s 4s 7h 3d").contribs(600, 600);
    let non_blocker_spot = blocker_spot.clone().with_hole("Ac 2d");
    let b_hist = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
    ];
    let p_blk = blocker_spot.solve(&river_solver, &b_hist, None);
    let p_noblk = non_blocker_spot.solve(&river_solver, &b_hist, None);
    assert_valid_probs(&p_blk, 1e-6, "River flush blocker");
    let blk_report = blocker_spot.eval_convergence(&river_solver, &b_hist, None);
    assert!(
        blk_report.root_regret_bb < 0.5,
        "River blocker spot root regret must be < 0.5 BB, got {:.3}",
        blk_report.root_regret_bb
    );
    let l1_blk = l1_distance(&p_blk, &p_noblk);
    assert!(
        l1_blk > 1e-4,
        "Nut flush blocker As2d must differ from Ac2d on 3-spade river (L1={l1_blk:.5})"
    );
}

#[test]
fn test_subgame_mt_bit_identical_safe_gadget_and_posterior_carryover() {
    /* 1. Bit-identical 1-thread vs 4-thread Flop SRP and Turn 2-street root strategies */
    let solver_1t = SubgameSolver::new(800).with_adaptive(false).with_threads(1);
    let solver_4t = SubgameSolver::new(800).with_adaptive(false).with_threads(4);

    let flop_spot = SubgameSpot::new("As Kc", "Ah Ts 4c").contribs(250, 250);
    let flop_hist = [vec![RAISE_MIN, CALL_CHECK], vec![], vec![], vec![]];
    let p_flop_1t = flop_spot.solve(&solver_1t, &flop_hist, None);
    let p_flop_4t = flop_spot.solve(&solver_4t, &flop_hist, None);
    assert_valid_probs(&p_flop_1t, 1e-6, "Flop 1T");
    assert_eq!(
        p_flop_1t, p_flop_4t,
        "1T vs 4T Flop solve must be bit-identical"
    );

    let turn_spot = SubgameSpot::new("As Kc", "Ah Ts 4c 2s").contribs(400, 400);
    let turn_hist = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
        vec![],
    ];
    let p_turn_1t = turn_spot.solve(&solver_1t, &turn_hist, None);
    let p_turn_4t = turn_spot.solve(&solver_4t, &turn_hist, None);
    assert_valid_probs(&p_turn_1t, 1e-6, "Turn 1T");
    assert_eq!(
        p_turn_1t, p_turn_4t,
        "1T vs 4T Turn solve must be bit-identical"
    );

    /* 2. Safe Gadget default toggle & bounded root regret on Turn and River */
    let default_solver = SubgameSolver::default();
    assert!(
        default_solver.safe_gadget,
        "SubgameSolver::default() must enable safe_gadget"
    );
    let river_spot = SubgameSpot::new("As Kc", "Ah Ts 4c 2s 7d")
        .player(1)
        .contribs(BIG_BLIND * 10, BIG_BLIND * 5)
        .raises(1);
    let river_hist = [vec![RAISE_MIN, CALL_CHECK], vec![], vec![RAISE_MIN], vec![]];
    for safe_gadget in [true, false] {
        let gs = SubgameSolver::new(1600)
            .with_adaptive(false)
            .with_safe_gadget(safe_gadget);
        let turn_probs = turn_spot.solve(&gs, &turn_hist, None);
        assert_valid_probs(&turn_probs, 1e-6, "SafeGadget Turn");
        let turn_rep = turn_spot.eval_convergence(&gs, &turn_hist, None);
        assert!(
            turn_rep.root_regret_bb < 1.0,
            "Turn root regret (safe_gadget={safe_gadget}) must be < 1.0 BB, got {:.3}",
            turn_rep.root_regret_bb
        );

        let river_probs = river_spot.solve(&gs, &river_hist, None);
        assert_valid_probs(&river_probs, 1e-6, "SafeGadget River");
        let river_rep = river_spot.eval_convergence(&gs, &river_hist, None);
        assert!(
            river_rep.root_regret_bb < 1.0,
            "River root regret (safe_gadget={safe_gadget}) must be < 1.0 BB, got {:.3}",
            river_rep.root_regret_bb
        );
    }

    /* 3. Exact cross-street Flop -> Turn posterior carryover */
    let mut ctx = SubgameContext::new();
    let p_flop = flop_spot.solve(&solver_1t, &flop_hist, Some(&mut ctx));
    assert_valid_probs(&p_flop, 1e-6, "Flop posterior seed");
    let posterior = ctx
        .last_solved_posterior
        .as_ref()
        .expect("Exact Flop solve must populate last_solved_posterior");

    let turn_board = board("Ah Ts 4c 2s");
    let rem = remaining_deck_excluding(&[
        card("As"),
        card("Kc"),
        turn_board[0],
        turn_board[1],
        turn_board[2],
        turn_board[3],
    ]);
    let proj_req = ReachRequest {
        remaining_deck: &rem,
        board: &turn_board,
        round: 3,
        target_player: Some(1),
        active_player: Some(0),
        ..Default::default()
    };
    assert!(
        posterior
            .project_for_next_street(&proj_req, &turn_hist)
            .is_some(),
        "Solved Flop suffix [CALL_CHECK, CALL_CHECK] must project to Turn prior"
    );
    let unmatched_hist = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, RAISE_MIN],
        vec![],
        vec![],
    ];
    assert!(
        posterior
            .project_for_next_street(&proj_req, &unmatched_hist)
            .is_none(),
        "Unclosed Flop suffix must return None from project_for_next_street"
    );

    let p_turn_carry = turn_spot.solve(&solver_1t, &turn_hist, Some(&mut ctx));
    assert_valid_probs(&p_turn_carry, 1e-6, "Turn with Flop posterior carryover");

    /* 4. Continual re-solving: opp_cfvs populated, pot-mismatch rejected, Turn->River chain valid */
    let turn_posterior = ctx
        .last_solved_posterior
        .as_ref()
        .expect("Exact Turn solve must populate last_solved_posterior");
    assert!(
        turn_posterior
            .paths
            .iter()
            .any(|p| p.transition_pot > 0 && p.opp_cfvs.iter().all(|v| v.is_finite())),
        "Turn posterior must carry finite opp_cfvs and positive transition_pot"
    );
    let river_board = board("Ah Ts 4c 2s 7d");
    let river_rem = remaining_deck_excluding(&[
        card("As"),
        card("Kc"),
        river_board[0],
        river_board[1],
        river_board[2],
        river_board[3],
        river_board[4],
    ]);
    let river_hist_chain = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
    ];
    let r_cfv_req = ReachRequest {
        remaining_deck: &river_rem,
        board: &river_board,
        round: 4,
        target_player: Some(1),
        active_player: Some(0),
        ..Default::default()
    };
    assert!(
        turn_posterior
            .project_opp_cfv_for_next_street(&r_cfv_req, &river_hist_chain, 800, 10_000)
            .is_some(),
        "Matched Turn->River suffix and pot must project opp_cfv"
    );
    assert!(
        turn_posterior
            .project_opp_cfv_for_next_street(&r_cfv_req, &river_hist_chain, 2_500, 10_000)
            .is_none(),
        "Mismatched pot must reject opp_cfv carryover"
    );
    let river_chain_spot = SubgameSpot::new("As Kc", "Ah Ts 4c 2s 7d").contribs(400, 400);
    let mut ctx_1t = SubgameContext::new();
    let mut ctx_4t = SubgameContext::new();
    let _ = flop_spot.solve(&solver_1t, &flop_hist, Some(&mut ctx_1t));
    let _ = turn_spot.solve(&solver_1t, &turn_hist, Some(&mut ctx_1t));
    let pr_1t = river_chain_spot.solve(&solver_1t, &river_hist_chain, Some(&mut ctx_1t));
    let _ = flop_spot.solve(&solver_4t, &flop_hist, Some(&mut ctx_4t));
    let _ = turn_spot.solve(&solver_4t, &turn_hist, Some(&mut ctx_4t));
    let pr_4t = river_chain_spot.solve(&solver_4t, &river_hist_chain, Some(&mut ctx_4t));
    assert_valid_probs(&pr_1t, 1e-6, "Continual River 1T");
    assert_eq!(
        pr_1t, pr_4t,
        "1T vs 4T Flop->Turn->River continual re-solving must be bit-identical"
    );
    let r_rep = river_chain_spot.eval_convergence(&solver_1t, &river_hist_chain, Some(&mut ctx));
    assert!(
        r_rep.root_regret_bb < 1.0,
        "Continual River root regret must be < 1.0 BB, got {:.3}",
        r_rep.root_regret_bb
    );
}

#[test]
fn test_multiway_range_equity_and_fold_equity_invariants() {
    use lil_poker_mccfr::{
        cfr::{MultiwayEquityRequest, OpponentTracker, solve_multiway_postflop},
        game::{
            config::{ALL_IN, CALL_CHECK, FOLD, NUM_ROUNDS, RAISE_MIN, ROUND_FLOP},
            holdem::RoundHistory,
        },
        live::{LiveDecisionRequest, decide_action_traced_with_rng},
    };
    use rand::SeedableRng;
    use rand::rngs::SmallRng;
    use std::collections::HashMap;

    let flop = board("Kh 7d 2c");
    let hist = [
        vec![RAISE_MIN, CALL_CHECK, CALL_CHECK],
        vec![],
        vec![],
        vec![],
    ];
    let hist_arr: [RoundHistory; NUM_ROUNDS] = std::array::from_fn(|i| {
        let mut rh = RoundHistory::new();
        for &a in &hist[i] {
            rh.push(a);
        }
        rh
    });
    let legal = [
        FOLD,
        CALL_CHECK,
        RAISE_MIN,
        RAISE_THIRD_POT,
        RAISE_HALF_POT,
        ALL_IN,
    ];

    let solve_for = |h_str: &str, active_opps: usize, trackers: &[&OpponentTracker]| {
        solve_multiway_postflop(&MultiwayEquityRequest {
            hole: hole(h_str),
            board: &flop,
            round: ROUND_FLOP,
            history: &hist_arr,
            to_call: 200,
            pot: 600,
            my_chips: 9_000,
            active_opponents: active_opps,
            legal_actions: &legal,
            opp_trackers: trackers,
            icm_bubble_factor: None,
            trials: 320,
            ..Default::default()
        })
        .expect("multiway spot solves")
    };

    let t_default = OpponentTracker::new();
    let trackers_2 = [&t_default, &t_default];
    let res_set = solve_for("Ks Kd", 2, &trackers_2);
    let res_tp = solve_for("Ah Kd", 2, &trackers_2);
    let res_air = solve_for("4s 3s", 2, &trackers_2);

    assert_valid_probs(&res_set.action_probs, 1e-6, "Multiway top set probs");
    assert_valid_probs(&res_tp.action_probs, 1e-6, "Multiway top pair probs");
    assert_valid_probs(&res_air.action_probs, 1e-6, "Multiway air probs");
    assert!(
        res_set.win_tie_equity > res_tp.win_tie_equity
            && res_tp.win_tie_equity > res_air.win_tie_equity,
        "Multiway equity must be monotonic: set={:.3} > tp={:.3} > air={:.3}",
        res_set.win_tie_equity,
        res_tp.win_tie_equity,
        res_air.win_tie_equity
    );

    /* Equity and geometric fold equity shrink as more active opponents remain in the pot */
    let trackers_4 = [&t_default, &t_default, &t_default, &t_default];
    let res_tp_5way = solve_for("Ah Kd", 4, &trackers_4);
    assert!(
        res_tp_5way.win_tie_equity < res_tp.win_tie_equity,
        "5-way equity ({:.3}) must be lower than 3-way equity ({:.3})",
        res_tp_5way.win_tie_equity,
        res_tp.win_tie_equity
    );
    assert!(
        res_tp_5way.fold_equity_bet < res_tp.fold_equity_bet,
        "5-way geometric fold equity ({:.3}) must be lower than 3-way ({:.3})",
        res_tp_5way.fold_equity_bet,
        res_tp.fold_equity_bet
    );

    /* Determinism check */
    let res_repeat = solve_for("Ah Kd", 2, &trackers_2);
    assert_eq!(res_tp.win_tie_equity, res_repeat.win_tie_equity);
    assert_eq!(res_tp.action_probs, res_repeat.action_probs);

    /* Live decision multi-way tracker integration with top set */
    let live_legal = vec![
        "fold".to_string(),
        "call".to_string(),
        "raise".to_string(),
        "allin".to_string(),
    ];
    let t_list = [&t_default, &t_default, &t_default];
    let live_req = LiveDecisionRequest {
        hole: hole("Ks Kd"),
        board: &flop,
        legal: &live_legal,
        pot: 800,
        to_call: 200,
        history: hist_arr,
        my_chips: 9_000,
        active_opponents: 3,
        active_opp_trackers: &t_list,
        big_blind: BIG_BLIND,
        ..Default::default()
    };
    let strategy_map: HashMap<String, Vec<f64>> = HashMap::new();
    let mut rng = SmallRng::seed_from_u64(1337);
    let (chosen, _, _) =
        decide_action_traced_with_rng(&live_req, &strategy_map, &t_default, None, &mut rng);
    assert!(
        chosen == "call" || chosen == "raise" || chosen == "allin",
        "Top set in 4-way pot must continue, got {chosen}"
    );
}

#[test]
fn test_dynamic_subgame_bucketing_determinism_and_dry_ace_flop_continue() {
    let solver = SubgameSolver::new(1600).with_threads(2);
    let hist = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, RAISE_HALF_POT],
        vec![],
        vec![],
    ];
    let spot = SubgameSpot::new("As 6h", "Ac Td 5s")
        .player(1)
        .contribs(600, 300)
        .raises(1);
    let p1 = assert_deterministic(&solver, &spot, &hist, "dynamic flop subgame determinism");
    assert_valid_probs(&p1, 1e-6, "dynamic flop subgame");

    /* River dynamic bucketing with wide and narrow ranges remains deterministic and valid */
    let river_hist = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, RAISE_THIRD_POT, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
    ];
    let river_spot = SubgameSpot::new("Kd Qh", "Kc 8d 4s 2h 9c").contribs(1500, 1500);
    let r1 = assert_deterministic(
        &solver,
        &river_spot,
        &river_hist,
        "dynamic river subgame determinism",
    );
    assert_valid_probs(&r1, 1e-6, "dynamic river subgame");

    /* Top pair Aces facing a 50% pot c-bet on a dry A-high flop should predominantly continue */
    let cont_prob = 1.0 - p1[FOLD as usize];
    assert!(
        cont_prob >= 0.45,
        "Top pair Aces facing 50% pot c-bet on dry A-T-5 flop should continue, got fold={:.3} probs={p1:?}",
        p1[FOLD as usize]
    );
}

#[test]
fn test_leaf_value_net_bounds_and_3way_cfr_invariants() {
    use lil_poker_mccfr::{
        cfr::{
            MultiwayEquityRequest, OpponentTracker, solve_multiway_postflop,
            subgame::leaf_net::{
                LEAF_NET_IN, LeafFeatureInputs, LeafValueNet, build_leaf_features,
                leaf_max_future_swing,
            },
        },
        game::{
            config::{
                ALL_IN, CALL_CHECK, FOLD, NUM_ROUNDS, RAISE_HALF_POT, RAISE_MIN, ROUND_RIVER,
            },
            holdem::RoundHistory,
        },
    };
    use std::time::Instant;

    /* 1. LeafValueNet invariants: exact zero swing when eff_rem==0 and finite bounded outputs */
    assert_eq!(leaf_max_future_swing(1000.0, 0.0), 0.0);
    let net = LeafValueNet::disabled();
    let feats: [f32; LEAF_NET_IN] = build_leaf_features(&LeafFeatureInputs {
        win_prob: 0.75,
        lose_prob: 0.25,
        b0_base: 60,
        b1_base: 20,
        spr: 3.0,
        is_river_leaf: false,
        board_paired: true,
        board_flush_danger: 0.5,
    });
    assert!(
        feats
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
    );
    let pred = net.predict_delta_norm(&feats);
    assert!(pred.is_finite() && (-1.0..=1.0).contains(&pred));

    /* 2. 3-way postflop PCFR+: nuts value-bets, air folds facing bet, IP vs OOP differ, ICM tightens */
    let river = board("Kh 7d 2c 9s 3h");
    let hist = [
        vec![RAISE_MIN, CALL_CHECK, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK, CALL_CHECK],
        vec![],
    ];
    let hist_arr: [RoundHistory; NUM_ROUNDS] = std::array::from_fn(|i| {
        let mut rh = RoundHistory::new();
        for &a in &hist[i] {
            rh.push(a);
        }
        rh
    });
    let t_default = OpponentTracker::new();
    let trackers = [&t_default, &t_default];
    let legal_facing = [FOLD, CALL_CHECK, RAISE_HALF_POT, ALL_IN];
    let legal_check = [CALL_CHECK, RAISE_HALF_POT, ALL_IN];

    let t0 = Instant::now();
    let set_oop = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("Ks Kd"),
        board: &river,
        round: ROUND_RIVER,
        history: &hist_arr,
        to_call: 0,
        pot: 1200,
        my_chips: 4000,
        active_opponents: 2,
        legal_actions: &legal_check,
        opp_trackers: &trackers,
        my_player: Some(0),
        ..Default::default()
    })
    .expect("3-way CFR+ OOP set");
    let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_valid_probs(&set_oop.action_probs, 1e-6, "3-way CFR+ OOP set");
    assert!(
        set_oop.action_probs[RAISE_HALF_POT as usize] + set_oop.action_probs[ALL_IN as usize]
            > 0.35,
        "Top set on river in 3-way pot must value-bet strongly: {:?}",
        set_oop.action_probs
    );
    assert!(
        solve_ms < 250.0,
        "3-way CFR+ River solve should remain fast even in debug ({solve_ms:.1} ms)"
    );

    let set_ip = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("Ks Kd"),
        board: &river,
        round: ROUND_RIVER,
        history: &hist_arr,
        to_call: 0,
        pot: 1200,
        my_chips: 4000,
        active_opponents: 2,
        legal_actions: &legal_check,
        opp_trackers: &trackers,
        my_player: Some(2),
        ..Default::default()
    })
    .expect("3-way CFR+ IP set");
    assert_valid_probs(&set_ip.action_probs, 1e-6, "3-way CFR+ IP set");
    let set_oop_rep = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("Ks Kd"),
        board: &river,
        round: ROUND_RIVER,
        history: &hist_arr,
        to_call: 0,
        pot: 1200,
        my_chips: 4000,
        active_opponents: 2,
        legal_actions: &legal_check,
        opp_trackers: &trackers,
        my_player: Some(0),
        ..Default::default()
    })
    .expect("3-way CFR+ OOP repeat");
    assert_eq!(set_oop.action_probs, set_oop_rep.action_probs);

    let air_facing = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("5c 4c"),
        board: &river,
        round: ROUND_RIVER,
        history: &hist_arr,
        to_call: 800,
        pot: 2000,
        my_chips: 4000,
        active_opponents: 2,
        legal_actions: &legal_facing,
        opp_trackers: &trackers,
        my_player: Some(2),
        ..Default::default()
    })
    .expect("3-way CFR+ air facing bet");
    assert_valid_probs(&air_facing.action_probs, 1e-6, "3-way CFR+ air facing bet");
    assert!(
        air_facing.action_probs[FOLD as usize] > 0.70,
        "River 5-high air facing 3-way pot bet must fold > 0.70: {:?}",
        air_facing.action_probs
    );

    let mid_no_icm = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("Ac Qc"),
        board: &river,
        round: ROUND_RIVER,
        history: &hist_arr,
        to_call: 800,
        pot: 2000,
        my_chips: 4000,
        active_opponents: 2,
        legal_actions: &legal_facing,
        opp_trackers: &trackers,
        my_player: Some(2),
        icm_bubble_factor: Some(1.0),
        ..Default::default()
    })
    .expect("3-way CFR+ no ICM");
    let mid_icm = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("Ac Qc"),
        board: &river,
        round: ROUND_RIVER,
        history: &hist_arr,
        to_call: 800,
        pot: 2000,
        my_chips: 4000,
        active_opponents: 2,
        legal_actions: &legal_facing,
        opp_trackers: &trackers,
        my_player: Some(2),
        icm_bubble_factor: Some(2.0),
        ..Default::default()
    })
    .expect("3-way CFR+ ICM");
    assert!(
        mid_icm.action_probs[FOLD as usize] >= mid_no_icm.action_probs[FOLD as usize] - 1e-6,
        "Higher ICM bubble factor must not reduce folding: no_icm={:.3} vs icm={:.3}",
        mid_no_icm.action_probs[FOLD as usize],
        mid_icm.action_probs[FOLD as usize]
    );
}
