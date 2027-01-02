use lil_poker_mccfr::{
    cfr::{OppStreetProfile, StrategySource, SubgameContext, SubgameRequest, SubgameSolver},
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN,
            RAISE_OVERBET, RAISE_POT, RAISE_THIRD_POT, ROUND_FLOP, ROUND_RIVER,
        },
        holdem::RoundHistory,
    },
};

use super::{SubgameSpot, assert_valid_probs, board, hole, l1_distance};

#[test]
fn test_subgame_river_icm_bubble_factor_tightens_calls() {
    let solver = SubgameSolver::new(1000)
        .with_threads(1)
        .with_stack_size(6_000);
    let hist = [
        RoundHistory::from_slice(&[RAISE_MIN, CALL_CHECK]),
        RoundHistory::from_slice(&[CALL_CHECK, CALL_CHECK]),
        RoundHistory::from_slice(&[CALL_CHECK, CALL_CHECK]),
        RoundHistory::from_slice(&[RAISE_POT]),
    ];
    let b = board("Ah Td 4c 2s 7d");
    let base_req = SubgameRequest {
        hole: hole("Ts 9s"),
        board: &b,
        round: ROUND_RIVER,
        my_player: 1,
        contributions: [2_600, 1_000],
        raises_this_round: 1,
        ..Default::default()
    };
    let req_bf1 = SubgameRequest {
        icm_bubble_factor: Some(1.0),
        ..base_req.clone()
    };
    let req_icm = SubgameRequest {
        icm_bubble_factor: Some(2.2),
        ..base_req.clone()
    };

    let p_none = solver.solve_arr(&base_req, &hist, None);
    let p_bf1 = solver.solve_arr(&req_bf1, &hist, None);
    let p_icm = solver.solve_arr(&req_icm, &hist, None);

    assert_valid_probs(&p_none, 1e-6, "HU river no ICM");
    assert_valid_probs(&p_icm, 1e-6, "HU river ICM 2.2");
    assert_eq!(
        p_none, p_bf1,
        "icm_bubble_factor=1.0 must match None bit-identically"
    );
    assert!(
        p_icm[FOLD as usize] > p_none[FOLD as usize] + 0.05,
        "ICM BF=2.2 must fold marginal river bluff-catcher strictly more (none={:.3}, icm={:.3})",
        p_none[FOLD as usize],
        p_icm[FOLD as usize]
    );

    /* Soft wall-clock deadline returns valid normalized probabilities without panicking. */
    let dl_solver = SubgameSolver::new(1500)
        .with_threads(1)
        .with_stack_size(6_000)
        .with_max_solve_ms(Some(1));
    let p_dl = dl_solver.solve_arr(&base_req, &hist, None);
    assert_valid_probs(&p_dl, 1e-6, "HU river soft deadline");
}

#[test]
fn test_exact_combo_river_blockers_and_rnr_monotonicity() {
    let river_solver = SubgameSolver::new(800).with_adaptive(false).with_threads(1);
    let b_hist = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
    ];
    let base_3s = SubgameSpot::new("As 2d", "Ks 9s 4s 7h 3d").contribs(600, 600);
    for (blk, noblk, label) in [
        ("As 2d", "Ac 2d", "nut-flush blocker"),
        ("Qs 8c", "Qc 8d", "queen-spade blocker"),
    ] {
        let s_blk = base_3s.clone().with_hole(blk);
        let s_noblk = base_3s.clone().with_hole(noblk);
        let p_blk = s_blk.solve(&river_solver, &b_hist, None);
        let p_noblk = s_noblk.solve(&river_solver, &b_hist, None);
        assert_valid_probs(&p_blk, 1e-6, label);
        assert_valid_probs(&p_noblk, 1e-6, label);
        let l1 = l1_distance(&p_blk, &p_noblk);
        assert!(
            l1 > 1e-4,
            "Exact-combo River must differentiate {label} ({blk} vs {noblk}), got L1={l1:.6}"
        );
        let rep = s_blk.eval_convergence(&river_solver, &b_hist, None);
        assert!(
            rep.root_regret_bb < 0.5,
            "Exact-combo River {label} root regret must be < 0.5 BB, got {:.3}",
            rep.root_regret_bb
        );
    }

    /* RNR confidence = 0.0 must match opp_profile = None bit-identically. */
    let bluff_spot = SubgameSpot::new("Tc 9c", "Ks 7d 2h Jc 4d").contribs(1400, 1400);
    let hist_river = [
        vec![RAISE_MIN, CALL_CHECK],
        vec![RAISE_THIRD_POT, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK],
        vec![],
    ];
    let p_gto = bluff_spot.solve(&river_solver, &hist_river, None);
    let nit_p0 = OppStreetProfile {
        river_fold_to_bet: Some(0.90),
        postflop_raise_rate: Some(0.08),
        rnr_confidence: Some(0.0),
        ..Default::default()
    };
    let p_nit0 = bluff_spot
        .clone()
        .profile(nit_p0)
        .solve(&river_solver, &hist_river, None);
    assert_eq!(
        p_gto, p_nit0,
        "rnr_confidence=0.0 must be bit-identical to pure GTO (None)"
    );

    /* Monotonic exploit response vs over-folding River nit, exceeding calling station. */
    let bet_sum = |p: &[f64]| -> f64 { p[RAISE_MIN as usize..HOLDEM_NUM_ACTIONS].iter().sum() };
    let nit_p65 = OppStreetProfile {
        rnr_confidence: Some(0.65),
        ..nit_p0
    };
    let station_p30 = OppStreetProfile {
        river_fold_to_bet: Some(0.05),
        postflop_raise_rate: Some(0.15),
        rnr_confidence: Some(0.30),
        ..Default::default()
    };
    let station_p65 = OppStreetProfile {
        rnr_confidence: Some(0.65),
        ..station_p30
    };
    let b0 = bet_sum(&p_nit0);
    let b_nit65 = bet_sum(&bluff_spot.clone().profile(nit_p65).solve(
        &river_solver,
        &hist_river,
        None,
    ));
    let b_st30 = bet_sum(&bluff_spot.clone().profile(station_p30).solve(
        &river_solver,
        &hist_river,
        None,
    ));
    let b_st65 = bet_sum(
        &bluff_spot
            .profile(station_p65)
            .solve(&river_solver, &hist_river, None),
    );
    assert!(
        b_nit65 >= b0 - 1e-4
            && b0 >= b_st30 - 1e-4
            && b_st30 > b_st65 + 0.50
            && b_nit65 > b_st65 + 0.50,
        "RNR bluff bet freq should stay high vs nit (p0={b0:.3}, nit65={b_nit65:.3}) and collapse monotonically vs station (st30={b_st30:.3}, st65={b_st65:.3})"
    );

    /* Facing River bet vs overbet maniac: RNR calls more (folds less) with bounded regret. */
    let catch_spot = SubgameSpot::new("As Kh", "Ah Ts 4c 2s 7d")
        .player(1)
        .contribs(BIG_BLIND * 10, BIG_BLIND * 5)
        .raises(1);
    let catch_hist = [vec![RAISE_MIN, CALL_CHECK], vec![], vec![RAISE_MIN], vec![]];
    let maniac_prof = OppStreetProfile {
        overbet_freq: Some(0.55),
        postflop_raise_rate: Some(0.52),
        river_fold_to_bet: Some(0.20),
        rnr_confidence: Some(0.50),
        ..Default::default()
    };
    let p_catch_gto = catch_spot.solve(&river_solver, &catch_hist, None);
    let p_catch_maniac =
        catch_spot
            .clone()
            .profile(maniac_prof)
            .solve(&river_solver, &catch_hist, None);
    assert_valid_probs(&p_catch_maniac, 1e-6, "RNR maniac bluff-catch");
    assert!(
        p_catch_maniac[FOLD as usize] <= p_catch_gto[FOLD as usize] + 1e-6,
        "RNR vs maniac should not fold more often than GTO (gto={:.3}, maniac={:.3})",
        p_catch_gto[FOLD as usize],
        p_catch_maniac[FOLD as usize]
    );
    let maniac_rep =
        catch_spot
            .profile(maniac_prof)
            .eval_convergence(&river_solver, &catch_hist, None);
    assert!(
        maniac_rep.root_regret_bb < 0.5,
        "RNR maniac River regret must be < 0.5 BB, got {:.3}",
        maniac_rep.root_regret_bb
    );
}

#[test]
fn test_exact_combo_turn_narrow_3bet_depth1_and_chain() {
    /* Narrow 3-bet preflop prior table (~10% top canonical hands) forces Turn active combos <= 256. */
    let mut narrow_priors = [0.0f64; 169];
    for (idx, w) in narrow_priors.iter_mut().enumerate() {
        let tier = lil_poker_mccfr::cfr::abstraction::preflop_strength_tier(idx);
        if tier >= 7 {
            *w = 1.0;
        }
    }
    let turn_board = board("Ah Ts 4c 2s");
    let turn_hist = [
        RoundHistory::from_slice(&[RAISE_MIN, RAISE_THIRD_POT, CALL_CHECK]),
        RoundHistory::from_slice(&[CALL_CHECK, CALL_CHECK]),
        RoundHistory::from_slice(&[]),
        RoundHistory::from_slice(&[]),
    ];
    let turn_req = SubgameRequest {
        hole: hole("As Kc"),
        board: &turn_board,
        round: 3,
        my_player: 0,
        contributions: [1_200, 1_200],
        raises_this_round: 0,
        opp_preflop_priors: Some(narrow_priors),
        hero_preflop_priors: Some(narrow_priors),
        ..Default::default()
    };

    /* 1. 2-street exact-combo Turn: 1T vs 4T bit-identical + exact u16 posterior carryover. */
    let solver_1t = SubgameSolver::new(900).with_adaptive(false).with_threads(1);
    let solver_4t = SubgameSolver::new(900).with_adaptive(false).with_threads(4);
    let mut ctx_1t = SubgameContext::new();
    let mut ctx_4t = SubgameContext::new();
    let pt_1t = solver_1t.solve_arr(&turn_req, &turn_hist, Some(&mut ctx_1t));
    let pt_4t = solver_4t.solve_arr(&turn_req, &turn_hist, Some(&mut ctx_4t));
    assert_valid_probs(&pt_1t, 1e-6, "Exact-combo Turn 1T");
    assert_eq!(
        pt_1t, pt_4t,
        "Exact-combo Turn 1T vs 4T must be bit-identical"
    );

    let post = ctx_1t
        .last_solved_posterior
        .as_ref()
        .expect("Exact-combo Turn must emit SolvedStreetPosterior");
    assert!(
        post.paths
            .iter()
            .any(|p| p.transition_pot > 0 && !p.opp_cfvs.is_empty()),
        "Exact-combo Turn posterior must carry transition opp_cfvs"
    );

    /* 2. Turn -> Exact-Combo River chain keeps root regret < 1.0 BB. */
    let river_board = board("Ah Ts 4c 2s 7d");
    let river_hist = [
        turn_hist[0],
        turn_hist[1],
        RoundHistory::from_slice(&[CALL_CHECK, CALL_CHECK]),
        RoundHistory::from_slice(&[]),
    ];
    let river_req = SubgameRequest {
        hole: hole("As Kc"),
        board: &river_board,
        round: ROUND_RIVER,
        my_player: 0,
        contributions: [1_200, 1_200],
        raises_this_round: 0,
        opp_preflop_priors: Some(narrow_priors),
        hero_preflop_priors: Some(narrow_priors),
        ..Default::default()
    };
    let r_rep = solver_1t.evaluate_root_convergence::<_, lil_poker_mccfr::cfr::fallback::RefStrategyMap<'_, Vec<f64>>>(
        &river_req,
        &river_hist,
        None,
        Some(&mut ctx_1t),
    );
    assert!(
        r_rep.root_regret_bb < 1.0,
        "Turn->River exact-combo chain root regret must be < 1.0 BB, got {:.3}",
        r_rep.root_regret_bb
    );

    /* 3. Turn depth-1 exact-combo path: 1T vs 4T bit-identical and normalized. */
    let d1_1t = solver_1t.with_max_depth_streets(1);
    let d1_4t = solver_4t.with_max_depth_streets(1);
    let p_d1_1 = d1_1t.solve_arr(&turn_req, &turn_hist, None);
    let p_d1_4 = d1_4t.solve_arr(&turn_req, &turn_hist, None);
    assert_valid_probs(&p_d1_1, 1e-6, "Exact-combo Turn depth-1");
    assert_eq!(
        p_d1_1, p_d1_4,
        "Exact-combo Turn depth-1 1T vs 4T must be bit-identical"
    );
}

#[test]
fn test_subgame_facing_overbet_no_fake_min_raise_exploit() {
    let solver = SubgameSolver::new(900).with_adaptive(false).with_threads(2);

    /* Flop facing overbet 1050 into 700 (Deep_Thought-v24 H#1 line). */
    let flop_board = board("Kc 7s 2c");
    let flop_hist = [
        RoundHistory::from_slice(&[RAISE_HALF_POT, CALL_CHECK]),
        RoundHistory::from_slice(&[RAISE_OVERBET]),
        RoundHistory::from_slice(&[]),
        RoundHistory::from_slice(&[]),
    ];
    let flop_req = SubgameRequest {
        hole: hole("Th 7h"),
        board: &flop_board,
        round: ROUND_FLOP,
        my_player: 0,
        contributions: [350, 1_400],
        raises_this_round: 1,
        ..Default::default()
    };
    let flop_probs = solver.solve_arr(&flop_req, &flop_hist, None);
    assert_valid_probs(&flop_probs, 1e-6, "Flop facing overbet");
    assert!(
        flop_probs[RAISE_MIN as usize] < 0.25,
        "Flop facing overbet must not fake-exploit min-raise (got {:.3}, probs={flop_probs:?})",
        flop_probs[RAISE_MIN as usize]
    );

    /* River facing bet 696 into 1200. */
    let river_board = board("4c 7s 9c 5d 9d");
    let river_hist = [
        RoundHistory::from_slice(&[RAISE_HALF_POT, CALL_CHECK]),
        RoundHistory::from_slice(&[CALL_CHECK, CALL_CHECK]),
        RoundHistory::from_slice(&[CALL_CHECK, CALL_CHECK]),
        RoundHistory::from_slice(&[RAISE_HALF_POT]),
    ];
    let river_req = SubgameRequest {
        hole: hole("Ks 7c"),
        board: &river_board,
        round: ROUND_RIVER,
        my_player: 0,
        contributions: [600, 1_296],
        raises_this_round: 1,
        ..Default::default()
    };
    let river_probs = solver.solve_arr(&river_req, &river_hist, None);
    assert_valid_probs(&river_probs, 1e-6, "River facing bet");
    assert!(
        river_probs[RAISE_MIN as usize] < 0.25,
        "River facing bet must not fake-exploit min-raise (got {:.3}, probs={river_probs:?})",
        river_probs[RAISE_MIN as usize]
    );
}

#[test]
fn test_safe_resolving_air_facing_bet_never_amplifies_blueprint_raise() {
    struct AlwaysMinRaiseSource;
    impl StrategySource for AlwaysMinRaiseSource {
        fn lookup_key(&self, _key: &str) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
            Some([0.02, 0.03, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0])
        }

        fn is_empty(&self) -> bool {
            false
        }
    }

    let flop_board = board("Tc Ac Td");
    let hist = [
        RoundHistory::from_slice(&[CALL_CHECK, RAISE_THIRD_POT, CALL_CHECK]),
        RoundHistory::from_slice(&[RAISE_THIRD_POT]),
        RoundHistory::from_slice(&[]),
        RoundHistory::from_slice(&[]),
    ];
    let req = SubgameRequest {
        hole: hole("7d 9c"),
        board: &flop_board,
        round: ROUND_FLOP,
        my_player: 0,
        contributions: [375, 623],
        raises_this_round: 1,
        ..Default::default()
    };
    let solver = SubgameSolver::new(900)
        .with_adaptive(false)
        .with_stack_size(3_345)
        .with_threads(1);
    let probs = solver.solve_with_source_arr(&req, &hist, Some(&AlwaysMinRaiseSource), None);
    assert_valid_probs(&probs, 1e-6, "Safe resolving air facing bet");
    let raise_sum: f64 = probs[RAISE_MIN as usize..=ALL_IN as usize].iter().sum();
    assert!(
        raise_sum < 1e-6,
        "Safe resolving must clamp raises in both solved and blueprint for air facing bet (raise_sum={raise_sum:.6}, probs={probs:?})"
    );
}
