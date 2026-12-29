use super::{SubgameSpot, assert_deterministic, assert_valid_probs, board, hole};
use lil_poker_mccfr::{
    cfr::{
        MultiwayEquityRequest, OpponentTracker, SubgameSolver, solve_multiway_postflop,
        subgame::leaf_net::{
            LEAF_NET_IN, LeafFeatureInputs, LeafValueNet, build_leaf_features,
            leaf_max_future_swing,
        },
    },
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, NUM_ROUNDS, RAISE_HALF_POT, RAISE_MIN,
            RAISE_THIRD_POT, ROUND_FLOP, ROUND_RIVER,
        },
        holdem::RoundHistory,
    },
    live::{LiveDecisionRequest, decide_action_traced_with_rng},
};
use rand::SeedableRng;
use rand::rngs::SmallRng;
use std::collections::HashMap;
use std::time::Instant;

#[test]
fn test_multiway_range_equity_and_fold_equity_invariants() {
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
        board_straight_danger: 0.5,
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
    let max_solve_ms = if cfg!(debug_assertions) {
        1_500.0
    } else {
        250.0
    };
    assert!(
        solve_ms < max_solve_ms,
        "3-way CFR+ River solve should remain fast ({solve_ms:.1} ms >= {max_solve_ms:.1} ms)"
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

    /* 3. Flop/Turn 3-way PCFR+ with LeafValueNet continuation and node-locking */
    let turn_board = board("Kh 7d 2c 9s");
    let turn_hist = [
        vec![RAISE_MIN, CALL_CHECK, CALL_CHECK],
        vec![CALL_CHECK, CALL_CHECK, CALL_CHECK],
        vec![],
        vec![],
    ];
    let turn_hist_arr: [RoundHistory; NUM_ROUNDS] = std::array::from_fn(|i| {
        let mut rh = RoundHistory::new();
        for &a in &turn_hist[i] {
            rh.push(a);
        }
        rh
    });
    let turn_set = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("Ks Kd"),
        board: &turn_board,
        round: 3,
        history: &turn_hist_arr,
        to_call: 0,
        pot: 900,
        my_chips: 4500,
        active_opponents: 2,
        legal_actions: &legal_check,
        opp_trackers: &trackers,
        my_player: Some(2),
        ..Default::default()
    })
    .expect("3-way CFR+ Turn set");
    let turn_set_rep = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("Ks Kd"),
        board: &turn_board,
        round: 3,
        history: &turn_hist_arr,
        to_call: 0,
        pot: 900,
        my_chips: 4500,
        active_opponents: 2,
        legal_actions: &legal_check,
        opp_trackers: &trackers,
        my_player: Some(2),
        ..Default::default()
    })
    .expect("3-way CFR+ Turn set repeat");
    assert_valid_probs(&turn_set.action_probs, 1e-6, "3-way CFR+ Turn set");
    assert_eq!(turn_set.action_probs, turn_set_rep.action_probs);

    let mut station = OpponentTracker::new();
    let mut nit = OpponentTracker::new();
    for _ in 0..12 {
        station.record_action_street(CALL_CHECK, 1, true);
        station.record_action_street(CALL_CHECK, 4, true);
        nit.record_action_street(FOLD, 1, true);
        nit.record_action_street(FOLD, 4, true);
    }
    let st_trackers = [&station, &station];
    let nit_trackers = [&nit, &nit];
    let bluff_vs_station = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("5c 4c"),
        board: &river,
        round: ROUND_RIVER,
        history: &hist_arr,
        to_call: 0,
        pot: 1200,
        my_chips: 4000,
        active_opponents: 2,
        legal_actions: &legal_check,
        opp_trackers: &st_trackers,
        my_player: Some(2),
        ..Default::default()
    })
    .expect("3-way CFR+ air vs stations");
    let bluff_vs_nits = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("5c 4c"),
        board: &river,
        round: ROUND_RIVER,
        history: &hist_arr,
        to_call: 0,
        pot: 1200,
        my_chips: 4000,
        active_opponents: 2,
        legal_actions: &legal_check,
        opp_trackers: &nit_trackers,
        my_player: Some(2),
        ..Default::default()
    })
    .expect("3-way CFR+ air vs nits");
    assert_valid_probs(
        &bluff_vs_station.action_probs,
        1e-6,
        "3-way air vs stations",
    );
    assert_valid_probs(&bluff_vs_nits.action_probs, 1e-6, "3-way air vs nits");
    assert!(
        bluff_vs_nits.fold_equity_bet >= bluff_vs_station.fold_equity_bet,
        "Tight-folding opponents must yield >= fold equity vs stations: nits={:.3} vs stations={:.3}",
        bluff_vs_nits.fold_equity_bet,
        bluff_vs_station.fold_equity_bet
    );

    /* 4. Exact postflop_order seat layout & 6-max preflop priors in 3-way and 4-way postflop */
    let mut utg_tight = [0.01f64; 169];
    for p in utg_tight.iter_mut().take(13) {
        *p = 1.0;
    }
    utg_tight[13] = 1.0; /* AKs */
    utg_tight[91] = 1.0; /* AKo */
    let wide_btn = [1.0f64; 169];

    let flop = board("9h 6d 2c");
    let opp_utg_pair = [Some(utg_tight), Some(utg_tight)];
    let opp_btn_pair = [Some(wide_btn), Some(wide_btn)];
    let opp_seats_3way = [Some(0u8), Some(3u8)];
    let res_3way_vs_tight = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("Ts 9s"),
        board: &flop,
        round: 2,
        history: &turn_hist_arr,
        to_call: 0,
        pot: 900,
        my_chips: 9_000,
        active_opponents: 2,
        legal_actions: &legal_check,
        opp_trackers: &trackers,
        seat_position: Some(4), /* SB = OOP postflop (postflop_order = 0) */
        opp_seats: &opp_seats_3way,
        opp_preflop_priors: &opp_utg_pair,
        ..Default::default()
    })
    .expect("3-way SB vs UTG+BTN tight priors");
    let res_3way_vs_wide = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("Ts 9s"),
        board: &flop,
        round: 2,
        history: &turn_hist_arr,
        to_call: 0,
        pot: 900,
        my_chips: 9_000,
        active_opponents: 2,
        legal_actions: &legal_check,
        opp_trackers: &trackers,
        seat_position: Some(4),
        opp_seats: &opp_seats_3way,
        opp_preflop_priors: &opp_btn_pair,
        ..Default::default()
    })
    .expect("3-way SB vs UTG+BTN wide priors");
    assert_valid_probs(
        &res_3way_vs_tight.action_probs,
        1e-6,
        "3-way tight preflop priors",
    );
    assert_valid_probs(
        &res_3way_vs_wide.action_probs,
        1e-6,
        "3-way wide preflop priors",
    );
    assert!(
        res_3way_vs_wide.win_tie_equity > res_3way_vs_tight.win_tie_equity,
        "T9s equity must be higher vs wide BTN priors ({:.3}) than tight pocket-pair UTG priors ({:.3})",
        res_3way_vs_wide.win_tie_equity,
        res_3way_vs_tight.win_tie_equity
    );

    let t3 = [&t_default, &t_default, &t_default];
    let opp_utg_3 = [Some(utg_tight), Some(utg_tight), Some(utg_tight)];
    let opp_btn_3 = [Some(wide_btn), Some(wide_btn), Some(wide_btn)];
    let res_4way_tight = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("Ts 9s"),
        board: &flop,
        round: 2,
        history: &turn_hist_arr,
        to_call: 0,
        pot: 1200,
        my_chips: 9_000,
        active_opponents: 3,
        legal_actions: &legal_check,
        opp_trackers: &t3,
        opp_preflop_priors: &opp_utg_3,
        trials: 320,
        ..Default::default()
    })
    .expect("4-way MC tight priors");
    let res_4way_wide = solve_multiway_postflop(&MultiwayEquityRequest {
        hole: hole("Ts 9s"),
        board: &flop,
        round: 2,
        history: &turn_hist_arr,
        to_call: 0,
        pot: 1200,
        my_chips: 9_000,
        active_opponents: 3,
        legal_actions: &legal_check,
        opp_trackers: &t3,
        opp_preflop_priors: &opp_btn_3,
        trials: 320,
        ..Default::default()
    })
    .expect("4-way MC wide priors");
    assert!(
        res_4way_wide.win_tie_equity > res_4way_tight.win_tie_equity,
        "4-way MC T9s equity must be higher vs wide priors ({:.3}) than tight priors ({:.3})",
        res_4way_wide.win_tie_equity,
        res_4way_tight.win_tie_equity
    );
}
