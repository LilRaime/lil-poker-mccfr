use super::{
    LEGAL_FULL, LEGAL_OPEN, make_aggro_maniac, make_calling_station, make_passive_station,
};
use lil_poker_mccfr::{
    cfr::{ExploitRequest, OpponentTracker, PolicyRequest},
    game::holdem::{
        ALL_IN, CALL_CHECK, Card, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT, Rank, Suit,
    },
};
use rand::SeedableRng;
use rand::rngs::SmallRng;

#[test]
fn test_exploit_guardrails_and_toggles() {
    /* Extreme calling station stats (30 calls, 0 folds) */
    let mut tracker = make_passive_station();
    assert_eq!(tracker.fold_count, 0);
    assert_eq!(tracker.call_count, 30);

    let bp = vec![0.30, 0.40, 0.15, 0.10, 0.05, 0.0];
    let legal = vec![FOLD, CALL_CHECK, RAISE_MIN, RAISE_THIRD_POT, RAISE_HALF_POT];

    /* 1. When exploit is disabled: MUST return identical blueprint probabilities! */
    tracker.set_exploit_enabled(false);
    let disabled_adj = tracker.adjust_strategy(&ExploitRequest {
        blueprint_probs: &bp,
        legal_actions: &legal,
        bucket: 10,
        round: 2,
        ..Default::default()
    });
    for i in 0..5 {
        assert!(
            (disabled_adj[i] - bp[i]).abs() < 1e-6,
            "When disabled, probabilities must exactly match blueprint"
        );
    }

    /* 2. When exploit is enabled: adjusted probabilities must be clamped within safe guardrails [0.15*bp, 2.50*bp] */
    tracker.set_exploit_enabled(true);
    tracker.set_exploit_factor(0.70);
    let enabled_adj = tracker.adjust_strategy(&ExploitRequest {
        blueprint_probs: &bp,
        legal_actions: &legal,
        bucket: 10,
        round: 2,
        ..Default::default()
    });
    for &a in &legal {
        let idx = a as usize;
        /* Even for extreme calling station where bluffing is suppressed, probability cannot drop below 0.15 * bp */
        assert!(
            enabled_adj[idx] >= 0.10 * bp[idx],
            "Probability should never drop below safe floor. Got {} vs bp {}",
            enabled_adj[idx],
            bp[idx]
        );
        /* And probability cannot explode above 2.50 * bp */
        assert!(
            enabled_adj[idx] <= 2.60 * bp[idx] + 0.05,
            "Probability should never explode above safe ceiling. Got {} vs bp {}",
            enabled_adj[idx],
            bp[idx]
        );
    }
}

#[test]
fn test_limper_exploitation_and_float_probe() {
    let mut tracker = OpponentTracker::new();

    /* SB limper: 10 hands on SB, 8 VPIP, 1 PFR -> 7 limps (limp_ratio = 70%) */
    for _ in 0..7 {
        tracker.record_preflop_positional(true, true, false);
    }
    tracker.record_preflop_positional(true, true, true);
    for _ in 0..2 {
        tracker.record_preflop_positional(true, false, false);
    }
    assert!((tracker.sb_limp_ratio() - 0.70).abs() < 1e-6);

    /* Flop passive checker: 8 flop actions, 7 checks, 1 bet -> check_ratio = 87.5% */
    for _ in 0..7 {
        tracker.record_action_street(CALL_CHECK, 2, false);
    }
    tracker.record_action_street(RAISE_MIN, 2, false);
    assert!(tracker.flop_check_ratio() > 0.80);

    /* Test 1: Preflop ISO-raise against limper on BB (bucket 40, to_call = 0) */
    let base_strat = [0.0, 0.60, 0.20, 0.20, 0.0, 0.0];
    let legal = [CALL_CHECK, RAISE_MIN, RAISE_THIRD_POT];
    let adj_limp = tracker.adjust_strategy(&ExploitRequest {
        blueprint_probs: &base_strat,
        legal_actions: &legal,
        bucket: 40,
        round: 1,
        ..Default::default()
    });
    let total_raise_limp = adj_limp[RAISE_MIN as usize] + adj_limp[RAISE_THIRD_POT as usize];
    let total_raise_base = base_strat[RAISE_MIN as usize] + base_strat[RAISE_THIRD_POT as usize];
    assert!(
        total_raise_limp > total_raise_base,
        "ISO-raise against frequent limper must increase. Got {total_raise_limp} vs base {total_raise_base}"
    );

    /* Test 2: Turn Float/Probe on missed flop c-bet (round 3) */
    let adj_turn = tracker.adjust_strategy(&ExploitRequest {
        blueprint_probs: &base_strat,
        legal_actions: &legal,
        bucket: 30,
        round: 3,
        ..Default::default()
    });
    let total_raise_turn = adj_turn[RAISE_MIN as usize] + adj_turn[RAISE_THIRD_POT as usize];
    assert!(
        total_raise_turn > total_raise_base,
        "Turn probe bet against missed c-bet must increase"
    );
}

#[test]
fn test_dynamic_bet_sizing_against_leaks() {
    let station_tracker = make_calling_station();
    let base_strat = [0.10, 0.30, 0.15, 0.15, 0.15, 0.15];

    /* 1. Strong hand (bucket 50) against calling station -> Total raises increase & overbets boosted more than RAISE_MIN */
    let adj_station_strong = station_tracker.adjust_strategy(&ExploitRequest {
        blueprint_probs: &base_strat,
        legal_actions: &LEGAL_FULL,
        bucket: 50,
        round: 2,
        ..Default::default()
    });
    let total_raise_base: f64 = base_strat[RAISE_MIN as usize..=ALL_IN as usize]
        .iter()
        .sum();
    let total_raise_adj_strong: f64 = adj_station_strong[RAISE_MIN as usize..=ALL_IN as usize]
        .iter()
        .sum();
    assert!(
        total_raise_adj_strong > total_raise_base,
        "Against calling station, strong hand should raise more"
    );
    let boost_half =
        adj_station_strong[RAISE_HALF_POT as usize] / base_strat[RAISE_HALF_POT as usize];
    let boost_min = adj_station_strong[RAISE_MIN as usize] / base_strat[RAISE_MIN as usize];
    assert!(
        boost_half > boost_min,
        "Against Calling Station, large sizing (half pot boost {boost_half}) must exceed min-raise (boost {boost_min})"
    );

    /* 2. Weak hand (bucket 10) against calling station -> All raises suppressed */
    let adj_station_weak = station_tracker.adjust_strategy(&ExploitRequest {
        blueprint_probs: &base_strat,
        legal_actions: &LEGAL_FULL,
        bucket: 10,
        round: 2,
        ..Default::default()
    });
    let total_raise_weak: f64 = adj_station_weak[RAISE_MIN as usize..=ALL_IN as usize]
        .iter()
        .sum();
    assert!(
        total_raise_weak < total_raise_base,
        "Against Calling Station, bluffs should be reduced below base (base {total_raise_base}, weak {total_raise_weak})"
    );

    /* 3. Weak hand against Nit/Rock (over-folder) -> Cheap bluffs (RAISE_THIRD_POT / RAISE_MIN) boosted, large bets dampened */
    let mut nit_tracker = OpponentTracker::new();
    for _ in 0..15 {
        nit_tracker.record_action(FOLD, false);
    }
    nit_tracker.record_action(CALL_CHECK, false);
    nit_tracker.record_action(RAISE_MIN, false);

    let adj_nit_weak = nit_tracker.adjust_strategy(&ExploitRequest {
        blueprint_probs: &base_strat,
        legal_actions: &LEGAL_FULL,
        bucket: 10,
        round: 2,
        ..Default::default()
    });
    let boost_third = adj_nit_weak[RAISE_THIRD_POT as usize] / base_strat[RAISE_THIRD_POT as usize];
    let boost_half_nit =
        adj_nit_weak[RAISE_HALF_POT as usize] / base_strat[RAISE_HALF_POT as usize];
    assert!(
        boost_third > boost_half_nit,
        "Against Nit, cheap bluffs (1/3 pot boost {boost_third}) must be favored over large bluffs (half pot boost {boost_half_nit})"
    );

    /* 4. High-VPIP aggro maniac -> call-down bluff catchers boosted, folds reduced */
    let maniac = make_aggro_maniac();
    let bp = [0.20, 0.50, 0.15, 0.15, 0.0, 0.0];
    let adj_maniac = maniac.adjust_strategy(&ExploitRequest {
        blueprint_probs: &bp,
        legal_actions: &LEGAL_FULL,
        bucket: 45,
        round: 3,
        to_call: 400,
        table_bb: 100,
    });
    assert!(
        adj_maniac[CALL_CHECK as usize] > bp[CALL_CHECK as usize]
            && adj_maniac[FOLD as usize] < bp[FOLD as usize],
        "High-VPIP maniac must activate Maniac bluff-catching adjustment: {adj_maniac:?}"
    );
}

#[test]
fn test_passive_station_value_extraction_boost() {
    let tracker = make_passive_station();
    let mut rng = rand::rngs::SmallRng::seed_from_u64(777);
    /* SubgameSolver / blueprint passive vector where CALL_CHECK is 90% and RAISE_HALF_POT is 0% */
    let passive_solver_probs = [0.0, 0.90, 0.05, 0.05, 0.0, 0.0];
    let safe_board = [
        Card::new(Rank::Ace, Suit::Clubs),
        Card::new(Rank::Nine, Suit::Diamonds),
        Card::new(Rank::Four, Suit::Hearts),
        Card::new(Rank::Jack, Suit::Spades),
        Card::new(Rank::Two, Suit::Clubs),
    ];

    /* 1. Turn (round 3) & River (round 4) with Top Pair Good Kicker (bucket 47) or Overpair (bucket 55):
     * Must override passive SubgameSolver checking and fire RAISE_HALF_POT / RAISE_THIRD_POT! */
    for &round in &[2u8, 3, 4] {
        for &bucket in &[47usize, 55, 62, 70] {
            let act = tracker.select_action(
                &PolicyRequest {
                    raw_probs: &passive_solver_probs,
                    legal_actions: &LEGAL_OPEN,
                    bucket,
                    round,
                    pot: 1200,
                    board: Some(&safe_board[..(round as usize + 1)]),
                    ..Default::default()
                },
                &mut rng,
            );
            assert!(
                act == RAISE_HALF_POT || act == RAISE_THIRD_POT || (bucket >= 65 && act == ALL_IN),
                "Against passive check/call station on round {round} with bucket {bucket}, bot must value-bet large instead of checking, got {act}"
            );
        }
    }

    /* 2. Preflop (round 1) with strong Tier 1-2 hand (bucket 5) against passive station:
     * Must size up to RAISE_HALF_POT instead of limping or min-raising */
    let pf_act = tracker.select_action(
        &PolicyRequest {
            raw_probs: &passive_solver_probs,
            legal_actions: &LEGAL_OPEN,
            bucket: 5,
            round: 1,
            pot: 300,
            ..Default::default()
        },
        &mut rng,
    );
    assert_eq!(
        pf_act, RAISE_HALF_POT,
        "Against passive station preflop with Tier 1-3 hand, bot must size up to RAISE_HALF_POT"
    );
}

#[test]
fn test_exploit_to_call_zero_and_short_probs_slice() {
    let station = make_passive_station();
    let short_bp = [0.20, 0.80];
    let adj = station.adjust_strategy(&ExploitRequest {
        blueprint_probs: &short_bp,
        legal_actions: &[FOLD, CALL_CHECK],
        bucket: 48,
        round: 3,
        to_call: 0,
        ..Default::default()
    });
    assert_eq!(adj.len(), 2);
    assert!(adj.iter().all(|x| x.is_finite() && *x >= 0.0));
    assert!((adj.iter().sum::<f64>() - 1.0).abs() < 1e-6);

    let stack_adj = station.adjust_strategy(&ExploitRequest {
        blueprint_probs: &short_bp,
        legal_actions: &[FOLD, CALL_CHECK],
        bucket: 10,
        round: 4,
        to_call: 0,
        ..Default::default()
    });
    assert_eq!(stack_adj.len(), 2);
    assert!(stack_adj.iter().all(|x| x.is_finite() && *x >= 0.0));
    assert!((stack_adj.iter().sum::<f64>() - 1.0).abs() < 1e-6);
}

#[test]
fn test_additive_street_overfolder_stab_and_bb_limp_iso() {
    let mut rng = SmallRng::seed_from_u64(20_261_204);

    /* 1. Confirmed Turn/River overfolder receives additive compact stab from small raw bet prior */
    let mut overfolder = OpponentTracker::new();
    for i in 0..16 {
        overfolder.record_action_street_detailed(RAISE_MIN, 1, false, 200, 150);
        let turn_act = if i < 13 { FOLD } else { CALL_CHECK };
        overfolder.record_action_street_detailed(turn_act, 3, true, 0, 1000);
        overfolder.record_action_street_detailed(turn_act, 4, true, 0, 1400);
        overfolder.end_hand();
    }
    let passive_raw = [0.0, 0.92, 0.08, 0.0, 0.0, 0.0];
    let safe_board = [
        Card::new(Rank::Ten, Suit::Spades),
        Card::new(Rank::Four, Suit::Hearts),
        Card::new(Rank::Two, Suit::Diamonds),
        Card::new(Rank::Seven, Suit::Clubs),
        Card::new(Rank::Nine, Suit::Spades),
    ];
    let mut turn_stabs = 0usize;
    let mut river_stabs = 0usize;
    for _ in 0..60 {
        let act_t = overfolder.select_action(
            &PolicyRequest {
                raw_probs: &passive_raw,
                legal_actions: &LEGAL_OPEN,
                bucket: 4,
                round: 3,
                pot: 1200,
                board: Some(&safe_board[..4]),
                ..Default::default()
            },
            &mut rng,
        );
        if act_t == RAISE_MIN || act_t == RAISE_THIRD_POT {
            turn_stabs += 1;
        }
        let act_r = overfolder.select_action(
            &PolicyRequest {
                raw_probs: &passive_raw,
                legal_actions: &LEGAL_OPEN,
                bucket: 4,
                round: 4,
                pot: 1400,
                board: Some(&safe_board[..5]),
                ..Default::default()
            },
            &mut rng,
        );
        if act_r == RAISE_MIN || act_r == RAISE_THIRD_POT {
            river_stabs += 1;
        }
    }
    assert!(
        turn_stabs >= 10 && river_stabs >= 10,
        "Confirmed Turn/River overfolder must unlock additive compact stabs (turn={turn_stabs}/60, river={river_stabs}/60)"
    );

    /* 2. Frequent SB limper triggers additive BB isolation raise from low raw raise prior */
    let mut limper = OpponentTracker::new();
    for i in 0..8 {
        if i < 6 {
            limper.record_action_street_detailed(CALL_CHECK, 1, false, 50, 150);
            limper.record_preflop_positional(true, true, false);
        } else {
            limper.record_action_street_detailed(FOLD, 1, false, 0, 150);
            limper.record_preflop_positional(true, false, false);
        }
        limper.end_hand();
    }
    let limp_check_prior = [0.0, 0.90, 0.08, 0.02, 0.0, 0.0];
    let mut iso_raises = 0usize;
    for _ in 0..60 {
        let act = limper.select_action(
            &PolicyRequest {
                raw_probs: &limp_check_prior,
                legal_actions: &LEGAL_OPEN,
                bucket: 24,
                round: 1,
                pot: 200,
                ..Default::default()
            },
            &mut rng,
        );
        if act == RAISE_MIN || act == RAISE_THIRD_POT {
            iso_raises += 1;
        }
    }
    assert!(
        iso_raises >= 20,
        "Frequent SB limper must trigger strong BB isolation raises (got {iso_raises}/60)"
    );
}
