use lil_poker_mccfr::{
    game::{
        config::{ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN},
        holdem::{
            ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET, RAISE_POT,
            RAISE_THIRD_POT, Rank, Suit,
        },
    },
    live::{
        ActionMapRequest, classify_preflop_raise_total, map_action_index, parse_card_str,
        parse_json_i32, pseudo_harmonic_action_mapping, pseudo_harmonic_action_weights,
        pseudo_harmonic_action_weights_for_round, pseudo_harmonic_prob,
    },
};
use rand::SeedableRng;
use serde_json::json;

#[test]
fn test_live_parse_card_str() {
    let ace_spades = parse_card_str("As").expect("parse As");
    assert_eq!(ace_spades.rank, Rank::Ace);
    assert_eq!(ace_spades.suit, Suit::Spades);

    let ten_hearts = parse_card_str("10h").expect("parse 10h");
    assert_eq!(ten_hearts.rank, Rank::Ten);
    assert_eq!(ten_hearts.suit, Suit::Hearts);

    let ten_diamonds = parse_card_str("Td").expect("parse Td");
    assert_eq!(ten_diamonds.rank, Rank::Ten);
    assert_eq!(ten_diamonds.suit, Suit::Diamonds);

    let king_spades_unicode = parse_card_str("K♠").expect("parse unicode K♠");
    assert_eq!(king_spades_unicode.rank, Rank::King);
    assert_eq!(king_spades_unicode.suit, Suit::Spades);

    let quoted_queen_clubs = parse_card_str("'Q♣'").expect("parse quoted 'Q♣'");
    assert_eq!(quoted_queen_clubs.rank, Rank::Queen);
    assert_eq!(quoted_queen_clubs.suit, Suit::Clubs);

    assert!(parse_card_str("").is_none());
    assert!(parse_card_str("Xx").is_none());
}

#[test]
fn test_live_parse_json_i32() {
    let i = json!(42);
    assert_eq!(parse_json_i32(Some(&i)), 42);

    let f = json!(123.0);
    assert_eq!(parse_json_i32(Some(&f)), 123);

    let s = json!("500");
    assert_eq!(parse_json_i32(Some(&s)), 500);

    assert_eq!(parse_json_i32(None), 0);

    /* Reject out-of-range i64 and fractional floats instead of silently wrapping/truncating */
    assert_eq!(
        lil_poker_mccfr::live::parse_json_opt_i32(Some(&json!(i64::MAX))),
        None
    );
    assert_eq!(
        lil_poker_mccfr::live::parse_json_opt_i32(Some(&json!(i64::MIN))),
        None
    );
    assert_eq!(
        lil_poker_mccfr::live::parse_json_opt_i32(Some(&json!(123.5))),
        None
    );
    assert_eq!(
        lil_poker_mccfr::live::parse_json_opt_i32(Some(&json!(-50.0))),
        Some(-50)
    );
}

#[test]
fn test_live_map_action_index() {
    let legal = vec![
        "fold".to_string(),
        "check".to_string(),
        "call".to_string(),
        "raise".to_string(),
        "allin".to_string(),
    ];

    /* Index 0 (Fold): Facing no bet (to_call == 0) -> should prefer check! */
    let (act_free, amt_free) = map_action_index(&ActionMapRequest {
        action_idx: FOLD as usize,
        legal: &legal,
        to_call: 0,
        pot: 100,
        ..Default::default()
    })
    .expect("map index 0 when free");
    assert_eq!(act_free, "check");
    assert_eq!(amt_free, 0);

    /* Index 0 (Fold): Facing bet (to_call > 0) -> should fold */
    let (act_facing_bet, _) = map_action_index(&ActionMapRequest {
        action_idx: FOLD as usize,
        legal: &legal,
        to_call: 50,
        pot: 100,
        ..Default::default()
    })
    .expect("map index 0 facing bet");
    assert_eq!(act_facing_bet, "fold");

    /* Index 1 (Call / Check): When to_call > 0 -> call, when to_call == 0 -> check */
    let (act_call, amt_call) = map_action_index(&ActionMapRequest {
        action_idx: CALL_CHECK as usize,
        legal: &legal,
        to_call: 50,
        pot: 100,
        ..Default::default()
    })
    .expect("map index 1 facing bet");
    assert_eq!(act_call, "call", "Facing bet must map to call, not check!");
    assert_eq!(amt_call, 0);

    let (act_check, amt_check) = map_action_index(&ActionMapRequest {
        action_idx: CALL_CHECK as usize,
        legal: &legal,
        to_call: 0,
        pot: 150,
        round: 2,
        ..Default::default()
    })
    .expect("map index 1 when free");
    assert_eq!(
        act_check, "check",
        "Free action must map to check, not call!"
    );
    assert_eq!(amt_check, 0);

    /* Index 5 (Raise Pot) on Flop: dry (100%) vs wet (110%) board */
    let (_, amt_dry) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_POT as usize,
        legal: &legal,
        pot: 1000,
        round: ROUND_FLOP,
        is_wet: false,
        ..Default::default()
    })
    .expect("raise pot dry");
    let (_, amt_wet) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_POT as usize,
        legal: &legal,
        pot: 1000,
        round: ROUND_FLOP,
        is_wet: true,
        ..Default::default()
    })
    .expect("raise pot wet");
    assert!(
        amt_wet > amt_dry,
        "Wet board raise pot should size larger than dry board"
    );

    /* Index 7 (All-in) */
    let (act_allin, _) = map_action_index(&ActionMapRequest {
        action_idx: ALL_IN as usize,
        legal: &legal,
        to_call: 50,
        pot: 100,
        ..Default::default()
    })
    .expect("allin");
    assert_eq!(act_allin, "allin");
}

#[test]
fn test_live_map_action_index_round() {
    let legal = vec![
        "fold".to_string(),
        "check".to_string(),
        "call".to_string(),
        "raise".to_string(),
        "allin".to_string(),
    ];

    /* On River (round 4), RAISE_OVERBET should be polarized 150% pot overbet (1500 chips) */
    let (_, amt_river) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_OVERBET as usize,
        legal: &legal,
        pot: 1000,
        round: ROUND_RIVER,
        ..Default::default()
    })
    .expect("river overbet sizing");
    assert_eq!(
        amt_river, 1500,
        "River overbet sizing must scale to 150% pot (1500)"
    );

    /* On Turn (round 3), RAISE_OVERBET should be polarized 135% pot overbet (1350 chips) */
    let (_, amt_turn) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_OVERBET as usize,
        legal: &legal,
        pot: 1000,
        round: ROUND_TURN,
        ..Default::default()
    })
    .expect("turn overbet sizing");
    assert_eq!(
        amt_turn, 1350,
        "Turn overbet sizing must scale to 135% pot (1350)"
    );

    /* On Flop (round 2): 33% RAISE_MIN (333), 50% RAISE_THIRD_POT (500), 75% RAISE_HALF_POT (750), 100%/110% RAISE_POT (1000 / 1100) */
    let (_, amt_flop_33) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_MIN as usize,
        legal: &legal,
        pot: 1000,
        round: ROUND_FLOP,
        ..Default::default()
    })
    .expect("flop 33% sizing");
    assert_eq!(amt_flop_33, 333);

    let (_, amt_flop_50) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_THIRD_POT as usize,
        legal: &legal,
        pot: 1000,
        round: ROUND_FLOP,
        is_wet: false,
        ..Default::default()
    })
    .expect("flop 50% sizing");
    let (_, amt_turn_55) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_THIRD_POT as usize,
        legal: &legal,
        pot: 1000,
        round: ROUND_TURN,
        ..Default::default()
    })
    .expect("turn 55% sizing");
    let (_, amt_half_75) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_HALF_POT as usize,
        legal: &legal,
        pot: 1000,
        round: ROUND_FLOP,
        ..Default::default()
    })
    .expect("flop 75% sizing");
    assert_eq!((amt_flop_50, amt_turn_55, amt_half_75), (500, 550, 750));

    let (_, amt_flop_dry) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_POT as usize,
        legal: &legal,
        pot: 1000,
        round: ROUND_FLOP,
        is_wet: false,
        ..Default::default()
    })
    .expect("flop dry 100% sizing");
    let (_, amt_flop_wet) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_POT as usize,
        legal: &legal,
        pot: 1000,
        round: ROUND_FLOP,
        is_wet: true,
        ..Default::default()
    })
    .expect("flop wet 110% sizing");
    assert_eq!(amt_flop_dry, 1000);
    assert_eq!(amt_flop_wet, 1100);

    /* 8-action street-aware pseudo-harmonic translation ladder */
    let pf_blend = pseudo_harmonic_action_weights_for_round(650, 1000, 8000, ROUND_PREFLOP);
    assert_eq!(
        (pf_blend.low_action, pf_blend.high_action),
        (RAISE_THIRD_POT, RAISE_HALF_POT)
    );
    let flop_blend = pseudo_harmonic_action_weights_for_round(900, 1000, 8000, ROUND_FLOP);
    assert_eq!(
        (flop_blend.low_action, flop_blend.high_action),
        (RAISE_HALF_POT, RAISE_POT)
    );
    let flop_shove_blend = pseudo_harmonic_action_weights_for_round(1400, 1000, 8000, ROUND_FLOP);
    assert_eq!(
        (flop_shove_blend.low_action, flop_shove_blend.high_action),
        (RAISE_POT, ALL_IN)
    );
    let turn_blend = pseudo_harmonic_action_weights_for_round(1200, 1000, 8000, ROUND_TURN);
    assert_eq!(
        (turn_blend.low_action, turn_blend.high_action),
        (RAISE_POT, RAISE_OVERBET)
    );
    let river_blend = pseudo_harmonic_action_weights_for_round(2000, 1000, 8000, ROUND_RIVER);
    assert_eq!(
        (river_blend.low_action, river_blend.high_action),
        (RAISE_OVERBET, ALL_IN)
    );

    /* HU Preflop unopened 2.25x / 3.0x / 3.5x BB ladder (and 450 at bb=200) */
    let hu_open_base = ActionMapRequest {
        legal: &legal,
        to_call: 50,
        pot: 150,
        round: ROUND_PREFLOP,
        table_bb: 100,
        my_chips: 9950,
        current_bet: 100,
        ..Default::default()
    };
    let (_, hu_open_min) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_MIN as usize,
        ..hu_open_base
    })
    .expect("HU 2.25x open");
    let (_, hu_open_third) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_THIRD_POT as usize,
        ..hu_open_base
    })
    .expect("HU 3.0x open");
    let (_, hu_open_half) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_HALF_POT as usize,
        ..hu_open_base
    })
    .expect("HU 3.5x open");
    assert_eq!((hu_open_min, hu_open_third, hu_open_half), (225, 300, 350));
    let (_, hu_open_min_bb200) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_MIN as usize,
        legal: &legal,
        to_call: 100,
        pot: 300,
        round: ROUND_PREFLOP,
        table_bb: 200,
        my_chips: 19900,
        current_bet: 200,
        ..Default::default()
    })
    .expect("HU 2.25x open at bb=200");
    assert_eq!(hu_open_min_bb200, 450);

    /* HU Preflop 3.5x 3-bet via RAISE_THIRD_POT and 4.25x via RAISE_HALF_POT */
    let hu_3bet_base = ActionMapRequest {
        legal: &legal,
        to_call: 150,
        pot: 350,
        round: ROUND_PREFLOP,
        table_bb: 100,
        my_chips: 9900,
        current_bet: 250,
        ..Default::default()
    };
    let (_, hu_3bet_min) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_MIN as usize,
        ..hu_3bet_base
    })
    .expect("HU 3.0x 3bet");
    let (_, hu_3bet_amt) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_THIRD_POT as usize,
        ..hu_3bet_base
    })
    .expect("HU 3.5x 3bet");
    let (_, hu_3bet_half) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_HALF_POT as usize,
        ..hu_3bet_base
    })
    .expect("HU 4.25x 3bet");
    assert_eq!((hu_3bet_min, hu_3bet_amt, hu_3bet_half), (750, 875, 1062));
    assert!(hu_3bet_min < hu_3bet_amt && hu_3bet_amt < hu_3bet_half);
}

#[test]
fn test_pseudo_harmonic_mapping_bounds() {
    /* 1. Pseudo-Harmonic probability boundary conditions */
    assert_eq!(pseudo_harmonic_prob(100, 100, 300, 1000), 1.0);
    assert_eq!(pseudo_harmonic_prob(300, 100, 300, 1000), 0.0);
    let p_mid = pseudo_harmonic_prob(200, 100, 300, 1000);
    assert!(p_mid > 0.0 && p_mid < 1.0);

    /* 2. Action mapping preserves bounds */
    let mut rng = rand::rngs::SmallRng::seed_from_u64(42);
    let act_min = pseudo_harmonic_action_mapping(100, 1000, 8000, &mut rng);
    assert_eq!(act_min, RAISE_MIN, "Small bet must map to min-raise");

    let act_shove = pseudo_harmonic_action_mapping(8500, 1000, 8000, &mut rng);
    assert_eq!(act_shove, ALL_IN, "Huge bet must map to all-in");
}

#[test]
fn test_protocol_6max_limp_pot_and_multiway_3bet_sizing() {
    let legal = vec![
        "fold".to_string(),
        "call".to_string(),
        "raise".to_string(),
        "allin".to_string(),
    ];

    /* 1. 6-max limped pot: bb=400, current_bet=400, to_call=400, pot=1800 -> ISO open 1400 (3.5 BB), not 3-bet bloat */
    let (_, limp_iso_amt) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_HALF_POT as usize,
        legal: &legal,
        to_call: 400,
        pot: 1800,
        is_wet: false,
        round: 1,
        table_bb: 400,
        my_chips: 20000,
        current_bet: 400,
        ..Default::default()
    })
    .expect("map limp iso");
    assert_eq!(
        limp_iso_amt, 1400,
        "Limped 6-max ISO raise should be 3.5x BB (1400), not bloated by multiway limps"
    );

    /* 2. Multiway 3-bet: bb=400, open current_bet=1200 + 2 callers -> pot=4200, to_call=1200 -> 4.25x of 1200 = 5100 */
    let (_, mw_3bet_amt) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_HALF_POT as usize,
        legal: &legal,
        to_call: 1200,
        pot: 4200,
        is_wet: false,
        round: 1,
        table_bb: 400,
        my_chips: 20000,
        current_bet: 1200,
        ..Default::default()
    })
    .expect("map multiway 3bet");
    assert_eq!(
        mw_3bet_amt, 5100,
        "Multiway 3-bet vs 1200 open must scale off current_bet=1200 (5100), not inflated pot"
    );

    /* 3. Compact 2.4x preflop 4-bet sizing when opp_bet_pf > 5 BB (1400 -> 3360, strictly monotonic across MIN/THIRD/HALF) */
    let four_bet_req = ActionMapRequest {
        legal: &legal,
        to_call: 1150,
        pot: 1650,
        is_wet: false,
        round: ROUND_PREFLOP,
        table_bb: 100,
        my_chips: 10600,
        current_bet: 1400,
        ..Default::default()
    };
    let (_, four_bet_min) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_MIN as usize,
        ..four_bet_req
    })
    .expect("map 4-bet min");
    let (_, four_bet_amt) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_THIRD_POT as usize,
        ..four_bet_req
    })
    .expect("map 4-bet third");
    let (_, four_bet_half) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_HALF_POT as usize,
        ..four_bet_req
    })
    .expect("map 4-bet half");
    assert_eq!(
        (four_bet_min, four_bet_amt, four_bet_half),
        (2940, 3360, 3920)
    );

    /* 4. Compact 4-bet sizing also applies vs min-3-bets <= 5 BB when hero has already raised preflop */
    for (bb, current_bet, to_call, pot, my_chips, expected) in [
        (200, 890, 440, 1340, 13278, (1869, 2136, 2492)),
        (100, 400, 175, 625, 8525, (840, 960, 1120)),
    ] {
        let min_4bet_req = ActionMapRequest {
            legal: &legal,
            to_call,
            pot,
            is_wet: false,
            round: ROUND_PREFLOP,
            table_bb: bb,
            my_chips,
            current_bet,
            ..Default::default()
        };
        let (_, m_min) = map_action_index(&ActionMapRequest {
            action_idx: RAISE_MIN as usize,
            ..min_4bet_req
        })
        .expect("min 3bet 4bet-min");
        let (_, m_third) = map_action_index(&ActionMapRequest {
            action_idx: RAISE_THIRD_POT as usize,
            ..min_4bet_req
        })
        .expect("min 3bet 4bet-third");
        let (_, m_half) = map_action_index(&ActionMapRequest {
            action_idx: RAISE_HALF_POT as usize,
            ..min_4bet_req
        })
        .expect("min 3bet 4bet-half");
        assert_eq!((m_min, m_third, m_half), expected);
    }
}

#[test]
fn test_sb_150_300_allin_never_leaves_one_chip() {
    let legal_with_allin = vec![
        "fold".to_string(),
        "call".to_string(),
        "raise".to_string(),
        "all_in".to_string(),
    ];
    let legal_raise_only = vec!["fold".to_string(), "call".to_string(), "raise".to_string()];

    for (bb, sb, stack, expected_total) in [
        (300, 150, 4381, 4531),
        (400, 200, 1761, 1961),
        (600, 300, 4364, 4664),
    ] {
        let (act, amt) = map_action_index(&ActionMapRequest {
            action_idx: ALL_IN as usize,
            legal: &legal_with_allin,
            to_call: sb,
            pot: bb + sb,
            is_wet: false,
            round: 1,
            table_bb: bb,
            my_chips: stack,
            current_bet: bb,
            ..Default::default()
        })
        .expect("map SB all_in");
        assert_eq!(act, "all_in");
        assert_eq!(amt, 0);

        let (raise_act, raise_amt) = map_action_index(&ActionMapRequest {
            action_idx: ALL_IN as usize,
            legal: &legal_raise_only,
            to_call: sb,
            pot: bb + sb,
            is_wet: false,
            round: 1,
            table_bb: bb,
            my_chips: stack,
            current_bet: bb,
            ..Default::default()
        })
        .expect("map SB raise fallback for full stack");
        assert_eq!(raise_act, "raise");
        assert_eq!(raise_amt, expected_total);
    }

    /* Micro-stack clamp: a bet larger than remaining stack must jam/clamp to exact my_chips */
    let micro_allin = vec![
        "check".to_string(),
        "raise".to_string(),
        "all_in".to_string(),
    ];
    let (m_act, m_amt) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_MIN as usize,
        legal: &micro_allin,
        to_call: 0,
        pot: 16368,
        round: ROUND_TURN,
        table_bb: 400,
        my_chips: 1,
        current_bet: 0,
        ..Default::default()
    })
    .expect("micro stack clamp allin");
    assert_eq!((m_act.as_str(), m_amt), ("all_in", 0));

    let micro_raise_only = vec!["check".to_string(), "raise".to_string()];
    let (mr_act, mr_amt) = map_action_index(&ActionMapRequest {
        action_idx: RAISE_MIN as usize,
        legal: &micro_raise_only,
        to_call: 0,
        pot: 16368,
        round: ROUND_TURN,
        table_bb: 400,
        my_chips: 1,
        current_bet: 0,
        ..Default::default()
    })
    .expect("micro stack clamp raise");
    assert_eq!((mr_act.as_str(), mr_amt), ("raise", 1));
}

#[test]
fn test_pseudo_harmonic_weights_smooth_overbet_interpolation() {
    /* Smooth weight transitions across RAISE_MIN -> RAISE_THIRD_POT -> RAISE_HALF_POT -> ALL_IN */
    let b_mid = pseudo_harmonic_action_weights(450, 1000, 8000);
    assert_eq!(b_mid.low_action, RAISE_MIN);
    assert_eq!(b_mid.high_action, RAISE_THIRD_POT);
    assert!(b_mid.low_weight > 0.0 && b_mid.low_weight < 1.0);

    let b_overbet = pseudo_harmonic_action_weights(1500, 1000, 8000);
    assert_eq!(b_overbet.low_action, RAISE_POT);
    assert_eq!(b_overbet.high_action, ALL_IN);
    assert!(
        b_overbet.low_weight > 0.1 && b_overbet.low_weight < 0.99,
        "150% pot flop overbet below allin threshold must smoothly interpolate between RAISE_POT and ALL_IN, got {b_overbet:?}"
    );

    let b_bigger_overbet = pseudo_harmonic_action_weights(4500, 1000, 8000);
    assert_eq!(b_bigger_overbet.low_action, RAISE_POT);
    assert_eq!(b_bigger_overbet.high_action, ALL_IN);
    assert!(
        b_bigger_overbet.low_weight < b_overbet.low_weight,
        "Larger overbet must shift weight monotonically toward ALL_IN"
    );

    /* River pseudo-harmonic anchors align 150% pot exactly with RAISE_OVERBET */
    let b_river_150 = pseudo_harmonic_action_weights_for_round(1500, 1000, 8000, ROUND_RIVER);
    assert_eq!(b_river_150.low_action, RAISE_OVERBET);
    assert_eq!(b_river_150.low_weight, 1.0);
}

#[test]
fn test_classify_preflop_raise_total_opens_3bets_and_4bets() {
    let bb = 100;
    let allin_thresh = 3500;

    /* Unopened raises */
    assert_eq!(
        classify_preflop_raise_total(225, 0, 0, bb, allin_thresh),
        Some(RAISE_MIN)
    );
    assert_eq!(
        classify_preflop_raise_total(300, 0, 0, bb, allin_thresh),
        Some(RAISE_THIRD_POT)
    );
    assert_eq!(
        classify_preflop_raise_total(400, 0, 0, bb, allin_thresh),
        Some(RAISE_HALF_POT)
    );
    assert_eq!(
        classify_preflop_raise_total(600, 0, 0, bb, allin_thresh),
        None
    );

    /* 3-bets must map to compact raise slots instead of ALL_IN */
    assert_eq!(
        classify_preflop_raise_total(900, 300, 1, bb, allin_thresh),
        Some(RAISE_MIN)
    );
    assert_eq!(
        classify_preflop_raise_total(956, 225, 1, bb, allin_thresh),
        Some(RAISE_HALF_POT)
    );
    assert_eq!(
        classify_preflop_raise_total(1800, 300, 1, bb, allin_thresh),
        None
    );

    /* 4-bets */
    assert_eq!(
        classify_preflop_raise_total(2200, 900, 2, bb, allin_thresh),
        Some(RAISE_THIRD_POT)
    );
    assert_eq!(
        classify_preflop_raise_total(3000, 900, 2, bb, allin_thresh),
        None
    );
}
