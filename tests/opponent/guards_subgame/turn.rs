use lil_poker_mccfr::{
    cfr::{GuardId, GuardSet, OpponentTracker},
    game::{
        config::HOLDEM_NUM_ACTIONS,
        holdem::{ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT},
    },
};
use rand::{SeedableRng, rngs::SmallRng};

use crate::opponent::{
    LEGAL_FULL, LEGAL_OPEN, LEGAL_SHOVE, PROBS_FOLD_HEAVY, PROBS_OPEN_JAM, Spot, make_aggro_maniac,
    make_overbet_bluffer, probs6,
};

#[test]
fn test_subgame_turn_shove_and_overbet_folds() {
    type FoldCase<'a> = (Spot, &'a OpponentTracker, &'a [u8], &'a [f64], &'a str);
    const CALL_HEAVY: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.95, 0.0, 0.0, 0.0, 0.0]);
    const CALL_HEAVY_90: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.10, 0.90, 0.0, 0.0, 0.0, 0.0]);

    let neutral = OpponentTracker::new();
    let overbet = make_overbet_bluffer();
    let maniac = make_aggro_maniac();
    let mut rng = SmallRng::seed_from_u64(20_261_120);

    let cases: Vec<FoldCase<'_>> = vec![
        (
            Spot::post("As 4c", "5s 6c 2d Ah")
                .pot(8314, 9010)
                .stacks(100, 8314),
            &neutral,
            &LEGAL_FULL,
            &CALL_HEAVY,
            "As 4c must fold to 11.9x pot turn jam in subgame",
        ),
        (
            Spot::post("7d Ks", "6h Jc 7s Jh")
                .pot(1906, 4578)
                .stacks(300, 3285),
            &neutral,
            &LEGAL_FULL,
            &CALL_HEAVY,
            "Turn middle pair on paired J-high board facing committing barrel must fold",
        ),
        (
            Spot::post("4s 4c", "Jh 7c 7h 5h")
                .pot(1500, 4500)
                .stacks(400, 7164),
            &neutral,
            &LEGAL_FULL,
            &CALL_HEAVY,
            "Underpair without flush suit on paired 3-flush turn must fold to 3.75 BB bet",
        ),
        (
            Spot::post("Js Jh", "6h 3c 6s Ah")
                .pot(3375, 7125)
                .stacks(150, 7975)
                .opp(Some(4600)),
            &neutral,
            &LEGAL_FULL,
            &CALL_HEAVY,
            "Underpair on paired A-high turn must fold to 90% pot barrel",
        ),
        (
            Spot::post("Ks 7d", "Kh Jc 9s Td")
                .pot(2812, 6262)
                .stacks(300, 5649),
            &neutral,
            &LEGAL_FULL,
            &CALL_HEAVY,
            "Bare top pair on 4-straight turn must fold to 80% pot barrel",
        ),
        (
            Spot::post("Qc Qh", "Kh 7h 2c 9s")
                .pot(3666, 10578)
                .stacks(200, 7026),
            &neutral,
            &LEGAL_FULL,
            &CALL_HEAVY,
            "Underpair QQ on K-high turn facing 18 BB barrel committing >50% stack must fold",
        ),
        (
            Spot::post("6d 7h", "3s Kh 4c Js")
                .pot(1247, 3157)
                .stacks(100, 9000),
            &neutral,
            &LEGAL_FULL,
            &CALL_HEAVY,
            "6d 7h gutshot must fold on turn facing 40% pot bet in subgame",
        ),
        (
            Spot::post("7s 2c", "Jd 2d 9c Kh")
                .pot(3600, 6000)
                .stacks(200, 5000),
            &overbet,
            &LEGAL_FULL,
            &CALL_HEAVY,
            "7s 2c bottom pair must fold to 18 BB turn raise even vs overbet bluffer",
        ),
        (
            Spot::post("Jd 2c", "3d Js 7d Kd")
                .pot(4040, 7160)
                .stacks(400, 4040)
                .opp(Some(0)),
            &overbet,
            &LEGAL_FULL,
            &CALL_HEAVY,
            "Below-top-pair on 3-flush turn must fold to overbet jam even vs overbet bluffer",
        ),
        (
            Spot::post("Js 7c", "Ah 9d 6d 7h")
                .pot(4797, 7995)
                .stacks(150, 5451),
            &overbet,
            &LEGAL_SHOVE,
            &CALL_HEAVY,
            "3rd pair Js 7c facing 32 BB Turn raise must fold even vs overbet bluffer",
        ),
        (
            Spot::post("2s 2c", "4h 6c Jd Qc")
                .pot(1200, 2000)
                .stacks(150, 2125),
            &overbet,
            &LEGAL_FULL,
            &CALL_HEAVY_90,
            "Bare underpair 22 under 4 overcards facing 56% stack turn overbet must fold",
        ),
        (
            Spot::post("5d 6d", "Ad 6c 8c Kh")
                .pot(8233, 22393)
                .stacks(300, 8233)
                .opp(Some(0)),
            &maniac,
            &LEGAL_FULL,
            &CALL_HEAVY,
            "Bottom pair must fold to turn all-in at 26.9% pot odds",
        ),
        (
            Spot::post("Ad 6h", "8d As 5c 2s")
                .pot(5000, 10000)
                .stacks(200, 6000),
            &neutral,
            &LEGAL_FULL,
            &CALL_HEAVY,
            "Weak-kicker Top Pair without redraw must fold to giant Turn raise in bloated pot",
        ),
        (
            Spot::post("5c 9c", "7c Kc 2d Th")
                .pot(1332, 3600)
                .stacks(200, 8000),
            &neutral,
            &LEGAL_FULL,
            &CALL_HEAVY,
            "Non-nut Turn flush draw facing >= 6 BB raise at 27% pot odds must fold",
        ),
    ];

    for (spot, tracker, legal, probs, msg) in cases {
        let (act, tr) = spot.subgame().once(tracker, probs, legal, &mut rng);
        let reasons = tr.guard_reasons;
        assert_eq!(act, FOLD, "{msg} (reasons: {reasons:?})");
    }
}

#[test]
fn test_subgame_turn_caps_and_pot_control() {
    type CapCase<'a> = (Spot, &'a OpponentTracker, &'a [u8], &'a [f64], u8, &'a str);
    const RAW_ALLIN: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.05, 0.0, 0.05, 0.0, 0.90]);
    const SHOVE_HEAVY: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.10, 0.0, 0.0, 0.25, 0.60]);
    const BET_HEAVY: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.10, 0.10, 0.40, 0.40, 0.0]);
    const RAISE_HEAVY: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.20, 0.30, 0.30, 0.20, 0.0]);
    const OVERBET_HEAVY: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.15, 0.05, 0.05, 0.75, 0.0]);
    const JAM_HEAVY: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.25, 0.25, 0.0, 0.0, 0.50]);

    let neutral = OpponentTracker::new();
    let overbet = make_overbet_bluffer();
    let maniac = make_aggro_maniac();
    let mut rng = SmallRng::seed_from_u64(20_261_121);

    /* Extreme >20x pot Turn flush ALL_IN must be capped into standard value sizing */
    let (act_flush, _) = Spot::post("4d Td", "Ad 3c 9d 7d")
        .pot(0, 400)
        .stacks(100, 9300)
        .subgame()
        .once(&neutral, &RAW_ALLIN, &LEGAL_OPEN, &mut rng);
    assert_ne!(
        act_flush, ALL_IN,
        "Extreme >20x pot Turn flush ALL_IN must be capped into standard value sizing"
    );

    let bottom_two = Spot::post("3c 4c", "4s Ah Jc 3h")
        .pot(1574, 3411)
        .stacks(100, 9000)
        .subgame();
    assert_eq!(bottom_two.bucket, 58);

    /* bound: CALL_CHECK -> eq CALL_CHECK; ALL_IN -> ne ALL_IN; otherwise < bound */
    let cases: Vec<CapCase<'_>> = vec![
        (
            Spot::post("6h 6c", "2c 3d 9d Kc")
                .pot(1200, 3600)
                .stacks(400, 7218)
                .opp(Some(8000)),
            &neutral,
            &LEGAL_FULL,
            &SHOVE_HEAVY,
            RAISE_MIN,
            "Turn underpair facing 3 BB bet must never raise or shove",
        ),
        (
            Spot::post("Th 9d", "3h As 9s Jc")
                .pot(0, 3000)
                .stacks(200, 12000),
            &neutral,
            &LEGAL_OPEN,
            &BET_HEAVY,
            CALL_CHECK,
            "Turn middle/weak pair in bloated pot must check instead of leading out",
        ),
        (
            bottom_two,
            &neutral,
            &LEGAL_FULL,
            &RAISE_HEAVY,
            CALL_CHECK,
            "Deep-stack Turn bottom two pair facing raise must flat-call instead of 3-betting",
        ),
        (
            Spot::post("Js 7c", "Ah 9d 6d 7h")
                .pot(0, 800)
                .stacks(150, 6800),
            &overbet,
            &LEGAL_OPEN,
            &OVERBET_HEAVY,
            RAISE_HALF_POT,
            "Weak 3rd pair must never lead 1.5x RAISE_HALF_POT on Turn",
        ),
        (
            Spot::post("7s 8d", "Ts Jd 7d 8h")
                .pot(2033, 3173)
                .stacks(400, 3598),
            &neutral,
            &LEGAL_FULL,
            &JAM_HEAVY,
            RAISE_MIN,
            "Two pair without straight on 4-straight Turn must cap raises",
        ),
        (
            Spot::post("Kc Qs", "Th Jh Ts 3c")
                .pot(0, 3850)
                .stacks(100, 5700),
            &neutral,
            &LEGAL_OPEN,
            &PROBS_OPEN_JAM,
            ALL_IN,
            "Turn OESD on paired board must cap open-jam ALL_IN",
        ),
        (
            Spot::post("Ad 6h", "8d As 5c 2s")
                .pot(0, 1600)
                .stacks(200, 9000),
            &neutral,
            &LEGAL_OPEN,
            &OVERBET_HEAVY,
            RAISE_HALF_POT,
            "Dry weak-kicker Top Pair must cap 135% Turn overbet RAISE_HALF_POT",
        ),
        (
            Spot::post("Qd 4h", "9d 8s Qh 7c")
                .pot(0, 1200)
                .stacks(150, 9000),
            &neutral,
            &LEGAL_OPEN,
            &OVERBET_HEAVY,
            RAISE_HALF_POT,
            "Vulnerable weak-kicker Top Pair must cap 135% Turn overbet RAISE_HALF_POT",
        ),
    ];

    for (spot, tracker, legal, probs, bound, msg) in cases {
        let spot = spot.subgame();
        let bucket = spot.bucket;
        for _ in 0..40 {
            let (act, tr) = spot.once(tracker, probs, legal, &mut rng);
            let reasons = tr.guard_reasons;
            match bound {
                CALL_CHECK => assert_eq!(act, CALL_CHECK, "{msg} (bucket {bucket}, got {act})"),
                ALL_IN => assert_ne!(act, ALL_IN, "{msg} (reasons: {reasons:?})"),
                limit => assert!(act < limit, "{msg} (bucket {bucket}, got {act})"),
            }
        }
    }

    /* Deep Turn Top Pair >1.5x pot must cap ALL_IN; weak straight draw must strip 1.35x overbet vs maniac */
    let deep_tp_jam: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.26, 0.14, 0.0, 0.0, 0.60]);
    let weak_draw_donk: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.63, 0.04, 0.10, 0.23, 0.0]);
    let (tp_open_counts, tp_open_reasons) = Spot::post("8c Jc", "Js 3s 5h 6h")
        .pot(0, 3000)
        .stacks(150, 6852)
        .subgame()
        .sample(&neutral, &deep_tp_jam, &LEGAL_OPEN, 40, &mut rng);
    assert!(
        tp_open_counts[ALL_IN as usize] == 0
            && tp_open_reasons.contains(GuardId::PostOverbetAllinCap),
        "Deep Turn Top Pair >1.5x pot open-shove must cap ALL_IN (counts: {tp_open_counts:?}, reasons: {tp_open_reasons:?})"
    );
    let (draw_counts, draw_reasons) = Spot::post("Th Js", "9h 8h Kd 2s")
        .pot(0, 1074)
        .stacks(150, 11351)
        .subgame()
        .sample(&maniac, &weak_draw_donk, &LEGAL_OPEN, 40, &mut rng);
    assert!(
        draw_counts[RAISE_HALF_POT as usize] == 0
            && draw_counts[CALL_CHECK as usize] >= 30
            && draw_reasons.contains(GuardId::PostPotControlCap),
        "Turn weak straight draw vs maniac must strip 1.35x pot overbet-donk into check (counts: {draw_counts:?}, reasons: {draw_reasons:?})"
    );

    /* Clean unpaired dry Turn Overpair vs small bet must unlock raises without PostSubgameReraiseCap */
    let clean_op_raise: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.20, 0.25, 0.35, 0.20, 0.0]);
    let (op_counts, op_reasons) = Spot::post("As Ah", "Kd 8c 3s 2h")
        .pot(400, 1200)
        .stacks(100, 8500)
        .subgame()
        .sample(&neutral, &clean_op_raise, &LEGAL_FULL, 40, &mut rng);
    let op_raises: usize = op_counts[RAISE_MIN as usize..].iter().sum();
    assert!(
        !op_reasons.contains(GuardId::PostSubgameReraiseCap) && op_raises >= 25,
        "Clean Turn overpair facing small bet must unlock raises without PostSubgameReraiseCap (counts: {op_counts:?}, reasons: {op_reasons:?})"
    );

    /* Subgame Turn Set with compact/passive policy must not force PostPolarizedValueSizing */
    let compact_set: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.45, 0.35, 0.15, 0.05, 0.0]);
    let (_, set_reasons) = Spot::post("8h 8c", "Ad 8s 3c 4h")
        .pot(0, 1000)
        .stacks(100, 8000)
        .subgame()
        .sample(&neutral, &compact_set, &LEGAL_OPEN, 40, &mut rng);
    assert!(
        !set_reasons.contains(GuardId::PostPolarizedValueSizing),
        "Subgame Turn Set must preserve exact solver sizing without PostPolarizedValueSizing (reasons: {set_reasons:?})"
    );
}

#[test]
fn test_subgame_turn_value_bet_floors() {
    type FloorCase<'a> = (Spot, &'a [f64], usize, usize, bool, &'a str);
    const PASSIVE_88: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.88, 0.0, 0.12, 0.0, 0.0]);
    const PASSIVE_85: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.85, 0.10, 0.05, 0.0, 0.0]);
    const BET_HEAVY: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.10, 0.10, 0.45, 0.35, 0.0]);

    let neutral = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(20_261_125);

    let cases: Vec<FloorCase<'_>> = vec![
        (
            Spot::post("9s 6c", "6s 9d 5h 2c")
                .pot(0, 2152)
                .stacks(200, 15000)
                .opp(Some(1894)),
            &PASSIVE_88,
            80,
            45,
            false,
            "Top Two Pair at effective SPR 0.88 must value-bet majority of the time",
        ),
        (
            Spot::post("Tc 8d", "Ah 8s 3c 5d")
                .pot(0, 1600)
                .stacks(200, 9000),
            &BET_HEAVY,
            60,
            40,
            false,
            "Clean 8 BB SRP Turn middle pair must be free to bet",
        ),
        (
            Spot::post("Ac 3h", "Qh 6h 3c Ah")
                .pot(0, 1380)
                .stacks(100, 8600),
            &PASSIVE_85,
            80,
            35,
            true,
            "Turn Top Two Pair on 3-flush must shift passive checks into compact bets",
        ),
    ];

    for (spot, probs, trials, min_bets, compact_only, msg) in cases {
        let spot = spot.subgame();
        let (counts, _) = spot.sample(&neutral, probs, &LEGAL_OPEN, trials, &mut rng);
        let bets = if compact_only {
            counts[RAISE_MIN as usize] + counts[RAISE_THIRD_POT as usize]
        } else {
            counts[RAISE_MIN as usize..].iter().sum()
        };
        let bucket = spot.bucket;
        assert!(
            bets >= min_bets,
            "{msg} (bucket {bucket}, got {bets}/{trials})"
        );
    }
}

#[test]
fn test_subgame_turn_draw_and_overbet_bluffer_defense() {
    const DRAW_CALL_PROBS: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.10, 0.85, 0.05, 0.0, 0.0, 0.0]);

    let overbet = make_overbet_bluffer();
    let neutral = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(20_261_125);

    /* 1. Turn two pair + OESD vs overbet bluffer bluff-catches instead of folding */
    let paired_draw = Spot::post("Td 9d", "Jh Qc Th Jd")
        .pot(7700, 13700)
        .stacks(300, 8700)
        .subgame();
    let mut calls = 0usize;
    for _ in 0..60 {
        let (act, tr) = paired_draw.once(&overbet, &PROBS_FOLD_HEAVY, &LEGAL_SHOVE, &mut rng);
        let reasons = tr.guard_reasons;
        let bucket = paired_draw.bucket;
        assert!(
            !reasons.contains(GuardId::ShoveDefenseFold)
                && !reasons.contains(GuardId::PostBarrelFold),
            "Paired turn hand (bucket {bucket}) vs overbet bluffer must not force-fold ({reasons:?})"
        );
        if act == CALL_CHECK {
            calls += 1;
        }
    }
    assert!(
        calls >= 35,
        "Turn hand vs overbet bluffer must bluff-catch predominantly (got {calls}/60)"
    );

    /* 2. Flush draw + 2 overcards on 3-flush Turn facing 25% pot odds calls overbet bluffer */
    let (act_kj, tr_kj) = Spot::post("Kh Js", "2s 8s 3s Td")
        .pot(1500, 4500)
        .stacks(150, 7900)
        .subgame()
        .once(&overbet, &DRAW_CALL_PROBS, &LEGAL_FULL, &mut rng);
    let reasons_kj = tr_kj.guard_reasons;
    assert_ne!(
        act_kj, FOLD,
        "Turn flush draw + 2 overcards facing 25% pot odds must not fold (reasons: {reasons_kj:?})"
    );

    /* 2b. King-high flush draw + 2 overcards on paired 3-flush Turn facing ~27% pot odds keeps subgame continue */
    let (act_kc, tr_kc) = Spot::post("Qs Kc", "5c 5d 3c 8c")
        .pot(1274, 3398)
        .stacks(100, 9463)
        .subgame()
        .once(&neutral, &DRAW_CALL_PROBS, &LEGAL_FULL, &mut rng);
    assert!(
        act_kc != FOLD && !tr_kc.guard_reasons.contains(GuardId::TurnDrawOddsFold),
        "Turn King-high FD + 2 overcards at 27% pot odds must not trigger TurnDrawOddsFold (reasons: {:?})",
        tr_kc.guard_reasons
    );

    /* 3. Turn OESD (1/3-pot probe) and Pair+OESD on 4-straight do not force-fold */
    let draw_cases = [
        (
            Spot::post("8h 6c", "7s Td 9c 2h")
                .pot(410, 1660)
                .stacks(100, 9000),
            GuardId::TurnDrawOddsFold,
            "Turn OESD facing 1/3-pot probe (20% pot odds)",
        ),
        (
            Spot::post("Jd 8h", "6s 8d 9c Th")
                .pot(620, 1870)
                .stacks(100, 1880),
            GuardId::PostAirGutshotGuard,
            "Turn Pair+OESD on 4-straight",
        ),
    ];
    for (spot, forbidden_guard, label) in draw_cases {
        let spot = spot.subgame();
        let bucket = spot.bucket;
        let (counts, reasons) = spot.sample(&neutral, &DRAW_CALL_PROBS, &LEGAL_FULL, 60, &mut rng);
        assert!(
            !reasons.contains(forbidden_guard),
            "{label} (bucket {bucket}) must not trigger {forbidden_guard:?} (reasons: {reasons:?})"
        );
        let draw_calls = counts[CALL_CHECK as usize];
        assert!(
            draw_calls >= 40,
            "{label} (bucket {bucket}) must call predominantly (got {draw_calls}/60)"
        );
    }

    /* 4. Heavy Turn barrel (>= 20 BB, pot_odds >= 0.28) folds dry mid/weak pair (bucket <= 36) without redraws */
    let heavy_turn_mid = Spot::post("7h Kh", "7s 5h 3d As")
        .pot(2590, 6210)
        .stacks(100, 8040);
    let heavy_turn_bucket = heavy_turn_mid.bucket;
    assert_eq!(
        heavy_turn_mid
            .clone()
            .subgame()
            .once(&neutral, &DRAW_CALL_PROBS, &LEGAL_FULL, &mut rng)
            .0,
        FOLD,
        "Heavy >= 20 BB turn barrel vs bare mid pair (bucket {heavy_turn_bucket}) must fold in subgame"
    );
    assert_eq!(
        heavy_turn_mid
            .once(&neutral, &DRAW_CALL_PROBS, &LEGAL_FULL, &mut rng)
            .0,
        FOLD,
        "Heavy >= 20 BB turn barrel vs bare mid pair (bucket {heavy_turn_bucket}) must fold in Tier-3"
    );

    /* 5. Non-extreme early overbettor firing 2.0x pot Turn overbet (>= 8 BB, pot_odds >= 0.38) folds bare 3rd pair */
    let mut partial_ob = OpponentTracker::new();
    for i in 0..4 {
        let act = if i < 3 { RAISE_HALF_POT } else { RAISE_MIN };
        let bet = if i < 3 { 1500 } else { 300 };
        partial_ob.record_action_street_detailed(act, 2, false, bet, 1000);
        partial_ob.record_action_street_detailed(CALL_CHECK, 2, false, 0, 1000);
        partial_ob.record_action_street_detailed(CALL_CHECK, 3, false, 0, 1000);
        partial_ob.end_hand();
    }
    assert!(partial_ob.is_overbet_bluffer());
    let (act_turn_3rd, tr_turn_3rd) = Spot::post("8s Jh", "8h 7s Qc 9s")
        .pot(1000, 1500)
        .stacks(100, 9250)
        .subgame()
        .once(&partial_ob, &DRAW_CALL_PROBS, &LEGAL_FULL, &mut rng);
    assert!(
        act_turn_3rd == FOLD && tr_turn_3rd.guard_reasons.contains(GuardId::PostBarrelFold),
        "Bare 3rd pair facing 2x pot Turn overbet from non-extreme overbettor must fold (act={act_turn_3rd}, reasons={:?})",
        tr_turn_3rd.guard_reasons
    );
}

#[test]
fn test_turn_strong_draw_non_clobber_and_guard_set_all() {
    /* 1. Verify GuardSet::ALL & insert_spec_token coverage */
    let mut manual_all = GuardSet::EMPTY;
    for id in GuardId::ALL {
        assert!(GuardSet::ALL.contains(id));
        let is_all = manual_all
            .insert_spec_token(id.as_str())
            .expect("canonical guard token");
        assert!(!is_all);
    }
    assert_eq!(manual_all, GuardSet::ALL);
    let mut from_all_tok = GuardSet::EMPTY;
    assert_eq!(from_all_tok.insert_spec_token("ALL"), Ok(true));
    assert_eq!(from_all_tok, GuardSet::ALL);
    assert!(from_all_tok.insert_spec_token("NOT_A_GUARD").is_err());

    /* 2. Turn strong flush draw (bucket 20 in 15..=27) facing affordable bet must NOT fold in subgame or Tier-3 */
    let neutral = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(90_011);
    let probs = probs6([0.05, 0.90, 0.05, 0.0, 0.0, 0.0]);
    let draw_spot = Spot::post("As 5s", "Ks 9s 4d 2c")
        .pot(400, 1600)
        .stacks(100, 8000);
    assert!((15..=27).contains(&draw_spot.bucket));

    let (sub_counts, sub_reasons) =
        draw_spot
            .clone()
            .subgame()
            .sample(&neutral, &probs, &LEGAL_FULL, 40, &mut rng);
    assert!(
        !sub_reasons.contains(GuardId::ShoveDefenseFold)
            && !sub_reasons.contains(GuardId::RangeEquityShoveFold)
            && !sub_reasons.contains(GuardId::TurnDrawOddsFold),
        "Turn strong draw must not be folded by subgame defense guards (reasons: {sub_reasons:?})"
    );
    assert!(
        sub_counts[CALL_CHECK as usize] >= 30,
        "Subgame strong Turn FD should call affordable bet (counts: {sub_counts:?})"
    );

    let (t3_counts, t3_reasons) = draw_spot.sample(&neutral, &probs, &LEGAL_FULL, 40, &mut rng);
    assert!(
        !t3_reasons.contains(GuardId::PostBarrelFold),
        "Tier-3 barrel guard must not fold strong Turn draw (reasons: {t3_reasons:?})"
    );
    assert!(t3_counts[CALL_CHECK as usize] >= 30);
}

#[test]
fn test_subgame_turn_non_shove_pair_redraw_and_paired_tp_preserve_continue() {
    const SUBGAME_CALL_HEAVY: [f64; HOLDEM_NUM_ACTIONS] =
        probs6([0.13, 0.74, 0.05, 0.03, 0.03, 0.02]);
    const SUBGAME_MIXED_CONT: [f64; HOLDEM_NUM_ACTIONS] =
        probs6([0.32, 0.38, 0.07, 0.12, 0.05, 0.06]);
    let neutral = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(20_261_205);

    /* 1. Turn pair + flush redraw facing non-all-in 2x pot turn bet must follow subgame continue */
    let pair_redraw = Spot::post("Kh 4h", "Qh 2h 4s 3d")
        .pot(2_400, 3_600)
        .stacks(150, 9_330)
        .subgame();
    assert_eq!(pair_redraw.bucket, 38);
    let (c_pr, r_pr) = pair_redraw.sample(&neutral, &SUBGAME_CALL_HEAVY, &LEGAL_FULL, 40, &mut rng);
    assert!(
        !r_pr.contains(GuardId::ShoveDefenseFold) && c_pr[CALL_CHECK as usize] >= 30,
        "Turn pair + flush redraw must not trigger ShoveDefenseFold (counts: {c_pr:?}, reasons: {r_pr:?})"
    );

    /* 2. Paired-board Top Pair facing pot-sized non-all-in turn bet (pot_odds <= 0.36) must not auto-fold */
    let paired_tp = Spot::post("Qd 8s", "5c 4h 8d 4c")
        .pot(1_500, 3_000)
        .stacks(100, 8_150)
        .subgame();
    assert_eq!(paired_tp.bucket, 42);
    let (c_tp, r_tp) = paired_tp.sample(&neutral, &SUBGAME_MIXED_CONT, &LEGAL_FULL, 40, &mut rng);
    assert!(
        !r_tp.contains(GuardId::ShoveDefenseFold) && c_tp[CALL_CHECK as usize] >= 25,
        "Paired-board Top Pair vs non-all-in turn bet must not trigger ShoveDefenseFold (counts: {c_tp:?}, reasons: {r_tp:?})"
    );

    /* 3. Clean unpaired <20 BB Turn middle pair with solver continue & maniac 3-flush Top Pair preserve CALL */
    let clean_mid = Spot::post("9h Tc", "Qd 9c 4h 2s")
        .pot(1500, 3000)
        .stacks(100, 8500)
        .subgame();
    let (c_cm, r_cm) = clean_mid.sample(&neutral, &SUBGAME_CALL_HEAVY, &LEGAL_FULL, 40, &mut rng);
    assert!(
        !r_cm.contains(GuardId::ShoveDefenseFold) && c_cm[CALL_CHECK as usize] >= 25,
        "Clean Turn middle pair facing 15 BB bet with low solver fold must continue (counts: {c_cm:?}, reasons: {r_cm:?})"
    );

    let maniac = make_aggro_maniac();
    let three_flush_tp = Spot::post("Ks 7c", "4h Kh 9h 2d")
        .pot(1800, 3600)
        .stacks(100, 8200)
        .subgame();
    let (c_3f, r_3f) =
        three_flush_tp.sample(&maniac, &SUBGAME_CALL_HEAVY, &LEGAL_FULL, 40, &mut rng);
    assert!(
        !r_3f.contains(GuardId::ShoveDefenseFold) && c_3f[CALL_CHECK as usize] >= 25,
        "Maniac 3-flush Turn Top Pair facing non-shove bet must continue (counts: {c_3f:?}, reasons: {r_3f:?})"
    );
    let (c_3f_n, r_3f_n) =
        three_flush_tp.sample(&neutral, &SUBGAME_CALL_HEAVY, &LEGAL_FULL, 40, &mut rng);
    assert!(
        r_3f_n.contains(GuardId::ShoveDefenseFold) && c_3f_n[FOLD as usize] >= 35,
        "Neutral 3-flush Turn Top Pair facing >=18 BB bet must fold (counts: {c_3f_n:?}, reasons: {r_3f_n:?})"
    );

    /* 4. Turn dead-stack skip and high-pot-odds bluff-raise fold preservation */
    let turn_jam: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.05, 0.0, 0.0, 0.0, 0.95]);
    let dead_stack_turn = Spot::post("Kc 9s", "Kd 7h 2c 4s")
        .pot(1_600, 3_200)
        .stacks(100, 1_720)
        .subgame();
    let (act_dead_t, tr_dead_t) = dead_stack_turn.once(&neutral, &turn_jam, &LEGAL_FULL, &mut rng);
    assert!(
        act_dead_t == ALL_IN
            && !tr_dead_t
                .guard_reasons
                .contains(GuardId::PostSubgameReraiseCap),
        "Dead-stack Turn spot (rem_after_call=120 <= 2 BB) must skip PostSubgameReraiseCap (act={act_dead_t}, reasons={:?})",
        tr_dead_t.guard_reasons
    );

    let turn_bluff_raise_not_call: [f64; HOLDEM_NUM_ACTIONS] =
        probs6([0.45, 0.05, 0.50, 0.0, 0.0, 0.0]);
    let second_pair_turn = Spot::post("Qc Ts", "Kd Th 2c 4s")
        .pot(1_500, 2_500)
        .stacks(100, 8_000)
        .subgame();
    let (c_turn_red, r_turn_red) = second_pair_turn.sample(
        &neutral,
        &turn_bluff_raise_not_call,
        &LEGAL_FULL,
        40,
        &mut rng,
    );
    assert!(
        r_turn_red.contains(GuardId::PostSubgameReraiseCap)
            && c_turn_red[FOLD as usize] >= 35
            && c_turn_red[CALL_CHECK as usize] <= 5,
        "Capped bluff-raise on Turn (pot_odds >= 0.35) with <=10% solver call must redirect to FOLD (counts: {c_turn_red:?}, reasons: {r_turn_red:?})"
    );

    /* 5. Paired 3-flush Turn Top Pair (b=41) with 99% subgame call must not force PostBarrelFold */
    let turn_pure_call: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.99, 0.0, 0.01, 0.0, 0.0]);
    let (act_p3f_tp, tr_p3f_tp) = Spot::post("As 3h", "7h 2h Ah 7s")
        .pot(1_135, 2_757)
        .stacks(150, 11_759)
        .subgame()
        .once(&neutral, &turn_pure_call, &LEGAL_FULL, &mut rng);
    assert!(
        act_p3f_tp == CALL_CHECK && !tr_p3f_tp.guard_reasons.contains(GuardId::PostBarrelFold),
        "Paired 3-flush Turn Top Pair with <15% subgame fold must preserve CALL (act={act_p3f_tp}, reasons={:?})",
        tr_p3f_tp.guard_reasons
    );

    /* 6. 10-out gutshot + 2 overcards in a 3-bet pot at 22.6% pot odds preserves subgame CALL */
    let turn_ten_out = probs6([0.25, 0.74, 0.0, 0.0, 0.0, 0.01]);
    let (c_10out, r_10out) = Spot::post("Ah Kd", "Js Qh 6s 2d")
        .pot(1_254, 4_296)
        .stacks(100, 7_274)
        .subgame()
        .sample(&neutral, &turn_ten_out, &LEGAL_FULL, 80, &mut rng);
    assert!(
        !r_10out.contains(GuardId::PostAirGutshotGuard) && c_10out[CALL_CHECK as usize] >= 45,
        "Turn 10-out gutshot + 2 overcards at 22.6% pot odds must preserve subgame CALL (counts={c_10out:?}, reasons={r_10out:?})"
    );

    /* 7. Turn 1-card J-high flush draw + gutshot facing priced all-in with 100% subgame call
     * must NOT fold to ShoveDefenseFold. */
    let turn_one_card_fd = probs6([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    let (act_1c_fd, tr_1c_fd) = Spot::post("Js Ad", "Ks Ts 2s Kc")
        .pot(4_882, 14_014)
        .stacks(100, 4_882)
        .opp(Some(0))
        .subgame()
        .once(&neutral, &turn_one_card_fd, &LEGAL_FULL, &mut rng);
    assert!(
        act_1c_fd == CALL_CHECK && !tr_1c_fd.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Priced Turn 1-card J-high flush draw + gutshot must preserve 100% subgame CALL (act={act_1c_fd}, reasons={:?})",
        tr_1c_fd.guard_reasons
    );

    /* 8. Paired 3-flush Turn weak-kicker trips with 90% subgame fold must NOT be overridden by
     * OverbetBluffCatch (neither unconfirmed early 2-bet burst nor confirmed overbet bluffer). */
    let turn_fold_90 = probs6([0.90, 0.10, 0.0, 0.0, 0.0, 0.0]);
    let mut early_ob = OpponentTracker::new();
    early_ob.record_action_street_detailed(RAISE_HALF_POT, 2, false, 1_500, 1_000);
    early_ob.record_action_street_detailed(RAISE_HALF_POT, 3, false, 2_700, 1_800);
    let confirmed_ob = make_overbet_bluffer();
    let trips_turn_spot = Spot::post("Qh 2s", "Qs 6c Kc Qc")
        .pot(2_700, 5_100)
        .stacks(100, 8_000)
        .subgame();
    for (label, trk) in [
        ("early 2-bet burst", &early_ob),
        ("confirmed overbettor", &confirmed_ob),
    ] {
        let (act_t, tr_t) = trips_turn_spot.once(trk, &turn_fold_90, &LEGAL_FULL, &mut rng);
        assert!(
            act_t == FOLD && !tr_t.guard_reasons.contains(GuardId::OverbetBluffCatch),
            "Paired 3-flush Turn weak-kicker trips with 90% subgame fold vs {label} must not trigger OverbetBluffCatch (act={act_t}, reasons={:?})",
            tr_t.guard_reasons
        );
    }

    /* 9. Paired Turn overpair QQ (b=51) facing 0.5x pot all-in (pot_odds=25%, 100% subgame call)
     * must preserve CALL without ShoveDefenseFold. */
    let call_100 = probs6([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    let (act_qq, tr_qq) = Spot::post("Qh Qd", "Ts 2s 9c 9s")
        .pot(4_734, 14_184)
        .stacks(150, 4_734)
        .opp(Some(0))
        .subgame()
        .once(&neutral, &call_100, &LEGAL_FULL, &mut rng);
    assert!(
        act_qq == CALL_CHECK && !tr_qq.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Paired Turn overpair facing priced 0.5x pot all-in with 100% subgame call must preserve CALL (act={act_qq}, reasons={:?})",
        tr_qq.guard_reasons
    );

    /* 10. Top pair + live OESD on 4-straight Turn facing non-all-in priced bet with 90% subgame
     * call must preserve CALL without ShoveDefenseFold. */
    let turn_oesd_tp = Spot::post("Ts Js", "6c 8s Tc 9c")
        .pot(2_380, 5_780)
        .stacks(100, 8_300)
        .subgame();
    assert_eq!(turn_oesd_tp.bucket, 40);
    let turn_call_90 = probs6([0.10, 0.90, 0.0, 0.0, 0.0, 0.0]);
    let (c_oesd_tp, r_oesd_tp) =
        turn_oesd_tp.sample(&neutral, &turn_call_90, &LEGAL_FULL, 60, &mut rng);
    assert!(
        !r_oesd_tp.contains(GuardId::ShoveDefenseFold) && c_oesd_tp[CALL_CHECK as usize] >= 45,
        "4-straight Turn top pair + OESD facing priced bet with 90% subgame call must preserve CALL (counts={c_oesd_tp:?}, reasons={r_oesd_tp:?})"
    );

    /* 11. Clean dry Turn top pair strong kicker (b>=45) vs confirmed maniac preserves subgame
     * value raises without PostSubgameReraiseCap; neutral opponent still caps. */
    let maniac_tp_raise: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.25, 0.30, 0.30, 0.15, 0.0]);
    let clean_tp_vs_bet = Spot::post("As Qc", "Ad 8h 3s 2c")
        .pot(1_500, 3_500)
        .stacks(100, 8_500)
        .subgame();
    assert!(clean_tp_vs_bet.bucket >= 45);
    let (c_man_r, r_man_r) =
        clean_tp_vs_bet.sample(&maniac, &maniac_tp_raise, &LEGAL_FULL, 60, &mut rng);
    assert!(
        !r_man_r.contains(GuardId::PostSubgameReraiseCap)
            && c_man_r[RAISE_MIN as usize..].iter().sum::<usize>() >= 30,
        "Clean Turn top pair strong kicker vs maniac must preserve subgame raises (counts={c_man_r:?}, reasons={r_man_r:?})"
    );
    let (c_neu_r, r_neu_r) =
        clean_tp_vs_bet.sample(&neutral, &maniac_tp_raise, &LEGAL_FULL, 60, &mut rng);
    assert!(
        r_neu_r.contains(GuardId::PostSubgameReraiseCap) && c_neu_r[CALL_CHECK as usize] == 60,
        "Neutral Turn top pair facing 15 BB bet must still cap raises (counts={c_neu_r:?}, reasons={r_neu_r:?})"
    );

    /* 12. Bare unpaired 3rd pair facing Turn all-in overbet (>=20 BB, >1x pot) folds even vs maniac,
     * while confirmed overbet bluffer preserves subgame call. */
    let third_pair_turn_jam = Spot::post("4s 5s", "4c Jh 2s Tc")
        .pot(5_107, 9_107)
        .stacks(200, 5_107)
        .opp(Some(0))
        .subgame();
    let call_91 = probs6([0.09, 0.91, 0.0, 0.0, 0.0, 0.0]);
    let (act_3p_man, tr_3p_man) =
        third_pair_turn_jam.once(&maniac, &call_91, &LEGAL_FULL, &mut rng);
    assert!(
        act_3p_man == FOLD && tr_3p_man.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Bare unpaired 3rd pair facing Turn all-in overbet vs non-overbet-bluffer maniac must fold (act={act_3p_man}, reasons={:?})",
        tr_3p_man.guard_reasons
    );
    let (act_3p_ob, tr_3p_ob) =
        third_pair_turn_jam.once(&confirmed_ob, &call_91, &LEGAL_FULL, &mut rng);
    assert!(
        act_3p_ob == CALL_CHECK && !tr_3p_ob.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Bare unpaired 3rd pair facing Turn all-in overbet vs confirmed overbet bluffer preserves CALL (act={act_3p_ob}, reasons={:?})",
        tr_3p_ob.guard_reasons
    );

    /* 13. Clean Turn 2nd pair facing short-stacked opponent's priced all-in (<18 BB, <=1x pot,
     * <25% Hero stack) with 91% subgame call preserves CALL without ShoveDefenseFold. */
    let short_opp_turn_allin = Spot::post("Kh 9c", "9s 6d 7c Qs")
        .pot(2_460, 5_792)
        .stacks(200, 14_208)
        .opp(Some(0))
        .subgame();
    assert!(short_opp_turn_allin.bucket >= 35);
    let (act_so_t, tr_so_t) = short_opp_turn_allin.once(&neutral, &call_91, &LEGAL_FULL, &mut rng);
    assert!(
        act_so_t == CALL_CHECK && !tr_so_t.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Clean Turn 2nd pair facing short-stacked priced all-in with 91% subgame call must preserve CALL (act={act_so_t}, reasons={:?})",
        tr_so_t.guard_reasons
    );
}
