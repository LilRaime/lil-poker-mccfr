use crate::opponent::{
    LEGAL_FULL, LEGAL_OPEN, LEGAL_SHOVE, PROBS_FOLD_HEAVY, PROBS_OPEN_JAM, PROBS_RERAISE_HEAVY,
    Spot, board, hole, make_overbet_bluffer, make_ultra_nit, probs6,
};
use lil_poker_mccfr::{
    cfr::{GuardId, OpponentTracker},
    game::{
        config::HOLDEM_NUM_ACTIONS,
        holdem::{
            ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET, RAISE_POT,
            RAISE_THIRD_POT,
        },
    },
};
use rand::SeedableRng;
use rand::rngs::SmallRng;

#[test]
fn test_subgame_river_paired_and_four_flush_folds() {
    const JAM_HEAVY: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.25, 0.0, 0.10, 0.10, 0.50]);
    const CALL_HEAVY_90: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.90, 0.05, 0.0, 0.0, 0.0]);
    const CALL_HEAVY_95: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.95, 0.0, 0.0, 0.0, 0.0]);

    let neutral = OpponentTracker::new();
    let ultra_nit = make_ultra_nit();
    let mut rng = SmallRng::seed_from_u64(20_261_119);

    /* Js Ts on 5s Jc 8d 9s 5d paired connected River: neutral never jams/raises, ultra-nit folds */
    let jt_spot = Spot::post("Js Ts", "5s Jc 8d 9s 5d")
        .pot(5625, 13125)
        .stacks(300, 6359)
        .subgame();
    let (act_neutral, _) = jt_spot.once(&neutral, &JAM_HEAVY, &LEGAL_FULL, &mut rng);
    assert!(
        act_neutral < RAISE_MIN,
        "Js Ts on paired dangerous river must never jam/raise, got {act_neutral}"
    );
    let (act_nit, _) = jt_spot.once(&ultra_nit, &JAM_HEAVY, &LEGAL_FULL, &mut rng);
    assert_eq!(
        act_nit, FOLD,
        "Js Ts vs ultra-nit triple barrel on paired dangerous river must FOLD"
    );

    let mut check_fold = |spot: Spot, tracker: &OpponentTracker, probs: &[f64], msg: &str| {
        let (act, tr) = spot.subgame().once(tracker, probs, &LEGAL_FULL, &mut rng);
        let reasons = tr.guard_reasons;
        assert_eq!(act, FOLD, "{msg} (reasons: {reasons:?})");
    };
    check_fold(
        Spot::post("Qc Jc", "Qd Kd 6d 4d 5s")
            .pot(375, 1125)
            .stacks(150, 6256),
        &neutral,
        &CALL_HEAVY_90,
        "Qc Jc without diamond on 4-diamond river must fold",
    );
    check_fold(
        Spot::post("Qh Js", "3c Kh Qc 3s Ac")
            .pot(3750, 11250)
            .stacks(600, 8586),
        &ultra_nit,
        &CALL_HEAVY_90,
        "3rd pair Qh Js vs ultra-nit 3rd barrel must fold",
    );
    check_fold(
        Spot::post("Qh Qd", "Ks 9h 6c 5h 9s")
            .pot(4648, 9938)
            .stacks(200, 4648),
        &neutral,
        &CALL_HEAVY_95,
        "Qh Qd underpair on Ks 9h 6c 5h 9s must fold to river jam in subgame",
    );
    check_fold(
        Spot::post("Js Jh", "6h 3c 6s Ah 5d")
            .pot(4600, 15100)
            .stacks(150, 4900)
            .opp(Some(0)),
        &neutral,
        &CALL_HEAVY_95,
        "Underpair on paired A-high river must fold to explicit opp all-in",
    );
    let baby_flush = Spot::post("5h 4h", "Ah Jh 6h Td 8h")
        .pot(1498, 3498)
        .stacks(300, 9000);
    assert_eq!(
        baby_flush.bucket, 79,
        "5-high flush on 4-flush board maps to bucket 79"
    );
    check_fold(
        baby_flush,
        &neutral,
        &CALL_HEAVY_95,
        "Baby flush (bucket 79) on 4-flush river must fold to 75% pot bet",
    );
    check_fold(
        Spot::post("Qd 5h", "8c Qh 6c 8s Tc")
            .pot(3200, 6400)
            .stacks(150, 7716),
        &neutral,
        &CALL_HEAVY_95,
        "Counterfeited-kicker Top Pair on 3-flush river facing >= 33% pot odds must still fold",
    );

    let tp_counterfeited = Spot::post("Qd 5h", "8c Qh 6c 8s Tc")
        .pot(1964, 5238)
        .stacks(150, 7716)
        .subgame();
    let (act_tp_cf, tr_tp_cf) =
        tp_counterfeited.once(&neutral, &CALL_HEAVY_95, &LEGAL_FULL, &mut rng);
    assert_eq!(
        act_tp_cf, CALL_CHECK,
        "Counterfeited-kicker Top Pair on 3-flush river facing affordable 27% subgame call must call (reasons={:?})",
        tr_tp_cf.guard_reasons
    );
}

#[test]
fn test_subgame_river_bluff_catch_and_non_fold_invariants() {
    const CALL_HEAVY_95: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.95, 0.0, 0.0, 0.0, 0.0]);
    const PURE_CALL: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);

    let neutral = OpponentTracker::new();
    let overbet = make_overbet_bluffer();
    assert!(overbet.is_overbet_bluffer());
    let mut rng = SmallRng::seed_from_u64(20_261_120);

    /* Dry short-SPR river 2nd-pair facing ~82% pot all-in (pot_odds ~31%, <10 BB) must NOT auto-fold */
    let short_spr_spot = Spot::post("8d 6h", "Jh 5s 8s 2d Qc")
        .pot(1961, 4361)
        .stacks(300, 1961)
        .opp(Some(0))
        .subgame();
    assert_eq!(short_spr_spot.bucket, 35);
    let (act_86, tr_86) = short_spr_spot.once(&neutral, &CALL_HEAVY_95, &LEGAL_FULL, &mut rng);
    let reasons_86 = tr_86.guard_reasons;
    assert!(
        act_86 != FOLD && !reasons_86.contains(GuardId::ShoveDefenseFold),
        "Dry short-SPR river 2nd pair facing 82% pot bet must not auto-fold (reasons: {reasons_86:?})"
    );

    /* Q-high flush (bucket >= 80) on 4-flush river must not trigger ShoveDefenseFold or fold */
    let qh_flush = Spot::post("Qh 2c", "Ah Jh 6h Td 8h")
        .pot(1498, 3498)
        .stacks(300, 9000)
        .subgame();
    assert!(
        qh_flush.bucket >= 80,
        "Q-high flush must stay in bucket >= 80"
    );
    let (act_qh, tr_qh) = qh_flush.once(&neutral, &PURE_CALL, &LEGAL_FULL, &mut rng);
    assert!(
        !tr_qh.guard_reasons.contains(GuardId::ShoveDefenseFold) && act_qh != FOLD,
        "Q-high flush on 4-flush river must not fold or trigger ShoveDefenseFold"
    );

    /* Ks 7d bluff-catcher vs overbet bluffer on paired river must call frequently */
    let (counts, _) = Spot::post("Ks 7d", "3d 9c 7h Js Jh")
        .pot(4500, 7500)
        .stacks(150, 5400)
        .subgame()
        .sample(&overbet, &PROBS_FOLD_HEAVY, &LEGAL_FULL, 100, &mut rng);
    let calls = counts[CALL_CHECK as usize];
    assert!(
        calls >= 45,
        "Ks 7d bluff-catcher vs overbet spammer must call frequently, got {calls}/100"
    );

    let pure_subgame_fold: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.95, 0.05, 0.0, 0.0, 0.0, 0.0]);
    let (act_k7_fold, tr_k7_fold) = Spot::post("Ks 7d", "3d 9c 7h Js Jh")
        .pot(4500, 7500)
        .stacks(150, 5400)
        .subgame()
        .once(&overbet, &pure_subgame_fold, &LEGAL_FULL, &mut rng);
    assert!(
        act_k7_fold == FOLD
            && !tr_k7_fold
                .guard_reasons
                .contains(GuardId::OverbetBluffCatch),
        "95% subgame fold with bluff-catcher must not be overridden by OVERBET_BLUFF_CATCH (act={act_k7_fold}, reasons={:?})",
        tr_k7_fold.guard_reasons
    );

    /* Clean dry unpaired River <25 BB bet with middle pair and confident solver continue preserves CALL */
    let (c_mid, r_mid) = Spot::post("8h 9s", "8d Qc 4h 2s 3d")
        .pot(1500, 3000)
        .stacks(100, 8500)
        .subgame()
        .sample(&neutral, &CALL_HEAVY_95, &LEGAL_FULL, 40, &mut rng);
    assert!(
        !r_mid.contains(GuardId::ShoveDefenseFold) && c_mid[CALL_CHECK as usize] >= 35,
        "Clean dry River middle pair with 5% solver fold must continue (counts: {c_mid:?}, reasons: {r_mid:?})"
    );

    /* Paired non-dangerous river facing affordable (< 15 BB, <= pot) all-in with 98% solver call preserves CALL */
    let (act_paired_catch, tr_paired_catch) = Spot::post("Ks Ts", "Tc Qc 5s Qs 2d")
        .pot(2968, 8728)
        .stacks(200, 11272)
        .opp(Some(0))
        .subgame()
        .once(&neutral, &CALL_HEAVY_95, &LEGAL_FULL, &mut rng);
    assert!(
        act_paired_catch == CALL_CHECK
            && !tr_paired_catch
                .guard_reasons
                .contains(GuardId::ShoveDefenseFold),
        "Affordable paired-river all-in with confident solver call must preserve CALL (act={act_paired_catch}, reasons={:?})",
        tr_paired_catch.guard_reasons
    );

    /* Paired 3-in-4 connected river facing affordable bet (<=15 BB, <=1.25x pot) preserves CALL */
    for (cards, board_s, to_call, pot, bb, stack, label) in [
        (
            "5s Qs",
            "4s Qd 3d 3s Ah",
            1_271,
            2_901,
            100,
            8_545,
            "b=34 paired river",
        ),
        (
            "Jd 8h",
            "Qh 5s Jc 9d Qs",
            2_520,
            4_620,
            200,
            9_835,
            "b=34 paired 3-in-4 river",
        ),
        (
            "6h 6s",
            "7s Jh 4h Tc 7d",
            2_116,
            5_494,
            300,
            14_506,
            "b=32 paired river <=29% odds",
        ),
    ] {
        let (act, tr) = Spot::post(cards, board_s)
            .pot(to_call, pot)
            .stacks(bb, stack)
            .subgame()
            .once(&neutral, &CALL_HEAVY_95, &LEGAL_FULL, &mut rng);
        assert!(
            act == CALL_CHECK && !tr.guard_reasons.contains(GuardId::ShoveDefenseFold),
            "{label} must preserve confident subgame CALL (act={act}, reasons={:?})",
            tr.guard_reasons
        );
    }

    /* 4-flush river baby flush (b=79) must NOT force 100% pot lead via PostNutValueFloor,
     * and must fold to extreme >=20 BB / >=2x pot shove even vs overbet bluffer. */
    let lead_check_heavy: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.79, 0.10, 0.03, 0.05, 0.03]);
    let (act_baby_lead, tr_baby_lead) = Spot::post("6c Ts", "Td Js Qs 7s 2s")
        .pot(0, 1_200)
        .stacks(150, 9_200)
        .subgame()
        .once(&neutral, &lead_check_heavy, &LEGAL_OPEN, &mut rng);
    assert!(
        !tr_baby_lead
            .guard_reasons
            .contains(GuardId::PostNutValueFloor)
            && act_baby_lead != RAISE_POT,
        "Baby flush (b=79) on 4-flush river must not trigger PostNutValueFloor lead (act={act_baby_lead}, reasons={:?})",
        tr_baby_lead.guard_reasons
    );
    let (act_baby_jam, tr_baby_jam) = Spot::post("6c Ts", "Td Js Qs 7s 2s")
        .pot(8_400, 12_000)
        .stacks(150, 8_000)
        .subgame()
        .once(&overbet, &CALL_HEAVY_95, &LEGAL_FULL, &mut rng);
    assert!(
        act_baby_jam == FOLD
            && tr_baby_jam
                .guard_reasons
                .contains(GuardId::ShoveDefenseFold),
        "Baby flush (b=79) on 4-flush river facing extreme 56 BB shove must fold even vs overbet bluffer (act={act_baby_jam}, reasons={:?})",
        tr_baby_jam.guard_reasons
    );

    /* Paired river extreme >=3x pot / >=20 BB shove with one pair folds even vs maniac */
    let maniac = crate::opponent::make_aggro_maniac();
    let (act_maniac_jam, tr_maniac_jam) = Spot::post("Kc Qh", "6s 4d Qd 8d 6h")
        .pot(9_360, 11_602)
        .stacks(100, 8_398)
        .subgame()
        .once(&maniac, &PURE_CALL, &LEGAL_FULL, &mut rng);
    assert!(
        act_maniac_jam == FOLD
            && tr_maniac_jam
                .guard_reasons
                .contains(GuardId::ShoveDefenseFold),
        "One pair on paired river facing 3.75x pot / 84 BB jam must fold even vs maniac (act={act_maniac_jam}, reasons={:?})",
        tr_maniac_jam.guard_reasons
    );
}

#[test]
fn test_subgame_river_showdown_check_backs_and_raise_caps() {
    const OVERBET_RAW: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.10, 0.0, 0.0, 0.90, 0.0]);
    const MIN_BLUFF_RAW: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.15, 0.85, 0.0, 0.0, 0.0]);
    const RAISE_HEAVY_FLUSH: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.30, 0.0, 0.0, 0.15, 0.50]);
    const RAISE_HEAVY_2P: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.20, 0.25, 0.30, 0.0, 0.20]);

    let neutral = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(20_261_121);

    /* King-high showdown value and pure air on paired river must check back */
    let check_cases = [
        (
            Spot::post("Ks 5h", "Td 8c 8h 2d 4h")
                .pot(0, 500)
                .stacks(100, 12253),
            &OVERBET_RAW,
            "King-high showdown value must check back instead of 125% overbet bluff",
        ),
        (
            Spot::post("Qc 9c", "Jd 4h Ac Tc Ts")
                .pot(0, 1250)
                .stacks(100, 9663),
            &MIN_BLUFF_RAW,
            "Pure air must check back instead of 25% micro-bluff into paired river",
        ),
    ];
    for (spot, probs, msg) in check_cases {
        let (act, _) = spot.subgame().once(&neutral, probs, &LEGAL_OPEN, &mut rng);
        assert_eq!(act, CALL_CHECK, "{msg}");
    }

    /* Clean unpaired HU River subgame bluff preserves exact solver betting frequency */
    let (bluff_counts, bluff_reasons) = Spot::post("7h 6h", "As Jd 4c 2s 8h")
        .pot(0, 1400)
        .stacks(100, 8600)
        .subgame()
        .sample(&neutral, &MIN_BLUFF_RAW, &LEGAL_OPEN, 80, &mut rng);
    let bluff_bets: usize = bluff_counts[RAISE_MIN as usize..].iter().sum();
    assert!(
        !bluff_reasons.contains(GuardId::PostPotControlCap) && bluff_bets >= 55,
        "Clean unpaired HU River subgame bluff must preserve solver bets ({bluff_counts:?}, {bluff_reasons:?})"
    );

    let mut check_cap =
        |spot: Spot, legal: &[u8], probs: &[f64], trials: usize, mode: &str, msg: &str| {
            let spot = spot.subgame();
            for _ in 0..trials {
                let (act, tr) = spot.once(&neutral, probs, legal, &mut rng);
                let reasons = tr.guard_reasons;
                match mode {
                    "no_overbet_or_jam" => {
                        assert!(act != RAISE_HALF_POT && act != ALL_IN, "{msg} (got {act})")
                    }
                    "no_all_in" => assert_ne!(act, ALL_IN, "{msg}"),
                    _ => assert!(act < RAISE_MIN, "{msg} (got {act}, reasons: {reasons:?})"),
                }
            }
        };
    check_cap(
        Spot::post("Td 9h", "Jh 9c 2d 6h Ks")
            .pot(0, 1320)
            .stacks(150, 14000),
        &LEGAL_OPEN,
        &OVERBET_RAW,
        40,
        "no_overbet_or_jam",
        "Td 9h middle pair must never 125% overbet river",
    );
    check_cap(
        Spot::post("Qh 4h", "2h 4d Th 5h 3h")
            .pot(4572, 9500)
            .stacks(200, 6882),
        &LEGAL_FULL,
        &RAISE_HEAVY_FLUSH,
        80,
        "no_raise",
        "Non-nut Q-high flush on 4-flush river facing raise must never reraise/jam",
    );
    check_cap(
        Spot::post("Qc Ts", "6s 4s Tc 9c Qs")
            .pot(2478, 5782)
            .stacks(150, 8300),
        &LEGAL_FULL,
        &RAISE_HEAVY_2P,
        40,
        "no_raise",
        "Two pair without flush facing 75% bet on 3-flush river must never raise",
    );
    let paired_flush = Spot::post("Td 4d", "6h Qh Qd 5d 3d")
        .pot(749, 1997)
        .stacks(150, 6172);
    assert_eq!(paired_flush.bucket, 81);
    check_cap(
        paired_flush,
        &LEGAL_FULL,
        &PROBS_RERAISE_HEAVY,
        40,
        "no_raise",
        "Non-nut flush on paired 3-flush river facing lead must call/fold, not raise",
    );
    check_cap(
        Spot::post("Qc As", "Ac 8d Tc 4c 5c")
            .pot(0, 3328)
            .stacks(100, 7750),
        &LEGAL_OPEN,
        &PROBS_OPEN_JAM,
        40,
        "no_all_in",
        "2nd-nut flush on 4-flush river must not open-jam >2x pot ALL_IN",
    );

    let bottom_pair_raise: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.38, 0.05, 0.0, 0.23, 0.34, 0.0]);
    let bottom_pair_spot = Spot::post("6d 5d", "Td 8d 5h 3s Qs")
        .pot(900, 2700)
        .stacks(300, 3893)
        .subgame();
    let (bp_counts, bp_reasons) =
        bottom_pair_spot.sample(&neutral, &bottom_pair_raise, &LEGAL_FULL, 40, &mut rng);
    let bp_raises: usize = bp_counts[RAISE_MIN as usize..].iter().sum();
    assert!(
        bp_raises == 0 && bp_reasons.contains(GuardId::PostSubgameReraiseCap),
        "River bottom pair facing 3 BB half-pot bet must cap raises/all-in (counts: {bp_counts:?}, reasons: {bp_reasons:?})"
    );

    /* Deep river one-pair must cap ALL_IN/RAISE_OVERBET/RAISE_POT when my_chips > pot */
    let tp_jam_raw = [0.0, 0.39, 0.04, 0.0, 0.0, 0.0, 0.0, 0.57];
    let (tp_counts, _) = Spot::post("Ad 6h", "4s 3h As Qd 8d")
        .pot(0, 6400)
        .stacks(150, 8809)
        .subgame()
        .sample(&neutral, &tp_jam_raw, &LEGAL_OPEN, 80, &mut rng);
    assert_eq!(
        tp_counts[RAISE_POT as usize]
            + tp_counts[RAISE_OVERBET as usize]
            + tp_counts[ALL_IN as usize],
        0,
        "River weak top pair with my_chips > pot must cap ALL_IN/RAISE_OVERBET/RAISE_POT (counts={tp_counts:?})"
    );
}

#[test]
fn test_subgame_river_value_bet_floors() {
    const PASSIVE_CHECK: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.85, 0.0, 0.15, 0.0, 0.0]);
    const THIN_CHECK_85: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.85, 0.10, 0.05, 0.0, 0.0]);

    let neutral = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(20_261_119);

    let mut check_floor = |spot: Spot, probs: &[f64], min_bets: usize, mode: &str, msg: &str| {
        let (counts, _) = spot.sample(&neutral, probs, &LEGAL_OPEN, 80, &mut rng);
        let bets = match mode {
            "min_only" => counts[RAISE_MIN as usize],
            "compact_only" => counts[RAISE_MIN as usize] + counts[RAISE_THIRD_POT as usize],
            _ => counts[RAISE_MIN as usize..].iter().sum(),
        };
        let bucket = spot.bucket;
        assert!(bets >= min_bets, "{msg} (bucket {bucket}, got {bets}/80)");
    };
    check_floor(
        Spot::post("Kd 8c", "2h 5s 4h 7c 6d")
            .pot(0, 400)
            .stacks(200, 5189)
            .subgame(),
        &PASSIVE_CHECK,
        45,
        "any_bet",
        "Nut Straight must value-bet majority of the time",
    );
    check_floor(
        Spot::post("Tc 8c", "Kc 8h 8d Ad 4h")
            .pot(0, 1800)
            .stacks(100, 8000)
            .subgame(),
        &PASSIVE_CHECK,
        45,
        "any_bet",
        "River Trips on safe paired board must value-bet frequently",
    );
    check_floor(
        Spot::post("Qh Tc", "Kd Ts 6c 3h 2s")
            .pot(0, 800)
            .stacks(100, 8000),
        &THIN_CHECK_85,
        24,
        "min_only",
        "Clean unpaired Blueprint River middle pair must thin-value bet frequently",
    );
    check_floor(
        Spot::post("Th 8s", "Tc 8d 4s 2c 3h")
            .pot(0, 1500)
            .stacks(150, 8000),
        &THIN_CHECK_85,
        28,
        "compact_only",
        "Blueprint River genuine two-pair must fire thin value frequently instead of check-back",
    );
}

#[test]
fn test_subgame_overbet_bluffer_detection_and_river_call() {
    const CALL_HEAVY_95: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.95, 0.0, 0.0, 0.0, 0.0]);

    let mut rng = SmallRng::seed_from_u64(20_261_123);

    /* 1. 2 overbets in first 2 postflop bets marks is_overbet_bluffer() and protects Qc Js */
    let mut early_overbet = OpponentTracker::new();
    early_overbet.record_action_street_detailed(RAISE_HALF_POT, 3, false, 2400, 1600);
    early_overbet.record_action_street_detailed(RAISE_HALF_POT, 4, false, 9184, 2666);
    assert!(early_overbet.is_overbet_bluffer());

    let (act_qj, tr_qj) = Spot::post("Qc Js", "8h 5d Td 8s Qs")
        .pot(9184, 11850)
        .stacks(100, 9184)
        .opp(Some(0))
        .subgame()
        .once(&early_overbet, &CALL_HEAVY_95, &LEGAL_FULL, &mut rng);
    let reasons_qj = tr_qj.guard_reasons;
    assert!(
        act_qj != FOLD && !reasons_qj.contains(GuardId::ShoveDefenseFold),
        "Top pair Qc Js vs early overbet spammer must not force-fold (reasons: {reasons_qj:?})"
    );

    /* 2. Low-aggression polarized bettor with sporadic 150% river bets is NOT flagged */
    let mut balanced = OpponentTracker::new();
    for _ in 0..8 {
        balanced.record_action_street_detailed(CALL_CHECK, 1, true, 0, 300);
        balanced.record_action_street_detailed(CALL_CHECK, 2, false, 0, 500);
        balanced.record_action_street_detailed(CALL_CHECK, 3, false, 0, 500);
        balanced.end_hand();
    }
    for _ in 0..4 {
        balanced.record_action_street_detailed(RAISE_THIRD_POT, 2, false, 300, 500);
        balanced.record_action_street_detailed(RAISE_HALF_POT, 4, false, 1650, 1100);
        balanced.end_hand();
    }
    assert!(
        !balanced.is_overbet_bluffer(),
        "Low-aggression opponent (raise_ratio < 0.30) with sporadic overbets must not be flagged"
    );
    assert!(
        balanced.subgame_bluff_multiplier().is_none_or(|m| m < 1.0),
        "Balanced polarized bettor must not receive inflated subgame bluff multiplier"
    );

    /* 3. Value-heavy trapper showing monsters at showdown vetoes is_overbet_bluffer() */
    let mut trapper = OpponentTracker::new();
    let hole_set = hole("7s 7h");
    let board_set = board("Ac 7d 2s Kh 4c");
    for _ in 0..4 {
        trapper.record_action_street_detailed(RAISE_HALF_POT, 4, false, 1500, 1000);
        trapper.record_showdown_hand_detailed(hole_set, &board_set, true, 1500, 1000);
        trapper.end_hand();
    }
    assert!(
        !trapper.is_overbet_bluffer(),
        "Showdown-confirmed value monster overbettor must be vetoed from is_overbet_bluffer()"
    );

    /* 4. Hyper-aggressive opponent (raise_ratio >= 0.45) mixing 37.5% overbets flags */
    let mut mixed_hyper = OpponentTracker::new();
    for _ in 0..3 {
        mixed_hyper.record_action_street_detailed(RAISE_HALF_POT, 2, false, 1500, 1000);
        mixed_hyper.record_action_street_detailed(RAISE_MIN, 2, false, 300, 1000);
        mixed_hyper.end_hand();
    }
    for _ in 0..2 {
        mixed_hyper.record_action_street_detailed(RAISE_MIN, 2, false, 300, 1000);
        mixed_hyper.record_action_street_detailed(CALL_CHECK, 2, false, 0, 1000);
        mixed_hyper.end_hand();
    }
    mixed_hyper.record_action_street_detailed(CALL_CHECK, 2, false, 0, 1000);
    mixed_hyper.record_action_street_detailed(FOLD, 2, true, 0, 1000);
    assert!(
        mixed_hyper.raise_ratio() >= 0.45 && mixed_hyper.is_overbet_bluffer(),
        "Hyper-aggressive opponent with 37.5% postflop overbets must trigger is_overbet_bluffer()"
    );
}

#[test]
fn test_river_paired_two_pair_reraise_cap_and_heavy_overbet_mid_pair_fold() {
    const PASSIVE_TRIPS: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.85, 0.0, 0.10, 0.05, 0.0]);
    const RERAISE_JAM: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.25, 0.0, 0.20, 0.0, 0.55]);
    const CALL_HEAVY_95: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.95, 0.0, 0.0, 0.0, 0.0]);

    let neutral = OpponentTracker::new();
    let overbet = make_overbet_bluffer();
    let mut rng = SmallRng::seed_from_u64(20_261_129);

    /* 1. Subgame paired-river Two Pair facing >= 4 BB bet caps raises/all-in to CALL_CHECK */
    let s_paired_tp = Spot::post("9s Kc", "9h Td Kh 6c 6d")
        .pot(1510, 4256)
        .stacks(150, 8844)
        .subgame();
    let (tp_counts, tp_reasons) =
        s_paired_tp.sample(&neutral, &RERAISE_JAM, &LEGAL_FULL, 40, &mut rng);
    let tp_raises: usize = tp_counts[RAISE_MIN as usize..].iter().sum();
    assert!(
        tp_raises == 0
            && tp_counts[CALL_CHECK as usize] == 40
            && tp_reasons.contains(GuardId::PostSubgameReraiseCap),
        "Subgame paired-river Two Pair facing 10.1 BB bet must cap re-raises (counts: {tp_counts:?}, reasons: {tp_reasons:?})"
    );

    /* 2. Massive (>= 25 BB, pot_odds >= 0.34) river all-in overbet vs unconfirmed overbet bluffer folds middle pair */
    let s_heavy_mid = Spot::post("8c 9s", "6h 9c Qs 4c 5d")
        .pot(7377, 11871)
        .stacks(100, 7377)
        .opp(Some(0))
        .subgame();
    let (act_mid, tr_mid) = s_heavy_mid.once(&overbet, &CALL_HEAVY_95, &LEGAL_FULL, &mut rng);
    assert!(
        act_mid == FOLD && tr_mid.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Middle pair facing 73.8 BB river overbet shove vs unconfirmed overbet bluffer must fold (act={act_mid}, reasons={:?})",
        tr_mid.guard_reasons
    );

    /* 3. Non-extreme early overbettor firing 1.0x pot (25 BB, pot_odds=0.333) folds 4th pair */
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
    let s_river_4th = Spot::post("8s Jh", "8h 7s Qc 9s Ac")
        .pot(2500, 5000)
        .stacks(100, 6750)
        .subgame();
    let (act_4th, tr_4th) = s_river_4th.once(&partial_ob, &CALL_HEAVY_95, &LEGAL_FULL, &mut rng);
    assert_eq!(
        act_4th, FOLD,
        "Bare 4th pair facing 25 BB 1.0x pot River bet from non-extreme overbettor must fold (reasons: {:?})",
        tr_4th.guard_reasons
    );

    /* Vulnerable non-top Two Pair on 3-flush river folds to >= 2x pot overbet-raise */
    let s_vuln_2p = Spot::post("Qd 6h", "Qh 6c As 5c 9c")
        .pot(4053, 5929)
        .stacks(150, 5000)
        .subgame();
    assert_eq!(s_vuln_2p.bucket, 59);
    let (act_2p, tr_2p) = s_vuln_2p.once(&neutral, &CALL_HEAVY_95, &LEGAL_FULL, &mut rng);
    assert!(
        act_2p == FOLD && tr_2p.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Vulnerable Two Pair on 3-flush river facing >= 2x pot raise must fold (act={act_2p}, reasons={:?})",
        tr_2p.guard_reasons
    );

    /* 4. Connected paired-board River Trips in subgame maintains strong value-betting floor */
    let s_trips = Spot::post("6h 9h", "Td Js 4d 9c 9s")
        .pot(0, 1200)
        .stacks(100, 8000)
        .subgame();
    let (c_trips, r_trips) = s_trips.sample(&neutral, &PASSIVE_TRIPS, &LEGAL_OPEN, 80, &mut rng);
    let trips_bets: usize = c_trips[RAISE_MIN as usize..].iter().sum();
    assert!(
        trips_bets >= 45 && r_trips.contains(GuardId::PostNutValueFloor),
        "Connected paired-river Trips must value-bet frequently (got {trips_bets}/80)"
    );
}

#[test]
fn test_subgame_river_value_bets_low_spr_and_four_straight() {
    const BET_HEAVY: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.05, 0.05, 0.30, 0.30, 0.30]);
    const BET_THIRD_TRIPS: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.04, 0.03, 0.93, 0.0, 0.0]);
    let neutral = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(20_261_204);

    /* 1. Low-SPR (<= 0.75) subgame TPTK on 3-straight river must value-bet predominantly */
    let low_spr_tptk = Spot::post("Ah Qd", "Qh Js 4d 9h 6s")
        .pot(0, 7_418)
        .stacks(200, 3_275)
        .subgame();
    let (c_tptk, _) = low_spr_tptk.sample(&neutral, &BET_HEAVY, &LEGAL_OPEN, 80, &mut rng);
    let bets_tptk: usize = c_tptk[RAISE_MIN as usize..].iter().sum();
    assert!(
        bets_tptk >= 65,
        "Low-SPR subgame TPTK on 3-straight river must value-bet predominantly (got {bets_tptk}/80)"
    );

    /* 2. Deep subgame 4-straight river Trips and Top Two Pair must keep small/medium value bets */
    let four_st_trips = Spot::post("6c Ts", "6d 5c 8h 9s 6h")
        .pot(0, 3_750)
        .stacks(300, 9_150)
        .subgame();
    let (c_trips, _) = four_st_trips.sample(&neutral, &BET_THIRD_TRIPS, &LEGAL_OPEN, 80, &mut rng);
    let bets_trips: usize = c_trips[RAISE_MIN as usize..].iter().sum();
    assert!(
        bets_trips >= 65,
        "Deep subgame 4-straight river Trips must preserve 1/3 pot value bet (got {bets_trips}/80)"
    );

    let four_st_2p = Spot::post("Ac 4c", "Kh Ad 3h 2s 4s")
        .pot(0, 7_500)
        .stacks(300, 5_625)
        .subgame();
    let (c_2p, _) = four_st_2p.sample(&neutral, &BET_HEAVY, &LEGAL_OPEN, 80, &mut rng);
    let bets_2p: usize = c_2p[RAISE_MIN as usize..].iter().sum();
    assert!(
        bets_2p >= 35,
        "Subgame 4-straight river Top Two Pair must keep value bets instead of 95% check (got {bets_2p}/80)"
    );

    /* 3. Dominated (non-nut) river straight caps re-raises/jams, while open-betting & nut straight stay uncapped */
    let river_95_jam: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.05, 0.0, 0.0, 0.0, 0.95]);
    let dom_st_subgame = Spot::post("Kc 6s", "4c 9d 5h 3h 7d")
        .pot(1_333, 2_999)
        .stacks(100, 6_157)
        .subgame();
    let (act_dom_sg, tr_dom_sg) =
        dom_st_subgame.once(&neutral, &river_95_jam, &LEGAL_FULL, &mut rng);
    assert!(
        act_dom_sg == CALL_CHECK
            && tr_dom_sg
                .guard_reasons
                .contains(GuardId::PostSubgameReraiseCap),
        "Dominated 7-high river straight facing 4-bet in subgame must call, not jam (act={act_dom_sg}, reasons={:?})",
        tr_dom_sg.guard_reasons
    );

    let river_95_raise_third: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.05, 0.0, 0.95, 0.0, 0.0]);
    let (act_dom_bp, tr_dom_bp) = Spot::post("Kc 6s", "4c 9d 5h 3h 7d")
        .pot(300, 700)
        .stacks(100, 6_790)
        .once(&neutral, &river_95_raise_third, &LEGAL_FULL, &mut rng);
    assert!(
        act_dom_bp == CALL_CHECK
            && tr_dom_bp
                .guard_reasons
                .contains(GuardId::PostPairedFlushStraightCap),
        "Dominated 7-high river straight facing raise in blueprint mode must also cap re-raises (act={act_dom_bp})"
    );

    let (c_dom_open, _) = Spot::post("Kc 6s", "4c 9d 5h 3h 7d")
        .pot(0, 200)
        .stacks(100, 6_890)
        .subgame()
        .sample(&neutral, &BET_HEAVY, &LEGAL_OPEN, 80, &mut rng);
    assert!(
        c_dom_open[RAISE_MIN as usize..].iter().sum::<usize>() > 0,
        "Dominated straight opening (to_call == 0) must still allow value bets"
    );

    let nut_st_jam = Spot::post("8s 6d", "4c 9d 5h 3h 7d")
        .pot(1_333, 2_999)
        .stacks(100, 6_157)
        .subgame();
    let (c_nut, _) = nut_st_jam.sample(&neutral, &river_95_jam, &LEGAL_FULL, 40, &mut rng);
    assert!(
        c_nut[ALL_IN as usize] >= 35,
        "Nut 9-high straight facing river 4-bet must keep jamming ALL_IN (got {}/40)",
        c_nut[ALL_IN as usize]
    );

    /* 4. Dead-stack skip preserves river shove when calling leaves <= max(2 BB, to_call / 10) */
    let dead_stack_river = Spot::post("Kc 9s", "Kd 7h 2c 4s Js")
        .pot(1_600, 3_200)
        .stacks(100, 1_720)
        .subgame();
    let (act_dead, tr_dead) = dead_stack_river.once(&neutral, &river_95_jam, &LEGAL_FULL, &mut rng);
    assert!(
        act_dead == ALL_IN
            && !tr_dead
                .guard_reasons
                .contains(GuardId::PostSubgameReraiseCap),
        "Dead-stack river spot (rem_after_call=120 <= 2 BB) must skip PostSubgameReraiseCap (act={act_dead}, reasons={:?})",
        tr_dead.guard_reasons
    );
    let dead_stack_air = Spot::post("5c 3s", "Kd 7h 2c 4s Js")
        .pot(1_600, 3_200)
        .stacks(100, 1_720)
        .subgame();
    let (act_dead_air, tr_dead_air) =
        dead_stack_air.once(&neutral, &river_95_jam, &LEGAL_FULL, &mut rng);
    assert!(
        act_dead_air == FOLD
            && tr_dead_air
                .guard_reasons
                .contains(GuardId::PostSubgameReraiseCap),
        "Dead-stack skip must only exempt CALL_CHECK primary, not air bluff shoves (act={act_dead_air}, reasons={:?})",
        tr_dead_air.guard_reasons
    );

    /* 5. Solver bluff-raise-or-fold (call <= 0.10, fold >= call) redirects capped raises to FOLD, not CALL */
    let river_bluff_raise_not_call: [f64; HOLDEM_NUM_ACTIONS] =
        probs6([0.45, 0.05, 0.50, 0.0, 0.0, 0.0]);
    let second_pair_river = Spot::post("Qc Ts", "Kd Th 2c 4s 7d")
        .pot(400, 1_000)
        .stacks(100, 6_000)
        .subgame();
    let (c_fold_red, r_fold_red) = second_pair_river.sample(
        &neutral,
        &river_bluff_raise_not_call,
        &LEGAL_FULL,
        80,
        &mut rng,
    );
    assert!(
        r_fold_red.contains(GuardId::PostSubgameReraiseCap)
            && c_fold_red[FOLD as usize] >= 65
            && c_fold_red[CALL_CHECK as usize] <= 15,
        "Capped bluff-raise on river with near-zero solver call must redirect to FOLD (counts: {c_fold_red:?}, reasons: {r_fold_red:?})"
    );

    /* 6. River SubgameSolver CHECK (pure and mixed) is never overridden by RiverThinValueBet */
    let river_pure_check: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    let mid_pair_sg = Spot::post("6s Jd", "2h 6h 9d Ts 4d")
        .pot(0, 1_440)
        .stacks(150, 2_414)
        .subgame();
    let (act_mp_sg, tr_mp_sg) =
        mid_pair_sg.once(&neutral, &river_pure_check, &LEGAL_OPEN, &mut rng);
    assert!(
        act_mp_sg == CALL_CHECK && !tr_mp_sg.guard_reasons.contains(GuardId::RiverThinValueBet),
        "SubgameSolver 100% River CHECK must not be overridden by RiverThinValueBet (act={act_mp_sg}, reasons={:?})",
        tr_mp_sg.guard_reasons
    );
    let river_mixed_check: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.65, 0.25, 0.10, 0.0, 0.0]);
    let (_, tr_mp_sg_mix) = mid_pair_sg.once(&neutral, &river_mixed_check, &LEGAL_OPEN, &mut rng);
    assert!(
        !tr_mp_sg_mix
            .guard_reasons
            .contains(GuardId::RiverThinValueBet),
        "SubgameSolver mixed River CHECK must never trigger RiverThinValueBet (reasons={:?})",
        tr_mp_sg_mix.guard_reasons
    );
    let mid_pair_bp = Spot::post("6s Jd", "2h 6h 9d Ts 4d")
        .pot(0, 1_440)
        .stacks(150, 2_414);
    let (_, tr_mp_bp) = mid_pair_bp.once(&neutral, &river_pure_check, &LEGAL_OPEN, &mut rng);
    assert!(
        tr_mp_bp.guard_reasons.contains(GuardId::RiverThinValueBet),
        "Blueprint River passive mid pair should still trigger RiverThinValueBet (reasons={:?})",
        tr_mp_bp.guard_reasons
    );

    let call_heavy_95: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.95, 0.0, 0.0, 0.0, 0.0]);
    /* 7. Paired river Top Pair facing <= 1.15x pot all-in with confident solver call preserves CALL */
    let paired_tp_allin = Spot::post("Jd Kh", "Kc 6c 3h 7d 3s")
        .pot(7_565, 14_765)
        .stacks(200, 7_565)
        .opp(Some(0))
        .subgame();
    let (act_ptp, tr_ptp) = paired_tp_allin.once(&neutral, &call_heavy_95, &LEGAL_FULL, &mut rng);
    assert!(
        act_ptp == CALL_CHECK && !tr_ptp.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Paired river Top Pair facing 1.05x pot all-in with confident solver call must call (act={act_ptp}, reasons={:?})",
        tr_ptp.guard_reasons
    );

    /* 8. River SubgameSolver K/A-high showdown catch facing <= 34% pot odds preserves CALL */
    let river_showdown_air = Spot::post("7s Ks", "Qh 5d 9d 9c Qc")
        .pot(1_166, 2_332)
        .stacks(200, 8_000)
        .subgame();
    assert!((8..=10).contains(&river_showdown_air.bucket));
    let (act_sd_air, tr_sd_air) =
        river_showdown_air.once(&neutral, &call_heavy_95, &LEGAL_FULL, &mut rng);
    assert!(
        act_sd_air == CALL_CHECK
            && !tr_sd_air
                .guard_reasons
                .contains(GuardId::PostAirGutshotGuard),
        "River SubgameSolver K-high showdown catch facing <=34% pot odds must call (act={act_sd_air}, reasons={:?})",
        tr_sd_air.guard_reasons
    );

    /* 9. Trips-on-board weak under-boat (b=84) must not force POT_COMMIT_EARLY or POST_NUT_VALUE_FLOOR */
    let trips_board_boat_shove = Spot::post("6h Qs", "Ad 6c 7c Ah As")
        .pot(7_750, 12_250)
        .stacks(100, 7_750)
        .opp(Some(0))
        .subgame();
    assert_eq!(trips_board_boat_shove.bucket, 84);
    let fold_95: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.95, 0.05, 0.0, 0.0, 0.0, 0.0]);
    let (c_tb_fold, r_tb_fold) =
        trips_board_boat_shove.sample(&neutral, &fold_95, &LEGAL_SHOVE, 40, &mut rng);
    assert!(
        c_tb_fold[FOLD as usize] >= 35
            && !r_tb_fold.contains(GuardId::PotCommitEarly)
            && !r_tb_fold.contains(GuardId::PotCommitTerminal),
        "Trips-on-board under-boat must preserve subgame fold facing shove (counts={c_tb_fold:?}, reasons={r_tb_fold:?})"
    );
    let trips_board_boat_open = Spot::post("6h Qs", "Ad 6c 7c Ah As")
        .pot(0, 1_500)
        .stacks(100, 9_250)
        .subgame();
    let check_mix: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.52, 0.47, 0.01, 0.0, 0.0]);
    let (_, tr_tb_open) = trips_board_boat_open.once(&neutral, &check_mix, &LEGAL_OPEN, &mut rng);
    assert!(
        !tr_tb_open
            .guard_reasons
            .contains(GuardId::PostNutValueFloor),
        "Trips-on-board under-boat must not trigger PostNutValueFloor (reasons={:?})",
        tr_tb_open.guard_reasons
    );

    /* 10. River pure unpaired air checks back against confirmed passive Calling Station */
    let mut station = OpponentTracker::new();
    for _ in 0..16 {
        station.record_action_street_detailed(CALL_CHECK, 1, false, 100, 150);
        station.record_action_street_detailed(CALL_CHECK, 2, true, 100, 300);
        station.end_hand();
    }
    let river_air_vs_station = Spot::post("4d Qd", "5s 8h Kc 2c 9s")
        .pot(0, 5_000)
        .stacks(400, 8_618)
        .subgame();
    let bluff_mix: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.07, 0.19, 0.29, 0.45, 0.0]);
    let (c_air_cs, r_air_cs) =
        river_air_vs_station.sample(&station, &bluff_mix, &LEGAL_OPEN, 40, &mut rng);
    assert!(
        c_air_cs[CALL_CHECK as usize] == 40 && r_air_cs.contains(GuardId::PostRiverBluffCap),
        "River unpaired air vs confirmed Calling Station must check back via PostRiverBluffCap (counts={c_air_cs:?}, reasons={r_air_cs:?})"
    );

    /* 11. 4th-nut single-card flush on 4-flush river facing affordable non-overbet preserves confident subgame CALL */
    let fourth_nut_flush = Spot::post("6d Ts", "Qs 8s 5s 7s Td")
        .pot(1_784, 4_758)
        .stacks(150, 3_725)
        .subgame();
    assert_eq!(fourth_nut_flush.bucket, 79);
    let call_99: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.99, 0.0, 0.0, 0.0, 0.01]);
    let (act_4nf, tr_4nf) = fourth_nut_flush.once(&neutral, &call_99, &LEGAL_FULL, &mut rng);
    assert!(
        act_4nf == CALL_CHECK && !tr_4nf.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "4th-nut single-card flush on 4-flush river facing 60% pot bet must preserve subgame CALL (act={act_4nf}, reasons={:?})",
        tr_4nf.guard_reasons
    );

    /* 12. Crushed pair river bluff-catch vs confirmed maniac preserves confident subgame CALL; neutral still folds */
    let maniac = crate::opponent::make_aggro_maniac();
    let crushed_pair_river = Spot::post("7s Js", "3d Jh Ts 9c Kh")
        .pot(1_000, 3_000)
        .stacks(200, 14_420)
        .subgame();
    assert_eq!(crushed_pair_river.bucket, 28);
    let call_76: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.24, 0.76, 0.0, 0.0, 0.0, 0.0]);
    let (c_cp_man, r_cp_man) =
        crushed_pair_river.sample(&maniac, &call_76, &LEGAL_FULL, 80, &mut rng);
    assert!(
        !r_cp_man.contains(GuardId::PostAirGutshotGuard)
            && !r_cp_man.contains(GuardId::PostBarrelFold)
            && c_cp_man[CALL_CHECK as usize] >= 45,
        "Crushed pair river bluff-catch vs maniac must preserve confident subgame CALL (counts={c_cp_man:?}, reasons={r_cp_man:?})"
    );
    let (act_cp_neu, tr_cp_neu) =
        crushed_pair_river.once(&neutral, &call_76, &LEGAL_FULL, &mut rng);
    assert_eq!(
        act_cp_neu, FOLD,
        "Crushed pair river bluff-catch vs neutral opponent must still fold (reasons={:?})",
        tr_cp_neu.guard_reasons
    );
}
