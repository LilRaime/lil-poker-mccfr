use lil_poker_mccfr::{
    cfr::{DecisionMaker, GuardId, OpponentTracker},
    game::{
        config::HOLDEM_NUM_ACTIONS,
        holdem::{CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_POT, RAISE_THIRD_POT},
    },
};
use rand::{SeedableRng, rngs::SmallRng};

use crate::opponent::{
    LEGAL_FULL, LEGAL_OPEN, LEGAL_SHOVE, PROBS_FOLD_HEAVY, Spot, board, hole, make_overbet_bluffer,
    make_ultra_nit, probs6,
};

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
fn test_subgame_river_bluff_catch_and_four_flush_edge_cases() {
    let neutral = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(20_261_205);
    let call_heavy_95: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.95, 0.0, 0.0, 0.0, 0.0]);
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

    /* 13. Clean 3-bet pot non-overbet river call with Top Pair preserves confident subgame CALL */
    let clean_3bet_tp = Spot::post("As Qh", "Qd 8c 4s 2d 7s")
        .pot(2_800, 5_600)
        .stacks(100, 6_000)
        .subgame();
    let call_90: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.10, 0.90, 0.0, 0.0, 0.0, 0.0]);
    let (act_tp, tr_tp) = clean_3bet_tp.once(&neutral, &call_90, &LEGAL_FULL, &mut rng);
    assert!(
        act_tp == CALL_CHECK && !tr_tp.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Clean 3-bet pot non-overbet river call with Top Pair must preserve confident subgame CALL (act={act_tp}, reasons={:?})",
        tr_tp.guard_reasons
    );

    /* 14. Clean-board river underpair facing priced 56% pot all-in (26.5% odds, 95% solver call) preserves CALL */
    let clean_underpair_call = Spot::post("6d 6c", "3c Jd 5h Qs Ts")
        .pot(4_224, 11_724)
        .stacks(150, 8_276)
        .opp(Some(4_224))
        .subgame();
    let call_95: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.95, 0.0, 0.0, 0.0, 0.0]);
    let (act_up, tr_up) = clean_underpair_call.once(&neutral, &call_95, &LEGAL_FULL, &mut rng);
    assert!(
        act_up == CALL_CHECK && !tr_up.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Clean-board river underpair facing priced 56% pot all-in with 95% subgame call must preserve CALL (act={act_up}, reasons={:?})",
        tr_up.guard_reasons
    );

    /* 15. 3-flush river second/medium pair facing 55% pot non-all-in (26.2% odds, 100% solver call) preserves CALL */
    let three_flush_mid_pair = Spot::post("6s Kd", "Qc Kc 7d 7c Ah")
        .pot(2_748, 7_748)
        .stacks(400, 5_504)
        .subgame();
    let call_100: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    let (act_3f, tr_3f) = three_flush_mid_pair.once(&neutral, &call_100, &LEGAL_FULL, &mut rng);
    assert!(
        act_3f == CALL_CHECK && !tr_3f.guard_reasons.contains(GuardId::PostBarrelFold),
        "3-flush river medium pair facing affordable non-all-in with 100% subgame call must preserve CALL (act={act_3f}, reasons={:?})",
        tr_3f.guard_reasons
    );

    /* 16. Extreme >=4x pot / >=40 BB paired-river shove folds weak-kicker trips while keeping top-kicker trips */
    let weak_trips_shove = Spot::post("9c 8d", "5s 9h Qd 3h 9s")
        .pot(9_191, 9_591)
        .stacks(100, 10_409)
        .opp(Some(0))
        .subgame();
    assert_eq!(weak_trips_shove.bucket, 65);
    let (act_wt, tr_wt) = weak_trips_shove.once(&neutral, &call_100, &LEGAL_FULL, &mut rng);
    assert!(
        act_wt == FOLD && tr_wt.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Weak-kicker trips facing extreme >=4x pot / >=40 BB paired-river shove must fold (act={act_wt}, reasons={:?})",
        tr_wt.guard_reasons
    );
    assert_eq!(tr_wt.decision_maker, DecisionMaker::Guard);
    assert_eq!(tr_wt.decision_maker_str(), "guard");
    let top_trips_shove = Spot::post("Ac 9d", "5s 9h Qd 3h 9s")
        .pot(9_191, 9_591)
        .stacks(100, 10_409)
        .opp(Some(0))
        .subgame();
    assert_eq!(top_trips_shove.bucket, 67);
    let (act_tt, tr_tt) = top_trips_shove.once(&neutral, &call_100, &LEGAL_FULL, &mut rng);
    assert!(
        act_tt == CALL_CHECK && !tr_tt.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Top-kicker trips facing extreme >=4x pot / >=40 BB paired-river shove must preserve CALL (act={act_tt}, reasons={:?})",
        tr_tt.guard_reasons
    );
    assert_eq!(tr_tt.decision_maker, DecisionMaker::Source);
    assert_eq!(tr_tt.decision_maker_str(), "subgame");

    /* 17. Counterfeited two pair on paired river vs confirmed maniac at priced 28.1% odds with
     * 100% subgame call must preserve CALL. */
    let maniac = crate::opponent::make_aggro_maniac();
    let counterfeited_2p = Spot::post("6d 8d", "7s 6h 2s 8s 7d")
        .pot(5_064, 12_924)
        .stacks(150, 5_064)
        .opp(Some(0))
        .subgame();
    let (act_cf, tr_cf) = counterfeited_2p.once(&maniac, &call_100, &LEGAL_FULL, &mut rng);
    assert!(
        act_cf == CALL_CHECK && !tr_cf.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Counterfeited two pair vs maniac at priced odds with 100% subgame call must preserve CALL (act={act_cf}, reasons={:?})",
        tr_cf.guard_reasons
    );

    /* 18. 3-flush river crushed pair (b=28) vs maniac facing half-pot (25% odds) with 94% subgame
     * call must preserve CALL without PostAirGutshotGuard or PostBarrelFold overrides. */
    let call_94: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.04, 0.94, 0.0, 0.0, 0.0, 0.02]);
    let three_flush_crushed = Spot::post("Ts Kc", "3d 7c Tc 8c Jd")
        .pot(1_200, 3_600)
        .stacks(100, 7_950)
        .subgame();
    let (act_tc, tr_tc) = three_flush_crushed.once(&maniac, &call_94, &LEGAL_FULL, &mut rng);
    assert!(
        act_tc == CALL_CHECK
            && !tr_tc.guard_reasons.contains(GuardId::PostAirGutshotGuard)
            && !tr_tc.guard_reasons.contains(GuardId::PostBarrelFold),
        "3-flush river crushed pair vs maniac at <=26% odds with >=90% subgame call must preserve CALL (act={act_tc}, reasons={:?})",
        tr_tc.guard_reasons
    );

    /* 19. Double-paired river b=42 facing 2.23x pot shove with 97% subgame fold vs overbet bluffer
     * must respect FOLD and never trigger OverbetBluffCatch. */
    let overbet = make_overbet_bluffer();
    let fold_97: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.97, 0.03, 0.0, 0.0, 0.0, 0.0]);
    let double_paired_overbet = Spot::post("8s Td", "6c 6h 9h 9c Ts")
        .pot(5_026, 7_276)
        .stacks(150, 5_026)
        .opp(Some(0))
        .subgame();
    assert_eq!(double_paired_overbet.bucket, 42);
    let (act_dp, tr_dp) = double_paired_overbet.once(&overbet, &fold_97, &LEGAL_FULL, &mut rng);
    assert!(
        act_dp == FOLD && !tr_dp.guard_reasons.contains(GuardId::OverbetBluffCatch),
        "Double-paired river with 97% subgame fold vs overbet bluffer must respect FOLD (act={act_dp}, reasons={:?})",
        tr_dp.guard_reasons
    );

    /* 20. 3-flush river mid pair (b=34) facing 66% pot (28.4% odds) with 97% subgame call preserves CALL. */
    let call_97: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.03, 0.97, 0.0, 0.0, 0.0, 0.0]);
    let three_flush_66pct = Spot::post("7d 6c", "2h Ah 7s 3d Jh")
        .pot(1_746, 4_392)
        .stacks(150, 8_606)
        .subgame();
    assert_eq!(three_flush_66pct.bucket, 34);
    let (act_3f66, tr_3f66) = three_flush_66pct.once(&neutral, &call_97, &LEGAL_FULL, &mut rng);
    assert!(
        act_3f66 == CALL_CHECK && !tr_3f66.guard_reasons.contains(GuardId::PostBarrelFold),
        "3-flush river mid pair facing 66% pot (28.4% odds) with 97% subgame call must preserve CALL (act={act_3f66}, reasons={:?})",
        tr_3f66.guard_reasons
    );

    /* 21. Clean river bottom pair (b=29) vs maniac at 30% pot odds with 75% subgame call preserves CALL. */
    let call_75: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.24, 0.75, 0.0, 0.0, 0.0, 0.01]);
    let clean_maniac_bp = Spot::post("4c As", "4d Qs 9d 3s Jh")
        .pot(938, 2_188)
        .stacks(100, 8_670)
        .subgame();
    assert_eq!(clean_maniac_bp.bucket, 29);
    let (act_mbp, tr_mbp) = clean_maniac_bp.once(&maniac, &call_75, &LEGAL_FULL, &mut rng);
    assert!(
        act_mbp == CALL_CHECK && !tr_mbp.guard_reasons.contains(GuardId::PostBarrelFold),
        "Clean river bottom pair vs maniac at <=31% odds with 75% subgame call must preserve CALL (act={act_mbp}, reasons={:?})",
        tr_mbp.guard_reasons
    );

    /* 22. 4-flush river baby flush (b=79) facing small 60% pot bet (27.3% odds) with 100% subgame call preserves CALL. */
    let small_4f_call = Spot::post("4d Qh", "Qd As 2d Ad 5d")
        .pot(1_056, 2_816)
        .stacks(200, 9_992)
        .subgame();
    assert_eq!(small_4f_call.bucket, 79);
    let (act_4fc, tr_4fc) = small_4f_call.once(&neutral, &call_100, &LEGAL_FULL, &mut rng);
    assert!(
        act_4fc == CALL_CHECK && !tr_4fc.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "4-flush river baby flush facing small <=28.5% odds bet with 100% subgame call must preserve CALL (act={act_4fc}, reasons={:?})",
        tr_4fc.guard_reasons
    );

    /* 23. Counterfeited top pair (b=39) on 3-flush river facing 0.9x pot non-all-in (32.1% odds,
     * 100% subgame call) preserves CALL without PostBarrelFold. */
    let ctp_3f = Spot::post("Ks 4d", "Kc Jc 2c 8s 2s")
        .pot(1_973, 4_165)
        .stacks(300, 5_768)
        .subgame();
    assert_eq!(ctp_3f.bucket, 39);
    let (act_ctp, tr_ctp) = ctp_3f.once(&neutral, &call_100, &LEGAL_FULL, &mut rng);
    assert!(
        act_ctp == CALL_CHECK && !tr_ctp.guard_reasons.contains(GuardId::PostBarrelFold),
        "3-flush river counterfeited top pair facing 0.9x pot non-all-in with 100% subgame call must preserve CALL (act={act_ctp}, reasons={:?})",
        tr_ctp.guard_reasons
    );

    /* 24. High-conviction subgame folds (90-95%) facing large Turn/River bets vs maniac must NOT
     * be inflated into calls by exploit_maniac or residual tail sampling. */
    let fold_95 = probs6([0.95, 0.05, 0.0, 0.0, 0.0, 0.0]);
    let river_fold_95_spot = Spot::post("Jd 4s", "3h Jc 3d 6h 8h")
        .pot(3_110, 7_758)
        .stacks(200, 3_110)
        .opp(Some(0))
        .subgame();
    let (river_counts, _) = river_fold_95_spot.sample(&maniac, &fold_95, &LEGAL_FULL, 60, &mut rng);
    assert_eq!(
        river_counts[FOLD as usize], 60,
        "River 95% subgame fold facing shove vs maniac must fold 60/60 (counts={river_counts:?})"
    );

    let fold_90 = probs6([0.90, 0.10, 0.0, 0.0, 0.0, 0.0]);
    let turn_fold_90_spot = Spot::post("Jc Js", "4h Ac 4d Th")
        .pot(4_134, 13_734)
        .stacks(200, 6_266)
        .opp(Some(0))
        .subgame();
    let (turn_counts, _) = turn_fold_90_spot.sample(&maniac, &fold_90, &LEGAL_FULL, 60, &mut rng);
    assert_eq!(
        turn_counts[FOLD as usize], 60,
        "Turn 90% subgame fold facing large bet vs maniac must fold 60/60 (counts={turn_counts:?})"
    );

    /* 25. 3-flush paired river mid pair (b=34) facing 1x pot non-all-in (<15 BB, 33.3% odds) with
     * near-100% subgame call preserves CALL; 5% raw fold at the same odds still folds. */
    let three_flush_pot_mid = Spot::post("9h Qd", "4c 5h 5c Qh Kh")
        .pot(1_260, 2_520)
        .stacks(100, 8_740)
        .subgame();
    assert_eq!(three_flush_pot_mid.bucket, 34);
    let (act_3fp, tr_3fp) = three_flush_pot_mid.once(&neutral, &call_99, &LEGAL_FULL, &mut rng);
    assert!(
        act_3fp == CALL_CHECK && !tr_3fp.guard_reasons.contains(GuardId::PostBarrelFold),
        "3-flush river mid pair facing 1x pot non-all-in with 99% subgame call must preserve CALL (act={act_3fp}, reasons={:?})",
        tr_3fp.guard_reasons
    );
    let (act_3fp_fold, tr_3fp_fold) =
        three_flush_pot_mid.once(&neutral, &call_95, &LEGAL_FULL, &mut rng);
    assert!(
        act_3fp_fold == FOLD && tr_3fp_fold.guard_reasons.contains(GuardId::PostBarrelFold),
        "3-flush river mid pair facing 33.3% odds with 5% raw fold must still fold (act={act_3fp_fold}, reasons={:?})",
        tr_3fp_fold.guard_reasons
    );
}

#[test]
fn test_river_subgame_low_spr_maniac_allin_crushed_pair_call_preserved() {
    let maniac = crate::opponent::make_aggro_maniac();
    let mut rng = SmallRng::seed_from_u64(20_270_102);
    let call_77 = probs6([0.23, 0.77, 0.0, 0.0, 0.0, 0.0]);
    let legal = [FOLD, CALL_CHECK];

    /* 1. Low-SPR all-in (to_call=1873 into pre_pot=3942, pot_odds=24.4%) vs maniac: call preserved. */
    let low_spr_spot = Spot::post("8h Kh", "4h 8s 6d Jc 5s")
        .pot(1_873, 5_815)
        .stacks(150, 1_873)
        .subgame();
    let (counts, reasons) = low_spr_spot.sample(&maniac, &call_77, &legal, 60, &mut rng);
    assert!(
        counts[CALL_CHECK as usize] > 30
            && !reasons.contains(GuardId::PostBarrelFold)
            && !reasons.contains(GuardId::PostAirGutshotGuard),
        "Low-SPR maniac all-in crushed-pair bluff-catch must preserve CALL (counts={counts:?}, reasons={reasons:?})"
    );

    /* 2. Deep all-in (to_call=4500 into pre_pot=4000, pot_odds=34.6%) vs maniac: still folds. */
    let deep_spot = Spot::post("8h Kh", "4h 8s 6d Jc 5s")
        .pot(4_500, 8_500)
        .stacks(150, 4_500)
        .subgame();
    let (deep_counts, _) = deep_spot.sample(&maniac, &call_77, &legal, 60, &mut rng);
    assert_eq!(
        deep_counts[FOLD as usize], 60,
        "Deep high-SPR maniac all-in crushed pair must still FOLD (counts={deep_counts:?})"
    );
}
