use super::super::{
    LEGAL_FULL, LEGAL_OPEN, LEGAL_SHOVE, PROBS_RERAISE_HEAVY, Spot, board, make_overbet_bluffer,
    probs6,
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

fn board_spot(round: u8, bucket: usize, b: &str) -> Spot {
    let mut s = Spot::bucket_only(round, bucket);
    s.board_cards = board(b);
    s
}

fn with_bucket(mut s: Spot, bucket: usize) -> Spot {
    s.bucket = bucket;
    s
}

fn raises(counts: &[usize; HOLDEM_NUM_ACTIONS]) -> usize {
    counts[RAISE_MIN as usize..].iter().sum()
}

#[test]
fn test_monotone_flop_and_paired_river_postflop_guards() {
    let tracker = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(2027);
    let raise_heavy = probs6([0.05, 0.25, 0.20, 0.20, 0.15, 0.15]);
    let call_heavy = probs6([0.05, 0.90, 0.05, 0.0, 0.0, 0.0]);

    let s1 = board_spot(2, 16, "Jc 9c 2c").pot(400, 800).stacks(200, 0);
    let (act_oesd, _) = s1.once(&tracker, &call_heavy, &LEGAL_FULL, &mut rng);
    assert_eq!(act_oesd, FOLD, "Non-flush OESD on 3-flush flop must fold!");

    let s2 = board_spot(2, 46, "Ks 2s 9c").pot(500, 1000).stacks(200, 0);
    let (act_tp, _) = s2.once(&tracker, &raise_heavy, &LEGAL_FULL, &mut rng);
    assert_eq!(
        act_tp, CALL_CHECK,
        "Bare Top Pair vs flop donk must flat-call!"
    );

    let s3 = board_spot(4, 65, "4d 8c 6h 2d 6s")
        .pot(9562, 13124)
        .stacks(200, 0);
    let (act_trips, _) = s3.once(&tracker, &call_heavy, &LEGAL_SHOVE, &mut rng);
    assert_eq!(
        act_trips, FOLD,
        "Weak trips on paired river must fold to 48 BB shove!"
    );

    /* Bare top pair without flush redraw on monotone flop at ~1.34 SPR caps ALL_IN/POT/HALF_POT */
    let mixed_subgame = [0.0, 0.02, 0.23, 0.21, 0.07, 0.23, 0.0, 0.24];
    let bare_tp = Spot::post("Th Ah", "Ac 7c Kc")
        .pot(0, 5_174)
        .stacks(150, 6_910)
        .subgame();
    assert_eq!(bare_tp.bucket, 42);
    let (c_bare, r_bare) = bare_tp.sample(&tracker, &mixed_subgame, &LEGAL_OPEN, 80, &mut rng);
    assert!(
        r_bare.contains(GuardId::PostOverbetAllinCap)
            && r_bare.contains(GuardId::PostPotControlCap)
            && c_bare[ALL_IN as usize] == 0
            && c_bare[RAISE_POT as usize] == 0
            && c_bare[RAISE_HALF_POT as usize] == 0
            && c_bare[CALL_CHECK as usize]
                + c_bare[RAISE_MIN as usize]
                + c_bare[RAISE_THIRD_POT as usize]
                == 80,
        "Bare top pair on monotone flop at 1.34 SPR must cap ALL_IN/POT/HALF_POT (counts={c_bare:?}, reasons={r_bare:?})"
    );

    /* Top pair WITH flush redraw on the same monotone flop keeps ALL_IN/POT unlocked */
    let redraw_tp = Spot::post("Ah Qc", "Ac 7c Kc")
        .pot(0, 5_174)
        .stacks(150, 6_910)
        .subgame();
    assert_eq!(redraw_tp.bucket, 49);
    let (c_redraw, r_redraw) =
        redraw_tp.sample(&tracker, &mixed_subgame, &LEGAL_OPEN, 80, &mut rng);
    assert!(
        !r_redraw.contains(GuardId::PostOverbetAllinCap)
            && c_redraw[ALL_IN as usize] + c_redraw[RAISE_POT as usize] > 0,
        "Top pair with flush redraw on monotone flop must preserve jam/pot bets (counts={c_redraw:?}, reasons={r_redraw:?})"
    );

    /* Low-SPR (<= 1.1) bare top pair on monotone flop keeps ALL_IN/POT unlocked */
    let low_spr_bare = Spot::post("Th Ah", "Ac 7c Kc")
        .pot(0, 5_174)
        .stacks(150, 4_500)
        .subgame();
    let (c_low, r_low) = low_spr_bare.sample(&tracker, &mixed_subgame, &LEGAL_OPEN, 80, &mut rng);
    assert!(
        !r_low.contains(GuardId::PostOverbetAllinCap)
            && c_low[ALL_IN as usize] + c_low[RAISE_POT as usize] > 0,
        "Low-SPR bare top pair on monotone flop must preserve jam/pot bets (counts={c_low:?}, reasons={r_low:?})"
    );
}

#[test]
fn test_flop_commit_draw_fold() {
    let mut rng = SmallRng::seed_from_u64(4242);
    let tracker = OpponentTracker::new();
    let call_heavy = probs6([0.10, 0.90, 0.0, 0.0, 0.0, 0.0]);
    let half_heavy: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.15, 0.05, 0.15, 0.55, 0.10]);

    let s1 = with_bucket(Spot::post("Kc 5c", "4c 8c 9s"), 21)
        .pot(2250, 3750)
        .stacks(300, 4712);
    let (act_fd, _) = s1.once(&tracker, &call_heavy, &LEGAL_FULL, &mut rng);
    assert_eq!(
        act_fd, FOLD,
        "Bare flush draw facing 1.5x pot flop overbet committing 48% of stack must fold"
    );

    /* Bare OESD on deep stack facing 1.5x pot flop overbet (37.5% pot odds > 34%) must fold */
    let s2 = Spot::post("Qh 9s", "Jd 2s Tc")
        .pot(1200, 2000)
        .stacks(150, 13500);
    let (act_oesd, tr_oesd) = s2.once(&tracker, &call_heavy, &LEGAL_FULL, &mut rng);
    let reasons = tr_oesd.guard_reasons;
    assert_eq!(
        act_oesd, FOLD,
        "Bare OESD on deep stack facing 1.5x pot flop overbet must fold (reasons: {reasons:?})"
    );

    /* Bare draw in bloated 3-bet flop pot must cap oversized c-bet sizing (no half/all-in) */
    let s3 = Spot::post("5h 6h", "8c Ah 7c")
        .pot(0, 2202)
        .stacks(150, 11500);
    let (counts, _) = s3.sample(&tracker, &half_heavy, &LEGAL_OPEN, 40, &mut rng);
    assert!(
        counts[RAISE_HALF_POT as usize] == 0 && counts[ALL_IN as usize] == 0,
        "Bare draw in 3-bet flop pot must not fire oversized 75%+ c-bet (counts: {counts:?})"
    );
}

#[test]
fn test_flop_wet_set_value_floor() {
    let mut rng = SmallRng::seed_from_u64(20_261_119);
    let tracker = OpponentTracker::new();
    let passive: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.85, 0.0, 0.15, 0.0, 0.0]);

    let s1 = Spot::post("Jh Js", "5c 3d Jc")
        .pot(0, 1000)
        .stacks(200, 5331);
    let (c1, _) = s1.sample(&tracker, &passive, &LEGAL_OPEN, 80, &mut rng);
    let wet_set_bets = raises(&c1);
    assert!(
        wet_set_bets >= 45,
        "Top Set on wet flop must value-bet majority of the time, got {wet_set_bets}/80"
    );

    /* Ultra-low SPR (0.34) overpair on flop must jam/value-bet instead of checking down */
    let s2 = Spot::post("8d 8c", "3h 7h 4s")
        .pot(0, 9480)
        .stacks(300, 3208);
    let (c2, _) = s2.sample(&tracker, &passive, &LEGAL_OPEN, 80, &mut rng);
    let low_spr_bets = raises(&c2);
    assert!(
        low_spr_bets >= 50,
        "Overpair 88 at SPR 0.34 on flop must push value mostly (got {low_spr_bets}/80)"
    );
}

#[test]
fn test_flop_floats_overbet_bluff_catch_and_polarized_sizing() {
    let mut rng = SmallRng::seed_from_u64(20_261_123);
    let neutral = OpponentTracker::new();
    let overbet = make_overbet_bluffer();
    let call_heavy: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.10, 0.90, 0.0, 0.0, 0.0, 0.0]);
    let fold_heavy: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.85, 0.15, 0.0, 0.0, 0.0, 0.0]);
    let passive_open = probs6([0.0, 0.85, 0.05, 0.10, 0.0, 0.0]);

    /* 1. Single-raised pot flop floats (50%–60% pot, 2.5–3.0 BB) must NOT auto-fold */
    for (h, b, to_call, pot, bb) in [
        ("Ah Kc", "9h 9s Ts", 900, 2400, 300),
        ("5c Jh", "9h 8d 6c", 1200, 3200, 400),
        ("Ks Jh", "7c 6s 4h", 375, 1125, 150),
    ] {
        let spot = Spot::post(h, b).pot(to_call, pot).stacks(bb, bb * 20);
        let bucket = spot.bucket;
        let (act, tr) = spot.once(&neutral, &call_heavy, &LEGAL_FULL, &mut rng);
        let reasons = tr.guard_reasons;
        assert_ne!(
            act, FOLD,
            "Single-raised flop float {h} (bucket {bucket}) must not force-fold (reasons: {reasons:?})"
        );
    }

    /* 2. Flop OVERBET_BLUFF_CATCH vs 150% overbet bluffer: bottom pair (K2s) and OESD (Q9o) */
    for (h, b) in [("2s Ks", "2h 9s 8h"), ("Qh 9s", "Js Td 4d")] {
        let s = Spot::post(h, b).pot(1200, 2000).stacks(150, 6000);
        let (counts, _) = s.sample(&overbet, &fold_heavy, &LEGAL_FULL, 80, &mut rng);
        let calls = counts[CALL_CHECK as usize];
        assert!(
            calls >= 40,
            "Flop bluff-catcher/OESD {h} vs overbet bluffer must call often (got {calls}/80)"
        );
    }

    /* 3. Flop TPTK value check-raise unlock & Flop SubgameSolver bluff-raise preservation */
    let s_xr = Spot::post("Ac Kh", "Ad 8s 3c")
        .pot(400, 1200)
        .stacks(100, 9000);
    let (c_xr, _) = s_xr.sample(&overbet, &passive_open, &LEGAL_FULL, 80, &mut rng);
    let xrs = raises(&c_xr);
    assert!(
        xrs >= 15,
        "TPTK on dry flop vs aggro opponent must check-raise sometimes (got {xrs}/80)"
    );

    let bluff_raise_probs = [0.05, 0.10, 0.25, 0.25, 0.15, 0.20, 0.0, 0.0];
    for (hole_s, board_s, to_call, pot, bb, label) in [
        ("Tc 4c", "3s 8h 7h", 165, 665, 100, "unpaired flop"),
        ("5d 2d", "9d Ts 9c", 165, 665, 100, "paired flop <=2 BB"),
    ] {
        let s_br = Spot::post(hole_s, board_s)
            .pot(to_call, pot)
            .stacks(bb, 9_500)
            .subgame();
        let (c_br, r_br) = s_br.sample(&neutral, &bluff_raise_probs, &LEGAL_FULL, 80, &mut rng);
        assert!(
            !r_br.contains(GuardId::PostAirGutshotGuard) && raises(&c_br) >= 50,
            "Flop SubgameSolver priced bluff-raise on {label} must be preserved (counts={c_br:?}, reasons={r_br:?})"
        );
    }

    /* 4. Normal HU opponent (Fold ~20%, Flop FTC 50%) must not suppress IP Flop c-bets */
    let mut normal_hu = OpponentTracker::new();
    for (act, n, facing) in [
        (CALL_CHECK, 10, false),
        (RAISE_MIN, 6, false),
        (FOLD, 3, true),
        (CALL_CHECK, 3, true),
    ] {
        for _ in 0..n {
            normal_hu.record_action_street(act, 2, facing);
        }
    }
    let s_cb = Spot::bucket_only(2, 3).pot(0, 500).stacks(100, 9700);
    let (c_cb, _) = s_cb.sample(
        &normal_hu,
        &probs6([0.0, 0.35, 0.65, 0.0, 0.0, 0.0]),
        &LEGAL_OPEN,
        80,
        &mut rng,
    );
    let cbets = raises(&c_cb);
    assert!(
        cbets >= 25,
        "Normal HU opponent with 50% flop FTC must not trigger sticky-caller c-bet suppression (got {cbets}/80)"
    );

    /* 5. Deep Flop TPTK facing a 3-bet must cap ALL_IN */
    let s_tptk = Spot::post("Ah Kh", "Kc 8d Tc")
        .pot(595, 2575)
        .stacks(100, 9010);
    let (c_tptk, _) = s_tptk.sample(
        &neutral,
        &probs6([0.0, 0.50, 0.10, 0.05, 0.05, 0.30]),
        &LEGAL_FULL,
        80,
        &mut rng,
    );
    let tptk_jams = c_tptk[ALL_IN as usize];
    assert_eq!(
        tptk_jams, 0,
        "Deep Flop TPTK facing 3-bet must cap ALL_IN (got {tptk_jams}/80)"
    );

    /* 6. Clean two-overcard Flop float facing a 43% pot c-bet (pot_odds = 0.30 <= 0.31) */
    let s_k9 = Spot::post("Kh 9c", "8d 5s 2h")
        .pot(300, 700)
        .stacks(100, 9700);
    let (c_k9, _) = s_k9.sample(&neutral, &fold_heavy, &LEGAL_FULL, 80, &mut rng);
    let k9_calls = c_k9[CALL_CHECK as usize];
    assert!(
        k9_calls >= 8,
        "Clean two-overcard Flop float vs 43% pot c-bet must rescue calls (got {k9_calls}/80)"
    );

    /* 7. Bottom pair facing 1.5x flop overbet from an overbet bluffer rescues bluff-catch calls */
    let s_48 = Spot::post("4s 8s", "4d Jc 5c")
        .pot(600, 1000)
        .stacks(100, 9000);
    let (c_48, _) = s_48.sample(&overbet, &fold_heavy, &LEGAL_FULL, 80, &mut rng);
    let ob_flop_calls = c_48[CALL_CHECK as usize];
    assert!(
        ob_flop_calls >= 30,
        "Bottom pair vs 1.5x flop overbet from overbet bluffer must rescue calls (got {ob_flop_calls}/80)"
    );

    /* 8. 3-bet pot Flop Overpair must value-bet instead of checking back */
    let s_qq = Spot::post("Qd Qs", "3c 6h 3h")
        .pot(0, 2600)
        .stacks(100, 8700);
    let (c_qq, _) = s_qq.sample(&overbet, &passive_open, &LEGAL_OPEN, 80, &mut rng);
    let qq_cbets = raises(&c_qq);
    assert!(
        qq_cbets >= 45,
        "3-bet pot Flop Overpair must bet frequently instead of checking back (got {qq_cbets}/80)"
    );

    /* 9. Strong Ace-high / gutshots vs overbet spammer rescue flop float calls */
    let (c_ak, r_ak) = Spot::post("Kh Ad", "9s 3c 5c")
        .pot(1400, 4200)
        .stacks(150, 11000)
        .sample(&overbet, &fold_heavy, &LEGAL_FULL, 80, &mut rng);
    assert!(
        r_ak.contains(GuardId::OverbetBluffCatch) && c_ak[CALL_CHECK as usize] >= 25,
        "3-bet pot AKo facing 50% flop c-bet vs overbet spammer must rescue calls ({c_ak:?}, {r_ak:?})"
    );
    let (c_gs, r_gs) = Spot::post("8d 6h", "5c Th 4s")
        .pot(600, 1000)
        .stacks(100, 9000)
        .sample(&overbet, &fold_heavy, &LEGAL_FULL, 80, &mut rng);
    assert!(
        r_gs.contains(GuardId::OverbetBluffCatch) && c_gs[CALL_CHECK as usize] >= 25,
        "Flop gutshot facing 1.5x overbet vs overbet spammer must rescue calls ({c_gs:?}, {r_gs:?})"
    );
    let (act_air, tr_air) = Spot::post("Ac 5c", "Qd 8s Jd")
        .pot(1500, 2500)
        .stacks(150, 9000)
        .once(&overbet, &call_heavy, &LEGAL_FULL, &mut rng);
    assert_eq!(
        act_air, FOLD,
        "Pure Ace-high air without any draw facing 150% flop overbet must fold even vs overbet bluffer (reasons: {:?})",
        tr_air.guard_reasons
    );

    /* 10. Flop subgame >= 90% folds with sub-top-pair do not get overridden by OVERBET_BLUFF_CATCH,
     * while 61% subgame fold or 2%-fold combo draws keep bluff-catch rescues */
    let subgame_pure_fold = probs6([0.95, 0.01, 0.01, 0.02, 0.01, 0.0]);
    let (act_33, tr_33) = Spot::post("3h 3d", "Td 6d 7s")
        .pot(750, 1250)
        .stacks(100, 9300)
        .subgame()
        .once(&overbet, &subgame_pure_fold, &LEGAL_FULL, &mut rng);
    assert!(
        act_33 == FOLD && !tr_33.guard_reasons.contains(GuardId::OverbetBluffCatch),
        "Underpair 33 with 95% Flop subgame fold must respect solver fold (act={act_33}, reasons={:?})",
        tr_33.guard_reasons
    );
    let subgame_borderline = probs6([0.61, 0.17, 0.06, 0.08, 0.05, 0.03]);
    let (c_4q, r_4q) = Spot::post("4c Qs", "9c 4d Th")
        .pot(1125, 1875)
        .stacks(150, 9007)
        .subgame()
        .sample(&overbet, &subgame_borderline, &LEGAL_FULL, 80, &mut rng);
    assert!(
        r_4q.contains(GuardId::OverbetBluffCatch) && c_4q[CALL_CHECK as usize] >= 25,
        "Bottom pair with 61% Flop subgame fold vs overbet bluffer must keep bluff-catching ({c_4q:?}, {r_4q:?})"
    );
    let subgame_draw_call = probs6([0.02, 0.82, 0.03, 0.02, 0.06, 0.07]);
    let (c_6t, r_6t) = Spot::post("6h Th", "Jh 3s 9h")
        .pot(1200, 2000)
        .stacks(200, 3017)
        .subgame()
        .sample(&overbet, &subgame_draw_call, &LEGAL_FULL, 80, &mut rng);
    assert!(
        r_6t.contains(GuardId::OverbetBluffCatch) && c_6t[CALL_CHECK as usize] >= 40,
        "Combo draw with 2% Flop subgame fold must keep OVERBET_BLUFF_CATCH rescue ({c_6t:?}, {r_6t:?})"
    );
}

#[test]
fn test_flop_tpwk_vs_overbet_bluffer_caps_raise_and_3bet_jam() {
    let overbet_villain = make_overbet_bluffer();
    let mut rng = SmallRng::seed_from_u64(20_261_125);
    let spot = Spot::post("2h 7h", "4c 3c 7s");
    let bucket = spot.bucket;
    assert_eq!(bucket, 44);

    for (to_call, pot, my_chips, label) in [
        (750, 1250, 9175, "flop overbet check-raise"),
        (2850, 7350, 7125, "flop 3-bet 4-bet jam"),
    ] {
        let s = spot.clone().pot(to_call, pot).stacks(100, my_chips);
        let (counts, _) = s.sample(
            &overbet_villain,
            &PROBS_RERAISE_HEAVY,
            &LEGAL_FULL,
            40,
            &mut rng,
        );
        assert_eq!(
            raises(&counts),
            0,
            "Dry TPWK (bucket {bucket}) facing {label} must cap raises/jams (counts: {counts:?})"
        );
    }
}

#[test]
fn test_flop_43bb_overbet_shove_underpair_fold_and_low_pfr_not_maniac() {
    let overbet_villain = make_overbet_bluffer();
    let mut rng = SmallRng::seed_from_u64(20_261_126);
    let call_heavy: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.10, 0.90, 0.0, 0.0, 0.0, 0.0]);

    /* 1. Underpair 99 on Kh Tc 5s facing 42.8 BB flop shove vs overbet_bluffer must fold */
    let s_99 = Spot::post("9s 9h", "Kh Tc 5s")
        .pot(6424, 9076)
        .stacks(150, 6424)
        .opp(Some(0));
    let (act_99, tr_99) = s_99.once(&overbet_villain, &call_heavy, &LEGAL_SHOVE, &mut rng);
    let reasons = tr_99.guard_reasons;
    assert_eq!(
        act_99, FOLD,
        "Underpair 99 on Kh Tc 5s facing 42.8 BB flop jam must fold even vs overbet bluffer (reasons: {reasons:?})"
    );

    /* 2. High-VPIP / low-PFR loose-passive 3-bettor must NOT qualify as maniac and turns down 25 BB 3rd-pair jam */
    let mut low_pfr_station = OpponentTracker::new();
    for i in 0..14 {
        if i < 2 {
            low_pfr_station.record_action_street_detailed(RAISE_HALF_POT, 1, false, 1300, 550);
            low_pfr_station.record_action_street_detailed(RAISE_THIRD_POT, 2, false, 2250, 2900);
            low_pfr_station.record_action_street_detailed(ALL_IN, 3, false, 5116, 7400);
        } else {
            low_pfr_station.record_action_street_detailed(CALL_CHECK, 1, false, 300, 450);
            low_pfr_station.record_action_street_detailed(CALL_CHECK, 2, false, 400, 600);
        }
        low_pfr_station.end_hand();
    }
    let s_k9s = Spot::post("Kh 9h", "Qs 2d 9c Ad")
        .pot(5116, 12516)
        .stacks(200, 5116)
        .opp(Some(0))
        .subgame();
    let (act_k9s, _) = s_k9s.once(&low_pfr_station, &call_heavy, &LEGAL_SHOVE, &mut rng);
    assert_eq!(
        act_k9s, FOLD,
        "3rd-pair K9s on Q-2-9-A facing 25.6 BB turn shove from 14%-PFR 3-bettor must fold"
    );

    /* 3. Bloated flop raise-war (pot >= 22 BB, >= 18 BB behind) with bare one pair caps 4-bet raises/all-in */
    let neutral = OpponentTracker::new();
    let s_war = Spot::post("8h 4h", "5h 6c 8s")
        .pot(300, 2760)
        .stacks(100, 3990);
    let (war_counts, _) = s_war.sample(
        &neutral,
        &probs6([0.0, 0.25, 0.0, 0.20, 0.0, 0.55]),
        &LEGAL_FULL,
        40,
        &mut rng,
    );
    assert_eq!(
        raises(&war_counts),
        0,
        "Bloated flop raise war with bare one pair must cap 4-bet shoves (counts: {war_counts:?})"
    );
}

#[test]
fn test_clean_hu_flop_subgame_preserves_low_spr_cbet() {
    let neutral = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(20_261_213);
    let bet_heavy = probs6([0.0, 0.05, 0.15, 0.25, 0.35, 0.20]);

    let sg_flop = Spot::post("Ac Ks", "Qh 7d 2c")
        .pot(0, 1_200)
        .stacks(100, 900)
        .subgame();
    let (c_sg, r_sg) = sg_flop.sample(&neutral, &bet_heavy, &LEGAL_OPEN, 80, &mut rng);
    let sg_bets: usize = c_sg[RAISE_MIN as usize..].iter().sum();
    assert!(
        !r_sg.contains(GuardId::PostPotControlCap) && sg_bets >= 70,
        "Clean HU Flop SubgameSolver at low SPR must preserve c-bets (bets={sg_bets}/80, reasons={r_sg:?})"
    );

    let bp_flop = Spot::post("Ac Ks", "Qh 7d 2c")
        .pot(0, 1_200)
        .stacks(100, 900);
    let (c_bp, r_bp) = bp_flop.sample(&neutral, &bet_heavy, &LEGAL_OPEN, 80, &mut rng);
    assert!(
        r_bp.contains(GuardId::PostPotControlCap) && c_bp[CALL_CHECK as usize] >= 65,
        "Blueprint low-SPR air on dry Flop must keep PostPotControlCap active (counts={c_bp:?}, reasons={r_bp:?})"
    );

    let srp_pot_bet = [0.0, 0.20, 0.05, 0.05, 0.0, 0.70, 0.0, 0.0];
    let srp_air = Spot::post("6h 7d", "5h 2d Jh")
        .pot(0, 676)
        .stacks(150, 12_000)
        .subgame();
    let (c_srp, r_srp) = srp_air.sample(&neutral, &srp_pot_bet, &LEGAL_OPEN, 80, &mut rng);
    assert!(
        r_srp.contains(GuardId::PostPotControlCap)
            && c_srp[RAISE_HALF_POT as usize]
                + c_srp[RAISE_POT as usize]
                + c_srp[RAISE_OVERBET as usize]
                + c_srp[ALL_IN as usize]
                == 0,
        "SRP Flop pure rag air must cap >=HALF_POT/POT c-bets (counts={c_srp:?}, reasons={r_srp:?})"
    );
}

#[test]
fn test_flop_nut_flush_draw_semi_bluff_check_raise_boost() {
    let neutral = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(20_261_205);
    let call_heavy = probs6([0.05, 0.85, 0.05, 0.05, 0.0, 0.0]);
    let nfd = Spot::post("As 5s", "Ks 9s 4d")
        .pot(300, 900)
        .stacks(100, 9_500);
    assert!((22..=27).contains(&nfd.bucket));
    let (counts, reasons) = nfd.sample(&neutral, &call_heavy, &LEGAL_FULL, 80, &mut rng);
    let r_cnt = raises(&counts);
    assert!(
        reasons.contains(GuardId::FlopValueCheckRaise) && r_cnt >= 25,
        "Flop NFD facing <= 4 BB bet must boost semi-bluff check-raises (counts: {counts:?}, reasons: {reasons:?})"
    );

    let flop_sg_call = probs6([0.24, 0.72, 0.04, 0.0, 0.0, 0.0]);
    let sg_float = Spot::post("Jh Ts", "4d 6c 5d")
        .pot(1_040, 4_190)
        .stacks(200, 3_747)
        .subgame();
    let (c_sg_float, r_sg_float) =
        sg_float.sample(&neutral, &flop_sg_call, &LEGAL_FULL, 80, &mut rng);
    assert!(
        c_sg_float[CALL_CHECK as usize] >= 55
            && c_sg_float[RAISE_MIN as usize..].iter().sum::<usize>() == 0,
        "Clean HU Flop SubgameSolver with >=60% call vs <=25% pot odds must preserve call (counts={c_sg_float:?}, reasons={r_sg_float:?})"
    );

    let bp_float = Spot::post("Jh Ts", "4d 6c 5d")
        .pot(1_040, 4_190)
        .stacks(200, 3_747);
    let (c_bp_float, r_bp_float) =
        bp_float.sample(&neutral, &flop_sg_call, &LEGAL_FULL, 80, &mut rng);
    assert!(
        r_bp_float.contains(GuardId::PostAirGutshotGuard) && c_bp_float[FOLD as usize] == 80,
        "Blueprint air facing flop bet must still fold via PostAirGutshotGuard (counts={c_bp_float:?}, reasons={r_bp_float:?})"
    );

    let paired_sg_float = Spot::post("Jh Ts", "2h 6c 6d")
        .pot(1_040, 4_190)
        .stacks(200, 3_747)
        .subgame();
    let (c_paired, r_paired) =
        paired_sg_float.sample(&neutral, &flop_sg_call, &LEGAL_FULL, 80, &mut rng);
    assert!(
        r_paired.contains(GuardId::PostAirGutshotGuard) && c_paired[FOLD as usize] == 80,
        "Paired-board Flop SubgameSolver air must still fold via PostAirGutshotGuard (counts={c_paired:?}, reasons={r_paired:?})"
    );

    let flop_combo_shove = Spot::post("6s 7s", "8c 4s Js")
        .pot(7_230, 11_670)
        .stacks(100, 7_230)
        .opp(Some(0))
        .subgame();
    let (act_combo, tr_combo) = flop_combo_shove.once(
        &neutral,
        &probs6([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        &LEGAL_SHOVE,
        &mut rng,
    );
    assert!(
        act_combo != FOLD && !tr_combo.guard_reasons.contains(GuardId::ShoveDefenseFold),
        "Flop 12-out combo draw facing ~38% pot-odds shove must call (reasons={:?})",
        tr_combo.guard_reasons
    );

    /* Clean flop subgame OESD semi-bluff raise (>=50% non-all-in raise) is preserved */
    let oesd_raise_sg = probs6([0.10, 0.01, 0.77, 0.12, 0.0, 0.0]);
    let flop_oesd_sb = Spot::post("7c 8s", "6s Tc 5h")
        .pot(1_200, 2_000)
        .stacks(100, 9_600)
        .subgame();
    let (c_oesd_sg, r_oesd_sg) =
        flop_oesd_sb.sample(&neutral, &oesd_raise_sg, &LEGAL_FULL, 40, &mut rng);
    assert!(
        !r_oesd_sg.contains(GuardId::FlopDrawOddsFold)
            && !r_oesd_sg.contains(GuardId::PostPotControlCap)
            && raises(&c_oesd_sg) >= 30,
        "Clean flop subgame OESD semi-bluff raise must be preserved (counts={c_oesd_sg:?}, reasons={r_oesd_sg:?})"
    );

    /* Clean flop subgame overpair in large pot facing 1.5x overbet preserves jam */
    let op_jam_sg = probs6([0.0, 0.10, 0.0, 0.0, 0.01, 0.89]);
    let flop_aa_4bet = Spot::post("Ac Ad", "2h 4s Jh")
        .pot(2_520, 4_200)
        .stacks(100, 8_660)
        .subgame();
    let (c_aa, r_aa) = flop_aa_4bet.sample(&neutral, &op_jam_sg, &LEGAL_FULL, 40, &mut rng);
    assert!(
        !r_aa.contains(GuardId::PostPotControlCap) && c_aa[ALL_IN as usize] >= 30,
        "Clean flop subgame overpair in 4-bet pot must preserve jam (counts={c_aa:?}, reasons={r_aa:?})"
    );

    /* Weak top pair vs confirmed maniac must not force FlopValueCheckRaise */
    let mut maniac = OpponentTracker::new();
    for _ in 0..16 {
        maniac.record_action_street_detailed(RAISE_MIN, 1, false, 250, 150);
        maniac.record_action_street_detailed(RAISE_HALF_POT, 2, false, 400, 500);
        maniac.end_hand();
    }
    let weak_tp_maniac = Spot::post("Ac 6h", "5d Qh Ah")
        .pot(470, 1_970)
        .stacks(300, 9_865)
        .subgame();
    let (_, tr_wtp) = weak_tp_maniac.once(
        &maniac,
        &probs6([0.0, 0.78, 0.06, 0.15, 0.01, 0.0]),
        &LEGAL_FULL,
        &mut rng,
    );
    assert!(
        !tr_wtp.guard_reasons.contains(GuardId::FlopValueCheckRaise),
        "Weak top pair vs maniac must not force check-raise (reasons={:?})",
        tr_wtp.guard_reasons
    );

    /* FlopValueCheckRaise must not fire from SubgameSolver, IP (my_player == 0), or facing a flop 3-bet */
    let mut flop_3bet_hist = [lil_poker_mccfr::game::holdem::RoundHistory::new(); 4];
    flop_3bet_hist[1].push(RAISE_MIN);
    flop_3bet_hist[1].push(RAISE_THIRD_POT);
    let two_pair_base = Spot::post("8d 3d", "3h 8c Ts")
        .pot(800, 1_800)
        .stacks(100, 9_500);
    let pure_call = probs6([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    for (from_sg, my_player, hist_opt, label) in [
        (true, Some(1usize), None, "from_subgame"),
        (false, Some(0usize), None, "HU IP"),
        (false, Some(1usize), Some(&flop_3bet_hist), "flop 3-bet"),
    ] {
        let (_, tr) = neutral.select_action_traced(
            &lil_poker_mccfr::cfr::PolicyRequest {
                raw_probs: &pure_call,
                legal_actions: &LEGAL_FULL,
                bucket: two_pair_base.bucket,
                round: two_pair_base.round,
                to_call: two_pair_base.to_call,
                pot: two_pair_base.pot,
                hole: two_pair_base.hole_cards.as_ref(),
                board: Some(two_pair_base.board_cards.as_slice()),
                active_opponents: 1,
                table_bb: two_pair_base.table_bb,
                my_chips: two_pair_base.my_chips,
                from_subgame: from_sg,
                my_player,
                history: hist_opt,
                ..Default::default()
            },
            &mut rng,
        );
        assert!(
            !tr.guard_reasons.contains(GuardId::FlopValueCheckRaise),
            "FlopValueCheckRaise must not fire on {label} (reasons={:?})",
            tr.guard_reasons
        );
    }

    /* Paired 3-bet flop strong-overcard/Ace-high float at 19.9% pot odds with 97% subgame call
     * preserves CALL, while rag air (b <= 6) on the same paired 3-bet flop still folds. */
    let call_97 = probs6([0.01, 0.97, 0.0, 0.01, 0.01, 0.0]);
    let paired_3b_ace = Spot::post("6s Ad", "7d 3d 3c")
        .pot(1_188, 4_788)
        .stacks(200, 6_692)
        .subgame();
    let (act_p3b_a, tr_p3b_a) = paired_3b_ace.once(&neutral, &call_97, &LEGAL_FULL, &mut rng);
    assert_eq!(
        act_p3b_a, CALL_CHECK,
        "Paired 3-bet flop Ace-high float at 19.9% odds with 97% subgame call must preserve CALL (reasons={:?})",
        tr_p3b_a.guard_reasons
    );
    let paired_3b_rag = Spot::post("8s 2h", "7d 3d 3c")
        .pot(1_188, 4_788)
        .stacks(200, 6_692)
        .subgame();
    assert!(paired_3b_rag.bucket <= 6);
    let (act_p3b_r, tr_p3b_r) = paired_3b_rag.once(&neutral, &call_97, &LEGAL_FULL, &mut rng);
    assert!(
        act_p3b_r == FOLD
            && tr_p3b_r
                .guard_reasons
                .contains(GuardId::PostAirGutshotGuard),
        "Paired 3-bet flop rag air must still fold via PostAirGutshotGuard (act={act_p3b_r}, reasons={:?})",
        tr_p3b_r.guard_reasons
    );
}
