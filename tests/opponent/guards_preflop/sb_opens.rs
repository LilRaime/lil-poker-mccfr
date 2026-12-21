use super::{pf_bucket, raise_count};
use crate::opponent::{LEGAL_FULL, LEGAL_SHOVE, PROBS_CALL_HEAVY, Spot, probs6};
use lil_poker_mccfr::{
    cfr::{GuardId, OpponentTracker, ShortStackRequest},
    game::{
        config::{BIG_BLIND, HOLDEM_NUM_ACTIONS, SMALL_BLIND},
        holdem::{ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT},
    },
};
use rand::SeedableRng;
use rand::rngs::SmallRng;

#[test]
fn test_preflop_button_steal_requires_unraised_pot() {
    let raw_probs = probs6([0.98, 0.0, 0.02, 0.0, 0.0, 0.0]);
    let legal = [FOLD, CALL_CHECK, RAISE_MIN];
    let cases = [
        (
            SMALL_BLIND,
            BIG_BLIND + SMALL_BLIND,
            RAISE_MIN,
            "unraised steal",
        ),
        (
            BIG_BLIND,
            BIG_BLIND * 2,
            FOLD,
            "facing raise must not steal",
        ),
    ];
    let tracker = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(999);
    for (to_call, pot, expected, msg) in cases {
        let s = Spot::bucket_only(1, 14).pot(to_call, pot);
        assert_eq!(
            s.once(&tracker, &raw_probs, &legal, &mut rng).0,
            expected,
            "{msg}"
        );
    }
}

#[test]
fn test_deep_99_no_open_jam_and_sb_tier5_open_raise() {
    let jam_heavy = probs6([0.0, 0.05, 0.15, 0.10, 0.10, 0.60]);
    let limp_heavy = probs6([0.10, 0.70, 0.20, 0.0, 0.0, 0.0]);
    let mixed_half: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.55, 0.05, 0.10, 0.25, 0.0]);
    let fold_biased: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.65, 0.20, 0.15, 0.0, 0.0, 0.0]);
    let tracker = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(777);

    let s_99 = Spot::preflop("9c 9h")
        .active(5)
        .pot(300, 450)
        .stacks(300, 8938);
    let c_99 = s_99
        .sample(&tracker, &jam_heavy, &LEGAL_FULL, 50, &mut rng)
        .0;
    assert_eq!(
        c_99[ALL_IN as usize], 0,
        "99 at ~30 BB 6-max must never open-jam ALL_IN"
    );

    let ultra_nit = crate::opponent::make_ultra_nit();
    let s_a8o = Spot::preflop("As 8c").pot(100, 300).stacks(200, 5018);
    let raises = raise_count(
        &s_a8o
            .sample(&ultra_nit, &limp_heavy, &LEGAL_FULL, 100, &mut rng)
            .0,
    );
    assert!(
        raises >= 70,
        "A8o at 25 BB HU SB vs tight-passive BB should open-raise (got {raises}/100)"
    );
    /* Against a neutral opponent, converged v7_20b HU SB keeps balanced mixed limping */
    let neutral_limps = s_a8o
        .sample(&tracker, &limp_heavy, &LEGAL_FULL, 100, &mut rng)
        .0[CALL_CHECK as usize];
    assert!(
        neutral_limps >= 50,
        "Neutral HU SB A8o must preserve mixed limping (got {neutral_limps}/100)"
    );

    /* Tier 5 suited (Qd 8d) at 20 BB HU SB compacts oversized opens into RAISE_MIN */
    let open_heavy: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.05, 0.20, 0.35, 0.40, 0.0]);
    let s_qd8d = Spot::preflop("Qd 8d").pot(150, 450).stacks(300, 6000);
    let c_qd8d = s_qd8d
        .sample(&tracker, &open_heavy, &LEGAL_FULL, 100, &mut rng)
        .0;
    let min_raises = c_qd8d[RAISE_MIN as usize];
    let oversized = c_qd8d[RAISE_THIRD_POT as usize] + c_qd8d[RAISE_HALF_POT as usize];
    assert!(
        min_raises >= 85 && oversized == 0,
        "Qd8d at 20 BB HU SB must compact open into RAISE_MIN ({min_raises}/100, oversized={oversized})"
    );

    /* Suited Tier 7 (4c 2c) at 11 BB HU SB must delegate cleanly instead of auto-folding and open-raise */
    let ss_42c = ShortStackRequest {
        bucket: pf_bucket("4c 2c"),
        to_call: 200,
        pot: 600,
        table_bb: 400,
        my_chips: 4400,
        legal_actions: &LEGAL_FULL,
        ..Default::default()
    };
    assert!(
        tracker.select_short_stack_preflop_action(&ss_42c).is_none(),
        "Suited Tier 7 at 11 BB HU SB must not auto-fold in short-stack Nash table"
    );
    let s_42c = Spot::preflop("4c 2c").pot(200, 600).stacks(400, 4400);
    let open_42c = raise_count(
        &s_42c
            .sample(&tracker, &fold_biased, &LEGAL_FULL, 100, &mut rng)
            .0,
    );
    assert!(
        open_42c >= 65,
        "Suited 42s at 11 BB HU SB must open (got {open_42c}/100)"
    );

    /* Against tight-passive BB, HU SB Tier 6 suited/connected (9c 6c) eliminates passive limping */
    let s_96c = Spot::preflop("9c 6c").pot(50, 150).stacks(100, 6000);
    let open_96c = s_96c
        .sample(&ultra_nit, &limp_heavy, &LEGAL_FULL, 100, &mut rng)
        .0[RAISE_MIN as usize];
    assert!(
        open_96c >= 80,
        "HU SB 96s vs tight-passive BB must RAISE_MIN rather than limp ({open_96c}/100)"
    );
    let _ = mixed_half;
}

#[test]
fn test_preflop_hu_sb_mid_hands_open_raise_vs_hyper_aggressor() {
    let legal_sb = [FOLD, CALL_CHECK, RAISE_MIN, RAISE_THIRD_POT, ALL_IN];
    let open_mixed: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.20, 0.75, 0.0, 0.0, 0.0]);
    let limp_mixed: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.10, 0.70, 0.20, 0.0, 0.0, 0.0]);
    let mut hyper_agg = OpponentTracker::new();
    for i in 0..15 {
        hyper_agg.record_action(if i < 12 { RAISE_MIN } else { CALL_CHECK }, true);
        hyper_agg.end_hand();
    }
    let mut rng = SmallRng::seed_from_u64(7777);

    for cards in ["6h 6c", "Kd Jc"] {
        let s = Spot::preflop(cards).pot(50, 150).stacks(100, 3000);
        let raises = raise_count(&s.sample(&hyper_agg, &open_mixed, &legal_sb, 80, &mut rng).0);
        assert!(
            raises >= 50,
            "HU SB {cards} at 30 BB vs hyper-aggressor must preserve opens ({raises}/80)"
        );
    }

    /* Mid-VPIP (~48% VPIP / ~48% PFR / >50% raise) shove-bot is detected and stops forced Tier-6 HU SB steals at 100 BB */
    let mut shove_bot = OpponentTracker::new();
    for i in 0..50 {
        if i < 24 {
            shove_bot.record_action(RAISE_MIN, true);
            shove_bot.record_action_street(RAISE_HALF_POT, 2, false);
        } else {
            shove_bot.record_action(FOLD, false);
        }
        shove_bot.end_hand();
    }
    let shove_prof = shove_bot.tactical_profile();
    assert!(
        shove_prof.is_known_maniac
            && shove_prof.is_extreme_shove_bot
            && shove_prof.is_hyper_aggressor,
        "48% PFR / >50% raise shove-bot must trigger maniac/shove/hyper flags: {shove_prof:?}"
    );
    let act_t6_deep = Spot::preflop("9c 6c")
        .pot(50, 150)
        .stacks(100, 10_000)
        .once(&shove_bot, &limp_mixed, &legal_sb, &mut rng)
        .0;
    assert_eq!(
        act_t6_deep, FOLD,
        "Tier-6 SB steal must fold at 100 BB vs shove-bot"
    );
    let raises_66_deep = raise_count(
        &Spot::preflop("6h 6c")
            .pot(50, 150)
            .stacks(100, 10_000)
            .sample(&shove_bot, &open_mixed, &legal_sb, 80, &mut rng)
            .0,
    );
    assert!(
        raises_66_deep >= 50,
        "Tier-4 SB 66 must still open at 100 BB vs shove-bot ({raises_66_deep}/80)"
    );

    /* Balanced TAG/LAG (~30% VPIP / ~25% PFR / ~28% raise) must NOT trigger is_extreme_shove_bot */
    let mut tag_lag = OpponentTracker::new();
    for i in 0..40 {
        if i < 10 {
            tag_lag.record_action(RAISE_MIN, true);
            tag_lag.record_action_street(CALL_CHECK, 2, false);
        } else if i < 12 {
            tag_lag.record_action(CALL_CHECK, true);
            tag_lag.record_action_street(FOLD, 2, true);
        } else {
            tag_lag.record_action(FOLD, false);
        }
        tag_lag.end_hand();
    }
    assert!(
        !tag_lag.tactical_profile().is_extreme_shove_bot,
        "Balanced 30% VPIP / 25% PFR must not trigger is_extreme_shove_bot"
    );
}

#[test]
fn test_tight_bb_fold_to_steal_opens_sb_and_short_commit_no_flat() {
    let limp_heavy = probs6([0.0, 0.90, 0.10, 0.0, 0.0, 0.0]);
    let mut rng = SmallRng::seed_from_u64(20_261_125);

    /* 1. Aggressive postflop opponent who over-folds BB (<= 42% BB VPIP) must not trigger SB hyper-aggressor folds */
    let mut tracker = OpponentTracker::new();
    for i in 0..10 {
        let defends_bb = i < 3;
        tracker.record_preflop_positional(false, defends_bb, false);
        tracker.record_action_street(if defends_bb { CALL_CHECK } else { FOLD }, 1, true);
        tracker.record_action_street_detailed(RAISE_HALF_POT, 2, false, 750, 500);
        tracker.end_hand();
    }
    let s_98o = Spot::preflop("9s 8c").pot(100, 300).stacks(200, 6000);
    let raises = raise_count(
        &s_98o
            .sample(&tracker, &limp_heavy, &LEGAL_FULL, 80, &mut rng)
            .0,
    );
    assert!(
        raises >= 50,
        "SB 98o vs tight BB (30% VPIP) must open-raise (got {raises}/80)"
    );

    /* 2. Short-stack (~19 BB) K7s facing 10 BB 3-bet (55% of remaining stack) must fold instead of dead-money flat-calling */
    let s_k7s = Spot::preflop("Ks 7s").pot(3000, 4500).stacks(300, 5380);
    let act_k7s = s_k7s
        .once(
            &OpponentTracker::new(),
            &PROBS_CALL_HEAVY,
            &LEGAL_SHOVE,
            &mut rng,
        )
        .0;
    assert_ne!(
        act_k7s, CALL_CHECK,
        "Short-stack K7s facing 55%-stack 3-bet must never flat-call"
    );

    /* 3. Hyper-aggressive preflop opener who is passive postflop keeps Tier-6 HU SB opens */
    let mut loose_pf_passive_post = OpponentTracker::new();
    for i in 0..16 {
        loose_pf_passive_post.record_action_street_detailed(
            if i < 10 { RAISE_MIN } else { CALL_CHECK },
            1,
            false,
            250,
            150,
        );
        loose_pf_passive_post.record_preflop_positional(true, true, i < 10);
        loose_pf_passive_post.record_preflop_positional(false, true, false);
        loose_pf_passive_post.record_action_street(
            if i < 2 {
                RAISE_MIN
            } else if i < 6 {
                FOLD
            } else {
                CALL_CHECK
            },
            2,
            (2..6).contains(&i),
        );
        loose_pf_passive_post.end_hand();
    }
    let raises_t6 = raise_count(
        &Spot::preflop("9s 8c")
            .pot(50, 150)
            .stacks(100, 9000)
            .sample(
                &loose_pf_passive_post,
                &limp_heavy,
                &LEGAL_FULL,
                80,
                &mut rng,
            )
            .0,
    );
    assert!(
        raises_t6 >= 45,
        "HU SB Tier-6 vs passive-postflop hyper-aggressor must keep opening ({raises_t6}/80)"
    );
}

#[test]
fn test_multiway_seat_position_preflop_discipline() {
    let tracker = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(424_201);
    let open_heavy: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.15, 0.85, 0.0, 0.0, 0.0]);
    let base = Spot::preflop("Qs Ts")
        .active(5)
        .pot(BIG_BLIND, BIG_BLIND + SMALL_BLIND)
        .stacks(BIG_BLIND, 10_000);

    /* Tier-4 QTs in UTG (seat 0 -> max tier 3) must tighten/fold vs BTN (seat 3 -> max tier 6) */
    assert_eq!(
        base.clone()
            .seat(0)
            .once(&tracker, &open_heavy, &LEGAL_FULL, &mut rng)
            .0,
        FOLD
    );
    assert_eq!(
        base.seat(3)
            .once(&tracker, &open_heavy, &LEGAL_FULL, &mut rng)
            .0,
        RAISE_MIN
    );
}

#[test]
fn test_aggressive_hu_solver_sb_tier6_opens_and_bb_mid_pair_3bets() {
    /* 1. Balanced aggressive HU solver (~49% VPIP / ~43% PFR / ~17% call_ratio, low overbet rate)
     * must NOT trigger is_extreme_shove_bot and must still open Tier-6 SB hands. */
    let mut agg_hu = OpponentTracker::new();
    for i in 0..48 {
        if i < 21 {
            agg_hu.record_action_street_detailed(RAISE_MIN, 1, false, 250, 150);
            agg_hu.record_action_street_detailed(RAISE_HALF_POT, 2, false, 350, 500);
        } else if i < 24 {
            agg_hu.record_action_street_detailed(CALL_CHECK, 1, true, 150, 250);
            agg_hu.record_action_street_detailed(CALL_CHECK, 2, false, 0, 500);
        } else {
            agg_hu.record_action_street_detailed(FOLD, 1, true, 0, 250);
            agg_hu.record_action_street_detailed(CALL_CHECK, 1, false, 0, 250);
        }
        agg_hu.end_hand();
    }
    let prof = agg_hu.tactical_profile();
    assert!(
        !prof.is_extreme_shove_bot && agg_hu.call_ratio() >= 0.08,
        "Aggressive HU solver with normal calls/checks must not trigger is_extreme_shove_bot: {prof:?}"
    );

    let mut rng = SmallRng::seed_from_u64(20_261_203);
    let open_heavy_t6: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.20, 0.70, 0.05, 0.0, 0.0]);
    for hand in ["Ks 4s", "Qh 5h", "Ad 3s"] {
        let raises = raise_count(
            &Spot::preflop(hand)
                .pot(50, 150)
                .stacks(100, 9_000)
                .sample(&agg_hu, &open_heavy_t6, &LEGAL_FULL, 60, &mut rng)
                .0,
        );
        assert!(
            raises >= 40,
            "HU SB Tier-6 {hand} vs non-shove aggressor must preserve opens ({raises}/60)"
        );
    }

    /* 2. Shove-bot taking free checks (call_ratio >= 0.08) and shoving ALL_IN must still trigger is_extreme_shove_bot */
    let mut shove_checker = OpponentTracker::new();
    for i in 0..12 {
        if i < 6 {
            shove_checker.record_action_street_detailed(ALL_IN, 1, false, 9_950, 150);
        } else {
            shove_checker.record_action_street_detailed(CALL_CHECK, 1, false, 0, 200);
            shove_checker.record_action_street_detailed(FOLD, 2, true, 0, 500);
        }
        shove_checker.end_hand();
    }
    assert!(
        shove_checker.call_ratio() >= 0.08 && shove_checker.tactical_profile().is_extreme_shove_bot,
        "ALL_IN shove-bot with free checks must still trigger is_extreme_shove_bot"
    );

    /* 3. HU BB mid pair (88) facing a 2 BB min-open must preserve blueprint 3-bet */
    let neutral = OpponentTracker::new();
    let three_bet_probs: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.05, 0.90, 0.05, 0.0, 0.0]);
    let counts_88 = Spot::preflop("8h 8s")
        .pot(200, 600)
        .stacks(200, 6_280)
        .sample(&neutral, &three_bet_probs, &LEGAL_FULL, 40, &mut rng)
        .0;
    assert!(
        counts_88[RAISE_MIN as usize] >= 30,
        "HU BB 88 facing 2 BB min-open must preserve 3-bet (counts: {counts_88:?})"
    );
}

#[test]
fn test_soft_passive_bb_tier7_steals_and_polarized_bb_3bet() {
    let mut rng = SmallRng::seed_from_u64(20_261_206);

    /* 1. Soft passive BB (bb_vpip=50%, low PFR) opens Tier-7 SB Kd 3c, unlike active TAG/MANIAC */
    let mut soft_bb = OpponentTracker::new();
    for i in 0..8 {
        if i < 6 {
            soft_bb.record_action_street_detailed(CALL_CHECK, 1, false, 50, 150);
            soft_bb.record_preflop_positional(true, true, i < 2);
        } else {
            soft_bb.record_action_street_detailed(FOLD, 1, false, 0, 150);
            soft_bb.record_preflop_positional(true, false, false);
        }
        soft_bb.end_hand();
        if i < 4 {
            soft_bb.record_action_street_detailed(CALL_CHECK, 1, true, 150, 350);
            soft_bb.record_preflop_positional(false, true, false);
        } else {
            soft_bb.record_action_street_detailed(FOLD, 1, true, 0, 350);
            soft_bb.record_preflop_positional(false, false, false);
        }
        soft_bb.end_hand();
    }
    let prof = soft_bb.tactical_profile();
    assert!(
        prof.is_soft_passive_bb && !prof.is_tight_passive_bb,
        "Expected is_soft_passive_bb=true, got {prof:?}"
    );
    let fold_heavy_sb: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.85, 0.10, 0.05, 0.0, 0.0, 0.0]);
    let steals_k3o = raise_count(
        &Spot::preflop("Kd 3c")
            .pot(50, 150)
            .stacks(100, 9_500)
            .sample(&soft_bb, &fold_heavy_sb, &LEGAL_FULL, 60, &mut rng)
            .0,
    );
    assert!(
        steals_k3o >= 30,
        "Soft passive BB must open Tier-7 SB steals (got {steals_k3o}/60)"
    );

    let mut active_tag = OpponentTracker::new();
    for i in 0..16 {
        if i % 2 == 0 {
            active_tag.record_action_street_detailed(RAISE_MIN, 1, false, 250, 150);
            active_tag.record_preflop_positional(true, true, true);
        } else {
            active_tag.record_action_street_detailed(RAISE_MIN, 1, true, 750, 350);
            active_tag.record_preflop_positional(false, true, true);
        }
        active_tag.end_hand();
    }
    assert!(
        !active_tag.tactical_profile().is_soft_passive_bb,
        "Active BB 3-bettor must not trigger is_soft_passive_bb"
    );

    /* 2. HU BB polarized wheel-Ace 3-bet against wide (~68%) SB opener */
    let mut wide_sb = OpponentTracker::new();
    for i in 0..10 {
        let opens = i < 7;
        wide_sb.record_action_street_detailed(
            if opens { RAISE_MIN } else { FOLD },
            1,
            false,
            if opens { 250 } else { 0 },
            150,
        );
        wide_sb.record_preflop_positional(true, opens, opens);
        wide_sb.end_hand();
    }
    let flat_heavy_bb: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.05, 0.85, 0.05, 0.05, 0.0, 0.0]);
    let counts_a4s = Spot::preflop("As 4s")
        .pot(150, 350)
        .stacks(100, 9_500)
        .sample(&wide_sb, &flat_heavy_bb, &LEGAL_FULL, 80, &mut rng)
        .0;
    let three_bets_a4s = raise_count(&counts_a4s);
    assert!(
        three_bets_a4s >= 30,
        "HU BB As 4s vs wide SB opener must 3-bet frequently (counts: {counts_a4s:?})"
    );

    /* 3. Balanced ~45% PFR opponent does not trigger PfButtonSteal BB over-3-bet or weak SB fold override */
    let mut balanced = OpponentTracker::new();
    for i in 0..20 {
        let opens = i < 9;
        balanced.record_action_street_detailed(
            if opens { RAISE_MIN } else { FOLD },
            1,
            false,
            if opens { 250 } else { 0 },
            150,
        );
        balanced.record_preflop_positional(true, opens, opens);
        balanced.end_hand();
    }
    assert!(balanced.sb_pfr_ratio() < 0.65);
    let (_, tr_bb_bal) = Spot::preflop("As Js")
        .pot(150, 350)
        .stacks(100, 9_500)
        .once(&balanced, &flat_heavy_bb, &LEGAL_FULL, &mut rng);
    assert!(
        !tr_bb_bal.guard_reasons.contains(GuardId::PfButtonSteal),
        "Balanced 45%-PFR SB must not trigger PfButtonSteal BB linear 3-bet (reasons={:?})",
        tr_bb_bal.guard_reasons
    );
    let sb_fold_heavy = probs6([0.85, 0.05, 0.10, 0.0, 0.0, 0.0]);
    let (c_sb_bal, _) = Spot::preflop("9c 6c")
        .pot(50, 150)
        .stacks(100, 9_500)
        .sample(&balanced, &sb_fold_heavy, &LEGAL_FULL, 80, &mut rng);
    assert!(
        c_sb_bal[FOLD as usize] >= 55,
        "Weak Tier-6 SB fold-heavy blueprint vs balanced opp must not be force-raised (counts={c_sb_bal:?})"
    );
}
