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
use rand::{SeedableRng, rngs::SmallRng};

use crate::opponent::{
    LEGAL_FULL, LEGAL_OPEN, PROBS_OPEN_JAM, PROBS_RERAISE_HEAVY, Spot, make_overbet_bluffer, probs6,
};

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
}

#[test]
fn test_subgame_river_dead_stack_check_and_station_air_caps() {
    let river_95_jam: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.05, 0.0, 0.0, 0.0, 0.95]);
    let neutral = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(20_261_206);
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

    /* 11. Clean unpaired river subgame pure-rag balanced 75%/100% pot bluff is preserved */
    let clean_rag_bluff = Spot::post("5h 3h", "Kd 8c 4s 2d 9s")
        .pot(0, 1_400)
        .stacks(100, 8_600)
        .subgame();
    let balanced_bluff: [f64; HOLDEM_NUM_ACTIONS] = [0.0, 0.10, 0.0, 0.0, 0.45, 0.45, 0.0, 0.0];
    let (c_rag, r_rag) =
        clean_rag_bluff.sample(&neutral, &balanced_bluff, &LEGAL_OPEN, 80, &mut rng);
    assert!(
        !r_rag.contains(GuardId::PostRiverBluffCap)
            && c_rag[RAISE_HALF_POT as usize] + c_rag[RAISE_POT as usize] >= 60,
        "Clean unpaired river subgame pure-rag balanced bluff must be preserved (counts={c_rag:?}, reasons={r_rag:?})"
    );

    /* 12. Clean river Overpair value-raise vs small block bet unlocks from PostSubgameReraiseCap */
    let clean_river_op = Spot::post("As Ah", "Kd 8c 4s 2d 9s")
        .pot(600, 2_800)
        .stacks(100, 8_000)
        .subgame();
    let op_raise_mix: [f64; HOLDEM_NUM_ACTIONS] = [0.0, 0.15, 0.0, 0.25, 0.35, 0.25, 0.0, 0.0];
    let (c_op, r_op) = clean_river_op.sample(&neutral, &op_raise_mix, &LEGAL_FULL, 80, &mut rng);
    let op_raises: usize = c_op[RAISE_MIN as usize..].iter().sum();
    assert!(
        !r_op.contains(GuardId::PostSubgameReraiseCap) && op_raises >= 50,
        "Clean river Overpair facing small block bet must unlock value-raises (counts={c_op:?}, reasons={r_op:?})"
    );

    /* 13. High-conviction clean-river subgame K-high bluff preserves RAISE_MIN..=RAISE_POT */
    let clean_k_high_bluff = Spot::post("Jd Kh", "Ts 2s 3h Ac 7d")
        .pot(0, 11_340)
        .stacks(600, 17_309)
        .subgame();
    assert_eq!(clean_k_high_bluff.bucket, 8);
    let high_conv_bluff: [f64; HOLDEM_NUM_ACTIONS] = [0.0, 0.05, 0.23, 0.34, 0.35, 0.02, 0.01, 0.0];
    let (c_kh, r_kh) =
        clean_k_high_bluff.sample(&neutral, &high_conv_bluff, &LEGAL_OPEN, 80, &mut rng);
    let kh_bets = c_kh[RAISE_MIN as usize]
        + c_kh[RAISE_THIRD_POT as usize]
        + c_kh[RAISE_HALF_POT as usize]
        + c_kh[RAISE_POT as usize];
    assert!(
        kh_bets >= 65 && c_kh[CALL_CHECK as usize] <= 15,
        "High-conviction clean river K-high subgame bluff must be preserved (counts={c_kh:?}, reasons={r_kh:?})"
    );

    /* 14. Subgame river two-pair on 4-straight board downsizes to compact bet without leaking check mass */
    let two_pair_4st = Spot::post("5s 8s", "Ac 4d 5d 2c 8h")
        .pot(0, 800)
        .stacks(100, 17_337)
        .subgame();
    assert_eq!(two_pair_4st.bucket, 57);
    let overbet_val: [f64; HOLDEM_NUM_ACTIONS] = [0.0, 0.03, 0.02, 0.03, 0.04, 0.05, 0.55, 0.28];
    let (c_tp4, r_tp4) = two_pair_4st.sample(&neutral, &overbet_val, &LEGAL_OPEN, 80, &mut rng);
    assert!(
        r_tp4.contains(GuardId::PostRiverBluffCap)
            && c_tp4[RAISE_THIRD_POT as usize] >= 65
            && c_tp4[CALL_CHECK as usize] <= 10,
        "Subgame river two-pair on 4-straight board must downsize into compact value bet without leaking check mass (counts={c_tp4:?}, reasons={r_tp4:?})"
    );

    /* 15. Paired 3-flush river weak-kicker trips (b=65) with 96% subgame check must NOT trigger PostNutValueFloor */
    let paired_3f_weak_trips = Spot::post("Qh 2s", "Qs 6c Kc Qc As")
        .pot(0, 7_200)
        .stacks(100, 8_000)
        .subgame();
    assert_eq!(paired_3f_weak_trips.bucket, 65);
    let check_96: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.96, 0.0, 0.0, 0.0, 0.04]);
    let (act_wt_r, tr_wt_r) = paired_3f_weak_trips.once(&neutral, &check_96, &LEGAL_OPEN, &mut rng);
    assert!(
        act_wt_r == CALL_CHECK && !tr_wt_r.guard_reasons.contains(GuardId::PostNutValueFloor),
        "Paired 3-flush river weak-kicker trips with 96% subgame check must not trigger PostNutValueFloor (act={act_wt_r}, reasons={:?})",
        tr_wt_r.guard_reasons
    );

    /* 16. Micro-SPR (SPR <= 0.25) paired river subgame 95% all-in jam must NOT be capped to check */
    let micro_spr_river = Spot::post("6d 6h", "3d Jh 9h 3s Qc")
        .pot(0, 11_390)
        .stacks(150, 1_232)
        .subgame();
    let jam_95: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.05, 0.0, 0.0, 0.0, 0.95]);
    let (c_mspr, r_mspr) = micro_spr_river.sample(&neutral, &jam_95, &LEGAL_OPEN, 40, &mut rng);
    assert!(
        c_mspr[ALL_IN as usize] >= 35
            && !r_mspr.contains(GuardId::PostRiverBluffCap)
            && !r_mspr.contains(GuardId::PostPotControlCap),
        "Micro-SPR paired river subgame 95% jam must not be forced to check (counts={c_mspr:?}, reasons={r_mspr:?})"
    );

    /* 17. Low-SPR 3-flush + paired river counterfeited top pair (b=39) caps >= RAISE_THIRD_POT */
    let paired_flush_thin_tp = Spot::post("Ad 7d", "7c Ah 6c 9c 9d")
        .pot(0, 6_300)
        .stacks(200, 6_060)
        .subgame();
    assert_eq!(paired_flush_thin_tp.bucket, 39);
    let bet_third_92: [f64; HOLDEM_NUM_ACTIONS] = probs6([0.0, 0.05, 0.0, 0.92, 0.03, 0.0]);
    let (c_pft, r_pft) =
        paired_flush_thin_tp.sample(&neutral, &bet_third_92, &LEGAL_OPEN, 40, &mut rng);
    assert!(
        r_pft.contains(GuardId::PostRiverBluffCap)
            && c_pft[RAISE_THIRD_POT as usize] == 0
            && c_pft[RAISE_HALF_POT as usize] == 0
            && c_pft[RAISE_POT as usize] == 0
            && c_pft[ALL_IN as usize] == 0
            && c_pft[CALL_CHECK as usize] + c_pft[RAISE_MIN as usize] == 40,
        "Low-SPR 3-flush paired river counterfeited top pair must cap >= RAISE_THIRD_POT (counts={c_pft:?}, reasons={r_pft:?})"
    );
}
