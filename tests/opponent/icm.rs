use lil_poker_mccfr::{
    cfr::{
        BubbleFactorRequest, OpponentTracker, ShortStackRequest,
        abstraction::preflop_bucket_from_name, compute_bubble_factor, compute_icm_equities,
        icm_adjusted_pot_odds, parse_icm_payouts,
    },
    game::config::{ALL_IN, CALL_CHECK, FOLD},
};

#[test]
fn test_malmuth_harville_icm_and_bubble_factor() {
    /* 1. Equal stacks -> equal equity, normalized to 1.0 */
    let eq_equal = compute_icm_equities(&[1000.0, 1000.0, 1000.0], &[0.5, 0.3, 0.2]);
    let eq_sum: f64 = eq_equal.iter().sum();
    assert!(
        (eq_sum - 1.0).abs() < 1e-9,
        "ICM sum must be 1.0, got {eq_sum}"
    );
    for &e in &eq_equal {
        assert!(
            (e - (1.0 / 3.0)).abs() < 1e-9,
            "Equal stacks -> ~1/3 equity, got {e}"
        );
    }

    /* 2. Concavity (diminishing marginal chip value): big stack equity < chip share */
    let eq_asym = compute_icm_equities(&[6000.0, 2000.0, 2000.0], &[0.5, 0.3, 0.2]);
    assert!(
        eq_asym[0] < 0.60 && eq_asym[1] > 0.20 && eq_asym[2] > 0.20,
        "Big stack ICM ({:.3}) must be < 0.60 chip share and shorts ({:.3}) > 0.20",
        eq_asym[0],
        eq_asym[1]
    );

    /* 3. Bubble Factor invariants: 1.0 for HU / winner-take-all, > 1.25 on 4p/3-paid bubble */
    let bf_hu = compute_bubble_factor(&BubbleFactorRequest {
        hero_idx: 0,
        opp_idx: 1,
        stacks: &[3000.0, 3000.0],
        payouts: &[0.65, 0.35],
        pot_chips: 300.0,
        risk_chips: 1500.0,
    });
    assert!(
        (bf_hu - 1.0).abs() < 1e-9,
        "HU bubble factor must be 1.0, got {bf_hu}"
    );

    let bf_wta = compute_bubble_factor(&BubbleFactorRequest {
        hero_idx: 0,
        opp_idx: 1,
        stacks: &[2500.0, 2500.0, 2500.0, 500.0],
        payouts: &[1.0],
        pot_chips: 300.0,
        risk_chips: 2000.0,
    });
    assert!(
        (bf_wta - 1.0).abs() < 1e-9,
        "Winner-take-all BF must be 1.0, got {bf_wta}"
    );

    let bf_bubble = compute_bubble_factor(&BubbleFactorRequest {
        hero_idx: 0,
        opp_idx: 1,
        stacks: &[2500.0, 2500.0, 2500.0, 400.0],
        payouts: &[0.5, 0.3, 0.2],
        pot_chips: 300.0,
        risk_chips: 2000.0,
    });
    assert!(
        bf_bubble > 1.25,
        "4-player 3-paid stone bubble must produce BF > 1.25, got {bf_bubble:.3}"
    );

    /* 4. ICM-adjusted pot odds strictly increase required equity for BF > 1 */
    let raw_odds = 0.35;
    assert!((icm_adjusted_pot_odds(raw_odds, 1.0) - raw_odds).abs() < 1e-9);
    assert!(icm_adjusted_pot_odds(raw_odds, 1.5) > raw_odds);

    /* 5. Short-stack Nash engine tightens borderline call under high ICM bubble pressure */
    let tracker = OpponentTracker::new();
    let a9o = preflop_bucket_from_name("A9o").expect("A9o bucket exists");
    let legal = [FOLD, CALL_CHECK, ALL_IN];
    let base_short = ShortStackRequest {
        bucket: a9o,
        to_call: 850,
        pot: 1050,
        active_opponents: 1,
        seat_position: Some(5),
        table_bb: 100,
        my_chips: 900,
        opp_chips: Some(900),
        legal_actions: &legal,
        icm_bubble_factor: None,
    };
    let (act_chip_ev, _) = tracker
        .select_short_stack_preflop_action(&base_short)
        .expect("9 BB A9o triggers short-stack Nash engine");
    assert_eq!(act_chip_ev, CALL_CHECK, "9 BB A9o calls shove under ChipEV");

    let (act_icm, _) = tracker
        .select_short_stack_preflop_action(&ShortStackRequest {
            icm_bubble_factor: Some(2.2),
            ..base_short
        })
        .expect("9 BB A9o under ICM resolves via short-stack engine");
    assert_eq!(
        act_icm, FOLD,
        "High ICM bubble factor (2.2) tightens 9 BB A9o call into fold"
    );

    /* 6. Payout string parser */
    let parsed = parse_icm_payouts("50, 30, 20").expect("valid payout string parses");
    assert!((parsed[0] - 0.5).abs() < 1e-9 && (parsed[1] - 0.3).abs() < 1e-9);
    for invalid in ["", "0,0", "-1,2", "abc"] {
        assert!(parse_icm_payouts(invalid).is_err(), "'{invalid}' must fail");
    }
}
