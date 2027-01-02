use std::collections::HashMap;

use lil_poker_mccfr::{
    cfr::{
        DecisionMaker, DecisionSource, DecisionTrace, GuardId, OpponentTracker,
        StrategyLookupIndex, SubgameContext, SubgameSolver,
        abstraction::{nash_open_push_max_bb, postflop_equity_bucket, preflop_bucket},
    },
    game::{
        config::{HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_THIRD_POT},
        holdem::{ALL_IN, CALL_CHECK, Card, FOLD, NUM_ROUNDS, RAISE_MIN, RoundHistory},
    },
    live::{
        ActionTranslationBlend, LiveDecisionRequest, LiveSnapshot, apply_live_commit_guards,
        decide_action, decide_action_traced, decide_action_traced_with_rng, derive_legal_actions,
        parse_live_state,
    },
};
use rand::{SeedableRng, rngs::SmallRng};
use serde_json::json;

use super::{board, hole};

fn legal_list(acts: &[&str]) -> Vec<String> {
    acts.iter().map(|s| (*s).to_string()).collect()
}

fn base_req<'a>(
    hole: [Card; 2],
    board: &'a [Card],
    legal: &'a [String],
    pot: i32,
    to_call: i32,
) -> LiveDecisionRequest<'a> {
    LiveDecisionRequest {
        hole,
        board,
        legal,
        pot,
        to_call,
        history: [RoundHistory::new(); NUM_ROUNDS],
        ..Default::default()
    }
}

fn p1_req<'a>(
    base: LiveDecisionRequest<'a>,
    contrib: [i32; 2],
    state: (i32, i32, u8, i32),
) -> LiveDecisionRequest<'a> {
    LiveDecisionRequest {
        my_player: 1,
        contributions: contrib,
        big_blind: state.0,
        my_chips: state.1,
        raises_this_round: state.2,
        current_bet: state.3,
        ..base
    }
}

fn empty_decide(req: &LiveDecisionRequest<'_>, tracker: &OpponentTracker) -> (String, i32) {
    let strategy_map: HashMap<String, Vec<f64>> = HashMap::new();
    decide_action(req, &strategy_map, tracker, None)
}

fn trace_empty(
    req: &LiveDecisionRequest<'_>,
    tracker: &OpponentTracker,
) -> (String, i32, DecisionTrace) {
    let strategy_map: HashMap<String, Vec<f64>> = HashMap::new();
    decide_action_traced(req, &strategy_map, tracker, None)
}

#[test]
fn test_live_decide_action_with_real_contributions() {
    let (h, b) = (hole("As Ks"), board("Qs Jh Td"));
    let tracker = OpponentTracker::new();
    let strategy_map: HashMap<String, Vec<f64>> = HashMap::new();
    let index = StrategyLookupIndex::new();
    let solver = SubgameSolver::new(50);
    let mut ctx = SubgameContext::new();

    let legal_chk = legal_list(&["fold", "check", "bet", "allin"]);
    let mut r1 = base_req(h, &b, &legal_chk, 200, 0);
    r1.subgame_search = true;
    r1.contributions = [100, 100];
    r1.strategy_index = Some(&index);
    r1.solver = Some(&solver);
    let (act1, amt1) = decide_action(&r1, &strategy_map, &tracker, Some(&mut ctx));
    assert!(!act1.is_empty() && act1 != "fold" && amt1 >= 0);

    let legal_raise = legal_list(&["fold", "call", "raise", "allin"]);
    let mut r2 = p1_req(
        base_req(h, &b, &legal_raise, 350, 150),
        [250, 100],
        (100, 10_000, 1, 150),
    );
    r2.subgame_search = true;
    r2.strategy_index = Some(&index);
    r2.solver = Some(&solver);
    let (act2, amt2) = decide_action(&r2, &strategy_map, &tracker, Some(&mut ctx));
    assert!(!act2.is_empty() && act2 != "fold" && amt2 >= 0);

    let mut rng = SmallRng::seed_from_u64(42);
    let mut r_srp = p1_req(
        base_req(h, &b, &legal_chk, 450, 0),
        [225, 225],
        (100, 10_000, 0, 0),
    );
    r_srp.subgame_search = true;
    r_srp.strategy_index = Some(&index);
    r_srp.solver = Some(&solver);
    let (_, _, tr_srp) =
        decide_action_traced_with_rng(&r_srp, &strategy_map, &tracker, Some(&mut ctx), &mut rng);
    assert!(
        tr_srp.used_subgame,
        "4.5 BB SRP flop pot must trigger Flop SubgameSolver"
    );
    assert_eq!(tr_srp.source, DecisionSource::Subgame);
    assert_eq!(tr_srp.decision_maker_str(), "subgame");

    let mut r_limp = p1_req(
        base_req(h, &b, &legal_chk, 300, 0),
        [150, 150],
        (100, 10_000, 0, 0),
    );
    r_limp.subgame_search = true;
    r_limp.strategy_index = Some(&index);
    r_limp.solver = Some(&solver);
    let (_, _, tr_limp) =
        decide_action_traced_with_rng(&r_limp, &strategy_map, &tracker, Some(&mut ctx), &mut rng);
    assert!(
        !tr_limp.used_subgame,
        "3 BB limped flop pot (< 4 BB) must stay on blueprint/fallback"
    );
}

#[test]
fn test_bot_value_bets_straight_in_live_game() {
    let b = board("Qd Tc Js 9d");
    let legal = derive_legal_actions(0, 9600);
    let tracker = OpponentTracker::new();
    let solver = SubgameSolver::new(400);
    let mut ctx = SubgameContext::new();
    let empty_map: HashMap<String, [f64; HOLDEM_NUM_ACTIONS]> = HashMap::new();
    let index = StrategyLookupIndex::new();
    let num_trials = 30usize;
    let mut rng = SmallRng::seed_from_u64(42);

    /* 1. Nut straight (Ks 8d on Qd Tc Js 9d) value-bets predominantly (>= 50%) */
    let nut_req = LiveDecisionRequest {
        subgame_search: true,
        strategy_index: Some(&index),
        solver: Some(&solver),
        ..p1_req(
            base_req(hole("Ks 8d"), &b, &legal, 200, 0),
            [100, 100],
            (100, 10_000, 0, 0),
        )
    };
    let mut nut_raises = 0usize;
    for _ in 0..num_trials {
        let (action, amount, _) =
            decide_action_traced_with_rng(&nut_req, &empty_map, &tracker, Some(&mut ctx), &mut rng);
        assert_ne!(action, "fold", "Nut straight must never fold");
        if action == "raise" {
            nut_raises += 1;
            assert!(amount >= 100, "Raise amount must be at least min_raise");
        } else if action == "all_in" || action == "allin" {
            nut_raises += 1;
        }
    }
    let nut_rate = nut_raises as f64 / num_trials as f64;
    let nut_pct = nut_rate * 100.0;
    assert!(
        nut_rate >= 0.50,
        "Nut straight value bet >= 50%, got {nut_pct:.1}% ({nut_raises}/{num_trials})"
    );

    /* 2. Dominated bottom-end 4-straight OOP (Ts 8d on Qd Tc Js 9d) never folds and mixes bets (>= 10%) */
    ctx.reset_hand();
    let dom_req = LiveDecisionRequest {
        hole: hole("Ts 8d"),
        ..nut_req
    };
    let mut dom_raises = 0usize;
    for _ in 0..num_trials {
        let (action, amount, _) =
            decide_action_traced_with_rng(&dom_req, &empty_map, &tracker, Some(&mut ctx), &mut rng);
        assert_ne!(
            action, "fold",
            "Dominated straight must never fold free check"
        );
        if action == "raise" {
            dom_raises += 1;
            assert!(amount >= 100, "Raise amount must be at least min_raise");
        } else if action == "all_in" || action == "allin" {
            dom_raises += 1;
        }
    }
    let dom_rate = dom_raises as f64 / num_trials as f64;
    let dom_pct = dom_rate * 100.0;
    assert!(
        dom_rate >= 0.10,
        "Non-nut 4-straight OOP should mix value bets >= 10%, got {dom_pct:.1}% ({dom_raises}/{num_trials})"
    );
}

#[test]
fn test_short_stack_bb_check_and_min_raise_defense() {
    let tracker = OpponentTracker::new();
    let legal_bb = legal_list(&["fold", "check", "raise", "allin"]);
    let legal_pf = legal_list(&["fold", "call", "raise", "allin"]);

    let mut r1 = p1_req(
        base_req(hole("9h 6h"), &[], &legal_bb, 400, 0),
        [200, 200],
        (200, 2200, 0, 0),
    );
    r1.subgame_search = true;
    assert_eq!(
        empty_decide(&r1, &tracker).0,
        "check",
        "9h6h BB limp must check"
    );

    let mut r2 = p1_req(
        base_req(hole("Ah 4c"), &[], &legal_pf, 600, 200),
        [200, 400],
        (200, 1950, 0, 0),
    );
    r2.subgame_search = true;
    assert_eq!(
        empty_decide(&r2, &tracker).0,
        "call",
        "A4o at 10 BB facing 2x should flat-call"
    );
}

#[test]
fn test_6max_small_pair_folds_8x_open_and_flop_shove() {
    let tracker = OpponentTracker::new();
    let hole_66 = hole("6h 6d");
    let legal_pf = legal_list(&["fold", "call", "raise", "allin"]);
    let legal_shove = legal_list(&["fold", "call", "allin"]);

    let mut r1 = p1_req(
        base_req(hole_66, &[], &legal_pf, 3800, 3200),
        [200, 3200],
        (400, 12000, 1, 3200),
    );
    r1.active_opponents = 2;
    assert_eq!(
        trace_empty(&r1, &tracker).0,
        "fold",
        "66 must fold vs 8x open"
    );

    let board_j82 = board("Jc 8s 2d");
    let r2 = p1_req(
        base_req(hole_66, &board_j82, &legal_shove, 15200, 8000),
        [3200, 3200],
        (400, 8000, 1, 8000),
    );
    assert_eq!(
        trace_empty(&r2, &tracker).0,
        "fold",
        "66 on J-8-2 must fold vs shove"
    );
}

#[test]
fn test_hu_bare_flush_draw_flop_raise_and_3bet_discipline() {
    let tracker = OpponentTracker::new();
    let (hole_j6s, board_583) = (hole("Js 6s"), board("5s 8c 3s"));
    let legal = legal_list(&["fold", "call", "raise", "allin"]);

    let r1 = p1_req(
        base_req(hole_j6s, &board_583, &legal, 1200, 600),
        [300, 300],
        (150, 9000, 0, 600),
    );
    let act_vs_bet = trace_empty(&r1, &tracker).0;
    assert_ne!(
        act_vs_bet, "raise",
        "Bare draw should not check-raise vs large flop bet"
    );
    assert_ne!(
        act_vs_bet, "allin",
        "Bare draw should not shove vs flop bet"
    );

    let r2 = p1_req(
        base_req(hole_j6s, &board_583, &legal, 7500, 3750),
        [300, 300],
        (150, 8000, 1, 3750),
    );
    assert_eq!(
        trace_empty(&r2, &tracker).0,
        "fold",
        "Bare FD must fold facing 25 BB 3-bet"
    );
}

#[test]
fn test_hu_suited_connector_12bb_no_open_jam() {
    let hole_76s = hole("7h 6h");
    let max_bb = nash_open_push_max_bb(preflop_bucket(hole_76s[0], hole_76s[1]).0, 1);
    assert!(
        max_bb <= 9,
        "76s push threshold should be <= 9 BB (got {max_bb})"
    );

    let legal = legal_list(&["fold", "call", "raise", "allin"]);
    let mut req = base_req(hole_76s, &[], &legal, 1200, 400);
    req.contributions = [400, 800];
    req.big_blind = 800;
    req.my_chips = 10000;
    req.current_bet = 800;
    assert_ne!(
        trace_empty(&req, &OpponentTracker::new()).0,
        "allin",
        "76s at 12.5 BB must not open-jam all-in"
    );
}

#[test]
fn test_33bb_aqo_folds_vs_tag_shove_and_calls_maniac() {
    let hole_aqo = hole("Ac Qd");
    let legal = legal_list(&["fold", "call", "allin"]);
    let shove_req = |chips: i32, pot: i32| {
        p1_req(
            base_req(hole_aqo, &[], &legal, pot, chips),
            [200, 200],
            (200, chips, 1, chips),
        )
    };

    let mut tag_tracker = OpponentTracker::new();
    for i in 0..16 {
        if i < 4 {
            tag_tracker.record_action_street_detailed(RAISE_MIN, 1, false, 400, 600);
            tag_tracker.record_preflop_positional(true, true, true);
        } else if i == 4 {
            tag_tracker.record_action_street_detailed(CALL_CHECK, 1, true, 200, 600);
            tag_tracker.record_preflop_positional(false, true, false);
        } else {
            tag_tracker.record_action_street_detailed(FOLD, 1, true, 0, 600);
            tag_tracker.record_preflop_positional(false, false, false);
        }
        tag_tracker.end_hand();
    }
    assert_eq!(trace_empty(&shove_req(6600, 7000), &tag_tracker).0, "fold");

    let hu_28_calls = (0..30)
        .filter(|_| trace_empty(&shove_req(5600, 6000), &tag_tracker).0 != "fold")
        .count();
    assert!(
        hu_28_calls >= 12,
        "AQo should call <= 30 BB HU shove ({hu_28_calls}/30)"
    );

    let mut maniac_tracker = OpponentTracker::new();
    for _ in 0..16 {
        maniac_tracker.record_action_street_detailed(ALL_IN, 1, false, 4000, 600);
        maniac_tracker.record_preflop_positional(true, true, true);
        maniac_tracker.end_hand();
    }
    assert_ne!(
        trace_empty(&shove_req(6600, 7000), &maniac_tracker).0,
        "fold"
    );
}

#[test]
fn test_preflop_micro_stack_1chip_calls() {
    let legal_1chip = legal_list(&["fold", "call", "allin"]);
    let req = p1_req(
        base_req(hole("Kd Qc"), &[], &legal_1chip, 5248, 1),
        [2624, 2624],
        (400, 1, 1, 13124),
    );
    let (act_1chip, _, tr_1chip) = trace_empty(&req, &OpponentTracker::new());
    let reasons = &tr_1chip.guard_reasons;
    assert_eq!(
        act_1chip, "call",
        "1 chip call in 5248 pot (reasons: {reasons:?})"
    );
}

#[test]
fn test_flop_oop_donk_suppresses_min_and_third_pot() {
    let tracker = OpponentTracker::new();
    let (h, b) = (hole("Ah 6h"), board("Kd Js 8c"));
    let bucket = postflop_equity_bucket(&h, &b);
    let key = format!("P:rc|F:B{bucket:02}/");
    let legal = legal_list(&["fold", "check", "bet", "allin"]);
    let mut req = p1_req(
        base_req(h, &b, &legal, 800, 0),
        [400, 400],
        (200, 4400, 0, 0),
    );
    req.history[0].push(RAISE_MIN);
    req.history[0].push(CALL_CHECK);
    req.opp_chips = Some(15000);

    for probs in [
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    ] {
        let mut strategy_map = HashMap::new();
        strategy_map.insert(key.clone(), probs);
        let (act, amt, tr) = decide_action_traced(&req, &strategy_map, &tracker, None);
        let reasons = &tr.guard_reasons;
        assert_eq!(
            act, "check",
            "OOP flop donk bucket {bucket} (reasons: {reasons:?})"
        );
        assert_eq!(amt, 0);
        assert!(tr.guard_reasons.contains(GuardId::FlopOopMicroDonkSuppress));
    }
}

#[test]
fn test_live_decision_pseudo_harmonic_linear_interpolation() {
    let mut tracker = OpponentTracker::new();
    tracker.set_exploit_enabled(false);
    let (h, b) = (hole("Ah Kh"), board("As 8c 4d"));
    let bucket = postflop_equity_bucket(&h, &b);

    let mut strategy_map = HashMap::new();
    strategy_map.insert(
        format!("P:rc|F:B{bucket:02}/ct"),
        vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    strategy_map.insert(
        format!("P:rc|F:B{bucket:02}/ch"),
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );

    let legal = legal_list(&["fold", "call"]);
    let mut req = base_req(h, &b, &legal, 500, 250);
    req.history[0].push(RAISE_MIN);
    req.history[0].push(CALL_CHECK);
    req.history[1].push(CALL_CHECK);
    req.history[1].push(RAISE_THIRD_POT);
    req.my_player = 0;
    req.contributions = [250, 500];
    req.big_blind = 100;
    req.my_chips = 9500;
    req.opp_chips = Some(9500);

    for (low_weight, expected_top, expected_act) in [
        (0.85, Some(CALL_CHECK), None),
        (0.10, Some(FOLD), None),
        (0.99, None, Some("call")),
        (0.01, None, Some("fold")),
    ] {
        req.active_bet_blend = Some(ActionTranslationBlend {
            low_action: RAISE_THIRD_POT,
            high_action: RAISE_HALF_POT,
            low_weight,
        });
        let (act, _, tr) = decide_action_traced(&req, &strategy_map, &tracker, None);
        if let Some(top) = expected_top {
            assert_eq!(tr.raw_top_action, top, "low_weight {low_weight}");
        }
        if let Some(exp_act) = expected_act {
            assert_eq!(act, exp_act, "low_weight {low_weight}");
        }
    }
}

#[test]
fn test_decision_seat_position_and_pot_odds_bps() {
    let tracker = OpponentTracker::new();
    let strategy_map: HashMap<String, Vec<f64>> = HashMap::new();
    let legal = legal_list(&["fold", "call", "raise"]);

    let mut req = base_req(hole("As Kd"), &[], &legal, 1000, 500);
    let (_, _, tr_facing) = decide_action_traced(&req, &strategy_map, &tracker, None);
    assert_eq!(tr_facing.pot_odds_bps, 3333);

    req.to_call = 0;
    let (_, _, tr_free) = decide_action_traced(&req, &strategy_map, &tracker, None);
    assert_eq!(tr_free.pot_odds_bps, 0);

    let payload = json!({
        "phase": "Preflop",
        "pot": 150,
        "current_bet": 100,
        "big_blind": 100,
        "small_blind": 50,
        "dealer_seat": 5,
        "active_player_id": "hero",
        "players": [
            { "id": "p_sb", "seat": 0, "name": "SB", "bet": 50, "chips": 9950, "is_small_blind": true },
            { "id": "p_bb", "seat": 1, "name": "BB", "bet": 100, "chips": 9900, "is_big_blind": true },
            { "id": "hero", "seat": 2, "name": "Hero", "hole": ["Kd", "Tc"], "bet": 0, "chips": 10000 },
            { "id": "p_mp", "seat": 3, "name": "MP", "bet": 0, "chips": 10000 },
            { "id": "p_co", "seat": 4, "name": "CO", "bet": 0, "chips": 10000 },
            { "id": "p_btn", "seat": 5, "name": "BTN", "bet": 0, "chips": 10000 }
        ],
        "legal_actions": ["fold", "call", "raise"]
    });
    let snap = parse_live_state(&payload, "hero").expect("parse 6-max seat_position");
    assert_eq!(snap.seat_position, 0);

    let mut utg_req = base_req(
        snap.hole,
        &snap.board,
        &snap.legal_actions,
        snap.pot,
        snap.to_call,
    );
    utg_req.active_opponents = snap.active_opponents;
    utg_req.seat_position = Some(snap.seat_position);
    utg_req.my_chips = snap.my_chips;
    let (act, _, tr_utg) = decide_action_traced(&utg_req, &strategy_map, &tracker, None);
    assert_eq!(act, "fold");
    assert!(tr_utg.guard_reasons.contains(GuardId::MultiwayAdapt));

    /* Short-stack Nash push with raise-only legal actions must send exact my_chips + my_posted_bet */
    let legal_raise_only = legal_list(&["fold", "call", "raise"]);
    for (cards, bb, my_chips, opp_chips, expected_total) in [
        ("Ac 5s", 300, 1987, None, 2137),
        ("Kd 5s", 400, 3593, None, 3793),
        ("9d Ah", 600, 12_320, Some(3000), 12_620),
    ] {
        let sb = bb / 2;
        let mut push_req = base_req(hole(cards), &[], &legal_raise_only, bb + sb, sb);
        push_req.big_blind = bb;
        push_req.current_bet = bb;
        push_req.my_chips = my_chips;
        push_req.opp_chips = opp_chips;
        let (p_act, p_amt, p_tr) = decide_action_traced(&push_req, &strategy_map, &tracker, None);
        assert_eq!(p_act, "raise", "{cards} at bb={bb}");
        assert_eq!(p_amt, expected_total, "{cards} at bb={bb}");
        assert!(
            p_tr.guard_reasons.contains(GuardId::ShortStackNashPush),
            "{cards} at bb={bb} reasons={:?}",
            p_tr.guard_reasons
        );
        assert_eq!(p_tr.source, DecisionSource::ShortStackNash);
        assert_eq!(p_tr.decision_maker, DecisionMaker::Guard);
    }
}

#[test]
fn test_micro_stack_pot_commit_rescue_and_exact_my_bet_shove() {
    let tracker = OpponentTracker::new();

    /* 1. BB holding a low pocket pair with <= 0.5 BB left facing an all-in overbet must call */
    let legal_shove = legal_list(&["fold", "call", "allin"]);
    let mut r_micro = p1_req(
        base_req(hole("4h 4d"), &[], &legal_shove, 14_848, 2_848),
        [6_000, 6_000],
        (6_000, 2_848, 1, 141_152),
    );
    r_micro.my_bet = 6_000;
    let (act_micro, _, tr_micro) = trace_empty(&r_micro, &tracker);
    assert_eq!(
        act_micro, "call",
        "Micro-stack BB (<=0.5 BB behind, facing all-in) must rescue call, not fold (guards={:?})",
        tr_micro.guard_reasons
    );
    assert_eq!(tr_micro.source, DecisionSource::CommitRescue);
    assert_eq!(tr_micro.decision_maker, DecisionMaker::Guard);

    /* 2. Multiway short-stack push using raise-only API uses exact my_bet, not current_bet - to_call */
    let legal_raise_only = legal_list(&["fold", "call", "raise"]);
    let mut r_mw_push = base_req(hole("Ah 9s"), &[], &legal_raise_only, 10_013, 8_013);
    r_mw_push.big_blind = 1_000;
    r_mw_push.my_chips = 11_512;
    r_mw_push.current_bet = 8_513;
    r_mw_push.my_bet = 500;
    r_mw_push.active_opponents = 2;
    r_mw_push.seat_position = Some(4);
    let (act_push, amt_push) = empty_decide(&r_mw_push, &tracker);
    if act_push == "raise" {
        assert_eq!(
            amt_push, 12_012,
            "Short-stack push raise total must equal my_chips + my_bet (12012), got {amt_push}"
        );
    }
}

#[test]
fn test_live_commit_guard_monotone_flop_bare_pair_vs_redraw() {
    let make_snap = |h: &str| LiveSnapshot {
        hand_id: 1,
        phase: "Flop".to_string(),
        hole: hole(h),
        board: board("Ac 7c Kc"),
        legal_actions: legal_list(&["check", "bet", "raise", "all_in"]),
        current_bet: 0,
        my_bet: 0,
        opp_bet: 0,
        my_chips: 6_900,
        opp_chips: Some(6_900),
        pot: 6_000,
        to_call: 0,
        big_blind: 150,
        small_blind: 75,
        my_is_sb: false,
        opp_is_sb: true,
        my_player: 1,
        active_opponents: 1,
        table_players: 2,
        seat_position: 5,
        opp_name: String::new(),
        action_seq_key: String::new(),
        table_stacks: vec![6_900, 6_900],
        hero_stack_idx: Some(1),
        opp_stack_idx: Some(0),
    };

    /* Bare top pair (ThAh, b=42) betting 50% pot (3000) into 6000 with 6900 behind (rem=3900, new_pot=9000)
     * must NOT escalate to all_in via strong_postflop on a monotone 3-flush flop. */
    let mut trace_bare = DecisionTrace::default();
    let res_bare = apply_live_commit_guards(
        "bet".to_string(),
        3_000,
        &make_snap("Th Ah"),
        6_900,
        &mut trace_bare,
    );
    assert_eq!(res_bare, ("bet".to_string(), 3_000));
    assert_eq!(trace_bare.decision_maker, DecisionMaker::Source);
    assert!(
        !trace_bare
            .guard_reasons
            .contains(GuardId::LiveRaiseCommitAllin)
    );

    /* Top pair WITH flush redraw (AhQc, b=49) at identical SPR still escalates to all_in. */
    let mut trace_redraw = DecisionTrace::default();
    let res_redraw = apply_live_commit_guards(
        "bet".to_string(),
        3_000,
        &make_snap("Ah Qc"),
        6_900,
        &mut trace_redraw,
    );
    assert_eq!(res_redraw, ("all_in".to_string(), 0));
    assert_eq!(trace_redraw.decision_maker, DecisionMaker::CommitGuard);
    assert!(
        trace_redraw
            .guard_reasons
            .contains(GuardId::LiveRaiseCommitAllin)
    );

    /* Turn set without flush redraw on a 3-flush turn must NOT escalate to all_in. */
    let turn_snap = LiveSnapshot {
        hand_id: 2,
        phase: "Turn".to_string(),
        hole: hole("Jc Js"),
        board: board("Kc 3d Jd 8d"),
        legal_actions: legal_list(&["check", "bet", "raise", "all_in"]),
        current_bet: 0,
        my_bet: 0,
        opp_bet: 0,
        my_chips: 7_406,
        opp_chips: Some(7_406),
        pot: 4_800,
        to_call: 0,
        big_blind: 200,
        small_blind: 100,
        my_is_sb: false,
        opp_is_sb: true,
        my_player: 1,
        active_opponents: 1,
        table_players: 2,
        seat_position: 5,
        opp_name: String::new(),
        action_seq_key: String::new(),
        table_stacks: vec![7_406, 7_406],
        hero_stack_idx: Some(1),
        opp_stack_idx: Some(0),
    };
    let mut trace_set = DecisionTrace::default();
    let res_set =
        apply_live_commit_guards("bet".to_string(), 3_600, &turn_snap, 7_406, &mut trace_set);
    assert_eq!(res_set, ("bet".to_string(), 3_600));
    assert_eq!(trace_set.decision_maker, DecisionMaker::Source);
    assert!(
        !trace_set
            .guard_reasons
            .contains(GuardId::LiveRaiseCommitAllin)
    );
}

#[test]
fn test_empty_blueprint_without_subgame_reports_fallback_source() {
    let tracker = OpponentTracker::new();
    let legal = legal_list(&["fold", "call", "raise"]);
    let b = board("Qd 7c 2s");
    let mut req = base_req(hole("As Kh"), &b, &legal, 600, 200);
    req.subgame_search = false;
    req.my_chips = 9_500;
    let (_, _, tr) = trace_empty(&req, &tracker);
    assert_eq!(tr.source, DecisionSource::Fallback);
    assert_eq!(tr.source.as_str(), "fallback");
}

#[test]
fn test_extreme_pot_commit_rescue_preserves_deep_stack_value_raise() {
    let tracker = OpponentTracker::new();
    let mut strategy_map: HashMap<String, Vec<f64>> = HashMap::new();
    let b = board("5d 3h Ks Kh 7h");
    let h = hole("7d 7c");
    let mut hist = [RoundHistory::new(); NUM_ROUNDS];
    hist[3].push(RAISE_MIN);
    let bucket = postflop_equity_bucket(&h, &b);
    strategy_map.insert(
        format!("R:{bucket}/"),
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    );
    let legal = legal_list(&["fold", "call", "raise", "all_in"]);
    let mut req = base_req(h, &b, &legal, 3_900, 150);
    req.big_blind = 150;
    req.my_chips = 8_537;
    req.opp_chips = Some(8_537);
    req.current_bet = 150;
    req.history = hist;
    let (act, _, tr) = decide_action_traced(&req, &strategy_map, &tracker, None);
    assert!(
        !tr.guard_reasons.contains(GuardId::PotCommitDecisionRescue)
            && act != "fold"
            && act != "check",
        "Deep-stack full house facing 1 BB min-bet must not short-circuit PotCommitDecisionRescue (act={act}, reasons={:?})",
        tr.guard_reasons
    );
}

#[test]
fn test_live_air_risk_downgrade_clean_river_subgame_pot_bluff() {
    let make_river_snap = |eff_chips: i32| LiveSnapshot {
        hand_id: 53,
        phase: "River".to_string(),
        hole: hole("6d 8d"),
        board: board("9d 4c 2h 7d 3c"),
        legal_actions: legal_list(&["check", "bet", "raise", "all_in"]),
        current_bet: 0,
        my_bet: 0,
        opp_bet: 0,
        my_chips: eff_chips,
        opp_chips: Some(eff_chips),
        pot: 2_000,
        to_call: 0,
        big_blind: 200,
        small_blind: 100,
        my_is_sb: true,
        opp_is_sb: false,
        my_player: 0,
        active_opponents: 1,
        table_players: 2,
        seat_position: 3,
        opp_name: String::new(),
        action_seq_key: String::new(),
        table_stacks: vec![eff_chips, eff_chips],
        hero_stack_idx: Some(0),
        opp_stack_idx: Some(1),
    };

    /* Subgame clean-river 1x pot bluff risking 37.3% (< 45%) of stack is preserved. */
    let mut tr_sg = DecisionTrace {
        source: DecisionSource::Subgame,
        ..Default::default()
    };
    let res_sg = apply_live_commit_guards(
        "bet".to_string(),
        2_000,
        &make_river_snap(5_360),
        5_360,
        &mut tr_sg,
    );
    assert_eq!(res_sg, ("bet".to_string(), 2_000));
    assert!(!tr_sg.guard_reasons.contains(GuardId::LiveAirRiskDowngrade));

    /* Non-subgame source with identical sizing still downgrades to check. */
    let mut tr_bp = DecisionTrace {
        source: DecisionSource::Blueprint,
        ..Default::default()
    };
    let res_bp = apply_live_commit_guards(
        "bet".to_string(),
        2_000,
        &make_river_snap(5_360),
        5_360,
        &mut tr_bp,
    );
    assert_eq!(res_bp, ("check".to_string(), 0));
    assert!(tr_bp.guard_reasons.contains(GuardId::LiveAirRiskDowngrade));

    /* Clean-river subgame air bet risking >= 45% of remaining stack still downgrades to check. */
    let mut tr_big = DecisionTrace {
        source: DecisionSource::Subgame,
        ..Default::default()
    };
    let res_big = apply_live_commit_guards(
        "bet".to_string(),
        2_000,
        &make_river_snap(4_400),
        4_400,
        &mut tr_big,
    );
    assert_eq!(res_big, ("check".to_string(), 0));
    assert!(tr_big.guard_reasons.contains(GuardId::LiveAirRiskDowngrade));
}
