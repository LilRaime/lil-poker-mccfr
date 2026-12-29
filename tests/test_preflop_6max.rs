/*! Integration tests for the standalone 6-max preflop DCFR+ module, live tracking, and subgame reach. */

use std::collections::{HashMap, HashSet};

use lil_poker_mccfr::{
    cfr::{
        GuardId, OpponentTracker, PF6_ALL_IN, PF6_CALL, PF6_FOLD, PF6_RAISE, PolicyRequest,
        Preflop6MaxLine, Preflop6MaxModel, Preflop6MaxSolver, Preflop6MaxTrainConfig,
        SubgameContext, SubgameRequest, SubgameSolver,
        abstraction::{PREFLOP_NAMES, preflop_bucket_from_name},
        preflop_6max::{
            Equity169Table, PF6_NUM_SEATS, build_preflop_6max_tree, canonical_hand_combos,
            evaluate_leaf_payoff,
        },
    },
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_PREFLOP_BUCKETS,
            RAISE_MIN, ROUND_FLOP, ROUND_PREFLOP, STACK_SIZE,
        },
        holdem::{ALL_52_CARDS, Card, Rank, RoundHistory, Suit},
    },
    live::{LiveDecisionRequest, LiveTableTracker, decide_action_traced_with_rng},
};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use serde_json::json;

fn hand_idx(name: &str) -> usize {
    preflop_bucket_from_name(name).expect("valid canonical hand name")
}

fn card(rank: Rank, suit: Suit) -> Card {
    Card::new(rank, suit)
}

#[test]
fn test_equity_169_table_known_matchups() {
    let table = Equity169Table::precompute(2_000, 123);
    for h in 0..NUM_PREFLOP_BUCKETS {
        assert!(
            (table.matrix[h][h] - 0.5).abs() < 1e-6,
            "diagonal equity must be 0.5 for {}",
            PREFLOP_NAMES[h]
        );
    }
    for h0 in 0..NUM_PREFLOP_BUCKETS {
        for h1 in (h0 + 1)..NUM_PREFLOP_BUCKETS {
            let sum = table.matrix[h0][h1] + table.matrix[h1][h0];
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "symmetry violated for {} vs {}: sum={sum}",
                PREFLOP_NAMES[h0],
                PREFLOP_NAMES[h1]
            );
        }
    }

    let aa = hand_idx("AA");
    let kk = hand_idx("KK");
    let qq = hand_idx("QQ");
    let aks = hand_idx("AKs");
    let ako = hand_idx("AKo");
    let sevens = hand_idx("77");
    let seven_two = hand_idx("72o");

    let aa_kk = table.matrix[aa][kk];
    assert!(
        (0.79..=0.85).contains(&aa_kk),
        "AA vs KK equity out of bounds: {aa_kk}"
    );
    let aks_qq = table.matrix[aks][qq];
    assert!(
        (0.43..=0.49).contains(&aks_qq),
        "AKs vs QQ equity out of bounds: {aks_qq}"
    );
    let sevens_ako = table.matrix[sevens][ako];
    assert!(
        (0.51..=0.59).contains(&sevens_ako),
        "77 vs AKo equity out of bounds: {sevens_ako}"
    );
    let aa_72 = table.matrix[aa][seven_two];
    assert!(
        (0.84..=0.91).contains(&aa_72),
        "AA vs 72o equity out of bounds: {aa_72}"
    );
}

#[test]
fn test_preflop_6max_tree_invariants_and_zero_sum() {
    let eq_table = Equity169Table::precompute(200, 7);
    let mut rng = SmallRng::seed_from_u64(99);
    let mut deck = ALL_52_CARDS;

    for &stack_bb in &[10u16, 18, 30, 50, 100] {
        let tree = build_preflop_6max_tree(stack_bb);
        assert!(
            tree.nodes.len() >= 50 && tree.nodes.len() <= 10_000,
            "stack {stack_bb} BB node count out of bounds: {}",
            tree.nodes.len()
        );

        let mut seen_hashes = HashSet::with_capacity(tree.nodes.len() * 2);
        for node in &tree.nodes {
            assert!(node.num_actions > 0 && node.num_actions <= 4);
            let h = node.line.hash_infoset(stack_bb, node.seat, 0);
            let h_from_base = Preflop6MaxLine::hash_with_hand(node.hash_base, 0);
            assert_eq!(h, h_from_base, "hash_base and hash_infoset must match");
            assert!(
                seen_hashes.insert(h),
                "duplicate infoset hash at stack {stack_bb} BB (seat={}, len={})",
                node.seat,
                node.line.len()
            );
            for &child in node.children.iter().take(node.num_actions as usize) {
                if child >= 0 {
                    assert!(
                        (child as usize) < tree.nodes.len(),
                        "invalid node child pointer {child}"
                    );
                } else {
                    let leaf_idx = (-(child + 1)) as usize;
                    assert!(
                        leaf_idx < tree.leaves.len(),
                        "invalid leaf child pointer {leaf_idx}"
                    );
                }
            }
        }

        /* Sample representative leaves across all categories and verify strict zero-sum. */
        for k in 0..17 {
            let j = k + rng.random_range(0..(52 - k));
            deck.swap(k, j);
        }
        let holes: [[Card; 2]; PF6_NUM_SEATS] =
            std::array::from_fn(|s| [deck[s * 2], deck[s * 2 + 1]]);
        let hand_ids: [u8; PF6_NUM_SEATS] = std::array::from_fn(|s| canonical_bucket_of(holes[s]));
        let deck_rem = &deck[12..17];

        let mut checked_fold = false;
        let mut checked_2_allin = false;
        let mut checked_2_post = false;
        let mut checked_3_allin = false;
        let mut checked_3_post = false;

        for leaf in &tree.leaves {
            let is_fold = leaf.fold_winner < PF6_NUM_SEATS as u8;
            let is_2_allin = !is_fold && leaf.num_active == 2 && leaf.spr_factor == 0.0;
            let is_2_post = !is_fold && leaf.num_active == 2 && leaf.spr_factor > 0.0;
            let is_3_allin = !is_fold && leaf.num_active >= 3 && leaf.spr_factor == 0.0;
            let is_3_post = !is_fold && leaf.num_active >= 3 && leaf.spr_factor > 0.0;

            let need = (is_fold && !checked_fold)
                || (is_2_allin && !checked_2_allin)
                || (is_2_post && !checked_2_post)
                || (is_3_allin && !checked_3_allin)
                || (is_3_post && !checked_3_post);
            if !need {
                continue;
            }
            let mut board_opt = None;
            let total: f32 = (0..PF6_NUM_SEATS)
                .map(|p| {
                    evaluate_leaf_payoff(
                        leaf,
                        p,
                        &hand_ids,
                        &holes,
                        &mut board_opt,
                        &eq_table,
                        deck_rem,
                    )
                })
                .sum();
            assert!(
                total.abs() < 1e-4,
                "leaf payoff not zero-sum (stack={stack_bb}, fold={is_fold}, k={}, spr_f={}): sum={total}",
                leaf.num_active,
                leaf.spr_factor
            );
            checked_fold |= is_fold;
            checked_2_allin |= is_2_allin;
            checked_2_post |= is_2_post;
            checked_3_allin |= is_3_allin;
            checked_3_post |= is_3_post;
        }
        assert!(checked_fold, "stack {stack_bb} BB should have fold leaves");
        assert!(
            checked_2_allin && checked_2_post,
            "stack {stack_bb} BB should have 2-way all-in and postflop leaves"
        );
        if stack_bb >= 30 {
            assert!(
                checked_3_allin && checked_3_post,
                "stack {stack_bb} BB should have 3-way+ all-in and postflop leaves"
            );
        }
    }
}

fn canonical_bucket_of(c: [Card; 2]) -> u8 {
    lil_poker_mccfr::cfr::abstraction::preflop_bucket(c[0], c[1]).0 as u8
}

#[test]
fn test_preflop_6max_solver_train_roundtrip_and_positional_ordering() {
    let cfg = Preflop6MaxTrainConfig {
        stacks_bb: vec![18, 100],
        iterations_per_stack: if cfg!(debug_assertions) {
            30_000
        } else {
            150_000
        },
        threads: 8,
        eq_rollouts: 300,
        seed: 2026,
        strategy_delay: 0.25,
    };
    let model = Preflop6MaxSolver::train(&cfg);
    assert!(!model.is_empty());
    assert_eq!(model.stacks_bb(), &[18, 100]);

    let tmp_path = "/tmp/test_lil_poker_pf6_roundtrip.cbin";
    model.save_to_file(tmp_path).expect("save pf6 model");
    let reloaded = Preflop6MaxModel::load_from_file(tmp_path).expect("reload pf6 model");
    let _ = std::fs::remove_file(tmp_path);

    assert_eq!(model.len(), reloaded.len());
    assert_eq!(model.stacks_bb(), reloaded.stacks_bb());

    let empty = Preflop6MaxLine::new();
    let aa = hand_idx("AA");
    let seven_two = hand_idx("72o");

    let aa_utg = reloaded
        .lookup_exact(100, 0, aa, &empty)
        .expect("AA UTG 100 BB");
    let orig_aa_utg = model
        .lookup_exact(100, 0, aa, &empty)
        .expect("orig AA UTG 100 BB");
    assert_eq!(aa_utg, orig_aa_utg, "roundtrip must be bit-exact");
    assert!(
        aa_utg[PF6_RAISE as usize] + aa_utg[PF6_ALL_IN as usize] > 0.75,
        "AA should open heavily from UTG: {aa_utg:?}"
    );

    let st_utg = reloaded
        .lookup_exact(100, 0, seven_two, &empty)
        .expect("72o UTG 100 BB");
    let min_72_fold = if cfg!(debug_assertions) { 0.70 } else { 0.85 };
    assert!(
        st_utg[PF6_FOLD as usize] > min_72_fold,
        "72o should fold UTG heavily (> {min_72_fold:.2}): {st_utg:?}"
    );

    /* Combo-weighted RFI frequency on BTN must exceed UTG at 100 BB. */
    let seat_rfi = |seat: u8| -> f64 {
        let (mut r_w, mut t_w) = (0.0, 0.0);
        for h in 0..NUM_PREFLOP_BUCKETS {
            let combos = canonical_hand_combos(h).len() as f64;
            let p = reloaded
                .lookup_exact(100, seat, h, &empty)
                .expect("seat RFI entry");
            r_w += combos * (p[PF6_RAISE as usize] + p[PF6_ALL_IN as usize]);
            t_w += combos;
        }
        r_w / t_w
    };
    let utg_rfi = seat_rfi(0);
    let btn_rfi = seat_rfi(3);
    if cfg!(debug_assertions) {
        assert!(
            utg_rfi < 0.48 && btn_rfi > 0.15,
            "30k debug sanity check failed: UTG={utg_rfi:.3}, BTN={btn_rfi:.3}"
        );
    } else {
        assert!(
            btn_rfi > utg_rfi + 0.015,
            "BTN RFI ({btn_rfi:.3}) should be wider than UTG RFI ({utg_rfi:.3}) by > 0.015"
        );
    }

    let mut utg_open = Preflop6MaxLine::new();
    utg_open.push(0, PF6_RAISE);
    let reach = reloaded
        .compute_seat_reach_priors(100, 0, &utg_open)
        .expect("UTG reach priors");
    let min_reach_ratio = if cfg!(debug_assertions) { 3.5 } else { 5.0 };
    assert!(
        reach[aa] > reach[seven_two] * min_reach_ratio,
        "UTG open reach must heavily favor AA ({:.3}) over 72o ({:.3}) by > {min_reach_ratio:.1}x",
        reach[aa],
        reach[seven_two]
    );
}

fn make_6max_state_json(
    hero_id: &str,
    bets: [i32; 6],
    folded: [bool; 6],
    active_id: &str,
) -> serde_json::Value {
    let ids = ["utg", "mp", "co", "btn", "sb", "bb"];
    let mut players = Vec::new();
    let mut pot = 0;
    for i in 0..6 {
        pot += bets[i];
        players.push(json!({
            "id": ids[i],
            "name": ids[i],
            "seat": i,
            "chips": 10_000 - bets[i],
            "bet": bets[i],
            "folded": folded[i],
            "is_small_blind": i == 4,
            "is_big_blind": i == 5,
            "hole": if ids[i] == hero_id { json!(["As", "Kh"]) } else { json!([]) }
        }));
    }
    json!({
        "hand_id": 101,
        "phase": "Preflop",
        "dealer_seat": 3,
        "active_player_id": active_id,
        "big_blind": BIG_BLIND,
        "small_blind": BIG_BLIND / 2,
        "pot": pot,
        "board": [],
        "players": players,
    })
}

#[test]
fn test_preflop_6max_line_tracking_and_live_decision() {
    /* 1. Verify LiveTableTracker builds exact line: UTG open -> CO call -> Hero BTN. */
    let mut tt = LiveTableTracker::new();
    let mut trackers: HashMap<String, OpponentTracker> = HashMap::new();
    let s1 = make_6max_state_json("btn", [0, 0, 0, 0, 50, 100], [false; 6], "utg");
    tt.observe_state(&s1, "btn", &mut trackers, None);
    assert!(tt.pf_6max_line.is_empty());

    let s2 = make_6max_state_json(
        "btn",
        [230, 0, 230, 0, 50, 100],
        [false, true, false, false, false, false],
        "btn",
    );
    tt.observe_state(&s2, "btn", &mut trackers, None);
    assert_eq!(tt.pf_6max_line.len(), 2);
    assert_eq!(tt.pf_6max_line.get(0), Some((0, PF6_RAISE)));
    assert_eq!(tt.pf_6max_line.get(1), Some((2, PF6_CALL)));
    assert_eq!(tt.hero_seat_pos, Some(3));
    assert_eq!(tt.last_pf_aggressor_seat, Some(0));

    /* 2. Verify heads-up-at-BB after everyone folds still records table_players=6 and uses pf6. */
    let mut tt_bb = LiveTableTracker::new();
    let mut trackers_bb: HashMap<String, OpponentTracker> = HashMap::new();
    let b1 = make_6max_state_json(
        "bb",
        [230, 0, 0, 0, 50, 100],
        [false, true, true, true, true, false],
        "bb",
    );
    tt_bb.observe_state(&b1, "bb", &mut trackers_bb, None);
    assert_eq!(tt_bb.pf_6max_line.len(), 1);
    assert_eq!(tt_bb.pf_6max_line.get(0), Some((0, PF6_RAISE)));
    assert_eq!(tt_bb.hero_seat_pos, Some(5));

    let model = Preflop6MaxSolver::train(&Preflop6MaxTrainConfig {
        stacks_bb: vec![100],
        iterations_per_stack: 12_000,
        threads: 4,
        eq_rollouts: 200,
        seed: 55,
        strategy_delay: 0.10,
    });
    let empty_strat: HashMap<String, Vec<f64>> = HashMap::new();
    let tracker = OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(777);
    let legal = vec![
        "fold".to_string(),
        "call".to_string(),
        "raise".to_string(),
        "all_in".to_string(),
    ];
    let (_act, _amt, trace) = decide_action_traced_with_rng(
        &LiveDecisionRequest {
            hole: [
                card(Rank::Ace, Suit::Spades),
                card(Rank::King, Suit::Hearts),
            ],
            board: &[],
            legal: &legal,
            to_call: 130,
            pot: 380,
            subgame_search: false,
            history: [RoundHistory::new(); 4],
            my_player: 1,
            contributions: [230, 100],
            raises_this_round: 1,
            active_opponents: 1,
            table_players: 6,
            big_blind: BIG_BLIND,
            my_chips: STACK_SIZE - 100,
            opp_chips: Some(STACK_SIZE - 230),
            current_bet: 230,
            my_bet: 100,
            seat_position: Some(5),
            preflop_6max: Some(&model),
            preflop_6max_line: Some(tt_bb.pf_6max_line),
            primary_opp_seat: Some(0),
            ..Default::default()
        },
        &empty_strat,
        &tracker,
        None,
        &mut rng,
    );
    assert!(
        trace.used_preflop_6max,
        "decision must route through standalone 6-max preflop model even when folded to 1 opponent"
    );
    assert!(
        !trace.guard_reasons.contains(GuardId::MultiwayAdapt)
            && !trace.guard_reasons.contains(GuardId::PfDisciplineGuard),
        "HU/coarse multiway preflop guards must not overwrite 6-max preflop policy: {:?}",
        trace.guard_reasons
    );

    /* 2b. ICM bubble pressure tightens marginal BB call vs UTG open while keeping AA aggressive. */
    let mut folds_no_icm = 0usize;
    let mut folds_icm = 0usize;
    for i in 0..80 {
        let mut r_no = SmallRng::seed_from_u64(55_000 + i);
        let mut r_icm = SmallRng::seed_from_u64(55_000 + i);
        let marginal_req = LiveDecisionRequest {
            hole: [
                card(Rank::Nine, Suit::Clubs),
                card(Rank::Five, Suit::Diamonds),
            ],
            board: &[],
            legal: &legal,
            to_call: 130,
            pot: 380,
            subgame_search: false,
            history: [RoundHistory::new(); 4],
            my_player: 1,
            contributions: [230, 100],
            raises_this_round: 1,
            active_opponents: 1,
            table_players: 6,
            big_blind: BIG_BLIND,
            my_chips: STACK_SIZE - 100,
            opp_chips: Some(STACK_SIZE - 230),
            current_bet: 230,
            my_bet: 100,
            seat_position: Some(5),
            preflop_6max: Some(&model),
            preflop_6max_line: Some(tt_bb.pf_6max_line),
            primary_opp_seat: Some(0),
            ..Default::default()
        };
        let (a_no, _, _) =
            decide_action_traced_with_rng(&marginal_req, &empty_strat, &tracker, None, &mut r_no);
        let icm_req = LiveDecisionRequest {
            icm_bubble_factor: Some(2.2),
            ..marginal_req
        };
        let (a_icm, _, _) =
            decide_action_traced_with_rng(&icm_req, &empty_strat, &tracker, None, &mut r_icm);
        if a_no == "fold" {
            folds_no_icm += 1;
        }
        if a_icm == "fold" {
            folds_icm += 1;
        }
    }
    assert!(
        folds_icm >= folds_no_icm,
        "ICM BF=2.2 must never loosen marginal 6-max preflop call/fold (no_icm={folds_no_icm}, icm={folds_icm})"
    );
    let aa_no_icm = LiveDecisionRequest {
        hole: [card(Rank::Ace, Suit::Spades), card(Rank::Ace, Suit::Hearts)],
        board: &[],
        legal: &legal,
        to_call: 130,
        pot: 380,
        subgame_search: false,
        history: [RoundHistory::new(); 4],
        my_player: 1,
        contributions: [230, 100],
        raises_this_round: 1,
        active_opponents: 1,
        table_players: 6,
        big_blind: BIG_BLIND,
        my_chips: STACK_SIZE - 100,
        opp_chips: Some(STACK_SIZE - 230),
        current_bet: 230,
        my_bet: 100,
        seat_position: Some(5),
        preflop_6max: Some(&model),
        preflop_6max_line: Some(tt_bb.pf_6max_line),
        primary_opp_seat: Some(0),
        ..Default::default()
    };
    let aa_icm = LiveDecisionRequest {
        icm_bubble_factor: Some(2.5),
        ..aa_no_icm
    };
    let (aa_act_no, _, _) = decide_action_traced_with_rng(
        &aa_no_icm,
        &empty_strat,
        &tracker,
        None,
        &mut SmallRng::seed_from_u64(99),
    );
    let (aa_act_icm, _, _) = decide_action_traced_with_rng(
        &aa_icm,
        &empty_strat,
        &tracker,
        None,
        &mut SmallRng::seed_from_u64(99),
    );
    assert_eq!(
        aa_act_icm, aa_act_no,
        "ICM bubble tightening must leave tier-1 AA action distribution unchanged"
    );

    /* 3. Verify 2-way postflop SubgameSolver accepts preflop_prior_override cleanly. */
    let solver = SubgameSolver::new(300).with_threads(2).with_adaptive(false);
    let mut hist = [RoundHistory::new(); 4];
    hist[0].push(RAISE_MIN);
    hist[0].push(CALL_CHECK);
    let board = [
        card(Rank::Ace, Suit::Clubs),
        card(Rank::Seven, Suit::Diamonds),
        card(Rank::Two, Suit::Spades),
    ];
    let tight_utg = model
        .compute_seat_reach_priors(100, 0, &tt_bb.pf_6max_line)
        .expect("UTG open priors");
    let mut ctx_wide = SubgameContext::new();
    let mut ctx_tight = SubgameContext::new();
    let base_req = SubgameRequest {
        hole: [
            card(Rank::King, Suit::Hearts),
            card(Rank::Queen, Suit::Hearts),
        ],
        board: &board,
        round: ROUND_FLOP,
        my_player: 1,
        contributions: [230, 230],
        raises_this_round: 0,
        ..Default::default()
    };
    let mut tight_req = base_req.clone();
    tight_req.opp_preflop_priors = Some(tight_utg);
    let p_wide = solver.solve_with_source_arr(
        &base_req,
        &hist,
        None::<&HashMap<String, Vec<f64>>>,
        Some(&mut ctx_wide),
    );
    let p_tight = solver.solve_with_source_arr(
        &tight_req,
        &hist,
        None::<&HashMap<String, Vec<f64>>>,
        Some(&mut ctx_tight),
    );
    let sum_wide: f64 = p_wide.iter().sum();
    let sum_tight: f64 = p_tight.iter().sum();
    assert!((sum_wide - 1.0).abs() < 1e-4 && (sum_tight - 1.0).abs() < 1e-4);
}

#[test]
fn test_preflop_6max_deep_shove_exploit_vs_shove_bot_and_neutral() {
    let legal = [FOLD, CALL_CHECK, ALL_IN];
    let mut raw_probs = [0.0f64; HOLDEM_NUM_ACTIONS];
    raw_probs[FOLD as usize] = 0.90;
    raw_probs[CALL_CHECK as usize] = 0.10;

    let ajs = hand_idx("AJs");
    let jj = hand_idx("JJ");

    let make_req = |bucket: usize, active_opponents: usize| PolicyRequest {
        raw_probs: &raw_probs,
        legal_actions: &legal,
        bucket,
        round: ROUND_PREFLOP,
        to_call: 4_000,
        pot: 5_000,
        active_opponents,
        seat_position: Some(5),
        table_bb: BIG_BLIND,
        my_chips: 9_000,
        from_preflop_6max: true,
        ..Default::default()
    };

    /* Against a neutral opponent, AJs keeps the GTO fold probability untouched. */
    let neutral = OpponentTracker::new();
    let p_neutral = neutral.guarded_action_probs(&make_req(ajs, 1));
    assert!(
        p_neutral[FOLD as usize] > 0.85,
        "neutral 6-max GTO fold must be preserved for AJs: {p_neutral:?}"
    );

    /* Against a confirmed extreme shove bot, AJs shifts completely from fold to call/all-in. */
    let mut shove_bot = OpponentTracker::new();
    for _ in 0..15 {
        shove_bot.record_action_street_detailed(ALL_IN, ROUND_PREFLOP, false, 10_000, 150);
        shove_bot.end_hand();
    }
    let p_shove = shove_bot.guarded_action_probs(&make_req(ajs, 1));
    assert!(
        p_shove[FOLD as usize] < 1e-6
            && (p_shove[CALL_CHECK as usize] + p_shove[ALL_IN as usize]) > 0.999,
        "confirmed shove bot must trigger AJs call-off: {p_shove:?}"
    );

    /* Against a confirmed maniac, JJ shifts completely from fold to call/all-in even multiway. */
    let mut maniac = OpponentTracker::new();
    for _ in 0..15 {
        maniac.record_action_street_detailed(RAISE_MIN, ROUND_PREFLOP, false, 300, 150);
        maniac.end_hand();
    }
    let p_maniac = maniac.guarded_action_probs(&make_req(jj, 2));
    assert!(
        p_maniac[FOLD as usize] < 1e-6
            && (p_maniac[CALL_CHECK as usize] + p_maniac[ALL_IN as usize]) > 0.999,
        "confirmed maniac must trigger JJ call-off: {p_maniac:?}"
    );
}
