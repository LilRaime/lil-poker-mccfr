/*!
 * Property-based & behavioral invariant tests for `lil-poker-mccfr`.
 *
 * Uses deterministic seeded PRNGs (`SmallRng`) instead of external proptest crates so the
 * workspace builds and runs completely offline.
 */

#[path = "common/temp.rs"]
mod temp_helper;

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use serde_json::{Value, json};
use temp_helper::TempFile;

use lil_poker_mccfr::{
    PokerError,
    cfr::{
        GuardTuning, OpponentTracker, PolicyRequest, StrategyIndexBuilder, StrategySource,
        VanillaCFRSolver,
        abstraction::{
            BUCKET_MAX, hash_from_infoset_key_str, postflop_equity_bucket, preflop_bucket,
        },
    },
    game::{
        BigBlinds, Chips, HoldemAction, LeducRound, Street,
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN,
            RAISE_THIRD_POT, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN, STACK_SIZE,
        },
        holdem::{ALL_52_CARDS, Card, Rank, Suit, evaluate_7cards},
    },
    live::{
        ControllerStep, LiveDecisionRequest, SessionController, TerminalPhase, WsServerEvent,
        compute_backoff_delay, decide_action_traced, parse_live_state,
    },
    logging::{LogFormat, init_logging, parse_log_level},
    sim::{
        COMPACT_MAGIC, CompactStrategy, GuardTunerConfig, dequantize_probs, quantize_probs,
        run_guard_tuning_optimizer,
    },
};

fn map_suit(card: Card, perm: [Suit; 4]) -> Card {
    let idx = match card.suit {
        Suit::Clubs => 0,
        Suit::Diamonds => 1,
        Suit::Hearts => 2,
        Suit::Spades => 3,
    };
    Card::new(card.rank, perm[idx])
}

fn as_strategy_source<S: StrategySource>(s: &S) -> &S {
    s
}

#[test]
fn prop_evaluate_7cards_permutation_and_suit_isomorphism() {
    let mut rng = SmallRng::seed_from_u64(0x1337_CAFE_0001);
    let mut deck = ALL_52_CARDS;
    let mut suits = [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades];

    for case_idx in 0..2_000usize {
        deck.shuffle(&mut rng);
        suits.shuffle(&mut rng);

        let hole = [deck[0], deck[1]];
        let board = [deck[2], deck[3], deck[4], deck[5], deck[6]];
        let base_score = evaluate_7cards(&hole, &board);

        let swapped_hole = [hole[1], hole[0]];
        let mut perm_board = board;
        perm_board.shuffle(&mut rng);
        let perm_score = evaluate_7cards(&swapped_hole, &perm_board);
        assert_eq!(
            base_score, perm_score,
            "case {case_idx}: evaluator must be invariant under hole/board permutation"
        );

        let iso_hole = [map_suit(hole[0], suits), map_suit(hole[1], suits)];
        let iso_board = [
            map_suit(board[0], suits),
            map_suit(board[1], suits),
            map_suit(board[2], suits),
            map_suit(board[3], suits),
            map_suit(board[4], suits),
        ];
        let iso_score = evaluate_7cards(&iso_hole, &iso_board);
        assert_eq!(
            base_score, iso_score,
            "case {case_idx}: evaluator must be invariant under suit isomorphism"
        );
    }
}

#[test]
fn prop_parse_live_state_fuzz_never_panics() {
    let mut rng = SmallRng::seed_from_u64(0x5EED_DEAD_B002);
    let card_tokens = [
        json!("As"),
        json!("10h"),
        json!("Td"),
        json!("2c"),
        json!("??"),
        json!(""),
        json!("ZZZ"),
        json!(123),
        Value::Null,
        json!({"rank": "A", "suit": "spades"}),
        json!({"rank": 14, "suit": "s"}),
        json!({"value": "K", "suit": "Invalid"}),
    ];
    let phases = [
        json!("preflop"),
        json!("flop"),
        json!("turn"),
        json!("river"),
        json!("showdown"),
        json!("waiting"),
        json!("UNKNOWN"),
        json!(99),
        Value::Null,
    ];
    let ids = ["hero", "hero", "", "villain_1", "ghost"];

    for case_idx in 0..1_500usize {
        let n_players = rng.random_range(0..=8usize);
        let mut players = Vec::with_capacity(n_players);
        for p_idx in 0..n_players {
            let pid = ids[rng.random_range(0..ids.len())];
            let cards = if rng.random_bool(0.6) {
                json!([
                    card_tokens[rng.random_range(0..card_tokens.len())],
                    card_tokens[rng.random_range(0..card_tokens.len())]
                ])
            } else {
                card_tokens[rng.random_range(0..card_tokens.len())].clone()
            };
            players.push(json!({
                "id": pid,
                "name": format!("p_{p_idx}"),
                "seat": rng.random_range(-3..=9i32),
                "chips": rng.random_range(-500..=1_000_000i32),
                "current_bet": rng.random_range(-100..=500_000i32),
                "folded": rng.random_bool(0.3),
                "all_in": rng.random_bool(0.2),
                "cards": cards,
            }));
        }

        let n_comm = rng.random_range(0..=7usize);
        let comm: Vec<Value> = (0..n_comm)
            .map(|_| card_tokens[rng.random_range(0..card_tokens.len())].clone())
            .collect();

        let payload = if rng.random_bool(0.15) {
            match case_idx % 4 {
                0 => json!([]),
                1 => Value::Null,
                2 => json!("not-an-object"),
                _ => json!({"phase": phases[rng.random_range(0..phases.len())]}),
            }
        } else {
            json!({
                "phase": phases[rng.random_range(0..phases.len())],
                "hand_id": if rng.random_bool(0.5) { json!(case_idx) } else { json!("bad_id") },
                "pot": rng.random_range(-1_000..=1_000_000i32),
                "current_bet": rng.random_range(-1_000..=1_000_000i32),
                "big_blind": rng.random_range(-100..=10_000i32),
                "small_blind": rng.random_range(-100..=5_000i32),
                "current_turn": if rng.random_bool(0.5) { json!("hero") } else { json!(rng.random_range(-2..=8i32)) },
                "dealer_idx": rng.random_range(-2..=8i32),
                "community_cards": comm,
                "players": players,
                "legal_actions": ["check", "call", "raise", "fold", "all_in", "bogus"],
                "min_raise": rng.random_range(-100..=100_000i32),
            })
        };

        let _ = parse_live_state(&payload, "hero");
        let serialized = payload.to_string();
        let _ = WsServerEvent::parse(&serialized);
    }

    for malformed in ["", "{", "[]", "null", "{\"phase\":\"error\",\"error\":123}"] {
        let _ = WsServerEvent::parse(malformed);
    }
}

fn random_perturbed_tuning(rng: &mut SmallRng) -> GuardTuning {
    let base_val = serde_json::to_value(GuardTuning::default()).expect("GuardTuning serializes");
    if let Value::Object(mut map) = base_val {
        for v in map.values_mut() {
            if let Some(f) = v.as_f64() {
                let factor = rng.random_range(0.65..=1.35f64);
                *v = json!(f * factor);
            }
        }
        serde_json::from_value(Value::Object(map)).unwrap_or_default()
    } else {
        GuardTuning::default()
    }
}

#[test]
fn prop_guard_pipeline_simplex_and_legality_invariants() {
    let mut rng = SmallRng::seed_from_u64(0x9876_5432_F00D);
    let mut deck = ALL_52_CARDS;
    let rounds = [ROUND_PREFLOP, ROUND_FLOP, ROUND_TURN, ROUND_RIVER];
    let all_actions = [
        FOLD,
        CALL_CHECK,
        RAISE_MIN,
        RAISE_THIRD_POT,
        RAISE_HALF_POT,
        ALL_IN,
    ];

    for case_idx in 0..1_500usize {
        deck.shuffle(&mut rng);
        let hole = [deck[0], deck[1]];
        let round = rounds[rng.random_range(0..rounds.len())];
        let board_len = match round {
            ROUND_PREFLOP => 0,
            ROUND_FLOP => 3,
            ROUND_TURN => 4,
            _ => 5,
        };
        let board = &deck[2..2 + board_len];
        let bucket = if round == ROUND_PREFLOP {
            preflop_bucket(hole[0], hole[1]).0
        } else {
            postflop_equity_bucket(&hole, board)
        };

        /* Build random non-empty subset of legal actions sorted by action code. */
        let mut legal = Vec::with_capacity(HOLDEM_NUM_ACTIONS);
        for &act in &all_actions {
            if rng.random_bool(0.65) {
                legal.push(act);
            }
        }
        if legal.is_empty() {
            legal.push(CALL_CHECK);
        }

        let mut raw_probs = vec![0.0f64; legal.len()];
        let mut sum = 0.0f64;
        for p in &mut raw_probs {
            let v: f64 = rng.random_range(0.0..=1.0);
            *p = v;
            sum += v;
        }
        if sum > 0.0 {
            for p in &mut raw_probs {
                *p /= sum;
            }
        } else {
            raw_probs[0] = 1.0;
        }

        let mut tracker = OpponentTracker::new();
        if rng.random_bool(0.5) {
            tracker.set_guard_tuning(random_perturbed_tuning(&mut rng));
        }

        let to_call = if legal.contains(&FOLD) {
            rng.random_range(BIG_BLIND..=STACK_SIZE)
        } else {
            0
        };
        let pot = rng.random_range(BIG_BLIND * 2..=STACK_SIZE * 2);
        let my_chips = rng.random_range(BIG_BLIND..=STACK_SIZE);
        let opp_chips = if rng.random_bool(0.2) {
            None
        } else {
            Some(rng.random_range(0..=STACK_SIZE))
        };

        let req = PolicyRequest {
            raw_probs: &raw_probs,
            legal_actions: &legal,
            bucket,
            round,
            to_call,
            pot,
            hole: Some(&hole),
            board: if board.is_empty() { None } else { Some(board) },
            active_opponents: rng.random_range(1..=5usize),
            seat_position: Some(rng.random_range(0..=5u8)),
            table_bb: BIG_BLIND,
            my_chips,
            opp_chips,
            from_subgame: round >= ROUND_TURN && rng.random_bool(0.4),
            my_player: Some(rng.random_range(0..=1usize)),
            history: None,
            icm_bubble_factor: None,
            from_preflop_6max: false,
            from_preflop_hu: false,
            ..Default::default()
        };

        let (chosen, trace) = tracker.select_action_traced(&req, &mut rng);
        assert!(
            legal.contains(&chosen),
            "case {case_idx}: chosen action {chosen} must belong to legal {legal:?} (round={round})"
        );
        assert_eq!(trace.final_action, chosen);
        assert_eq!(trace.round, round);
        assert!(trace.pot_odds_bps <= 10_000);
    }
}

#[test]
fn prop_compact_strategy_quantize_cbin_and_lookup_parity() {
    let mut rng = SmallRng::seed_from_u64(0xC0FF_EE00_4242);

    /* 1. Quantization simplex preservation & bounded error across 1,000 random distributions. */
    for case_idx in 0..1_000usize {
        let mut raw = [0.0f64; HOLDEM_NUM_ACTIONS];
        let mut total = 0.0f64;
        for slot in &mut raw {
            let v: f64 = if rng.random_bool(0.75) {
                rng.random_range(0.0..=1.0)
            } else {
                0.0
            };
            *slot = v;
            total += v;
        }
        if total <= 1e-12 {
            raw[1] = 1.0;
        } else {
            for slot in &mut raw {
                *slot /= total;
            }
        }
        let q = quantize_probs(&raw);
        let deq = dequantize_probs(q);
        let deq_sum: f64 = deq.iter().sum();
        assert!(
            (deq_sum - 1.0).abs() < 1e-3,
            "case {case_idx}: dequantized sum {deq_sum} drifted from 1.0"
        );
        for a in 0..HOLDEM_NUM_ACTIONS {
            assert!(
                (deq[a] - raw[a]).abs() <= 0.002,
                "case {case_idx} action {a}: error exceeded quantization tolerance ({} vs {})",
                deq[a],
                raw[a]
            );
        }
    }

    /* 2. .cbin (LPCM0001) with embedded StrategyLookupIndex save/load + StrategySource decision. */
    let mut map: HashMap<String, [f64; HOLDEM_NUM_ACTIONS]> = HashMap::new();
    let mut idx_builder = StrategyIndexBuilder::new();
    for b in 0..=BUCKET_MAX {
        let key_f = format!("P:rc|F:B{b}/c");
        let probs_f = [0.05, 0.45, 0.25, 0.15, 0.05, 0.0, 0.0, 0.05];
        idx_builder.observe(&key_f, &probs_f);
        map.insert(key_f, probs_f);
    }
    let mut pf_names = HashSet::new();
    'outer: for (i, &c1) in ALL_52_CARDS.iter().enumerate() {
        for &c2 in ALL_52_CARDS.iter().skip(i + 1) {
            let (_, name) = preflop_bucket(c1, c2);
            if pf_names.insert(name) && pf_names.len() == 40 {
                break 'outer;
            }
        }
    }
    for name in pf_names {
        let key_p = format!("P:{name}/");
        let probs_p = [0.10, 0.40, 0.30, 0.10, 0.05, 0.0, 0.0, 0.05];
        idx_builder.observe(&key_p, &probs_p);
        map.insert(key_p, probs_p);
    }

    let compact = CompactStrategy::from_string_map(&map);
    let index = idx_builder.build();

    let tmp = TempFile::new("prop_compact_cbin", "cbin");
    let path = tmp.path_str();
    let written = compact
        .save_cbin_with_index(path, Some(&index))
        .expect("cbin write must succeed");
    assert_eq!(written, map.len());

    let (loaded, loaded_idx) =
        CompactStrategy::load_cbin_with_index(path).expect("cbin reload must succeed");
    let (loaded_any, _loaded_any_idx) =
        CompactStrategy::load_any_with_index(path).expect("load_any must load cbin");
    assert_eq!(loaded.len(), map.len());
    assert_eq!(loaded_any.len(), map.len());
    let idx_ref = loaded_idx.expect("embedded index should be present");

    for (k, expected) in &map {
        let got_key = loaded.get_by_key(k).expect("key lookup must hit");
        let got_hash = loaded
            .get_by_hash(hash_from_infoset_key_str(k))
            .expect("hash lookup must hit");
        for a in 0..HOLDEM_NUM_ACTIONS {
            assert!((got_key[a] - expected[a]).abs() <= 0.002);
            assert!((got_hash[a] - expected[a]).abs() <= 0.002);
        }
    }

    let req = LiveDecisionRequest {
        hole: [
            Card::new(Rank::Ace, Suit::Spades),
            Card::new(Rank::King, Suit::Hearts),
        ],
        board: &[
            Card::new(Rank::Ace, Suit::Clubs),
            Card::new(Rank::Seven, Suit::Diamonds),
            Card::new(Rank::Two, Suit::Spades),
        ],
        legal: &["check".into(), "raise".into(), "all_in".into()],
        to_call: 0,
        pot: BIG_BLIND * 4,
        my_chips: STACK_SIZE,
        opp_chips: Some(STACK_SIZE),
        strategy_index: Some(&idx_ref),
        ..Default::default()
    };
    let tracker = OpponentTracker::new();
    let (action_str, amount, trace) =
        decide_action_traced(&req, as_strategy_source(&loaded), &tracker, None);
    assert!(
        ["check", "raise", "all_in"].contains(&action_str.as_str()),
        "Unexpected live action {action_str} ({amount})"
    );
    assert_eq!(trace.round, ROUND_FLOP);
}

#[test]
fn test_compact_strategy_mmap_v2_and_legacy_v1() {
    let mut map: HashMap<String, [f64; HOLDEM_NUM_ACTIONS]> = HashMap::new();
    map.insert(
        "P:AA/".to_string(),
        [0.0, 0.2, 0.5, 0.2, 0.1, 0.0, 0.0, 0.0],
    );
    map.insert(
        "P:KK/".to_string(),
        [0.0, 0.3, 0.5, 0.1, 0.1, 0.0, 0.0, 0.0],
    );
    map.insert(
        "P:rc|F:B50/c".to_string(),
        [0.0, 0.5, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0],
    );

    let compact = CompactStrategy::from_string_map(&map);
    let tmp = TempFile::new("compact_mmap_v3", "cbin");
    compact
        .save_cbin(tmp.path_str())
        .expect("LPCM0003 cbin save must succeed");

    let (loaded_mmap, idx_opt) =
        CompactStrategy::load_cbin_mmap_with_index(tmp.path_str()).expect("mmap load must succeed");
    assert!(idx_opt.is_none());
    #[cfg(all(unix, target_endian = "little"))]
    assert!(
        loaded_mmap.is_mmap(),
        "LPCM0003 non-empty cbin should map zero-copy on little-endian Unix"
    );
    let cloned_mmap = loaded_mmap.clone();
    assert_eq!(loaded_mmap.len(), map.len());
    assert_eq!(cloned_mmap.len(), map.len());
    for (k, expected) in &map {
        let got_mmap = cloned_mmap.get_by_key(k).expect("cloned mmap must hit");
        for a in 0..HOLDEM_NUM_ACTIONS {
            assert!((got_mmap[a] - expected[a]).abs() <= 0.002);
        }
    }

    /* Legacy LPCM0001 format compatibility (including 6 -> 8 ALL_IN index remap) */
    let legacy_tmp = TempFile::new("prop_compact_legacy", "cbin");
    let mut legacy_bytes = Vec::new();
    legacy_bytes.extend_from_slice(COMPACT_MAGIC);
    legacy_bytes.extend_from_slice(&2u64.to_le_bytes());
    legacy_bytes.push(0u8);
    let h1 = hash_from_infoset_key_str("P:AA/");
    let h2 = hash_from_infoset_key_str("P:KK/");
    let (lo_h, hi_h) = if h1 < h2 { (h1, h2) } else { (h2, h1) };
    legacy_bytes.extend_from_slice(&lo_h.to_le_bytes());
    legacy_bytes.extend_from_slice(&hi_h.to_le_bytes());
    for _ in 0..2 {
        for q in [0u16, 0, 0, 0, 0, 65_535] {
            legacy_bytes.extend_from_slice(&q.to_le_bytes());
        }
    }
    std::fs::write(legacy_tmp.path_str(), &legacy_bytes).expect("write legacy cbin");
    let (leg_owned, _) =
        CompactStrategy::load_cbin_with_index(legacy_tmp.path_str()).expect("legacy owned read");
    let (leg_mmap, _) = CompactStrategy::load_cbin_mmap_with_index(legacy_tmp.path_str())
        .expect("legacy mmap fallback read");
    assert_eq!(leg_owned.len(), 2);
    assert_eq!(leg_mmap.len(), 2);
    assert!(!leg_mmap.is_mmap());
    let remapped = leg_mmap.get_by_hash(lo_h).expect("legacy hash hit");
    assert!(
        (remapped[ALL_IN as usize] - 1.0).abs() < 0.002 && remapped[5].abs() < 1e-6,
        "LPCM0001 ALL_IN index 5 must remap to index 7: {remapped:?}"
    );
}

#[test]
fn test_session_controller_lifecycle_dedup_walk_and_showdown() {
    /* 1. WsServerEvent parsing across active state, terminal waiting/showdown, error, and other. */
    let active_json = json!({
        "phase": "preflop",
        "hand_id": 42,
        "pot": 300,
        "current_bet": 200,
        "big_blind": 200,
        "small_blind": 100,
        "active_player_id": "hero",
        "dealer_seat": 0,
        "board": [],
        "legal_actions": ["fold", "call", "raise"],
        "min_raise": 400,
        "players": [
            {
                "id": "hero",
                "seat": 0,
                "chips": 19_900,
                "current_bet": 100,
                "folded": false,
                "all_in": false,
                "hole": ["As", "Kd"]
            },
            {
                "id": "villain",
                "seat": 1,
                "chips": 19_800,
                "current_bet": 200,
                "folded": false,
                "all_in": false
            }
        ]
    });

    let active_evt =
        WsServerEvent::parse(&active_json.to_string()).expect("active payload must parse");
    assert!(matches!(
        active_evt,
        WsServerEvent::ActiveState { hand_id: 42, .. }
    ));

    let term_evt = WsServerEvent::parse(
        &json!({
            "phase": "waiting",
            "hand_id": 42,
            "players": [
                {"id": "hero", "chips": 20_100},
                {"id": "villain", "chips": 19_900}
            ]
        })
        .to_string(),
    )
    .expect("waiting payload must parse");
    assert!(matches!(
        term_evt,
        WsServerEvent::Terminal {
            phase: TerminalPhase::Waiting,
            hand_id: 42,
            player_count: 2,
            ..
        }
    ));

    let showdown_evt = WsServerEvent::parse(
        &json!({
            "phase": "showdown",
            "hand_id": 42,
            "players": [
                {"id": "hero", "chips": 20_300, "cards": ["As", "Kd"], "folded": false},
                {"id": "villain", "chips": 19_700, "cards": ["Qc", "Jd"], "folded": false}
            ]
        })
        .to_string(),
    )
    .expect("showdown payload must parse");
    assert!(matches!(
        showdown_evt,
        WsServerEvent::Terminal {
            phase: TerminalPhase::Showdown,
            hand_id: 42,
            ..
        }
    ));

    let err_evt = WsServerEvent::parse(&json!({"error": "invalid bet"}).to_string())
        .expect("error payload must parse");
    assert!(matches!(err_evt, WsServerEvent::ServerError { .. }));

    let other_evt = WsServerEvent::parse(&json!({"ping": true}).to_string())
        .expect("unknown payload must parse as Other");
    assert!(matches!(other_evt, WsServerEvent::Other { .. }));

    /* 2. SessionController turn -> dedup -> showdown -> dirty profile drain. */
    let mut ctrl = SessionController::new(
        "hero".to_string(),
        "/tmp/lil_poker_nonexistent_prop_profiles.json",
        GuardTuning::default(),
    );

    let step1 = ctrl.process_server_event(&active_evt);
    let ctx = match step1 {
        ControllerStep::DecisionRequired(ctx) => ctx,
        other => panic!("Expected DecisionRequired, got {other:?}"),
    };
    assert_eq!(ctx.snapshot.to_call, 100);
    ctrl.record_accepted_bot_action("call", 100, &ctx.snapshot);

    let dup_step = ctrl.process_server_event(&active_evt);
    assert!(
        matches!(dup_step, ControllerStep::Ignore),
        "Identical turn state after accepted action must dedup to Ignore"
    );

    let sd_step = ctrl.process_server_event(&showdown_evt);
    assert!(matches!(
        sd_step,
        ControllerStep::Terminal { start_room: false }
    ));

    let waiting_step = ctrl.process_server_event(&term_evt);
    assert!(matches!(
        waiting_step,
        ControllerStep::Terminal { start_room: true }
    ));

    let dirty = ctrl.drain_dirty_profiles();
    assert!(
        !dirty.is_empty(),
        "Showdown should mark at least one opponent profile dirty"
    );

    /* 3. Jittered backoff stays within strict bounds and caps base at 30s. */
    for attempt in 0..10u32 {
        for seed in [0u64, 1, 42, u64::MAX] {
            let delay = compute_backoff_delay(attempt, seed);
            assert!(delay >= Duration::from_millis(500));
            assert!(delay <= Duration::from_secs(36));
        }
    }
    let _ = HashSet::<String>::new();
}

#[test]
fn test_guard_tuning_json_roundtrip_domain_newtypes_and_logging() {
    /* 1. GuardTuning save/load roundtrip and partial JSON default hydration. */
    let tmp = TempFile::new("guard_tuning_roundtrip", "json");
    let path = tmp.path_str();
    let default_tuning = GuardTuning::default();
    default_tuning
        .save_to_json(path)
        .expect("GuardTuning::save_to_json must succeed");
    let loaded =
        GuardTuning::load_from_json(path).expect("GuardTuning::load_from_json must succeed");
    assert_eq!(
        serde_json::to_value(default_tuning).expect("serialize default"),
        serde_json::to_value(loaded).expect("serialize loaded")
    );

    let partial: GuardTuning = serde_json::from_str("{}").expect("empty JSON hydrates defaults");
    assert_eq!(
        serde_json::to_value(default_tuning).expect("serialize default"),
        serde_json::to_value(partial).expect("serialize partial")
    );

    /* 2. Domain newtypes & PokerError invariants. */
    let c = Chips::new(400);
    assert_eq!(c.as_i32(), 400);
    assert_eq!(
        c.to_bb(Chips::new(BIG_BLIND)),
        BigBlinds::new(400 / BIG_BLIND)
    );
    let bb = BigBlinds::new(12);
    assert_eq!(bb.as_i32(), 12);

    for raw in ROUND_PREFLOP..=ROUND_RIVER {
        let street = Street::from_round(raw).expect("valid Hold'em street");
        assert_eq!(street.as_u8(), raw);
    }
    assert!(Street::from_round(0).is_none());
    assert!(Street::from_round(5).is_none());

    for raw in 0..HOLDEM_NUM_ACTIONS as u8 {
        let act = HoldemAction::from_code(raw).expect("valid Hold'em action");
        assert_eq!(act.as_u8(), raw);
    }
    assert!(HoldemAction::from_code(99).is_none());

    assert!(LeducRound::from_u8(0).is_none());
    assert_eq!(LeducRound::from_u8(1).map(LeducRound::as_u8), Some(1));
    assert_eq!(LeducRound::from_u8(2).map(LeducRound::as_u8), Some(2));
    assert!(LeducRound::from_u8(3).is_none());

    let timeout_err = PokerError::Timeout("ws ping elapsed".to_string());
    assert!(timeout_err.to_string().contains("ws ping elapsed"));
    assert!(GuardTuning::load_from_json("/tmp/definitely_missing_tuning_987654.json").is_err());

    /* 3. Leduc VanillaCFRSolver fixed-array export simplex invariant. */
    let mut vanilla = VanillaCFRSolver::new(true);
    vanilla.train(60);
    let strat_arr = vanilla.export_strategy_arr();
    assert!(!strat_arr.is_empty());
    for (k, probs) in &strat_arr {
        let s: f64 = probs.iter().sum();
        assert!(
            (s - 1.0).abs() < 1e-6,
            "Leduc infoset {k} probabilities must sum to 1.0, got {s}"
        );
    }

    /* 4. Tracing log level parser and idempotent init. */
    assert_eq!(parse_log_level("trace"), tracing::Level::TRACE);
    assert_eq!(parse_log_level("DEBUG"), tracing::Level::DEBUG);
    assert_eq!(parse_log_level("warn"), tracing::Level::WARN);
    assert_eq!(parse_log_level("warning"), tracing::Level::WARN);
    assert_eq!(parse_log_level("error"), tracing::Level::ERROR);
    assert_eq!(parse_log_level("anything_else"), tracing::Level::INFO);
    init_logging(tracing::Level::INFO, LogFormat::Pretty);
    init_logging(tracing::Level::WARN, LogFormat::Json);
}

#[test]
fn test_guard_tuner_smoke_and_bounds() {
    let res = run_guard_tuning_optimizer(&GuardTunerConfig {
        strategy_path: "",
        deals_per_archetype: 4,
        rounds: 1,
        seed: 2026,
        quiet: true,
        ..Default::default()
    });
    assert!(res.evaluations >= 1);
    assert!(res.baseline_bb100.is_finite());
    assert!(res.best_bb100.is_finite());
    assert!(res.best_bb100 >= res.baseline_bb100);
    assert!((15..=50).contains(&res.best_tuning.shove_allin_bb_mult));

    let tmp = TempFile::new("guard_tuner_best", "json");
    res.best_tuning
        .save_to_json(tmp.path_str())
        .expect("save tuned config");
    let reloaded = GuardTuning::load_from_json(tmp.path_str()).expect("reload tuned config");
    assert_eq!(reloaded, res.best_tuning);
}
