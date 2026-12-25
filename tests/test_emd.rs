use std::sync::Arc;

use lil_poker_mccfr::{
    cfr::{
        EMD_MAGIC, EmdAbstraction, EmdTrainConfig, HoldemMCCFRSolver,
        abstraction::{
            EXACT_CANONICAL_FLOPS, FlopEmdLut, canonical_flop_code, decode_flop_code,
            enumerate_canonical_flops, extract_postflop_features_for_board,
            get_holdem_infoset_key_emd_with_bucket, hash_from_infoset_key_str, infoset_key_street,
        },
        fallback::lookup_strategy_source_hierarchical_with_stack,
    },
    game::{
        config::{
            ALL_IN, CALL_CHECK, HOLDEM_NUM_ACTIONS, NUM_EMD_BUCKETS, RAISE_HALF_POT, RAISE_MIN,
            ROUND_FLOP, ROUND_RIVER, ROUND_TURN,
        },
        holdem::{ALL_52_CARDS, Card, Rank, RoundHistory, Suit},
    },
    sim::{COMPACT_MAGIC_V5, CompactStrategy},
};
use rand::{RngExt, SeedableRng, rngs::SmallRng};

const SUIT_PERMS: [[usize; 4]; 24] = [
    [0, 1, 2, 3],
    [0, 1, 3, 2],
    [0, 2, 1, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
    [0, 3, 2, 1],
    [1, 0, 2, 3],
    [1, 0, 3, 2],
    [1, 2, 0, 3],
    [1, 2, 3, 0],
    [1, 3, 0, 2],
    [1, 3, 2, 0],
    [2, 0, 1, 3],
    [2, 0, 3, 1],
    [2, 1, 0, 3],
    [2, 1, 3, 0],
    [2, 3, 0, 1],
    [2, 3, 1, 0],
    [3, 0, 1, 2],
    [3, 0, 2, 1],
    [3, 1, 0, 2],
    [3, 1, 2, 0],
    [3, 2, 0, 1],
    [3, 2, 1, 0],
];

fn suit_from_idx(idx: usize) -> Suit {
    match idx {
        0 => Suit::Clubs,
        1 => Suit::Diamonds,
        2 => Suit::Hearts,
        _ => Suit::Spades,
    }
}

fn permute_card(c: Card, perm: [usize; 4]) -> Card {
    Card::new(c.rank, suit_from_idx(perm[c.suit as usize]))
}

#[test]
fn test_canonical_flop_orbit_count_and_suit_isomorphism() {
    let codes = enumerate_canonical_flops();
    assert_eq!(codes.len(), EXACT_CANONICAL_FLOPS);

    /* Roundtrip decode -> re-encode on representative codes. */
    for &idx in &[0usize, 17, 10_000, codes.len() / 2, codes.len() - 1] {
        let code = codes[idx];
        let (hole, board) = decode_flop_code(code);
        assert_eq!(canonical_flop_code(hole, board), code);
    }

    /* All 24 suit permutations must yield identical canonical flop codes across 200 random deals. */
    let mut rng = SmallRng::seed_from_u64(42);
    for _ in 0..200 {
        let mut used = 0u64;
        let mut picked = [ALL_52_CARDS[0]; 5];
        let mut got = 0usize;
        while got < 5 {
            let id = rng.random_range(0..52);
            let bit = 1u64 << id;
            if (used & bit) == 0 {
                used |= bit;
                picked[got] = ALL_52_CARDS[id];
                got += 1;
            }
        }
        let hole = [picked[0], picked[1]];
        let board = [picked[2], picked[3], picked[4]];
        let base_code = canonical_flop_code(hole, board);
        for perm in SUIT_PERMS {
            let ph = [permute_card(hole[0], perm), permute_card(hole[1], perm)];
            let pb = [
                permute_card(board[0], perm),
                permute_card(board[1], perm),
                permute_card(board[2], perm),
            ];
            assert_eq!(canonical_flop_code(ph, pb), base_code);
        }
    }

    /* Pocket pair on paired board invariance check. */
    let pp_hole = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::Ace, Suit::Clubs),
    ];
    let pp_board = [
        Card::new(Rank::King, Suit::Hearts),
        Card::new(Rank::King, Suit::Spades),
        Card::new(Rank::Two, Suit::Diamonds),
    ];
    let pp_base = canonical_flop_code(pp_hole, pp_board);
    for perm in SUIT_PERMS {
        let ph = [
            permute_card(pp_hole[0], perm),
            permute_card(pp_hole[1], perm),
        ];
        let pb = [
            permute_card(pp_board[0], perm),
            permute_card(pp_board[1], perm),
            permute_card(pp_board[2], perm),
        ];
        assert_eq!(canonical_flop_code(ph, pb), pp_base);
    }

    /* Prefix-indexed FlopEmdLut lookup parity. */
    let sample_codes: Vec<u32> = codes.iter().copied().step_by(1000).collect();
    let sample_buckets: Vec<u8> = (0..sample_codes.len()).map(|i| (i % 200) as u8).collect();
    let lut = FlopEmdLut::from_sorted_codes_and_buckets(&sample_codes, &sample_buckets);
    for (&code, &expected) in sample_codes.iter().zip(sample_buckets.iter()).take(64) {
        let (h, b) = decode_flop_code(code);
        assert_eq!(lut.lookup(h, b), expected);
    }
}

#[test]
fn test_turn_and_river_features_suit_isomorphism() {
    let cases: [([Card; 2], Vec<Card>); 10] = [
        /* Turn: high card / air */
        (
            [
                Card::new(Rank::Seven, Suit::Clubs),
                Card::new(Rank::Two, Suit::Diamonds),
            ],
            vec![
                Card::new(Rank::Ace, Suit::Spades),
                Card::new(Rank::King, Suit::Hearts),
                Card::new(Rank::Queen, Suit::Diamonds),
                Card::new(Rank::Four, Suit::Clubs),
            ],
        ),
        /* Turn: nut flush draw + straight draw combo */
        (
            [
                Card::new(Rank::Ace, Suit::Hearts),
                Card::new(Rank::King, Suit::Hearts),
            ],
            vec![
                Card::new(Rank::Queen, Suit::Hearts),
                Card::new(Rank::Jack, Suit::Hearts),
                Card::new(Rank::Three, Suit::Clubs),
                Card::new(Rank::Two, Suit::Diamonds),
            ],
        ),
        /* Turn: one pair */
        (
            [
                Card::new(Rank::Ace, Suit::Spades),
                Card::new(Rank::Ten, Suit::Clubs),
            ],
            vec![
                Card::new(Rank::Ace, Suit::Diamonds),
                Card::new(Rank::Eight, Suit::Hearts),
                Card::new(Rank::Five, Suit::Clubs),
                Card::new(Rank::Two, Suit::Spades),
            ],
        ),
        /* Turn: set / trips */
        (
            [
                Card::new(Rank::Nine, Suit::Clubs),
                Card::new(Rank::Nine, Suit::Spades),
            ],
            vec![
                Card::new(Rank::Nine, Suit::Hearts),
                Card::new(Rank::King, Suit::Diamonds),
                Card::new(Rank::Six, Suit::Clubs),
                Card::new(Rank::Three, Suit::Hearts),
            ],
        ),
        /* River: two pair */
        (
            [
                Card::new(Rank::King, Suit::Spades),
                Card::new(Rank::Queen, Suit::Diamonds),
            ],
            vec![
                Card::new(Rank::King, Suit::Hearts),
                Card::new(Rank::Queen, Suit::Clubs),
                Card::new(Rank::Nine, Suit::Spades),
                Card::new(Rank::Four, Suit::Diamonds),
                Card::new(Rank::Two, Suit::Hearts),
            ],
        ),
        /* River: wheel straight */
        (
            [
                Card::new(Rank::Five, Suit::Clubs),
                Card::new(Rank::Four, Suit::Diamonds),
            ],
            vec![
                Card::new(Rank::Ace, Suit::Hearts),
                Card::new(Rank::Two, Suit::Spades),
                Card::new(Rank::Three, Suit::Clubs),
                Card::new(Rank::King, Suit::Diamonds),
                Card::new(Rank::Ten, Suit::Hearts),
            ],
        ),
        /* River: nut flush */
        (
            [
                Card::new(Rank::Ace, Suit::Spades),
                Card::new(Rank::Nine, Suit::Spades),
            ],
            vec![
                Card::new(Rank::King, Suit::Spades),
                Card::new(Rank::Seven, Suit::Spades),
                Card::new(Rank::Four, Suit::Spades),
                Card::new(Rank::Two, Suit::Clubs),
                Card::new(Rank::Jack, Suit::Hearts),
            ],
        ),
        /* River: full house */
        (
            [
                Card::new(Rank::Jack, Suit::Clubs),
                Card::new(Rank::Jack, Suit::Hearts),
            ],
            vec![
                Card::new(Rank::Jack, Suit::Diamonds),
                Card::new(Rank::Six, Suit::Spades),
                Card::new(Rank::Six, Suit::Clubs),
                Card::new(Rank::Two, Suit::Hearts),
                Card::new(Rank::Nine, Suit::Diamonds),
            ],
        ),
        /* River: quads */
        (
            [
                Card::new(Rank::Eight, Suit::Clubs),
                Card::new(Rank::Eight, Suit::Diamonds),
            ],
            vec![
                Card::new(Rank::Eight, Suit::Hearts),
                Card::new(Rank::Eight, Suit::Spades),
                Card::new(Rank::Ace, Suit::Clubs),
                Card::new(Rank::Three, Suit::Diamonds),
                Card::new(Rank::Two, Suit::Hearts),
            ],
        ),
        /* River: nut-flush blocker on 4-flush board */
        (
            [
                Card::new(Rank::Ace, Suit::Diamonds),
                Card::new(Rank::Three, Suit::Clubs),
            ],
            vec![
                Card::new(Rank::King, Suit::Diamonds),
                Card::new(Rank::Queen, Suit::Diamonds),
                Card::new(Rank::Eight, Suit::Diamonds),
                Card::new(Rank::Five, Suit::Diamonds),
                Card::new(Rank::Two, Suit::Hearts),
            ],
        ),
    ];

    for (hole, board) in cases {
        let base_feat = extract_postflop_features_for_board(hole, &board);
        assert!(base_feat.iter().all(|v| v.is_finite()));
        for perm in SUIT_PERMS {
            let ph = [permute_card(hole[0], perm), permute_card(hole[1], perm)];
            let pb: Vec<Card> = board.iter().map(|&c| permute_card(c, perm)).collect();
            let pf = extract_postflop_features_for_board(ph, &pb);
            for (i, (&a, &b)) in base_feat.iter().zip(pf.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "feature[{i}] must be bit-identical under suit permutation {perm:?}"
                );
            }
        }
    }
}

#[test]
fn test_emd_roundtrip_mccfr_cbin_v4_ckpt_v3_and_lookup() {
    /* 1. Verify :E infoset key street detection and FNV-1a hash parity. */
    let mut hist = [RoundHistory::new(); 4];
    hist[0].push(RAISE_MIN);
    hist[0].push(CALL_CHECK);
    hist[1].push(CALL_CHECK);
    hist[1].push(RAISE_HALF_POT);
    hist[2].push(CALL_CHECK);
    hist[3].push(ALL_IN);

    let k_flop = get_holdem_infoset_key_emd_with_bucket(7, ROUND_FLOP, &hist);
    let k_turn = get_holdem_infoset_key_emd_with_bucket(42, ROUND_TURN, &hist);
    let k_river = get_holdem_infoset_key_emd_with_bucket(199, ROUND_RIVER, &hist);
    assert_eq!(k_flop, "F:E007/ch");
    assert_eq!(k_turn, "T:E042/c");
    assert_eq!(k_river, "R:E199/a");
    assert_eq!(infoset_key_street(&k_flop), ROUND_FLOP);
    assert_eq!(infoset_key_street(&k_turn), ROUND_TURN);
    assert_eq!(infoset_key_street(&k_river), ROUND_RIVER);
    assert_eq!(infoset_key_street("S45|P:rc|F:E015/c"), ROUND_FLOP);
    assert_eq!(infoset_key_street("S25|P:rc|F:cr|T:E120/h"), ROUND_TURN);
    assert_eq!(infoset_key_street("S15|R:E003/a"), ROUND_RIVER);
    assert_ne!(
        hash_from_infoset_key_str("F:E007/ch"),
        hash_from_infoset_key_str("F:B07/ch")
    );

    /* 2. Train a fast mini EMD abstraction (Turn/River + Flop canonical LUT), save/load LPEM0001. */
    let emd_cfg = EmdTrainConfig {
        max_flops: 4_000,
        flop_rollouts: 4,
        flop_opps: 8,
        turn_samples: 2_000,
        turn_opps: 16,
        river_samples: 2_000,
        kmeans_iters: 6,
        mlp_epochs: 20,
        threads: 4,
        seed: 7,
    };
    let (trained_emd, report) = lil_poker_mccfr::cfr::train_emd_abstraction(&emd_cfg);
    assert_eq!(trained_emd.num_buckets(), NUM_EMD_BUCKETS);
    assert_eq!(report.flop.samples, 4_000);

    let tmp_dir = std::env::temp_dir();
    let emd_path = tmp_dir.join(format!("lil_emd_test_{}.bin", std::process::id()));
    let cbin_path = tmp_dir.join(format!("lil_emd_test_{}.cbin", std::process::id()));
    let ckpt_path = tmp_dir.join(format!("lil_emd_test_{}.ckpt", std::process::id()));
    let emd_str = emd_path.to_string_lossy().into_owned();
    let cbin_str = cbin_path.to_string_lossy().into_owned();
    let ckpt_str = ckpt_path.to_string_lossy().into_owned();

    trained_emd.save_to_file(&emd_str).expect("save LPEM0001");
    let raw_magic = std::fs::read(&emd_path).expect("read LPEM0001 magic");
    assert_eq!(&raw_magic[..8], EMD_MAGIC);

    let loaded_emd = EmdAbstraction::load_from_file(&emd_str).expect("load LPEM0001");
    let aa = [
        Card::new(Rank::Ace, Suit::Spades),
        Card::new(Rank::Ace, Suit::Hearts),
    ];
    let air = [
        Card::new(Rank::Seven, Suit::Clubs),
        Card::new(Rank::Two, Suit::Diamonds),
    ];
    let flop_b = [
        Card::new(Rank::King, Suit::Clubs),
        Card::new(Rank::Nine, Suit::Diamonds),
        Card::new(Rank::Four, Suit::Hearts),
    ];
    let turn_b = [
        Card::new(Rank::King, Suit::Clubs),
        Card::new(Rank::Nine, Suit::Diamonds),
        Card::new(Rank::Four, Suit::Hearts),
        Card::new(Rank::Three, Suit::Spades),
    ];
    let river_b = [
        Card::new(Rank::King, Suit::Clubs),
        Card::new(Rank::Nine, Suit::Diamonds),
        Card::new(Rank::Four, Suit::Hearts),
        Card::new(Rank::Three, Suit::Spades),
        Card::new(Rank::Jack, Suit::Diamonds),
    ];
    assert_eq!(
        trained_emd.bucket(ROUND_FLOP, aa, &flop_b),
        loaded_emd.bucket(ROUND_FLOP, aa, &flop_b)
    );
    assert_eq!(
        trained_emd.bucket(ROUND_TURN, aa, &turn_b),
        loaded_emd.bucket(ROUND_TURN, aa, &turn_b)
    );
    assert_eq!(
        trained_emd.bucket(ROUND_RIVER, aa, &river_b),
        loaded_emd.bucket(ROUND_RIVER, aa, &river_b)
    );
    assert!(
        loaded_emd.bucket(ROUND_RIVER, aa, &river_b)
            > loaded_emd.bucket(ROUND_RIVER, air, &river_b),
        "AA overpair must rank in a higher river OCHS cluster than 72o air"
    );

    let emd_arc = Arc::new(loaded_emd);
    let _ = EmdAbstraction::init_global(Arc::clone(&emd_arc));

    /* 3. Run mini EMD HoldemMCCFRSolver -> self-contained LPCM0005 (mmap) + LPCK0003 resume & mismatch guard. */
    let solver_emd = HoldemMCCFRSolver::with_options(true, true, true, 65_536, 128)
        .with_emd_abstraction(Arc::clone(&emd_arc));
    solver_emd.train(20_000, 4, 0);
    assert!(solver_emd.num_infosets() > 0);
    let saved_cbin = solver_emd
        .save_compact_strategy_to_file(&cbin_str, false, 0)
        .expect("save LPCM0005");
    assert!(saved_cbin > 0);
    let cbin_bytes = std::fs::read(&cbin_path).expect("read LPCM0005 header");
    assert_eq!(&cbin_bytes[..8], COMPACT_MAGIC_V5);

    /* Remove external LPEM0001 file before loading LPCM0005 to prove self-contained loading. */
    let _ = std::fs::remove_file(&emd_path);
    let (compact_emd, idx_opt) =
        CompactStrategy::load_cbin_mmap_with_index(&cbin_str).expect("load LPCM0005 mmap");
    assert!(compact_emd.is_emd());
    assert!(compact_emd.emd_table().is_some());
    let idx = idx_opt.expect("embedded EMD fallback index");
    assert!(idx.is_emd());
    assert_eq!(idx.bucket_count(), NUM_EMD_BUCKETS);

    let mut query_hist = [RoundHistory::new(); 4];
    query_hist[0].push(RAISE_MIN);
    query_hist[0].push(CALL_CHECK);
    let looked = lookup_strategy_source_hierarchical_with_stack(
        &compact_emd,
        &aa,
        &flop_b,
        ROUND_FLOP,
        &query_hist,
        100,
    );
    assert!(looked.is_none_or(
        |p| p.len() == HOLDEM_NUM_ACTIONS && p.iter().all(|v| v.is_finite() && *v >= 0.0)
    ));
    assert!(compact_emd.is_emd());
    assert!(compact_emd.emd_table().is_some());

    /* Verify exact LPCK0003 resume into EMD succeeds and mismatch into rule-based fails cleanly. */
    solver_emd
        .save_raw_checkpoint(&ckpt_str)
        .expect("save LPCK0003");
    let mut resume_emd = HoldemMCCFRSolver::with_options(true, true, true, 65_536, 128)
        .with_emd_abstraction(Arc::clone(&emd_arc));
    let loaded_nodes = resume_emd
        .warm_start_from_file(&ckpt_str)
        .expect("resume EMD LPCK0003");
    assert_eq!(loaded_nodes, solver_emd.num_infosets());

    let mut resume_rule_based = HoldemMCCFRSolver::with_options(true, true, true, 65_536, 128);
    assert!(
        resume_rule_based.warm_start_from_file(&ckpt_str).is_err(),
        "rule-based solver must reject resuming an EMD checkpoint"
    );

    let _ = std::fs::remove_file(&cbin_path);
    let _ = std::fs::remove_file(&ckpt_path);
}
