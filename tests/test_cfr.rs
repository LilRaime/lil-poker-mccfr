#[path = "common/temp.rs"]
mod temp_helper;

use lil_poker_mccfr::{
    cfr::{
        HoldemMCCFRSolver, InfosetNode, StepResult, TrainState, VanillaCFRSolver,
        abstraction::{
            append_texture_to_key, compact_board_texture_char,
            get_holdem_infoset_key_rich_with_bucket, get_holdem_infoset_key_with_bucket,
            hash_from_infoset_key_str, hash_holdem_infoset_key_fast,
            hash_holdem_infoset_key_rich_fast, mix_stack_prefix_hash, mix_texture_hash,
            postflop_equity_bucket, preflop_bucket, stack_depth_prefix,
        },
        flat_table::{FlatInfosetTable, MAX_PROBE, slot_index_mix},
    },
    game::{
        config::{BIG_BLIND, HOLDEM_NUM_ACTIONS, ROUND_FLOP, ROUND_PREFLOP},
        holdem::TexasHoldemGame,
    },
    sim::{CompactStrategy, LeducStrategy, compute_exploitability},
};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use std::collections::HashMap;
use temp_helper::TempFile;

#[test]
fn test_cfr_plus_non_negative_regret_clamping() {
    let node = InfosetNode::new(4);

    /* Add negative regrets */
    node.update_regrets_cfr_plus(&[-10.0, -50.0, -100.0, -5.0]);

    /* Regrets must be floored at 0, so strategy must be uniform 0.25 */
    let strat = node.get_strategy();
    assert_eq!(strat, vec![0.25, 0.25, 0.25, 0.25]);

    /* Now add positive regret for action 1 (+20.0). Because floor was 0 (not -50),
    action 1 must immediately have positive regret! */
    node.update_regrets_cfr_plus(&[0.0, 20.0, 0.0, 0.0]);
    let strat2 = node.get_strategy();
    assert_eq!(
        strat2[1], 1.0,
        "Action 1 should have 100% prob immediately without negative debt!"
    );
}

#[test]
fn test_dcfr_regret_discounting() {
    let node = InfosetNode::new(3);

    /* Initial regrets: action 0 has +10.0, action 1 has -10.0, action 2 has 0.0 */
    node.update_regrets_dcfr(&[10.0, -10.0, 0.0], 1.0, 1.0);
    assert!((node.get_regret(0) - 10.0).abs() < 1e-4);
    assert!((node.get_regret(1) - (-10.0)).abs() < 1e-4);

    /* Apply DCFR step with pos_discount = 0.8, neg_discount = 0.5, delta = [0, 0, 0] */
    node.update_regrets_dcfr(&[0.0, 0.0, 0.0], 0.80, 0.50);
    /* Action 0 was +10.0 -> becomes 10.0 * 0.8 = 8.0 */
    assert!(
        (node.get_regret(0) - 8.0).abs() < 1e-4,
        "Positive regret discounted by 0.8"
    );
    /* Action 1 was -10.0 -> becomes -10.0 * 0.5 = -5.0 */
    assert!(
        (node.get_regret(1) - (-5.0)).abs() < 1e-4,
        "Negative regret discounted by 0.5"
    );
}

#[test]
fn test_train_state_incremental_hash_key_and_payoff_parity() {
    let mut rng = SmallRng::seed_from_u64(20_261_124);

    for ep in 0..1500usize {
        let stack_chips = match ep % 3 {
            0 => BIG_BLIND * 15,
            1 => BIG_BLIND * 30,
            _ => BIG_BLIND * 100,
        };
        let rich_history = (ep & 1) == 0;
        let use_texture = (ep % 4) < 2;

        let mut game = TexasHoldemGame::new_random_with_stack(&mut rng, stack_chips);
        let runout = *game.deck_remaining.peek5();
        let (pf0, pf_name0) = preflop_bucket(game.hole[0][0], game.hole[0][1]);
        let (pf1, pf_name1) = preflop_bucket(game.hole[1][0], game.hole[1][1]);
        let pf_idx = [pf0 as u8, pf1 as u8];
        let pf_names = [pf_name0, pf_name1];
        let mut ts = TrainState::new_hand(game.stack_size);

        while !game.is_terminal() {
            let mut g_acts = [0u8; HOLDEM_NUM_ACTIONS];
            let mut t_acts = [0u8; HOLDEM_NUM_ACTIONS];
            let gn = game.legal_actions_buf(&mut g_acts);
            let tn = ts.legal_actions_buf_for_board(game.stack_size, game.is_wet_flop, &mut t_acts);
            assert_eq!(gn, tn, "legal action count mismatch at ep {ep}");
            assert_eq!(&g_acts[..gn], &t_acts[..tn], "legal actions mismatch");
            assert_eq!(game.round, ts.round);
            assert_eq!(game.current_player(), ts.current_player as usize);
            assert_eq!(game.contributions, ts.contributions);

            let cp = game.current_player();
            let bucket = if game.round == ROUND_PREFLOP {
                pf_idx[cp]
            } else {
                postflop_equity_bucket(&game.hole[cp], &runout[..(game.round as usize + 1)]) as u8
            };
            let tex_char = if use_texture && game.round == ROUND_FLOP {
                Some(compact_board_texture_char(&runout[..3]))
            } else {
                None
            };
            let stack_prefix = stack_depth_prefix(game.stack_size / BIG_BLIND);

            let mut expected_hash = if rich_history {
                hash_holdem_infoset_key_rich_fast(bucket, game.round, &game.history)
            } else {
                hash_holdem_infoset_key_fast(bucket, game.round, &game.history)
            };
            if let Some(tc) = tex_char {
                expected_hash = mix_texture_hash(expected_hash, tc);
            }
            expected_hash = mix_stack_prefix_hash(expected_hash, stack_prefix);

            let fast_hash = ts.infoset_hash(bucket, tex_char, game.stack_size);
            assert_eq!(fast_hash, expected_hash, "incremental hash mismatch");

            let mut expected_key = if rich_history {
                get_holdem_infoset_key_rich_with_bucket(
                    &game.hole[cp],
                    bucket,
                    game.round,
                    &game.history,
                )
            } else {
                get_holdem_infoset_key_with_bucket(
                    &game.hole[cp],
                    bucket,
                    game.round,
                    &game.history,
                )
            };
            if let Some(tc) = tex_char {
                expected_key = append_texture_to_key(&expected_key, tc);
            }
            if !stack_prefix.is_empty() {
                expected_key = format!("{stack_prefix}{expected_key}");
            }

            let fast_key = ts.format_infoset_key(
                pf_names[cp],
                bucket,
                tex_char,
                game.stack_size,
                rich_history,
            );
            assert_eq!(fast_key, expected_key, "formatted infoset key mismatch");
            assert_eq!(
                hash_from_infoset_key_str(&fast_key),
                fast_hash,
                "key-to-hash roundtrip mismatch for {fast_key}"
            );

            let pick = rng.random_range(0..gn);
            let act = g_acts[pick];
            game = game.apply_action(act);
            match ts.step(act, game.stack_size, game.is_wet_flop, rich_history) {
                StepResult::Continue(next_ts) => {
                    assert!(!game.is_terminal(), "expected non-terminal game");
                    ts = next_ts;
                }
                StepResult::FoldWin {
                    loser_contrib,
                    loser,
                } => {
                    assert!(game.is_terminal(), "expected terminal fold");
                    let rets = game.get_returns();
                    assert!((rets[loser] - (-(loser_contrib as f64))).abs() < 1e-9);
                    assert!((rets[1 - loser] - (loser_contrib as f64)).abs() < 1e-9);
                    break;
                }
                StepResult::Showdown { contributions } => {
                    assert!(game.is_terminal(), "expected terminal showdown");
                    assert_eq!(contributions, game.contributions);
                    break;
                }
            }
        }
    }

    /* Verify FlatInfosetTable raw checkpoint lossless round-trip */
    let solver = HoldemMCCFRSolver::with_options(true, true, true, 262_144, 64)
        .with_multi_stack(true)
        .with_board_texture(true);
    solver.train(2_000, 2, 0);
    let ckpt = TempFile::new("test_flat_table_roundtrip", "ckpt");
    let saved_n = solver
        .save_raw_checkpoint(ckpt.path_str())
        .expect("save raw checkpoint");
    assert!(saved_n > 0);
    let before = solver.export_strategy();

    let mut solver2 = HoldemMCCFRSolver::with_options(true, true, true, 262_144, 64)
        .with_multi_stack(true)
        .with_board_texture(true);
    let loaded_n = solver2
        .warm_start_from_file(ckpt.path_str())
        .expect("load raw checkpoint");
    assert_eq!(loaded_n, saved_n);
    let after = solver2.export_strategy();
    assert_eq!(before.len(), after.len());
    for (k, before_probs) in &before {
        let after_probs = after.get(k).expect("missing key after ckpt restore");
        for (a, b) in before_probs.iter().zip(after_probs.iter()) {
            assert!(
                (a - b).abs() < 1e-9,
                "strategy mismatch on {k}: before={before_probs:?} vs after={after_probs:?}"
            );
        }
    }
}

#[test]
fn test_extended_mccfr_training_checkpoint_and_key_generation() {
    let solver = HoldemMCCFRSolver::with_options(true, true, true, 131_072, 64)
        .with_extended_abstraction(true);
    solver.train(12_000, 2, 0);

    let exported = solver.export_strategy();
    assert!(!exported.is_empty());
    assert!(
        exported.keys().any(|k| k.starts_with("S25|")),
        "extended training must generate S25| stack keys"
    );
    assert!(
        exported.keys().any(|k| k.starts_with("S45|")),
        "extended training must generate S45| stack keys"
    );
    assert!(
        exported.keys().any(
            |k| k.contains("T:B") && (k.contains("c/") || k.contains("p/") || k.contains("x/"))
        ),
        "extended training must generate c/p/x textured turn keys"
    );
    assert!(
        exported.keys().any(|k| {
            (88..=111).any(|b| {
                k.contains(&format!(":B{b}d/"))
                    || k.contains(&format!(":B{b}w/"))
                    || k.contains(&format!(":B{b}p/"))
                    || k.contains(&format!(":B{b}m/"))
                    || k.contains(&format!(":B{b}c/"))
                    || k.contains(&format!(":B{b}x/"))
                    || k.contains(&format!(":B{b}/"))
            })
        }),
        "extended training must emit extended bucket keys (B88..B111)"
    );

    let ckpt = TempFile::new("test_extended_flat_table_roundtrip", "ckpt");
    let saved_n = solver
        .save_raw_checkpoint(ckpt.path_str())
        .expect("save extended ckpt");
    let mut solver2 = HoldemMCCFRSolver::with_options(true, true, true, 131_072, 64)
        .with_extended_abstraction(true);
    let loaded_n = solver2
        .warm_start_from_file(ckpt.path_str())
        .expect("load extended ckpt");
    assert_eq!(loaded_n, saved_n);
    let after = solver2.export_strategy();
    assert_eq!(exported.len(), after.len());
}

#[test]
fn test_leduc_vanilla_cfr_plus_true_exploitability() {
    let uniform_nc = compute_exploitability(&HashMap::new());
    assert!(
        uniform_nc > 2.0,
        "Uniform Leduc strategy should have high NashConv, got {uniform_nc}"
    );

    let mut vanilla = VanillaCFRSolver::new(true);
    vanilla.train(2_000);
    let strat: LeducStrategy = vanilla
        .export_strategy()
        .into_iter()
        .map(|(k, v)| (k, [v[0], v[1], v[2]]))
        .collect();
    let nash_conv = compute_exploitability(&strat);
    assert!(
        (-1e-9..0.05).contains(&nash_conv),
        "Converged Vanilla CFR+ Leduc NashConv must be non-negative and < 0.05, got {nash_conv}"
    );
}

#[test]
fn test_holdem_mccfr_small_table_and_compact_export() {
    let solver = HoldemMCCFRSolver::with_options(true, true, true, 65_536, 64);
    solver.train(120, 4, 0);
    assert!(
        solver.num_infosets() > 50,
        "Multi-threaded Hold'em MCCFR should populate infosets, got {}",
        solver.num_infosets()
    );

    let tmp = TempFile::new("mccfr_compact_export", "cbin");
    let path_str = tmp.path_str();
    let written = solver
        .save_compact_strategy_to_file(path_str, false, 0)
        .expect("compact export must succeed");
    assert!(written > 50);

    let (compact, idx) =
        CompactStrategy::load_cbin_with_index(path_str).expect("compact load must succeed");
    assert_eq!(compact.len(), written);
    assert!(idx.is_some(), "cbin should embed StrategyLookupIndex");

    let exported = solver.export_strategy_f32();
    for (k, v) in exported.iter().take(64) {
        let h = hash_from_infoset_key_str(k);
        let got = compact
            .get_by_hash(h)
            .expect("every exported key hash must exist in CompactStrategy");
        for (a, &p) in v.iter().enumerate() {
            assert!(
                (got[a] - f64::from(p)).abs() <= 0.002,
                "quantized prob mismatch for {k} action {a}: {} vs {p}",
                got[a]
            );
        }
    }
}

#[test]
fn test_dcfr_neg_floor_and_preflop_batching() {
    let solver = HoldemMCCFRSolver::with_options(true, true, true, 65_536, 64)
        .with_dcfr_neg_floor(0.25)
        .with_strategy_delay_frac(0.25);
    assert!((solver.dcfr_neg_floor - 0.25).abs() < 1e-12);
    assert!((solver.strategy_delay_frac - 0.25).abs() < 1e-12);
    solver.train(400, 4, 0);
    assert!(solver.num_infosets() > 50);

    let exported = solver.export_strategy();
    assert!(
        exported.keys().any(|k| k.starts_with("P:")),
        "Should populate preflop infosets under batched DCFR"
    );
    for (k, probs) in &exported {
        let sum: f64 = probs.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-6,
            "Strategy {k} must sum to 1.0 under delayed averaging, got {sum}"
        );
    }

    let tmp = TempFile::new("dcfr_batched_mmap", "cbin");
    let written = solver
        .save_compact_strategy_to_file(tmp.path_str(), false, 0)
        .expect("compact export must succeed");
    assert!(written > 50);

    let (mmap_strat, _) =
        CompactStrategy::load_cbin_mmap_with_index(tmp.path_str()).expect("mmap load must succeed");
    assert_eq!(mmap_strat.len(), written);
    for k in exported.keys().take(16) {
        assert!(
            mmap_strat
                .get_by_hash(hash_from_infoset_key_str(k))
                .is_some()
        );
    }
}

#[test]
fn test_strategy_delay_frac_clamping_and_iter_weight() {
    let low =
        HoldemMCCFRSolver::with_options(true, true, true, 1024, 16).with_strategy_delay_frac(-0.5);
    assert!((low.strategy_delay_frac - 0.0).abs() < 1e-12);

    let mid =
        HoldemMCCFRSolver::with_options(true, true, true, 1024, 16).with_strategy_delay_frac(0.15);
    assert!((mid.strategy_delay_frac - 0.15).abs() < 1e-12);

    let high =
        HoldemMCCFRSolver::with_options(true, true, true, 1024, 16).with_strategy_delay_frac(0.9);
    assert!((high.strategy_delay_frac - 0.5).abs() < 1e-12);

    let nan = HoldemMCCFRSolver::with_options(true, true, true, 1024, 16)
        .with_strategy_delay_frac(f64::NAN);
    assert!((nan.strategy_delay_frac - 0.0).abs() < 1e-12);

    /* Below strategy_delay_end, weight must be 0.0 for both DCFR and non-DCFR */
    assert!((HoldemMCCFRSolver::iter_weight(true, 0, 100, 900.0, 50) - 0.0).abs() < 1e-12);
    assert!((HoldemMCCFRSolver::iter_weight(true, 49, 100, 900.0, 50) - 0.0).abs() < 1e-12);
    assert!((HoldemMCCFRSolver::iter_weight(false, 49, 100, 900.0, 50) - 0.0).abs() < 1e-12);

    /* At or above strategy_delay_end, normal DCFR/linear weighting resumes */
    assert!((HoldemMCCFRSolver::iter_weight(true, 50, 100, 900.0, 50) - 1.0).abs() < 1e-12);
    assert!((HoldemMCCFRSolver::iter_weight(true, 0, 100, 900.0, 0) - 1.0).abs() < 1e-12);

    let w_warmup = HoldemMCCFRSolver::iter_weight(false, 50, 100, 900.0, 50);
    assert!((w_warmup - (51.0 / (100.0 * 100.0))).abs() < 1e-12);

    let w_post = HoldemMCCFRSolver::iter_weight(false, 100, 100, 900.0, 50);
    assert!((w_post - (1.0 / 900.0)).abs() < 1e-12);

    /* Zero strategy_sum must fall back to positive regret-matching in InfosetNode before uniform */
    let node = InfosetNode::new(HOLDEM_NUM_ACTIONS);
    for p in node
        .get_average_strategy_arr()
        .iter()
        .take(HOLDEM_NUM_ACTIONS)
    {
        assert!((*p - (1.0 / HOLDEM_NUM_ACTIONS as f64)).abs() < 1e-12);
    }
    node.update_regrets_dcfr(&[-5.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 1.0, 1.0);
    let expected_rm = [0.0, 0.75, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0];
    for (a, &exp) in expected_rm.iter().enumerate() {
        assert!(
            (node.get_average_strategy_arr()[a] - exp).abs() < 1e-9,
            "InfosetNode zero-strategy fallback action {a} mismatch"
        );
    }

    /* FlatInfosetTable (legacy LPCK0001 -> LPCK0002 migration + positive regret-matching fallback) */
    let ckpt_tmp = TempFile::new("zero_strat_rm_fallback", "ckpt");
    let ckpt_v2_tmp = TempFile::new("zero_strat_v2_roundtrip", "ckpt");
    let cbin_tmp = TempFile::new("zero_strat_rm_fallback", "cbin");
    {
        use std::io::Write;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"LPCK0001");
        buf.extend_from_slice(&100u64.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        let rows: [(&str, [i64; 6], [i64; 6]); 4] = [
            (
                "P:AA/r",
                [-1_000_000, 0, 3_000_000, 1_000_000, 0, 0],
                [0; 6],
            ),
            ("P:72o/rc", [0; 6], [0; 6]),
            (
                "P:KK/rr",
                [0, 0, 0, 10_000_000, 0, 0],
                [0, 20_000, 80_000, 0, 0, 0],
            ),
            (
                "P:ac|F:B45/a",
                [0, 0, 0, 0, 0, 5_000_000],
                [0, 0, 0, 0, 0, 100_000],
            ),
        ];
        for (key, r, s) in rows {
            buf.extend_from_slice(&0xDEAD_BEEF_u64.to_le_bytes());
            buf.extend_from_slice(&(key.len() as u16).to_le_bytes());
            buf.extend_from_slice(key.as_bytes());
            for v in r {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for v in s {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut f = std::fs::File::create(ckpt_tmp.path_str()).expect("create temp ckpt");
        f.write_all(&buf).expect("write temp ckpt");
    }

    let mut rm_solver = HoldemMCCFRSolver::with_options(true, true, true, 1024, 16);
    let loaded = rm_solver
        .warm_start_from_file(ckpt_tmp.path_str())
        .expect("warm-start temp ckpt");
    assert_eq!(loaded, 4);
    let exported = rm_solver.export_strategy();
    let aa = exported.get("P:AA/r").expect("P:AA/r exported");
    assert!((aa[2] - 0.75).abs() < 1e-6 && (aa[3] - 0.25).abs() < 1e-6);
    assert!(aa[0].abs() < 1e-9 && aa[1].abs() < 1e-9);
    let trash = exported.get("P:72o/rc").expect("P:72o/rc exported");
    assert!((trash[0] - (1.0 / HOLDEM_NUM_ACTIONS as f64)).abs() < 1e-6);
    let kk = exported.get("P:KK/rr").expect("P:KK/rr exported");
    assert!((kk[1] - 0.2).abs() < 1e-6 && (kk[2] - 0.8).abs() < 1e-6);
    let allin_row = exported.get("P:ac|F:B45/a").expect("P:ac|F:B45/a exported");
    assert!(
        (allin_row[7] - 1.0).abs() < 1e-6 && allin_row[5].abs() < 1e-9,
        "Legacy ALL_IN index 5 must remap to index 7: {allin_row:?}"
    );

    rm_solver
        .save_raw_checkpoint(ckpt_v2_tmp.path_str())
        .expect("save LPCK0002 ckpt");
    let mut rm_solver_v2 = HoldemMCCFRSolver::with_options(true, true, true, 1024, 16);
    assert_eq!(
        rm_solver_v2
            .warm_start_from_file(ckpt_v2_tmp.path_str())
            .expect("reload LPCK0002 ckpt"),
        4
    );

    rm_solver
        .save_compact_strategy_to_file(cbin_tmp.path_str(), false, 0)
        .expect("save cbin");
    let (mmap_strat, _) =
        CompactStrategy::load_cbin_mmap_with_index(cbin_tmp.path_str()).expect("load cbin");
    let aa_cbin = mmap_strat
        .get_by_hash(hash_from_infoset_key_str("P:AA/r"))
        .expect("P:AA/r in cbin");
    assert!((aa_cbin[2] - 0.75).abs() < 0.002 && (aa_cbin[3] - 0.25).abs() < 0.002);
    let allin_cbin = mmap_strat
        .get_by_hash(hash_from_infoset_key_str("P:ac|F:B45/a"))
        .expect("recomputed 'a' key hash in cbin");
    assert!((allin_cbin[7] - 1.0).abs() < 0.002);
}

#[test]
fn test_flat_table_concurrent_overflow_stability() {
    let table = FlatInfosetTable::new(65_536, 64);
    let mask = table.slot_mask();
    let mut colliding_hashes = Vec::with_capacity(MAX_PROBE + 24);
    let mut h = 1u64;
    while colliding_hashes.len() < MAX_PROBE + 24 {
        if (slot_index_mix(h) & mask) == 0 {
            colliding_hashes.push(h);
        }
        h += 1;
    }

    std::thread::scope(|scope| {
        for t in 0..4usize {
            let hashes = &colliding_hashes;
            let tbl = &table;
            scope.spawn(move || {
                for (idx, &hash) in hashes.iter().enumerate() {
                    let node = tbl.get_or_insert(hash, || format!("1|{idx}|"));
                    let actions = [0u8, 1u8];
                    let mut probs = [0.0f64; HOLDEM_NUM_ACTIONS];
                    let mut regrets = [0i64; HOLDEM_NUM_ACTIONS];
                    tbl.legal_strategy_and_regrets_buf(&node, &actions, &mut probs, &mut regrets);
                    tbl.update_regrets_explored(
                        &node,
                        &actions,
                        [true, true, false, false, false, false, false, false],
                        &[0.5, 1.5 + t as f64 * 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        1.0,
                        false,
                    );
                }
            });
        }
    });

    assert!(
        table.overflow_len() >= 16,
        "Expected probe cluster > MAX_PROBE ({MAX_PROBE}) to populate overflow map, got {}",
        table.overflow_len()
    );
    assert_eq!(table.len(), colliding_hashes.len());

    /* i32 regret floor guard: negative deltas into a floor-clamped DCFR node must not wrap positive */
    let floor_node = table.get_or_insert(0xCAFE_BABE_u64, || "P:22/f".to_string());
    let floor_acts = [0u8, 1u8];
    let mut floor_probs = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut floor_regrets = [0i64; HOLDEM_NUM_ACTIONS];
    for _ in 0..20 {
        table.update_regrets_explored(
            &floor_node,
            &floor_acts,
            [true, true, false, false, false, false, false, false],
            &[-500_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            0.0,
            true,
        );
    }
    table.legal_strategy_and_regrets_buf(
        &floor_node,
        &floor_acts,
        &mut floor_probs,
        &mut floor_regrets,
    );
    assert!(
        floor_regrets[0] <= 0,
        "Regret floor must never wrap positive: {floor_regrets:?}"
    );

    /* pf_seq base-5 OOB safety for ALL_IN(7) preflop raise/reraise sequences */
    let pf_st = TrainState::new_hand(10_000);
    let StepResult::Continue(s1) = pf_st.step(2, 10_000, false, false) else {
        panic!("open raise should continue");
    };
    let StepResult::Continue(s2) = s1.step(7, 10_000, false, false) else {
        panic!("all-in reraise should continue");
    };
    assert_eq!(s2.round, ROUND_PREFLOP);

    /* Collision detection on cold compact export + atomic raw checkpoint write cleanliness */
    let (compact_dup, dup_count) = CompactStrategy::from_entries_with_collision_count(vec![
        (100, [10_000, 0, 0, 0, 0, 0, 0, 0]),
        (200, [0, 10_000, 0, 0, 0, 0, 0, 0]),
        (100, [0, 0, 10_000, 0, 0, 0, 0, 0]),
    ]);
    assert_eq!(dup_count, 1);
    assert_eq!(compact_dup.len(), 2);

    let (_, zero_dup) = CompactStrategy::from_entries_with_collision_count(vec![
        (100, [10_000, 0, 0, 0, 0, 0, 0, 0]),
        (200, [0, 10_000, 0, 0, 0, 0, 0, 0]),
    ]);
    assert_eq!(zero_dup, 0);

    let ckpt_atomic = TempFile::new("atomic_ckpt", "ckpt");
    let solver_ckpt = HoldemMCCFRSolver::with_options(true, true, true, 1024, 16);
    solver_ckpt.train(100, 2, 0);
    let saved_cnt = solver_ckpt
        .save_raw_checkpoint(ckpt_atomic.path_str())
        .expect("atomic raw checkpoint write");
    assert!(saved_cnt > 0);
    let mut reloaded = HoldemMCCFRSolver::with_options(true, true, true, 1024, 16);
    assert_eq!(
        reloaded
            .warm_start_from_file(ckpt_atomic.path_str())
            .expect("reload atomic ckpt"),
        saved_cnt
    );
}

#[test]
fn test_strat_interval_subsampling_and_hot_batch_convergence() {
    let clamped_low =
        HoldemMCCFRSolver::with_options(true, true, true, 1024, 16).with_strat_interval(0);
    assert_eq!(clamped_low.strat_interval, 1);

    let clamped_high =
        HoldemMCCFRSolver::with_options(true, true, true, 1024, 16).with_strat_interval(200);
    assert_eq!(clamped_high.strat_interval, 64);

    /* Multiplicative mix must avoid modulo resonance with 4-tier extended (% 20) & multi-stack (% 4) */
    let mut tier_hits = [0usize; 4];
    for idx in 0..20_000u64 {
        if HoldemMCCFRSolver::should_accumulate_strategy(idx, 8) {
            let bucket = match idx % 20 {
                0..=2 => 0,
                3..=6 => 1,
                7..=11 => 2,
                _ => 3,
            };
            tier_hits[bucket] += 1;
        }
    }
    let expected_shares = [0.15, 0.20, 0.25, 0.40];
    let total_hits: usize = tier_hits.iter().sum();
    assert!(
        (2_200..=2_800).contains(&total_hits),
        "1/8 subsampling over 20k pairs expected ~2500 hits, got {total_hits}"
    );
    for (i, &hits) in tier_hits.iter().enumerate() {
        let share = hits as f64 / total_hits as f64;
        assert!(
            (share - expected_shares[i]).abs() < 0.03,
            "Stack tier {i} share {share:.3} drifted from unbiased {:.3}",
            expected_shares[i]
        );
    }

    let solver = HoldemMCCFRSolver::with_options(true, true, true, 131_072, 64)
        .with_extended_abstraction(true)
        .with_strat_interval(8);
    assert_eq!(solver.strat_interval, 8);
    solver.train(12_000, 4, 0);
    assert!(solver.num_infosets() > 500);

    let exported = solver.export_strategy();
    for (k, probs) in &exported {
        let sum: f64 = probs.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-6,
            "Strategy {k} must stay normalized with strat_interval=8, got {sum}"
        );
    }

    let cbin_tmp = TempFile::new("hot_batch_k8", "cbin");
    let saved = solver
        .save_compact_strategy_to_file(cbin_tmp.path_str(), false, 0)
        .expect("save .cbin without key rehash");
    assert_eq!(saved, exported.len());
    let (compact, _) =
        CompactStrategy::load_cbin_mmap_with_index(cbin_tmp.path_str()).expect("load .cbin");
    for k in exported.keys().take(64) {
        assert!(
            compact.get_by_hash(hash_from_infoset_key_str(k)).is_some(),
            "Zero-rehash compact save must match hash_from_infoset_key_str for {k}"
        );
    }
}
