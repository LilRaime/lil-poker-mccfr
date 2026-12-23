use std::collections::HashMap;

use lil_poker_mccfr::{
    cfr::{
        GuardId, PFHU_ALL_IN, PFHU_CALL, PFHU_FOLD, PFHU_NUM_ACTIONS, PFHU_RAISE_LARGE,
        PFHU_RAISE_SMALL, PfHuActionMapRequest, PreflopHuLine, PreflopHuModel, PreflopHuSolver,
        PreflopHuTrainConfig,
        abstraction::{preflop_bucket, preflop_bucket_from_name},
        preflop_6max::Equity169Table,
        preflop_hu::{Compat169Table, build_preflop_hu_tree},
    },
    game::{
        config::{ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, NUM_PREFLOP_BUCKETS, RAISE_MIN},
        holdem::{Card, Rank, RoundHistory, Suit},
    },
    live::{LiveDecisionRequest, decide_action_traced_with_rng},
};
use rand::SeedableRng;
use rand::rngs::SmallRng;

#[test]
fn test_compat_169_exact_blocker_invariants() {
    let compat = Compat169Table::precompute();
    let aa = preflop_bucket_from_name("AA").expect("AA bucket");
    let kk = preflop_bucket_from_name("KK").expect("KK bucket");
    let aks = preflop_bucket_from_name("AKs").expect("AKs bucket");

    let mut total = 0.0f64;
    for h0 in 0..NUM_PREFLOP_BUCKETS {
        for h1 in 0..NUM_PREFLOP_BUCKETS {
            let w01 = compat.deal_w[h0][h1];
            let w10 = compat.deal_w[h1][h0];
            assert!((w01 - w10).abs() < 1e-12, "deal_w must be symmetric");
            assert!(w01 >= 0.0 && w01.is_finite());
            total += f64::from(w01);
        }
    }
    assert!(
        (total - 1.0).abs() < 1e-4,
        "deal_w must sum to 1.0 over 169x169, got {total}"
    );

    let inv_total = 1.0 / (1326.0 * 1225.0);
    assert!(
        (f64::from(compat.deal_w[aa][aa]) - 6.0 * inv_total).abs() < 1e-9,
        "AA vs AA has exactly 6 ordered unblocked pairs"
    );
    assert!(
        (f64::from(compat.deal_w[aa][kk]) - 36.0 * inv_total).abs() < 1e-9,
        "AA vs KK has exactly 36 ordered unblocked pairs"
    );
    assert!(
        (f64::from(compat.deal_w[aa][aks]) - 12.0 * inv_total).abs() < 1e-9,
        "AA vs AKs has exactly 12 ordered unblocked pairs"
    );
}

#[test]
fn test_preflop_hu_tree_invariants_and_line_mapping() {
    for stack_bb in [10u16, 15, 22, 35, 55, 100] {
        let tree = build_preflop_hu_tree(stack_bb);
        assert!(!tree.nodes.is_empty());
        assert!(!tree.leaves.is_empty());
        assert_eq!(tree.nodes[0].player, 0, "SB/BTN must act first HU preflop");
        for node in &tree.nodes {
            assert!(node.num_actions >= 2);
            for &ptr in node.children.iter().take(usize::from(node.num_actions)) {
                if ptr >= 0 {
                    assert!((ptr as usize) < tree.nodes.len());
                } else {
                    let leaf_idx = (-(ptr + 1)) as usize;
                    assert!(leaf_idx < tree.leaves.len());
                }
            }
        }
        for leaf in &tree.leaves {
            assert_eq!(leaf.pot, leaf.contribs[0] + leaf.contribs[1]);
            assert!(leaf.contribs[0] <= tree.stack_chips);
            assert!(leaf.contribs[1] <= tree.stack_chips);
        }
    }

    let line = PreflopHuLine::from_round_history(&[RAISE_MIN, CALL_CHECK]);
    assert_eq!(line.len(), 2);
    assert_eq!(line.get(0), Some(PFHU_RAISE_SMALL));
    assert_eq!(line.get(1), Some(PFHU_CALL));
    assert_eq!(line.raise_level(), 1);
    assert_eq!(line.last_raiser_index(), Some(0));
}

#[test]
fn test_preflop_hu_exact_pcfr_convergence_roundtrip_and_priors() {
    let _ = Equity169Table::precompute(200, 7);
    let (model, reports) = PreflopHuSolver::train(&PreflopHuTrainConfig {
        stacks_bb: vec![10, 35],
        iterations_per_stack: 300,
        threads: 2,
        eq_rollouts: 1_500,
        seed: 77,
    });
    assert_eq!(reports.len(), 2);
    for rep in &reports {
        assert!(
            rep.exploitability_mbb < 15.0,
            "Exact PCFR+ at {} BB should converge tightly, got {:.3} mbb/h",
            rep.stack_bb,
            rep.exploitability_mbb
        );
    }

    let tmp_path = "/tmp/test_preflop_hu_roundtrip.cbin";
    model.save_to_file(tmp_path).expect("save hu preflop model");
    let loaded = PreflopHuModel::load_from_file(tmp_path).expect("load hu preflop model");
    let _ = std::fs::remove_file(tmp_path);
    assert_eq!(loaded.len(), model.len());
    assert_eq!(loaded.stacks_bb(), &[10, 35]);

    let aa = preflop_bucket_from_name("AA").expect("AA");
    let junk = preflop_bucket_from_name("72o").expect("72o");
    let empty = PreflopHuLine::new();
    let p_aa = loaded
        .lookup_exact(35, 0, aa, &empty)
        .expect("AA open lookup");
    assert!(
        p_aa[PFHU_FOLD as usize] < 0.01,
        "AA must never fold SB open: {p_aa:?}"
    );
    let sum_aa: f64 = p_aa.iter().sum();
    assert!((sum_aa - 1.0).abs() < 1e-3);

    /* Facing a 3-bet with 72o at 35 BB must fold predominantly */
    let mut facing_3bet = PreflopHuLine::new();
    facing_3bet.push(PFHU_RAISE_SMALL);
    facing_3bet.push(PFHU_RAISE_SMALL);
    let p_72_3bet = loaded
        .lookup_exact(35, 0, junk, &facing_3bet)
        .expect("72o facing 3-bet");
    assert!(
        p_72_3bet[PFHU_FOLD as usize] > 0.85,
        "72o facing 3-bet must fold: {p_72_3bet:?}"
    );

    /* Stack interpolation across [10, 35] */
    let interp = loaded
        .lookup_interpolated(22, 0, aa, &empty)
        .expect("interpolated 22 BB AA");
    assert!((interp.iter().sum::<f64>() - 1.0).abs() < 1e-3);

    /* Reach priors favor AA over 72o after a raise (both hero and pooled opponent views). */
    let mut open_line = PreflopHuLine::new();
    open_line.push(PFHU_RAISE_SMALL);
    let opp_priors = loaded
        .compute_player_reach_priors(35, 0, &open_line, false)
        .expect("SB open opp priors");
    assert!(
        opp_priors[aa] > 0.5 && opp_priors[aa] > opp_priors[junk],
        "Opponent AA prior ({:.3}) must stay strong (> 0.5) and exceed 72o ({:.3}) after SB raise",
        opp_priors[aa],
        opp_priors[junk]
    );
    let hero_priors = loaded
        .compute_player_reach_priors(35, 0, &open_line, true)
        .expect("SB open hero priors");
    assert!(
        hero_priors[aa] > hero_priors[junk],
        "Hero AA prior ({:.3}) must exceed 72o prior ({:.3}) after SB raise",
        hero_priors[aa],
        hero_priors[junk]
    );

    /* Off-tree near-zero-mass step handling never returns NaN or zeroed ranges. */
    let mut rarified = PreflopHuLine::new();
    rarified.push(PFHU_CALL);
    rarified.push(PFHU_RAISE_SMALL);
    if let Some(p) = loaded.compute_player_reach_priors(35, 1, &rarified, false) {
        let max_p = p.iter().copied().fold(0.0f64, f64::max);
        assert!(p.iter().all(|v| v.is_finite() && *v > 0.0) && max_p > 0.5);
    }
    let mut off_tree = PreflopHuLine::new();
    off_tree.push(PFHU_CALL);
    off_tree.push(PFHU_ALL_IN);
    assert!(
        loaded
            .compute_player_reach_priors(35, 1, &off_tree, false)
            .is_none(),
        "Near-zero-mass off-tree limp-jam at 35 BB should be skipped cleanly"
    );

    /* Action mapping preserves probability mass and handles oversized raises */
    let mapped = PreflopHuModel::map_probs_to_holdem_actions(&PfHuActionMapRequest {
        probs5: [0.2, 0.5, 0.1, 0.1, 0.1],
        line: &open_line,
        to_call: BIG_BLIND * 12,
        current_bet: BIG_BLIND * 14,
        bb: BIG_BLIND,
        eff_chips: BIG_BLIND * 50,
        hand_169: junk,
    });
    assert!((mapped.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    assert!(
        mapped[FOLD as usize] > 0.2,
        "Oversized off-tree raise should shift junk call/bluff mass to fold: {mapped:?}"
    );
    assert!(
        mapped[CALL_CHECK as usize] >= 0.0
            && mapped[RAISE_MIN as usize] >= 0.0
            && mapped[ALL_IN as usize] >= 0.0
            && PFHU_NUM_ACTIONS == 5
            && PFHU_RAISE_LARGE == 3
            && PFHU_ALL_IN == 4
    );

    /* Live HU decision integration: uses preflop_hu and bypasses PF_DISCIPLINE_GUARD */
    let mut hist = [RoundHistory::new(); 4];
    hist[0].push(RAISE_MIN);
    let legal = vec![
        "fold".to_string(),
        "call".to_string(),
        "raise".to_string(),
        "allin".to_string(),
    ];
    let hole_ak = [
        Card::new(Rank::Ace, Suit::Spades),
        Card::new(Rank::King, Suit::Hearts),
    ];
    assert_eq!(preflop_bucket(hole_ak[0], hole_ak[1]).0, 91);
    let strat_map: HashMap<String, Vec<f64>> = HashMap::new();
    let tracker = lil_poker_mccfr::cfr::OpponentTracker::new();
    let mut rng = SmallRng::seed_from_u64(42);
    let (_, _, tr) = decide_action_traced_with_rng(
        &LiveDecisionRequest {
            hole: hole_ak,
            board: &[],
            legal: &legal,
            to_call: BIG_BLIND * 5 / 4,
            pot: BIG_BLIND * 13 / 4,
            history: hist,
            my_player: 1,
            contributions: [BIG_BLIND * 9 / 4, BIG_BLIND],
            raises_this_round: 1,
            active_opponents: 1,
            table_players: 2,
            big_blind: BIG_BLIND,
            my_chips: BIG_BLIND * 35,
            current_bet: BIG_BLIND * 9 / 4,
            preflop_hu: Some(&loaded),
            ..Default::default()
        },
        &strat_map,
        &tracker,
        None,
        &mut rng,
    );
    assert!(
        tr.used_preflop_hu,
        "Live HU preflop decision must mark trace.used_preflop_hu = true"
    );
    assert!(
        !tr.guard_reasons.contains(GuardId::PfDisciplineGuard),
        "Standalone HU preflop CFR decision must bypass PF_DISCIPLINE_GUARD: {:?}",
        tr.guard_reasons
    );
}
