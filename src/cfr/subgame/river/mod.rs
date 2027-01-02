/*!
 * Exact-Combo $O(N)$ Deterministic River PCFR+ Solver with Zero-Sum RNR.
 *
 * Solves every active board-disjoint hole combination directly without range
 * clustering, using PioSOLVER/TexasSolver 52-card inclusion-exclusion sweeps
 * (`O(N)` per leaf) and root-level Restricted Nash Response.
 */

mod clustering;
mod eval;

pub(super) use eval::solve_river_leaf_samples;

use super::{
    exact_combo::{
        ExactComboArena, ExactComboDecision, ExactComboDecisionNode, ExactComboDriverCfg,
        ExactComboEntry, ExactComboNodeInitCfg, ExactComboStep, ExactComboSweepCfg,
        ExactComboWorkspace, build_tie_groups_from_scores, eval_single_hero_fold_ev,
        eval_single_hero_showdown_ev, exact_combo_icm_payoff, fill_exact_combo_fold_ev,
        fill_exact_combo_showdown_ev_sorted, leaf_opp_reach, push_exact_combo_decision_tables,
        run_exact_combo_cfr_driver, traverse_exact_combo_decision,
    },
    exact_common::{
        ExactSolveParams, ExactSolveResult, build_exact_root_game, card_id,
        filter_street_tree_actions_buf, normalize_avg_dense, push_unique_action,
    },
    reach::{CachedStreetCfv, NUM_HOLE_COMBOS, OpponentReachDistribution, combo_index_from_ids},
    rnr::compute_rnr_confidence,
    solver::{OppStreetProfile, SubgameIterContext},
    traversal::filter_subgame_legal_actions_buf,
};
use crate::{
    cfr::abstraction::postflop_equity_bucket_with_score,
    game::{
        config::{
            ALL_IN, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_COMMUNITY_CARDS, RAISE_HALF_POT,
            RAISE_MIN, RAISE_OVERBET, RAISE_POT, RAISE_THIRD_POT, ROUND_RIVER,
        },
        holdem::{ALL_52_CARDS, Card, TexasHoldemGame, evaluate_7cards},
    },
};

const RIVER_COMBO_REL_FLOOR: f64 = 2e-3;

#[derive(Clone)]
pub(super) enum RiverNode {
    Fold { payoffs: [f64; 2] },
    Showdown { p0_contrib: f64, p1_contrib: f64 },
    Decision(ExactComboDecision),
}

impl ExactComboDecisionNode for RiverNode {
    #[inline]
    fn decision(&self) -> Option<&ExactComboDecision> {
        match self {
            RiverNode::Decision(data) => Some(data),
            _ => None,
        }
    }
}

struct ExactRiverRanges {
    combos: Vec<ExactComboEntry>,
    combo_bases: Vec<u8>,
    tie_groups: Vec<(u16, u16)>,
    hero_idx: usize,
    hero_reach_init: Vec<f64>,
    opp_reach_init: Vec<f64>,
}

fn build_exact_river_ranges(
    hole: [Card; 2],
    board: &[Card],
    opp_dist: &OpponentReachDistribution,
    hero_dist: &OpponentReachDistribution,
) -> Option<ExactRiverRanges> {
    if board.len() != NUM_COMMUNITY_CARDS {
        return None;
    }
    let board_5 = [board[0], board[1], board[2], board[3], board[4]];
    let mut board_mask = 0u64;
    for &c in &board_5 {
        board_mask |= 1u64 << card_id(c);
    }

    let mut hero_w = [0.0f64; NUM_HOLE_COMBOS];
    let mut opp_w = [0.0f64; NUM_HOLE_COMBOS];
    let mut combo_cards = [(0u8, 0u8); NUM_HOLE_COMBOS];
    let mut card_by_id = [ALL_52_CARDS[0]; 52];
    for &c in &ALL_52_CARDS {
        card_by_id[card_id(c) as usize] = c;
    }

    let mut accumulate = |dist: &OpponentReachDistribution, dst: &mut [f64; NUM_HOLE_COMBOS]| {
        for (&combo, &w) in dist.combos.iter().zip(dist.weights.iter()) {
            if !w.is_finite() || w <= 0.0 || combo[0] == combo[1] {
                continue;
            }
            let id0 = card_id(combo[0]);
            let id1 = card_id(combo[1]);
            if (board_mask & (1u64 << id0)) != 0 || (board_mask & (1u64 << id1)) != 0 {
                continue;
            }
            let (a, b) = if id0 < id1 { (id0, id1) } else { (id1, id0) };
            let idx = combo_index_from_ids(a, b);
            dst[idx] += w;
            combo_cards[idx] = (a, b);
        }
    };
    accumulate(opp_dist, &mut opp_w);
    accumulate(hero_dist, &mut hero_w);

    let h0 = card_id(hole[0]);
    let h1 = card_id(hole[1]);
    if h0 == h1 || (board_mask & (1u64 << h0)) != 0 || (board_mask & (1u64 << h1)) != 0 {
        return None;
    }
    let (ha, hb) = if h0 < h1 { (h0, h1) } else { (h1, h0) };
    let hero_combo_idx = combo_index_from_ids(ha, hb);
    combo_cards[hero_combo_idx] = (ha, hb);
    hero_w[hero_combo_idx] = hero_w[hero_combo_idx].max(1e-4);

    let max_hw = hero_w.iter().copied().fold(0.0f64, f64::max);
    let max_ow = opp_w.iter().copied().fold(0.0f64, f64::max);
    if max_ow <= 1e-12 {
        return None;
    }
    let h_floor = max_hw * RIVER_COMBO_REL_FLOOR;
    let o_floor = max_ow * RIVER_COMBO_REL_FLOOR;

    let mut entries: Vec<(ExactComboEntry, f64, f64)> = Vec::with_capacity(512);
    for idx in 0..NUM_HOLE_COMBOS {
        let hw = hero_w[idx];
        let ow = opp_w[idx];
        if idx != hero_combo_idx && hw <= h_floor && ow <= o_floor {
            continue;
        }
        let (a, b) = combo_cards[idx];
        let c_pair = [card_by_id[a as usize], card_by_id[b as usize]];
        let score = evaluate_7cards(&c_pair, &board_5);
        let base_bucket = postflop_equity_bucket_with_score(&c_pair, &board_5, score) as u8;
        entries.push((
            ExactComboEntry {
                c0: a,
                c1: b,
                combo_idx: idx as u16,
                base_bucket,
                score,
            },
            hw,
            ow,
        ));
    }

    if entries.len() > 480 {
        let total_hw: f64 = entries.iter().map(|(_, hw, _)| *hw).sum();
        let total_ow: f64 = entries.iter().map(|(_, _, ow)| *ow).sum();
        if total_hw > 1e-12 && total_ow > 1e-12 {
            let mut order: Vec<usize> = (0..entries.len()).collect();
            order.sort_by(|&a, &b| {
                let sa = entries[a].1 / total_hw + entries[a].2 / total_ow;
                let sb = entries[b].1 / total_hw + entries[b].2 / total_ow;
                sa.total_cmp(&sb)
            });
            let mut keep = vec![true; entries.len()];
            let mut kept_count = entries.len();
            let mut kept_hw = total_hw;
            let mut kept_ow = total_ow;
            for idx in order {
                if kept_count <= 420 {
                    break;
                }
                let (ref e, hw, ow) = entries[idx];
                if e.combo_idx as usize == hero_combo_idx {
                    continue;
                }
                if kept_hw - hw >= 0.990 * total_hw && kept_ow - ow >= 0.990 * total_ow {
                    keep[idx] = false;
                    kept_count -= 1;
                    kept_hw -= hw;
                    kept_ow -= ow;
                }
            }
            let mut keep_it = keep.into_iter();
            entries.retain(|_| keep_it.next().unwrap_or(true));
        }
    }

    entries.sort_unstable_by_key(|(e, _, _)| (e.score, e.c0, e.c1));

    let mut combos = Vec::with_capacity(entries.len());
    let mut combo_bases = Vec::with_capacity(entries.len());
    let mut hero_reach_init = Vec::with_capacity(entries.len());
    let mut opp_reach_init = Vec::with_capacity(entries.len());
    let mut hero_idx = 0usize;
    let mut hero_sum = 0.0f64;
    let mut opp_sum = 0.0f64;

    for (pos, (e, hw, ow)) in entries.into_iter().enumerate() {
        if e.combo_idx as usize == hero_combo_idx {
            hero_idx = pos;
        }
        combos.push(e);
        combo_bases.push(e.base_bucket);
        hero_reach_init.push(hw);
        opp_reach_init.push(ow);
        hero_sum += hw;
        opp_sum += ow;
    }

    if opp_sum <= 1e-12 || hero_sum <= 1e-12 {
        return None;
    }
    let inv_h = 1.0 / hero_sum;
    let inv_o = 1.0 / opp_sum;
    for w in &mut hero_reach_init {
        *w *= inv_h;
    }
    for w in &mut opp_reach_init {
        *w *= inv_o;
    }

    let tie_groups = build_tie_groups_from_scores(&combos, |e| e.score);
    Some(ExactRiverRanges {
        combos,
        combo_bases,
        tie_groups,
        hero_idx,
        hero_reach_init,
        opp_reach_init,
    })
}

struct ExactRiverTreeCfg<'a> {
    my_player: usize,
    ranges: &'a ExactRiverRanges,
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
    blueprint_root_opt: Option<&'a [f64; HOLDEM_NUM_ACTIONS]>,
}

fn filter_river_root_actions_buf(
    game: &TexasHoldemGame,
    cur_p: usize,
    buf: &mut [u8; HOLDEM_NUM_ACTIONS],
) -> usize {
    let raw_len = filter_subgame_legal_actions_buf(game, cur_p, buf);
    let src = *buf;
    let src_slice = &src[..raw_len];

    let mut out_len = 0usize;
    if src_slice.contains(&FOLD) {
        push_unique_action(buf, &mut out_len, FOLD);
    }
    if src_slice.contains(&CALL_CHECK) {
        push_unique_action(buf, &mut out_len, CALL_CHECK);
    }

    let push_fallback_max_raise = |dst: &mut [u8; HOLDEM_NUM_ACTIONS], len: &mut usize| {
        if !dst[..*len].iter().any(|&a| a >= RAISE_MIN)
            && let Some(&max_raise) = src_slice.iter().filter(|&&a| a >= RAISE_MIN).max()
        {
            push_unique_action(dst, len, max_raise);
        }
    };

    match game.raises_this_round {
        0 => {
            if src_slice.contains(&RAISE_THIRD_POT) {
                push_unique_action(buf, &mut out_len, RAISE_THIRD_POT);
            } else if src_slice.contains(&RAISE_MIN) {
                push_unique_action(buf, &mut out_len, RAISE_MIN);
            }
            if src_slice.contains(&RAISE_POT) {
                push_unique_action(buf, &mut out_len, RAISE_POT);
            } else if src_slice.contains(&RAISE_HALF_POT) {
                push_unique_action(buf, &mut out_len, RAISE_HALF_POT);
            }
            if src_slice.contains(&RAISE_OVERBET) {
                push_unique_action(buf, &mut out_len, RAISE_OVERBET);
            }
            if src_slice.contains(&ALL_IN) {
                push_unique_action(buf, &mut out_len, ALL_IN);
            }
            push_fallback_max_raise(buf, &mut out_len);
        }
        1 => {
            if src_slice.contains(&RAISE_MIN) {
                push_unique_action(buf, &mut out_len, RAISE_MIN);
            }
            if src_slice.contains(&RAISE_POT) {
                push_unique_action(buf, &mut out_len, RAISE_POT);
            } else if src_slice.contains(&RAISE_HALF_POT) {
                push_unique_action(buf, &mut out_len, RAISE_HALF_POT);
            } else if src_slice.contains(&RAISE_THIRD_POT) {
                push_unique_action(buf, &mut out_len, RAISE_THIRD_POT);
            }
            if src_slice.contains(&ALL_IN) {
                push_unique_action(buf, &mut out_len, ALL_IN);
            } else if src_slice.contains(&RAISE_OVERBET) {
                push_unique_action(buf, &mut out_len, RAISE_OVERBET);
            }
            push_fallback_max_raise(buf, &mut out_len);
        }
        _ => {
            if src_slice.contains(&ALL_IN) {
                push_unique_action(buf, &mut out_len, ALL_IN);
            } else {
                push_fallback_max_raise(buf, &mut out_len);
            }
        }
    }
    out_len
}

fn build_exact_river_node(
    nodes: &mut Vec<RiverNode>,
    arena: &mut ExactComboArena,
    game: &TexasHoldemGame,
    last_action: Option<u8>,
    cfg: &ExactRiverTreeCfg<'_>,
) -> usize {
    let idx = nodes.len();
    if game.is_terminal() {
        if last_action == Some(FOLD) {
            nodes.push(RiverNode::Fold {
                payoffs: game.returns,
            });
        } else {
            nodes.push(RiverNode::Showdown {
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            });
        }
        return idx;
    }

    let is_root = idx == 0;
    let cur_p = game.current_player();
    let mut legal_buf = [0u8; HOLDEM_NUM_ACTIONS];
    let legal_len = if is_root {
        filter_river_root_actions_buf(game, cur_p, &mut legal_buf)
    } else {
        filter_street_tree_actions_buf(game, cur_p, false, true, &mut legal_buf)
    };
    if legal_len == 0 {
        nodes.push(RiverNode::Showdown {
            p0_contrib: game.contributions[0] as f64,
            p1_contrib: game.contributions[1] as f64,
        });
        return idx;
    }

    let legal = &legal_buf[..legal_len];
    let tables = push_exact_combo_decision_tables(
        arena,
        game,
        &ExactComboNodeInitCfg {
            cur_p,
            my_player: cfg.my_player,
            is_root,
            hero_idx: cfg.ranges.hero_idx,
            legal,
            combo_bases: &cfg.ranges.combo_bases,
            blueprint_root_opt: cfg.blueprint_root_opt,
            opp_prior_bias: cfg.opp_prior_bias,
            opp_profile: cfg.opp_profile,
        },
    );

    nodes.push(RiverNode::Fold {
        payoffs: [0.0, 0.0],
    });
    let mut children = [0usize; HOLDEM_NUM_ACTIONS];
    for &a in legal {
        let next_game = game.apply_action(a);
        children[a as usize] = build_exact_river_node(nodes, arena, &next_game, Some(a), cfg);
    }

    nodes[idx] = RiverNode::Decision(ExactComboDecision::new(
        cur_p, legal_buf, legal_len, children, tables,
    ));
    idx
}

fn traverse_exact_river_cfr(
    nodes: &mut [RiverNode],
    arena: &mut ExactComboArena,
    ranges: &ExactRiverRanges,
    ws: &mut ExactComboWorkspace,
    depth: usize,
    node_idx: usize,
    cfg: ExactComboSweepCfg,
) {
    ws.ensure_depth(depth + 1);
    let n = ranges.combos.len();

    match &nodes[node_idx] {
        RiverNode::Fold { payoffs } => {
            let eff_pay =
                exact_combo_icm_payoff(payoffs[cfg.player], cfg.is_hero_sweep, cfg.icm_bf);
            let frame = &mut ws.frames[depth];
            if cfg.is_hero_sweep {
                let opp_r = leaf_opp_reach(
                    &frame.cur_opp_reach,
                    &frame.cur_opp_fix_reach,
                    &mut frame.opp_sum_scratch,
                    n,
                    cfg.rnr_p,
                );
                fill_exact_combo_fold_ev(&ranges.combos, opp_r, None, eff_pay, &mut frame.ret_ev);
            } else {
                fill_exact_combo_fold_ev(
                    &ranges.combos,
                    &frame.cur_hero_reach[..n],
                    None,
                    eff_pay,
                    &mut frame.ret_ev,
                );
            }
            return;
        }
        RiverNode::Showdown {
            p0_contrib,
            p1_contrib,
        } => {
            let (win_pay, raw_lose_pay) = if cfg.player == 0 {
                (*p1_contrib, -*p0_contrib)
            } else {
                (*p0_contrib, -*p1_contrib)
            };
            let lose_pay = exact_combo_icm_payoff(raw_lose_pay, cfg.is_hero_sweep, cfg.icm_bf);
            let frame = &mut ws.frames[depth];
            if cfg.is_hero_sweep {
                let opp_r = leaf_opp_reach(
                    &frame.cur_opp_reach,
                    &frame.cur_opp_fix_reach,
                    &mut frame.opp_sum_scratch,
                    n,
                    cfg.rnr_p,
                );
                fill_exact_combo_showdown_ev_sorted(
                    &ranges.combos,
                    &ranges.tie_groups,
                    opp_r,
                    win_pay,
                    lose_pay,
                    &mut frame.ret_ev,
                );
            } else {
                fill_exact_combo_showdown_ev_sorted(
                    &ranges.combos,
                    &ranges.tie_groups,
                    &frame.cur_hero_reach[..n],
                    win_pay,
                    lose_pay,
                    &mut frame.ret_ev,
                );
            }
            return;
        }
        RiverNode::Decision(_) => {}
    }

    traverse_exact_combo_decision(
        nodes,
        arena,
        ws,
        ExactComboStep {
            depth,
            node_idx,
            n,
            cfg,
        },
        |n_nodes, ar, w, d, c| traverse_exact_river_cfr(n_nodes, ar, ranges, w, d, c, cfg),
    );
}

#[derive(Clone, Copy)]
struct RiverAvgCfg {
    my_player: usize,
    rnr_p: f64,
    icm_bf: f64,
}

fn eval_exact_river_hero_avg(
    nodes: &[RiverNode],
    arena: &ExactComboArena,
    ranges: &ExactRiverRanges,
    node_idx: usize,
    opp_free: &[f64],
    opp_fix: &[f64],
    cfg: RiverAvgCfg,
) -> f64 {
    let n = opp_free.len();
    match &nodes[node_idx] {
        RiverNode::Fold { payoffs } => {
            let eff_pay = exact_combo_icm_payoff(payoffs[cfg.my_player], true, cfg.icm_bf);
            if cfg.rnr_p > 1e-6 && !opp_fix.is_empty() {
                let opp_sum: Vec<f64> = (0..n).map(|i| opp_free[i] + opp_fix[i]).collect();
                eval_single_hero_fold_ev(&ranges.combos, ranges.hero_idx, &opp_sum, None, eff_pay)
            } else {
                eval_single_hero_fold_ev(&ranges.combos, ranges.hero_idx, opp_free, None, eff_pay)
            }
        }
        RiverNode::Showdown {
            p0_contrib,
            p1_contrib,
        } => {
            let (win_pay, raw_lose_pay) = if cfg.my_player == 0 {
                (*p1_contrib, -*p0_contrib)
            } else {
                (*p0_contrib, -*p1_contrib)
            };
            let lose_pay = exact_combo_icm_payoff(raw_lose_pay, true, cfg.icm_bf);
            if cfg.rnr_p > 1e-6 && !opp_fix.is_empty() {
                let opp_sum: Vec<f64> = (0..n).map(|i| opp_free[i] + opp_fix[i]).collect();
                eval_single_hero_showdown_ev(
                    &ranges.combos,
                    ranges.hero_idx,
                    &opp_sum,
                    win_pay,
                    lose_pay,
                )
            } else {
                eval_single_hero_showdown_ev(
                    &ranges.combos,
                    ranges.hero_idx,
                    opp_free,
                    win_pay,
                    lose_pay,
                )
            }
        }
        RiverNode::Decision(data) => {
            let legal_len = data.legal_len;
            let act_slice = &data.legal[..legal_len];
            if data.player == cfg.my_player {
                let base = data.data_offset + ranges.hero_idx * legal_len;
                let st = normalize_avg_dense(
                    &arena.strat_sums[base..base + legal_len],
                    &arena.regrets[base..base + legal_len],
                    act_slice,
                );
                let mut ev = 0.0f64;
                for &a in act_slice {
                    let ai = a as usize;
                    if st[ai] > 1e-12 {
                        ev += st[ai]
                            * eval_exact_river_hero_avg(
                                nodes,
                                arena,
                                ranges,
                                data.children[ai],
                                opp_free,
                                opp_fix,
                                cfg,
                            );
                    }
                }
                ev
            } else {
                let use_fix = cfg.rnr_p > 1e-6 && data.fix_offset != usize::MAX;
                let mut opp_strats = vec![[0.0f64; HOLDEM_NUM_ACTIONS]; n];
                for (i, slot) in opp_strats.iter_mut().enumerate() {
                    let base = data.data_offset + i * legal_len;
                    *slot = normalize_avg_dense(
                        &arena.strat_sums[base..base + legal_len],
                        &arena.regrets[base..base + legal_len],
                        act_slice,
                    );
                }
                let mut next_free = vec![0.0f64; n];
                let mut next_fix = if use_fix { vec![0.0f64; n] } else { Vec::new() };
                let mut total_ev = 0.0f64;
                for (k, &a) in act_slice.iter().enumerate() {
                    let ai = a as usize;
                    let mut sum_w = 0.0f64;
                    for i in 0..n {
                        let wf = opp_free[i] * opp_strats[i][ai];
                        next_free[i] = wf;
                        sum_w += wf;
                    }
                    if use_fix {
                        for i in 0..n {
                            let fp = arena.opp_fixed_strats[data.fix_offset + i * legal_len + k];
                            let wx = opp_fix[i] * fp;
                            next_fix[i] = wx;
                            sum_w += wx;
                        }
                    }
                    if sum_w > 1e-15 {
                        total_ev += eval_exact_river_hero_avg(
                            nodes,
                            arena,
                            ranges,
                            data.children[ai],
                            &next_free,
                            &next_fix,
                            cfg,
                        );
                    }
                }
                total_ev
            }
        }
    }
}

fn project_cfv_to_exact_combos(
    cfv: &CachedStreetCfv,
    combos: &[ExactComboEntry],
) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(combos.len());
    let mut any_valid = false;
    for c in combos {
        let v = cfv.cfvs[c.combo_idx as usize];
        if v.is_finite() {
            any_valid = true;
            out.push(v);
        } else {
            out.push(f64::NAN);
        }
    }
    any_valid.then_some(out)
}

/** Runs exact-combo $O(N)$ deterministic PCFR+ with zero-sum RNR on a 5-card River subgame. */
pub(super) fn solve_exact_river(
    iter_ctx: &SubgameIterContext<'_>,
    params: &ExactSolveParams<'_>,
) -> Option<ExactSolveResult> {
    let hero_dist = iter_ctx.hero_reach_opt?;
    let ranges = build_exact_river_ranges(
        *iter_ctx.hole,
        iter_ctx.board,
        iter_ctx.reach_dist,
        hero_dist,
    )?;

    let board_5 = [
        iter_ctx.board[0],
        iter_ctx.board[1],
        iter_ctx.board[2],
        iter_ctx.board[3],
        iter_ctx.board[4],
    ];
    let root_game = build_exact_root_game(iter_ctx, &board_5, &[], ROUND_RIVER);

    let cfg = ExactRiverTreeCfg {
        my_player: iter_ctx.my_player,
        ranges: &ranges,
        opp_prior_bias: params.opp_prior_bias,
        opp_profile: params.opp_profile,
        blueprint_root_opt: params.blueprint_root_opt,
    };
    let n = ranges.combos.len();
    let rnr_p = compute_rnr_confidence(params.opp_prior_bias, params.opp_profile);
    let mut nodes = Vec::with_capacity(128);
    let mut arena =
        ExactComboArena::with_capacity(n * 256, if rnr_p > 1e-6 { n * 128 } else { 0 }, 0);
    build_exact_river_node(&mut nodes, &mut arena, &root_game, None, &cfg);

    let prior_opp_alt_ev = params
        .prior_opp_cfv
        .and_then(|c| project_cfv_to_exact_combos(c, &ranges.combos));
    let free_opp_init: Vec<f64> = ranges
        .opp_reach_init
        .iter()
        .map(|&w| w * (1.0 - rnr_p))
        .collect();
    let fix_opp_init: Vec<f64> = if rnr_p > 1e-6 {
        ranges.opp_reach_init.iter().map(|&w| w * rnr_p).collect()
    } else {
        Vec::new()
    };

    let driver_cfg = ExactComboDriverCfg {
        hero_reach_init: &ranges.hero_reach_init,
        opp_reach_init: &ranges.opp_reach_init,
        hero_idx: ranges.hero_idx,
        my_player: iter_ctx.my_player,
        rnr_p,
        use_safe_gadget: params.safe_gadget && params.icm_bf <= 1.0 + 1e-9,
        num_iters: (params.effective_iterations / 10).clamp(64, 136),
        compute_root_evs: params.compute_root_evs,
        initial_opp_alt_ev: prior_opp_alt_ev.as_deref(),
        opp_ev_bounds: (-(iter_ctx.stack_size as f64), iter_ctx.stack_size as f64),
        icm_bf: params.icm_bf,
        deadline: params.deadline,
    };
    run_exact_combo_cfr_driver(
        &mut nodes,
        &mut arena,
        &driver_cfg,
        |n_nodes, ar, ws, sweep_cfg| {
            traverse_exact_river_cfr(n_nodes, ar, &ranges, ws, 0, 0, sweep_cfg);
        },
        |n_nodes, ar, child_idx| {
            eval_exact_river_hero_avg(
                n_nodes,
                ar,
                &ranges,
                child_idx,
                &free_opp_init,
                &fix_opp_init,
                RiverAvgCfg {
                    my_player: iter_ctx.my_player,
                    rnr_p,
                    icm_bf: params.icm_bf,
                },
            )
        },
    )
}
