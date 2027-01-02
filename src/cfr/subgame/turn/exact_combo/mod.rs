/*!
 * Exact-Combo $O(N)$ Deterministic 2-Street Turn+River PCFR+ Solver with Zero-Sum RNR.
 *
 * Activates automatically whenever the unified active Turn range stays within the
 * exact-combo cap (all combos for depth-1, `<= 220` at low SPR, `<= 160` deeper)
 * with `>= 98.5%` mass retained. Wider ranges fall back cleanly to the clustered
 * Turn solver with true zero-sum RNR.
 */

mod eval;

use rayon::prelude::*;

use super::{MAX_STRATIFIED_RIVERS, TURN_BOARD_CARDS};
use crate::{
    cfr::{
        abstraction::postflop_equity_bucket_with_score,
        subgame::{
            exact_combo::{
                ExactComboArena, ExactComboDecision, ExactComboDecisionNode, ExactComboDriverCfg,
                ExactComboEntry, ExactComboNodeInitCfg, ExactComboStep, ExactComboSweepCfg,
                ExactComboWorkspace, build_tie_groups_from_scores, exact_combo_icm_payoff,
                fill_exact_combo_fold_ev, fill_exact_combo_showdown_ev_indexed, leaf_opp_reach,
                push_exact_combo_decision_tables, run_exact_combo_cfr_driver,
                traverse_exact_combo_decision,
            },
            exact_common::{
                ExactSolveParams, ExactSolveResult, build_exact_root_game, card_id,
                filter_exact_tree_actions_buf, filter_street_tree_actions_buf,
                select_stratified_cards,
            },
            reach::{
                CachedStreetCfv, NUM_HOLE_COMBOS, OpponentReachDistribution, combo_index_from_ids,
            },
            rnr::compute_rnr_confidence,
            solver::{OppStreetProfile, SubgameIterContext},
        },
    },
    game::{
        config::{FOLD, HOLDEM_NUM_ACTIONS, ROUND_TURN},
        holdem::{ALL_52_CARDS, Card, TexasHoldemGame, evaluate_7cards},
    },
};
use eval::{TurnAvgCfg, collect_exact_turn_posterior, eval_exact_turn_hero_avg};

const TURN_COMBO_REL_FLOOR: f64 = 1e-3;
const TURN_MASS_RETAIN_MIN: f64 = 0.985;

pub(super) struct ExactTurnRiverBranch {
    card: Card,
    pub card_id: u8,
    pub prob: f64,
    sorted_order: Vec<u16>,
    tie_groups: Vec<(u16, u16)>,
    river_bases: Vec<u8>,
}

pub(super) struct ExactTurnRanges {
    pub combos: Vec<ExactComboEntry>,
    combo_bases: Vec<u8>,
    pub hero_idx: usize,
    hero_reach_init: Vec<f64>,
    opp_reach_init: Vec<f64>,
    pub rivers: Vec<ExactTurnRiverBranch>,
    pub unblocked_prob: Vec<f64>,
}

pub(super) enum ExactTurnNode {
    Fold {
        river_idx: Option<usize>,
        payoffs: [f64; 2],
    },
    AllInShowdown {
        p0_contrib: f64,
        p1_contrib: f64,
    },
    RiverShowdown {
        river_idx: usize,
        p0_contrib: f64,
        p1_contrib: f64,
    },
    ChanceRiver {
        branch_offset: usize,
        branch_len: usize,
        pot: i32,
    },
    Decision {
        river_idx: Option<usize>,
        data: ExactComboDecision,
    },
}

impl ExactComboDecisionNode for ExactTurnNode {
    #[inline]
    fn decision(&self) -> Option<&ExactComboDecision> {
        match self {
            ExactTurnNode::Decision { data, .. } => Some(data),
            _ => None,
        }
    }
}

fn build_exact_turn_river_branch(
    combos: &[ExactComboEntry],
    card_by_id: &[Card; 52],
    board_4: [Card; TURN_BOARD_CARDS],
    river_card: Card,
    prob: f64,
) -> ExactTurnRiverBranch {
    let rc_id = card_id(river_card);
    let board_5 = [board_4[0], board_4[1], board_4[2], board_4[3], river_card];
    let n = combos.len();
    let mut scores = vec![0u64; n];
    let mut river_bases = vec![0u8; n];
    let mut sorted_order = Vec::with_capacity(n);

    for (i, c) in combos.iter().enumerate() {
        if c.c0 == rc_id || c.c1 == rc_id {
            river_bases[i] = c.base_bucket;
            continue;
        }
        let hole = [card_by_id[c.c0 as usize], card_by_id[c.c1 as usize]];
        let score = evaluate_7cards(&hole, &board_5);
        scores[i] = score;
        river_bases[i] = postflop_equity_bucket_with_score(&hole, &board_5, score) as u8;
        sorted_order.push(i as u16);
    }
    sorted_order.sort_unstable_by_key(|&idx| {
        let c = &combos[idx as usize];
        (scores[idx as usize], c.c0, c.c1)
    });
    let tie_groups = build_tie_groups_from_scores(&sorted_order, |&idx| scores[idx as usize]);

    ExactTurnRiverBranch {
        card: river_card,
        card_id: rc_id,
        prob,
        sorted_order,
        tie_groups,
        river_bases,
    }
}

fn build_exact_turn_ranges(
    hole: [Card; 2],
    board: &[Card],
    opp_dist: &OpponentReachDistribution,
    hero_dist: &OpponentReachDistribution,
    exact_turn_cap: usize,
    max_rivers: usize,
    threads: usize,
) -> Option<ExactTurnRanges> {
    if board.len() != TURN_BOARD_CARDS {
        return None;
    }
    let board_4 = [board[0], board[1], board[2], board[3]];
    let mut board_mask = 0u64;
    for &c in &board_4 {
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

    let total_h: f64 = hero_w.iter().sum();
    let total_o: f64 = opp_w.iter().sum();
    let max_hw = hero_w.iter().copied().fold(0.0f64, f64::max);
    let max_ow = opp_w.iter().copied().fold(0.0f64, f64::max);
    if total_h <= 1e-12 || total_o <= 1e-12 || max_ow <= 1e-12 {
        return None;
    }

    let h_floor = max_hw * TURN_COMBO_REL_FLOOR;
    let o_floor = max_ow * TURN_COMBO_REL_FLOOR;

    let mut kept_indices = Vec::with_capacity(exact_turn_cap.min(NUM_HOLE_COMBOS));
    let mut kept_h = 0.0f64;
    let mut kept_o = 0.0f64;
    for idx in 0..NUM_HOLE_COMBOS {
        let hw = hero_w[idx];
        let ow = opp_w[idx];
        if idx != hero_combo_idx && hw <= h_floor && ow <= o_floor {
            continue;
        }
        kept_indices.push(idx);
        if kept_indices.len() > exact_turn_cap {
            return None;
        }
        kept_h += hw;
        kept_o += ow;
    }
    if kept_h < total_h * TURN_MASS_RETAIN_MIN || kept_o < total_o * TURN_MASS_RETAIN_MIN {
        return None;
    }

    let n = kept_indices.len();
    let mut combos = Vec::with_capacity(n);
    let mut combo_bases = Vec::with_capacity(n);
    let mut hero_reach_init = Vec::with_capacity(n);
    let mut opp_reach_init = Vec::with_capacity(n);
    let mut hero_idx = 0usize;
    let inv_h = 1.0 / kept_h;
    let inv_o = 1.0 / kept_o;

    for (pos, idx) in kept_indices.into_iter().enumerate() {
        if idx == hero_combo_idx {
            hero_idx = pos;
        }
        let (a, b) = combo_cards[idx];
        let c_pair = [card_by_id[a as usize], card_by_id[b as usize]];
        let score = evaluate_7cards(&c_pair, &board_4);
        let base_bucket = postflop_equity_bucket_with_score(&c_pair, &board_4, score) as u8;
        combos.push(ExactComboEntry {
            c0: a,
            c1: b,
            combo_idx: idx as u16,
            base_bucket,
            score,
        });
        combo_bases.push(base_bucket);
        hero_reach_init.push(hero_w[idx] * inv_h);
        opp_reach_init.push(opp_w[idx] * inv_o);
    }

    let all_rivers: Vec<Card> = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|c| !hole.contains(c) && !board_4.contains(c))
        .collect();
    let selected = select_stratified_cards(
        &all_rivers,
        &board_4,
        max_rivers.clamp(1, MAX_STRATIFIED_RIVERS),
    );
    if selected.is_empty() {
        return None;
    }

    let rivers: Vec<ExactTurnRiverBranch> = if threads > 1 && selected.len() > 1 {
        selected
            .par_iter()
            .map(|&(rc, prob)| {
                build_exact_turn_river_branch(&combos, &card_by_id, board_4, rc, prob)
            })
            .collect()
    } else {
        selected
            .iter()
            .map(|&(rc, prob)| {
                build_exact_turn_river_branch(&combos, &card_by_id, board_4, rc, prob)
            })
            .collect()
    };

    let mut unblocked_prob = vec![0.0f64; n];
    for rb in &rivers {
        for (i, c) in combos.iter().enumerate() {
            if c.c0 != rb.card_id && c.c1 != rb.card_id {
                unblocked_prob[i] += rb.prob;
            }
        }
    }

    Some(ExactTurnRanges {
        combos,
        combo_bases,
        hero_idx,
        hero_reach_init,
        opp_reach_init,
        rivers,
        unblocked_prob,
    })
}

struct ExactTurnTreeCfg<'a> {
    my_player: usize,
    ranges: &'a ExactTurnRanges,
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
    blueprint_root_opt: Option<&'a [f64; HOLDEM_NUM_ACTIONS]>,
    max_depth_streets: u8,
}

fn build_exact_turn_node(
    nodes: &mut Vec<ExactTurnNode>,
    arena: &mut ExactComboArena,
    game: &TexasHoldemGame,
    last_action: Option<u8>,
    river_idx: Option<usize>,
    cfg: &ExactTurnTreeCfg<'_>,
) -> usize {
    let idx = nodes.len();
    if game.is_terminal() {
        let node = if last_action == Some(FOLD) {
            ExactTurnNode::Fold {
                river_idx,
                payoffs: game.returns,
            }
        } else if let Some(r_idx) = river_idx {
            ExactTurnNode::RiverShowdown {
                river_idx: r_idx,
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            }
        } else {
            ExactTurnNode::AllInShowdown {
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            }
        };
        nodes.push(node);
        return idx;
    }

    if game.round > ROUND_TURN && river_idx.is_none() {
        if cfg.max_depth_streets <= 1 {
            nodes.push(ExactTurnNode::AllInShowdown {
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            });
            return idx;
        }
        let mut branches = Vec::with_capacity(cfg.ranges.rivers.len());
        nodes.push(ExactTurnNode::AllInShowdown {
            p0_contrib: 0.0,
            p1_contrib: 0.0,
        });
        for (r_idx, rb) in cfg.ranges.rivers.iter().enumerate() {
            let mut next_game = *game;
            next_game.board.push(rb.card);
            let child_idx = build_exact_turn_node(nodes, arena, &next_game, None, Some(r_idx), cfg);
            branches.push((child_idx, rb.prob));
        }
        let (branch_offset, branch_len) = arena.push_chance_branches(&branches);
        let pot = game.contributions[0] + game.contributions[1];
        nodes[idx] = ExactTurnNode::ChanceRiver {
            branch_offset,
            branch_len,
            pot,
        };
        return idx;
    }

    let is_root = idx == 0;
    let cur_p = game.current_player();
    let mut legal_buf = [0u8; HOLDEM_NUM_ACTIONS];
    let legal_len = if is_root {
        filter_exact_tree_actions_buf(game, cur_p, true, 2, &mut legal_buf)
    } else {
        filter_street_tree_actions_buf(game, cur_p, false, river_idx.is_some(), &mut legal_buf)
    };
    if legal_len == 0 {
        nodes.push(if let Some(r_idx) = river_idx {
            ExactTurnNode::RiverShowdown {
                river_idx: r_idx,
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            }
        } else {
            ExactTurnNode::AllInShowdown {
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            }
        });
        return idx;
    }

    let legal = &legal_buf[..legal_len];
    let combo_bases = match river_idx {
        Some(r_idx) => cfg.ranges.rivers[r_idx].river_bases.as_slice(),
        None => cfg.ranges.combo_bases.as_slice(),
    };
    let tables = push_exact_combo_decision_tables(
        arena,
        game,
        &ExactComboNodeInitCfg {
            cur_p,
            my_player: cfg.my_player,
            is_root,
            hero_idx: cfg.ranges.hero_idx,
            legal,
            combo_bases,
            blueprint_root_opt: if is_root {
                cfg.blueprint_root_opt
            } else {
                None
            },
            opp_prior_bias: cfg.opp_prior_bias,
            opp_profile: cfg.opp_profile,
        },
    );

    nodes.push(ExactTurnNode::Fold {
        river_idx,
        payoffs: [0.0, 0.0],
    });
    let mut children = [0usize; HOLDEM_NUM_ACTIONS];
    for &a in legal {
        let next_game = game.apply_action(a);
        children[a as usize] =
            build_exact_turn_node(nodes, arena, &next_game, Some(a), river_idx, cfg);
    }

    nodes[idx] = ExactTurnNode::Decision {
        river_idx,
        data: ExactComboDecision::new(cur_p, legal_buf, legal_len, children, tables),
    };
    idx
}

pub(super) fn fill_exact_turn_allin_ev(
    ranges: &ExactTurnRanges,
    other_reach: &[f64],
    win_pay: f64,
    lose_pay: f64,
    out_ev: &mut [f64],
    scratch: &mut [f64],
) {
    let n = ranges.combos.len();
    out_ev[..n].fill(0.0);
    for rb in &ranges.rivers {
        fill_exact_combo_showdown_ev_indexed(
            &ranges.combos,
            &rb.sorted_order,
            &rb.tie_groups,
            other_reach,
            win_pay,
            lose_pay,
            scratch,
        );
        for i in 0..n {
            out_ev[i] += rb.prob * scratch[i];
        }
    }
    for i in 0..n {
        let up = ranges.unblocked_prob[i];
        if up > 1e-12 {
            out_ev[i] /= up;
        }
    }
}

fn traverse_exact_turn_cfr(
    nodes: &mut [ExactTurnNode],
    arena: &mut ExactComboArena,
    ranges: &ExactTurnRanges,
    ws: &mut ExactComboWorkspace,
    depth: usize,
    node_idx: usize,
    cfg: ExactComboSweepCfg,
) {
    ws.ensure_depth(depth + 1);
    let n = ranges.combos.len();

    match &nodes[node_idx] {
        ExactTurnNode::Fold { river_idx, payoffs } => {
            let blocked = river_idx.map(|r| ranges.rivers[r].card_id);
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
                fill_exact_combo_fold_ev(
                    &ranges.combos,
                    opp_r,
                    blocked,
                    eff_pay,
                    &mut frame.ret_ev,
                );
            } else {
                fill_exact_combo_fold_ev(
                    &ranges.combos,
                    &frame.cur_hero_reach[..n],
                    blocked,
                    eff_pay,
                    &mut frame.ret_ev,
                );
            }
            return;
        }
        ExactTurnNode::AllInShowdown {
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
            let (ret_ev, child_evs) = (&mut frame.ret_ev, &mut frame.child_evs[0]);
            if cfg.is_hero_sweep {
                let opp_r: &[f64] = if cfg.rnr_p > 1e-6 {
                    for i in 0..n {
                        frame.opp_sum_scratch[i] =
                            frame.cur_opp_reach[i] + frame.cur_opp_fix_reach[i];
                    }
                    &frame.opp_sum_scratch[..n]
                } else {
                    &frame.cur_opp_reach[..n]
                };
                fill_exact_turn_allin_ev(ranges, opp_r, win_pay, lose_pay, ret_ev, child_evs);
            } else {
                fill_exact_turn_allin_ev(
                    ranges,
                    &frame.cur_hero_reach[..n],
                    win_pay,
                    lose_pay,
                    ret_ev,
                    child_evs,
                );
            }
            return;
        }
        ExactTurnNode::RiverShowdown {
            river_idx,
            p0_contrib,
            p1_contrib,
        } => {
            let rb = &ranges.rivers[*river_idx];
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
                fill_exact_combo_showdown_ev_indexed(
                    &ranges.combos,
                    &rb.sorted_order,
                    &rb.tie_groups,
                    opp_r,
                    win_pay,
                    lose_pay,
                    &mut frame.ret_ev,
                );
            } else {
                fill_exact_combo_showdown_ev_indexed(
                    &ranges.combos,
                    &rb.sorted_order,
                    &rb.tie_groups,
                    &frame.cur_hero_reach[..n],
                    win_pay,
                    lose_pay,
                    &mut frame.ret_ev,
                );
            }
            return;
        }
        ExactTurnNode::ChanceRiver {
            branch_offset,
            branch_len,
            ..
        } => {
            let mut branches_buf = [(0usize, 0.0f64); MAX_STRATIFIED_RIVERS];
            let n_br = (*branch_len).min(MAX_STRATIFIED_RIVERS);
            branches_buf[..n_br]
                .copy_from_slice(&arena.chance_branches[*branch_offset..*branch_offset + n_br]);
            ws.frames[depth].ret_ev[..n].fill(0.0);
            for &(child_idx, prob) in &branches_buf[..n_br] {
                {
                    let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                    let cur = &cur_slice[depth];
                    let next = &mut next_slice[0];
                    next.cur_hero_reach[..n].copy_from_slice(&cur.cur_hero_reach[..n]);
                    next.cur_opp_reach[..n].copy_from_slice(&cur.cur_opp_reach[..n]);
                    next.cur_opp_fix_reach[..n].copy_from_slice(&cur.cur_opp_fix_reach[..n]);
                }
                traverse_exact_turn_cfr(nodes, arena, ranges, ws, depth + 1, child_idx, cfg);
                let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                let cur = &mut cur_slice[depth];
                let next = &next_slice[0];
                for i in 0..n {
                    cur.ret_ev[i] += prob * next.ret_ev[i];
                }
            }
            let cur_ev = &mut ws.frames[depth].ret_ev[..n];
            for i in 0..n {
                let up = ranges.unblocked_prob[i];
                if up > 1e-12 {
                    cur_ev[i] /= up;
                }
            }
            return;
        }
        ExactTurnNode::Decision { .. } => {}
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
        |n_nodes, ar, w, d, c| traverse_exact_turn_cfr(n_nodes, ar, ranges, w, d, c, cfg),
    );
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

/** Attempts an exact-combo $O(N)$ 2-street Turn+River PCFR+ solve, returning `None` if range exceeds cap. */
pub(in crate::cfr::subgame::turn) fn try_solve_exact_combo_turn(
    iter_ctx: &SubgameIterContext<'_>,
    params: &ExactSolveParams<'_>,
) -> Option<ExactSolveResult> {
    let hero_dist = iter_ctx.hero_reach_opt?;
    let pot = iter_ctx.contributions[0] + iter_ctx.contributions[1];
    let eff_rem =
        (iter_ctx.stack_size - iter_ctx.contributions[0].max(iter_ctx.contributions[1])).max(0);
    let exact_turn_cap = if params.effective_max_depth <= 1 {
        NUM_HOLE_COMBOS
    } else if eff_rem <= pot.saturating_mul(5) / 2 {
        220
    } else {
        160
    };
    let max_rivers = if eff_rem <= pot.saturating_mul(5) / 2 {
        MAX_STRATIFIED_RIVERS
    } else if eff_rem <= pot.saturating_mul(6) {
        12
    } else {
        10
    };
    let ranges = build_exact_turn_ranges(
        *iter_ctx.hole,
        iter_ctx.board,
        iter_ctx.reach_dist,
        hero_dist,
        exact_turn_cap,
        max_rivers,
        params.threads,
    )?;

    let board_4 = [
        iter_ctx.board[0],
        iter_ctx.board[1],
        iter_ctx.board[2],
        iter_ctx.board[3],
    ];
    let placeholder_river = ranges.rivers[0].card;
    let root_game = build_exact_root_game(iter_ctx, &board_4, &[placeholder_river], ROUND_TURN);

    let cfg = ExactTurnTreeCfg {
        my_player: iter_ctx.my_player,
        ranges: &ranges,
        opp_prior_bias: params.opp_prior_bias,
        opp_profile: params.opp_profile,
        blueprint_root_opt: params.blueprint_root_opt,
        max_depth_streets: params.effective_max_depth,
    };
    let n = ranges.combos.len();
    let rnr_p = compute_rnr_confidence(params.opp_prior_bias, params.opp_profile);
    let mut nodes = Vec::with_capacity(512);
    let mut arena =
        ExactComboArena::with_capacity(n * 1024, if rnr_p > 1e-6 { n * 512 } else { 0 }, 512);
    build_exact_turn_node(&mut nodes, &mut arena, &root_game, None, None, &cfg);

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
        num_iters: (params.effective_iterations / 14).clamp(64, 140),
        compute_root_evs: params.compute_root_evs,
        initial_opp_alt_ev: prior_opp_alt_ev.as_deref(),
        opp_ev_bounds: (-(iter_ctx.stack_size as f64), iter_ctx.stack_size as f64),
        icm_bf: params.icm_bf,
        deadline: params.deadline,
    };
    let mut res = run_exact_combo_cfr_driver(
        &mut nodes,
        &mut arena,
        &driver_cfg,
        |n_nodes, ar, ws, sweep_cfg| {
            traverse_exact_turn_cfr(n_nodes, ar, &ranges, ws, 0, 0, sweep_cfg);
        },
        |n_nodes, ar, child_idx| {
            eval_exact_turn_hero_avg(
                n_nodes,
                ar,
                &ranges,
                child_idx,
                &free_opp_init,
                &fix_opp_init,
                TurnAvgCfg {
                    my_player: iter_ctx.my_player,
                    rnr_p,
                    icm_bf: params.icm_bf,
                },
            )
        },
    )?;
    res.solved_posterior =
        collect_exact_turn_posterior(&nodes, &arena, &ranges, iter_ctx, board_4, rnr_p);
    Some(res)
}
