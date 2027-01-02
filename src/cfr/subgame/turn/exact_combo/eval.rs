/*!
 * Exact-Combo Turn Evaluation, Opponent CFV, and Cross-Street Posterior Collection.
 */

use super::{ExactTurnNode, ExactTurnRanges, fill_exact_turn_allin_ev};
use crate::{
    cfr::subgame::{
        exact_combo::{
            ExactComboArena, eval_single_hero_fold_ev, eval_single_hero_showdown_ev,
            exact_combo_icm_payoff, fill_exact_combo_fold_ev, fill_exact_combo_showdown_ev_indexed,
        },
        exact_common::{card_id, normalize_avg_dense},
        reach::{
            NUM_HOLE_COMBOS, OpponentReachDistribution, SolvedStreetPosterior,
            StreetActionPosterior, combo_index_from_ids,
        },
        solver::SubgameIterContext,
        turn::TURN_BOARD_CARDS,
    },
    game::{
        config::{HOLDEM_NUM_ACTIONS, ROUND_TURN},
        holdem::Card,
    },
};

#[derive(Clone, Copy)]
pub(super) struct TurnAvgCfg {
    pub my_player: usize,
    pub rnr_p: f64,
    pub icm_bf: f64,
}

pub(super) fn eval_exact_turn_hero_avg(
    nodes: &[ExactTurnNode],
    arena: &ExactComboArena,
    ranges: &ExactTurnRanges,
    node_idx: usize,
    opp_free: &[f64],
    opp_fix: &[f64],
    cfg: TurnAvgCfg,
) -> f64 {
    let n = opp_free.len();
    match &nodes[node_idx] {
        ExactTurnNode::Fold { river_idx, payoffs } => {
            let blocked = river_idx.map(|r| ranges.rivers[r].card_id);
            let eff_pay = exact_combo_icm_payoff(payoffs[cfg.my_player], true, cfg.icm_bf);
            if cfg.rnr_p > 1e-6 && !opp_fix.is_empty() {
                let opp_sum: Vec<f64> = (0..n).map(|i| opp_free[i] + opp_fix[i]).collect();
                eval_single_hero_fold_ev(
                    &ranges.combos,
                    ranges.hero_idx,
                    &opp_sum,
                    blocked,
                    eff_pay,
                )
            } else {
                eval_single_hero_fold_ev(
                    &ranges.combos,
                    ranges.hero_idx,
                    opp_free,
                    blocked,
                    eff_pay,
                )
            }
        }
        ExactTurnNode::AllInShowdown {
            p0_contrib,
            p1_contrib,
        } => {
            let (win_pay, raw_lose_pay) = if cfg.my_player == 0 {
                (*p1_contrib, -*p0_contrib)
            } else {
                (*p0_contrib, -*p1_contrib)
            };
            let lose_pay = exact_combo_icm_payoff(raw_lose_pay, true, cfg.icm_bf);
            let opp_buf;
            let eff_opp: &[f64] = if cfg.rnr_p > 1e-6 && !opp_fix.is_empty() {
                opp_buf = (0..n).map(|i| opp_free[i] + opp_fix[i]).collect::<Vec<_>>();
                &opp_buf
            } else {
                opp_free
            };
            let hc = &ranges.combos[ranges.hero_idx];
            let mut ev_sum = 0.0f64;
            let mut scratch = vec![0.0f64; n];
            for rb in &ranges.rivers {
                if hc.c0 == rb.card_id || hc.c1 == rb.card_id {
                    continue;
                }
                fill_exact_combo_showdown_ev_indexed(
                    &ranges.combos,
                    &rb.sorted_order,
                    &rb.tie_groups,
                    eff_opp,
                    win_pay,
                    lose_pay,
                    &mut scratch,
                );
                ev_sum += rb.prob * scratch[ranges.hero_idx];
            }
            let up = ranges.unblocked_prob[ranges.hero_idx];
            if up > 1e-12 { ev_sum / up } else { 0.0 }
        }
        ExactTurnNode::RiverShowdown {
            river_idx,
            p0_contrib,
            p1_contrib,
        } => {
            let rb = &ranges.rivers[*river_idx];
            let hc = &ranges.combos[ranges.hero_idx];
            if hc.c0 == rb.card_id || hc.c1 == rb.card_id {
                return 0.0;
            }
            let (win_pay, raw_lose_pay) = if cfg.my_player == 0 {
                (*p1_contrib, -*p0_contrib)
            } else {
                (*p0_contrib, -*p1_contrib)
            };
            let lose_pay = exact_combo_icm_payoff(raw_lose_pay, true, cfg.icm_bf);
            let opp_buf;
            let eff_opp: &[f64] = if cfg.rnr_p > 1e-6 && !opp_fix.is_empty() {
                opp_buf = (0..n).map(|i| opp_free[i] + opp_fix[i]).collect::<Vec<_>>();
                &opp_buf
            } else {
                opp_free
            };
            let mut scratch = vec![0.0f64; n];
            fill_exact_combo_showdown_ev_indexed(
                &ranges.combos,
                &rb.sorted_order,
                &rb.tie_groups,
                eff_opp,
                win_pay,
                lose_pay,
                &mut scratch,
            );
            let _ = eval_single_hero_showdown_ev;
            scratch[ranges.hero_idx]
        }
        ExactTurnNode::ChanceRiver {
            branch_offset,
            branch_len,
            ..
        } => {
            let mut ev_sum = 0.0f64;
            for &(child_idx, prob) in
                &arena.chance_branches[*branch_offset..*branch_offset + *branch_len]
            {
                ev_sum += prob
                    * eval_exact_turn_hero_avg(
                        nodes, arena, ranges, child_idx, opp_free, opp_fix, cfg,
                    );
            }
            let up = ranges.unblocked_prob[ranges.hero_idx];
            if up > 1e-12 { ev_sum / up } else { 0.0 }
        }
        ExactTurnNode::Decision { data, .. } => {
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
                            * eval_exact_turn_hero_avg(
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
                        total_ev += eval_exact_turn_hero_avg(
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

struct ExactTurnWalkCtx<'a> {
    arena: &'a ExactComboArena,
    ranges: &'a ExactTurnRanges,
    my_player: usize,
    rnr_p: f64,
    stack_size: i32,
}

fn eval_exact_turn_opp_cfv_vec(
    nodes: &[ExactTurnNode],
    ctx: &ExactTurnWalkCtx<'_>,
    node_idx: usize,
    hero_reach: &[f64],
    out: &mut [f64],
) {
    let arena = ctx.arena;
    let ranges = ctx.ranges;
    let my_player = ctx.my_player;
    let rnr_p = ctx.rnr_p;
    let n = ranges.combos.len();
    let opp_player = 1 - my_player;
    match &nodes[node_idx] {
        ExactTurnNode::Fold { river_idx, payoffs } => {
            let blocked = river_idx.map(|r| ranges.rivers[r].card_id);
            fill_exact_combo_fold_ev(
                &ranges.combos,
                hero_reach,
                blocked,
                payoffs[opp_player],
                out,
            );
        }
        ExactTurnNode::AllInShowdown {
            p0_contrib,
            p1_contrib,
        } => {
            let (win_pay, lose_pay) = if opp_player == 0 {
                (*p1_contrib, -*p0_contrib)
            } else {
                (*p0_contrib, -*p1_contrib)
            };
            let mut scratch = vec![0.0f64; n];
            fill_exact_turn_allin_ev(ranges, hero_reach, win_pay, lose_pay, out, &mut scratch);
        }
        ExactTurnNode::RiverShowdown {
            river_idx,
            p0_contrib,
            p1_contrib,
        } => {
            let rb = &ranges.rivers[*river_idx];
            let (win_pay, lose_pay) = if opp_player == 0 {
                (*p1_contrib, -*p0_contrib)
            } else {
                (*p0_contrib, -*p1_contrib)
            };
            fill_exact_combo_showdown_ev_indexed(
                &ranges.combos,
                &rb.sorted_order,
                &rb.tie_groups,
                hero_reach,
                win_pay,
                lose_pay,
                out,
            );
        }
        ExactTurnNode::ChanceRiver {
            branch_offset,
            branch_len,
            ..
        } => {
            out[..n].fill(0.0);
            let mut child_ev = vec![0.0f64; n];
            for &(child_idx, prob) in
                &arena.chance_branches[*branch_offset..*branch_offset + *branch_len]
            {
                eval_exact_turn_opp_cfv_vec(nodes, ctx, child_idx, hero_reach, &mut child_ev);
                for i in 0..n {
                    out[i] += prob * child_ev[i];
                }
            }
            for i in 0..n {
                let up = ranges.unblocked_prob[i];
                if up > 1e-12 {
                    out[i] /= up;
                }
            }
        }
        ExactTurnNode::Decision { data, .. } => {
            out[..n].fill(0.0);
            let legal_len = data.legal_len;
            let act_slice = &data.legal[..legal_len];
            let mut child_ev = vec![0.0f64; n];
            if data.player == my_player {
                let mut hero_strats = vec![[0.0f64; HOLDEM_NUM_ACTIONS]; n];
                for (i, slot) in hero_strats.iter_mut().enumerate() {
                    let base = data.data_offset + i * legal_len;
                    *slot = normalize_avg_dense(
                        &arena.strat_sums[base..base + legal_len],
                        &arena.regrets[base..base + legal_len],
                        act_slice,
                    );
                }
                let mut next_hero = vec![0.0f64; n];
                for &a in act_slice {
                    let ai = a as usize;
                    let mut sum_h = 0.0f64;
                    for i in 0..n {
                        let w = hero_reach[i] * hero_strats[i][ai];
                        next_hero[i] = w;
                        sum_h += w;
                    }
                    if sum_h > 1e-15 {
                        eval_exact_turn_opp_cfv_vec(
                            nodes,
                            ctx,
                            data.children[ai],
                            &next_hero,
                            &mut child_ev,
                        );
                        for i in 0..n {
                            out[i] += child_ev[i];
                        }
                    }
                }
            } else {
                let use_fix = rnr_p > 1e-6 && data.fix_offset != usize::MAX;
                let mut opp_strats = vec![[0.0f64; HOLDEM_NUM_ACTIONS]; n];
                for (i, slot) in opp_strats.iter_mut().enumerate() {
                    let base = data.data_offset + i * legal_len;
                    *slot = normalize_avg_dense(
                        &arena.strat_sums[base..base + legal_len],
                        &arena.regrets[base..base + legal_len],
                        act_slice,
                    );
                }
                let free_w = 1.0 - rnr_p;
                for (k, &a) in act_slice.iter().enumerate() {
                    let ai = a as usize;
                    eval_exact_turn_opp_cfv_vec(
                        nodes,
                        ctx,
                        data.children[ai],
                        hero_reach,
                        &mut child_ev,
                    );
                    if use_fix {
                        for i in 0..n {
                            let fp = arena.opp_fixed_strats[data.fix_offset + i * legal_len + k];
                            out[i] += (free_w * opp_strats[i][ai] + rnr_p * fp) * child_ev[i];
                        }
                    } else {
                        for i in 0..n {
                            out[i] += opp_strats[i][ai] * child_ev[i];
                        }
                    }
                }
            }
        }
    }
}

struct ExactTurnPostCursor<'a> {
    suffix: [u8; 4],
    len: usize,
    hero_mults: &'a [f64],
    opp_free_mults: &'a [f64],
    opp_fix_mults: &'a [f64],
}

fn collect_exact_turn_paths(
    nodes: &[ExactTurnNode],
    ctx: &ExactTurnWalkCtx<'_>,
    node_idx: usize,
    cursor: &ExactTurnPostCursor<'_>,
    out_paths: &mut Vec<StreetActionPosterior>,
) {
    let arena = ctx.arena;
    let ranges = ctx.ranges;
    let my_player = ctx.my_player;
    let rnr_p = ctx.rnr_p;
    let stack_size = ctx.stack_size;
    let trans_pot = match &nodes[node_idx] {
        ExactTurnNode::AllInShowdown {
            p0_contrib,
            p1_contrib,
        } => Some((p0_contrib + p1_contrib).round() as i32),
        ExactTurnNode::ChanceRiver { pot, .. } => Some(*pot),
        _ => None,
    };
    let n = ranges.combos.len();
    if let Some(transition_pot) = trans_pot {
        if cursor.len == 0 {
            return;
        }
        let mut h_cond = vec![0.0f64; n];
        let mut h_mass = 0.0f64;
        for i in 0..n {
            let w = ranges.hero_reach_init[i] * cursor.hero_mults[i];
            h_cond[i] = w;
            h_mass += w;
        }
        let opp_cfvs = if h_mass > 1e-12 {
            let inv = 1.0 / h_mass;
            for w in &mut h_cond {
                *w *= inv;
            }
            let mut buf = vec![0.0f64; n];
            eval_exact_turn_opp_cfv_vec(nodes, ctx, node_idx, &h_cond, &mut buf);
            buf
        } else {
            Vec::new()
        };
        let opp_mults: Vec<f64> = cursor
            .opp_free_mults
            .iter()
            .zip(cursor.opp_fix_mults.iter())
            .map(|(&f, &x)| f + x)
            .collect();
        out_paths.push(StreetActionPosterior {
            suffix: cursor.suffix,
            suffix_len: cursor.len as u8,
            hero_mults: cursor.hero_mults.to_vec(),
            opp_mults,
            opp_cfvs,
            transition_pot,
            transition_stack: stack_size,
        });
        return;
    }
    if cursor.len >= 4 {
        return;
    }
    if let ExactTurnNode::Decision {
        river_idx: None,
        data,
    } = &nodes[node_idx]
    {
        let legal_len = data.legal_len;
        let act_slice = &data.legal[..legal_len];
        let is_hero_turn = data.player == my_player;
        let use_fix = !is_hero_turn && rnr_p > 1e-6 && data.fix_offset != usize::MAX;
        let mut strats = vec![[0.0f64; HOLDEM_NUM_ACTIONS]; n];
        for (i, slot) in strats.iter_mut().enumerate() {
            let base = data.data_offset + i * legal_len;
            *slot = normalize_avg_dense(
                &arena.strat_sums[base..base + legal_len],
                &arena.regrets[base..base + legal_len],
                act_slice,
            );
        }
        let mut next_hero = cursor.hero_mults.to_vec();
        let mut next_opp_free = cursor.opp_free_mults.to_vec();
        let mut next_opp_fix = cursor.opp_fix_mults.to_vec();
        for (k, &a) in act_slice.iter().enumerate() {
            let ai = a as usize;
            let mut active_mass = 0.0f64;
            if is_hero_turn {
                for i in 0..n {
                    let v = cursor.hero_mults[i] * strats[i][ai];
                    next_hero[i] = v;
                    active_mass += v;
                }
            } else {
                for i in 0..n {
                    let vf = cursor.opp_free_mults[i] * strats[i][ai];
                    next_opp_free[i] = vf;
                    active_mass += vf;
                }
                if use_fix {
                    for i in 0..n {
                        let fp = arena.opp_fixed_strats[data.fix_offset + i * legal_len + k];
                        let vx = cursor.opp_fix_mults[i] * fp;
                        next_opp_fix[i] = vx;
                        active_mass += vx;
                    }
                }
            }
            if active_mass > 1e-12 {
                let mut next_suffix = cursor.suffix;
                next_suffix[cursor.len] = a;
                let next_cursor = ExactTurnPostCursor {
                    suffix: next_suffix,
                    len: cursor.len + 1,
                    hero_mults: &next_hero,
                    opp_free_mults: &next_opp_free,
                    opp_fix_mults: &next_opp_fix,
                };
                collect_exact_turn_paths(nodes, ctx, data.children[ai], &next_cursor, out_paths);
            }
        }
    }
}

pub(super) fn collect_exact_turn_posterior(
    nodes: &[ExactTurnNode],
    arena: &ExactComboArena,
    ranges: &ExactTurnRanges,
    iter_ctx: &SubgameIterContext<'_>,
    board_4: [Card; TURN_BOARD_CARDS],
    rnr_p: f64,
) -> Option<SolvedStreetPosterior> {
    let hero_dist = iter_ctx.hero_reach_opt?;
    let n = ranges.combos.len();
    let init_hero = vec![1.0f64; n];
    let init_opp_free = vec![1.0 - rnr_p; n];
    let init_opp_fix = vec![rnr_p; n];
    let cursor = ExactTurnPostCursor {
        suffix: [0; 4],
        len: 0,
        hero_mults: &init_hero,
        opp_free_mults: &init_opp_free,
        opp_fix_mults: &init_opp_fix,
    };
    let walk_ctx = ExactTurnWalkCtx {
        arena,
        ranges,
        my_player: iter_ctx.my_player,
        rnr_p,
        stack_size: iter_ctx.stack_size,
    };
    let mut paths = Vec::new();
    collect_exact_turn_paths(nodes, &walk_ctx, 0, &cursor, &mut paths);
    if paths.is_empty() {
        return None;
    }

    let mut combo_bucket = Box::new([u16::MAX; NUM_HOLE_COMBOS]);
    for (i, c) in ranges.combos.iter().enumerate() {
        combo_bucket[c.combo_idx as usize] = i.min(u16::MAX as usize - 1) as u16;
    }
    let build_base = |dist: &OpponentReachDistribution| {
        let mut base_weights = Box::new([1e-5f64; NUM_HOLE_COMBOS]);
        let inv = if dist.total_weight > 1e-12 {
            1.0 / dist.total_weight
        } else {
            1.0
        };
        for (&combo, &w) in dist.combos.iter().zip(dist.weights.iter()) {
            if combo[0] != combo[1] {
                let idx = combo_index_from_ids(card_id(combo[0]), card_id(combo[1]));
                base_weights[idx] = (w * inv).max(1e-6);
            }
        }
        base_weights
    };

    let mut board_prefix = [Card::default(); 5];
    board_prefix[..TURN_BOARD_CARDS].copy_from_slice(&board_4);
    Some(SolvedStreetPosterior {
        round: ROUND_TURN,
        my_player: iter_ctx.my_player,
        board_prefix,
        board_len: TURN_BOARD_CARDS,
        root_actions_len: iter_ctx.hist_rounds[(ROUND_TURN - 1) as usize].len(),
        hero_combo_bucket: combo_bucket.clone(),
        opp_combo_bucket: combo_bucket,
        hero_base_weights: build_base(hero_dist),
        opp_base_weights: build_base(iter_ctx.reach_dist),
        paths,
    })
}
