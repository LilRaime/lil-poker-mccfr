/*!
 * Exact Deterministic Vectorized River CFR+ Solver.
 *
 * Compresses opponent and non-clairvoyant hero ranges into compact score-quantile
 * buckets (`<= 16`, with Hero's exact hand preserved in slot 0) and solves the
 * public River betting tree across blocker-aware showdown matrices with zero sampling noise.
 */

use super::exact_cfr::{
    ExactDecisionData, ExactDecisionNode, ExactDriverCfg, ExactStep, ExactSweepCfg, ExactTreeArena,
    SolverWorkspace, eval_decision_pairwise_p0_ev_mat, eval_exact_decision_avg, eval_fold_avg,
    eval_showdown_avg, fill_fold_ev_compat, fill_showdown_ev, run_exact_cfr_driver,
    traverse_exact_decision,
};
use super::exact_common::{
    DecisionNodeInitCfg, ExactSolveParams, ExactSolveResult, NUM_SEMANTIC_BANDS, OppComboTotals,
    RIVER_BAND_PRIORITIES, ScoredCardCombo, allocate_band_slots, build_exact_root_game, card_id,
    count_active_combos, dynamic_street_bucket_cap, filter_exact_tree_actions_buf,
    pairwise_sorted_win_lose_compat_with_totals, push_decision_node_tables, same_hole_cards,
};
use super::reach::{CachedStreetCfv, OpponentReachDistribution, combo_index_from_ids};
use super::solver::{OppStreetProfile, SubgameIterContext};
use crate::{
    cfr::abstraction::{
        BUCKET_TOP_PAIR_MIN, BUCKET_TRIPS_MIN, BUCKET_TWO_PAIR_MIN,
        postflop_equity_bucket_with_score,
    },
    game::{
        config::{FOLD, HOLDEM_NUM_ACTIONS, NUM_COMMUNITY_CARDS, NUM_SUITS, ROUND_RIVER},
        holdem::{Card, TexasHoldemGame, evaluate_7cards},
    },
};

struct RiverBucket {
    base_bucket: u8,
    combos: Vec<ScoredCardCombo>,
}

struct RiverRanges {
    hero_buckets: Vec<RiverBucket>,
    opp_buckets: Vec<RiverBucket>,
    hero_bases: Vec<u8>,
    opp_bases: Vec<u8>,
    hero_reach_init: Vec<f64>,
    opp_reach_init: Vec<f64>,
    /* Row-major `[hero_bucket * num_opp_buckets + opp_bucket]`. */
    win_mat: Vec<f32>,
    lose_mat: Vec<f32>,
    compat_mat: Vec<f32>,
}

#[derive(Clone)]
enum RiverNode {
    Fold { payoffs: [f64; 2] },
    Showdown { p0_contrib: f64, p1_contrib: f64 },
    Decision(ExactDecisionData),
}

impl ExactDecisionNode for RiverNode {
    #[inline]
    fn decision(&self) -> Option<&ExactDecisionData> {
        match self {
            RiverNode::Decision(data) => Some(data),
            _ => None,
        }
    }
}

struct RiverBlockerMask {
    flush_suit: Option<usize>,
    nut_rank: u8,
    second_nut_rank: u8,
    straight_missing_mask: u16,
}

impl RiverBlockerMask {
    fn from_board(board_5: &[Card; NUM_COMMUNITY_CARDS]) -> Self {
        let mut suit_counts = [0u8; NUM_SUITS];
        let mut suit_masks = [0u16; NUM_SUITS];
        let mut board_mask = 0u16;
        for &c in board_5 {
            let s = c.suit as usize;
            let bit = 1u16 << (c.rank as usize);
            suit_counts[s] += 1;
            suit_masks[s] |= bit;
            board_mask |= bit;
        }
        let max_suit_cnt = suit_counts.iter().copied().max().unwrap_or(0);
        if max_suit_cnt == 3
            && let Some((fs, _)) = suit_counts.iter().enumerate().find(|&(_, &cnt)| cnt == 3)
        {
            let unseen = 0x1FFFu16 & !suit_masks[fs];
            let nut_rank = (15 - unseen.leading_zeros()) as u8;
            let unseen_no_nut = unseen & !(1u16 << nut_rank);
            let second_nut_rank = if unseen_no_nut != 0 {
                (15 - unseen_no_nut.leading_zeros()) as u8
            } else {
                nut_rank
            };
            return Self {
                flush_suit: Some(fs),
                nut_rank,
                second_nut_rank,
                straight_missing_mask: 0,
            };
        }
        let mut straight_missing_mask = 0u16;
        if max_suit_cnt < 3 {
            for start in (0..=8usize).rev() {
                let win_mask = 0x1Fu16 << start;
                if (board_mask & win_mask).count_ones() >= 3 {
                    straight_missing_mask = win_mask & !board_mask;
                    break;
                }
            }
            if straight_missing_mask == 0 && (board_mask & 0x100Fu16).count_ones() >= 3 {
                straight_missing_mask = 0x100Fu16 & !board_mask;
            }
        }
        Self {
            flush_suit: None,
            nut_rank: 0,
            second_nut_rank: 0,
            straight_missing_mask,
        }
    }

    #[inline]
    fn blocker_tag(&self, combo: [Card; 2], category: u64) -> u8 {
        if let Some(fs) = self.flush_suit
            && category < 5
        {
            let mut tag = 0u8;
            for c in combo {
                if c.suit as usize == fs {
                    let r = c.rank as u8;
                    if r == self.nut_rank {
                        return 2;
                    }
                    if r == self.second_nut_rank {
                        tag = 1;
                    }
                }
            }
            return tag;
        }
        if self.straight_missing_mask != 0 && category < 4 {
            let hole_mask = (1u16 << (combo[0].rank as usize)) | (1u16 << (combo[1].rank as usize));
            if (hole_mask & self.straight_missing_mask) != 0 {
                return 1;
            }
        }
        0
    }
}

type RiverClusterEntry = (u8, u8, u64, [Card; 2], f64);

fn finalize_quantile_bucket(group: &[RiverClusterEntry]) -> (RiverBucket, f64) {
    let mut combos: Vec<ScoredCardCombo> = Vec::with_capacity(group.len());
    let mut total_w = 0.0f64;

    for &(_, _, score, combo, w) in group {
        combos.push((score, card_id(combo[0]), card_id(combo[1]), w));
        total_w += w;
    }

    let half_w = total_w * 0.5;
    let mut cum_w = 0.0f64;
    let mut base_bucket = group[group.len() / 2].1;
    for &(_, base, _, _, w) in group {
        cum_w += w;
        if cum_w >= half_w {
            base_bucket = base;
            break;
        }
    }

    combos.sort_unstable_by_key(|&(score, _, _, _)| score);
    let inv = if total_w > 1e-15 { 1.0 / total_w } else { 0.0 };
    for c in &mut combos {
        c.3 *= inv;
    }

    (
        RiverBucket {
            base_bucket,
            combos,
        },
        total_w,
    )
}

fn push_river_entry(
    entries: &mut [Vec<RiverClusterEntry>; NUM_SEMANTIC_BANDS],
    band_masses: &mut [f64; NUM_SEMANTIC_BANDS],
    board_5: &[Card; NUM_COMMUNITY_CARDS],
    score: u64,
    combo: [Card; 2],
    w: f64,
    blocker_mask: &RiverBlockerMask,
) {
    let category = score >> 32;
    let base = postflop_equity_bucket_with_score(&combo, board_5, score) as u8;
    let band = if category == 0 {
        0
    } else if base < BUCKET_TOP_PAIR_MIN as u8 {
        1
    } else if base < BUCKET_TWO_PAIR_MIN as u8 {
        2
    } else if base < BUCKET_TRIPS_MIN as u8 {
        3
    } else {
        4
    };
    let blocker = if band < 2 {
        blocker_mask.blocker_tag(combo, category)
    } else {
        0
    };
    entries[band].push((blocker, base, score, combo, w));
    band_masses[band] += w;
}

fn count_distinct_river_keys(entries: &[RiverClusterEntry]) -> usize {
    if entries.is_empty() {
        return 0;
    }
    let mut cnt = 1usize;
    for i in 1..entries.len() {
        if (entries[i].0, entries[i].2) != (entries[i - 1].0, entries[i - 1].2) {
            cnt += 1;
        }
    }
    cnt
}

fn cluster_river_dynamic(
    mut band_entries: [Vec<RiverClusterEntry>; NUM_SEMANTIC_BANDS],
    band_masses: &[f64; NUM_SEMANTIC_BANDS],
    max_buckets: usize,
) -> (Vec<RiverBucket>, Vec<f64>) {
    let mut band_distinct = [0usize; NUM_SEMANTIC_BANDS];
    for b in 0..NUM_SEMANTIC_BANDS {
        band_entries[b].sort_unstable_by_key(|&(blocker, _, score, _, _)| (blocker, score));
        band_distinct[b] = count_distinct_river_keys(&band_entries[b]);
    }
    let slots = allocate_band_slots(
        band_masses,
        &band_distinct,
        &RIVER_BAND_PRIORITIES,
        max_buckets,
    );

    let mut buckets = Vec::with_capacity(max_buckets);
    let mut bucket_weights = Vec::with_capacity(max_buckets);
    for b in 0..NUM_SEMANTIC_BANDS {
        let cap = slots[b];
        let list = &band_entries[b];
        if cap == 0 || list.is_empty() {
            continue;
        }
        let mut rem_w = band_masses[b];
        let exact_keys = band_distinct[b] <= cap;
        let mut emitted = 0usize;
        let mut start = 0usize;
        let mut cur_w = 0.0f64;
        for idx in 0..list.len() {
            cur_w += list[idx].4;
            let is_last = idx + 1 == list.len();
            let next_same_key =
                !is_last && (list[idx + 1].0, list[idx + 1].2) == (list[idx].0, list[idx].2);
            let blocker_boundary = !is_last && b == 0 && list[idx + 1].0 != list[idx].0;
            let can_split = emitted + 1 < cap;
            let rem_slots = (cap - emitted).max(1) as f64;
            let dyn_target = (rem_w / rem_slots).max(1e-15);
            if is_last
                || (!next_same_key
                    && can_split
                    && (exact_keys
                        || cur_w >= dyn_target
                        || (blocker_boundary && cur_w >= dyn_target * 0.20)))
            {
                let (rb, bw) = finalize_quantile_bucket(&list[start..=idx]);
                buckets.push(rb);
                bucket_weights.push(bw);
                emitted += 1;
                rem_w = (rem_w - bw).max(0.0);
                start = idx + 1;
                cur_w = 0.0;
            }
        }
    }

    (buckets, bucket_weights)
}

fn build_river_ranges(
    hole: [Card; 2],
    board: &[Card],
    opp_dist: &OpponentReachDistribution,
    hero_dist: &OpponentReachDistribution,
    max_buckets: usize,
) -> Option<RiverRanges> {
    if board.len() != NUM_COMMUNITY_CARDS {
        return None;
    }
    let board_5: [Card; NUM_COMMUNITY_CARDS] = [board[0], board[1], board[2], board[3], board[4]];
    let blocker_mask = RiverBlockerMask::from_board(&board_5);

    let mut opp_entries: [Vec<RiverClusterEntry>; NUM_SEMANTIC_BANDS] = Default::default();
    let mut opp_masses = [0.0f64; NUM_SEMANTIC_BANDS];
    for (&combo, &w) in opp_dist.combos.iter().zip(opp_dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        let score = evaluate_7cards(&combo, &board_5);
        push_river_entry(
            &mut opp_entries,
            &mut opp_masses,
            &board_5,
            score,
            combo,
            w,
            &blocker_mask,
        );
    }
    let (opp_buckets, mut opp_reach_init) =
        cluster_river_dynamic(opp_entries, &opp_masses, max_buckets);
    let opp_total: f64 = opp_reach_init.iter().sum();
    if opp_buckets.is_empty() || opp_total <= 1e-12 {
        return None;
    }
    let inv_opp = 1.0 / opp_total;
    for w in &mut opp_reach_init {
        *w *= inv_opp;
    }

    let hero_score = evaluate_7cards(&hole, &board_5);
    let hero_base = postflop_equity_bucket_with_score(&hole, &board_5, hero_score) as u8;
    let mut exact_hole_w = 0.0f64;
    let mut hero_entries: [Vec<RiverClusterEntry>; NUM_SEMANTIC_BANDS] = Default::default();
    let mut hero_masses = [0.0f64; NUM_SEMANTIC_BANDS];

    for (&combo, &w) in hero_dist.combos.iter().zip(hero_dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        if same_hole_cards(combo, hole) {
            exact_hole_w += w;
            continue;
        }
        let score = evaluate_7cards(&combo, &board_5);
        push_river_entry(
            &mut hero_entries,
            &mut hero_masses,
            &board_5,
            score,
            combo,
            w,
            &blocker_mask,
        );
    }

    let (mut other_hero_buckets, other_hero_weights) =
        cluster_river_dynamic(hero_entries, &hero_masses, max_buckets);
    let mut hero_buckets = Vec::with_capacity(other_hero_buckets.len() + 1);
    let mut hero_reach_init = Vec::with_capacity(other_hero_weights.len() + 1);

    let slot0_w = exact_hole_w.max(1e-4);
    hero_buckets.push(RiverBucket {
        base_bucket: hero_base,
        combos: vec![(hero_score, card_id(hole[0]), card_id(hole[1]), 1.0)],
    });
    hero_reach_init.push(slot0_w);
    hero_buckets.append(&mut other_hero_buckets);
    hero_reach_init.extend(other_hero_weights);

    let hero_total: f64 = hero_reach_init.iter().sum();
    let inv_hero = 1.0 / hero_total.max(1e-12);
    for w in &mut hero_reach_init {
        *w *= inv_hero;
    }

    let hero_bases: Vec<u8> = hero_buckets.iter().map(|b| b.base_bucket).collect();
    let opp_bases: Vec<u8> = opp_buckets.iter().map(|b| b.base_bucket).collect();
    let opp_totals: Vec<OppComboTotals> = opp_buckets
        .iter()
        .map(|ob| OppComboTotals::from_combos(&ob.combos))
        .collect();
    let h_len = hero_buckets.len();
    let o_len = opp_buckets.len();
    let mat_len = h_len * o_len;
    let mut win_mat = vec![0.0f32; mat_len];
    let mut lose_mat = vec![0.0f32; mat_len];
    let mut compat_mat = vec![1.0f32; mat_len];

    for (h, hb) in hero_buckets.iter().enumerate() {
        for (o, (ob, ot)) in opp_buckets.iter().zip(opp_totals.iter()).enumerate() {
            let (win_c, lose_c, compat_c) =
                pairwise_sorted_win_lose_compat_with_totals(&hb.combos, &ob.combos, ot);
            let cell = h * o_len + o;
            win_mat[cell] = win_c as f32;
            lose_mat[cell] = lose_c as f32;
            compat_mat[cell] = compat_c as f32;
        }
    }

    Some(RiverRanges {
        hero_buckets,
        opp_buckets,
        hero_bases,
        opp_bases,
        hero_reach_init,
        opp_reach_init,
        win_mat,
        lose_mat,
        compat_mat,
    })
}

struct TreeBuildCfg<'a> {
    my_player: usize,
    ranges: &'a RiverRanges,
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
    blueprint_root_opt: Option<&'a [f64; HOLDEM_NUM_ACTIONS]>,
}

fn build_river_node(
    nodes: &mut Vec<RiverNode>,
    arena: &mut ExactTreeArena,
    game: &TexasHoldemGame,
    last_action: Option<u8>,
    cfg: &TreeBuildCfg<'_>,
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
    let legal_len = filter_exact_tree_actions_buf(game, cur_p, is_root, 2, &mut legal_buf);
    if legal_len == 0 {
        nodes.push(RiverNode::Showdown {
            p0_contrib: game.contributions[0] as f64,
            p1_contrib: game.contributions[1] as f64,
        });
        return idx;
    }

    let legal = &legal_buf[..legal_len];
    let tables = push_decision_node_tables(
        arena,
        game,
        &DecisionNodeInitCfg {
            cur_p,
            my_player: cfg.my_player,
            is_root,
            legal,
            hero_bases: &cfg.ranges.hero_bases,
            opp_bases: &cfg.ranges.opp_bases,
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
        children[a as usize] = build_river_node(nodes, arena, &next_game, Some(a), cfg);
    }

    let opp = 1 - cur_p;
    let facing_bet = game.contributions[opp] > game.contributions[cur_p];
    nodes[idx] = RiverNode::Decision(ExactDecisionData::new(
        cur_p, facing_bet, legal_buf, legal_len, children, tables,
    ));
    idx
}

fn traverse_river_cfr(
    nodes: &mut [RiverNode],
    arena: &mut ExactTreeArena,
    ranges: &RiverRanges,
    ws: &mut SolverWorkspace,
    depth: usize,
    node_idx: usize,
    cfg: ExactSweepCfg,
) {
    ws.ensure_depth(depth + 1);
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();

    match &nodes[node_idx] {
        RiverNode::Fold { payoffs } => {
            fill_fold_ev_compat(
                &mut ws.frames[depth],
                &ranges.compat_mat,
                h_len,
                o_len,
                cfg.is_hero_sweep,
                payoffs[cfg.player],
            );
            return;
        }
        RiverNode::Showdown {
            p0_contrib,
            p1_contrib,
        } => {
            fill_showdown_ev(
                &mut ws.frames[depth],
                &ranges.win_mat,
                &ranges.lose_mat,
                (h_len, o_len),
                (*p0_contrib, *p1_contrib),
                cfg,
            );
            return;
        }
        RiverNode::Decision(_) => {}
    }

    traverse_exact_decision(
        nodes,
        arena,
        ws,
        ExactStep {
            depth,
            node_idx,
            h_len,
            o_len,
            cfg,
        },
        &ranges.opp_bases,
        |n, ar, w, d, c| traverse_river_cfr(n, ar, ranges, w, d, c, cfg),
    );
}

fn eval_hero_exact_avg(
    nodes: &[RiverNode],
    arena: &ExactTreeArena,
    ranges: &RiverRanges,
    node_idx: usize,
    opp_reach: &[f64],
    my_player: usize,
    has_opp_lock: bool,
) -> f64 {
    match &nodes[node_idx] {
        RiverNode::Fold { payoffs } => {
            eval_fold_avg(opp_reach, &ranges.compat_mat, payoffs[my_player])
        }
        RiverNode::Showdown {
            p0_contrib,
            p1_contrib,
        } => eval_showdown_avg(
            opp_reach,
            &ranges.win_mat,
            &ranges.lose_mat,
            (*p0_contrib, *p1_contrib),
            my_player,
        ),
        RiverNode::Decision(data) => eval_exact_decision_avg(
            data,
            arena,
            &ranges.opp_bases,
            opp_reach,
            my_player,
            has_opp_lock,
            |child_idx, next_opp| {
                eval_hero_exact_avg(
                    nodes,
                    arena,
                    ranges,
                    child_idx,
                    next_opp,
                    my_player,
                    has_opp_lock,
                )
            },
        ),
    }
}

fn project_cfv_to_river_buckets(
    cfv: &CachedStreetCfv,
    opp_buckets: &[RiverBucket],
) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(opp_buckets.len());
    let mut any_valid = false;
    for rb in opp_buckets {
        let mut w_sum = 0.0f64;
        let mut v_sum = 0.0f64;
        for &(_, id0, id1, w) in &rb.combos {
            if id0 == id1 || !w.is_finite() || w <= 0.0 {
                continue;
            }
            let v = cfv.cfvs[combo_index_from_ids(id0, id1)];
            if v.is_finite() {
                w_sum += w;
                v_sum += w * v;
            }
        }
        if w_sum > 1e-12 {
            out.push(v_sum / w_sum);
            any_valid = true;
        } else {
            out.push(f64::NAN);
        }
    }
    any_valid.then_some(out)
}

/** Runs exact deterministic vectorized PCFR+ on a 5-card River subgame. */
pub(super) fn solve_exact_river(
    iter_ctx: &SubgameIterContext<'_>,
    params: &ExactSolveParams<'_>,
) -> Option<ExactSolveResult> {
    let hero_dist = iter_ctx.hero_reach_opt?;
    let pot = iter_ctx.contributions[0] + iter_ctx.contributions[1];
    let eff_rem =
        (iter_ctx.stack_size - iter_ctx.contributions[0].max(iter_ctx.contributions[1])).max(0);
    let max_buckets = dynamic_street_bucket_cap(
        ROUND_RIVER,
        1,
        pot,
        eff_rem,
        count_active_combos(iter_ctx.reach_dist),
    );
    let ranges = build_river_ranges(
        *iter_ctx.hole,
        iter_ctx.board,
        iter_ctx.reach_dist,
        hero_dist,
        max_buckets,
    )?;

    let board_5 = [
        iter_ctx.board[0],
        iter_ctx.board[1],
        iter_ctx.board[2],
        iter_ctx.board[3],
        iter_ctx.board[4],
    ];
    let root_game = build_exact_root_game(iter_ctx, &board_5, &[], ROUND_RIVER);

    let cfg = TreeBuildCfg {
        my_player: iter_ctx.my_player,
        ranges: &ranges,
        opp_prior_bias: params.opp_prior_bias,
        opp_profile: params.opp_profile,
        blueprint_root_opt: params.blueprint_root_opt,
    };
    let mut nodes = Vec::with_capacity(128);
    let mut arena = ExactTreeArena::with_capacity(16_384, 2_048, 0);
    build_river_node(&mut nodes, &mut arena, &root_game, None, &cfg);

    let has_opp_lock = params.opp_prior_bias.is_some()
        || params
            .opp_profile
            .is_some_and(OppStreetProfile::has_significant_deviation);
    let prior_opp_alt_ev = params
        .prior_opp_cfv
        .and_then(|c| project_cfv_to_river_buckets(c, &ranges.opp_buckets));
    let driver_cfg = ExactDriverCfg {
        hero_reach_init: &ranges.hero_reach_init,
        opp_reach_init: &ranges.opp_reach_init,
        my_player: iter_ctx.my_player,
        has_opp_lock,
        use_safe_gadget: params.safe_gadget,
        num_iters: (params.effective_iterations / 4).clamp(64, 220),
        compute_root_evs: params.compute_root_evs,
        initial_opp_alt_ev: prior_opp_alt_ev.as_deref(),
        opp_ev_bounds: (-(iter_ctx.stack_size as f64), iter_ctx.stack_size as f64),
    };
    run_exact_cfr_driver(
        &mut nodes,
        &mut arena,
        &driver_cfg,
        |n, ar, ws, sweep_cfg| traverse_river_cfr(n, ar, &ranges, ws, 0, 0, sweep_cfg),
        |n, ar, child_idx| {
            eval_hero_exact_avg(
                n,
                ar,
                &ranges,
                child_idx,
                &ranges.opp_reach_init,
                iter_ctx.my_player,
                has_opp_lock,
            )
        },
    )
}

fn eval_river_pairwise_p0_ev_mat(
    nodes: &[RiverNode],
    arena: &ExactTreeArena,
    ranges: &RiverRanges,
    node_idx: usize,
    my_player: usize,
    out: &mut [f64],
) {
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let mat_len = h_len * o_len;
    match &nodes[node_idx] {
        RiverNode::Fold { payoffs } => {
            for c in 0..mat_len {
                out[c] = (ranges.compat_mat[c] as f64) * payoffs[0];
            }
        }
        RiverNode::Showdown {
            p0_contrib,
            p1_contrib,
        } => {
            for c in 0..mat_len {
                let (w0, l0) = if my_player == 0 {
                    (ranges.win_mat[c] as f64, ranges.lose_mat[c] as f64)
                } else {
                    (ranges.lose_mat[c] as f64, ranges.win_mat[c] as f64)
                };
                out[c] = w0 * p1_contrib - l0 * p0_contrib;
            }
        }
        RiverNode::Decision(data) => {
            eval_decision_pairwise_p0_ev_mat(
                data,
                arena,
                h_len,
                o_len,
                my_player,
                out,
                |child_idx, child_buf| {
                    eval_river_pairwise_p0_ev_mat(
                        nodes, arena, ranges, child_idx, my_player, child_buf,
                    );
                },
            );
        }
    }
}

/** Solves a River spot with exact PCFR+ and emits `(features, exact_delta_norm)` leaf samples. */
pub(super) fn solve_river_leaf_samples(
    req: &super::leaf_training::LeafSpotSolveReq<'_>,
) -> Vec<super::leaf_net::LeafTrainingSample> {
    let iter_ctx = SubgameIterContext {
        hole: &req.hole,
        board: req.board,
        round: ROUND_RIVER,
        hist_rounds: req.hist_rounds,
        contributions: req.contributions,
        raises_this_round: 0,
        my_player: 0,
        stack_size: req.stack_size,
        board_only_deck: &[],
        reach_dist: req.opp_dist,
        hero_reach_opt: Some(req.hero_dist),
    };
    let Some(ranges) = build_river_ranges(req.hole, req.board, req.opp_dist, req.hero_dist, 16)
    else {
        return Vec::new();
    };
    let board_5 = [
        req.board[0],
        req.board[1],
        req.board[2],
        req.board[3],
        req.board[4],
    ];
    let root_game = build_exact_root_game(&iter_ctx, &board_5, &[], ROUND_RIVER);
    let tree_cfg = TreeBuildCfg {
        my_player: 0,
        ranges: &ranges,
        opp_prior_bias: None,
        opp_profile: None,
        blueprint_root_opt: None,
    };
    let mut nodes = Vec::with_capacity(128);
    let mut arena = ExactTreeArena::with_capacity(16_384, 2_048, 0);
    build_river_node(&mut nodes, &mut arena, &root_game, None, &tree_cfg);
    let driver_cfg = ExactDriverCfg {
        hero_reach_init: &ranges.hero_reach_init,
        opp_reach_init: &ranges.opp_reach_init,
        my_player: 0,
        has_opp_lock: false,
        use_safe_gadget: false,
        num_iters: 140,
        compute_root_evs: false,
        initial_opp_alt_ev: None,
        opp_ev_bounds: (-(req.stack_size as f64), req.stack_size as f64),
    };
    if run_exact_cfr_driver(
        &mut nodes,
        &mut arena,
        &driver_cfg,
        |n, ar, ws, sweep_cfg| traverse_river_cfr(n, ar, &ranges, ws, 0, 0, sweep_cfg),
        |_, _, _| 0.0,
    )
    .is_none()
    {
        return Vec::new();
    }
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let mut ev_mat = vec![0.0f64; h_len * o_len];
    eval_river_pairwise_p0_ev_mat(&nodes, &arena, &ranges, 0, 0, &mut ev_mat);

    let mut samples = Vec::with_capacity(h_len * o_len);
    for h in 0..h_len {
        let row = h * o_len;
        let hw = ranges.hero_reach_init[h];
        for o in 0..o_len {
            let cell = row + o;
            let ow = ranges.opp_reach_init[o];
            super::leaf_training::push_leaf_cell_sample(
                &mut samples,
                req.emit_cfg,
                (
                    ranges.win_mat[cell] as f64,
                    ranges.lose_mat[cell] as f64,
                    ranges.compat_mat[cell] as f64,
                ),
                (ranges.hero_bases[h] as usize, ranges.opp_bases[o] as usize),
                ev_mat[cell],
                hw * ow,
            );
        }
    }
    samples
}
