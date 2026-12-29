/*!
 * Compact Deterministic 3-Player Postflop PCFR+ Subgame Solver.
 *
 * Solves 3-way pots (`active_opponents == 2`) directly on clustered dynamic
 * ranges (`<= 10` buckets per seat, Hero's exact hand preserved in slot 0) with
 * blocker-consistent 3-way and pairwise equity tensors, zero-sum positional EQR,
 * optional ICM risk scaling, and bounded real-time latency.
 */

mod tensors;
mod tree;

use super::exact_common::{cluster_single_street_dist, normalize_avg_dense, regret_match_dense};
use super::multiway::{
    MultiwayEquityRequest, MultiwayEvalResult, build_multiway_opp_dist, card_bit,
    compute_multiway_seed, opponent_base_fold_prob,
};
use super::reach::{OpponentReachDistribution, ReachRequest};
use super::root::compute_opp_prior_bias;
use super::traversal::apply_opponent_node_lock_weights;
use crate::{
    cfr::{abstraction::postflop_equity_bucket_with_score, preflop_6max::postflop_order},
    game::{
        config::{CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_MIN},
        holdem::{ALL_52_CARDS, Card, evaluate_7cards},
    },
};
use tensors::{EquityTensors, MAX_3WAY_BUCKETS, SeatRange, build_equity_tensors, build_runouts};
use tree::{MAX_3WAY_ACTIONS, MwArena, MwNode, SeatLockCfg, ThreeWayState, build_mw_tree};

const CFR_ITERS: usize = 220;
const CFR_BURN_IN: usize = 55;
const PRIOR_WEIGHT: f64 = 1.5;

struct SweepCtx<'a> {
    tensors: &'a EquityTensors,
    lens: [usize; 3],
    seat_bases: [[u8; MAX_3WAY_BUCKETS]; 3],
    traverser: usize,
    hero_seat: usize,
    icm_bf: f64,
    strat_w: f64,
}

#[inline(always)]
fn apply_icm(net: f64, is_hero: bool, bf: f64) -> f64 {
    if is_hero && bf > 1.0 && net < 0.0 {
        net * bf
    } else {
        net
    }
}

fn traverse_mw_cfr(
    nodes: &[MwNode],
    arena: &mut MwArena,
    node_idx: usize,
    reaches: &[[f64; MAX_3WAY_BUCKETS]; 3],
    ctx: &SweepCtx<'_>,
    out_ev: &mut [f64; MAX_3WAY_BUCKETS],
) {
    let t = ctx.traverser;
    let t_len = ctx.lens[t];
    let is_hero = t == ctx.hero_seat;
    let p_a = (t + 1) % 3;
    let p_b = (t + 2) % 3;

    match &nodes[node_idx] {
        MwNode::FoldWin { winner, contribs } => {
            let pot = (contribs[0] + contribs[1] + contribs[2]) as f64;
            let raw = if *winner == t {
                pot - contribs[t] as f64
            } else {
                -(contribs[t] as f64)
            };
            let pay = apply_icm(raw, is_hero, ctx.icm_bf);
            let ma: f64 = reaches[p_a][..ctx.lens[p_a]].iter().sum();
            let mb: f64 = reaches[p_b][..ctx.lens[p_b]].iter().sum();
            let v = pay * ma * mb;
            out_ev[..t_len].fill(v);
        }
        MwNode::Showdown2 {
            p_a: sa,
            p_b: sb,
            contribs,
            is_allin,
        } => {
            let pot = (contribs[0] + contribs[1] + contribs[2]) as f64;
            let c_t = contribs[t] as f64;
            if t != *sa && t != *sb {
                let pay = apply_icm(-c_t, is_hero, ctx.icm_bf);
                let ma: f64 = reaches[p_a][..ctx.lens[p_a]].iter().sum();
                let mb: f64 = reaches[p_b][..ctx.lens[p_b]].iter().sum();
                out_ev[..t_len].fill(pay * ma * mb);
                return;
            }
            let opp = if *sa == t { *sb } else { *sa };
            let folded = 3 - t - opp;
            let m_fold: f64 = reaches[folded][..ctx.lens[folded]].iter().sum();
            let win_pay = pot - c_t;
            let lose_pay = apply_icm(-c_t, is_hero, ctx.icm_bf);
            for (it, slot) in out_ev.iter_mut().enumerate().take(t_len) {
                let mut acc = 0.0f64;
                for (io, &rw) in reaches[opp].iter().enumerate().take(ctx.lens[opp]) {
                    if rw == 0.0 {
                        continue;
                    }
                    let eq = ctx.tensors.share2(t, opp, it, io, *is_allin);
                    acc += rw * (eq * win_pay + (1.0 - eq) * lose_pay);
                }
                *slot = acc * m_fold;
            }
        }
        MwNode::Showdown3 { contribs, is_allin } => {
            let pot = (contribs[0] + contribs[1] + contribs[2]) as f64;
            let c_t = contribs[t] as f64;
            let win_pay = pot - c_t;
            let lose_pay = apply_icm(-c_t, is_hero, ctx.icm_bf);
            let mut idx = [0usize; 3];
            for (it, slot) in out_ev.iter_mut().enumerate().take(t_len) {
                idx[t] = it;
                let mut acc = 0.0f64;
                for i1 in 0..ctx.lens[p_a] {
                    let r1 = reaches[p_a][i1];
                    if r1 == 0.0 {
                        continue;
                    }
                    idx[p_a] = i1;
                    for (i2, &r2) in reaches[p_b].iter().enumerate().take(ctx.lens[p_b]) {
                        if r2 == 0.0 {
                            continue;
                        }
                        idx[p_b] = i2;
                        let eq = ctx.tensors.shares3(idx[0], idx[1], idx[2], *is_allin)[t];
                        acc += r1 * r2 * (eq * win_pay + (1.0 - eq) * lose_pay);
                    }
                }
                *slot = acc;
            }
        }
        MwNode::Decision {
            player,
            facing_bet,
            legal,
            legal_len,
            children,
            data_offset,
            lock_offset,
        } => {
            let p = *player;
            let p_len = ctx.lens[p];
            let l_len = *legal_len;
            let apply_lock = t == ctx.hero_seat && p != ctx.hero_seat && *lock_offset != usize::MAX;
            let mut strats = [[0.0f64; HOLDEM_NUM_ACTIONS]; MAX_3WAY_BUCKETS];
            for (i, st_row) in strats.iter_mut().enumerate().take(p_len) {
                let base = *data_offset + i * l_len;
                regret_match_dense(&arena.pred_regrets[base..base + l_len], st_row);
                if apply_lock {
                    let mut sparse = [0.0f64; HOLDEM_NUM_ACTIONS];
                    for (k, &a) in legal[..l_len].iter().enumerate() {
                        sparse[a as usize] = st_row[k];
                    }
                    let (fold_m, raise_m) = arena.opp_locks[*lock_offset + i];
                    apply_opponent_node_lock_weights(
                        &mut sparse,
                        *facing_bet,
                        Some(ctx.seat_bases[p][i] as usize),
                        fold_m,
                        raise_m,
                        &legal[..l_len],
                    );
                    for (k, &a) in legal[..l_len].iter().enumerate() {
                        st_row[k] = sparse[a as usize];
                    }
                }
            }

            if p == t {
                let mut child_evs = [[0.0f64; MAX_3WAY_BUCKETS]; MAX_3WAY_ACTIONS];
                for k in 0..l_len {
                    traverse_mw_cfr(nodes, arena, children[k], reaches, ctx, &mut child_evs[k]);
                }
                for i in 0..t_len {
                    let mut node_ev = 0.0f64;
                    for k in 0..l_len {
                        node_ev += strats[i][k] * child_evs[k][i];
                    }
                    out_ev[i] = node_ev;
                    let base = *data_offset + i * l_len;
                    for k in 0..l_len {
                        let inst = child_evs[k][i] - node_ev;
                        let next_r = (arena.regrets[base + k] + inst).max(0.0);
                        arena.regrets[base + k] = next_r;
                        arena.pred_regrets[base + k] = (next_r + inst).max(0.0);
                    }
                    if ctx.strat_w > 0.0 && reaches[t][i] > 0.0 {
                        let w = ctx.strat_w * reaches[t][i];
                        for k in 0..l_len {
                            arena.strat_sums[base + k] += w * strats[i][k];
                        }
                    }
                }
            } else {
                out_ev[..t_len].fill(0.0);
                let mut child_ev = [0.0f64; MAX_3WAY_BUCKETS];
                for k in 0..l_len {
                    let mut next_reaches = *reaches;
                    let mut sum_p = 0.0f64;
                    for i in 0..p_len {
                        let w = reaches[p][i] * strats[i][k];
                        next_reaches[p][i] = w;
                        sum_p += w;
                    }
                    if sum_p <= 1e-15 {
                        continue;
                    }
                    traverse_mw_cfr(nodes, arena, children[k], &next_reaches, ctx, &mut child_ev);
                    for i in 0..t_len {
                        out_ev[i] += child_ev[i];
                    }
                }
            }
        }
    }
}

fn resolve_3way_seat_layout(req: &MultiwayEquityRequest<'_>) -> (usize, usize, usize) {
    if let Some(p) = req.my_player
        && p < 3
    {
        return (p, (p + 1) % 3, (p + 2) % 3);
    }
    if let (Some(hs), Some(Some(s0)), Some(Some(s1))) = (
        req.seat_position,
        req.opp_seats.first().copied(),
        req.opp_seats.get(1).copied(),
    ) && hs < 6
        && s0 < 6
        && s1 < 6
        && hs != s0
        && hs != s1
        && s0 != s1
    {
        let mut ordered = [
            (postflop_order(hs), 0usize),
            (postflop_order(s0), 1usize),
            (postflop_order(s1), 2usize),
        ];
        ordered.sort_unstable_by_key(|&(ord, _)| ord);
        let mut slot_of = [0usize; 3];
        for (seat_idx, &(_, actor)) in ordered.iter().enumerate() {
            slot_of[actor] = seat_idx;
        }
        return (slot_of[0], slot_of[1], slot_of[2]);
    }
    let hero = if let Some(sp) = req.seat_position
        && sp < 6
    {
        match postflop_order(sp) {
            0 | 1 => 0,
            2 | 3 => 1,
            _ => 2,
        }
    } else if req.to_call > 0 {
        2
    } else {
        1
    };
    (hero, (hero + 1) % 3, (hero + 2) % 3)
}

fn build_root_state(req: &MultiwayEquityRequest<'_>, hero_seat: usize) -> ThreeWayState {
    let pot = req.pot.max(3);
    let to_call = req.to_call.max(0);
    let mut contribs;
    let mut street_bet = [0i32; 3];
    let mut acted = [false; 3];
    let mut current_bet = 0i32;
    let mut raises = 0u8;

    if to_call == 0 {
        let base = (pot / 3).max(1);
        contribs = [base, base, base];
        contribs[2] += pot - base * 3;
        for slot in acted.iter_mut().take(hero_seat) {
            *slot = true;
        }
    } else {
        let raiser = (hero_seat + 2) % 3;
        let other = (hero_seat + 1) % 3;
        let base = ((pot - to_call).max(0) / 3).max(1);
        contribs = [base, base, base];
        contribs[raiser] += to_call;
        street_bet[raiser] = to_call;
        acted[raiser] = true;
        current_bet = to_call;
        raises = 1;
        let rem = pot - (contribs[0] + contribs[1] + contribs[2]);
        if rem >= to_call {
            contribs[other] += to_call;
            street_bet[other] = to_call;
            acted[other] = true;
            let extra = rem - to_call;
            let share = extra / 3;
            for c in &mut contribs {
                *c += share;
            }
            contribs[2] += extra - share * 3;
        } else if rem > 0 {
            contribs[other] += rem;
        }
    }

    let hero_rem = if req.my_chips > 0 {
        req.my_chips.max(to_call)
    } else {
        (pot + to_call).max(100) * 4
    };
    let eff_stack = contribs[hero_seat] + hero_rem;
    ThreeWayState {
        contribs,
        street_bet,
        folded: [false; 3],
        allin: [false; 3],
        acted,
        current_bet,
        raises,
        active: hero_seat,
        eff_stack,
    }
}

fn compute_exact_hero_equity(
    hero_seat: usize,
    seats: &[SeatRange; 3],
    tensors: &EquityTensors,
) -> f64 {
    let p_a = (hero_seat + 1) % 3;
    let p_b = (hero_seat + 2) % 3;
    let mut idx = [0usize; 3];
    idx[hero_seat] = 0;
    let mut eq_sum = 0.0f64;
    let mut w_sum = 0.0f64;
    for ia in 0..seats[p_a].len {
        let ra = seats[p_a].reach[ia];
        idx[p_a] = ia;
        for (ib, &rb) in seats[p_b].reach.iter().enumerate().take(seats[p_b].len) {
            idx[p_b] = ib;
            let w = ra * rb;
            eq_sum += w * tensors.shares3(idx[0], idx[1], idx[2], true)[hero_seat];
            w_sum += w;
        }
    }
    if w_sum > 1e-12 {
        (eq_sum / w_sum).clamp(0.0, 1.0)
    } else {
        1.0 / 3.0
    }
}

fn compute_root_fold_equity_bet(
    nodes: &[MwNode],
    arena: &MwArena,
    seats: &[SeatRange; 3],
    hero_seat: usize,
    req: &MultiwayEquityRequest<'_>,
) -> f64 {
    let fallback_fe = {
        let f0 = opponent_base_fold_prob(req.opp_trackers.first().copied(), req.round);
        let f1 = opponent_base_fold_prob(req.opp_trackers.get(1).copied(), req.round);
        (f0 * f1).clamp(0.0, 0.85)
    };
    let MwNode::Decision {
        legal,
        legal_len,
        children,
        ..
    } = &nodes[0]
    else {
        return fallback_fe;
    };
    let Some(bet_k) = (0..*legal_len).find(|&k| legal[k] >= RAISE_MIN) else {
        return fallback_fe;
    };
    let next1 = children[bet_k];
    let MwNode::Decision {
        player: p1,
        facing_bet: fb1,
        legal: l1,
        legal_len: ll1,
        children: c1,
        data_offset: off1,
        lock_offset: lo1,
    } = &nodes[next1]
    else {
        return fallback_fe;
    };
    let Some(f1_k) = (0..*ll1).find(|&k| l1[k] == FOLD) else {
        return fallback_fe;
    };
    let mut p1_fold = 0.0f64;
    for (i, &ri) in seats[*p1].reach.iter().enumerate().take(seats[*p1].len) {
        let b = *off1 + i * *ll1;
        let mut st = normalize_avg_dense(
            &arena.strat_sums[b..b + *ll1],
            &arena.regrets[b..b + *ll1],
            &l1[..*ll1],
        );
        if *lo1 != usize::MAX {
            let (fold_m, raise_m) = arena.opp_locks[*lo1 + i];
            apply_opponent_node_lock_weights(
                &mut st,
                *fb1,
                Some(seats[*p1].bases[i] as usize),
                fold_m,
                raise_m,
                &l1[..*ll1],
            );
        }
        p1_fold += ri * st[FOLD as usize];
    }
    let next2 = c1[f1_k];
    let p2_fold = if let MwNode::Decision {
        player: p2,
        facing_bet: fb2,
        legal: l2,
        legal_len: ll2,
        data_offset: off2,
        lock_offset: lo2,
        ..
    } = &nodes[next2]
    {
        if *p2 != hero_seat && l2[..*ll2].contains(&FOLD) {
            let mut acc = 0.0f64;
            for (i, &ri) in seats[*p2].reach.iter().enumerate().take(seats[*p2].len) {
                let b = *off2 + i * *ll2;
                let mut st = normalize_avg_dense(
                    &arena.strat_sums[b..b + *ll2],
                    &arena.regrets[b..b + *ll2],
                    &l2[..*ll2],
                );
                if *lo2 != usize::MAX {
                    let (fold_m, raise_m) = arena.opp_locks[*lo2 + i];
                    apply_opponent_node_lock_weights(
                        &mut st,
                        *fb2,
                        Some(seats[*p2].bases[i] as usize),
                        fold_m,
                        raise_m,
                        &l2[..*ll2],
                    );
                }
                acc += ri * st[FOLD as usize];
            }
            acc
        } else {
            0.0
        }
    } else {
        0.0
    };
    (p1_fold * p2_fold).clamp(0.0, 0.85)
}

/**
 * Solves a 3-way postflop spot (`active_opponents == 2`) with compact deterministic
 * 3-player PCFR+ on dynamic quantile ranges (`<= 8` buckets per seat).
 */
pub(super) fn solve_3way_postflop_cfr(
    req: &MultiwayEquityRequest<'_>,
) -> Option<MultiwayEvalResult> {
    let board_len = req.board.len().min(5);
    if board_len < 3 {
        return None;
    }
    let board = &req.board[..board_len];
    let mut used = card_bit(req.hole[0]) | card_bit(req.hole[1]);
    for &c in board {
        used |= card_bit(c);
    }
    let rem_deck: Vec<Card> = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|&c| (card_bit(c) & used) == 0)
        .collect();
    if rem_deck.len() < 4 {
        return None;
    }
    let board_only_deck: Vec<Card> = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|&c| !board.contains(&c))
        .collect();

    let (hero_seat, opp_a_seat, opp_b_seat) = resolve_3way_seat_layout(req);
    let opp_a_dist = build_multiway_opp_dist(req, &rem_deck, board_len, 0);
    let opp_b_dist = build_multiway_opp_dist(req, &rem_deck, board_len, 1);
    let hero_dist = OpponentReachDistribution::build(
        &ReachRequest {
            remaining_deck: &board_only_deck,
            board,
            round: req.round,
            preflop_prior_override: req.hero_preflop_priors,
            ..Default::default()
        },
        req.history,
    );

    let hero_score = evaluate_7cards(&req.hole, board);
    let hero_base = postflop_equity_bucket_with_score(&req.hole, board, hero_score) as u8;
    let (hb, hw) =
        cluster_single_street_dist(board, &hero_dist, MAX_3WAY_BUCKETS - 1, Some(req.hole));
    let (ob_a, ow_a) = cluster_single_street_dist(board, &opp_a_dist, MAX_3WAY_BUCKETS, None);
    let (ob_b, ow_b) = cluster_single_street_dist(board, &opp_b_dist, MAX_3WAY_BUCKETS, None);

    let hero_range = SeatRange::from_buckets(hb, hw, Some((hero_base, req.hole)))?;
    let opp_a_range = SeatRange::from_buckets(ob_a, ow_a, None)?;
    let opp_b_range = SeatRange::from_buckets(ob_b, ow_b, None)?;

    let mut seats_opt: [Option<SeatRange>; 3] = [None, None, None];
    seats_opt[hero_seat] = Some(hero_range);
    seats_opt[opp_a_seat] = Some(opp_a_range);
    seats_opt[opp_b_seat] = Some(opp_b_range);
    let seats = [
        seats_opt[0].take()?,
        seats_opt[1].take()?,
        seats_opt[2].take()?,
    ];

    let mut seat_locks = [SeatLockCfg::default(); 3];
    for (seat, tracker_opt) in [
        (opp_a_seat, req.opp_trackers.first().copied()),
        (opp_b_seat, req.opp_trackers.get(1).copied()),
    ] {
        if let Some(tracker) = tracker_opt {
            let (vpip, pfr) = tracker.observed_subgame_vpip_pfr();
            seat_locks[seat] = SeatLockCfg {
                prior_bias: compute_opp_prior_bias(vpip, pfr),
                profile: tracker.subgame_street_profile(),
            };
        }
    }

    let seed = compute_multiway_seed(req) ^ (hero_seat as u64).wrapping_mul(0x9E37_79B9);
    let runouts = build_runouts(board, req.hole, seed);
    if runouts.is_empty() {
        return None;
    }
    let root_state = build_root_state(req, hero_seat);
    let pot_f =
        (root_state.contribs[0] + root_state.contribs[1] + root_state.contribs[2]).max(1) as f64;
    let spr = (root_state.eff_stack - root_state.contribs[hero_seat]).max(0) as f64 / pot_f;
    let tensors = build_equity_tensors(&seats, board, &runouts, req.round, spr);

    let mut nodes = Vec::with_capacity(128);
    let mut arena = MwArena::new();
    build_mw_tree(
        &mut nodes,
        &mut arena,
        &root_state,
        req.round,
        &seats,
        &seat_locks,
        req.legal_actions,
    );

    let lens = [seats[0].len, seats[1].len, seats[2].len];
    let seat_bases = [seats[0].bases, seats[1].bases, seats[2].bases];
    let init_reaches = [seats[0].reach, seats[1].reach, seats[2].reach];
    let icm_bf = req.icm_bubble_factor.unwrap_or(1.0).clamp(1.0, 2.2);
    let mut ev_buf = [0.0f64; MAX_3WAY_BUCKETS];

    for iter in 0..CFR_ITERS {
        let strat_w = if iter >= CFR_BURN_IN {
            let k = (iter - CFR_BURN_IN + 1) as f64;
            k * k
        } else {
            0.0
        };
        for traverser in 0..3 {
            let ctx = SweepCtx {
                tensors: &tensors,
                lens,
                seat_bases,
                traverser,
                hero_seat,
                icm_bf,
                strat_w,
            };
            traverse_mw_cfr(&nodes, &mut arena, 0, &init_reaches, &ctx, &mut ev_buf);
        }
    }

    let action_probs = match &nodes[0] {
        MwNode::Decision {
            legal,
            legal_len,
            data_offset,
            ..
        } => normalize_avg_dense(
            &arena.strat_sums[*data_offset..*data_offset + *legal_len],
            &arena.regrets[*data_offset..*data_offset + *legal_len],
            &legal[..*legal_len],
        ),
        _ => {
            let mut p = [0.0f64; HOLDEM_NUM_ACTIONS];
            p[CALL_CHECK as usize] = 1.0;
            p
        }
    };

    let win_tie_equity = compute_exact_hero_equity(hero_seat, &seats, &tensors);
    let fold_equity_bet = compute_root_fold_equity_bet(&nodes, &arena, &seats, hero_seat, req);
    let bf_call = req.icm_bubble_factor.unwrap_or(1.0).max(1.0).powf(0.75);
    let call_f = req.to_call.max(0) as f64;
    let call_ev_chips = win_tie_equity * (req.pot.max(1) as f64 + call_f) - call_f * bf_call;

    Some(MultiwayEvalResult {
        win_tie_equity,
        fold_equity_bet,
        call_ev_chips,
        action_probs,
    })
}
