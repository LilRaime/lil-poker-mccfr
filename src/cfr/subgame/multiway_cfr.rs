/*!
 * Compact Deterministic 3-Player Postflop PCFR+ Subgame Solver.
 *
 * Solves 3-way pots (`active_opponents == 2`) directly on clustered dynamic
 * ranges (`<= 8` buckets per seat, Hero's exact hand preserved in slot 0) with
 * blocker-consistent 3-way and pairwise equity tensors, zero-sum positional EQR,
 * optional ICM risk scaling, and bounded real-time latency.
 */

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use super::exact_common::{
    RangeBucket, cluster_single_street_dist, normalize_avg_dense, regret_match_dense,
    select_stratified_cards,
};
use super::multiway::{
    MultiwayEquityRequest, MultiwayEvalResult, build_multiway_opp_dist, card_bit,
    compute_multiway_seed, opponent_base_fold_prob,
};
use super::reach::{OpponentReachDistribution, ReachRequest};
use crate::{
    cfr::abstraction::postflop_equity_bucket_with_score,
    cfr::fallback::get_postflop_fallback_by_bucket,
    game::{
        config::{
            ALL_IN, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET,
            RAISE_POT, RAISE_THIRD_POT, ROUND_RIVER,
        },
        holdem::{ALL_52_CARDS, Card, evaluate_7cards},
    },
};

const MAX_3WAY_BUCKETS: usize = 8;
const MAX_3WAY_REPS: usize = 3;
const MAX_3WAY_NODES: usize = 256;
const MAX_3WAY_ACTIONS: usize = 5;
const MAX_RUNOUTS: usize = 8;
const CFR_ITERS: usize = 150;
const CFR_BURN_IN: usize = 35;
const PRIOR_WEIGHT: f64 = 1.5;

#[derive(Clone, Copy)]
struct RepCombo {
    cards: [Card; 2],
    mask: u64,
    weight: f64,
}

struct SeatRange {
    bases: [u8; MAX_3WAY_BUCKETS],
    reach: [f64; MAX_3WAY_BUCKETS],
    reps: Vec<Vec<RepCombo>>,
    len: usize,
}

impl SeatRange {
    fn from_buckets(
        buckets: Vec<RangeBucket>,
        mut weights: Vec<f64>,
        exact_first: Option<(u8, [Card; 2])>,
    ) -> Option<Self> {
        if buckets.is_empty() && exact_first.is_none() {
            return None;
        }
        let mut bases = [0u8; MAX_3WAY_BUCKETS];
        let mut reach = [0.0f64; MAX_3WAY_BUCKETS];
        let mut reps: Vec<Vec<RepCombo>> = Vec::with_capacity(MAX_3WAY_BUCKETS);
        let mut out_len = 0usize;

        if let Some((hb, hcards)) = exact_first {
            bases[0] = hb;
            reach[0] = 0.08;
            reps.push(vec![RepCombo {
                cards: hcards,
                mask: card_bit(hcards[0]) | card_bit(hcards[1]),
                weight: 1.0,
            }]);
            out_len = 1;
        }

        let total_b: f64 = weights.iter().sum();
        if total_b > 1e-12 {
            let scale = if exact_first.is_some() {
                0.92 / total_b
            } else {
                1.0 / total_b
            };
            for w in &mut weights {
                *w *= scale;
            }
        }

        for (rb, bw) in buckets.into_iter().zip(weights) {
            if out_len >= MAX_3WAY_BUCKETS {
                break;
            }
            if bw <= 1e-12 || rb.combos.is_empty() {
                continue;
            }
            let mut sorted = rb.combos;
            sorted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            sorted.truncate(MAX_3WAY_REPS);
            let sw: f64 = sorted.iter().map(|(_, w)| *w).sum();
            if sw <= 1e-15 {
                continue;
            }
            let inv = 1.0 / sw;
            let rlist: Vec<RepCombo> = sorted
                .into_iter()
                .map(|(cards, w)| RepCombo {
                    cards,
                    mask: card_bit(cards[0]) | card_bit(cards[1]),
                    weight: w * inv,
                })
                .collect();
            bases[out_len] = rb.base_bucket;
            reach[out_len] = bw;
            reps.push(rlist);
            out_len += 1;
        }

        if out_len == 0 {
            return None;
        }
        let rsum: f64 = reach[..out_len].iter().sum();
        if rsum <= 1e-12 {
            return None;
        }
        let inv_r = 1.0 / rsum;
        for w in &mut reach[..out_len] {
            *w *= inv_r;
        }
        Some(Self {
            bases,
            reach,
            reps,
            len: out_len,
        })
    }
}

struct EquityTensors {
    b1: usize,
    b2: usize,
    /* Flattened `[i0 * (b1 * b2) + i1 * b2 + i2]`. */
    eq3: Vec<[f32; 3]>,
    /* Flattened pairwise share for lower seat index. */
    eq2_01: Vec<f32>,
    eq2_02: Vec<f32>,
    eq2_12: Vec<f32>,
    pos_eqr_adj: f32,
}

impl EquityTensors {
    #[inline(always)]
    fn shares3(&self, i0: usize, i1: usize, i2: usize, is_allin: bool) -> [f64; 3] {
        let mut e = self.eq3[(i0 * self.b1 + i1) * self.b2 + i2];
        if !is_allin && self.pos_eqr_adj > 0.0 {
            let d = self.pos_eqr_adj.min(e[0]).min(1.0 - e[2]);
            e[0] -= d;
            e[2] += d;
        }
        [e[0] as f64, e[1] as f64, e[2] as f64]
    }

    #[inline(always)]
    fn share2(&self, p_a: usize, p_b: usize, ia: usize, ib: usize, is_allin: bool) -> f64 {
        let (lo, hi, ilo, ihi) = if p_a < p_b {
            (p_a, p_b, ia, ib)
        } else {
            (p_b, p_a, ib, ia)
        };
        let mut s_lo = match (lo, hi) {
            (0, 1) => self.eq2_01[ilo * self.b1 + ihi],
            (0, 2) => self.eq2_02[ilo * self.b2 + ihi],
            _ => self.eq2_12[ilo * self.b2 + ihi],
        };
        if !is_allin && self.pos_eqr_adj > 0.0 {
            let d = (self.pos_eqr_adj * 0.7).min(s_lo).min(1.0 - s_lo);
            s_lo -= d;
        }
        if p_a < p_b {
            s_lo as f64
        } else {
            (1.0 - s_lo) as f64
        }
    }
}

fn build_runouts(board: &[Card], hole: [Card; 2], seed: u64) -> Vec<([Card; 5], f64)> {
    let board_len = board.len().min(5);
    if board_len >= 5 {
        return vec![([board[0], board[1], board[2], board[3], board[4]], 1.0)];
    }
    let mut used = card_bit(hole[0]) | card_bit(hole[1]);
    for &c in &board[..board_len] {
        used |= card_bit(c);
    }
    let rem: Vec<Card> = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|&c| (card_bit(c) & used) == 0)
        .collect();
    let selected = select_stratified_cards(&rem, &board[..board_len], MAX_RUNOUTS);
    if selected.is_empty() {
        return Vec::new();
    }
    let mut rng = SmallRng::seed_from_u64(seed ^ 0x51A7_E0F3);
    let mut out = Vec::with_capacity(selected.len());
    for (card, prob) in selected {
        let mut b5 = [ALL_52_CARDS[0]; 5];
        b5[..board_len].copy_from_slice(&board[..board_len]);
        b5[board_len] = card;
        if board_len == 3 {
            let m = used | card_bit(card);
            let mut river = card;
            for _ in 0..24 {
                let cand = rem[rng.random_range(0..rem.len())];
                if (card_bit(cand) & m) == 0 {
                    river = cand;
                    break;
                }
            }
            if river != card {
                b5[4] = river;
                out.push((b5, prob));
            }
        } else {
            out.push((b5, prob));
        }
    }
    let p_sum: f64 = out.iter().map(|(_, p)| *p).sum();
    if p_sum > 1e-12 {
        let inv = 1.0 / p_sum;
        for (_, p) in &mut out {
            *p *= inv;
        }
    }
    out
}

fn eval_seat_scores(seat: &SeatRange, runouts: &[([Card; 5], f64)]) -> Vec<Vec<Vec<u64>>> {
    seat.reps
        .iter()
        .map(|rlist| {
            rlist
                .iter()
                .map(|rc| {
                    runouts
                        .iter()
                        .map(|(b5, _)| evaluate_7cards(&rc.cards, b5))
                        .collect()
                })
                .collect()
        })
        .collect()
}

fn compute_pairwise_matrix(
    sa: &SeatRange,
    sb: &SeatRange,
    sc_a: &[Vec<Vec<u64>>],
    sc_b: &[Vec<Vec<u64>>],
    runouts: &[([Card; 5], f64)],
) -> Vec<f32> {
    let mut out = vec![0.5f32; sa.len * sb.len];
    let n_r = runouts.len();
    for ia in 0..sa.len {
        for ib in 0..sb.len {
            let mut w_tot = 0.0f64;
            let mut a_sum = 0.0f64;
            for (ra, ca) in sa.reps[ia].iter().enumerate() {
                for (rb, cb) in sb.reps[ib].iter().enumerate() {
                    if (ca.mask & cb.mask) != 0 {
                        continue;
                    }
                    let cw = ca.weight * cb.weight;
                    let mut eq_r = 0.0f64;
                    for (ri, &(_, pr)) in runouts.iter().enumerate().take(n_r) {
                        let va = sc_a[ia][ra][ri];
                        let vb = sc_b[ib][rb][ri];
                        let share = if va > vb {
                            1.0
                        } else if va == vb {
                            0.5
                        } else {
                            0.0
                        };
                        eq_r += pr * share;
                    }
                    a_sum += cw * eq_r;
                    w_tot += cw;
                }
            }
            if w_tot > 1e-12 {
                out[ia * sb.len + ib] = (a_sum / w_tot) as f32;
            }
        }
    }
    out
}

fn build_equity_tensors(
    seats: &[SeatRange; 3],
    runouts: &[([Card; 5], f64)],
    round: u8,
    spr: f64,
) -> EquityTensors {
    let sc0 = eval_seat_scores(&seats[0], runouts);
    let sc1 = eval_seat_scores(&seats[1], runouts);
    let sc2 = eval_seat_scores(&seats[2], runouts);
    let (b0, b1, b2) = (seats[0].len, seats[1].len, seats[2].len);

    let mut eq3 = vec![[1.0f32 / 3.0; 3]; b0 * b1 * b2];
    let n_r = runouts.len();
    for i0 in 0..b0 {
        for i1 in 0..b1 {
            for i2 in 0..b2 {
                let mut w_tot = 0.0f64;
                let mut s = [0.0f64; 3];
                for (r0, c0) in seats[0].reps[i0].iter().enumerate() {
                    for (r1, c1) in seats[1].reps[i1].iter().enumerate() {
                        if (c0.mask & c1.mask) != 0 {
                            continue;
                        }
                        let m01 = c0.mask | c1.mask;
                        for (r2, c2) in seats[2].reps[i2].iter().enumerate() {
                            if (m01 & c2.mask) != 0 {
                                continue;
                            }
                            let cw = c0.weight * c1.weight * c2.weight;
                            let mut er = [0.0f64; 3];
                            for (ri, &(_, pr)) in runouts.iter().enumerate().take(n_r) {
                                let v0 = sc0[i0][r0][ri];
                                let v1 = sc1[i1][r1][ri];
                                let v2 = sc2[i2][r2][ri];
                                let vmax = v0.max(v1).max(v2);
                                let cnt = u8::from(v0 == vmax)
                                    + u8::from(v1 == vmax)
                                    + u8::from(v2 == vmax);
                                let share = pr / cnt as f64;
                                if v0 == vmax {
                                    er[0] += share;
                                }
                                if v1 == vmax {
                                    er[1] += share;
                                }
                                if v2 == vmax {
                                    er[2] += share;
                                }
                            }
                            s[0] += cw * er[0];
                            s[1] += cw * er[1];
                            s[2] += cw * er[2];
                            w_tot += cw;
                        }
                    }
                }
                if w_tot > 1e-12 {
                    let inv = 1.0 / w_tot;
                    eq3[(i0 * b1 + i1) * b2 + i2] = [
                        (s[0] * inv) as f32,
                        (s[1] * inv) as f32,
                        (s[2] * inv) as f32,
                    ];
                }
            }
        }
    }

    let eq2_01 = compute_pairwise_matrix(&seats[0], &seats[1], &sc0, &sc1, runouts);
    let eq2_02 = compute_pairwise_matrix(&seats[0], &seats[2], &sc0, &sc2, runouts);
    let eq2_12 = compute_pairwise_matrix(&seats[1], &seats[2], &sc1, &sc2, runouts);
    let pos_eqr_adj = if round < ROUND_RIVER {
        (0.035 * (spr / (spr + 3.0))).clamp(0.0, 0.035) as f32
    } else {
        0.0
    };
    EquityTensors {
        b1,
        b2,
        eq3,
        eq2_01,
        eq2_02,
        eq2_12,
        pos_eqr_adj,
    }
}

#[derive(Clone, Copy)]
struct ThreeWayState {
    contribs: [i32; 3],
    street_bet: [i32; 3],
    folded: [bool; 3],
    allin: [bool; 3],
    acted: [bool; 3],
    current_bet: i32,
    raises: u8,
    active: usize,
    eff_stack: i32,
}

impl ThreeWayState {
    fn alive_count(&self) -> usize {
        self.folded.iter().filter(|&&f| !f).count()
    }

    fn only_alive(&self) -> usize {
        self.folded.iter().position(|&f| !f).unwrap_or(0)
    }

    fn alive_pair(&self) -> (usize, usize) {
        let mut p = [0usize; 2];
        let mut n = 0usize;
        for (s, &f) in self.folded.iter().enumerate() {
            if !f && n < 2 {
                p[n] = s;
                n += 1;
            }
        }
        (p[0], p[1])
    }

    fn is_round_done(&self) -> bool {
        if self.alive_count() <= 1 {
            return true;
        }
        let mut can_act = 0usize;
        for s in 0..3 {
            if self.folded[s] || self.allin[s] {
                continue;
            }
            if !self.acted[s] || self.street_bet[s] < self.current_bet {
                return false;
            }
            can_act += 1;
        }
        let _ = can_act;
        true
    }

    fn next_actor(&self, from: usize) -> Option<usize> {
        for off in 1..=3 {
            let s = (from + off) % 3;
            if !self.folded[s]
                && !self.allin[s]
                && (!self.acted[s] || self.street_bet[s] < self.current_bet)
            {
                return Some(s);
            }
        }
        None
    }

    fn raise_target(&self, act: u8) -> i32 {
        let s = self.active;
        let to_call = (self.current_bet - self.street_bet[s]).max(0);
        let pot = self.contribs[0] + self.contribs[1] + self.contribs[2];
        let pot_after = (pot + to_call).max(1);
        let add = match act {
            RAISE_MIN => (pot_after * 33 / 100).max(to_call.max(100)),
            RAISE_THIRD_POT => (pot_after * 55 / 100).max(to_call.max(100)),
            RAISE_HALF_POT => (pot_after * 75 / 100).max(to_call.max(100)),
            RAISE_POT => pot_after.max(100),
            RAISE_OVERBET => (pot_after * 135 / 100).max(100),
            _ => self.eff_stack,
        };
        (self.contribs[s] + to_call + add).min(self.eff_stack)
    }

    fn apply(&self, act: u8) -> Self {
        let mut nxt = *self;
        let s = nxt.active;
        nxt.acted[s] = true;
        match act {
            FOLD => {
                nxt.folded[s] = true;
            }
            CALL_CHECK => {
                let need = (nxt.current_bet - nxt.street_bet[s]).max(0);
                let new_c = (nxt.contribs[s] + need).min(nxt.eff_stack);
                let paid = new_c - nxt.contribs[s];
                nxt.contribs[s] = new_c;
                nxt.street_bet[s] += paid;
                if nxt.contribs[s] >= nxt.eff_stack {
                    nxt.allin[s] = true;
                }
            }
            _ => {
                let target = nxt.raise_target(act);
                let paid = (target - nxt.contribs[s]).max(0);
                nxt.contribs[s] = target;
                nxt.street_bet[s] += paid;
                if nxt.street_bet[s] > nxt.current_bet {
                    nxt.current_bet = nxt.street_bet[s];
                    nxt.raises = nxt.raises.saturating_add(1);
                    for o in 0..3 {
                        if o != s && !nxt.folded[o] && !nxt.allin[o] {
                            nxt.acted[o] = false;
                        }
                    }
                }
                if nxt.contribs[s] >= nxt.eff_stack {
                    nxt.allin[s] = true;
                }
            }
        }
        if let Some(na) = nxt.next_actor(s) {
            nxt.active = na;
        }
        nxt
    }
}

enum MwNode {
    FoldWin {
        winner: usize,
        contribs: [i32; 3],
    },
    Showdown2 {
        p_a: usize,
        p_b: usize,
        contribs: [i32; 3],
        is_allin: bool,
    },
    Showdown3 {
        contribs: [i32; 3],
        is_allin: bool,
    },
    Decision {
        player: usize,
        legal: [u8; MAX_3WAY_ACTIONS],
        legal_len: usize,
        children: [usize; MAX_3WAY_ACTIONS],
        data_offset: usize,
    },
}

struct MwArena {
    regrets: Vec<f64>,
    pred_regrets: Vec<f64>,
    strat_sums: Vec<f64>,
}

impl MwArena {
    fn new() -> Self {
        Self {
            regrets: Vec::with_capacity(16_384),
            pred_regrets: Vec::with_capacity(16_384),
            strat_sums: Vec::with_capacity(16_384),
        }
    }
}

fn filter_3way_actions(
    st: &ThreeWayState,
    is_root: bool,
    root_legal: &[u8],
) -> ([u8; MAX_3WAY_ACTIONS], usize) {
    let mut out = [0u8; MAX_3WAY_ACTIONS];
    let mut len = 0usize;
    let s = st.active;
    let to_call = (st.current_bet - st.street_bet[s]).max(0);
    let can_raise = st.raises < 2 && st.contribs[s] + to_call < st.eff_stack;
    let pot = (st.contribs[0] + st.contribs[1] + st.contribs[2] + to_call).max(1);
    let spr = (st.eff_stack - (st.contribs[s] + to_call)).max(0) as f64 / pot as f64;

    if is_root {
        let mut seen_target = [i32::MIN; MAX_3WAY_ACTIONS];
        for &a in root_legal {
            if len >= MAX_3WAY_ACTIONS {
                break;
            }
            if a == FOLD && to_call == 0 {
                continue;
            }
            if a >= RAISE_MIN && !can_raise {
                continue;
            }
            if a >= RAISE_MIN {
                let tgt = st.raise_target(a);
                if tgt <= st.contribs[s] + to_call {
                    continue;
                }
                if seen_target[..len].contains(&tgt) {
                    continue;
                }
                if tgt >= st.eff_stack && a != ALL_IN && root_legal.contains(&ALL_IN) {
                    continue;
                }
                seen_target[len] = tgt;
            }
            if !out[..len].contains(&a) {
                out[len] = a;
                len += 1;
            }
        }
        return (out, len);
    }

    if to_call > 0 {
        out[len] = FOLD;
        len += 1;
    }
    out[len] = CALL_CHECK;
    len += 1;
    if can_raise {
        let primary = if spr <= 1.2 {
            ALL_IN
        } else if spr <= 3.0 {
            RAISE_POT
        } else {
            RAISE_HALF_POT
        };
        if primary != ALL_IN && st.raise_target(primary) < st.eff_stack {
            out[len] = primary;
            len += 1;
            if spr <= 2.4 && len < 4 {
                out[len] = ALL_IN;
                len += 1;
            }
        } else {
            out[len] = ALL_IN;
            len += 1;
        }
    }
    (out, len)
}

fn push_mw_node_tables(
    arena: &mut MwArena,
    st: &ThreeWayState,
    round: u8,
    seat_range: &SeatRange,
    legal: &[u8],
) -> usize {
    let offset = arena.regrets.len();
    let legal_len = legal.len();
    let total = seat_range.len * legal_len;
    arena.regrets.reserve(total);
    arena.pred_regrets.reserve(total);
    arena.strat_sums.resize(arena.strat_sums.len() + total, 0.0);
    let to_call = (st.current_bet - st.street_bet[st.active]).max(0);
    let pot = st.contribs[0] + st.contribs[1] + st.contribs[2];
    for &base_b in seat_range.bases.iter().take(seat_range.len) {
        let prior = get_postflop_fallback_by_bucket(base_b as usize, round, to_call, pot, legal);
        for &a in legal {
            let r = prior[a as usize] * PRIOR_WEIGHT;
            arena.regrets.push(r);
            arena.pred_regrets.push(r);
        }
    }
    offset
}

fn terminal_node(st: &ThreeWayState) -> MwNode {
    if st.alive_count() <= 1 {
        return MwNode::FoldWin {
            winner: st.only_alive(),
            contribs: st.contribs,
        };
    }
    let is_allin = st.folded.iter().enumerate().all(|(s, &f)| f || st.allin[s]);
    if st.alive_count() == 2 {
        let (p_a, p_b) = st.alive_pair();
        MwNode::Showdown2 {
            p_a,
            p_b,
            contribs: st.contribs,
            is_allin,
        }
    } else {
        MwNode::Showdown3 {
            contribs: st.contribs,
            is_allin,
        }
    }
}

fn build_mw_tree(
    nodes: &mut Vec<MwNode>,
    arena: &mut MwArena,
    st: &ThreeWayState,
    round: u8,
    seats: &[SeatRange; 3],
    root_legal: &[u8],
) -> usize {
    let idx = nodes.len();
    if st.is_round_done() || idx >= MAX_3WAY_NODES - 8 {
        nodes.push(terminal_node(st));
        return idx;
    }
    let is_root = idx == 0;
    let (legal, legal_len) = filter_3way_actions(st, is_root, root_legal);
    if legal_len == 0 {
        nodes.push(terminal_node(st));
        return idx;
    }
    let player = st.active;
    let data_offset = push_mw_node_tables(arena, st, round, &seats[player], &legal[..legal_len]);
    nodes.push(MwNode::FoldWin {
        winner: 0,
        contribs: st.contribs,
    });
    let mut children = [0usize; MAX_3WAY_ACTIONS];
    for (k, &a) in legal[..legal_len].iter().enumerate() {
        let nxt = st.apply(a);
        children[k] = build_mw_tree(nodes, arena, &nxt, round, seats, root_legal);
    }
    nodes[idx] = MwNode::Decision {
        player,
        legal,
        legal_len,
        children,
        data_offset,
    };
    idx
}

struct SweepCtx<'a> {
    tensors: &'a EquityTensors,
    lens: [usize; 3],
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
            legal_len,
            children,
            data_offset,
            ..
        } => {
            let p = *player;
            let p_len = ctx.lens[p];
            let l_len = *legal_len;
            let mut strats = [[0.0f64; HOLDEM_NUM_ACTIONS]; MAX_3WAY_BUCKETS];
            for (i, st_row) in strats.iter_mut().enumerate().take(p_len) {
                let base = *data_offset + i * l_len;
                regret_match_dense(&arena.pred_regrets[base..base + l_len], st_row);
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

fn resolve_hero_seat(req: &MultiwayEquityRequest<'_>) -> usize {
    if let Some(p) = req.my_player
        && p < 3
    {
        return p;
    }
    if let Some(sp) = req.seat_position {
        return match sp {
            0 | 1 => 0,
            2 | 3 => 1,
            _ => 2,
        };
    }
    if req.to_call > 0 { 2 } else { 1 }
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
        legal: l1,
        legal_len: ll1,
        children: c1,
        data_offset: off1,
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
        let st = normalize_avg_dense(
            &arena.strat_sums[b..b + *ll1],
            &arena.regrets[b..b + *ll1],
            &l1[..*ll1],
        );
        p1_fold += ri * st[FOLD as usize];
    }
    let next2 = c1[f1_k];
    let p2_fold = if let MwNode::Decision {
        player: p2,
        legal: l2,
        legal_len: ll2,
        data_offset: off2,
        ..
    } = &nodes[next2]
    {
        if *p2 != hero_seat && l2[..*ll2].contains(&FOLD) {
            let mut acc = 0.0f64;
            for (i, &ri) in seats[*p2].reach.iter().enumerate().take(seats[*p2].len) {
                let b = *off2 + i * *ll2;
                let st = normalize_avg_dense(
                    &arena.strat_sums[b..b + *ll2],
                    &arena.regrets[b..b + *ll2],
                    &l2[..*ll2],
                );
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

    let hero_seat = resolve_hero_seat(req);
    let opp_a_seat = (hero_seat + 1) % 3;
    let opp_b_seat = (hero_seat + 2) % 3;
    let opp_a_dist = build_multiway_opp_dist(req, &rem_deck, board_len, 0);
    let opp_b_dist = build_multiway_opp_dist(req, &rem_deck, board_len, 1);
    let hero_dist = OpponentReachDistribution::build(
        &ReachRequest {
            remaining_deck: &board_only_deck,
            board,
            round: req.round,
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

    let seed = compute_multiway_seed(req) ^ (hero_seat as u64).wrapping_mul(0x9E37_79B9);
    let runouts = build_runouts(board, req.hole, seed);
    if runouts.is_empty() {
        return None;
    }
    let root_state = build_root_state(req, hero_seat);
    let pot_f =
        (root_state.contribs[0] + root_state.contribs[1] + root_state.contribs[2]).max(1) as f64;
    let spr = (root_state.eff_stack - root_state.contribs[hero_seat]).max(0) as f64 / pot_f;
    let tensors = build_equity_tensors(&seats, &runouts, req.round, spr);

    let mut nodes = Vec::with_capacity(128);
    let mut arena = MwArena::new();
    build_mw_tree(
        &mut nodes,
        &mut arena,
        &root_state,
        req.round,
        &seats,
        req.legal_actions,
    );

    let lens = [seats[0].len, seats[1].len, seats[2].len];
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
