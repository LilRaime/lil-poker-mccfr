/*! Blocker-Consistent Equity Tensors and Dynamic Quantile Ranges for 3-Way PCFR+ */

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use super::super::exact_common::{RangeBucket, board_leaf_texture, select_stratified_cards};
use super::super::leaf_net::{LeafFeatureInputs, build_leaf_features};
use super::super::leaf_net_weights::DEFAULT_LEAF_NET;
use super::super::multiway::card_bit;
use crate::game::{
    config::{ROUND_RIVER, ROUND_TURN},
    holdem::{ALL_52_CARDS, Card, evaluate_7cards},
};

pub(super) const MAX_3WAY_BUCKETS: usize = 8;
pub(super) const MAX_3WAY_REPS: usize = 3;
pub(super) const MAX_RUNOUTS: usize = 10;

#[derive(Clone, Copy)]
pub(super) struct RepCombo {
    pub cards: [Card; 2],
    pub mask: u64,
    pub weight: f64,
}

pub(super) struct SeatRange {
    pub bases: [u8; MAX_3WAY_BUCKETS],
    pub reach: [f64; MAX_3WAY_BUCKETS],
    pub reps: Vec<Vec<RepCombo>>,
    pub len: usize,
}

impl SeatRange {
    pub(super) fn from_buckets(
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
            let rlist: Vec<RepCombo> = if rb.combos.len() <= MAX_3WAY_REPS {
                let sw: f64 = rb.combos.iter().map(|(_, w)| *w).sum();
                if sw <= 1e-15 {
                    continue;
                }
                let inv = 1.0 / sw;
                rb.combos
                    .into_iter()
                    .map(|(cards, w)| RepCombo {
                        cards,
                        mask: card_bit(cards[0]) | card_bit(cards[1]),
                        weight: w * inv,
                    })
                    .collect()
            } else {
                let total_c: f64 = rb.combos.iter().map(|(_, w)| *w).sum();
                if total_c <= 1e-15 {
                    continue;
                }
                let stratum_w = 1.0 / MAX_3WAY_REPS as f64;
                let mut picked: Vec<(usize, f64)> = Vec::with_capacity(MAX_3WAY_REPS);
                let mut cum = 0.0f64;
                let mut idx = 0usize;
                for s in 0..MAX_3WAY_REPS {
                    let target = total_c * (s as f64 + 0.5) * stratum_w;
                    while idx + 1 < rb.combos.len() && cum + rb.combos[idx].1 < target {
                        cum += rb.combos[idx].1;
                        idx += 1;
                    }
                    if let Some(last) = picked.last_mut()
                        && last.0 == idx
                    {
                        last.1 += stratum_w;
                    } else {
                        picked.push((idx, stratum_w));
                    }
                }
                let pw_sum: f64 = picked.iter().map(|(_, w)| *w).sum();
                let inv = if pw_sum > 1e-15 { 1.0 / pw_sum } else { 0.0 };
                picked
                    .into_iter()
                    .map(|(ci, w)| {
                        let cards = rb.combos[ci].0;
                        RepCombo {
                            cards,
                            mask: card_bit(cards[0]) | card_bit(cards[1]),
                            weight: w * inv,
                        }
                    })
                    .collect()
            };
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

pub(super) struct EquityTensors {
    b1: usize,
    b2: usize,
    /* Flattened `[i0 * (b1 * b2) + i1 * b2 + i2]`: raw showdown & continuation-adjusted. */
    eq3: Vec<[f32; 3]>,
    eq3_cont: Vec<[f32; 3]>,
    /* Flattened pairwise share for lower seat index: raw showdown & continuation-adjusted. */
    eq2_01: Vec<f32>,
    eq2_02: Vec<f32>,
    eq2_12: Vec<f32>,
    eq2_cont_01: Vec<f32>,
    eq2_cont_02: Vec<f32>,
    eq2_cont_12: Vec<f32>,
}

impl EquityTensors {
    #[inline(always)]
    pub(super) fn shares3(&self, i0: usize, i1: usize, i2: usize, is_allin: bool) -> [f64; 3] {
        let idx = (i0 * self.b1 + i1) * self.b2 + i2;
        let e = if is_allin {
            self.eq3[idx]
        } else {
            self.eq3_cont[idx]
        };
        [e[0] as f64, e[1] as f64, e[2] as f64]
    }

    #[inline(always)]
    pub(super) fn share2(
        &self,
        p_a: usize,
        p_b: usize,
        ia: usize,
        ib: usize,
        is_allin: bool,
    ) -> f64 {
        let (lo, hi, ilo, ihi) = if p_a < p_b {
            (p_a, p_b, ia, ib)
        } else {
            (p_b, p_a, ib, ia)
        };
        let s_lo = if is_allin {
            match (lo, hi) {
                (0, 1) => self.eq2_01[ilo * self.b1 + ihi],
                (0, 2) => self.eq2_02[ilo * self.b2 + ihi],
                _ => self.eq2_12[ilo * self.b2 + ihi],
            }
        } else {
            match (lo, hi) {
                (0, 1) => self.eq2_cont_01[ilo * self.b1 + ihi],
                (0, 2) => self.eq2_cont_02[ilo * self.b2 + ihi],
                _ => self.eq2_cont_12[ilo * self.b2 + ihi],
            }
        };
        if p_a < p_b {
            s_lo as f64
        } else {
            (1.0 - s_lo) as f64
        }
    }
}

fn build_pairwise_cont(
    eq2: &[f32],
    s_lo_seat: &SeatRange,
    s_hi_seat: &SeatRange,
    spr_f: f32,
    is_river_leaf: bool,
    board_paired: bool,
    board_flush_danger: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = eq2.len();
    let mut eq2_cont = vec![0.5f32; n];
    let mut shift_hi_mat = vec![0.0f32; n];
    let swing_ratio = 1.15_f32.min(0.95 * spr_f).max(0.0);
    for (ilo, &b_lo_u8) in s_lo_seat.bases.iter().enumerate().take(s_lo_seat.len) {
        let b_lo = b_lo_u8 as usize;
        for ihi in 0..s_hi_seat.len {
            let idx = ilo * s_hi_seat.len + ihi;
            let s_lo = eq2[idx];
            let s_hi = 1.0 - s_lo;
            let feats = build_leaf_features(&LeafFeatureInputs {
                win_prob: s_hi,
                lose_prob: s_lo,
                b0_base: s_hi_seat.bases[ihi] as usize,
                b1_base: b_lo,
                spr: spr_f,
                is_river_leaf,
                board_paired,
                board_flush_danger,
            });
            let delta = DEFAULT_LEAF_NET.predict_delta_norm(&feats);
            let shift_hi = (delta * swing_ratio * 0.55).clamp(-0.18, 0.18);
            eq2_cont[idx] = (s_lo - shift_hi).clamp(0.01, 0.99);
            shift_hi_mat[idx] = shift_hi;
        }
    }
    (eq2_cont, shift_hi_mat)
}

pub(super) fn build_runouts(board: &[Card], hole: [Card; 2], seed: u64) -> Vec<([Card; 5], f64)> {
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
    let mut out = Vec::with_capacity(selected.len() * 2);
    for (card, prob) in selected {
        let mut b5 = [ALL_52_CARDS[0]; 5];
        b5[..board_len].copy_from_slice(&board[..board_len]);
        b5[board_len] = card;
        if board_len == 3 {
            let m = used | card_bit(card);
            let mut first_river: Option<Card> = None;
            let mut added = 0usize;
            for _ in 0..48 {
                let cand = rem[rng.random_range(0..rem.len())];
                if (card_bit(cand) & m) != 0 {
                    continue;
                }
                if first_river == Some(cand) {
                    continue;
                }
                b5[4] = cand;
                out.push((b5, prob * 0.5));
                first_river = Some(cand);
                added += 1;
                if added >= 2 {
                    break;
                }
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

pub(super) fn build_equity_tensors(
    seats: &[SeatRange; 3],
    board: &[Card],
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

    let (eq3_cont, eq2_cont_01, eq2_cont_02, eq2_cont_12) =
        if round < ROUND_RIVER && spr > 0.05 && DEFAULT_LEAF_NET.enabled {
            let spr_f = spr as f32;
            let is_river_leaf = round == ROUND_TURN;
            let (board_paired, board_flush_danger) = board_leaf_texture(board);
            let (c01, s01) = build_pairwise_cont(
                &eq2_01,
                &seats[0],
                &seats[1],
                spr_f,
                is_river_leaf,
                board_paired,
                board_flush_danger,
            );
            let (c02, s02) = build_pairwise_cont(
                &eq2_02,
                &seats[0],
                &seats[2],
                spr_f,
                is_river_leaf,
                board_paired,
                board_flush_danger,
            );
            let (c12, s12) = build_pairwise_cont(
                &eq2_12,
                &seats[1],
                &seats[2],
                spr_f,
                is_river_leaf,
                board_paired,
                board_flush_danger,
            );
            let mut e3c = vec![[1.0f32 / 3.0; 3]; b0 * b1 * b2];
            for i0 in 0..b0 {
                for i1 in 0..b1 {
                    let d01 = s01[i0 * b1 + i1];
                    for i2 in 0..b2 {
                        let d02 = s02[i0 * b2 + i2];
                        let d12 = s12[i1 * b2 + i2];
                        let adj0 = 0.30 * (-d01 - d02) * 0.5;
                        let adj1 = 0.30 * (d01 - d12) * 0.5;
                        let adj2 = 0.30 * (d02 + d12) * 0.5;
                        let idx = (i0 * b1 + i1) * b2 + i2;
                        let base = eq3[idx];
                        let r0 = (base[0] + adj0).clamp(0.01, 0.98);
                        let r1 = (base[1] + adj1).clamp(0.01, 0.98);
                        let r2 = (base[2] + adj2).clamp(0.01, 0.98);
                        let inv = 1.0 / (r0 + r1 + r2);
                        e3c[idx] = [r0 * inv, r1 * inv, r2 * inv];
                    }
                }
            }
            (e3c, c01, c02, c12)
        } else {
            let pos_eqr_adj = if round < ROUND_RIVER {
                (0.035 * (spr / (spr + 3.0))).clamp(0.0, 0.035) as f32
            } else {
                0.0
            };
            let adj_pair = |src: &[f32]| -> Vec<f32> {
                src.iter()
                    .map(|&s_lo| {
                        if pos_eqr_adj > 0.0 {
                            let d = (pos_eqr_adj * 0.7).min(s_lo).min(1.0 - s_lo);
                            s_lo - d
                        } else {
                            s_lo
                        }
                    })
                    .collect()
            };
            let e3c: Vec<[f32; 3]> = eq3
                .iter()
                .map(|&mut_e| {
                    let mut e = mut_e;
                    if pos_eqr_adj > 0.0 {
                        let d = pos_eqr_adj.min(e[0]).min(1.0 - e[2]);
                        e[0] -= d;
                        e[2] += d;
                    }
                    e
                })
                .collect();
            (e3c, adj_pair(&eq2_01), adj_pair(&eq2_02), adj_pair(&eq2_12))
        };

    EquityTensors {
        b1,
        b2,
        eq3,
        eq3_cont,
        eq2_01,
        eq2_02,
        eq2_12,
        eq2_cont_01,
        eq2_cont_02,
        eq2_cont_12,
    }
}
