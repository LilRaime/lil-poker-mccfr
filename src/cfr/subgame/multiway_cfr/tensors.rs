/*! Blocker-Consistent Equity Tensors and Dynamic Quantile Ranges for 3-Way PCFR+ */

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use super::super::exact_common::{RangeBucket, select_stratified_cards};
use super::super::multiway::card_bit;
use crate::game::{
    config::ROUND_RIVER,
    holdem::{ALL_52_CARDS, Card, evaluate_7cards},
};

pub(super) const MAX_3WAY_BUCKETS: usize = 8;
pub(super) const MAX_3WAY_REPS: usize = 3;
pub(super) const MAX_RUNOUTS: usize = 8;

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

pub(super) struct EquityTensors {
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
    pub(super) fn shares3(&self, i0: usize, i1: usize, i2: usize, is_allin: bool) -> [f64; 3] {
        let mut e = self.eq3[(i0 * self.b1 + i1) * self.b2 + i2];
        if !is_allin && self.pos_eqr_adj > 0.0 {
            let d = self.pos_eqr_adj.min(e[0]).min(1.0 - e[2]);
            e[0] -= d;
            e[2] += d;
        }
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

pub(super) fn build_equity_tensors(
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
