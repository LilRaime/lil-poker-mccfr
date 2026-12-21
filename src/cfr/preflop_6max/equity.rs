/*! Canonical 169×169 Preflop Equity Matrix and Postflop Playability Model. */

use std::sync::OnceLock;

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

use crate::{
    cfr::abstraction::preflop_bucket,
    game::{
        config::NUM_PREFLOP_BUCKETS,
        holdem::{ALL_52_CARDS, Card, evaluate_7cards},
    },
};

/** Precomputed pairwise all-in equity matrix across all 169 canonical preflop hands. */
#[derive(Debug, Clone)]
pub struct Equity169Table {
    pub matrix: Box<[[f32; NUM_PREFLOP_BUCKETS]; NUM_PREFLOP_BUCKETS]>,
}

fn canonical_buckets() -> &'static Vec<Vec<[Card; 2]>> {
    static CACHE: OnceLock<Vec<Vec<[Card; 2]>>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut groups = vec![Vec::new(); NUM_PREFLOP_BUCKETS];
        for (i, &c0) in ALL_52_CARDS.iter().enumerate() {
            for &c1 in ALL_52_CARDS.iter().skip(i + 1) {
                let idx = preflop_bucket(c0, c1).0;
                groups[idx].push([c0, c1]);
            }
        }
        groups
    })
}

/** Returns all concrete two-card combos belonging to canonical hand `h` (`0..=168`). */
pub fn canonical_hand_combos(h: usize) -> Vec<[Card; 2]> {
    let groups = canonical_buckets();
    groups.get(h).cloned().unwrap_or_default()
}

/** Returns a deterministic representative combo for canonical hand `h` (`0..=168`). */
pub fn canonical_hand_representative(h: usize) -> [Card; 2] {
    let groups = canonical_buckets();
    groups
        .get(h)
        .and_then(|v| v.first().copied())
        .unwrap_or([ALL_52_CARDS[0], ALL_52_CARDS[1]])
}

fn canonical_ranks_and_suited(h: usize) -> (u8, u8, bool) {
    static META: OnceLock<[(u8, u8, bool); NUM_PREFLOP_BUCKETS]> = OnceLock::new();
    let table = META.get_or_init(|| {
        let mut arr = [(0u8, 0u8, false); NUM_PREFLOP_BUCKETS];
        for (idx, slot) in arr.iter_mut().enumerate() {
            let [c0, c1] = canonical_hand_representative(idx);
            let r0 = c0.rank as u8;
            let r1 = c1.rank as u8;
            let (hi, lo) = if r0 >= r1 { (r0, r1) } else { (r1, r0) };
            *slot = (hi, lo, c0.suit == c1.suit);
        }
        arr
    });
    table.get(h).copied().unwrap_or((0, 0, false))
}

fn compute_pair_equity(
    c0: [Card; 2],
    valid_c1s: &[[Card; 2]],
    rollouts: usize,
    rng: &mut SmallRng,
) -> f32 {
    if valid_c1s.is_empty() || rollouts == 0 {
        return 0.5;
    }
    let mut wins = 0.0f64;
    let mut deck = [ALL_52_CARDS[0]; 48];
    let mut board = [ALL_52_CARDS[0]; 5];

    for (r, &c1) in valid_c1s.iter().cycle().take(rollouts).enumerate() {
        let mut n = 0usize;
        for &c in &ALL_52_CARDS {
            if c != c0[0] && c != c0[1] && c != c1[0] && c != c1[1] {
                deck[n] = c;
                n += 1;
            }
        }
        for k in 0..5 {
            let j = k + rng.random_range(0..(n - k));
            deck.swap(k, j);
            board[k] = deck[k];
        }
        let s0 = evaluate_7cards(&c0, &board);
        let s1 = evaluate_7cards(&c1, &board);
        if s0 > s1 {
            wins += 1.0;
        } else if s0 == s1 {
            wins += 0.5;
        }
        let _ = r;
    }
    (wins / rollouts as f64) as f32
}

impl Equity169Table {
    /** Precomputes the symmetric 169×169 all-in equity matrix in parallel using deterministic RNGs. */
    pub fn precompute(rollouts_per_pair: usize, seed: u64) -> Self {
        let groups = canonical_buckets();
        let rollouts = rollouts_per_pair.max(1);

        let rows: Vec<(usize, Vec<f32>)> = (0..NUM_PREFLOP_BUCKETS)
            .into_par_iter()
            .map(|h0| {
                let c0 = groups[h0][0];
                let mut upper = Vec::with_capacity(NUM_PREFLOP_BUCKETS - h0 - 1);
                let mut rng =
                    SmallRng::seed_from_u64(seed ^ (h0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                for (h1, g1) in groups.iter().enumerate().skip(h0 + 1) {
                    let valid_c1s: Vec<[Card; 2]> = g1
                        .iter()
                        .copied()
                        .filter(|c1| {
                            c1[0] != c0[0] && c1[0] != c0[1] && c1[1] != c0[0] && c1[1] != c0[1]
                        })
                        .collect();
                    let eq = compute_pair_equity(c0, &valid_c1s, rollouts, &mut rng);
                    upper.push(eq);
                    let _ = h1;
                }
                (h0, upper)
            })
            .collect();

        let mut matrix = Box::new([[0.5f32; NUM_PREFLOP_BUCKETS]; NUM_PREFLOP_BUCKETS]);
        for (h0, upper) in rows {
            for (offset, eq) in upper.into_iter().enumerate() {
                let h1 = h0 + 1 + offset;
                matrix[h0][h1] = eq;
                matrix[h1][h0] = 1.0 - eq;
            }
        }
        Self { matrix }
    }
}

/**
 * Playability adjustment for postflop Equity Realization (`EQR`).
 *
 * `hi`/`lo` use `Rank` discriminants (`Two=0 .. Ace=12`).
 * Positive values reflect strong nut/implied/board-coverage playability (pairs,
 * suited Aces, suited connectors); negative values reflect dominated offsuit hands OOP.
 */
#[inline]
pub fn hand_playability_bonus(hand_169: usize, is_ip: bool, spr: f32, num_active: usize) -> f32 {
    let (hi, lo, suited) = canonical_ranks_and_suited(hand_169);
    let mut bonus = if hi == lo {
        /* Pocket pairs (`0..=12`). */
        if hi >= 11 {
            0.10 /* AA, KK */
        } else if hi >= 8 {
            0.07 /* QQ, JJ, TT */
        } else if hi >= 4 {
            if is_ip || num_active >= 3 {
                0.03
            } else {
                -0.01
            }
        } else if spr >= 6.0 {
            0.03 /* 55..22 set-mining */
        } else if !is_ip && spr < 3.0 {
            -0.04
        } else {
            0.0
        }
    } else if suited {
        /* Suited hands (`13..=90`). */
        if hi == 12 {
            if lo <= 3 {
                0.08 /* A5s..A2s wheel aces */
            } else {
                0.06 /* AKs..A6s */
            }
        } else if lo >= 8 {
            0.06 /* Suited broadways */
        } else if hi - lo <= 2 && lo >= 2 {
            if is_ip { 0.055 } else { 0.03 } /* Suited connectors / 1-gappers */
        } else if hi >= 10 {
            0.02 /* Other Kxs, Qxs */
        } else if hi <= 9 && hi - lo >= 3 {
            -0.02 /* Weak disconnected suited hands */
        } else {
            0.0
        }
    } else {
        /* Offsuit hands (`91..=168`). */
        if hand_169 <= 92 {
            0.04 /* AKo, AQo */
        } else if matches!(hand_169, 93 | 94 | 103) {
            if is_ip { 0.00 } else { -0.03 } /* AJo, ATo, KQo */
        } else if hi >= 9 && lo >= 8 {
            if is_ip { -0.03 } else { -0.07 } /* Dominated offsuit broadways */
        } else if hi == 12 {
            if is_ip { -0.04 } else { -0.09 } /* A9o..A2o */
        } else if hi >= 10 {
            if is_ip { -0.08 } else { -0.14 } /* K9o..K2o, Q9o..Q2o */
        } else if is_ip {
            -0.12
        } else {
            -0.18
        }
    };

    if num_active >= 3 {
        let extra = (num_active - 2) as f32;
        if hand_169 >= 91 {
            bonus -= 0.06 * extra;
        } else if hi == lo || (suited && (hi == 12 || (hi - lo <= 2 && lo >= 2))) {
            bonus += 0.03 * extra;
        } else if suited && hi <= 10 && hi - lo >= 3 {
            bonus -= 0.02 * extra;
        }
    }
    bonus
}
