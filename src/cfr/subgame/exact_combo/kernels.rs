/*! Exact-Combo $O(N)$ Inclusion-Exclusion Fold & Showdown EV Kernels */

use super::ExactComboEntry;
use crate::{cfr::subgame::exact_cfr::apply_icm_payoff, game::config::NUM_CARDS_DECK};

/** Returns the effective opponent reach slice at a leaf (summing free + fixed RNR branches when active). */
#[inline]
pub(in crate::cfr::subgame) fn leaf_opp_reach<'a>(
    cur_opp_reach: &'a [f64],
    cur_opp_fix_reach: &[f64],
    opp_sum_scratch: &'a mut [f64],
    n: usize,
    rnr_p: f64,
) -> &'a [f64] {
    if rnr_p > 1e-6 {
        for i in 0..n {
            opp_sum_scratch[i] = cur_opp_reach[i] + cur_opp_fix_reach[i];
        }
        &opp_sum_scratch[..n]
    } else {
        &cur_opp_reach[..n]
    }
}

/**
 * Exact $O(N)$ inclusion-exclusion fold EV kernel.
 *
 * Computes for each combo `i` the payoff `eff_payoff * sum_{j disjoint from i, unblocked} other_reach[j]`.
 */
#[inline]
pub(in crate::cfr::subgame) fn fill_exact_combo_fold_ev(
    combos: &[ExactComboEntry],
    other_reach: &[f64],
    blocked_card: Option<u8>,
    eff_payoff: f64,
    out_ev: &mut [f64],
) {
    let mut total = 0.0f64;
    let mut card_sum = [0.0f64; NUM_CARDS_DECK];
    if let Some(bc) = blocked_card {
        for (c, &w) in combos.iter().zip(other_reach.iter()) {
            if w == 0.0 || c.c0 == bc || c.c1 == bc {
                continue;
            }
            total += w;
            card_sum[c.c0 as usize] += w;
            card_sum[c.c1 as usize] += w;
        }
        if total <= 1e-15 {
            out_ev[..combos.len()].fill(0.0);
            return;
        }
        for ((c, &w), dst) in combos.iter().zip(other_reach.iter()).zip(out_ev.iter_mut()) {
            if c.c0 == bc || c.c1 == bc {
                *dst = 0.0;
            } else {
                let compat =
                    (total - card_sum[c.c0 as usize] - card_sum[c.c1 as usize] + w).max(0.0);
                *dst = compat * eff_payoff;
            }
        }
    } else {
        for (c, &w) in combos.iter().zip(other_reach.iter()) {
            if w == 0.0 {
                continue;
            }
            total += w;
            card_sum[c.c0 as usize] += w;
            card_sum[c.c1 as usize] += w;
        }
        if total <= 1e-15 {
            out_ev[..combos.len()].fill(0.0);
            return;
        }
        for ((c, &w), dst) in combos.iter().zip(other_reach.iter()).zip(out_ev.iter_mut()) {
            let compat = (total - card_sum[c.c0 as usize] - card_sum[c.c1 as usize] + w).max(0.0);
            *dst = compat * eff_payoff;
        }
    }
}

/**
 * Exact $O(N)$ inclusion-exclusion showdown EV kernel over combos already sorted by ascending `score`.
 */
#[inline]
pub(in crate::cfr::subgame) fn fill_exact_combo_showdown_ev_sorted(
    combos: &[ExactComboEntry],
    tie_groups: &[(u16, u16)],
    other_reach: &[f64],
    win_pay: f64,
    lose_pay: f64,
    out_ev: &mut [f64],
) {
    let mut all_total = 0.0f64;
    let mut all_card = [0.0f64; NUM_CARDS_DECK];
    for (c, &w) in combos.iter().zip(other_reach.iter()) {
        if w == 0.0 {
            continue;
        }
        all_total += w;
        all_card[c.c0 as usize] += w;
        all_card[c.c1 as usize] += w;
    }

    if all_total <= 1e-15 {
        out_ev[..combos.len()].fill(0.0);
        return;
    }

    let mut less_total = 0.0f64;
    let mut less_card = [0.0f64; NUM_CARDS_DECK];
    let mut gt_total = all_total;
    let mut gt_card = all_card;

    for &(gs, ge) in tie_groups {
        let s = gs as usize;
        let e = ge as usize;
        if e - s == 1 {
            let c = &combos[s];
            let a = c.c0 as usize;
            let b = c.c1 as usize;
            let w = other_reach[s];
            if w != 0.0 {
                gt_total -= w;
                gt_card[a] -= w;
                gt_card[b] -= w;
            }
            let win_m = (less_total - less_card[a] - less_card[b]).max(0.0);
            let lose_m = (gt_total - gt_card[a] - gt_card[b]).max(0.0);
            out_ev[s] = win_m * win_pay + lose_m * lose_pay;
            if w != 0.0 {
                less_total += w;
                less_card[a] += w;
                less_card[b] += w;
            }
        } else {
            for i in s..e {
                let w = other_reach[i];
                if w == 0.0 {
                    continue;
                }
                let c = &combos[i];
                gt_total -= w;
                gt_card[c.c0 as usize] -= w;
                gt_card[c.c1 as usize] -= w;
            }
            for i in s..e {
                let c = &combos[i];
                let a = c.c0 as usize;
                let b = c.c1 as usize;
                let win_m = (less_total - less_card[a] - less_card[b]).max(0.0);
                let lose_m = (gt_total - gt_card[a] - gt_card[b]).max(0.0);
                out_ev[i] = win_m * win_pay + lose_m * lose_pay;
            }
            for i in s..e {
                let w = other_reach[i];
                if w == 0.0 {
                    continue;
                }
                let c = &combos[i];
                less_total += w;
                less_card[c.c0 as usize] += w;
                less_card[c.c1 as usize] += w;
            }
        }
    }
}

/**
 * Exact $O(N)$ inclusion-exclusion showdown EV kernel over an index permutation `sorted_order`
 * (used by exact-combo Turn solver where each River card omits blocked combos).
 */
#[inline]
pub(in crate::cfr::subgame) fn fill_exact_combo_showdown_ev_indexed(
    combos: &[ExactComboEntry],
    sorted_order: &[u16],
    tie_groups: &[(u16, u16)],
    other_reach: &[f64],
    win_pay: f64,
    lose_pay: f64,
    out_ev: &mut [f64],
) {
    out_ev[..combos.len()].fill(0.0);
    let mut all_total = 0.0f64;
    let mut all_card = [0.0f64; NUM_CARDS_DECK];
    for &idx_u16 in sorted_order {
        let idx = idx_u16 as usize;
        let w = other_reach[idx];
        if w == 0.0 {
            continue;
        }
        let c = &combos[idx];
        all_total += w;
        all_card[c.c0 as usize] += w;
        all_card[c.c1 as usize] += w;
    }
    if all_total <= 1e-15 {
        return;
    }

    let mut less_total = 0.0f64;
    let mut less_card = [0.0f64; NUM_CARDS_DECK];
    let mut gt_total = all_total;
    let mut gt_card = all_card;

    for &(gs, ge) in tie_groups {
        let s = gs as usize;
        let e = ge as usize;
        if e - s == 1 {
            let idx = sorted_order[s] as usize;
            let c = &combos[idx];
            let a = c.c0 as usize;
            let b = c.c1 as usize;
            let w = other_reach[idx];
            if w != 0.0 {
                gt_total -= w;
                gt_card[a] -= w;
                gt_card[b] -= w;
            }
            let win_m = (less_total - less_card[a] - less_card[b]).max(0.0);
            let lose_m = (gt_total - gt_card[a] - gt_card[b]).max(0.0);
            out_ev[idx] = win_m * win_pay + lose_m * lose_pay;
            if w != 0.0 {
                less_total += w;
                less_card[a] += w;
                less_card[b] += w;
            }
        } else {
            for &idx_u16 in &sorted_order[s..e] {
                let idx = idx_u16 as usize;
                let w = other_reach[idx];
                if w == 0.0 {
                    continue;
                }
                let c = &combos[idx];
                gt_total -= w;
                gt_card[c.c0 as usize] -= w;
                gt_card[c.c1 as usize] -= w;
            }
            for &idx_u16 in &sorted_order[s..e] {
                let idx = idx_u16 as usize;
                let c = &combos[idx];
                let a = c.c0 as usize;
                let b = c.c1 as usize;
                let win_m = (less_total - less_card[a] - less_card[b]).max(0.0);
                let lose_m = (gt_total - gt_card[a] - gt_card[b]).max(0.0);
                out_ev[idx] = win_m * win_pay + lose_m * lose_pay;
            }
            for &idx_u16 in &sorted_order[s..e] {
                let idx = idx_u16 as usize;
                let w = other_reach[idx];
                if w == 0.0 {
                    continue;
                }
                let c = &combos[idx];
                less_total += w;
                less_card[c.c0 as usize] += w;
                less_card[c.c1 as usize] += w;
            }
        }
    }
}

/** Evaluates exact $O(N)$ showdown EV for a single Hero hand `hero_idx` against `opp_reach`. */
#[inline]
pub(in crate::cfr::subgame) fn eval_single_hero_showdown_ev(
    combos: &[ExactComboEntry],
    hero_idx: usize,
    opp_reach: &[f64],
    win_pay: f64,
    lose_pay: f64,
) -> f64 {
    let hc = &combos[hero_idx];
    let hs = hc.score;
    let ha = hc.c0;
    let hb = hc.c1;
    let mut win_m = 0.0f64;
    let mut lose_m = 0.0f64;
    for (oc, &w) in combos.iter().zip(opp_reach.iter()) {
        if w == 0.0 || oc.c0 == ha || oc.c0 == hb || oc.c1 == ha || oc.c1 == hb {
            continue;
        }
        if oc.score < hs {
            win_m += w;
        } else if oc.score > hs {
            lose_m += w;
        }
    }
    win_m * win_pay + lose_m * lose_pay
}

/** Evaluates exact $O(N)$ fold EV for a single Hero hand `hero_idx` against `opp_reach`. */
#[inline]
pub(in crate::cfr::subgame) fn eval_single_hero_fold_ev(
    combos: &[ExactComboEntry],
    hero_idx: usize,
    opp_reach: &[f64],
    blocked_card: Option<u8>,
    eff_payoff: f64,
) -> f64 {
    let hc = &combos[hero_idx];
    let ha = hc.c0;
    let hb = hc.c1;
    if let Some(bc) = blocked_card
        && (ha == bc || hb == bc)
    {
        return 0.0;
    }
    let mut compat = 0.0f64;
    for (oc, &w) in combos.iter().zip(opp_reach.iter()) {
        if w == 0.0 || oc.c0 == ha || oc.c0 == hb || oc.c1 == ha || oc.c1 == hb {
            continue;
        }
        if let Some(bc) = blocked_card
            && (oc.c0 == bc || oc.c1 == bc)
        {
            continue;
        }
        compat += w;
    }
    compat * eff_payoff
}

#[inline]
pub(in crate::cfr::subgame) fn exact_combo_icm_payoff(
    payoff: f64,
    is_hero: bool,
    icm_bf: f64,
) -> f64 {
    apply_icm_payoff(payoff, is_hero, icm_bf)
}

#[cfg(test)]
mod tests {
    use super::{
        ExactComboEntry, fill_exact_combo_fold_ev, fill_exact_combo_showdown_ev_indexed,
        fill_exact_combo_showdown_ev_sorted,
    };
    use crate::{
        cfr::subgame::exact_combo::build_tie_groups_from_scores,
        game::holdem::{ALL_52_CARDS, Card, Rank, Suit, evaluate_7cards},
    };

    fn make_entries(board: &[Card]) -> Vec<ExactComboEntry> {
        let mut out = Vec::new();
        for (i, &c0) in ALL_52_CARDS.iter().enumerate() {
            if board.contains(&c0) {
                continue;
            }
            for (j, &c1) in ALL_52_CARDS.iter().enumerate().skip(i + 1) {
                if board.contains(&c1) {
                    continue;
                }
                let hole = [c0, c1];
                let score = if board.len() == 5 {
                    evaluate_7cards(&hole, board)
                } else {
                    0
                };
                out.push(ExactComboEntry {
                    c0: i as u8,
                    c1: j as u8,
                    combo_idx: 0,
                    base_bucket: 0,
                    score,
                });
            }
        }
        out
    }

    #[test]
    fn test_exact_combo_kernels_match_bruteforce_on_all_textures() {
        let boards = [
            vec![
                Card::new(Rank::Ace, Suit::Spades),
                Card::new(Rank::King, Suit::Hearts),
                Card::new(Rank::Seven, Suit::Diamonds),
                Card::new(Rank::Two, Suit::Clubs),
                Card::new(Rank::Four, Suit::Spades),
            ],
            vec![
                Card::new(Rank::King, Suit::Spades),
                Card::new(Rank::Nine, Suit::Spades),
                Card::new(Rank::Four, Suit::Spades),
                Card::new(Rank::Seven, Suit::Hearts),
                Card::new(Rank::Three, Suit::Diamonds),
            ],
            vec![
                Card::new(Rank::Ten, Suit::Clubs),
                Card::new(Rank::Ten, Suit::Diamonds),
                Card::new(Rank::Ten, Suit::Hearts),
                Card::new(Rank::Nine, Suit::Clubs),
                Card::new(Rank::Eight, Suit::Spades),
            ],
        ];
        for (bi, b) in boards.iter().enumerate() {
            let mut entries = make_entries(b);
            entries.truncate(160);
            entries.sort_unstable_by_key(|e| (e.score, e.c0, e.c1));
            let n = entries.len();
            let weights: Vec<f64> = (0..n)
                .map(|i| ((i * 37 + 13) % 97 + 1) as f64 / 100.0)
                .collect();
            let win_pay = 1350.0;
            let lose_pay = -720.0;

            /* 1. Fold EV (unblocked + blocked card) */
            for blocked in [None, Some(entries[5].c0)] {
                let mut got = vec![0.0; n];
                fill_exact_combo_fold_ev(&entries, &weights, blocked, win_pay, &mut got);
                for i in 0..n {
                    let mut exp = 0.0;
                    if blocked.is_none_or(|bc| entries[i].c0 != bc && entries[i].c1 != bc) {
                        for j in 0..n {
                            if blocked.is_some_and(|bc| entries[j].c0 == bc || entries[j].c1 == bc)
                            {
                                continue;
                            }
                            if entries[i].c0 == entries[j].c0
                                || entries[i].c0 == entries[j].c1
                                || entries[i].c1 == entries[j].c0
                                || entries[i].c1 == entries[j].c1
                            {
                                continue;
                            }
                            exp += weights[j];
                        }
                        exp *= win_pay;
                    }
                    assert!(
                        (got[i] - exp).abs() < 1e-9,
                        "fold mismatch board={bi} blocked={blocked:?} i={i}: got={} exp={exp}",
                        got[i]
                    );
                }
            }

            /* 2. Sorted showdown EV */
            let tie_groups = build_tie_groups_from_scores(&entries, |e| e.score);
            let mut got_sd = vec![0.0; n];
            fill_exact_combo_showdown_ev_sorted(
                &entries,
                &tie_groups,
                &weights,
                win_pay,
                lose_pay,
                &mut got_sd,
            );
            for i in 0..n {
                let mut exp = 0.0;
                for j in 0..n {
                    if entries[i].c0 == entries[j].c0
                        || entries[i].c0 == entries[j].c1
                        || entries[i].c1 == entries[j].c0
                        || entries[i].c1 == entries[j].c1
                    {
                        continue;
                    }
                    if entries[j].score < entries[i].score {
                        exp += weights[j] * win_pay;
                    } else if entries[j].score > entries[i].score {
                        exp += weights[j] * lose_pay;
                    }
                }
                assert!(
                    (got_sd[i] - exp).abs() < 1e-8,
                    "sorted showdown mismatch board={bi} i={i}: got={} exp={exp}",
                    got_sd[i]
                );
            }

            /* 3. Indexed showdown EV omitting a blocked card */
            let bc = entries[11].c1;
            let mut order: Vec<u16> = (0..n as u16)
                .filter(|&k| entries[k as usize].c0 != bc && entries[k as usize].c1 != bc)
                .collect();
            order.sort_unstable_by_key(|&k| entries[k as usize].score);
            let idx_groups = build_tie_groups_from_scores(&order, |&k| entries[k as usize].score);
            let mut got_idx = vec![0.0; n];
            fill_exact_combo_showdown_ev_indexed(
                &entries,
                &order,
                &idx_groups,
                &weights,
                win_pay,
                lose_pay,
                &mut got_idx,
            );
            for i in 0..n {
                let mut exp = 0.0;
                if entries[i].c0 != bc && entries[i].c1 != bc {
                    for j in 0..n {
                        if entries[j].c0 == bc || entries[j].c1 == bc {
                            continue;
                        }
                        if entries[i].c0 == entries[j].c0
                            || entries[i].c0 == entries[j].c1
                            || entries[i].c1 == entries[j].c0
                            || entries[i].c1 == entries[j].c1
                        {
                            continue;
                        }
                        if entries[j].score < entries[i].score {
                            exp += weights[j] * win_pay;
                        } else if entries[j].score > entries[i].score {
                            exp += weights[j] * lose_pay;
                        }
                    }
                }
                assert!(
                    (got_idx[i] - exp).abs() < 1e-8,
                    "indexed showdown mismatch board={bi} i={i}: got={} exp={exp}",
                    got_idx[i]
                );
            }
        }
    }
}
