/*!
 * Expected Hand Strength (EHS / Equity) Rollouts via Monte Carlo & River Enumeration.
 */

use crate::game::{
    config::{NUM_CARDS_DECK, NUM_COMMUNITY_CARDS, NUM_HOLE_CARDS, NUM_RANKS},
    holdem::{ALL_52_CARDS, Card, evaluate_7cards},
};
use rand::SeedableRng;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;

/** Computes Range-Aware & Multi-Way Expected Hand Strength (Equity in 0.0..=1.0)
 * against opponent ranges filtered by observed VPIP and aggression context. */
pub fn calculate_range_equity(
    hole: &[Card; NUM_HOLE_CARDS],
    board: &[Card],
    opp_vpip: f64,
    facing_heavy_bet: bool,
    active_opponents: usize,
) -> f64 {
    let mut is_used = [false; NUM_CARDS_DECK];
    let card_idx = |c: Card| -> usize { (c.suit as usize) * NUM_RANKS + (c.rank as usize) };
    is_used[card_idx(hole[0])] = true;
    is_used[card_idx(hole[1])] = true;
    for &b in board {
        is_used[card_idx(b)] = true;
    }

    let mut remaining_deck = [ALL_52_CARDS[0]; NUM_CARDS_DECK];
    let mut rem_len = 0usize;
    for &c in &ALL_52_CARDS {
        if !is_used[card_idx(c)] {
            remaining_deck[rem_len] = c;
            rem_len += 1;
        }
    }
    if rem_len < 2 {
        return 0.5;
    }

    let max_tier = opponent_max_tier(opp_vpip, facing_heavy_bet);
    let num_opps = active_opponents.clamp(1, 5);
    let num_board_missing = NUM_COMMUNITY_CARDS.saturating_sub(board.len());

    if num_board_missing == 0 && num_opps == 1 {
        exact_hu_river_range_equity(
            *hole,
            board,
            &remaining_deck[..rem_len],
            max_tier,
            facing_heavy_bet,
        )
    } else {
        monte_carlo_range_equity(
            *hole,
            board,
            &mut remaining_deck[..rem_len],
            num_opps,
            max_tier,
        )
    }
}

fn opponent_max_tier(opp_vpip: f64, facing_heavy_bet: bool) -> u8 {
    let eff_vpip = opp_vpip.clamp(0.15, 0.95);
    let wide = if eff_vpip > 0.65 {
        7
    } else if eff_vpip > 0.40 {
        6
    } else {
        5
    };
    if facing_heavy_bet { wide - 2 } else { wide }
}

fn tier_range_weight(hole: [Card; NUM_HOLE_CARDS], max_tier: u8, out_of_range_weight: f64) -> f64 {
    use super::preflop::{preflop_bucket, preflop_strength_tier};

    let (pf_idx, _) = preflop_bucket(hole[0], hole[1]);
    let tier = preflop_strength_tier(pf_idx);
    if tier <= max_tier {
        1.0
    } else if tier == max_tier + 1 {
        0.35
    } else {
        out_of_range_weight
    }
}

fn exact_hu_river_range_equity(
    hole: [Card; NUM_HOLE_CARDS],
    board: &[Card],
    remaining_deck: &[Card],
    max_tier: u8,
    facing_heavy_bet: bool,
) -> f64 {
    let my_score = evaluate_7cards(&hole, board);
    let n = remaining_deck.len();
    let mut weighted_wins = 0.0f64;
    let mut total_weight = 0.0f64;
    let mut board_rank_mask = 0u16;
    let mut board_paired = false;
    for c in board {
        let bit = 1u16 << (c.rank as u8);
        if (board_rank_mask & bit) != 0 {
            board_paired = true;
        }
        board_rank_mask |= bit;
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let opp_hole = [remaining_deck[i], remaining_deck[j]];
            let mut w = tier_range_weight(opp_hole, max_tier, 0.08);
            let opp_score = evaluate_7cards(&opp_hole, board);
            if facing_heavy_bet {
                let opp_mask =
                    (1u16 << (opp_hole[0].rank as u8)) | (1u16 << (opp_hole[1].rank as u8));
                let opp_hits_board =
                    opp_hole[0].rank == opp_hole[1].rank || (board_rank_mask & opp_mask) != 0;
                let cat = if board_paired && !opp_hits_board {
                    0
                } else {
                    opp_score >> 32
                };
                w *= match cat {
                    c if c >= 3 => 3.5,
                    2 => 2.2,
                    1 => 0.65,
                    _ => 0.12,
                };
            }
            if my_score > opp_score {
                weighted_wins += w;
            } else if my_score == opp_score {
                weighted_wins += 0.5 * w;
            }
            total_weight += w;
        }
    }
    if total_weight > 1e-9 {
        weighted_wins / total_weight
    } else {
        0.5
    }
}

fn monte_carlo_range_equity(
    hole: [Card; NUM_HOLE_CARDS],
    board: &[Card],
    deck: &mut [Card],
    num_opps: usize,
    max_tier: u8,
) -> f64 {
    let card_idx = |c: Card| -> usize { (c.suit as usize) * NUM_RANKS + (c.rank as usize) };
    let num_board_missing = NUM_COMMUNITY_CARDS.saturating_sub(board.len());
    let num_trials = if num_board_missing == 0 {
        100
    } else if num_board_missing == 1 {
        96
    } else {
        72
    };
    let mut seed = ((card_idx(hole[0]) as u64) << 32)
        ^ ((card_idx(hole[1]) as u64) << 24)
        ^ ((board.len() as u64) << 16)
        ^ (num_opps as u64);
    for &b in board {
        seed = seed.wrapping_mul(31).wrapping_add(card_idx(b) as u64);
    }
    let mut rng = SmallRng::seed_from_u64(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
    let mut weighted_wins = 0.0f64;
    let mut total_weight = 0.0f64;
    let b_len = board.len().min(NUM_COMMUNITY_CARDS);
    let mut full_board = [ALL_52_CARDS[0]; NUM_COMMUNITY_CARDS];
    full_board[..b_len].copy_from_slice(&board[..b_len]);
    let full_board_len = b_len + num_board_missing;

    for _ in 0..num_trials {
        deck.shuffle(&mut rng);
        if deck.len() < num_opps * 2 + num_board_missing {
            break;
        }
        full_board[b_len..full_board_len]
            .copy_from_slice(&deck[num_opps * 2..num_opps * 2 + num_board_missing]);

        let my_score = evaluate_7cards(&hole, &full_board[..full_board_len]);
        let mut trial_weight = 1.0f64;
        let mut best_opp_score = 0u64;

        for opp_i in 0..num_opps {
            let opp_hole = [deck[opp_i * 2], deck[opp_i * 2 + 1]];
            trial_weight *= tier_range_weight(opp_hole, max_tier, 0.10);
            let opp_score = evaluate_7cards(&opp_hole, &full_board[..full_board_len]);
            if opp_score > best_opp_score {
                best_opp_score = opp_score;
            }
        }

        if my_score > best_opp_score {
            weighted_wins += trial_weight;
        } else if my_score == best_opp_score {
            weighted_wins += 0.5 * trial_weight;
        }
        total_weight += trial_weight;
    }

    if total_weight > 1e-9 {
        weighted_wins / total_weight
    } else {
        0.5
    }
}
