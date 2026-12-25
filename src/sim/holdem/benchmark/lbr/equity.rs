/*! Monte Carlo and Exact River Win-Probability Evaluation for Local Best Response (`LBR`). */

use rand::RngExt;
use rand::rngs::SmallRng;

use super::{ComboEntry, card_bit};
use crate::{
    cfr::subgame::NUM_HOLE_COMBOS,
    game::{
        config::ROUND_RIVER,
        holdem::{ALL_52_CARDS, TexasHoldemGame, evaluate_7cards},
    },
};

/** Estimates win probability for `lbr_player` against the normalized `1326`-combo posterior `weights`. */
pub(super) fn compute_win_prob(
    game: &TexasHoldemGame,
    lbr_player: usize,
    combos: &[ComboEntry; NUM_HOLE_COMBOS],
    weights: &[f64; NUM_HOLE_COMBOS],
    mc_rollouts: usize,
    rng: &mut SmallRng,
) -> f64 {
    let lbr_hole = game.hole[lbr_player];
    let mut blocked = card_bit(lbr_hole[0]) | card_bit(lbr_hole[1]);
    for &bc in &game.board {
        blocked |= card_bit(bc);
    }

    if game.round == ROUND_RIVER && game.board.len() >= 5 {
        let hero_score = evaluate_7cards(&lbr_hole, &game.board[..5]);
        let mut win_w = 0.0f64;
        let mut total_w = 0.0f64;
        for c in combos {
            let w = weights[c.idx];
            if w <= 0.0 || (c.mask & blocked) != 0 {
                continue;
            }
            let opp_score = evaluate_7cards(&[c.c0, c.c1], &game.board[..5]);
            total_w += w;
            match hero_score.cmp(&opp_score) {
                std::cmp::Ordering::Greater => win_w += w,
                std::cmp::Ordering::Equal => win_w += 0.5 * w,
                std::cmp::Ordering::Less => {}
            }
        }
        return if total_w > 1e-12 {
            (win_w / total_w).clamp(0.0, 1.0)
        } else {
            0.5
        };
    }

    let mut active_indices = Vec::with_capacity(256);
    let mut cdf = Vec::with_capacity(256);
    let mut total_w = 0.0f64;
    for (pos, c) in combos.iter().enumerate() {
        let w = weights[c.idx];
        if w > 0.0 && (c.mask & blocked) == 0 {
            total_w += w;
            active_indices.push(pos);
            cdf.push(total_w);
        }
    }
    if active_indices.is_empty() || total_w <= 1e-12 {
        return 0.5;
    }

    let need_board = 5usize.saturating_sub(game.board.len());
    let mut rem_cards = [ALL_52_CARDS[0]; 52];
    let mut rem_len = 0usize;
    for &c in &ALL_52_CARDS {
        if (card_bit(c) & blocked) == 0 {
            rem_cards[rem_len] = c;
            rem_len += 1;
        }
    }
    if rem_len < need_board + 2 {
        return 0.5;
    }

    let mut board_5 = [ALL_52_CARDS[0]; 5];
    let cur_b_len = game.board.len().min(5);
    board_5[..cur_b_len].copy_from_slice(&game.board[..cur_b_len]);

    let trials = mc_rollouts.max(16);
    let mut win_sum = 0.0f64;
    for _ in 0..trials {
        let r = rng.random::<f64>() * total_w;
        let pick_pos = cdf
            .partition_point(|&v| v < r)
            .min(active_indices.len() - 1);
        let opp_c = combos[active_indices[pick_pos]];
        let opp_hole = [opp_c.c0, opp_c.c1];

        let mut filled = 0usize;
        let mut attempts = 0usize;
        while filled < need_board && attempts < 64 {
            attempts += 1;
            let card = rem_cards[rng.random_range(0..rem_len)];
            let dup_hole = card == opp_hole[0] || card == opp_hole[1];
            let dup_board = board_5[cur_b_len..cur_b_len + filled].contains(&card);
            if !dup_hole && !dup_board {
                board_5[cur_b_len + filled] = card;
                filled += 1;
            }
        }
        if filled < need_board {
            win_sum += 0.5;
            continue;
        }
        let hero_score = evaluate_7cards(&lbr_hole, &board_5);
        let opp_score = evaluate_7cards(&opp_hole, &board_5);
        match hero_score.cmp(&opp_score) {
            std::cmp::Ordering::Greater => win_sum += 1.0,
            std::cmp::Ordering::Equal => win_sum += 0.5,
            std::cmp::Ordering::Less => {}
        }
    }
    (win_sum / trials as f64).clamp(0.0, 1.0)
}
