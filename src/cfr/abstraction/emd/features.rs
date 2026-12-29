/*!
 * Zero-Allocation, 100% Suit-Isomorphic 36-Dim Postflop Feature Extractor
 * for Turn CDF and River OCHS Neural Distillation.
 */

use crate::{
    cfr::abstraction::texture::{FastBoardSummary, compute_board_summary},
    game::{
        config::NUM_SUITS,
        holdem::{
            Card,
            eval::{
                CAT_FLUSH, CAT_FOUR_OF_A_KIND, CAT_FULL_HOUSE, CAT_HIGH_CARD, CAT_ONE_PAIR,
                CAT_STRAIGHT, CAT_STRAIGHT_FLUSH, CAT_THREE_OF_A_KIND, CAT_TWO_PAIR,
            },
            evaluate_7cards,
        },
    },
};

/** Input feature dimensionality for Turn and River EMD distillation MLPs. */
pub const EMD_FEAT_DIM: usize = 36;

const INV_12: f32 = 1.0 / 12.0;

#[inline(always)]
fn has_straight_5(rank_mask: u16) -> bool {
    let st = rank_mask & (rank_mask >> 1) & (rank_mask >> 2) & (rank_mask >> 3) & (rank_mask >> 4);
    st != 0 || (rank_mask & 0x100F) == 0x100F
}

#[inline(always)]
fn max_board_straight_window(rank_mask: u16) -> u32 {
    let mut best = (rank_mask & 0x100F).count_ones();
    let mut s = 0u32;
    while s <= 8 {
        let cnt = ((rank_mask >> s) & 0x1F).count_ones();
        if cnt > best {
            best = cnt;
        }
        s += 1;
    }
    best
}

#[inline(always)]
fn highest_bit_mask13(mask: u16) -> i32 {
    if mask == 0 {
        -1
    } else {
        (15 - mask.leading_zeros()) as i32
    }
}

#[inline(always)]
fn second_highest_bit_mask13(mask: u16) -> i32 {
    let hi = highest_bit_mask13(mask);
    if hi < 0 {
        return 0;
    }
    let rem = mask & !(1u16 << (hi as u32));
    let sec = highest_bit_mask13(rem);
    if sec >= 0 { sec } else { hi }
}

#[inline(always)]
fn third_highest_bit_mask13(mask: u16) -> i32 {
    let hi = highest_bit_mask13(mask);
    if hi < 0 {
        return 0;
    }
    let rem1 = mask & !(1u16 << (hi as u32));
    let sec = highest_bit_mask13(rem1);
    if sec < 0 {
        return hi;
    }
    let rem2 = rem1 & !(1u16 << (sec as u32));
    let thi = highest_bit_mask13(rem2);
    if thi >= 0 { thi } else { sec }
}

#[inline(always)]
fn primary_and_secondary_from_score(cat: u64, score: u64) -> (u32, u32) {
    match cat {
        CAT_STRAIGHT | CAT_STRAIGHT_FLUSH => ((score & 0xF) as u32, 0),
        CAT_FULL_HOUSE | CAT_FOUR_OF_A_KIND => (((score >> 16) & 0xF) as u32, (score & 0xF) as u32),
        CAT_TWO_PAIR | CAT_THREE_OF_A_KIND => {
            (((score >> 16) & 0xF) as u32, ((score >> 8) & 0xF) as u32)
        }
        _ => (((score >> 16) & 0xF) as u32, ((score >> 12) & 0xF) as u32),
    }
}

#[inline(always)]
fn board_pair_level(b_m2: u16, b_m3: u16) -> f32 {
    if b_m3 != 0 {
        1.0
    } else if b_m2.count_ones() >= 2 {
        0.75
    } else if b_m2 != 0 {
        0.4
    } else {
        0.0
    }
}

#[inline(always)]
fn count_hole_contribution(
    hole: [Card; 2],
    hole_ranks: [u32; 2],
    board_m1: u16,
    board_suit_counts: [u8; NUM_SUITS],
    board_st_win: u32,
    comb_st_win: u32,
    cat: u64,
) -> f32 {
    let mut contrib = 0u32;
    let is_pocket_pair = hole_ranks[0] == hole_ranks[1];
    let has_flush_suit = board_suit_counts.iter().any(|&c| c >= 3);
    let ext_st = comb_st_win > board_st_win || cat == CAT_STRAIGHT || cat == CAT_STRAIGHT_FLUSH;

    if is_pocket_pair {
        contrib = 2;
    } else {
        for &c in &hole {
            let r_bit = 1u16 << (c.rank as u32);
            let pairs_board = (board_m1 & r_bit) != 0;
            let helps_flush = has_flush_suit && board_suit_counts[c.suit as usize] >= 3;
            let helps_st = ext_st && (board_m1 & r_bit) == 0;
            if pairs_board || helps_flush || helps_st {
                contrib += 1;
            }
        }
    }
    (contrib.min(2) as f32) * 0.5
}

struct BoardHoleMasks {
    hole_hi: u32,
    hole_lo: u32,
    is_pocket_pair: bool,
    b_m1: u16,
    b_m2: u16,
    b_m3: u16,
    b_bway: u32,
    b_suit_counts: [u8; NUM_SUITS],
    b_suit_masks: [u16; NUM_SUITS],
    h_suit_counts: [u8; NUM_SUITS],
    h_suit_masks: [u16; NUM_SUITS],
    h_mask: u16,
    combined_mask: u16,
    board_st_win: u32,
    comb_st_win: u32,
}

#[inline(always)]
fn build_board_hole_masks(hole: [Card; 2], board: &[Card]) -> BoardHoleMasks {
    let r0 = hole[0].rank as u32;
    let r1 = hole[1].rank as u32;
    let (hole_hi, hole_lo) = if r0 >= r1 { (r0, r1) } else { (r1, r0) };
    let mut b_m1 = 0u16;
    let mut b_m2 = 0u16;
    let mut b_m3 = 0u16;
    let mut b_bway = 0u32;
    let mut b_suit_counts = [0u8; NUM_SUITS];
    let mut b_suit_masks = [0u16; NUM_SUITS];
    for &c in board {
        let r = c.rank as u32;
        let s = c.suit as usize;
        let bit = 1u16 << r;
        b_m3 |= b_m2 & bit;
        b_m2 |= b_m1 & bit;
        b_m1 |= bit;
        b_bway += u32::from(r >= 8);
        b_suit_counts[s] += 1;
        b_suit_masks[s] |= bit;
    }

    let mut h_suit_counts = [0u8; NUM_SUITS];
    let mut h_suit_masks = [0u16; NUM_SUITS];
    for &c in &hole {
        let s = c.suit as usize;
        h_suit_counts[s] += 1;
        h_suit_masks[s] |= 1u16 << (c.rank as u32);
    }
    let h_mask = (1u16 << r0) | (1u16 << r1);
    let combined_mask = b_m1 | h_mask;
    BoardHoleMasks {
        hole_hi,
        hole_lo,
        is_pocket_pair: r0 == r1,
        b_m1,
        b_m2,
        b_m3,
        b_bway,
        b_suit_counts,
        b_suit_masks,
        h_suit_counts,
        h_suit_masks,
        h_mask,
        combined_mask,
        board_st_win: max_board_straight_window(b_m1),
        comb_st_win: max_board_straight_window(combined_mask),
    }
}

#[inline(always)]
fn eval_flush_features(m: &BoardHoleMasks, is_turn: bool) -> (bool, f32, f32) {
    let mut has_fd = false;
    let mut best_fl_nut = 0.0f32;
    let mut nut_blocker = 0.0f32;
    for s in 0..NUM_SUITS {
        let b_cnt = m.b_suit_counts[s];
        let h_cnt = m.h_suit_counts[s];
        let total = b_cnt + h_cnt;
        if b_cnt >= 3 && h_cnt >= 1 {
            let unboarded = 0x1FFFu16 & !m.b_suit_masks[s];
            let nut_rank = highest_bit_mask13(unboarded);
            if nut_rank >= 0 && (m.h_suit_masks[s] & (1u16 << (nut_rank as u32))) != 0 {
                nut_blocker = 1.0;
            }
        }
        if is_turn {
            if total == 4 && h_cnt >= 1 {
                has_fd = true;
                let h_max_s = highest_bit_mask13(m.h_suit_masks[s]).max(0) as f32;
                let v = 0.5 + 0.5 * (h_max_s * INV_12);
                if v > best_fl_nut {
                    best_fl_nut = v;
                }
            } else if total >= 5 && h_cnt >= 1 {
                let h_max_s = highest_bit_mask13(m.h_suit_masks[s]).max(0) as f32;
                let v = h_max_s * INV_12;
                if v > best_fl_nut {
                    best_fl_nut = v;
                }
            }
        } else if (total >= 5 || b_cnt >= 3) && h_cnt >= 1 {
            let h_max_s = highest_bit_mask13(m.h_suit_masks[s]).max(0) as f32;
            let v = h_max_s * INV_12;
            if v > best_fl_nut {
                best_fl_nut = v;
            }
        }
    }
    (has_fd, best_fl_nut, nut_blocker)
}

#[inline(always)]
fn eval_straight_draw_feature(
    m: &BoardHoleMasks,
    cat: u64,
    primary: u32,
    is_turn: bool,
) -> (bool, f32) {
    let mut has_sd = false;
    let mut feat23 = 0.0f32;
    if is_turn {
        if cat < CAT_STRAIGHT {
            if m.comb_st_win >= 4 {
                let mut outs = 0u32;
                let mut r = 0u32;
                while r < 13 {
                    let bit = 1u16 << r;
                    if (m.combined_mask & bit) == 0 && has_straight_5(m.combined_mask | bit) {
                        outs += 1;
                    }
                    r += 1;
                }
                if outs > 0 {
                    has_sd = true;
                }
                feat23 = (outs.min(8) as f32) * 0.125;
            }
        } else {
            feat23 = 1.0;
        }
    } else if cat == CAT_STRAIGHT || cat == CAT_STRAIGHT_FLUSH {
        feat23 = (primary.min(12) as f32) * INV_12;
    } else if m.board_st_win >= 4 {
        let mut blocks = false;
        let mut r = 0u32;
        while r < 13 {
            let bit = 1u16 << r;
            if (m.b_m1 & bit) == 0 && (m.h_mask & bit) != 0 && has_straight_5(m.b_m1 | bit) {
                blocks = true;
                break;
            }
            r += 1;
        }
        if blocks {
            feat23 = 0.5;
        }
    }
    (has_sd, feat23)
}

#[inline(always)]
fn eval_made_hand_dominance(m: &BoardHoleMasks, cat: u64, primary: u32) -> f32 {
    if !matches!(
        cat,
        CAT_TWO_PAIR
            | CAT_THREE_OF_A_KIND
            | CAT_STRAIGHT
            | CAT_FLUSH
            | CAT_FULL_HOUSE
            | CAT_FOUR_OF_A_KIND
            | CAT_STRAIGHT_FLUSH
    ) {
        return 0.0;
    }
    let dom = if cat == CAT_FLUSH || cat == CAT_STRAIGHT_FLUSH {
        let mut best = 0i32;
        for s in 0..NUM_SUITS {
            if m.b_suit_counts[s] + m.h_suit_counts[s] >= 5 && m.h_suit_counts[s] >= 1 {
                best = best.max(highest_bit_mask13(m.h_suit_masks[s]));
            }
        }
        best.max(0) as f32
    } else {
        let mut best = 0u32;
        if (m.b_m1 & (1u16 << m.hole_hi)) != 0 || m.is_pocket_pair || m.hole_hi == primary {
            best = best.max(m.hole_hi);
        }
        if (m.b_m1 & (1u16 << m.hole_lo)) != 0 || m.hole_lo == primary {
            best = best.max(m.hole_lo);
        }
        best as f32
    };
    dom * INV_12
}

/** Extracts a zero-allocation, strictly suit-isomorphic 36-dim postflop feature vector. */
#[inline]
pub(crate) fn extract_postflop_features(
    hole: [Card; 2],
    board: &[Card],
    score: u64,
    summary: FastBoardSummary,
) -> [f32; EMD_FEAT_DIM] {
    let mut feat = [0.0f32; EMD_FEAT_DIM];
    let cat = score >> 32;
    if cat < 9 {
        feat[cat as usize] = 1.0;
    }

    let (primary, secondary) = primary_and_secondary_from_score(cat, score);
    let m = build_board_hole_masks(hole, board);
    let is_turn = board.len() == 4;
    let b_max = summary.max_rank as u32;
    let distinct_board = m.b_m1.count_ones().max(1);
    let second_b_rank = second_highest_bit_mask13(m.b_m1).max(0) as u32;

    feat[9] = (primary.min(12) as f32) * INV_12;
    feat[10] = (secondary.min(12) as f32) * INV_12;
    feat[11] = (m.hole_hi as f32) * INV_12;
    feat[12] = (m.hole_lo as f32) * INV_12;

    /* 13: relative primary rank vs distinct board ranks */
    feat[13] = if primary > b_max {
        1.0
    } else {
        let higher_mask = if primary >= 12 {
            0u16
        } else {
            m.b_m1 & !((1u16 << (primary + 1)) - 1)
        };
        (1.0 - (higher_mask.count_ones() as f32 / distinct_board as f32)).clamp(0.0, 1.0)
    };

    /* 14: best hole rank not equal to primary (or hole_lo for pocket pair) */
    let alt_rank = if m.is_pocket_pair || m.hole_hi == primary {
        m.hole_lo
    } else {
        m.hole_hi
    };
    feat[14] = (alt_rank as f32) * INV_12;

    /* 15: hole contribution indicator */
    feat[15] = count_hole_contribution(
        hole,
        [hole[0].rank as u32, hole[1].rank as u32],
        m.b_m1,
        m.b_suit_counts,
        m.board_st_win,
        m.comb_st_win,
        cat,
    );

    /* 16-21: board texture, highest/second board ranks & pocket pair flag */
    let max_b_suit = *m.b_suit_counts.iter().max().unwrap_or(&0);
    feat[16] = f32::from(max_b_suit) * 0.2;
    feat[17] = board_pair_level(m.b_m2, m.b_m3);
    feat[18] = (m.board_st_win as f32) * 0.2;
    feat[19] = (b_max as f32) * INV_12;
    feat[20] = (second_b_rank as f32) * INV_12;
    feat[21] = if m.is_pocket_pair { 1.0 } else { 0.0 };

    /* 22 & 25: flush draw / made-flush nutness & nut-flush blocker */
    let (has_fd, best_fl_nut, nut_blocker) = eval_flush_features(&m, is_turn);
    feat[22] = best_fl_nut;
    feat[25] = nut_blocker;

    /* 23: exact bitwise straight-draw outs / 8.0 on Turn, or straight rank/blocker on River */
    let (has_sd, feat23) = eval_straight_draw_feature(&m, cat, primary, is_turn);
    feat[23] = feat23;

    /* 24: overcards above board max / 2.0 */
    let overcards = u32::from(m.hole_hi > b_max) + u32::from(m.hole_lo > b_max);
    feat[24] = (overcards as f32) * 0.5;

    /* 26: made-hand hole nut dominance */
    feat[26] = eval_made_hand_dominance(&m, cat, primary);

    /* 27: Turn combo-draw / pair-upgrade signal, or River board texture anchor */
    feat[27] = if has_fd && has_sd {
        1.0
    } else if cat == CAT_ONE_PAIR && (has_fd || has_sd) {
        0.5
    } else if !is_turn {
        (summary.min_rank as f32) * INV_12
    } else if hole[0].suit == hole[1].suit {
        0.25
    } else {
        0.0
    };

    /* 28-29: highest paired rank on board & 3rd-highest distinct board rank */
    feat[28] = if m.b_m2 != 0 {
        (highest_bit_mask13(m.b_m2).max(0) as f32) * INV_12
    } else {
        0.0
    };
    feat[29] = (third_highest_bit_mask13(m.b_m1).max(0) as f32) * INV_12;

    /* 30-31: broadway counts (rank >= Ten = 8) on board and in hole */
    feat[30] = (m.b_bway as f32) * 0.2;
    let h_bway = u32::from(m.hole_hi >= 8) + u32::from(m.hole_lo >= 8);
    feat[31] = (h_bway as f32) * 0.5;

    /* 32-33: Ace / King presence on board (strongly governs Tier 1-3 OCHS) */
    feat[32] = if (m.b_m1 & (1u16 << 12)) != 0 {
        1.0
    } else {
        0.0
    };
    feat[33] = if (m.b_m1 & (1u16 << 11)) != 0 {
        1.0
    } else {
        0.0
    };

    /* 34: exact 3rd rank / kicker from packed evaluator score */
    let third_kicker = match cat {
        CAT_ONE_PAIR | CAT_FLUSH | CAT_HIGH_CARD => ((score >> 8) & 0xF) as u32,
        CAT_TWO_PAIR | CAT_THREE_OF_A_KIND => (score & 0xF) as u32,
        _ => 0,
    };
    feat[34] = (third_kicker.min(12) as f32) * INV_12;

    /* 35: overpair / high pocket / top-pair indicator */
    feat[35] = if m.is_pocket_pair && m.hole_hi > b_max {
        1.0
    } else if (m.is_pocket_pair && m.hole_hi > second_b_rank)
        || (!m.is_pocket_pair && (m.hole_hi == b_max || m.hole_lo == b_max))
    {
        0.5
    } else {
        0.0
    };

    feat
}

/** Public helper computing the 36-dim suit-isomorphic feature vector for `(hole, board)`. */
pub fn extract_postflop_features_for_board(hole: [Card; 2], board: &[Card]) -> [f32; EMD_FEAT_DIM] {
    let summary = compute_board_summary(board);
    let score = evaluate_7cards(&hole, board);
    extract_postflop_features(hole, board, score, summary)
}
