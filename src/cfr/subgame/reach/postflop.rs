use super::ReachContext;
use crate::{
    cfr::abstraction::detect_draws,
    game::{
        config::{
            ALL_IN, RAISE_HALF_POT, RAISE_OVERBET, RAISE_POT, ROUND_FLOP, ROUND_RIVER, ROUND_TURN,
        },
        holdem::{Card, Rank, evaluate_7cards},
    },
};

fn effective_category(cand: [Card; 2], street_board: &[Card], board_paired: bool) -> u64 {
    let score = evaluate_7cards(&cand, street_board);
    let cand_hits = cand[0].rank == cand[1].rank
        || street_board
            .iter()
            .any(|b| b.rank == cand[0].rank || b.rank == cand[1].rank);
    if board_paired && !cand_hits {
        0
    } else {
        score >> 32
    }
}

#[inline]
fn scaled_pair_raise_weight(base: f64, sizing: u8, bluff_mult: f64) -> f64 {
    if bluff_mult > 1.2 && sizing >= RAISE_HALF_POT {
        (base * bluff_mult.sqrt().clamp(1.0, 1.8)).min(0.85)
    } else {
        base
    }
}

#[inline]
fn scaled_air_raise_weight(base: f64, sizing: u8, ctx: &ReachContext) -> f64 {
    let sizing_mult = if sizing >= RAISE_HALF_POT {
        match ctx.overbet_value_rate {
            Some(vr) if vr >= 0.75 => 0.35,
            Some(vr) if vr <= 0.35 => 1.55,
            _ => 1.0,
        }
    } else if ctx.small_bet_bluff_rate.is_some_and(|br| br >= 0.45) {
        1.55
    } else {
        1.0
    };
    (base * ctx.bluff_mult * sizing_mult).min(0.55)
}

#[inline]
fn scaled_value_raise_weight(sizing: u8, ctx: &ReachContext) -> f64 {
    if sizing >= RAISE_HALF_POT && ctx.overbet_value_rate.is_some_and(|vr| vr >= 0.75) {
        1.20
    } else {
        1.0
    }
}

#[inline]
fn apply_active_bet_ratio_refinement(
    weight: f64,
    cat: u64,
    discrete_sizing: u8,
    is_active_street: bool,
    ctx: &ReachContext,
) -> f64 {
    let Some(ratio) = ctx.facing_bet_pot_ratio else {
        return weight;
    };
    if !is_active_street {
        return weight;
    }
    if ratio >= 1.45 {
        if cat >= 2 {
            (weight * 1.12).min(1.35)
        } else if cat == 1 && discrete_sizing != ALL_IN {
            weight * 0.72
        } else {
            weight
        }
    } else if ratio <= 0.35 && cat == 1 {
        (weight * 1.15).min(0.95)
    } else {
        weight
    }
}

/** 2. Flop Bayesian Likelihood Update (active on Flop once opponent acts, and on Turn/River) */
pub(super) fn flop_likelihood(
    cand: [Card; 2],
    board: &[Card],
    round: u8,
    ctx: &ReachContext,
) -> f64 {
    if board.len() < 3 || (round < ROUND_TURN && !ctx.has_flop_actions) {
        return 1.0;
    }
    let flop_board = &board[..3];
    let f_cat = effective_category(cand, flop_board, ctx.flop_board_paired);
    let (fd, sd) = detect_draws(&cand, flop_board);

    if ctx.opp_raised_flop {
        /* Bet-size aware Flop likelihood: larger sizing polarizes range toward 2P+ and combo draws */
        let w = if f_cat >= 2 {
            scaled_value_raise_weight(ctx.max_opp_raise_flop, ctx) /* Two pair+ */
        } else if f_cat == 1 {
            let base = match ctx.max_opp_raise_flop {
                ALL_IN => 0.25,
                RAISE_POT | RAISE_OVERBET => 0.38,
                RAISE_HALF_POT => 0.55,
                _ => 0.85,
            };
            scaled_pair_raise_weight(base, ctx.max_opp_raise_flop, ctx.bluff_mult)
        } else if fd && sd {
            0.95 /* Combo draw */
        } else if fd || sd {
            match ctx.max_opp_raise_flop {
                ALL_IN => 0.40,
                RAISE_POT | RAISE_OVERBET => 0.52,
                RAISE_HALF_POT => 0.65,
                _ => 0.75,
            }
        } else {
            let base = match ctx.max_opp_raise_flop {
                ALL_IN => 0.03,
                RAISE_POT | RAISE_OVERBET => 0.045,
                RAISE_HALF_POT => 0.06,
                _ => 0.08,
            };
            scaled_air_raise_weight(base, ctx.max_opp_raise_flop, ctx)
        };
        apply_active_bet_ratio_refinement(
            w,
            f_cat,
            ctx.max_opp_raise_flop,
            round == ROUND_FLOP,
            ctx,
        )
    } else if ctx.opp_called_flop {
        /* Opponent check-called on flop: mostly draws, middle pairs, floaters */
        if f_cat >= 3 {
            0.45 /* Sets/Straights/Flushes slowplaying */
        } else if f_cat >= 1 {
            0.95 /* One pair */
        } else if fd || sd {
            0.85 /* Flush/straight draws calling */
        } else {
            0.15 /* Floater air */
        }
    } else if f_cat >= 2 {
        0.30 /* Less likely to check monster */
    } else if f_cat == 1 {
        0.80 /* Marginal made hand */
    } else {
        0.70 /* Air checking */
    }
}

/** 3. Turn Bayesian Likelihood Update (active on Turn once opponent acts, and on River) */
pub(super) fn turn_likelihood(
    cand: [Card; 2],
    board: &[Card],
    round: u8,
    ctx: &ReachContext,
) -> f64 {
    if board.len() < 4 || (round < ROUND_RIVER && !ctx.has_turn_actions) {
        return 1.0;
    }
    let turn_board = &board[..4];
    let t_cat = effective_category(cand, turn_board, ctx.turn_board_paired);
    let (fd, sd) = detect_draws(&cand, turn_board);

    if ctx.opp_raised_turn {
        /* Bet-size aware Turn barrel likelihood */
        let w = if t_cat >= 2 {
            scaled_value_raise_weight(ctx.max_opp_raise_turn, ctx)
        } else if t_cat == 1 {
            let base = match ctx.max_opp_raise_turn {
                ALL_IN => 0.15,
                RAISE_POT | RAISE_OVERBET => 0.28,
                RAISE_HALF_POT => 0.45,
                _ => 0.70,
            };
            scaled_pair_raise_weight(base, ctx.max_opp_raise_turn, ctx.bluff_mult)
        } else if fd || sd {
            match ctx.max_opp_raise_turn {
                ALL_IN => 0.30,
                RAISE_POT | RAISE_OVERBET => 0.42,
                RAISE_HALF_POT => 0.55,
                _ => 0.65,
            }
        } else {
            let base = match ctx.max_opp_raise_turn {
                ALL_IN => 0.02,
                RAISE_POT | RAISE_OVERBET => 0.03,
                RAISE_HALF_POT => 0.04,
                _ => 0.05,
            };
            scaled_air_raise_weight(base, ctx.max_opp_raise_turn, ctx)
        };
        apply_active_bet_ratio_refinement(
            w,
            t_cat,
            ctx.max_opp_raise_turn,
            round == ROUND_TURN,
            ctx,
        )
    } else if ctx.opp_called_turn {
        if t_cat >= 2 {
            if ctx.monotone_suit.is_some() && t_cat >= 5 {
                1.15 /* Made flush on 3-flush turn often flat-calls in position to trap! */
            } else {
                0.80
            }
        } else if t_cat == 1 {
            0.95
        } else if fd || sd {
            0.75
        } else {
            0.08
        }
    } else if t_cat >= 2 {
        0.25
    } else {
        0.75
    }
}

/** 3b. River Bayesian Likelihood Update (active when facing a River bet/raise) */
pub(super) fn river_likelihood(
    cand: [Card; 2],
    board: &[Card],
    round: u8,
    ctx: &ReachContext,
) -> f64 {
    if round < ROUND_RIVER || board.len() < 5 || !ctx.opp_raised_river {
        return 1.0;
    }
    let r_cat = effective_category(cand, &board[..5], ctx.river_board_paired);
    let w = if r_cat >= 2 {
        scaled_value_raise_weight(ctx.max_opp_raise_river, ctx)
    } else if r_cat == 1 {
        let base = match ctx.max_opp_raise_river {
            ALL_IN => 0.12,
            RAISE_POT | RAISE_OVERBET => 0.20,
            RAISE_HALF_POT => 0.30,
            _ => 0.60,
        };
        scaled_pair_raise_weight(base, ctx.max_opp_raise_river, ctx.bluff_mult)
    } else {
        let base = match ctx.max_opp_raise_river {
            ALL_IN => 0.03,
            RAISE_POT | RAISE_OVERBET => 0.045,
            RAISE_HALF_POT => 0.06,
            _ => 0.08,
        };
        scaled_air_raise_weight(base, ctx.max_opp_raise_river, ctx)
    };
    apply_active_bet_ratio_refinement(w, r_cat, ctx.max_opp_raise_river, true, ctx)
}

/** 4. Monotone Texture Blocker Adjustment */
pub(super) fn monotone_texture_multiplier(cand: [Card; 2], ctx: &ReachContext) -> f64 {
    let Some(mono_suit) = ctx.monotone_suit else {
        return 1.0;
    };
    let c0_mono = cand[0].suit == mono_suit;
    let c1_mono = cand[1].suit == mono_suit;
    let opp_aggressive = ctx.opp_raised_flop || ctx.opp_raised_turn || ctx.opp_raised_river;

    if opp_aggressive {
        if c0_mono && c1_mono {
            1.45 /* Made flush raising */
        } else if c0_mono || c1_mono {
            let mono_card = if c0_mono { cand[0] } else { cand[1] };
            if mono_card.rank == Rank::Ace {
                1.35 /* Nut flush draw / blocker */
            } else if mono_card.rank == Rank::King {
                1.20 /* 2nd nut flush draw */
            } else {
                1.05
            }
        } else {
            /* No flush card and aggressive on monotone board: less likely unless set */
            0.70
        }
    } else if ctx.opp_called_flop || ctx.opp_called_turn {
        if c0_mono || c1_mono {
            1.25 /* Calling with flush draw */
        } else {
            0.80 /* Calling without flush draw */
        }
    } else {
        1.00
    }
}
