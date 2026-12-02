/*! Action constants and shared Hold'em betting rules (legal actions, sizing, round completion). */
pub use crate::game::config::{
    ALL_IN, BIG_BLIND_F64, CALL_CHECK, DEFAULT_SUBGAME_ITERATIONS, FOLD, HOLDEM_NUM_ACTIONS,
    MAX_ROUND_ACTIONS, NUM_CARDS_DECK, NUM_COMMUNITY_CARDS, NUM_EQUITY_BUCKETS, NUM_HOLE_CARDS,
    NUM_PLAYERS, NUM_PREFLOP_BUCKETS, NUM_RANKS, NUM_ROUNDS, NUM_SUITS, PREFLOP_OPEN_HALF_TOTAL,
    PREFLOP_OPEN_MIN_TOTAL, PREFLOP_OPEN_THIRD_TOTAL, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT,
};
use crate::game::config::{
    BIG_BLIND, MAX_RAISES_PER_ROUND, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN,
};

/** Populates `out` with the legal action codes for the given betting state and returns count. */
#[inline(always)]
pub fn fill_legal_actions_buf(
    contributions: [i32; 2],
    current_player: usize,
    round: u8,
    raises_this_round: u8,
    stack_cap: i32,
    out: &mut [u8; HOLDEM_NUM_ACTIONS],
) -> usize {
    let opp = 1 - current_player;
    let my_contrib = contributions[current_player];
    let diff = contributions[opp] - my_contrib;
    let raise_capped = raises_this_round >= MAX_RAISES_PER_ROUND;
    let pot = (contributions[0] + contributions[1]).max(1);
    let rem_stack = (stack_cap - my_contrib).max(0);
    let call_need = diff.max(0);
    let rem_after_call = (rem_stack - call_need).max(0);
    let pot_after_call = pot + call_need;
    let allow_allin = if round == ROUND_PREFLOP {
        stack_cap <= BIG_BLIND * 25
            || raises_this_round >= 2
            || rem_after_call <= pot_after_call * 4
    } else {
        rem_after_call <= pot_after_call * 3
    };

    if my_contrib >= stack_cap || contributions[opp] >= stack_cap {
        if diff > 0 {
            out[0] = FOLD;
            out[1] = CALL_CHECK;
            2
        } else {
            out[0] = CALL_CHECK;
            1
        }
    } else if raise_capped {
        if diff > 0 {
            out[0] = FOLD;
            out[1] = CALL_CHECK;
            out[2] = ALL_IN;
            3
        } else {
            out[0] = CALL_CHECK;
            out[1] = ALL_IN;
            2
        }
    } else if diff > 0 {
        out[0] = FOLD;
        out[1] = CALL_CHECK;
        out[2] = RAISE_MIN;
        out[3] = RAISE_THIRD_POT;
        out[4] = RAISE_HALF_POT;
        if allow_allin {
            out[5] = ALL_IN;
            HOLDEM_NUM_ACTIONS
        } else {
            HOLDEM_NUM_ACTIONS - 1
        }
    } else {
        out[0] = CALL_CHECK;
        out[1] = RAISE_MIN;
        out[2] = RAISE_THIRD_POT;
        out[3] = RAISE_HALF_POT;
        if allow_allin {
            out[4] = ALL_IN;
            5
        } else {
            4
        }
    }
}

/** Computes `(new_my_contribution, incremented_raise)` for `CALL_CHECK..=ALL_IN`. */
#[inline(always)]
pub fn compute_action_contribution(
    action: u8,
    contributions: [i32; 2],
    current_player: usize,
    round: u8,
    raises_this_round: u8,
    stack_cap: i32,
    is_wet_flop: bool,
) -> (i32, bool) {
    let opp = 1 - current_player;
    let opp_contrib = contributions[opp];
    let my_contrib = contributions[current_player];
    let diff = (opp_contrib - my_contrib).max(0);
    let pot = contributions[0] + contributions[1];
    let pot_with_call = pot + diff;
    let legal_min_inc = diff.max(BIG_BLIND);
    let legal_min_total = opp_contrib + legal_min_inc;

    if action == CALL_CHECK {
        return ((my_contrib + diff).min(stack_cap), false);
    }
    if action == ALL_IN {
        return (stack_cap, true);
    }

    if round == ROUND_PREFLOP {
        let target_total = match (action, raises_this_round) {
            (RAISE_MIN, 0) => PREFLOP_OPEN_MIN_TOTAL.max(legal_min_total),
            (RAISE_THIRD_POT, 0) => PREFLOP_OPEN_THIRD_TOTAL.max(legal_min_total),
            (RAISE_HALF_POT, 0) => PREFLOP_OPEN_HALF_TOTAL.max(legal_min_total),
            (RAISE_MIN, 1) => (opp_contrib * 3).max(legal_min_total),
            (RAISE_THIRD_POT, 1) => (opp_contrib * 7 / 2).max(legal_min_total),
            (RAISE_HALF_POT, 1) => (opp_contrib * 17 / 4).max(legal_min_total),
            (RAISE_MIN, _) => (opp_contrib * 21 / 10).max(legal_min_total),
            (RAISE_THIRD_POT, _) => (opp_contrib * 12 / 5).max(legal_min_total),
            (RAISE_HALF_POT, _) => (opp_contrib * 14 / 5).max(legal_min_total),
            _ => unreachable!(),
        };
        return (target_total.min(stack_cap), true);
    }

    let raise_amt = match action {
        RAISE_MIN => (pot_with_call / 3).max(legal_min_inc),
        RAISE_THIRD_POT => {
            if round == ROUND_FLOP && !is_wet_flop {
                (pot_with_call * 2 / 3).max(legal_min_inc)
            } else {
                (pot_with_call * 3 / 4).max(legal_min_inc)
            }
        }
        RAISE_HALF_POT => {
            if round == ROUND_RIVER {
                (pot_with_call * 3 / 2).max(legal_min_inc)
            } else if round == ROUND_TURN {
                (pot_with_call * 27 / 20).max(legal_min_inc)
            } else if round == ROUND_FLOP && is_wet_flop {
                (pot_with_call * 11 / 10).max(legal_min_inc)
            } else {
                pot_with_call.max(legal_min_inc)
            }
        }
        _ => unreachable!(),
    };
    ((my_contrib + diff + raise_amt).min(stack_cap), true)
}

/** Returns true when a street's action sequence has reached a check-check or bet-call closure. */
#[inline(always)]
pub fn is_betting_round_over(actions: &[u8]) -> bool {
    let n = actions.len();
    n >= 2 && {
        let last = actions[n - 1];
        let prev = actions[n - 2];
        last == CALL_CHECK && (prev == CALL_CHECK || prev >= RAISE_MIN)
    }
}
