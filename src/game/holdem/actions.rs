/*! Action constants and shared Hold'em betting rules (legal actions, sizing, round completion). */
pub use crate::game::config::{
    ALL_IN, BIG_BLIND_F64, CALL_CHECK, DEFAULT_SUBGAME_ITERATIONS, FOLD, HOLDEM_NUM_ACTIONS,
    MAX_ROUND_ACTIONS, NUM_CARDS_DECK, NUM_COMMUNITY_CARDS, NUM_EQUITY_BUCKETS, NUM_HOLE_CARDS,
    NUM_PLAYERS, NUM_PREFLOP_BUCKETS, NUM_RANKS, NUM_ROUNDS, NUM_SUITS, PREFLOP_OPEN_HALF_TOTAL,
    PREFLOP_OPEN_MIN_TOTAL, PREFLOP_OPEN_THIRD_TOTAL, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET,
    RAISE_POT, RAISE_THIRD_POT,
};
use crate::game::config::{
    BIG_BLIND, MAX_RAISES_PER_ROUND, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN,
};

/** Input state for [`fill_legal_actions_buf_with_contribs`]. */
#[derive(Debug, Clone, Copy)]
pub struct LegalActionsQuery {
    pub contributions: [i32; 2],
    pub current_player: usize,
    pub round: u8,
    pub raises_this_round: u8,
    pub stack_cap: i32,
    pub is_wet_flop: bool,
}

/**
 * Populates `out_acts` and matching new player contributions `out_contribs` (with `-1` for `FOLD`),
 * applying street-aware smart filters and monotonically deduplicating clamped raises.
 */
#[inline(always)]
pub fn fill_legal_actions_buf_with_contribs(
    q: &LegalActionsQuery,
    out_acts: &mut [u8; HOLDEM_NUM_ACTIONS],
    out_contribs: &mut [i32; HOLDEM_NUM_ACTIONS],
) -> usize {
    let opp = 1 - q.current_player;
    let my_contrib = q.contributions[q.current_player];
    let diff = q.contributions[opp] - my_contrib;
    let call_contrib = (my_contrib + diff.max(0)).min(q.stack_cap);

    if my_contrib >= q.stack_cap || q.contributions[opp] >= q.stack_cap {
        return if diff > 0 {
            out_acts[0] = FOLD;
            out_contribs[0] = -1;
            out_acts[1] = CALL_CHECK;
            out_contribs[1] = call_contrib;
            2
        } else {
            out_acts[0] = CALL_CHECK;
            out_contribs[0] = call_contrib;
            1
        };
    }

    let mut len = 0usize;
    if diff > 0 {
        out_acts[len] = FOLD;
        out_contribs[len] = -1;
        len += 1;
    }
    out_acts[len] = CALL_CHECK;
    out_contribs[len] = call_contrib;
    len += 1;

    if q.raises_this_round >= MAX_RAISES_PER_ROUND {
        if call_contrib < q.stack_cap {
            out_acts[len] = ALL_IN;
            out_contribs[len] = q.stack_cap;
            len += 1;
        }
        return len;
    }

    let pot = (q.contributions[0] + q.contributions[1]).max(1);
    let rem_stack = (q.stack_cap - my_contrib).max(0);
    let call_need = diff.max(0);
    let rem_after_call = (rem_stack - call_need).max(0);
    let pot_after_call = pot + call_need;
    let allow_allin = if q.round == ROUND_PREFLOP {
        q.stack_cap <= BIG_BLIND * 25
            || q.raises_this_round >= 2
            || rem_after_call <= pot_after_call * 4
    } else {
        rem_after_call <= pot_after_call * 3
    };

    let candidates: [u8; 5] = [
        RAISE_MIN,
        RAISE_THIRD_POT,
        RAISE_HALF_POT,
        RAISE_POT,
        RAISE_OVERBET,
    ];
    let mut prev_contrib = call_contrib;
    let mut hit_stack_cap = false;

    for &act in &candidates {
        if act == RAISE_POT && (q.round < ROUND_FLOP || q.raises_this_round > 1) {
            continue;
        }
        if act == RAISE_OVERBET && (q.round < ROUND_TURN || q.raises_this_round > 0) {
            continue;
        }
        if q.round == ROUND_PREFLOP && act >= RAISE_POT {
            continue;
        }
        let (c, _) = compute_action_contribution(
            act,
            q.contributions,
            q.current_player,
            q.round,
            q.raises_this_round,
            q.stack_cap,
            q.is_wet_flop,
        );
        if c >= q.stack_cap {
            hit_stack_cap = true;
            break;
        }
        if c > prev_contrib {
            out_acts[len] = act;
            out_contribs[len] = c;
            len += 1;
            prev_contrib = c;
        }
    }

    if (allow_allin || hit_stack_cap) && call_contrib < q.stack_cap {
        out_acts[len] = ALL_IN;
        out_contribs[len] = q.stack_cap;
        len += 1;
    }
    len
}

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
    let mut contribs = [0i32; HOLDEM_NUM_ACTIONS];
    fill_legal_actions_buf_with_contribs(
        &LegalActionsQuery {
            contributions,
            current_player,
            round,
            raises_this_round,
            stack_cap,
            is_wet_flop: false,
        },
        out,
        &mut contribs,
    )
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
            (RAISE_HALF_POT | RAISE_POT | RAISE_OVERBET, 0) => {
                PREFLOP_OPEN_HALF_TOTAL.max(legal_min_total)
            }
            (RAISE_MIN, 1) => (opp_contrib * 3).max(legal_min_total),
            (RAISE_THIRD_POT, 1) => (opp_contrib * 7 / 2).max(legal_min_total),
            (RAISE_HALF_POT | RAISE_POT | RAISE_OVERBET, 1) => {
                (opp_contrib * 17 / 4).max(legal_min_total)
            }
            (RAISE_MIN, _) => (opp_contrib * 21 / 10).max(legal_min_total),
            (RAISE_THIRD_POT, _) => (opp_contrib * 12 / 5).max(legal_min_total),
            (RAISE_HALF_POT | RAISE_POT | RAISE_OVERBET, _) => {
                (opp_contrib * 14 / 5).max(legal_min_total)
            }
            _ => legal_min_total,
        };
        return (target_total.min(stack_cap), true);
    }

    let raise_amt = match action {
        RAISE_MIN => (pot_with_call / 3).max(legal_min_inc),
        RAISE_THIRD_POT => {
            if round >= ROUND_TURN {
                (pot_with_call * 11 / 20).max(legal_min_inc)
            } else {
                (pot_with_call / 2).max(legal_min_inc)
            }
        }
        RAISE_HALF_POT => (pot_with_call * 3 / 4).max(legal_min_inc),
        RAISE_POT => {
            if round == ROUND_FLOP && is_wet_flop {
                (pot_with_call * 11 / 10).max(legal_min_inc)
            } else {
                pot_with_call.max(legal_min_inc)
            }
        }
        RAISE_OVERBET => {
            if round == ROUND_RIVER {
                (pot_with_call * 3 / 2).max(legal_min_inc)
            } else {
                (pot_with_call * 27 / 20).max(legal_min_inc)
            }
        }
        _ => legal_min_inc,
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
