/*! Compact 6-Max Preflop Game Tree and Zero-Sum EQR Leaf Evaluator. */

use super::equity::{Equity169Table, hand_playability_bonus};
use super::{
    PF6_ALL_IN, PF6_CALL, PF6_FOLD, PF6_NUM_ACTIONS, PF6_NUM_SEATS, PF6_RAISE, Preflop6MaxLine,
    postflop_order,
};
use crate::game::{
    config::{BIG_BLIND, BIG_BLIND_F64, SMALL_BLIND},
    holdem::{Card, evaluate_7cards},
};

/** Pre-built decision node in the 6-max preflop tree. */
#[derive(Debug, Clone, Copy)]
pub struct DecisionNode {
    pub seat: u8,
    pub num_actions: u8,
    pub actions: [u8; PF6_NUM_ACTIONS],
    /** Non-negative values index `nodes`; negative values encode leaf `-(val + 1)`. */
    pub children: [i32; PF6_NUM_ACTIONS],
    pub hash_base: u64,
    pub line: Preflop6MaxLine,
}

/** Pre-built terminal leaf (fold win, all-in showdown, or postflop EQR entry). */
#[derive(Debug, Clone, Copy)]
pub struct TerminalLeaf {
    pub active_mask: u8,
    pub fold_winner: u8,
    pub num_active: u8,
    pub active_seats: [u8; PF6_NUM_SEATS],
    pub contribs: [i32; PF6_NUM_SEATS],
    pub pot: i32,
    pub rem_eff: i32,
    pub spr: f32,
    pub spr_factor: f32,
    pub pos_norm: [f32; PF6_NUM_SEATS],
    pub last_raiser: u8,
}

/** Pre-built explicit 6-max preflop game tree for one stack depth. */
#[derive(Debug, Clone)]
pub struct Preflop6MaxTree {
    pub stack_bb: u16,
    pub stack_chips: i32,
    pub nodes: Vec<DecisionNode>,
    pub leaves: Vec<TerminalLeaf>,
}

#[derive(Clone, Copy)]
struct BuildState {
    contribs: [i32; PF6_NUM_SEATS],
    folded_mask: u8,
    allin_mask: u8,
    needs_action_mask: u8,
    current_bet: i32,
    to_act: u8,
    last_raiser: u8,
    line: Preflop6MaxLine,
}

fn next_seat_needing_action(from: u8, needs_mask: u8) -> Option<u8> {
    for offset in 1..=PF6_NUM_SEATS as u8 {
        let s = (from + offset) % PF6_NUM_SEATS as u8;
        if (needs_mask & (1u8 << s)) != 0 {
            return Some(s);
        }
    }
    None
}

fn make_leaf(st: &BuildState, stack_chips: i32, fold_winner: u8) -> TerminalLeaf {
    let active_mask = (!st.folded_mask) & 0b11_1111;
    let pot: i32 = st.contribs.iter().sum();

    let mut active_seats = [0u8; PF6_NUM_SEATS];
    let mut num_active = 0usize;
    let mut rem_eff = stack_chips;

    for seat in 0..PF6_NUM_SEATS as u8 {
        if (active_mask & (1u8 << seat)) != 0 {
            active_seats[num_active] = seat;
            num_active += 1;
            let rem = (stack_chips - st.contribs[seat as usize]).max(0);
            if rem < rem_eff {
                rem_eff = rem;
            }
        }
    }

    if fold_winner < PF6_NUM_SEATS as u8 || num_active <= 1 {
        return TerminalLeaf {
            active_mask,
            fold_winner,
            num_active: num_active as u8,
            active_seats,
            contribs: st.contribs,
            pot,
            rem_eff: 0,
            spr: 0.0,
            spr_factor: 0.0,
            pos_norm: [0.0; PF6_NUM_SEATS],
            last_raiser: st.last_raiser,
        };
    }

    let active_non_allin = active_mask & !st.allin_mask;
    if active_non_allin.count_ones() <= 1 {
        rem_eff = 0;
    }

    let mut ordered = active_seats;
    ordered[..num_active].sort_unstable_by_key(|&s| postflop_order(s));

    let mut pos_norm = [0.0f32; PF6_NUM_SEATS];
    if num_active == 2 {
        pos_norm[ordered[0] as usize] = -1.0;
        pos_norm[ordered[1] as usize] = 1.0;
    } else {
        for (rank_idx, &seat) in ordered[..num_active].iter().enumerate() {
            if rank_idx == 0 {
                pos_norm[seat as usize] = -1.0;
            } else if rank_idx + 1 == num_active {
                pos_norm[seat as usize] = 1.0;
            } else if num_active == 3 {
                pos_norm[seat as usize] = -0.25;
            } else {
                let frac = rank_idx as f32 / (num_active - 1) as f32;
                pos_norm[seat as usize] = (frac * 2.0 - 1.0) - 0.15;
            }
        }
    }

    let spr = if pot > 0 {
        rem_eff as f32 / pot as f32
    } else {
        0.0
    };
    let spr_factor = if rem_eff == 0 {
        0.0
    } else {
        (spr / (spr + 2.5)).clamp(0.0, 1.0)
    };

    TerminalLeaf {
        active_mask,
        fold_winner: u8::MAX,
        num_active: num_active as u8,
        active_seats,
        contribs: st.contribs,
        pot,
        rem_eff,
        spr,
        spr_factor,
        pos_norm,
        last_raiser: st.last_raiser,
    }
}

fn compute_raise_target(st: &BuildState, raise_level: u8, callers: u8, stack_chips: i32) -> i32 {
    let seat = st.to_act;
    let target = if raise_level == 0 {
        if callers == 0 {
            if seat == 4 {
                3 * BIG_BLIND
            } else {
                (BIG_BLIND * 23) / 10
            }
        } else {
            BIG_BLIND * (3 + i32::from(callers)) + if seat >= 4 { SMALL_BLIND } else { 0 }
        }
    } else if raise_level == 1 {
        let last_r = st.line.last_raiser().unwrap_or(0);
        let is_oop = postflop_order(seat) < postflop_order(last_r);
        let mult = if is_oop { 3.8 } else { 3.0 } + f64::from(callers);
        (f64::from(st.current_bet) * mult).round() as i32
    } else {
        let last_r = st.line.last_raiser().unwrap_or(0);
        let is_oop = postflop_order(seat) < postflop_order(last_r);
        let mult = if is_oop { 2.5 } else { 2.25 };
        (f64::from(st.current_bet) * mult).round() as i32
    };
    target.min(stack_chips)
}

fn legal_actions_for_state(
    st: &BuildState,
    stack_bb: u16,
    stack_chips: i32,
) -> ([u8; PF6_NUM_ACTIONS], [i32; PF6_NUM_ACTIONS], usize) {
    let seat = st.to_act;
    let seat_idx = seat as usize;
    let to_call = (st.current_bet - st.contribs[seat_idx]).max(0);
    let rem = (stack_chips - st.contribs[seat_idx]).max(0);
    let raise_level = st.line.raise_level();
    let callers = st.line.callers_since_last_raise();
    let already_invested =
        st.contribs[seat_idx] > BIG_BLIND || (seat < 4 && st.contribs[seat_idx] > 0);

    let mut actions = [0u8; PF6_NUM_ACTIONS];
    let mut targets = [0i32; PF6_NUM_ACTIONS];
    let mut n = 0usize;

    if to_call > 0 {
        actions[n] = PF6_FOLD;
        n += 1;
    }

    let allow_call = if to_call == 0 || to_call >= rem {
        true
    } else if raise_level == 0 {
        /* Standard 6-max GTO tree: open-limp only from SB (no prior limpers). */
        seat == 4 && callers == 0
    } else if raise_level == 1 {
        callers < 2
    } else if raise_level == 2 {
        already_invested
    } else {
        already_invested || st.current_bet >= stack_chips
    };

    if allow_call {
        actions[n] = PF6_CALL;
        n += 1;
    }

    let mut raise_collapsed = false;
    if rem > to_call && st.current_bet < stack_chips && raise_level < 3 && st.line.len() < 5 {
        let allow_raise_branch = if raise_level == 2 {
            already_invested || callers == 0
        } else {
            true
        };
        if allow_raise_branch {
            let raise_to = compute_raise_target(st, raise_level, callers, stack_chips);
            if raise_to * 100 >= stack_chips * 52 || raise_to <= st.current_bet {
                raise_collapsed = true;
            } else {
                actions[n] = PF6_RAISE;
                targets[n] = raise_to;
                n += 1;
            }
        }
    }

    if rem > to_call && st.current_bet < stack_chips && st.line.len() < 5 {
        let allow_jam = (raise_level == 0 && stack_bb <= 22)
            || (raise_level == 1 && (stack_bb <= 45 || raise_collapsed))
            || (raise_level >= 2
                && (already_invested || (callers == 0 && (raise_collapsed || stack_bb <= 35))));
        if allow_jam {
            actions[n] = PF6_ALL_IN;
            targets[n] = stack_chips;
            n += 1;
        }
    }

    if n == 0 {
        actions[0] = if to_call > 0 { PF6_FOLD } else { PF6_CALL };
        n = 1;
    }

    (actions, targets, n)
}

fn build_recursive(st: BuildState, tree: &mut Preflop6MaxTree) -> i32 {
    let survivors = (!st.folded_mask) & 0b11_1111;
    if survivors.count_ones() <= 1 {
        let winner = survivors.trailing_zeros() as u8;
        let leaf_idx = tree.leaves.len() as i32;
        tree.leaves.push(make_leaf(&st, tree.stack_chips, winner));
        return -(leaf_idx + 1);
    }

    let non_allin_survivors = survivors & !st.allin_mask;
    let allin_settled = non_allin_survivors.count_ones() <= 1
        && (0..PF6_NUM_SEATS as u8).all(|s| {
            let bit = 1u8 << s;
            (non_allin_survivors & bit) == 0 || st.contribs[s as usize] >= st.current_bet
        });
    if st.needs_action_mask == 0 || allin_settled {
        let leaf_idx = tree.leaves.len() as i32;
        tree.leaves.push(make_leaf(&st, tree.stack_chips, u8::MAX));
        return -(leaf_idx + 1);
    }

    let seat = st.to_act;
    let seat_idx = seat as usize;
    let seat_bit = 1u8 << seat;
    let (actions, targets, num_actions) =
        legal_actions_for_state(&st, tree.stack_bb, tree.stack_chips);
    let node_idx = tree.nodes.len();
    tree.nodes.push(DecisionNode {
        seat,
        num_actions: num_actions as u8,
        actions,
        children: [0; PF6_NUM_ACTIONS],
        hash_base: st.line.hash_base(tree.stack_bb, seat),
        line: st.line,
    });

    for a_idx in 0..num_actions {
        let act = actions[a_idx];
        let mut child_st = st;
        let to_call = (child_st.current_bet - child_st.contribs[seat_idx]).max(0);
        match act {
            PF6_FOLD => {
                child_st.folded_mask |= seat_bit;
                child_st.needs_action_mask &= !seat_bit;
            }
            PF6_CALL => {
                let target = (child_st.contribs[seat_idx] + to_call).min(tree.stack_chips);
                child_st.contribs[seat_idx] = target;
                if target >= tree.stack_chips {
                    child_st.allin_mask |= seat_bit;
                }
                child_st.needs_action_mask &= !seat_bit;
                if to_call > 0 {
                    child_st.line.push(seat, PF6_CALL);
                }
            }
            PF6_RAISE | PF6_ALL_IN => {
                let raise_to = targets[a_idx].min(tree.stack_chips);
                child_st.contribs[seat_idx] = raise_to;
                if raise_to > child_st.current_bet {
                    child_st.current_bet = raise_to;
                    child_st.last_raiser = seat;
                }
                if raise_to >= tree.stack_chips {
                    child_st.allin_mask |= seat_bit;
                }
                child_st.line.push(seat, act);
                let mut reopen = (!child_st.folded_mask) & (!child_st.allin_mask) & 0b11_1111;
                reopen &= !seat_bit;
                child_st.needs_action_mask = reopen;
            }
            _ => {
                child_st.needs_action_mask &= !seat_bit;
            }
        }

        let surv_next = (!child_st.folded_mask) & 0b11_1111;
        let non_ai_next = surv_next & !child_st.allin_mask;
        let settled_next = non_ai_next.count_ones() <= 1
            && (0..PF6_NUM_SEATS as u8).all(|s| {
                let b = 1u8 << s;
                (non_ai_next & b) == 0 || child_st.contribs[s as usize] >= child_st.current_bet
            });
        let child_ptr = if surv_next.count_ones() <= 1 {
            let winner = surv_next.trailing_zeros() as u8;
            let leaf_idx = tree.leaves.len() as i32;
            tree.leaves
                .push(make_leaf(&child_st, tree.stack_chips, winner));
            -(leaf_idx + 1)
        } else if child_st.needs_action_mask == 0 || settled_next {
            let leaf_idx = tree.leaves.len() as i32;
            tree.leaves
                .push(make_leaf(&child_st, tree.stack_chips, u8::MAX));
            -(leaf_idx + 1)
        } else if let Some(next_s) = next_seat_needing_action(seat, child_st.needs_action_mask) {
            child_st.to_act = next_s;
            build_recursive(child_st, tree)
        } else {
            let leaf_idx = tree.leaves.len() as i32;
            tree.leaves
                .push(make_leaf(&child_st, tree.stack_chips, u8::MAX));
            -(leaf_idx + 1)
        };
        tree.nodes[node_idx].children[a_idx] = child_ptr;
    }

    node_idx as i32
}

/** Builds the explicit 6-max preflop tree for `stack_bb` big blinds. */
pub fn build_preflop_6max_tree(stack_bb: u16) -> Preflop6MaxTree {
    let stack_chips = i32::from(stack_bb.max(2)) * BIG_BLIND;
    let sb = SMALL_BLIND.min(stack_chips);
    let bb = BIG_BLIND.min(stack_chips);
    let mut allin_mask = 0u8;
    if sb >= stack_chips {
        allin_mask |= 1u8 << 4;
    }
    if bb >= stack_chips {
        allin_mask |= 1u8 << 5;
    }
    let init_state = BuildState {
        contribs: [0, 0, 0, 0, sb, bb],
        folded_mask: 0,
        allin_mask,
        needs_action_mask: 0b11_1111 & !allin_mask,
        current_bet: bb,
        to_act: 0,
        last_raiser: u8::MAX,
        line: Preflop6MaxLine::new(),
    };
    let mut tree = Preflop6MaxTree {
        stack_bb,
        stack_chips,
        nodes: Vec::with_capacity(2048),
        leaves: Vec::with_capacity(4096),
    };
    let _ = build_recursive(init_state, &mut tree);
    tree
}

#[inline]
fn compute_eqr(
    seat: u8,
    hand_169: usize,
    pos_norm: f32,
    last_raiser: u8,
    spr: f32,
    spr_factor: f32,
    num_active: usize,
) -> f32 {
    let is_ip = pos_norm > 0.0;
    let play_bonus = hand_playability_bonus(hand_169, is_ip, spr, num_active);
    let init_bonus = if last_raiser >= PF6_NUM_SEATS as u8 {
        0.0
    } else if seat == last_raiser {
        0.085
    } else {
        -0.045
    };
    (1.0 + (0.140 * pos_norm + play_bonus + init_bonus) * spr_factor).clamp(0.42, 1.45)
}

/**
 * Evaluates a terminal leaf payoff for `player` in big blinds (`chips / BIG_BLIND`).
 * Strictly zero-sum across all 6 players for fold wins, 2-way leaves, and multiway leaves.
 */
pub fn evaluate_leaf_payoff(
    leaf: &TerminalLeaf,
    player: usize,
    hand_ids: &[u8; PF6_NUM_SEATS],
    holes: &[[Card; 2]; PF6_NUM_SEATS],
    board_opt: &mut Option<[Card; 5]>,
    eq_table: &Equity169Table,
    deck_rem: &[Card],
) -> f32 {
    let inv_bb = 1.0 / BIG_BLIND_F64 as f32;
    let contrib = leaf.contribs[player] as f32;
    if leaf.fold_winner < PF6_NUM_SEATS as u8 {
        return if player == leaf.fold_winner as usize {
            (leaf.pot as f32 - contrib) * inv_bb
        } else {
            -contrib * inv_bb
        };
    }

    let p_bit = 1u8 << player;
    if (leaf.active_mask & p_bit) == 0 {
        return -contrib * inv_bb;
    }

    let k = leaf.num_active as usize;
    let pot_f = leaf.pot as f32;
    if k == 2 {
        let s0 = leaf.active_seats[0] as usize;
        let s1 = leaf.active_seats[1] as usize;
        let h0 = hand_ids[s0] as usize;
        let h1 = hand_ids[s1] as usize;
        let eq0 = eq_table.matrix[h0][h1];
        let eq1 = 1.0 - eq0;
        let share = if leaf.spr_factor == 0.0 {
            if player == s0 { eq0 } else { eq1 }
        } else {
            let eqr0 = compute_eqr(
                s0 as u8,
                h0,
                leaf.pos_norm[s0],
                leaf.last_raiser,
                leaf.spr,
                leaf.spr_factor,
                2,
            );
            let eqr1 = compute_eqr(
                s1 as u8,
                h1,
                leaf.pos_norm[s1],
                leaf.last_raiser,
                leaf.spr,
                leaf.spr_factor,
                2,
            );
            let r0 = eq0 * eqr0;
            let r1 = eq1 * eqr1;
            let denom = (r0 + r1).max(1e-6);
            if player == s0 { r0 / denom } else { r1 / denom }
        };
        return (pot_f * share - contrib) * inv_bb;
    }

    let board = board_opt.get_or_insert_with(|| {
        [
            deck_rem[0],
            deck_rem[1],
            deck_rem[2],
            deck_rem[3],
            deck_rem[4],
        ]
    });
    let mut best_score = 0u64;
    let mut winner_count = 0u32;
    let mut scores = [0u64; PF6_NUM_SEATS];
    let mut player_slot = 0usize;
    for i in 0..k {
        let seat = leaf.active_seats[i] as usize;
        if seat == player {
            player_slot = i;
        }
        let sc = evaluate_7cards(&holes[seat], board);
        scores[i] = sc;
        if sc > best_score {
            best_score = sc;
            winner_count = 1;
        } else if sc == best_score {
            winner_count += 1;
        }
    }
    let w_share = if scores[player_slot] == best_score && winner_count > 0 {
        1.0 / winner_count as f32
    } else {
        0.0
    };

    if leaf.spr_factor == 0.0 {
        return (pot_f * w_share - contrib) * inv_bb;
    }

    /* Pairwise normalized equity estimate shifted by zero-sum EQR delta:
     * sum(share) = sum(w_share) + (sum(target) - sum(raw_e)) = 1.0 identically. */
    let mut raw_e = [0.0f32; PF6_NUM_SEATS];
    let mut sum_raw_e = 0.0f32;
    for i in 0..k {
        let hi = hand_ids[leaf.active_seats[i] as usize] as usize;
        let mut prod = 1.0f32;
        for j in 0..k {
            if i != j {
                let hj = hand_ids[leaf.active_seats[j] as usize] as usize;
                prod *= eq_table.matrix[hi][hj].max(0.02);
            }
        }
        raw_e[i] = prod;
        sum_raw_e += prod;
    }
    let inv_e = if sum_raw_e > 1e-6 {
        1.0 / sum_raw_e
    } else {
        1.0 / k as f32
    };
    let mut real_e = [0.0f32; PF6_NUM_SEATS];
    let mut sum_real_e = 0.0f32;
    for i in 0..k {
        let seat = leaf.active_seats[i];
        let h_i = hand_ids[seat as usize] as usize;
        let e_i = raw_e[i] * inv_e;
        let eqr_i = compute_eqr(
            seat,
            h_i,
            leaf.pos_norm[seat as usize],
            leaf.last_raiser,
            leaf.spr,
            leaf.spr_factor,
            k,
        );
        raw_e[i] = e_i;
        let r_i = e_i * eqr_i;
        real_e[i] = r_i;
        sum_real_e += r_i;
    }
    let target_i = if sum_real_e > 1e-6 {
        real_e[player_slot] / sum_real_e
    } else {
        raw_e[player_slot]
    };
    let share = w_share + (target_i - raw_e[player_slot]);
    (pot_f * share - contrib) * inv_bb
}
