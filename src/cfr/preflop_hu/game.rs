/*!
 * Compact Heads-Up Preflop Game Tree, Exact 52-Card Deal Compatibility Matrix,
 * and Zero-Sum EQR Postflop Leaf Payoff Matrices.
 */

use super::{
    PFHU_ALL_IN, PFHU_CALL, PFHU_FOLD, PFHU_NUM_ACTIONS, PFHU_RAISE_LARGE, PFHU_RAISE_SMALL,
    PreflopHuLine,
};
use crate::{
    cfr::preflop_6max::{Equity169Table, canonical_hand_combos, hand_playability_bonus},
    game::{
        config::{
            BIG_BLIND, BIG_BLIND_F64, MAX_RAISES_PER_ROUND, NUM_PREFLOP_BUCKETS, RAISE_HALF_POT,
            RAISE_MIN, RAISE_THIRD_POT, ROUND_PREFLOP, SMALL_BLIND,
        },
        holdem::{Card, compute_action_contribution},
    },
};

const TOTAL_ORDERED_UNBLOCKED_DEALS: f64 = 1326.0 * 1225.0;

/** Symmetric exact 52-card blocker-consistent deal weight matrix across `169 × 169` hand pairs. */
#[derive(Debug, Clone)]
pub struct Compat169Table {
    /** Probability of dealing canonical `(h0, h1)` without card collisions (`sum == 1.0`). */
    pub deal_w: Box<[[f32; NUM_PREFLOP_BUCKETS]; NUM_PREFLOP_BUCKETS]>,
}

#[inline(always)]
fn card_bit(c: Card) -> u64 {
    1u64 << ((c.suit as u32) * 13 + (c.rank as u32))
}

impl Compat169Table {
    /** Precomputes exact unblocked ordered deal probabilities across all `169 × 169` canonical pairs. */
    pub fn precompute() -> Self {
        let masks: Vec<Vec<u64>> = (0..NUM_PREFLOP_BUCKETS)
            .map(|h| {
                canonical_hand_combos(h)
                    .into_iter()
                    .map(|[c0, c1]| card_bit(c0) | card_bit(c1))
                    .collect()
            })
            .collect();
        let inv_total = 1.0 / TOTAL_ORDERED_UNBLOCKED_DEALS;
        let mut deal_w = Box::new([[0.0f32; NUM_PREFLOP_BUCKETS]; NUM_PREFLOP_BUCKETS]);
        for h0 in 0..NUM_PREFLOP_BUCKETS {
            let m0 = &masks[h0];
            for h1 in h0..NUM_PREFLOP_BUCKETS {
                let m1 = &masks[h1];
                let mut unblocked = 0u64;
                for &a in m0 {
                    for &b in m1 {
                        if (a & b) == 0 {
                            unblocked += 1;
                        }
                    }
                }
                let p = (unblocked as f64 * inv_total) as f32;
                deal_w[h0][h1] = p;
                deal_w[h1][h0] = p;
            }
        }
        Self { deal_w }
    }
}

/** Pre-built decision node in the Heads-Up preflop tree (`player: 0=SB/BTN, 1=BB`). */
#[derive(Debug, Clone, Copy)]
pub struct HuDecisionNode {
    pub player: u8,
    pub num_actions: u8,
    pub actions: [u8; PFHU_NUM_ACTIONS],
    /** Non-negative values index `nodes`; negative values encode leaf `-(val + 1)`. */
    pub children: [i32; PFHU_NUM_ACTIONS],
    pub hash_base: u64,
    pub line: PreflopHuLine,
}

/** Pre-built terminal leaf (`fold_winner < 2` for fold win, `u8::MAX` for showdown / flop EQR). */
#[derive(Debug, Clone, Copy)]
pub struct HuTerminalLeaf {
    pub fold_winner: u8,
    pub contribs: [i32; 2],
    pub pot: i32,
    pub rem_eff: i32,
    pub last_raiser: u8,
}

/** Pre-built explicit Heads-Up preflop game tree for one stack depth. */
#[derive(Debug, Clone)]
pub struct PreflopHuTree {
    pub stack_bb: u16,
    pub stack_chips: i32,
    pub nodes: Vec<HuDecisionNode>,
    pub leaves: Vec<HuTerminalLeaf>,
}

/** Precomputed zero-sum `169 × 169` leaf payoff matrices weighted by `Compat169Table`. */
pub(super) struct HuLeafMatrices {
    /** Row-major `[h0 * 169 + h1]` = `deal_w[h0][h1] * ev_p0_bb(h0, h1)`. Empty for fold leaves. */
    pub p0_pay_mat: Vec<f32>,
    /** Transposed `[h1 * 169 + h0]` for cache-friendly P1 sweeps. Empty for fold leaves. */
    pub p0_pay_mat_t: Vec<f32>,
}

#[derive(Clone, Copy)]
struct BuildState {
    contribs: [i32; 2],
    to_act: usize,
    raises: u8,
    last_raiser: u8,
    line: PreflopHuLine,
}

fn legal_actions_for_state(
    st: &BuildState,
    stack_bb: u16,
    stack_chips: i32,
) -> ([u8; PFHU_NUM_ACTIONS], [i32; PFHU_NUM_ACTIONS], usize) {
    let cur_p = st.to_act;
    let opp = 1 - cur_p;
    let my_c = st.contribs[cur_p];
    let opp_c = st.contribs[opp];
    let to_call = (opp_c - my_c).max(0);
    let rem = (stack_chips - my_c).max(0);
    let pot = (st.contribs[0] + st.contribs[1]).max(1);
    let rem_after_call = (rem - to_call).max(0);
    let pot_after_call = pot + to_call;

    let mut actions = [0u8; PFHU_NUM_ACTIONS];
    let mut targets = [0i32; PFHU_NUM_ACTIONS];
    let mut n = 0usize;

    if to_call > 0 {
        actions[n] = PFHU_FOLD;
        n += 1;
    }
    actions[n] = PFHU_CALL;
    targets[n] = (my_c + to_call).min(stack_chips);
    n += 1;

    if rem <= to_call || opp_c >= stack_chips {
        return (actions, targets, n);
    }

    if st.raises >= MAX_RAISES_PER_ROUND || st.line.len() >= 6 {
        actions[n] = PFHU_ALL_IN;
        targets[n] = stack_chips;
        n += 1;
        return (actions, targets, n);
    }

    let (small_target, _) = compute_action_contribution(
        RAISE_MIN,
        st.contribs,
        cur_p,
        ROUND_PREFLOP,
        st.raises,
        stack_chips,
        false,
    );
    let large_engine_act = if st.raises == 1 {
        RAISE_HALF_POT
    } else {
        RAISE_THIRD_POT
    };
    let (large_target, _) = compute_action_contribution(
        large_engine_act,
        st.contribs,
        cur_p,
        ROUND_PREFLOP,
        st.raises,
        stack_chips,
        false,
    );

    let mut collapsed_to_stack = false;
    if small_target * 100 >= stack_chips * 52 {
        collapsed_to_stack = true;
    } else if small_target > opp_c {
        actions[n] = PFHU_RAISE_SMALL;
        targets[n] = small_target;
        n += 1;
    }

    if large_target * 100 >= stack_chips * 52 {
        collapsed_to_stack = true;
    } else if large_target > small_target && large_target > opp_c {
        actions[n] = PFHU_RAISE_LARGE;
        targets[n] = large_target;
        n += 1;
    }

    let allow_allin = stack_bb <= 25
        || st.raises >= 2
        || rem_after_call <= pot_after_call * 4
        || collapsed_to_stack;
    if allow_allin {
        actions[n] = PFHU_ALL_IN;
        targets[n] = stack_chips;
        n += 1;
    }

    (actions, targets, n)
}

fn push_leaf(tree: &mut PreflopHuTree, st: &BuildState, fold_winner: u8) -> i32 {
    let pot = st.contribs[0] + st.contribs[1];
    let rem_eff = if fold_winner < 2 {
        0
    } else {
        let r0 = (tree.stack_chips - st.contribs[0]).max(0);
        let r1 = (tree.stack_chips - st.contribs[1]).max(0);
        r0.min(r1)
    };
    let leaf_idx = tree.leaves.len() as i32;
    tree.leaves.push(HuTerminalLeaf {
        fold_winner,
        contribs: st.contribs,
        pot,
        rem_eff,
        last_raiser: st.last_raiser,
    });
    -(leaf_idx + 1)
}

fn build_recursive(st: BuildState, tree: &mut PreflopHuTree) -> i32 {
    let (actions, targets, num_actions) =
        legal_actions_for_state(&st, tree.stack_bb, tree.stack_chips);
    let node_idx = tree.nodes.len();
    tree.nodes.push(HuDecisionNode {
        player: st.to_act as u8,
        num_actions: num_actions as u8,
        actions,
        children: [0; PFHU_NUM_ACTIONS],
        hash_base: st.line.hash_base(tree.stack_bb, st.to_act as u8),
        line: st.line,
    });

    for a_idx in 0..num_actions {
        let act = actions[a_idx];
        let mut child_st = st;
        let cur_p = child_st.to_act;
        let opp = 1 - cur_p;

        let child_ptr = match act {
            PFHU_FOLD => push_leaf(tree, &child_st, opp as u8),
            PFHU_CALL => {
                let target = targets[a_idx].min(tree.stack_chips);
                child_st.contribs[cur_p] = target;
                let sb_open_limp = child_st.line.is_empty();
                child_st.line.push(PFHU_CALL);
                if sb_open_limp && child_st.contribs[opp] < tree.stack_chips {
                    child_st.to_act = opp;
                    build_recursive(child_st, tree)
                } else {
                    push_leaf(tree, &child_st, u8::MAX)
                }
            }
            PFHU_RAISE_SMALL | PFHU_RAISE_LARGE | PFHU_ALL_IN => {
                let target = targets[a_idx].min(tree.stack_chips);
                child_st.contribs[cur_p] = target;
                child_st.raises = child_st.raises.saturating_add(1);
                child_st.last_raiser = cur_p as u8;
                child_st.line.push(act);
                if child_st.contribs[opp] >= tree.stack_chips {
                    push_leaf(tree, &child_st, u8::MAX)
                } else {
                    child_st.to_act = opp;
                    build_recursive(child_st, tree)
                }
            }
            _ => push_leaf(tree, &child_st, u8::MAX),
        };
        tree.nodes[node_idx].children[a_idx] = child_ptr;
    }

    node_idx as i32
}

/** Builds the explicit Heads-Up preflop betting tree for `stack_bb` big blinds. */
pub fn build_preflop_hu_tree(stack_bb: u16) -> PreflopHuTree {
    let stack_chips = i32::from(stack_bb.max(2)) * BIG_BLIND;
    let sb = SMALL_BLIND.min(stack_chips);
    let bb = BIG_BLIND.min(stack_chips);
    let init_state = BuildState {
        contribs: [sb, bb],
        to_act: 0,
        raises: 0,
        last_raiser: u8::MAX,
        line: PreflopHuLine::new(),
    };
    let mut tree = PreflopHuTree {
        stack_bb,
        stack_chips,
        nodes: Vec::with_capacity(128),
        leaves: Vec::with_capacity(256),
    };
    let _ = build_recursive(init_state, &mut tree);
    tree
}

/** Precomputes zero-sum blocker-weighted `169 × 169` payoff matrices for every showdown leaf. */
pub(super) fn precompute_leaf_mats(
    tree: &PreflopHuTree,
    eq_table: &Equity169Table,
    compat: &Compat169Table,
) -> Vec<HuLeafMatrices> {
    let inv_bb = (1.0 / BIG_BLIND_F64) as f32;
    let n = NUM_PREFLOP_BUCKETS;
    let mat_len = n * n;

    tree.leaves
        .iter()
        .map(|leaf| {
            if leaf.fold_winner < 2 {
                return HuLeafMatrices {
                    p0_pay_mat: Vec::new(),
                    p0_pay_mat_t: Vec::new(),
                };
            }
            let pot_f = leaf.pot as f32;
            let c0_f = leaf.contribs[0] as f32;
            let mut p0_pay_mat = vec![0.0f32; mat_len];
            let mut p0_pay_mat_t = vec![0.0f32; mat_len];

            if leaf.rem_eff == 0 {
                for h0 in 0..n {
                    let row = h0 * n;
                    for h1 in 0..n {
                        let eq0 = eq_table.matrix[h0][h1];
                        let ev0 = (pot_f * eq0 - c0_f) * inv_bb;
                        let weighted = compat.deal_w[h0][h1] * ev0;
                        p0_pay_mat[row + h1] = weighted;
                        p0_pay_mat_t[h1 * n + h0] = weighted;
                    }
                }
            } else {
                let spr = leaf.rem_eff as f32 / leaf.pot.max(1) as f32;
                let spr_factor = (spr / (spr + 7.5)).clamp(0.0, 1.0);
                let (pos0, pos1, init0, init1) = match leaf.last_raiser {
                    0 => (0.135f32, -0.135f32, 0.045f32, -0.025f32),
                    1 => (0.135f32, -0.135f32, -0.020f32, 0.045f32),
                    _ => (0.035f32, -0.035f32, 0.0f32, 0.0f32),
                };
                let mut eqr0 = [1.0f32; NUM_PREFLOP_BUCKETS];
                let mut eqr1 = [1.0f32; NUM_PREFLOP_BUCKETS];
                for h in 0..n {
                    /* P0 (SB/BTN) is IP postflop; P1 (BB) is OOP postflop. */
                    eqr0[h] = (1.0
                        + (pos0 + hand_playability_bonus(h, true, spr, 2) + init0) * spr_factor)
                        .clamp(0.55, 1.35);
                    eqr1[h] = (1.0
                        + (pos1 + hand_playability_bonus(h, false, spr, 2) + init1) * spr_factor)
                        .clamp(0.55, 1.35);
                }
                for h0 in 0..n {
                    let row = h0 * n;
                    let e0 = eqr0[h0];
                    for h1 in 0..n {
                        let eq0 = eq_table.matrix[h0][h1];
                        let r0 = eq0 * e0;
                        let r1 = (1.0 - eq0) * eqr1[h1];
                        let share0 = r0 / (r0 + r1).max(1e-6);
                        let ev0 = (pot_f * share0 - c0_f) * inv_bb;
                        let weighted = compat.deal_w[h0][h1] * ev0;
                        p0_pay_mat[row + h1] = weighted;
                        p0_pay_mat_t[h1 * n + h0] = weighted;
                    }
                }
            }

            HuLeafMatrices {
                p0_pay_mat,
                p0_pay_mat_t,
            }
        })
        .collect()
}
