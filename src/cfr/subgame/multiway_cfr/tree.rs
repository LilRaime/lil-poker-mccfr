/*! Compact 3-Player Betting State, Action Filtering, and Tree Arena for 3-Way PCFR+ */

use super::{PRIOR_WEIGHT, tensors::SeatRange};
use crate::{
    cfr::{
        fallback::get_postflop_fallback_by_bucket,
        subgame::{
            solver::OppStreetProfile, traversal::compute_opponent_node_lock_multipliers_for_round,
        },
    },
    game::config::{
        ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET, RAISE_POT,
        RAISE_THIRD_POT,
    },
};

pub(super) const MAX_3WAY_NODES: usize = 256;
pub(super) const MAX_3WAY_ACTIONS: usize = 5;

#[derive(Clone, Copy)]
pub(super) struct ThreeWayState {
    pub contribs: [i32; 3],
    pub street_bet: [i32; 3],
    pub folded: [bool; 3],
    pub allin: [bool; 3],
    pub acted: [bool; 3],
    pub current_bet: i32,
    pub raises: u8,
    pub active: usize,
    pub eff_stack: i32,
}

impl ThreeWayState {
    fn alive_count(&self) -> usize {
        self.folded.iter().filter(|&&f| !f).count()
    }

    fn only_alive(&self) -> usize {
        self.folded.iter().position(|&f| !f).unwrap_or(0)
    }

    fn alive_pair(&self) -> (usize, usize) {
        let mut p = [0usize; 2];
        let mut n = 0usize;
        for (s, &f) in self.folded.iter().enumerate() {
            if !f && n < 2 {
                p[n] = s;
                n += 1;
            }
        }
        (p[0], p[1])
    }

    fn is_round_done(&self) -> bool {
        if self.alive_count() <= 1 {
            return true;
        }
        let mut can_act = 0usize;
        for s in 0..3 {
            if self.folded[s] || self.allin[s] {
                continue;
            }
            if !self.acted[s] || self.street_bet[s] < self.current_bet {
                return false;
            }
            can_act += 1;
        }
        let _ = can_act;
        true
    }

    fn next_actor(&self, from: usize) -> Option<usize> {
        for off in 1..=3 {
            let s = (from + off) % 3;
            if !self.folded[s]
                && !self.allin[s]
                && (!self.acted[s] || self.street_bet[s] < self.current_bet)
            {
                return Some(s);
            }
        }
        None
    }

    fn raise_target(&self, act: u8) -> i32 {
        let s = self.active;
        let to_call = (self.current_bet - self.street_bet[s]).max(0);
        let pot = self.contribs[0] + self.contribs[1] + self.contribs[2];
        let pot_after = (pot + to_call).max(1);
        let add = match act {
            RAISE_MIN => (pot_after * 33 / 100).max(to_call.max(100)),
            RAISE_THIRD_POT => (pot_after * 55 / 100).max(to_call.max(100)),
            RAISE_HALF_POT => (pot_after * 75 / 100).max(to_call.max(100)),
            RAISE_POT => pot_after.max(100),
            RAISE_OVERBET => (pot_after * 135 / 100).max(100),
            _ => self.eff_stack,
        };
        (self.contribs[s] + to_call + add).min(self.eff_stack)
    }

    fn apply(&self, act: u8) -> Self {
        let mut nxt = *self;
        let s = nxt.active;
        nxt.acted[s] = true;
        match act {
            FOLD => {
                nxt.folded[s] = true;
            }
            CALL_CHECK => {
                let need = (nxt.current_bet - nxt.street_bet[s]).max(0);
                let new_c = (nxt.contribs[s] + need).min(nxt.eff_stack);
                let paid = new_c - nxt.contribs[s];
                nxt.contribs[s] = new_c;
                nxt.street_bet[s] += paid;
                if nxt.contribs[s] >= nxt.eff_stack {
                    nxt.allin[s] = true;
                }
            }
            _ => {
                let target = nxt.raise_target(act);
                let paid = (target - nxt.contribs[s]).max(0);
                nxt.contribs[s] = target;
                nxt.street_bet[s] += paid;
                if nxt.street_bet[s] > nxt.current_bet {
                    nxt.current_bet = nxt.street_bet[s];
                    nxt.raises = nxt.raises.saturating_add(1);
                    for o in 0..3 {
                        if o != s && !nxt.folded[o] && !nxt.allin[o] {
                            nxt.acted[o] = false;
                        }
                    }
                }
                if nxt.contribs[s] >= nxt.eff_stack {
                    nxt.allin[s] = true;
                }
            }
        }
        if let Some(na) = nxt.next_actor(s) {
            nxt.active = na;
        }
        nxt
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct SeatLockCfg {
    pub prior_bias: Option<(f64, f64)>,
    pub profile: Option<OppStreetProfile>,
}

impl SeatLockCfg {
    #[inline]
    pub(super) fn is_active(self) -> bool {
        self.prior_bias.is_some()
            || self
                .profile
                .is_some_and(OppStreetProfile::has_significant_deviation)
    }
}

pub(super) enum MwNode {
    FoldWin {
        winner: usize,
        contribs: [i32; 3],
    },
    Showdown2 {
        p_a: usize,
        p_b: usize,
        contribs: [i32; 3],
        is_allin: bool,
    },
    Showdown3 {
        contribs: [i32; 3],
        is_allin: bool,
    },
    Decision {
        player: usize,
        facing_bet: bool,
        legal: [u8; MAX_3WAY_ACTIONS],
        legal_len: usize,
        children: [usize; MAX_3WAY_ACTIONS],
        data_offset: usize,
        lock_offset: usize,
    },
}

pub(super) struct MwArena {
    pub regrets: Vec<f64>,
    pub pred_regrets: Vec<f64>,
    pub strat_sums: Vec<f64>,
    pub opp_locks: Vec<(f64, f64)>,
}

impl MwArena {
    pub(super) fn new() -> Self {
        Self {
            regrets: Vec::with_capacity(16_384),
            pred_regrets: Vec::with_capacity(16_384),
            strat_sums: Vec::with_capacity(16_384),
            opp_locks: Vec::with_capacity(1_024),
        }
    }
}

fn filter_3way_actions(
    st: &ThreeWayState,
    is_root: bool,
    root_legal: &[u8],
) -> ([u8; MAX_3WAY_ACTIONS], usize) {
    let mut out = [0u8; MAX_3WAY_ACTIONS];
    let mut len = 0usize;
    let s = st.active;
    let to_call = (st.current_bet - st.street_bet[s]).max(0);
    let can_raise = st.raises < 2 && st.contribs[s] + to_call < st.eff_stack;
    let pot = (st.contribs[0] + st.contribs[1] + st.contribs[2] + to_call).max(1);
    let spr = (st.eff_stack - (st.contribs[s] + to_call)).max(0) as f64 / pot as f64;

    if is_root {
        let mut seen_target = [i32::MIN; MAX_3WAY_ACTIONS];
        for &a in root_legal {
            if len >= MAX_3WAY_ACTIONS {
                break;
            }
            if a == FOLD && to_call == 0 {
                continue;
            }
            if a >= RAISE_MIN && !can_raise {
                continue;
            }
            if a >= RAISE_MIN {
                let tgt = st.raise_target(a);
                if tgt <= st.contribs[s] + to_call {
                    continue;
                }
                if seen_target[..len].contains(&tgt) {
                    continue;
                }
                if tgt >= st.eff_stack && a != ALL_IN && root_legal.contains(&ALL_IN) {
                    continue;
                }
                seen_target[len] = tgt;
            }
            if !out[..len].contains(&a) {
                out[len] = a;
                len += 1;
            }
        }
        return (out, len);
    }

    if to_call > 0 {
        out[len] = FOLD;
        len += 1;
    }
    out[len] = CALL_CHECK;
    len += 1;
    if can_raise {
        let primary = if spr <= 1.2 {
            ALL_IN
        } else if spr <= 3.0 {
            RAISE_POT
        } else {
            RAISE_HALF_POT
        };
        if primary != ALL_IN && st.raise_target(primary) < st.eff_stack {
            out[len] = primary;
            len += 1;
            if spr <= 2.4 && len < 4 {
                out[len] = ALL_IN;
                len += 1;
            }
        } else {
            out[len] = ALL_IN;
            len += 1;
        }
    }
    (out, len)
}

fn push_mw_node_tables(
    arena: &mut MwArena,
    st: &ThreeWayState,
    round: u8,
    seat_range: &SeatRange,
    seat_lock: SeatLockCfg,
    legal: &[u8],
) -> (usize, usize) {
    let offset = arena.regrets.len();
    let legal_len = legal.len();
    let total = seat_range.len * legal_len;
    arena.regrets.reserve(total);
    arena.pred_regrets.reserve(total);
    arena.strat_sums.resize(arena.strat_sums.len() + total, 0.0);
    let to_call = (st.current_bet - st.street_bet[st.active]).max(0);
    let facing_bet = to_call > 0;
    let pot = st.contribs[0] + st.contribs[1] + st.contribs[2];
    let has_lock = seat_lock.is_active();
    let lock_offset = if has_lock {
        let lo = arena.opp_locks.len();
        arena.opp_locks.reserve(seat_range.len);
        lo
    } else {
        usize::MAX
    };
    for &base_b in seat_range.bases.iter().take(seat_range.len) {
        let prior = get_postflop_fallback_by_bucket(base_b as usize, round, to_call, pot, legal);
        for &a in legal {
            let r = prior[a as usize] * PRIOR_WEIGHT;
            arena.regrets.push(r);
            arena.pred_regrets.push(r);
        }
        if has_lock {
            arena
                .opp_locks
                .push(compute_opponent_node_lock_multipliers_for_round(
                    round,
                    facing_bet,
                    Some(base_b as usize),
                    seat_lock.prior_bias,
                    seat_lock.profile,
                ));
        }
    }
    (offset, lock_offset)
}

fn terminal_node(st: &ThreeWayState) -> MwNode {
    if st.alive_count() <= 1 {
        return MwNode::FoldWin {
            winner: st.only_alive(),
            contribs: st.contribs,
        };
    }
    let is_allin = st.folded.iter().enumerate().all(|(s, &f)| f || st.allin[s]);
    if st.alive_count() == 2 {
        let (p_a, p_b) = st.alive_pair();
        MwNode::Showdown2 {
            p_a,
            p_b,
            contribs: st.contribs,
            is_allin,
        }
    } else {
        MwNode::Showdown3 {
            contribs: st.contribs,
            is_allin,
        }
    }
}

pub(super) fn build_mw_tree(
    nodes: &mut Vec<MwNode>,
    arena: &mut MwArena,
    st: &ThreeWayState,
    round: u8,
    seats: &[SeatRange; 3],
    seat_locks: &[SeatLockCfg; 3],
    root_legal: &[u8],
) -> usize {
    let idx = nodes.len();
    if st.is_round_done() || idx >= MAX_3WAY_NODES - 8 {
        nodes.push(terminal_node(st));
        return idx;
    }
    let is_root = idx == 0;
    let (legal, legal_len) = filter_3way_actions(st, is_root, root_legal);
    if legal_len == 0 {
        nodes.push(terminal_node(st));
        return idx;
    }
    let player = st.active;
    let facing_bet = st.current_bet > st.street_bet[player];
    let (data_offset, lock_offset) = push_mw_node_tables(
        arena,
        st,
        round,
        &seats[player],
        seat_locks[player],
        &legal[..legal_len],
    );
    nodes.push(MwNode::FoldWin {
        winner: 0,
        contribs: st.contribs,
    });
    let mut children = [0usize; MAX_3WAY_ACTIONS];
    for (k, &a) in legal[..legal_len].iter().enumerate() {
        let nxt = st.apply(a);
        children[k] = build_mw_tree(nodes, arena, &nxt, round, seats, seat_locks, root_legal);
    }
    nodes[idx] = MwNode::Decision {
        player,
        facing_bet,
        legal,
        legal_len,
        children,
        data_offset,
        lock_offset,
    };
    idx
}
