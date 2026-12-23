/*!
 * Standalone 6-Max Preflop CFR+ / DCFR Module.
 *
 * Solves chip-EV 6-max preflop equilibria (`UTG, MP, CO, BTN, SB, BB`) over
 * 169 canonical hands across multiple stack depths (`10 / 18 / 30 / 50 / 100 BB`)
 * using exact all-in equity and Equity-Realization (`EQR`) postflop leaves.
 * Tables with 3–5 remaining players naturally correspond to subtrees where
 * early positions fold.
 */

mod equity;
mod game;
mod model;
mod solver;

pub use equity::{
    Equity169Table, canonical_hand_combos, canonical_hand_representative, hand_playability_bonus,
};
pub use game::{
    DecisionNode, Preflop6MaxTree, TerminalLeaf, build_preflop_6max_tree, evaluate_leaf_payoff,
};
pub use model::{PREFLOP_6MAX_MAGIC, Pf6ActionMapRequest, Preflop6MaxModel};
pub use solver::{Preflop6MaxSolver, Preflop6MaxTrainConfig};

/** Number of seats in canonical 6-max preflop ordering (`0=UTG..5=BB`). */
pub const PF6_NUM_SEATS: usize = 6;
/** Canonical display labels for each 6-max position. */
pub const PF6_SEAT_NAMES: [&str; PF6_NUM_SEATS] = ["UTG", "MP", "CO", "BTN", "SB", "BB"];

/** Fold action code inside `Preflop6MaxModel`. */
pub const PF6_FOLD: u8 = 0;
/** Check or call / limp action code inside `Preflop6MaxModel`. */
pub const PF6_CALL: u8 = 1;
/** Non-all-in open / iso / 3-bet / 4-bet raise code inside `Preflop6MaxModel`. */
pub const PF6_RAISE: u8 = 2;
/** All-in jam action code inside `Preflop6MaxModel`. */
pub const PF6_ALL_IN: u8 = 3;
/** Number of discrete actions per 6-max preflop node. */
pub const PF6_NUM_ACTIONS: usize = 4;

/** Default stack-depth grid (in big blinds) for training `holdem_6max_preflop.cbin`. */
pub const DEFAULT_PREFLOP_6MAX_STACKS: [u16; 5] = [10, 18, 30, 50, 100];
/** Default runtime path for the standalone 6-max preflop model. */
pub const DEFAULT_PREFLOP_6MAX_PATH: &str = "models/holdem_6max_preflop.cbin";
/** Maximum number of non-fold preflop events tracked in a `Preflop6MaxLine`. */
pub const PF6_MAX_LINE_LEN: usize = 10;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/** Postflop acting order rank (`SB=0, BB=1, UTG=2, MP=3, CO=4, BTN=5`). */
#[inline(always)]
pub const fn postflop_order(seat: u8) -> u8 {
    (seat + 2) % 6
}

/** Compact fixed-size sequence of non-fold preflop `(seat, action)` events. */
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Preflop6MaxLine {
    events: [u8; PF6_MAX_LINE_LEN],
    len: u8,
}

impl Preflop6MaxLine {
    /** Creates an empty preflop action line. */
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            events: [0u8; PF6_MAX_LINE_LEN],
            len: 0,
        }
    }

    /** Appends a `(seat, act)` event if capacity remains. */
    #[inline]
    pub fn push(&mut self, seat: u8, act: u8) {
        if seat < PF6_NUM_SEATS as u8 && (self.len as usize) < PF6_MAX_LINE_LEN {
            self.events[self.len as usize] = (seat << 2) | (act & 0b11);
            self.len += 1;
        }
    }

    /** Number of recorded events. */
    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /** Whether no non-fold events have been recorded yet. */
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /** Returns `(seat, act)` at `idx` if within bounds. */
    #[inline(always)]
    pub fn get(&self, idx: usize) -> Option<(u8, u8)> {
        if idx < self.len as usize {
            let packed = self.events[idx];
            Some((packed >> 2, packed & 0b11))
        } else {
            None
        }
    }

    /** Iterates over recorded `(seat, act)` pairs in chronological order. */
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (u8, u8)> + '_ {
        self.events[..self.len as usize]
            .iter()
            .map(|&packed| (packed >> 2, packed & 0b11))
    }

    /** Replaces the action code at `idx` if within bounds. */
    #[inline]
    pub fn set_action(&mut self, idx: usize, act: u8) {
        if idx < self.len as usize {
            let seat = self.events[idx] >> 2;
            self.events[idx] = (seat << 2) | (act & 0b11);
        }
    }

    /** Number of raise/all-in events recorded so far, capped at `4`. */
    #[inline]
    pub fn raise_level(&self) -> u8 {
        let mut count = 0u8;
        for (_, act) in self.iter() {
            if act == PF6_RAISE || act == PF6_ALL_IN {
                count = count.saturating_add(1);
            }
        }
        count.min(4)
    }

    /** Number of `PF6_CALL` events occurring after the most recent raise (or start). */
    #[inline]
    pub fn callers_since_last_raise(&self) -> u8 {
        let mut callers = 0u8;
        for idx in (0..self.len as usize).rev() {
            let (_, act) = (self.events[idx] >> 2, self.events[idx] & 0b11);
            if act == PF6_RAISE || act == PF6_ALL_IN {
                break;
            }
            if act == PF6_CALL {
                callers = callers.saturating_add(1);
            }
        }
        callers
    }

    /** Seat index of the most recent raiser or all-in aggressor, if any. */
    #[inline]
    pub fn last_raiser(&self) -> Option<u8> {
        for idx in (0..self.len as usize).rev() {
            let (seat, act) = (self.events[idx] >> 2, self.events[idx] & 0b11);
            if act == PF6_RAISE || act == PF6_ALL_IN {
                return Some(seat);
            }
        }
        None
    }

    /** Index of the most recent raise or all-in event, if any. */
    #[inline]
    pub fn last_raiser_index(&self) -> Option<usize> {
        for idx in (0..self.len as usize).rev() {
            let act = self.events[idx] & 0b11;
            if act == PF6_RAISE || act == PF6_ALL_IN {
                return Some(idx);
            }
        }
        None
    }

    /** Returns a copy containing the first `new_len` events. */
    #[inline]
    pub fn prefix(&self, new_len: usize) -> Self {
        let take = new_len.min(self.len as usize);
        let mut out = Self::new();
        out.events[..take].copy_from_slice(&self.events[..take]);
        out.len = take as u8;
        out
    }

    /** Computes the FNV-1a base hash excluding the trailing canonical hand byte. */
    #[inline(always)]
    pub fn hash_base(&self, stack_bb: u16, seat: u8) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        for b in [
            b'6',
            (stack_bb & 0xFF) as u8,
            (stack_bb >> 8) as u8,
            seat,
            self.len,
        ] {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME);
        }
        for &ev in &self.events[..self.len as usize] {
            h ^= u64::from(ev);
            h = h.wrapping_mul(FNV_PRIME);
        }
        h
    }

    /** Mixes the canonical hand index (`0..=168`) as the final byte of a base hash. */
    #[inline(always)]
    pub const fn hash_with_hand(base: u64, hand_169: usize) -> u64 {
        (base ^ (hand_169 as u8 as u64)).wrapping_mul(FNV_PRIME)
    }

    /** Computes the full 64-bit FNV-1a infoset key for `(stack_bb, seat, hand_169, line)`. */
    #[inline(always)]
    pub fn hash_infoset(&self, stack_bb: u16, seat: u8, hand_169: usize) -> u64 {
        Self::hash_with_hand(self.hash_base(stack_bb, seat), hand_169)
    }
}
