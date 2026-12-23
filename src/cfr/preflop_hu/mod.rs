/*!
 * Standalone Exact Deterministic Heads-Up Preflop PCFR+ Module.
 *
 * Solves chip-EV Heads-Up (`SB/BTN = 0`, `BB = 1`) preflop equilibria over
 * all 169 canonical hands across multiple stack depths (`10 / 15 / 22 / 35 / 55 / 100 BB`)
 * using exact 52-card blocker-consistent deal weights, exact 169×169 all-in equity,
 * and positional/playability Equity-Realization (`EQR`) postflop leaves.
 */

mod game;
mod model;
mod solver;

pub use game::{
    Compat169Table, HuDecisionNode, HuTerminalLeaf, PreflopHuTree, build_preflop_hu_tree,
};
pub use model::{PREFLOP_HU_MAGIC, PfHuActionMapRequest, PreflopHuModel};
pub use solver::{HuStackSolveReport, PreflopHuSolver, PreflopHuTrainConfig};

use crate::game::config::{
    ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET, RAISE_POT, RAISE_THIRD_POT,
};

/** Fold action code inside `PreflopHuModel`. */
pub const PFHU_FOLD: u8 = 0;
/** Check or call / limp action code inside `PreflopHuModel`. */
pub const PFHU_CALL: u8 = 1;
/** Small raise action code (`2.25 BB` open / `3.0x` 3-bet / `2.1x` 4-bet). */
pub const PFHU_RAISE_SMALL: u8 = 2;
/** Large raise action code (`3.0 BB` open / `4.25x` 3-bet / `2.4x` 4-bet). */
pub const PFHU_RAISE_LARGE: u8 = 3;
/** All-in jam action code inside `PreflopHuModel`. */
pub const PFHU_ALL_IN: u8 = 4;
/** Number of discrete actions per Heads-Up preflop node. */
pub const PFHU_NUM_ACTIONS: usize = 5;

/** Default stack-depth grid (in big blinds) for training `holdem_hu_preflop.cbin`. */
pub const DEFAULT_PREFLOP_HU_STACKS: [u16; 6] = [10, 15, 22, 35, 55, 100];
/** Default runtime path for the standalone Heads-Up preflop model. */
pub const DEFAULT_PREFLOP_HU_PATH: &str = "models/holdem_hu_preflop.cbin";
/** Maximum number of non-fold preflop actions tracked in a `PreflopHuLine`. */
pub const PFHU_MAX_LINE_LEN: usize = 8;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/** Compact fixed-size sequence of non-fold HU preflop action codes (`PFHU_*`). */
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct PreflopHuLine {
    actions: [u8; PFHU_MAX_LINE_LEN],
    len: u8,
}

impl PreflopHuLine {
    /** Creates an empty Heads-Up preflop action line. */
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            actions: [0u8; PFHU_MAX_LINE_LEN],
            len: 0,
        }
    }

    /** Constructs a `PreflopHuLine` from Hold'em engine round-0 action codes. */
    pub fn from_round_history(actions: &[u8]) -> Self {
        let mut line = Self::new();
        for &act in actions {
            let code = match act {
                FOLD => continue,
                CALL_CHECK => PFHU_CALL,
                RAISE_MIN => PFHU_RAISE_SMALL,
                RAISE_THIRD_POT | RAISE_HALF_POT | RAISE_POT | RAISE_OVERBET => PFHU_RAISE_LARGE,
                ALL_IN => PFHU_ALL_IN,
                _ => continue,
            };
            line.push(code);
        }
        line
    }

    /** Appends a `PFHU_*` action code if capacity remains. */
    #[inline]
    pub fn push(&mut self, act: u8) {
        if (self.len as usize) < PFHU_MAX_LINE_LEN && act < PFHU_NUM_ACTIONS as u8 {
            self.actions[self.len as usize] = act;
            self.len += 1;
        }
    }

    /** Number of recorded non-fold actions. */
    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /** Whether no actions have been recorded yet. */
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /** Returns the action code at `idx` if within bounds. */
    #[inline(always)]
    pub fn get(&self, idx: usize) -> Option<u8> {
        if idx < self.len as usize {
            Some(self.actions[idx])
        } else {
            None
        }
    }

    /** Iterates over recorded action codes in chronological order. */
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = u8> + '_ {
        self.actions[..self.len as usize].iter().copied()
    }

    /** Replaces the action code at `idx` if within bounds. */
    #[inline]
    pub fn set_action(&mut self, idx: usize, act: u8) {
        if idx < self.len as usize && act < PFHU_NUM_ACTIONS as u8 {
            self.actions[idx] = act;
        }
    }

    /** Returns a copy containing the first `new_len` actions. */
    #[inline]
    pub fn prefix(&self, new_len: usize) -> Self {
        let take = new_len.min(self.len as usize);
        let mut out = Self::new();
        out.actions[..take].copy_from_slice(&self.actions[..take]);
        out.len = take as u8;
        out
    }

    /** Number of raise or all-in events recorded so far. */
    #[inline]
    pub fn raise_level(&self) -> u8 {
        let mut count = 0u8;
        for act in self.iter() {
            if act >= PFHU_RAISE_SMALL {
                count = count.saturating_add(1);
            }
        }
        count
    }

    /** Returns the most recent action code, if any. */
    #[inline]
    pub fn last_action(&self) -> Option<u8> {
        if self.len > 0 {
            Some(self.actions[self.len as usize - 1])
        } else {
            None
        }
    }

    /** Index of the most recent raise or all-in event, if any. */
    #[inline]
    pub fn last_raiser_index(&self) -> Option<usize> {
        (0..self.len as usize)
            .rev()
            .find(|&idx| self.actions[idx] >= PFHU_RAISE_SMALL)
    }

    /** Player index (`0=SB/BTN`, `1=BB`) next to act along this alternating HU line. */
    #[inline(always)]
    pub const fn current_player(&self) -> usize {
        (self.len as usize) % 2
    }

    /** Computes the FNV-1a base hash excluding the trailing canonical hand byte. */
    #[inline(always)]
    pub fn hash_base(&self, stack_bb: u16, player: u8) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        for b in [
            b'H',
            (stack_bb & 0xFF) as u8,
            (stack_bb >> 8) as u8,
            player,
            self.len,
        ] {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME);
        }
        for &act in &self.actions[..self.len as usize] {
            h ^= u64::from(act);
            h = h.wrapping_mul(FNV_PRIME);
        }
        h
    }

    /** Mixes the canonical hand index (`0..=168`) as the final byte of a base hash. */
    #[inline(always)]
    pub const fn hash_with_hand(base: u64, hand_169: usize) -> u64 {
        (base ^ (hand_169 as u8 as u64)).wrapping_mul(FNV_PRIME)
    }

    /** Computes the full 64-bit FNV-1a infoset key for `(stack_bb, player, hand_169, line)`. */
    #[inline(always)]
    pub fn hash_infoset(&self, stack_bb: u16, player: u8, hand_169: usize) -> u64 {
        Self::hash_with_hand(self.hash_base(stack_bb, player), hand_169)
    }
}
