/*! Strongly-Typed Domain Value Wrappers for Chips, Big Blinds, Streets, and Actions */

use std::ops::{Add, Sub};

use crate::game::config::{
    ALL_IN, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET,
    RAISE_POT, RAISE_THIRD_POT, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN,
};

/** Chip stack or wager quantity in integer table units. */
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Chips(pub i32);

impl Chips {
    #[inline(always)]
    pub const fn new(amount: i32) -> Self {
        Self(amount)
    }

    #[inline(always)]
    pub const fn as_i32(self) -> i32 {
        self.0
    }

    #[inline(always)]
    pub const fn from_bb(bb: BigBlinds, table_bb: Chips) -> Self {
        Self(bb.0.saturating_mul(table_bb.0))
    }

    #[inline(always)]
    pub const fn to_bb(self, table_bb: Chips) -> BigBlinds {
        let denom = if table_bb.0 > 0 { table_bb.0 } else { 1 };
        BigBlinds(self.0 / denom)
    }

    #[inline(always)]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }

    #[inline(always)]
    pub const fn saturating_sub(self, rhs: Self) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }
}

impl Add for Chips {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl Sub for Chips {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}

/** Stack depth or bet magnitude expressed in Big Blinds. */
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BigBlinds(pub i32);

impl BigBlinds {
    #[inline(always)]
    pub const fn new(bb: i32) -> Self {
        Self(bb)
    }

    #[inline(always)]
    pub const fn as_i32(self) -> i32 {
        self.0
    }
}

/** 1-based Texas Hold'em betting street (`Preflop = 1` ..= `River = 4`). */
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Street {
    Preflop = ROUND_PREFLOP,
    Flop = ROUND_FLOP,
    Turn = ROUND_TURN,
    River = ROUND_RIVER,
}

impl Street {
    pub const ALL: [Self; 4] = [Self::Preflop, Self::Flop, Self::Turn, Self::River];

    #[inline(always)]
    pub const fn from_round(round: u8) -> Option<Self> {
        match round {
            ROUND_PREFLOP => Some(Self::Preflop),
            ROUND_FLOP => Some(Self::Flop),
            ROUND_TURN => Some(Self::Turn),
            ROUND_RIVER => Some(Self::River),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn from_board_len(board_len: usize) -> Self {
        match board_len {
            0..=2 => Self::Preflop,
            3 => Self::Flop,
            4 => Self::Turn,
            _ => Self::River,
        }
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        (self as u8 - 1) as usize
    }

    #[inline(always)]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline(always)]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Preflop => "Preflop",
            Self::Flop => "Flop",
            Self::Turn => "Turn",
            Self::River => "River",
        }
    }
}

/** Canonical Hold'em abstract action codes (`0..=7`). */
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HoldemAction {
    Fold = FOLD,
    CallCheck = CALL_CHECK,
    RaiseMin = RAISE_MIN,
    RaiseThirdPot = RAISE_THIRD_POT,
    RaiseHalfPot = RAISE_HALF_POT,
    RaisePot = RAISE_POT,
    RaiseOverbet = RAISE_OVERBET,
    AllIn = ALL_IN,
}

impl HoldemAction {
    pub const ALL: [Self; HOLDEM_NUM_ACTIONS] = [
        Self::Fold,
        Self::CallCheck,
        Self::RaiseMin,
        Self::RaiseThirdPot,
        Self::RaiseHalfPot,
        Self::RaisePot,
        Self::RaiseOverbet,
        Self::AllIn,
    ];

    #[inline(always)]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            FOLD => Some(Self::Fold),
            CALL_CHECK => Some(Self::CallCheck),
            RAISE_MIN => Some(Self::RaiseMin),
            RAISE_THIRD_POT => Some(Self::RaiseThirdPot),
            RAISE_HALF_POT => Some(Self::RaiseHalfPot),
            RAISE_POT => Some(Self::RaisePot),
            RAISE_OVERBET => Some(Self::RaiseOverbet),
            ALL_IN => Some(Self::AllIn),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline(always)]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn is_raise(self) -> bool {
        (self as u8) >= RAISE_MIN
    }

    #[inline(always)]
    pub const fn short_char(self) -> char {
        match self {
            Self::Fold => 'f',
            Self::CallCheck => 'c',
            Self::RaiseMin => 'r',
            Self::RaiseThirdPot => 't',
            Self::RaiseHalfPot => 'h',
            Self::RaisePot => 'p',
            Self::RaiseOverbet => 'o',
            Self::AllIn => 'a',
        }
    }

    #[inline(always)]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fold => "Fold",
            Self::CallCheck => "Call/Check",
            Self::RaiseMin => "Raise(Min)",
            Self::RaiseThirdPot => "Raise(50% Pot)",
            Self::RaiseHalfPot => "Raise(75% Pot)",
            Self::RaisePot => "Raise(Pot)",
            Self::RaiseOverbet => "Overbet(1.5x Pot)",
            Self::AllIn => "All-In",
        }
    }
}

/** Discrete 1-based Leduc Hold'em betting round (`1` or `2`). */
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LeducRound {
    First = 1,
    Second = 2,
}

impl LeducRound {
    #[inline(always)]
    pub const fn from_u8(round: u8) -> Option<Self> {
        match round {
            1 => Some(Self::First),
            2 => Some(Self::Second),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        (self as u8 - 1) as usize
    }

    #[inline(always)]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}
