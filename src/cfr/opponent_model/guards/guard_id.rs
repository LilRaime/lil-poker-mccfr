/*! Typed Guard Identifier (`#[repr(u8)]`) and Zero-Allocation Bitmask (`GuardSet`) */

use std::fmt;
use std::ops::{BitOr, BitOrAssign};
use std::str::FromStr;

macro_rules! count_guard_variant {
    ($v:ident) => {
        ()
    };
}

macro_rules! define_guard_ids {
    ($(($variant:ident, $label:expr)),+ $(,)?) => {
        /** Unique typed identifier for every tactical policy and execution guard rule */
        #[repr(u8)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum GuardId {
            $($variant,)+
        }

        impl GuardId {
            pub const COUNT: usize = [$(count_guard_variant!($variant)),+].len();

            pub const ALL: [GuardId; Self::COUNT] = [
                $(Self::$variant,)+
            ];

            /** Canonical telemetry / CLI identifier string for this guard */
            #[inline]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $label,)+
                }
            }

            /** Convert raw bit index (`0..Self::COUNT`) to `GuardId` */
            #[inline]
            pub const fn from_index(idx: u8) -> Option<Self> {
                if (idx as usize) < Self::ALL.len() {
                    Some(Self::ALL[idx as usize])
                } else {
                    None
                }
            }
        }
    };
}

define_guard_ids!(
    (PfDisciplineGuard, "PF_DISCIPLINE_GUARD"),
    (PfButtonSteal, "PF_BUTTON_STEAL"),
    (PfSbAggressorTrap, "PF_SB_AGGRESSOR_TRAP"),
    (PassiveStationBoost, "PASSIVE_STATION_BOOST"),
    (PotCommitEarly, "POT_COMMIT_EARLY"),
    (PostNutValueFloor, "POST_NUT_VALUE_FLOOR"),
    (RiverNutBlockerBluff, "RIVER_NUT_BLOCKER_BLUFF"),
    (FlopWetSetValue, "FLOP_WET_SET_VALUE"),
    (FlopValueCheckRaise, "FLOP_VALUE_CHECK_RAISE"),
    (PostPolarizedValueSizing, "POST_POLARIZED_VALUE_SIZING"),
    (RiverThinValueBet, "RIVER_THIN_VALUE_BET"),
    (PostAllinBluffCap, "POST_ALLIN_BLUFF_CAP"),
    (PostAirGutshotGuard, "POST_AIR_GUTSHOT_GUARD"),
    (ShoveDefenseFold, "SHOVE_DEFENSE_FOLD"),
    (RangeEquityShoveFold, "RANGE_EQUITY_SHOVE_FOLD"),
    (PostSubgameReraiseCap, "POST_SUBGAME_RERAISE_CAP"),
    (PostOverbetAllinCap, "POST_OVERBET_ALLIN_CAP"),
    (PostRiverBluffCap, "POST_RIVER_BLUFF_CAP"),
    (PostRiverOverbetCap, "POST_RIVER_OVERBET_CAP"),
    (PotCommitTerminal, "POT_COMMIT_TERMINAL"),
    (TurnDrawOddsFold, "TURN_DRAW_ODDS_FOLD"),
    (FlopDrawOddsFold, "FLOP_DRAW_ODDS_FOLD"),
    (PostPotControlCap, "POST_POT_CONTROL_CAP"),
    (PostPairedFlushStraightCap, "POST_PAIRED_FLUSH_STRAIGHT_CAP"),
    (ThreeFlushNoRaise, "THREE_FLUSH_NO_RAISE"),
    (MultiwayAdapt, "MULTIWAY_ADAPT"),
    (PostBarrelFold, "POST_BARREL_FOLD"),
    (OverbetBluffCatch, "OVERBET_BLUFF_CATCH"),
    (RiverCheckToTurnAggressor, "RIVER_CHECK_TO_TURN_AGGRESSOR"),
    (FlopOopMicroDonkSuppress, "FLOP_OOP_MICRO_DONK_SUPPRESS"),
    (PotCommitDecisionRescue, "POT_COMMIT_DECISION_RESCUE"),
    (LowSprBluffSuppress, "LOW_SPR_BLUFF_SUPPRESS"),
    (LowSprAirCallFold, "LOW_SPR_AIR_CALL_FOLD"),
    (ShortStackNashPush, "SHORT_STACK_NASH_PUSH"),
    (ShortStackBbIsoPush, "SHORT_STACK_BB_ISO_PUSH"),
    (ShortStackBbFreeCheck, "SHORT_STACK_BB_FREE_CHECK"),
    (ShortStackFold, "SHORT_STACK_FOLD"),
    (ShortStackBb3BetShove, "SHORT_STACK_BB_3BET_SHOVE"),
    (ShortStackBbFlatCall, "SHORT_STACK_BB_FLAT_CALL"),
    (ShortStackPricedInCall, "SHORT_STACK_PRICED_IN_CALL"),
    (LiveRaiseCommitAllin, "LIVE_RAISE_COMMIT"),
    (LiveCallCommitAllin, "LIVE_CALL_COMMIT"),
    (LiveAirRiskDowngrade, "LIVE_AIR_RISK_DOWNGRADE"),
);

const _: () = assert!(GuardId::COUNT <= 64);

impl fmt::Display for GuardId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for GuardId {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        for id in Self::ALL {
            if id.as_str().eq_ignore_ascii_case(trimmed) {
                return Ok(id);
            }
        }
        Err(format!("Unknown guard id: '{trimmed}'"))
    }
}

/** Zero-allocation bitset of active or disabled `GuardId`s backed by a single `u64` register */
#[repr(transparent)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct GuardSet(u64);

impl GuardSet {
    pub const EMPTY: Self = Self(0);
    pub const ALL: Self = Self((1u64 << GuardId::COUNT) - 1);

    #[inline(always)]
    pub const fn new() -> Self {
        Self::EMPTY
    }

    #[inline(always)]
    pub const fn from_id(id: GuardId) -> Self {
        Self(1u64 << (id as u8))
    }

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    #[inline(always)]
    pub const fn insert(&mut self, id: GuardId) {
        self.0 |= 1u64 << (id as u8);
    }

    #[inline(always)]
    pub const fn push(&mut self, id: GuardId) {
        self.insert(id);
    }

    #[inline(always)]
    pub const fn contains(self, id: GuardId) -> bool {
        (self.0 & (1u64 << (id as u8))) != 0
    }

    #[inline(always)]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /** Insert a single guard token (`"ALL"` sets all bits) into this `GuardSet`. */
    pub fn insert_spec_token(&mut self, tok: &str) -> Result<bool, String> {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }
        if trimmed.eq_ignore_ascii_case("ALL") {
            *self = Self::ALL;
            return Ok(true);
        }
        self.insert(GuardId::from_str(trimmed)?);
        Ok(false)
    }

    /** Parse a comma-separated list of guard reason codes (`"ALL"` enables all bits) */
    pub fn from_disable_spec(raw: &str) -> Result<Self, String> {
        let mut set = Self::EMPTY;
        for tok in raw.split(',') {
            if set.insert_spec_token(tok)? {
                return Ok(Self::ALL);
            }
        }
        Ok(set)
    }

    #[inline(always)]
    pub const fn iter(self) -> GuardSetIter {
        GuardSetIter(self.0)
    }
}

impl BitOr for GuardSet {
    type Output = Self;

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for GuardSet {
    #[inline(always)]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl IntoIterator for GuardSet {
    type Item = GuardId;
    type IntoIter = GuardSetIter;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl fmt::Debug for GuardSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.iter().map(GuardId::as_str))
            .finish()
    }
}

/** Zero-allocation bit-scan iterator over set bits in `GuardSet` */
#[derive(Debug, Clone, Copy)]
pub struct GuardSetIter(u64);

impl Iterator for GuardSetIter {
    type Item = GuardId;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        while self.0 != 0 {
            let idx = self.0.trailing_zeros() as u8;
            self.0 &= self.0 - 1;
            if let Some(id) = GuardId::from_index(idx) {
                return Some(id);
            }
        }
        None
    }

    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let count = self.0.count_ones() as usize;
        (count, Some(count))
    }
}
