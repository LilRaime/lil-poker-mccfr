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
    ($(($disc:expr, $variant:ident, $label:expr)),+ $(,)?) => {
        /** Unique typed identifier for every tactical policy and execution guard rule */
        #[repr(u8)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum GuardId {
            $($variant = $disc,)+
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
    (0, PfDisciplineGuard, "PF_DISCIPLINE_GUARD"),
    (1, PfButtonSteal, "PF_BUTTON_STEAL"),
    (2, PfSbAggressorTrap, "PF_SB_AGGRESSOR_TRAP"),
    (3, PassiveStationBoost, "PASSIVE_STATION_BOOST"),
    (4, PotCommitEarly, "POT_COMMIT_EARLY"),
    (5, PostNutValueFloor, "POST_NUT_VALUE_FLOOR"),
    (6, RiverNutBlockerBluff, "RIVER_NUT_BLOCKER_BLUFF"),
    (7, FlopWetSetValue, "FLOP_WET_SET_VALUE"),
    (8, FlopValueCheckRaise, "FLOP_VALUE_CHECK_RAISE"),
    (9, PostPolarizedValueSizing, "POST_POLARIZED_VALUE_SIZING"),
    (10, RiverThinValueBet, "RIVER_THIN_VALUE_BET"),
    (11, PostAllinBluffCap, "POST_ALLIN_BLUFF_CAP"),
    (12, PostAirGutshotGuard, "POST_AIR_GUTSHOT_GUARD"),
    (13, ShoveDefenseFold, "SHOVE_DEFENSE_FOLD"),
    (14, RangeEquityShoveFold, "RANGE_EQUITY_SHOVE_FOLD"),
    (15, PostSubgameReraiseCap, "POST_SUBGAME_RERAISE_CAP"),
    (16, PostOverbetAllinCap, "POST_OVERBET_ALLIN_CAP"),
    (17, PostRiverBluffCap, "POST_RIVER_BLUFF_CAP"),
    (18, PostRiverOverbetCap, "POST_RIVER_OVERBET_CAP"),
    (19, PotCommitTerminal, "POT_COMMIT_TERMINAL"),
    (20, TurnDrawOddsFold, "TURN_DRAW_ODDS_FOLD"),
    (21, FlopDrawOddsFold, "FLOP_DRAW_ODDS_FOLD"),
    (22, PostPotControlCap, "POST_POT_CONTROL_CAP"),
    (
        23,
        PostPairedFlushStraightCap,
        "POST_PAIRED_FLUSH_STRAIGHT_CAP"
    ),
    (24, ThreeFlushNoRaise, "THREE_FLUSH_NO_RAISE"),
    (25, MultiwayAdapt, "MULTIWAY_ADAPT"),
    (26, PostBarrelFold, "POST_BARREL_FOLD"),
    (27, OverbetBluffCatch, "OVERBET_BLUFF_CATCH"),
    (
        28,
        RiverCheckToTurnAggressor,
        "RIVER_CHECK_TO_TURN_AGGRESSOR"
    ),
    (29, FlopOopMicroDonkSuppress, "FLOP_OOP_MICRO_DONK_SUPPRESS"),
    (30, PotCommitDecisionRescue, "POT_COMMIT_DECISION_RESCUE"),
    (31, LowSprBluffSuppress, "LOW_SPR_BLUFF_SUPPRESS"),
    (32, LowSprAirCallFold, "LOW_SPR_AIR_CALL_FOLD"),
    (33, ShortStackNashPush, "SHORT_STACK_NASH_PUSH"),
    (34, ShortStackBbIsoPush, "SHORT_STACK_BB_ISO_PUSH"),
    (35, ShortStackBbFreeCheck, "SHORT_STACK_BB_FREE_CHECK"),
    (36, ShortStackFold, "SHORT_STACK_FOLD"),
    (37, ShortStackBb3BetShove, "SHORT_STACK_BB_3BET_SHOVE"),
    (38, ShortStackBbFlatCall, "SHORT_STACK_BB_FLAT_CALL"),
    (39, ShortStackPricedInCall, "SHORT_STACK_PRICED_IN_CALL"),
    (40, PostCappedRangeStab, "POST_CAPPED_RANGE_STAB"),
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

    /** Parse a comma-separated list of guard reason codes (`"ALL"` enables all bits) */
    pub fn from_disable_spec(raw: &str) -> Result<Self, String> {
        let mut set = Self::EMPTY;
        for tok in raw.split(',') {
            let trimmed = tok.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.eq_ignore_ascii_case("ALL") {
                return Ok(Self::ALL);
            }
            set.insert(GuardId::from_str(trimmed)?);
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
