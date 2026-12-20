/*!
 * Canonical Preflop Hand Indexing and Groups (Pairs, Suited, Offsuited).
 */

use crate::game::{
    config::NUM_PREFLOP_BUCKETS,
    holdem::{Card, Rank},
};

/** Canonical names for all 169 preflop starting hands (`0..=12` pairs, `13..=90` suited, `91..=168` offsuited). */
#[rustfmt::skip]
pub const PREFLOP_NAMES: [&str; NUM_PREFLOP_BUCKETS] = [
    /* Pairs (0..=12) */
    "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
    /* Suited (13..=90) */
    "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
    "KQs", "KJs", "KTs", "K9s", "K8s", "K7s", "K6s", "K5s", "K4s", "K3s", "K2s",
    "QJs", "QTs", "Q9s", "Q8s", "Q7s", "Q6s", "Q5s", "Q4s", "Q3s", "Q2s",
    "JTs", "J9s", "J8s", "J7s", "J6s", "J5s", "J4s", "J3s", "J2s",
    "T9s", "T8s", "T7s", "T6s", "T5s", "T4s", "T3s", "T2s",
    "98s", "97s", "96s", "95s", "94s", "93s", "92s",
    "87s", "86s", "85s", "84s", "83s", "82s",
    "76s", "75s", "74s", "73s", "72s",
    "65s", "64s", "63s", "62s",
    "54s", "53s", "52s",
    "43s", "42s",
    "32s",
    /* Offsuited (91..=168) */
    "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
    "KQo", "KJo", "KTo", "K9o", "K8o", "K7o", "K6o", "K5o", "K4o", "K3o", "K2o",
    "QJo", "QTo", "Q9o", "Q8o", "Q7o", "Q6o", "Q5o", "Q4o", "Q3o", "Q2o",
    "JTo", "J9o", "J8o", "J7o", "J6o", "J5o", "J4o", "J3o", "J2o",
    "T9o", "T8o", "T7o", "T6o", "T5o", "T4o", "T3o", "T2o",
    "98o", "97o", "96o", "95o", "94o", "93o", "92o",
    "87o", "86o", "85o", "84o", "83o", "82o",
    "76o", "75o", "74o", "73o", "72o",
    "65o", "64o", "63o", "62o",
    "54o", "53o", "52o",
    "43o", "42o",
    "32o",
];

/** Zero-cost typed canonical preflop hand index (`0..=168`) with semantic predicates. */
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PreflopHand(pub usize);

impl PreflopHand {
    pub const AA: usize = 0;
    pub const KK: usize = 1;
    pub const QQ: usize = 2;
    pub const JJ: usize = 3;
    pub const TT: usize = 4;
    pub const NINES: usize = 5;
    pub const SEVENS: usize = 7;
    pub const AKS: usize = 13;
    pub const AQS: usize = 14;
    pub const KJS: usize = 26;
    pub const T9S: usize = 55;
    pub const OFFSUIT_MIN: usize = 91;
    pub const AKO: usize = 91;
    pub const KTO: usize = 105;
    pub const QJO: usize = 114;
    pub const Q8O: usize = 117;
    pub const Q5O: usize = 120;
    pub const J6O: usize = 128;
    pub const T7O: usize = 135;
    pub const T2O: usize = 140;
    pub const NINE_EIGHT_O: usize = 141;
    pub const SEVEN_TWO_O: usize = 158;

    #[inline(always)]
    pub const fn is_pair(self) -> bool {
        self.0 <= 12
    }

    #[inline(always)]
    pub const fn is_aa_or_kk(self) -> bool {
        self.0 <= Self::KK
    }

    #[inline(always)]
    pub const fn is_premium_shove_call_hu(self) -> bool {
        self.0 <= Self::QQ || self.0 == Self::AKS || self.0 == Self::AKO
    }

    #[inline(always)]
    pub const fn is_jj_or_aqs(self) -> bool {
        self.0 == Self::JJ || self.0 == Self::AQS
    }

    #[inline(always)]
    pub const fn is_mid_pair(self) -> bool {
        self.0 >= Self::NINES && self.0 <= Self::SEVENS
    }

    #[inline(always)]
    pub const fn is_low_pair(self) -> bool {
        self.0 >= Self::NINES && self.0 <= 12
    }

    #[inline(always)]
    pub const fn is_suited(self) -> bool {
        self.0 >= Self::AKS && self.0 < Self::OFFSUIT_MIN
    }

    #[inline(always)]
    pub const fn is_pair_or_suited(self) -> bool {
        self.0 < Self::OFFSUIT_MIN
    }

    #[inline(always)]
    pub const fn is_pair_or_suited_ace_broadway(self) -> bool {
        self.0 <= Self::KJS
    }

    #[inline(always)]
    pub const fn is_suited_wheel_ace(self) -> bool {
        self.0 >= 21 && self.0 <= 24
    }

    #[inline(always)]
    pub const fn is_suited_connector_tier4(self) -> bool {
        matches!(self.0, 55 | 63 | 70 | 76)
    }

    #[inline(always)]
    pub const fn is_bb_3bet_suited_connector(self) -> bool {
        matches!(self.0, 46 | 55 | 63 | 70 | 76)
    }

    #[inline(always)]
    pub const fn is_offsuit(self) -> bool {
        self.0 >= Self::OFFSUIT_MIN
    }

    #[inline(always)]
    pub const fn is_offsuit_mid_ace(self) -> bool {
        self.0 >= 96 && self.0 <= 99
    }

    #[inline(always)]
    pub const fn is_playable_offsuit_broadway_or_better(self) -> bool {
        self.0 <= Self::Q8O
    }

    #[inline(always)]
    pub const fn is_hu_sb_steal_t8_offsuit(self) -> bool {
        matches!(self.0, 119..=123 | 128..=130 | 136)
    }

    #[inline(always)]
    pub const fn is_hu_sb_playable_steal_hand(self) -> bool {
        self.is_suited()
            || (self.0 >= 111 && self.0 <= 123)
            || (self.0 >= 128 && self.0 <= 130)
            || self.0 == 136
    }

    #[inline(always)]
    pub const fn is_hu_min_open_playable_t8(self) -> bool {
        matches!(self.0, 121..=122 | 128 | 136 | 144)
    }

    #[inline(always)]
    pub const fn is_low_offsuit_tier6(self) -> bool {
        self.0 >= Self::NINE_EIGHT_O
    }

    /** Connected offsuit tier-6 hands (`98o`, `87o`, `76o`, `65o`, `54o`). */
    #[inline(always)]
    pub const fn is_connected_offsuit_tier6(self) -> bool {
        matches!(self.0, 141 | 148 | 154 | 159 | 163)
    }

    /** Hands eligible for limp-punishing isolation (`0..=117`, `Q9o`, `J9o`, or connected offsuit tier-6). */
    #[inline(always)]
    pub const fn is_limp_punish_candidate(self) -> bool {
        self.0 <= Self::Q8O || matches!(self.0, 125 | 134 | 141 | 148 | 154 | 159 | 163)
    }
}

/** Canonical Preflop Hand Index (0..168) & Name ("AA", "AKs", "AKo", etc.) */
pub fn preflop_bucket(c1: Card, c2: Card) -> (usize, &'static str) {
    let (r1, r2) = if (c1.rank as u8) >= (c2.rank as u8) {
        (c1.rank, c2.rank)
    } else {
        (c2.rank, c1.rank)
    };

    let high = (Rank::Ace as usize) - (r1 as usize);
    let low = (Rank::Ace as usize) - (r2 as usize);
    let idx = if r1 == r2 {
        high
    } else {
        let pair_count = high * (25 - high) / 2;
        let offset = if c1.suit == c2.suit { 13 } else { 13 + 78 };
        offset + pair_count + (low - high - 1)
    };
    (idx, PREFLOP_NAMES[idx])
}

/** Canonical preflop hand strength tier (1..=8) based on Sklansky-Chubukov / HU & 6-max cash equity:
 * - 1: Super-Premium Monster (AA, KK, QQ, AKs, AKo)
 * - 2: Strong Premium (JJ, TT, 99, AQs, AJs, KQs, AQo)
 * - 3: Upper Playable / 3-Bet Value (88, 77, ATs-A8s, A5s, KJs, KTs, QJs, AJo, KQo)
 * - 4: Solid Open / Call (66, 55, A7s, A6s, A4s-A2s, K9s, QTs, JTs, T9s, 98s, 87s, 76s, ATo, A9o, KJo, KTo, QJo)
 * - 5: Speculative / Late-Position Open (44-22, K8s-K5s, Q9s-Q8s, J9s-J8s, T8s, 97s, 86s, 75s, 65s, 54s, A8o-A5o, K9o, QTo, JTo, T9o)
 * - 6: Steal / BB Defense (K4s-K2s, Q7s-Q2s, J7s-J5s, T7s-T6s, 96s, 85s, 74s, 64s, 53s, 43s, A4o-A2o, K8o-K5o, Q9o-Q8o, J9o-J8o, T8o, 98o, 87o, 76o, 65o, 54o)
 * - 7: Borderline / Weak Suited & Offsuit Kx (remaining suited hands & K4o-K2o, Q7o, J7o, T7o, 97o, 86o, 75o, 64o, 53o, 43o)
 * - 8: Trash (unsuited rags: 72o, 83o, J3o, Q4o, etc.)
 */
pub fn preflop_strength_tier(idx: usize) -> u8 {
    match idx {
        /* Tier 1: Super-Premium Monsters */
        0..=2 | 13 | 91 => 1,

        /* Tier 2: Strong Premium */
        3..=5 | 14..=15 | 25 | 92 => 2,

        /* Tier 3: Upper Playable */
        6..=7 | 16..=18 | 21 | 26..=27 | 36 | 93 | 103 => 3,

        /* Tier 4: Solid Open / Call */
        8..=9
        | 19..=20
        | 22..=24
        | 28
        | 37
        | 46
        | 55
        | 63
        | 70
        | 76
        | 94..=95
        | 104..=105
        | 114 => 4,

        /* Tier 5: Speculative / Late-Position Open */
        10..=12
        | 29..=32
        | 38..=39
        | 47..=48
        | 56
        | 64
        | 71
        | 77
        | 81
        | 85
        | 96..=99
        | 106
        | 115
        | 124
        | 133 => 5,

        /* Tier 6: Steal / BB Defense */
        33..=35
        | 40..=45
        | 49..=51
        | 57..=58
        | 65
        | 72
        | 78
        | 82
        | 86
        | 88
        | 100..=102
        | 107..=110
        | 116..=117
        | 125..=126
        | 134
        | 141..=142
        | 148..=149
        | 154
        | 159
        | 163 => 6,

        /* Tier 7: Borderline / Weak Suited & Offsuit Kx */
        52..=54
        | 59..=62
        | 66..=69
        | 73..=75
        | 79..=80
        | 83..=84
        | 87
        | 89..=90
        | 111..=113
        | 118..=120
        | 127
        | 135
        | 143
        | 150
        | 155
        | 160
        | 164
        | 166 => 7,

        /* Tier 8: Trash */
        _ => 8,
    }
}

/** Nash-calibrated maximum effective stack (in BB) for open-pushing from SB / late position in an unopened pot */
pub fn nash_open_push_max_bb(idx: usize, active_opponents: usize) -> i32 {
    let hu_max = match idx {
        0..=9 | 13..=28 | 36..=37 | 46 | 91..=95 | 100..=105 | 114 => 15,
        10..=12
        | 29..=35
        | 38..=45
        | 47..=63
        | 70
        | 96..=99
        | 106..=113
        | 115..=126
        | 127..=130
        | 133..=136
        | 141..=142
        | 148..=149
        | 154
        | 159
        | 163 => 12,
        /* 97s-92s: 11 BB */
        64..=69 => 11,
        /* J3o-J2o, T5o-T4o, 96o: 8 BB */
        131..=132 | 137..=138 | 143 => 8,
        /* T3o-T2o, 95o, 85o, 75o, 64o, 53o, 43o: 6 BB */
        139..=140 | 144 | 150 | 155 | 160 | 164 | 166 => 6,
        /* Suited connectors/gappers & remaining suited hands (76s, 42s, 32s): 9 BB */
        71..=90 => 9,
        /* Absolute bottom offsuit trash (83o, 82o, 73o, 72o) stays 0 BB */
        152 | 153 | 157 | 158 => 0,
        /* Remaining low offsuit hands (94o-92o, 84o, 74o, 63o, 62o, 52o, 42o, 32o): 5 BB */
        _ => 5,
    };
    if active_opponents <= 1 {
        hu_max
    } else {
        let penalty = ((active_opponents - 1).min(4) as i32) * 3;
        (hu_max - penalty).max(0)
    }
}

/** Nash-calibrated maximum call size (in BB) when facing an all-in preflop shove */
pub fn nash_call_shove_max_bb(idx: usize, active_opponents: usize, is_maniac: bool) -> i32 {
    let tier = preflop_strength_tier(idx);
    let (maniac, hu, mw) = match idx {
        0..=1 => (200, 200, 200),
        2 | 13 => (100, 100, 50),
        91 => (60, 39, 30),
        3 | 14 => (45, 38, 28),
        4 | 15 | 25 | 92 => (38, 30, 20),
        5 => (34, 22, 16),
        6..=7 => (26, 20, 14),
        16..=18 | 21 | 26..=27 | 36 | 93 | 103 => (20, 15, 10),
        8..=11 => (18, 13, 9),
        12 | 19..=20 | 22..=24 | 28 | 37 | 46 | 94..=95 | 104..=105 | 114 => (11, 9, 6),
        29..=32 | 96..=99 => (12, 10, 5),
        _ if tier <= 5 => (9, 6, 4),
        _ if tier == 6 => (5, 3, 2),
        _ => (2, 2, 2),
    };
    if is_maniac {
        maniac
    } else if active_opponents <= 1 {
        hu
    } else {
        mw
    }
}

/** Inverse lookup: canonical preflop hand name ("AA", "AKs", "72o") -> bucket index (0..168). */
pub fn preflop_bucket_from_name(name: &str) -> Option<usize> {
    use crate::game::holdem::Suit;
    let bytes = name.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let parse_rank = |b: u8| -> Option<Rank> {
        match b {
            b'A' => Some(Rank::Ace),
            b'K' => Some(Rank::King),
            b'Q' => Some(Rank::Queen),
            b'J' => Some(Rank::Jack),
            b'T' => Some(Rank::Ten),
            b'9' => Some(Rank::Nine),
            b'8' => Some(Rank::Eight),
            b'7' => Some(Rank::Seven),
            b'6' => Some(Rank::Six),
            b'5' => Some(Rank::Five),
            b'4' => Some(Rank::Four),
            b'3' => Some(Rank::Three),
            b'2' => Some(Rank::Two),
            _ => None,
        }
    };
    let r1 = parse_rank(bytes[0])?;
    let r2 = parse_rank(bytes[1])?;
    let s2 = match (bytes.len(), bytes.get(2)) {
        (2, None) => Suit::Hearts,
        (_, Some(b's')) => Suit::Spades,
        (_, Some(b'o')) => Suit::Hearts,
        _ => return None,
    };
    Some(preflop_bucket(Card::new(r1, Suit::Spades), Card::new(r2, s2)).0)
}
