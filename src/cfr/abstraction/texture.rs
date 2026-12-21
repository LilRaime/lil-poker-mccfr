/*!
 * Fast O(1) board texture analysis (`Monotone`, `TwoTone`, `Rainbow`, Paired, Connected)
 * using SWAR suit counters and an 8 KB L1 straight-span lookup table.
 */

use crate::game::holdem::Card;

const FLAG_CONNECTED: u8 = 0x01;
const FLAG_FOUR_STRAIGHT: u8 = 0x02;
const FLAG_THREE_IN_FOUR: u8 = 0x04;

const fn build_board_span_lut() -> [u8; 8192] {
    let mut lut = [0u8; 8192];
    let mut m = 0usize;
    while m < 8192 {
        let mut flags = 0u8;
        if (m & (m >> 1)) != 0 || (m & 0x1001) == 0x1001 {
            flags |= FLAG_CONNECTED;
        }
        let mut s5 = 0usize;
        while s5 <= 8 {
            if ((m >> s5) & 0x1F).count_ones() >= 4 {
                flags |= FLAG_FOUR_STRAIGHT;
                break;
            }
            s5 += 1;
        }
        if (m & 0x100F).count_ones() >= 4 {
            flags |= FLAG_FOUR_STRAIGHT;
        }
        let mut s4 = 0usize;
        while s4 <= 9 {
            if ((m >> s4) & 0x0F).count_ones() >= 3 {
                flags |= FLAG_THREE_IN_FOUR;
                break;
            }
            s4 += 1;
        }
        if (m & 0x1007).count_ones() >= 3 {
            flags |= FLAG_THREE_IN_FOUR;
        }
        let mut top_3in5_code = 0u8;
        let mut s5_rev = 8usize;
        loop {
            if ((m >> s5_rev) & 0x1F).count_ones() >= 3 {
                top_3in5_code = (s5_rev + 1) as u8;
                break;
            }
            if s5_rev == 0 {
                break;
            }
            s5_rev -= 1;
        }
        if top_3in5_code == 0 && (m & 0x100F).count_ones() >= 3 {
            top_3in5_code = 10;
        }
        lut[m] = flags | (top_3in5_code << 4);
        m += 1;
    }
    lut
}

static BOARD_SPAN_LUT: [u8; 8192] = build_board_span_lut();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoardFlushTexture {
    Rainbow,
    TwoTone,
    Monotone,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoardTextureInfo {
    pub flush_texture: BoardFlushTexture,
    pub is_paired: bool,
    pub is_connected: bool,
}

const SUMMARY_TWO_TONE: u16 = 1 << 0;
const SUMMARY_CONNECTED: u16 = 1 << 1;
const SUMMARY_FOUR_FL: u16 = 1 << 2;
const SUMMARY_FOUR_ST: u16 = 1 << 3;
const SUMMARY_THREE_FL: u16 = 1 << 4;
const SUMMARY_THREE_IN_FOUR: u16 = 1 << 5;
const SUMMARY_DANGEROUS: u16 = 1 << 6;
const SUMMARY_PAIRED: u16 = 1 << 7;
const SUMMARY_TRIPS_BOARD: u16 = 1 << 12;

#[derive(Clone, Copy)]
pub(crate) struct FastBoardSummary {
    pub(crate) suit_packed: u32,
    pub(crate) rank_mask: u16,
    flags: u16,
    pub(crate) board_len: u8,
    pub(crate) max_rank: u8,
    pub(crate) min_rank: u8,
    _pad: u8,
}

const _: () = assert!(std::mem::size_of::<FastBoardSummary>() == 12);

impl FastBoardSummary {
    pub(crate) const EMPTY: Self = Self {
        suit_packed: 0,
        rank_mask: 0,
        flags: 0,
        board_len: 0,
        max_rank: 0,
        min_rank: 0,
        _pad: 0,
    };

    #[inline(always)]
    pub(crate) fn is_two_tone(self) -> bool {
        (self.flags & SUMMARY_TWO_TONE) != 0
    }

    #[inline(always)]
    pub(crate) fn is_connected(self) -> bool {
        (self.flags & SUMMARY_CONNECTED) != 0
    }

    #[inline(always)]
    pub(crate) fn is_four_fl(self) -> bool {
        (self.flags & SUMMARY_FOUR_FL) != 0
    }

    #[inline(always)]
    pub(crate) fn is_four_st(self) -> bool {
        (self.flags & SUMMARY_FOUR_ST) != 0
    }

    #[inline(always)]
    pub(crate) fn is_three_fl(self) -> bool {
        (self.flags & SUMMARY_THREE_FL) != 0
    }

    #[inline(always)]
    pub(crate) fn is_three_in_four(self) -> bool {
        (self.flags & SUMMARY_THREE_IN_FOUR) != 0
    }

    #[inline(always)]
    pub(crate) fn is_dangerous(self) -> bool {
        (self.flags & SUMMARY_DANGEROUS) != 0
    }

    #[inline(always)]
    pub(crate) fn is_paired(self) -> bool {
        (self.flags & SUMMARY_PAIRED) != 0
    }

    #[inline(always)]
    pub(crate) fn is_trips_board(self) -> bool {
        (self.flags & SUMMARY_TRIPS_BOARD) != 0
    }

    #[inline(always)]
    pub(crate) fn top_3in5_win_code(self) -> u8 {
        (self.flags >> 8) as u8
    }

    #[inline(always)]
    pub(crate) fn board_len_usize(self) -> usize {
        self.board_len as usize
    }

    #[inline(always)]
    pub(crate) fn max_rank_usize(self) -> usize {
        self.max_rank as usize
    }

    #[inline(always)]
    pub(crate) fn min_rank_usize(self) -> usize {
        self.min_rank as usize
    }

    /** Compact 4-state postflop flop texture char (`'m'`, `'p'`, `'w'`, `'d'`). */
    #[inline(always)]
    pub(crate) fn compact_flop_texture_char(self) -> char {
        if self.board_len == 0 {
            'd'
        } else if self.is_three_fl() {
            'm'
        } else if self.is_paired() {
            'p'
        } else if self.is_two_tone() && self.is_connected() {
            'w'
        } else {
            'd'
        }
    }

    /** Compact 3-state turn texture char (`'x'`, `'p'`, `'c'`). */
    #[inline(always)]
    pub(crate) fn compact_turn_texture_char(self) -> char {
        if self.board_len < 4 {
            'c'
        } else if self.is_three_fl() || self.is_four_fl() || self.is_four_st() {
            'x'
        } else if self.is_paired() {
            'p'
        } else {
            'c'
        }
    }

    /** Returns the suit index (`0..=3`) when the board has strictly 3 cards of one suit. */
    #[inline(always)]
    pub(crate) fn three_flush_suit(self) -> Option<usize> {
        if !self.is_three_fl() || self.is_four_fl() {
            return None;
        }
        (0..4usize).find(|&s| ((self.suit_packed >> (s * 8)) & 0xFF) == 3)
    }
}

#[inline(always)]
pub(crate) fn compute_board_summary(board: &[Card]) -> FastBoardSummary {
    let n = board.len();
    if n == 0 {
        return FastBoardSummary::EMPTY;
    }

    let mut m1 = 0u16;
    let mut m2 = 0u16;
    let mut m3 = 0u16;
    let mut suit_packed = 0u32;
    for &c in board {
        let bit = 1u16 << (c.rank as usize);
        m3 |= m2 & bit;
        m2 |= m1 & bit;
        m1 |= bit;
        suit_packed += 1u32 << ((c.suit as usize) * 8);
    }

    let is_paired = m2 != 0;
    let is_trips_board = m3 != 0;
    let is_three_fl = n >= 3 && ((suit_packed + 0x0505_0505) & 0x0808_0808) != 0;
    let is_two_tone = !is_three_fl && ((suit_packed + 0x0606_0606) & 0x0808_0808) != 0;
    let is_four_fl = n >= 4 && ((suit_packed + 0x0404_0404) & 0x0808_0808) != 0;
    let span_flags = BOARD_SPAN_LUT[m1 as usize];
    let is_connected = (span_flags & FLAG_CONNECTED) != 0;
    let is_four_st = n >= 4 && (span_flags & FLAG_FOUR_STRAIGHT) != 0;
    let is_three_in_four = n >= 3 && (span_flags & FLAG_THREE_IN_FOUR) != 0;
    let is_dangerous = n >= 3
        && (is_three_fl
            || (span_flags & FLAG_FOUR_STRAIGHT) != 0
            || (n >= 4 && is_paired && (span_flags & FLAG_THREE_IN_FOUR) != 0));
    let mut flags = u16::from(span_flags >> 4) << 8;
    if is_two_tone {
        flags |= SUMMARY_TWO_TONE;
    }
    if is_connected {
        flags |= SUMMARY_CONNECTED;
    }
    if is_four_fl {
        flags |= SUMMARY_FOUR_FL;
    }
    if is_four_st {
        flags |= SUMMARY_FOUR_ST;
    }
    if is_three_fl {
        flags |= SUMMARY_THREE_FL;
    }
    if is_three_in_four {
        flags |= SUMMARY_THREE_IN_FOUR;
    }
    if is_dangerous {
        flags |= SUMMARY_DANGEROUS;
    }
    if is_paired {
        flags |= SUMMARY_PAIRED;
    }
    if is_trips_board {
        flags |= SUMMARY_TRIPS_BOARD;
    }

    FastBoardSummary {
        suit_packed,
        rank_mask: m1,
        flags,
        board_len: n as u8,
        max_rank: (15 - m1.leading_zeros()) as u8,
        min_rank: m1.trailing_zeros() as u8,
        _pad: 0,
    }
}

#[inline]
pub fn detect_board_texture(board: &[Card]) -> BoardTextureInfo {
    if board.is_empty() {
        return BoardTextureInfo {
            flush_texture: BoardFlushTexture::Rainbow,
            is_paired: false,
            is_connected: false,
        };
    }

    let mut m1 = 0u16;
    let mut m2 = 0u16;
    let mut suit_packed = 0u32;
    for &c in board {
        let bit = 1u16 << (c.rank as usize);
        m2 |= m1 & bit;
        m1 |= bit;
        suit_packed += 1u32 << ((c.suit as usize) * 8);
    }

    let flush_texture = if ((suit_packed + 0x0505_0505) & 0x0808_0808) != 0 {
        BoardFlushTexture::Monotone
    } else if ((suit_packed + 0x0606_0606) & 0x0808_0808) != 0 {
        BoardFlushTexture::TwoTone
    } else {
        BoardFlushTexture::Rainbow
    };
    let is_paired = m2 != 0;
    let is_connected = (BOARD_SPAN_LUT[m1 as usize] & FLAG_CONNECTED) != 0;

    BoardTextureInfo {
        flush_texture,
        is_paired,
        is_connected,
    }
}

#[inline(always)]
pub fn board_texture_code(board: &[Card]) -> &'static str {
    if board.is_empty() {
        return "R";
    }
    let tex = detect_board_texture(board);
    if tex.is_paired {
        match tex.flush_texture {
            BoardFlushTexture::Monotone => "MP",
            BoardFlushTexture::TwoTone => "TP",
            BoardFlushTexture::Rainbow => "RP",
        }
    } else {
        match tex.flush_texture {
            BoardFlushTexture::Monotone => "M",
            BoardFlushTexture::TwoTone => "T",
            BoardFlushTexture::Rainbow => "R",
        }
    }
}

/** Compact 4-state postflop board texture char for flop blueprint infoset keys:
 * 'm' = monotone (3+ same suit), 'p' = paired, 'w' = wet (two-tone & connected), 'd' = dry. */
#[inline(always)]
pub fn compact_board_texture_char(board: &[Card]) -> char {
    compute_board_summary(board).compact_flop_texture_char()
}

/** Compact 3-state turn board texture char for turn blueprint infoset keys (`T:`):
 * `'x'` = 3-flush, 4-flush, or 4-straight danger; `'p'` = paired; `'c'` = clean. */
#[inline(always)]
pub fn compact_turn_texture_char(board: &[Card]) -> char {
    compute_board_summary(board).compact_turn_texture_char()
}

/** Detects if community cards form a 3-flush or 4-flush board (3+ cards of the same suit). */
#[inline(always)]
pub fn is_three_flush_board(board: &[Card]) -> bool {
    if board.len() < 3 {
        return false;
    }
    let mut suit_packed = 0u32;
    for &c in board {
        suit_packed += 1u32 << ((c.suit as usize) * 8);
    }
    ((suit_packed + 0x0505_0505) & 0x0808_0808) != 0
}

/** Detects if community cards form a 4-flush board (4+ cards of the same suit). */
#[inline(always)]
pub fn is_four_flush_board(board: &[Card]) -> bool {
    if board.len() < 4 {
        return false;
    }
    let mut suit_packed = 0u32;
    for &c in board {
        suit_packed += 1u32 << ((c.suit as usize) * 8);
    }
    ((suit_packed + 0x0404_0404) & 0x0808_0808) != 0
}

/** Detects if community cards contain 4 or more cards to a straight (e.g. 9-T-J-Q or 5-6-7-8). */
#[inline(always)]
pub fn is_four_straight_board(board: &[Card]) -> bool {
    if board.len() < 4 {
        return false;
    }
    let mut m1 = 0u16;
    for &c in board {
        m1 |= 1u16 << (c.rank as usize);
    }
    (BOARD_SPAN_LUT[m1 as usize] & FLAG_FOUR_STRAIGHT) != 0
}

/** Detects if community cards form a dangerous, highly coordinated board
 * (e.g. 3+ cards to a flush, 4 cards to a straight, or coordinated 3-to-straight on turn/river).
 */
#[inline]
pub fn is_dangerous_board(board: &[Card]) -> bool {
    if board.len() < 3 {
        return false;
    }
    compute_board_summary(board).is_dangerous()
}
