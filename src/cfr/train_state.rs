/*!
 * Compact copy-by-value betting & incremental FNV-1a infoset hash state (`TrainState`)
 * and zero-modulo-bias 9-card bitmask dealer for parallel Hold'em MCCFR training.
 */

use rand::RngExt;
use rand::rngs::SmallRng;
use std::cell::Cell;
use std::fmt::Write as FmtWrite;

use crate::{
    cfr::{
        abstraction::{
            EmdAbstraction, FNV_OFFSET_BASIS, FastBoardSummary, PREFLOP_NAMES, action_to_char,
            compute_board_summary, fnv1a_combine, mix_texture_hash,
            postflop_equity_bucket_with_summary, postflop_extended_bucket_with_summary,
            preflop_bucket, push_emd_bucket_head, stack_depth_prefix, stack_depth_prefix_four_tier,
        },
        flat_table::{FLAT_REGRET_SCALE, PF_SEQ_CACHE_STRIDE},
    },
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, MAX_ROUND_ACTIONS,
            NUM_PREFLOP_BUCKETS, RAISE_HALF_POT, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER,
            ROUND_TURN, SMALL_BLIND,
        },
        holdem::{
            ALL_52_CARDS, Card, LegalActionsQuery, compute_action_contribution, evaluate_7cards,
            fill_legal_actions_buf_with_contribs,
        },
    },
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StackTag {
    Deep,
    S15,
    S25,
    S30,
    S45,
}

impl StackTag {
    pub(crate) const COUNT: usize = 5;

    #[inline(always)]
    pub(crate) fn from_prefix(prefix: &str) -> Self {
        match prefix {
            "S15|" => Self::S15,
            "S25|" => Self::S25,
            "S30|" => Self::S30,
            "S45|" => Self::S45,
            _ => Self::Deep,
        }
    }

    #[inline(always)]
    pub(crate) fn from_stack_chips(stack_size: i32) -> Self {
        Self::from_prefix(stack_depth_prefix(stack_size / BIG_BLIND.max(1)))
    }

    #[inline(always)]
    pub(crate) fn from_stack_chips_four_tier(stack_size: i32) -> Self {
        Self::from_prefix(stack_depth_prefix_four_tier(stack_size / BIG_BLIND.max(1)))
    }

    #[inline(always)]
    pub(crate) fn mix_hash(self, hash: u64) -> u64 {
        let [b0, b1, b2, b3] = match self {
            Self::Deep => return hash,
            Self::S15 => *b"S15|",
            Self::S25 => *b"S25|",
            Self::S30 => *b"S30|",
            Self::S45 => *b"S45|",
        };
        let mut h = fnv1a_combine(hash, b0);
        h = fnv1a_combine(h, b1);
        h = fnv1a_combine(h, b2);
        fnv1a_combine(h, b3)
    }

    #[inline(always)]
    pub(crate) fn prefix_str(self) -> &'static str {
        match self {
            Self::Deep => "",
            Self::S15 => "S15|",
            Self::S25 => "S25|",
            Self::S30 => "S30|",
            Self::S45 => "S45|",
        }
    }

    #[inline(always)]
    pub(crate) fn cache_bank(self) -> usize {
        match self {
            Self::Deep => 0,
            Self::S15 => 1,
            Self::S30 => 2,
            Self::S25 => 3,
            Self::S45 => 4,
        }
    }
}

/** Uniform zero-modulo-bias 9-card draw using a 64-bit occupancy mask and 6-bit word slicing. */
#[inline(always)]
pub(crate) fn deal_9_cards(rng: &mut SmallRng) -> ([[Card; 2]; 2], [Card; 5]) {
    let mut used = 0u64;
    let mut idx = [0usize; 9];
    let mut count = 0;
    while count < 9 {
        let mut w: u64 = rng.random();
        for _ in 0..10 {
            let c = (w & 63) as usize;
            w >>= 6;
            if c < 52 {
                let bit = 1u64 << c;
                if (used & bit) == 0 {
                    used |= bit;
                    idx[count] = c;
                    count += 1;
                    if count == 9 {
                        break;
                    }
                }
            }
        }
    }
    (
        [
            [ALL_52_CARDS[idx[0]], ALL_52_CARDS[idx[1]]],
            [ALL_52_CARDS[idx[2]], ALL_52_CARDS[idx[3]]],
        ],
        [
            ALL_52_CARDS[idx[4]],
            ALL_52_CARDS[idx[5]],
            ALL_52_CARDS[idx[6]],
            ALL_52_CARDS[idx[7]],
            ALL_52_CARDS[idx[8]],
        ],
    )
}

pub(crate) struct EpisodeCtx<'a> {
    pub(crate) hole: [[Card; 2]; 2],
    pub(crate) runout: [Card; 5],
    pub(crate) pf_bucket: [u8; 2],
    postflop: [[Cell<u8>; 2]; 3],
    river_scores: [Cell<u64>; 2],
    board_summaries: [Cell<FastBoardSummary>; 3],
    flop_tex: Cell<u8>,
    turn_tex: Cell<u8>,
    sd_outcome: Cell<i8>,
    pub(crate) stack_size: i32,
    pub(crate) stack_floor_scaled: i64,
    pub(crate) stack_tag: StackTag,
    pub(crate) is_wet_flop: bool,
    pub(crate) extended_buckets: bool,
    pub(crate) emd: Option<&'a EmdAbstraction>,
}

impl<'a> EpisodeCtx<'a> {
    #[inline(always)]
    pub(crate) fn new_with_emd(
        hole: [[Card; 2]; 2],
        runout: [Card; 5],
        stack_size: i32,
        extended_abstraction: bool,
        emd: Option<&'a EmdAbstraction>,
    ) -> Self {
        let eff_stack = stack_size.max(BIG_BLIND * 2);
        let stack_floor = (eff_stack as f64 * 0.06).max(90.0);
        let (pf0, _) = preflop_bucket(hole[0][0], hole[0][1]);
        let (pf1, _) = preflop_bucket(hole[1][0], hole[1][1]);
        let is_wet_flop = runout[0].suit == runout[1].suit
            || runout[0].suit == runout[2].suit
            || runout[1].suit == runout[2].suit;
        let stack_tag = if extended_abstraction || emd.is_some() {
            StackTag::from_stack_chips_four_tier(eff_stack)
        } else {
            StackTag::from_stack_chips(eff_stack)
        };
        Self {
            hole,
            runout,
            pf_bucket: [pf0 as u8, pf1 as u8],
            postflop: [
                [Cell::new(u8::MAX), Cell::new(u8::MAX)],
                [Cell::new(u8::MAX), Cell::new(u8::MAX)],
                [Cell::new(u8::MAX), Cell::new(u8::MAX)],
            ],
            river_scores: [Cell::new(u64::MAX), Cell::new(u64::MAX)],
            board_summaries: [
                Cell::new(FastBoardSummary::EMPTY),
                Cell::new(FastBoardSummary::EMPTY),
                Cell::new(FastBoardSummary::EMPTY),
            ],
            flop_tex: Cell::new(0),
            turn_tex: Cell::new(0),
            sd_outcome: Cell::new(i8::MIN),
            stack_size: eff_stack,
            stack_floor_scaled: (stack_floor * FLAT_REGRET_SCALE) as i64,
            stack_tag,
            is_wet_flop,
            extended_buckets: extended_abstraction,
            emd,
        }
    }

    #[inline(always)]
    pub(crate) fn pf_name(&self, player: usize) -> &'static str {
        PREFLOP_NAMES[usize::from(self.pf_bucket[player])]
    }

    #[inline(always)]
    fn get_board_summary(&self, round: u8) -> FastBoardSummary {
        let s_idx = (round - 2) as usize;
        let cached = self.board_summaries[s_idx].get();
        if cached.board_len != 0 {
            return cached;
        }
        let board_len = (round as usize) + 1;
        let summary = compute_board_summary(&self.runout[..board_len]);
        self.board_summaries[s_idx].set(summary);
        summary
    }

    #[inline(always)]
    fn get_river_score(&self, player: usize) -> u64 {
        let cached = self.river_scores[player].get();
        if cached != u64::MAX {
            return cached;
        }
        let s = evaluate_7cards(&self.hole[player], &self.runout);
        self.river_scores[player].set(s);
        s
    }

    #[inline(always)]
    pub(crate) fn get_bucket(&self, round: u8, player: usize) -> u8 {
        if round <= ROUND_PREFLOP {
            return self.pf_bucket[player];
        }
        let s_idx = (round - 2) as usize;
        let cached = self.postflop[s_idx][player].get();
        if cached != u8::MAX {
            return cached;
        }
        if round == ROUND_FLOP
            && let Some(emd) = self.emd
        {
            let b = emd.flop_lut.lookup(
                self.hole[player],
                [self.runout[0], self.runout[1], self.runout[2]],
            );
            self.postflop[s_idx][player].set(b);
            return b;
        }
        let summary = self.get_board_summary(round);
        let b = if let Some(emd) = self.emd {
            if round == ROUND_FLOP {
                emd.bucket_with_summary(round, self.hole[player], &self.runout[..3], 0, summary)
            } else if round == ROUND_RIVER {
                let r_score = self.get_river_score(player);
                emd.bucket_with_summary(round, self.hole[player], &self.runout, r_score, summary)
            } else {
                let board_len = (round as usize) + 1;
                let board = &self.runout[..board_len];
                let score = evaluate_7cards(&self.hole[player], board);
                emd.bucket_with_summary(round, self.hole[player], board, score, summary)
            }
        } else if round == ROUND_RIVER {
            let r_score = self.get_river_score(player);
            if self.extended_buckets {
                postflop_extended_bucket_with_summary(
                    self.hole[player],
                    &self.runout,
                    r_score,
                    summary,
                ) as u8
            } else {
                postflop_equity_bucket_with_summary(
                    self.hole[player],
                    &self.runout,
                    r_score,
                    summary,
                ) as u8
            }
        } else {
            let board_len = (round as usize) + 1;
            let board = &self.runout[..board_len];
            let score = evaluate_7cards(&self.hole[player], board);
            if self.extended_buckets {
                postflop_extended_bucket_with_summary(self.hole[player], board, score, summary)
                    as u8
            } else {
                postflop_equity_bucket_with_summary(self.hole[player], board, score, summary) as u8
            }
        };
        self.postflop[s_idx][player].set(b);
        b
    }

    #[inline(always)]
    pub(crate) fn get_flop_texture(&self) -> char {
        let c = self.flop_tex.get();
        if c != 0 {
            return c as char;
        }
        let tex = self
            .get_board_summary(ROUND_FLOP)
            .compact_flop_texture_char();
        self.flop_tex.set(tex as u8);
        tex
    }

    #[inline(always)]
    pub(crate) fn get_turn_texture(&self) -> char {
        let c = self.turn_tex.get();
        if c != 0 {
            return c as char;
        }
        let tex = self
            .get_board_summary(ROUND_TURN)
            .compact_turn_texture_char();
        self.turn_tex.set(tex as u8);
        tex
    }

    #[inline(always)]
    pub(crate) fn showdown_outcome(&self) -> i8 {
        let cached = self.sd_outcome.get();
        if cached != i8::MIN {
            return cached;
        }
        let s0 = self.get_river_score(0);
        let s1 = self.get_river_score(1);
        let out = s0.cmp(&s1) as i8;
        self.sd_outcome.set(out);
        out
    }
}

#[inline(always)]
fn coarse_action_byte(action: u8) -> u8 {
    match action {
        FOLD => b'f',
        CALL_CHECK => b'c',
        _ => b'r',
    }
}

#[inline(always)]
fn hash_coarse_street(base: u64, tag: u8, acts: &[u8]) -> u64 {
    let mut h = fnv1a_combine(base, tag);
    for &a in acts {
        h = fnv1a_combine(h, coarse_action_byte(a));
    }
    fnv1a_combine(h, b'|')
}

#[inline(always)]
fn pack_coarse_actions(acts: &[u8]) -> u32 {
    let mut packed = 0u32;
    for (i, &a) in acts.iter().enumerate() {
        let code: u32 = match a {
            FOLD => 0,
            CALL_CHECK => 1,
            _ => 2,
        };
        packed |= code << (i * 2);
    }
    packed
}

#[inline]
fn push_unpacked_coarse(out: &mut String, packed: u32, len: u8) {
    for i in 0..(len as usize) {
        let c = match (packed >> (i * 2)) & 3 {
            0 => 'f',
            1 => 'c',
            _ => 'r',
        };
        out.push(c);
    }
}

/** Compact copy-by-value betting & incremental FNV-1a hash state for hot-loop traversal. */
#[derive(Clone, Copy)]
pub struct TrainState {
    prefix_hash: u64,
    pub contributions: [i32; 2],
    pf_packed: u32,
    f_packed: u32,
    pf_seq: u16,
    cur_acts: [u8; MAX_ROUND_ACTIONS],
    cur_len: u8,
    pf_len: u8,
    f_len: u8,
    pub round: u8,
    pub current_player: u8,
    pub raises_this_round: u8,
}

pub enum StepResult {
    Continue(TrainState),
    FoldWin { loser_contrib: i32, loser: usize },
    Showdown { contributions: [i32; 2] },
}

impl TrainState {
    #[inline(always)]
    pub fn new_hand(stack_size: i32) -> Self {
        let eff = stack_size.max(BIG_BLIND * 2);
        Self {
            prefix_hash: FNV_OFFSET_BASIS,
            contributions: [SMALL_BLIND.min(eff), BIG_BLIND.min(eff)],
            pf_packed: 0,
            f_packed: 0,
            pf_seq: 0,
            cur_acts: [0; MAX_ROUND_ACTIONS],
            cur_len: 0,
            pf_len: 0,
            f_len: 0,
            round: ROUND_PREFLOP,
            current_player: 0,
            raises_this_round: 0,
        }
    }

    #[inline(always)]
    pub fn legal_actions_buf(&self, stack_cap: i32, out: &mut [u8; HOLDEM_NUM_ACTIONS]) -> usize {
        self.legal_actions_buf_for_board(stack_cap, false, out)
    }

    /** Computes legal Hold'em actions respecting exact flop wetness sizing and stack-cap dedup. */
    #[inline(always)]
    pub fn legal_actions_buf_for_board(
        &self,
        stack_cap: i32,
        is_wet_flop: bool,
        out: &mut [u8; HOLDEM_NUM_ACTIONS],
    ) -> usize {
        let mut dummy_contribs = [0i32; HOLDEM_NUM_ACTIONS];
        self.legal_actions_with_contribs(stack_cap, is_wet_flop, out, &mut dummy_contribs)
    }

    #[inline(always)]
    pub(crate) fn legal_actions_with_contribs(
        &self,
        stack_cap: i32,
        is_wet_flop: bool,
        out_acts: &mut [u8; HOLDEM_NUM_ACTIONS],
        out_contribs: &mut [i32; HOLDEM_NUM_ACTIONS],
    ) -> usize {
        fill_legal_actions_buf_with_contribs(
            &LegalActionsQuery {
                contributions: self.contributions,
                current_player: self.current_player as usize,
                round: self.round,
                raises_this_round: self.raises_this_round,
                stack_cap,
                is_wet_flop,
            },
            out_acts,
            out_contribs,
        )
    }

    #[inline(always)]
    pub(crate) fn preflop_cache_idx(&self, bucket: u8, stack_tag: StackTag) -> Option<usize> {
        if self.round == ROUND_PREFLOP && self.pf_seq != u16::MAX {
            let bank = stack_tag.cache_bank() * NUM_PREFLOP_BUCKETS + usize::from(bucket);
            Some(bank * PF_SEQ_CACHE_STRIDE + usize::from(self.pf_seq))
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn infoset_hash(&self, bucket: u8, tex_char: Option<char>, stack_chips: i32) -> u64 {
        self.infoset_hash_tagged(bucket, tex_char, StackTag::from_stack_chips(stack_chips))
    }

    #[inline(always)]
    pub(crate) fn infoset_hash_tagged(
        &self,
        bucket: u8,
        tex_char: Option<char>,
        stack_tag: StackTag,
    ) -> u64 {
        self.infoset_hash_tagged_mode(bucket, tex_char, stack_tag, false)
    }

    #[inline(always)]
    pub(crate) fn infoset_hash_tagged_mode(
        &self,
        bucket: u8,
        tex_char: Option<char>,
        stack_tag: StackTag,
        emd: bool,
    ) -> u64 {
        let mut h = self.prefix_hash;
        h = fnv1a_combine(h, self.round);
        let sep = if emd && self.round >= ROUND_FLOP {
            b'E'
        } else {
            b':'
        };
        h = fnv1a_combine(h, sep);
        h = fnv1a_combine(h, bucket);
        if self.round == ROUND_PREFLOP {
            h = fnv1a_combine(h, 0);
        }
        h = fnv1a_combine(h, b'/');
        for &a in &self.cur_acts[..self.cur_len as usize] {
            h = fnv1a_combine(h, a);
        }
        if !emd && let Some(tc) = tex_char {
            h = mix_texture_hash(h, tc);
        }
        stack_tag.mix_hash(h)
    }

    #[cold]
    pub fn format_infoset_key(
        &self,
        pf_name: &str,
        bucket: u8,
        tex_char: Option<char>,
        stack_chips: i32,
        rich_history: bool,
    ) -> String {
        self.format_infoset_key_tagged_mode(
            pf_name,
            bucket,
            tex_char,
            StackTag::from_stack_chips(stack_chips),
            rich_history,
            false,
        )
    }

    #[cold]
    pub(crate) fn format_infoset_key_tagged_mode(
        &self,
        pf_name: &str,
        bucket: u8,
        tex_char: Option<char>,
        stack_tag: StackTag,
        rich_history: bool,
        emd: bool,
    ) -> String {
        let stack_prefix = stack_tag.prefix_str();
        let mut out = String::with_capacity(42);
        out.push_str(stack_prefix);
        if self.round == ROUND_PREFLOP {
            out.push_str("P:");
            out.push_str(pf_name);
        } else if !rich_history || self.round == ROUND_RIVER {
            if emd {
                push_emd_bucket_head(&mut out, self.round, bucket);
            } else {
                let round_code = match self.round {
                    ROUND_FLOP => "F:B",
                    ROUND_TURN => "T:B",
                    ROUND_RIVER => "R:B",
                    _ => "X:B",
                };
                out.push_str(round_code);
                if bucket < 10 {
                    out.push('0');
                }
                let _ = write!(out, "{bucket}");
            }
        } else {
            if self.pf_len > 0 {
                out.push_str("P:");
                push_unpacked_coarse(&mut out, self.pf_packed, self.pf_len);
                out.push('|');
            }
            if self.round >= ROUND_TURN && self.f_len > 0 {
                out.push_str("F:");
                push_unpacked_coarse(&mut out, self.f_packed, self.f_len);
                out.push('|');
            }
            if emd {
                push_emd_bucket_head(&mut out, self.round, bucket);
            } else {
                let round_code = if self.round == ROUND_FLOP {
                    "F:B"
                } else {
                    "T:B"
                };
                out.push_str(round_code);
                if bucket < 10 {
                    out.push('0');
                }
                let _ = write!(out, "{bucket}");
            }
        }
        if !emd && let Some(tc) = tex_char {
            out.push(tc);
        }
        out.push('/');
        for &a in &self.cur_acts[..self.cur_len as usize] {
            out.push(action_to_char(a));
        }
        out
    }

    #[inline(always)]
    pub(crate) fn step_with_contrib(
        &self,
        action: u8,
        new_contrib: i32,
        stack_cap: i32,
        rich_history: bool,
    ) -> StepResult {
        let curr = self.current_player as usize;
        if action == FOLD {
            return StepResult::FoldWin {
                loser_contrib: self.contributions[curr],
                loser: curr,
            };
        }

        let mut next = *self;
        let opp = 1 - curr;
        next.contributions[curr] = new_contrib;
        if action >= crate::game::config::RAISE_MIN {
            next.raises_this_round += 1;
        }

        let idx = next.cur_len as usize;
        if next.round == ROUND_PREFLOP {
            let pf_digit = if action == ALL_IN {
                5u16
            } else if (CALL_CHECK..=RAISE_HALF_POT).contains(&action) {
                u16::from(action)
            } else {
                0
            };
            if idx < 4 && pf_digit > 0 && next.pf_seq != u16::MAX {
                next.pf_seq = next.pf_seq * 5 + pf_digit;
            } else {
                next.pf_seq = u16::MAX;
            }
        }
        if idx < MAX_ROUND_ACTIONS {
            next.cur_acts[idx] = action;
            next.cur_len += 1;
        }
        let n = next.cur_len as usize;
        let round_over = action == CALL_CHECK && n >= 2;

        if round_over {
            if (next.contributions[0] >= stack_cap && next.contributions[1] >= stack_cap)
                || next.round == ROUND_RIVER
            {
                return StepResult::Showdown {
                    contributions: next.contributions,
                };
            }

            if next.round == ROUND_PREFLOP {
                if rich_history && n > 0 {
                    next.pf_packed = pack_coarse_actions(&next.cur_acts[..n]);
                    next.pf_len = next.cur_len;
                    next.prefix_hash =
                        hash_coarse_street(FNV_OFFSET_BASIS, b'P', &next.cur_acts[..n]);
                }
                next.round = ROUND_FLOP;
            } else if next.round == ROUND_FLOP {
                if rich_history && n > 0 {
                    next.f_packed = pack_coarse_actions(&next.cur_acts[..n]);
                    next.f_len = next.cur_len;
                    next.prefix_hash =
                        hash_coarse_street(next.prefix_hash, b'F', &next.cur_acts[..n]);
                }
                next.round = ROUND_TURN;
            } else {
                next.prefix_hash = FNV_OFFSET_BASIS;
                next.round = ROUND_RIVER;
            }
            next.raises_this_round = 0;
            next.cur_len = 0;
            next.current_player = 1;
        } else {
            next.current_player = opp as u8;
        }

        StepResult::Continue(next)
    }

    #[inline(always)]
    pub fn step(
        &self,
        action: u8,
        stack_cap: i32,
        is_wet_flop: bool,
        rich_history: bool,
    ) -> StepResult {
        if action == FOLD {
            let curr = self.current_player as usize;
            return StepResult::FoldWin {
                loser_contrib: self.contributions[curr],
                loser: curr,
            };
        }
        let curr = self.current_player as usize;
        let (new_contrib, _) = compute_action_contribution(
            action,
            self.contributions,
            curr,
            self.round,
            self.raises_this_round,
            stack_cap,
            is_wet_flop,
        );
        self.step_with_contrib(action, new_contrib, stack_cap, rich_history)
    }
}
