/*!
 * Information set key formatting and zero-allocation 64-bit FNV-1a hashing.
 */

use std::fmt::Write;

use super::{
    postflop::postflop_equity_bucket,
    preflop::{preflop_bucket, preflop_bucket_from_name},
};
use crate::game::{
    config::{
        ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET, RAISE_POT,
        RAISE_THIRD_POT, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN,
    },
    holdem::{Card, RoundHistory},
};

pub trait HistoryActions: Sync {
    fn actions_in_round(&self, r_idx: usize) -> &[u8];
}

impl HistoryActions for [RoundHistory; 4] {
    #[inline(always)]
    fn actions_in_round(&self, r_idx: usize) -> &[u8] {
        &self[r_idx]
    }
}

impl HistoryActions for [Vec<u8>; 4] {
    #[inline(always)]
    fn actions_in_round(&self, r_idx: usize) -> &[u8] {
        &self[r_idx]
    }
}

#[inline(always)]
pub fn stack_depth_prefix(stack_bb: i32) -> &'static str {
    if stack_bb > 0 && stack_bb <= 20 {
        "S15|"
    } else if stack_bb > 0 && stack_bb <= 45 {
        "S30|"
    } else {
        ""
    }
}

/** 4-tier tournament stack prefix (`15 / 25 / 45 / 100 BB`). */
#[inline(always)]
pub fn stack_depth_prefix_four_tier(stack_bb: i32) -> &'static str {
    if stack_bb > 0 && stack_bb <= 20 {
        "S15|"
    } else if stack_bb > 0 && stack_bb <= 35 {
        "S25|"
    } else if stack_bb > 0 && stack_bb <= 65 {
        "S45|"
    } else {
        ""
    }
}

/** Ordered list of stack prefixes to probe during lookup for 4-tier (`S15|`, `S25|`, `S45|`)
 * and 3-tier (`S15|`, `S30|`) multi-stack models before falling back to base `100 BB` keys. */
#[inline(always)]
pub fn stack_depth_candidates(stack_bb: i32) -> &'static [&'static str] {
    if stack_bb <= 0 || stack_bb > 65 {
        &[""]
    } else if stack_bb <= 20 {
        &["S15|", ""]
    } else if stack_bb <= 35 {
        &["S25|", "S30|", ""]
    } else if stack_bb <= 45 {
        &["S45|", "S30|", ""]
    } else {
        &["S45|", ""]
    }
}

/** Strips any known stack depth prefix (`S15|`, `S25|`, `S30|`, `S45|`). */
#[inline(always)]
pub fn strip_stack_prefix(key: &str) -> (&'static str, &str) {
    if let Some(r) = key.strip_prefix("S15|") {
        ("S15|", r)
    } else if let Some(r) = key.strip_prefix("S25|") {
        ("S25|", r)
    } else if let Some(r) = key.strip_prefix("S30|") {
        ("S30|", r)
    } else if let Some(r) = key.strip_prefix("S45|") {
        ("S45|", r)
    } else {
        ("", key)
    }
}

#[inline(always)]
pub fn mix_stack_prefix_hash(mut base_hash: u64, stack_prefix: &str) -> u64 {
    if stack_prefix.is_empty() {
        return base_hash;
    }
    for &b in stack_prefix.as_bytes() {
        base_hash = fnv1a_combine(base_hash, b);
    }
    base_hash
}

#[inline(always)]
pub fn mix_texture_hash(base_hash: u64, tex: char) -> u64 {
    fnv1a_combine(base_hash, tex as u8)
}

#[inline]
pub fn append_texture_to_key(key: &str, tex: char) -> String {
    if let Some(slash_idx) = key.find('/') {
        let mut out = String::with_capacity(key.len() + 1);
        out.push_str(&key[..slash_idx]);
        out.push(tex);
        out.push_str(&key[slash_idx..]);
        out
    } else {
        key.to_string()
    }
}

#[inline(always)]
pub fn action_to_char(a: u8) -> char {
    match a {
        FOLD => 'f',
        CALL_CHECK => 'c',
        RAISE_MIN => 'r',
        RAISE_THIRD_POT => 't',
        RAISE_HALF_POT => 'h',
        RAISE_POT => 'p',
        RAISE_OVERBET => 'o',
        ALL_IN => 'a',
        _ => 'x',
    }
}

/** Extracts the Hold'em street constant (`ROUND_PREFLOP..=ROUND_RIVER`) from an infoset key. */
#[inline(always)]
pub fn infoset_key_street(key: &str) -> u8 {
    let key = strip_stack_prefix(key).1;
    if key.starts_with("R:B")
        || key.contains("|R:B")
        || key.starts_with("R:E")
        || key.contains("|R:E")
    {
        ROUND_RIVER
    } else if key.starts_with("T:B")
        || key.contains("|T:B")
        || key.starts_with("T:E")
        || key.contains("|T:E")
    {
        ROUND_TURN
    } else if key.starts_with("F:B")
        || key.contains("|F:B")
        || key.starts_with("F:E")
        || key.contains("|F:E")
    {
        ROUND_FLOP
    } else {
        ROUND_PREFLOP
    }
}

#[inline(always)]
fn round_bucket_prefix(round: u8) -> &'static str {
    match round {
        ROUND_FLOP => "F:B",
        ROUND_TURN => "T:B",
        ROUND_RIVER => "R:B",
        _ => "X:B",
    }
}

#[inline(always)]
fn push_bucket_head(out: &mut String, prefix: &str, bucket: u8) {
    out.push_str(prefix);
    if bucket < 10 {
        out.push('0');
    }
    let _ = write!(out, "{bucket}");
    out.push('/');
}

#[inline(always)]
pub(crate) fn push_emd_bucket_head(out: &mut String, round: u8, bucket: u8) {
    let prefix = match round {
        ROUND_FLOP => "F:E",
        ROUND_TURN => "T:E",
        ROUND_RIVER => "R:E",
        _ => "X:E",
    };
    out.push_str(prefix);
    if bucket < 10 {
        out.push_str("00");
    } else if bucket < 100 {
        out.push('0');
    }
    let _ = write!(out, "{bucket}");
}

/** Generates compact K-Means + EMD (`:E000`..`:E199`) infoset key for a precomputed EMD bucket. */
#[inline]
pub fn get_holdem_infoset_key_emd_with_bucket<H: HistoryActions + ?Sized>(
    bucket: u8,
    round: u8,
    history: &H,
) -> String {
    let mut out = String::with_capacity(18);
    push_emd_bucket_head(&mut out, round, bucket);
    out.push('/');
    let r_idx = (round.saturating_sub(1)) as usize;
    for &a in history.actions_in_round(r_idx) {
        out.push(action_to_char(a));
    }
    out
}

/** Generates rich K-Means + EMD (`:E000`..`:E199`) infoset key retaining coarse prior-street history. */
#[inline]
pub fn get_holdem_infoset_key_rich_emd_with_bucket<H: HistoryActions + ?Sized>(
    bucket: u8,
    round: u8,
    history: &H,
) -> String {
    let mut out = String::with_capacity(38);
    if round != ROUND_RIVER {
        push_coarse_prefix(&mut out, "P:", history.actions_in_round(0));
        if round >= ROUND_TURN {
            push_coarse_prefix(&mut out, "F:", history.actions_in_round(1));
        }
    }
    push_emd_bucket_head(&mut out, round, bucket);
    out.push('/');
    let r_idx = (round.saturating_sub(1)) as usize;
    for &a in history.actions_in_round(r_idx) {
        out.push(action_to_char(a));
    }
    out
}

#[inline(always)]
fn push_coarse_prefix(out: &mut String, tag: &str, actions: &[u8]) {
    if !actions.is_empty() {
        out.push_str(tag);
        for &a in actions {
            out.push(action_to_char_coarse(a));
        }
        out.push('|');
    }
}

#[inline(always)]
fn format_compact_with_bucket(
    hole: &[Card; 2],
    bucket: u8,
    round: u8,
    round_history: &[u8],
    out: &mut String,
) {
    out.clear();
    if round == ROUND_PREFLOP {
        let (_, name) = preflop_bucket(hole[0], hole[1]);
        out.push_str("P:");
        out.push_str(name);
        out.push('/');
    } else {
        push_bucket_head(out, round_bucket_prefix(round), bucket);
    }
    for &a in round_history {
        out.push(action_to_char(a));
    }
}

#[inline(always)]
fn round_postflop_bucket(hole: &[Card; 2], board: &[Card], round: u8) -> u8 {
    if round == ROUND_PREFLOP {
        0
    } else {
        postflop_equity_bucket(hole, board) as u8
    }
}

/** Fast zero-allocation infoset key formatting into a reusable String buffer */
#[inline]
pub fn format_holdem_infoset_key_slice(
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    round_history: &[u8],
    out: &mut String,
) {
    let bucket = round_postflop_bucket(hole, board, round);
    format_compact_with_bucket(hole, bucket, round, round_history, out);
}

#[inline]
pub fn format_holdem_infoset_key<H: HistoryActions + ?Sized>(
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &H,
    out: &mut String,
) {
    let r_idx = (round.saturating_sub(1)) as usize;
    format_holdem_infoset_key_slice(hole, board, round, history.actions_in_round(r_idx), out);
}

/** Generates compact abstracted Information Set key for Texas Hold'em */
pub fn get_holdem_infoset_key<H: HistoryActions + ?Sized>(
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &H,
) -> String {
    let mut s = String::with_capacity(16);
    format_holdem_infoset_key(hole, board, round, history, &mut s);
    s
}

/** Generates compact Infoset key using a precomputed postflop bucket */
#[inline]
pub fn get_holdem_infoset_key_with_bucket<H: HistoryActions + ?Sized>(
    hole: &[Card; 2],
    bucket: u8,
    round: u8,
    history: &H,
) -> String {
    let mut out = String::with_capacity(16);
    let r_idx = (round.saturating_sub(1)) as usize;
    format_compact_with_bucket(
        hole,
        bucket,
        round,
        history.actions_in_round(r_idx),
        &mut out,
    );
    out
}

#[inline(always)]
pub fn action_to_char_coarse(a: u8) -> char {
    match a {
        FOLD => 'f',
        CALL_CHECK => 'c',
        _ => 'r',
    }
}

#[inline(always)]
fn format_rich_with_bucket<H: HistoryActions + ?Sized>(
    hole: &[Card; 2],
    bucket: u8,
    round: u8,
    history: &H,
    out: &mut String,
) {
    out.clear();
    if round == ROUND_PREFLOP {
        let (_, name) = preflop_bucket(hole[0], hole[1]);
        out.push_str("P:");
        out.push_str(name);
        out.push('/');
        for &a in history.actions_in_round(0) {
            out.push(action_to_char(a));
        }
    } else if round == ROUND_RIVER {
        /* Compact River: R:B<bucket>/<river_actions>
         * Eliminates the 11.8M combinatorial explosion on river while keeping
         * rich preflop/flop/turn context. Real-time Subgame Solver re-solves river. */
        push_bucket_head(out, "R:B", bucket);
        for &a in history.actions_in_round(3) {
            out.push(action_to_char(a));
        }
    } else {
        push_coarse_prefix(out, "P:", history.actions_in_round(0));
        if round >= ROUND_TURN {
            push_coarse_prefix(out, "F:", history.actions_in_round(1));
        }
        let round_code = if round == ROUND_FLOP { "F:B" } else { "T:B" };
        push_bucket_head(out, round_code, bucket);
        let r_idx = (round.saturating_sub(1)) as usize;
        for &a in history.actions_in_round(r_idx) {
            out.push(action_to_char(a));
        }
    }
}

/** Rich Information Set key formatting that retains full multi-street betting context across Preflop, Flop, Turn, and River.
 * Previous rounds use canonical coarse actions ('c' or 'r') to prevent combinatorial explosion,
 * while current round uses exact actions ('f', 'c', 'r', 't', 'h', 'a'). */
#[inline]
pub fn format_holdem_infoset_key_rich<H: HistoryActions + ?Sized>(
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &H,
    out: &mut String,
) {
    let bucket = round_postflop_bucket(hole, board, round);
    format_rich_with_bucket(hole, bucket, round, history, out);
}

pub fn get_holdem_infoset_key_rich<H: HistoryActions + ?Sized>(
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &H,
) -> String {
    let mut s = String::with_capacity(36);
    format_holdem_infoset_key_rich(hole, board, round, history, &mut s);
    s
}

/** Generates Rich Infoset key using a precomputed postflop bucket */
#[inline]
pub fn get_holdem_infoset_key_rich_with_bucket<H: HistoryActions + ?Sized>(
    hole: &[Card; 2],
    bucket: u8,
    round: u8,
    history: &H,
) -> String {
    let mut out = String::with_capacity(36);
    format_rich_with_bucket(hole, bucket, round, history, &mut out);
    out
}

/* ── Fast 64-bit Hash Infoset Keys (Zero-allocation FNV-1a) ───────────────── */

pub const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x100_0000_01b3;

#[inline(always)]
pub fn fnv1a_combine(mut hash: u64, byte: u8) -> u64 {
    hash ^= byte as u64;
    hash.wrapping_mul(FNV_PRIME)
}

#[inline(always)]
fn hash_compact_with_bucket(hole: &[Card; 2], bucket: u8, round: u8, round_history: &[u8]) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    h = fnv1a_combine(h, round);
    h = fnv1a_combine(h, b':');
    if round == ROUND_PREFLOP {
        let (idx, _) = preflop_bucket(hole[0], hole[1]);
        h = fnv1a_combine(h, (idx & 0xff) as u8);
        h = fnv1a_combine(h, ((idx >> 8) & 0xff) as u8);
    } else {
        h = fnv1a_combine(h, bucket);
    }
    h = fnv1a_combine(h, b'/');
    for &a in round_history {
        h = fnv1a_combine(h, a);
    }
    h
}

#[inline(always)]
fn hash_coarse_prefix(mut h: u64, tag: u8, actions: &[u8]) -> u64 {
    if !actions.is_empty() {
        h = fnv1a_combine(h, tag);
        for &a in actions {
            let byte = match a {
                FOLD => b'f',
                CALL_CHECK => b'c',
                _ => b'r',
            };
            h = fnv1a_combine(h, byte);
        }
        h = fnv1a_combine(h, b'|');
    }
    h
}

#[inline]
pub fn hash_holdem_infoset_key_slice(
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    round_history: &[u8],
) -> u64 {
    let bucket = round_postflop_bucket(hole, board, round);
    hash_compact_with_bucket(hole, bucket, round, round_history)
}

#[inline]
pub fn hash_holdem_infoset_key<H: HistoryActions + ?Sized>(
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &H,
) -> u64 {
    let r_idx = (round.saturating_sub(1)) as usize;
    hash_holdem_infoset_key_slice(hole, board, round, history.actions_in_round(r_idx))
}

#[inline]
pub fn hash_holdem_infoset_key_with_bucket<H: HistoryActions + ?Sized>(
    hole: &[Card; 2],
    bucket: u8,
    round: u8,
    history: &H,
) -> u64 {
    let b = if round == ROUND_PREFLOP {
        preflop_bucket(hole[0], hole[1]).0 as u8
    } else {
        bucket
    };
    hash_holdem_infoset_key_fast(b, round, history)
}

#[inline]
pub fn hash_holdem_infoset_key_rich<H: HistoryActions + ?Sized>(
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &H,
) -> u64 {
    let bucket = round_postflop_bucket(hole, board, round);
    hash_holdem_infoset_key_rich_with_bucket(hole, bucket, round, history)
}

#[inline]
pub fn hash_holdem_infoset_key_rich_with_bucket<H: HistoryActions + ?Sized>(
    hole: &[Card; 2],
    bucket: u8,
    round: u8,
    history: &H,
) -> u64 {
    let b = if round == ROUND_PREFLOP {
        preflop_bucket(hole[0], hole[1]).0 as u8
    } else {
        bucket
    };
    hash_holdem_infoset_key_rich_fast(b, round, history)
}

/** Ultra-fast precomputed-bucket FNV-1a hashes (where round 1 `bucket` is already `preflop_bucket.0 as u8`). */
#[inline(always)]
pub fn hash_holdem_infoset_key_fast<H: HistoryActions + ?Sized>(
    bucket: u8,
    round: u8,
    history: &H,
) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    h = fnv1a_combine(h, round);
    h = fnv1a_combine(h, b':');
    if round == ROUND_PREFLOP {
        h = fnv1a_combine(h, bucket);
        h = fnv1a_combine(h, 0);
    } else {
        h = fnv1a_combine(h, bucket);
    }
    h = fnv1a_combine(h, b'/');
    let r_idx = (round.saturating_sub(1)) as usize;
    for &a in history.actions_in_round(r_idx) {
        h = fnv1a_combine(h, a);
    }
    h
}

#[inline(always)]
pub fn hash_holdem_infoset_key_rich_fast<H: HistoryActions + ?Sized>(
    bucket: u8,
    round: u8,
    history: &H,
) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    if round == ROUND_PREFLOP {
        h = fnv1a_combine(h, ROUND_PREFLOP);
        h = fnv1a_combine(h, b':');
        h = fnv1a_combine(h, bucket);
        h = fnv1a_combine(h, 0);
        h = fnv1a_combine(h, b'/');
        for &a in history.actions_in_round(0) {
            h = fnv1a_combine(h, a);
        }
    } else if round == ROUND_RIVER {
        h = fnv1a_combine(h, ROUND_RIVER);
        h = fnv1a_combine(h, b':');
        h = fnv1a_combine(h, bucket);
        h = fnv1a_combine(h, b'/');
        for &a in history.actions_in_round(3) {
            h = fnv1a_combine(h, a);
        }
    } else {
        h = hash_coarse_prefix(h, b'P', history.actions_in_round(0));
        if round >= ROUND_TURN {
            h = hash_coarse_prefix(h, b'F', history.actions_in_round(1));
        }
        h = fnv1a_combine(h, round);
        h = fnv1a_combine(h, b':');
        h = fnv1a_combine(h, bucket);
        h = fnv1a_combine(h, b'/');
        let r_idx = (round.saturating_sub(1)) as usize;
        for &a in history.actions_in_round(r_idx) {
            h = fnv1a_combine(h, a);
        }
    }
    h
}

#[inline(always)]
pub fn char_to_action(c: u8) -> Option<u8> {
    match c {
        b'f' => Some(FOLD),
        b'c' => Some(CALL_CHECK),
        b'r' => Some(RAISE_MIN),
        b't' => Some(RAISE_THIRD_POT),
        b'h' => Some(RAISE_HALF_POT),
        b'p' => Some(RAISE_POT),
        b'o' => Some(RAISE_OVERBET),
        b'a' => Some(ALL_IN),
        _ => None,
    }
}

/** Reconstructs the exact 64-bit FNV-1a infoset hash from a formatted infoset key string
 * (both rich keys like `"P:rc|F:B39/c"` and compact keys like `"P:AKo/rc"` or `"R:B50/t"`),
 * matching `hash_holdem_infoset_key_rich_with_bucket` / `hash_holdem_infoset_key_with_bucket`. */
pub fn hash_from_infoset_key_str(key: &str) -> u64 {
    let (stack_prefix, rest) = strip_stack_prefix(key);

    let mut h = FNV_OFFSET_BASIS;
    let (prefix_str, main_part) = match rest.rsplit_once('|') {
        Some((p, m)) => (p, m),
        None => ("", rest),
    };

    if !prefix_str.is_empty() {
        for prefix in prefix_str.split('|') {
            if let Some(pf_acts) = prefix.strip_prefix("P:") {
                h = fnv1a_combine(h, b'P');
                for &b in pf_acts.as_bytes() {
                    h = fnv1a_combine(h, b);
                }
                h = fnv1a_combine(h, b'|');
            } else if let Some(f_acts) = prefix.strip_prefix("F:") {
                h = fnv1a_combine(h, b'F');
                for &b in f_acts.as_bytes() {
                    h = fnv1a_combine(h, b);
                }
                h = fnv1a_combine(h, b'|');
            }
        }
    }

    let (head, acts_str) = match main_part.split_once('/') {
        Some(pair) => pair,
        None => return mix_stack_prefix_hash(h, stack_prefix),
    };

    let mut tex_char: Option<char> = None;
    if let Some(pf_name) = head.strip_prefix("P:") {
        h = fnv1a_combine(h, ROUND_PREFLOP);
        h = fnv1a_combine(h, b':');
        let idx = preflop_bucket_from_name(pf_name).unwrap_or(0);
        h = fnv1a_combine(h, (idx & 0xff) as u8);
        h = fnv1a_combine(h, ((idx >> 8) & 0xff) as u8);
    } else {
        let round = if head.starts_with("F:") {
            ROUND_FLOP
        } else if head.starts_with("T:") {
            ROUND_TURN
        } else if head.starts_with("R:") {
            ROUND_RIVER
        } else {
            0u8
        };
        h = fnv1a_combine(h, round);
        if let Some(e_raw) = head.split(":E").nth(1) {
            h = fnv1a_combine(h, b'E');
            let bucket = e_raw.parse::<u8>().unwrap_or(0);
            h = fnv1a_combine(h, bucket);
        } else {
            h = fnv1a_combine(h, b':');
            let b_raw = head.split(":B").nth(1).unwrap_or("0");
            let b_str = if let Some(last_c) = b_raw.chars().last() {
                if matches!(last_c, 'd' | 'w' | 'p' | 'm' | 'c' | 'x') {
                    tex_char = Some(last_c);
                    &b_raw[..b_raw.len() - 1]
                } else {
                    b_raw
                }
            } else {
                b_raw
            };
            let bucket = b_str.parse::<u8>().unwrap_or(0);
            h = fnv1a_combine(h, bucket);
        }
    }

    h = fnv1a_combine(h, b'/');
    for &c in acts_str.as_bytes() {
        if let Some(a) = char_to_action(c) {
            h = fnv1a_combine(h, a);
        }
    }
    if let Some(tc) = tex_char {
        h = mix_texture_hash(h, tc);
    }
    mix_stack_prefix_hash(h, stack_prefix)
}
