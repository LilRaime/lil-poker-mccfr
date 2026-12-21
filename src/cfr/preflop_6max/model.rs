/*! Compact Binary Storage, Interpolation, Action Mapping & Reach Priors for 6-Max Preflop. */

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use super::{
    DEFAULT_PREFLOP_6MAX_PATH, PF6_ALL_IN, PF6_CALL, PF6_FOLD, PF6_NUM_ACTIONS, PF6_RAISE,
    PF6_SEAT_NAMES, Preflop6MaxLine, postflop_order,
};
use crate::{
    PokerError, PokerResult,
    cfr::abstraction::{PreflopHand, preflop_strength_tier},
    game::config::{
        ALL_IN, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_PREFLOP_BUCKETS, RAISE_HALF_POT,
        RAISE_MIN, RAISE_THIRD_POT,
    },
};

/** Magic header identifying standalone 6-max preflop binary strategy files (`LP6M0001`). */
pub const PREFLOP_6MAX_MAGIC: &[u8; 8] = b"LP6M0001";
const PREFLOP_6MAX_VERSION: u32 = 1;
const MAX_PF6_ENTRIES: usize = 20_000_000;
const MAX_PF6_STACKS: usize = 64;

/** Quantizes `[f64; 4]` probabilities into largest-remainder `u16` fixed-point units (`sum <= u16::MAX`). */
pub(super) fn quantize_pf6_probs(probs: &[f64; PF6_NUM_ACTIONS]) -> [u16; PF6_NUM_ACTIONS] {
    let mut clean = [0.0f64; PF6_NUM_ACTIONS];
    let mut sum = 0.0f64;
    for (dst, &src) in clean.iter_mut().zip(probs.iter()) {
        let v = if src.is_finite() && src > 0.0 {
            src
        } else {
            0.0
        };
        *dst = v;
        sum += v;
    }
    if sum <= 1e-12 {
        return [0; PF6_NUM_ACTIONS];
    }

    let scale = f64::from(u16::MAX) / sum;
    let mut floors = [0u16; PF6_NUM_ACTIONS];
    let mut rems = [(0.0f64, 0usize); PF6_NUM_ACTIONS];
    let mut floored_sum = 0u32;

    for i in 0..PF6_NUM_ACTIONS {
        let scaled = clean[i] * scale;
        let base = scaled.floor().clamp(0.0, f64::from(u16::MAX)) as u16;
        floors[i] = base;
        floored_sum += u32::from(base);
        rems[i] = (scaled - f64::from(base), i);
    }

    let mut leftover = u32::from(u16::MAX).saturating_sub(floored_sum);
    rems.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, idx) in rems {
        if leftover == 0 {
            break;
        }
        if floors[idx] < u16::MAX && clean[idx] > 0.0 {
            floors[idx] += 1;
            leftover -= 1;
        }
    }
    floors
}

#[inline]
fn dequantize_pf6_probs(q: [u16; PF6_NUM_ACTIONS]) -> [f64; PF6_NUM_ACTIONS] {
    let inv = 1.0 / f64::from(u16::MAX);
    [
        f64::from(q[0]) * inv,
        f64::from(q[1]) * inv,
        f64::from(q[2]) * inv,
        f64::from(q[3]) * inv,
    ]
}

/** Parameters for mapping a 4-action 6-max preflop distribution into 8 Hold'em engine actions. */
#[derive(Debug, Clone, Copy)]
pub struct Pf6ActionMapRequest<'a> {
    pub probs4: [f64; PF6_NUM_ACTIONS],
    pub seat: u8,
    pub line: &'a Preflop6MaxLine,
    pub to_call: i32,
    pub current_bet: i32,
    pub bb: i32,
    pub eff_chips: i32,
    pub hand_169: usize,
}

/** Compact sorted Structure-of-Arrays runtime table for 6-max preflop strategies. */
#[derive(Clone, Debug)]
pub struct Preflop6MaxModel {
    stacks_bb: Vec<u16>,
    hashes: Box<[u64]>,
    probs: Box<[[u16; PF6_NUM_ACTIONS]]>,
}

impl Preflop6MaxModel {
    /** Creates an empty 6-max preflop model. */
    pub fn empty() -> Self {
        Self {
            stacks_bb: Vec::new(),
            hashes: Box::default(),
            probs: Box::default(),
        }
    }

    /** Constructs a model from entries already sorted and deduplicated by infoset hash. */
    pub(super) fn from_sorted_entries(
        stacks_bb: Vec<u16>,
        entries: Vec<(u64, [u16; PF6_NUM_ACTIONS])>,
    ) -> Self {
        let mut hashes = Vec::with_capacity(entries.len());
        let mut probs = Vec::with_capacity(entries.len());
        for (h, p) in entries {
            hashes.push(h);
            probs.push(p);
        }
        Self {
            stacks_bb,
            hashes: hashes.into_boxed_slice(),
            probs: probs.into_boxed_slice(),
        }
    }

    /** Total number of stored infosets across all stack depths. */
    #[inline]
    pub fn len(&self) -> usize {
        self.hashes.len()
    }

    /** Whether the model holds no infosets. */
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }

    /** Trained stack depths in ascending order (big blinds). */
    #[inline]
    pub fn stacks_bb(&self) -> &[u16] {
        &self.stacks_bb
    }

    /** Resident memory footprint in bytes. */
    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.hashes.len() * (std::mem::size_of::<u64>() + PF6_NUM_ACTIONS * 2)
            + self.stacks_bb.len() * std::mem::size_of::<u16>()
    }

    /** Resident memory footprint in MiB. */
    #[inline]
    pub fn ram_mb(&self) -> f64 {
        self.ram_bytes() as f64 / (1024.0 * 1024.0)
    }

    /** Iterates over dequantized `[Fold, Call/Limp, Raise, All-In]` probability rows. */
    #[inline]
    pub fn iter_probs(&self) -> impl Iterator<Item = [f64; PF6_NUM_ACTIONS]> + '_ {
        self.probs.iter().map(|&q| dequantize_pf6_probs(q))
    }

    /** Atomically writes the model to `path` in `LP6M0001` binary format. */
    pub fn save_to_file(&self, path: &str) -> PokerResult<()> {
        let target = Path::new(path);
        if let Some(parent) = target.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let tmp_path = format!("{path}.tmp");
        {
            let file = File::create(&tmp_path)?;
            let mut writer = BufWriter::new(file);
            writer.write_all(PREFLOP_6MAX_MAGIC)?;
            writer.write_all(&PREFLOP_6MAX_VERSION.to_le_bytes())?;
            writer.write_all(&(self.stacks_bb.len() as u16).to_le_bytes())?;
            for &s in &self.stacks_bb {
                writer.write_all(&s.to_le_bytes())?;
            }
            writer.write_all(&(self.hashes.len() as u64).to_le_bytes())?;
            for &h in &self.hashes {
                writer.write_all(&h.to_le_bytes())?;
            }
            for &row in &self.probs {
                for &v in &row {
                    writer.write_all(&v.to_le_bytes())?;
                }
            }
            writer.flush()?;
        }
        std::fs::rename(&tmp_path, target)?;
        Ok(())
    }

    /** Loads and validates a `LP6M0001` binary model from `path`. */
    pub fn load_from_file(path: &str) -> PokerResult<Self> {
        let invalid = |detail: String| PokerError::InvalidFormat {
            path: path.to_string(),
            detail,
        };
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);

        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != PREFLOP_6MAX_MAGIC {
            return Err(invalid("unexpected magic header".to_string()));
        }

        let mut u32_buf = [0u8; 4];
        reader.read_exact(&mut u32_buf)?;
        let version = u32::from_le_bytes(u32_buf);
        if version != PREFLOP_6MAX_VERSION {
            return Err(invalid(format!("unsupported version {version}")));
        }

        let mut u16_buf = [0u8; 2];
        reader.read_exact(&mut u16_buf)?;
        let num_stacks = usize::from(u16::from_le_bytes(u16_buf));
        if num_stacks == 0 || num_stacks > MAX_PF6_STACKS {
            return Err(invalid(format!("invalid stack count {num_stacks}")));
        }

        let mut stacks_bb = Vec::with_capacity(num_stacks);
        for _ in 0..num_stacks {
            reader.read_exact(&mut u16_buf)?;
            stacks_bb.push(u16::from_le_bytes(u16_buf));
        }

        let mut u64_buf = [0u8; 8];
        reader.read_exact(&mut u64_buf)?;
        let count_u64 = u64::from_le_bytes(u64_buf);
        if count_u64 > MAX_PF6_ENTRIES as u64 {
            return Err(invalid(format!("entry count {count_u64} exceeds limit")));
        }
        let count = count_u64 as usize;

        let mut hashes = Vec::with_capacity(count);
        let mut prev_h = None;
        for _ in 0..count {
            reader.read_exact(&mut u64_buf)?;
            let h = u64::from_le_bytes(u64_buf);
            if let Some(prev) = prev_h
                && h <= prev
            {
                return Err(invalid("hashes are not strictly sorted".to_string()));
            }
            prev_h = Some(h);
            hashes.push(h);
        }

        let mut probs = Vec::with_capacity(count);
        let mut row_buf = [0u8; PF6_NUM_ACTIONS * 2];
        for _ in 0..count {
            reader.read_exact(&mut row_buf)?;
            let row = [
                u16::from_le_bytes([row_buf[0], row_buf[1]]),
                u16::from_le_bytes([row_buf[2], row_buf[3]]),
                u16::from_le_bytes([row_buf[4], row_buf[5]]),
                u16::from_le_bytes([row_buf[6], row_buf[7]]),
            ];
            probs.push(row);
        }

        Ok(Self {
            stacks_bb,
            hashes: hashes.into_boxed_slice(),
            probs: probs.into_boxed_slice(),
        })
    }

    /** Loads a model from `path` if the file exists and validates cleanly. */
    pub fn load_if_exists(path: &str) -> Option<Self> {
        if path.is_empty() || !Path::new(path).exists() {
            return None;
        }
        Self::load_from_file(path).ok()
    }

    /** Loads the default `models/holdem_6max_preflop.cbin` model if present on disk. */
    pub fn load_default() -> Option<Self> {
        Self::load_if_exists(DEFAULT_PREFLOP_6MAX_PATH)
    }

    /** Exact binary-search lookup for a specific trained `stack_bb`. */
    #[inline]
    pub fn lookup_exact(
        &self,
        stack_bb: u16,
        seat: u8,
        hand_169: usize,
        line: &Preflop6MaxLine,
    ) -> Option<[f64; PF6_NUM_ACTIONS]> {
        let h = line.hash_infoset(stack_bb, seat, hand_169);
        let idx = self.hashes.binary_search(&h).ok()?;
        Some(dequantize_pf6_probs(self.probs[idx]))
    }

    fn simplify_line_trim_callers(line: &Preflop6MaxLine) -> Option<Preflop6MaxLine> {
        let last_r_idx = line.last_raiser_index();
        let mut out = Preflop6MaxLine::new();
        let mut callers_kept = 0u8;
        for (idx, (s, act)) in line.iter().enumerate() {
            if act == PF6_CALL {
                let after_last_raise = last_r_idx.is_none_or(|r| idx > r);
                if after_last_raise && callers_kept >= 1 {
                    continue;
                }
                if idx == 0 || after_last_raise {
                    out.push(s, act);
                    callers_kept = callers_kept.saturating_add(1);
                }
            } else {
                out.push(s, act);
            }
        }
        if out.len() < line.len() {
            Some(out)
        } else {
            None
        }
    }

    fn simplify_line_map_early_limp(
        line: &Preflop6MaxLine,
        hero_seat: u8,
    ) -> Option<Preflop6MaxLine> {
        if hero_seat != 5 {
            return None;
        }
        let mut out = Preflop6MaxLine::new();
        let mut changed = false;
        let mut seen_raise = false;
        for (s, act) in line.iter() {
            if act == PF6_RAISE || act == PF6_ALL_IN {
                seen_raise = true;
                out.push(s, act);
            } else if !seen_raise && act == PF6_CALL && s < 4 {
                /* Proxy off-tree early-position open-limp to SB limp seat (`4`) for BB iso-raises. */
                out.push(4, PF6_CALL);
                changed = true;
            } else {
                out.push(s, act);
            }
        }
        changed.then_some(out)
    }

    fn lookup_exact_with_fallback(
        &self,
        stack_bb: u16,
        seat: u8,
        hand_169: usize,
        line: &Preflop6MaxLine,
    ) -> Option<[f64; PF6_NUM_ACTIONS]> {
        if let Some(p) = self.lookup_exact(stack_bb, seat, hand_169, line) {
            return Some(p);
        }
        if let Some(trimmed) = Self::simplify_line_trim_callers(line)
            && let Some(p) = self.lookup_exact(stack_bb, seat, hand_169, &trimmed)
        {
            return Some(p);
        }
        if let Some(mapped) = Self::simplify_line_map_early_limp(line, seat)
            && let Some(p) = self.lookup_exact(stack_bb, seat, hand_169, &mapped)
        {
            return Some(p);
        }
        if let Some(r_idx) = line.last_raiser_index()
            && let Some((r_seat, r_act)) = line.get(r_idx)
        {
            let mut single = Preflop6MaxLine::new();
            single.push(r_seat, r_act);
            if single != *line
                && let Some(p) = self.lookup_exact(stack_bb, seat, hand_169, &single)
            {
                return Some(p);
            }
        }
        None
    }

    /** Stack-interpolated lookup across neighboring trained stack depths with line-trimming fallback. */
    pub fn lookup_interpolated(
        &self,
        eff_stack_bb: i32,
        seat: u8,
        hand_169: usize,
        line: &Preflop6MaxLine,
    ) -> Option<[f64; PF6_NUM_ACTIONS]> {
        if self.stacks_bb.is_empty() || seat >= 6 || hand_169 >= NUM_PREFLOP_BUCKETS {
            return None;
        }
        let target = eff_stack_bb.clamp(1, i32::from(u16::MAX)) as u16;
        let pos = self.stacks_bb.partition_point(|&s| s < target);
        if pos == 0 {
            return self.lookup_exact_with_fallback(self.stacks_bb[0], seat, hand_169, line);
        }
        if pos >= self.stacks_bb.len() {
            return self.lookup_exact_with_fallback(
                self.stacks_bb[self.stacks_bb.len() - 1],
                seat,
                hand_169,
                line,
            );
        }
        let lo_s = self.stacks_bb[pos - 1];
        let hi_s = self.stacks_bb[pos];
        if hi_s == target {
            return self.lookup_exact_with_fallback(hi_s, seat, hand_169, line);
        }
        let lo_p = self.lookup_exact_with_fallback(lo_s, seat, hand_169, line);
        let hi_p = self.lookup_exact_with_fallback(hi_s, seat, hand_169, line);
        match (lo_p, hi_p) {
            (Some(a), Some(b)) => {
                let w_hi = f64::from(target - lo_s) / f64::from((hi_s - lo_s).max(1));
                let w_lo = 1.0 - w_hi;
                Some([
                    a[0] * w_lo + b[0] * w_hi,
                    a[1] * w_lo + b[1] * w_hi,
                    a[2] * w_lo + b[2] * w_hi,
                    a[3] * w_lo + b[3] * w_hi,
                ])
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /**
     * Maps 4-action 6-max preflop probabilities onto the 8-action Hold'em engine space
     * using exact `protocol.rs` preflop sizing slots and oversized live-bet protection.
     */
    pub fn map_probs_to_holdem_actions(req: &Pf6ActionMapRequest<'_>) -> [f64; HOLDEM_NUM_ACTIONS] {
        let mut out = [0.0f64; HOLDEM_NUM_ACTIONS];
        out[FOLD as usize] = req.probs4[PF6_FOLD as usize].max(0.0);
        out[CALL_CHECK as usize] = req.probs4[PF6_CALL as usize].max(0.0);
        out[ALL_IN as usize] = req.probs4[PF6_ALL_IN as usize].max(0.0);

        let raise_level = req.line.raise_level();
        let callers = req.line.callers_since_last_raise();
        let is_oop = req
            .line
            .last_raiser()
            .is_some_and(|lr| postflop_order(req.seat) < postflop_order(lr));
        let raise_slot = if raise_level == 0 {
            if callers >= 2 {
                RAISE_HALF_POT
            } else if req.seat == 4 || callers == 1 {
                RAISE_THIRD_POT
            } else {
                RAISE_MIN
            }
        } else if raise_level == 1 {
            if callers >= 1 {
                RAISE_HALF_POT
            } else if is_oop {
                RAISE_THIRD_POT
            } else {
                RAISE_MIN
            }
        } else if is_oop {
            RAISE_THIRD_POT
        } else {
            RAISE_MIN
        };
        out[raise_slot as usize] = req.probs4[PF6_RAISE as usize].max(0.0);

        /* Adjust defense against oversized off-tree live raises. */
        if req.to_call > 0 && req.eff_chips > req.to_call && req.bb > 0 {
            let actual_bet_bb = f64::from(req.current_bet.max(req.to_call)) / f64::from(req.bb);
            let expected_bet_bb = match raise_level {
                1 => 2.3,
                2 => 8.0,
                _ => 22.0,
            };
            let tier = preflop_strength_tier(req.hand_169);
            if raise_level >= 1 && actual_bet_bb > expected_bet_bb * 1.45 && tier >= 3 {
                let excess_fold =
                    ((actual_bet_bb / expected_bet_bb - 1.35) * 0.45).clamp(0.0, 0.75);
                let shift = out[CALL_CHECK as usize] * excess_fold;
                out[CALL_CHECK as usize] -= shift;
                out[FOLD as usize] += shift;
                if tier >= 5 {
                    let bluff_trim = out[raise_slot as usize] * excess_fold;
                    out[raise_slot as usize] -= bluff_trim;
                    out[FOLD as usize] += bluff_trim;
                }
            }
        }

        let sum: f64 = out.iter().sum();
        if sum > 1e-12 {
            let inv = 1.0 / sum;
            for v in &mut out {
                *v *= inv;
            }
        }
        out
    }

    /**
     * Computes Bayesian 169-hand preflop reach weights for `target_seat` from the
     * recorded 6-max preflop action line. Returns `None` if `target_seat` did not act.
     */
    pub fn compute_seat_reach_priors(
        &self,
        eff_stack_bb: i32,
        target_seat: u8,
        line: &Preflop6MaxLine,
    ) -> Option<[f64; NUM_PREFLOP_BUCKETS]> {
        let mut weights = [1.0f64; NUM_PREFLOP_BUCKETS];
        let mut matched_any = false;
        for idx in 0..line.len() {
            let Some((actor, act)) = line.get(idx) else {
                continue;
            };
            if actor != target_seat {
                continue;
            }
            let prefix = line.prefix(idx);
            let mut applied_here = false;
            for (hand, slot) in weights.iter_mut().enumerate() {
                if let Some(p4) = self.lookup_interpolated(eff_stack_bb, actor, hand, &prefix) {
                    *slot *= p4[act as usize].max(0.01);
                    applied_here = true;
                }
            }
            if applied_here {
                matched_any = true;
            }
        }
        if !matched_any {
            return None;
        }
        let max_w = weights.iter().copied().fold(0.0f64, f64::max);
        if max_w > 1e-12 {
            let inv = 1.0 / max_w;
            for w in &mut weights {
                *w = (*w * inv).max(0.01);
            }
        }
        Some(weights)
    }

    /** Formats combo-weighted opening, defend, 3-bet, and squeeze summary charts for `stack_bb`. */
    pub fn format_chart_summary(&self, stack_bb: u16) -> String {
        type Scenario<'a> = (&'a str, u8, &'a [(u8, u8)]);
        let mut out = String::new();
        let _ = writeln!(out, "=== 6-Max Preflop Chart ({stack_bb} BB) ===");
        out.push_str("  RFI (unopened):\n");
        for seat in 0u8..5 {
            let empty = Preflop6MaxLine::new();
            let (mut call_w, mut raise_w, mut jam_w, mut total_w) = (0.0, 0.0, 0.0, 0.0);
            for h in 0..NUM_PREFLOP_BUCKETS {
                let c = combo_count(h);
                if let Some(p) = self.lookup_exact(stack_bb, seat, h, &empty) {
                    call_w += c * p[PF6_CALL as usize];
                    raise_w += c * p[PF6_RAISE as usize];
                    jam_w += c * p[PF6_ALL_IN as usize];
                    total_w += c;
                }
            }
            if total_w > 0.0 {
                let inv = 100.0 / total_w;
                let _ = writeln!(
                    out,
                    "    {:>3}: raise={:>5.1}%  jam={:>5.1}%  limp={:>5.1}%  vpip={:>5.1}%",
                    PF6_SEAT_NAMES[seat as usize],
                    raise_w * inv,
                    jam_w * inv,
                    call_w * inv,
                    (raise_w + jam_w + call_w) * inv
                );
            }
        }

        let scenarios: [Scenario<'_>; 4] = [
            ("BB vs UTG open", 5, &[(0, PF6_RAISE)]),
            ("BB vs BTN open", 5, &[(3, PF6_RAISE)]),
            ("SB vs BTN open", 4, &[(3, PF6_RAISE)]),
            ("BTN vs UTG+CO", 3, &[(0, PF6_RAISE), (2, PF6_CALL)]),
        ];
        out.push_str("  Facing Raise:\n");
        for (label, hero_seat, events) in scenarios {
            let mut line = Preflop6MaxLine::new();
            for &(s, a) in events {
                line.push(s, a);
            }
            let (mut fold_w, mut call_w, mut raise_w, mut jam_w, mut total_w) =
                (0.0, 0.0, 0.0, 0.0, 0.0);
            for h in 0..NUM_PREFLOP_BUCKETS {
                let c = combo_count(h);
                if let Some(p) = self.lookup_exact(stack_bb, hero_seat, h, &line) {
                    fold_w += c * p[PF6_FOLD as usize];
                    call_w += c * p[PF6_CALL as usize];
                    raise_w += c * p[PF6_RAISE as usize];
                    jam_w += c * p[PF6_ALL_IN as usize];
                    total_w += c;
                }
            }
            if total_w > 0.0 {
                let inv = 100.0 / total_w;
                let _ = writeln!(
                    out,
                    "    {label:<15}: fold={:>5.1}%  call={:>5.1}%  3bet={:>5.1}%  jam={:>5.1}%",
                    fold_w * inv,
                    call_w * inv,
                    raise_w * inv,
                    jam_w * inv
                );
            }
        }
        out
    }
}

#[inline]
const fn combo_count(hand_169: usize) -> f64 {
    let pf = PreflopHand(hand_169);
    if pf.is_pair() {
        6.0
    } else if pf.is_suited() {
        4.0
    } else {
        12.0
    }
}
