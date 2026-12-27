/*! Compact Binary Storage, Interpolation, Action Mapping & Reach Priors for HU Preflop. */

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use super::{
    DEFAULT_PREFLOP_HU_PATH, PFHU_ALL_IN, PFHU_CALL, PFHU_FOLD, PFHU_NUM_ACTIONS, PFHU_RAISE_LARGE,
    PFHU_RAISE_SMALL, PreflopHuLine,
};
use crate::{
    PokerError, PokerResult,
    cfr::abstraction::{PreflopHand, preflop_strength_tier},
    game::config::{
        ALL_IN, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_PREFLOP_BUCKETS, RAISE_HALF_POT,
        RAISE_MIN, RAISE_THIRD_POT,
    },
};

/** Magic header identifying standalone Heads-Up preflop binary strategy files (`LPHU0001`). */
pub const PREFLOP_HU_MAGIC: &[u8; 8] = b"LPHU0001";
const PREFLOP_HU_VERSION: u32 = 1;
const MAX_PFHU_ENTRIES: usize = 5_000_000;
const MAX_PFHU_STACKS: usize = 64;

/** Quantizes `[f64; 5]` probabilities into largest-remainder `u16` fixed-point units (`sum <= u16::MAX`). */
pub(super) fn quantize_pfhu_probs(probs: &[f64; PFHU_NUM_ACTIONS]) -> [u16; PFHU_NUM_ACTIONS] {
    let mut clean = [0.0f64; PFHU_NUM_ACTIONS];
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
        return [0; PFHU_NUM_ACTIONS];
    }

    let scale = f64::from(u16::MAX) / sum;
    let mut floors = [0u16; PFHU_NUM_ACTIONS];
    let mut rems = [(0.0f64, 0usize); PFHU_NUM_ACTIONS];
    let mut floored_sum = 0u32;

    for i in 0..PFHU_NUM_ACTIONS {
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
fn dequantize_pfhu_probs(q: [u16; PFHU_NUM_ACTIONS]) -> [f64; PFHU_NUM_ACTIONS] {
    let inv = 1.0 / f64::from(u16::MAX);
    [
        f64::from(q[0]) * inv,
        f64::from(q[1]) * inv,
        f64::from(q[2]) * inv,
        f64::from(q[3]) * inv,
        f64::from(q[4]) * inv,
    ]
}

/** Parameters for mapping a 5-action HU preflop distribution into 8 Hold'em engine actions. */
#[derive(Debug, Clone, Copy)]
pub struct PfHuActionMapRequest<'a> {
    pub probs5: [f64; PFHU_NUM_ACTIONS],
    pub line: &'a PreflopHuLine,
    pub to_call: i32,
    pub current_bet: i32,
    pub bb: i32,
    pub eff_chips: i32,
    pub hand_169: usize,
}

/** Compact sorted Structure-of-Arrays runtime table for Heads-Up preflop strategies. */
#[derive(Clone, Debug)]
pub struct PreflopHuModel {
    stacks_bb: Vec<u16>,
    hashes: Box<[u64]>,
    probs: Box<[[u16; PFHU_NUM_ACTIONS]]>,
}

impl PreflopHuModel {
    /** Creates an empty Heads-Up preflop model. */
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
        entries: Vec<(u64, [u16; PFHU_NUM_ACTIONS])>,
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
        self.hashes.len() * (std::mem::size_of::<u64>() + PFHU_NUM_ACTIONS * 2)
            + self.stacks_bb.len() * std::mem::size_of::<u16>()
    }

    /** Resident memory footprint in MiB. */
    #[inline]
    pub fn ram_mb(&self) -> f64 {
        self.ram_bytes() as f64 / (1024.0 * 1024.0)
    }

    /** Iterates over dequantized `[Fold, Call/Limp, RaiseSm, RaiseLg, All-In]` rows. */
    #[inline]
    pub fn iter_probs(&self) -> impl Iterator<Item = [f64; PFHU_NUM_ACTIONS]> + '_ {
        self.probs.iter().map(|&q| dequantize_pfhu_probs(q))
    }

    /** Atomically writes the model to `path` in `LPHU0001` binary format. */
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
            writer.write_all(PREFLOP_HU_MAGIC)?;
            writer.write_all(&PREFLOP_HU_VERSION.to_le_bytes())?;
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

    /** Loads and validates a `LPHU0001` binary model from `path`. */
    pub fn load_from_file(path: &str) -> PokerResult<Self> {
        let invalid = |detail: String| PokerError::InvalidFormat {
            path: path.to_string(),
            detail,
        };
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);

        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != PREFLOP_HU_MAGIC {
            return Err(invalid("unexpected magic header".to_string()));
        }

        let mut u32_buf = [0u8; 4];
        reader.read_exact(&mut u32_buf)?;
        let version = u32::from_le_bytes(u32_buf);
        if version != PREFLOP_HU_VERSION {
            return Err(invalid(format!("unsupported version {version}")));
        }

        let mut u16_buf = [0u8; 2];
        reader.read_exact(&mut u16_buf)?;
        let num_stacks = usize::from(u16::from_le_bytes(u16_buf));
        if num_stacks == 0 || num_stacks > MAX_PFHU_STACKS {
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
        if count_u64 > MAX_PFHU_ENTRIES as u64 {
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
        let mut row_buf = [0u8; PFHU_NUM_ACTIONS * 2];
        for _ in 0..count {
            reader.read_exact(&mut row_buf)?;
            let row = [
                u16::from_le_bytes([row_buf[0], row_buf[1]]),
                u16::from_le_bytes([row_buf[2], row_buf[3]]),
                u16::from_le_bytes([row_buf[4], row_buf[5]]),
                u16::from_le_bytes([row_buf[6], row_buf[7]]),
                u16::from_le_bytes([row_buf[8], row_buf[9]]),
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

    /** Loads the default `models/holdem_hu_preflop.cbin` model if present on disk. */
    pub fn load_default() -> Option<Self> {
        Self::load_if_exists(DEFAULT_PREFLOP_HU_PATH)
    }

    /** Exact binary-search lookup for a specific trained `stack_bb`. */
    #[inline]
    pub fn lookup_exact(
        &self,
        stack_bb: u16,
        player: u8,
        hand_169: usize,
        line: &PreflopHuLine,
    ) -> Option<[f64; PFHU_NUM_ACTIONS]> {
        let h = line.hash_infoset(stack_bb, player, hand_169);
        let idx = self.hashes.binary_search(&h).ok()?;
        Some(dequantize_pfhu_probs(self.probs[idx]))
    }

    fn lookup_exact_with_fallback(
        &self,
        stack_bb: u16,
        player: u8,
        hand_169: usize,
        line: &PreflopHuLine,
    ) -> Option<[f64; PFHU_NUM_ACTIONS]> {
        if let Some(p) = self.lookup_exact(stack_bb, player, hand_169, line) {
            return Some(p);
        }
        if let Some(last_idx) = line.last_raiser_index()
            && let Some(last_act) = line.get(last_idx)
        {
            if last_act == PFHU_RAISE_LARGE || last_act == PFHU_RAISE_SMALL {
                let mut swapped = *line;
                let alt = if last_act == PFHU_RAISE_LARGE {
                    PFHU_RAISE_SMALL
                } else {
                    PFHU_RAISE_LARGE
                };
                swapped.set_action(last_idx, alt);
                if let Some(p) = self.lookup_exact(stack_bb, player, hand_169, &swapped) {
                    return Some(p);
                }
            }
            if last_act != PFHU_ALL_IN {
                let mut jammed = *line;
                jammed.set_action(last_idx, PFHU_ALL_IN);
                if let Some(p) = self.lookup_exact(stack_bb, player, hand_169, &jammed) {
                    return Some(p);
                }
            }
            if player == 1 {
                let mut single = PreflopHuLine::new();
                single.push(last_act);
                if single != *line
                    && let Some(p) = self.lookup_exact(stack_bb, player, hand_169, &single)
                {
                    return Some(p);
                }
                if last_act != PFHU_ALL_IN {
                    let mut single_sm = PreflopHuLine::new();
                    single_sm.push(PFHU_RAISE_SMALL);
                    if let Some(p) = self.lookup_exact(stack_bb, player, hand_169, &single_sm) {
                        return Some(p);
                    }
                }
            } else {
                let mut pair = PreflopHuLine::new();
                pair.push(PFHU_RAISE_SMALL);
                pair.push(last_act);
                if pair != *line
                    && let Some(p) = self.lookup_exact(stack_bb, player, hand_169, &pair)
                {
                    return Some(p);
                }
                if last_act != PFHU_ALL_IN {
                    let mut pair_sm = PreflopHuLine::new();
                    pair_sm.push(PFHU_RAISE_SMALL);
                    pair_sm.push(PFHU_RAISE_SMALL);
                    if let Some(p) = self.lookup_exact(stack_bb, player, hand_169, &pair_sm) {
                        return Some(p);
                    }
                }
            }
        }
        None
    }

    /** Stack-interpolated lookup across neighboring trained stack depths with line fallback. */
    pub fn lookup_interpolated(
        &self,
        eff_stack_bb: i32,
        player: u8,
        hand_169: usize,
        line: &PreflopHuLine,
    ) -> Option<[f64; PFHU_NUM_ACTIONS]> {
        if self.stacks_bb.is_empty() || player >= 2 || hand_169 >= NUM_PREFLOP_BUCKETS {
            return None;
        }
        let target = eff_stack_bb.clamp(1, i32::from(u16::MAX)) as u16;
        let pos = self.stacks_bb.partition_point(|&s| s < target);
        if pos == 0 {
            return self.lookup_exact_with_fallback(self.stacks_bb[0], player, hand_169, line);
        }
        if pos >= self.stacks_bb.len() {
            return self.lookup_exact_with_fallback(
                self.stacks_bb[self.stacks_bb.len() - 1],
                player,
                hand_169,
                line,
            );
        }
        let lo_s = self.stacks_bb[pos - 1];
        let hi_s = self.stacks_bb[pos];
        if hi_s == target {
            return self.lookup_exact_with_fallback(hi_s, player, hand_169, line);
        }
        let lo_p = self.lookup_exact_with_fallback(lo_s, player, hand_169, line);
        let hi_p = self.lookup_exact_with_fallback(hi_s, player, hand_169, line);
        match (lo_p, hi_p) {
            (Some(a), Some(b)) => {
                let w_hi = f64::from(target - lo_s) / f64::from((hi_s - lo_s).max(1));
                let w_lo = 1.0 - w_hi;
                Some([
                    a[0] * w_lo + b[0] * w_hi,
                    a[1] * w_lo + b[1] * w_hi,
                    a[2] * w_lo + b[2] * w_hi,
                    a[3] * w_lo + b[3] * w_hi,
                    a[4] * w_lo + b[4] * w_hi,
                ])
            }
            (Some(a), None) => {
                if line.last_action() == Some(PFHU_ALL_IN) && target > lo_s + 3 {
                    None
                } else {
                    Some(a)
                }
            }
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /**
     * Maps 5-action Heads-Up preflop probabilities onto the 8-action Hold'em engine space
     * using exact `actions.rs` preflop sizing slots and oversized off-tree raise protection.
     */
    pub fn map_probs_to_holdem_actions(
        req: &PfHuActionMapRequest<'_>,
    ) -> [f64; HOLDEM_NUM_ACTIONS] {
        let mut out = [0.0f64; HOLDEM_NUM_ACTIONS];
        out[FOLD as usize] = req.probs5[PFHU_FOLD as usize].max(0.0);
        out[CALL_CHECK as usize] = req.probs5[PFHU_CALL as usize].max(0.0);
        out[RAISE_MIN as usize] = req.probs5[PFHU_RAISE_SMALL as usize].max(0.0);
        out[ALL_IN as usize] = req.probs5[PFHU_ALL_IN as usize].max(0.0);

        let raise_level = req.line.raise_level();
        let large_slot = if raise_level == 1 {
            RAISE_HALF_POT
        } else {
            RAISE_THIRD_POT
        };
        out[large_slot as usize] = req.probs5[PFHU_RAISE_LARGE as usize].max(0.0);

        /* Smoothly tighten defense against oversized off-tree live raises. */
        if req.to_call > 0 && req.bb > 0 && req.line.last_action() != Some(PFHU_ALL_IN) {
            let actual_bet_bb = f64::from(req.current_bet.max(req.to_call)) / f64::from(req.bb);
            let expected_bet_bb = match raise_level {
                1 => 2.6,
                2 => 9.0,
                _ => 22.0,
            };
            let tier = preflop_strength_tier(req.hand_169);
            if raise_level >= 1 && actual_bet_bb > expected_bet_bb * 1.45 && tier >= 4 {
                let excess_fold =
                    ((actual_bet_bb / expected_bet_bb - 1.35) * 0.45).clamp(0.0, 0.75);
                let shift = out[CALL_CHECK as usize] * excess_fold;
                out[CALL_CHECK as usize] -= shift;
                out[FOLD as usize] += shift;
                if tier >= 6 {
                    for slot in [RAISE_MIN, large_slot] {
                        let bluff_trim = out[slot as usize] * excess_fold;
                        out[slot as usize] -= bluff_trim;
                        out[FOLD as usize] += bluff_trim;
                    }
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
     * Computes Bayesian 169-hand preflop reach weights for `target_player` (`0=SB/BTN, 1=BB`)
     * from the recorded Heads-Up preflop line. Returns `None` if no meaningful step matched.
     *
     * For raise actions (`PFHU_RAISE_SMALL` / `PFHU_RAISE_LARGE`), blends exact sizing likelihood
     * with pooled raise likelihood so sizing splits do not create holes in opponent ranges
     * (`is_hero = false`), and skips near-zero-mass off-tree steps (`max_step < 0.05`) instead of
     * amplifying numerical noise.
     */
    pub fn compute_player_reach_priors(
        &self,
        eff_stack_bb: i32,
        target_player: usize,
        line: &PreflopHuLine,
        is_hero: bool,
    ) -> Option<[f64; NUM_PREFLOP_BUCKETS]> {
        if target_player >= 2 || line.is_empty() {
            return None;
        }
        let mut weights = [1.0f64; NUM_PREFLOP_BUCKETS];
        let mut matched_any = false;
        let floor = if is_hero { 0.02 } else { 0.05 };
        for idx in 0..line.len() {
            if idx % 2 != target_player {
                continue;
            }
            let Some(act) = line.get(idx) else {
                continue;
            };
            let prefix = line.prefix(idx);
            let mut exact_p = [0.0f64; NUM_PREFLOP_BUCKETS];
            let mut any_raise_p = [0.0f64; NUM_PREFLOP_BUCKETS];
            let mut has_lookup = [false; NUM_PREFLOP_BUCKETS];
            let mut max_exact = 0.0f64;
            for hand in 0..NUM_PREFLOP_BUCKETS {
                if let Some(p5) =
                    self.lookup_interpolated(eff_stack_bb, target_player as u8, hand, &prefix)
                {
                    let ep = p5[act as usize].max(0.0);
                    let rp = (p5[PFHU_RAISE_SMALL as usize]
                        + p5[PFHU_RAISE_LARGE as usize]
                        + 0.35 * p5[PFHU_ALL_IN as usize])
                        .min(1.0);
                    exact_p[hand] = ep;
                    any_raise_p[hand] = rp;
                    has_lookup[hand] = true;
                    if ep > max_exact {
                        max_exact = ep;
                    }
                }
            }

            let is_sized_raise = act == PFHU_RAISE_SMALL || act == PFHU_RAISE_LARGE;
            let mut step_p = [0.0f64; NUM_PREFLOP_BUCKETS];
            let mut max_step = 0.0f64;
            for hand in 0..NUM_PREFLOP_BUCKETS {
                if !has_lookup[hand] {
                    continue;
                }
                let p = if is_sized_raise {
                    if is_hero {
                        if max_exact >= 0.15 {
                            0.75 * exact_p[hand] + 0.25 * any_raise_p[hand]
                        } else {
                            any_raise_p[hand]
                        }
                    } else if max_exact >= 0.20 {
                        0.25 * exact_p[hand] + 0.75 * any_raise_p[hand]
                    } else {
                        any_raise_p[hand]
                    }
                } else {
                    exact_p[hand]
                };
                step_p[hand] = p;
                if p > max_step {
                    max_step = p;
                }
            }

            if max_step < 0.05 {
                continue;
            }
            let inv_step = 1.0 / max_step;
            for hand in 0..NUM_PREFLOP_BUCKETS {
                if has_lookup[hand] {
                    weights[hand] *= (step_p[hand] * inv_step).max(floor);
                }
            }
            matched_any = true;
        }
        if !matched_any {
            return None;
        }
        let max_w = weights.iter().copied().fold(0.0f64, f64::max);
        if max_w > 1e-12 {
            let inv = 1.0 / max_w;
            for w in &mut weights {
                *w = (*w * inv).max(floor);
            }
        }
        Some(weights)
    }

    /** Formats combo-weighted HU preflop strategy summary charts for `stack_bb`. */
    pub fn format_chart_summary(&self, stack_bb: u16) -> String {
        type Scenario<'a> = (&'a str, u8, &'a [u8]);
        let mut out = String::new();
        let _ = writeln!(out, "=== HU Preflop Chart ({stack_bb} BB) ===");
        let scenarios: [Scenario<'_>; 4] = [
            ("SB RFI", 0, &[]),
            ("BB vs SB limp", 1, &[PFHU_CALL]),
            ("BB vs SB 2.25x", 1, &[PFHU_RAISE_SMALL]),
            ("SB vs BB 3-bet", 0, &[PFHU_RAISE_SMALL, PFHU_RAISE_SMALL]),
        ];
        for (label, player, events) in scenarios {
            let mut line = PreflopHuLine::new();
            for &a in events {
                line.push(a);
            }
            let mut sums = [0.0f64; PFHU_NUM_ACTIONS];
            let mut total_w = 0.0f64;
            for h in 0..NUM_PREFLOP_BUCKETS {
                let c = combo_count(h);
                if let Some(p) = self.lookup_exact(stack_bb, player, h, &line) {
                    for a in 0..PFHU_NUM_ACTIONS {
                        sums[a] += c * p[a];
                    }
                    total_w += c;
                }
            }
            if total_w > 0.0 {
                let inv = 100.0 / total_w;
                let vpip = (sums[PFHU_CALL as usize]
                    + sums[PFHU_RAISE_SMALL as usize]
                    + sums[PFHU_RAISE_LARGE as usize]
                    + sums[PFHU_ALL_IN as usize])
                    * inv;
                let _ = writeln!(
                    out,
                    "  {label:<15}: fold={:>5.1}%  call={:>5.1}%  r_sm={:>5.1}%  r_lg={:>5.1}%  jam={:>5.1}%  (vpip={:>5.1}%)",
                    sums[PFHU_FOLD as usize] * inv,
                    sums[PFHU_CALL as usize] * inv,
                    sums[PFHU_RAISE_SMALL as usize] * inv,
                    sums[PFHU_RAISE_LARGE as usize] * inv,
                    sums[PFHU_ALL_IN as usize] * inv,
                    vpip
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
