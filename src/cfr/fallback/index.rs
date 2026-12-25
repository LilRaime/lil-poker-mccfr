/*!
 * `StrategyLookupIndex`: Pre-indexed bucket -> averaged strategy lookup table.
 */

use super::heuristic::{FallbackRequest, get_holdem_fallback_strategy};
use crate::{
    cfr::abstraction::{
        EmdAbstraction, char_to_action, postflop_equity_bucket_with_score,
        postflop_extended_bucket_from_base, preflop_bucket, preflop_bucket_from_name,
        strip_stack_prefix,
    },
    game::{
        config::{
            HOLDEM_NUM_ACTIONS, NUM_EMD_BUCKETS, NUM_EXTENDED_EQUITY_BUCKETS, NUM_PREFLOP_BUCKETS,
            RAISE_MIN, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER,
        },
        holdem::{Card, evaluate_7cards},
    },
};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone, Debug)]
struct StreetBucketTable {
    check: Box<[Option<[f64; HOLDEM_NUM_ACTIONS]>]>,
    bet: Box<[Option<[f64; HOLDEM_NUM_ACTIONS]>]>,
}

impl StreetBucketTable {
    fn with_bucket_count(bucket_count: usize) -> Self {
        Self {
            check: vec![None; bucket_count].into_boxed_slice(),
            bet: vec![None; bucket_count].into_boxed_slice(),
        }
    }
}

impl Default for StreetBucketTable {
    fn default() -> Self {
        Self::with_bucket_count(NUM_EXTENDED_EQUITY_BUCKETS)
    }
}

#[derive(Clone, Debug)]
pub struct StrategyLookupIndex {
    preflop_avg: Box<[Option<[f64; HOLDEM_NUM_ACTIONS]>]>,
    streets: Box<[StreetBucketTable]>,
    bucket_count: usize,
    emd: bool,
    emd_table: Option<Arc<EmdAbstraction>>,
}

impl Default for StrategyLookupIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl StrategyLookupIndex {
    pub fn new() -> Self {
        Self::with_bucket_mode(NUM_EXTENDED_EQUITY_BUCKETS, false)
    }

    /** Creates an empty 200-bucket lookup index for K-Means + EMD models (`LPCM0004`). */
    pub fn new_emd() -> Self {
        Self::with_bucket_mode(NUM_EMD_BUCKETS, true)
    }

    fn with_bucket_mode(bucket_count: usize, emd: bool) -> Self {
        StrategyLookupIndex {
            preflop_avg: vec![None; NUM_PREFLOP_BUCKETS].into_boxed_slice(),
            streets: vec![
                StreetBucketTable::with_bucket_count(bucket_count),
                StreetBucketTable::with_bucket_count(bucket_count),
                StreetBucketTable::with_bucket_count(bucket_count),
            ]
            .into_boxed_slice(),
            bucket_count,
            emd,
            emd_table: None,
        }
    }

    /** Attaches an embedded `EmdAbstraction` table for self-contained `LPCM0005` fallback queries. */
    #[inline]
    pub fn with_emd_table(mut self, emd: Arc<EmdAbstraction>) -> Self {
        self.emd = true;
        self.emd_table = Some(emd);
        self
    }

    /** Number of postflop buckets per street (`112` for rule-based extended, `200` for K-Means + EMD). */
    #[inline]
    pub fn bucket_count(&self) -> usize {
        self.bucket_count
    }

    /** Returns `true` when this index stores K-Means + EMD buckets. */
    #[inline]
    pub fn is_emd(&self) -> bool {
        self.emd
    }

    pub fn build_from_slice_map<'a, K, V, I>(iter: I) -> Self
    where
        K: AsRef<str> + 'a,
        V: AsRef<[f64]> + 'a,
        I: IntoIterator<Item = (&'a K, &'a V)>,
    {
        let mut builder = StrategyIndexBuilder::new();
        for (k_ref, v_ref) in iter {
            let slice = v_ref.as_ref();
            if slice.is_empty() {
                continue;
            }
            let mut vals = [0.0f64; HOLDEM_NUM_ACTIONS];
            for (i, &val) in slice.iter().enumerate().take(HOLDEM_NUM_ACTIONS) {
                vals[i] = val;
            }
            builder.observe(k_ref.as_ref(), &vals);
        }
        builder.build()
    }

    #[inline]
    pub fn preflop_slots(&self) -> &[Option<[f64; HOLDEM_NUM_ACTIONS]>] {
        &self.preflop_avg
    }

    #[inline]
    pub fn street_slot(
        &self,
        street_idx: usize,
        facing_bet: bool,
        bucket: usize,
    ) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        let t = self.streets.get(street_idx)?;
        if facing_bet {
            *t.bet.get(bucket)?
        } else {
            *t.check.get(bucket)?
        }
    }

    #[inline]
    pub(crate) fn set_preflop_slot(&mut self, idx: usize, val: Option<[f64; HOLDEM_NUM_ACTIONS]>) {
        if let Some(slot) = self.preflop_avg.get_mut(idx) {
            *slot = val;
        }
    }

    #[inline]
    pub(crate) fn set_street_slot(
        &mut self,
        street_idx: usize,
        facing_bet: bool,
        bucket: usize,
        val: Option<[f64; HOLDEM_NUM_ACTIONS]>,
    ) {
        if let Some(t) = self.streets.get_mut(street_idx) {
            let arr = if facing_bet { &mut t.bet } else { &mut t.check };
            if let Some(slot) = arr.get_mut(bucket) {
                *slot = val;
            }
        }
    }

    pub fn build_from_map<K, V>(map: &HashMap<K, V>) -> Self
    where
        K: AsRef<str>,
        V: AsRef<[f64]>,
    {
        Self::build_from_slice_map(map.iter())
    }

    #[inline]
    pub fn query_bucket_avg(
        &self,
        round: u8,
        hole: &[Card; 2],
        board: &[Card],
        to_call: i32,
    ) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        if round == ROUND_PREFLOP {
            let (idx, _) = preflop_bucket(hole[0], hole[1]);
            self.preflop_avg[idx]
        } else if self.emd {
            let facing_bet = to_call > 0;
            let emd = self
                .emd_table
                .as_deref()
                .or_else(|| EmdAbstraction::global().map(Arc::as_ref))?;
            let b_emd = usize::from(emd.bucket(round, *hole, board));
            self.query_single_bucket(round, b_emd, facing_bet)
        } else {
            let facing_bet = to_call > 0;
            let score = evaluate_7cards(hole, board);
            let b_base = postflop_equity_bucket_with_score(hole, board, score);
            let b_ext = postflop_extended_bucket_from_base(b_base, hole, board, score);
            if let Some(res) = self.query_single_bucket(round, b_ext, facing_bet) {
                return Some(res);
            }
            if b_base != b_ext {
                return self.query_single_bucket(round, b_base, facing_bet);
            }
            None
        }
    }

    #[inline]
    fn query_single_bucket(
        &self,
        round: u8,
        bucket: usize,
        facing_bet: bool,
    ) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        if bucket >= self.bucket_count || !(ROUND_FLOP..=ROUND_RIVER).contains(&round) {
            return None;
        }
        let table = &self.streets[(round - ROUND_FLOP) as usize];
        if facing_bet {
            table.bet[bucket].or(table.check[bucket])
        } else {
            table.check[bucket].or(table.bet[bucket])
        }
    }

    pub fn get_blended_fallback(&self, req: &FallbackRequest<'_>) -> Vec<f64> {
        let fallback = get_holdem_fallback_strategy(req);
        if let Some(avg) = self.query_bucket_avg(req.round, &req.hole, req.board, req.to_call) {
            let mut blended = vec![0.0f64; HOLDEM_NUM_ACTIONS];
            let mut sum = 0.0f64;
            for &a in req.legal {
                let idx = a as usize;
                if idx < HOLDEM_NUM_ACTIONS {
                    let val = 0.60 * avg[idx] + 0.40 * fallback[idx];
                    blended[idx] = val.max(0.0);
                    sum += blended[idx];
                }
            }
            if sum > 1e-9 {
                let inv = 1.0 / sum;
                for &a in req.legal {
                    let idx = a as usize;
                    if idx < HOLDEM_NUM_ACTIONS {
                        blended[idx] *= inv;
                    }
                }
                return blended;
            }
        }
        fallback.to_vec()
    }
}

/** Streaming builder constructing `StrategyLookupIndex` in one pass without intermediate maps. */
pub struct StrategyIndexBuilder {
    preflop_sums: Box<[[f64; HOLDEM_NUM_ACTIONS]]>,
    preflop_counts: Box<[usize]>,
    street_accums: [StreetBucketAccum; 3],
    bucket_count: usize,
    emd: bool,
    emd_table: Option<Arc<EmdAbstraction>>,
}

impl Default for StrategyIndexBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl StrategyIndexBuilder {
    pub fn new() -> Self {
        Self::with_bucket_mode(NUM_EXTENDED_EQUITY_BUCKETS, false)
    }

    /** Creates a streaming builder for 200-bucket K-Means + EMD models (`:E000..:E199`). */
    pub fn new_emd() -> Self {
        Self::with_bucket_mode(NUM_EMD_BUCKETS, true)
    }

    fn with_bucket_mode(bucket_count: usize, emd: bool) -> Self {
        Self {
            preflop_sums: vec![[0.0f64; HOLDEM_NUM_ACTIONS]; NUM_PREFLOP_BUCKETS]
                .into_boxed_slice(),
            preflop_counts: vec![0usize; NUM_PREFLOP_BUCKETS].into_boxed_slice(),
            street_accums: [
                StreetBucketAccum::with_bucket_count(bucket_count),
                StreetBucketAccum::with_bucket_count(bucket_count),
                StreetBucketAccum::with_bucket_count(bucket_count),
            ],
            bucket_count,
            emd,
            emd_table: None,
        }
    }

    /** Attaches an embedded `EmdAbstraction` table for self-contained `LPCM0005` fallback queries. */
    #[inline]
    pub fn with_emd_table(mut self, emd: Arc<EmdAbstraction>) -> Self {
        self.emd = true;
        self.emd_table = Some(emd);
        self
    }

    pub fn observe(&mut self, key: &str, vals: &[f64; HOLDEM_NUM_ACTIONS]) {
        let acts = key.split('/').nth(1).unwrap_or("");
        let facing_bet = acts
            .bytes()
            .any(|b| char_to_action(b).is_some_and(|a| a >= RAISE_MIN));

        let (f_tag, t_tag, r_tag) = if self.emd {
            ("F:E", "T:E", "R:E")
        } else {
            ("F:B", "T:B", "R:B")
        };

        if let Some(b) = parse_street_bucket(key, f_tag, self.bucket_count) {
            self.street_accums[0].add(b, facing_bet, vals);
        } else if let Some(b) = parse_street_bucket(key, t_tag, self.bucket_count) {
            self.street_accums[1].add(b, facing_bet, vals);
        } else if let Some(b) = parse_street_bucket(key, r_tag, self.bucket_count) {
            self.street_accums[2].add(b, facing_bet, vals);
        } else {
            accumulate_preflop_key(key, vals, &mut self.preflop_sums, &mut self.preflop_counts);
        }
    }

    pub fn build(self) -> StrategyLookupIndex {
        StrategyLookupIndex {
            preflop_avg: finalize_preflop_avg(&self.preflop_sums, &self.preflop_counts),
            streets: vec![
                self.street_accums[0].finalize(self.bucket_count),
                self.street_accums[1].finalize(self.bucket_count),
                self.street_accums[2].finalize(self.bucket_count),
            ]
            .into_boxed_slice(),
            bucket_count: self.bucket_count,
            emd: self.emd,
            emd_table: None,
        }
    }
}

struct StreetBucketAccum {
    check_sums: Box<[[f64; HOLDEM_NUM_ACTIONS]]>,
    check_counts: Box<[usize]>,
    bet_sums: Box<[[f64; HOLDEM_NUM_ACTIONS]]>,
    bet_counts: Box<[usize]>,
}

impl StreetBucketAccum {
    fn with_bucket_count(bucket_count: usize) -> Self {
        Self {
            check_sums: vec![[0.0f64; HOLDEM_NUM_ACTIONS]; bucket_count].into_boxed_slice(),
            check_counts: vec![0usize; bucket_count].into_boxed_slice(),
            bet_sums: vec![[0.0f64; HOLDEM_NUM_ACTIONS]; bucket_count].into_boxed_slice(),
            bet_counts: vec![0usize; bucket_count].into_boxed_slice(),
        }
    }

    fn add(&mut self, bucket: usize, facing_bet: bool, vals: &[f64; HOLDEM_NUM_ACTIONS]) {
        if facing_bet {
            for (dst, &v) in self.bet_sums[bucket].iter_mut().zip(vals.iter()) {
                *dst += v;
            }
            self.bet_counts[bucket] += 1;
        } else {
            for (dst, &v) in self.check_sums[bucket].iter_mut().zip(vals.iter()) {
                *dst += v;
            }
            self.check_counts[bucket] += 1;
        }
    }

    fn finalize(&self, bucket_count: usize) -> StreetBucketTable {
        let mut table = StreetBucketTable::with_bucket_count(bucket_count);
        for b in 0..bucket_count {
            if self.check_counts[b] > 0 {
                let n = self.check_counts[b] as f64;
                let mut avg = [0.0; HOLDEM_NUM_ACTIONS];
                for i in 0..HOLDEM_NUM_ACTIONS {
                    avg[i] = self.check_sums[b][i] / n;
                }
                table.check[b] = Some(avg);
            }
            if self.bet_counts[b] > 0 {
                let n = self.bet_counts[b] as f64;
                let mut avg = [0.0; HOLDEM_NUM_ACTIONS];
                for i in 0..HOLDEM_NUM_ACTIONS {
                    avg[i] = self.bet_sums[b][i] / n;
                }
                table.bet[b] = Some(avg);
            }
        }
        table
    }
}

fn parse_street_bucket(key: &str, tag: &str, max_buckets: usize) -> Option<usize> {
    let pos = key.find(tag)?;
    let rest = key.get(pos + tag.len()..)?;
    let num_len = rest.bytes().take_while(u8::is_ascii_digit).count().min(3);
    if num_len == 0 {
        return None;
    }
    let b = rest.get(..num_len)?.parse::<usize>().ok()?;
    (b < max_buckets).then_some(b)
}

fn accumulate_preflop_key(
    key: &str,
    vals: &[f64; HOLDEM_NUM_ACTIONS],
    preflop_sums: &mut [[f64; HOLDEM_NUM_ACTIONS]],
    preflop_counts: &mut [usize],
) {
    let (_, base_key) = strip_stack_prefix(key);
    if !base_key.starts_with("P:") || base_key.contains('|') {
        return;
    }
    let Some(slash_idx) = base_key.find('/') else {
        return;
    };
    let hist_part = &base_key[slash_idx + 1..];
    let num_raises = hist_part.chars().filter(|&c| c != 'c').count();
    if num_raises > 1 {
        return;
    }
    let hand_name = &base_key[2..slash_idx];
    let Some(idx) = preflop_bucket_from_name(hand_name) else {
        return;
    };
    for i in 0..HOLDEM_NUM_ACTIONS {
        preflop_sums[idx][i] += vals[i];
    }
    preflop_counts[idx] += 1;
}

fn finalize_preflop_avg(
    preflop_sums: &[[f64; HOLDEM_NUM_ACTIONS]],
    preflop_counts: &[usize],
) -> Box<[Option<[f64; HOLDEM_NUM_ACTIONS]>]> {
    let mut preflop_avg = vec![None; NUM_PREFLOP_BUCKETS].into_boxed_slice();
    for idx in 0..NUM_PREFLOP_BUCKETS {
        let count = preflop_counts[idx];
        if count > 0 {
            let c_f = count as f64;
            let mut avg_arr = [0.0; HOLDEM_NUM_ACTIONS];
            for i in 0..HOLDEM_NUM_ACTIONS {
                avg_arr[i] = preflop_sums[idx][i] / c_f;
            }
            preflop_avg[idx] = Some(avg_arr);
        }
    }
    preflop_avg
}
