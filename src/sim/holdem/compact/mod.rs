/*!
 * Compact Sorted Runtime Strategy Format (`LPCM0001` / `LPCM0002` / `LPCM0003` `.cbin`).
 * Stores sorted `(u64 FNV-1a infoset hash, [u16; 8] quantized probabilities)`
 * in Structure-of-Arrays layout (`24 bytes` per infoset, zero heap `String`s),
 * with embedded fallback `StrategyLookupIndex` tables and 8-byte-aligned
 * `LPCM0003` payload sections for zero-copy read-only `mmap`.
 */

mod codec;
mod mmap;

#[cfg(all(unix, target_endian = "little"))]
use mmap::MappedCompactBuf;
use std::collections::HashMap;
use std::sync::Arc;

use crate::{
    cfr::{
        StrategySource,
        abstraction::{EmdAbstraction, hash_from_infoset_key_str},
    },
    game::config::HOLDEM_NUM_ACTIONS,
};

pub const COMPACT_MAGIC: &[u8; 8] = b"LPCM0001";
pub const COMPACT_MAGIC_V2: &[u8; 8] = b"LPCM0002";
pub const COMPACT_MAGIC_V3: &[u8; 8] = b"LPCM0003";
pub const COMPACT_MAGIC_V4: &[u8; 8] = b"LPCM0004";
/** Self-contained 8-action EMD compact blueprint header embedding `LPEM0001` (`LPCM0005`). */
pub const COMPACT_MAGIC_V5: &[u8; 8] = b"LPCM0005";
pub const QUANT_MAX: u16 = u16::MAX;
pub(super) const MAX_COMPACT_ENTRIES: usize = 100_000_000;

/** Quantizes a normalized probability distribution into `u16` fixed-point units (`sum <= QUANT_MAX`). */
pub fn quantize_probs(probs: &[f64; HOLDEM_NUM_ACTIONS]) -> [u16; HOLDEM_NUM_ACTIONS] {
    let mut clean = [0.0f64; HOLDEM_NUM_ACTIONS];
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
        return [0; HOLDEM_NUM_ACTIONS];
    }

    let scale = f64::from(QUANT_MAX) / sum;
    let mut floors = [0u16; HOLDEM_NUM_ACTIONS];
    let mut rems = [(0.0f64, 0usize); HOLDEM_NUM_ACTIONS];
    let mut floored_sum = 0u32;

    for i in 0..HOLDEM_NUM_ACTIONS {
        let scaled = clean[i] * scale;
        let base = scaled.floor().clamp(0.0, f64::from(QUANT_MAX)) as u16;
        floors[i] = base;
        floored_sum += u32::from(base);
        rems[i] = (scaled - f64::from(base), i);
    }

    let mut leftover = u32::from(QUANT_MAX).saturating_sub(floored_sum);
    rems.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, idx) in rems {
        if leftover == 0 {
            break;
        }
        if floors[idx] < QUANT_MAX && clean[idx] > 0.0 {
            floors[idx] += 1;
            leftover -= 1;
        }
    }
    floors
}

/** Dequantizes fixed-point `[u16; 8]` probabilities back to `[f64; 8]`. */
#[inline]
pub fn dequantize_probs(q: [u16; HOLDEM_NUM_ACTIONS]) -> [f64; HOLDEM_NUM_ACTIONS] {
    let inv = 1.0 / f64::from(QUANT_MAX);
    let mut out = [0.0f64; HOLDEM_NUM_ACTIONS];
    for (dst, src) in out.iter_mut().zip(q) {
        *dst = f64::from(src) * inv;
    }
    out
}

#[derive(Clone, Debug)]
enum CompactStorage {
    Owned {
        hashes: Box<[u64]>,
        probs: Box<[[u16; HOLDEM_NUM_ACTIONS]]>,
    },
    #[cfg(all(unix, target_endian = "little"))]
    Mapped(Arc<MappedCompactBuf>),
}

/** Cache-friendly sorted SoA runtime strategy (`24 bytes` per infoset, zero heap `String`s). */
#[derive(Clone, Debug)]
pub struct CompactStrategy {
    storage: CompactStorage,
    emd: bool,
    emd_table: Option<Arc<EmdAbstraction>>,
}

impl Default for CompactStrategy {
    fn default() -> Self {
        Self::empty()
    }
}

impl CompactStrategy {
    pub fn empty() -> Self {
        Self {
            storage: CompactStorage::Owned {
                hashes: Box::default(),
                probs: Box::default(),
            },
            emd: false,
            emd_table: None,
        }
    }

    /** Marks whether this compact table uses K-Means + EMD (`LPCM0004`/`LPCM0005` / `:E000..:E199`) keys. */
    #[inline]
    pub fn with_emd(mut self, emd: bool) -> Self {
        self.emd = emd;
        if !emd {
            self.emd_table = None;
        }
        self
    }

    /** Attaches an embedded `LPEM0001` abstraction table so serialization writes self-contained `LPCM0005`. */
    #[inline]
    pub fn with_emd_table(mut self, emd: Arc<EmdAbstraction>) -> Self {
        self.emd = true;
        self.emd_table = Some(emd);
        self
    }

    /** Returns the embedded K-Means + EMD abstraction table when loaded from `LPCM0005`. */
    #[inline]
    pub fn emd_table(&self) -> Option<&Arc<EmdAbstraction>> {
        self.emd_table.as_ref()
    }

    /** Returns `true` when this strategy uses K-Means + EMD buckets (`LPCM0004` / `LPCM0005`). */
    #[inline]
    pub fn is_emd(&self) -> bool {
        self.emd
    }

    #[inline]
    pub(super) fn hashes_slice(&self) -> &[u64] {
        match &self.storage {
            CompactStorage::Owned { hashes, .. } => hashes,
            #[cfg(all(unix, target_endian = "little"))]
            CompactStorage::Mapped(m) => m.hashes(),
        }
    }

    #[inline]
    pub(super) fn probs_slice(&self) -> &[[u16; HOLDEM_NUM_ACTIONS]] {
        match &self.storage {
            CompactStorage::Owned { probs, .. } => probs,
            #[cfg(all(unix, target_endian = "little"))]
            CompactStorage::Mapped(m) => m.probs(),
        }
    }

    /** Returns `true` when backed by zero-copy read-only `mmap`. */
    #[inline]
    pub fn is_mmap(&self) -> bool {
        match &self.storage {
            CompactStorage::Owned { .. } => false,
            #[cfg(all(unix, target_endian = "little"))]
            CompactStorage::Mapped(_) => true,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.hashes_slice().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.hashes_slice().is_empty()
    }

    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.len() * (std::mem::size_of::<u64>() + std::mem::size_of::<[u16; HOLDEM_NUM_ACTIONS]>())
    }

    #[inline]
    pub fn ram_mb(&self) -> f64 {
        self.ram_bytes() as f64 / (1024.0 * 1024.0)
    }

    /** Iterates over quantized `[u16; 8]` probability rows in sorted hash order. */
    pub fn iter_quantized(&self) -> impl Iterator<Item = &[u16; HOLDEM_NUM_ACTIONS]> + '_ {
        self.probs_slice().iter()
    }

    /** Builds sorted, deduplicated SoA storage from `(hash, quantized_probs)` entries, returning collision count. */
    pub fn from_entries_with_collision_count(
        mut entries: Vec<(u64, [u16; HOLDEM_NUM_ACTIONS])>,
    ) -> (Self, usize) {
        entries.sort_unstable_by_key(|(h, _)| *h);
        let mut hashes = Vec::with_capacity(entries.len());
        let mut probs = Vec::with_capacity(entries.len());
        let mut collisions = 0usize;
        for (h, p) in entries {
            if let Some(&prev_h) = hashes.last()
                && prev_h == h
                && let Some(last_p) = probs.last_mut()
            {
                *last_p = p;
                collisions += 1;
                continue;
            }
            hashes.push(h);
            probs.push(p);
        }
        (
            Self {
                storage: CompactStorage::Owned {
                    hashes: hashes.into_boxed_slice(),
                    probs: probs.into_boxed_slice(),
                },
                emd: false,
                emd_table: None,
            },
            collisions,
        )
    }

    /** Builds sorted, deduplicated SoA storage from `(hash, quantized_probs)` entries. */
    pub fn from_entries(entries: Vec<(u64, [u16; HOLDEM_NUM_ACTIONS])>) -> Self {
        let (compact, collisions) = Self::from_entries_with_collision_count(entries);
        if collisions > 0 {
            tracing::warn!(
                "CompactStrategy::from_entries merged {collisions} duplicate 64-bit infoset hash(es)"
            );
        }
        compact
    }

    /** Compresses any string-keyed probability map into a compact hash-indexed table. */
    pub fn from_string_map<V: AsRef<[f64]>, S>(map: &HashMap<String, V, S>) -> Self {
        let mut entries = Vec::with_capacity(map.len());
        for (k, v) in map {
            let mut arr = [0.0f64; HOLDEM_NUM_ACTIONS];
            for (dst, &src) in arr.iter_mut().zip(v.as_ref().iter()) {
                *dst = src;
            }
            entries.push((hash_from_infoset_key_str(k), quantize_probs(&arr)));
        }
        Self::from_entries(entries)
    }

    #[inline]
    pub fn get_by_hash(&self, hash: u64) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        self.hashes_slice()
            .binary_search(&hash)
            .ok()
            .map(|idx| dequantize_probs(self.probs_slice()[idx]))
    }

    #[inline]
    pub fn get_by_key(&self, key: &str) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        self.get_by_hash(hash_from_infoset_key_str(key))
    }
}

impl StrategySource for CompactStrategy {
    #[inline]
    fn lookup_key(&self, key: &str) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        self.get_by_key(key)
    }

    #[inline]
    fn lookup_hash(&self, hash: u64) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
        self.get_by_hash(hash)
    }

    #[inline]
    fn prefers_hash_lookup(&self) -> bool {
        true
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.is_empty()
    }

    #[inline]
    fn is_emd(&self) -> bool {
        self.emd
    }

    #[inline]
    fn emd_abstraction(&self) -> Option<&EmdAbstraction> {
        self.emd_table.as_deref()
    }
}
