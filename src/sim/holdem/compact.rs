/*!
 * Compact Sorted Runtime Strategy Format (`LPCM0001` / `LPCM0002` `.cbin`).
 * Stores sorted `(u64 FNV-1a infoset hash, [u16; 6] quantized probabilities)`
 * in Structure-of-Arrays layout (~20 bytes per infoset, zero heap `String`s),
 * with embedded fallback `StrategyLookupIndex` tables (~11 KB) and 8-byte-aligned
 * `LPCM0002` payload sections for zero-copy read-only `mmap`.
 */

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::Arc;

use super::strategy::try_load_holdem_strategy_f32;
use crate::{
    PokerError, PokerResult,
    cfr::{
        StrategyIndexBuilder, StrategyLookupIndex, StrategySource,
        abstraction::hash_from_infoset_key_str,
    },
    game::config::{HOLDEM_NUM_ACTIONS, NUM_EXTENDED_EQUITY_BUCKETS, NUM_PREFLOP_BUCKETS},
};

pub const COMPACT_MAGIC: &[u8; 8] = b"LPCM0001";
pub const COMPACT_MAGIC_V2: &[u8; 8] = b"LPCM0002";
pub const QUANT_MAX: u16 = u16::MAX;
const MAX_COMPACT_ENTRIES: usize = 100_000_000;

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

/** Dequantizes fixed-point `[u16; 6]` probabilities back to `[f64; 6]`. */
#[inline]
pub fn dequantize_probs(q: [u16; HOLDEM_NUM_ACTIONS]) -> [f64; HOLDEM_NUM_ACTIONS] {
    let inv = 1.0 / f64::from(QUANT_MAX);
    let mut out = [0.0f64; HOLDEM_NUM_ACTIONS];
    for (dst, src) in out.iter_mut().zip(q) {
        *dst = f64::from(src) * inv;
    }
    out
}

#[cfg(all(unix, target_endian = "little"))]
#[derive(Debug)]
struct MappedCompactBuf {
    ptr: std::ptr::NonNull<u8>,
    map_len: usize,
    hashes_offset: usize,
    probs_offset: usize,
    count: usize,
}

#[cfg(all(unix, target_endian = "little"))]
/* SAFETY: `MappedCompactBuf` owns a read-only `MAP_PRIVATE` mapping (`PROT_READ`) that is never
 * mutated through the lifetime of any shared `Arc<MappedCompactBuf>`, so cross-thread sharing is sound. */
unsafe impl Send for MappedCompactBuf {}
#[cfg(all(unix, target_endian = "little"))]
/* SAFETY: Concurrent read-only slice access over immutable memory is `Sync`. */
unsafe impl Sync for MappedCompactBuf {}

#[cfg(all(unix, target_endian = "little"))]
impl Drop for MappedCompactBuf {
    fn drop(&mut self) {
        /* SAFETY: `self.ptr` and `self.map_len` came directly from a successful `libc::mmap` call
         * and are unmapped exactly once when the last `Arc<MappedCompactBuf>` drops. */
        unsafe {
            let _ = libc::munmap(self.ptr.as_ptr().cast::<libc::c_void>(), self.map_len);
        }
    }
}

#[cfg(all(unix, target_endian = "little"))]
impl MappedCompactBuf {
    fn new(
        file: &File,
        map_len: usize,
        hashes_offset: usize,
        probs_offset: usize,
        count: usize,
        path: &str,
    ) -> PokerResult<Self> {
        use std::os::unix::io::AsRawFd;

        if map_len == 0 || count == 0 || count > MAX_COMPACT_ENTRIES {
            return Err(PokerError::InvalidFormat {
                path: path.to_string(),
                detail: "invalid empty or oversized mmap compact region".into(),
            });
        }
        let hashes_bytes = count
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or_else(|| PokerError::InvalidFormat {
                path: path.to_string(),
                detail: "hashes byte size overflow".into(),
            })?;
        let probs_bytes = count
            .checked_mul(std::mem::size_of::<[u16; HOLDEM_NUM_ACTIONS]>())
            .ok_or_else(|| PokerError::InvalidFormat {
                path: path.to_string(),
                detail: "probs byte size overflow".into(),
            })?;
        let end =
            probs_offset
                .checked_add(probs_bytes)
                .ok_or_else(|| PokerError::InvalidFormat {
                    path: path.to_string(),
                    detail: "compact payload offset overflow".into(),
                })?;
        if !hashes_offset.is_multiple_of(std::mem::align_of::<u64>())
            || !probs_offset.is_multiple_of(std::mem::align_of::<[u16; HOLDEM_NUM_ACTIONS]>())
            || hashes_offset.checked_add(hashes_bytes) != Some(probs_offset)
            || end > map_len
            || end > isize::MAX as usize
        {
            return Err(PokerError::InvalidFormat {
                path: path.to_string(),
                detail: "misaligned or truncated LPCM0002 payload".into(),
            });
        }

        /* SAFETY: Read-only private file mapping over a valid open descriptor of length `map_len`. */
        let raw_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if raw_ptr == libc::MAP_FAILED {
            return Err(PokerError::Io(std::io::Error::last_os_error()));
        }
        let Some(ptr) = std::ptr::NonNull::new(raw_ptr.cast::<u8>()) else {
            return Err(PokerError::InvalidFormat {
                path: path.to_string(),
                detail: "mmap returned null pointer".into(),
            });
        };
        if !(ptr.as_ptr() as usize).is_multiple_of(std::mem::align_of::<u64>()) {
            /* SAFETY: Clean up mapping before returning alignment error. */
            unsafe {
                let _ = libc::munmap(ptr.as_ptr().cast::<libc::c_void>(), map_len);
            }
            return Err(PokerError::InvalidFormat {
                path: path.to_string(),
                detail: "mmap base address lacks 8-byte alignment".into(),
            });
        }

        Ok(Self {
            ptr,
            map_len,
            hashes_offset,
            probs_offset,
            count,
        })
    }

    #[inline]
    fn hashes(&self) -> &[u64] {
        /* SAFETY: `self.ptr + self.hashes_offset` is 8-byte aligned and valid for `self.count`
         * little-endian `u64` elements within immutable `MAP_PRIVATE` memory. */
        unsafe {
            let p = self.ptr.as_ptr().add(self.hashes_offset).cast::<u64>();
            std::slice::from_raw_parts(p, self.count)
        }
    }

    #[inline]
    fn probs(&self) -> &[[u16; HOLDEM_NUM_ACTIONS]] {
        /* SAFETY: `self.ptr + self.probs_offset` is 2-byte aligned and valid for `self.count`
         * little-endian `[u16; 6]` arrays within immutable `MAP_PRIVATE` memory. */
        unsafe {
            let p = self
                .ptr
                .as_ptr()
                .add(self.probs_offset)
                .cast::<[u16; HOLDEM_NUM_ACTIONS]>();
            std::slice::from_raw_parts(p, self.count)
        }
    }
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

/** Cache-friendly sorted SoA runtime strategy (`20 bytes` per infoset, zero heap `String`s). */
#[derive(Clone, Debug)]
pub struct CompactStrategy {
    storage: CompactStorage,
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
        }
    }

    #[inline]
    fn hashes_slice(&self) -> &[u64] {
        match &self.storage {
            CompactStorage::Owned { hashes, .. } => hashes,
            #[cfg(all(unix, target_endian = "little"))]
            CompactStorage::Mapped(m) => m.hashes(),
        }
    }

    #[inline]
    fn probs_slice(&self) -> &[[u16; HOLDEM_NUM_ACTIONS]] {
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

    /** Iterates over quantized `[u16; 6]` probability rows in sorted hash order. */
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

    /** Atomically writes aligned `.cbin` (`LPCM0002`) with optional embedded `StrategyLookupIndex`. */
    pub fn save_cbin_with_index(
        &self,
        path: &str,
        index: Option<&StrategyLookupIndex>,
    ) -> PokerResult<usize> {
        if let Some(parent) = std::path::Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let hashes = self.hashes_slice();
        let probs = self.probs_slice();
        let tmp_path = format!("{path}.tmp");
        {
            let file = File::create(&tmp_path)?;
            let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
            writer.write_all(COMPACT_MAGIC_V2)?;
            let count = hashes.len() as u64;
            writer.write_all(&count.to_le_bytes())?;
            writer.write_all(&0u64.to_le_bytes())?;
            write_optional_index(&mut writer, index)?;

            let pos = writer.stream_position()?;
            let pad = ((8 - (pos % 8)) % 8) as usize;
            if pad > 0 {
                writer.write_all(&[0u8; 7][..pad])?;
            }
            let hashes_offset = pos + pad as u64;

            for &h in hashes {
                writer.write_all(&h.to_le_bytes())?;
            }
            for &p in probs {
                for q in p {
                    writer.write_all(&q.to_le_bytes())?;
                }
            }
            writer.flush()?;
            writer.seek(SeekFrom::Start(16))?;
            writer.write_all(&hashes_offset.to_le_bytes())?;
            writer.flush()?;
        }
        std::fs::rename(&tmp_path, path)?;
        Ok(hashes.len())
    }

    /** Atomically writes `.cbin` without embedded fallback index. */
    pub fn save_cbin(&self, path: &str) -> PokerResult<usize> {
        self.save_cbin_with_index(path, None)
    }

    /** Reads `.cbin` (`LPCM0001` or `LPCM0002`) into owned RAM and returns optional `StrategyLookupIndex`. */
    pub fn load_cbin_with_index(path: &str) -> PokerResult<(Self, Option<StrategyLookupIndex>)> {
        let file = File::open(path)?;
        let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
        let (magic, count, hashes_offset, index_opt) =
            read_cbin_header_and_index(&mut reader, path)?;
        if &magic == COMPACT_MAGIC_V2 {
            reader.seek(SeekFrom::Start(hashes_offset))?;
        }
        let mut hashes = Vec::with_capacity(count);
        for _ in 0..count {
            hashes.push(read_u64_le(&mut reader)?);
        }
        let mut probs = Vec::with_capacity(count);
        for _ in 0..count {
            let mut row = [0u16; HOLDEM_NUM_ACTIONS];
            for slot in &mut row {
                *slot = read_u16_le(&mut reader)?;
            }
            probs.push(row);
        }
        Ok((
            Self {
                storage: CompactStorage::Owned {
                    hashes: hashes.into_boxed_slice(),
                    probs: probs.into_boxed_slice(),
                },
            },
            index_opt,
        ))
    }

    /** Reads `.cbin` (`LPCM0002`) using zero-copy read-only `mmap` on Unix little-endian hosts, falling back transparently to owned reads for `LPCM0001` or empty tables. */
    pub fn load_cbin_mmap_with_index(
        path: &str,
    ) -> PokerResult<(Self, Option<StrategyLookupIndex>)> {
        #[cfg(all(unix, target_endian = "little"))]
        {
            let file = File::open(path)?;
            let map_len = file.metadata()?.len() as usize;
            let mut reader = BufReader::with_capacity(64 * 1024, &file);
            let (magic, count, hashes_offset, index_opt) =
                read_cbin_header_and_index(&mut reader, path)?;
            if &magic == COMPACT_MAGIC_V2 {
                if count == 0 {
                    return Ok((Self::empty(), index_opt));
                }
                let h_off =
                    usize::try_from(hashes_offset).map_err(|_| PokerError::InvalidFormat {
                        path: path.to_string(),
                        detail: "hashes_offset exceeds usize".into(),
                    })?;
                let p_off = h_off
                    .checked_add(count * std::mem::size_of::<u64>())
                    .ok_or_else(|| PokerError::InvalidFormat {
                        path: path.to_string(),
                        detail: "probs offset overflow".into(),
                    })?;
                let mapped = MappedCompactBuf::new(&file, map_len, h_off, p_off, count, path)?;
                return Ok((
                    Self {
                        storage: CompactStorage::Mapped(Arc::new(mapped)),
                    },
                    index_opt,
                ));
            }
        }
        Self::load_cbin_with_index(path)
    }

    /** Reads `.cbin` (`LPCM0001` / `LPCM0002`), discarding any embedded fallback index. */
    pub fn load_cbin(path: &str) -> PokerResult<Self> {
        Self::load_cbin_mmap_with_index(path).map(|(compact, _)| compact)
    }

    /** Loads `.cbin`, `.bin`, or `.json` directly into low-RAM `(CompactStrategy, StrategyLookupIndex)`. */
    pub fn load_any_with_index(path: &str) -> PokerResult<(Self, StrategyLookupIndex)> {
        if has_compact_magic(path)? {
            let (compact, idx_opt) = Self::load_cbin_mmap_with_index(path)?;
            return Ok((compact, idx_opt.unwrap_or_default()));
        }

        let raw_f32 = try_load_holdem_strategy_f32(path)?;
        let mut entries = Vec::with_capacity(raw_f32.len());
        let mut builder = StrategyIndexBuilder::new();
        for (key, vals_f32) in raw_f32 {
            let mut vals_f64 = [0.0f64; HOLDEM_NUM_ACTIONS];
            for (dst, &src) in vals_f64.iter_mut().zip(vals_f32.iter()) {
                *dst = f64::from(src);
            }
            builder.observe(&key, &vals_f64);
            entries.push((hash_from_infoset_key_str(&key), quantize_probs(&vals_f64)));
        }
        Ok((Self::from_entries(entries), builder.build()))
    }

    /** Convenience loader returning `Some((CompactStrategy, StrategyLookupIndex))` when `path` exists and parses cleanly. */
    pub fn load_any_if_exists(path: &str) -> Option<(Self, StrategyLookupIndex)> {
        if path.is_empty() || !std::path::Path::new(path).exists() {
            return None;
        }
        Self::load_any_with_index(path).ok()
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
    fn is_empty(&self) -> bool {
        self.is_empty()
    }
}

fn read_cbin_header_and_index<R: Read>(
    reader: &mut R,
    path: &str,
) -> PokerResult<([u8; 8], usize, u64, Option<StrategyLookupIndex>)> {
    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic)?;
    if &magic != COMPACT_MAGIC && &magic != COMPACT_MAGIC_V2 {
        return Err(PokerError::InvalidFormat {
            path: path.to_string(),
            detail: "Missing LPCM0001/LPCM0002 header magic".to_string(),
        });
    }
    let raw_count = read_u64_le(reader)?;
    let count = usize::try_from(raw_count).map_err(|_| PokerError::InvalidFormat {
        path: path.to_string(),
        detail: format!("Entry count {raw_count} overflows usize"),
    })?;
    if count > MAX_COMPACT_ENTRIES {
        return Err(PokerError::InvalidFormat {
            path: path.to_string(),
            detail: format!("Unreasonable compact entry count: {count}"),
        });
    }
    let hashes_offset = if &magic == COMPACT_MAGIC_V2 {
        read_u64_le(reader)?
    } else {
        0
    };
    let index_opt = read_optional_index(reader)?;
    Ok((magic, count, hashes_offset, index_opt))
}

fn has_compact_magic(path: &str) -> PokerResult<bool> {
    let mut file = File::open(path)?;
    let mut magic = [0u8; 8];
    match file.read_exact(&mut magic) {
        Ok(()) => Ok(&magic == COMPACT_MAGIC || &magic == COMPACT_MAGIC_V2),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(PokerError::Io(e)),
    }
}

fn read_u64_le<R: Read>(reader: &mut R) -> PokerResult<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_u16_le<R: Read>(reader: &mut R) -> PokerResult<u16> {
    let mut buf = [0u8; 2];
    reader.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

fn write_opt_probs<W: Write>(
    writer: &mut W,
    slot: Option<[f64; HOLDEM_NUM_ACTIONS]>,
) -> PokerResult<()> {
    match slot {
        Some(arr) => {
            writer.write_all(&[1u8])?;
            for q in quantize_probs(&arr) {
                writer.write_all(&q.to_le_bytes())?;
            }
        }
        None => writer.write_all(&[0u8])?,
    }
    Ok(())
}

fn read_opt_probs<R: Read>(reader: &mut R) -> PokerResult<Option<[f64; HOLDEM_NUM_ACTIONS]>> {
    let mut tag = [0u8; 1];
    reader.read_exact(&mut tag)?;
    if tag[0] == 0 {
        return Ok(None);
    }
    let mut q = [0u16; HOLDEM_NUM_ACTIONS];
    for s in &mut q {
        *s = read_u16_le(reader)?;
    }
    Ok(Some(dequantize_probs(q)))
}

fn write_optional_index<W: Write>(
    writer: &mut W,
    index_opt: Option<&StrategyLookupIndex>,
) -> PokerResult<()> {
    let Some(idx) = index_opt else {
        writer.write_all(&[0u8])?;
        return Ok(());
    };
    writer.write_all(&[1u8])?;
    for &slot in idx.preflop_slots() {
        write_opt_probs(writer, slot)?;
    }
    for street_idx in 0..3 {
        for b in 0..NUM_EXTENDED_EQUITY_BUCKETS {
            write_opt_probs(writer, idx.street_slot(street_idx, false, b))?;
            write_opt_probs(writer, idx.street_slot(street_idx, true, b))?;
        }
    }
    Ok(())
}

fn read_optional_index<R: Read>(reader: &mut R) -> PokerResult<Option<StrategyLookupIndex>> {
    let mut has = [0u8; 1];
    reader.read_exact(&mut has)?;
    if has[0] == 0 {
        return Ok(None);
    }
    let mut preflop = [None; NUM_PREFLOP_BUCKETS];
    for slot in &mut preflop {
        *slot = read_opt_probs(reader)?;
    }
    let mut check_streets = [[None; NUM_EXTENDED_EQUITY_BUCKETS]; 3];
    let mut bet_streets = [[None; NUM_EXTENDED_EQUITY_BUCKETS]; 3];
    for street_idx in 0..3 {
        for b in 0..NUM_EXTENDED_EQUITY_BUCKETS {
            check_streets[street_idx][b] = read_opt_probs(reader)?;
            bet_streets[street_idx][b] = read_opt_probs(reader)?;
        }
    }
    Ok(Some(StrategyLookupIndex::from_raw_parts(
        preflop,
        check_streets,
        bet_streets,
    )))
}
