/*! Binary Serialization and Deserialization for `.cbin` (`LPCM0001` / `LPCM0002` / `LPCM0003`) Strategy Files */

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
#[cfg(all(unix, target_endian = "little"))]
use std::sync::Arc;

use super::super::strategy::{remap_probs_6_to_8, try_load_holdem_strategy_f32};
#[cfg(all(unix, target_endian = "little"))]
use super::mmap::MappedCompactBuf;
use super::{
    COMPACT_MAGIC, COMPACT_MAGIC_V2, COMPACT_MAGIC_V3, CompactStorage, CompactStrategy,
    MAX_COMPACT_ENTRIES, dequantize_probs, quantize_probs,
};
use crate::{
    PokerError, PokerResult,
    cfr::{StrategyIndexBuilder, StrategyLookupIndex, abstraction::hash_from_infoset_key_str},
    game::config::{HOLDEM_NUM_ACTIONS, NUM_EXTENDED_EQUITY_BUCKETS, NUM_PREFLOP_BUCKETS},
};

impl CompactStrategy {
    /** Atomically writes aligned `.cbin` (`LPCM0003`) with optional embedded `StrategyLookupIndex`. */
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
            writer.write_all(COMPACT_MAGIC_V3)?;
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

    /** Reads `.cbin` (`LPCM0001`, `LPCM0002`, or `LPCM0003`) into owned RAM and returns optional `StrategyLookupIndex`. */
    pub fn load_cbin_with_index(path: &str) -> PokerResult<(Self, Option<StrategyLookupIndex>)> {
        let file = File::open(path)?;
        let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
        let (magic, count, hashes_offset, index_opt) =
            read_cbin_header_and_index(&mut reader, path)?;
        if &magic == COMPACT_MAGIC_V2 || &magic == COMPACT_MAGIC_V3 {
            reader.seek(SeekFrom::Start(hashes_offset))?;
        }
        let mut hashes = Vec::with_capacity(count);
        for _ in 0..count {
            hashes.push(read_u64_le(&mut reader)?);
        }
        let mut probs = Vec::with_capacity(count);
        if &magic == COMPACT_MAGIC_V3 {
            for _ in 0..count {
                let mut row = [0u16; HOLDEM_NUM_ACTIONS];
                for slot in &mut row {
                    *slot = read_u16_le(&mut reader)?;
                }
                probs.push(row);
            }
        } else {
            for _ in 0..count {
                let mut old = [0u16; 6];
                for slot in &mut old {
                    *slot = read_u16_le(&mut reader)?;
                }
                probs.push(remap_probs_6_to_8(old));
            }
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

    /** Reads `.cbin` (`LPCM0003`) using zero-copy read-only `mmap` on Unix little-endian hosts, falling back transparently to owned reads for legacy `LPCM0001`/`LPCM0002` or empty tables. */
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
            if &magic == COMPACT_MAGIC_V3 {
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

fn read_cbin_header_and_index<R: Read>(
    reader: &mut R,
    path: &str,
) -> PokerResult<([u8; 8], usize, u64, Option<StrategyLookupIndex>)> {
    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic)?;
    if &magic != COMPACT_MAGIC && &magic != COMPACT_MAGIC_V2 && &magic != COMPACT_MAGIC_V3 {
        return Err(PokerError::InvalidFormat {
            path: path.to_string(),
            detail: "Missing LPCM0001/LPCM0002/LPCM0003 header magic".to_string(),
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
    let hashes_offset = if &magic == COMPACT_MAGIC_V2 || &magic == COMPACT_MAGIC_V3 {
        read_u64_le(reader)?
    } else {
        0
    };
    let file_actions = if &magic == COMPACT_MAGIC_V3 {
        HOLDEM_NUM_ACTIONS
    } else {
        6
    };
    let index_opt = read_optional_index(reader, file_actions)?;
    Ok((magic, count, hashes_offset, index_opt))
}

fn has_compact_magic(path: &str) -> PokerResult<bool> {
    let mut file = File::open(path)?;
    let mut magic = [0u8; 8];
    match file.read_exact(&mut magic) {
        Ok(()) => {
            Ok(&magic == COMPACT_MAGIC || &magic == COMPACT_MAGIC_V2 || &magic == COMPACT_MAGIC_V3)
        }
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

fn read_opt_probs<R: Read>(
    reader: &mut R,
    file_actions: usize,
) -> PokerResult<Option<[f64; HOLDEM_NUM_ACTIONS]>> {
    let mut tag = [0u8; 1];
    reader.read_exact(&mut tag)?;
    if tag[0] == 0 {
        return Ok(None);
    }
    let q = if file_actions == HOLDEM_NUM_ACTIONS {
        let mut q = [0u16; HOLDEM_NUM_ACTIONS];
        for s in &mut q {
            *s = read_u16_le(reader)?;
        }
        q
    } else {
        let mut old = [0u16; 6];
        for s in &mut old {
            *s = read_u16_le(reader)?;
        }
        remap_probs_6_to_8(old)
    };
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

fn read_optional_index<R: Read>(
    reader: &mut R,
    file_actions: usize,
) -> PokerResult<Option<StrategyLookupIndex>> {
    let mut has = [0u8; 1];
    reader.read_exact(&mut has)?;
    if has[0] == 0 {
        return Ok(None);
    }
    let mut idx = StrategyLookupIndex::new();
    for b in 0..NUM_PREFLOP_BUCKETS {
        idx.set_preflop_slot(b, read_opt_probs(reader, file_actions)?);
    }
    for street_idx in 0..3 {
        for b in 0..NUM_EXTENDED_EQUITY_BUCKETS {
            idx.set_street_slot(street_idx, false, b, read_opt_probs(reader, file_actions)?);
            idx.set_street_slot(street_idx, true, b, read_opt_probs(reader, file_actions)?);
        }
    }
    Ok(Some(idx))
}
