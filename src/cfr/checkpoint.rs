/*! Strategy Export, Distilled `.cbin` Streaming, and Raw Checkpoint I/O for `HoldemMCCFRSolver`. */

use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Arc;
use std::sync::atomic::Ordering as AtomicOrdering;

use super::holdem_mccfr::HoldemMCCFRSolver;
use crate::{
    PokerError, PokerResult,
    cfr::{
        StrategyIndexBuilder,
        abstraction::{hash_from_infoset_key_str, infoset_key_street},
    },
    game::config::{HOLDEM_NUM_ACTIONS, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN},
    sim::{
        CompactStrategy, STRATEGY_BIN_MAGIC, quantize_probs, read_strategy_bin_f32,
        write_strategy_bin_entry, write_strategy_bin_header,
    },
};

const CHECKPOINT_BIN_MAGIC: &[u8; 8] = b"LPCK0001";
const MAX_CHECKPOINT_ENTRIES: u64 = 100_000_000;
const MAX_CKPT_KEY_LEN: usize = 4096;

fn has_ext_ignore_case(path: &str, ext: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn prefers_json_path(path: &str) -> bool {
    has_ext_ignore_case(path, "json") || path.contains(".json.") || path.contains(".tmp.json")
}

impl HoldemMCCFRSolver {
    pub fn export_strategy(&self) -> std::collections::HashMap<String, Vec<f64>> {
        let mut out = std::collections::HashMap::with_capacity(self.table.len());
        self.table.for_each_average(|key, avg| {
            out.insert(key.to_string(), avg.to_vec());
        });
        out
    }

    /** Fast f32-quantized fixed-array strategy export */
    pub fn export_strategy_f32(
        &self,
    ) -> std::collections::HashMap<String, [f32; HOLDEM_NUM_ACTIONS]> {
        self.export_strategy_filtered_f32(false, 0)
    }

    fn should_retain_exported_key(key: &str, prune_river: bool, max_turn_actions: usize) -> bool {
        if !prune_river && max_turn_actions == 0 {
            return true;
        }
        match infoset_key_street(key) {
            ROUND_PREFLOP | ROUND_FLOP => true,
            ROUND_TURN => {
                if max_turn_actions > 0
                    && let Some(pos) = key.find("T:B")
                {
                    let after = &key[pos..];
                    if let Some(slash) = after.find('/') {
                        let turn_act_len = after[slash + 1..].len();
                        if turn_act_len > max_turn_actions {
                            return false;
                        }
                    }
                }
                true
            }
            ROUND_RIVER => !prune_river,
            _ => true,
        }
    }

    /** Strategy export with optional river pruning and turn action pruning */
    pub fn export_strategy_filtered_f32(
        &self,
        prune_river: bool,
        max_turn_actions: usize,
    ) -> std::collections::HashMap<String, [f32; HOLDEM_NUM_ACTIONS]> {
        let mut out = std::collections::HashMap::with_capacity(self.table.len());
        self.table.for_each_average(|key, avg| {
            if !Self::should_retain_exported_key(key, prune_river, max_turn_actions) {
                return;
            }

            let mut f32_arr = [0.0f32; HOLDEM_NUM_ACTIONS];
            for i in 0..HOLDEM_NUM_ACTIONS {
                f32_arr[i] = avg[i] as f32;
            }
            out.insert(key.to_string(), f32_arr);
        });
        out
    }

    /** Streams retained infosets directly into compact `.cbin` (`LPCM0002`) + embedded fallback index without intermediate `HashMap`. */
    pub fn save_compact_strategy_to_file(
        &self,
        path: &str,
        prune_river: bool,
        max_turn_actions: usize,
    ) -> PokerResult<usize> {
        let mut entries = Vec::with_capacity(self.table.len());
        let mut idx_builder = StrategyIndexBuilder::new();
        self.table.for_each_average(|key, avg| {
            if !Self::should_retain_exported_key(key, prune_river, max_turn_actions) {
                return;
            }
            idx_builder.observe(key, &avg);
            entries.push((hash_from_infoset_key_str(key), quantize_probs(&avg)));
        });
        let (compact, collisions) = CompactStrategy::from_entries_with_collision_count(entries);
        if collisions > 0 {
            tracing::warn!(
                "Compact strategy export '{path}' merged {collisions} duplicate 64-bit infoset hash(es)"
            );
        }
        let index = idx_builder.build();
        compact.save_cbin_with_index(path, Some(&index))
    }

    fn write_atomic<T, F>(path: &str, write_fn: F) -> PokerResult<T>
    where
        F: FnOnce(&mut std::io::BufWriter<std::fs::File>) -> PokerResult<T>,
    {
        static ATOMIC_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if let Some(parent) = std::path::Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let seq = ATOMIC_TMP_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let tmp_path = format!("{path}.{}.{seq}.tmp", std::process::id());
        let write_res = (|| -> PokerResult<T> {
            let mut writer = std::io::BufWriter::new(std::fs::File::create(&tmp_path)?);
            let out = write_fn(&mut writer)?;
            writer.flush()?;
            Ok(out)
        })();
        match write_res {
            Ok(val) => {
                if let Err(err) = std::fs::rename(&tmp_path, path) {
                    let _ = std::fs::remove_file(&tmp_path);
                    return Err(err.into());
                }
                Ok(val)
            }
            Err(err) => {
                let _ = std::fs::remove_file(&tmp_path);
                Err(err)
            }
        }
    }

    pub fn save_strategy_to_file_filtered(
        &self,
        path: &str,
        prune_river: bool,
        max_turn_actions: usize,
    ) -> PokerResult<usize> {
        if !prefers_json_path(path) {
            return Self::write_atomic(path, |writer| {
                write_strategy_bin_header(writer, 0)?;
                let mut written = 0u64;
                let mut write_err: Option<PokerError> = None;
                self.table.for_each_average(|key, avg| {
                    if write_err.is_some()
                        || !Self::should_retain_exported_key(key, prune_river, max_turn_actions)
                    {
                        return;
                    }
                    let f32_arr = avg.map(|v| v as f32);
                    if let Err(err) = write_strategy_bin_entry(writer, key, &f32_arr) {
                        write_err = Some(err);
                        return;
                    }
                    written += 1;
                });
                if let Some(err) = write_err {
                    return Err(err);
                }
                writer.flush()?;
                writer.seek(SeekFrom::Start(8))?;
                writer.write_all(&written.to_le_bytes())?;
                Ok(written as usize)
            });
        }

        let strategy_f32 = self.export_strategy_filtered_f32(prune_river, max_turn_actions);
        let count = strategy_f32.len();
        let rounded: std::collections::HashMap<String, Vec<f64>> = strategy_f32
            .into_iter()
            .map(|(k, v)| {
                let r: Vec<f64> = v
                    .iter()
                    .map(|&x| (f64::from(x) * 10_000.0).round() / 10_000.0)
                    .collect();
                (k, r)
            })
            .collect();
        Self::write_atomic(path, |writer| {
            serde_json::to_writer_pretty(&mut *writer, &rounded)?;
            Ok(count)
        })
    }

    pub fn save_strategy_to_file(&self, path: &str) -> PokerResult<usize> {
        if !prefers_json_path(path) {
            return self.save_strategy_to_file_filtered(path, false, 0);
        }
        let strategy = self.export_strategy();
        let count = strategy.len();
        let rounded: std::collections::HashMap<String, Vec<f64>> = strategy
            .into_iter()
            .map(|(k, v)| {
                let r: Vec<f64> = v
                    .iter()
                    .map(|x| (x * 10_000.0).round() / 10_000.0)
                    .collect();
                (k, r)
            })
            .collect();
        Self::write_atomic(path, |writer| {
            serde_json::to_writer_pretty(&mut *writer, &rounded)?;
            Ok(count)
        })
    }

    pub fn load_strategy_from_file(
        path: &str,
    ) -> PokerResult<std::collections::HashMap<String, Vec<f64>>> {
        let prefer_json = prefers_json_path(path);
        let mut reader = std::io::BufReader::new(std::fs::File::open(path)?);

        if !prefer_json {
            let mut magic = [0u8; 8];
            let has_bin_magic =
                reader.read_exact(&mut magic).is_ok() && &magic == STRATEGY_BIN_MAGIC;
            reader.seek(SeekFrom::Start(0))?;
            if has_bin_magic {
                let raw_f32 = read_strategy_bin_f32(&mut reader, path)?;
                let map = raw_f32
                    .into_iter()
                    .map(|(k, v)| (k, v.iter().map(|&x| f64::from(x)).collect()))
                    .collect();
                return Ok(map);
            }
        }

        let strat: std::collections::HashMap<String, Vec<f64>> = serde_json::from_reader(reader)?;
        Ok(strat)
    }

    /** Atomically saves full raw checkpoint (`LPCK0001` streaming `hashes`, `keys`, `regret_sum`, `strategy_sum`, `global_iterations`) for lossless resume. */
    pub fn save_raw_checkpoint(&self, path: &str) -> PokerResult<usize> {
        Self::write_atomic(path, |writer| {
            let global_iters = self.global_iterations.load(AtomicOrdering::Relaxed);
            writer.write_all(CHECKPOINT_BIN_MAGIC)?;
            writer.write_all(&global_iters.to_le_bytes())?;
            writer.write_all(&0u64.to_le_bytes())?;

            let count = self.table.try_for_each_raw_entry(|hash, key, r, s| {
                let key_bytes = key.as_bytes();
                if key_bytes.len() > MAX_CKPT_KEY_LEN || u16::try_from(key_bytes.len()).is_err() {
                    return Err(PokerError::InvalidFormat {
                        path: path.to_string(),
                        detail: format!(
                            "checkpoint infoset key length {} exceeds maximum {MAX_CKPT_KEY_LEN}",
                            key_bytes.len()
                        ),
                    });
                }
                writer.write_all(&hash.to_le_bytes())?;
                writer.write_all(&(key_bytes.len() as u16).to_le_bytes())?;
                writer.write_all(key_bytes)?;
                for &rv in r {
                    writer.write_all(&rv.to_le_bytes())?;
                }
                for &sv in s {
                    writer.write_all(&sv.to_le_bytes())?;
                }
                Ok::<(), PokerError>(())
            })?;

            writer.flush()?;
            writer.seek(SeekFrom::Start(16))?;
            writer.write_all(&(count as u64).to_le_bytes())?;
            Ok(count)
        })
    }

    /** Warm-start solver nodes from a native `LPCK0001` checkpoint or strategy file (for resuming/extending training) */
    pub fn warm_start_from_file(&mut self, path: &str) -> PokerResult<usize> {
        let raw_ckpt_path = format!("{path}.ckpt");
        let is_explicit_ckpt = has_ext_ignore_case(path, "ckpt");
        let try_raw_path = if std::path::Path::new(&raw_ckpt_path).exists() {
            Some(raw_ckpt_path.as_str())
        } else if is_explicit_ckpt {
            Some(path)
        } else {
            None
        };

        let table = Arc::get_mut(&mut self.table).ok_or_else(|| {
            PokerError::Protocol(
                "Cannot warm-start solver while table is shared across threads".into(),
            )
        })?;

        if let Some(rp) = try_raw_path
            && let Ok(file) = std::fs::File::open(rp)
        {
            let mut reader = std::io::BufReader::new(file);
            let mut magic = [0u8; 8];
            if reader.read_exact(&mut magic).is_ok() && &magic == CHECKPOINT_BIN_MAGIC {
                let mut header = [0u8; 16];
                reader.read_exact(&mut header)?;
                let saved_iters = u64::from_le_bytes([
                    header[0], header[1], header[2], header[3], header[4], header[5], header[6],
                    header[7],
                ]);
                let count = u64::from_le_bytes([
                    header[8], header[9], header[10], header[11], header[12], header[13],
                    header[14], header[15],
                ]);
                if count > MAX_CHECKPOINT_ENTRIES {
                    return Err(PokerError::InvalidFormat {
                        path: rp.to_string(),
                        detail: format!(
                            "checkpoint entry count {count} exceeds limit {MAX_CHECKPOINT_ENTRIES}"
                        ),
                    });
                }

                self.global_iterations
                    .store(saved_iters, AtomicOrdering::Relaxed);
                let mut key_buf = Vec::with_capacity(64);
                let mut slot_bytes = [0u8; HOLDEM_NUM_ACTIONS * 8];
                for _ in 0..count {
                    let mut hash_buf = [0u8; 8];
                    reader.read_exact(&mut hash_buf)?;
                    let hash = u64::from_le_bytes(hash_buf);

                    let mut len_buf = [0u8; 2];
                    reader.read_exact(&mut len_buf)?;
                    let key_len = u16::from_le_bytes(len_buf) as usize;
                    if key_len > MAX_CKPT_KEY_LEN {
                        return Err(PokerError::InvalidFormat {
                            path: rp.to_string(),
                            detail: format!(
                                "checkpoint key length {key_len} exceeds limit {MAX_CKPT_KEY_LEN}"
                            ),
                        });
                    }
                    key_buf.resize(key_len, 0);
                    reader.read_exact(&mut key_buf)?;
                    let key = String::from_utf8(key_buf.clone()).map_err(|e| {
                        PokerError::InvalidFormat {
                            path: rp.to_string(),
                            detail: format!("invalid UTF-8 checkpoint key: {e}"),
                        }
                    })?;

                    let mut r = [0i64; HOLDEM_NUM_ACTIONS];
                    reader.read_exact(&mut slot_bytes)?;
                    for (a, &chunk) in slot_bytes.as_chunks::<8>().0.iter().enumerate() {
                        r[a] = i64::from_le_bytes(chunk);
                    }

                    let mut s = [0i64; HOLDEM_NUM_ACTIONS];
                    reader.read_exact(&mut slot_bytes)?;
                    for (a, &chunk) in slot_bytes.as_chunks::<8>().0.iter().enumerate() {
                        s[a] = i64::from_le_bytes(chunk);
                    }

                    table.insert_raw_state(hash, key, &r, &s);
                }
                return Ok(count as usize);
            } else if is_explicit_ckpt {
                return Err(PokerError::InvalidFormat {
                    path: rp.to_string(),
                    detail: "missing LPCK0001 checkpoint magic header".into(),
                });
            }
        }

        let strat_map = Self::load_strategy_from_file(path)?;
        let count = strat_map.len();
        for (key, probs) in strat_map {
            let h = hash_from_infoset_key_str(&key);
            table.insert_warm_probs(h, key, &probs);
        }
        Ok(count)
    }
}
