/*! Texas Hold'em Strategy Loading and Fallback Resolution */
use std::{
    collections::HashMap,
    io::{BufReader, Read, Seek, SeekFrom, Write},
};

use crate::{
    PokerError, PokerResult,
    cfr::{
        StrategySource,
        abstraction::{get_holdem_infoset_key_with_bucket, postflop_equity_bucket, preflop_bucket},
        fallback::{
            FallbackRequest, get_holdem_fallback_strategy,
            lookup_strategy_source_hierarchical_with_stack,
        },
    },
    game::{
        config::{HOLDEM_NUM_ACTIONS, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN},
        holdem::{Card as HCard, RoundHistory},
    },
};

/** Legacy 6-action native binary strategy header (`LPST0001`). */
pub const STRATEGY_BIN_MAGIC_V1: &[u8; 8] = b"LPST0001";
/** Binary header identifying 8-action native streaming `.bin` strategy tables (`LPST0002`). */
pub const STRATEGY_BIN_MAGIC: &[u8; 8] = b"LPST0002";
const MAX_STRATEGY_ENTRIES: u64 = 100_000_000;
const MAX_KEY_LEN: usize = 4096;

/** Default Hold'em blueprint strategy search order when no explicit path is provided. */
pub const DEFAULT_HOLDEM_STRATEGY_CANDIDATES: [&str; 6] = [
    "models/holdem_abstract_strategy.cbin",
    "models/holdem_strategy_distilled.cbin",
    "models/holdem_abstract_strategy.bin",
    "models/holdem_strategy_distilled.bin",
    "models/holdem_abstract_strategy.json",
    "models/holdem_strategy.json",
];

/** Resolve an optional CLI/config strategy path, falling back to existing standard model filenames. */
pub fn resolve_holdem_strategy_path(explicit: Option<&str>) -> String {
    if let Some(p) = explicit
        && !p.is_empty()
    {
        return p.to_string();
    }
    for cand in DEFAULT_HOLDEM_STRATEGY_CANDIDATES {
        if std::path::Path::new(cand).exists() {
            return cand.to_string();
        }
    }
    "models/holdem_abstract_strategy.json".to_string()
}

/** Hold'em strategy: 8 actions [`fold`, `call_check`, `raise_min`, `raise_third_pot`, `raise_half_pot`, `raise_pot`, `raise_overbet`, `all_in`] */
pub type HoldemStrategy = HashMap<String, [f64; HOLDEM_NUM_ACTIONS]>;

/** Remap a legacy 6-action array (`[fold, call, min, third, half, all_in]`) to 8 actions (`ALL_IN` moves `5 -> 7`). */
#[inline]
pub fn remap_probs_6_to_8<T: Default + Copy>(old: [T; 6]) -> [T; HOLDEM_NUM_ACTIONS] {
    let mut out = [T::default(); HOLDEM_NUM_ACTIONS];
    out[0] = old[0];
    out[1] = old[1];
    out[2] = old[2];
    out[3] = old[3];
    out[4] = old[4];
    out[7] = old[5];
    out
}

/** Estimate resident RAM footprint in MiB for a loaded blueprint strategy map. */
#[inline]
pub fn estimate_strategy_ram_mb(num_infosets: usize) -> f64 {
    (num_infosets * 120) as f64 / (1024.0 * 1024.0)
}

fn vec_to_probs<T: Copy + Default>(
    v: &[T],
    mut cast: impl FnMut(T) -> f64,
) -> [f64; HOLDEM_NUM_ACTIONS] {
    if v.len() >= HOLDEM_NUM_ACTIONS {
        [
            cast(v[0]),
            cast(v[1]),
            cast(v[2]),
            cast(v[3]),
            cast(v[4]),
            cast(v[5]),
            cast(v[6]),
            cast(v[7]),
        ]
    } else if v.len() >= 6 {
        remap_probs_6_to_8([
            cast(v[0]),
            cast(v[1]),
            cast(v[2]),
            cast(v[3]),
            cast(v[4]),
            cast(v[5]),
        ])
    } else if v.len() == 4 {
        [
            cast(v[0]),
            cast(v[1]),
            cast(v[2]),
            0.0,
            cast(v[3]),
            0.0,
            0.0,
            0.0,
        ]
    } else {
        let mut arr = [0.0; HOLDEM_NUM_ACTIONS];
        for (i, &val) in v.iter().enumerate().take(HOLDEM_NUM_ACTIONS) {
            arr[i] = cast(val);
        }
        arr
    }
}

fn vec_f64_to_f32(v: &[f64]) -> [f32; HOLDEM_NUM_ACTIONS] {
    let probs = vec_to_probs(v, |x| x);
    let mut arr = [0.0f32; HOLDEM_NUM_ACTIONS];
    for (dst, src) in arr.iter_mut().zip(probs) {
        *dst = src as f32;
    }
    arr
}

#[inline]
fn is_json_strategy_path(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        || path.contains(".json.")
        || path.contains(".tmp.json")
}

/** Writes the 16-byte `LPST0001` header (`magic` + little-endian entry `count`). */
pub fn write_strategy_bin_header<W: Write>(writer: &mut W, count: u64) -> PokerResult<()> {
    writer.write_all(STRATEGY_BIN_MAGIC)?;
    writer.write_all(&count.to_le_bytes())?;
    Ok(())
}

/** Streams a single `(key, probs)` record into an `LPST0001` binary stream. */
pub fn write_strategy_bin_entry<W: Write>(
    writer: &mut W,
    key: &str,
    probs: &[f32; HOLDEM_NUM_ACTIONS],
) -> PokerResult<()> {
    let key_bytes = key.as_bytes();
    if key_bytes.len() > MAX_KEY_LEN || u16::try_from(key_bytes.len()).is_err() {
        return Err(PokerError::InvalidFormat {
            path: key.to_string(),
            detail: format!(
                "infoset key length {} exceeds maximum {MAX_KEY_LEN}",
                key_bytes.len()
            ),
        });
    }
    writer.write_all(&(key_bytes.len() as u16).to_le_bytes())?;
    writer.write_all(key_bytes)?;
    for &p in probs {
        writer.write_all(&p.to_le_bytes())?;
    }
    Ok(())
}

/** Serializes an `f32` Hold'em strategy map in native `LPST0001` binary format. */
pub fn write_strategy_bin_map<W: Write>(
    writer: &mut W,
    map: &HashMap<String, [f32; HOLDEM_NUM_ACTIONS]>,
) -> PokerResult<usize> {
    write_strategy_bin_header(writer, map.len() as u64)?;
    for (key, probs) in map {
        write_strategy_bin_entry(writer, key, probs)?;
    }
    Ok(map.len())
}

/** Deserializes a native `LPST0002` (or legacy `LPST0001`) binary strategy stream into an `f32` action map. */
pub fn read_strategy_bin_f32<R: Read>(
    reader: &mut R,
    path: &str,
) -> PokerResult<HashMap<String, [f32; HOLDEM_NUM_ACTIONS]>> {
    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic)?;
    let is_v2 = if &magic == STRATEGY_BIN_MAGIC {
        true
    } else if &magic == STRATEGY_BIN_MAGIC_V1 {
        false
    } else {
        return Err(PokerError::InvalidFormat {
            path: path.to_string(),
            detail: "missing LPST0001/LPST0002 binary strategy magic header".into(),
        });
    };

    let mut count_buf = [0u8; 8];
    reader.read_exact(&mut count_buf)?;
    let count = u64::from_le_bytes(count_buf);
    if count > MAX_STRATEGY_ENTRIES {
        return Err(PokerError::InvalidFormat {
            path: path.to_string(),
            detail: format!("entry count {count} exceeds limit {MAX_STRATEGY_ENTRIES}"),
        });
    }

    let mut map = HashMap::with_capacity((count as usize).min(4_000_000));
    let mut key_buf = Vec::with_capacity(64);
    for _ in 0..count {
        let mut len_buf = [0u8; 2];
        reader.read_exact(&mut len_buf)?;
        let key_len = u16::from_le_bytes(len_buf) as usize;
        if key_len > MAX_KEY_LEN {
            return Err(PokerError::InvalidFormat {
                path: path.to_string(),
                detail: format!("infoset key length {key_len} exceeds limit {MAX_KEY_LEN}"),
            });
        }
        key_buf.resize(key_len, 0);
        reader.read_exact(&mut key_buf)?;
        let key = std::str::from_utf8(&key_buf).map_err(|e| PokerError::InvalidFormat {
            path: path.to_string(),
            detail: format!("invalid UTF-8 infoset key: {e}"),
        })?;

        let probs = if is_v2 {
            let mut raw_probs = [0u8; HOLDEM_NUM_ACTIONS * 4];
            reader.read_exact(&mut raw_probs)?;
            let mut probs = [0.0f32; HOLDEM_NUM_ACTIONS];
            for (a, &chunk) in raw_probs.as_chunks::<4>().0.iter().enumerate() {
                probs[a] = f32::from_le_bytes(chunk);
            }
            probs
        } else {
            let mut raw_probs = [0u8; 6 * 4];
            reader.read_exact(&mut raw_probs)?;
            let mut old = [0.0f32; 6];
            for (a, &chunk) in raw_probs.as_chunks::<4>().0.iter().enumerate() {
                old[a] = f32::from_le_bytes(chunk);
            }
            remap_probs_6_to_8(old)
        };
        map.insert(key.to_string(), probs);
    }
    Ok(map)
}

fn has_strategy_bin_magic<R: Read + Seek>(reader: &mut R) -> PokerResult<bool> {
    let mut magic = [0u8; 8];
    let matched = reader.read_exact(&mut magic).is_ok()
        && (&magic == STRATEGY_BIN_MAGIC || &magic == STRATEGY_BIN_MAGIC_V1);
    reader.seek(SeekFrom::Start(0))?;
    Ok(matched)
}

/** Fallible `f32` Hold'em strategy loader returning structured `PokerError` on I/O or decode failure. */
pub fn try_load_holdem_strategy_f32(
    path: &str,
) -> PokerResult<HashMap<String, [f32; HOLDEM_NUM_ACTIONS]>> {
    let file = std::fs::File::open(path)?;
    let mut reader = BufReader::new(file);

    if !is_json_strategy_path(path) && has_strategy_bin_magic(&mut reader)? {
        return read_strategy_bin_f32(&mut reader, path);
    }

    let raw: HashMap<String, Vec<f64>> = serde_json::from_reader(reader)?;
    Ok(raw
        .into_iter()
        .map(|(k, v)| (k, vec_f64_to_f32(&v)))
        .collect())
}

/** Load a Hold'em strategy table directly as compact `f32` action arrays via a single file handle. */
pub fn load_holdem_strategy_f32(path: &str) -> Option<HashMap<String, [f32; HOLDEM_NUM_ACTIONS]>> {
    try_load_holdem_strategy_f32(path).ok()
}

/** Fallible `f64` Hold'em strategy loader returning structured `PokerError` on I/O or decode failure. */
pub fn try_load_holdem_strategy(path: &str) -> PokerResult<HoldemStrategy> {
    let file = std::fs::File::open(path)?;
    let mut reader = BufReader::new(file);

    if !is_json_strategy_path(path) && has_strategy_bin_magic(&mut reader)? {
        let raw_f32 = read_strategy_bin_f32(&mut reader, path)?;
        return Ok(raw_f32
            .into_iter()
            .map(|(k, v)| {
                let mut arr = [0.0; HOLDEM_NUM_ACTIONS];
                for (dst, &src) in arr.iter_mut().zip(v.iter()) {
                    *dst = f64::from(src);
                }
                (k, arr)
            })
            .collect());
    }

    let raw: HashMap<String, Vec<f64>> = serde_json::from_reader(reader)?;
    Ok(raw
        .into_iter()
        .map(|(k, v)| (k, vec_to_probs(&v, |x| x)))
        .collect())
}

/** Hold'em Strategy Loader (supports legacy 4-action / modern 6-action JSON and native `.bin` formats) */
pub fn load_holdem_strategy(path: &str) -> Option<HoldemStrategy> {
    try_load_holdem_strategy(path).ok()
}

/** Blends blueprint strategy lookup from any `StrategySource` with tactical heuristic fallback. */
pub fn find_strategy_or_fallback_source<S: StrategySource + ?Sized>(
    strategy: &S,
    hole: &[HCard; 2],
    board: &[HCard],
    round: u8,
    to_call: i32,
    pot: i32,
    legal: &[u8],
) -> Vec<f64> {
    let fallback = get_holdem_fallback_strategy(&FallbackRequest {
        hole: *hole,
        board,
        round,
        to_call,
        pot,
        legal,
        ..Default::default()
    });

    let model_avg = if round == ROUND_PREFLOP {
        let (_, name) = preflop_bucket(hole[0], hole[1]);
        let mut sum_probs = [0.0f64; HOLDEM_NUM_ACTIONS];
        let mut hits = 0usize;
        for suffix in ["", "c", "r", "t", "h", "cc", "rc"] {
            let key = format!("P:{name}/{suffix}");
            if let Some(arr) = strategy.lookup_key(&key) {
                for (dst, src) in sum_probs.iter_mut().zip(arr) {
                    *dst += src;
                }
                hits += 1;
            }
        }
        (hits > 0).then(|| sum_probs.map(|v| v / hits as f64))
    } else {
        let empty_hist = [RoundHistory::new(); 4];
        lookup_strategy_source_hierarchical_with_stack(
            strategy,
            hole,
            board,
            round,
            &empty_hist,
            100,
        )
        .or_else(|| {
            if strategy.is_emd() {
                let emd = strategy.emd_abstraction().or_else(|| {
                    crate::cfr::abstraction::EmdAbstraction::global().map(std::sync::Arc::as_ref)
                })?;
                let bucket = emd.bucket(round, *hole, board);
                let k = crate::cfr::abstraction::get_holdem_infoset_key_emd_with_bucket(
                    bucket,
                    round,
                    &empty_hist,
                );
                strategy.lookup_key(&k)
            } else {
                let bucket = postflop_equity_bucket(hole, board) as u8;
                let k = get_holdem_infoset_key_with_bucket(hole, bucket, round, &empty_hist);
                strategy.lookup_key(&k)
            }
        })
    };

    if let Some(avg) = model_avg {
        let mut blended = [0.0f64; HOLDEM_NUM_ACTIONS];
        let mut sum = 0.0f64;
        for &a in legal {
            let idx = a as usize;
            let val = 0.55 * avg[idx] + 0.45 * fallback[idx];
            blended[idx] = val.max(0.0);
            sum += blended[idx];
        }
        if sum > 1e-9 {
            for &a in legal {
                blended[a as usize] /= sum;
            }
            return blended.to_vec();
        }
    }
    fallback.to_vec()
}

pub fn find_strategy_or_fallback(
    strategy: &HoldemStrategy,
    hole: &[HCard; 2],
    board: &[HCard],
    round: u8,
    to_call: i32,
    pot: i32,
    legal: &[u8],
) -> Vec<f64> {
    let fallback = get_holdem_fallback_strategy(&FallbackRequest {
        hole: *hole,
        board,
        round,
        to_call,
        pot,
        legal,
        ..Default::default()
    });

    let prefix = if round == ROUND_PREFLOP {
        let (_, name) = preflop_bucket(hole[0], hole[1]);
        format!("P:{name}/")
    } else {
        let bucket = postflop_equity_bucket(hole, board);
        let r_code = match round {
            ROUND_FLOP => "F",
            ROUND_TURN => "T",
            ROUND_RIVER => "R",
            _ => "X",
        };
        format!("{r_code}:B{bucket:02}")
    };

    let matches: Vec<&[f64; HOLDEM_NUM_ACTIONS]> = strategy
        .iter()
        .filter(|(k, _)| {
            if round == ROUND_PREFLOP {
                k.starts_with(&prefix)
            } else {
                k.contains(&prefix)
            }
        })
        .map(|(_, v)| v)
        .collect();

    if !matches.is_empty() {
        let n = matches.len() as f64;
        let mut model_avg = [0.0f64; HOLDEM_NUM_ACTIONS];
        for s in &matches {
            for i in 0..HOLDEM_NUM_ACTIONS {
                model_avg[i] += s[i] / n;
            }
        }
        let mut blended = [0.0f64; HOLDEM_NUM_ACTIONS];
        let mut sum = 0.0f64;
        for &a in legal {
            let idx = a as usize;
            let val = 0.55 * model_avg[idx] + 0.45 * fallback[idx];
            blended[idx] = val.max(0.0);
            sum += blended[idx];
        }
        if sum > 1e-9 {
            for &a in legal {
                blended[a as usize] /= sum;
            }
            blended.to_vec()
        } else {
            fallback.to_vec()
        }
    } else {
        fallback.to_vec()
    }
}
