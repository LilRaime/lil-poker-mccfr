/*!
 * K-Means + Earth Mover's Distance (EMD) Card Abstraction (`LPEM0001`).
 *
 * - **Flop (`0..=199`)**: Exact suit-isomorphic lookup over all `1,286,792` canonical
 *   `(hole, flop)` orbits (`5.16 MiB`, `~15 ns`).
 * - **Turn (`0..=199`)**: Suit-isomorphic `36 -> 64 -> 16` CDF MLP + windowed (`±24`)
 *   exact 1D EMD nearest-centroid search.
 * - **River (`0..=199`)**: Suit-isomorphic `36 -> 64 -> 8` Pluribus OCHS MLP + windowed
 *   (`±24`) L2 nearest-centroid search.
 */

mod canon;
mod features;
mod kmeans;
mod mlp;
mod trainer;

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::{Arc, OnceLock};

pub use canon::{
    EXACT_CANONICAL_FLOPS, FLOP_DIR_LEN, FlopEmdLut, canonical_flop_code, decode_flop_code,
    enumerate_canonical_flops,
};
pub use features::{EMD_FEAT_DIM, extract_postflop_features_for_board};
pub use kmeans::StreetClusterReport;
pub use mlp::{EMD_CDF_BINS, EMD_HIDDEN_DIM, EMD_OCHS_DIM, EmdMlp, MlpValMetrics};
pub use trainer::{EmdTrainConfig, EmdTrainReport, train_emd_abstraction};

use crate::{
    PokerError, PokerResult,
    cfr::abstraction::texture::{FastBoardSummary, compute_board_summary},
    game::{
        config::{NUM_EMD_BUCKETS, ROUND_FLOP, ROUND_RIVER, ROUND_TURN},
        holdem::{Card, evaluate_7cards},
    },
};
use features::extract_postflop_features;

/** Binary file magic identifying K-Means + EMD abstraction tables (`LPEM0001`). */
pub const EMD_MAGIC: &[u8; 8] = b"LPEM0001";
/** Default runtime path for the generated K-Means + EMD abstraction file. */
pub const DEFAULT_EMD_PATH: &str = "models/holdem_emd.bin";
/** Number of K-Means + EMD clusters per postflop street (`0..=199`). */
pub const EMD_NUM_BUCKETS: usize = NUM_EMD_BUCKETS;

const EMD_VERSION: u16 = 1;
const SEARCH_WINDOW_RADIUS: usize = 24;

static GLOBAL_EMD: OnceLock<Arc<EmdAbstraction>> = OnceLock::new();

#[inline(always)]
pub(super) fn emd_l1_cdf(a: &[f32; EMD_CDF_BINS], b: &[f32; EMD_CDF_BINS]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..EMD_CDF_BINS {
        s += (a[i] - b[i]).abs();
    }
    s
}

#[inline(always)]
pub(super) fn cdf_mean_ehs(cdf: &[f32; EMD_CDF_BINS]) -> f32 {
    let mut prev = 0.0f32;
    let mut mean = 0.0f32;
    let inv_bins = 1.0 / EMD_CDF_BINS as f32;
    for (i, &c) in cdf.iter().enumerate() {
        let p = (c - prev).max(0.0);
        prev = c;
        mean += ((i as f32) + 0.5) * inv_bins * p;
    }
    mean
}

#[inline(always)]
pub(super) fn l2_sq_ochs(a: &[f32; EMD_OCHS_DIM], b: &[f32; EMD_OCHS_DIM]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..EMD_OCHS_DIM {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

#[inline(always)]
pub(super) fn ochs_mean(ochs: &[f32; EMD_OCHS_DIM]) -> f32 {
    let mut s = 0.0f32;
    for &v in ochs {
        s += v;
    }
    s / EMD_OCHS_DIM as f32
}

/** Loaded K-Means + EMD card abstraction for Flop, Turn, and River. */
#[derive(Clone, Debug)]
pub struct EmdAbstraction {
    pub flop_lut: FlopEmdLut,
    pub turn_centroids: Box<[[f32; EMD_CDF_BINS]]>,
    pub turn_means: Box<[f32]>,
    pub turn_mlp: EmdMlp<EMD_CDF_BINS>,
    pub river_centroids: Box<[[f32; EMD_OCHS_DIM]]>,
    pub river_means: Box<[f32]>,
    pub river_mlp: EmdMlp<EMD_OCHS_DIM>,
}

impl EmdAbstraction {
    /** Returns the number of clusters per postflop street (`200`). */
    #[inline]
    pub fn num_buckets(&self) -> usize {
        self.turn_centroids.len()
    }

    /** Returns approximate resident memory footprint in bytes. */
    pub fn ram_bytes(&self) -> usize {
        self.flop_lut.ram_bytes()
            + self.turn_centroids.len() * EMD_CDF_BINS * 4
            + self.turn_means.len() * 4
            + self.river_centroids.len() * EMD_OCHS_DIM * 4
            + self.river_means.len() * 4
            + self.turn_mlp.ram_bytes()
            + self.river_mlp.ram_bytes()
    }

    /** Returns the sorted Turn centroid expected-EHS slice (`0.0..=1.0`). */
    #[inline]
    pub fn turn_means(&self) -> &[f32] {
        &self.turn_means
    }

    /** Returns the sorted River centroid mean-OCHS slice (`0.0..=1.0`). */
    #[inline]
    pub fn river_means(&self) -> &[f32] {
        &self.river_means
    }

    #[inline(always)]
    fn nearest_windowed<const D: usize>(
        query: &[f32; D],
        query_mean: f32,
        centroids: &[[f32; D]],
        means: &[f32],
        dist_fn: impl Fn(&[f32; D], &[f32; D]) -> f32,
    ) -> u8 {
        let k = centroids.len();
        if k == 0 {
            return 0;
        }
        let center = means.partition_point(|&m| m < query_mean).min(k - 1);
        let lo = center.saturating_sub(SEARCH_WINDOW_RADIUS);
        let hi = (center + SEARCH_WINDOW_RADIUS + 1).min(k);
        let mut best_idx = center;
        let mut best_d = f32::INFINITY;
        for (i, cent) in centroids.iter().enumerate().take(hi).skip(lo) {
            let d = dist_fn(query, cent);
            if d < best_d {
                best_d = d;
                best_idx = i;
            }
        }
        best_idx as u8
    }

    /** Zero-allocation cluster lookup using precomputed 7-card score and `FastBoardSummary`. */
    #[inline]
    pub(crate) fn bucket_with_summary(
        &self,
        round: u8,
        hole: [Card; 2],
        board: &[Card],
        score: u64,
        summary: FastBoardSummary,
    ) -> u8 {
        match round {
            ROUND_FLOP if board.len() >= 3 => {
                self.flop_lut.lookup(hole, [board[0], board[1], board[2]])
            }
            ROUND_TURN if board.len() >= 4 => {
                let feat = extract_postflop_features(hole, &board[..4], score, summary);
                let (cdf, mean_ehs) = self.turn_mlp.predict_cdf(&feat);
                Self::nearest_windowed(
                    &cdf,
                    mean_ehs,
                    &self.turn_centroids,
                    &self.turn_means,
                    emd_l1_cdf,
                )
            }
            ROUND_RIVER if board.len() >= 5 => {
                let feat = extract_postflop_features(hole, &board[..5], score, summary);
                let (ochs, mean_o) = self.river_mlp.predict_ochs(&feat);
                Self::nearest_windowed(
                    &ochs,
                    mean_o,
                    &self.river_centroids,
                    &self.river_means,
                    l2_sq_ochs,
                )
            }
            _ => 0,
        }
    }

    /** Computes the EMD cluster ID (`0..=199`) for a postflop `(round, hole, board)` spot. */
    #[inline]
    pub fn bucket(&self, round: u8, hole: [Card; 2], board: &[Card]) -> u8 {
        if round == ROUND_FLOP && board.len() >= 3 {
            return self.flop_lut.lookup(hole, [board[0], board[1], board[2]]);
        }
        let b_len = match round {
            ROUND_TURN => 4,
            ROUND_RIVER => 5,
            _ => return 0,
        };
        if board.len() < b_len {
            return 0;
        }
        let b_slice = &board[..b_len];
        let summary = compute_board_summary(b_slice);
        let score = evaluate_7cards(&hole, b_slice);
        self.bucket_with_summary(round, hole, b_slice, score, summary)
    }

    /** Writes the binary `LPEM0001` abstraction table to any output stream. */
    pub fn write_to_writer<W: Write>(&self, w: &mut W) -> PokerResult<()> {
        w.write_all(EMD_MAGIC)?;
        w.write_all(&EMD_VERSION.to_le_bytes())?;
        w.write_all(&(self.num_buckets() as u16).to_le_bytes())?;
        w.write_all(&(EMD_FEAT_DIM as u16).to_le_bytes())?;
        w.write_all(&(EMD_HIDDEN_DIM as u16).to_le_bytes())?;
        w.write_all(&(self.flop_lut.dir.len() as u32).to_le_bytes())?;
        w.write_all(&(self.flop_lut.entries.len() as u64).to_le_bytes())?;

        for &d in self.flop_lut.dir.iter() {
            w.write_all(&d.to_le_bytes())?;
        }
        for &e in self.flop_lut.entries.iter() {
            w.write_all(&e.to_le_bytes())?;
        }
        for cent in self.turn_centroids.iter() {
            for &v in cent {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        for &m in self.turn_means.iter() {
            w.write_all(&m.to_le_bytes())?;
        }
        write_mlp(w, &self.turn_mlp)?;
        for cent in self.river_centroids.iter() {
            for &v in cent {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        for &m in self.river_means.iter() {
            w.write_all(&m.to_le_bytes())?;
        }
        write_mlp(w, &self.river_mlp)?;
        Ok(())
    }

    /** Reads and validates a binary `LPEM0001` abstraction table from any input stream. */
    pub fn read_from_reader<R: Read>(r: &mut R, path: &str) -> PokerResult<Self> {
        let invalid = |detail: String| PokerError::InvalidFormat {
            path: path.to_string(),
            detail,
        };
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != EMD_MAGIC {
            return Err(invalid("missing LPEM0001 header magic".into()));
        }
        let version = read_u16_le(r)?;
        if version != EMD_VERSION {
            return Err(invalid(format!("unsupported version {version}")));
        }
        let k = usize::from(read_u16_le(r)?);
        if k == 0 || k > 255 {
            return Err(invalid(format!("invalid cluster count {k}")));
        }
        let feat_dim = usize::from(read_u16_le(r)?);
        if feat_dim != EMD_FEAT_DIM {
            return Err(invalid(format!(
                "invalid feature dim {feat_dim} (expected {EMD_FEAT_DIM})"
            )));
        }
        let hidden_dim = usize::from(read_u16_le(r)?);
        if hidden_dim != EMD_HIDDEN_DIM {
            return Err(invalid(format!(
                "invalid hidden dim {hidden_dim} (expected {EMD_HIDDEN_DIM})"
            )));
        }
        let dir_len = read_u32_le(r)? as usize;
        if dir_len != FLOP_DIR_LEN {
            return Err(invalid(format!(
                "invalid flop directory length {dir_len} (expected {FLOP_DIR_LEN})"
            )));
        }
        let entries_len_u64 = read_u64_le(r)?;
        if entries_len_u64 > 5_000_000 {
            return Err(invalid(format!(
                "flop entry count {entries_len_u64} exceeds limit"
            )));
        }
        let entries_len = entries_len_u64 as usize;

        let mut dir = vec![0u32; dir_len];
        for slot in &mut dir {
            *slot = read_u32_le(r)?;
        }
        let mut entries = vec![0u32; entries_len];
        for slot in &mut entries {
            *slot = read_u32_le(r)?;
        }

        let mut turn_centroids = vec![[0.0f32; EMD_CDF_BINS]; k];
        for cent in &mut turn_centroids {
            for slot in cent.iter_mut() {
                *slot = read_f32_le(r)?;
            }
        }
        let mut turn_means = vec![0.0f32; k];
        for slot in &mut turn_means {
            *slot = read_f32_le(r)?;
        }
        let turn_mlp = read_mlp::<_, EMD_CDF_BINS>(r)?;

        let mut river_centroids = vec![[0.0f32; EMD_OCHS_DIM]; k];
        for cent in &mut river_centroids {
            for slot in cent.iter_mut() {
                *slot = read_f32_le(r)?;
            }
        }
        let mut river_means = vec![0.0f32; k];
        for slot in &mut river_means {
            *slot = read_f32_le(r)?;
        }
        let river_mlp = read_mlp::<_, EMD_OCHS_DIM>(r)?;

        Ok(Self {
            flop_lut: FlopEmdLut {
                dir: dir.into_boxed_slice(),
                entries: entries.into_boxed_slice(),
            },
            turn_centroids: turn_centroids.into_boxed_slice(),
            turn_means: turn_means.into_boxed_slice(),
            turn_mlp,
            river_centroids: river_centroids.into_boxed_slice(),
            river_means: river_means.into_boxed_slice(),
            river_mlp,
        })
    }

    /** Atomically serializes the abstraction table in binary `LPEM0001` format. */
    pub fn save_to_file(&self, path: &str) -> PokerResult<()> {
        if let Some(parent) = Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let tmp_path = format!("{path}.{}.tmp", std::process::id());
        let res = (|| -> PokerResult<()> {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
            self.write_to_writer(&mut w)?;
            w.flush()?;
            Ok(())
        })();
        if let Err(err) = res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /** Loads and validates an `LPEM0001` K-Means + EMD abstraction table. */
    pub fn load_from_file(path: &str) -> PokerResult<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::with_capacity(4 * 1024 * 1024, file);
        Self::read_from_reader(&mut r, path)
    }

    /** Loads an EMD abstraction from `path` if the file exists and parses cleanly. */
    pub fn load_if_exists(path: &str) -> Option<Self> {
        if path.is_empty() || !Path::new(path).exists() {
            return None;
        }
        Self::load_from_file(path).ok()
    }

    /** Loads the default `models/holdem_emd.bin` model if present on disk. */
    pub fn load_default() -> Option<Self> {
        Self::load_if_exists(DEFAULT_EMD_PATH)
    }

    /** Returns the process-wide loaded `EmdAbstraction`, if initialized. */
    #[inline(always)]
    pub fn global() -> Option<&'static Arc<Self>> {
        GLOBAL_EMD.get()
    }

    /** Registers the process-wide `EmdAbstraction` once; returns the active reference. */
    pub fn init_global(emd: Arc<Self>) -> &'static Arc<Self> {
        GLOBAL_EMD.get_or_init(|| emd)
    }

    /** Loads and registers the process-wide `EmdAbstraction` from `path` if not yet set. */
    pub fn init_global_from_path(path: &str) -> PokerResult<&'static Arc<Self>> {
        if let Some(existing) = GLOBAL_EMD.get() {
            return Ok(existing);
        }
        let loaded = Arc::new(Self::load_from_file(path)?);
        Ok(GLOBAL_EMD.get_or_init(|| loaded))
    }
}

fn write_mlp<W: Write, const OUT: usize>(w: &mut W, mlp: &EmdMlp<OUT>) -> PokerResult<()> {
    for row in mlp.w1.iter() {
        for &v in row {
            w.write_all(&v.to_le_bytes())?;
        }
    }
    for &v in &mlp.b1 {
        w.write_all(&v.to_le_bytes())?;
    }
    for row in mlp.w2.iter() {
        for &v in row {
            w.write_all(&v.to_le_bytes())?;
        }
    }
    for &v in &mlp.b2 {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_mlp<R: Read, const OUT: usize>(r: &mut R) -> PokerResult<EmdMlp<OUT>> {
    let mut w1 = Box::new([[0.0f32; EMD_FEAT_DIM]; EMD_HIDDEN_DIM]);
    for row in w1.iter_mut() {
        for slot in row.iter_mut() {
            *slot = read_f32_le(r)?;
        }
    }
    let mut b1 = [0.0f32; EMD_HIDDEN_DIM];
    for slot in &mut b1 {
        *slot = read_f32_le(r)?;
    }
    let mut w2 = Box::new([[0.0f32; EMD_HIDDEN_DIM]; OUT]);
    for row in w2.iter_mut() {
        for slot in row.iter_mut() {
            *slot = read_f32_le(r)?;
        }
    }
    let mut b2 = [0.0f32; OUT];
    for slot in &mut b2 {
        *slot = read_f32_le(r)?;
    }
    Ok(EmdMlp::from_weights(w1, b1, w2, b2))
}

#[inline]
fn read_u16_le<R: Read>(r: &mut R) -> PokerResult<u16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

#[inline]
fn read_u32_le<R: Read>(r: &mut R) -> PokerResult<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

#[inline]
fn read_u64_le<R: Read>(r: &mut R) -> PokerResult<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

#[inline]
fn read_f32_le<R: Read>(r: &mut R) -> PokerResult<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}
