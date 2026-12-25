/*!
 * Zero-Allocation Pure-Rust MLPs (`36 -> 64 -> 16` Turn CDF, `36 -> 64 -> 8` River OCHS)
 * with Parallel Mini-Batch Adam Trainers.
 */

use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rayon::prelude::*;

use super::features::EMD_FEAT_DIM;

/** Hidden layer width for Turn and River distillation MLPs. */
pub const EMD_HIDDEN_DIM: usize = 64;
/** Number of histogram / CDF bins representing future EHS distributions. */
pub const EMD_CDF_BINS: usize = 16;
/** Dimensionality of Pluribus Opponent Cluster Hand Strength (OCHS) vectors. */
pub const EMD_OCHS_DIM: usize = 8;

const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;
const LR_MAX: f32 = 3e-3;
const LR_MIN: f32 = 1e-4;
const BATCH_SIZE: usize = 512;

/** Validation metrics returned after training a distillation MLP. */
#[derive(Debug, Clone, Copy, Default)]
pub struct MlpValMetrics {
    /** Held-out validation EMD L1 (Turn CDF) or L2 RMSE (River OCHS). */
    pub dist_error: f64,
    /** Held-out validation RMSE on expected EHS / mean OCHS. */
    pub mean_rmse: f64,
    /** Number of held-out validation samples evaluated. */
    pub val_samples: usize,
}

/** Fixed-size two-layer feed-forward network (`36 -> 64 -> OUT`) with transposed inference layout. */
#[derive(Clone, Debug)]
pub struct EmdMlp<const OUT: usize> {
    pub w1: Box<[[f32; EMD_FEAT_DIM]; EMD_HIDDEN_DIM]>,
    pub b1: [f32; EMD_HIDDEN_DIM],
    pub w2: Box<[[f32; EMD_HIDDEN_DIM]; OUT]>,
    pub b2: [f32; OUT],
    w1_t: Box<[[f32; EMD_HIDDEN_DIM]; EMD_FEAT_DIM]>,
    w2_t: Box<[[f32; OUT]; EMD_HIDDEN_DIM]>,
}

impl<const OUT: usize> EmdMlp<OUT> {
    /** Builds an `EmdMlp` from raw weight matrices and precomputes transposed inference layouts. */
    pub(crate) fn from_weights(
        w1: Box<[[f32; EMD_FEAT_DIM]; EMD_HIDDEN_DIM]>,
        b1: [f32; EMD_HIDDEN_DIM],
        w2: Box<[[f32; EMD_HIDDEN_DIM]; OUT]>,
        b2: [f32; OUT],
    ) -> Self {
        let mut mlp = Self {
            w1,
            b1,
            w2,
            b2,
            w1_t: Box::new([[0.0f32; EMD_HIDDEN_DIM]; EMD_FEAT_DIM]),
            w2_t: Box::new([[0.0f32; OUT]; EMD_HIDDEN_DIM]),
        };
        mlp.rebuild_transposed();
        mlp
    }

    /** Refreshes the transposed weight matrices (`w1_t`, `w2_t`) after training updates. */
    pub(crate) fn rebuild_transposed(&mut self) {
        for i in 0..EMD_HIDDEN_DIM {
            for j in 0..EMD_FEAT_DIM {
                self.w1_t[j][i] = self.w1[i][j];
            }
        }
        for k in 0..OUT {
            for i in 0..EMD_HIDDEN_DIM {
                self.w2_t[i][k] = self.w2[k][i];
            }
        }
    }

    /** Returns approximate heap payload bytes including transposed inference matrices. */
    #[inline]
    pub fn ram_bytes(&self) -> usize {
        std::mem::size_of_val(&*self.w1)
            + std::mem::size_of_val(&*self.w2)
            + std::mem::size_of_val(&*self.w1_t)
            + std::mem::size_of_val(&*self.w2_t)
    }

    /** Creates an MLP with deterministic He weight initialization. */
    pub fn init_he(seed: u64) -> Self {
        let mut rng = SmallRng::seed_from_u64(seed);
        let s1 = (2.0f32 / EMD_FEAT_DIM as f32).sqrt();
        let s2 = (2.0f32 / EMD_HIDDEN_DIM as f32).sqrt();

        let mut w1 = Box::new([[0.0f32; EMD_FEAT_DIM]; EMD_HIDDEN_DIM]);
        for row in w1.iter_mut() {
            for val in row.iter_mut() {
                *val = sample_uniform_sym(&mut rng) * s1 * 1.2;
            }
        }
        let mut w2 = Box::new([[0.0f32; EMD_HIDDEN_DIM]; OUT]);
        for row in w2.iter_mut() {
            for val in row.iter_mut() {
                *val = sample_uniform_sym(&mut rng) * s2 * 1.2;
            }
        }
        Self::from_weights(w1, [0.0; EMD_HIDDEN_DIM], w2, [0.0; OUT])
    }

    #[inline(always)]
    fn forward_raw(&self, x: &[f32; EMD_FEAT_DIM]) -> ([f32; EMD_HIDDEN_DIM], [f32; OUT]) {
        let mut h = [0.0f32; EMD_HIDDEN_DIM];
        for i in 0..EMD_HIDDEN_DIM {
            let mut acc = self.b1[i];
            let row = &self.w1[i];
            for j in 0..EMD_FEAT_DIM {
                acc += row[j] * x[j];
            }
            h[i] = if acc > 0.0 { acc } else { 0.0 };
        }
        let mut out = [0.0f32; OUT];
        for k in 0..OUT {
            let mut acc = self.b2[k];
            let row = &self.w2[k];
            for i in 0..EMD_HIDDEN_DIM {
                acc += row[i] * h[i];
            }
            out[k] = acc;
        }
        (h, out)
    }

    #[inline(always)]
    pub fn forward_logits(&self, x: &[f32; EMD_FEAT_DIM]) -> [f32; OUT] {
        let mut h = self.b1;
        for (j, &xj) in x.iter().enumerate() {
            if xj != 0.0 {
                let row = &self.w1_t[j];
                for (hi, &w) in h.iter_mut().zip(row.iter()) {
                    *hi += xj * w;
                }
            }
        }
        let mut out = self.b2;
        for (i, &hi) in h.iter().enumerate() {
            if hi > 0.0 {
                let row = &self.w2_t[i];
                for (ok, &w) in out.iter_mut().zip(row.iter()) {
                    *ok += hi * w;
                }
            }
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn forward_raw_logits(&self, x: &[f32; EMD_FEAT_DIM]) -> [f32; OUT] {
        self.forward_raw(x).1
    }
}

#[inline(always)]
fn sample_uniform_sym(rng: &mut SmallRng) -> f32 {
    rng.random::<f32>() * 2.0 - 1.0
}

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    let clamped = x.clamp(-20.0, 20.0);
    1.0 / (1.0 + (-clamped).exp())
}

#[inline(always)]
fn softmax_16(logits: &[f32; EMD_CDF_BINS]) -> [f32; EMD_CDF_BINS] {
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_l {
            max_l = v;
        }
    }
    let mut probs = [0.0f32; EMD_CDF_BINS];
    let mut sum = 0.0f32;
    for i in 0..EMD_CDF_BINS {
        let e = (logits[i] - max_l).exp();
        probs[i] = e;
        sum += e;
    }
    let inv = if sum > 1e-12 {
        1.0 / sum
    } else {
        1.0 / EMD_CDF_BINS as f32
    };
    for p in &mut probs {
        *p *= inv;
    }
    probs
}

impl EmdMlp<EMD_CDF_BINS> {
    /** Predicts a monotonic 16-bin future-EHS CDF and its expected EHS (`0.0..=1.0`). */
    #[inline]
    pub fn predict_cdf(&self, x: &[f32; EMD_FEAT_DIM]) -> ([f32; EMD_CDF_BINS], f32) {
        let logits = self.forward_logits(x);
        let probs = softmax_16(&logits);
        let mut cdf = [0.0f32; EMD_CDF_BINS];
        let mut run = 0.0f32;
        let mut mean_ehs = 0.0f32;
        let inv_bins = 1.0 / EMD_CDF_BINS as f32;
        for i in 0..EMD_CDF_BINS {
            run += probs[i];
            cdf[i] = run;
            mean_ehs += ((i as f32) + 0.5) * inv_bins * probs[i];
        }
        cdf[EMD_CDF_BINS - 1] = 1.0;
        (cdf, mean_ehs.clamp(0.0, 1.0))
    }
}

impl EmdMlp<EMD_OCHS_DIM> {
    /** Predicts an 8-dim Pluribus OCHS equity vector and its mean equity (`0.0..=1.0`). */
    #[inline]
    pub fn predict_ochs(&self, x: &[f32; EMD_FEAT_DIM]) -> ([f32; EMD_OCHS_DIM], f32) {
        let logits = self.forward_logits(x);
        let mut out = [0.0f32; EMD_OCHS_DIM];
        let mut sum = 0.0f32;
        for i in 0..EMD_OCHS_DIM {
            let v = sigmoid_f32(logits[i]);
            out[i] = v;
            sum += v;
        }
        (out, (sum / EMD_OCHS_DIM as f32).clamp(0.0, 1.0))
    }
}

struct MlpGrads<const OUT: usize> {
    dw1: Box<[[f32; EMD_FEAT_DIM]; EMD_HIDDEN_DIM]>,
    db1: [f32; EMD_HIDDEN_DIM],
    dw2: Box<[[f32; EMD_HIDDEN_DIM]; OUT]>,
    db2: [f32; OUT],
}

impl<const OUT: usize> MlpGrads<OUT> {
    fn zeros() -> Self {
        Self {
            dw1: Box::new([[0.0f32; EMD_FEAT_DIM]; EMD_HIDDEN_DIM]),
            db1: [0.0; EMD_HIDDEN_DIM],
            dw2: Box::new([[0.0f32; EMD_HIDDEN_DIM]; OUT]),
            db2: [0.0; OUT],
        }
    }

    fn merge(&mut self, other: Self) {
        for i in 0..EMD_HIDDEN_DIM {
            self.db1[i] += other.db1[i];
            for j in 0..EMD_FEAT_DIM {
                self.dw1[i][j] += other.dw1[i][j];
            }
        }
        for k in 0..OUT {
            self.db2[k] += other.db2[k];
            for i in 0..EMD_HIDDEN_DIM {
                self.dw2[k][i] += other.dw2[k][i];
            }
        }
    }
}

struct AdamState<const OUT: usize> {
    m_w1: Box<[[f32; EMD_FEAT_DIM]; EMD_HIDDEN_DIM]>,
    v_w1: Box<[[f32; EMD_FEAT_DIM]; EMD_HIDDEN_DIM]>,
    m_b1: [f32; EMD_HIDDEN_DIM],
    v_b1: [f32; EMD_HIDDEN_DIM],
    m_w2: Box<[[f32; EMD_HIDDEN_DIM]; OUT]>,
    v_w2: Box<[[f32; EMD_HIDDEN_DIM]; OUT]>,
    m_b2: [f32; OUT],
    v_b2: [f32; OUT],
    step: u32,
}

impl<const OUT: usize> AdamState<OUT> {
    fn new() -> Self {
        Self {
            m_w1: Box::new([[0.0f32; EMD_FEAT_DIM]; EMD_HIDDEN_DIM]),
            v_w1: Box::new([[0.0f32; EMD_FEAT_DIM]; EMD_HIDDEN_DIM]),
            m_b1: [0.0; EMD_HIDDEN_DIM],
            v_b1: [0.0; EMD_HIDDEN_DIM],
            m_w2: Box::new([[0.0f32; EMD_HIDDEN_DIM]; OUT]),
            v_w2: Box::new([[0.0f32; EMD_HIDDEN_DIM]; OUT]),
            m_b2: [0.0; OUT],
            v_b2: [0.0; OUT],
            step: 0,
        }
    }

    fn update(&mut self, mlp: &mut EmdMlp<OUT>, grads: &MlpGrads<OUT>, lr: f32, inv_batch: f32) {
        self.step += 1;
        let t = self.step as i32;
        let bc1 = 1.0 - ADAM_BETA1.powi(t);
        let bc2 = 1.0 - ADAM_BETA2.powi(t);

        let step_param = |p: &mut f32, m: &mut f32, v: &mut f32, g_raw: f32| {
            let g = g_raw * inv_batch;
            *m = ADAM_BETA1 * *m + (1.0 - ADAM_BETA1) * g;
            *v = ADAM_BETA2 * *v + (1.0 - ADAM_BETA2) * g * g;
            let m_hat = *m / bc1;
            let v_hat = *v / bc2;
            *p -= lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
        };

        for i in 0..EMD_HIDDEN_DIM {
            step_param(
                &mut mlp.b1[i],
                &mut self.m_b1[i],
                &mut self.v_b1[i],
                grads.db1[i],
            );
            for j in 0..EMD_FEAT_DIM {
                step_param(
                    &mut mlp.w1[i][j],
                    &mut self.m_w1[i][j],
                    &mut self.v_w1[i][j],
                    grads.dw1[i][j],
                );
            }
        }
        for k in 0..OUT {
            step_param(
                &mut mlp.b2[k],
                &mut self.m_b2[k],
                &mut self.v_b2[k],
                grads.db2[k],
            );
            for i in 0..EMD_HIDDEN_DIM {
                step_param(
                    &mut mlp.w2[k][i],
                    &mut self.m_w2[k][i],
                    &mut self.v_w2[k][i],
                    grads.dw2[k][i],
                );
            }
        }
    }
}

#[inline(always)]
fn accumulate_backprop<const OUT: usize>(
    mlp: &EmdMlp<OUT>,
    grads: &mut MlpGrads<OUT>,
    x: &[f32; EMD_FEAT_DIM],
    h: &[f32; EMD_HIDDEN_DIM],
    d_logits: &[f32; OUT],
) {
    let mut d_h = [0.0f32; EMD_HIDDEN_DIM];
    for k in 0..OUT {
        let dl = d_logits[k];
        grads.db2[k] += dl;
        let w2_row = &mlp.w2[k];
        let dw2_row = &mut grads.dw2[k];
        for i in 0..EMD_HIDDEN_DIM {
            dw2_row[i] += dl * h[i];
            d_h[i] += dl * w2_row[i];
        }
    }
    for i in 0..EMD_HIDDEN_DIM {
        if h[i] > 0.0 {
            let dh = d_h[i];
            grads.db1[i] += dh;
            let dw1_row = &mut grads.dw1[i];
            for j in 0..EMD_FEAT_DIM {
                dw1_row[j] += dh * x[j];
            }
        }
    }
}

#[inline]
fn cosine_lr(epoch: usize, total_epochs: usize) -> f32 {
    if total_epochs <= 1 {
        return LR_MAX;
    }
    let frac = epoch as f32 / (total_epochs - 1) as f32;
    let cos_t = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
    LR_MIN + (LR_MAX - LR_MIN) * cos_t
}

#[inline(always)]
fn smooth_l1_grad(diff: f32, delta: f32) -> f32 {
    if diff.abs() < delta {
        diff / delta
    } else if diff > 0.0 {
        1.0
    } else {
        -1.0
    }
}

/** Trains the Turn `36 -> 64 -> 16` CDF MLP using L2 + Smooth-L1 EMD loss and Adam. */
pub fn train_turn_cdf_mlp(
    features: &[[f32; EMD_FEAT_DIM]],
    targets: &[[f32; EMD_CDF_BINS]],
    epochs: usize,
    seed: u64,
) -> (EmdMlp<EMD_CDF_BINS>, MlpValMetrics) {
    assert_eq!(features.len(), targets.len());
    let n = features.len();
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = SmallRng::seed_from_u64(seed);
    order.shuffle(&mut rng);

    let val_len = (n / 10).max(1).min(n.saturating_sub(1));
    let train_len = n - val_len;
    let (val_idx, train_idx) = order.split_at(val_len);
    let mut train_order = train_idx.to_vec();

    let mut mlp = EmdMlp::<EMD_CDF_BINS>::init_he(seed.wrapping_add(11));
    let mut adam = AdamState::<EMD_CDF_BINS>::new();
    let inv_bins = 1.0 / EMD_CDF_BINS as f32;

    let batch_size = (train_len / 16).clamp(32, BATCH_SIZE);
    for epoch in 0..epochs.max(1) {
        train_order.shuffle(&mut rng);
        let lr = cosine_lr(epoch, epochs.max(1));
        for batch in train_order[..train_len].chunks(batch_size) {
            let mlp_ref = &mlp;
            let grads = batch
                .par_chunks(128)
                .map(|sub| {
                    let mut g = MlpGrads::<EMD_CDF_BINS>::zeros();
                    for &idx in sub {
                        let x = &features[idx];
                        let target = &targets[idx];
                        let (h, logits) = mlp_ref.forward_raw(x);
                        let probs = softmax_16(&logits);
                        let mut g_cdf = [0.0f32; EMD_CDF_BINS];
                        let mut run = 0.0f32;
                        for b in 0..EMD_CDF_BINS {
                            run += probs[b];
                            let diff = run - target[b];
                            g_cdf[b] = (2.0 * diff + 0.5 * smooth_l1_grad(diff, 0.05)) * inv_bins;
                        }
                        let mut g_p = [0.0f32; EMD_CDF_BINS];
                        let mut suf = 0.0f32;
                        for b in (0..EMD_CDF_BINS).rev() {
                            suf += g_cdf[b];
                            g_p[b] = suf;
                        }
                        let mut dot = 0.0f32;
                        for b in 0..EMD_CDF_BINS {
                            dot += probs[b] * g_p[b];
                        }
                        let mut d_logits = [0.0f32; EMD_CDF_BINS];
                        for b in 0..EMD_CDF_BINS {
                            d_logits[b] = probs[b] * (g_p[b] - dot);
                        }
                        accumulate_backprop(mlp_ref, &mut g, x, &h, &d_logits);
                    }
                    g
                })
                .reduce(MlpGrads::zeros, |mut a, b| {
                    a.merge(b);
                    a
                });
            adam.update(&mut mlp, &grads, lr, 1.0 / batch.len() as f32);
        }
    }
    mlp.rebuild_transposed();

    let (emd_sum, mean_sq_sum) = val_idx
        .par_iter()
        .map(|&idx| {
            let (pred_cdf, pred_mean) = mlp.predict_cdf(&features[idx]);
            let t_cdf = &targets[idx];
            let mut l1 = 0.0f64;
            let mut t_mean = 0.0f64;
            let mut prev_c = 0.0f32;
            for b in 0..EMD_CDF_BINS {
                l1 += f64::from((pred_cdf[b] - t_cdf[b]).abs());
                let p_b = (t_cdf[b] - prev_c).max(0.0);
                prev_c = t_cdf[b];
                t_mean += f64::from(((b as f32) + 0.5) * inv_bins * p_b);
            }
            let md = f64::from(pred_mean) - t_mean;
            (l1 * f64::from(inv_bins), md * md)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    let denom = val_idx.len().max(1) as f64;
    let metrics = MlpValMetrics {
        dist_error: emd_sum / denom,
        mean_rmse: (mean_sq_sum / denom).sqrt(),
        val_samples: val_idx.len(),
    };
    (mlp, metrics)
}

/** Trains the River `36 -> 64 -> 8` OCHS MLP using MSE through sigmoid and Adam. */
pub fn train_river_ochs_mlp(
    features: &[[f32; EMD_FEAT_DIM]],
    targets: &[[f32; EMD_OCHS_DIM]],
    epochs: usize,
    seed: u64,
) -> (EmdMlp<EMD_OCHS_DIM>, MlpValMetrics) {
    assert_eq!(features.len(), targets.len());
    let n = features.len();
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = SmallRng::seed_from_u64(seed);
    order.shuffle(&mut rng);

    let val_len = (n / 10).max(1).min(n.saturating_sub(1));
    let train_len = n - val_len;
    let (val_idx, train_idx) = order.split_at(val_len);
    let mut train_order = train_idx.to_vec();

    let mut mlp = EmdMlp::<EMD_OCHS_DIM>::init_he(seed.wrapping_add(29));
    let mut adam = AdamState::<EMD_OCHS_DIM>::new();
    let inv_dim = 1.0 / EMD_OCHS_DIM as f32;

    let batch_size = (train_len / 16).clamp(32, BATCH_SIZE);
    for epoch in 0..epochs.max(1) {
        train_order.shuffle(&mut rng);
        let lr = cosine_lr(epoch, epochs.max(1));
        for batch in train_order[..train_len].chunks(batch_size) {
            let mlp_ref = &mlp;
            let grads = batch
                .par_chunks(128)
                .map(|sub| {
                    let mut g = MlpGrads::<EMD_OCHS_DIM>::zeros();
                    for &idx in sub {
                        let x = &features[idx];
                        let target = &targets[idx];
                        let (h, logits) = mlp_ref.forward_raw(x);
                        let mut d_logits = [0.0f32; EMD_OCHS_DIM];
                        for b in 0..EMD_OCHS_DIM {
                            let p = sigmoid_f32(logits[b]);
                            let diff = p - target[b];
                            d_logits[b] = 2.0 * inv_dim * diff * p * (1.0 - p);
                        }
                        accumulate_backprop(mlp_ref, &mut g, x, &h, &d_logits);
                    }
                    g
                })
                .reduce(MlpGrads::zeros, |mut a, b| {
                    a.merge(b);
                    a
                });
            adam.update(&mut mlp, &grads, lr, 1.0 / batch.len() as f32);
        }
    }
    mlp.rebuild_transposed();

    let (sq_sum, mean_sq_sum) = val_idx
        .par_iter()
        .map(|&idx| {
            let (pred, pred_mean) = mlp.predict_ochs(&features[idx]);
            let t = &targets[idx];
            let mut sq = 0.0f64;
            let mut t_sum = 0.0f64;
            for b in 0..EMD_OCHS_DIM {
                let d = f64::from(pred[b] - t[b]);
                sq += d * d;
                t_sum += f64::from(t[b]);
            }
            let md = f64::from(pred_mean) - t_sum * f64::from(inv_dim);
            (sq * f64::from(inv_dim), md * md)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    let denom = val_idx.len().max(1) as f64;
    let metrics = MlpValMetrics {
        dist_error: (sq_sum / denom).sqrt(),
        mean_rmse: (mean_sq_sum / denom).sqrt(),
        val_samples: val_idx.len(),
    };
    (mlp, metrics)
}

#[cfg(test)]
mod tests {
    use super::{EMD_CDF_BINS, EMD_FEAT_DIM, EMD_OCHS_DIM, EmdMlp};
    use rand::{RngExt, SeedableRng, rngs::SmallRng};

    #[test]
    fn test_emd_mlp_transposed_forward_matches_raw() {
        let mut rng = SmallRng::seed_from_u64(12345);
        let turn_mlp = EmdMlp::<EMD_CDF_BINS>::init_he(11);
        let river_mlp = EmdMlp::<EMD_OCHS_DIM>::init_he(29);
        for _ in 0..64 {
            let mut x = [0.0f32; EMD_FEAT_DIM];
            for slot in &mut x {
                if rng.random_bool(0.45) {
                    *slot = rng.random::<f32>();
                }
            }
            let a_t = turn_mlp.forward_logits(&x);
            let b_t = turn_mlp.forward_raw_logits(&x);
            for (u, v) in a_t.iter().zip(b_t.iter()) {
                assert!((u - v).abs() < 1e-5, "turn mismatch: {u} vs {v}");
            }
            let a_r = river_mlp.forward_logits(&x);
            let b_r = river_mlp.forward_raw_logits(&x);
            for (u, v) in a_r.iter().zip(b_r.iter()) {
                assert!((u - v).abs() < 1e-5, "river mismatch: {u} vs {v}");
            }
        }
    }
}
