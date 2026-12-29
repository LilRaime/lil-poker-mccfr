/*!
 * Lightweight Pure-Rust 2-Layer MLP Value Network for Subgame Continuation Leaves.
 *
 * Predicts normalized future-betting EV delta `delta_norm in [-1, 1]` on top of
 * exact blocker-aware showdown equity, preserving zero-sum symmetry and exact
 * `eff_rem == 0` all-in convergence.
 */

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use std::fmt::Write;

use crate::cfr::abstraction::{
    BUCKET_FLUSH_MIN, BUCKET_MAX, BUCKET_STRONG_DRAW_MIN, BUCKET_TOP_PAIR_MIN, BUCKET_TWO_PAIR_MIN,
    BUCKET_WEAK_DRAW_MIN, BUCKET_WEAK_PAIR_MIN,
};

pub const LEAF_NET_IN: usize = 20;
pub const LEAF_NET_H1: usize = 48;
pub const LEAF_NET_H2: usize = 24;
const LEAKY_ALPHA: f32 = 0.05;

#[inline(always)]
fn leaky_relu(x: f32) -> f32 {
    if x > 0.0 { x } else { LEAKY_ALPHA * x }
}

/** Stack-only 2-layer MLP (`20 -> 48 LeakyReLU -> 24 LeakyReLU -> 1 tanh`). */
#[derive(Debug, Clone, Copy)]
pub struct LeafValueNet {
    pub w1: [[f32; LEAF_NET_IN]; LEAF_NET_H1],
    pub b1: [f32; LEAF_NET_H1],
    pub w2: [[f32; LEAF_NET_H1]; LEAF_NET_H2],
    pub b2: [f32; LEAF_NET_H2],
    pub w3: [f32; LEAF_NET_H2],
    pub b3: f32,
    pub enabled: bool,
}

impl LeafValueNet {
    /** Zero-initialized disabled network used as a safe fallback placeholder. */
    pub const fn disabled() -> Self {
        Self {
            w1: [[0.0; LEAF_NET_IN]; LEAF_NET_H1],
            b1: [0.0; LEAF_NET_H1],
            w2: [[0.0; LEAF_NET_H1]; LEAF_NET_H2],
            b2: [0.0; LEAF_NET_H2],
            w3: [0.0; LEAF_NET_H2],
            b3: 0.0,
            enabled: false,
        }
    }

    /** Zero-allocation forward pass returning normalized future-betting delta in `(-1, 1)`. */
    #[inline]
    pub fn predict_delta_norm(&self, x: &[f32; LEAF_NET_IN]) -> f32 {
        let mut h1 = [0.0f32; LEAF_NET_H1];
        for i in 0..LEAF_NET_H1 {
            let mut acc = self.b1[i];
            let row = &self.w1[i];
            for j in 0..LEAF_NET_IN {
                acc += row[j] * x[j];
            }
            h1[i] = leaky_relu(acc);
        }
        let mut h2 = [0.0f32; LEAF_NET_H2];
        for i in 0..LEAF_NET_H2 {
            let mut acc = self.b2[i];
            let row = &self.w2[i];
            for j in 0..LEAF_NET_H1 {
                acc += row[j] * h1[j];
            }
            h2[i] = leaky_relu(acc);
        }
        let mut out = self.b3;
        for j in 0..LEAF_NET_H2 {
            out += self.w3[j] * h2[j];
        }
        out.tanh()
    }
}

/** Upper bound scaling factor mapping normalized delta back to chips. */
#[inline]
pub fn leaf_max_future_swing(pot: f64, eff_rem: f64) -> f64 {
    (pot * 1.15).min(eff_rem * 0.95).max(0.0)
}

/** Feature inputs for a P0-vs-P1 continuation leaf cell. */
#[derive(Debug, Clone, Copy)]
pub struct LeafFeatureInputs {
    pub win_prob: f32,
    pub lose_prob: f32,
    pub b0_base: usize,
    pub b1_base: usize,
    pub spr: f32,
    pub is_river_leaf: bool,
    pub board_paired: bool,
    pub board_flush_danger: f32,
    pub board_straight_danger: f32,
}

/** Constructs the normalized 20-feature vector for a P0-vs-P1 continuation leaf cell. */
#[inline]
pub fn build_leaf_features(inp: &LeafFeatureInputs) -> [f32; LEAF_NET_IN] {
    let inv_bmax = 1.0 / (BUCKET_MAX as f32).max(1.0);
    let b0_norm = (inp.b0_base as f32 * inv_bmax).clamp(0.0, 1.0);
    let b1_norm = (inp.b1_base as f32 * inv_bmax).clamp(0.0, 1.0);
    let b0_draw = f32::from((BUCKET_WEAK_DRAW_MIN..BUCKET_WEAK_PAIR_MIN).contains(&inp.b0_base));
    let b1_draw = f32::from((BUCKET_WEAK_DRAW_MIN..BUCKET_WEAK_PAIR_MIN).contains(&inp.b1_base));
    let b0_strong_draw =
        f32::from((BUCKET_STRONG_DRAW_MIN..BUCKET_WEAK_PAIR_MIN).contains(&inp.b0_base));
    let b1_strong_draw =
        f32::from((BUCKET_STRONG_DRAW_MIN..BUCKET_WEAK_PAIR_MIN).contains(&inp.b1_base));
    let b0_tp_plus = f32::from(inp.b0_base >= BUCKET_TOP_PAIR_MIN);
    let b1_tp_plus = f32::from(inp.b1_base >= BUCKET_TOP_PAIR_MIN);
    let b0_two_pair_plus = f32::from(inp.b0_base >= BUCKET_TWO_PAIR_MIN);
    let b1_two_pair_plus = f32::from(inp.b1_base >= BUCKET_TWO_PAIR_MIN);
    let b0_nut = f32::from(inp.b0_base >= BUCKET_FLUSH_MIN);
    let b1_nut = f32::from(inp.b1_base >= BUCKET_FLUSH_MIN);
    let spr_clean = inp.spr.max(0.0);
    let spr_norm = spr_clean / (spr_clean + 3.0);
    let is_river = if inp.is_river_leaf { 1.0 } else { 0.0 };
    let paired = if inp.board_paired { 1.0 } else { 0.0 };
    let bucket_adv = (0.5 + 0.5 * (b0_norm - b1_norm)).clamp(0.0, 1.0);
    [
        inp.win_prob.clamp(0.0, 1.0),
        inp.lose_prob.clamp(0.0, 1.0),
        b0_norm,
        b1_norm,
        b0_draw,
        b1_draw,
        b0_strong_draw,
        b1_strong_draw,
        b0_tp_plus,
        b1_tp_plus,
        b0_nut,
        b1_nut,
        spr_norm,
        is_river,
        paired,
        inp.board_flush_danger.clamp(0.0, 1.0),
        inp.board_straight_danger.clamp(0.0, 1.0),
        b0_two_pair_plus,
        b1_two_pair_plus,
        bucket_adv,
    ]
}

/** Single ground-truth `(features, target_delta_norm, heuristic_delta_norm)` training record. */
#[derive(Debug, Clone, Copy)]
pub struct LeafTrainingSample {
    pub spot_id: usize,
    pub features: [f32; LEAF_NET_IN],
    pub target_delta_norm: f32,
    pub heuristic_delta_norm: f32,
    pub weight: f32,
}

/** Hyperparameters for training [`LeafValueNet`] with mini-batch Adam. */
#[derive(Debug, Clone, Copy)]
pub struct LeafTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr_init: f32,
    pub lr_min: f32,
    pub weight_decay: f32,
    pub val_fraction: f32,
    pub seed: u64,
}

impl Default for LeafTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 75,
            batch_size: 512,
            lr_init: 3.0e-3,
            lr_min: 5.0e-5,
            weight_decay: 5.0e-5,
            val_fraction: 0.15,
            seed: 42,
        }
    }
}

/** Held-out validation metrics comparing pure showdown, heuristic leaves, and the trained MLP. */
#[derive(Debug, Clone, Copy)]
pub struct LeafTrainMetrics {
    pub train_samples: usize,
    pub val_samples: usize,
    pub val_rmse_showdown: f64,
    pub val_rmse_heuristic: f64,
    pub val_rmse_mlp: f64,
}

struct AdamState {
    m_w1: [[f32; LEAF_NET_IN]; LEAF_NET_H1],
    v_w1: [[f32; LEAF_NET_IN]; LEAF_NET_H1],
    m_b1: [f32; LEAF_NET_H1],
    v_b1: [f32; LEAF_NET_H1],
    m_w2: [[f32; LEAF_NET_H1]; LEAF_NET_H2],
    v_w2: [[f32; LEAF_NET_H1]; LEAF_NET_H2],
    m_b2: [f32; LEAF_NET_H2],
    v_b2: [f32; LEAF_NET_H2],
    m_w3: [f32; LEAF_NET_H2],
    v_w3: [f32; LEAF_NET_H2],
    m_b3: f32,
    v_b3: f32,
    t: u64,
}

impl AdamState {
    fn zeros() -> Self {
        Self {
            m_w1: [[0.0; LEAF_NET_IN]; LEAF_NET_H1],
            v_w1: [[0.0; LEAF_NET_IN]; LEAF_NET_H1],
            m_b1: [0.0; LEAF_NET_H1],
            v_b1: [0.0; LEAF_NET_H1],
            m_w2: [[0.0; LEAF_NET_H1]; LEAF_NET_H2],
            v_w2: [[0.0; LEAF_NET_H1]; LEAF_NET_H2],
            m_b2: [0.0; LEAF_NET_H2],
            v_b2: [0.0; LEAF_NET_H2],
            m_w3: [0.0; LEAF_NET_H2],
            v_w3: [0.0; LEAF_NET_H2],
            m_b3: 0.0,
            v_b3: 0.0,
            t: 0,
        }
    }

    #[inline]
    fn step_scalar(
        param: &mut f32,
        m: &mut f32,
        v: &mut f32,
        grad: f32,
        lr_wd: (f32, f32),
        bc: (f32, f32),
    ) {
        *m = 0.9 * *m + 0.1 * grad;
        *v = 0.999 * *v + 0.001 * grad * grad;
        let m_hat = *m / bc.0;
        let v_hat = *v / bc.1;
        *param -= lr_wd.0 * (m_hat / (v_hat.sqrt() + 1e-8) + lr_wd.1 * *param);
    }

    fn apply_grads(&mut self, net: &mut LeafValueNet, grads: &LeafGrads, lr: f32, wd: f32) {
        self.t += 1;
        let bc = (
            1.0 - 0.9f32.powi(self.t as i32),
            1.0 - 0.999f32.powi(self.t as i32),
        );
        for i in 0..LEAF_NET_H1 {
            Self::step_scalar(
                &mut net.b1[i],
                &mut self.m_b1[i],
                &mut self.v_b1[i],
                grads.b1[i],
                (lr, 0.0),
                bc,
            );
            for j in 0..LEAF_NET_IN {
                Self::step_scalar(
                    &mut net.w1[i][j],
                    &mut self.m_w1[i][j],
                    &mut self.v_w1[i][j],
                    grads.w1[i][j],
                    (lr, wd),
                    bc,
                );
            }
        }
        for i in 0..LEAF_NET_H2 {
            Self::step_scalar(
                &mut net.b2[i],
                &mut self.m_b2[i],
                &mut self.v_b2[i],
                grads.b2[i],
                (lr, 0.0),
                bc,
            );
            for j in 0..LEAF_NET_H1 {
                Self::step_scalar(
                    &mut net.w2[i][j],
                    &mut self.m_w2[i][j],
                    &mut self.v_w2[i][j],
                    grads.w2[i][j],
                    (lr, wd),
                    bc,
                );
            }
        }
        for j in 0..LEAF_NET_H2 {
            Self::step_scalar(
                &mut net.w3[j],
                &mut self.m_w3[j],
                &mut self.v_w3[j],
                grads.w3[j],
                (lr, wd),
                bc,
            );
        }
        Self::step_scalar(
            &mut net.b3,
            &mut self.m_b3,
            &mut self.v_b3,
            grads.b3,
            (lr, 0.0),
            bc,
        );
    }
}

struct LeafGrads {
    w1: [[f32; LEAF_NET_IN]; LEAF_NET_H1],
    b1: [f32; LEAF_NET_H1],
    w2: [[f32; LEAF_NET_H1]; LEAF_NET_H2],
    b2: [f32; LEAF_NET_H2],
    w3: [f32; LEAF_NET_H2],
    b3: f32,
}

impl LeafGrads {
    fn clear(&mut self) {
        self.w1 = [[0.0; LEAF_NET_IN]; LEAF_NET_H1];
        self.b1 = [0.0; LEAF_NET_H1];
        self.w2 = [[0.0; LEAF_NET_H1]; LEAF_NET_H2];
        self.b2 = [0.0; LEAF_NET_H2];
        self.w3 = [0.0; LEAF_NET_H2];
        self.b3 = 0.0;
    }

    fn scale(&mut self, factor: f32) {
        for i in 0..LEAF_NET_H1 {
            self.b1[i] *= factor;
            for w in &mut self.w1[i] {
                *w *= factor;
            }
        }
        for i in 0..LEAF_NET_H2 {
            self.b2[i] *= factor;
            for w in &mut self.w2[i] {
                *w *= factor;
            }
        }
        for w in &mut self.w3 {
            *w *= factor;
        }
        self.b3 *= factor;
    }
}

fn init_he_net(rng: &mut SmallRng) -> LeafValueNet {
    let mut net = LeafValueNet::disabled();
    let gain_sq = 2.0f32 / (1.0 + LEAKY_ALPHA * LEAKY_ALPHA);
    let s1 = (3.0 * gain_sq / LEAF_NET_IN as f32).sqrt();
    let s2 = (3.0 * gain_sq / LEAF_NET_H1 as f32).sqrt();
    let s3 = (3.0f32 / LEAF_NET_H2 as f32).sqrt();
    for row in &mut net.w1 {
        for w in row {
            *w = (rng.random::<f32>() * 2.0 - 1.0) * s1;
        }
    }
    for row in &mut net.w2 {
        for w in row {
            *w = (rng.random::<f32>() * 2.0 - 1.0) * s2;
        }
    }
    for w in &mut net.w3 {
        *w = (rng.random::<f32>() * 2.0 - 1.0) * s3;
    }
    net
}

fn accumulate_sample_grad(net: &LeafValueNet, sample: &LeafTrainingSample, grads: &mut LeafGrads) {
    let x = &sample.features;
    let mut h1 = [0.0f32; LEAF_NET_H1];
    for i in 0..LEAF_NET_H1 {
        let mut acc = net.b1[i];
        for j in 0..LEAF_NET_IN {
            acc += net.w1[i][j] * x[j];
        }
        h1[i] = leaky_relu(acc);
    }
    let mut h2 = [0.0f32; LEAF_NET_H2];
    for i in 0..LEAF_NET_H2 {
        let mut acc = net.b2[i];
        for j in 0..LEAF_NET_H1 {
            acc += net.w2[i][j] * h1[j];
        }
        h2[i] = leaky_relu(acc);
    }
    let mut z3 = net.b3;
    for j in 0..LEAF_NET_H2 {
        z3 += net.w3[j] * h2[j];
    }
    let pred = z3.tanh();
    let d_loss = 2.0 * sample.weight * (pred - sample.target_delta_norm);
    let d_z3 = d_loss * (1.0 - pred * pred);

    grads.b3 += d_z3;
    let mut d_h2 = [0.0f32; LEAF_NET_H2];
    for j in 0..LEAF_NET_H2 {
        grads.w3[j] += d_z3 * h2[j];
        d_h2[j] = d_z3 * net.w3[j];
    }
    let mut d_h1 = [0.0f32; LEAF_NET_H1];
    for i in 0..LEAF_NET_H2 {
        let slope = if h2[i] > 0.0 { 1.0 } else { LEAKY_ALPHA };
        let g = d_h2[i] * slope;
        grads.b2[i] += g;
        for j in 0..LEAF_NET_H1 {
            grads.w2[i][j] += g * h1[j];
            d_h1[j] += g * net.w2[i][j];
        }
    }
    for i in 0..LEAF_NET_H1 {
        let slope = if h1[i] > 0.0 { 1.0 } else { LEAKY_ALPHA };
        let g = d_h1[i] * slope;
        grads.b1[i] += g;
        for j in 0..LEAF_NET_IN {
            grads.w1[i][j] += g * x[j];
        }
    }
}

fn eval_weighted_rmse(samples: &[LeafTrainingSample], net: &LeafValueNet) -> (f64, f64, f64) {
    let mut w_sum = 0.0f64;
    let mut se_showdown = 0.0f64;
    let mut se_heur = 0.0f64;
    let mut se_mlp = 0.0f64;
    for s in samples {
        let w = (s.weight as f64).max(0.0);
        if w <= 0.0 {
            continue;
        }
        let y = s.target_delta_norm as f64;
        let h = s.heuristic_delta_norm as f64;
        let p = net.predict_delta_norm(&s.features) as f64;
        w_sum += w;
        se_showdown += w * y * y;
        se_heur += w * (h - y) * (h - y);
        se_mlp += w * (p - y) * (p - y);
    }
    if w_sum <= 1e-12 {
        return (0.0, 0.0, 0.0);
    }
    (
        (se_showdown / w_sum).sqrt(),
        (se_heur / w_sum).sqrt(),
        (se_mlp / w_sum).sqrt(),
    )
}

/** Splits samples by `spot_id` (zero leakage), trains with cosine-decayed Adam, and evaluates held-out RMSE. */
pub fn train_leaf_net(
    samples: &[LeafTrainingSample],
    cfg: &LeafTrainConfig,
) -> (LeafValueNet, LeafTrainMetrics) {
    let mut max_spot = 0usize;
    for s in samples {
        max_spot = max_spot.max(s.spot_id);
    }
    let val_stride = (1.0 / cfg.val_fraction.clamp(0.05, 0.40)).round() as usize;
    let val_stride = val_stride.max(2);

    let mut train_set = Vec::with_capacity(samples.len());
    let mut val_set = Vec::with_capacity(samples.len() / 5);
    for &s in samples {
        if max_spot > 0 && s.spot_id.is_multiple_of(val_stride) {
            val_set.push(s);
        } else {
            train_set.push(s);
        }
    }
    if val_set.is_empty() {
        val_set.extend_from_slice(&train_set[..train_set.len().min(128)]);
    }

    let mut rng = SmallRng::seed_from_u64(cfg.seed);
    let mut net = init_he_net(&mut rng);
    let mut adam = AdamState::zeros();
    let mut grads = LeafGrads {
        w1: [[0.0; LEAF_NET_IN]; LEAF_NET_H1],
        b1: [0.0; LEAF_NET_H1],
        w2: [[0.0; LEAF_NET_H1]; LEAF_NET_H2],
        b2: [0.0; LEAF_NET_H2],
        w3: [0.0; LEAF_NET_H2],
        b3: 0.0,
    };
    let mut order: Vec<usize> = (0..train_set.len()).collect();
    let batch_size = cfg.batch_size.max(16);

    let mut best_net = net;
    let mut best_val_rmse = f64::INFINITY;
    let total_epochs = cfg.epochs.max(1);
    for epoch in 0..total_epochs {
        for i in (1..order.len()).rev() {
            let j = rng.random_range(0..=i);
            order.swap(i, j);
        }
        let prog = epoch as f32 / (total_epochs.max(2) - 1) as f32;
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
        let lr = cfg.lr_min + (cfg.lr_init - cfg.lr_min) * cosine;

        for chunk in order.chunks(batch_size) {
            grads.clear();
            let mut w_sum = 0.0f32;
            for &idx in chunk {
                let s = &train_set[idx];
                w_sum += s.weight.max(0.0);
                accumulate_sample_grad(&net, s, &mut grads);
            }
            if w_sum > 1e-8 {
                grads.scale(1.0 / w_sum);
                adam.apply_grads(&mut net, &grads, lr, cfg.weight_decay);
            }
        }
        let (_, _, cur_val) = eval_weighted_rmse(&val_set, &net);
        if cur_val < best_val_rmse {
            best_val_rmse = cur_val;
            best_net = net;
        }
    }

    let (val_rmse_showdown, val_rmse_heuristic, val_rmse_mlp) =
        eval_weighted_rmse(&val_set, &best_net);
    best_net.enabled = val_rmse_mlp < val_rmse_heuristic;

    let metrics = LeafTrainMetrics {
        train_samples: train_set.len(),
        val_samples: val_set.len(),
        val_rmse_showdown,
        val_rmse_heuristic,
        val_rmse_mlp,
    };
    (best_net, metrics)
}

fn fmt_f32_literal(v: f32) -> String {
    let s = format!("{v:.5}");
    let (sign, rest) = if let Some(r) = s.strip_prefix('-') {
        ("-", r)
    } else {
        ("", s.as_str())
    };
    if let Some((int_p, frac_p)) = rest.split_once('.') {
        let mut grouped = String::with_capacity(frac_p.len() + 2);
        for (i, ch) in frac_p.chars().enumerate() {
            if i > 0 && i % 3 == 0 {
                grouped.push('_');
            }
            grouped.push(ch);
        }
        format!("{sign}{int_p}.{grouped}")
    } else {
        format!("{sign}{rest}")
    }
}

fn fmt_f32_row(out: &mut String, indent: &str, row: &[f32]) {
    let _ = writeln!(out, "{indent}[");
    for chunk in row.chunks(8) {
        let _ = write!(out, "{indent}    ");
        for (k, &v) in chunk.iter().enumerate() {
            if k > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{},", fmt_f32_literal(v));
        }
        out.push('\n');
    }
    let _ = writeln!(out, "{indent}],");
}

/** Formats trained weights as a rustfmt-clean module using block comments only. */
pub fn format_weights_rust_module(net: &LeafValueNet, meta_comment: &str) -> String {
    let mut out = String::with_capacity(16_384);
    let _ = writeln!(out, "/*! {meta_comment} */");
    out.push('\n');
    out.push_str("use super::leaf_net::LeafValueNet;\n\n");
    out.push_str("pub(super) const DEFAULT_LEAF_NET: LeafValueNet = LeafValueNet {\n");
    out.push_str("    w1: [\n");
    for row in &net.w1 {
        fmt_f32_row(&mut out, "        ", row);
    }
    out.push_str("    ],\n");
    out.push_str("    b1: [\n");
    for chunk in net.b1.chunks(8) {
        out.push_str("        ");
        for (k, &v) in chunk.iter().enumerate() {
            if k > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{},", fmt_f32_literal(v));
        }
        out.push('\n');
    }
    out.push_str("    ],\n");
    out.push_str("    w2: [\n");
    for row in &net.w2 {
        fmt_f32_row(&mut out, "        ", row);
    }
    out.push_str("    ],\n");
    out.push_str("    b2: [\n");
    for chunk in net.b2.chunks(8) {
        out.push_str("        ");
        for (k, &v) in chunk.iter().enumerate() {
            if k > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{},", fmt_f32_literal(v));
        }
        out.push('\n');
    }
    out.push_str("    ],\n");
    out.push_str("    w3: [\n");
    for chunk in net.w3.chunks(8) {
        out.push_str("        ");
        for (k, &v) in chunk.iter().enumerate() {
            if k > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{},", fmt_f32_literal(v));
        }
        out.push('\n');
    }
    out.push_str("    ],\n");
    let _ = writeln!(out, "    b3: {},", fmt_f32_literal(net.b3));
    let _ = writeln!(out, "    enabled: {},", net.enabled);
    out.push_str("};\n");
    out
}
