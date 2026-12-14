/*!
 * Malmuth-Harville Independent Chip Model (ICM) & Tournament Bubble-Factor Calculator.
 *
 * Converts multi-player stack distributions and payout structures into exact prize-pool
 * equities and per-decision Bubble Factors (`BF`), tightening tournament calls/pushes when
 * survival risk outweighs chip-EV reward.
 */

const MAX_ICM_PLAYERS: usize = 16;
const MAX_ICM_PLACES: usize = 4;

fn icm_recursive(
    stacks: &[f64],
    payouts: &[f64],
    place_idx: usize,
    cur_prob: f64,
    total_chips: f64,
    used_mask: u32,
    out_eq: &mut [f64],
) {
    if place_idx >= payouts.len() || total_chips <= 1e-12 || cur_prob <= 1e-12 {
        return;
    }
    let place_pay = payouts[place_idx];
    let has_next = place_idx + 1 < payouts.len();
    for (i, &s) in stacks.iter().enumerate() {
        if (used_mask & (1u32 << i)) != 0 || s <= 0.0 {
            continue;
        }
        let p_i = (s / total_chips).clamp(0.0, 1.0);
        let branch_p = cur_prob * p_i;
        out_eq[i] += branch_p * place_pay;
        if has_next {
            icm_recursive(
                stacks,
                payouts,
                place_idx + 1,
                branch_p,
                total_chips - s,
                used_mask | (1u32 << i),
                out_eq,
            );
        }
    }
}

/**
 * Exact Malmuth-Harville ICM equity share (`sum == 1.0`) for each stack against `payouts`.
 * Caps active finishing depths to top 4 payouts for bounded sub-millisecond evaluation.
 */
pub fn compute_icm_equities(stacks: &[f64], payouts: &[f64]) -> Vec<f64> {
    let n = stacks.len();
    if n == 0 {
        return Vec::new();
    }
    let active_payouts: Vec<f64> = payouts
        .iter()
        .copied()
        .take(MAX_ICM_PLACES.min(n))
        .map(|p| p.max(0.0))
        .collect();
    let pay_sum: f64 = active_payouts.iter().sum();
    if pay_sum <= 1e-12 || active_payouts.len() <= 1 {
        let tot: f64 = stacks.iter().map(|s| s.max(0.0)).sum();
        if tot <= 1e-12 {
            return vec![1.0 / n as f64; n];
        }
        return stacks.iter().map(|s| s.max(0.0) / tot).collect();
    }

    let norm_payouts: Vec<f64> = active_payouts.iter().map(|p| p / pay_sum).collect();
    let capped_n = n.min(MAX_ICM_PLAYERS);
    let clamped_stacks: Vec<f64> = stacks[..capped_n].iter().map(|s| s.max(0.0)).collect();
    let total_chips: f64 = clamped_stacks.iter().sum();
    let mut eq = vec![0.0f64; n];
    if total_chips <= 1e-12 {
        return eq;
    }

    icm_recursive(
        &clamped_stacks,
        &norm_payouts,
        0,
        1.0,
        total_chips,
        0,
        &mut eq[..capped_n],
    );
    let eq_sum: f64 = eq.iter().sum();
    if eq_sum > 1e-12 {
        let inv = 1.0 / eq_sum;
        for v in &mut eq {
            *v *= inv;
        }
    }
    eq
}

/** Spot parameters for computing a spot-specific tournament Bubble Factor. */
#[derive(Debug, Clone, Copy)]
pub struct BubbleFactorRequest<'a> {
    pub hero_idx: usize,
    pub opp_idx: usize,
    pub stacks: &'a [f64],
    pub payouts: &'a [f64],
    pub pot_chips: f64,
    pub risk_chips: f64,
}

/**
 * Computes exact ICM Bubble Factor (`[1.0, 4.0]`) comparing prize equity lost per risked chip
 * against prize equity gained per pot chip won. Returns `1.0` for HU, winner-take-all, or zero-risk.
 */
pub fn compute_bubble_factor(req: &BubbleFactorRequest<'_>) -> f64 {
    let n = req.stacks.len();
    let active_payouts = req.payouts.iter().filter(|&&p| p > 0.0).count();
    let active_stacks = req.stacks.iter().filter(|&&s| s > 0.0).count();
    if active_payouts <= 1
        || active_stacks <= 2
        || req.hero_idx >= n
        || req.opp_idx >= n
        || req.hero_idx == req.opp_idx
        || req.pot_chips <= 0.0
        || req.risk_chips <= 0.0
    {
        return 1.0;
    }

    let eff_risk = req.risk_chips.min(req.stacks[req.hero_idx].max(0.0));
    if eff_risk <= 1e-6 {
        return 1.0;
    }

    let mut fold_stacks = req.stacks.to_vec();
    fold_stacks[req.opp_idx] = (fold_stacks[req.opp_idx].max(0.0)) + req.pot_chips;
    let u_fold = compute_icm_equities(&fold_stacks, req.payouts)[req.hero_idx];

    let mut win_stacks = req.stacks.to_vec();
    win_stacks[req.hero_idx] = (win_stacks[req.hero_idx].max(0.0)) + req.pot_chips;
    let u_win = compute_icm_equities(&win_stacks, req.payouts)[req.hero_idx];

    let mut lose_stacks = req.stacks.to_vec();
    lose_stacks[req.hero_idx] = (lose_stacks[req.hero_idx] - eff_risk).max(0.0);
    lose_stacks[req.opp_idx] = (lose_stacks[req.opp_idx].max(0.0)) + req.pot_chips + eff_risk;
    let u_lose = compute_icm_equities(&lose_stacks, req.payouts)[req.hero_idx];

    let loss_per_chip = (u_fold - u_lose).max(0.0) / eff_risk;
    let gain_per_chip = (u_win - u_fold) / req.pot_chips;
    if gain_per_chip <= 1e-12 {
        return 4.0;
    }
    (loss_per_chip / gain_per_chip).clamp(1.0, 4.0)
}

/** Scales raw chip `pot_odds` (`risk / (pot + risk)`) by `bubble_factor` to yield required ICM equity. */
#[inline]
pub fn icm_adjusted_pot_odds(chip_pot_odds: f64, bubble_factor: f64) -> f64 {
    let odds = chip_pot_odds.clamp(0.0, 1.0);
    let bf = bubble_factor.max(1.0);
    if bf <= 1.0 + 1e-9 || odds <= 0.0 || odds >= 1.0 {
        return odds;
    }
    let num = bf * odds;
    let den = (1.0 - odds) + num;
    (num / den).clamp(0.0, 1.0)
}

/** Parses a comma-separated payout specification (e.g. `"0.5,0.3,0.2"` or `"50,30,20"`). */
pub fn parse_icm_payouts(spec: &str) -> Result<Vec<f64>, String> {
    let mut vals = Vec::new();
    for tok in spec.split(',') {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: f64 = trimmed
            .parse()
            .map_err(|_| format!("Invalid ICM payout number '{trimmed}'"))?;
        if !v.is_finite() || v < 0.0 {
            return Err(format!(
                "ICM payout must be finite and non-negative: {trimmed}"
            ));
        }
        if v > 0.0 {
            vals.push(v);
        }
    }
    if vals.is_empty() {
        return Err("ICM payouts specification produced no positive prizes".to_string());
    }
    let sum: f64 = vals.iter().sum();
    for v in &mut vals {
        *v /= sum;
    }
    Ok(vals)
}
