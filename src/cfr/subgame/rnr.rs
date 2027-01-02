/*!
 * True Zero-Sum Restricted Nash Response (RNR) Confidence and Fixed Opponent
 * Policy Construction (Johanson et al. 2007).
 *
 * Inside the subgame tree, the opponent plays a root-level mixture:
 * - with probability `1 - p`: free Nash Best-Response opponent protecting Hero,
 * - with probability `p`: empirical fixed opponent strategy derived from `OpponentTracker`.
 */

use super::{
    solver::OppStreetProfile, traversal::compute_opponent_node_lock_multipliers_for_round,
};
use crate::{
    cfr::abstraction::{
        BUCKET_TOP_PAIR_MIN, BUCKET_TWO_PAIR_MIN, BUCKET_WEAK_DRAW_MIN, BUCKET_WEAK_PAIR_MIN,
    },
    game::config::{ALL_IN, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_MIN, ROUND_TURN},
};

/** Maximum live RNR confidence mixture weight allocated to the empirical opponent model. */
pub(crate) const RNR_MAX_LIVE_P: f64 = 0.65;
const RNR_MAX_EXPLICIT_P: f64 = 0.85;

/**
 * Computes root-level RNR mixture weight `p` in `[0.0, 0.85]`.
 *
 * Returns `0.0` (pure GTO) when no significant behavioral deviation exists or when
 * explicit `rnr_confidence` is `Some(0.0)`.
 */
pub(super) fn compute_rnr_confidence(
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
) -> f64 {
    let has_profile_dev = opp_profile.is_some_and(OppStreetProfile::has_significant_deviation);
    let has_bias = opp_prior_bias.is_some();

    if let Some(c) = opp_profile.and_then(|p| p.rnr_confidence) {
        if !has_bias && !has_profile_dev {
            return 0.0;
        }
        return c.clamp(0.0, RNR_MAX_EXPLICIT_P);
    }
    if has_profile_dev {
        return 0.50;
    }
    if let Some((fm, rm)) = opp_prior_bias {
        let dev = (fm - 1.0).abs().max((rm - 1.0).abs());
        if dev < 0.02 {
            0.0
        } else {
            (dev * 0.60).clamp(0.15, 0.35)
        }
    } else {
        0.0
    }
}

/**
 * Builds the normalized fixed opponent strategy vector `sigma_fix` for one `(node, bucket)`
 * entry used in the `p`-weighted branch of zero-sum Restricted Nash Response.
 */
pub(super) fn build_rnr_fixed_opp_strategy(
    round: u8,
    facing_bet: bool,
    base_bucket: usize,
    gto_prior: &[f64; HOLDEM_NUM_ACTIONS],
    legal: &[u8],
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
) -> [f64; HOLDEM_NUM_ACTIONS] {
    let mut strategy = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut p_sum = 0.0f64;
    for &a in legal {
        let v = gto_prior[a as usize].max(0.0);
        strategy[a as usize] = v;
        p_sum += v;
    }
    if p_sum > 1e-12 {
        let inv = 1.0 / p_sum;
        for &a in legal {
            strategy[a as usize] *= inv;
        }
    } else if !legal.is_empty() {
        let u = 1.0 / legal.len() as f64;
        for &a in legal {
            strategy[a as usize] = u;
        }
        return strategy;
    } else {
        return strategy;
    }

    let (fold_m, raise_m) = compute_opponent_node_lock_multipliers_for_round(
        round,
        facing_bet,
        Some(base_bucket),
        opp_prior_bias,
        opp_profile,
    );

    if (fold_m - 1.0).abs() <= 1e-6 && (raise_m - 1.0).abs() <= 1e-6 {
        return strategy;
    }

    let mut shifted_fold = false;
    if facing_bet && legal.contains(&FOLD) && legal.contains(&CALL_CHECK) {
        if fold_m > 1.01 && base_bucket < BUCKET_TWO_PAIR_MIN {
            let base_shift = ((fold_m - 1.0) * 0.85).clamp(0.0, 0.75);
            let shift_frac = if base_bucket < BUCKET_TOP_PAIR_MIN {
                base_shift
            } else {
                base_shift * 0.50
            };
            let shifted = strategy[CALL_CHECK as usize] * shift_frac;
            strategy[CALL_CHECK as usize] -= shifted;
            strategy[FOLD as usize] += shifted;
            shifted_fold = true;
            if fold_m > 1.15 && base_bucket < BUCKET_WEAK_PAIR_MIN {
                let damp = (1.0 - (fold_m - 1.15) * 0.80).clamp(0.25, 1.0);
                for r in RAISE_MIN..=ALL_IN {
                    strategy[r as usize] *= damp;
                }
            }
        } else if fold_m < 0.99 {
            let cap = if base_bucket >= BUCKET_WEAK_DRAW_MIN {
                0.75
            } else {
                0.55
            };
            let shift_frac = ((1.0 - fold_m) * 1.15).clamp(0.0, cap);
            let shifted = strategy[FOLD as usize] * shift_frac;
            strategy[FOLD as usize] -= shifted;
            strategy[CALL_CHECK as usize] += shifted;
            shifted_fold = true;
        }
    }
    if facing_bet && !shifted_fold {
        strategy[FOLD as usize] *= fold_m;
    }

    let raise_scale = raise_m.max(0.01).powf(1.35).clamp(0.35, 2.40);
    for r in RAISE_MIN..=ALL_IN {
        strategy[r as usize] *= raise_scale;
    }

    /* When opponent is not facing a bet and shows elevated bluff/overbet rates with air,
     * shift a calibrated mass floor from checking into legal bet actions unless value-heavy. */
    if !facing_bet
        && base_bucket < BUCKET_WEAK_PAIR_MIN
        && legal.contains(&CALL_CHECK)
        && let Some(prof) = opp_profile
    {
        let not_value_heavy = prof.overbet_value_rate.is_none_or(|vr| vr <= 0.65);
        if not_value_heavy {
            let ob_ex = prof
                .overbet_freq
                .map_or(0.0, |f| ((f - 0.14) / 0.28).clamp(0.0, 1.0));
            let sb_ex = prof
                .small_bet_bluff_rate
                .map_or(0.0, |br| ((br - 0.26) / 0.30).clamp(0.0, 1.0));
            let bluff_ex = ob_ex.max(sb_ex);
            if bluff_ex > 0.0 {
                let legal_bets: [u8; HOLDEM_NUM_ACTIONS] = {
                    let mut buf = [0u8; HOLDEM_NUM_ACTIONS];
                    for &a in legal {
                        if (RAISE_MIN..=ALL_IN).contains(&a) {
                            buf[a as usize] = 1;
                        }
                    }
                    buf
                };
                let num_bets = legal_bets.iter().filter(|&&f| f != 0).count();
                if num_bets > 0 {
                    let target_floor = (if round >= ROUND_TURN { 0.28 } else { 0.22 }) * bluff_ex;
                    let cur_bet_mass: f64 = legal
                        .iter()
                        .filter(|&&a| (RAISE_MIN..=ALL_IN).contains(&a))
                        .map(|&a| strategy[a as usize])
                        .sum();
                    if cur_bet_mass < target_floor {
                        let add = (target_floor - cur_bet_mass).min(strategy[CALL_CHECK as usize]);
                        strategy[CALL_CHECK as usize] -= add;
                        let per_bet = add / num_bets as f64;
                        for (a, &is_bet) in legal_bets.iter().enumerate() {
                            if is_bet != 0 {
                                strategy[a] += per_bet;
                            }
                        }
                    }
                }
            }
        }
    }

    let sum: f64 = legal.iter().map(|&a| strategy[a as usize].max(0.0)).sum();
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for &a in legal {
            strategy[a as usize] = strategy[a as usize].max(0.0) * inv;
        }
    } else if !legal.is_empty() {
        let u = 1.0 / legal.len() as f64;
        for &a in legal {
            strategy[a as usize] = u;
        }
    }
    strategy
}
