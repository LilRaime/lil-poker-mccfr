/*! Pseudo-Harmonic Action Translation & Preflop Raise Classification */

use rand::RngExt;

use crate::game::config::{
    ALL_IN, ALLIN_GUARD_BB_MULT, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET, RAISE_POT,
    RAISE_THIRD_POT, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN,
};

/** Pseudo-Harmonic mapping between two discrete bet amounts s1 <= s2 for actual bet x:
 * Returns probability of mapping to s1 (lower action) preserving pot odds and EV.
 * Ref: Ganzfried & Sandholm (2013). */
#[inline]
pub fn pseudo_harmonic_prob(x: i32, s1: i32, s2: i32, pot: i32) -> f64 {
    if s2 <= s1 || x <= s1 {
        return 1.0;
    }
    if x >= s2 {
        return 0.0;
    }
    let x_f = x as f64;
    let s1_f = s1 as f64;
    let s2_f = s2 as f64;
    let pot_f = pot.max(1) as f64;

    let w1 = ((s2_f - x_f) / (s2_f - s1_f)) * ((s1_f + pot_f) / (x_f + pot_f));
    w1.clamp(0.0, 1.0)
}

/** Weighted pair of adjacent discrete actions from Pseudo-Harmonic translation. */
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActionTranslationBlend {
    pub low_action: u8,
    pub high_action: u8,
    pub low_weight: f64,
}

/** Deterministic Pseudo-Harmonic action translation parameterized by street (`ROUND_*`). */
#[inline]
pub fn pseudo_harmonic_action_weights_for_round(
    bet_amt: i32,
    pot: i32,
    allin_threshold: i32,
    round: u8,
) -> ActionTranslationBlend {
    if bet_amt >= allin_threshold {
        return ActionTranslationBlend {
            low_action: ALL_IN,
            high_action: ALL_IN,
            low_weight: 1.0,
        };
    }

    let eff_bb = (allin_threshold / ALLIN_GUARD_BB_MULT).max(1);
    let s_min = (pot / 3).max(eff_bb);
    let s_third = if round >= ROUND_TURN {
        pot * 11 / 20
    } else {
        pot / 2
    }
    .max(s_min + eff_bb);
    let s_half = (pot * 3 / 4).max(s_third + eff_bb);

    if bet_amt <= s_min {
        return ActionTranslationBlend {
            low_action: RAISE_MIN,
            high_action: RAISE_MIN,
            low_weight: 1.0,
        };
    }
    if bet_amt < s_third {
        return ActionTranslationBlend {
            low_action: RAISE_MIN,
            high_action: RAISE_THIRD_POT,
            low_weight: pseudo_harmonic_prob(bet_amt, s_min, s_third, pot),
        };
    }
    if bet_amt < s_half {
        return ActionTranslationBlend {
            low_action: RAISE_THIRD_POT,
            high_action: RAISE_HALF_POT,
            low_weight: pseudo_harmonic_prob(bet_amt, s_third, s_half, pot),
        };
    }
    if round <= ROUND_PREFLOP {
        let s_cap = allin_threshold.max(s_half + eff_bb);
        return ActionTranslationBlend {
            low_action: RAISE_HALF_POT,
            high_action: ALL_IN,
            low_weight: pseudo_harmonic_prob(bet_amt, s_half, s_cap, pot),
        };
    }

    let s_pot = pot.max(s_half + eff_bb);
    if bet_amt < s_pot {
        return ActionTranslationBlend {
            low_action: RAISE_HALF_POT,
            high_action: RAISE_POT,
            low_weight: pseudo_harmonic_prob(bet_amt, s_half, s_pot, pot),
        };
    }
    if round == ROUND_FLOP {
        let s_cap = allin_threshold.max(s_pot + eff_bb);
        return ActionTranslationBlend {
            low_action: RAISE_POT,
            high_action: ALL_IN,
            low_weight: pseudo_harmonic_prob(bet_amt, s_pot, s_cap, pot),
        };
    }

    let s_ob = if round == ROUND_RIVER {
        pot * 3 / 2
    } else {
        pot * 27 / 20
    }
    .max(s_pot + eff_bb);
    if bet_amt < s_ob {
        ActionTranslationBlend {
            low_action: RAISE_POT,
            high_action: RAISE_OVERBET,
            low_weight: pseudo_harmonic_prob(bet_amt, s_pot, s_ob, pot),
        }
    } else {
        let s_cap = allin_threshold.max(s_ob + eff_bb);
        ActionTranslationBlend {
            low_action: RAISE_OVERBET,
            high_action: ALL_IN,
            low_weight: pseudo_harmonic_prob(bet_amt, s_ob, s_cap, pot),
        }
    }
}

/** Deterministic Pseudo-Harmonic action translation returning `(low_action, high_action, low_weight)`. */
#[inline]
pub fn pseudo_harmonic_action_weights(
    bet_amt: i32,
    pot: i32,
    allin_threshold: i32,
) -> ActionTranslationBlend {
    pseudo_harmonic_action_weights_for_round(bet_amt, pot, allin_threshold, ROUND_FLOP)
}

/** Classifies a preflop total bet into `RAISE_MIN` / `RAISE_THIRD_POT` / `RAISE_HALF_POT`,
 * returning `None` for shove-sized bets so callers can fall through to all-in / pseudo-harmonic mapping. */
#[inline]
pub fn classify_preflop_raise_total(
    total_bet: i32,
    prior_bet: i32,
    prior_raises: usize,
    bb: i32,
    allin_thresh: i32,
) -> Option<u8> {
    let bb = bb.max(1);
    if total_bet >= allin_thresh {
        return None;
    }
    if prior_raises == 0 {
        return if total_bet * 8 <= bb * 21 {
            Some(RAISE_MIN)
        } else if total_bet * 4 <= bb * 13 {
            Some(RAISE_THIRD_POT)
        } else if total_bet * 2 <= bb * 9 {
            Some(RAISE_HALF_POT)
        } else {
            None
        };
    }
    let ref_bet = prior_bet.max(bb * 2);
    if prior_raises == 1 {
        if total_bet >= bb * 16 {
            return None;
        }
        return Some(if total_bet * 4 <= ref_bet * 13 {
            RAISE_MIN
        } else if total_bet * 20 <= ref_bet * 77 {
            RAISE_THIRD_POT
        } else {
            RAISE_HALF_POT
        });
    }
    if total_bet >= bb * 28 {
        return None;
    }
    Some(if total_bet * 4 <= ref_bet * 9 {
        RAISE_MIN
    } else if total_bet * 5 <= ref_bet * 13 {
        RAISE_THIRD_POT
    } else {
        RAISE_HALF_POT
    })
}

/** Pseudo-Harmonic action translation: maps an arbitrary continuous bet amount into
 * a discrete action index (`RAISE_MIN`, `RAISE_THIRD_POT`, `RAISE_HALF_POT`, `RAISE_POT`, `RAISE_OVERBET`, `ALL_IN`)
 * preserving pot odds and expectation value.
 * Ref: Ganzfried & Sandholm (2013). */
pub fn pseudo_harmonic_action_mapping<R: rand::Rng>(
    bet_amt: i32,
    pot: i32,
    allin_threshold: i32,
    rng: &mut R,
) -> u8 {
    let blend = pseudo_harmonic_action_weights(bet_amt, pot, allin_threshold);
    if blend.low_action == blend.high_action || rng.random::<f64>() <= blend.low_weight {
        blend.low_action
    } else {
        blend.high_action
    }
}
