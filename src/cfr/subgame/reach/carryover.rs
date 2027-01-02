/*! Cross-Street Cached Reach, CFV, and Solved Posterior Carryover Types */

use super::{NUM_HOLE_COMBOS, ReachRequest};
use crate::{cfr::abstraction::HistoryActions, game::holdem::Card};

/** Persistent posterior combo distribution from an earlier street within the same hand. */
#[derive(Debug, Clone)]
pub struct CachedStreetReach {
    pub round: u8,
    pub target_player: usize,
    pub board_prefix: [Card; 5],
    pub board_len: usize,
    pub round_actions_len: Option<usize>,
    pub weights: Box<[f64; NUM_HOLE_COMBOS]>,
}

/** Persistent opponent counterfactual values (in chips, `f64::NAN` if unmapped) from an earlier street. */
#[derive(Debug, Clone)]
pub struct CachedStreetCfv {
    pub round: u8,
    pub target_player: usize,
    pub board_prefix: [Card; 5],
    pub board_len: usize,
    pub transition_pot: i32,
    pub transition_stack: i32,
    pub cfvs: Box<[f64; NUM_HOLE_COMBOS]>,
}

#[derive(Debug, Clone)]
pub struct StreetActionPosterior {
    pub suffix: [u8; 4],
    pub suffix_len: u8,
    pub hero_mults: Vec<f64>,
    pub opp_mults: Vec<f64>,
    pub opp_cfvs: Vec<f64>,
    pub transition_pot: i32,
    pub transition_stack: i32,
}

/** Exact solved current-street bucket posteriors cached for cross-street Flop -> Turn -> River projection. */
#[derive(Debug, Clone)]
pub struct SolvedStreetPosterior {
    pub round: u8,
    pub my_player: usize,
    pub board_prefix: [Card; 5],
    pub board_len: usize,
    pub root_actions_len: usize,
    pub hero_combo_bucket: Box<[u16; NUM_HOLE_COMBOS]>,
    pub opp_combo_bucket: Box<[u16; NUM_HOLE_COMBOS]>,
    pub hero_base_weights: Box<[f64; NUM_HOLE_COMBOS]>,
    pub opp_base_weights: Box<[f64; NUM_HOLE_COMBOS]>,
    pub paths: Vec<StreetActionPosterior>,
}

impl SolvedStreetPosterior {
    /** Projects exact solved single-street likelihood multipliers onto the next street's 1326-combo prior. */
    pub fn project_for_next_street<H: HistoryActions + ?Sized>(
        &self,
        req: &ReachRequest<'_>,
        history: &H,
    ) -> Option<CachedStreetReach> {
        let target_player = req.target_player?;
        if req.round <= self.round
            || self.board_len < 3
            || req.board.len() < self.board_len
            || req.board[..self.board_len] != self.board_prefix[..self.board_len]
        {
            return None;
        }
        let is_hero = if target_player == self.my_player {
            true
        } else if target_player == 1 - self.my_player {
            false
        } else {
            return None;
        };

        let prev_acts = history.actions_in_round((self.round - 1) as usize);
        if prev_acts.len() <= self.root_actions_len {
            return None;
        }
        let suffix = &prev_acts[self.root_actions_len..];
        let matched = self.paths.iter().find(|p| {
            let n = p.suffix_len as usize;
            p.suffix[..n] == *suffix
        })?;

        let (combo_bucket, base_weights, mults) = if is_hero {
            (
                &self.hero_combo_bucket,
                &self.hero_base_weights,
                matched.hero_mults.as_slice(),
            )
        } else {
            (
                &self.opp_combo_bucket,
                &self.opp_base_weights,
                matched.opp_mults.as_slice(),
            )
        };

        let mut weights = Box::new([1e-5f64; NUM_HOLE_COMBOS]);
        let mut sum = 0.0f64;
        for idx in 0..NUM_HOLE_COMBOS {
            let b = combo_bucket[idx] as usize;
            let mult = if b < mults.len() {
                mults[b].max(0.08)
            } else {
                1.0
            };
            let w = (base_weights[idx] * mult).max(1e-6);
            weights[idx] = w;
            sum += w;
        }
        if sum > 1e-12 {
            let inv = 1.0 / sum;
            for w in weights.iter_mut() {
                *w = (*w * inv).max(1e-6);
            }
        }

        Some(CachedStreetReach {
            round: self.round,
            target_player,
            board_prefix: self.board_prefix,
            board_len: self.board_len,
            round_actions_len: Some(prev_acts.len()),
            weights,
        })
    }

    /**
     * Projects exact solved prior-street opponent counterfactual values onto the next
     * street's 1326-combo table for continual re-solving safe gadget initialization.
     */
    pub fn project_opp_cfv_for_next_street<H: HistoryActions + ?Sized>(
        &self,
        req: &ReachRequest<'_>,
        history: &H,
        cur_pot: i32,
        cur_stack: i32,
    ) -> Option<CachedStreetCfv> {
        let target_player = req.target_player?;
        if target_player != 1 - self.my_player
            || req.round <= self.round
            || self.board_len < 3
            || req.board.len() < self.board_len
            || req.board[..self.board_len] != self.board_prefix[..self.board_len]
        {
            return None;
        }
        let prev_acts = history.actions_in_round((self.round - 1) as usize);
        if prev_acts.len() <= self.root_actions_len {
            return None;
        }
        let suffix = &prev_acts[self.root_actions_len..];
        let matched = self.paths.iter().find(|p| {
            let n = p.suffix_len as usize;
            p.suffix[..n] == *suffix
        })?;
        if matched.opp_cfvs.is_empty() || matched.transition_pot <= 0 {
            return None;
        }
        let pot_diff = (cur_pot - matched.transition_pot).abs() as f64;
        if pot_diff > (matched.transition_pot as f64) * 0.35 {
            return None;
        }
        let stack_diff = (cur_stack - matched.transition_stack).abs() as f64;
        if stack_diff > (matched.transition_stack.max(1) as f64) * 0.25 {
            return None;
        }

        let scale = cur_pot as f64 / matched.transition_pot as f64;
        let mut cfvs = Box::new([f64::NAN; NUM_HOLE_COMBOS]);
        let mut any_valid = false;
        for idx in 0..NUM_HOLE_COMBOS {
            let b = self.opp_combo_bucket[idx] as usize;
            if b < matched.opp_cfvs.len() && matched.opp_cfvs[b].is_finite() {
                cfvs[idx] = matched.opp_cfvs[b] * scale;
                any_valid = true;
            }
        }
        any_valid.then_some(CachedStreetCfv {
            round: self.round,
            target_player,
            board_prefix: self.board_prefix,
            board_len: self.board_len,
            transition_pot: matched.transition_pot,
            transition_stack: matched.transition_stack,
            cfvs,
        })
    }
}
