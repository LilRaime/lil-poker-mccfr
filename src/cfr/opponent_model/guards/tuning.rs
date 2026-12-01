/*! Externalizable Numerical Guard Threshold Configuration (`GuardTuning`) */

use serde::{Deserialize, Serialize};

use crate::{PokerResult, game::config::ALLIN_GUARD_BB_MULT};

/** Tunable quantitative guard thresholds (serializable JSON overrides for A/B sweeps). */
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct GuardTuning {
    pub pot_commit_early_odds: f64,
    pub pot_commit_draw_odds: f64,
    pub shove_allin_bb_mult: i32,
    pub short_stack_max_bb: i32,
    pub passive_postflop_raise_rate_max: f64,
    pub overbet_allin_cap_pot_mult: i32,
    pub river_dangerous_check_floor: f64,
    pub multiway_open_fold_pot_odds: f64,
    pub turn_draw_fold_pot_odds_min: f64,
    pub low_spr_bluff_suppress_ratio: f64,
}

impl Default for GuardTuning {
    fn default() -> Self {
        Self {
            pot_commit_early_odds: 0.12,
            pot_commit_draw_odds: 0.15,
            shove_allin_bb_mult: ALLIN_GUARD_BB_MULT,
            short_stack_max_bb: 25,
            passive_postflop_raise_rate_max: 0.24,
            overbet_allin_cap_pot_mult: 3,
            river_dangerous_check_floor: 0.60,
            multiway_open_fold_pot_odds: 0.20,
            turn_draw_fold_pot_odds_min: 0.33,
            low_spr_bluff_suppress_ratio: 0.65,
        }
    }
}

impl GuardTuning {
    /** Load guard thresholds from a JSON file (missing fields fall back to `Default`). */
    pub fn load_from_json(path: &str) -> PokerResult<Self> {
        let content = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&content)?)
    }

    /** Persist guard thresholds to a pretty JSON file. */
    pub fn save_to_json(&self, path: &str) -> PokerResult<()> {
        if let Some(parent) = std::path::Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let content = serde_json::to_string_pretty(self)?;
        std::fs::write(path, content)?;
        Ok(())
    }
}
