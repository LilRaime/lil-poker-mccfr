/*! Opponent Profile Decay, Blind Adaptation, and JSON Persistence */
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use super::OpponentTracker;

pub const DEFAULT_PROFILES_PATH: &str = "models/opponent_profiles.json";
const TMP_PROFILES_FALLBACK: &str = "/tmp/opponent_profiles.json";
static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

impl OpponentTracker {
    /** Applies exponential session decay to historical counters so recent hands adapt faster */
    pub fn apply_session_decay(&mut self, factor: f64) {
        self.scale_session_counters(factor.clamp(0.1, 1.0));
        self.clamp_session_counter_invariants();
    }

    fn scale_session_counters(&mut self, f: f64) {
        let scale = |v: &mut u64| *v = (*v as f64 * f).round() as u64;
        for field in [
            &mut self.total_hands,
            &mut self.vpip_hands,
            &mut self.pfr_hands,
            &mut self.fold_count,
            &mut self.call_count,
            &mut self.check_count,
            &mut self.raise_count,
            &mut self.allin_count,
            &mut self.flop_checks,
            &mut self.turn_checks,
            &mut self.river_checks,
            &mut self.flop_cbet_faced,
            &mut self.flop_fold_to_cbet,
            &mut self.turn_cbet_faced,
            &mut self.turn_fold_to_cbet,
            &mut self.river_bet_faced,
            &mut self.river_fold_to_bet,
            &mut self.went_to_showdown,
            &mut self.saw_flop,
            &mut self.sizing_small_bets,
            &mut self.sizing_mid_bets,
            &mut self.sizing_large_bets,
            &mut self.postflop_overbets,
            &mut self.river_overbets,
            &mut self.postflop_bets_total,
            &mut self.showdown_small_bluff_count,
            &mut self.showdown_large_monster_count,
            &mut self.showdown_hands,
            &mut self.showdown_bluff_count,
            &mut self.showdown_thin_value_pair_count,
            &mut self.showdown_trap_count,
            &mut self.showdown_loose_count,
            &mut self.flop_cbet_opps,
            &mut self.flop_cbet_made,
            &mut self.turn_barrel_opps,
            &mut self.turn_barrel_made,
            &mut self.showdown_overbet_hands,
            &mut self.showdown_overbet_value_hands,
            &mut self.showdown_small_bet_hands,
            &mut self.showdown_small_bet_bluffs,
            &mut self.sb_vpip_hands,
            &mut self.sb_pfr_hands,
            &mut self.sb_total_hands,
            &mut self.bb_vpip_hands,
            &mut self.bb_total_hands,
            &mut self.faced_3bet_count,
            &mut self.fold_to_3bet_count,
        ] {
            scale(field);
        }
        for street in [
            &mut self.preflop_actions,
            &mut self.flop_actions,
            &mut self.turn_actions,
            &mut self.river_actions,
        ] {
            for a in street {
                scale(a);
            }
        }
        for ew in [
            &mut self.ewma_hands,
            &mut self.ewma_vpip,
            &mut self.ewma_pfr,
            &mut self.ewma_actions,
            &mut self.ewma_folds,
            &mut self.ewma_calls,
            &mut self.ewma_raises,
            &mut self.ewma_flop_cbet_faced,
            &mut self.ewma_flop_fold_cbet,
            &mut self.ewma_late_faced,
            &mut self.ewma_late_fold,
        ] {
            *ew *= f;
        }
    }

    fn clamp_session_counter_invariants(&mut self) {
        self.vpip_hands = self.vpip_hands.min(self.total_hands);
        self.pfr_hands = self.pfr_hands.min(self.vpip_hands);
        self.check_count = self.check_count.min(self.call_count);
        self.allin_count = self.allin_count.min(self.raise_count);
        self.flop_checks = self.flop_checks.min(self.flop_actions[1]);
        self.turn_checks = self.turn_checks.min(self.turn_actions[1]);
        self.river_checks = self.river_checks.min(self.river_actions[1]);
        self.flop_fold_to_cbet = self.flop_fold_to_cbet.min(self.flop_cbet_faced);
        self.turn_fold_to_cbet = self.turn_fold_to_cbet.min(self.turn_cbet_faced);
        self.river_fold_to_bet = self.river_fold_to_bet.min(self.river_bet_faced);
        self.went_to_showdown = self.went_to_showdown.min(self.saw_flop);
        self.postflop_overbets = self.postflop_overbets.min(self.postflop_bets_total);
        self.river_overbets = self.river_overbets.min(self.postflop_overbets);
        self.sb_vpip_hands = self.sb_vpip_hands.min(self.sb_total_hands);
        self.sb_pfr_hands = self.sb_pfr_hands.min(self.sb_vpip_hands);
        self.bb_vpip_hands = self.bb_vpip_hands.min(self.bb_total_hands);
        self.fold_to_3bet_count = self.fold_to_3bet_count.min(self.faced_3bet_count);
        self.flop_cbet_made = self.flop_cbet_made.min(self.flop_cbet_opps);
        self.turn_barrel_made = self.turn_barrel_made.min(self.turn_barrel_opps);
        self.showdown_bluff_count = self.showdown_bluff_count.min(self.showdown_hands);
        self.showdown_large_monster_count = self
            .showdown_large_monster_count
            .min(self.sizing_large_bets);
        self.showdown_overbet_value_hands = self
            .showdown_overbet_value_hands
            .min(self.showdown_overbet_hands);
        self.showdown_small_bet_bluffs = self
            .showdown_small_bet_bluffs
            .min(self.showdown_small_bet_hands);
        self.ewma_vpip = self.ewma_vpip.clamp(0.0, self.ewma_hands);
        self.ewma_pfr = self.ewma_pfr.clamp(0.0, self.ewma_vpip);
        self.ewma_flop_fold_cbet = self
            .ewma_flop_fold_cbet
            .clamp(0.0, self.ewma_flop_cbet_faced);
        self.ewma_late_fold = self.ewma_late_fold.clamp(0.0, self.ewma_late_faced);
    }

    /** Decay historical statistics when the table Big Blind steps up significantly (e.g. every 20 hands)
     * so opponent profiling adapts rapidly to high-blind / short-stack strategy shifts. */
    pub fn observe_blind_level(&mut self, current_bb: i32) {
        if current_bb <= 0 {
            return;
        }
        if self.last_observed_bb > 0 && current_bb > self.last_observed_bb {
            let ratio = current_bb as f64 / self.last_observed_bb as f64;
            if ratio >= 1.35 {
                let factor = (1.0 / ratio.sqrt()).clamp(0.45, 0.72);
                self.apply_session_decay(factor);
            }
        }
        self.last_observed_bb = current_bb;
    }

    /** Persist a batch of updated opponent profiles in a single read-merge-write atomic cycle. */
    pub fn save_profiles_batch(
        path: &str,
        updates: &HashMap<String, OpponentTracker>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if updates.is_empty() {
            return Ok(());
        }
        let mut map = read_profile_map(path)?;
        if path == DEFAULT_PROFILES_PATH
            && let Ok(tmp_map) = read_profile_map(TMP_PROFILES_FALLBACK)
        {
            for (k, v) in tmp_map {
                map.insert(k, v);
            }
        }
        for (k, v) in updates {
            if !k.is_empty() {
                map.insert(k.clone(), v.clone());
            }
        }
        if let Some(parent) = Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        if write_profile_map_atomic(path, &map).is_ok() {
            return Ok(());
        }
        write_profile_map_atomic(TMP_PROFILES_FALLBACK, &map)?;
        Ok(())
    }

    /** Persist opponent profile to disk JSON database keyed by opponent identifier,
     * with automatic fallback to `/tmp/opponent_profiles.json` on read-only container roots */
    pub fn save_profile(
        &self,
        path: &str,
        opp_key: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if opp_key.is_empty() {
            return Ok(());
        }
        let mut updates = HashMap::with_capacity(1);
        updates.insert(opp_key.to_string(), self.clone());
        Self::save_profiles_batch(path, &updates)
    }

    /** Load opponent profile from disk JSON database (checking `/tmp` runtime fallback first)
     * and apply `decay` exponential session decay factor */
    pub fn load_profile_with_decay(path: &str, opp_key: &str, decay: f64) -> Option<Self> {
        if opp_key.is_empty() {
            return None;
        }
        let mut loaded_tracker: Option<OpponentTracker> = if path == DEFAULT_PROFILES_PATH {
            read_profile_map(TMP_PROFILES_FALLBACK)
                .ok()
                .and_then(|mut map| map.remove(opp_key))
        } else {
            None
        };

        if loaded_tracker.is_none() {
            loaded_tracker = read_profile_map(path)
                .ok()
                .and_then(|mut map| map.remove(opp_key));
        }

        let mut tracker = loaded_tracker?;
        tracker.reset_hand_flags();
        tracker.last_observed_bb = 0;
        tracker.apply_session_decay(decay);
        Some(tracker)
    }

    /** Load opponent profile from disk JSON database (checking `/tmp` runtime fallback first)
     * and apply default `0.90` session decay */
    pub fn load_profile(path: &str, opp_key: &str) -> Option<Self> {
        Self::load_profile_with_decay(path, opp_key, 0.90)
    }
}

fn read_profile_map(
    path: &str,
) -> Result<HashMap<String, OpponentTracker>, Box<dyn std::error::Error>> {
    if !Path::new(path).exists() {
        return Ok(HashMap::new());
    }
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    Ok(serde_json::from_reader(reader).unwrap_or_default())
}

fn write_profile_map_atomic(
    path: &str,
    map: &HashMap<String, OpponentTracker>,
) -> Result<(), Box<dyn std::error::Error>> {
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = format!("{path}.{}.{seq}.tmp", std::process::id());
    let write_res = (|| -> Result<(), Box<dyn std::error::Error>> {
        let file = File::create(&tmp_path)?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, map)?;
        writer.flush()?;
        drop(writer);
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}
