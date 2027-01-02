/*! Pure Synchronous Live Session Controller (Decoupled from Async WebSocket/HTTP I/O) */

use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};

use serde_json::Value;

use crate::{
    cfr::{
        BubbleFactorRequest, GuardTuning, OpponentTracker, Preflop6MaxLine, SubgameContext,
        compute_bubble_factor, preflop_6max::postflop_order,
    },
    game::{
        config::{FOLD, NUM_ROUNDS, RAISE_MIN},
        holdem::{Card, RoundHistory},
    },
    live::{
        ActionTranslationBlend, LiveRoundTracker, LiveSnapshot, LiveTableTracker, TerminalPhase,
        WsServerEvent, parse_live_state_with_hint, process_showdown_multiway,
    },
};

/** Context produced when the controller determines the bot must act on the current state. */
#[derive(Debug, Clone)]
pub struct TurnContext {
    pub snapshot: LiveSnapshot,
    pub tracker: OpponentTracker,
    pub active_opp_trackers: Vec<OpponentTracker>,
    pub active_opp_seats: Vec<Option<u8>>,
    pub icm_bubble_factor: Option<f64>,
    pub engine_contributions: [i32; 2],
    pub raises_this_round: u8,
    pub eff_chips: i32,
    pub history: [RoundHistory; NUM_ROUNDS],
    pub active_bet_blend: Option<ActionTranslationBlend>,
    pub pf_6max_line: Preflop6MaxLine,
    pub primary_opp_seat: Option<u8>,
}

/** Control-flow step emitted by `SessionController::process_server_event`. */
#[derive(Debug, Clone)]
pub enum ControllerStep {
    Ignore,
    Terminal { start_room: bool },
    DecisionRequired(Box<TurnContext>),
}

/** Exponential reconnect backoff (`2s * 2^min(attempt, 4)`, capped at `30s`) with `±20%` jitter. */
pub fn compute_backoff_delay(attempt: u32, jitter_seed: u64) -> Duration {
    let base_secs = (2u64 << attempt.min(4)).min(30);
    let base_ms = base_secs * 1_000;
    /* Mix seed deterministically into [-20%, +20%] offset without external RNG state. */
    let mixed = jitter_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(u64::from(attempt).wrapping_mul(0x517C_C1B7_2722_0A95));
    let bucket = ((mixed >> 32) % 41) as i64 - 20;
    let adjusted_ms = (base_ms as i64 + (base_ms as i64 * bucket) / 100).max(500) as u64;
    Duration::from_millis(adjusted_ms)
}

/** Formats hero hole cards and community board concisely for logs. */
pub fn format_hand_cards(hole: [Card; 2], board: &[Card]) -> (String, String) {
    let hole_str = format!("[{} {}]", hole[0], hole[1]);
    let board_str = if board.is_empty() {
        "[]".to_string()
    } else {
        let cards: Vec<String> = board.iter().map(ToString::to_string).collect();
        format!("[{}]", cards.join(" "))
    };
    (hole_str, board_str)
}

/** Pure, deterministic state machine managing hands, 6-max/HU opponent trackers, and dedup. */
pub struct SessionController {
    pub player_id: String,
    pub profiles_path: &'static str,
    pub trackers: HashMap<String, OpponentTracker>,
    pub dirty_opponents: HashSet<String>,
    pub current_opp_name: String,
    pub last_action_key: String,
    pub last_hole: Option<[Card; 2]>,
    pub last_board_len: usize,
    pub hand_active: bool,
    pub hero_folded_this_hand: bool,
    pub last_seen_hand_id: u64,
    pub round_tracker: LiveRoundTracker,
    pub table_tracker: LiveTableTracker,
    pub hand_subgame_ctx: Option<SubgameContext>,
    pub guard_tuning: GuardTuning,
    pub icm_payouts: Option<Vec<f64>>,
}

impl SessionController {
    pub fn new(player_id: String, profiles_path: &'static str, guard_tuning: GuardTuning) -> Self {
        Self {
            player_id,
            profiles_path,
            trackers: HashMap::new(),
            dirty_opponents: HashSet::new(),
            current_opp_name: String::new(),
            last_action_key: String::new(),
            last_hole: None,
            last_board_len: 0,
            hand_active: false,
            hero_folded_this_hand: false,
            last_seen_hand_id: 0,
            round_tracker: LiveRoundTracker::new(),
            table_tracker: LiveTableTracker::new(),
            hand_subgame_ctx: Some(SubgameContext::new()),
            guard_tuning,
            icm_payouts: None,
        }
    }

    /** Configures optional tournament payout weights (`0.5,0.3,0.2`) for live ICM adjustments. */
    pub fn with_icm_payouts(mut self, icm_payouts: Option<Vec<f64>>) -> Self {
        self.icm_payouts = icm_payouts;
        self
    }

    pub fn mark_active_opponents_dirty(&mut self) {
        for name in self.table_tracker.opp_states.keys() {
            if !name.is_empty() {
                self.dirty_opponents.insert(name.clone());
            }
        }
        if !self.current_opp_name.is_empty() {
            self.dirty_opponents.insert(self.current_opp_name.clone());
        }
    }

    pub fn drain_dirty_profiles(&mut self) -> HashMap<String, OpponentTracker> {
        if self.dirty_opponents.is_empty() {
            return HashMap::new();
        }
        self.dirty_opponents
            .drain()
            .filter_map(|name| self.trackers.get(&name).cloned().map(|t| (name, t)))
            .collect()
    }

    pub fn reset_hand_state(&mut self, next_hand_id: u64, reset_display: bool) {
        self.round_tracker.reset_hand(next_hand_id);
        self.table_tracker.reset_hand(next_hand_id);
        if let Some(ctx) = self.hand_subgame_ctx.as_mut() {
            ctx.reset_hand();
        }
        self.hand_active = false;
        self.hero_folded_this_hand = false;
        if reset_display {
            self.last_action_key.clear();
            self.last_hole = None;
            self.last_board_len = 0;
            self.last_seen_hand_id = 0;
        }
    }

    pub fn clear_last_action_key(&mut self) {
        self.last_action_key.clear();
    }

    pub fn set_last_action_key(&mut self, key: String) {
        self.last_action_key = key;
    }

    pub fn take_subgame_ctx(&mut self) -> SubgameContext {
        self.hand_subgame_ctx.take().unwrap_or_default()
    }

    pub fn restore_subgame_ctx(&mut self, ctx: Option<SubgameContext>) {
        if let Some(c) = ctx {
            self.hand_subgame_ctx = Some(c);
        }
    }

    pub fn fallback_tracker_clone(&self) -> OpponentTracker {
        let mut t = self
            .trackers
            .get(&self.current_opp_name)
            .cloned()
            .unwrap_or_default();
        t.set_guard_tuning(self.guard_tuning);
        t
    }

    pub fn record_accepted_bot_action(
        &mut self,
        action: &str,
        amount: i32,
        snapshot: &LiveSnapshot,
    ) {
        self.last_action_key = snapshot.action_seq_key.clone();
        /* Record bot's own action into live history only after server accepts it */
        self.round_tracker.record_bot_action_with_bet(
            action,
            amount,
            snapshot.pot,
            snapshot.my_bet,
        );
        if action == "fold" && self.hand_active {
            self.hero_folded_this_hand = true;
        }
    }

    pub fn process_server_event(&mut self, event: &WsServerEvent) -> ControllerStep {
        match event {
            WsServerEvent::Terminal {
                phase,
                player_count,
                raw,
                ..
            } => self.handle_terminal_event(*phase, *player_count, raw),
            WsServerEvent::ActiveState {
                phase,
                hand_id,
                raw,
            } => self.handle_active_state(phase, *hand_id, raw),
            WsServerEvent::ServerError { .. } | WsServerEvent::Other { .. } => {
                ControllerStep::Ignore
            }
        }
    }

    fn handle_terminal_event(
        &mut self,
        phase: TerminalPhase,
        player_count: usize,
        raw: &Value,
    ) -> ControllerStep {
        if self.hand_active {
            if phase == TerminalPhase::Showdown {
                process_showdown_multiway(
                    raw,
                    &self.player_id,
                    &mut self.trackers,
                    &self.current_opp_name,
                    &self.round_tracker.live_history[3],
                    self.round_tracker.last_opp_bet,
                );
            } else if self.table_tracker.last_player_count <= 2 && !self.hero_folded_this_hand {
                self.record_hu_opp_fold_if_unshown(true);
            }
            self.finalize_hand_to_trackers();
            self.reset_hand_state(0, true);
        } else if phase == TerminalPhase::Waiting && self.last_seen_hand_id != 0 {
            if !self.current_opp_name.is_empty() && player_count == 2 {
                let opp_t = self
                    .trackers
                    .entry(self.current_opp_name.clone())
                    .or_default();
                opp_t.set_guard_tuning(self.guard_tuning);
                opp_t.record_action_street_detailed(FOLD, 1, false, 0, 0);
                opp_t.record_preflop_positional(true, false, false);
                opp_t.end_hand();
                self.dirty_opponents.insert(self.current_opp_name.clone());
            }
            self.table_tracker.reset_hand(0);
            self.last_seen_hand_id = 0;
        }

        let start_room = phase == TerminalPhase::Waiting && player_count >= 2;
        ControllerStep::Terminal { start_room }
    }

    fn handle_active_state(
        &mut self,
        phase: &str,
        msg_hand_id: u64,
        raw: &Value,
    ) -> ControllerStep {
        if msg_hand_id > 0 {
            self.last_seen_hand_id = msg_hand_id;
        } else if !phase.is_empty() {
            /* Track active hand even if server sends hand_id == 0 */
            self.last_seen_hand_id = self.last_seen_hand_id.max(1);
        }

        if self.hand_active
            && msg_hand_id > 0
            && msg_hand_id != self.table_tracker.hand_id
            && self.table_tracker.hand_id > 0
        {
            if self.table_tracker.last_player_count <= 2 && !self.hero_folded_this_hand {
                self.record_hu_opp_fold_if_unshown(false);
            }
            self.finalize_hand_to_trackers();
            self.reset_hand_state(msg_hand_id, false);
        } else if msg_hand_id > 0 && self.table_tracker.hand_id == 0 {
            self.table_tracker.hand_id = msg_hand_id;
        }

        let bb_hint = if self.hand_active
            && (msg_hand_id == 0 || msg_hand_id == self.round_tracker.current_hand_id)
        {
            self.round_tracker.last_big_blind
        } else {
            0
        };
        let pre_snapshot = parse_live_state_with_hint(raw, &self.player_id, bb_hint);
        if let Some(ref snap) = pre_snapshot
            && self.hand_active
            && (snap.hand_id != self.round_tracker.current_hand_id
                || (self.last_hole.is_some() && self.last_hole != Some(snap.hole))
                || snap.board.len() < self.last_board_len)
        {
            /* Finalize the previous hand BEFORE observing the new hand's state */
            if self.table_tracker.last_player_count <= 2 && !self.hero_folded_this_hand {
                self.record_hu_opp_fold_if_unshown(false);
            }
            self.finalize_hand_to_trackers();
            self.reset_hand_state(snap.hand_id, false);
        }

        let profile_path_opt = (!self.profiles_path.is_empty()).then_some(self.profiles_path);
        let table_players = self.table_tracker.observe_state(
            raw,
            &self.player_id,
            &mut self.trackers,
            profile_path_opt,
        );

        let Some(snapshot) = pre_snapshot else {
            return ControllerStep::Ignore;
        };
        self.ensure_current_opponent_cached(&snapshot.opp_name);
        if snapshot.action_seq_key == self.last_action_key {
            return ControllerStep::Ignore;
        }

        let tracker = self.sync_snapshot_hand_and_tracker(&snapshot, table_players);
        let mut active_opp_trackers = Vec::new();
        let mut active_opp_seats = Vec::new();
        if snapshot.active_opponents >= 2 {
            let mut active_entries: Vec<(Option<u8>, &str, OpponentTracker)> = self
                .table_tracker
                .opp_states
                .iter()
                .filter_map(|(name, st)| {
                    if st.is_folded {
                        return None;
                    }
                    let t = self.trackers.get(name)?.clone();
                    let seat_pos = st
                        .seat_pos
                        .or_else(|| self.table_tracker.seat_positions.get(name).copied());
                    Some((seat_pos, name.as_str(), t))
                })
                .collect();
            active_entries.sort_by(|a, b| {
                a.0.map_or(u8::MAX, postflop_order)
                    .cmp(&b.0.map_or(u8::MAX, postflop_order))
                    .then_with(|| a.1.cmp(b.1))
            });
            active_entries.truncate(5);
            for (seat_pos, _, t) in active_entries {
                active_opp_seats.push(seat_pos);
                active_opp_trackers.push(t);
            }
        }
        let icm_bubble_factor = if let Some(ref payouts) = self.icm_payouts
            && snapshot.table_stacks.len() >= 3
            && let (Some(hero_idx), Some(opp_idx)) =
                (snapshot.hero_stack_idx, snapshot.opp_stack_idx)
            && snapshot.pot > 0
        {
            let stacks_f: Vec<f64> = snapshot
                .table_stacks
                .iter()
                .map(|&s| f64::from(s))
                .collect();
            let risk = if snapshot.to_call > 0 {
                snapshot.to_call
            } else {
                (snapshot.pot / 2).max(snapshot.big_blind).max(1)
            };
            Some(compute_bubble_factor(&BubbleFactorRequest {
                hero_idx,
                opp_idx,
                stacks: &stacks_f,
                payouts,
                pot_chips: f64::from(snapshot.pot.max(1)),
                risk_chips: f64::from(risk),
            }))
        } else {
            None
        };
        let (engine_contributions, raises_this_round) = self
            .round_tracker
            .compute_scaled_subgame_contributions(&snapshot);
        let eff_chips = if snapshot.my_chips > 0 {
            snapshot.my_chips
        } else {
            self.round_tracker.estimated_my_chips
        };

        let primary_opp_seat = self
            .table_tracker
            .seat_positions
            .get(&snapshot.opp_name)
            .copied()
            .or(self.table_tracker.last_pf_aggressor_seat);

        ControllerStep::DecisionRequired(Box::new(TurnContext {
            snapshot,
            tracker,
            active_opp_trackers,
            active_opp_seats,
            icm_bubble_factor,
            engine_contributions,
            raises_this_round,
            eff_chips,
            history: self.round_tracker.live_history,
            active_bet_blend: self.round_tracker.active_bet_blend,
            pf_6max_line: self.table_tracker.pf_6max_line,
            primary_opp_seat,
        }))
    }

    fn record_hu_opp_fold_if_unshown(&mut self, create_if_missing: bool) {
        let Some(&last_act) =
            self.round_tracker.live_history[self.round_tracker.current_round_idx].last()
        else {
            return;
        };
        if last_act < RAISE_MIN || self.current_opp_name.is_empty() {
            return;
        }
        let r_num = (self.round_tracker.current_round_idx + 1) as u8;
        let opp_t = if create_if_missing {
            Some(
                self.trackers
                    .entry(self.current_opp_name.clone())
                    .or_default(),
            )
        } else {
            self.trackers.get_mut(&self.current_opp_name)
        };
        if let Some(t) = opp_t {
            t.set_guard_tuning(self.guard_tuning);
            t.record_action_street_detailed(FOLD, r_num, r_num >= 2, 0, 0);
            if self.round_tracker.current_round_idx == 0
                && self.round_tracker.bot_3bet_preflop
                && !self.round_tracker.faced_3bet_recorded_this_hand
            {
                t.record_facing_3bet(true);
                self.round_tracker.faced_3bet_recorded_this_hand = true;
            }
        }
    }

    fn finalize_hand_to_trackers(&mut self) {
        self.mark_active_opponents_dirty();
        self.table_tracker
            .finalize_hand(&mut self.trackers, &self.current_opp_name);
    }

    fn ensure_current_opponent_cached(&mut self, opp_name: &str) {
        if opp_name.is_empty() {
            return;
        }
        self.current_opp_name = opp_name.to_string();
        if let Some(existing) = self.trackers.get_mut(&self.current_opp_name) {
            existing.set_guard_tuning(self.guard_tuning);
            return;
        }
        let mut tracker = if self.profiles_path.is_empty() {
            OpponentTracker::new()
        } else if let Some(loaded) =
            OpponentTracker::load_profile(self.profiles_path, &self.current_opp_name)
        {
            tracing::info!(
                opponent = %self.current_opp_name,
                prior_hands = loaded.total_hands,
                "Loaded persistent opponent profile"
            );
            loaded
        } else {
            OpponentTracker::new()
        };
        tracker.set_guard_tuning(self.guard_tuning);
        self.trackers.insert(self.current_opp_name.clone(), tracker);
    }

    fn sync_snapshot_hand_and_tracker(
        &mut self,
        snapshot: &LiveSnapshot,
        table_players: usize,
    ) -> OpponentTracker {
        let is_new_hand = snapshot.hand_id != self.round_tracker.current_hand_id
            || (self.last_hole.is_some() && self.last_hole != Some(snapshot.hole))
            || snapshot.board.len() < self.last_board_len;

        if is_new_hand {
            self.round_tracker.reset_hand(snapshot.hand_id);
            if let Some(ctx) = self.hand_subgame_ctx.as_mut() {
                ctx.reset_hand();
            }
            self.hero_folded_this_hand = false;
        }
        self.last_hole = Some(snapshot.hole);
        self.last_board_len = snapshot.board.len();
        self.hand_active = true;

        let active_tracker = self
            .trackers
            .entry(self.current_opp_name.clone())
            .or_default();
        active_tracker.set_guard_tuning(self.guard_tuning);
        active_tracker.observe_blind_level(snapshot.big_blind);
        if table_players > 2 {
            self.round_tracker
                .update_street_with_tracker(snapshot.board.len(), None);
            self.round_tracker.infer_opponent_history_only(snapshot);
        } else {
            self.round_tracker
                .update_street_with_tracker(snapshot.board.len(), Some(active_tracker));
            self.round_tracker
                .infer_and_record_opponent_action(snapshot, active_tracker);
        }
        active_tracker.clone()
    }
}
