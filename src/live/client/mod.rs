/*! Live Bot Client Runtime, Pure Session Controller Adapter, and Fallback Selection */
pub mod commit_guards;
mod controller;
pub mod fallback;
#[cfg(feature = "live-client")]
mod transport;

pub use commit_guards::apply_live_commit_guards;
pub use controller::{
    ControllerStep, SessionController, TurnContext, compute_backoff_delay, format_hand_cards,
};
pub use fallback::{
    EmergencyFallbackRequest, build_emergency_fallback_candidates, choose_rejected_call_fallback,
};

use crate::{
    cfr::StrategyLookupIndex,
    sim::{CompactStrategy, HoldemStrategy, load_holdem_strategy},
};

/** Load live strategy table from `.bin` or `.json` file into legacy fixed-array map. */
pub fn load_live_strategy(path: &str) -> HoldemStrategy {
    if std::path::Path::new(path).exists() {
        tracing::info!(path = %path, "Loading Hold'em strategy model");
        if let Some(map) = load_holdem_strategy(path) {
            return map;
        }
    }
    tracing::warn!(path = %path, "Strategy file not found or invalid; using fallback");
    HoldemStrategy::new()
}

/** Load live strategy table into low-RAM `CompactStrategy` + `StrategyLookupIndex`. */
pub fn load_live_compact_strategy(path: &str) -> (CompactStrategy, StrategyLookupIndex) {
    if std::path::Path::new(path).exists() {
        tracing::info!(path = %path, "Loading compact runtime strategy model");
        match CompactStrategy::load_any_with_index(path) {
            Ok((compact, index)) => return (compact, index),
            Err(e) => {
                tracing::warn!(path = %path, error = %e, "Failed to load compact strategy");
            }
        }
    } else {
        tracing::warn!(path = %path, "Strategy file not found; using fallback");
    }
    (CompactStrategy::empty(), StrategyLookupIndex::new())
}

#[cfg(feature = "live-client")]
mod runtime {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;

    use super::commit_guards::apply_live_commit_guards;
    use super::controller::{
        ControllerStep, SessionController, TurnContext, compute_backoff_delay, format_hand_cards,
    };
    use super::fallback::{
        EmergencyFallbackRequest, build_emergency_fallback_candidates,
        choose_rejected_call_fallback,
    };
    use super::load_live_compact_strategy;
    use super::transport::{LiveEndpoints, connect_live_ws, next_ws_stream};
    use crate::{
        PokerError, PokerResult,
        cfr::{
            DecisionTrace, GuardTuning, OpponentTracker, StrategyLookupIndex, SubgameContext,
            SubgameSolver, opponent_model::DEFAULT_PROFILES_PATH,
        },
        live::{
            ActPayload, LiveDecisionRequest, LiveSnapshot, WsServerEvent, decide_action_traced,
            has_legal_action,
        },
        sim::CompactStrategy,
    };

    const WS_IDLE_TIMEOUT: Duration = Duration::from_secs(90);

    struct BlockingDecisionParams {
        legal_override: Option<Vec<String>>,
        subgame_search: bool,
        with_subgame_ctx: bool,
    }

    struct LiveSession {
        endpoints: LiveEndpoints,
        client: reqwest::Client,
        subgame_search: bool,
        game_log: bool,
        controller: SessionController,
        subgame_solver: Arc<SubgameSolver>,
        strategy_index: Arc<StrategyLookupIndex>,
        compact_strategy: Arc<CompactStrategy>,
    }

    fn format_raw_pct(bps: &[u16; 6]) -> [u16; 6] {
        [
            (bps[0] + 50) / 100,
            (bps[1] + 50) / 100,
            (bps[2] + 50) / 100,
            (bps[3] + 50) / 100,
            (bps[4] + 50) / 100,
            (bps[5] + 50) / 100,
        ]
    }

    fn game_log_env_enabled(default_val: bool) -> bool {
        match std::env::var("LIL_GAME_LOG") {
            Ok(raw) => {
                let v = raw.trim();
                !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
            }
            Err(_) => default_val,
        }
    }

    impl LiveSession {
        async fn flush_dirty_profiles(&mut self) {
            let batch = self.controller.drain_dirty_profiles();
            if batch.is_empty() {
                return;
            }
            let path = self.controller.profiles_path;
            let _ = tokio::task::spawn_blocking(move || {
                let _ = OpponentTracker::save_profiles_batch(path, &batch);
            })
            .await;
        }

        async fn handle_server_text(&mut self, text: &str) -> PokerResult<()> {
            let event = match WsServerEvent::parse(text) {
                Ok(ev) => ev,
                Err(e) => {
                    tracing::debug!(error = %e, "Ignoring unparseable WebSocket text frame");
                    return Ok(());
                }
            };
            if let WsServerEvent::ServerError { ref message, .. } = event {
                tracing::warn!(server_error = %message, "Server reported error frame");
            }

            match self.controller.process_server_event(&event) {
                ControllerStep::Ignore => Ok(()),
                ControllerStep::Terminal { start_room } => {
                    self.flush_dirty_profiles().await;
                    if start_room {
                        let _ = self.client.post(&self.endpoints.start_url).send().await;
                    }
                    Ok(())
                }
                ControllerStep::DecisionRequired(turn) => {
                    self.decide_and_submit(*turn).await?;
                    Ok(())
                }
            }
        }

        async fn decide_and_submit(&mut self, turn: TurnContext) -> PokerResult<()> {
            let started = Instant::now();
            let (raw_action, raw_amount, mut trace, returned_ctx) = self
                .run_decision_blocking(
                    &turn,
                    turn.tracker.clone(),
                    BlockingDecisionParams {
                        legal_override: None,
                        subgame_search: self.subgame_search,
                        with_subgame_ctx: true,
                    },
                )
                .await?;
            self.controller.restore_subgame_ctx(returned_ctx);

            let (chosen_action, amount) = apply_live_commit_guards(
                raw_action,
                raw_amount,
                &turn.snapshot,
                turn.eff_chips,
                &mut trace,
            );
            let (hole_str, board_str) = format_hand_cards(turn.snapshot.hole, &turn.snapshot.board);
            let latency_ms = started.elapsed().as_millis() as u64;

            if self.game_log {
                let rp = format_raw_pct(&trace.raw_probs_bps);
                let src = if trace.used_subgame { "subgame" } else { "bp" };
                let (style, _) = turn.tracker.classify_style();
                let vpip_pct = turn.tracker.vpip_ratio() * 100.0;
                let pfr_pct = turn.tracker.pfr_ratio() * 100.0;
                let pos_str = if turn.snapshot.active_opponents == 1 {
                    if turn.snapshot.my_player == 0 {
                        "SB".to_string()
                    } else {
                        "BB".to_string()
                    }
                } else {
                    format!("S{}", turn.snapshot.seat_position)
                };
                let board_disp = if board_str.is_empty() {
                    "-"
                } else {
                    board_str.as_str()
                };
                println!(
                    "[GAME] h={} s={} pos={} hole={} board={} pot={} call={} stack={} bb={} b={} src={} raw=[{},{},{},{},{},{}] act={}({}) guards={:?} opp={}({:.0}/{:.0}) ms={}",
                    turn.snapshot.hand_id,
                    turn.snapshot.phase,
                    pos_str,
                    hole_str,
                    board_disp,
                    turn.snapshot.pot,
                    turn.snapshot.to_call,
                    turn.eff_chips,
                    turn.snapshot.big_blind.max(1),
                    trace.bucket,
                    src,
                    rp[0],
                    rp[1],
                    rp[2],
                    rp[3],
                    rp[4],
                    rp[5],
                    chosen_action,
                    amount,
                    trace.guard_reasons,
                    style,
                    vpip_pct,
                    pfr_pct,
                    latency_ms,
                );
            }

            tracing::info!(
                hand_id = turn.snapshot.hand_id,
                phase = %turn.snapshot.phase,
                action = %chosen_action,
                amount = amount,
                hole = %hole_str,
                board = %board_str,
                round = trace.round,
                bucket = trace.bucket,
                pot_odds_pct = format_args!("{:.1}", f64::from(trace.pot_odds_bps) / 100.0),
                raw_act = trace.raw_top_action,
                final_act = trace.final_action,
                reasons = ?trace.guard_reasons,
                latency_ms = latency_ms,
                "Submitted bot decision"
            );

            let max_total = turn.eff_chips.saturating_add(turn.snapshot.my_bet);
            let bb = turn.snapshot.big_blind.max(1);
            if matches!(chosen_action.as_str(), "all_in" | "allin")
                || (matches!(chosen_action.as_str(), "raise" | "bet")
                    && turn.eff_chips > 0
                    && amount >= max_total.saturating_sub(bb))
            {
                tracing::debug!(
                    hand_id = turn.snapshot.hand_id,
                    my_chips = turn.snapshot.my_chips,
                    my_bet = turn.snapshot.my_bet,
                    eff_chips = turn.eff_chips,
                    bb = bb,
                    max_total = max_total,
                    action = %chosen_action,
                    amount = amount,
                    legal = ?turn.snapshot.legal_actions,
                    "All-in stack diagnostic"
                );
            }

            self.controller
                .set_last_action_key(turn.snapshot.action_seq_key.clone());
            self.submit_action_with_fallback(&turn, &chosen_action, amount)
                .await;
            self.flush_dirty_profiles().await;
            Ok(())
        }

        async fn run_decision_blocking(
            &mut self,
            turn: &TurnContext,
            tracker_clone: OpponentTracker,
            params: BlockingDecisionParams,
        ) -> PokerResult<(String, i32, DecisionTrace, Option<SubgameContext>)> {
            let strat_clone = Arc::clone(&self.compact_strategy);
            let index_clone = Arc::clone(&self.strategy_index);
            let solver_opt = params
                .subgame_search
                .then(|| Arc::clone(&self.subgame_solver));
            let board_cards_clone = turn.snapshot.board.clone();
            let history_clone = turn.history;
            let active_bet_blend = turn.active_bet_blend;
            let hole = turn.snapshot.hole;
            let legal_actions = params
                .legal_override
                .unwrap_or_else(|| turn.snapshot.legal_actions.clone());
            let to_call = turn.snapshot.to_call;
            let pot = turn.snapshot.pot;
            let my_player = turn.snapshot.my_player;
            let active_opponents = turn.snapshot.active_opponents;
            let big_blind = turn.snapshot.big_blind;
            let opp_chips = turn.snapshot.opp_chips;
            let current_bet_now = turn.snapshot.current_bet;
            let seat_position = Some(turn.snapshot.seat_position);
            let engine_contributions = turn.engine_contributions;
            let raises_this_round = turn.raises_this_round;
            let eff_chips = turn.eff_chips;
            let mut ctx_opt = params
                .with_subgame_ctx
                .then(|| self.controller.take_subgame_ctx());

            let res = tokio::task::spawn_blocking(move || {
                let (act, amt, trace) = decide_action_traced(
                    &LiveDecisionRequest {
                        hole,
                        board: &board_cards_clone,
                        legal: &legal_actions,
                        to_call,
                        pot,
                        subgame_search: params.subgame_search,
                        history: history_clone,
                        my_player,
                        contributions: engine_contributions,
                        raises_this_round,
                        active_opponents,
                        big_blind,
                        my_chips: eff_chips,
                        opp_chips,
                        current_bet: current_bet_now,
                        seat_position,
                        active_bet_blend,
                        strategy_index: Some(&index_clone),
                        solver: solver_opt.as_deref(),
                    },
                    &strat_clone,
                    &tracker_clone,
                    ctx_opt.as_mut(),
                );
                (act, amt, trace, ctx_opt)
            })
            .await?;
            Ok(res)
        }

        async fn send_act_request(
            &self,
            act_url: &str,
            action: &str,
            amount: i32,
        ) -> Result<reqwest::Response, reqwest::Error> {
            self.client
                .post(act_url)
                .json(&ActPayload {
                    player_id: self.controller.player_id.clone(),
                    action: action.to_string(),
                    amount,
                })
                .send()
                .await
        }

        async fn submit_action_with_fallback(
            &mut self,
            turn: &TurnContext,
            chosen_action: &str,
            amount: i32,
        ) {
            let snapshot: &LiveSnapshot = &turn.snapshot;
            let my_chips = turn.eff_chips;
            let act_url = self.endpoints.act_url.clone();
            let resp = self.send_act_request(&act_url, chosen_action, amount).await;

            let r = match resp {
                Ok(r) => r,
                Err(e) => {
                    tracing::warn!(hand_id = snapshot.hand_id, error = %e, "Act HTTP network error");
                    self.controller.clear_last_action_key();
                    return;
                }
            };

            if r.status().is_success() {
                self.controller
                    .record_accepted_bot_action(chosen_action, amount, snapshot);
                return;
            }

            let status = r.status();
            let err_text = r.text().await.unwrap_or_default();
            if self.game_log {
                println!(
                    "[GAME_REJECT] h={} act={}({}) status={} err={}",
                    snapshot.hand_id, chosen_action, amount, status, err_text
                );
            }
            tracing::warn!(
                hand_id = snapshot.hand_id,
                action = %chosen_action,
                status = %status,
                server_error = %err_text,
                "Act rejected by server"
            );
            self.controller.clear_last_action_key();

            let first_retry = self
                .choose_rejected_action_fallback(turn, chosen_action, &err_text)
                .await;
            if let Some((ref fb, fb_amt)) = first_retry {
                tracing::info!(
                    hand_id = snapshot.hand_id,
                    fallback_action = %fb,
                    amount = fb_amt,
                    "Retrying fallback action"
                );
                if let Ok(r_retry) = self.send_act_request(&act_url, fb, fb_amt).await
                    && r_retry.status().is_success()
                {
                    self.controller
                        .record_accepted_bot_action(fb, fb_amt, snapshot);
                    return;
                }
            }

            let is_priced_in = snapshot.to_call > 0
                && (snapshot.to_call <= snapshot.big_blind.max(1) / 2
                    || snapshot.to_call * 8 <= (snapshot.pot + snapshot.to_call).max(1)
                    || (my_chips > 0 && my_chips <= snapshot.to_call));
            if is_priced_in || chosen_action == "call" {
                let candidates = build_emergency_fallback_candidates(&EmergencyFallbackRequest {
                    legal_actions: &snapshot.legal_actions,
                    chosen_action,
                    chosen_amount: amount,
                    first_retry: first_retry.as_ref().map(|(a, amt)| (a.as_str(), *amt)),
                    err_text: &err_text,
                    to_call: snapshot.to_call,
                    my_chips,
                });
                for (cand, cand_amt) in candidates {
                    if let Ok(r_em) = self.send_act_request(&act_url, cand, cand_amt).await
                        && r_em.status().is_success()
                    {
                        self.controller
                            .record_accepted_bot_action(cand, cand_amt, snapshot);
                        return;
                    }
                }
            }
        }

        async fn choose_rejected_action_fallback(
            &mut self,
            turn: &TurnContext,
            chosen_action: &str,
            err_text: &str,
        ) -> Option<(String, i32)> {
            let snapshot = &turn.snapshot;
            let my_chips = turn.eff_chips;
            let has_legal = |tok: &str| has_legal_action(&snapshot.legal_actions, tok);
            if chosen_action == "check"
                && (err_text.contains("cannot check") || err_text.contains("call"))
            {
                Some(("call".to_string(), 0))
            } else if chosen_action == "call" {
                choose_rejected_call_fallback(
                    &snapshot.legal_actions,
                    err_text,
                    snapshot.to_call,
                    my_chips,
                )
            } else if chosen_action == "all_in" || chosen_action == "allin" {
                if snapshot.to_call > 0 && snapshot.to_call >= my_chips && has_legal("call") {
                    Some(("call".to_string(), 0))
                } else if my_chips > 0 && has_legal("raise") {
                    Some(("raise".to_string(), my_chips + snapshot.my_bet))
                } else if my_chips > 0 && has_legal("bet") {
                    Some(("bet".to_string(), my_chips + snapshot.my_bet))
                } else if snapshot.to_call > 0 && has_legal("call") {
                    Some(("call".to_string(), 0))
                } else {
                    None
                }
            } else if chosen_action == "raise" || chosen_action == "bet" {
                if snapshot.to_call == 0 {
                    return Some(("check".to_string(), 0));
                }
                self.choose_non_raise_fallback(turn).await
            } else {
                None
            }
        }

        async fn choose_non_raise_fallback(&mut self, turn: &TurnContext) -> Option<(String, i32)> {
            let non_raise_legal: Vec<String> = turn
                .snapshot
                .legal_actions
                .iter()
                .filter(|a| {
                    a.eq_ignore_ascii_case("fold")
                        || a.eq_ignore_ascii_case("call")
                        || a.eq_ignore_ascii_case("check")
                })
                .cloned()
                .collect();
            if non_raise_legal.is_empty() {
                return None;
            }
            let fb_tracker = self.controller.fallback_tracker_clone();
            let Ok((fb_act, fb_amt, _, _)) = self
                .run_decision_blocking(
                    turn,
                    fb_tracker,
                    BlockingDecisionParams {
                        legal_override: Some(non_raise_legal),
                        subgame_search: false,
                        with_subgame_ctx: false,
                    },
                )
                .await
            else {
                return None;
            };
            Some((fb_act, fb_amt))
        }
    }

    /** Configuration options for [`run_live_bot_with_options`]. */
    #[derive(Debug, Clone)]
    pub struct LiveBotOptions {
        pub subgame_search: bool,
        pub game_log: bool,
        pub guard_tuning: GuardTuning,
    }

    impl Default for LiveBotOptions {
        fn default() -> Self {
            Self {
                subgame_search: true,
                game_log: true,
                guard_tuning: GuardTuning::default(),
            }
        }
    }

    /** Connects with custom `GuardTuning` and an external `shutdown` signal for clean profile flush. */
    pub async fn run_live_bot_with_shutdown(
        url: &str,
        room: &str,
        name: &str,
        strategy_path: &str,
        subgame_search: bool,
        guard_tuning: GuardTuning,
        shutdown: Arc<AtomicBool>,
    ) -> PokerResult<()> {
        run_live_bot_with_options(
            url,
            room,
            name,
            strategy_path,
            LiveBotOptions {
                subgame_search,
                game_log: game_log_env_enabled(true),
                guard_tuning,
            },
            shutdown,
        )
        .await
    }

    /** Connects with explicit [`LiveBotOptions`] and external `shutdown` signal. */
    pub async fn run_live_bot_with_options(
        url: &str,
        room: &str,
        name: &str,
        strategy_path: &str,
        opts: LiveBotOptions,
        shutdown: Arc<AtomicBool>,
    ) -> PokerResult<()> {
        let LiveBotOptions {
            subgame_search,
            game_log,
            guard_tuning,
        } = opts;
        tracing::info!(
            url = %url,
            room = %room,
            bot_name = %name,
            subgame_search = subgame_search,
            "Starting lil-poker-mccfr live client"
        );

        let (compact_strategy, strategy_index) = load_live_compact_strategy(strategy_path);
        let ram_mb = compact_strategy.ram_mb();
        tracing::info!(
            infosets = compact_strategy.len(),
            ram_mb = format_args!("{ram_mb:.1}"),
            "Compact blueprint loaded"
        );

        let Some((jar, client, player_id, initial_ws)) = connect_live_ws(url, room, name).await?
        else {
            return Ok(());
        };

        let mut session = LiveSession {
            endpoints: LiveEndpoints::new(url, room),
            client,
            subgame_search,
            game_log: game_log_env_enabled(game_log),
            controller: SessionController::new(player_id, DEFAULT_PROFILES_PATH, guard_tuning),
            subgame_solver: Arc::new(SubgameSolver::default()),
            strategy_index: Arc::new(strategy_index),
            compact_strategy: Arc::new(compact_strategy),
        };

        let mut current_ws = Some(initial_ws);
        let mut reconnect_attempt = 0u32;
        while !shutdown.load(Ordering::Relaxed) {
            let Some(ws_stream) = next_ws_stream(
                url,
                room,
                &jar,
                &mut current_ws,
                &mut reconnect_attempt,
                &shutdown,
            )
            .await
            else {
                break;
            };
            let (mut write, mut read) = ws_stream.split();
            let mut ping_sent_after_idle = false;

            while !shutdown.load(Ordering::Relaxed) {
                let next_frame = tokio::select! {
                    biased;
                    _ = async {
                        while !shutdown.load(Ordering::Relaxed) {
                            tokio::time::sleep(Duration::from_millis(200)).await;
                        }
                    } => {
                        tracing::info!(room = %room, "Shutdown requested during WebSocket wait");
                        break;
                    }
                    res = tokio::time::timeout(WS_IDLE_TIMEOUT, read.next()) => {
                        match res {
                            Ok(Some(inner)) => {
                                ping_sent_after_idle = false;
                                inner
                            }
                            Ok(None) => {
                                tracing::info!(room = %room, "WebSocket stream ended");
                                break;
                            }
                            Err(_) => {
                                if ping_sent_after_idle {
                                    tracing::warn!(room = %room, "WebSocket idle timeout exceeded; reconnecting");
                                    break;
                                }
                                ping_sent_after_idle = true;
                                let _ = write.send(Message::Ping(Vec::new())).await;
                                continue;
                            }
                        }
                    }
                };

                let msg = match next_frame {
                    Ok(m) => m,
                    Err(e) => {
                        tracing::error!(room = %room, error = %e, "WebSocket read error");
                        break;
                    }
                };
                match msg {
                    Message::Ping(payload) => {
                        let _ = write.send(Message::Pong(payload)).await;
                    }
                    Message::Close(_) => {
                        tracing::info!(room = %room, "WebSocket closed by server");
                        break;
                    }
                    Message::Text(text) => {
                        if let Err(e) = session.handle_server_text(&text).await {
                            tracing::error!(room = %room, error = %e, "Decision/submit failure");
                        }
                    }
                    _ => {}
                }
            }

            session.controller.mark_active_opponents_dirty();
            session.flush_dirty_profiles().await;
            if shutdown.load(Ordering::Relaxed) {
                break;
            }
            let delay = compute_backoff_delay(reconnect_attempt, room.len() as u64);
            tracing::warn!(
                room = %room,
                retry_ms = delay.as_millis() as u64,
                "WebSocket disconnected; scheduling reconnect"
            );
            let deadline = Instant::now() + delay;
            while Instant::now() < deadline && !shutdown.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(200).min(deadline - Instant::now())).await;
            }
            reconnect_attempt = reconnect_attempt.saturating_add(1);
        }
        let _ = PokerError::Timeout;
        session.controller.mark_active_opponents_dirty();
        session.flush_dirty_profiles().await;
        Ok(())
    }

    /** Connect to the live game server and run the continuous bot decision loop */
    pub async fn run_live_bot(
        url: &str,
        room: &str,
        name: &str,
        strategy_path: &str,
        subgame_search: bool,
    ) -> PokerResult<()> {
        run_live_bot_with_shutdown(
            url,
            room,
            name,
            strategy_path,
            subgame_search,
            GuardTuning::default(),
            Arc::new(AtomicBool::new(false)),
        )
        .await
    }
}

#[cfg(feature = "live-client")]
pub use runtime::{
    LiveBotOptions, run_live_bot, run_live_bot_with_options, run_live_bot_with_shutdown,
};
