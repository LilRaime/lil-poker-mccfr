/*! Live Bot Client Runtime, Pure Session Controller Adapter, and Fallback Selection */
pub mod commit_guards;
mod controller;
pub mod fallback;
#[cfg(feature = "live-client")]
mod session;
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

    use super::controller::{SessionController, compute_backoff_delay};
    use super::load_live_compact_strategy;
    use super::session::{LiveSession, game_log_env_enabled};
    use super::transport::{LiveEndpoints, WsStream, connect_live_ws, next_ws_stream};
    use crate::{
        PokerResult,
        cfr::{
            DEFAULT_EMD_PATH, EmdAbstraction, GuardTuning, Preflop6MaxModel, PreflopHuModel,
            SubgameSolver, opponent_model::DEFAULT_PROFILES_PATH,
        },
    };

    const WS_IDLE_TIMEOUT: Duration = Duration::from_secs(90);

    /** Configuration options for [`run_live_bot_with_options`]. */
    #[derive(Debug, Clone)]
    pub struct LiveBotOptions {
        pub subgame_search: bool,
        pub game_log: bool,
        pub guard_tuning: GuardTuning,
        pub icm_payouts: Option<Vec<f64>>,
        pub preflop_6max_path: Option<String>,
        pub preflop_hu_path: Option<String>,
        pub emd_path: Option<String>,
    }

    impl Default for LiveBotOptions {
        fn default() -> Self {
            Self {
                subgame_search: true,
                game_log: true,
                guard_tuning: GuardTuning::default(),
                icm_payouts: None,
                preflop_6max_path: None,
                preflop_hu_path: None,
                emd_path: None,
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
                icm_payouts: None,
                preflop_6max_path: None,
                preflop_hu_path: None,
                emd_path: None,
            },
            shutdown,
        )
        .await
    }

    async fn drive_ws_connection(
        ws_stream: WsStream,
        session: &mut LiveSession,
        room: &str,
        shutdown: &AtomicBool,
    ) {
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
    }

    async fn sleep_reconnect_backoff(delay: Duration, shutdown: &AtomicBool) {
        let deadline = Instant::now() + delay;
        while Instant::now() < deadline && !shutdown.load(Ordering::Relaxed) {
            tokio::time::sleep(Duration::from_millis(200).min(deadline - Instant::now())).await;
        }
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
            icm_payouts,
            preflop_6max_path,
            preflop_hu_path,
            emd_path,
        } = opts;
        tracing::info!(
            url = %url,
            room = %room,
            bot_name = %name,
            subgame_search = subgame_search,
            "Starting lil-poker-mccfr live client"
        );

        let (compact_strategy, strategy_index) = load_live_compact_strategy(strategy_path);
        if compact_strategy.is_emd() {
            if let Some(emd) = compact_strategy.emd_table() {
                tracing::info!(
                    clusters = emd.num_buckets(),
                    ram_mb = format_args!("{:.2}", emd.ram_bytes() as f64 / (1024.0 * 1024.0)),
                    "Embedded K-Means + EMD abstraction loaded from blueprint"
                );
            } else {
                let path = emd_path.as_deref().unwrap_or(DEFAULT_EMD_PATH);
                let emd = EmdAbstraction::init_global_from_path(path)?;
                tracing::info!(
                    path = %path,
                    clusters = emd.num_buckets(),
                    ram_mb = format_args!("{:.2}", emd.ram_bytes() as f64 / (1024.0 * 1024.0)),
                    "K-Means + EMD abstraction loaded"
                );
            }
        }
        let ram_mb = compact_strategy.ram_mb();
        tracing::info!(
            infosets = compact_strategy.len(),
            ram_mb = format_args!("{ram_mb:.1}"),
            "Compact blueprint loaded"
        );
        let preflop_6max = match preflop_6max_path.as_deref() {
            Some(p) => Preflop6MaxModel::load_if_exists(p),
            None => Preflop6MaxModel::load_default(),
        }
        .map(Arc::new);
        if let Some(ref pf6) = preflop_6max {
            tracing::info!(
                infosets = pf6.len(),
                ram_mb = format_args!("{:.2}", pf6.ram_mb()),
                stacks = ?pf6.stacks_bb(),
                "6-max preflop equilibrium model loaded"
            );
        }
        let preflop_hu = match preflop_hu_path.as_deref() {
            Some(p) => PreflopHuModel::load_if_exists(p),
            None => PreflopHuModel::load_default(),
        }
        .map(Arc::new);
        if let Some(ref pf_hu) = preflop_hu {
            tracing::info!(
                infosets = pf_hu.len(),
                ram_mb = format_args!("{:.2}", pf_hu.ram_mb()),
                stacks = ?pf_hu.stacks_bb(),
                "HU preflop equilibrium model loaded"
            );
        }

        let Some((jar, client, player_id, initial_ws)) = connect_live_ws(url, room, name).await?
        else {
            return Ok(());
        };

        let mut session = LiveSession {
            endpoints: LiveEndpoints::new(url, room),
            client,
            subgame_search,
            game_log: game_log_env_enabled(game_log),
            controller: SessionController::new(player_id, DEFAULT_PROFILES_PATH, guard_tuning)
                .with_icm_payouts(icm_payouts),
            subgame_solver: Arc::new(SubgameSolver::default()),
            strategy_index: Arc::new(strategy_index),
            compact_strategy: Arc::new(compact_strategy),
            preflop_6max,
            preflop_hu,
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
            drive_ws_connection(ws_stream, &mut session, room, &shutdown).await;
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
            sleep_reconnect_backoff(delay, &shutdown).await;
            reconnect_attempt = reconnect_attempt.saturating_add(1);
        }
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
