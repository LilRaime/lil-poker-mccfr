/*!
 * Native Rust Live Client for lil-poker.
 * Connects directly to lil-poker REST API + WebSocket server,
 * loads abstract MCCFR strategy model, and plays in real-time.
 */

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use clap::Parser;
use lil_poker_mccfr::{
    PokerError, PokerResult,
    cfr::{GuardTuning, parse_icm_payouts},
    live::{LiveBotOptions, run_live_bot_with_options},
    logging::{LogFormat, init_logging, parse_log_level},
    sim::resolve_holdem_strategy_path,
};

#[cfg(unix)]
static SIGNAL_SHUTDOWN: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_shutdown_signal(_sig: libc::c_int) {
    SIGNAL_SHUTDOWN.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
fn install_signal_handlers() {
    let handler = on_shutdown_signal as *const () as libc::sighandler_t;
    /* SAFETY: `on_shutdown_signal` performs only an async-signal-safe `AtomicBool::store`,
     * and registering handlers for `SIGINT`/`SIGTERM` at startup has no lifetime hazards. */
    unsafe {
        libc::signal(libc::SIGINT, handler);
        libc::signal(libc::SIGTERM, handler);
    }
}

#[cfg(not(unix))]
fn install_signal_handlers() {}

#[derive(Parser, Debug)]
#[command(
    name = "play_live",
    author,
    version,
    about = "Live Native Rust Bot for lil-poker"
)]
struct Args {
    #[arg(short, long, default_value = "http://localhost:8090")]
    url: String,

    #[arg(short, long)]
    room: String,

    #[arg(short, long, default_value = "Rust_CFR_Bot")]
    name: String,

    #[arg(short, long, default_value = "models/holdem_abstract_strategy.bin")]
    strategy: String,

    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    subgame_search: bool,

    /** Optional JSON file overriding `GuardTuning` thresholds */
    #[arg(long)]
    guard_config: Option<String>,

    /** Minimum log severity (`trace`, `debug`, `info`, `warn`, `error`) */
    #[arg(long, default_value = "info")]
    log_level: String,

    /** Emit single-line structured JSON logs instead of pretty text */
    #[arg(long, default_value_t = false)]
    log_json: bool,

    /** Print compact one-line `[GAME]` decision logs to stdout (`--game-log false` to disable) */
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    game_log: bool,

    /** Optional tournament ICM payout weights (e.g. `0.5,0.3,0.2`) */
    #[arg(long)]
    icm_payouts: Option<String>,

    /** Optional path to standalone 6-max preflop equilibrium model (`.cbin`) */
    #[arg(long)]
    preflop_6max: Option<String>,

    /** Optional path to standalone Heads-Up preflop equilibrium model (`.cbin`) */
    #[arg(long)]
    preflop_hu: Option<String>,

    /** Optional path to `LPEM0001` K-Means + EMD abstraction table */
    #[arg(long)]
    emd_path: Option<String>,
}

#[tokio::main]
async fn main() -> PokerResult<()> {
    let args = Args::parse();
    let format = if args.log_json {
        LogFormat::Json
    } else {
        LogFormat::Pretty
    };
    init_logging(parse_log_level(&args.log_level), format);

    let guard_tuning = match args.guard_config.as_deref() {
        Some(path) => GuardTuning::load_from_json(path)?,
        None => GuardTuning::default(),
    };
    let strategy_path = if args.strategy == "models/holdem_abstract_strategy.bin"
        && !std::path::Path::new(&args.strategy).exists()
    {
        resolve_holdem_strategy_path(None)
    } else {
        args.strategy.clone()
    };

    let icm_payouts = match args.icm_payouts.as_deref() {
        Some(spec) => {
            Some(
                parse_icm_payouts(spec).map_err(|detail| PokerError::InvalidFormat {
                    path: "--icm-payouts".to_string(),
                    detail,
                })?,
            )
        }
        None => None,
    };

    install_signal_handlers();
    let shutdown = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    let _signal_watcher = {
        let shutdown_clone = Arc::clone(&shutdown);
        tokio::spawn(async move {
            while !shutdown_clone.load(Ordering::Relaxed) {
                if SIGNAL_SHUTDOWN.load(Ordering::Relaxed) {
                    tracing::info!(
                        "Shutdown signal received; flushing profiles and closing live bot"
                    );
                    shutdown_clone.store(true, Ordering::Relaxed);
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        })
    };

    run_live_bot_with_options(
        &args.url,
        &args.room,
        &args.name,
        &strategy_path,
        LiveBotOptions {
            subgame_search: args.subgame_search,
            game_log: args.game_log,
            guard_tuning,
            icm_payouts,
            preflop_6max_path: args.preflop_6max,
            preflop_hu_path: args.preflop_hu,
            emd_path: args.emd_path,
        },
        shutdown,
    )
    .await
}
