/*! 52-Card Texas Hold'em Simulation Module */
pub mod benchmark;
pub mod compact;
pub mod engine;
pub mod replay;
pub mod strategy;

pub use benchmark::{
    BlindScheduleConfig, BlindScheduleLevel, DEFAULT_BLIND_SCHEDULE, EloEntry, EloTournamentConfig,
    GauntletConfig, GuardTunerConfig, GuardTunerResult, HoldemBenchmarkConfig,
    HoldemBenchmarkResult, LbrConfig, LbrResult, MultiwayBenchmarkConfig,
    run_guard_tuning_optimizer, run_holdem_ablation_benchmark, run_holdem_benchmark,
    run_holdem_benchmark_preloaded, run_holdem_blind_schedule_benchmark,
    run_holdem_blind_schedule_benchmark_preloaded, run_holdem_elo_tournament,
    run_holdem_gauntlet_benchmark, run_holdem_gauntlet_benchmark_preloaded,
    run_holdem_lbr_benchmark, run_holdem_lbr_benchmark_preloaded, run_holdem_multiway_benchmark,
};
pub use compact::{
    COMPACT_MAGIC, COMPACT_MAGIC_V2, COMPACT_MAGIC_V3, COMPACT_MAGIC_V4, COMPACT_MAGIC_V5,
    CompactStrategy, QUANT_MAX, dequantize_probs, quantize_probs,
};
pub use engine::{SimHandConfig, simulate_holdem_hand, simulate_holdem_hand_traced};
pub use replay::{
    ReplayAuditOpts, ReplayConfig, ReplayEvLeak, ReplaySpotDiff, ReplaySummary,
    replay_match_log_str, replay_match_log_str_with_ev_audit, run_live_log_replay,
};
pub use strategy::{
    HoldemStrategy, STRATEGY_BIN_MAGIC, STRATEGY_BIN_MAGIC_V1, estimate_strategy_ram_mb,
    find_strategy_or_fallback, find_strategy_or_fallback_source, load_holdem_strategy,
    load_holdem_strategy_f32, read_strategy_bin_f32, remap_probs_6_to_8,
    resolve_holdem_strategy_path, try_load_holdem_strategy, try_load_holdem_strategy_f32,
    write_strategy_bin_entry, write_strategy_bin_header, write_strategy_bin_map,
};
