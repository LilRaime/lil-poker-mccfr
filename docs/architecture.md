# System Architecture, Decision Pipeline & CLI Reference

Structural overview of `lil-poker-mccfr`, its real-time live decision & safety guard pipeline, model formats, and complete CLI reference.

> See [Algorithms & Engine Internals](algorithms.md) for CFR math, bitwise evaluation, lookup tables, and subgame solving details, or return to the [README](../README.md).

---

## 1. Subsystem Architecture

```mermaid
flowchart LR
    Core["error & logging (PokerError, tracing)"] --> Live
    Core --> CFR
    Game["game (Rules, Domain Types, Bitwise Eval, Geometric Sizing)"] --> CFR["cfr (FlatInfosetTable, TrainState, MCCFR/DCFR, Checkpoint)"]
    Game --> Abstraction["cfr/abstraction (169 Preflop, 88/112 Postflop, Flop+Turn Texture, LUTs)"]
    Abstraction --> CFR
    Abstraction --> Subgame["cfr/subgame (Exact Flop/Turn/River CFR+, 4x4 Leaves, Reach, Diagnostics)"]
    CFR --> Fallback["cfr/fallback (GTO Heuristics, Lookup Index & Interpolation)"]
    Fallback --> Subgame
    Subgame --> OppModel["cfr/opponent_model (Tracker, Archetypes, Guards, GuardTuning)"]
    Fallback --> OppModel
    OppModel --> Live["live (SessionController, WS/REST Client, Commit & Fallback Safety)"]
    OppModel --> Sim["sim (compact/ .cbin mmap, Replay, Duplicate, Elo, Gauntlet, GuardTuner, Leduc)"]
    Live --> Bin["bin (play_live, train_holdem, evaluate, distill, analyze) & benches"]
    Sim --> Bin
    CFR --> Bin
```

| Subsystem | Location | Responsibility |
| :--- | :--- | :--- |
| **Core Errors & Logging** | `src/error.rs`, `src/logging.rs` | Structured `PokerError`/`PokerResult` (`thiserror`) and `tracing` initialization (`pretty` / `json` output via `--log-level` and `--log-json`). |
| **Game Engine & Domain Types** | `src/game/` | Leduc & 52-card Texas Hold'em state machines, typed domain newtypes (`domain.rs`: `BigBlinds`, `Chips`, `HoldemAction`, `Street`, `LeducRound`), 1-based (`ROUND_*`) street constants, geometric bet sizing, and $O(1)$ bitwise 7-card evaluator (`evaluate_7cards`). |
| **MCCFR Solver & Storage** | `src/cfr/` | Parallel DCFR/RBP Hold'em trainer (`holdem_mccfr.rs`) with thread-local `PreflopBatchBuffer`, lock-free 5-bank SoA `FlatInfosetTable`, compact `TrainState`, binary strategy/checkpoint I/O (`checkpoint.rs`), Leduc MCCFR, and exact Vanilla CFR+. |
| **Card Abstraction** | `src/cfr/abstraction/` | 169 canonical preflop buckets, 88 base / 112 extended postflop buckets (`0..=111`), 4-state flop & 3-state turn textures, single-pass board/draw LUTs, and zero-alloc FNV-1a infoset key hashing. |
| **Online Subgame & Fallbacks** | `src/cfr/subgame/`, `src/cfr/fallback/` | Exact deterministic vectorized Flop (`flop.rs`), Turn (`turn.rs`), and River (`river.rs`) CFR+ solvers built on shared `exact_cfr.rs` & `exact_common.rs`, sampled depth-limited fallback (`solver.rs`, `sampled.rs`, `traversal.rs`), root convergence diagnostics (`diagnostics.rs`), Pluribus-style `4×4` & Turn-leaf continuation evaluators (`leaf.rs`), safe resolving & root priors (`root.rs`), cross-street `CachedStreetReach` carryover, `OppStreetProfile` node locking, `StrategyLookupIndex` (`index.rs`), GTO heuristics (`heuristic.rs`), and stack-interpolated fallback lookup (`lookup.rs`). |
| **Opponent Modeling, Guards & Tuning** | `src/cfr/opponent_model/` | Persistent JSON profiles, VPIP/PFR/3-bet/c-bet/barrel stats, Wilson confidence bounds, showdown tells, style classification, short-stack Nash push/fold, priority tactical guards, and JSON-configurable `GuardTuning` (`guards/tuning.rs`). |
| **Live Client, Sim & Binaries** | `src/live/`, `src/sim/`, `src/bin/`, `benches/` | Optional `live-client` Cargo feature gating Tokio WebSocket/REST runtime (`play_live`, async `LiveBotSession` in `session.rs`), pure sync `SessionController` (`controller.rs`), HU/6-max table state tracking, execution commit & non-escalating fallback guards, `.cbin` zero-copy `mmap` reader/writer (`compact/{mod,codec,mmap}.rs`), offline live-match `.log` replay (`replay.rs`), Duplicate/Elo/8-archetype Gauntlet/sweep benchmarks, automated `GuardTuner` (`tuner.rs`), modular CLI tools (`src/bin/evaluate/{main,modes,diagnostics}.rs`, etc.), and `hot_paths` microbenchmarks. |

---

## 2. Live Decision & Priority Guard Pipeline

Every turn received by `play_live` (`src/live/client/mod.rs` → `session.rs` → `controller.rs` → `src/live/decision.rs` → `src/cfr/opponent_model/guards/mod.rs`) passes through a deterministic safety and decision hierarchy:

```mermaid
flowchart TD
    WS["WebSocket Snapshot & TableTracker (HU / 6-max)"] --> Norm["Normalize Uncallable Bets & RoundTracker History"]
    Norm --> Rescue{"Extreme Pot-Odds Commit? (to_call <= 12.5% pot or micro-stack)"}
    Rescue -- Yes --> ExecCommit["Live Commit & Fallback Guards"]
    Rescue -- No --> Nash{"Preflop & eff_chips <= 12 BB?"}
    Nash -- Yes --> ShortStack["Short-Stack Nash Push/Call Engine"] --> ExecCommit
    Nash -- No --> Source{"Subgame Eligible? (HU: Turn/River or Flop >= 8 BB)"}
    Source -- Yes --> Subgame["SubgameSolver (Exact Flop/Turn/River CFR+ or Sampled Fallback + Safe Resolving)"] --> Guards
    Source -- No --> Blueprint["Stack/Bet-Interpolated Blueprint / Lookup Index / Heuristic Fallback"] --> Guards

    subgraph Guards["Priority Guard Pipeline (guards/mod.rs + GuardTuning)"]
        G1["1. Tier 1 Soft Boosts (tier1_preflop, tier1_postflop: value, steals, nut blockers)"] --> G2{"from_subgame && round >= Turn?"}
        G2 -- Yes --> GS["Subgame Safety Invariants (guards/subgame/) & Return"]
        G2 -- No --> G3["2A. Preflop Discipline & Shove Defense (tier2_preflop, tier2_shove)"]
        G3 --> G4["2B. Postflop Raise Caps, Draw Odds & Pot Control (tier2_caps)"]
        G4 --> G5["Multi-Way Adaptation (multiway.rs if active_opponents >= 2)"]
        G5 --> G6["3. Tier 3 Terminal Barrel Defense & Commit Rescue (station.rs)"]
    end

    Guards --> Policy["Purified Sampling & Exploitative Bet Sizing"] --> ExecCommit
    ExecCommit --> Submit["REST Action Submit (Non-Escalating Retry Fallback)"]
```

### Live Execution, State Machine & Shutdown Safety (`src/live/client/`)
* **Async `LiveBotSession` (`session.rs`) & Pure Sync `SessionController` (`controller.rs`)**: `LiveBotSession` drives WebSocket/REST I/O and action retry orchestration, while `SessionController` isolates reconnect backoff, turn deduplication, terminal showdown profile recording, and street tracking into a deterministic state machine independent of Tokio async I/O.
* **Graceful Shutdown**: On Unix, `play_live` handles `SIGINT` / `SIGTERM` to flush persistent opponent profiles before closing the WebSocket session.
* **Effective Stack Calculation** (`opp_chips: Option<i32>`): Separates unknown opponent stack (`None`, defaults to `my_chips`) from an all-in opponent (`Some(0)`, capping effective stack at `my_chips.min(to_call)`).
* **Live Commit Guards (`commit_guards.rs`)**: Prevents accidental over-commitment or stacking off with postflop air against oversized bets.
* **Non-Escalating Fallbacks (`fallback.rs`)**: If the server rejects an action (e.g., race/rounding), retry candidates strictly attempt non-escalating `check(0)` or `call(to_call)` → `call(0)` first, and only emit `all_in`/`allin` when `my_chips <= to_call`, when `call`/`check` are absent from `legal_actions`, or when the server error explicitly requires all-in.

---

## 3. Model Formats, Checkpoints & Distillation

All binary formats use native little-endian serialization (zero `bincode` dependency):

* **Compact Quantized Runtime Strategy (`.cbin`, `LPCM0002` / `LPCM0001` via `src/sim/holdem/compact/`)**: Stores sorted Structure-of-Arrays `(u64 FNV-1a infoset hash, [u16; 6] quantized probabilities)` (~`20` bytes per infoset, zero heap `String`s) plus embedded `StrategyLookupIndex` tables (~`11 KB`). `LPCM0002` adds 8-byte-aligned payload sections for zero-copy read-only `libc::mmap` loading on Unix (`compact/mmap.rs`), and `DEFAULT_HOLDEM_STRATEGY_CANDIDATES` prioritizes `.cbin` files first at runtime.
* **Native Streaming Blueprint (`.bin`, `LPST0001` / `.json`)**: Streaming `f32` or JSON action probability maps indexed by string infoset key (`src/sim/holdem/strategy.rs`). Compatible directly with `play_live`, `play`, `evaluate`, `distill_model`, and `analyze_model`.
* **Lossless Solver State (`.ckpt`, `LPCK0001` via `src/cfr/checkpoint.rs`)**: Stores `(global_iterations, Vec<(hash, key, regret_sum, strategy_sum)>)` via `--save-raw-ckpt` so DCFR epochs and exact integer-scaled regret sums resume without reset drift.
* **Blueprint Compatibility**: Changing `src/cfr/abstraction/keys.rs`, preflop/postflop bucket numbering, or core sizing rules (`src/game/holdem/actions.rs`, `state.rs`) invalidates pre-trained blueprint models. Changes inside `subgame/`, `opponent_model/`, `fallback/`, or `live/` apply at decision time with **no retraining required**.
* **Docker Distillation & Container Footprint (< 400 MB RAM)**: `train_holdem --compact` or `distill_model --compact --prune-river` emits compact quantized `.cbin` artifacts so containerized `play_live` workers load blueprints via `mmap` with minimal RSS and rely on `SubgameSolver` on later streets.

---

## 4. Complete CLI Reference

### Training Texas Hold'em (`train_holdem`)
```bash
cargo run --release --bin train_holdem -- \
  --iterations 200000000 \
  --threads 16 \
  --log-every 5000000 \
  --extended \
  --save-raw-ckpt \
  --save-path models/holdem_abstract_strategy.bin
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-i, --iterations <N>` | `10000000` | Total MCCFR training iterations. |
| `-t, --threads <N>` | `16` | Number of Rayon worker threads. |
| `-l, --log-every <N>` | `50000` | Progress logging interval. |
| `-s, --save-path <PATH>` | `models/holdem_abstract_strategy.bin` | Output path for strategy binary/JSON. |
| `--checkpoint-every <N>` | `0` | Periodic checkpoint interval (`0` = disabled). |
| `--keep-checkpoints <bool>` | `true` | Retain per-checkpoint snapshot files. |
| `--rich-history <bool>` | `true` | Preserve prior-street betting context in infoset keys. |
| `--pruning <bool>` | `true` | Enable Regret-Based Pruning (RBP). |
| `--dcfr <bool>` | `true` | Enable Pluribus Discounted CFR (DCFR). |
| `--prune-river` | `false` | Drop river nodes on save for low-RAM deployment. |
| `--max-turn-actions <N>` | `0` | Cap retained turn actions on save (`0` = unlimited). |
| `--resume <PATH>` | — | Warm-start from an existing `.bin`/`.json` or `.ckpt` raw state. |
| `--save-raw-ckpt` | `false` | Write lossless `.ckpt` alongside the strategy file. |
| `--stack-bb <N>` | `100` | Starting effective stack depth when `--multi-stack` and `--extended` are false. |
| `--multi-stack` | `false` | Train unified `15 BB` / `30 BB` / `100 BB` blueprint in one file. |
| `--board-texture` | `false` | Include compact 4-state postflop flop texture (`d`/`w`/`p`/`m`). |
| `--short-stacks-only` | `false` | Train only short stacks (`15 BB` / `30 BB`, or `15 / 25 / 45 BB` with `--extended`), keeping `100 BB` frozen. |
| `--extended` | `false` | Enable extended abstraction (`112` postflop buckets, Flop+Turn textures, `15 / 25 / 45 / 100 BB` stack grid, 8M table slots). |
| `--compact` | `false` | Save directly in compact quantized `LPCM0002` `.cbin` format (auto-enabled for `.cbin` output paths). |
| `--dcfr-neg-floor <F>` | `0.0` | Lower bound floor for DCFR negative-regret discount factor (`0.0..=1.0`). |
| `--strategy-delay-frac <F>` | `0.0` | Initial fraction (`0.0..=0.5`) of iterations to skip strategy-sum accumulation. |

### Distillation & Model Inspection (`distill_model`, `analyze_model`)
```bash
# Compress & export blueprint as zero-copy mmap .cbin for < 400 MB RAM Docker containers
cargo run --release --bin distill_model -- \
  models/holdem_abstract_strategy.bin \
  models/holdem_strategy_distilled.cbin \
  --max-turn-actions 3 \
  --max-river-actions 3 \
  --max-pf-len 4 \
  --prune-river \
  --compact

# Inspect .cbin / .bin / .json street counts, pure vs mixed breakdown, and search keys
cargo run --release --bin analyze_model -- \
  models/holdem_abstract_strategy.cbin \
  --pattern "P:AA" \
  --limit 20
```

### Live Bot Client & Docker (`play_live`)
`play_live` is gated behind the optional `live-client` Cargo feature (`default = ["live-client"]`); offline solver and evaluation tools can be compiled without Tokio/Reqwest/WebSocket dependencies via `cargo build --release --no-default-features`.

```bash
cargo run --release --bin play_live -- \
  --url http://localhost:8090 \
  --room 4XMSSW \
  --name Rust_CFR_Bot \
  --strategy models/holdem_abstract_strategy.cbin \
  --subgame-search true
```
*(When `--strategy` uses the default `models/holdem_abstract_strategy.bin` and that file is absent, `play_live` searches `DEFAULT_HOLDEM_STRATEGY_CANDIDATES`: `.cbin` → distilled `.cbin` → `.bin` → distilled `.bin` → `holdem_abstract_strategy.json` → `holdem_strategy.json`.)*

Additional `play_live` options: `--guard-config <PATH>` (JSON overrides for `GuardTuning`), `--log-level <LEVEL>` (`trace`, `debug`, `info`, `warn`, `error`; default `info`), and `--log-json` (`false`; single-line structured JSON logs).

```bash
# Auto-spawn image for the lil-poker web server
docker build -t lil-poker-mccfr .

# Standalone container
docker run --rm lil-poker-mccfr \
  --url http://host.docker.internal:8090 \
  --room 4XMSSW \
  --name Rust_CFR_Bot \
  --subgame-search
```

### Offline Play & Simulation (`play`)
```bash
# Simulate 100 hands vs built-in archetypes (random, tag, calling_station, maniac, rock, self)
cargo run --release --bin play -- --game holdem --hands 100 --opponent random --subgame-search

# Watch mode with step delay (ms)
cargo run --release --bin play -- --game holdem --mode watch --hands 10 --delay 500 --subgame-search
```
At session end, `play` outputs a HUD summary with net chip profit, win rate (`bb/100` & `mbb/hand`), and inferred opponent style.

### Evaluation, Diagnostics & Guard Tuning (`evaluate`)
```bash
# Duplicate HU vs archetype with subgame search
cargo run --release --bin evaluate -- \
  --game holdem --hands 5000 --opponent tag --duplicate true --subgame

# Sweep across 15 BB / 30 BB / 100 BB or rising tournament blinds
cargo run --release --bin evaluate -- --game holdem --hands 1000 --stack-sweep --subgame
cargo run --release --bin evaluate -- --game holdem --hands 1000 --blind-schedule --level-hands 20 --subgame

# 8-archetype Gauntlet, round-robin Duplicate Elo, or 6-max multiway table evaluation
cargo run --release --bin evaluate -- --game holdem --hands 1000 --opponent gauntlet --subgame
cargo run --release --bin evaluate -- --game holdem --hands 1000 --opponent elo --elo-dir models --subgame
cargo run --release --bin evaluate -- --game holdem --hands 1000 --opponent 6max --subgame

# Flop SRP, Flop 3-Bet, Turn 2-Street & River SubgameSolver convergence/root-regret diagnostics
cargo run --release --bin evaluate -- --game holdem --subgame-diag

# Offline live-match .log replay & action-diff inspection
cargo run --release --bin evaluate -- --game holdem --replay <LOG_OR_DIR> --subgame

# Coordinate-ascent optimization over GuardTuning thresholds
cargo run --release --bin evaluate -- \
  --game holdem --hands 500 --tune-guards --tune-rounds 2 --tune-output /tmp/guard_tuning.json

# A/B head-to-head match between two strategies (with deterministic seed)
cargo run --release --bin evaluate -- \
  --game holdem \
  --strategy models/holdem_abstract_strategy.bin \
  --opp-strategy models/holdem_strategy_distilled.bin \
  --hands 5000 --duplicate true --seed 2026

# Exact Leduc NashConv / Best Response analysis
cargo run --release --bin evaluate -- --game leduc --strategy models/leduc_strategy.json --hands 500000
```
Additional `evaluate` options: `--exploit-factor` (default `0.70`), `--stack-bb` (default `100`), `--disable-guard <CODES>` (comma-separated guard ablation), `--guard-config <PATH>`, `--opponent ablate`, `--elo-dir <DIR>`, `--elo-models <PATHS>`, `--subgame-diag`, `--subgame-iters <N>` (default `5000`), `--subgame-flop-bb <N>` (default `8`), `--replay <PATH>`, `--tune-guards`, `--tune-rounds <N>` (default `2`), `--tune-output <PATH>`, and `-v, --verbose`.

### Leduc Hold'em Training (`train`, `train_vanilla`)
```bash
# Parallel Leduc MCCFR
cargo run --release --bin train -- --iterations 200000 --threads 8 --save-path models/leduc_strategy.json

# Exact full-tree Vanilla CFR+
cargo run --release --bin train_vanilla -- --iterations 5000 --save-path models/leduc_vanilla.json
```

### Hot-Path Microbenchmarks (`hot_paths`)
```bash
# Measure evaluate_7cards, abstraction buckets, InfosetNode, CompactStrategy lookup & River CFR+
cargo bench --bench hot_paths
```

---

## 5. Integration Test Suites

All tests live cleanly under `tests/` (`0` inline `#[cfg(test)]` blocks in `src/`). Run `cargo test --all-targets` to execute all **181** deterministic integration tests across 9 suites:

| Test Suite | Coverage |
| :--- | :--- |
| `tests/test_abstraction.rs` | Board texture codes, rich multi-street infoset keys & hashing |
| `tests/test_cfr.rs` | CFR+ regret clamping, DCFR discounting, delayed strategy averaging, `FlatInfosetTable` concurrency, `TrainState` & `.ckpt` roundtrip |
| `tests/test_eval.rs` | 7-card evaluator tiebreakers, L1 LUT randomized parity, 88 base & 112 extended postflop buckets |
| `tests/test_fallback.rs` | Preflop/postflop GTO heuristics, `StrategyLookupIndex`, 3-/4-tier stack fallback & interpolation |
| `tests/test_game.rs` | Hold'em state transitions, geometric sizing, duplicate dealing, `overbet_aggro` archetype |
| `tests/test_live.rs` | Live protocol translation, HU/6-max snapshots, `SessionController` FSM, continuous bet-blend & non-escalating fallbacks |
| `tests/test_opponent.rs` | Metrics/Wilson bounds, style classification, sizing/station & preflop/postflop/subgame guards, `GuardTuning` |
| `tests/test_properties.rs` | Seeded property & behavioral invariants: suit-isomorphism of `evaluate_7cards`/`postflop_equity_bucket`, simplex conservation, `.cbin` quantization & lookup invariance, domain types |
| `tests/test_subgame.rs` | Bayesian opponent/hero reach ranges, exact vectorized Flop/Turn/River CFR+, cross-street carryover, `4×4` continuation leaves, adaptive budgeting, multi-threaded solver, `SubgameSpot` root-regret diagnostics |
