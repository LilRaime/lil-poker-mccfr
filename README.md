# lil-poker-mccfr 🃏

A parallel poker solver, real-time depth-limited subgame resolver, and exploitative live bot client written in Rust (Edition 2024). Supports 52-card Texas Hold'em (Heads-Up and 6-max) and Leduc Hold'em using External Sampling MCCFR with Pluribus Discounted CFR (DCFR).

## Key Features

- **Parallel MCCFR with DCFR & Regret-Based Pruning** — Lock-free Structure-of-Arrays regret/strategy tables, thread-local preflop delta batching (`PreflopBatchBuffer`), incremental FNV-1a traversal state, L3-resident preflop slot caching, epoch-based Pluribus DCFR discounting with configurable `--dcfr-neg-floor` and `--strategy-delay-frac`, RBP pruning, and zero-copy `mmap` `.cbin` (`LPCM0002`) runtime exports.
- **$O(1)$ Bitwise 7-Card Evaluator & Compile-Time LUTs** — Zero-allocation vertical bitboard hand evaluation, SWAR suit detection, hardware `leading_zeros()` kickers, and L1 rank-mask lookup tables for straights, draws, and board textures.
- **Real-Time Subgame Search & Safe Resolving** — Exact deterministic vectorized River CFR+ solver (`<= 16` score-quantile buckets with Hero's exact hand preserved in slot `0`), depth-limited Turn and SRP Flop ($\ge 8\text{ BB}$) subgame solver with Bayesian `OpponentReachDistribution`, cross-street reach carryover, street-profile node locking, Pluribus-style `4×4` continuation leaves, dynamic iteration budgeting, GTO fallback blending, and continuous pseudo-harmonic action interpolation.
- **Extended Texture & Tournament Multi-Stack Abstraction** — 169 canonical preflop buckets (`0..=168`) and 88 base / 112 extended blocker- & potential-aware postflop buckets (`0..=111`) with 4-state flop & 3-state turn textures, single-file multi-stack training (`15 / 25 / 45 / 100 BB` or `15 / 30 / 100 BB`), and smooth stack-anchor interpolation.
- **Opponent Modeling, Guard Tuning & Priority Guard Pipeline** — Tracks VPIP, PFR, 3-bet, c-bet, barrel, and showdown tells with Wilson intervals to drive style classification, short-stack Nash push/fold, exploitative sizing, and multi-tier safety guards with externalizable JSON `GuardTuning` (`--guard-config`) and automated coordinate-ascent optimization (`--tune-guards`).
- **Live Server Client, Benchmarks & Exact Leduc Testbed** — Async WebSocket/REST client (`play_live`, gated behind the optional `live-client` Cargo feature) for [lil-poker](https://github.com/LilRaime/lil-poker) HU/6-max rooms with structured `tracing` logs (`--log-level`, `--log-json`), graceful shutdown, execution commit guards, and non-escalating rejected-action fallbacks, plus 8-archetype Gauntlet, round-robin Elo, `--subgame-diag` diagnostics, `hot_paths` microbenchmarks, and exact Leduc Vanilla CFR+/NashConv analysis.

## Documentation

- **[Algorithms & Engine Internals](docs/algorithms.md)** — MCCFR/DCFR/RBP math, lock-free training layout, PGO build recipe, $O(1)$ bitwise evaluator & L1 LUTs, card abstraction, subgame resolving, and action translation.
- **[Architecture, Live Pipeline & CLI Reference](docs/architecture.md)** — Subsystem overview, live decision & priority guard flow, model formats/distillation, Docker support, and complete CLI flags across all binaries.

## Quick Start

### Build & Run Tests

```bash
cargo build --release
cargo test --all-targets

# Optional offline solver/CLI build without live WebSocket/HTTP dependencies
cargo build --release --no-default-features

# Zero-dependency hot-path microbenchmarks
cargo bench --bench hot_paths
```

Runs **172** integration tests across 9 suites covering CFR+/DCFR, `TrainState` & LUT parity, 88/112-bucket abstraction, exact River CFR+ & depth-limited subgame solving, `.cbin` compact format, invariant/property checks (`test_properties`), live protocol & fallback guards, and opponent modeling.

### Train a Hold'em Blueprint

```bash
cargo run --release --bin train_holdem -- \
  --iterations 200000000 \
  --threads 16 \
  --log-every 5000000 \
  --extended \
  --compact \
  --save-raw-ckpt \
  --save-path models/holdem_abstract_strategy.cbin
```

See [Architecture & CLI Reference](docs/architecture.md) for all `train_holdem`, `analyze_model`, and Leduc training flags, and [Algorithms & Engine Internals](docs/algorithms.md) for optional local PGO builds.

### Connect to a Live Server (`play_live` & Docker)

```bash
cargo run --release --bin play_live -- \
  --url http://localhost:8090 \
  --room 4XMSSW \
  --name Rust_CFR_Bot \
  --subgame-search
```

Or run via Docker:

```bash
docker build -t lil-poker-mccfr .
docker run --rm lil-poker-mccfr --url http://host.docker.internal:8090 --room 4XMSSW --name Rust_CFR_Bot --subgame-search
```

### Evaluate, Tune & Distill Models

```bash
# Duplicate Hold'em Gauntlet benchmark with real-time subgame solving
cargo run --release --bin evaluate -- \
  --game holdem \
  --hands 1000 \
  --opponent gauntlet \
  --subgame

# Turn/River SubgameSolver convergence & root-regret diagnostics
cargo run --release --bin evaluate -- --game holdem --subgame-diag

# Distill & export blueprint model as zero-copy mmap .cbin (< 400 MB RAM containers)
cargo run --release --bin distill_model -- \
  models/holdem_abstract_strategy.bin \
  models/holdem_strategy_distilled.cbin \
  --max-turn-actions 3 \
  --max-river-actions 3 \
  --max-pf-len 4 \
  --prune-river \
  --compact
```

## License

This project is licensed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)**.
