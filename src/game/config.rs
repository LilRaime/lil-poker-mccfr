/*!
 * Texas Hold'em Game Configuration
 * Change values here to retune the bot for any game size
 *
 * All chip values are in integer chips (not big-blind units).
 * After changing these, you must retrain the blueprint model.
 */

/* ── Stack & Blind Structure ──────────────────────────────── */

pub const STACK_SIZE: i32 = 10_000;
pub const SMALL_BLIND: i32 = 50;
pub const BIG_BLIND: i32 = 100;
pub const BIG_BLIND_F64: f64 = BIG_BLIND as f64;

/* ── Game Architecture & Dimensions ─────────────────────── */

pub const NUM_PLAYERS: usize = 2;
pub const NUM_ROUNDS: usize = 4;
pub const NUM_CARDS_DECK: usize = 52;
pub const NUM_HOLE_CARDS: usize = 2;
pub const NUM_COMMUNITY_CARDS: usize = 5;
pub const NUM_SUITS: usize = 4;
pub const NUM_RANKS: usize = 13;
pub const MAX_ROUND_ACTIONS: usize = 12;

/** Number of base postflop equity abstraction buckets (`0..=87`). */
pub const NUM_EQUITY_BUCKETS: usize = 88;

/** Extended number of postflop buckets (`0..=111`, blocker/potential-aware abstraction). */
pub const NUM_EXTENDED_EQUITY_BUCKETS: usize = 112;

/** Number of K-Means + EMD postflop clusters per street (`0..=199`). */
pub const NUM_EMD_BUCKETS: usize = 200;

/** Number of canonical preflop starting hand combinations (`13` pairs + `78` suited + `78` offsuited). */
pub const NUM_PREFLOP_BUCKETS: usize = 169;

/* ── Hold'em Street / Round Indices ──────────────────────── */

pub const ROUND_PREFLOP: u8 = 1;
pub const ROUND_FLOP: u8 = 2;
pub const ROUND_TURN: u8 = 3;
pub const ROUND_RIVER: u8 = 4;

/* ── Action Constants ─────────────────────────────────────── */

pub const FOLD: u8 = 0;
pub const CALL_CHECK: u8 = 1;
pub const RAISE_MIN: u8 = 2;
pub const RAISE_THIRD_POT: u8 = 3;
pub const RAISE_HALF_POT: u8 = 4;
pub const RAISE_POT: u8 = 5;
pub const RAISE_OVERBET: u8 = 6;
pub const ALL_IN: u8 = 7;
pub const HOLDEM_NUM_ACTIONS: usize = 8;

/* ── Solver & Runtime Defaults ───────────────────────────── */

pub const DEFAULT_SUBGAME_ITERATIONS: usize = 5000;

/* ── Raise Sizing & Preflop Open Targets ──────────────────── */

pub const RAISE_MIN_AMT: i32 = BIG_BLIND;
pub const PREFLOP_OPEN_MIN_TOTAL: i32 = BIG_BLIND * 9 / 4;
pub const PREFLOP_OPEN_THIRD_TOTAL: i32 = BIG_BLIND * 3;
pub const PREFLOP_OPEN_HALF_TOTAL: i32 = BIG_BLIND * 7 / 2;
pub const RAISE_THIRD_POT_FLOOR: i32 = BIG_BLIND * 2;
pub const RAISE_HALF_POT_FLOOR_DRY: i32 = BIG_BLIND * 2;
pub const RAISE_HALF_POT_FLOOR_WET: i32 = BIG_BLIND * 5 / 2;
pub const RAISE_HALF_POT_FLOOR_TURN: i32 = BIG_BLIND * 3;
pub const RAISE_HALF_POT_FLOOR_RIVER: i32 = BIG_BLIND * 3;

/* ── Betting Round Limits ─────────────────────────────────── */

pub const MAX_RAISES_PER_ROUND: u8 = 3;

/* ── Subgame Solver Thresholds ────────────────────────────── */

pub const SUBGAME_POT_LG: i32 = STACK_SIZE * 8 / 10; /* 80% of stack */
pub const SUBGAME_POT_MD: i32 = STACK_SIZE * 4 / 10; /* 40% of stack */
pub const SUBGAME_POT_SM: i32 = STACK_SIZE * 2 / 10; /* 20% of stack */
pub const SUBGAME_POT_XS: i32 = BIG_BLIND * 6; /* 6 BB (small pot) */

/** `to_call` amount above which subgame solver gets extra budget (≈ 10× BB). */
pub const SUBGAME_BET_PRESSURE: i32 = BIG_BLIND * 10;

pub use crate::game::domain::{BigBlinds, Chips, HoldemAction, LeducRound, Street};

/** Pot threshold in Big Blinds to activate flop subgame search (`>= 4 BB` captures SRP flops). */
pub const SUBGAME_FLOP_TRIGGER_BB: i32 = 4;

/** Pot threshold to activate flop subgame search (`4× BB`, aligned with live play). */
pub const SUBGAME_FLOP_TRIGGER_POT: i32 = BIG_BLIND * SUBGAME_FLOP_TRIGGER_BB;

/* ── Opponent Model & Live Guard Multipliers ──────────────── */

/** Heavy bet / all-in guard threshold multiplier in Big Blinds (35× BB). */
pub const ALLIN_GUARD_BB_MULT: i32 = 35;
