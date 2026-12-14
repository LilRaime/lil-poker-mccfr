/*! Opponent Archetype Heuristics and Action Sampling */
use std::fmt;
use std::str::FromStr;

use crate::{
    cfr::{
        StrategySource,
        abstraction::{
            BUCKET_STRONG_DRAW_MIN, BUCKET_TOP_PAIR_MIN, BUCKET_TWO_PAIR_MIN, BUCKET_WEAK_PAIR_MIN,
            detect_draws, postflop_equity_bucket, preflop_bucket, preflop_strength_tier,
        },
        fallback::{
            FallbackRequest, get_holdem_fallback_strategy,
            lookup_strategy_hierarchical_owned_with_stack,
        },
    },
    game::{
        config::{
            BIG_BLIND, HOLDEM_NUM_ACTIONS, NUM_ROUNDS, ROUND_FLOP, ROUND_PREFLOP, ROUND_TURN,
        },
        holdem::{
            ALL_IN, CALL_CHECK, FOLD as H_FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET,
            RAISE_POT, RAISE_THIRD_POT, RoundHistory, TexasHoldemGame,
        },
    },
};
use rand::RngExt;
use rand::rngs::SmallRng;

pub fn pick_preferred_action(legal: &[u8], preferred: &[u8], rng: &mut SmallRng) -> u8 {
    if legal.is_empty() {
        return CALL_CHECK;
    }
    let mut available = [0u8; HOLDEM_NUM_ACTIONS];
    let mut n_avail = 0usize;
    for &act in preferred {
        if legal.contains(&act) && n_avail < HOLDEM_NUM_ACTIONS {
            available[n_avail] = act;
            n_avail += 1;
        }
    }
    if n_avail > 0 {
        available[rng.random_range(0..n_avail)]
    } else {
        legal[rng.random_range(0..legal.len())]
    }
}

pub fn sample_from_probs(probs: &[f64], legal: &[u8], rng: &mut SmallRng) -> u8 {
    if legal.is_empty() {
        return CALL_CHECK;
    }
    let mut raw = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut sum = 0.0f64;
    let n = legal.len().min(HOLDEM_NUM_ACTIONS);
    for (i, &a) in legal.iter().take(n).enumerate() {
        let p = probs.get(a as usize).copied().unwrap_or(0.0).max(0.0);
        raw[i] = p;
        sum += p;
    }
    if sum > 1e-12 {
        let r: f64 = rng.random();
        let inv = 1.0 / sum;
        let mut cum = 0.0;
        for (i, &p) in raw[..n].iter().enumerate() {
            cum += p * inv;
            if r < cum {
                return legal[i];
            }
        }
        legal[n - 1]
    } else {
        legal[rng.random_range(0..legal.len())]
    }
}

/** Typed simulated opponent archetype shared across engine, benchmarks, and CLIs */
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, clap::ValueEnum)]
pub enum OpponentArchetype {
    #[default]
    #[value(name = "tag", alias = "tight_aggressive")]
    Tag = 0,
    #[value(name = "calling_station", aliases = ["station", "fish", "loose_passive"])]
    CallingStation = 1,
    #[value(name = "maniac", aliases = ["lag", "loose_aggressive"])]
    Maniac = 2,
    #[value(name = "rock", aliases = ["nit", "tight_passive"])]
    Rock = 3,
    #[value(name = "shove_bot", aliases = ["push_bot", "allin_bot"])]
    ShoveBot = 4,
    #[value(name = "trapper", alias = "check_raiser")]
    Trapper = 5,
    #[value(name = "overbet_aggro", aliases = ["overbet", "aggro_ob"])]
    OverbetAggro = 6,
    #[value(name = "self", alias = "model")]
    SelfPlay = 7,
    #[value(name = "random")]
    Random = 8,
}

impl OpponentArchetype {
    pub const GAUNTLET_ROSTER: [Self; 8] = [
        Self::Tag,
        Self::CallingStation,
        Self::Maniac,
        Self::ShoveBot,
        Self::Trapper,
        Self::Rock,
        Self::OverbetAggro,
        Self::SelfPlay,
    ];

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tag => "tag",
            Self::CallingStation => "calling_station",
            Self::Maniac => "maniac",
            Self::Rock => "rock",
            Self::ShoveBot => "shove_bot",
            Self::Trapper => "trapper",
            Self::OverbetAggro => "overbet_aggro",
            Self::SelfPlay => "self",
            Self::Random => "random",
        }
    }

    #[inline]
    pub const fn banner_name(self) -> &'static str {
        match self {
            Self::Tag => "TAG",
            Self::CallingStation => "CALLING_STATION",
            Self::Maniac => "MANIAC",
            Self::Rock => "ROCK",
            Self::ShoveBot => "SHOVE_BOT",
            Self::Trapper => "TRAPPER",
            Self::OverbetAggro => "OVERBET_AGGRO",
            Self::SelfPlay => "SELF",
            Self::Random => "RANDOM",
        }
    }

    #[inline]
    pub const fn is_self_play(self) -> bool {
        matches!(self, Self::SelfPlay)
    }
}

impl fmt::Display for OpponentArchetype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OpponentArchetype {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tag" | "tight_aggressive" => Ok(Self::Tag),
            "calling_station" | "station" | "fish" | "loose_passive" => Ok(Self::CallingStation),
            "maniac" | "lag" | "loose_aggressive" => Ok(Self::Maniac),
            "rock" | "nit" | "tight_passive" => Ok(Self::Rock),
            "shove_bot" | "push_bot" | "allin_bot" => Ok(Self::ShoveBot),
            "trapper" | "check_raiser" => Ok(Self::Trapper),
            "overbet_aggro" | "overbet" | "aggro_ob" => Ok(Self::OverbetAggro),
            "self" | "model" => Ok(Self::SelfPlay),
            "random" => Ok(Self::Random),
            other => Err(format!("Unknown opponent archetype: '{other}'")),
        }
    }
}

/** Street-level decision state shared by HU and 6-max simulated opponent archetypes. */
pub struct OppSpot<'a> {
    pub round: u8,
    pub hole: &'a [crate::game::holdem::Card; 2],
    pub board: &'a [crate::game::holdem::Card],
    pub legal: &'a [u8],
    pub to_call: i32,
    pub pot: i32,
}

/** Sample a simulated opponent action from street-level state without full game history. */
pub fn sample_archetype_action(
    opp_archetype: OpponentArchetype,
    spot: &OppSpot<'_>,
    rng: &mut SmallRng,
) -> u8 {
    if spot.legal.is_empty() {
        return CALL_CHECK;
    }
    match opp_archetype {
        OpponentArchetype::Tag => sample_tag_action(spot, rng),
        OpponentArchetype::CallingStation => sample_station_action(spot, rng),
        OpponentArchetype::Maniac => sample_maniac_action(spot, rng),
        OpponentArchetype::Rock => sample_nit_action(spot, rng),
        OpponentArchetype::ShoveBot => sample_shove_bot_action(spot, rng),
        OpponentArchetype::Trapper => sample_trapper_action(spot, rng),
        OpponentArchetype::OverbetAggro => sample_overbet_aggro_action(spot, rng),
        OpponentArchetype::SelfPlay => {
            let probs = get_holdem_fallback_strategy(&FallbackRequest {
                hole: *spot.hole,
                board: spot.board,
                round: spot.round,
                to_call: spot.to_call,
                pot: spot.pot,
                legal: spot.legal,
                ..Default::default()
            });
            sample_from_probs(&probs, spot.legal, rng)
        }
        OpponentArchetype::Random => spot.legal[rng.random_range(0..spot.legal.len())],
    }
}

/** Sample an action according to opponent archetype */
pub fn sample_opponent_action(
    opp_archetype: OpponentArchetype,
    opp_strategy: Option<&dyn StrategySource>,
    game: &TexasHoldemGame,
    opp_player: usize,
    rng: &mut SmallRng,
) -> u8 {
    let legal = game.legal_actions();
    if legal.is_empty() {
        return CALL_CHECK;
    }
    let spot = OppSpot {
        round: game.round,
        hole: &game.hole[opp_player],
        board: &game.board,
        legal: &legal,
        to_call: (game.contributions[1 - opp_player] - game.contributions[opp_player]).max(0),
        pot: game.contributions[0] + game.contributions[1],
    };
    if matches!(opp_archetype, OpponentArchetype::SelfPlay) {
        return sample_model_action(&spot, game.stack_size, &game.history, opp_strategy, rng);
    }
    sample_archetype_action(opp_archetype, &spot, rng)
}

fn sample_tag_action(c: &OppSpot<'_>, rng: &mut SmallRng) -> u8 {
    if c.round == ROUND_PREFLOP {
        let (idx, _) = preflop_bucket(c.hole[0], c.hole[1]);
        let tier = preflop_strength_tier(idx);
        if tier <= 2 {
            pick_preferred_action(
                c.legal,
                &[RAISE_HALF_POT, RAISE_THIRD_POT, RAISE_MIN, CALL_CHECK],
                rng,
            )
        } else if tier == 3 {
            if c.to_call == 0 {
                pick_preferred_action(c.legal, &[RAISE_THIRD_POT, RAISE_MIN, CALL_CHECK], rng)
            } else if c.to_call <= BIG_BLIND * 2 {
                pick_preferred_action(c.legal, &[CALL_CHECK, RAISE_MIN], rng)
            } else {
                pick_preferred_action(c.legal, &[CALL_CHECK, H_FOLD], rng)
            }
        } else if tier == 4 {
            if c.to_call == 0 {
                CALL_CHECK
            } else if c.to_call <= BIG_BLIND {
                pick_preferred_action(c.legal, &[CALL_CHECK, H_FOLD], rng)
            } else {
                H_FOLD
            }
        } else if c.to_call == 0 {
            CALL_CHECK
        } else {
            H_FOLD
        }
    } else {
        let bucket = postflop_equity_bucket(c.hole, c.board);
        let (has_fd, has_sd) = detect_draws(c.hole, c.board);
        if bucket >= 38 {
            if rng.random_bool(0.75) {
                pick_preferred_action(
                    c.legal,
                    &[RAISE_HALF_POT, RAISE_THIRD_POT, RAISE_MIN, CALL_CHECK],
                    rng,
                )
            } else {
                CALL_CHECK
            }
        } else if bucket >= 30 || has_fd || has_sd {
            if c.to_call == 0 {
                if (has_fd || has_sd) && rng.random_bool(0.25) {
                    pick_preferred_action(c.legal, &[RAISE_THIRD_POT, RAISE_MIN, CALL_CHECK], rng)
                } else {
                    CALL_CHECK
                }
            } else if c.to_call <= BIG_BLIND * 3 {
                CALL_CHECK
            } else if rng.random_bool(0.60) {
                H_FOLD
            } else {
                CALL_CHECK
            }
        } else if c.to_call == 0 {
            CALL_CHECK
        } else if rng.random_bool(0.10) && c.legal.contains(&RAISE_HALF_POT) {
            RAISE_HALF_POT
        } else {
            H_FOLD
        }
    }
}

fn sample_station_action(c: &OppSpot<'_>, rng: &mut SmallRng) -> u8 {
    if c.to_call == 0 {
        if rng.random_bool(0.08) && c.legal.contains(&RAISE_MIN) {
            RAISE_MIN
        } else {
            CALL_CHECK
        }
    } else if c.round == ROUND_PREFLOP {
        let (idx, _) = preflop_bucket(c.hole[0], c.hole[1]);
        let tier = preflop_strength_tier(idx);
        if (c.to_call > BIG_BLIND * 8 && tier >= 7 && rng.random_bool(0.85))
            || (c.to_call > BIG_BLIND * 3 && tier == 8 && rng.random_bool(0.75))
        {
            H_FOLD
        } else {
            CALL_CHECK
        }
    } else {
        let bucket = postflop_equity_bucket(c.hole, c.board);
        if (c.to_call > BIG_BLIND && bucket < BUCKET_STRONG_DRAW_MIN && rng.random_bool(0.35))
            || (c.to_call > BIG_BLIND * 3 && bucket < 30 && rng.random_bool(0.60))
        {
            H_FOLD
        } else {
            CALL_CHECK
        }
    }
}

fn sample_maniac_action(c: &OppSpot<'_>, rng: &mut SmallRng) -> u8 {
    let r: f64 = rng.random();
    if c.to_call == 0 {
        if r < 0.20 && c.legal.contains(&RAISE_OVERBET) {
            RAISE_OVERBET
        } else if r < 0.35 && c.legal.contains(&RAISE_POT) {
            RAISE_POT
        } else if r < 0.50 && c.legal.contains(&RAISE_HALF_POT) {
            RAISE_HALF_POT
        } else if r < 0.72 && c.legal.contains(&RAISE_THIRD_POT) {
            RAISE_THIRD_POT
        } else if r < 0.85 && c.legal.contains(&RAISE_MIN) {
            RAISE_MIN
        } else {
            CALL_CHECK
        }
    } else if r < 0.25 && c.legal.contains(&RAISE_POT) {
        RAISE_POT
    } else if r < 0.35 && c.legal.contains(&RAISE_HALF_POT) {
        RAISE_HALF_POT
    } else if r < 0.50 && c.legal.contains(&ALL_IN) {
        ALL_IN
    } else if r < 0.85 {
        CALL_CHECK
    } else {
        H_FOLD
    }
}

fn sample_nit_action(c: &OppSpot<'_>, rng: &mut SmallRng) -> u8 {
    if c.round == ROUND_PREFLOP {
        let (idx, _) = preflop_bucket(c.hole[0], c.hole[1]);
        let tier = preflop_strength_tier(idx);
        if tier == 1 {
            pick_preferred_action(c.legal, &[RAISE_MIN, RAISE_THIRD_POT, CALL_CHECK], rng)
        } else if (tier == 2 && c.to_call <= BIG_BLIND) || c.to_call == 0 {
            CALL_CHECK
        } else {
            H_FOLD
        }
    } else {
        let bucket = postflop_equity_bucket(c.hole, c.board);
        if bucket >= 46 {
            pick_preferred_action(c.legal, &[RAISE_HALF_POT, RAISE_THIRD_POT, CALL_CHECK], rng)
        } else if (bucket >= 36 && c.to_call <= BIG_BLIND * 2) || c.to_call == 0 {
            CALL_CHECK
        } else {
            H_FOLD
        }
    }
}

fn sample_shove_bot_action(c: &OppSpot<'_>, rng: &mut SmallRng) -> u8 {
    if c.round == ROUND_PREFLOP {
        let (idx, _) = preflop_bucket(c.hole[0], c.hole[1]);
        let tier = preflop_strength_tier(idx);
        if tier <= 5 || rng.random_bool(0.35) {
            pick_preferred_action(c.legal, &[ALL_IN, RAISE_HALF_POT, RAISE_MIN], rng)
        } else if c.to_call == 0 {
            CALL_CHECK
        } else {
            H_FOLD
        }
    } else {
        let bucket = postflop_equity_bucket(c.hole, c.board);
        let (has_fd, has_sd) = detect_draws(c.hole, c.board);
        if bucket >= BUCKET_WEAK_PAIR_MIN || has_fd || has_sd || rng.random_bool(0.25) {
            pick_preferred_action(c.legal, &[ALL_IN, RAISE_HALF_POT, RAISE_MIN], rng)
        } else if c.to_call == 0 {
            CALL_CHECK
        } else {
            H_FOLD
        }
    }
}

fn sample_trapper_action(c: &OppSpot<'_>, rng: &mut SmallRng) -> u8 {
    if c.round == ROUND_PREFLOP {
        let (idx, _) = preflop_bucket(c.hole[0], c.hole[1]);
        let tier = preflop_strength_tier(idx);
        if tier <= 3 {
            if c.to_call == 0 {
                CALL_CHECK
            } else {
                pick_preferred_action(c.legal, &[CALL_CHECK, RAISE_MIN], rng)
            }
        } else if (tier <= 5 && c.to_call <= BIG_BLIND * 2) || c.to_call == 0 {
            CALL_CHECK
        } else {
            H_FOLD
        }
    } else {
        let bucket = postflop_equity_bucket(c.hole, c.board);
        let (has_fd, has_sd) = detect_draws(c.hole, c.board);
        if c.to_call == 0 {
            if c.round >= ROUND_TURN
                && (bucket >= BUCKET_TOP_PAIR_MIN || (bucket < 20 && rng.random_bool(0.30)))
            {
                pick_preferred_action(c.legal, &[RAISE_HALF_POT, ALL_IN, RAISE_THIRD_POT], rng)
            } else {
                CALL_CHECK
            }
        } else if bucket >= 36 || has_fd || has_sd || rng.random_bool(0.20) {
            pick_preferred_action(c.legal, &[RAISE_HALF_POT, ALL_IN, CALL_CHECK], rng)
        } else if bucket >= BUCKET_WEAK_PAIR_MIN && c.to_call <= BIG_BLIND * 3 {
            CALL_CHECK
        } else {
            H_FOLD
        }
    }
}

fn sample_overbet_aggro_action(c: &OppSpot<'_>, rng: &mut SmallRng) -> u8 {
    if c.round == ROUND_PREFLOP {
        let (idx, _) = preflop_bucket(c.hole[0], c.hole[1]);
        let tier = preflop_strength_tier(idx);
        if c.to_call <= BIG_BLIND {
            if tier <= 6 || (tier == 7 && rng.random_bool(0.40)) {
                pick_preferred_action(c.legal, &[RAISE_MIN, RAISE_THIRD_POT, CALL_CHECK], rng)
            } else if c.to_call == 0 {
                CALL_CHECK
            } else {
                H_FOLD
            }
        } else if tier <= 3 || ((5..=6).contains(&tier) && rng.random_bool(0.30)) {
            pick_preferred_action(
                c.legal,
                &[RAISE_HALF_POT, RAISE_THIRD_POT, ALL_IN, CALL_CHECK],
                rng,
            )
        } else if tier <= 5 && c.to_call <= BIG_BLIND * 10 {
            CALL_CHECK
        } else {
            H_FOLD
        }
    } else {
        let bucket = postflop_equity_bucket(c.hole, c.board);
        let (has_fd, has_sd) = detect_draws(c.hole, c.board);
        if c.to_call == 0 {
            if c.round == ROUND_FLOP {
                if rng.random_bool(0.75) && c.legal.contains(&RAISE_POT) {
                    RAISE_POT
                } else {
                    pick_preferred_action(
                        c.legal,
                        &[RAISE_HALF_POT, RAISE_THIRD_POT, RAISE_POT, CALL_CHECK],
                        rng,
                    )
                }
            } else if bucket >= BUCKET_TOP_PAIR_MIN || (c.round == ROUND_TURN && (has_fd || has_sd))
            {
                pick_preferred_action(
                    c.legal,
                    &[RAISE_OVERBET, RAISE_POT, RAISE_HALF_POT, ALL_IN, CALL_CHECK],
                    rng,
                )
            } else if rng.random_bool(0.38) {
                pick_preferred_action(
                    c.legal,
                    &[
                        RAISE_OVERBET,
                        RAISE_POT,
                        RAISE_HALF_POT,
                        RAISE_THIRD_POT,
                        CALL_CHECK,
                    ],
                    rng,
                )
            } else if c.round > ROUND_TURN && rng.random_bool(0.35) {
                pick_preferred_action(c.legal, &[RAISE_MIN, RAISE_THIRD_POT, CALL_CHECK], rng)
            } else {
                CALL_CHECK
            }
        } else if bucket >= BUCKET_TWO_PAIR_MIN
            || ((bucket >= BUCKET_TOP_PAIR_MIN || has_fd || has_sd) && c.round == ROUND_FLOP)
            || (c.round == ROUND_FLOP && rng.random_bool(0.30))
            || (c.round > ROUND_FLOP && rng.random_bool(0.20) && bucket < BUCKET_WEAK_PAIR_MIN)
        {
            pick_preferred_action(
                c.legal,
                &[RAISE_OVERBET, RAISE_POT, RAISE_HALF_POT, ALL_IN, CALL_CHECK],
                rng,
            )
        } else if bucket >= BUCKET_TOP_PAIR_MIN
            || ((bucket >= BUCKET_WEAK_PAIR_MIN || has_fd || has_sd)
                && c.to_call <= (c.pot / 2).max(BIG_BLIND * 3))
        {
            CALL_CHECK
        } else {
            H_FOLD
        }
    }
}

fn sample_model_action(
    c: &OppSpot<'_>,
    stack_size: i32,
    history: &[RoundHistory; NUM_ROUNDS],
    opp_strategy: Option<&dyn StrategySource>,
    rng: &mut SmallRng,
) -> u8 {
    if let Some(strat) = opp_strategy {
        let eff_stack_bb = (stack_size / BIG_BLIND.max(1)).max(1);
        if let Some(probs) = lookup_strategy_hierarchical_owned_with_stack(
            |k| strat.lookup_key(k),
            c.hole,
            c.board,
            c.round,
            history,
            eff_stack_bb,
        ) {
            return sample_from_probs(&probs, c.legal, rng);
        }
    }
    let probs = get_holdem_fallback_strategy(&FallbackRequest {
        hole: *c.hole,
        board: c.board,
        round: c.round,
        to_call: c.to_call,
        pot: c.pot,
        legal: c.legal,
        ..Default::default()
    });
    sample_from_probs(&probs, c.legal, rng)
}
