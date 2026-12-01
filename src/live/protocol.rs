/*! Live Client Network Protocols, Payloads, and Action Mappings */
use rand::RngExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    PokerResult,
    game::{
        config::{
            ALL_IN, ALLIN_GUARD_BB_MULT, BIG_BLIND, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN,
            RAISE_THIRD_POT, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN,
        },
        holdem::{Card, Rank, Suit},
    },
};

#[derive(Deserialize, Debug, Clone)]
pub struct GuestResponse {
    pub uuid: String,
    #[serde(default)]
    pub chips: i32,
}

#[derive(Serialize, Debug, Clone)]
pub struct JoinRoomPayload {
    pub uuid: String,
}

#[derive(Serialize, Debug, Clone)]
pub struct ActPayload {
    pub player_id: String,
    pub action: String,
    pub amount: i32,
}

/** Discrete terminal phase reported over the live WebSocket feed. */
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalPhase {
    Showdown,
    Waiting,
}

/** Typed WebSocket message envelope replacing raw string lookups in session orchestration. */
#[derive(Debug, Clone)]
pub enum WsServerEvent {
    Terminal {
        phase: TerminalPhase,
        hand_id: u64,
        player_count: usize,
        raw: Value,
    },
    ActiveState {
        phase: String,
        hand_id: u64,
        raw: Value,
    },
    ServerError {
        message: String,
        raw: Value,
    },
    Other {
        raw: Value,
    },
}

#[derive(Deserialize, Debug)]
struct WsEnvelope {
    #[serde(default)]
    phase: Option<String>,
    #[serde(default)]
    hand_id: Option<Value>,
    #[serde(default)]
    round_id: Option<Value>,
    #[serde(default)]
    players: Option<Vec<Value>>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    message: Option<String>,
}

impl WsServerEvent {
    /** Parse a raw WebSocket JSON text frame into a typed `WsServerEvent`. */
    pub fn parse(text: &str) -> PokerResult<Self> {
        let raw: Value = serde_json::from_str(text)?;
        let env: WsEnvelope = serde_json::from_value(raw.clone())?;
        let hand_id = parse_json_opt_i32(env.hand_id.as_ref().or(env.round_id.as_ref()))
            .filter(|&v| v > 0)
            .map_or(0, |v| v as u64);
        let player_count = env.players.as_ref().map_or(0, Vec::len);

        if let Some(err_msg) = env.error {
            return Ok(Self::ServerError {
                message: err_msg,
                raw,
            });
        }
        if let Some(phase) = env.phase {
            if phase.eq_ignore_ascii_case("Showdown") {
                return Ok(Self::Terminal {
                    phase: TerminalPhase::Showdown,
                    hand_id,
                    player_count,
                    raw,
                });
            }
            if phase.eq_ignore_ascii_case("Waiting") {
                return Ok(Self::Terminal {
                    phase: TerminalPhase::Waiting,
                    hand_id,
                    player_count,
                    raw,
                });
            }
            return Ok(Self::ActiveState {
                phase,
                hand_id,
                raw,
            });
        }
        if let Some(msg) = env.message
            && msg.to_ascii_lowercase().contains("error")
        {
            return Ok(Self::ServerError { message: msg, raw });
        }
        Ok(Self::Other { raw })
    }
}

pub fn parse_json_i32(v: Option<&Value>) -> i32 {
    parse_json_opt_i32(v).unwrap_or(0)
}

/** Parse an optional JSON number or numeric string while distinguishing absence (None) from zero (Some(0)) */
pub fn parse_json_opt_i32(v: Option<&Value>) -> Option<i32> {
    let val = v?;
    if let Some(i) = val.as_i64() {
        Some(i as i32)
    } else if let Some(f) = val.as_f64() {
        Some(f as i32)
    } else if let Some(s) = val.as_str() {
        s.parse::<i32>().ok()
    } else {
        None
    }
}

/** Parse Card from server string format ("As", "Ah", "A♠", "10c", etc.) */
pub fn parse_card_str(s: &str) -> Option<Card> {
    let s = s.trim_matches('\'').trim();
    let mut chars = s.chars();
    let first = chars.next()?;
    let (rank, suit_char) = if first == '1' {
        let second = chars.next()?;
        if second != '0' {
            return None;
        }
        (Rank::Ten, chars.next()?)
    } else {
        let r = match first.to_ascii_uppercase() {
            '2' => Rank::Two,
            '3' => Rank::Three,
            '4' => Rank::Four,
            '5' => Rank::Five,
            '6' => Rank::Six,
            '7' => Rank::Seven,
            '8' => Rank::Eight,
            '9' => Rank::Nine,
            'T' => Rank::Ten,
            'J' => Rank::Jack,
            'Q' => Rank::Queen,
            'K' => Rank::King,
            'A' => Rank::Ace,
            _ => return None,
        };
        (r, chars.next()?)
    };

    let suit = match suit_char {
        'c' | 'C' | '♣' => Suit::Clubs,
        'd' | 'D' | '♦' => Suit::Diamonds,
        'h' | 'H' | '♥' => Suit::Hearts,
        's' | 'S' | '♠' => Suit::Spades,
        _ => return None,
    };

    Some(Card { rank, suit })
}

#[derive(Debug, Clone, Copy)]
pub struct ActionMapRequest<'a> {
    pub action_idx: usize,
    pub legal: &'a [String],
    pub to_call: i32,
    pub pot: i32,
    pub is_wet: bool,
    pub round: u8,
    pub table_bb: i32,
    pub my_chips: i32,
    pub current_bet: i32,
}

impl Default for ActionMapRequest<'_> {
    fn default() -> Self {
        Self {
            action_idx: CALL_CHECK as usize,
            legal: &[],
            to_call: 0,
            pot: 0,
            is_wet: false,
            round: ROUND_FLOP,
            table_bb: BIG_BLIND,
            my_chips: 0,
            current_bet: 0,
        }
    }
}

/** Pre-parsed server legal-action flags avoiding repeated case-insensitive linear scans. */
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LegalActions {
    pub fold: bool,
    pub check: bool,
    pub call: bool,
    pub raise: bool,
    pub bet: bool,
    pub has_all_in: bool,
    pub has_allin: bool,
}

impl LegalActions {
    #[inline]
    pub(crate) fn parse(legal: &[String]) -> Self {
        let mut flags = Self::default();
        for tok in legal {
            if tok.eq_ignore_ascii_case("fold") {
                flags.fold = true;
            } else if tok.eq_ignore_ascii_case("check") {
                flags.check = true;
            } else if tok.eq_ignore_ascii_case("call") {
                flags.call = true;
            } else if tok.eq_ignore_ascii_case("raise") {
                flags.raise = true;
            } else if tok.eq_ignore_ascii_case("bet") {
                flags.bet = true;
            } else if tok.eq_ignore_ascii_case("all_in") {
                flags.has_all_in = true;
            } else if tok.eq_ignore_ascii_case("allin") {
                flags.has_allin = true;
            }
        }
        flags
    }

    #[inline(always)]
    pub(crate) fn any_allin(self) -> bool {
        self.has_all_in || self.has_allin
    }

    #[inline(always)]
    pub(crate) fn first_allin_token(self) -> Option<&'static str> {
        if self.has_all_in {
            Some("all_in")
        } else if self.has_allin {
            Some("allin")
        } else {
            None
        }
    }
}

/** Map CFR Action Index (0: FOLD, 1: CALL/CHECK, 2: `RAISE_MIN`, 3: `RAISE_THIRD_POT`, 4: `RAISE_HALF_POT`, 5: `ALL_IN`) to server legal string */
pub fn map_action_index(req: &ActionMapRequest<'_>) -> Option<(String, i32)> {
    let mut ctx = *req;
    if ctx.table_bb <= 0 {
        ctx.table_bb = BIG_BLIND;
    }
    let legal = LegalActions::parse(ctx.legal);

    match req.action_idx as u8 {
        FOLD => map_fold_action(&ctx, legal),
        CALL_CHECK => map_call_check_action(&ctx, legal),
        RAISE_MIN..=RAISE_HALF_POT => map_raise_action(req.action_idx as u8, &ctx, legal),
        ALL_IN => map_allin_action(&ctx, legal),
        _ => None,
    }
}

/** Case-insensitive check whether `action` is present in server-provided `legal` tokens. */
#[inline]
pub fn has_legal_action(legal: &[String], action: &str) -> bool {
    legal.iter().any(|l| l.eq_ignore_ascii_case(action))
}

fn map_fold_action(c: &ActionMapRequest<'_>, legal: LegalActions) -> Option<(String, i32)> {
    if c.to_call == 0 {
        if legal.check {
            Some(("check".to_string(), 0))
        } else if legal.fold {
            Some(("fold".to_string(), 0))
        } else {
            None
        }
    } else if legal.fold {
        Some(("fold".to_string(), 0))
    } else if legal.check {
        Some(("check".to_string(), 0))
    } else {
        None
    }
}

fn map_call_check_action(c: &ActionMapRequest<'_>, legal: LegalActions) -> Option<(String, i32)> {
    if c.to_call > 0 {
        if legal.call {
            Some(("call".to_string(), 0))
        } else if let Some(ai) = legal.first_allin_token() {
            /* Action Bridge: when calling puts bot all-in and server only lists "all_in" */
            Some((ai.to_string(), 0))
        } else if legal.check {
            Some(("check".to_string(), 0))
        } else {
            None
        }
    } else if legal.check {
        Some(("check".to_string(), 0))
    } else if legal.call {
        Some(("call".to_string(), 0))
    } else {
        None
    }
}

fn compute_half_pot_raise(
    c: &ActionMapRequest<'_>,
    is_unopened_or_limped_pf: bool,
    is_preflop_4bet_plus: bool,
    opp_bet_pf: i32,
    min_raise: i32,
    base_bet: i32,
) -> i32 {
    let bb = c.table_bb;
    let preflop_open_min_total = (bb * 5 / 2).max(bb * 2);
    if is_unopened_or_limped_pf {
        (bb * 7 / 2).max(preflop_open_min_total)
    } else if is_preflop_4bet_plus {
        (opp_bet_pf * 23 / 10).max(min_raise)
    } else if c.round == ROUND_PREFLOP && c.to_call > 0 {
        if c.pot <= opp_bet_pf * 2 {
            (opp_bet_pf * 7 / 2).max(min_raise)
        } else {
            (opp_bet_pf * 3)
                .min(opp_bet_pf + c.pot)
                .max(opp_bet_pf * 11 / 4)
                .max(min_raise)
        }
    } else {
        let s = if c.round == ROUND_RIVER && base_bet == 0 {
            (c.pot * 3 / 2).max((bb * 5 / 2).max(bb))
        } else if c.round == ROUND_TURN && base_bet == 0 {
            (c.pot * 3 / 2).max((bb * 2).max(bb))
        } else if c.round >= ROUND_TURN {
            c.pot.max((bb * 2).max(bb))
        } else if c.is_wet {
            c.pot.max((bb * 3 / 2).max(bb))
        } else {
            (c.pot * 3 / 4).max(bb)
        };
        if base_bet > 0 {
            (base_bet + s).max(min_raise)
        } else {
            s.max(min_raise)
        }
    }
}

fn compute_raise_amount(idx: u8, c: &ActionMapRequest<'_>) -> (i32, i32) {
    let bb = c.table_bb;
    let preflop_open_min_total = (bb * 5 / 2).max(bb * 2);

    let is_unopened_or_limped_pf = c.round == ROUND_PREFLOP
        && if c.current_bet > 0 {
            c.current_bet <= bb
        } else {
            c.to_call <= bb && c.pot <= bb * 2 + bb / 2
        };
    let opp_bet_pf = if c.current_bet > 0 {
        c.current_bet.max(c.to_call)
    } else {
        ((c.pot + c.to_call) / 2).max(c.to_call + bb / 2)
    };
    let min_raise = if c.round == ROUND_PREFLOP {
        if is_unopened_or_limped_pf {
            preflop_open_min_total
        } else if c.to_call > 0 {
            (opp_bet_pf + c.to_call.max(bb)).max(preflop_open_min_total)
        } else {
            (bb * 2).max(preflop_open_min_total)
        }
    } else if c.to_call > 0 {
        (opp_bet_pf + c.to_call.max(bb)).max(c.to_call * 2)
    } else {
        bb
    };
    let base_bet = if c.round == ROUND_PREFLOP && c.to_call == 0 {
        bb
    } else if c.current_bet > 0 {
        c.current_bet.max(c.to_call)
    } else {
        c.to_call
    };
    let my_posted_bet = c.current_bet.saturating_sub(c.to_call);
    let is_preflop_4bet_plus =
        c.round == ROUND_PREFLOP && !is_unopened_or_limped_pf && opp_bet_pf > bb * 5;

    let amt = match idx {
        RAISE_THIRD_POT => {
            if is_unopened_or_limped_pf {
                (bb * 3).max(preflop_open_min_total)
            } else if is_preflop_4bet_plus {
                (opp_bet_pf * 11 / 5).max(min_raise)
            } else if c.round == ROUND_PREFLOP && c.to_call > 0 {
                (opp_bet_pf * 7 / 2).max(min_raise)
            } else {
                let s = (c.pot * 3 / 5).max(bb);
                if base_bet > 0 {
                    (base_bet + s).max(min_raise)
                } else {
                    s.max(min_raise)
                }
            }
        }
        RAISE_HALF_POT => compute_half_pot_raise(
            c,
            is_unopened_or_limped_pf,
            is_preflop_4bet_plus,
            opp_bet_pf,
            min_raise,
            base_bet,
        ),
        _ => {
            if is_unopened_or_limped_pf {
                preflop_open_min_total
            } else if is_preflop_4bet_plus {
                (opp_bet_pf * 21 / 10).max(min_raise)
            } else if c.round == ROUND_PREFLOP && c.to_call > 0 {
                (opp_bet_pf * 3).max(min_raise)
            } else if c.round == ROUND_PREFLOP {
                (base_bet + bb).max(min_raise)
            } else if c.to_call > 0 {
                let s = ((c.pot + c.to_call) / 3).max(bb);
                (c.to_call + s).max(min_raise)
            } else {
                (c.pot / 3).max(min_raise)
            }
        }
    };
    (amt, my_posted_bet)
}

fn map_raise_action(
    idx: u8,
    c: &ActionMapRequest<'_>,
    legal: LegalActions,
) -> Option<(String, i32)> {
    let (amt, my_posted_bet) = compute_raise_amount(idx, c);
    let max_total = c.my_chips + my_posted_bet;
    let leaves_tiny_postflop = c.round >= ROUND_FLOP
        && c.my_chips > 0
        && max_total > amt
        && max_total - amt <= c.table_bb.max(2);
    let is_preflop_commit_jam = c.round == ROUND_PREFLOP
        && c.my_chips > 0
        && c.to_call > 0
        && (amt * 20 >= max_total * 11 || max_total - amt <= c.table_bb * 3);
    if is_preflop_commit_jam || leaves_tiny_postflop {
        /* If a raise commits >= 55% preflop or leaves <= 1 BB behind on postflop, jam all-in! */
        if let Some(ai) = legal.first_allin_token() {
            return Some((ai.to_string(), 0));
        } else if legal.raise {
            return Some(("raise".to_string(), max_total));
        }
    }
    if legal.raise {
        Some(("raise".to_string(), amt))
    } else if legal.bet {
        Some(("bet".to_string(), amt))
    } else if let Some(ai) = legal.first_allin_token() {
        Some((ai.to_string(), 0))
    } else if c.to_call > 0 && legal.call {
        Some(("call".to_string(), 0))
    } else if legal.check {
        Some(("check".to_string(), 0))
    } else {
        None
    }
}

fn map_allin_action(c: &ActionMapRequest<'_>, legal: LegalActions) -> Option<(String, i32)> {
    let my_posted_bet = c.current_bet.saturating_sub(c.to_call);
    let allin_amt = if c.my_chips > 0 {
        c.my_chips + my_posted_bet
    } else {
        (c.pot * 2).max(c.table_bb * 2)
    };
    if c.to_call > 0 && c.my_chips > 0 && c.to_call >= c.my_chips && legal.call {
        Some(("call".to_string(), 0))
    } else if let Some(ai) = legal.first_allin_token() {
        Some((ai.to_string(), 0))
    } else if legal.raise {
        Some(("raise".to_string(), allin_amt))
    } else if legal.bet {
        Some(("bet".to_string(), allin_amt))
    } else if c.to_call > 0 && legal.call {
        Some(("call".to_string(), 0))
    } else if legal.check {
        Some(("check".to_string(), 0))
    } else {
        None
    }
}

/** Pseudo-Harmonic mapping between two discrete bet amounts s1 <= s2 for actual bet x:
 * Returns probability of mapping to s1 (lower action) preserving pot odds and EV.
 * Ref: Ganzfried & Sandholm (2013). */
#[inline]
pub fn pseudo_harmonic_prob(x: i32, s1: i32, s2: i32, pot: i32) -> f64 {
    if s2 <= s1 || x <= s1 {
        return 1.0;
    }
    if x >= s2 {
        return 0.0;
    }
    let x_f = x as f64;
    let s1_f = s1 as f64;
    let s2_f = s2 as f64;
    let pot_f = pot.max(1) as f64;

    let w1 = ((s2_f - x_f) / (s2_f - s1_f)) * ((s1_f + pot_f) / (x_f + pot_f));
    w1.clamp(0.0, 1.0)
}

/** Weighted pair of adjacent discrete actions from Pseudo-Harmonic translation. */
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActionTranslationBlend {
    pub low_action: u8,
    pub high_action: u8,
    pub low_weight: f64,
}

/** Deterministic Pseudo-Harmonic action translation returning `(low_action, high_action, low_weight)`.
 * Smoothly interpolates `100%+` overbets between `RAISE_HALF_POT` and `ALL_IN` without clamping `100%–150%`. */
#[inline]
pub fn pseudo_harmonic_action_weights(
    bet_amt: i32,
    pot: i32,
    allin_threshold: i32,
) -> ActionTranslationBlend {
    if bet_amt >= allin_threshold {
        return ActionTranslationBlend {
            low_action: ALL_IN,
            high_action: ALL_IN,
            low_weight: 1.0,
        };
    }

    let eff_bb = (allin_threshold / ALLIN_GUARD_BB_MULT).max(1);
    let s_min = (pot / 3).max(eff_bb);
    let s_third = (pot * 3 / 5).max(s_min + eff_bb);
    let s_half = pot.max(s_third + eff_bb);

    if bet_amt <= s_min {
        ActionTranslationBlend {
            low_action: RAISE_MIN,
            high_action: RAISE_MIN,
            low_weight: 1.0,
        }
    } else if bet_amt < s_third {
        ActionTranslationBlend {
            low_action: RAISE_MIN,
            high_action: RAISE_THIRD_POT,
            low_weight: pseudo_harmonic_prob(bet_amt, s_min, s_third, pot),
        }
    } else if bet_amt < s_half {
        ActionTranslationBlend {
            low_action: RAISE_THIRD_POT,
            high_action: RAISE_HALF_POT,
            low_weight: pseudo_harmonic_prob(bet_amt, s_third, s_half, pot),
        }
    } else {
        let s_cap = allin_threshold.max(s_half + eff_bb);
        ActionTranslationBlend {
            low_action: RAISE_HALF_POT,
            high_action: ALL_IN,
            low_weight: pseudo_harmonic_prob(bet_amt, s_half, s_cap, pot),
        }
    }
}

/** Pseudo-Harmonic action translation: maps an arbitrary continuous bet amount into
 * a discrete action index (2: `RAISE_MIN`, 3: `RAISE_THIRD_POT`, 4: `RAISE_HALF_POT`, 5: `ALL_IN`)
 * preserving pot odds and expectation value.
 * Ref: Ganzfried & Sandholm (2013). */
pub fn pseudo_harmonic_action_mapping<R: rand::Rng>(
    bet_amt: i32,
    pot: i32,
    allin_threshold: i32,
    rng: &mut R,
) -> u8 {
    let blend = pseudo_harmonic_action_weights(bet_amt, pot, allin_threshold);
    if blend.low_action == blend.high_action || rng.random::<f64>() <= blend.low_weight {
        blend.low_action
    } else {
        blend.high_action
    }
}
