/*! Wire Payloads, Typed WebSocket Event Parsing & Card/JSON Helpers */

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    PokerResult,
    game::holdem::{Card, Rank, Suit},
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
        i32::try_from(i).ok()
    } else if let Some(f) = val.as_f64() {
        if f.is_finite() && f.fract() == 0.0 && f >= f64::from(i32::MIN) && f <= f64::from(i32::MAX)
        {
            Some(f as i32)
        } else {
            None
        }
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
