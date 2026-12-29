/*! Live Poker State Snapshot and Table/Round History Tracker */
pub mod showdown;
pub mod snapshot;
pub mod table_tracker;

pub use showdown::{process_showdown, process_showdown_multiway};
pub use snapshot::{
    LiveSnapshot, derive_legal_actions, parse_live_state, parse_live_state_with_hint,
};
pub use table_tracker::{LiveTableTracker, OppHandState};

pub use super::round_tracker::LiveRoundTracker;

use serde_json::Value;

use super::protocol::{parse_card_str, parse_json_i32, parse_json_opt_i32};
use crate::game::{
    config::{BIG_BLIND, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN},
    holdem::Card,
};

#[inline]
pub(crate) fn board_len_to_round_idx(board_len: usize) -> usize {
    match board_len {
        0 => 0,
        3 => 1,
        4 => 2,
        _ => 3,
    }
}

#[inline]
pub(crate) fn board_len_to_round(board_len: usize) -> u8 {
    match board_len {
        0 => ROUND_PREFLOP,
        3 => ROUND_FLOP,
        4 => ROUND_TURN,
        _ => ROUND_RIVER,
    }
}

#[inline]
pub(crate) fn extract_hand_id(state: &Value) -> u64 {
    state
        .get("hand_number")
        .or_else(|| state.get("hand_id"))
        .or_else(|| state.get("hand_count"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0)
}

pub(super) fn extract_player_id(p: &Value) -> &str {
    p.get("id")
        .or_else(|| p.get("uuid"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
}

pub(super) fn extract_player_name<'a>(p: &'a Value, fallback_id: &'a str) -> &'a str {
    p.get("name")
        .or_else(|| p.get("username"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_id)
}

/** Prefer stable cross-match identifier (`participant_id` / `user_id` / `bot_id`) for persistent
 * opponent profiles, falling back cleanly to player `name` / `id`. */
pub(super) fn extract_player_profile_key<'a>(p: &'a Value, fallback_id: &'a str) -> &'a str {
    p.get("participant_id")
        .or_else(|| p.get("participantId"))
        .or_else(|| p.get("user_id"))
        .or_else(|| p.get("userId"))
        .or_else(|| p.get("bot_id"))
        .or_else(|| p.get("botId"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| extract_player_name(p, fallback_id))
}

pub(super) fn extract_player_bet(p: &Value) -> i32 {
    parse_json_i32(p.get("bet").or_else(|| p.get("current_bet")))
}

pub(super) fn extract_player_chips(p: &Value) -> Option<i32> {
    parse_json_opt_i32(
        p.get("chips")
            .or_else(|| p.get("stack"))
            .or_else(|| p.get("balance"))
            .or_else(|| p.get("remaining_chips"))
            .or_else(|| p.get("chip_count")),
    )
}

pub(super) fn extract_blind_flags(p: &Value) -> (bool, bool) {
    let is_sb = p
        .get("is_small_blind")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let is_bb = p
        .get("is_big_blind")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    (is_sb, is_bb)
}

pub(super) fn parse_cards_array(val: Option<&Value>) -> Vec<Card> {
    let mut cards = Vec::new();
    if let Some(arr) = val.and_then(|v| v.as_array()) {
        for c in arr {
            if let Some(cs) = c.as_str()
                && let Some(parsed) = parse_card_str(cs)
            {
                cards.push(parsed);
            }
        }
    }
    cards
}

/** Parses a JSON card array strictly, rejecting malformed or non-string entries. */
pub(super) fn parse_cards_array_strict(val: Option<&Value>) -> Option<Vec<Card>> {
    match val {
        None | Some(Value::Null) => Some(Vec::new()),
        Some(Value::Array(arr)) => {
            let mut cards = Vec::with_capacity(arr.len());
            for c in arr {
                let parsed = c.as_str().and_then(parse_card_str)?;
                cards.push(parsed);
            }
            Some(cards)
        }
        Some(_) => None,
    }
}

pub(super) fn is_player_all_in(p: &Value) -> bool {
    p.get("all_in")
        .or_else(|| p.get("allin"))
        .or_else(|| p.get("is_all_in"))
        .or_else(|| p.get("is_allin"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
        || p.get("status")
            .or_else(|| p.get("state"))
            .and_then(|v| v.as_str())
            .is_some_and(|s| {
                s.eq_ignore_ascii_case("all_in")
                    || s.eq_ignore_ascii_case("allin")
                    || s.eq_ignore_ascii_case("all-in")
            })
}

pub(super) fn is_player_eliminated(p: &Value, p_chips: Option<i32>, p_bet: i32) -> bool {
    let explicit_elim = p
        .get("eliminated")
        .or_else(|| p.get("is_eliminated"))
        .or_else(|| p.get("busted"))
        .or_else(|| p.get("is_busted"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
        || p.get("status")
            .or_else(|| p.get("state"))
            .and_then(|v| v.as_str())
            .is_some_and(|s| {
                s.eq_ignore_ascii_case("eliminated")
                    || s.eq_ignore_ascii_case("busted")
                    || s.eq_ignore_ascii_case("out")
                    || s.eq_ignore_ascii_case("sitout")
                    || s.eq_ignore_ascii_case("sit_out")
            });
    if explicit_elim {
        return true;
    }
    let total_bet = parse_json_i32(p.get("total_bet").or_else(|| p.get("committed")));
    !is_player_all_in(p) && p_chips == Some(0) && p_bet == 0 && total_bet == 0
}

pub(super) fn is_player_folded(p: &Value) -> bool {
    let explicitly_inactive = p
        .get("active")
        .or_else(|| p.get("is_active"))
        .or_else(|| p.get("in_hand"))
        .or_else(|| p.get("inHand"))
        .and_then(serde_json::Value::as_bool)
        == Some(false);
    explicitly_inactive
        || p.get("folded")
            .or_else(|| p.get("is_folded"))
            .or_else(|| p.get("eliminated"))
            .or_else(|| p.get("is_eliminated"))
            .or_else(|| p.get("busted"))
            .or_else(|| p.get("is_busted"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        || p.get("status")
            .or_else(|| p.get("state"))
            .and_then(|v| v.as_str())
            .is_some_and(|s| {
                s.eq_ignore_ascii_case("folded")
                    || s.eq_ignore_ascii_case("out")
                    || s.eq_ignore_ascii_case("sitout")
                    || s.eq_ignore_ascii_case("sit_out")
                    || s.eq_ignore_ascii_case("eliminated")
                    || s.eq_ignore_ascii_case("busted")
                    || s.eq_ignore_ascii_case("inactive")
                    || s.eq_ignore_ascii_case("disconnected")
                    || s.eq_ignore_ascii_case("away")
            })
}

pub(super) fn parse_raw_blinds(state: &Value) -> (i32, i32) {
    let bb = parse_json_i32(
        state
            .get("big_blind")
            .or_else(|| state.get("bigBlind"))
            .or_else(|| state.get("bb"))
            .or_else(|| state.get("min_bet"))
            .or_else(|| state.get("minBet")),
    );
    let sb = parse_json_i32(
        state
            .get("small_blind")
            .or_else(|| state.get("smallBlind"))
            .or_else(|| state.get("sb")),
    );
    (bb, sb)
}

pub(super) fn resolve_blinds(
    state: &Value,
    board_empty: bool,
    sb_posted_bet: i32,
    bb_posted_bet: i32,
    nonzero_bets: &[i32],
    raw_pot: i32,
    hint_bb: i32,
) -> (i32, i32) {
    let (raw_bb, raw_sb) = parse_raw_blinds(state);
    let inferred_from_table = if board_empty && nonzero_bets.len() == 2 {
        let b0 = nonzero_bets[0];
        let b1 = nonzero_bets[1];
        let (min_b, max_b) = (b0.min(b1), b0.max(b1));
        if min_b > 0 && max_b == min_b * 2 && raw_pot == min_b + max_b {
            max_b
        } else {
            0
        }
    } else {
        0
    };
    let big_blind = if raw_bb > 0 {
        raw_bb
    } else if board_empty
        && sb_posted_bet > 0
        && bb_posted_bet > 0
        && (bb_posted_bet == sb_posted_bet * 2
            || (sb_posted_bet == bb_posted_bet && bb_posted_bet >= 20))
    {
        bb_posted_bet
    } else if inferred_from_table > 0 {
        inferred_from_table
    } else if hint_bb > 0 {
        hint_bb
    } else {
        BIG_BLIND
    };
    let small_blind = if raw_sb > 0 {
        raw_sb
    } else {
        (big_blind / 2).max(1)
    };
    (big_blind, small_blind)
}
