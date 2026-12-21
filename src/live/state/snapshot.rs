use serde_json::Value;

use super::{
    extract_blind_flags, extract_hand_id, extract_player_bet, extract_player_chips,
    extract_player_id, extract_player_profile_key, is_player_eliminated, is_player_folded,
    parse_cards_array_strict, resolve_blinds,
};
use crate::{
    game::{config::STACK_SIZE, holdem::Card},
    live::parse_json_i32,
};

/** Parsed snapshot of live poker table state for bot decision */
#[derive(Debug, Clone)]
pub struct LiveSnapshot {
    pub hand_id: u64,
    pub phase: String,
    pub hole: [Card; 2],
    pub board: Vec<Card>,
    pub legal_actions: Vec<String>,
    pub current_bet: i32,
    pub my_bet: i32,
    pub opp_bet: i32,
    pub my_chips: i32,
    pub opp_chips: Option<i32>,
    pub pot: i32,
    pub to_call: i32,
    pub big_blind: i32,
    pub small_blind: i32,
    pub my_is_sb: bool,
    pub opp_is_sb: bool,
    pub my_player: usize,
    pub active_opponents: usize,
    /** Total non-eliminated players seated at the table (including Hero). */
    pub table_players: usize,
    /** 6-max positional index: `0=UTG`, `1=MP`, `2=CO`, `3=BTN`, `4=SB`, `5=BB` */
    pub seat_position: u8,
    pub opp_name: String,
    pub action_seq_key: String,
    pub table_stacks: Vec<i32>,
    pub hero_stack_idx: Option<usize>,
    pub opp_stack_idx: Option<usize>,
}

#[derive(Default)]
struct TablePlayersSummary {
    max_bet_on_table: i32,
    my_bet: i32,
    opp_bet: i32,
    my_chips: i32,
    opp_chips: Option<i32>,
    deepest_active_opp_total: Option<i32>,
    my_is_sb: bool,
    my_is_bb: bool,
    opp_is_sb: bool,
    sb_posted_bet: i32,
    bb_posted_bet: i32,
    opp_name: String,
    active_opps: usize,
    alive_opps: usize,
    opp_bets: Vec<i32>,
    nonzero_bets: Vec<i32>,
    table_stacks: Vec<i32>,
    hero_stack_idx: Option<usize>,
    opp_stack_idx: Option<usize>,
}

/** Dynamically derive legal action tokens when server does not provide `legal_actions` */
pub fn derive_legal_actions(to_call: i32, my_chips: i32) -> Vec<String> {
    let mut actions = Vec::new();
    if to_call == 0 {
        actions.push("check".to_string());
        if my_chips > 0 {
            actions.push("raise".to_string());
            actions.push("bet".to_string());
            actions.push("all_in".to_string());
            actions.push("allin".to_string());
        }
    } else {
        actions.push("fold".to_string());
        actions.push("call".to_string());
        if my_chips > to_call {
            actions.push("raise".to_string());
            actions.push("bet".to_string());
            actions.push("all_in".to_string());
            actions.push("allin".to_string());
        } else if my_chips > 0 {
            actions.push("all_in".to_string());
            actions.push("allin".to_string());
        }
    }
    actions
}

fn summarize_players(players: &[Value], player_id: &str) -> TablePlayersSummary {
    let mut sum = TablePlayersSummary::default();
    let mut best_opp_key: Option<(bool, bool, i32, i32)> = None;

    for p in players {
        let p_bet = extract_player_bet(p);
        if p_bet > 0 {
            sum.nonzero_bets.push(p_bet);
        }
        if p_bet > sum.max_bet_on_table {
            sum.max_bet_on_table = p_bet;
        }
        let p_id = extract_player_id(p);
        let (is_sb, is_bb) = extract_blind_flags(p);
        if is_sb && p_bet > 0 {
            sum.sb_posted_bet = p_bet;
        }
        if is_bb && p_bet > 0 {
            sum.bb_posted_bet = p_bet;
        }
        let p_chips = extract_player_chips(p);
        let p_stack_total = p_chips.unwrap_or(0).max(0).saturating_add(p_bet.max(0));
        let p_stack_idx = if p_stack_total > 0 {
            let idx = sum.table_stacks.len();
            sum.table_stacks.push(p_stack_total);
            Some(idx)
        } else {
            None
        };

        if p_id.eq_ignore_ascii_case(player_id) {
            sum.my_bet = p_bet;
            sum.my_chips = p_chips.unwrap_or(0);
            sum.my_is_sb = is_sb;
            sum.my_is_bb = is_bb;
            sum.hero_stack_idx = p_stack_idx;
        } else {
            sum.opp_bets.push(p_bet);
            let is_elim = is_player_eliminated(p, p_chips, p_bet);
            let is_folded = is_elim || is_player_folded(p);
            if !is_elim {
                sum.alive_opps += 1;
            }
            if !is_folded {
                sum.active_opps += 1;
                if let Some(c) = p_chips {
                    let opp_total = c.max(0) + p_bet;
                    sum.deepest_active_opp_total = Some(
                        sum.deepest_active_opp_total
                            .map_or(opp_total, |prev| prev.max(opp_total)),
                    );
                }
            }
            /* Prioritize active, non-eliminated opponents with highest current bet, then highest stack */
            let opp_rank = (!is_folded, !is_elim, p_bet, p_chips.unwrap_or(0));
            if best_opp_key.is_none_or(|best| opp_rank >= best) {
                best_opp_key = Some(opp_rank);
                sum.opp_bet = p_bet;
                sum.opp_chips = p_chips;
                sum.opp_is_sb = is_sb;
                sum.opp_name = extract_player_profile_key(p, p_id).to_string();
                sum.opp_stack_idx = p_stack_idx;
            }
        }
    }
    sum
}

fn compute_pot_and_to_call(
    state: &Value,
    sum: &TablePlayersSummary,
    my_chips: i32,
) -> (i32, i32, i32) {
    let state_bet = parse_json_i32(
        state
            .get("current_bet")
            .or_else(|| state.get("currentBet"))
            .or_else(|| state.get("call_amount")),
    );
    let current_bet = sum.max_bet_on_table.max(state_bet);
    let raw_to_call = current_bet.saturating_sub(sum.my_bet).max(0);
    /* Stack-clamp to_call so effective pot odds reflect actual remaining stack (e.g. 452 chips vs 6210 bet)
     * and subtract uncallable overbet chips across ALL opponents from pot without wiping prior pot. */
    let to_call = if my_chips > 0 {
        raw_to_call.min(my_chips)
    } else {
        raw_to_call
    };
    let raw_pot = parse_json_i32(state.get("pot")).max(0);
    let single_uncallable = raw_to_call.saturating_sub(to_call);
    let total_uncallable = if my_chips > 0 {
        let my_max_street_bet = sum.my_bet.saturating_add(my_chips);
        let multi_uncallable: i32 = sum
            .opp_bets
            .iter()
            .filter(|&&b| b > my_max_street_bet)
            .fold(0i32, |acc, &b| {
                acc.saturating_add(b.saturating_sub(my_max_street_bet))
            });
        multi_uncallable.max(single_uncallable)
    } else {
        single_uncallable
    };
    let needed_pot = total_uncallable.saturating_add(to_call);
    let pot = if total_uncallable > 0 && raw_pot >= needed_pot {
        raw_pot.saturating_sub(total_uncallable)
    } else {
        raw_pot.max(to_call)
    };
    (current_bet, pot, to_call)
}

fn compute_hero_position(sum: &TablePlayersSummary) -> usize {
    /* In Heads-Up (alive_opps <= 1): player 0 = SB/Button (IP postflop), player 1 = BB (OOP postflop).
     * In Multi-way (alive_opps >= 2): blinds (SB/BB) act first postflop (OOP -> player 1),
     * while non-blind seats (UTG/MP/CO/BTN) act in position relative to blinds (IP -> player 0). */
    if sum.alive_opps <= 1 {
        if sum.my_is_sb {
            0
        } else if sum.opp_is_sb || sum.my_is_bb {
            1
        } else {
            0
        }
    } else if sum.my_is_sb || sum.my_is_bb {
        1
    } else {
        0
    }
}

/** Parse a WebSocket JSON message into `LiveSnapshot` if bot is active player */
pub fn parse_live_state(state: &Value, player_id: &str) -> Option<LiveSnapshot> {
    parse_live_state_with_hint(state, player_id, 0)
}

fn has_duplicate_cards(hole: [Card; 2], board: &[Card]) -> bool {
    let mut seen = 0u64;
    for &c in hole.iter().chain(board.iter()) {
        let bit = 1u64 << ((c.suit as u32) * 13 + (c.rank as u32));
        if (seen & bit) != 0 {
            return true;
        }
        seen |= bit;
    }
    false
}

fn extract_hero_hole_cards(players: Option<&Vec<Value>>, player_id: &str) -> Option<[Card; 2]> {
    let arr = players?;
    for p in arr {
        if extract_player_id(p).eq_ignore_ascii_case(player_id) {
            let hole_cards = parse_cards_array_strict(p.get("hole"))?;
            if hole_cards.len() == 2 && hole_cards[0] != hole_cards[1] {
                return Some([hole_cards[0], hole_cards[1]]);
            }
            return None;
        }
    }
    None
}

fn resolve_legal_actions(state: &Value, to_call: i32, effective_my_chips: i32) -> Vec<String> {
    state
        .get("legal_actions")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_lowercase))
                .collect::<Vec<_>>()
        })
        .filter(|parsed| !parsed.is_empty())
        .unwrap_or_else(|| derive_legal_actions(to_call, effective_my_chips))
}

#[inline]
fn position_from_ring_dist(dist_from_btn: usize, n: usize) -> u8 {
    if dist_from_btn == 0 {
        3 /* BTN */
    } else if dist_from_btn == n - 1 {
        2 /* CO */
    } else if dist_from_btn == n.saturating_sub(2) && n >= 5 {
        1 /* MP */
    } else {
        0 /* UTG */
    }
}

/**
 * Resolves canonical 6-max seat positions (`0=UTG, 1=MP, 2=CO, 3=BTN, 4=SB, 5=BB`)
 * for all active/non-eliminated players at the table.
 * Returns `(player_id_lowercase, profile_key, seat_pos)`.
 */
pub(crate) fn resolve_all_seat_positions(
    state: &Value,
    players: &[Value],
    hero_id: &str,
) -> Vec<(String, String, u8)> {
    let dealer_seat = state
        .get("dealer_seat")
        .or_else(|| state.get("button_seat"))
        .and_then(serde_json::Value::as_i64);
    let mut seated: Vec<(i64, usize)> = players
        .iter()
        .enumerate()
        .filter(|(_, p)| {
            extract_player_id(p).eq_ignore_ascii_case(hero_id)
                || !is_player_eliminated(p, extract_player_chips(p), extract_player_bet(p))
        })
        .filter_map(|(idx, p)| p.get("seat").and_then(Value::as_i64).map(|s| (s, idx)))
        .collect();
    seated.sort_unstable_by_key(|&(s, _)| s);
    let btn_pos = dealer_seat.and_then(|ds| seated.iter().position(|&(s, _)| s == ds));
    let alive_len = seated.len();

    let mut out = Vec::with_capacity(players.len());
    let btn_idx_fallback = dealer_seat.and_then(|ds| {
        players
            .iter()
            .position(|p| p.get("seat").and_then(serde_json::Value::as_i64) == Some(ds))
    });
    for (p_idx, p) in players.iter().enumerate() {
        let p_id = extract_player_id(p);
        let profile_key = extract_player_profile_key(p, p_id).to_string();
        let (is_sb, is_bb) = extract_blind_flags(p);
        let pos = if is_sb {
            4
        } else if is_bb {
            5
        } else if alive_len <= 2 {
            3
        } else if let (Some(bi), Some(mi)) =
            (btn_pos, seated.iter().position(|&(_, idx)| idx == p_idx))
        {
            position_from_ring_dist((mi + alive_len - bi) % alive_len, alive_len)
        } else if let Some(bi) = btn_idx_fallback
            && !players.is_empty()
        {
            let n = players.len();
            position_from_ring_dist((p_idx + n - bi) % n, n)
        } else {
            2
        };
        out.push((p_id.to_ascii_lowercase(), profile_key, pos));
    }
    out
}

fn resolve_seat_position(
    state: &Value,
    players: Option<&Vec<Value>>,
    player_id: &str,
    sum: &TablePlayersSummary,
) -> u8 {
    if sum.my_is_sb {
        return 4;
    }
    if sum.my_is_bb {
        return 5;
    }
    if sum.alive_opps <= 1 {
        return 3;
    }
    let Some(arr) = players else {
        return 2;
    };
    let hero_lc = player_id.to_ascii_lowercase();
    resolve_all_seat_positions(state, arr, player_id)
        .into_iter()
        .find(|(id, _, _)| id == &hero_lc)
        .map_or(2, |(_, _, pos)| pos)
}

fn resolve_hero_chips(state: &Value, parsed_chips: i32) -> i32 {
    if parsed_chips > 0 {
        return parsed_chips;
    }
    parse_json_i32(state.get("my_chips").or_else(|| {
        state
            .get("hero_chips")
            .or_else(|| state.get("stack"))
            .or_else(|| state.get("chips"))
    }))
}

/** Parse a WebSocket JSON message into `LiveSnapshot` with an optional same-hand big-blind hint */
pub fn parse_live_state_with_hint(
    state: &Value,
    player_id: &str,
    hint_bb: i32,
) -> Option<LiveSnapshot> {
    let active_id = state
        .get("active_player_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if !active_id.eq_ignore_ascii_case(player_id) {
        return None;
    }

    let players = state.get("players").and_then(|v| v.as_array());
    let hole = extract_hero_hole_cards(players, player_id)?;
    let board = parse_cards_array_strict(state.get("board"))?;
    if !matches!(board.len(), 0 | 3 | 4 | 5) || has_duplicate_cards(hole, &board) {
        return None;
    }

    let mut sum = players.map_or_default(|arr| summarize_players(arr, player_id));

    let active_opponents = if sum.active_opps > 0 {
        sum.active_opps
    } else {
        sum.alive_opps.max(1)
    };
    sum.my_chips = resolve_hero_chips(state, sum.my_chips);

    let (current_bet, pot, to_call) = compute_pot_and_to_call(state, &sum, sum.my_chips);
    let phase = state
        .get("phase")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let effective_my_chips = if sum.my_chips > 0 {
        sum.my_chips
    } else {
        STACK_SIZE
    };
    let legal_actions = resolve_legal_actions(state, to_call, effective_my_chips);

    let hand_id = extract_hand_id(state);

    let raw_pot = parse_json_i32(state.get("pot"));
    let (big_blind, small_blind) = resolve_blinds(
        state,
        board.is_empty(),
        sum.sb_posted_bet,
        sum.bb_posted_bet,
        &sum.nonzero_bets,
        raw_pot,
        hint_bb,
    );

    let hist_len = state
        .get("history")
        .and_then(|v| v.as_array())
        .map_or(0, std::vec::Vec::len);

    let action_seq_key = format!(
        "{}:{}:{}:{}:{}:{}:{}:{:?}{:?}",
        hand_id,
        phase,
        board.len(),
        current_bet,
        sum.my_bet,
        pot,
        hist_len,
        hole[0],
        hole[1]
    );

    let my_player = compute_hero_position(&sum);
    let seat_position = resolve_seat_position(state, players, player_id, &sum);
    let opp_chips = if active_opponents >= 2 {
        sum.deepest_active_opp_total
            .map(|tot| (tot - sum.my_bet - to_call).max(0))
            .or(sum.opp_chips)
    } else {
        sum.opp_chips
    };

    Some(LiveSnapshot {
        hand_id,
        phase,
        hole,
        board,
        legal_actions,
        current_bet,
        my_bet: sum.my_bet,
        opp_bet: sum.opp_bet,
        my_chips: sum.my_chips,
        opp_chips,
        pot,
        to_call,
        big_blind,
        small_blind,
        my_is_sb: sum.my_is_sb,
        opp_is_sb: sum.opp_is_sb,
        my_player,
        active_opponents,
        table_players: sum.alive_opps + 1,
        seat_position,
        opp_name: sum.opp_name,
        action_seq_key,
        table_stacks: sum.table_stacks,
        hero_stack_idx: sum.hero_stack_idx,
        opp_stack_idx: sum.opp_stack_idx,
    })
}
