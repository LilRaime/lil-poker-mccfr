/*! Showdown Opponent Card Inspection and Tracker Updates */

use std::collections::HashMap;

use serde_json::Value;

use super::{extract_player_bet, extract_player_id, extract_player_profile_key, parse_cards_array};
use crate::{
    cfr::OpponentTracker,
    game::holdem::{Card, RAISE_MIN, RoundHistory},
    live::parse_json_i32,
};

fn visit_showdown_opponents(
    state: &Value,
    player_id: &str,
    river_history: &RoundHistory,
    last_opp_bet: i32,
    mut on_opp: impl FnMut(&Value, &str, [Card; 2], &[Card], bool, bool, i32, i32),
) {
    let Some(players) = state.get("players").and_then(|v| v.as_array()) else {
        return;
    };
    let b_cards = parse_cards_array(state.get("board"));
    if b_cards.len() < 3 {
        return;
    }
    let is_hu = players.len() <= 2;
    let hu_opp_raised_river =
        last_opp_bet > 0 || (river_history.len() == 1 && river_history[0] >= RAISE_MIN);
    let pot_showdown = parse_json_i32(state.get("pot"));

    for p in players {
        let p_id = extract_player_id(p);
        if p_id.eq_ignore_ascii_case(player_id) {
            continue;
        }
        let opp_hole = parse_cards_array(p.get("hole"));
        if opp_hole.len() != 2 {
            continue;
        }
        let hole = [opp_hole[0], opp_hole[1]];
        on_opp(
            p,
            p_id,
            hole,
            &b_cards,
            is_hu,
            hu_opp_raised_river,
            last_opp_bet,
            pot_showdown,
        );
    }
}

/** Process showdown event: inspect each opponent's cards and record into their own `OpponentTracker` */
pub fn process_showdown_multiway(
    state: &Value,
    player_id: &str,
    trackers: &mut HashMap<String, OpponentTracker>,
    fallback_opp_name: &str,
    river_history: &RoundHistory,
    last_opp_bet: i32,
) {
    visit_showdown_opponents(
        state,
        player_id,
        river_history,
        last_opp_bet,
        |p, p_id, hole, b_cards, is_hu, hu_opp_raised_river, last_bet, pot_showdown| {
            let fallback_id = if !p_id.is_empty() {
                p_id
            } else {
                fallback_opp_name
            };
            let p_name = extract_player_profile_key(p, fallback_id);
            if !p_name.is_empty() {
                let p_bet = extract_player_bet(p);
                let (p_raised_river, p_last_bet) = if is_hu {
                    (hu_opp_raised_river, last_bet.max(p_bet))
                } else {
                    (p_bet > 0, p_bet)
                };
                trackers
                    .entry(p_name.to_string())
                    .or_default()
                    .record_showdown_hand_detailed(
                        hole,
                        b_cards,
                        p_raised_river,
                        p_last_bet,
                        pot_showdown,
                    );
            }
        },
    );
}

/** Process showdown event: inspect opponent cards and record to `OpponentTracker` */
pub fn process_showdown(
    state: &Value,
    player_id: &str,
    tracker: &mut OpponentTracker,
    river_history: &RoundHistory,
    last_opp_bet: i32,
) {
    visit_showdown_opponents(
        state,
        player_id,
        river_history,
        last_opp_bet,
        |_, _, hole, b_cards, _, hu_opp_raised_river, last_bet, pot_showdown| {
            tracker.record_showdown_hand_detailed(
                hole,
                b_cards,
                hu_opp_raised_river,
                last_bet,
                pot_showdown,
            );
        },
    );
}
