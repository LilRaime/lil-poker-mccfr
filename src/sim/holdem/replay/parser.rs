/*! Transcript Line Parsing, Card Decoding, and Hand-State Helpers for Live Match Replay */

use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::{
    cfr::OpponentTracker,
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET,
            RAISE_POT, RAISE_THIRD_POT, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN,
        },
        holdem::{Card, RoundHistory},
    },
    live::parse_card_str,
};

pub(super) struct ReplayHandState {
    pub hand_id: u64,
    pub history: [RoundHistory; 4],
    pub hero_player: usize,
    pub opp_acted_pf: bool,
    pub opp_vpip: bool,
    pub opp_pfr: bool,
    pub opp_raised_river: bool,
    pub last_opp_post_bet: i32,
    pub last_opp_post_pot: i32,
    pub prev_pot: i32,
}

impl Default for ReplayHandState {
    fn default() -> Self {
        Self {
            hand_id: 0,
            history: [RoundHistory::new(); 4],
            hero_player: 0,
            opp_acted_pf: false,
            opp_vpip: false,
            opp_pfr: false,
            opp_raised_river: false,
            last_opp_post_bet: 0,
            last_opp_post_pot: 0,
            prev_pot: BIG_BLIND + BIG_BLIND / 2,
        }
    }
}

impl ReplayHandState {
    pub(super) fn reset_for_hand(&mut self, hand_id: u64, bb: i32) {
        self.hand_id = hand_id;
        self.history = [RoundHistory::new(); 4];
        self.hero_player = 0;
        self.opp_acted_pf = false;
        self.opp_vpip = false;
        self.opp_pfr = false;
        self.opp_raised_river = false;
        self.last_opp_post_bet = 0;
        self.last_opp_post_pot = 0;
        self.prev_pot = bb + (bb / 2).max(1);
    }
}

pub(super) fn parse_compact_cards(raw: &str) -> Vec<Card> {
    if raw == "-" || raw.is_empty() || !raw.len().is_multiple_of(2) {
        return Vec::new();
    }
    let (chunks, _) = raw.as_bytes().as_chunks::<2>();
    let mut cards = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        if let Ok(tok) = std::str::from_utf8(chunk)
            && let Some(c) = parse_card_str(tok)
        {
            cards.push(c);
        }
    }
    cards
}

pub(super) fn street_name_to_round(s: &str) -> Option<u8> {
    match s {
        "preflop" => Some(ROUND_PREFLOP),
        "flop" => Some(ROUND_FLOP),
        "turn" => Some(ROUND_TURN),
        "river" => Some(ROUND_RIVER),
        _ => None,
    }
}

pub(super) fn parse_action_token(raw: &str) -> (&str, i32) {
    if let Some(open) = raw.find('(')
        && let Some(close) = raw[open + 1..].find(')')
    {
        let name = &raw[..open];
        let amt = raw[open + 1..open + 1 + close].parse::<i32>().unwrap_or(0);
        (name, amt)
    } else {
        (raw, 0)
    }
}

pub(super) fn normalize_action_class(name: &str) -> &'static str {
    if name.eq_ignore_ascii_case("fold") {
        "fold"
    } else if name.eq_ignore_ascii_case("check") {
        "check"
    } else if name.eq_ignore_ascii_case("call") {
        "call"
    } else if name.eq_ignore_ascii_case("all_in") || name.eq_ignore_ascii_case("allin") {
        "all_in"
    } else {
        "raise"
    }
}

pub(super) fn map_logged_action_to_u8(name: &str, amt: i32, prev_pot: i32) -> u8 {
    match normalize_action_class(name) {
        "fold" => FOLD,
        "check" | "call" => CALL_CHECK,
        "all_in" => ALL_IN,
        _ => {
            if prev_pot <= 0 || amt <= 0 || amt * 100 <= prev_pot * 42 {
                RAISE_MIN
            } else if amt * 100 <= prev_pot * 65 {
                RAISE_THIRD_POT
            } else if amt * 100 <= prev_pot * 88 {
                RAISE_HALF_POT
            } else if amt * 100 <= prev_pot * 120 {
                RAISE_POT
            } else if amt * 100 <= prev_pot * 180 {
                RAISE_OVERBET
            } else {
                ALL_IN
            }
        }
    }
}

pub(super) fn extract_bracket_kv<'a>(line: &'a str, key: &str) -> (&'a str, &'a str) {
    let Some(pos) = line.find(key) else {
        return ("", line);
    };
    let rest = &line[pos + key.len()..];
    if let Some(end) = rest.find(']') {
        (&rest[..=end], "")
    } else {
        ("", line)
    }
}

pub(super) fn find_kv<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    line.split_whitespace()
        .find_map(|tok| tok.strip_prefix(key))
}

pub(super) fn format_new_action(act: &str, amt: i32) -> String {
    if amt > 0 {
        format!("{act}({amt})")
    } else {
        act.to_string()
    }
}

pub(super) fn finalize_replay_hand(
    hand: &ReplayHandState,
    tracker: &mut OpponentTracker,
    board: &[Card],
    sd_token: &str,
    bb: i32,
) {
    if hand.opp_acted_pf {
        tracker.record_preflop_positional(hand.hero_player == 1, hand.opp_vpip, hand.opp_pfr);
    }
    let opp_seat = 1 - hand.hero_player;
    let opp_prefix = format!("s{opp_seat}:");
    if !sd_token.is_empty() && board.len() >= 3 {
        let inner = sd_token.trim_start_matches('[').trim_end_matches(']');
        for part in inner.split(',') {
            let trimmed = part.trim();
            if let Some(after_seat) = trimmed.strip_prefix(&opp_prefix) {
                let hole_str = after_seat.split('(').next().unwrap_or("");
                let opp_cards = parse_compact_cards(hole_str);
                if opp_cards.len() == 2 {
                    tracker.record_showdown_hand_detailed(
                        [opp_cards[0], opp_cards[1]],
                        board,
                        hand.opp_raised_river,
                        hand.last_opp_post_bet,
                        hand.last_opp_post_pot,
                    );
                }
            }
        }
    }
    tracker.observe_blind_level(bb);
    tracker.end_hand();
}

pub(super) fn replay_legal_actions(to_call: i32, stack: i32) -> Vec<String> {
    if to_call == 0 {
        if stack <= 0 {
            vec!["check".to_string()]
        } else {
            vec![
                "check".to_string(),
                "bet".to_string(),
                "raise".to_string(),
                "all_in".to_string(),
            ]
        }
    } else if stack > 0 && stack <= to_call {
        vec!["fold".to_string(), "call".to_string()]
    } else {
        vec![
            "fold".to_string(),
            "call".to_string(),
            "raise".to_string(),
            "all_in".to_string(),
        ]
    }
}

pub(super) fn collect_log_files(path: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if path.is_file() {
        files.push(path.to_path_buf());
    } else if path.is_dir()
        && let Ok(rd) = fs::read_dir(path)
    {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().is_some_and(|e| e == "log") {
                files.push(p);
            }
        }
        files.sort();
    }
    files
}
