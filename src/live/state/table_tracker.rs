use std::collections::HashMap;

use serde_json::Value;

use super::{
    board_len_to_round_idx, extract_blind_flags, extract_player_bet, extract_player_chips,
    extract_player_id, extract_player_profile_key, is_player_eliminated, is_player_folded,
    parse_cards_array, resolve_blinds, snapshot::resolve_all_seat_positions,
};
use crate::{
    cfr::{OpponentTracker, PF6_ALL_IN, PF6_CALL, PF6_RAISE, Preflop6MaxLine},
    game::{
        config::{ALLIN_GUARD_BB_MULT, BIG_BLIND, SMALL_BLIND},
        holdem::{
            ALL_IN, CALL_CHECK, Card, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT,
            RoundHistory,
        },
    },
    live::parse_json_i32,
};

fn visit_showdown_opponents(
    state: &Value,
    player_id: &str,
    river_history: &RoundHistory,
    last_opp_bet: i32,
    mut on_opp: impl FnMut(&Value, &str, [Card; 2], bool, bool, i32, i32),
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
            is_hu,
            hu_opp_raised_river,
            last_opp_bet,
            pot_showdown,
        );
    }
    let _ = &b_cards;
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
    let b_cards = parse_cards_array(state.get("board"));
    visit_showdown_opponents(
        state,
        player_id,
        river_history,
        last_opp_bet,
        |p, p_id, hole, is_hu, hu_opp_raised_river, last_bet, pot_showdown| {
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
                        &b_cards,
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
    let b_cards = parse_cards_array(state.get("board"));
    visit_showdown_opponents(
        state,
        player_id,
        river_history,
        last_opp_bet,
        |_, _, hole, _, hu_opp_raised_river, last_bet, pot_showdown| {
            tracker.record_showdown_hand_detailed(
                hole,
                &b_cards,
                hu_opp_raised_river,
                last_bet,
                pot_showdown,
            );
        },
    );
}

/** In-place per-opponent multiway & 6-max hand state tracking */
#[derive(Debug, Clone, Default)]
pub struct OppHandState {
    pub last_bet: i32,
    pub is_folded: bool,
    pub is_allin: bool,
    pub is_sb: bool,
    pub acted_pf: bool,
    pub pf_vpip: bool,
    pub pf_pfr: bool,
    pub pf_raises_made: u8,
    pub faced_3bet_recorded: bool,
    pub initialized: bool,
    pub seat_pos: Option<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct LiveTableTracker {
    pub hand_id: u64,
    pub round_idx: usize,
    pub street_max_bet: i32,
    pub pf_raise_count: u8,
    pub my_last_bet: i32,
    pub last_player_count: usize,
    pub opp_states: HashMap<String, OppHandState>,
    pub big_blind: i32,
    pub small_blind: i32,
    pub pf_6max_line: Preflop6MaxLine,
    pub hero_seat_pos: Option<u8>,
    pub last_pf_aggressor_seat: Option<u8>,
    pub seat_positions: HashMap<String, u8>,
}

fn classify_live_bet_action(
    delta: i32,
    total_bet: i32,
    pot: i32,
    bb: i32,
    round: u8,
    is_pf_open: bool,
    is_allin: bool,
) -> u8 {
    if is_allin || delta >= (bb * ALLIN_GUARD_BB_MULT).max(1) {
        return ALL_IN;
    }
    if is_pf_open {
        if total_bet * 4 <= bb * 11 {
            return RAISE_MIN;
        } else if total_bet * 4 <= bb * 13 {
            return RAISE_THIRD_POT;
        } else if total_bet * 2 <= bb * 9 {
            return RAISE_HALF_POT;
        }
    }
    let thresh = (bb * ALLIN_GUARD_BB_MULT).max(bb * 2);
    let b =
        crate::live::protocol::pseudo_harmonic_action_weights_for_round(delta, pot, thresh, round);
    if b.low_weight >= 0.5 {
        b.low_action
    } else {
        b.high_action
    }
}

fn record_facing_3bet_once(
    tracker: &mut OpponentTracker,
    st: &mut OppHandState,
    round_idx: usize,
    pf_raise_count: u8,
    folded: bool,
) {
    if round_idx == 0 && st.pf_pfr && pf_raise_count >= 2 && !st.faced_3bet_recorded {
        tracker.record_facing_3bet(folded);
        st.faced_3bet_recorded = true;
    }
}

impl LiveTableTracker {
    pub fn new() -> Self {
        Self {
            big_blind: BIG_BLIND,
            small_blind: SMALL_BLIND,
            ..Default::default()
        }
    }

    pub fn reset_hand(&mut self, hand_id: u64) {
        self.hand_id = hand_id;
        self.round_idx = 0;
        self.street_max_bet = 0;
        self.pf_raise_count = 0;
        self.my_last_bet = 0;
        self.last_player_count = 0;
        self.opp_states.clear();
        self.pf_6max_line = Preflop6MaxLine::new();
        self.hero_seat_pos = None;
        self.last_pf_aggressor_seat = None;
        self.seat_positions.clear();
    }

    fn advance_street(
        &mut self,
        players: &[Value],
        my_player_id: &str,
        trackers: &mut HashMap<String, OpponentTracker>,
        new_round_idx: usize,
        pot: i32,
    ) {
        let prev_round_num = (self.round_idx + 1) as u8;
        /* Resolve preflop folds or calls that occurred right as the server dealt the next street */
        for p in players {
            let p_id = extract_player_id(p);
            if p_id.eq_ignore_ascii_case(my_player_id) {
                continue;
            }
            let opp_key = extract_player_profile_key(p, p_id).to_string();
            if opp_key.is_empty() {
                continue;
            }
            let Some(st) = self.opp_states.get_mut(&opp_key) else {
                continue;
            };
            if st.is_folded {
                continue;
            }
            let now_folded =
                is_player_eliminated(p, extract_player_chips(p), extract_player_bet(p))
                    || is_player_folded(p);
            let tracker = trackers.entry(opp_key).or_default();
            if now_folded {
                let facing_bet = self.street_max_bet > st.last_bet;
                tracker.record_action_street_detailed(FOLD, prev_round_num, facing_bet, 0, pot);
                if self.round_idx == 0 {
                    st.acted_pf = true;
                }
                record_facing_3bet_once(tracker, st, self.round_idx, self.pf_raise_count, true);
                st.is_folded = true;
            } else if !st.is_allin && st.last_bet < self.street_max_bet {
                let delta = self.street_max_bet - st.last_bet;
                if self.round_idx == 0 {
                    st.acted_pf = true;
                    st.pf_vpip = true;
                    record_facing_3bet_once(
                        tracker,
                        st,
                        self.round_idx,
                        self.pf_raise_count,
                        false,
                    );
                    if let Some(seat_pos) = st.seat_pos {
                        self.pf_6max_line.push(seat_pos, PF6_CALL);
                    }
                }
                tracker.record_action_street_detailed(CALL_CHECK, prev_round_num, true, delta, pot);
            }
        }
        if self.round_idx == 0
            && self.street_max_bet > 0
            && self.my_last_bet < self.street_max_bet
            && let Some(hero_pos) = self.hero_seat_pos
            && let Some(hero_p) = players
                .iter()
                .find(|p| extract_player_id(p).eq_ignore_ascii_case(my_player_id))
            && !is_player_eliminated(
                hero_p,
                extract_player_chips(hero_p),
                extract_player_bet(hero_p),
            )
            && !is_player_folded(hero_p)
        {
            self.pf_6max_line.push(hero_pos, PF6_CALL);
        }
        if players.len() > 2 && self.round_idx >= 1 && self.street_max_bet == 0 {
            for (name, st) in &self.opp_states {
                if !st.is_folded && !st.is_allin {
                    trackers
                        .entry(name.clone())
                        .or_default()
                        .record_action_street_detailed(CALL_CHECK, prev_round_num, false, 0, pot);
                }
            }
        }
        for st in self.opp_states.values_mut() {
            st.last_bet = 0;
        }
        self.my_last_bet = 0;
        self.street_max_bet = 0;
        self.round_idx = new_round_idx;
    }

    fn sync_hero_bet(&mut self, players: &[Value], my_player_id: &str, bb: i32, sb: i32) {
        for p in players {
            if !extract_player_id(p).eq_ignore_ascii_case(my_player_id) {
                continue;
            }
            let my_bet = extract_player_bet(p);
            let (is_sb, is_bb) = extract_blind_flags(p);
            if self.round_idx == 0
                && self.my_last_bet == 0
                && ((is_sb && my_bet <= sb) || (is_bb && my_bet <= bb))
            {
                self.my_last_bet = my_bet;
                self.street_max_bet = self.street_max_bet.max(my_bet);
            }
            if my_bet > self.my_last_bet {
                if my_bet > self.street_max_bet {
                    if self.round_idx == 0 {
                        self.pf_raise_count = self.pf_raise_count.saturating_add(1);
                    }
                    self.street_max_bet = my_bet;
                }
                self.my_last_bet = my_bet;
            }
        }
    }

    fn observe_multiway_opponents(
        &mut self,
        players: &[Value],
        my_player_id: &str,
        trackers: &mut HashMap<String, OpponentTracker>,
        profiles_path: Option<&str>,
        pot: i32,
    ) {
        for p in players {
            self.observe_single_opponent(p, my_player_id, trackers, profiles_path, pot);
        }
    }

    fn observe_single_opponent(
        &mut self,
        p: &Value,
        my_player_id: &str,
        trackers: &mut HashMap<String, OpponentTracker>,
        profiles_path: Option<&str>,
        pot: i32,
    ) {
        let p_id = extract_player_id(p);
        if p_id.eq_ignore_ascii_case(my_player_id) {
            return;
        }
        let opp_key = extract_player_profile_key(p, p_id).to_string();
        if opp_key.is_empty() {
            return;
        }
        let bb = self.big_blind.max(1);
        if !trackers.contains_key(&opp_key) {
            let loaded =
                profiles_path.and_then(|path| OpponentTracker::load_profile(path, &opp_key));
            trackers.insert(opp_key.clone(), loaded.unwrap_or_default());
        }
        let tracker = trackers.entry(opp_key.clone()).or_default();
        tracker.observe_blind_level(bb);

        let p_bet = extract_player_bet(p);
        let p_chips = extract_player_chips(p);
        let (is_sb, is_bb) = extract_blind_flags(p);
        let now_folded = is_player_eliminated(p, p_chips, p_bet) || is_player_folded(p);
        let now_allin = p_chips == Some(0) && p_bet > 0;

        let mut st = self
            .opp_states
            .remove(&opp_key)
            .unwrap_or_else(|| OppHandState {
                is_sb,
                ..Default::default()
            });
        st.is_sb = is_sb;

        if !st.initialized {
            self.init_opponent_preflop_bet(&mut st, p_bet, is_sb, is_bb);
        }

        if !st.is_folded && now_folded {
            let facing_bet = self.street_max_bet > st.last_bet;
            tracker.record_action_street_detailed(
                FOLD,
                (self.round_idx + 1) as u8,
                facing_bet,
                0,
                pot,
            );
            if self.round_idx == 0 {
                st.acted_pf = true;
            }
            record_facing_3bet_once(tracker, &mut st, self.round_idx, self.pf_raise_count, true);
            st.is_folded = true;
        } else if p_bet > st.last_bet {
            self.record_opponent_bet_action(tracker, &mut st, p_bet, pot, now_allin);
        }
        st.is_allin = now_allin;
        self.opp_states.insert(opp_key, st);
    }

    fn record_opponent_bet_action(
        &mut self,
        tracker: &mut OpponentTracker,
        st: &mut OppHandState,
        p_bet: i32,
        pot: i32,
        now_allin: bool,
    ) {
        let bb = self.big_blind.max(1);
        let delta = p_bet - st.last_bet;
        let round_num = (self.round_idx + 1) as u8;
        let facing_bet = self.street_max_bet > st.last_bet;
        if p_bet > self.street_max_bet {
            if self.round_idx == 0 {
                self.pf_raise_count = self.pf_raise_count.saturating_add(1);
                record_facing_3bet_once(tracker, st, self.round_idx, self.pf_raise_count, false);
                st.acted_pf = true;
                st.pf_vpip = true;
                st.pf_pfr = true;
                st.pf_raises_made = st.pf_raises_made.saturating_add(1);
            }
            let is_pf_open = self.round_idx == 0 && self.pf_raise_count == 1;
            let pre_bet_pot = (pot - delta).max(bb);
            let act = classify_live_bet_action(
                delta,
                p_bet,
                pre_bet_pot,
                bb,
                round_num,
                is_pf_open,
                now_allin,
            );
            tracker.record_action_street_detailed(act, round_num, facing_bet, delta, pre_bet_pot);
            self.street_max_bet = p_bet;
        } else {
            if self.round_idx == 0 {
                st.acted_pf = true;
                st.pf_vpip = true;
                record_facing_3bet_once(tracker, st, self.round_idx, self.pf_raise_count, false);
            }
            tracker.record_action_street_detailed(CALL_CHECK, round_num, facing_bet, delta, pot);
        }
        st.last_bet = p_bet;
    }

    fn init_opponent_preflop_bet(
        &mut self,
        st: &mut OppHandState,
        p_bet: i32,
        is_sb: bool,
        is_bb: bool,
    ) {
        let bb = self.big_blind.max(1);
        let sb = self.small_blind.max(1);
        if self.round_idx == 0 {
            if (is_sb && p_bet <= sb) || (is_bb && p_bet <= bb) {
                st.last_bet = p_bet;
                self.street_max_bet = self.street_max_bet.max(bb);
            } else if p_bet > 0 {
                st.last_bet = if is_sb {
                    sb.min(p_bet)
                } else if is_bb {
                    bb.min(p_bet)
                } else {
                    0
                };
                self.street_max_bet = self.street_max_bet.max(bb);
            }
        }
        st.initialized = true;
    }

    /** Observe any WebSocket table update (even when not Hero's turn) so every 6-max
     * opponent's actions, folds, 3-bet responses, and hand participation are tracked individually. */
    pub fn observe_state(
        &mut self,
        state: &Value,
        my_player_id: &str,
        trackers: &mut HashMap<String, OpponentTracker>,
        profiles_path: Option<&str>,
    ) -> usize {
        let Some(players) = state.get("players").and_then(|v| v.as_array()) else {
            return 0;
        };
        let player_count = players.len();
        self.last_player_count = player_count;

        let board_len = state
            .get("board")
            .and_then(|v| v.as_array())
            .map_or(0, std::vec::Vec::len);
        let new_round_idx = board_len_to_round_idx(board_len);
        let pot = parse_json_i32(state.get("pot"));
        let mut sb_posted = 0i32;
        let mut bb_posted = 0i32;
        let mut nonzero_bets = Vec::new();
        for p in players {
            let bet = extract_player_bet(p);
            if bet > 0 {
                nonzero_bets.push(bet);
            }
            let (is_sb, is_bb) = extract_blind_flags(p);
            if is_sb && bet > 0 {
                sb_posted = bet;
            }
            if is_bb && bet > 0 {
                bb_posted = bet;
            }
        }
        let (resolved_bb, resolved_sb) = resolve_blinds(
            state,
            board_len == 0,
            sb_posted,
            bb_posted,
            &nonzero_bets,
            pot,
            self.big_blind,
        );
        if resolved_bb > 0 {
            self.big_blind = resolved_bb;
        }
        self.small_blind = if resolved_sb > 0 {
            resolved_sb
        } else {
            (self.big_blind / 2).max(1)
        };
        let bb = self.big_blind.max(1);
        let sb = self.small_blind.max(1);

        if new_round_idx > self.round_idx {
            self.advance_street(players, my_player_id, trackers, new_round_idx, pot);
        }

        if player_count <= 2 {
            for p in players {
                let p_id = extract_player_id(p);
                if p_id.eq_ignore_ascii_case(my_player_id) {
                    continue;
                }
                let opp_key = extract_player_profile_key(p, p_id).to_string();
                if !opp_key.is_empty() {
                    let (is_sb, _) = extract_blind_flags(p);
                    self.opp_states
                        .entry(opp_key)
                        .or_insert_with(|| OppHandState {
                            is_sb,
                            initialized: true,
                            ..Default::default()
                        });
                }
            }
            return player_count;
        }

        /* First sync seat positions and detect preflop bet increases for 6-max line tracking. */
        let track_pf6 = self.round_idx == 0 && player_count >= 3;
        let prev_pf_max_bet = self.street_max_bet.max(bb);
        let mut prev_opp_bets: HashMap<String, i32> = HashMap::new();
        let mut prev_hero_bet = self.my_last_bet;
        if track_pf6 {
            let resolved_seats = resolve_all_seat_positions(state, players, my_player_id);
            let hero_lc = my_player_id.to_ascii_lowercase();
            self.seat_positions.clear();
            for (p_id_lc, prof_key, pos) in resolved_seats {
                if p_id_lc == hero_lc {
                    self.hero_seat_pos = Some(pos);
                } else if !prof_key.is_empty() {
                    self.seat_positions.insert(prof_key, pos);
                }
            }
            for p in players {
                let p_id = extract_player_id(p);
                let p_bet = extract_player_bet(p);
                let (is_sb, is_bb) = extract_blind_flags(p);
                if p_id.eq_ignore_ascii_case(my_player_id) {
                    if prev_hero_bet == 0 && ((is_sb && p_bet <= sb) || (is_bb && p_bet <= bb)) {
                        prev_hero_bet = p_bet;
                    }
                    continue;
                }
                let opp_key = extract_player_profile_key(p, p_id);
                if opp_key.is_empty() {
                    continue;
                }
                let prev_b = self.opp_states.get(opp_key).map_or_else(
                    || {
                        if is_sb {
                            sb.min(p_bet)
                        } else if is_bb {
                            bb.min(p_bet)
                        } else {
                            0
                        }
                    },
                    |st| st.last_bet,
                );
                prev_opp_bets.insert(opp_key.to_string(), prev_b);
            }
        }

        /* First sync Hero's own bet so street_max_bet and pf_raise_count stay accurate */
        self.sync_hero_bet(players, my_player_id, bb, sb);
        /* Record each individual 6-max opponent into their own OpponentTracker */
        self.observe_multiway_opponents(players, my_player_id, trackers, profiles_path, pot);

        if track_pf6 {
            self.append_new_pf6_events(
                players,
                my_player_id,
                prev_pf_max_bet,
                prev_hero_bet,
                &prev_opp_bets,
            );
        }

        player_count
    }

    fn append_new_pf6_events(
        &mut self,
        players: &[Value],
        my_player_id: &str,
        prev_max_bet: i32,
        prev_hero_bet: i32,
        prev_opp_bets: &HashMap<String, i32>,
    ) {
        let bb = self.big_blind.max(1);
        /* (p_bet, had_prior_bet, seat_pos, is_allin, est_stack) */
        let mut pending: Vec<(i32, bool, u8, bool, i32)> = Vec::new();
        for p in players {
            let p_id = extract_player_id(p);
            let p_bet = extract_player_bet(p);
            let p_chips = extract_player_chips(p);
            let is_allin = p_chips == Some(0) && p_bet > 0;
            let est_stack = p_chips.unwrap_or(0).max(0).saturating_add(p_bet.max(0));
            if p_id.eq_ignore_ascii_case(my_player_id) {
                if let Some(seat_pos) = self.hero_seat_pos
                    && p_bet > prev_hero_bet
                {
                    pending.push((p_bet, prev_hero_bet > 0, seat_pos, is_allin, est_stack));
                }
                continue;
            }
            let opp_key = extract_player_profile_key(p, p_id);
            if let Some(&seat_pos) = self.seat_positions.get(opp_key) {
                if let Some(st) = self.opp_states.get_mut(opp_key) {
                    st.seat_pos = Some(seat_pos);
                }
                let prev_b = prev_opp_bets.get(opp_key).copied().unwrap_or(0);
                if p_bet > prev_b {
                    pending.push((p_bet, prev_b > 0, seat_pos, is_allin, est_stack));
                }
            }
        }
        pending
            .sort_unstable_by_key(|&(bet, had_prior, seat_pos, _, _)| (bet, had_prior, seat_pos));
        let mut running_max = prev_max_bet.max(bb);
        for (bet, _, seat_pos, is_allin, est_stack) in pending {
            let act = if bet > running_max {
                let looks_jam =
                    is_allin || (est_stack > 0 && bet * 100 >= est_stack * 55 && bet >= bb * 10);
                running_max = bet;
                self.last_pf_aggressor_seat = Some(seat_pos);
                if looks_jam { PF6_ALL_IN } else { PF6_RAISE }
            } else {
                PF6_CALL
            };
            self.pf_6max_line.push(seat_pos, act);
        }
    }

    pub fn finalize_hand(
        &mut self,
        trackers: &mut HashMap<String, OpponentTracker>,
        fallback_opp_name: &str,
    ) {
        let multiway_positional = self.last_player_count > 2;
        let mut finalized = std::collections::HashSet::with_capacity(self.opp_states.len() + 1);
        for (name, st) in self.opp_states.drain() {
            if let Some(t) = trackers.get_mut(&name) {
                if multiway_positional && st.acted_pf {
                    t.record_preflop_positional(st.is_sb, st.pf_vpip, st.pf_pfr);
                }
                t.end_hand();
            }
            finalized.insert(name);
        }
        if !fallback_opp_name.is_empty()
            && !finalized.contains(fallback_opp_name)
            && let Some(t) = trackers.get_mut(fallback_opp_name)
        {
            t.end_hand();
        }
        self.round_idx = 0;
        self.street_max_bet = 0;
        self.pf_raise_count = 0;
        self.my_last_bet = 0;
        self.last_player_count = 0;
        self.pf_6max_line = Preflop6MaxLine::new();
        self.hero_seat_pos = None;
        self.last_pf_aggressor_seat = None;
        self.seat_positions.clear();
    }
}
