/*!
 * Live Match Transcript Replay & Policy Regression Harness.
 * Replays `[MATCH_START]`, `[OPP]`, `[GAME]`, and `[HAND]` transcripts through the live
 * decision engine to verify per-street decision agreement and inspect policy/guard diffs.
 */

use std::fs;
use std::path::{Path, PathBuf};

use rand::SeedableRng;
use rand::rngs::SmallRng;

use super::compact::CompactStrategy;
use crate::{
    cfr::{
        OpponentTracker, StrategyLookupIndex, StrategySource, SubgameContext, SubgameRequest,
        SubgameSolver,
    },
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET,
            RAISE_POT, RAISE_THIRD_POT, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN,
        },
        holdem::{Card, RoundHistory},
    },
    live::{LiveDecisionRequest, decide_action_traced_with_rng, parse_card_str},
};

#[derive(Debug, Clone, Copy)]
pub struct ReplayConfig<'a> {
    pub path: &'a str,
    pub strategy_path: &'a str,
    pub enable_subgame: bool,
    pub audit_ev_leaks: bool,
    pub exploit_factor: f64,
    pub seed: u64,
    pub verbose: bool,
}

/** Postflop decision spot audited by `SubgameSolver` showing material EV loss vs best response. */
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayEvLeak {
    pub file_name: String,
    pub hand_id: u64,
    pub street: String,
    pub hole: String,
    pub board: String,
    pub pot: i32,
    pub to_call: i32,
    pub logged_action: String,
    pub best_action: String,
    pub logged_ev_bb: f64,
    pub best_ev_bb: f64,
    pub ev_loss_bb: f64,
    pub old_guards: String,
    pub new_guards: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplaySpotDiff {
    pub file_name: String,
    pub hand_id: u64,
    pub street: String,
    pub hole: String,
    pub board: String,
    pub pot: i32,
    pub to_call: i32,
    pub old_action: String,
    pub new_action: String,
    pub old_guards: String,
    pub new_guards: String,
}

#[derive(Debug, Clone, Default)]
pub struct ReplaySummary {
    pub files: usize,
    pub hands: usize,
    pub total_spots: usize,
    pub matched_class_spots: usize,
    pub per_street_total: [usize; 4],
    pub per_street_matched: [usize; 4],
    pub diffs: Vec<ReplaySpotDiff>,
    pub audited_postflop_spots: usize,
    pub total_ev_loss_bb: f64,
    pub ev_leaks: Vec<ReplayEvLeak>,
}

impl ReplaySummary {
    pub fn merge(&mut self, mut other: Self) {
        self.files += other.files;
        self.hands += other.hands;
        self.total_spots += other.total_spots;
        self.matched_class_spots += other.matched_class_spots;
        for s in 0..4 {
            self.per_street_total[s] += other.per_street_total[s];
            self.per_street_matched[s] += other.per_street_matched[s];
        }
        self.diffs.append(&mut other.diffs);
        self.audited_postflop_spots += other.audited_postflop_spots;
        self.total_ev_loss_bb += other.total_ev_loss_bb;
        self.ev_leaks.append(&mut other.ev_leaks);
    }
}

struct ReplayHandState {
    hand_id: u64,
    history: [RoundHistory; 4],
    hero_player: usize,
    opp_acted_pf: bool,
    opp_vpip: bool,
    opp_pfr: bool,
    opp_raised_river: bool,
    last_opp_post_bet: i32,
    last_opp_post_pot: i32,
    prev_pot: i32,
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
    fn reset_for_hand(&mut self, hand_id: u64, bb: i32) {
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

fn parse_compact_cards(raw: &str) -> Vec<Card> {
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

fn street_name_to_round(s: &str) -> Option<u8> {
    match s {
        "preflop" => Some(ROUND_PREFLOP),
        "flop" => Some(ROUND_FLOP),
        "turn" => Some(ROUND_TURN),
        "river" => Some(ROUND_RIVER),
        _ => None,
    }
}

fn parse_action_token(raw: &str) -> (&str, i32) {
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

fn normalize_action_class(name: &str) -> &'static str {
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

fn map_logged_action_to_u8(name: &str, amt: i32, prev_pot: i32) -> u8 {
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

fn extract_bracket_kv<'a>(line: &'a str, key: &str) -> (&'a str, &'a str) {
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

fn find_kv<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    line.split_whitespace()
        .find_map(|tok| tok.strip_prefix(key))
}

fn format_new_action(act: &str, amt: i32) -> String {
    if amt > 0 {
        format!("{act}({amt})")
    } else {
        act.to_string()
    }
}

fn finalize_replay_hand(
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

fn replay_legal_actions(to_call: i32, stack: i32) -> Vec<String> {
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

struct ReplayRunner<'a, S: StrategySource + ?Sized> {
    file_name: &'a str,
    strategy: &'a S,
    strategy_index: Option<&'a StrategyLookupIndex>,
    enable_subgame: bool,
    audit_ev_leaks: bool,
    exploit_factor: f64,
    tracker: OpponentTracker,
    solver: SubgameSolver,
    solver_ctx: SubgameContext,
    rng: SmallRng,
    bb: i32,
    stack_size: i32,
    hand: ReplayHandState,
    summary: ReplaySummary,
}

fn action_u8_label(a: u8) -> &'static str {
    match a {
        FOLD => "fold",
        CALL_CHECK => "call/check",
        RAISE_MIN => "raise_min",
        RAISE_THIRD_POT => "raise_33%",
        RAISE_HALF_POT => "raise_75%",
        RAISE_POT => "raise_100%",
        RAISE_OVERBET => "raise_150%",
        ALL_IN => "all_in",
        _ => "other",
    }
}

fn find_logged_action_ev(
    legal: &[u8],
    action_evs: &[f64; crate::game::config::HOLDEM_NUM_ACTIONS],
    logged_u8: u8,
) -> Option<f64> {
    if legal.contains(&logged_u8) {
        return Some(action_evs[logged_u8 as usize]);
    }
    if logged_u8 >= RAISE_MIN {
        return legal
            .iter()
            .copied()
            .filter(|&a| a >= RAISE_MIN)
            .min_by_key(|&a| a.abs_diff(logged_u8))
            .map(|a| action_evs[a as usize]);
    }
    None
}

/** Execution options for `replay_match_log_str_with_ev_audit`. */
#[derive(Debug, Clone, Copy)]
pub struct ReplayAuditOpts {
    pub enable_subgame: bool,
    pub audit_ev_leaks: bool,
    pub exploit_factor: f64,
    pub seed: u64,
}

struct PostflopAuditSpot<'a> {
    hole: [Card; 2],
    board: &'a [Card],
    round: u8,
    contributions: [i32; 2],
    raises_this_round: u8,
    street_str: &'a str,
    rest: &'a str,
    pot: i32,
    to_call: i32,
    old_act_raw: &'a str,
    old_u8: u8,
    old_guards: &'a str,
    new_guards: &'a str,
}

impl<S: StrategySource + ?Sized> ReplayRunner<'_, S> {
    fn audit_postflop_ev_spot(&mut self, spot: &PostflopAuditSpot<'_>) {
        let sub_req = SubgameRequest {
            hole: spot.hole,
            board: spot.board,
            round: spot.round,
            my_player: self.hand.hero_player,
            contributions: spot.contributions,
            raises_this_round: spot.raises_this_round,
            ..Default::default()
        }
        .with_tracker(&self.tracker);
        let mut eval_ctx = SubgameContext {
            last_opp_reach: self.solver_ctx.last_opp_reach.clone(),
            last_hero_reach: self.solver_ctx.last_hero_reach.clone(),
            last_solved_posterior: self.solver_ctx.last_solved_posterior.clone(),
            ..SubgameContext::new()
        };
        let report = self.solver.evaluate_root_convergence(
            &sub_req,
            &self.hand.history,
            Some(self.strategy),
            Some(&mut eval_ctx),
        );
        let legal = &report.root_legal[..report.root_legal_len];
        if legal.is_empty() {
            return;
        }
        let Some(logged_ev) = find_logged_action_ev(legal, &report.root_action_evs, spot.old_u8)
        else {
            return;
        };
        let mut best_a = legal[0];
        let mut best_ev = f64::NEG_INFINITY;
        for &a in legal {
            let ev = report.root_action_evs[a as usize];
            if ev > best_ev {
                best_ev = ev;
                best_a = a;
            }
        }
        let bb_f = self.bb.max(1) as f64;
        let ev_loss_bb = ((best_ev - logged_ev) / bb_f).max(0.0);
        self.summary.audited_postflop_spots += 1;
        self.summary.total_ev_loss_bb += ev_loss_bb;
        if ev_loss_bb >= 0.25 {
            self.summary.ev_leaks.push(ReplayEvLeak {
                file_name: self.file_name.to_string(),
                hand_id: self.hand.hand_id,
                street: spot.street_str.to_string(),
                hole: find_kv(spot.rest, "hole=").unwrap_or("-").to_string(),
                board: find_kv(spot.rest, "board=").unwrap_or("-").to_string(),
                pot: spot.pot,
                to_call: spot.to_call,
                logged_action: spot.old_act_raw.to_string(),
                best_action: action_u8_label(best_a).to_string(),
                logged_ev_bb: logged_ev / bb_f,
                best_ev_bb: best_ev / bb_f,
                ev_loss_bb,
                old_guards: spot.old_guards.to_string(),
                new_guards: spot.new_guards.to_string(),
            });
        }
    }

    fn sync_hand(&mut self, hand_id: u64) {
        if hand_id != self.hand.hand_id {
            self.hand.reset_for_hand(hand_id, self.bb);
            self.solver_ctx.reset_hand();
        }
    }

    fn handle_match_start(&mut self, rest: &str) {
        if let Some(b) = find_kv(rest, "blinds=")
            && let Some((_, bb_s)) = b.split_once('/')
            && let Ok(parsed_bb) = bb_s.parse::<i32>()
        {
            self.bb = parsed_bb.max(1);
        }
        if let Some(st) = find_kv(rest, "stack=")
            && let Ok(parsed_st) = st.parse::<i32>()
        {
            self.stack_size = parsed_st.max(self.bb * 2);
            self.solver = self.solver.with_stack_size(self.stack_size);
        }
        self.tracker = OpponentTracker::new();
        self.tracker.set_exploit_factor(self.exploit_factor);
        self.solver_ctx.reset_hand();
        self.hand.reset_for_hand(0, self.bb);
    }

    fn handle_opp_line(&mut self, rest: &str) {
        let Some(h_id) = find_kv(rest, "h=").and_then(|v| v.parse::<u64>().ok()) else {
            return;
        };
        self.sync_hand(h_id);
        let Some(round) = find_kv(rest, "s=").and_then(street_name_to_round) else {
            return;
        };
        let (act_name, amt) = find_kv(rest, "act=").map_or(("check", 0), parse_action_token);
        let pot_after = find_kv(rest, "pot=")
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(self.hand.prev_pot);
        let opp_pot_before = (pot_after - amt).max(self.hand.prev_pot).max(self.bb);
        let act_u8 = map_logged_action_to_u8(act_name, amt, opp_pot_before);
        let facing_bet = round >= ROUND_FLOP && normalize_action_class(act_name) != "check";
        let bet_added = if amt > 0 { amt } else { 0 };
        if round == ROUND_PREFLOP {
            self.hand.opp_acted_pf = true;
            if act_u8 >= RAISE_MIN {
                self.hand.opp_vpip = true;
                self.hand.opp_pfr = true;
            } else if act_u8 == CALL_CHECK && normalize_action_class(act_name) == "call" {
                self.hand.opp_vpip = true;
            }
        } else {
            if round == ROUND_RIVER && act_u8 >= RAISE_MIN {
                self.hand.opp_raised_river = true;
            }
            if act_u8 >= RAISE_MIN && bet_added > 0 {
                self.hand.last_opp_post_bet = bet_added;
                self.hand.last_opp_post_pot = opp_pot_before;
            }
        }
        self.tracker.record_action_street_detailed(
            act_u8,
            round,
            facing_bet,
            bet_added,
            opp_pot_before,
        );
        self.hand.history[(round - 1) as usize].push(act_u8);
        self.hand.prev_pot = pot_after.max(self.hand.prev_pot);
    }

    fn handle_game_line(&mut self, rest: &str) {
        let Some(h_id) = find_kv(rest, "h=").and_then(|v| v.parse::<u64>().ok()) else {
            return;
        };
        self.sync_hand(h_id);
        let Some(street_str) = find_kv(rest, "s=") else {
            return;
        };
        let Some(round) = street_name_to_round(street_str) else {
            return;
        };
        let hole_vec = find_kv(rest, "hole=").map_or_else(Vec::new, parse_compact_cards);
        if hole_vec.len() != 2 {
            return;
        }
        let hole = [hole_vec[0], hole_vec[1]];
        let board = find_kv(rest, "board=").map_or_else(Vec::new, parse_compact_cards);
        let pos = find_kv(rest, "pos=").unwrap_or("SB");
        self.hand.hero_player = usize::from(pos == "BB");
        let pot = find_kv(rest, "pot=")
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(self.bb);
        let to_call = find_kv(rest, "call=")
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(0);
        let stack = find_kv(rest, "stack=")
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(self.stack_size);
        self.bb = find_kv(rest, "bb=")
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(self.bb)
            .max(1);
        let (old_guards, _) = extract_bracket_kv(rest, "guards=");
        let old_act_raw = find_kv(rest, "act=").unwrap_or("check");
        let (old_act_name, old_amt) = parse_action_token(old_act_raw);

        let my_contrib = ((pot - to_call) / 2).max(0);
        let opp_contrib = (pot - my_contrib).max(my_contrib + to_call);
        let contributions = if self.hand.hero_player == 0 {
            [my_contrib, opp_contrib]
        } else {
            [opp_contrib, my_contrib]
        };
        let raises_this_round = self.hand.history[(round - 1) as usize]
            .iter()
            .filter(|&&a| a >= RAISE_MIN)
            .count() as u8;
        let legal = replay_legal_actions(to_call, stack);

        let req = LiveDecisionRequest {
            hole,
            board: &board,
            legal: &legal,
            to_call,
            pot,
            subgame_search: self.enable_subgame,
            history: self.hand.history,
            my_player: self.hand.hero_player,
            contributions,
            raises_this_round,
            active_opponents: 1,
            big_blind: self.bb,
            my_chips: stack,
            opp_chips: None,
            current_bet: to_call,
            seat_position: Some(self.hand.hero_player as u8),
            active_bet_blend: None,
            strategy_index: self.strategy_index,
            solver: Some(&self.solver),
            ..Default::default()
        };
        let (new_act, new_amt, trace) = decide_action_traced_with_rng(
            &req,
            self.strategy,
            &self.tracker,
            Some(&mut self.solver_ctx),
            &mut self.rng,
        );

        let old_cls = normalize_action_class(old_act_name);
        let new_cls = normalize_action_class(&new_act);
        let s_idx = (round - 1) as usize;
        self.summary.total_spots += 1;
        self.summary.per_street_total[s_idx] += 1;
        if old_cls == new_cls {
            self.summary.matched_class_spots += 1;
            self.summary.per_street_matched[s_idx] += 1;
        } else {
            self.summary.diffs.push(ReplaySpotDiff {
                file_name: self.file_name.to_string(),
                hand_id: h_id,
                street: street_str.to_string(),
                hole: find_kv(rest, "hole=").unwrap_or("-").to_string(),
                board: find_kv(rest, "board=").unwrap_or("-").to_string(),
                pot,
                to_call,
                old_action: old_act_raw.to_string(),
                new_action: format_new_action(&new_act, new_amt),
                old_guards: old_guards.to_string(),
                new_guards: format!("{:?}", trace.guard_reasons),
            });
        }

        let old_u8 = map_logged_action_to_u8(old_act_name, old_amt, pot.max(self.hand.prev_pot));
        if self.audit_ev_leaks && round >= ROUND_FLOP && board.len() >= 3 {
            let new_g_str = format!("{:?}", trace.guard_reasons);
            self.audit_postflop_ev_spot(&PostflopAuditSpot {
                hole,
                board: &board,
                round,
                contributions,
                raises_this_round,
                street_str,
                rest,
                pot,
                to_call,
                old_act_raw,
                old_u8,
                old_guards,
                new_guards: &new_g_str,
            });
        }
        self.hand.history[s_idx].push(old_u8);
        self.hand.prev_pot = pot.max(self.hand.prev_pot);
    }

    fn handle_hand_line(&mut self, rest: &str) {
        self.summary.hands += 1;
        let board = find_kv(rest, "board=").map_or_else(Vec::new, parse_compact_cards);
        let (sd_tok, _) = extract_bracket_kv(rest, "sd=");
        finalize_replay_hand(&self.hand, &mut self.tracker, &board, sd_tok, self.bb);
    }
}

/**
 * Deterministically replays a single live match transcript string against `strategy` and returns
 * per-street action agreement counts and spot-level differences.
 */
pub fn replay_match_log_str<S: StrategySource + ?Sized>(
    file_name: &str,
    content: &str,
    strategy: &S,
    strategy_index: Option<&StrategyLookupIndex>,
    enable_subgame: bool,
    exploit_factor: f64,
    seed: u64,
) -> ReplaySummary {
    replay_match_log_str_with_ev_audit(
        file_name,
        content,
        strategy,
        strategy_index,
        ReplayAuditOpts {
            enable_subgame,
            audit_ev_leaks: false,
            exploit_factor,
            seed,
        },
    )
}

/**
 * Deterministically replays a live match transcript with optional `SubgameSolver` postflop
 * EV-leak auditing across every logged Flop/Turn/River decision point.
 */
pub fn replay_match_log_str_with_ev_audit<S: StrategySource + ?Sized>(
    file_name: &str,
    content: &str,
    strategy: &S,
    strategy_index: Option<&StrategyLookupIndex>,
    opts: ReplayAuditOpts,
) -> ReplaySummary {
    let mut tracker = OpponentTracker::new();
    tracker.set_exploit_factor(opts.exploit_factor);
    let mut runner = ReplayRunner {
        file_name,
        strategy,
        strategy_index,
        enable_subgame: opts.enable_subgame,
        audit_ev_leaks: opts.audit_ev_leaks,
        exploit_factor: opts.exploit_factor,
        tracker,
        solver: SubgameSolver::default(),
        solver_ctx: SubgameContext::new(),
        rng: SmallRng::seed_from_u64(opts.seed),
        bb: BIG_BLIND,
        stack_size: 10_000,
        hand: ReplayHandState::default(),
        summary: ReplaySummary {
            files: 1,
            ..Default::default()
        },
    };

    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("[MATCH_START]") {
            runner.handle_match_start(rest);
        } else if let Some(rest) = trimmed.strip_prefix("[OPP]") {
            runner.handle_opp_line(rest);
        } else if let Some(rest) = trimmed.strip_prefix("[GAME]") {
            runner.handle_game_line(rest);
        } else if let Some(rest) = trimmed.strip_prefix("[HAND]") {
            runner.handle_hand_line(rest);
        }
    }

    runner.summary
}

fn collect_log_files(path: &Path) -> Vec<PathBuf> {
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

/** Runs live log transcript replay across a `.log` file or directory and prints a summary report. */
pub fn run_live_log_replay(cfg: &ReplayConfig<'_>) -> ReplaySummary {
    let loaded = CompactStrategy::load_any_if_exists(cfg.strategy_path);
    let strategy = loaded.as_ref().map(|(s, _)| s);
    let strategy_index = loaded.as_ref().map(|(_, idx)| idx);
    let files = collect_log_files(Path::new(cfg.path));

    let mut total = ReplaySummary::default();
    if files.is_empty() {
        println!("[replay] No .log files found at '{}'", cfg.path);
        return total;
    }

    let empty_strat = super::strategy::HoldemStrategy::new();
    for (idx, fp) in files.iter().enumerate() {
        let Ok(content) = fs::read_to_string(fp) else {
            continue;
        };
        let name = fp
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("match.log");
        let file_seed = cfg.seed.wrapping_add((idx as u64 + 1) * 1_009);
        let one = match strategy {
            Some(s) => replay_match_log_str_with_ev_audit(
                name,
                &content,
                s,
                strategy_index,
                ReplayAuditOpts {
                    enable_subgame: cfg.enable_subgame,
                    audit_ev_leaks: cfg.audit_ev_leaks,
                    exploit_factor: cfg.exploit_factor,
                    seed: file_seed,
                },
            ),
            None => replay_match_log_str_with_ev_audit(
                name,
                &content,
                &empty_strat,
                strategy_index,
                ReplayAuditOpts {
                    enable_subgame: cfg.enable_subgame,
                    audit_ev_leaks: cfg.audit_ev_leaks,
                    exploit_factor: cfg.exploit_factor,
                    seed: file_seed,
                },
            ),
        };
        total.merge(one);
    }

    let agree_pct = if total.total_spots > 0 {
        100.0 * total.matched_class_spots as f64 / total.total_spots as f64
    } else {
        0.0
    };
    println!("============================================================");
    println!("     Live Match Transcript Replay Verification              ");
    println!("============================================================");
    println!(
        "Target Path   : {} ({} files, {} hands)",
        cfg.path, total.files, total.hands
    );
    println!("Strategy      : {}", cfg.strategy_path);
    println!(
        "Subgame Mode  : {}",
        if cfg.enable_subgame {
            "Enabled"
        } else {
            "Blueprint"
        }
    );
    println!(
        "Spots         : {} total | {} matched class ({:.1}%) | {} changed",
        total.total_spots,
        total.matched_class_spots,
        agree_pct,
        total.diffs.len()
    );
    let street_labels = ["Preflop", "Flop", "Turn", "River"];
    for s in 0..4 {
        let t = total.per_street_total[s];
        let m = total.per_street_matched[s];
        let pct = if t > 0 {
            100.0 * m as f64 / t as f64
        } else {
            0.0
        };
        println!(
            "  {:<8}    : {:>4}/{:<4} matched ({:>5.1}%)",
            street_labels[s], m, t, pct
        );
    }

    if !total.diffs.is_empty() {
        let max_show = if cfg.verbose {
            total.diffs.len()
        } else {
            20.min(total.diffs.len())
        };
        println!(
            "\n--- Top {max_show} of {} Decision Diffs ---",
            total.diffs.len()
        );
        for d in &total.diffs[..max_show] {
            println!(
                "  {} h={} {:<7} hole={} board={} pot={} call={} | {} {} -> {} {}",
                d.file_name,
                d.hand_id,
                d.street,
                d.hole,
                d.board,
                d.pot,
                d.to_call,
                d.old_action,
                d.old_guards,
                d.new_action,
                d.new_guards
            );
        }
    }
    if total.audited_postflop_spots > 0 {
        total.ev_leaks.sort_by(|a, b| {
            b.ev_loss_bb
                .partial_cmp(&a.ev_loss_bb)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let avg_loss = total.total_ev_loss_bb / total.audited_postflop_spots as f64;
        println!(
            "\n--- Subgame EV Leak Audit ({} postflop spots | Avg Δ={:.2} BB/spot) ---",
            total.audited_postflop_spots, avg_loss
        );
        let top_n = if cfg.verbose {
            total.ev_leaks.len()
        } else {
            10.min(total.ev_leaks.len())
        };
        for l in &total.ev_leaks[..top_n] {
            println!(
                "  -{:.2} BB | {} h={} {:<5} hole={} board={} pot={} call={} | logged={} ({:+.2}BB) vs best={} ({:+.2}BB) {} -> {}",
                l.ev_loss_bb,
                l.file_name,
                l.hand_id,
                l.street,
                l.hole,
                l.board,
                l.pot,
                l.to_call,
                l.logged_action,
                l.logged_ev_bb,
                l.best_action,
                l.best_ev_bb,
                l.old_guards,
                l.new_guards
            );
        }
    }
    println!("============================================================\n");
    total
}
