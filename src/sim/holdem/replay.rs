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
    cfr::{OpponentTracker, StrategyLookupIndex, StrategySource, SubgameContext, SubgameSolver},
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT,
            ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN,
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
    pub exploit_factor: f64,
    pub seed: u64,
    pub verbose: bool,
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
            if prev_pot <= 0 || amt <= 0 || amt * 100 <= prev_pot * 45 {
                RAISE_MIN
            } else if amt * 100 <= prev_pot * 85 {
                RAISE_THIRD_POT
            } else if amt * 10 <= prev_pot * 25 {
                RAISE_HALF_POT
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
    let mut summary = ReplaySummary {
        files: 1,
        ..Default::default()
    };
    let mut tracker = OpponentTracker::new();
    tracker.set_exploit_factor(exploit_factor);
    let mut solver = SubgameSolver::default();
    let mut solver_ctx = SubgameContext::new();
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut bb = BIG_BLIND;
    let mut stack_size = 10_000;
    let mut hand = ReplayHandState::default();

    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("[MATCH_START]") {
            if let Some(b) = find_kv(rest, "blinds=")
                && let Some((_, bb_s)) = b.split_once('/')
                && let Ok(parsed_bb) = bb_s.parse::<i32>()
            {
                bb = parsed_bb.max(1);
            }
            if let Some(st) = find_kv(rest, "stack=")
                && let Ok(parsed_st) = st.parse::<i32>()
            {
                stack_size = parsed_st.max(bb * 2);
                solver = solver.with_stack_size(stack_size);
            }
            tracker = OpponentTracker::new();
            tracker.set_exploit_factor(exploit_factor);
            solver_ctx.reset_hand();
            hand.reset_for_hand(0, bb);
        } else if let Some(rest) = trimmed.strip_prefix("[OPP]") {
            let Some(h_id) = find_kv(rest, "h=").and_then(|v| v.parse::<u64>().ok()) else {
                continue;
            };
            if h_id != hand.hand_id {
                hand.reset_for_hand(h_id, bb);
                solver_ctx.reset_hand();
            }
            let Some(round) = find_kv(rest, "s=").and_then(street_name_to_round) else {
                continue;
            };
            let (act_name, amt) = find_kv(rest, "act=").map_or(("check", 0), parse_action_token);
            let pot_after = find_kv(rest, "pot=")
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(hand.prev_pot);
            let opp_pot_before = (pot_after - amt).max(hand.prev_pot).max(bb);
            let act_u8 = map_logged_action_to_u8(act_name, amt, opp_pot_before);
            let facing_bet = round >= ROUND_FLOP && normalize_action_class(act_name) != "check";
            let bet_added = if amt > 0 { amt } else { 0 };
            if round == ROUND_PREFLOP {
                hand.opp_acted_pf = true;
                if act_u8 >= RAISE_MIN {
                    hand.opp_vpip = true;
                    hand.opp_pfr = true;
                } else if act_u8 == CALL_CHECK && normalize_action_class(act_name) == "call" {
                    hand.opp_vpip = true;
                }
            } else {
                if round == ROUND_RIVER && act_u8 >= RAISE_MIN {
                    hand.opp_raised_river = true;
                }
                if act_u8 >= RAISE_MIN && bet_added > 0 {
                    hand.last_opp_post_bet = bet_added;
                    hand.last_opp_post_pot = opp_pot_before;
                }
            }
            tracker.record_action_street_detailed(
                act_u8,
                round,
                facing_bet,
                bet_added,
                opp_pot_before,
            );
            hand.history[(round - 1) as usize].push(act_u8);
            hand.prev_pot = pot_after.max(hand.prev_pot);
        } else if let Some(rest) = trimmed.strip_prefix("[GAME]") {
            let Some(h_id) = find_kv(rest, "h=").and_then(|v| v.parse::<u64>().ok()) else {
                continue;
            };
            if h_id != hand.hand_id {
                hand.reset_for_hand(h_id, bb);
                solver_ctx.reset_hand();
            }
            let Some(street_str) = find_kv(rest, "s=") else {
                continue;
            };
            let Some(round) = street_name_to_round(street_str) else {
                continue;
            };
            let hole_vec = find_kv(rest, "hole=").map_or_else(Vec::new, parse_compact_cards);
            if hole_vec.len() != 2 {
                continue;
            }
            let hole = [hole_vec[0], hole_vec[1]];
            let board = find_kv(rest, "board=").map_or_else(Vec::new, parse_compact_cards);
            let pos = find_kv(rest, "pos=").unwrap_or("SB");
            hand.hero_player = usize::from(pos == "BB");
            let pot = find_kv(rest, "pot=")
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(bb);
            let to_call = find_kv(rest, "call=")
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(0);
            let stack = find_kv(rest, "stack=")
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(stack_size);
            bb = find_kv(rest, "bb=")
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(bb)
                .max(1);
            let (old_guards, _) = extract_bracket_kv(rest, "guards=");
            let old_act_raw = find_kv(rest, "act=").unwrap_or("check");
            let (old_act_name, old_amt) = parse_action_token(old_act_raw);

            let my_contrib = ((pot - to_call) / 2).max(0);
            let opp_contrib = (pot - my_contrib).max(my_contrib + to_call);
            let contributions = if hand.hero_player == 0 {
                [my_contrib, opp_contrib]
            } else {
                [opp_contrib, my_contrib]
            };
            let raises_this_round = hand.history[(round - 1) as usize]
                .iter()
                .filter(|&&a| a >= RAISE_MIN)
                .count() as u8;
            let legal: &[String] = if to_call == 0 {
                if stack <= 0 {
                    &["check".to_string()]
                } else {
                    &[
                        "check".to_string(),
                        "bet".to_string(),
                        "raise".to_string(),
                        "all_in".to_string(),
                    ]
                }
            } else if stack > 0 && stack <= to_call {
                &["fold".to_string(), "call".to_string()]
            } else {
                &[
                    "fold".to_string(),
                    "call".to_string(),
                    "raise".to_string(),
                    "all_in".to_string(),
                ]
            };

            let req = LiveDecisionRequest {
                hole,
                board: &board,
                legal,
                to_call,
                pot,
                subgame_search: enable_subgame,
                history: hand.history,
                my_player: hand.hero_player,
                contributions,
                raises_this_round,
                active_opponents: 1,
                big_blind: bb,
                my_chips: stack,
                opp_chips: None,
                current_bet: to_call,
                seat_position: Some(hand.hero_player as u8),
                active_bet_blend: None,
                strategy_index,
                solver: Some(&solver),
            };
            let (new_act, new_amt, trace) = decide_action_traced_with_rng(
                &req,
                strategy,
                &tracker,
                Some(&mut solver_ctx),
                &mut rng,
            );

            let old_cls = normalize_action_class(old_act_name);
            let new_cls = normalize_action_class(&new_act);
            let s_idx = (round - 1) as usize;
            summary.total_spots += 1;
            summary.per_street_total[s_idx] += 1;
            if old_cls == new_cls {
                summary.matched_class_spots += 1;
                summary.per_street_matched[s_idx] += 1;
            } else {
                summary.diffs.push(ReplaySpotDiff {
                    file_name: file_name.to_string(),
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

            let old_u8 = map_logged_action_to_u8(old_act_name, old_amt, pot.max(hand.prev_pot));
            hand.history[s_idx].push(old_u8);
            hand.prev_pot = pot.max(hand.prev_pot);
        } else if let Some(rest) = trimmed.strip_prefix("[HAND]") {
            summary.hands += 1;
            let board = find_kv(rest, "board=").map_or_else(Vec::new, parse_compact_cards);
            let (sd_tok, _) = extract_bracket_kv(rest, "sd=");
            finalize_replay_hand(&hand, &mut tracker, &board, sd_tok, bb);
        }
    }

    summary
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
            Some(s) => replay_match_log_str(
                name,
                &content,
                s,
                strategy_index,
                cfg.enable_subgame,
                cfg.exploit_factor,
                file_seed,
            ),
            None => replay_match_log_str(
                name,
                &content,
                &empty_strat,
                strategy_index,
                cfg.enable_subgame,
                cfg.exploit_factor,
                file_seed,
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
    println!("============================================================\n");
    total
}
