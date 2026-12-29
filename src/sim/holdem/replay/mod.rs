/*!
 * Live Match Transcript Replay & Policy Regression Harness.
 * Replays `[MATCH_START]`, `[OPP]`, `[GAME]`, and `[HAND]` transcripts through the live
 * decision engine to verify per-street decision agreement and inspect policy/guard diffs.
 */

mod ev_audit;
mod parser;

pub use ev_audit::{ReplayAuditOpts, ReplayEvLeak};

use std::fs;
use std::path::Path;

use rand::SeedableRng;
use rand::rngs::SmallRng;

use super::compact::CompactStrategy;
use crate::{
    cfr::{
        GuardSet, OpponentTracker, StrategyLookupIndex, StrategySource, SubgameContext,
        SubgameSolver,
    },
    game::config::{BIG_BLIND, CALL_CHECK, RAISE_MIN, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER},
    live::{
        LiveDecisionRequest, decide_action_traced_with_rng, decision::normalize_uncallable_bet,
    },
};
use ev_audit::{AuditEnv, PostflopAuditSpot, audit_postflop_ev_spot};
use parser::{
    ReplayHandState, collect_log_files, extract_bracket_kv, finalize_replay_hand, find_kv,
    format_new_action, map_logged_action_to_u8, normalize_action_class, parse_action_token,
    parse_compact_cards, replay_legal_actions, street_name_to_round,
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
    pub disabled_guards: GuardSet,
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
    pub old_source: String,
    pub old_dec: String,
    pub new_source: String,
    pub new_dec: String,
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
    pub new_total_ev_loss_bb: f64,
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
        self.new_total_ev_loss_bb += other.new_total_ev_loss_bb;
        self.ev_leaks.append(&mut other.ev_leaks);
    }
}

struct ReplayRunner<'a, S: StrategySource + ?Sized> {
    file_name: &'a str,
    strategy: &'a S,
    strategy_index: Option<&'a StrategyLookupIndex>,
    enable_subgame: bool,
    audit_ev_leaks: bool,
    exploit_factor: f64,
    disabled_guards: GuardSet,
    tracker: OpponentTracker,
    solver: SubgameSolver,
    solver_ctx: SubgameContext,
    rng: SmallRng,
    bb: i32,
    stack_size: i32,
    hand: ReplayHandState,
    summary: ReplaySummary,
}

impl<S: StrategySource + ?Sized> ReplayRunner<'_, S> {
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
        self.tracker.set_disabled_guard_set(self.disabled_guards);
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
        let old_source = find_kv(rest, "src=").unwrap_or("bp");
        let old_dec = find_kv(rest, "dec=").unwrap_or(old_source);
        let old_act_raw = find_kv(rest, "act=").unwrap_or("check");
        let (old_act_name, old_amt) = parse_action_token(old_act_raw);

        let (eff_to_call, eff_pot) = normalize_uncallable_bet(to_call, pot, stack);
        let my_contrib = ((eff_pot - eff_to_call) / 2).max(0);
        let opp_contrib = (eff_pot - my_contrib).max(my_contrib + eff_to_call);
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
                pot: eff_pot,
                to_call: eff_to_call,
                old_source: old_source.to_string(),
                old_dec: old_dec.to_string(),
                new_source: trace.source.as_str().to_string(),
                new_dec: trace.decision_maker_str().to_string(),
                old_action: old_act_raw.to_string(),
                new_action: format_new_action(&new_act, new_amt),
                old_guards: old_guards.to_string(),
                new_guards: format!("{:?}", trace.guard_reasons),
            });
        }

        let old_u8 = map_logged_action_to_u8(old_act_name, old_amt, pot.max(self.hand.prev_pot));
        if self.audit_ev_leaks && round >= ROUND_FLOP && board.len() >= 3 {
            let new_g_str = format!("{:?}", trace.guard_reasons);
            let env = AuditEnv {
                file_name: self.file_name,
                strategy: self.strategy,
                tracker: &self.tracker,
                solver: &self.solver,
                solver_ctx: &self.solver_ctx,
                hand: &self.hand,
                bb: self.bb,
            };
            audit_postflop_ev_spot(
                &env,
                &mut self.summary,
                &PostflopAuditSpot {
                    hole,
                    board: &board,
                    round,
                    contributions,
                    raises_this_round,
                    street_str,
                    rest,
                    pot: eff_pot,
                    to_call: eff_to_call,
                    old_act_raw,
                    old_u8,
                    new_u8: trace.final_action,
                    old_guards,
                    new_guards: &new_g_str,
                },
            );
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
            disabled_guards: GuardSet::EMPTY,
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
    tracker.set_disabled_guard_set(opts.disabled_guards);
    let mut runner = ReplayRunner {
        file_name,
        strategy,
        strategy_index,
        enable_subgame: opts.enable_subgame,
        audit_ev_leaks: opts.audit_ev_leaks,
        exploit_factor: opts.exploit_factor,
        disabled_guards: opts.disabled_guards,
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

fn print_replay_summary_report(cfg: &ReplayConfig<'_>, total: &mut ReplaySummary) {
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
                "  {} h={} {:<7} hole={} board={} pot={} call={} | [{}/{}] {} {} -> [{}/{}] {} {}",
                d.file_name,
                d.hand_id,
                d.street,
                d.hole,
                d.board,
                d.pot,
                d.to_call,
                d.old_source,
                d.old_dec,
                d.old_action,
                d.old_guards,
                d.new_source,
                d.new_dec,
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
        let new_avg_loss = total.new_total_ev_loss_bb / total.audited_postflop_spots as f64;
        let gain = avg_loss - new_avg_loss;
        println!(
            "\n--- Subgame EV Leak Audit ({} postflop spots | Logged Avg Δ={avg_loss:.3} BB/spot | New Avg Δ={new_avg_loss:.3} BB/spot | Δ={gain:+.3} BB/spot) ---",
            total.audited_postflop_spots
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
        let opts = ReplayAuditOpts {
            enable_subgame: cfg.enable_subgame,
            audit_ev_leaks: cfg.audit_ev_leaks,
            exploit_factor: cfg.exploit_factor,
            seed: file_seed,
            disabled_guards: cfg.disabled_guards,
        };
        let one = match strategy {
            Some(s) => replay_match_log_str_with_ev_audit(name, &content, s, strategy_index, opts),
            None => replay_match_log_str_with_ev_audit(
                name,
                &content,
                &empty_strat,
                strategy_index,
                opts,
            ),
        };
        total.merge(one);
    }

    print_replay_summary_report(cfg, &mut total);
    total
}
