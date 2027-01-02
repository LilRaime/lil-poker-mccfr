/*! Postflop `SubgameSolver` EV-Leak Auditing for Live Match Transcripts */

use super::{
    ReplaySummary,
    parser::{ReplayHandState, find_kv},
};
use crate::{
    cfr::{
        GuardSet, OpponentTracker, StrategySource, SubgameContext, SubgameRequest, SubgameSolver,
    },
    game::{
        config::{
            ALL_IN, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET,
            RAISE_POT, RAISE_THIRD_POT,
        },
        holdem::Card,
    },
};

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

/** Execution options for `replay_match_log_str_with_ev_audit`. */
#[derive(Debug, Clone, Copy, Default)]
pub struct ReplayAuditOpts {
    pub enable_subgame: bool,
    pub audit_ev_leaks: bool,
    pub exploit_factor: f64,
    pub seed: u64,
    pub disabled_guards: GuardSet,
}

pub(super) struct PostflopAuditSpot<'a> {
    pub hole: [Card; 2],
    pub board: &'a [Card],
    pub round: u8,
    pub contributions: [i32; 2],
    pub raises_this_round: u8,
    pub street_str: &'a str,
    pub rest: &'a str,
    pub pot: i32,
    pub to_call: i32,
    pub old_act_raw: &'a str,
    pub old_u8: u8,
    pub new_u8: u8,
    pub old_guards: &'a str,
    pub new_guards: &'a str,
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
    action_evs: &[f64; HOLDEM_NUM_ACTIONS],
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

pub(super) struct AuditEnv<'a, S: StrategySource + ?Sized> {
    pub file_name: &'a str,
    pub strategy: &'a S,
    pub tracker: &'a OpponentTracker,
    pub solver: &'a SubgameSolver,
    pub solver_ctx: &'a SubgameContext,
    pub hand: &'a ReplayHandState,
    pub bb: i32,
}

pub(super) fn audit_postflop_ev_spot<S: StrategySource + ?Sized>(
    env: &AuditEnv<'_, S>,
    summary: &mut ReplaySummary,
    spot: &PostflopAuditSpot<'_>,
) {
    let sub_req = SubgameRequest {
        hole: spot.hole,
        board: spot.board,
        round: spot.round,
        my_player: env.hand.hero_player,
        contributions: spot.contributions,
        raises_this_round: spot.raises_this_round,
        ..Default::default()
    }
    .with_tracker(env.tracker);
    let mut eval_ctx = SubgameContext {
        last_opp_reach: env.solver_ctx.last_opp_reach.clone(),
        last_hero_reach: env.solver_ctx.last_hero_reach.clone(),
        last_solved_posterior: env.solver_ctx.last_solved_posterior.clone(),
        ..SubgameContext::new()
    };
    let report = env.solver.evaluate_root_convergence(
        &sub_req,
        &env.hand.history,
        Some(env.strategy),
        Some(&mut eval_ctx),
    );
    let legal = &report.root_legal[..report.root_legal_len];
    if legal.is_empty() {
        return;
    }
    let Some(logged_ev) = find_logged_action_ev(legal, &report.root_action_evs, spot.old_u8) else {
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
    let bb_f = env.bb.max(1) as f64;
    let ev_loss_bb = ((best_ev - logged_ev) / bb_f).max(0.0);
    let new_ev_loss_bb = find_logged_action_ev(legal, &report.root_action_evs, spot.new_u8)
        .map_or(ev_loss_bb, |new_ev| ((best_ev - new_ev) / bb_f).max(0.0));
    summary.audited_postflop_spots += 1;
    summary.total_ev_loss_bb += ev_loss_bb;
    summary.new_total_ev_loss_bb += new_ev_loss_bb;
    if ev_loss_bb >= 0.25 {
        summary.ev_leaks.push(ReplayEvLeak {
            file_name: env.file_name.to_string(),
            hand_id: env.hand.hand_id,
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
