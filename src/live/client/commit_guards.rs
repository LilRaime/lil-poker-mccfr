/*! Live Stack-Risk and Stack-Commitment Execution Guards */
use crate::{
    cfr::{
        DecisionMaker, DecisionSource, DecisionTrace, GuardId,
        abstraction::{
            BUCKET_FLUSH_MIN, BUCKET_STRAIGHT_MIN, BUCKET_TOP_PAIR_MIN, BUCKET_WEAK_DRAW_MIN,
            BUCKET_WEAK_PAIR_MIN, PostflopBucket, compute_board_summary, detect_river_nut_blocker,
            postflop_equity_bucket,
        },
    },
    game::config::{ALL_IN, CALL_CHECK, FOLD},
    live::{LegalActions, LiveSnapshot},
};

pub fn apply_live_commit_guards(
    chosen_action: String,
    raw_amount: i32,
    snapshot: &LiveSnapshot,
    eff_chips: i32,
    trace: &mut DecisionTrace,
) -> (String, i32) {
    let legal = LegalActions::parse(&snapshot.legal_actions);
    let (act, amt, override_guard) =
        if (chosen_action == "raise" || chosen_action == "bet") && eff_chips > 0 {
            apply_raise_commit_guard(
                chosen_action,
                raw_amount,
                snapshot,
                legal,
                eff_chips,
                trace.source == DecisionSource::Subgame,
            )
        } else if chosen_action == "call"
            && eff_chips > snapshot.to_call
            && snapshot.to_call > 0
            && !snapshot.board.is_empty()
            && snapshot.board.len() < 5
        {
            apply_postflop_call_commit_guard(chosen_action, raw_amount, snapshot, legal, eff_chips)
        } else {
            return (chosen_action, raw_amount);
        };
    if let Some(gid) = override_guard {
        trace.guard_reasons.insert(gid);
        trace.decision_maker = DecisionMaker::CommitGuard;
    }
    trace.final_action = match act.as_str() {
        "fold" => FOLD,
        "check" | "call" => CALL_CHECK,
        "all_in" | "allin" => ALL_IN,
        _ => trace.final_action,
    };
    (act, amt)
}

fn prefer_all_in_action(
    legal: LegalActions,
    fallback_action: String,
    fallback_amount: i32,
) -> (String, i32) {
    if let Some(ai) = legal.first_allin_token() {
        (ai.to_string(), 0)
    } else {
        (fallback_action, fallback_amount)
    }
}

fn apply_postflop_air_risk_downgrade(
    snapshot: &LiveSnapshot,
    legal: LegalActions,
    eff_chips: i32,
) -> (String, i32) {
    if snapshot.to_call == 0 {
        ("check".to_string(), 0)
    } else if snapshot.to_call <= snapshot.big_blind
        || snapshot.to_call * 6 <= snapshot.pot
        || eff_chips <= snapshot.big_blind
    {
        if legal.call {
            ("call".to_string(), 0)
        } else if legal.any_allin() {
            prefer_all_in_action(legal, "call".to_string(), 0)
        } else {
            ("fold".to_string(), 0)
        }
    } else {
        ("fold".to_string(), 0)
    }
}

fn apply_raise_commit_guard(
    chosen_action: String,
    raw_amount: i32,
    snapshot: &LiveSnapshot,
    legal: LegalActions,
    eff_chips: i32,
    from_subgame: bool,
) -> (String, i32, Option<GuardId>) {
    let max_total = eff_chips + snapshot.my_bet;
    let min_legal_total = if snapshot.current_bet > 0 {
        snapshot.current_bet + snapshot.to_call.max(snapshot.big_blind)
    } else {
        snapshot.big_blind
    };
    let capped = raw_amount.max(min_legal_total).min(max_total);
    let bet_add = (capped - snapshot.my_bet).max(0);
    let remaining_behind = max_total - capped;
    let new_pot = snapshot.pot + bet_add;

    if snapshot.board.is_empty() {
        /* Preflop Stack-Commit Guard:
         * Convert raises that leave <= 25% of the new pot behind, leave <= 3 BB behind,
         * or commit >= 55% of total stack on preflop directly into an all-in shove! */
        let commits_stack = remaining_behind * 4 <= new_pot
            || remaining_behind <= snapshot.big_blind * 3
            || capped * 20 >= max_total * 11;
        return if commits_stack {
            let (act, amt) = prefer_all_in_action(legal, chosen_action, max_total);
            let gid = (raw_amount < max_total).then_some(GuardId::LiveRaiseCommitAllin);
            (act, amt, gid)
        } else {
            (chosen_action, capped, None)
        };
    }

    let b_idx = postflop_equity_bucket(&snapshot.hole, &snapshot.board);
    let board_summary = compute_board_summary(&snapshot.board);
    let river_blocker_bluff = snapshot.board.len() >= 5
        && snapshot.to_call == 0
        && detect_river_nut_blocker(&snapshot.hole, &snapshot.board);
    let clean_river_subgame_pot_bluff = from_subgame
        && snapshot.board.len() >= 5
        && snapshot.to_call == 0
        && !board_summary.is_paired()
        && !board_summary.is_three_fl()
        && !board_summary.is_four_fl()
        && !board_summary.is_four_st()
        && bet_add <= snapshot.pot
        && bet_add * 20 < eff_chips * 9;
    /* Postflop Air Stack-Risk Guard:
     * Never risk >= 35% of remaining stack on a postflop bet/raise with pure air,
     * except genuine River nut-flush blocker bluffs or clean-river subgame pot bluffs (< 45% stack). */
    if b_idx < BUCKET_WEAK_DRAW_MIN
        && bet_add * 20 >= eff_chips * 7
        && !river_blocker_bluff
        && !clean_river_subgame_pot_bluff
    {
        let (act, amt) = apply_postflop_air_risk_downgrade(snapshot, legal, eff_chips);
        return (act, amt, Some(GuardId::LiveAirRiskDowngrade));
    }

    /* Include top pair+ and flush/OESD+ draws (19..BUCKET_WEAK_PAIR_MIN), excluding weak gutshots (15..=18)
     * and vulnerable non-flush hands on 3-flush/4-flush/4-straight boards. */
    let pb = PostflopBucket::from_usize(b_idx);
    let vulnerable_on_flush_board = (board_summary.is_three_fl() || board_summary.is_four_fl())
        && b_idx < BUCKET_FLUSH_MIN
        && !pb.has_one_pair_redraw()
        && !pb.has_trips_flush_redraw()
        && !(PostflopBucket::FLUSH_OESD_DRAW_MIN as usize..BUCKET_WEAK_PAIR_MIN).contains(&b_idx);
    let vulnerable_on_four_straight = board_summary.is_four_st() && b_idx < BUCKET_STRAIGHT_MIN;
    let strong_postflop = !vulnerable_on_flush_board
        && !vulnerable_on_four_straight
        && (b_idx >= BUCKET_TOP_PAIR_MIN
            || (PostflopBucket::FLUSH_OESD_DRAW_MIN as usize..BUCKET_WEAK_PAIR_MIN)
                .contains(&b_idx));
    let commits_stack = remaining_behind * 4 <= new_pot
        || remaining_behind <= snapshot.big_blind * 3
        || (strong_postflop && remaining_behind * 2 <= new_pot);
    if commits_stack {
        let (act, amt) = prefer_all_in_action(legal, chosen_action, max_total);
        let gid = (raw_amount < max_total).then_some(GuardId::LiveRaiseCommitAllin);
        (act, amt, gid)
    } else {
        (chosen_action, capped, None)
    }
}

fn apply_postflop_call_commit_guard(
    chosen_action: String,
    raw_amount: i32,
    snapshot: &LiveSnapshot,
    legal: LegalActions,
    eff_chips: i32,
) -> (String, i32, Option<GuardId>) {
    /* Postflop Call Stack-Commit Guard:
     * If calling a Flop/Turn raise with a strong hand (bucket >= 45)
     * leaves <= 3 BB and <= 15% of the new pot behind, push all-in immediately! */
    let rem_after_call = eff_chips - snapshot.to_call;
    let new_pot = snapshot.pot + snapshot.to_call;
    let b_idx = postflop_equity_bucket(&snapshot.hole, &snapshot.board);
    if b_idx >= PostflopBucket::STRONG_DRY_TOP_PAIR_MIN as usize
        && rem_after_call <= snapshot.big_blind * 3
        && rem_after_call * 6 <= new_pot
    {
        if legal.any_allin() {
            let (act, amt) = prefer_all_in_action(legal, chosen_action, raw_amount);
            (act, amt, Some(GuardId::LiveCallCommitAllin))
        } else if legal.raise {
            (
                "raise".to_string(),
                eff_chips + snapshot.my_bet,
                Some(GuardId::LiveCallCommitAllin),
            )
        } else {
            (chosen_action, raw_amount, None)
        }
    } else {
        (chosen_action, raw_amount, None)
    }
}
