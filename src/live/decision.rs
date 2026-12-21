/*! Real-time Decision Engine for Live Poker Client */

use super::protocol::{ActionMapRequest, ActionTranslationBlend, LegalActions, map_action_index};
use super::state::board_len_to_round;
use crate::{
    cfr::{
        DecisionTrace, GuardId, GuardSet, MultiwayEquityRequest, OpponentTracker, PF6_ALL_IN,
        Pf6ActionMapRequest, PolicyRequest, Preflop6MaxLine, Preflop6MaxModel, ShortStackRequest,
        StrategyLookupIndex, StrategySource, SubgameContext, SubgameRequest, SubgameSolver,
        abstraction::{
            BUCKET_FLUSH_MIN, BoardFlushTexture, detect_board_texture, postflop_equity_bucket,
            preflop_bucket, preflop_strength_tier,
        },
        fallback::{FallbackRequest, get_holdem_fallback_strategy},
        opponent_model::effective_remaining_chips,
        solve_multiway_postflop,
    },
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN,
            RAISE_OVERBET, RAISE_POT, RAISE_THIRD_POT, ROUND_FLOP, ROUND_PREFLOP, ROUND_TURN,
            SMALL_BLIND, STACK_SIZE, SUBGAME_FLOP_TRIGGER_BB,
        },
        holdem::{Card, Rank, RoundHistory, Suit},
    },
};

#[derive(Clone, Copy)]
pub struct LiveDecisionRequest<'a> {
    pub hole: [Card; 2],
    pub board: &'a [Card],
    pub legal: &'a [String],
    pub to_call: i32,
    pub pot: i32,
    pub subgame_search: bool,
    pub history: [RoundHistory; 4],
    pub my_player: usize,
    pub contributions: [i32; 2],
    pub raises_this_round: u8,
    pub active_opponents: usize,
    /** Total non-eliminated players seated at the table (`0` defaults to `active_opponents + 1`). */
    pub table_players: usize,
    pub big_blind: i32,
    pub my_chips: i32,
    pub opp_chips: Option<i32>,
    pub current_bet: i32,
    pub my_bet: i32,
    pub seat_position: Option<u8>,
    pub active_bet_blend: Option<ActionTranslationBlend>,
    pub strategy_index: Option<&'a StrategyLookupIndex>,
    pub solver: Option<&'a SubgameSolver>,
    pub active_opp_trackers: &'a [&'a OpponentTracker],
    pub icm_bubble_factor: Option<f64>,
    pub preflop_6max: Option<&'a Preflop6MaxModel>,
    pub preflop_6max_line: Option<Preflop6MaxLine>,
    pub primary_opp_seat: Option<u8>,
}

impl Default for LiveDecisionRequest<'_> {
    fn default() -> Self {
        Self {
            hole: [
                Card::new(Rank::Ace, Suit::Spades),
                Card::new(Rank::King, Suit::Spades),
            ],
            board: &[],
            legal: &[],
            to_call: 0,
            pot: 0,
            subgame_search: false,
            history: [RoundHistory::new(); 4],
            my_player: 0,
            contributions: [SMALL_BLIND, BIG_BLIND],
            raises_this_round: 0,
            active_opponents: 1,
            table_players: 0,
            big_blind: BIG_BLIND,
            my_chips: 0,
            opp_chips: None,
            current_bet: 0,
            my_bet: 0,
            seat_position: None,
            active_bet_blend: None,
            strategy_index: None,
            solver: None,
            active_opp_trackers: &[],
            icm_bubble_factor: None,
            preflop_6max: None,
            preflop_6max_line: None,
            primary_opp_seat: None,
        }
    }
}

pub fn decide_action<S: StrategySource + ?Sized>(
    req: &LiveDecisionRequest<'_>,
    strategy_map: &S,
    tracker: &OpponentTracker,
    solver_ctx: Option<&mut SubgameContext>,
) -> (String, i32) {
    let (act, amt, _) = decide_action_traced(req, strategy_map, tracker, solver_ctx);
    (act, amt)
}

pub fn decide_action_traced<S: StrategySource + ?Sized>(
    req: &LiveDecisionRequest<'_>,
    strategy_map: &S,
    tracker: &OpponentTracker,
    solver_ctx: Option<&mut SubgameContext>,
) -> (String, i32, DecisionTrace) {
    let mut rng = rand::rng();
    decide_action_traced_with_rng(req, strategy_map, tracker, solver_ctx, &mut rng)
}

pub fn decide_action_traced_with_rng<S: StrategySource + ?Sized, R: rand::Rng>(
    req: &LiveDecisionRequest<'_>,
    strategy_map: &S,
    tracker: &OpponentTracker,
    solver_ctx: Option<&mut SubgameContext>,
    rng: &mut R,
) -> (String, i32, DecisionTrace) {
    let bb = if req.big_blind > 0 {
        req.big_blind
    } else {
        BIG_BLIND
    };
    let active_opponents = req.active_opponents.max(1);
    let table_players = if req.table_players > 0 {
        req.table_players
    } else {
        active_opponents + 1
    };
    let (to_call, pot) = normalize_uncallable_bet(req.to_call, req.pot, req.my_chips);
    let has_uncallable_overbet = req.my_chips > 0 && req.to_call > req.my_chips;
    let round = board_len_to_round(req.board.len());
    let legal_flags = LegalActions::parse(req.legal);
    let legal_u8 = derive_legal_u8(legal_flags, to_call, round, req.raises_this_round);
    let current_bucket = if round == ROUND_PREFLOP {
        preflop_bucket(req.hole[0], req.hole[1]).0
    } else {
        postflop_equity_bucket(&req.hole, req.board)
    };
    let eff_chips = effective_remaining_chips(req.my_chips, req.opp_chips, to_call);
    let has_pf6 = round == ROUND_PREFLOP
        && table_players >= 3
        && req.preflop_6max.is_some_and(|m| !m.is_empty())
        && req.seat_position.is_some();
    let state = LiveDecisionState {
        hole: &req.hole,
        board: req.board,
        legal: req.legal,
        legal_flags,
        legal_u8,
        round,
        bucket: current_bucket,
        to_call,
        pot,
        bb,
        my_chips: req.my_chips,
        eff_chips,
        current_bet: req.current_bet,
        my_bet: req.my_bet,
        seat_position: req.seat_position,
        active_opponents,
        table_players,
        my_player: req.my_player,
        history: &req.history,
        active_bet_blend: req.active_bet_blend,
        has_uncallable_overbet,
        icm_bubble_factor: req.icm_bubble_factor,
    };

    if let Some(early) = try_extreme_pot_commit_rescue(&state) {
        return early;
    }
    if let Some(short_res) = try_short_stack_nash_decision(&state, tracker, has_pf6) {
        return short_res;
    }

    let (raw_probs, use_subgame, used_preflop_6max) = resolve_raw_strategy_probs(
        &state,
        tracker,
        LiveSubgameParams {
            strategy_map,
            subgame_search: req.subgame_search,
            contributions: req.contributions,
            raises_this_round: req.raises_this_round,
            strategy_index: req.strategy_index,
            solver: req.solver,
            solver_ctx,
            active_opp_trackers: req.active_opp_trackers,
            preflop_6max: req.preflop_6max,
            preflop_6max_line: req.preflop_6max_line,
            primary_opp_seat: req.primary_opp_seat,
        },
        has_pf6,
    );

    let (chosen_u8, trace) = tracker.select_action_traced(
        &PolicyRequest {
            raw_probs: &raw_probs,
            legal_actions: &state.legal_u8,
            bucket: state.bucket,
            round: state.round,
            to_call: state.to_call,
            pot: state.pot,
            hole: Some(state.hole),
            board: Some(state.board),
            active_opponents: state.active_opponents,
            seat_position: state.seat_position,
            table_bb: state.bb,
            my_chips: state.eff_chips,
            opp_chips: None,
            from_subgame: use_subgame,
            from_preflop_6max: used_preflop_6max,
            my_player: Some(state.my_player),
            history: Some(state.history),
            icm_bubble_factor: state.icm_bubble_factor,
        },
        rng,
    );
    let chosen_idx = chosen_u8 as usize;

    let is_wet = has_wet_suits(state.board);
    if let Some((act, amt)) = map_action_index(&ActionMapRequest {
        action_idx: chosen_idx,
        legal: state.legal,
        to_call: state.to_call,
        pot: state.pot,
        is_wet,
        round: state.round,
        table_bb: state.bb,
        my_chips: state.my_chips,
        current_bet: state.current_bet,
        my_bet: posted_bet(&state),
    }) {
        return (act, amt, trace);
    }

    let (def_act, def_amt) = safe_default_live_action(&state);
    (def_act, def_amt, trace)
}

struct LiveDecisionState<'a> {
    hole: &'a [Card; 2],
    board: &'a [Card],
    legal: &'a [String],
    legal_flags: LegalActions,
    legal_u8: Vec<u8>,
    round: u8,
    bucket: usize,
    to_call: i32,
    pot: i32,
    bb: i32,
    my_chips: i32,
    eff_chips: i32,
    current_bet: i32,
    my_bet: i32,
    seat_position: Option<u8>,
    active_opponents: usize,
    table_players: usize,
    my_player: usize,
    history: &'a [RoundHistory; 4],
    active_bet_blend: Option<ActionTranslationBlend>,
    has_uncallable_overbet: bool,
    icm_bubble_factor: Option<f64>,
}

struct LiveSubgameParams<'a, S: StrategySource + ?Sized> {
    strategy_map: &'a S,
    subgame_search: bool,
    contributions: [i32; 2],
    raises_this_round: u8,
    strategy_index: Option<&'a StrategyLookupIndex>,
    solver: Option<&'a SubgameSolver>,
    solver_ctx: Option<&'a mut SubgameContext>,
    active_opp_trackers: &'a [&'a OpponentTracker],
    preflop_6max: Option<&'a Preflop6MaxModel>,
    preflop_6max_line: Option<Preflop6MaxLine>,
    primary_opp_seat: Option<u8>,
}

fn normalize_uncallable_bet(to_call: i32, pot: i32, my_chips: i32) -> (i32, i32) {
    if my_chips > 0 && to_call > my_chips {
        let uncallable = to_call - my_chips;
        let eff_pot = if pot > uncallable + my_chips {
            pot - uncallable
        } else {
            pot.max(my_chips)
        };
        (my_chips, eff_pot)
    } else {
        (to_call, pot)
    }
}

fn derive_legal_u8(legal: LegalActions, to_call: i32, round: u8, raises_this_round: u8) -> Vec<u8> {
    let mut legal_u8: Vec<u8> = Vec::with_capacity(HOLDEM_NUM_ACTIONS);
    if to_call > 0 && legal.fold {
        legal_u8.push(FOLD);
    }
    /* Action Bridge: if facing a bet that puts us all-in and the server only lists ["fold", "all_in"],
     * include CALL_CHECK so CFR/fallback call probabilities are preserved and mapped to all_in! */
    if legal.check || legal.call || (to_call > 0 && legal.any_allin()) {
        legal_u8.push(CALL_CHECK);
    }
    if legal.raise || legal.bet {
        legal_u8.push(RAISE_MIN);
        legal_u8.push(RAISE_THIRD_POT);
        legal_u8.push(RAISE_HALF_POT);
        if round >= ROUND_FLOP && raises_this_round <= 1 {
            legal_u8.push(RAISE_POT);
        }
        if round >= ROUND_TURN && raises_this_round == 0 {
            legal_u8.push(RAISE_OVERBET);
        }
        legal_u8.push(ALL_IN);
    }
    if legal.any_allin() && !legal_u8.contains(&ALL_IN) {
        legal_u8.push(ALL_IN);
    }
    if legal_u8.is_empty() {
        if legal.check || legal.call {
            legal_u8.push(CALL_CHECK);
        } else if legal.fold {
            legal_u8.push(FOLD);
        } else if legal.any_allin() {
            legal_u8.push(ALL_IN);
        }
    }
    legal_u8
}

fn try_extreme_pot_commit_rescue(
    s: &LiveDecisionState<'_>,
) -> Option<(String, i32, DecisionTrace)> {
    /* Unconditional Micro-Stack / Extreme Pot-Odds Commitment Rescue:
     * Never fold preflop or postflop when priced in at <= 12.5% pot odds or facing <= 0.5 BB with <= 0.5 BB left! */
    if s.to_call <= 0 || !(s.legal_flags.call || s.legal_flags.any_allin()) {
        return None;
    }
    let new_pot = (s.pot + s.to_call).max(1);
    let is_extreme_commit = s.to_call * 8 <= new_pot
        || (s.my_chips > 0
            && s.my_chips <= s.bb / 2
            && (s.pot >= s.bb * 4 || (s.to_call >= s.my_chips && s.pot >= s.bb * 2)));
    if !(is_extreme_commit
        && (s.round >= ROUND_FLOP
            || preflop_strength_tier(s.bucket) <= 6
            || s.my_chips <= s.to_call))
    {
        return None;
    }
    let pot_odds_bps =
        ((s.to_call as f64 / new_pot as f64).clamp(0.0, 1.0) * 10_000.0).round() as u16;
    let tr = DecisionTrace {
        bucket: s.bucket,
        round: s.round,
        pot_odds_bps,
        raw_top_action: CALL_CHECK,
        final_action: CALL_CHECK,
        guard_reasons: GuardSet::from_id(GuardId::PotCommitDecisionRescue),
        ..Default::default()
    };
    let tok = if s.legal_flags.call {
        "call"
    } else {
        s.legal_flags.first_allin_token().unwrap_or("call")
    };
    Some((tok.to_string(), 0, tr))
}

#[inline]
fn posted_bet(s: &LiveDecisionState<'_>) -> i32 {
    if s.my_bet > 0 {
        s.my_bet
    } else {
        s.current_bet.saturating_sub(s.to_call)
    }
}

fn try_short_stack_nash_decision(
    s: &LiveDecisionState<'_>,
    tracker: &OpponentTracker,
    has_pf6: bool,
) -> Option<(String, i32, DecisionTrace)> {
    /* Short-Stack Nash Push/Fold Engine: <= 12 BB (or <= 7 BB when standalone 6-max preflop covers 10+ BB). */
    let max_nash_bb = if has_pf6 { 7 } else { 12 };
    if s.round != ROUND_PREFLOP || s.eff_chips <= 0 || s.eff_chips > s.bb * max_nash_bb {
        return None;
    }
    let (short_act, reason) = tracker.select_short_stack_preflop_action(&ShortStackRequest {
        bucket: s.bucket,
        to_call: s.to_call,
        pot: s.pot,
        active_opponents: s.active_opponents,
        seat_position: s.seat_position,
        table_bb: s.bb,
        my_chips: s.eff_chips,
        opp_chips: None,
        legal_actions: &s.legal_u8,
        icm_bubble_factor: s.icm_bubble_factor,
    })?;
    let total_pot = (s.pot + s.to_call).max(1);
    let pot_odds = s.to_call as f64 / total_pot as f64;
    let pot_odds_bps = (pot_odds.clamp(0.0, 1.0) * 10_000.0).round() as u16;
    let tr = DecisionTrace {
        bucket: s.bucket,
        round: ROUND_PREFLOP,
        pot_odds_bps,
        raw_top_action: short_act,
        final_action: short_act,
        guard_reasons: GuardSet::from_id(reason),
        ..Default::default()
    };
    match short_act {
        ALL_IN => {
            let my_posted_bet = posted_bet(s);
            let allin_total = s.my_chips + my_posted_bet;
            if s.to_call >= s.my_chips && s.legal_flags.call {
                Some(("call".to_string(), 0, tr))
            } else if let Some(ai) = s.legal_flags.first_allin_token() {
                Some((ai.to_string(), 0, tr))
            } else if s.legal_flags.raise {
                Some(("raise".to_string(), allin_total, tr))
            } else if s.legal_flags.bet {
                Some(("bet".to_string(), allin_total, tr))
            } else if s.legal_flags.call {
                Some(("call".to_string(), 0, tr))
            } else {
                Some(("check".to_string(), 0, tr))
            }
        }
        CALL_CHECK => {
            if s.to_call == 0 && s.legal_flags.check {
                Some(("check".to_string(), 0, tr))
            } else if s.legal_flags.call {
                Some(("call".to_string(), 0, tr))
            } else if let Some(ai) = s.legal_flags.first_allin_token() {
                Some((ai.to_string(), 0, tr))
            } else if s.legal_flags.check {
                Some(("check".to_string(), 0, tr))
            } else {
                None
            }
        }
        _ if s.legal_flags.fold => Some(("fold".to_string(), 0, tr)),
        _ => None,
    }
}

#[inline]
fn slice_to_action_array(probs: &[f64]) -> [f64; HOLDEM_NUM_ACTIONS] {
    let mut arr = [0.0f64; HOLDEM_NUM_ACTIONS];
    let n = probs.len().min(HOLDEM_NUM_ACTIONS);
    arr[..n].copy_from_slice(&probs[..n]);
    arr
}

fn lookup_blueprint_interpolated<S: StrategySource + ?Sized>(
    s: &LiveDecisionState<'_>,
    strategy_map: &S,
    eff_stack_bb: i32,
) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
    if let Some(blend) = s.active_bet_blend
        && blend.low_action != blend.high_action
        && blend.low_weight > 0.0
        && blend.low_weight < 1.0
        && let r_idx @ 0..=3 = (s.round.saturating_sub(1)) as usize
        && !s.history[r_idx].is_empty()
    {
        let last_idx = s.history[r_idx].len() - 1;
        let last_act = s.history[r_idx][last_idx];
        if last_act == blend.low_action || last_act == blend.high_action {
            let mut slice_low = s.history[r_idx].as_slice().to_vec();
            let mut slice_high = slice_low.clone();
            slice_low[last_idx] = blend.low_action;
            slice_high[last_idx] = blend.high_action;
            let mut h_low = *s.history;
            let mut h_high = *s.history;
            h_low[r_idx] = RoundHistory::from_slice(&slice_low);
            h_high[r_idx] = RoundHistory::from_slice(&slice_high);

            let p_low = crate::cfr::fallback::lookup_strategy_stack_interpolated(
                |k| strategy_map.lookup_key(k),
                s.hole,
                s.board,
                s.round,
                &h_low,
                eff_stack_bb,
            );
            let p_high = crate::cfr::fallback::lookup_strategy_stack_interpolated(
                |k| strategy_map.lookup_key(k),
                s.hole,
                s.board,
                s.round,
                &h_high,
                eff_stack_bb,
            );

            match (p_low, p_high) {
                (Some(lo), Some(hi)) => {
                    let n = lo.len().min(hi.len()).min(HOLDEM_NUM_ACTIONS);
                    let w = blend.low_weight;
                    let mut blended = [0.0f64; HOLDEM_NUM_ACTIONS];
                    let mut sum = 0.0f64;
                    for i in 0..n {
                        let v = (w * lo[i] + (1.0 - w) * hi[i]).max(0.0);
                        blended[i] = v;
                        sum += v;
                    }
                    if sum > 1e-12 {
                        let inv = 1.0 / sum;
                        for v in &mut blended[..n] {
                            *v *= inv;
                        }
                    }
                    return Some(blended);
                }
                (Some(lo), None) => return Some(slice_to_action_array(&lo)),
                (None, Some(hi)) => return Some(slice_to_action_array(&hi)),
                (None, None) => {}
            }
        }
    }

    crate::cfr::fallback::lookup_strategy_stack_interpolated(
        |k| strategy_map.lookup_key(k),
        s.hole,
        s.board,
        s.round,
        s.history,
        eff_stack_bb,
    )
    .map(|v| slice_to_action_array(&v))
}

fn resolve_raw_strategy_probs<S: StrategySource + ?Sized>(
    s: &LiveDecisionState<'_>,
    tracker: &OpponentTracker,
    sp: LiveSubgameParams<'_, S>,
    has_pf6: bool,
) -> ([f64; HOLDEM_NUM_ACTIONS], bool, bool) {
    let eff_stack_bb = if s.eff_chips > 0 && s.bb > 0 {
        (s.eff_chips / s.bb).max(1)
    } else {
        100
    };

    /* 0. Standalone 6-Max Preflop CFR Equilibrium Lookup */
    if has_pf6
        && let Some(pf6) = sp.preflop_6max
        && let Some(seat) = s.seat_position
    {
        let mut line = sp.preflop_6max_line.unwrap_or_default();
        if s.to_call > 0
            && s.to_call * 100 >= s.eff_chips.max(1) * 55
            && s.to_call >= s.bb * 10
            && let Some(r_idx) = line.last_raiser_index()
        {
            line.set_action(r_idx, PF6_ALL_IN);
        }
        if let Some(probs4) = pf6.lookup_interpolated(eff_stack_bb, seat, s.bucket, &line) {
            let mapped = Preflop6MaxModel::map_probs_to_holdem_actions(&Pf6ActionMapRequest {
                probs4,
                seat,
                line: &line,
                to_call: s.to_call,
                current_bet: s.current_bet,
                bb: s.bb,
                eff_chips: s.eff_chips,
                hand_169: s.bucket,
            });
            return (mapped, false, true);
        }
    }

    /* 1. Real-time Subgame Search (Turn & River, or SRP/3-bet Flop pots >= 4 BB) */
    let flop_trigger_pot = (s.bb * SUBGAME_FLOP_TRIGGER_BB).max(1);
    let use_subgame = sp.subgame_search
        && s.active_opponents == 1
        && (s.round >= ROUND_TURN || (s.round == ROUND_FLOP && s.pot >= flop_trigger_pot));

    let raw_probs = if use_subgame {
        let effective_contributions = if s.has_uncallable_overbet && s.active_opponents == 1 {
            let my_c_real = (s.pot - s.to_call).max(0) / 2;
            let opp_c_real = (my_c_real + s.to_call).max(1);
            let scaled_my =
                ((my_c_real as f64 / opp_c_real as f64) * STACK_SIZE as f64).round() as i32;
            let clamped_my = scaled_my.clamp(SMALL_BLIND, STACK_SIZE - 1);
            if s.my_player == 0 {
                [clamped_my, STACK_SIZE]
            } else {
                [STACK_SIZE, clamped_my]
            }
        } else {
            sp.contributions
        };
        let default_solver = SubgameSolver::default();
        let active_solver = sp.solver.unwrap_or(&default_solver);
        let mut req = SubgameRequest {
            hole: *s.hole,
            board: s.board,
            round: s.round,
            my_player: s.my_player,
            contributions: effective_contributions,
            raises_this_round: sp.raises_this_round,
            ..Default::default()
        }
        .with_tracker(tracker);
        if s.table_players >= 3
            && let (Some(pf6), Some(line)) = (sp.preflop_6max, sp.preflop_6max_line)
            && !line.is_empty()
        {
            req.opp_preflop_priors = sp
                .primary_opp_seat
                .and_then(|os| pf6.compute_seat_reach_priors(eff_stack_bb, os, &line));
            req.hero_preflop_priors = s
                .seat_position
                .and_then(|hs| pf6.compute_seat_reach_priors(eff_stack_bb, hs, &line));
        }
        active_solver.solve_with_source_arr(&req, s.history, Some(sp.strategy_map), sp.solver_ctx)
    } else {
        /* 2. Abstract Strategy Model Lookup (single-model multi-stack & pseudo-harmonic interpolation aware) */
        let bp_probs =
            if let Some(p) = lookup_blueprint_interpolated(s, sp.strategy_map, eff_stack_bb) {
                p
            } else {
                let req = FallbackRequest {
                    hole: *s.hole,
                    board: s.board,
                    round: s.round,
                    to_call: s.to_call,
                    pot: s.pot,
                    legal: &s.legal_u8,
                    table_bb: s.bb,
                };
                if let Some(idx) = sp.strategy_index {
                    slice_to_action_array(&idx.get_blended_fallback(&req))
                } else {
                    get_holdem_fallback_strategy(&req)
                }
            };

        /* 3. Multi-Way: 3-player PCFR+ subgame (active_opponents == 2) or MC equity (4..=6 players) */
        if s.active_opponents >= 2
            && s.round >= ROUND_FLOP
            && (sp.subgame_search || !sp.active_opp_trackers.is_empty())
            && let Some(mw) = solve_multiway_postflop(&MultiwayEquityRequest {
                hole: *s.hole,
                board: s.board,
                round: s.round,
                history: s.history,
                to_call: s.to_call,
                pot: s.pot,
                my_chips: s.eff_chips,
                active_opponents: s.active_opponents,
                legal_actions: &s.legal_u8,
                opp_trackers: sp.active_opp_trackers,
                icm_bubble_factor: s.icm_bubble_factor,
                trials: 0,
                seat_position: s.seat_position,
                my_player: None,
            })
        {
            let mw_w = if s.active_opponents == 2 { 0.68 } else { 0.55 };
            let bp_w = 1.0 - mw_w;
            let mut blended = [0.0f64; HOLDEM_NUM_ACTIONS];
            let mut sum = 0.0f64;
            for i in 0..HOLDEM_NUM_ACTIONS {
                let v = (mw_w * mw.action_probs[i] + bp_w * bp_probs[i]).max(0.0);
                blended[i] = v;
                sum += v;
            }
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                for v in &mut blended {
                    *v *= inv;
                }
                blended
            } else {
                bp_probs
            }
        } else {
            bp_probs
        }
    };
    (raw_probs, use_subgame, false)
}

fn has_wet_suits(board: &[Card]) -> bool {
    board.len() >= 3 && detect_board_texture(board).flush_texture != BoardFlushTexture::Rainbow
}

fn safe_default_live_action(s: &LiveDecisionState<'_>) -> (String, i32) {
    /* Safe default: Check (if to_call == 0) -> Call -> All-in (for nuts facing all-in) -> Check -> Fold */
    if s.to_call == 0 && s.legal_flags.check {
        ("check".to_string(), 0)
    } else if s.legal_flags.call {
        ("call".to_string(), 0)
    } else if s.to_call > 0
        && s.round >= ROUND_FLOP
        && s.bucket >= BUCKET_FLUSH_MIN
        && let Some(ai) = s.legal_flags.first_allin_token()
    {
        (ai.to_string(), 0)
    } else if s.legal_flags.check {
        ("check".to_string(), 0)
    } else {
        ("fold".to_string(), 0)
    }
}
