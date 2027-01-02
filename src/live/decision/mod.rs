/*! Real-time Decision Engine for Live Poker Client */

mod lookup;

use super::{
    protocol::{ActionMapRequest, ActionTranslationBlend, LegalActions, map_action_index},
    state::board_len_to_round,
};
use crate::{
    cfr::{
        DecisionMaker, DecisionSource, DecisionTrace, GuardId, GuardSet, OpponentTracker,
        PolicyRequest, Preflop6MaxLine, Preflop6MaxModel, PreflopHuModel, StrategyLookupIndex,
        StrategySource, SubgameContext, SubgameSolver,
        abstraction::{
            BUCKET_FLUSH_MIN, BoardFlushTexture, detect_board_texture, postflop_equity_bucket,
            preflop_bucket, preflop_strength_tier,
        },
        opponent_model::effective_remaining_chips,
    },
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN,
            RAISE_OVERBET, RAISE_POT, RAISE_THIRD_POT, ROUND_FLOP, ROUND_PREFLOP, ROUND_TURN,
            SMALL_BLIND,
        },
        holdem::{Card, Rank, RoundHistory, Suit},
    },
};
use lookup::{LiveSubgameParams, resolve_raw_strategy_probs, try_short_stack_nash_decision};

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
    pub active_opp_seats: &'a [Option<u8>],
    pub icm_bubble_factor: Option<f64>,
    pub preflop_6max: Option<&'a Preflop6MaxModel>,
    pub preflop_6max_line: Option<Preflop6MaxLine>,
    pub preflop_hu: Option<&'a PreflopHuModel>,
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
            active_opp_seats: &[],
            icm_bubble_factor: None,
            preflop_6max: None,
            preflop_6max_line: None,
            preflop_hu: None,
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
    let has_pf_hu = round == ROUND_PREFLOP
        && table_players <= 2
        && req.preflop_hu.is_some_and(|m| !m.is_empty());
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
    if let Some(short_res) = try_short_stack_nash_decision(&state, tracker, has_pf6 || has_pf_hu) {
        return short_res;
    }

    let raw_res = resolve_raw_strategy_probs(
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
            active_opp_seats: req.active_opp_seats,
            preflop_6max: req.preflop_6max,
            preflop_6max_line: req.preflop_6max_line,
            preflop_hu: req.preflop_hu,
            primary_opp_seat: req.primary_opp_seat,
        },
        has_pf6,
        has_pf_hu,
    );

    let (chosen_u8, trace) = tracker.select_action_traced(
        &PolicyRequest {
            raw_probs: &raw_res.probs,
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
            from_subgame: raw_res.used_subgame,
            from_preflop_6max: raw_res.used_pf6,
            from_preflop_hu: raw_res.used_pf_hu,
            source: raw_res.source,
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

pub(super) struct LiveDecisionState<'a> {
    pub hole: &'a [Card; 2],
    pub board: &'a [Card],
    pub legal: &'a [String],
    pub legal_flags: LegalActions,
    pub legal_u8: Vec<u8>,
    pub round: u8,
    pub bucket: usize,
    pub to_call: i32,
    pub pot: i32,
    pub bb: i32,
    pub my_chips: i32,
    pub eff_chips: i32,
    pub current_bet: i32,
    pub my_bet: i32,
    pub seat_position: Option<u8>,
    pub active_opponents: usize,
    pub table_players: usize,
    pub my_player: usize,
    pub history: &'a [RoundHistory; 4],
    pub active_bet_blend: Option<ActionTranslationBlend>,
    pub has_uncallable_overbet: bool,
    pub icm_bubble_factor: Option<f64>,
}

/** Trims the uncallable excess of an opponent bet exceeding `my_chips` from both `to_call` and `pot`. */
pub(crate) fn normalize_uncallable_bet(to_call: i32, pot: i32, my_chips: i32) -> (i32, i32) {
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
    let is_micro_stack = s.my_chips > 0 && s.my_chips <= s.bb / 2;
    let can_raise_with_chips =
        (s.legal_flags.raise || s.legal_flags.bet) && (s.my_chips == 0 || s.eff_chips > s.to_call);
    if can_raise_with_chips && !is_micro_stack {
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
        source: DecisionSource::CommitRescue,
        decision_maker: DecisionMaker::Guard,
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
pub(super) fn posted_bet(s: &LiveDecisionState<'_>) -> i32 {
    if s.my_bet > 0 {
        s.my_bet
    } else {
        s.current_bet.saturating_sub(s.to_call)
    }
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
