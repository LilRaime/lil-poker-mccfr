/*! Strategy Resolution, Short-Stack Nash Push/Fold Mapping, and Blueprint Interpolation */

use super::{LiveDecisionState, posted_bet};
use crate::{
    cfr::{
        DecisionMaker, DecisionSource, DecisionTrace, GuardSet, MultiwayEquityRequest,
        OpponentTracker, PF6_ALL_IN, PF6_CALL, PF6_FOLD, PF6_NUM_ACTIONS, PF6_RAISE, PFHU_ALL_IN,
        Pf6ActionMapRequest, PfHuActionMapRequest, Preflop6MaxLine, Preflop6MaxModel,
        PreflopHuLine, PreflopHuModel, ShortStackRequest, StrategyLookupIndex, StrategySource,
        SubgameContext, SubgameRequest, SubgameSolver,
        abstraction::preflop_strength_tier,
        fallback::{FallbackRequest, get_holdem_fallback_strategy},
        solve_multiway_postflop,
    },
    game::{
        config::{
            ALL_IN, CALL_CHECK, HOLDEM_NUM_ACTIONS, NUM_PREFLOP_BUCKETS, ROUND_FLOP, ROUND_PREFLOP,
            ROUND_TURN, SMALL_BLIND, STACK_SIZE, SUBGAME_FLOP_TRIGGER_BB,
        },
        holdem::RoundHistory,
    },
};

pub(super) struct RawStrategyResult {
    pub probs: [f64; HOLDEM_NUM_ACTIONS],
    pub used_subgame: bool,
    pub used_pf6: bool,
    pub used_pf_hu: bool,
    pub source: DecisionSource,
}

pub(super) struct LiveSubgameParams<'a, S: StrategySource + ?Sized> {
    pub strategy_map: &'a S,
    pub subgame_search: bool,
    pub contributions: [i32; 2],
    pub raises_this_round: u8,
    pub strategy_index: Option<&'a StrategyLookupIndex>,
    pub solver: Option<&'a SubgameSolver>,
    pub solver_ctx: Option<&'a mut SubgameContext>,
    pub active_opp_trackers: &'a [&'a OpponentTracker],
    pub active_opp_seats: &'a [Option<u8>],
    pub preflop_6max: Option<&'a Preflop6MaxModel>,
    pub preflop_6max_line: Option<Preflop6MaxLine>,
    pub preflop_hu: Option<&'a PreflopHuModel>,
    pub primary_opp_seat: Option<u8>,
}

pub(super) fn try_short_stack_nash_decision(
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
        source: DecisionSource::ShortStackNash,
        decision_maker: DecisionMaker::Guard,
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

            let p_low = crate::cfr::fallback::lookup_strategy_source_stack_interpolated(
                strategy_map,
                s.hole,
                s.board,
                s.round,
                &h_low,
                eff_stack_bb,
            );
            let p_high = crate::cfr::fallback::lookup_strategy_source_stack_interpolated(
                strategy_map,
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

    crate::cfr::fallback::lookup_strategy_source_stack_interpolated(
        strategy_map,
        s.hole,
        s.board,
        s.round,
        s.history,
        eff_stack_bb,
    )
}

fn apply_pf6_icm_bubble_tightening(
    probs4: &mut [f64; PF6_NUM_ACTIONS],
    hand_169: usize,
    to_call: i32,
    eff_chips: i32,
    icm_bf: f64,
) {
    if icm_bf <= 1.05 {
        return;
    }
    let pressure = ((icm_bf - 1.0) / 1.5).clamp(0.0, 1.0);
    let tier = preflop_strength_tier(hand_169);
    let f = PF6_FOLD as usize;
    let c = PF6_CALL as usize;
    let r = PF6_RAISE as usize;
    let ai = PF6_ALL_IN as usize;

    if to_call > 0 {
        let cut = if tier >= 3 {
            pressure
                * match tier {
                    3 => 0.35,
                    4 => 0.55,
                    _ => 0.80,
                }
        } else if tier == 2 && icm_bf >= 1.8 && to_call * 2 >= eff_chips.max(1) {
            pressure * 0.25
        } else {
            0.0
        };
        if cut > 0.0 {
            let mut shifted = 0.0;
            for idx in [c, r, ai] {
                let take = probs4[idx] * cut;
                probs4[idx] -= take;
                shifted += take;
            }
            probs4[f] += shifted;
        }
    } else if icm_bf >= 1.25 {
        if tier >= 6 {
            let cut = pressure * 0.45;
            let mut shifted = 0.0;
            for idx in [c, r, ai] {
                let take = probs4[idx] * cut;
                probs4[idx] -= take;
                shifted += take;
            }
            probs4[f] += shifted;
        }
        if tier >= 4 && probs4[ai] > 0.0 {
            let take = probs4[ai] * (pressure * 0.35);
            probs4[ai] -= take;
            probs4[r] += take * 0.5;
            probs4[f] += take * 0.5;
        }
    }

    let sum: f64 = probs4.iter().sum();
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for v in probs4.iter_mut() {
            *v = (*v * inv).max(0.0);
        }
    }
}

fn try_lookup_preflop_6max<S: StrategySource + ?Sized>(
    s: &LiveDecisionState<'_>,
    sp: &LiveSubgameParams<'_, S>,
    eff_stack_bb: i32,
) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
    let pf6 = sp.preflop_6max?;
    let seat = s.seat_position?;
    let mut line = sp.preflop_6max_line.unwrap_or_default();
    if s.to_call > 0
        && s.to_call * 100 >= s.eff_chips.max(1) * 55
        && s.to_call >= s.bb * 10
        && let Some(r_idx) = line.last_raiser_index()
    {
        line.set_action(r_idx, PF6_ALL_IN);
    }
    let mut probs4 = pf6.lookup_interpolated(eff_stack_bb, seat, s.bucket, &line)?;
    if let Some(bf) = s.icm_bubble_factor {
        apply_pf6_icm_bubble_tightening(&mut probs4, s.bucket, s.to_call, s.eff_chips, bf);
    }
    Some(Preflop6MaxModel::map_probs_to_holdem_actions(
        &Pf6ActionMapRequest {
            probs4,
            seat,
            line: &line,
            to_call: s.to_call,
            current_bet: s.current_bet,
            bb: s.bb,
            eff_chips: s.eff_chips,
            hand_169: s.bucket,
        },
    ))
}

fn try_lookup_preflop_hu<S: StrategySource + ?Sized>(
    s: &LiveDecisionState<'_>,
    sp: &LiveSubgameParams<'_, S>,
    eff_stack_bb: i32,
) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
    let pf_hu = sp.preflop_hu?;
    let mut line = PreflopHuLine::from_round_history(s.history[0].as_slice());
    if s.to_call > 0
        && s.to_call * 100 >= s.eff_chips.max(1) * 55
        && s.to_call >= s.bb * 10
        && let Some(r_idx) = line.last_raiser_index()
    {
        line.set_action(r_idx, PFHU_ALL_IN);
    }
    let probs5 = pf_hu.lookup_interpolated(eff_stack_bb, s.my_player as u8, s.bucket, &line)?;
    Some(PreflopHuModel::map_probs_to_holdem_actions(
        &PfHuActionMapRequest {
            probs5,
            line: &line,
            to_call: s.to_call,
            current_bet: s.current_bet,
            bb: s.bb,
            eff_chips: s.eff_chips,
            hand_169: s.bucket,
        },
    ))
}

fn resolve_hu_subgame_probs<S: StrategySource + ?Sized>(
    s: &LiveDecisionState<'_>,
    tracker: &OpponentTracker,
    sp: LiveSubgameParams<'_, S>,
    eff_stack_bb: i32,
) -> [f64; HOLDEM_NUM_ACTIONS] {
    let effective_contributions = if s.has_uncallable_overbet && s.active_opponents == 1 {
        let my_c_real = (s.pot - s.to_call).max(0) / 2;
        let opp_c_real = (my_c_real + s.to_call).max(1);
        let scaled_my = ((my_c_real as f64 / opp_c_real as f64) * STACK_SIZE as f64).round() as i32;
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
        icm_bubble_factor: s.icm_bubble_factor,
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
    } else if s.table_players <= 2
        && let Some(pf_hu) = sp.preflop_hu
        && !s.history[0].is_empty()
    {
        let hu_line = PreflopHuLine::from_round_history(s.history[0].as_slice());
        req.opp_preflop_priors =
            pf_hu.compute_player_reach_priors(eff_stack_bb, 1 - s.my_player, &hu_line, false);
        req.hero_preflop_priors =
            pf_hu.compute_player_reach_priors(eff_stack_bb, s.my_player, &hu_line, true);
    }
    active_solver.solve_with_source_arr(&req, s.history, Some(sp.strategy_map), sp.solver_ctx)
}

fn resolve_blueprint_or_multiway_probs<S: StrategySource + ?Sized>(
    s: &LiveDecisionState<'_>,
    sp: &LiveSubgameParams<'_, S>,
    eff_stack_bb: i32,
) -> ([f64; HOLDEM_NUM_ACTIONS], DecisionSource) {
    /* Abstract Strategy Model Lookup (single-model multi-stack & pseudo-harmonic interpolation aware) */
    let (bp_probs, bp_source) =
        if let Some(p) = lookup_blueprint_interpolated(s, sp.strategy_map, eff_stack_bb) {
            (p, DecisionSource::Blueprint)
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
            let p = if let Some(idx) = sp.strategy_index {
                slice_to_action_array(&idx.get_blended_fallback(&req))
            } else {
                get_holdem_fallback_strategy(&req)
            };
            (p, DecisionSource::Fallback)
        };

    /* Multi-Way: 3-player PCFR+ subgame (active_opponents == 2) or MC equity (4..=6 players) */
    if s.active_opponents >= 2
        && s.round >= ROUND_FLOP
        && (sp.subgame_search || !sp.active_opp_trackers.is_empty())
    {
        let (hero_pf_priors, opp_pf_priors) = if let (Some(pf6), Some(line)) =
            (sp.preflop_6max, sp.preflop_6max_line)
            && !line.is_empty()
        {
            let hp = s
                .seat_position
                .and_then(|hs| pf6.compute_seat_reach_priors(eff_stack_bb, hs, &line));
            let op: Vec<Option<[f64; NUM_PREFLOP_BUCKETS]>> = sp
                .active_opp_seats
                .iter()
                .map(|&os| {
                    os.and_then(|seat| pf6.compute_seat_reach_priors(eff_stack_bb, seat, &line))
                })
                .collect();
            (hp, op)
        } else {
            (None, Vec::new())
        };
        if let Some(mw) = solve_multiway_postflop(&MultiwayEquityRequest {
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
            hero_preflop_priors: hero_pf_priors.as_ref(),
            opp_preflop_priors: &opp_pf_priors,
            opp_seats: sp.active_opp_seats,
        }) {
            let mw_w = if s.active_opponents == 2 { 0.76 } else { 0.55 };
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
                let mw_src = if s.active_opponents == 2 {
                    DecisionSource::MultiwayCfr
                } else {
                    DecisionSource::MultiwayMc
                };
                (blended, mw_src)
            } else {
                (bp_probs, bp_source)
            }
        } else {
            (bp_probs, bp_source)
        }
    } else {
        (bp_probs, bp_source)
    }
}

pub(super) fn resolve_raw_strategy_probs<S: StrategySource + ?Sized>(
    s: &LiveDecisionState<'_>,
    tracker: &OpponentTracker,
    sp: LiveSubgameParams<'_, S>,
    has_pf6: bool,
    has_pf_hu: bool,
) -> RawStrategyResult {
    let eff_stack_bb = if s.eff_chips > 0 && s.bb > 0 {
        (s.eff_chips / s.bb).max(1)
    } else {
        100
    };

    if has_pf6 && let Some(mapped) = try_lookup_preflop_6max(s, &sp, eff_stack_bb) {
        return RawStrategyResult {
            probs: mapped,
            used_subgame: false,
            used_pf6: true,
            used_pf_hu: false,
            source: DecisionSource::Preflop6Max,
        };
    }

    if has_pf_hu && let Some(mapped) = try_lookup_preflop_hu(s, &sp, eff_stack_bb) {
        return RawStrategyResult {
            probs: mapped,
            used_subgame: false,
            used_pf6: false,
            used_pf_hu: true,
            source: DecisionSource::PreflopHu,
        };
    }

    let flop_trigger_pot = (s.bb * SUBGAME_FLOP_TRIGGER_BB).max(1);
    let use_subgame = sp.subgame_search
        && s.active_opponents == 1
        && (s.round >= ROUND_TURN || (s.round == ROUND_FLOP && s.pot >= flop_trigger_pot));

    let (probs, source) = if use_subgame {
        (
            resolve_hu_subgame_probs(s, tracker, sp, eff_stack_bb),
            DecisionSource::Subgame,
        )
    } else {
        resolve_blueprint_or_multiway_probs(s, &sp, eff_stack_bb)
    };
    RawStrategyResult {
        probs,
        used_subgame: use_subgame,
        used_pf6: false,
        used_pf_hu: false,
        source,
    }
}
