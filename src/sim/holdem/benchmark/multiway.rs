use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use super::deal_cards_prefix;
use crate::{
    cfr::{
        BubbleFactorRequest, GuardSet, OpponentTracker, PF6_ALL_IN, PF6_CALL, PF6_RAISE,
        Preflop6MaxLine, Preflop6MaxModel, StrategyLookupIndex, SubgameContext, SubgameSolver,
        compute_bubble_factor,
    },
    game::{
        config::{
            BIG_BLIND, BIG_BLIND_F64, HOLDEM_NUM_ACTIONS, MAX_RAISES_PER_ROUND, ROUND_FLOP,
            ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN, SMALL_BLIND, STACK_SIZE,
        },
        holdem::{
            ALL_IN, CALL_CHECK, Card, FOLD as H_FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET,
            RAISE_POT, RAISE_THIRD_POT, RoundHistory, evaluate_7cards,
        },
    },
    live::{LiveDecisionRequest, decide_action_traced_with_rng},
    sim::{CompactStrategy, OppSpot, OpponentArchetype, SimStats, sample_archetype_action},
};

const NUM_SEATS: usize = 6;
const CARDS_PER_MULTIWAY_DEAL: usize = NUM_SEATS * 2 + 5;

#[derive(Debug, Clone, Copy)]
pub struct MultiwayBenchmarkConfig<'a> {
    pub strategy_path: &'a str,
    pub total_deals: u64,
    pub enable_subgame_search: bool,
    pub exploit_factor: f64,
    pub seed: Option<u64>,
    pub stack_size: i32,
    pub icm_payouts: Option<&'a [f64]>,
    pub disabled_guards: GuardSet,
    pub preflop_6max_path: Option<&'a str>,
    pub disable_preflop_6max: bool,
}

impl Default for MultiwayBenchmarkConfig<'_> {
    fn default() -> Self {
        Self {
            strategy_path: "",
            total_deals: 100,
            enable_subgame_search: false,
            exploit_factor: 0.70,
            seed: Some(2026),
            stack_size: STACK_SIZE,
            icm_payouts: None,
            disabled_guards: GuardSet::EMPTY,
            preflop_6max_path: None,
            disable_preflop_6max: false,
        }
    }
}

struct MultiwayResources<'a> {
    opp_roster: &'a [OpponentArchetype; 5],
    strategy: &'a CompactStrategy,
    strategy_index: &'a StrategyLookupIndex,
    subgame_solver: &'a SubgameSolver,
    preflop_6max: Option<&'a Preflop6MaxModel>,
    enable_subgame_search: bool,
    stack_size: i32,
    icm_payouts: Option<&'a [f64]>,
}

struct MultiwayTableState {
    folded: [bool; 6],
    contribs: [i32; 6],
    current_bet: i32,
    raises_this_round: u8,
    last_aggressor_seat: Option<usize>,
    history: [RoundHistory; 4],
    pf_6max_line: Preflop6MaxLine,
    opp_acted_pf: [bool; 5],
    opp_pf_vpip: [bool; 5],
    opp_pf_pfr: [bool; 5],
}

struct ArchetypeSpot<'a> {
    hole: &'a [Card; 2],
    board_slice: &'a [Card],
    round: u8,
    to_call: i32,
    pot: i32,
    raises_this_round: u8,
}

struct BotTurnInfo<'a> {
    bot_seat: usize,
    holes: &'a [[Card; 2]; 6],
    board_slice: &'a [Card],
    round: u8,
    to_call: i32,
    pot: i32,
    my_remaining: i32,
    active_now: usize,
    street_start_bet: i32,
}

/** 6-Max Multi-Way Table Simulation Benchmark (Duplicate Seat Rotation) */
pub fn run_holdem_multiway_benchmark(cfg: &MultiwayBenchmarkConfig<'_>) -> f64 {
    let stack_size = cfg.stack_size.max(BIG_BLIND * 2);
    let (strategy, strategy_index) =
        CompactStrategy::load_any_if_exists(cfg.strategy_path).unwrap_or_default();
    let preflop_6max = if cfg.disable_preflop_6max {
        None
    } else if let Some(p) = cfg.preflop_6max_path {
        Preflop6MaxModel::load_if_exists(p)
    } else {
        Preflop6MaxModel::load_default()
    };
    let subgame_solver = SubgameSolver::default();
    let mut deal_rng = SmallRng::seed_from_u64(cfg.seed.unwrap_or(2026));

    let opp_roster = [
        OpponentArchetype::Tag,
        OpponentArchetype::CallingStation,
        OpponentArchetype::Maniac,
        OpponentArchetype::ShoveBot,
        OpponentArchetype::Rock,
    ];
    let mut trackers: Vec<OpponentTracker> = (0..opp_roster.len())
        .map(|_| {
            let mut t = OpponentTracker::new();
            t.set_exploit_factor(cfg.exploit_factor);
            t.set_disabled_guard_set(cfg.disabled_guards);
            t
        })
        .collect();

    let res = MultiwayResources {
        opp_roster: &opp_roster,
        strategy: &strategy,
        strategy_index: &strategy_index,
        subgame_solver: &subgame_solver,
        preflop_6max: preflop_6max.as_ref(),
        enable_subgame_search: cfg.enable_subgame_search,
        stack_size,
        icm_payouts: cfg.icm_payouts,
    };

    let mut duplicate_stats = SimStats::default();
    let mut total_stats = SimStats::default();

    println!("\n============================================================");
    println!("     ♠️  Texas Hold'em 6-Max Multi-Way Table Benchmark  ♥️    ");
    println!("============================================================");
    println!("Table Lineup  : Bot + TAG + STATION + MANIAC + SHOVE_BOT + ROCK (6-Max)");
    if let Some(pf6) = preflop_6max.as_ref() {
        println!(
            "6-Max Preflop : Active ({} infosets, stacks={:?})",
            pf6.len(),
            pf6.stacks_bb()
        );
    } else {
        println!("6-Max Preflop : Disabled (HU Blueprint + Multiway Guard)");
    }
    println!(
        "Stack Depth   : {} chips ({} BB){}",
        stack_size,
        stack_size / BIG_BLIND,
        if cfg.icm_payouts.is_some() {
            " | ICM Active"
        } else {
            ""
        }
    );
    println!(
        "Total Deals   : {} (6-Seat Duplicate Rotation = {} hands)",
        cfg.total_deals,
        cfg.total_deals * NUM_SEATS as u64
    );

    for _deal in 1..=cfg.total_deals {
        let deck = deal_cards_prefix(&mut deal_rng, CARDS_PER_MULTIWAY_DEAL);
        let holes: [[Card; 2]; NUM_SEATS] = [
            [deck[0], deck[1]],
            [deck[2], deck[3]],
            [deck[4], deck[5]],
            [deck[6], deck[7]],
            [deck[8], deck[9]],
            [deck[10], deck[11]],
        ];
        let board = [deck[12], deck[13], deck[14], deck[15], deck[16]];

        let mut deal_net = 0.0f64;
        for bot_seat in 0..NUM_SEATS {
            let mut hand_rng = SmallRng::seed_from_u64(deal_rng.random());
            let ret = simulate_multiway_6max_hand(
                bot_seat,
                &holes,
                &board,
                &res,
                &mut trackers,
                &mut hand_rng,
            );
            total_stats.record(ret);
            deal_net += ret;
        }
        duplicate_stats.record(deal_net / NUM_SEATS as f64);
    }

    let avg_chips = duplicate_stats.avg_chips();
    let se_chips = duplicate_stats.se_chips();
    let bb100 = (avg_chips / BIG_BLIND_F64) * 100.0;
    let se_bb100 = (se_chips / BIG_BLIND_F64) * 100.0;
    println!("------------------------------------------------------------");
    println!("Total 6-Max Hands Played : {}", total_stats.hands);
    println!("Multi-Way Win Rate       : {bb100:+.2} bb/100 (±{se_bb100:.2})");
    println!(
        "95% Confidence Interval  : [{:+.2}, {:+.2}] bb/100",
        bb100 - 1.96 * se_bb100,
        bb100 + 1.96 * se_bb100
    );
    println!("============================================================\n");
    bb100
}

fn apply_bot_seat_action(
    res: &MultiwayResources<'_>,
    turn: &BotTurnInfo<'_>,
    state: &mut MultiwayTableState,
    ctx: &mut SubgameContext,
    trackers: &[OpponentTracker],
    rng: &mut SmallRng,
) {
    let mut legal_strs = vec!["fold".to_string(), "call".to_string()];
    if turn.to_call == 0 {
        legal_strs.push("check".to_string());
    }
    if state.raises_this_round < MAX_RAISES_PER_ROUND && turn.my_remaining > turn.to_call {
        legal_strs.push("raise".to_string());
        legal_strs.push("all_in".to_string());
    }
    let primary_opp = state
        .last_aggressor_seat
        .filter(|&s| s != turn.bot_seat && !state.folded[s])
        .unwrap_or_else(|| {
            (0..6)
                .find(|&s| s != turn.bot_seat && !state.folded[s])
                .unwrap_or((turn.bot_seat + 1) % 6)
        });
    let primary_opp_idx = if primary_opp < turn.bot_seat {
        primary_opp
    } else {
        primary_opp - 1
    };
    let mut active_opp_trackers: Vec<&OpponentTracker> = Vec::with_capacity(5);
    let mut active_opp_seats: Vec<Option<u8>> = Vec::with_capacity(5);
    for (s, &is_folded) in state.folded.iter().enumerate() {
        if s != turn.bot_seat && !is_folded {
            let slot = (if s < turn.bot_seat { s } else { s - 1 }) % res.opp_roster.len();
            active_opp_trackers.push(&trackers[slot]);
            active_opp_seats.push(Some(((s + 4) % 6) as u8));
        }
    }
    let icm_bubble_factor = res.icm_payouts.and_then(|payouts| {
        if turn.active_now < 3 || turn.pot <= 0 {
            return None;
        }
        let stacks_f: [f64; 6] =
            std::array::from_fn(|s| f64::from((res.stack_size - state.contribs[s]).max(0)));
        let risk = if turn.to_call > 0 {
            turn.to_call
        } else {
            (turn.pot / 2).max(BIG_BLIND).max(1)
        };
        Some(compute_bubble_factor(&BubbleFactorRequest {
            hero_idx: turn.bot_seat,
            opp_idx: primary_opp,
            stacks: &stacks_f,
            payouts,
            pot_chips: f64::from(turn.pot.max(1)),
            risk_chips: f64::from(risk),
        }))
    });
    let seat_position = Some(((turn.bot_seat + 4) % 6) as u8);
    let my_pos = if turn.bot_seat <= 1 { 1 } else { 0 };
    let opp_contrib = state.contribs[primary_opp];
    let engine_contribs = if my_pos == 0 {
        [state.contribs[turn.bot_seat], opp_contrib]
    } else {
        [opp_contrib, state.contribs[turn.bot_seat]]
    };
    let street_current_bet = (state.current_bet - turn.street_start_bet).max(0);
    let (act_str, amt, _) = decide_action_traced_with_rng(
        &LiveDecisionRequest {
            hole: turn.holes[turn.bot_seat],
            board: turn.board_slice,
            legal: &legal_strs,
            to_call: turn.to_call,
            pot: turn.pot,
            subgame_search: res.enable_subgame_search,
            history: state.history,
            my_player: my_pos,
            contributions: engine_contribs,
            raises_this_round: state.raises_this_round,
            active_opponents: turn.active_now.saturating_sub(1).max(1),
            table_players: NUM_SEATS,
            big_blind: BIG_BLIND,
            my_chips: turn.my_remaining,
            opp_chips: None,
            current_bet: street_current_bet,
            seat_position,
            strategy_index: Some(res.strategy_index),
            solver: Some(res.subgame_solver),
            active_opp_trackers: &active_opp_trackers,
            active_opp_seats: &active_opp_seats,
            icm_bubble_factor,
            preflop_6max: res.preflop_6max,
            preflop_6max_line: Some(state.pf_6max_line),
            primary_opp_seat: Some(((primary_opp + 4) % 6) as u8),
            ..Default::default()
        },
        res.strategy,
        &trackers[primary_opp_idx],
        Some(ctx),
        rng,
    );

    let r_idx = (turn.round - 1) as usize;
    let bot_pf6_seat = ((turn.bot_seat + 4) % 6) as u8;
    match act_str.as_str() {
        "fold" => {
            if turn.to_call > 0 {
                state.folded[turn.bot_seat] = true;
            } else {
                state.history[r_idx].push(CALL_CHECK);
            }
        }
        "all_in" | "allin" => {
            state.contribs[turn.bot_seat] = res.stack_size;
            if state.contribs[turn.bot_seat] > state.current_bet {
                state.current_bet = state.contribs[turn.bot_seat];
                state.raises_this_round = state.raises_this_round.saturating_add(1);
            }
            state.history[r_idx].push(ALL_IN);
            if turn.round == ROUND_PREFLOP {
                state.pf_6max_line.push(bot_pf6_seat, PF6_ALL_IN);
            }
        }
        "raise" | "bet" => {
            let target = (turn.street_start_bet + amt)
                .max(state.current_bet + BIG_BLIND)
                .min(res.stack_size);
            let bet_delta = (target - state.contribs[turn.bot_seat]).max(0);
            state.contribs[turn.bot_seat] = target;
            if target > state.current_bet {
                state.current_bet = target;
                state.raises_this_round = state.raises_this_round.saturating_add(1);
            }
            let hist_act = if bet_delta >= turn.my_remaining {
                ALL_IN
            } else if turn.round >= ROUND_TURN && bet_delta >= (turn.pot * 13 / 10).max(BIG_BLIND) {
                RAISE_OVERBET
            } else if turn.round >= ROUND_FLOP && bet_delta >= (turn.pot * 9 / 10).max(BIG_BLIND) {
                RAISE_POT
            } else if bet_delta >= (turn.pot * 2 / 3).max(BIG_BLIND) {
                RAISE_HALF_POT
            } else if bet_delta >= (turn.pot * 45 / 100).max(BIG_BLIND) {
                RAISE_THIRD_POT
            } else {
                RAISE_MIN
            };
            state.history[r_idx].push(hist_act);
            if turn.round == ROUND_PREFLOP {
                let pf6_act = if hist_act == ALL_IN {
                    PF6_ALL_IN
                } else {
                    PF6_RAISE
                };
                state.pf_6max_line.push(bot_pf6_seat, pf6_act);
            }
        }
        _ => {
            state.contribs[turn.bot_seat] =
                (state.contribs[turn.bot_seat] + turn.to_call).min(res.stack_size);
            state.history[r_idx].push(CALL_CHECK);
            if turn.round == ROUND_PREFLOP && turn.to_call > 0 {
                state.pf_6max_line.push(bot_pf6_seat, PF6_CALL);
            }
        }
    }
}

fn step_multiway_opp_seat(
    seat: usize,
    bot_seat: usize,
    spot: &ArchetypeSpot<'_>,
    res: &MultiwayResources<'_>,
    state: &mut MultiwayTableState,
    trackers: &mut [OpponentTracker],
    rng: &mut SmallRng,
) {
    let opp_idx = if seat < bot_seat { seat } else { seat - 1 };
    let tracker_slot = opp_idx % res.opp_roster.len();
    let mut legal_buf = [0u8; HOLDEM_NUM_ACTIONS];
    let mut legal_len = 0usize;
    if spot.to_call > 0 {
        legal_buf[legal_len] = H_FOLD;
        legal_len += 1;
    }
    legal_buf[legal_len] = CALL_CHECK;
    legal_len += 1;
    if spot.raises_this_round < MAX_RAISES_PER_ROUND
        && state.contribs[seat] + spot.to_call < res.stack_size
    {
        for a in [RAISE_MIN, RAISE_THIRD_POT, RAISE_HALF_POT] {
            legal_buf[legal_len] = a;
            legal_len += 1;
        }
        if spot.round >= ROUND_FLOP && spot.raises_this_round <= 1 {
            legal_buf[legal_len] = RAISE_POT;
            legal_len += 1;
        }
        if spot.round >= ROUND_TURN && spot.raises_this_round == 0 {
            legal_buf[legal_len] = RAISE_OVERBET;
            legal_len += 1;
        }
        legal_buf[legal_len] = ALL_IN;
        legal_len += 1;
    }
    let act = sample_archetype_action(
        res.opp_roster[tracker_slot],
        &OppSpot {
            round: spot.round,
            hole: spot.hole,
            board: spot.board_slice,
            legal: &legal_buf[..legal_len],
            to_call: spot.to_call,
            pot: spot.pot,
        },
        rng,
    );
    let prev_c = state.contribs[seat];
    match act {
        H_FOLD => {
            if spot.to_call > 0 {
                state.folded[seat] = true;
            }
        }
        ALL_IN => {
            state.contribs[seat] = res.stack_size;
            if state.contribs[seat] > state.current_bet {
                state.current_bet = state.contribs[seat];
                state.raises_this_round = state.raises_this_round.saturating_add(1);
            }
        }
        RAISE_OVERBET | RAISE_POT | RAISE_HALF_POT | RAISE_THIRD_POT | RAISE_MIN => {
            let add = match act {
                RAISE_OVERBET => (spot.pot * 3 / 2).max(BIG_BLIND * 2),
                RAISE_POT => spot.pot.max(BIG_BLIND * 2),
                RAISE_HALF_POT => (spot.pot * 3 / 4).max(BIG_BLIND * 2),
                RAISE_THIRD_POT => (spot.pot / 2).max(BIG_BLIND * 2),
                _ => (spot.pot / 3).max(BIG_BLIND * 2),
            };
            let target = (state.current_bet + add).min(res.stack_size);
            state.contribs[seat] = target;
            if target > state.current_bet {
                state.current_bet = target;
                state.raises_this_round = state.raises_this_round.saturating_add(1);
            }
        }
        _ => {
            state.contribs[seat] = (state.contribs[seat] + spot.to_call).min(res.stack_size);
        }
    }
    let bet_added = (state.contribs[seat] - prev_c).max(0);
    if spot.round == ROUND_PREFLOP {
        let opp_pf6_seat = ((seat + 4) % 6) as u8;
        state.opp_acted_pf[tracker_slot] = true;
        if act == ALL_IN {
            state.opp_pf_vpip[tracker_slot] = true;
            state.opp_pf_pfr[tracker_slot] = true;
            state.pf_6max_line.push(opp_pf6_seat, PF6_ALL_IN);
        } else if act >= RAISE_MIN {
            state.opp_pf_vpip[tracker_slot] = true;
            state.opp_pf_pfr[tracker_slot] = true;
            state.pf_6max_line.push(opp_pf6_seat, PF6_RAISE);
        } else if act == CALL_CHECK && spot.to_call > 0 {
            state.opp_pf_vpip[tracker_slot] = true;
            state.pf_6max_line.push(opp_pf6_seat, PF6_CALL);
        }
    }
    trackers[tracker_slot].record_action_street_detailed(
        act,
        spot.round,
        spot.to_call > 0,
        bet_added,
        spot.pot,
    );
    if act != H_FOLD {
        state.history[(spot.round - 1) as usize].push(act);
    }
}

struct MultiwayRoundContext<'a> {
    bot_seat: usize,
    holes: &'a [[Card; 2]; 6],
    board_slice: &'a [Card],
    round: u8,
}

fn run_multiway_round(
    rctx: &MultiwayRoundContext<'_>,
    res: &MultiwayResources<'_>,
    state: &mut MultiwayTableState,
    ctx: &mut SubgameContext,
    trackers: &mut [OpponentTracker],
    rng: &mut SmallRng,
) {
    let street_start_bet = if rctx.round == ROUND_PREFLOP {
        0
    } else {
        state.current_bet
    };
    state.raises_this_round = 0;
    let mut needs_action = [false; 6];
    for (seat, flag) in needs_action.iter_mut().enumerate() {
        if !state.folded[seat] && state.contribs[seat] < res.stack_size {
            *flag = true;
        }
    }
    let mut cursor = if rctx.round == ROUND_PREFLOP { 2 } else { 0 };
    let mut safety_steps = 0;

    while needs_action.iter().any(|&n| n) && safety_steps < 36 {
        safety_steps += 1;
        let seat = cursor % 6;
        cursor = (seat + 1) % 6;
        if state.folded[seat] || state.contribs[seat] >= res.stack_size || !needs_action[seat] {
            needs_action[seat] = false;
            continue;
        }
        let active_now = state.folded.iter().filter(|&&f| !f).count();
        if active_now <= 1 {
            break;
        }
        let to_call = (state.current_bet - state.contribs[seat]).max(0);
        let pot: i32 = state.contribs.iter().sum();
        let my_remaining = (res.stack_size - state.contribs[seat]).max(0);
        let prev_current_bet = state.current_bet;

        if seat == rctx.bot_seat {
            let turn = BotTurnInfo {
                bot_seat: rctx.bot_seat,
                holes: rctx.holes,
                board_slice: rctx.board_slice,
                round: rctx.round,
                to_call,
                pot,
                my_remaining,
                active_now,
                street_start_bet,
            };
            apply_bot_seat_action(res, &turn, state, ctx, trackers, rng);
        } else {
            let spot = ArchetypeSpot {
                hole: &rctx.holes[seat],
                board_slice: rctx.board_slice,
                round: rctx.round,
                to_call,
                pot,
                raises_this_round: state.raises_this_round,
            };
            step_multiway_opp_seat(seat, rctx.bot_seat, &spot, res, state, trackers, rng);
        }

        needs_action[seat] = false;
        if state.current_bet > prev_current_bet {
            state.last_aggressor_seat = Some(seat);
            for other in 0..6 {
                if other != seat && !state.folded[other] && state.contribs[other] < res.stack_size {
                    needs_action[other] = true;
                }
            }
        }
    }
}

fn finalize_multiway_hand(
    bot_seat: usize,
    holes: &[[Card; 2]; 6],
    full_board: &[Card; 5],
    state: &MultiwayTableState,
) -> f64 {
    let total_pot: i32 = state.contribs.iter().sum();
    let survivors: Vec<usize> = (0..6).filter(|&s| !state.folded[s]).collect();
    if survivors.len() == 1 {
        if survivors[0] == bot_seat {
            (total_pot - state.contribs[bot_seat]) as f64
        } else {
            -(state.contribs[bot_seat] as f64)
        }
    } else {
        let mut best_score = 0u64;
        let mut winners = Vec::new();
        for &s in &survivors {
            let sc = evaluate_7cards(&holes[s], full_board);
            if sc > best_score {
                best_score = sc;
                winners.clear();
                winners.push(s);
            } else if sc == best_score {
                winners.push(s);
            }
        }
        if winners.contains(&bot_seat) {
            (total_pot as f64 / winners.len() as f64) - state.contribs[bot_seat] as f64
        } else {
            -(state.contribs[bot_seat] as f64)
        }
    }
}

fn simulate_multiway_6max_hand(
    bot_seat: usize,
    holes: &[[Card; 2]; 6],
    full_board: &[Card; 5],
    res: &MultiwayResources<'_>,
    trackers: &mut [OpponentTracker],
    rng: &mut SmallRng,
) -> f64 {
    let mut state = MultiwayTableState {
        folded: [false; 6],
        contribs: [SMALL_BLIND, BIG_BLIND, 0, 0, 0, 0],
        current_bet: BIG_BLIND,
        raises_this_round: 0,
        last_aggressor_seat: None,
        history: [RoundHistory::new(); 4],
        pf_6max_line: Preflop6MaxLine::new(),
        opp_acted_pf: [false; 5],
        opp_pf_vpip: [false; 5],
        opp_pf_pfr: [false; 5],
    };
    let mut ctx = SubgameContext::new();

    for round in ROUND_PREFLOP..=ROUND_RIVER {
        if state.folded.iter().filter(|&&f| !f).count() <= 1 {
            break;
        }
        if (0..6)
            .filter(|&s| !state.folded[s] && state.contribs[s] < res.stack_size)
            .count()
            <= 1
        {
            continue;
        }
        let board_slice: &[Card] = match round {
            ROUND_PREFLOP => &[],
            ROUND_FLOP => &full_board[0..3],
            ROUND_TURN => &full_board[0..4],
            _ => &full_board[0..5],
        };
        let rctx = MultiwayRoundContext {
            bot_seat,
            holes,
            board_slice,
            round,
        };
        run_multiway_round(&rctx, res, &mut state, &mut ctx, trackers, rng);
    }

    for (i, t) in trackers.iter_mut().enumerate() {
        if state.opp_acted_pf[i] {
            let opp_seat = if i < bot_seat { i } else { i + 1 };
            t.record_preflop_positional(opp_seat == 0, state.opp_pf_vpip[i], state.opp_pf_pfr[i]);
        }
        t.end_hand();
    }

    finalize_multiway_hand(bot_seat, holes, full_board, &state)
}
