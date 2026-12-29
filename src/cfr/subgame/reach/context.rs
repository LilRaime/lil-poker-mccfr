/*! Opponent Reach Request and Street Action-Line Context Extraction */

use crate::game::{
    config::{CALL_CHECK, NUM_PREFLOP_BUCKETS, RAISE_MIN, ROUND_FLOP, ROUND_RIVER, ROUND_TURN},
    holdem::{Card, Suit},
};

#[derive(Debug, Clone, Copy)]
pub struct ReachRequest<'a> {
    pub remaining_deck: &'a [Card],
    pub board: &'a [Card],
    pub round: u8,
    pub target_player: Option<usize>,
    pub active_player: Option<usize>,
    pub opp_vpip: Option<f64>,
    pub opp_pfr: Option<f64>,
    pub opp_aggression: Option<f64>,
    pub opp_overbet_value_rate: Option<f64>,
    pub opp_small_bet_bluff_rate: Option<f64>,
    pub facing_bet_pot_ratio: Option<f64>,
    pub eff_stack_bb: Option<i32>,
    pub preflop_prior_override: Option<&'a [f64; NUM_PREFLOP_BUCKETS]>,
}

impl Default for ReachRequest<'_> {
    fn default() -> Self {
        Self {
            remaining_deck: &[],
            board: &[],
            round: ROUND_FLOP,
            target_player: None,
            active_player: None,
            opp_vpip: None,
            opp_pfr: None,
            opp_aggression: None,
            opp_overbet_value_rate: None,
            opp_small_bet_bluff_rate: None,
            facing_bet_pot_ratio: None,
            eff_stack_bb: None,
            preflop_prior_override: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ReachContext {
    pub opp_raised_pf: bool,
    pub opp_called_pf: bool,
    pub opp_3bet_pf: bool,
    pub opp_limped_pf: bool,
    pub max_opp_raise_flop: u8,
    pub opp_raised_flop: bool,
    pub opp_called_flop: bool,
    pub max_opp_raise_turn: u8,
    pub opp_raised_turn: bool,
    pub opp_called_turn: bool,
    pub max_opp_raise_river: u8,
    pub opp_raised_river: bool,
    pub flop_board_paired: bool,
    pub turn_board_paired: bool,
    pub river_board_paired: bool,
    pub monotone_suit: Option<Suit>,
    pub has_flop_actions: bool,
    pub has_turn_actions: bool,
    pub has_river_actions: bool,
    pub bluff_mult: f64,
    pub overbet_value_rate: Option<f64>,
    pub small_bet_bluff_rate: Option<f64>,
    pub facing_bet_pot_ratio: Option<f64>,
}

pub(super) struct ExtractedReachContext {
    pub(super) ctx: ReachContext,
    pub(super) flop_indexed: Vec<(usize, u8)>,
    pub(super) turn_indexed: Vec<(usize, u8)>,
    pub(super) river_indexed: Vec<(usize, u8)>,
}

fn collect_target_indexed_actions(
    actions: &[u8],
    street: u8,
    round: u8,
    target_player: Option<usize>,
    active_player: Option<usize>,
) -> Vec<(usize, u8)> {
    let Some(tp) = target_player else {
        return actions.iter().copied().enumerate().collect();
    };
    actions
        .iter()
        .enumerate()
        .filter(|&(idx, _)| {
            if street == round {
                match active_player {
                    Some(ap) if tp == ap => (actions.len() - idx).is_multiple_of(2),
                    _ => (actions.len() - 1 - idx).is_multiple_of(2),
                }
            } else {
                (1 - idx % 2) == tp || actions.len() == 1
            }
        })
        .map(|(idx, &a)| (idx, a))
        .collect()
}

fn is_prefix_paired(board: &[Card], len: usize) -> bool {
    if board.len() < len {
        return false;
    }
    let mut rc = [0u8; 13];
    for c in &board[..len] {
        rc[c.rank as usize] += 1;
    }
    rc.iter().any(|&cnt| cnt >= 2)
}

pub(super) fn find_monotone_suit(board: &[Card]) -> Option<Suit> {
    let mut suit_counts = [0u8; 4];
    for c in board {
        suit_counts[c.suit as usize] += 1;
    }
    suit_counts
        .iter()
        .enumerate()
        .find(|&(_, &cnt)| cnt >= 3)
        .map(|(s_idx, _)| match s_idx {
            0 => Suit::Clubs,
            1 => Suit::Diamonds,
            2 => Suit::Hearts,
            _ => Suit::Spades,
        })
}

pub(super) fn extract_reach_context<H: crate::cfr::abstraction::HistoryActions + ?Sized>(
    req: &ReachRequest<'_>,
    history: &H,
) -> ExtractedReachContext {
    let board = req.board;
    let round = req.round;
    let target_player = req.target_player;
    let active_player = req.active_player;
    let opp_aggression = req.opp_aggression;
    let (opp_raised_pf, opp_called_pf, opp_3bet_pf, opp_limped_pf) = if let Some(tp) = target_player
    {
        let actions = history.actions_in_round(0);
        let opp_actions: Vec<u8> = actions
            .iter()
            .enumerate()
            .filter(|(idx, _)| idx % 2 == tp)
            .map(|(_, &a)| a)
            .collect();
        let opp_raised = opp_actions.iter().any(|&a| a >= RAISE_MIN);
        let opp_called = opp_actions.contains(&CALL_CHECK);

        let mut is_3bet = false;
        for (idx, &a) in actions.iter().enumerate() {
            if idx % 2 == tp && a >= RAISE_MIN {
                let prior_raises = actions[..idx].iter().filter(|&&pa| pa >= RAISE_MIN).count();
                if prior_raises >= 1 {
                    is_3bet = true;
                    break;
                }
            }
        }
        if opp_actions.iter().filter(|&&a| a >= RAISE_MIN).count() >= 2 {
            is_3bet = true;
        }
        let total_pf_raises = actions.iter().filter(|&&a| a >= RAISE_MIN).count();
        let is_limped =
            total_pf_raises == 0 && (opp_called || actions.iter().all(|&a| a == CALL_CHECK));
        (opp_raised, opp_called, is_3bet, is_limped)
    } else {
        let actions = history.actions_in_round(0);
        let total_pf_raises = actions.iter().filter(|&&a| a >= RAISE_MIN).count();
        let opp_raised = actions.iter().any(|&a| a >= RAISE_MIN);
        let opp_called = actions.contains(&CALL_CHECK);
        (
            opp_raised,
            opp_called,
            total_pf_raises >= 2,
            total_pf_raises == 0 && actions.iter().all(|&a| a == CALL_CHECK),
        )
    };

    let collect_street = |round_idx: usize, street_round: u8| {
        let acts = collect_target_indexed_actions(
            history.actions_in_round(round_idx),
            street_round,
            round,
            target_player,
            active_player,
        );
        let max_raise = acts
            .iter()
            .map(|&(_, a)| a)
            .filter(|&a| a >= RAISE_MIN)
            .max()
            .unwrap_or(0);
        (acts, max_raise)
    };
    let (flop_indexed, max_opp_raise_flop) = collect_street(1, ROUND_FLOP);
    let (turn_indexed, max_opp_raise_turn) = collect_street(2, ROUND_TURN);
    let (river_indexed, max_opp_raise_river) = collect_street(3, ROUND_RIVER);

    let flop_street_had_bet = history.actions_in_round(1).iter().any(|&a| a >= RAISE_MIN);
    let turn_street_had_bet = history.actions_in_round(2).iter().any(|&a| a >= RAISE_MIN);
    let opp_called_flop = flop_street_had_bet && flop_indexed.iter().any(|&(_, a)| a == CALL_CHECK);
    let opp_called_turn = turn_street_had_bet && turn_indexed.iter().any(|&(_, a)| a == CALL_CHECK);

    let ctx = ReachContext {
        opp_raised_pf,
        opp_called_pf,
        opp_3bet_pf,
        opp_limped_pf,
        max_opp_raise_flop,
        opp_raised_flop: max_opp_raise_flop >= RAISE_MIN,
        opp_called_flop,
        max_opp_raise_turn,
        opp_raised_turn: max_opp_raise_turn >= RAISE_MIN,
        opp_called_turn,
        max_opp_raise_river,
        opp_raised_river: max_opp_raise_river >= RAISE_MIN,
        flop_board_paired: is_prefix_paired(board, 3),
        turn_board_paired: is_prefix_paired(board, 4),
        river_board_paired: is_prefix_paired(board, 5),
        monotone_suit: find_monotone_suit(board),
        has_flop_actions: !flop_indexed.is_empty(),
        has_turn_actions: !turn_indexed.is_empty(),
        has_river_actions: !river_indexed.is_empty(),
        bluff_mult: opp_aggression.unwrap_or(1.0).clamp(0.30, 4.5),
        overbet_value_rate: req.opp_overbet_value_rate,
        small_bet_bluff_rate: req.opp_small_bet_bluff_rate,
        facing_bet_pot_ratio: req.facing_bet_pot_ratio,
    };
    ExtractedReachContext {
        ctx,
        flop_indexed,
        turn_indexed,
        river_indexed,
    }
}
