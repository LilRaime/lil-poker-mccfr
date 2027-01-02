mod exact_combo;
mod multiway;
mod reach;
mod solver;

pub(crate) use crate::cards_helper::{board, card, hole};
use std::collections::HashMap;

use lil_poker_mccfr::{
    cfr::{
        OppStreetProfile, OpponentReachDistribution, SubgameContext, SubgameRequest, SubgameSolver,
        abstraction::HistoryActions, subgame::SubgameExploitabilityReport,
    },
    game::{
        config::{BIG_BLIND, HOLDEM_NUM_ACTIONS, ROUND_FLOP, ROUND_RIVER, ROUND_TURN},
        holdem::{ALL_52_CARDS, Card},
    },
};

pub(crate) fn remaining_deck_excluding(used: &[Card]) -> Vec<Card> {
    ALL_52_CARDS
        .iter()
        .copied()
        .filter(|c| !used.contains(c))
        .collect()
}

pub(crate) fn combo_weight(dist: &OpponentReachDistribution, c1: Card, c2: Card) -> f64 {
    dist.combos
        .iter()
        .zip(dist.weights.iter())
        .find(|(c, _)| (c[0] == c1 && c[1] == c2) || (c[0] == c2 && c[1] == c1))
        .map_or(0.0, |(_, &w)| w)
}

#[derive(Clone)]
pub(crate) struct SubgameSpot {
    pub hole: [Card; 2],
    pub board: Vec<Card>,
    pub round: u8,
    pub my_player: usize,
    pub contributions: [i32; 2],
    pub raises_this_round: u8,
    pub opp_vpip: Option<f64>,
    pub opp_pfr: Option<f64>,
    pub opp_aggression: Option<f64>,
    pub opp_profile: Option<OppStreetProfile>,
}

impl SubgameSpot {
    pub(crate) fn new(hole_str: &str, board_str: &str) -> Self {
        let b = board(board_str);
        let round = match b.len() {
            3 => ROUND_FLOP,
            4 => ROUND_TURN,
            _ => ROUND_RIVER,
        };
        Self {
            hole: hole(hole_str),
            board: b,
            round,
            my_player: 0,
            contributions: [BIG_BLIND, BIG_BLIND],
            raises_this_round: 0,
            opp_vpip: None,
            opp_pfr: None,
            opp_aggression: None,
            opp_profile: None,
        }
    }

    pub(crate) fn with_hole(mut self, hole_str: &str) -> Self {
        self.hole = hole(hole_str);
        self
    }

    pub(crate) fn player(mut self, my_player: usize) -> Self {
        self.my_player = my_player;
        self
    }

    pub(crate) fn contribs(mut self, c0: i32, c1: i32) -> Self {
        self.contributions = [c0, c1];
        self
    }

    pub(crate) fn raises(mut self, raises: u8) -> Self {
        self.raises_this_round = raises;
        self
    }

    pub(crate) fn opp_stats(mut self, vpip: f64, pfr: f64, agg: f64) -> Self {
        self.opp_vpip = Some(vpip);
        self.opp_pfr = Some(pfr);
        self.opp_aggression = Some(agg);
        self
    }

    pub(crate) fn profile(mut self, profile: OppStreetProfile) -> Self {
        self.opp_profile = Some(profile);
        self
    }

    fn request(&self) -> SubgameRequest<'_> {
        SubgameRequest {
            hole: self.hole,
            board: &self.board,
            round: self.round,
            my_player: self.my_player,
            contributions: self.contributions,
            raises_this_round: self.raises_this_round,
            opp_vpip: self.opp_vpip,
            opp_pfr: self.opp_pfr,
            opp_aggression: self.opp_aggression,
            opp_profile: self.opp_profile,
            ..Default::default()
        }
    }

    pub(crate) fn solve<H: HistoryActions + ?Sized>(
        &self,
        solver: &SubgameSolver,
        history: &H,
        ctx: Option<&mut SubgameContext>,
    ) -> Vec<f64> {
        solver.solve(&self.request(), history, ctx)
    }

    pub(crate) fn eval_convergence<H: HistoryActions + ?Sized>(
        &self,
        solver: &SubgameSolver,
        history: &H,
        ctx: Option<&mut SubgameContext>,
    ) -> SubgameExploitabilityReport {
        solver.evaluate_root_convergence::<_, HashMap<String, Vec<f64>>>(
            &self.request(),
            history,
            None,
            ctx,
        )
    }
}

pub(crate) fn assert_valid_probs(probs: &[f64], tol: f64, label: &str) {
    assert_eq!(
        probs.len(),
        HOLDEM_NUM_ACTIONS,
        "{label}: expected 6 actions"
    );
    assert!(
        probs.iter().all(|x| x.is_finite()),
        "{label}: non-finite probability in {probs:?}"
    );
    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < tol,
        "{label}: probs must sum to 1.0 (tol={tol}), got {sum}"
    );
}

pub(crate) fn assert_deterministic<H: HistoryActions + ?Sized>(
    solver: &SubgameSolver,
    spot: &SubgameSpot,
    history: &H,
    label: &str,
) -> Vec<f64> {
    let p1 = spot.solve(solver, history, None);
    let p2 = spot.solve(solver, history, None);
    for (a, b) in p1.iter().zip(p2.iter()) {
        assert!(
            (a - b).abs() < 1e-12,
            "{label}: solve must be deterministic"
        );
    }
    p1
}

pub(crate) fn l1_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum()
}
