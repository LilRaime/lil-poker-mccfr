/*!
 * `TexasHoldemGame` state machine, transitions, betting logic, and payoffs.
 */

use rand::{Rng, RngExt};

use super::{
    actions::{
        LegalActionsQuery, compute_action_contribution, fill_legal_actions_buf_with_contribs,
        is_betting_round_over,
    },
    eval::evaluate_7cards,
    types::{ALL_52_CARDS, Board, Card, DeckRemaining, RoundHistory},
};
use crate::game::config::{
    BIG_BLIND, FOLD, HOLDEM_NUM_ACTIONS, NUM_CARDS_DECK, NUM_COMMUNITY_CARDS, NUM_HOLE_CARDS,
    NUM_PLAYERS, NUM_ROUNDS, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN, SMALL_BLIND,
    STACK_SIZE,
};

const CARDS_PER_DEAL: usize = NUM_PLAYERS * NUM_HOLE_CARDS + NUM_COMMUNITY_CARDS;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TexasHoldemGame {
    pub hole: [[Card; NUM_HOLE_CARDS]; NUM_PLAYERS],
    pub board: Board,
    pub deck_remaining: DeckRemaining,
    pub current_player: usize,
    pub round: u8,
    pub raises_this_round: u8,
    pub stack_size: i32,
    pub contributions: [i32; NUM_PLAYERS],
    pub history: [RoundHistory; NUM_ROUNDS],
    pub terminal: bool,
    pub returns: [f64; NUM_PLAYERS],
    pub showdown_outcome: i8,
    pub is_wet_flop: bool,
}

impl TexasHoldemGame {
    pub fn new_random_with_stack<R: Rng>(rng: &mut R, stack_size: i32) -> Self {
        Self::new_random(rng).with_stack(stack_size)
    }

    pub fn new_random<R: Rng>(rng: &mut R) -> Self {
        let mut deck = ALL_52_CARDS;
        /* Partial Fisher-Yates shuffle: only CARDS_PER_DEAL (9 cards) needed per episode */
        for i in 0..CARDS_PER_DEAL {
            let j = rng.random_range(i..NUM_CARDS_DECK);
            deck.swap(i, j);
        }

        let hole0 = [deck[0], deck[1]];
        let hole1 = [deck[2], deck[3]];
        let runout = &deck[4..CARDS_PER_DEAL];
        Self::new_dealt_with_stack(hole0, hole1, runout, STACK_SIZE)
    }

    pub fn new_dealt(
        hole0: [Card; NUM_HOLE_CARDS],
        hole1: [Card; NUM_HOLE_CARDS],
        runout: &[Card],
    ) -> Self {
        Self::new_dealt_with_stack(hole0, hole1, runout, STACK_SIZE)
    }

    pub fn new_dealt_with_stack(
        hole0: [Card; NUM_HOLE_CARDS],
        hole1: [Card; NUM_HOLE_CARDS],
        runout: &[Card],
        stack_size: i32,
    ) -> Self {
        let eff_stack = stack_size.max(BIG_BLIND * 2);
        let deck_rem = DeckRemaining::from_slice(runout);
        let r5 = deck_rem.peek5();
        let showdown_outcome = if runout.len() >= NUM_COMMUNITY_CARDS {
            let s0 = evaluate_7cards(&hole0, r5);
            let s1 = evaluate_7cards(&hole1, r5);
            s0.cmp(&s1) as i8
        } else {
            i8::MIN
        };
        let is_wet_flop =
            r5[0].suit == r5[1].suit || r5[0].suit == r5[2].suit || r5[1].suit == r5[2].suit;

        TexasHoldemGame {
            hole: [hole0, hole1],
            board: Board::new(),
            deck_remaining: deck_rem,
            current_player: 0,
            round: ROUND_PREFLOP,
            raises_this_round: 0,
            stack_size: eff_stack,
            contributions: [SMALL_BLIND.min(eff_stack), BIG_BLIND.min(eff_stack)],
            history: [RoundHistory::new(); NUM_ROUNDS],
            terminal: false,
            returns: [0.0, 0.0],
            showdown_outcome,
            is_wet_flop,
        }
    }

    pub fn with_stack(mut self, stack_size: i32) -> Self {
        let eff_stack = stack_size.max(BIG_BLIND * 2);
        self.stack_size = eff_stack;
        self.contributions[0] = self.contributions[0].min(eff_stack);
        self.contributions[1] = self.contributions[1].min(eff_stack);
        self
    }

    #[inline(always)]
    pub fn is_terminal(&self) -> bool {
        self.terminal
    }

    #[inline(always)]
    pub fn get_returns(&self) -> [f64; 2] {
        self.returns
    }

    #[inline(always)]
    pub fn current_player(&self) -> usize {
        self.current_player
    }

    #[inline(always)]
    pub fn legal_actions_buf(&self, out: &mut [u8; HOLDEM_NUM_ACTIONS]) -> usize {
        if self.terminal {
            return 0;
        }
        let mut contribs = [0i32; HOLDEM_NUM_ACTIONS];
        fill_legal_actions_buf_with_contribs(
            &LegalActionsQuery {
                contributions: self.contributions,
                current_player: self.current_player,
                round: self.round,
                raises_this_round: self.raises_this_round,
                stack_cap: self.stack_size,
                is_wet_flop: self.is_wet_flop,
            },
            out,
            &mut contribs,
        )
    }

    pub fn legal_actions(&self) -> Vec<u8> {
        let mut buf = [0u8; HOLDEM_NUM_ACTIONS];
        let n = self.legal_actions_buf(&mut buf);
        buf[..n].to_vec()
    }

    #[inline(always)]
    pub fn apply_action(&self, action: u8) -> TexasHoldemGame {
        let mut next = *self;
        let r_idx = (next.round - 1) as usize;
        next.history[r_idx].push(action);

        let stack_cap = next.stack_size;
        let opp = 1 - next.current_player;

        if action == FOLD {
            let winner = opp;
            let loser = next.current_player;
            next.returns[winner] = next.contributions[loser] as f64;
            next.returns[loser] = -(next.contributions[loser] as f64);
            next.terminal = true;
            return next;
        }

        let (new_contrib, raised) = compute_action_contribution(
            action,
            next.contributions,
            next.current_player,
            next.round,
            next.raises_this_round,
            stack_cap,
            next.is_wet_flop,
        );
        next.contributions[next.current_player] = new_contrib;
        if raised {
            next.raises_this_round += 1;
        }

        let round_over = is_betting_round_over(next.history[r_idx].as_slice());

        if round_over {
            next.raises_this_round = 0;
            if next.contributions[0] >= stack_cap && next.contributions[1] >= stack_cap {
                while next.board.len() < NUM_COMMUNITY_CARDS && !next.deck_remaining.is_empty() {
                    next.board.push(next.deck_remaining.deal_one());
                }
                next.round = NUM_ROUNDS as u8;
                next.resolve_showdown();
                return next;
            }
            if next.round == ROUND_PREFLOP {
                /* Deal Flop (3 cards). Postflop BB (player 1) acts first! */
                next.round = ROUND_FLOP;
                next.board.push(next.deck_remaining.deal_one());
                next.board.push(next.deck_remaining.deal_one());
                next.board.push(next.deck_remaining.deal_one());
                next.current_player = 1;
            } else if next.round == ROUND_FLOP {
                /* Deal Turn (1 card). Postflop BB (player 1) acts first! */
                next.round = ROUND_TURN;
                next.board.push(next.deck_remaining.deal_one());
                next.current_player = 1;
            } else if next.round == ROUND_TURN {
                /* Deal River (1 card). Postflop BB (player 1) acts first! */
                next.round = ROUND_RIVER;
                next.board.push(next.deck_remaining.deal_one());
                next.current_player = 1;
            } else {
                next.resolve_showdown();
            }
        } else {
            next.current_player = opp;
        }

        next
    }

    fn resolve_showdown(&mut self) {
        let outcome = if self.showdown_outcome != i8::MIN && self.board.len() == NUM_COMMUNITY_CARDS
        {
            self.showdown_outcome
        } else {
            let score0 = evaluate_7cards(&self.hole[0], &self.board);
            let score1 = evaluate_7cards(&self.hole[1], &self.board);
            score0.cmp(&score1) as i8
        };

        let pot = self.contributions[0] + self.contributions[1];
        if outcome > 0 {
            self.returns[0] = (pot - self.contributions[0]) as f64;
            self.returns[1] = -(self.contributions[1] as f64);
        } else if outcome < 0 {
            self.returns[0] = -(self.contributions[0] as f64);
            self.returns[1] = (pot - self.contributions[1]) as f64;
        } else {
            self.returns[0] = 0.0;
            self.returns[1] = 0.0;
        }
        self.terminal = true;
    }
}
