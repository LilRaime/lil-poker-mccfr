/*!
 * Leduc Poker game implementation (2 players, 6-card deck).
 * Actions: 0 = Fold, 1 = Call/Check, 2 = Raise.
 */
use rand::seq::SliceRandom;

use crate::game::{
    card::{ALL_CARDS, Card},
    holdem::RoundHistory,
};

pub const FOLD: u8 = 0;
pub const CALL: u8 = 1;
pub const RAISE: u8 = 2;

pub const NUM_ACTIONS: usize = 3;

/** Compact round-history string used as part of the infoset key. */
#[inline(always)]
fn action_char(a: u8) -> char {
    match a {
        FOLD => 'f',
        CALL => 'c',
        RAISE => 'r',
        _ => '?',
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeducGame {
    pub hole: [Card; 2],
    board_card: Card,
    pub board: Option<Card>,
    pub current_player: usize,
    pub round: u8,
    pub raises_this_round: u8,
    pub contributions: [i32; 2],
    pub history: [RoundHistory; 2],
    pub terminal: bool,
    pub returns: [f64; 2],
}

impl LeducGame {
    /** Create a new shuffled game. Deals hole cards AND community card upfront. */
    pub fn new_random<R: rand::Rng>(rng: &mut R) -> Self {
        let mut deck = ALL_CARDS;
        deck.shuffle(rng);
        LeducGame::new_with_cards(deck[0], deck[1], deck[2])
    }

    /** Create a game with a specific card deal (for exploitability enumeration). */
    pub fn new_with_cards(hole0: Card, hole1: Card, board: Card) -> Self {
        LeducGame {
            hole: [hole0, hole1],
            board_card: board,
            board: None,
            current_player: 0,
            round: 1,
            raises_this_round: 0,
            contributions: [1, 1],
            history: [RoundHistory::new(), RoundHistory::new()],
            terminal: false,
            returns: [0.0, 0.0],
        }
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

    /** Legal actions at the current node into a stack buffer. */
    #[inline(always)]
    pub fn legal_actions_buf(&self, out: &mut [u8; 3]) -> usize {
        if self.terminal {
            return 0;
        }
        let round_idx = (self.round - 1) as usize;
        let history = &self.history[round_idx];
        let last = history.last().copied();

        match last {
            Some(RAISE) => {
                if self.raises_this_round < 2 {
                    out[0] = FOLD;
                    out[1] = CALL;
                    out[2] = RAISE;
                    3
                } else {
                    out[0] = FOLD;
                    out[1] = CALL;
                    2
                }
            }
            _ => {
                out[0] = CALL;
                out[1] = RAISE;
                2
            }
        }
    }

    pub fn legal_actions(&self) -> Vec<u8> {
        let mut buf = [0u8; 3];
        let n = self.legal_actions_buf(&mut buf);
        buf[..n].to_vec()
    }

    /** Fast zero-allocation information set key into String buffer */
    #[inline(always)]
    pub fn infoset_key_buf(&self, player: usize, out: &mut String) {
        out.clear();
        let card = self.hole[player].name();
        let board = match self.board {
            Some(c) => c.name(),
            None => "_",
        };
        out.push_str(card);
        out.push('/');
        out.push_str(board);
        out.push('/');
        for &a in self.history[0].iter() {
            out.push(action_char(a));
        }
        out.push('/');
        for &a in self.history[1].iter() {
            out.push(action_char(a));
        }
    }

    /** Information set key for player */
    pub fn infoset_key(&self, player: usize) -> String {
        let mut s = String::with_capacity(16);
        self.infoset_key_buf(player, &mut s);
        s
    }

    /** Apply action and return resulting game state */
    #[inline(always)]
    pub fn apply_action(&self, action: u8) -> LeducGame {
        let mut next = *self;
        let round_idx = (next.round - 1) as usize;
        next.history[round_idx].push(action);

        match action {
            FOLD => {
                let pot = next.contributions[0] + next.contributions[1];
                let winner = 1 - next.current_player;
                next.returns[winner] = (pot - next.contributions[winner]) as f64;
                next.returns[next.current_player] =
                    -(next.contributions[next.current_player]) as f64;
                next.terminal = true;
            }

            CALL => {
                let opp = 1 - next.current_player;
                let diff =
                    (next.contributions[opp] - next.contributions[next.current_player]).max(0);
                next.contributions[next.current_player] += diff;

                next = next.advance_round_if_done();
            }

            RAISE => {
                let bet = if next.round == 1 { 2 } else { 4 };
                let opp = 1 - next.current_player;
                let diff =
                    (next.contributions[opp] - next.contributions[next.current_player]).max(0);
                next.contributions[next.current_player] += diff + bet;
                next.raises_this_round += 1;
                next.current_player = 1 - next.current_player;
            }

            _ => unreachable!(),
        }

        next
    }

    /** Advance round if check-check or raise-call occurs */
    #[inline(always)]
    fn advance_round_if_done(mut self) -> LeducGame {
        let round_idx = (self.round - 1) as usize;
        let history = &self.history[round_idx];

        let round_over = {
            let n = history.len();
            if n < 2 {
                false
            } else {
                let last = history[n - 1];
                let prev = history[n - 2];
                (last == CALL && prev == CALL) || (last == CALL && prev == RAISE)
            }
        };

        if !round_over {
            self.current_player = 1 - self.current_player;
            return self;
        }

        if self.round == 1 {
            self.board = Some(self.board_card);
            self.round = 2;
            self.raises_this_round = 0;
            self.current_player = 0;
        } else {
            self.resolve_showdown();
        }

        self
    }

    /** Compute terminal showdown returns for `[player 0, player 1]` given hole cards, board, and contributions. */
    pub fn showdown_returns(
        hole0: Card,
        hole1: Card,
        board: Card,
        contributions: [i32; 2],
    ) -> [f64; 2] {
        let pot = contributions[0] + contributions[1];
        let board_rank = board.rank;
        let rank0 = hole0.rank;
        let rank1 = hole1.rank;

        let pair0 = rank0 == board_rank;
        let pair1 = rank1 == board_rank;

        let winner: Option<usize> = match (pair0, pair1) {
            (true, false) => Some(0),
            (false, true) => Some(1),
            (true, true) => None,
            (false, false) => {
                if (rank0 as u8) > (rank1 as u8) {
                    Some(0)
                } else if (rank1 as u8) > (rank0 as u8) {
                    Some(1)
                } else {
                    None
                }
            }
        };

        match winner {
            Some(w) => {
                let loser = 1 - w;
                let mut rets = [0.0; 2];
                rets[w] = (pot - contributions[w]) as f64;
                rets[loser] = -(contributions[loser]) as f64;
                rets
            }
            None => [0.0, 0.0],
        }
    }

    fn resolve_showdown(&mut self) {
        let board = self.board.unwrap_or(self.board_card);
        self.returns =
            Self::showdown_returns(self.hole[0], self.hole[1], board, self.contributions);
        self.terminal = true;
    }
}
