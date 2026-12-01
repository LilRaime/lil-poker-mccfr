/*!
 * Core Card, Rank, Suit, Board, and History types for Texas Hold'em.
 */

use crate::game::config::{MAX_ROUND_ACTIONS, NUM_CARDS_DECK, NUM_COMMUNITY_CARDS};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Rank {
    Two = 0,
    Three,
    Four,
    Five,
    Six,
    Seven,
    Eight,
    Nine,
    Ten,
    Jack,
    Queen,
    King,
    Ace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Suit {
    Clubs = 0,
    Diamonds,
    Hearts,
    Spades,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Card {
    pub rank: Rank,
    pub suit: Suit,
}

impl Default for Card {
    fn default() -> Self {
        Card {
            rank: Rank::Two,
            suit: Suit::Clubs,
        }
    }
}

impl Card {
    pub fn new(rank: Rank, suit: Suit) -> Self {
        Card { rank, suit }
    }
}

impl std::fmt::Display for Card {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let r = match self.rank {
            Rank::Two => "2",
            Rank::Three => "3",
            Rank::Four => "4",
            Rank::Five => "5",
            Rank::Six => "6",
            Rank::Seven => "7",
            Rank::Eight => "8",
            Rank::Nine => "9",
            Rank::Ten => "10",
            Rank::Jack => "J",
            Rank::Queen => "Q",
            Rank::King => "K",
            Rank::Ace => "A",
        };
        let s = match self.suit {
            Suit::Clubs => "♣",
            Suit::Diamonds => "♦",
            Suit::Hearts => "♥",
            Suit::Spades => "♠",
        };
        write!(f, "{r}{s}")
    }
}

const RANKS_IN_ORDER: [Rank; 13] = [
    Rank::Two,
    Rank::Three,
    Rank::Four,
    Rank::Five,
    Rank::Six,
    Rank::Seven,
    Rank::Eight,
    Rank::Nine,
    Rank::Ten,
    Rank::Jack,
    Rank::Queen,
    Rank::King,
    Rank::Ace,
];

const SUITS_IN_ORDER: [Suit; 4] = [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades];

const fn build_all_52_cards() -> [Card; NUM_CARDS_DECK] {
    let mut cards = [Card {
        rank: Rank::Two,
        suit: Suit::Clubs,
    }; NUM_CARDS_DECK];
    let mut s = 0;
    while s < 4 {
        let mut r = 0;
        while r < 13 {
            cards[s * 13 + r] = Card {
                rank: RANKS_IN_ORDER[r],
                suit: SUITS_IN_ORDER[s],
            };
            r += 1;
        }
        s += 1;
    }
    cards
}

pub const ALL_52_CARDS: [Card; NUM_CARDS_DECK] = build_all_52_cards();

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Board {
    cards: [Card; NUM_COMMUNITY_CARDS],
    len: u8,
}

impl Board {
    #[inline(always)]
    pub fn new() -> Self {
        Board {
            cards: [ALL_52_CARDS[0]; NUM_COMMUNITY_CARDS],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn from_slice(cards: &[Card]) -> Self {
        let mut b = Self::new();
        for &c in cards.iter().take(NUM_COMMUNITY_CARDS) {
            b.push(c);
        }
        b
    }

    #[inline(always)]
    pub fn push(&mut self, card: Card) {
        if (self.len as usize) < NUM_COMMUNITY_CARDS {
            self.cards[self.len as usize] = card;
            self.len += 1;
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Card] {
        &self.cards[..self.len as usize]
    }
}

impl std::ops::Deref for Board {
    type Target = [Card];
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a Board {
    type Item = &'a Card;
    type IntoIter = std::slice::Iter<'a, Card>;
    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RoundHistory {
    actions: [u8; MAX_ROUND_ACTIONS],
    len: u8,
}

impl RoundHistory {
    #[inline(always)]
    pub fn new() -> Self {
        RoundHistory {
            actions: [0u8; MAX_ROUND_ACTIONS],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn from_slice(actions: &[u8]) -> Self {
        let mut rh = Self::new();
        for &a in actions.iter().take(MAX_ROUND_ACTIONS) {
            rh.push(a);
        }
        rh
    }

    #[inline(always)]
    pub fn push(&mut self, action: u8) {
        if (self.len as usize) < MAX_ROUND_ACTIONS {
            self.actions[self.len as usize] = action;
            self.len += 1;
        } else if MAX_ROUND_ACTIONS > 0 {
            self.actions.copy_within(1..MAX_ROUND_ACTIONS, 0);
            self.actions[MAX_ROUND_ACTIONS - 1] = action;
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        &self.actions[..self.len as usize]
    }

    /** Returns a copy of this history with the last recorded action replaced by `action`. */
    #[inline(always)]
    pub fn with_last(&self, action: u8) -> Self {
        let mut copy = *self;
        if copy.len > 0 {
            copy.actions[(copy.len - 1) as usize] = action;
        }
        copy
    }
}

impl std::ops::Deref for RoundHistory {
    type Target = [u8];
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a RoundHistory {
    type Item = &'a u8;
    type IntoIter = std::slice::Iter<'a, u8>;
    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeckRemaining {
    cards: [Card; NUM_COMMUNITY_CARDS],
    len: u8,
    ptr: u8,
}

impl DeckRemaining {
    #[inline(always)]
    pub fn from_slice(cards: &[Card]) -> Self {
        let mut arr = [ALL_52_CARDS[0]; NUM_COMMUNITY_CARDS];
        let n = cards.len().min(NUM_COMMUNITY_CARDS);
        arr[..n].copy_from_slice(&cards[..n]);
        DeckRemaining {
            cards: arr,
            len: n as u8,
            ptr: 0,
        }
    }

    #[inline(always)]
    pub fn peek5(&self) -> &[Card; NUM_COMMUNITY_CARDS] {
        &self.cards
    }

    #[inline(always)]
    pub fn deal_one(&mut self) -> Card {
        debug_assert!(self.ptr < self.len, "DeckRemaining exhausted");
        let idx = (self.ptr as usize).min(NUM_COMMUNITY_CARDS - 1);
        let c = self.cards[idx];
        self.ptr = self.ptr.saturating_add(1);
        c
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        (self.len as usize).saturating_sub(self.ptr as usize)
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.ptr >= self.len
    }
}

impl Default for DeckRemaining {
    fn default() -> Self {
        let mut arr = [ALL_52_CARDS[0]; NUM_COMMUNITY_CARDS];
        arr.copy_from_slice(&ALL_52_CARDS[..NUM_COMMUNITY_CARDS]);
        DeckRemaining {
            cards: arr,
            len: NUM_COMMUNITY_CARDS as u8,
            ptr: 0,
        }
    }
}
