/*! Legal Action Flag Parsing & Discrete CFR Action-to-Server Mapping */

use crate::game::config::{
    ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET, RAISE_POT,
    RAISE_THIRD_POT, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN,
};

#[derive(Debug, Clone, Copy)]
pub struct ActionMapRequest<'a> {
    pub action_idx: usize,
    pub legal: &'a [String],
    pub to_call: i32,
    pub pot: i32,
    pub is_wet: bool,
    pub round: u8,
    pub table_bb: i32,
    pub my_chips: i32,
    pub current_bet: i32,
    pub my_bet: i32,
}

impl Default for ActionMapRequest<'_> {
    fn default() -> Self {
        Self {
            action_idx: CALL_CHECK as usize,
            legal: &[],
            to_call: 0,
            pot: 0,
            is_wet: false,
            round: ROUND_FLOP,
            table_bb: BIG_BLIND,
            my_chips: 0,
            current_bet: 0,
            my_bet: 0,
        }
    }
}

/** Pre-parsed server legal-action flags avoiding repeated case-insensitive linear scans. */
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LegalActions {
    pub fold: bool,
    pub check: bool,
    pub call: bool,
    pub raise: bool,
    pub bet: bool,
    pub has_all_in: bool,
    pub has_allin: bool,
}

impl LegalActions {
    #[inline]
    pub(crate) fn parse(legal: &[String]) -> Self {
        let mut flags = Self::default();
        for tok in legal {
            if tok.eq_ignore_ascii_case("fold") {
                flags.fold = true;
            } else if tok.eq_ignore_ascii_case("check") {
                flags.check = true;
            } else if tok.eq_ignore_ascii_case("call") {
                flags.call = true;
            } else if tok.eq_ignore_ascii_case("raise") {
                flags.raise = true;
            } else if tok.eq_ignore_ascii_case("bet") {
                flags.bet = true;
            } else if tok.eq_ignore_ascii_case("all_in") {
                flags.has_all_in = true;
            } else if tok.eq_ignore_ascii_case("allin") {
                flags.has_allin = true;
            }
        }
        flags
    }

    #[inline(always)]
    pub(crate) fn any_allin(self) -> bool {
        self.has_all_in || self.has_allin
    }

    #[inline(always)]
    pub(crate) fn first_allin_token(self) -> Option<&'static str> {
        if self.has_all_in {
            Some("all_in")
        } else if self.has_allin {
            Some("allin")
        } else {
            None
        }
    }
}

/** Map CFR Action Index (`0: FOLD`, `1: CALL/CHECK`, `2: RAISE_MIN`, `3: RAISE_THIRD_POT`, `4: RAISE_HALF_POT`, `5: RAISE_POT`, `6: RAISE_OVERBET`, `7: ALL_IN`) to server legal string */
pub fn map_action_index(req: &ActionMapRequest<'_>) -> Option<(String, i32)> {
    let mut ctx = *req;
    if ctx.table_bb <= 0 {
        ctx.table_bb = BIG_BLIND;
    }
    let legal = LegalActions::parse(ctx.legal);

    match req.action_idx as u8 {
        FOLD => map_fold_action(&ctx, legal),
        CALL_CHECK => map_call_check_action(&ctx, legal),
        RAISE_MIN..=RAISE_OVERBET => map_raise_action(req.action_idx as u8, &ctx, legal),
        ALL_IN => map_allin_action(&ctx, legal),
        _ => None,
    }
}

/** Case-insensitive check whether `action` is present in server-provided `legal` tokens. */
#[inline]
pub fn has_legal_action(legal: &[String], action: &str) -> bool {
    legal.iter().any(|l| l.eq_ignore_ascii_case(action))
}

fn map_fold_action(c: &ActionMapRequest<'_>, legal: LegalActions) -> Option<(String, i32)> {
    if c.to_call == 0 {
        if legal.check {
            Some(("check".to_string(), 0))
        } else if legal.fold {
            Some(("fold".to_string(), 0))
        } else {
            None
        }
    } else if legal.fold {
        Some(("fold".to_string(), 0))
    } else if legal.check {
        Some(("check".to_string(), 0))
    } else {
        None
    }
}

fn map_call_check_action(c: &ActionMapRequest<'_>, legal: LegalActions) -> Option<(String, i32)> {
    if c.to_call > 0 {
        if legal.call {
            Some(("call".to_string(), 0))
        } else if let Some(ai) = legal.first_allin_token() {
            /* Action Bridge: when calling puts bot all-in and server only lists "all_in" */
            Some((ai.to_string(), 0))
        } else if legal.check {
            Some(("check".to_string(), 0))
        } else {
            None
        }
    } else if legal.check {
        Some(("check".to_string(), 0))
    } else if legal.call {
        Some(("call".to_string(), 0))
    } else {
        None
    }
}

fn compute_raise_amount(idx: u8, c: &ActionMapRequest<'_>) -> (i32, i32) {
    let bb = c.table_bb;
    let preflop_open_min_total = (bb * 9 / 4).max(bb * 2);
    let preflop_open_third_total = (bb * 3).max(preflop_open_min_total);
    let preflop_open_half_total = (bb * 7 / 2).max(preflop_open_third_total);

    let is_unopened_or_limped_pf = c.round == ROUND_PREFLOP
        && if c.current_bet > 0 {
            c.current_bet <= bb
        } else {
            c.to_call <= bb && c.pot <= bb * 2 + bb / 2
        };
    let opp_bet_pf = if c.current_bet > 0 {
        c.current_bet.max(c.to_call)
    } else {
        ((c.pot + c.to_call) / 2).max(c.to_call + bb / 2)
    };
    let min_raise = if c.round == ROUND_PREFLOP {
        if is_unopened_or_limped_pf {
            preflop_open_min_total
        } else if c.to_call > 0 {
            (opp_bet_pf + c.to_call.max(bb)).max(preflop_open_min_total)
        } else {
            (bb * 2).max(preflop_open_min_total)
        }
    } else if c.to_call > 0 {
        (opp_bet_pf + c.to_call.max(bb)).max(c.to_call * 2)
    } else {
        bb
    };
    let base_bet = if c.round == ROUND_PREFLOP && c.to_call == 0 {
        bb
    } else if c.current_bet > 0 {
        c.current_bet.max(c.to_call)
    } else {
        c.to_call
    };
    let my_posted_bet = if c.my_bet > 0 {
        c.my_bet
    } else {
        c.current_bet.saturating_sub(c.to_call)
    };
    let is_preflop_4bet_plus = c.round == ROUND_PREFLOP
        && !is_unopened_or_limped_pf
        && c.to_call > 0
        && (opp_bet_pf > bb * 5 || my_posted_bet > bb);

    if c.round == ROUND_PREFLOP {
        let amt = if is_unopened_or_limped_pf {
            match idx {
                RAISE_HALF_POT => preflop_open_half_total,
                RAISE_THIRD_POT => preflop_open_third_total,
                _ => preflop_open_min_total,
            }
        } else if is_preflop_4bet_plus {
            let num = match idx {
                RAISE_HALF_POT => 14,  /* 2.8x */
                RAISE_THIRD_POT => 12, /* 2.4x */
                _ => 21,               /* 2.1x */
            };
            let den = if idx == RAISE_MIN { 10 } else { 5 };
            (opp_bet_pf * num / den).max(min_raise)
        } else if c.to_call > 0 {
            match idx {
                RAISE_HALF_POT => (opp_bet_pf * 17 / 4).max(min_raise),
                RAISE_THIRD_POT => (opp_bet_pf * 7 / 2).max(min_raise),
                _ => (opp_bet_pf * 3).max(min_raise),
            }
        } else {
            match idx {
                RAISE_HALF_POT => (base_bet + bb * 3).max(min_raise),
                RAISE_THIRD_POT => (base_bet + bb * 2).max(min_raise),
                _ => (base_bet + bb).max(min_raise),
            }
        };
        return (amt, my_posted_bet);
    }

    let pot_with_call = c.pot + c.to_call;
    let inc = match idx {
        RAISE_OVERBET => {
            if c.round == ROUND_RIVER {
                (pot_with_call * 3 / 2).max(bb)
            } else if c.round == ROUND_TURN {
                (pot_with_call * 27 / 20).max(bb)
            } else {
                (pot_with_call * 5 / 4).max(bb)
            }
        }
        RAISE_POT => {
            if c.round <= ROUND_FLOP && c.is_wet {
                (pot_with_call * 11 / 10).max(bb)
            } else {
                pot_with_call.max(bb)
            }
        }
        RAISE_HALF_POT => (pot_with_call * 3 / 4).max(bb),
        RAISE_THIRD_POT => {
            if c.round <= ROUND_FLOP {
                (pot_with_call / 2).max(bb)
            } else {
                (pot_with_call * 11 / 20).max(bb)
            }
        }
        _ => (pot_with_call / 3).max(bb),
    };
    let amt = if base_bet > 0 {
        (base_bet + inc).max(min_raise)
    } else {
        inc.max(min_raise)
    };
    (amt, my_posted_bet)
}

fn map_raise_action(
    idx: u8,
    c: &ActionMapRequest<'_>,
    legal: LegalActions,
) -> Option<(String, i32)> {
    let (amt, my_posted_bet) = compute_raise_amount(idx, c);
    let max_total = c.my_chips + my_posted_bet;
    let reaches_stack = c.my_chips > 0 && amt >= max_total;
    let leaves_tiny_postflop = c.round >= ROUND_FLOP
        && c.my_chips > 0
        && max_total > amt
        && max_total - amt <= c.table_bb.max(2);
    let is_preflop_commit_jam = c.round == ROUND_PREFLOP
        && c.my_chips > 0
        && c.to_call > 0
        && (amt * 20 >= max_total * 11 || max_total - amt <= c.table_bb * 3);
    if reaches_stack || is_preflop_commit_jam || leaves_tiny_postflop {
        /* If a raise reaches stack, commits >= 55% preflop, or leaves <= 1 BB behind on postflop, jam all-in! */
        if let Some(ai) = legal.first_allin_token() {
            return Some((ai.to_string(), 0));
        } else if legal.raise {
            return Some(("raise".to_string(), max_total));
        } else if legal.bet {
            return Some(("bet".to_string(), max_total));
        }
    }
    if legal.raise {
        Some(("raise".to_string(), amt))
    } else if legal.bet {
        Some(("bet".to_string(), amt))
    } else if let Some(ai) = legal.first_allin_token() {
        Some((ai.to_string(), 0))
    } else if c.to_call > 0 && legal.call {
        Some(("call".to_string(), 0))
    } else if legal.check {
        Some(("check".to_string(), 0))
    } else {
        None
    }
}

fn map_allin_action(c: &ActionMapRequest<'_>, legal: LegalActions) -> Option<(String, i32)> {
    let my_posted_bet = if c.my_bet > 0 {
        c.my_bet
    } else {
        c.current_bet.saturating_sub(c.to_call)
    };
    let allin_amt = if c.my_chips > 0 {
        c.my_chips + my_posted_bet
    } else {
        (c.pot * 2).max(c.table_bb * 2)
    };
    if c.to_call > 0 && c.my_chips > 0 && c.to_call >= c.my_chips && legal.call {
        Some(("call".to_string(), 0))
    } else if let Some(ai) = legal.first_allin_token() {
        Some((ai.to_string(), 0))
    } else if legal.raise {
        Some(("raise".to_string(), allin_amt))
    } else if legal.bet {
        Some(("bet".to_string(), allin_amt))
    } else if c.to_call > 0 && legal.call {
        Some(("call".to_string(), 0))
    } else if legal.check {
        Some(("check".to_string(), 0))
    } else {
        None
    }
}
