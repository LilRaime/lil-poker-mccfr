/*! Unified `<= 12 BB` Short-Stack Nash Push/Fold Preflop Decision Engine */

use super::guards::GuardId;
use super::icm::icm_adjusted_pot_odds;
use super::policy::effective_remaining_chips;
use super::tracker::OpponentTracker;
use crate::{
    cfr::abstraction::{
        PreflopHand, nash_call_shove_max_bb, nash_open_push_max_bb, preflop_strength_tier,
    },
    game::config::{ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_POT},
};

#[derive(Debug, Clone, Copy)]
pub struct ShortStackRequest<'a> {
    pub bucket: usize,
    pub to_call: i32,
    pub pot: i32,
    pub active_opponents: usize,
    pub seat_position: Option<u8>,
    pub table_bb: i32,
    pub my_chips: i32,
    pub opp_chips: Option<i32>,
    pub legal_actions: &'a [u8],
    pub icm_bubble_factor: Option<f64>,
}

impl Default for ShortStackRequest<'_> {
    fn default() -> Self {
        Self {
            bucket: 0,
            to_call: 0,
            pot: 0,
            active_opponents: 1,
            seat_position: None,
            table_bb: BIG_BLIND,
            my_chips: 0,
            opp_chips: None,
            legal_actions: &[],
            icm_bubble_factor: None,
        }
    }
}

impl OpponentTracker {
    /** Unified <= 12 BB Nash Push/Fold preflop engine shared by live play and simulation.
     * Returns `Some((action, reason_id))` when stack <= 12 BB preflop, else `None`. */
    pub fn select_short_stack_preflop_action(
        &self,
        req: &ShortStackRequest<'_>,
    ) -> Option<(u8, GuardId)> {
        let bb = if req.table_bb > 0 {
            req.table_bb
        } else {
            BIG_BLIND
        };
        let eff_chips = effective_remaining_chips(req.my_chips, req.opp_chips, req.to_call);
        if eff_chips <= 0 || eff_chips > bb * 12 {
            return None;
        }
        let active_opponents = req.active_opponents.max(1);
        let pf_tier = preflop_strength_tier(req.bucket);
        let profile = self.tactical_profile();
        let is_maniac = profile.is_known_maniac || profile.is_extreme_shove_bot;
        let shove_action = if req.legal_actions.contains(&ALL_IN) {
            Some(ALL_IN)
        } else if req.legal_actions.contains(&RAISE_POT) {
            Some(RAISE_POT)
        } else if req.legal_actions.contains(&RAISE_HALF_POT) {
            Some(RAISE_HALF_POT)
        } else if req.legal_actions.contains(&RAISE_MIN) {
            Some(RAISE_MIN)
        } else {
            None
        };
        let seat_pos = req.seat_position.unwrap_or_else(|| {
            if req.to_call <= bb / 2 {
                4
            } else {
                super::multiway::approx_seat_from_opponents(active_opponents)
            }
        });
        let has_call_check = req.legal_actions.contains(&CALL_CHECK);
        let bf = req.icm_bubble_factor.unwrap_or(1.0).max(1.0);
        let raw_open_push = nash_open_push_max_bb(req.bucket, active_opponents);
        let raw_call_bb = nash_call_shove_max_bb(req.bucket, active_opponents, is_maniac);
        let max_open_push_bb = if bf > 1.05 {
            (f64::from(raw_open_push) / bf.powf(0.35)).round() as i32
        } else {
            raw_open_push
        };
        let max_call_bb = if bf > 1.05 {
            (f64::from(raw_call_bb) / bf.sqrt()).round() as i32
        } else {
            raw_call_bb
        };
        let raw_pot_odds = req.to_call as f64 / (req.pot + req.to_call).max(1) as f64;
        let eff_pot_odds = if bf > 1.05 && req.to_call > 0 {
            icm_adjusted_pot_odds(raw_pot_odds, bf)
        } else {
            raw_pot_odds
        };
        let ctx = ShortStackCtx {
            bucket: req.bucket,
            to_call: req.to_call,
            pot: req.pot,
            active_opponents,
            seat_pos,
            bb,
            my_chips: eff_chips,
            pf_tier,
            max_open_push_bb,
            max_call_bb,
            is_maniac,
            pot_odds: eff_pot_odds,
            call_only_allin: req.to_call > 0 && req.to_call >= eff_chips,
            shove_action,
            call_action: if has_call_check { CALL_CHECK } else { ALL_IN },
            can_call: has_call_check || req.legal_actions.contains(&ALL_IN),
            can_fold: req.legal_actions.contains(&FOLD),
            has_call_check,
        };

        if ctx.pf_tier <= 3 {
            decide_short_stack_premium(&ctx)
        } else if ctx.pf_tier <= 5 {
            decide_short_stack_mid_tier(&ctx)
        } else {
            decide_short_stack_low_tier(&ctx)
        }
    }
}

struct ShortStackCtx {
    bucket: usize,
    to_call: i32,
    pot: i32,
    active_opponents: usize,
    seat_pos: u8,
    bb: i32,
    my_chips: i32,
    pf_tier: u8,
    max_open_push_bb: i32,
    max_call_bb: i32,
    is_maniac: bool,
    pot_odds: f64,
    call_only_allin: bool,
    shove_action: Option<u8>,
    call_action: u8,
    can_call: bool,
    can_fold: bool,
    has_call_check: bool,
}

fn decide_short_stack_premium(c: &ShortStackCtx) -> Option<(u8, GuardId)> {
    if c.call_only_allin && c.can_call {
        Some((c.call_action, GuardId::ShortStackNashPush))
    } else if let Some(sa) = c.shove_action {
        Some((sa, GuardId::ShortStackNashPush))
    } else if c.can_call {
        Some((c.call_action, GuardId::ShortStackNashPush))
    } else {
        None
    }
}

fn decide_short_stack_mid_tier(c: &ShortStackCtx) -> Option<(u8, GuardId)> {
    let pf = PreflopHand(c.bucket);
    let is_multiway_unopened =
        c.active_opponents >= 2 && c.to_call > 0 && c.to_call <= c.bb && c.pot <= c.bb * 2;
    if c.to_call == 0 {
        if pf.is_pair_or_suited_ace_broadway()
            && let Some(sa) = c.shove_action
        {
            return Some((sa, GuardId::ShortStackBbIsoPush));
        }
        if c.has_call_check {
            return Some((CALL_CHECK, GuardId::ShortStackBbFreeCheck));
        }
    } else if is_multiway_unopened {
        if c.pf_tier <= super::multiway::max_open_tier_6max(c.seat_pos)
            && c.my_chips <= c.max_open_push_bb * c.bb
            && let Some(sa) = c.shove_action
        {
            return Some((sa, GuardId::ShortStackNashPush));
        }
        if c.can_fold {
            return Some((FOLD, GuardId::ShortStackFold));
        }
    } else if c.to_call <= c.bb / 2 && c.pot <= c.bb * 2 && c.my_chips <= c.max_open_push_bb * c.bb
    {
        if let Some(sa) = c.shove_action {
            return Some((sa, GuardId::ShortStackNashPush));
        }
    } else if c.to_call <= c.bb && c.pot <= c.bb * 4 {
        if (pf.is_pair_or_suited_ace_broadway() || (c.pf_tier == 4 && c.my_chips <= c.bb * 7))
            && let Some(sa) = c.shove_action
        {
            return Some((sa, GuardId::ShortStackBb3BetShove));
        }
        if c.can_call
            && (c.active_opponents == 1 || (c.pot >= c.bb * 3 && c.to_call * 4 <= c.my_chips))
        {
            return Some((c.call_action, GuardId::ShortStackBbFlatCall));
        }
        if c.can_fold {
            return Some((FOLD, GuardId::ShortStackFold));
        }
    } else if if c.active_opponents == 1 {
        c.pot_odds <= 0.33
            || c.my_chips <= c.bb * 2
            || (c.to_call <= c.max_call_bb * c.bb && (c.pf_tier <= 5 || c.is_maniac))
    } else {
        let non_blind_offsuit_mw = c.seat_pos <= 3 && pf.is_offsuit();
        c.my_chips <= c.bb * 2
            || (c.pot_odds <= 0.33 && c.to_call * 3 < c.my_chips)
            || (!non_blind_offsuit_mw && c.to_call <= c.max_call_bb * c.bb && c.pf_tier <= 4)
    } {
        if c.active_opponents >= 2
            && c.to_call * 2 >= c.my_chips
            && !c.call_only_allin
            && let Some(sa) = c.shove_action
        {
            return Some((sa, GuardId::ShortStackNashPush));
        }
        if c.can_call {
            return Some((c.call_action, GuardId::ShortStackPricedInCall));
        }
    } else if c.can_fold {
        return Some((FOLD, GuardId::ShortStackFold));
    }
    None
}

fn decide_short_stack_low_tier(c: &ShortStackCtx) -> Option<(u8, GuardId)> {
    let pf = PreflopHand(c.bucket);
    let is_hu_sb_open = c.active_opponents == 1 && c.to_call <= c.bb / 2 && c.pot <= c.bb * 2;
    let is_multiway_unopened =
        c.active_opponents >= 2 && c.to_call > 0 && c.to_call <= c.bb && c.pot <= c.bb * 2;
    if is_multiway_unopened {
        if c.pf_tier <= super::multiway::max_open_tier_6max(c.seat_pos)
            && c.my_chips <= c.max_open_push_bb * c.bb
            && let Some(sa) = c.shove_action
        {
            return Some((sa, GuardId::ShortStackNashPush));
        }
        if c.can_fold {
            return Some((FOLD, GuardId::ShortStackFold));
        }
        return None;
    }
    if c.to_call > 0
        && c.to_call <= c.bb / 2
        && c.pot <= c.bb * 2
        && (c.my_chips <= c.max_open_push_bb * c.bb
            || (c.active_opponents == 1 && c.my_chips <= c.bb * 2)
            || (c.active_opponents == 1
                && c.my_chips <= c.bb * 3
                && c.bucket != PreflopHand::SEVEN_TWO_O))
    {
        if let Some(sa) = c.shove_action {
            return Some((sa, GuardId::ShortStackNashPush));
        }
    } else if c.to_call > 0
        && ((!is_hu_sb_open
            && c.pot_odds <= 0.28
            && c.pf_tier <= 6
            && (c.active_opponents == 1 || (c.pot > c.bb * 2 && c.to_call * 4 <= c.my_chips)))
            || (c.active_opponents == 1
                && !is_hu_sb_open
                && c.to_call <= c.bb
                && c.pot <= c.bb * 3
                && c.pot_odds <= 0.28
                && (c.pf_tier <= 7 || (c.my_chips <= c.bb * 7 && c.bucket < PreflopHand::T7O)))
            || (!is_hu_sb_open
                && c.pot_odds <= 0.22
                && (c.pf_tier <= 6 || c.to_call <= c.bb * 2)
                && (c.active_opponents == 1 || (c.pot > c.bb * 2 && c.to_call * 4 <= c.my_chips)))
            || c.my_chips <= c.bb * 2
            || (c.is_maniac && c.to_call <= c.max_call_bb * c.bb && c.pf_tier <= 6))
    {
        if c.can_call {
            return Some((c.call_action, GuardId::ShortStackPricedInCall));
        }
    } else if c.to_call == 0 && c.has_call_check {
        return Some((CALL_CHECK, GuardId::ShortStackBbFreeCheck));
    } else if is_hu_sb_open && pf.is_pair_or_suited() && c.pf_tier <= 7 && !c.is_maniac {
        return None;
    } else if c.can_fold {
        return Some((FOLD, GuardId::ShortStackFold));
    }
    None
}
