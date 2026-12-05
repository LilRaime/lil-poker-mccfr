/*! Live Round and Opponent Action Tracker */
use super::protocol::{ActionTranslationBlend, pseudo_harmonic_action_weights_for_round};
use super::state::{LiveSnapshot, board_len_to_round_idx};
use crate::{
    cfr::OpponentTracker,
    game::{
        config::{
            ALLIN_GUARD_BB_MULT, BIG_BLIND, NUM_ROUNDS, ROUND_PREFLOP, ROUND_TURN, SMALL_BLIND,
            STACK_SIZE,
        },
        holdem::{
            ALL_IN, CALL_CHECK, FOLD, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT, RoundHistory,
        },
    },
};

#[inline]
fn translate_live_bet(
    bet_amt: i32,
    pot: i32,
    eff_allin_thresh: i32,
    round: u8,
    overbet_allin_bb: Option<i32>,
) -> (u8, Option<ActionTranslationBlend>) {
    let b = pseudo_harmonic_action_weights_for_round(bet_amt, pot, eff_allin_thresh, round);
    let blend_opt = (b.low_action != b.high_action).then_some(b);
    let act = if let Some(bb) = overbet_allin_bb
        && bet_amt >= bb * 10
        && ((round >= ROUND_TURN && (bet_amt as i64) * 10 >= (pot as i64) * 18)
            || (round < ROUND_TURN && (bet_amt as i64) * 10 >= (pot as i64) * 15))
    {
        ALL_IN
    } else if b.low_weight >= 0.5 {
        b.low_action
    } else {
        b.high_action
    };
    (act, blend_opt)
}

#[inline]
fn classify_preflop_open_total(total_bet: i32, bb: i32) -> Option<u8> {
    if total_bet * 8 <= bb * 21 {
        Some(RAISE_MIN)
    } else if total_bet * 4 <= bb * 13 {
        Some(RAISE_THIRD_POT)
    } else if total_bet * 2 <= bb * 9 {
        Some(RAISE_HALF_POT)
    } else {
        None
    }
}

#[derive(Debug, Clone)]
pub struct LiveRoundTracker {
    pub current_hand_id: u64,
    pub current_round_idx: usize,
    pub live_history: [RoundHistory; NUM_ROUNDS],
    pub last_opp_bet: i32,
    pub estimated_my_chips: i32,
    pub last_big_blind: i32,
    pub bot_3bet_preflop: bool,
    pub faced_3bet_recorded_this_hand: bool,
    pub active_bet_blend: Option<ActionTranslationBlend>,
}

impl Default for LiveRoundTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveRoundTracker {
    fn classify_bot_raise(
        &self,
        added: i32,
        amount: i32,
        pot: i32,
        bb: i32,
        allin_thresh: i32,
    ) -> u8 {
        if added >= allin_thresh {
            return ALL_IN;
        }
        if self.current_round_idx == 0 {
            let prior_raises = self.live_history[0]
                .iter()
                .filter(|&&a| a >= RAISE_MIN)
                .count();
            let opp = self.last_opp_bet;
            if prior_raises == 0
                && let Some(open_act) = classify_preflop_open_total(amount, bb)
            {
                return open_act;
            }
            if prior_raises == 1 && opp > 0 {
                return if amount * 4 <= opp * 13 {
                    RAISE_MIN
                } else if amount * 20 <= opp * 77 {
                    RAISE_THIRD_POT
                } else {
                    RAISE_HALF_POT
                };
            }
            if prior_raises >= 2 && opp > 0 {
                return if amount * 4 <= opp * 9 {
                    RAISE_MIN
                } else if amount * 5 <= opp * 13 {
                    RAISE_THIRD_POT
                } else {
                    RAISE_HALF_POT
                };
            }
        }
        let round_num = (self.current_round_idx + 1) as u8;
        let b = pseudo_harmonic_action_weights_for_round(added, pot, allin_thresh, round_num);
        if b.low_weight >= 0.5 {
            b.low_action
        } else {
            b.high_action
        }
    }
    pub fn new() -> Self {
        LiveRoundTracker {
            current_hand_id: 0,
            current_round_idx: 0,
            live_history: [RoundHistory::new(); NUM_ROUNDS],
            last_opp_bet: 0,
            estimated_my_chips: STACK_SIZE,
            last_big_blind: BIG_BLIND,
            bot_3bet_preflop: false,
            faced_3bet_recorded_this_hand: false,
            active_bet_blend: None,
        }
    }

    pub fn reset_hand(&mut self, hand_id: u64) {
        self.current_hand_id = hand_id;
        self.live_history = [RoundHistory::new(); NUM_ROUNDS];
        self.current_round_idx = 0;
        self.last_opp_bet = 0;
        self.bot_3bet_preflop = false;
        self.faced_3bet_recorded_this_hand = false;
        self.active_bet_blend = None;
    }

    pub fn update_street(&mut self, board_len: usize) -> usize {
        self.update_street_with_tracker(board_len, None)
    }

    pub fn update_street_with_tracker(
        &mut self,
        board_len: usize,
        mut tracker: Option<&mut OpponentTracker>,
    ) -> usize {
        let round_idx = board_len_to_round_idx(board_len);
        if round_idx != self.current_round_idx {
            if round_idx > self.current_round_idx {
                for s in self.current_round_idx..round_idx {
                    if self.live_history[s].is_empty() {
                        /* Previous street unrecorded; default to standard sequence so rich keys match */
                        if s == 0 {
                            self.live_history[s].push(RAISE_MIN);
                            self.live_history[s].push(CALL_CHECK);
                        } else {
                            self.live_history[s].push(CALL_CHECK);
                            self.live_history[s].push(CALL_CHECK);
                        }
                    } else if let Some(&last_act) = self.live_history[s].last() {
                        if last_act >= RAISE_MIN {
                            /* Street ended on a bet/raise that was called to advance to next street */
                            self.live_history[s].push(CALL_CHECK);
                            if let Some(ref mut tr) = tracker {
                                tr.record_action_street_detailed(
                                    CALL_CHECK,
                                    (s + 1) as u8,
                                    s >= 1,
                                    0,
                                    0,
                                );
                                if s == 0
                                    && self.bot_3bet_preflop
                                    && !self.faced_3bet_recorded_this_hand
                                {
                                    tr.record_facing_3bet(false);
                                    self.faced_3bet_recorded_this_hand = true;
                                }
                            }
                        } else if self.live_history[s].len() == 1 && last_act == CALL_CHECK {
                            /* Single limp / call on street was checked by opponent to advance */
                            self.live_history[s].push(CALL_CHECK);
                            if let Some(ref mut tr) = tracker {
                                tr.record_action_street_detailed(
                                    CALL_CHECK,
                                    (s + 1) as u8,
                                    false,
                                    0,
                                    0,
                                );
                            }
                        }
                    }
                }
            }
            self.current_round_idx = round_idx;
            self.last_opp_bet = 0;
            self.active_bet_blend = None;
        }
        round_idx
    }

    /** Dynamically infer and track opponent prior actions on current street */
    pub fn infer_and_record_opponent_action(
        &mut self,
        snapshot: &LiveSnapshot,
        tracker: &mut OpponentTracker,
    ) {
        self.infer_opponent_action_inner(snapshot, Some(tracker));
    }

    /** Update `live_history` only (used in 6-max where `LiveTableTracker` records per-seat stats) */
    pub fn infer_opponent_history_only(&mut self, snapshot: &LiveSnapshot) {
        self.infer_opponent_action_inner(snapshot, None);
    }

    fn resolve_tracker_bb(&self, snapshot: &LiveSnapshot) -> i32 {
        if snapshot.big_blind > 0 {
            snapshot.big_blind
        } else if self.last_big_blind > 0 {
            self.last_big_blind
        } else {
            BIG_BLIND
        }
    }

    fn infer_opponent_action_inner(
        &mut self,
        snapshot: &LiveSnapshot,
        tracker: Option<&mut OpponentTracker>,
    ) {
        let round_idx = self.current_round_idx;
        let bb = self.resolve_tracker_bb(snapshot);
        self.last_big_blind = bb;
        let scaled_allin_thresh = (bb * ALLIN_GUARD_BB_MULT).max(1);
        let eff_allin_thresh = if snapshot.opp_chips == Some(0) && snapshot.opp_bet > 0 {
            snapshot.opp_bet
        } else {
            scaled_allin_thresh
        };

        if self.live_history[round_idx].is_empty() {
            if round_idx == 0 {
                self.infer_opening_preflop_action(snapshot, bb, eff_allin_thresh, tracker);
            } else {
                self.infer_opening_postflop_action(snapshot, bb, eff_allin_thresh, tracker);
            }
        } else if snapshot.to_call > 0 {
            self.infer_subsequent_street_action(snapshot, bb, eff_allin_thresh, tracker);
        }

        if snapshot.my_chips > 0 {
            self.estimated_my_chips = snapshot.my_chips;
        }
        self.last_opp_bet = snapshot.opp_bet;
    }

    fn infer_opening_preflop_action(
        &mut self,
        snapshot: &LiveSnapshot,
        bb: i32,
        eff_allin_thresh: i32,
        tracker: Option<&mut OpponentTracker>,
    ) {
        let hist = &mut self.live_history[0];
        let eff_limp_thresh = bb.max(1);
        self.active_bet_blend = None;

        if snapshot.active_opponents >= 2 {
            let blinds_pot = bb + snapshot.small_blind.max(1);
            if snapshot.current_bet > bb {
                let opp_bet_amt = snapshot.opp_bet.max(snapshot.current_bet);
                let (raise_act, blend_opt) =
                    if let Some(open_act) = classify_preflop_open_total(opp_bet_amt, bb) {
                        (open_act, None)
                    } else {
                        translate_live_bet(
                            opp_bet_amt,
                            snapshot.pot,
                            eff_allin_thresh,
                            ROUND_PREFLOP,
                            None,
                        )
                    };
                self.active_bet_blend = blend_opt;
                hist.push(raise_act);
            } else if snapshot.pot > blinds_pot + snapshot.small_blind / 2 && !snapshot.my_is_sb {
                hist.push(CALL_CHECK);
            }
        } else if !snapshot.my_is_sb {
            /* Heads-Up: SB acts first. If bot is BB, opponent acted first! */
            if snapshot.to_call == 0 || snapshot.opp_bet <= eff_limp_thresh {
                hist.push(CALL_CHECK);
                if let Some(tr) = tracker {
                    tr.record_action_street_detailed(
                        CALL_CHECK,
                        ROUND_PREFLOP,
                        false,
                        snapshot.opp_bet,
                        snapshot.pot,
                    );
                    tr.record_preflop_positional(true, true, false);
                }
            } else {
                let (raise_act, blend_opt) =
                    if let Some(open_act) = classify_preflop_open_total(snapshot.opp_bet, bb) {
                        (open_act, None)
                    } else {
                        translate_live_bet(
                            snapshot.opp_bet,
                            snapshot.pot,
                            eff_allin_thresh,
                            ROUND_PREFLOP,
                            None,
                        )
                    };
                self.active_bet_blend = blend_opt;
                hist.push(raise_act);
                if let Some(tr) = tracker {
                    tr.record_action_street_detailed(
                        raise_act,
                        ROUND_PREFLOP,
                        false,
                        snapshot.opp_bet,
                        snapshot.pot,
                    );
                    tr.record_preflop_positional(true, true, true);
                }
            }
        }
    }

    fn infer_opening_postflop_action(
        &mut self,
        snapshot: &LiveSnapshot,
        bb: i32,
        eff_allin_thresh: i32,
        tracker: Option<&mut OpponentTracker>,
    ) {
        if snapshot.my_player != 0 && snapshot.to_call <= 0 {
            self.active_bet_blend = None;
            return;
        }
        let round_idx = self.current_round_idx;
        let hist = &mut self.live_history[round_idx];
        self.active_bet_blend = None;

        if snapshot.to_call == 0 {
            hist.push(CALL_CHECK);
            if let Some(tr) = tracker {
                tr.record_action_street_detailed(
                    CALL_CHECK,
                    (round_idx + 1) as u8,
                    false,
                    0,
                    snapshot.pot,
                );
            }
        } else {
            let bet_amt = snapshot.opp_bet.max(snapshot.to_call);
            let callable_bet = if snapshot.my_chips > 0 {
                bet_amt.min(snapshot.my_bet.saturating_add(snapshot.my_chips))
            } else {
                bet_amt
            };
            let pre_bet_pot = (snapshot.pot - callable_bet).max(bb);
            let (bet_act, blend_opt) = translate_live_bet(
                bet_amt,
                pre_bet_pot,
                eff_allin_thresh,
                (round_idx + 1) as u8,
                Some(bb),
            );
            self.active_bet_blend = blend_opt;
            hist.push(bet_act);
            if let Some(tr) = tracker {
                tr.record_action_street_detailed(
                    bet_act,
                    (round_idx + 1) as u8,
                    false,
                    bet_amt,
                    pre_bet_pot,
                );
            }
        }
    }

    fn infer_subsequent_street_action(
        &mut self,
        snapshot: &LiveSnapshot,
        bb: i32,
        eff_allin_thresh: i32,
        tracker: Option<&mut OpponentTracker>,
    ) {
        let round_idx = self.current_round_idx;
        let hist = &mut self.live_history[round_idx];
        let bot_bet_this_round = hist.iter().any(|&a| a >= RAISE_MIN);
        let opp_diff = (snapshot.opp_bet - self.last_opp_bet).max(snapshot.to_call);
        let callable_opp_bet = if snapshot.my_chips > 0 {
            snapshot
                .opp_bet
                .min(snapshot.my_bet.saturating_add(snapshot.my_chips))
        } else {
            snapshot.opp_bet
        };
        let callable_opp_diff = (callable_opp_bet - self.last_opp_bet).max(snapshot.to_call);
        let pre_bet_pot = (snapshot.pot - callable_opp_diff).max(bb);
        let (raise_act, blend_opt) = translate_live_bet(
            opp_diff,
            pre_bet_pot,
            eff_allin_thresh,
            (round_idx + 1) as u8,
            (round_idx >= 1).then_some(bb),
        );
        self.active_bet_blend = blend_opt;
        hist.push(raise_act);
        let facing_cbet = round_idx == 1 && bot_bet_this_round;
        if let Some(tr) = tracker {
            tr.record_action_street_detailed(
                raise_act,
                (round_idx + 1) as u8,
                facing_cbet,
                opp_diff,
                pre_bet_pot,
            );
            if round_idx == 0 && bot_bet_this_round {
                tr.record_preflop_positional(snapshot.opp_is_sb, true, true);
                if self.bot_3bet_preflop && !self.faced_3bet_recorded_this_hand {
                    tr.record_facing_3bet(false);
                    self.faced_3bet_recorded_this_hand = true;
                }
            }
        }
    }

    pub fn compute_engine_contributions(&self, snapshot: &LiveSnapshot) -> ([i32; 2], u8) {
        let num_players = (snapshot.active_opponents + 1).max(2);
        let sb_floor = if snapshot.small_blind > 0 {
            snapshot.small_blind
        } else {
            (snapshot.big_blind.max(1) / 2).max(1)
        };
        let my_contrib = ((snapshot.pot - snapshot.to_call) / num_players as i32).max(sb_floor);
        let opp_contrib = my_contrib + snapshot.to_call;
        let engine_contributions = if snapshot.my_player == 0 {
            [my_contrib, opp_contrib]
        } else {
            [opp_contrib, my_contrib]
        };

        let raises_this_round = self.live_history[self.current_round_idx]
            .iter()
            .filter(|&&a| a >= RAISE_MIN)
            .count() as u8;

        (engine_contributions, raises_this_round)
    }

    /** Computes effective-stack scaled contributions for `SubgameSolver` so `STACK_SIZE` (`10_000`)
     * inside `TexasHoldemGame` preserves the exact real-world Stack-to-Pot Ratio (SPR) and pot odds. */
    pub fn compute_scaled_subgame_contributions(&self, snapshot: &LiveSnapshot) -> ([i32; 2], u8) {
        let (raw_contribs, raises) = self.compute_engine_contributions(snapshot);
        let eff_my_chips = if snapshot.my_chips > 0 {
            snapshot.my_chips
        } else {
            self.estimated_my_chips
        };
        if eff_my_chips <= 0 && snapshot.opp_chips.unwrap_or(0) <= 0 {
            return (raw_contribs, raises);
        }
        let my_c = raw_contribs[snapshot.my_player];
        let opp_c_raw = raw_contribs[1 - snapshot.my_player];
        let eff_to_call = if eff_my_chips > 0 {
            snapshot.to_call.min(eff_my_chips)
        } else {
            snapshot.to_call
        };
        let opp_c = opp_c_raw.min(my_c + eff_to_call);
        let eff_rem = crate::cfr::opponent_model::effective_remaining_chips(
            eff_my_chips,
            snapshot.opp_chips,
            eff_to_call,
        );
        let table_bb = self.resolve_tracker_bb(snapshot);
        let max_c = my_c.max(opp_c);
        let eff_total = (max_c + eff_rem.saturating_sub(opp_c.saturating_sub(my_c)))
            .max(max_c)
            .max(table_bb * 2);
        let scale = STACK_SIZE as f64 / eff_total as f64;
        let mut scaled_my = ((my_c as f64 * scale).round() as i32).clamp(SMALL_BLIND, STACK_SIZE);
        let mut scaled_opp = ((opp_c as f64 * scale).round() as i32).clamp(SMALL_BLIND, STACK_SIZE);
        if opp_c > my_c && scaled_opp <= scaled_my {
            if scaled_opp < STACK_SIZE {
                scaled_opp = scaled_my + 1;
            } else {
                scaled_my = (STACK_SIZE - 1).max(SMALL_BLIND);
            }
        }
        let scaled = if snapshot.my_player == 0 {
            [scaled_my, scaled_opp]
        } else {
            [scaled_opp, scaled_my]
        };
        (scaled, raises)
    }

    pub fn record_bot_action(&mut self, chosen_action: &str, amount: i32, pot: i32) {
        self.record_bot_action_with_bet(chosen_action, amount, pot, 0);
    }

    pub fn record_bot_action_with_bet(
        &mut self,
        chosen_action: &str,
        amount: i32,
        pot: i32,
        my_bet: i32,
    ) {
        let bb = if self.last_big_blind > 0 {
            self.last_big_blind
        } else {
            BIG_BLIND
        };
        let allin_thresh = if self.estimated_my_chips > 0 {
            self.estimated_my_chips
                .min(bb * ALLIN_GUARD_BB_MULT)
                .max(bb * 2)
        } else {
            (bb * ALLIN_GUARD_BB_MULT).max(1)
        };
        let added = (amount - my_bet).max(0);
        let bot_act = match chosen_action {
            "fold" => FOLD,
            "check" | "call" => CALL_CHECK,
            "raise" | "bet" => {
                if added > 0 {
                    self.estimated_my_chips = self.estimated_my_chips.saturating_sub(added);
                }
                self.classify_bot_raise(added, amount, pot, bb, allin_thresh)
            }
            "allin" | "all_in" => ALL_IN,
            _ => CALL_CHECK,
        };
        if self.current_round_idx == 0
            && bot_act >= RAISE_MIN
            && self.live_history[0].iter().any(|&a| a >= RAISE_MIN)
        {
            self.bot_3bet_preflop = true;
        }
        self.live_history[self.current_round_idx].push(bot_act);
        self.active_bet_blend = None;
    }
}
