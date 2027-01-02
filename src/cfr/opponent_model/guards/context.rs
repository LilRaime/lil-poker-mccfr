/*! Precomputed Tactical Guard Input & Context */
use super::{helpers::river_nut_blocker_allowed, tuning::GuardTuning};
use crate::{
    cfr::{
        abstraction::{
            BUCKET_FULL_HOUSE_MIN, BUCKET_NUT_FLUSH, BUCKET_SECOND_NUT_FLUSH, BUCKET_STRAIGHT_MAX,
            BUCKET_STRAIGHT_MIN, BUCKET_STRONG_DRAW_MIN, BUCKET_WEAK_DRAW_MIN,
            BUCKET_WEAK_PAIR_MIN, PostflopBucket, PreflopHand, compute_board_summary,
            detect_river_nut_blocker, nash_call_shove_max_bb, preflop_strength_tier,
        },
        opponent_model::{classifier::TacticalProfile, tracker::OpponentTracker},
    },
    game::{
        config::{ALL_IN, NUM_SUITS, RAISE_MIN, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN},
        holdem::{Card, Rank, RoundHistory, evaluate_7cards},
    },
};

pub(in crate::cfr::opponent_model) struct GuardInput<'a> {
    pub legal_actions: &'a [u8],
    pub bucket: usize,
    pub round: u8,
    pub to_call: i32,
    pub pot: i32,
    pub hole: Option<&'a [Card; 2]>,
    pub board: Option<&'a [Card]>,
    pub active_opponents: usize,
    pub seat_position: Option<u8>,
    pub bb: i32,
    pub my_chips: i32,
    pub eff_allin_threshold: i32,
    pub pot_odds: f64,
    pub is_three_flush: bool,
    pub from_subgame: bool,
    pub from_preflop_6max: bool,
    pub from_preflop_hu: bool,
    pub raw_fold_prob: f64,
    pub my_player: Option<usize>,
    pub history: Option<&'a [RoundHistory; 4]>,
}

pub(in crate::cfr::opponent_model) struct GuardContext<'a> {
    pub input: GuardInput<'a>,
    pub tuning: GuardTuning,
    pub preflop_hand: PreflopHand,
    pub post_bucket: PostflopBucket,
    pub rem_after_call: i32,
    pub is_preflop: bool,
    pub is_allin_call: bool,
    pub eff_stack_bb: i32,
    pub is_short_stack: bool,
    pub can_raise: bool,
    pub profile: TacticalProfile,
    pub is_passive_postflop_aggressor: bool,
    pub is_paired_board: bool,
    pub is_trips_board: bool,
    pub is_four_flush_board: bool,
    pub is_four_straight_board: bool,
    pub is_four_board_danger: bool,
    pub is_dangerous_board: bool,
    pub is_three_straight_board: bool,
    pub never_fold_postflop: bool,
    pub allow_pot_commit_rescue: bool,
    pub has_river_nut_blocker: bool,
    pub has_priced_turn_one_card_fd: bool,
    pub effective_nash_call_bb: i32,
    pub is_preflop_commit_call: bool,
    pub is_dry_short_spr_river_bet: bool,
    pub is_dominated_river_straight: bool,
}

#[inline]
fn is_dominated_straight(hole: [Card; 2], board: &[Card]) -> bool {
    if board.len() < 4 {
        return false;
    }
    let score = evaluate_7cards(&hole, board);
    if (score >> 32) != 4 {
        return false;
    }
    let st_high = (score & 0xF) as usize;
    if st_high >= 12 {
        return false;
    }
    let mut board_mask = 0u16;
    for c in board {
        board_mask |= 1u16 << (c.rank as usize);
    }
    for hr in (st_high + 1)..=12 {
        if hr >= 4 {
            let window_mask = 0x1Fu16 << (hr - 4);
            if (board_mask & window_mask).count_ones() >= 3 {
                return true;
            }
        }
    }
    false
}

fn has_turn_one_card_flush_draw(input: &GuardInput<'_>, is_four_flush: bool) -> bool {
    input.round == ROUND_TURN
        && input.is_three_flush
        && !is_four_flush
        && input.bucket < BUCKET_STRONG_DRAW_MIN
        && input.hole.zip(input.board).is_some_and(|(h, b)| {
            let mut suit_counts = [0u8; NUM_SUITS];
            for c in b {
                suit_counts[c.suit as usize] += 1;
            }
            suit_counts
                .iter()
                .position(|&cnt| cnt == 3)
                .is_some_and(|fs| {
                    h.iter().any(|c| {
                        c.suit as usize == fs && (c.rank as usize) >= (Rank::Jack as usize)
                    })
                })
        })
}

fn compute_effective_nash_call_bb(input: &GuardInput<'_>, profile: &TacticalProfile) -> i32 {
    if input.round != ROUND_PREFLOP {
        return 0;
    }
    let is_multiway = input.active_opponents >= 2 && input.pot > input.to_call + input.bb * 3;
    let raw_nash = nash_call_shove_max_bb(
        input.bucket,
        input.active_opponents,
        profile.is_known_maniac || profile.is_extreme_shove_bot,
    );
    if is_multiway {
        (raw_nash * 2) / 3
    } else {
        raw_nash
    }
}

fn compute_is_preflop_commit_call(
    input: &GuardInput<'_>,
    is_allin_call: bool,
    eff_stack_bb: i32,
    rem_after_call: i32,
) -> bool {
    let new_pot_pf = input.pot + input.to_call;
    input.round == ROUND_PREFLOP
        && !is_allin_call
        && input.my_chips > input.to_call
        && (rem_after_call * 20 < new_pot_pf * 11
            || (eff_stack_bb <= 25 && input.to_call * 5 >= input.my_chips * 2))
}

impl<'a> std::ops::Deref for GuardContext<'a> {
    type Target = GuardInput<'a>;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.input
    }
}

impl<'a> GuardContext<'a> {
    /** Whether the board has no pair, no 3-flush, and no 4-card straight/flush danger. */
    #[inline(always)]
    pub(in crate::cfr::opponent_model) const fn is_clean_board(&self) -> bool {
        !self.is_paired_board && !self.input.is_three_flush && !self.is_four_board_danger
    }

    /** Inverse of [`Self::is_clean_board`]: board is paired, 3-flush, or 4-straight/4-flush. */
    #[inline(always)]
    pub(in crate::cfr::opponent_model) const fn is_wet_or_paired_board(&self) -> bool {
        !self.is_clean_board()
    }

    pub(super) fn new(tracker: &OpponentTracker, input: GuardInput<'a>) -> Self {
        let is_preflop = input.round == ROUND_PREFLOP;
        let is_allin_call = input.my_chips > 0 && input.to_call >= input.my_chips;
        let rem_after_call = (input.my_chips - input.to_call).max(0);
        let eff_stack_bb = if input.my_chips > 0 {
            input.my_chips / input.bb.max(1)
        } else {
            100
        };
        let tuning = tracker.guard_tuning;
        let is_short_stack = input.my_chips > 0 && eff_stack_bb <= tuning.short_stack_max_bb;
        let can_raise = !is_allin_call
            && input
                .legal_actions
                .iter()
                .any(|&a| (RAISE_MIN..=ALL_IN).contains(&a));

        let profile = tracker.tactical_profile();
        let post_total = tracker.postflop_total_actions();
        let is_passive_postflop_aggressor = profile.is_hyper_aggressor
            && post_total >= 8
            && tracker.postflop_raise_rate() < tuning.passive_postflop_raise_rate_max
            && !profile.is_overbet_bluffer;

        let board_summary = input.board.map(compute_board_summary);
        let (is_paired_board, is_four_flush, is_four_straight, is_dangerous, is_three_straight) =
            board_summary.map_or((false, false, false, false, false), |s| {
                (
                    s.is_paired(),
                    s.is_four_fl(),
                    s.is_four_st(),
                    s.is_dangerous(),
                    s.is_three_in_four(),
                )
            });
        let is_four_board_danger = is_four_straight || is_four_flush;

        let preflop_hand = if is_preflop {
            PreflopHand(input.bucket)
        } else {
            PreflopHand(0)
        };
        let post_bucket = if is_preflop {
            PostflopBucket(0)
        } else {
            PostflopBucket::from_usize(input.bucket)
        };
        let is_trips_board = board_summary
            .is_some_and(crate::cfr::abstraction::texture::FastBoardSummary::is_trips_board);
        let is_weak_trips_board_boat = is_trips_board && input.bucket == BUCKET_FULL_HOUSE_MIN;
        let never_fold_postflop = !is_preflop
            && !is_weak_trips_board_boat
            && (input.bucket >= BUCKET_NUT_FLUSH
                || (input.bucket == BUCKET_SECOND_NUT_FLUSH
                    && !is_four_flush
                    && input.to_call < input.pot * 2)
                || (post_bucket.as_u8() == PostflopBucket::GOOD_TWO_CARD_FLUSH
                    && !is_four_flush
                    && !is_paired_board));
        let allow_pot_commit_rescue = !(is_preflop
            && preflop_strength_tier(input.bucket) >= 7
            && input.to_call > input.bb * 2);
        let has_river_nut_blocker = input.round == ROUND_RIVER
            && input.active_opponents == 1
            && input.to_call == 0
            && input.bucket < BUCKET_WEAK_PAIR_MIN
            && !profile.is_passive_station
            && (tracker.total_actions() < 6 || tracker.fold_ratio() >= 0.30)
            && river_nut_blocker_allowed(input.pot, input.bb, input.my_chips)
            && input
                .hole
                .zip(input.board)
                .is_some_and(|(h, b)| detect_river_nut_blocker(h, b));

        let has_priced_turn_one_card_fd = has_turn_one_card_flush_draw(&input, is_four_flush)
            && (input.pot_odds <= 0.28
                || (input.from_subgame
                    && input.bucket >= BUCKET_WEAK_DRAW_MIN
                    && input.pot_odds <= 0.31
                    && input.raw_fold_prob <= 0.10)
                || (profile.is_overbet_bluffer && input.pot_odds <= 0.34));
        let effective_nash_call_bb = compute_effective_nash_call_bb(&input, &profile);
        let is_preflop_commit_call =
            compute_is_preflop_commit_call(&input, is_allin_call, eff_stack_bb, rem_after_call);

        let pre_pot = (input.pot - input.to_call).max(1);
        let is_dry_short_spr_river_bet = input.round == ROUND_RIVER
            && input.to_call < input.bb * 10
            && input.pot_odds <= 0.33
            && input.to_call <= pre_pot
            && !is_paired_board
            && !input.is_three_flush
            && !is_dangerous
            && !is_four_board_danger;

        let is_dominated_river_straight = input.round == ROUND_RIVER
            && (BUCKET_STRAIGHT_MIN..=BUCKET_STRAIGHT_MAX).contains(&input.bucket)
            && input
                .hole
                .zip(input.board)
                .is_some_and(|(h, b)| is_dominated_straight(*h, b));

        Self {
            input,
            tuning,
            preflop_hand,
            post_bucket,
            rem_after_call,
            is_preflop,
            is_allin_call,
            eff_stack_bb,
            is_short_stack,
            can_raise,
            profile,
            is_passive_postflop_aggressor,
            is_paired_board,
            is_trips_board,
            is_four_flush_board: is_four_flush,
            is_four_straight_board: is_four_straight,
            is_four_board_danger,
            is_dangerous_board: is_dangerous,
            is_three_straight_board: is_three_straight,
            never_fold_postflop,
            allow_pot_commit_rescue,
            has_river_nut_blocker,
            has_priced_turn_one_card_fd,
            effective_nash_call_bb,
            is_preflop_commit_call,
            is_dry_short_spr_river_bet,
            is_dominated_river_straight,
        }
    }
}
