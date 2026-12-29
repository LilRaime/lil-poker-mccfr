/*!
 * Multi-Way (3 to 6 Active Players) Blocker-Consistent Monte-Carlo Range-Equity & EV Engine.
 *
 * Estimates multi-opponent showdown equity against per-opponent Bayesian reach distributions,
 * models geometric fold equity across all active seats, optionally scales chip risk by the
 * tournament ICM Bubble Factor, and emits EV-grounded action probabilities.
 */

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use super::reach::{OpponentReachDistribution, ReachRequest};
use crate::{
    cfr::opponent_model::OpponentTracker,
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_PREFLOP_BUCKETS,
            NUM_ROUNDS, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET, RAISE_POT, RAISE_THIRD_POT,
            ROUND_FLOP, ROUND_TURN,
        },
        holdem::{ALL_52_CARDS, Card, RoundHistory, evaluate_7cards},
    },
};

const DEFAULT_MULTIWAY_TRIALS: usize = 320;
const MAX_ACTIVE_OPPS: usize = 5;

/** Input specification for [`solve_multiway_postflop`]. */
#[derive(Debug, Clone, Copy)]
pub struct MultiwayEquityRequest<'a> {
    pub hole: [Card; 2],
    pub board: &'a [Card],
    pub round: u8,
    pub history: &'a [RoundHistory; NUM_ROUNDS],
    pub to_call: i32,
    pub pot: i32,
    pub my_chips: i32,
    pub active_opponents: usize,
    pub legal_actions: &'a [u8],
    pub opp_trackers: &'a [&'a OpponentTracker],
    pub icm_bubble_factor: Option<f64>,
    pub trials: usize,
    pub seat_position: Option<u8>,
    pub my_player: Option<usize>,
    pub hero_preflop_priors: Option<&'a [f64; NUM_PREFLOP_BUCKETS]>,
    pub opp_preflop_priors: &'a [Option<[f64; NUM_PREFLOP_BUCKETS]>],
    pub opp_seats: &'a [Option<u8>],
}

impl Default for MultiwayEquityRequest<'_> {
    fn default() -> Self {
        static EMPTY_HIST: std::sync::LazyLock<[RoundHistory; NUM_ROUNDS]> =
            std::sync::LazyLock::new(|| [RoundHistory::new(); NUM_ROUNDS]);
        Self {
            hole: [ALL_52_CARDS[0], ALL_52_CARDS[1]],
            board: &[],
            round: ROUND_FLOP,
            history: &EMPTY_HIST,
            to_call: 0,
            pot: 0,
            my_chips: 0,
            active_opponents: 2,
            legal_actions: &[],
            opp_trackers: &[],
            icm_bubble_factor: None,
            trials: DEFAULT_MULTIWAY_TRIALS,
            seat_position: None,
            my_player: None,
            hero_preflop_priors: None,
            opp_preflop_priors: &[],
            opp_seats: &[],
        }
    }
}

/** Multi-way equity, geometric fold equity, and EV-derived policy distribution. */
#[derive(Debug, Clone, Copy)]
pub struct MultiwayEvalResult {
    pub win_tie_equity: f64,
    pub fold_equity_bet: f64,
    pub call_ev_chips: f64,
    pub action_probs: [f64; HOLDEM_NUM_ACTIONS],
}

#[inline(always)]
pub(super) fn card_bit(c: Card) -> u64 {
    1u64 << ((c.suit as u32) * 13 + (c.rank as u32))
}

pub(super) fn compute_multiway_seed(req: &MultiwayEquityRequest<'_>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &c in req.hole.iter().chain(req.board.iter()) {
        h ^= u64::from(c.rank as u8) << 4 | u64::from(c.suit as u8);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    for &v in &[
        req.round as i32,
        req.pot,
        req.to_call,
        req.my_chips,
        req.active_opponents as i32,
    ] {
        h ^= v as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn sample_unblocked_pair(
    rem_deck: &[Card],
    used_mask: u64,
    rng: &mut SmallRng,
) -> Option<[Card; 2]> {
    let n = rem_deck.len();
    if n < 2 {
        return None;
    }
    for _ in 0..24 {
        let i = rng.random_range(0..n);
        let j = rng.random_range(0..n);
        if i == j {
            continue;
        }
        let c0 = rem_deck[i];
        let c1 = rem_deck[j];
        if ((card_bit(c0) | card_bit(c1)) & used_mask) == 0 {
            return Some([c0, c1]);
        }
    }
    None
}

pub(super) fn opponent_base_fold_prob(tracker: Option<&OpponentTracker>, round: u8) -> f64 {
    let raw = match (tracker, round) {
        (Some(t), ROUND_FLOP) => t.smoothed_flop_fold_to_cbet(),
        (Some(t), ROUND_TURN) => t.smoothed_turn_fold_to_cbet(),
        (Some(t), _) => t.smoothed_river_fold_to_bet(),
        (None, _) => 0.36,
    };
    (raw * 0.85).clamp(0.08, 0.72)
}

pub(super) fn build_multiway_opp_dist(
    req: &MultiwayEquityRequest<'_>,
    rem_deck: &[Card],
    board_len: usize,
    opp_idx: usize,
) -> OpponentReachDistribution {
    let t_opt = req.opp_trackers.get(opp_idx).copied();
    let (vpip, pfr) = t_opt.map_or((None, None), OpponentTracker::observed_subgame_vpip_pfr);
    let agg = t_opt.and_then(OpponentTracker::subgame_bluff_multiplier);
    let prof = t_opt.and_then(OpponentTracker::subgame_street_profile);
    OpponentReachDistribution::build(
        &ReachRequest {
            remaining_deck: rem_deck,
            board: &req.board[..board_len],
            round: req.round,
            target_player: None,
            active_player: None,
            opp_vpip: vpip,
            opp_pfr: pfr,
            opp_aggression: agg,
            opp_overbet_value_rate: prof.and_then(|p| p.overbet_value_rate),
            opp_small_bet_bluff_rate: prof.and_then(|p| p.small_bet_bluff_rate),
            facing_bet_pot_ratio: (req.to_call > 0)
                .then_some(req.to_call as f64 / (req.pot - req.to_call).max(1) as f64),
            eff_stack_bb: (req.my_chips > 0).then_some((req.my_chips / BIG_BLIND.max(1)).max(1)),
            preflop_prior_override: req.opp_preflop_priors.get(opp_idx).and_then(Option::as_ref),
        },
        req.history,
    )
}

fn estimate_multiway_mc_equity(
    req: &MultiwayEquityRequest<'_>,
    k: usize,
    board_len: usize,
) -> Option<f64> {
    let need_board = 5usize.saturating_sub(board_len);
    let mut base_mask = card_bit(req.hole[0]) | card_bit(req.hole[1]);
    for &c in &req.board[..board_len] {
        base_mask |= card_bit(c);
    }

    let rem_deck: Vec<Card> = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|&c| (card_bit(c) & base_mask) == 0)
        .collect();
    if rem_deck.len() < k * 2 + need_board {
        return None;
    }

    let opp_dists: Vec<OpponentReachDistribution> = (0..k)
        .map(|j| build_multiway_opp_dist(req, &rem_deck, board_len, j))
        .collect();

    let trials = if req.trials == 0 {
        DEFAULT_MULTIWAY_TRIALS
    } else {
        req.trials.clamp(64, 1024)
    };
    let mut rng = SmallRng::seed_from_u64(compute_multiway_seed(req));
    let mut board_5 = [ALL_52_CARDS[0]; 5];
    board_5[..board_len].copy_from_slice(&req.board[..board_len]);

    let mut opp_holes = [[ALL_52_CARDS[0]; 2]; MAX_ACTIVE_OPPS];
    let mut win_sum = 0.0f64;
    let mut valid_trials = 0usize;

    for _ in 0..trials {
        let mut used_mask = base_mask;
        let mut ok = true;
        for (j, dist) in opp_dists.iter().enumerate() {
            let mut picked = None;
            for _ in 0..8 {
                let cand = dist.sample(&mut rng);
                let cm = card_bit(cand[0]) | card_bit(cand[1]);
                if (cm & used_mask) == 0 {
                    picked = Some((cand, cm));
                    break;
                }
            }
            if picked.is_none()
                && let Some(cand) = sample_unblocked_pair(&rem_deck, used_mask, &mut rng)
            {
                picked = Some((cand, card_bit(cand[0]) | card_bit(cand[1])));
            }
            let Some((cand, cm)) = picked else {
                ok = false;
                break;
            };
            used_mask |= cm;
            opp_holes[j] = cand;
        }
        if !ok {
            continue;
        }

        let mut filled = 0usize;
        let mut attempts = 0usize;
        while filled < need_board && attempts < 64 {
            attempts += 1;
            let c = rem_deck[rng.random_range(0..rem_deck.len())];
            let cb = card_bit(c);
            if (cb & used_mask) == 0 {
                used_mask |= cb;
                board_5[board_len + filled] = c;
                filled += 1;
            }
        }
        if filled < need_board {
            continue;
        }

        valid_trials += 1;
        let hero_score = evaluate_7cards(&req.hole, &board_5);
        let mut strictly_beats = true;
        let mut ties = 0usize;
        for opp_hole in opp_holes.iter().take(k) {
            let opp_sc = evaluate_7cards(opp_hole, &board_5);
            if opp_sc > hero_score {
                strictly_beats = false;
                break;
            }
            if opp_sc == hero_score {
                ties += 1;
            }
        }
        if strictly_beats {
            win_sum += 1.0 / (ties + 1) as f64;
        }
    }

    Some(if valid_trials > 0 {
        (win_sum / valid_trials as f64).clamp(0.0, 1.0)
    } else {
        1.0 / (k + 1) as f64
    })
}

fn compute_multiway_action_probs(
    req: &MultiwayEquityRequest<'_>,
    k: usize,
    win_tie_equity: f64,
) -> (f64, f64, [f64; HOLDEM_NUM_ACTIONS]) {
    let base_folds: Vec<f64> = (0..k)
        .map(|j| opponent_base_fold_prob(req.opp_trackers.get(j).copied(), req.round))
        .collect();
    let avg_opp_fold = base_folds.iter().sum::<f64>() / k as f64;
    let fold_equity_for = |scale: f64| -> f64 {
        base_folds
            .iter()
            .fold(1.0f64, |acc, &f| acc * (f * scale).clamp(0.04, 0.85))
            .clamp(0.0, 0.85)
    };
    let fold_equity_bet = fold_equity_for(1.0);

    let bf = req.icm_bubble_factor.unwrap_or(1.0).max(1.0);
    let icm_risk_mult = bf.powf(0.75);
    let pot_f = req.pot.max(1) as f64;
    let call_f = req.to_call.max(0) as f64;
    let max_stack_f = if req.my_chips > 0 {
        req.my_chips as f64
    } else {
        (req.pot + req.to_call).max(100) as f64 * 4.0
    };
    let call_ev_chips = win_tie_equity * (pot_f + call_f) - call_f * icm_risk_mult;

    let mut action_evs = [f64::NEG_INFINITY; HOLDEM_NUM_ACTIONS];
    for &a in req.legal_actions {
        let ev = match a {
            FOLD => 0.0,
            CALL_CHECK => call_ev_chips,
            RAISE_MIN | RAISE_THIRD_POT | RAISE_HALF_POT | RAISE_POT | RAISE_OVERBET | ALL_IN => {
                let (size_add, fe_scale, cont_pow) = match a {
                    RAISE_MIN => ((pot_f * 0.35).max(200.0), 0.78, 0.20),
                    RAISE_THIRD_POT => ((pot_f * 0.55).max(300.0), 1.00, 0.24),
                    RAISE_HALF_POT => ((pot_f * 0.75).max(400.0), 1.12, 0.27),
                    RAISE_POT => ((pot_f * 1.05).max(500.0), 1.22, 0.30),
                    RAISE_OVERBET => ((pot_f * 1.45).max(700.0), 1.28, 0.32),
                    _ => (max_stack_f, 1.32, 0.34),
                };
                let eff_add = (call_f + size_add).min(max_stack_f);
                let fe = fold_equity_for(fe_scale);
                let eq_c = (win_tie_equity * (1.0 - cont_pow)
                    + win_tie_equity * win_tie_equity * cont_pow)
                    .clamp(0.02, 0.98);
                let exp_callers =
                    1.0 + ((k.saturating_sub(1)) as f64) * (1.0 - avg_opp_fold) * 0.45;
                fe * pot_f
                    + (1.0 - fe)
                        * (eq_c * (pot_f + eff_add * (1.0 + exp_callers)) - eff_add * icm_risk_mult)
            }
            _ => continue,
        };
        action_evs[a as usize] = ev;
    }

    let max_ev = req
        .legal_actions
        .iter()
        .map(|&a| action_evs[a as usize])
        .fold(f64::NEG_INFINITY, f64::max);
    let temp = (pot_f * 0.18).max(40.0);
    let mut action_probs = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut sum = 0.0f64;
    for &a in req.legal_actions {
        let diff = ((action_evs[a as usize] - max_ev) / temp).clamp(-25.0, 0.0);
        let w = diff.exp();
        action_probs[a as usize] = w;
        sum += w;
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for &a in req.legal_actions {
            action_probs[a as usize] *= inv;
        }
    } else if req.legal_actions.contains(&CALL_CHECK) {
        action_probs[CALL_CHECK as usize] = 1.0;
    }

    (fold_equity_bet, call_ev_chips, action_probs)
}

/**
 * Evaluates a multi-way postflop spot (`active_opponents >= 2`):
 * dispatches 3-way pots (`active_opponents == 2`) to the compact deterministic
 * 3-player PCFR+ subgame solver, falling back to blocker-safe Monte-Carlo for
 * 4-to-6-way pots.
 */
pub fn solve_multiway_postflop(req: &MultiwayEquityRequest<'_>) -> Option<MultiwayEvalResult> {
    if req.active_opponents < 2
        || req.round < ROUND_FLOP
        || req.board.len() < 3
        || req.legal_actions.is_empty()
    {
        return None;
    }

    if req.active_opponents == 2
        && let Some(cfr_res) = super::multiway_cfr::solve_3way_postflop_cfr(req)
    {
        return Some(cfr_res);
    }

    let k = req.active_opponents.clamp(2, MAX_ACTIVE_OPPS);
    let board_len = req.board.len().min(5);
    let win_tie_equity = estimate_multiway_mc_equity(req, k, board_len)?;
    let (fold_equity_bet, call_ev_chips, action_probs) =
        compute_multiway_action_probs(req, k, win_tie_equity);

    Some(MultiwayEvalResult {
        win_tie_equity,
        fold_equity_bet,
        call_ev_chips,
        action_probs,
    })
}
