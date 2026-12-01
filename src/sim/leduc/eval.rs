/*! Leduc Poker Exploitability (Best Response / NashConv) and Model Evaluation */
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use super::runner::{LeducStrategy, Strategy};
use crate::{
    game::{
        card::ALL_CARDS,
        leduc::{FOLD, LeducGame},
    },
    sim::SimStats,
};

/** Simulation results against random agent */
#[derive(Debug, Clone, Copy)]
pub struct SimResult {
    pub win_pct: f64,
    pub avg_chips: f64,
    pub mbb: f64,
    pub mbb_se: f64,
}

/** Tabular Strategy Display */
pub fn display_sample_strategy(strategy: &Strategy, verbose: bool) {
    println!("\n--- Strategy Profile Highlights ---");
    println!(
        "{:<14} | {:<8} | {:<8} | {:<8}",
        "Infoset Key", "Fold", "Call/Check", "Raise"
    );
    println!("--------------------------------------------------");

    let sample_keys = if verbose {
        /* Show 20 representative keys */
        vec![
            "Jc/_//",
            "Jc/_/r/",
            "Qc/_//",
            "Qc/_/r/",
            "Kc/_//",
            "Kc/_/r/",
            "Kc/_/c/",
            "Kc/_/cr/",
            "Jc/Jd/cc/",
            "Jc/Jd/cc/r",
            "Jc/Qd/cc/",
            "Jc/Qd/cc/r",
            "Kc/Jd/cc/",
            "Kc/Jd/cc/r",
            "Kc/Kd/cc/",
            "Kc/Kd/cc/r",
            "Qc/Qd/cc/",
            "Qc/Qd/cc/r",
            "Jc/_/crr/",
            "Kc/_/crr/",
        ]
    } else {
        /* Show core 8 preflop & postflop keys */
        vec![
            "Jc/_//",
            "Jc/_/r/",
            "Qc/_//",
            "Qc/_/r/",
            "Kc/_//",
            "Kc/_/r/",
            "Jc/Jd/cc/",
            "Kc/Kd/cc/",
        ]
    };

    for &key in &sample_keys {
        if let Some(strat) = strategy.get(key) {
            println!(
                "{:<14} | {:<8.3} | {:<8.3} | {:<8.3}",
                key, strat[0], strat[1], strat[2]
            );
        }
    }
}

/** Simulation against Random Agent */
pub fn simulate_vs_random(
    strategy: &Strategy,
    hands: u64,
    model_player: usize,
    seed: u64,
) -> SimResult {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut stats = SimStats::default();

    for _ in 0..hands {
        let mut game = LeducGame::new_random(&mut rng);
        while !game.is_terminal() {
            let cp = game.current_player();
            let act = if cp == model_player {
                sample_model_action(strategy, &game, cp, &mut rng)
            } else {
                let legal = game.legal_actions();
                legal[rng.random_range(0..legal.len())]
            };
            game = game.apply_action(act);
        }
        stats.record(game.get_returns()[model_player]);
    }

    let avg_chips = stats.avg_chips();
    let se_chips = stats.se_chips();
    SimResult {
        win_pct: stats.win_pct(),
        avg_chips,
        /* Ante = 1 chip = 1 big blind in Leduc unit */
        mbb: avg_chips * 1000.0,
        mbb_se: se_chips * 1000.0,
    }
}

pub fn sample_model_action(
    strategy: &Strategy,
    game: &LeducGame,
    player: usize,
    rng: &mut SmallRng,
) -> u8 {
    let legal = game.legal_actions();
    let key = game.infoset_key(player);
    let n = legal.len();

    let probs: Vec<f64> = if let Some(s) = strategy.get(&key) {
        let raw: Vec<f64> = legal.iter().map(|&a| s[a as usize].max(0.0)).collect();
        let sum: f64 = raw.iter().sum();
        if sum > 1e-12 {
            raw.iter().map(|p| p / sum).collect()
        } else {
            vec![1.0 / n as f64; n]
        }
    } else {
        vec![1.0 / n as f64; n]
    };

    let r: f64 = rng.random();
    let mut cum = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cum += p;
        if r < cum {
            return legal[i];
        }
    }
    legal[n - 1]
}

/** Public-tree infoset-level Best Response Traversal (`NashConv = BR_0 + BR_1`). */
pub fn compute_exploitability(strategy: &LeducStrategy) -> f64 {
    let cards = &ALL_CARDS;
    let mut br0_sum = 0.0f64;
    let mut br1_sum = 0.0f64;

    for br_idx in 0..cards.len() {
        let mut opp_reach = [1.0f64 / 30.0; 6];
        opp_reach[br_idx] = 0.0;
        let g = LeducGame::new_with_cards(cards[0], cards[1], cards[2]);
        br0_sum += br_public_eval(&g, br_idx, None, opp_reach, 0, strategy);
        br1_sum += br_public_eval(&g, br_idx, None, opp_reach, 1, strategy);
    }

    br0_sum + br1_sum
}

fn br_public_eval(
    game: &LeducGame,
    br_idx: usize,
    board_idx: Option<usize>,
    opp_reach: [f64; 6],
    br_player: usize,
    strategy: &LeducStrategy,
) -> f64 {
    let total_reach: f64 = opp_reach.iter().sum();
    if total_reach <= 0.0 {
        return 0.0;
    }

    let mut legal_buf = [0u8; 3];
    let n_legal = game.legal_actions_buf(&mut legal_buf);
    let legal = &legal_buf[..n_legal];
    let cp = game.current_player();

    if cp == br_player {
        let mut best = f64::NEG_INFINITY;
        for &a in legal {
            let val = eval_public_child(game, a, br_idx, board_idx, opp_reach, br_player, strategy);
            if val > best {
                best = val;
            }
        }
        best
    } else {
        let mut action_reaches = [[0.0f64; 6]; 3];
        let mut opp_template = *game;
        for opp_idx in 0..ALL_CARDS.len() {
            let r = opp_reach[opp_idx];
            if r <= 0.0 {
                continue;
            }
            opp_template.hole[cp] = ALL_CARDS[opp_idx];
            let probs = get_action_probs_buf(strategy, &opp_template, cp, legal);
            for (ai, &p) in probs[..n_legal].iter().enumerate() {
                action_reaches[ai][opp_idx] = r * p;
            }
        }
        let mut total_val = 0.0;
        for (ai, &a) in legal.iter().enumerate() {
            total_val += eval_public_child(
                game,
                a,
                br_idx,
                board_idx,
                action_reaches[ai],
                br_player,
                strategy,
            );
        }
        total_val
    }
}

fn eval_public_child(
    game: &LeducGame,
    action: u8,
    br_idx: usize,
    board_idx: Option<usize>,
    opp_reach: [f64; 6],
    br_player: usize,
    strategy: &LeducStrategy,
) -> f64 {
    let total_reach: f64 = opp_reach.iter().sum();
    if total_reach <= 0.0 {
        return 0.0;
    }
    let next = game.apply_action(action);

    if next.is_terminal() {
        if action == FOLD {
            return total_reach * next.get_returns()[br_player];
        }
        let b_card = ALL_CARDS[board_idx.unwrap_or(0)];
        let br_card = ALL_CARDS[br_idx];
        let mut showdown_val = 0.0;
        for (opp_idx, &r) in opp_reach.iter().enumerate() {
            if r <= 0.0 {
                continue;
            }
            let (h0, h1) = if br_player == 0 {
                (br_card, ALL_CARDS[opp_idx])
            } else {
                (ALL_CARDS[opp_idx], br_card)
            };
            showdown_val +=
                r * LeducGame::showdown_returns(h0, h1, b_card, next.contributions)[br_player];
        }
        return showdown_val;
    }

    if game.round == 1 && next.round == 2 {
        let mut r2_sum = 0.0;
        for b_idx in 0..ALL_CARDS.len() {
            if b_idx == br_idx {
                continue;
            }
            let mut r2_reach = opp_reach;
            r2_reach[b_idx] = 0.0;
            for r in &mut r2_reach {
                *r *= 0.25;
            }
            let mut g2 = next;
            g2.board = Some(ALL_CARDS[b_idx]);
            r2_sum += br_public_eval(&g2, br_idx, Some(b_idx), r2_reach, br_player, strategy);
        }
        return r2_sum;
    }

    br_public_eval(&next, br_idx, board_idx, opp_reach, br_player, strategy)
}

fn get_action_probs_buf(
    strategy: &LeducStrategy,
    game: &LeducGame,
    cp: usize,
    legal: &[u8],
) -> [f64; 3] {
    let key = game.infoset_key(cp);
    let n = legal.len();
    let mut out = [0.0f64; 3];
    if let Some(s) = strategy.get(&key) {
        let mut sum = 0.0;
        for (i, &a) in legal.iter().enumerate() {
            let p = s[a as usize].max(0.0);
            out[i] = p;
            sum += p;
        }
        if sum > 1e-12 {
            let inv = 1.0 / sum;
            for p in &mut out[..n] {
                *p *= inv;
            }
            return out;
        }
    }
    let uni = if n > 0 { 1.0 / n as f64 } else { 0.0 };
    for p in &mut out[..n] {
        *p = uni;
    }
    out
}
