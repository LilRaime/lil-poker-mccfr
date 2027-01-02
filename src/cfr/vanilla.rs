/*!
 * Full-tree Vanilla CFR / CFR+ solver for Leduc Poker.
 * Computes exact counterfactual regrets without sampling.
 */

use std::collections::HashMap;

use crate::game::{
    card::ALL_CARDS,
    leduc::{LeducGame, NUM_ACTIONS},
};

pub struct VanillaCFRNode {
    pub regret_sum: [f64; NUM_ACTIONS],
    pub strategy_sum: [f64; NUM_ACTIONS],
}

impl Default for VanillaCFRNode {
    fn default() -> Self {
        Self::new()
    }
}

impl VanillaCFRNode {
    pub fn new() -> Self {
        VanillaCFRNode {
            regret_sum: [0.0; NUM_ACTIONS],
            strategy_sum: [0.0; NUM_ACTIONS],
        }
    }

    #[inline]
    pub fn get_strategy_arr(&self) -> [f64; NUM_ACTIONS] {
        let mut out = [0.0; NUM_ACTIONS];
        let mut sum = 0.0;
        for (dst, &r) in out.iter_mut().zip(self.regret_sum.iter()) {
            let p = r.max(0.0);
            *dst = p;
            sum += p;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for p in &mut out {
                *p *= inv;
            }
            out
        } else {
            [1.0 / NUM_ACTIONS as f64; NUM_ACTIONS]
        }
    }

    pub fn get_strategy(&self, _reach_prob: f64) -> Vec<f64> {
        self.get_strategy_arr().to_vec()
    }

    #[inline]
    pub fn get_average_strategy_arr(&self) -> [f64; NUM_ACTIONS] {
        let sum: f64 = self.strategy_sum.iter().sum();
        if sum > 0.0 {
            let inv = 1.0 / sum;
            let mut out = [0.0; NUM_ACTIONS];
            for (dst, &s) in out.iter_mut().zip(self.strategy_sum.iter()) {
                *dst = s * inv;
            }
            out
        } else {
            [1.0 / NUM_ACTIONS as f64; NUM_ACTIONS]
        }
    }

    pub fn get_average_strategy(&self) -> Vec<f64> {
        self.get_average_strategy_arr().to_vec()
    }
}

pub struct VanillaCFRSolver {
    pub nodes: HashMap<String, VanillaCFRNode>,
    pub is_cfr_plus: bool,
}

impl VanillaCFRSolver {
    pub fn new(is_cfr_plus: bool) -> Self {
        VanillaCFRSolver {
            nodes: HashMap::new(),
            is_cfr_plus,
        }
    }

    pub fn train(&mut self, iterations: usize) {
        let cards = &ALL_CARDS;
        let n = cards.len();
        let mut key_buf = String::with_capacity(16);

        for iter in 1..=iterations {
            let weight = if self.is_cfr_plus { iter as f64 } else { 1.0 };

            /* Traverse all 120 card deals */
            for i in 0..n {
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    for k in 0..n {
                        if k == i || k == j {
                            continue;
                        }
                        let game = LeducGame::new_with_cards(cards[i], cards[j], cards[k]);
                        self.cfr(&game, [1.0, 1.0], weight, &mut key_buf);
                    }
                }
            }
        }
    }

    fn cfr(&mut self, game: &LeducGame, reach: [f64; 2], weight: f64, key_buf: &mut String) -> f64 {
        if game.is_terminal() {
            /* Return payoff for player 0 (sign flip applied by caller) */
            return game.get_returns()[0];
        }

        let cp = game.current_player();
        let opp = 1 - cp;
        let mut actions_buf = [0u8; NUM_ACTIONS];
        let n_actions = game.legal_actions_buf(&mut actions_buf);
        let actions = &actions_buf[..n_actions];
        game.infoset_key_buf(cp, key_buf);
        let key = key_buf.clone();

        let (legal_probs, n_legal) = {
            let node = self.nodes.entry(key.clone()).or_default();
            let strategy = node.get_strategy_arr();

            let mut probs = [0.0f64; NUM_ACTIONS];
            let mut prob_sum = 0.0f64;
            for (idx, &act) in actions.iter().enumerate() {
                let p = strategy[act as usize];
                probs[idx] = p;
                prob_sum += p;
            }
            if prob_sum > 0.0 {
                let inv = 1.0 / prob_sum;
                for p in &mut probs[..n_actions] {
                    *p *= inv;
                }
            } else if n_actions > 0 {
                let uni = 1.0 / n_actions as f64;
                for p in &mut probs[..n_actions] {
                    *p = uni;
                }
            }

            /* Accumulate average strategy */
            for (idx, &act) in actions.iter().enumerate() {
                node.strategy_sum[act as usize] += reach[cp] * weight * probs[idx];
            }
            (probs, n_actions)
        };

        let mut util = 0.0;
        let mut action_utils = [0.0f64; NUM_ACTIONS];

        for (idx, &act) in actions[..n_legal].iter().enumerate() {
            let mut next_reach = reach;
            next_reach[cp] *= legal_probs[idx];

            let child = game.apply_action(act);
            action_utils[idx] = if child.is_terminal() {
                child.get_returns()[cp]
            } else if child.current_player() == cp {
                self.cfr(&child, next_reach, weight, key_buf)
            } else {
                -self.cfr(&child, next_reach, weight, key_buf)
            };

            util += legal_probs[idx] * action_utils[idx];
        }

        /* Update counterfactual regrets */
        let node_ref = self.nodes.entry(key).or_default();
        for (idx, &act) in actions[..n_legal].iter().enumerate() {
            let regret = reach[opp] * (action_utils[idx] - util);
            node_ref.regret_sum[act as usize] += regret;
            if self.is_cfr_plus && node_ref.regret_sum[act as usize] < 0.0 {
                node_ref.regret_sum[act as usize] = 0.0;
            }
        }

        util
    }

    /** Export converged Leduc strategy with fixed 3-action arrays (zero-alloc values). */
    pub fn export_strategy_arr(&self) -> HashMap<String, [f64; NUM_ACTIONS]> {
        self.nodes
            .iter()
            .map(|(k, v)| (k.clone(), v.get_average_strategy_arr()))
            .collect()
    }

    pub fn export_strategy(&self) -> HashMap<String, Vec<f64>> {
        self.nodes
            .iter()
            .map(|(k, v)| (k.clone(), v.get_average_strategy()))
            .collect()
    }
}
