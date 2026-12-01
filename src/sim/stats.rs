/*! Simulation and Match Statistics Tracking */

#[derive(Default, Clone, Debug)]
pub struct SimStats {
    pub hands: u64,
    pub wins: u64,
    pub ties: u64,
    pub losses: u64,
    pub total_chips: f64,
    pub sq_chips: f64,
}

impl SimStats {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, payoff: f64) {
        self.hands += 1;
        if payoff > 0.0 {
            self.wins += 1;
        } else if payoff == 0.0 {
            self.ties += 1;
        } else {
            self.losses += 1;
        }
        self.total_chips += payoff;
        self.sq_chips += payoff * payoff;
    }

    pub fn win_pct(&self) -> f64 {
        if self.hands == 0 {
            0.0
        } else {
            (self.wins as f64 / self.hands as f64) * 100.0
        }
    }

    pub fn loss_pct(&self) -> f64 {
        if self.hands == 0 {
            0.0
        } else {
            (self.losses as f64 / self.hands as f64) * 100.0
        }
    }

    pub fn tie_pct(&self) -> f64 {
        if self.hands == 0 {
            0.0
        } else {
            (self.ties as f64 / self.hands as f64) * 100.0
        }
    }

    pub fn avg_chips(&self) -> f64 {
        if self.hands == 0 {
            0.0
        } else {
            self.total_chips / self.hands as f64
        }
    }

    pub fn se_chips(&self) -> f64 {
        if self.hands <= 1 {
            return 0.0;
        }
        let n = self.hands as f64;
        let ss = self.sq_chips - (self.total_chips * self.total_chips) / n;
        let sample_var = (ss / (n - 1.0)).max(0.0);
        (sample_var / n).sqrt()
    }

    #[inline]
    pub fn bb_per_100(&self, bb: f64) -> f64 {
        if bb <= 0.0 {
            0.0
        } else {
            (self.avg_chips() / bb) * 100.0
        }
    }

    #[inline]
    pub fn se_bb_per_100(&self, bb: f64) -> f64 {
        if bb <= 0.0 {
            0.0
        } else {
            (self.se_chips() / bb) * 100.0
        }
    }

    #[inline]
    pub fn ci_95_bb100(&self, bb: f64) -> (f64, f64) {
        let wr = self.bb_per_100(bb);
        let se = self.se_bb_per_100(bb);
        (wr - 1.96 * se, wr + 1.96 * se)
    }
}
