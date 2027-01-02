/*! Derived Opponent Statistical Ratios, Bayesian Estimators, and Style Classification */
use super::OpponentTracker;
use crate::cfr::opponent_model::classifier::OpponentStyle;

#[inline(always)]
fn ratio_or(num: u64, den: u64, default: f64) -> f64 {
    if den == 0 {
        default
    } else {
        num as f64 / den as f64
    }
}

#[inline(always)]
fn beta_smooth(num: u64, den: u64, prior: f64, pseudo: f64) -> f64 {
    ((num as f64 + prior * pseudo) / (den as f64 + pseudo)).clamp(0.0, 1.0)
}

#[inline(always)]
fn blend_recency(lifetime: f64, recent: f64, ewma_weight: f64, min_weight: f64) -> f64 {
    if ewma_weight <= min_weight {
        return lifetime;
    }
    /* Ramp recency weight strongly only on material regime divergence from lifetime stats;
     * keep low-noise weighting against stationary opponents. */
    let maturity = ((ewma_weight - min_weight) / 8.0).clamp(0.0, 1.0);
    let delta = (recent - lifetime).abs();
    let shift_gate = ((delta - 0.14) / 0.14).clamp(0.0, 1.0);
    let rw = maturity * (0.08 + 0.67 * shift_gate);
    ((1.0 - rw) * lifetime + rw * recent).clamp(0.0, 1.0)
}

impl OpponentTracker {
    pub fn total_actions(&self) -> u64 {
        self.fold_count + self.call_count + self.raise_count
    }

    pub fn postflop_total_actions(&self) -> u64 {
        self.flop_actions.iter().sum::<u64>()
            + self.turn_actions.iter().sum::<u64>()
            + self.river_actions.iter().sum::<u64>()
    }

    pub fn fold_ratio(&self) -> f64 {
        ratio_or(self.fold_count, self.total_actions(), 0.33)
    }

    pub fn call_ratio(&self) -> f64 {
        ratio_or(self.call_count, self.total_actions(), 0.33)
    }

    pub fn raise_ratio(&self) -> f64 {
        ratio_or(self.raise_count, self.total_actions(), 0.33)
    }

    /** Voluntary non-check calls (`call_count` minus recorded postflop checks). */
    pub fn genuine_call_count(&self) -> u64 {
        self.call_count.saturating_sub(self.check_count)
    }

    /** Fraction of all tracked opponent actions that were postflop checks. */
    pub fn check_ratio(&self) -> f64 {
        ratio_or(self.check_count, self.total_actions(), 0.0)
    }

    /** True Aggression Frequency (AFq): `raises / (folds + calls + checks + raises)`. */
    pub fn afq_ratio(&self) -> f64 {
        self.raise_ratio()
    }

    /** True postflop Aggression Frequency (`raises / all postflop actions incl. checks`). */
    pub fn postflop_afq(&self) -> f64 {
        self.postflop_raise_rate()
    }

    pub fn vpip_ratio(&self) -> f64 {
        if self.total_hands == 0 && self.vpip_hands == 0 {
            0.50
        } else {
            let denom = self.total_hands.max(self.vpip_hands).max(1);
            (self.vpip_hands as f64 / denom as f64).min(1.0)
        }
    }

    pub fn pfr_ratio(&self) -> f64 {
        if self.total_hands == 0 && self.pfr_hands == 0 {
            0.25
        } else {
            let denom = self.total_hands.max(self.pfr_hands).max(1);
            (self.pfr_hands as f64 / denom as f64).min(1.0)
        }
    }

    pub fn flop_fold_to_cbet_ratio(&self) -> f64 {
        ratio_or(self.flop_fold_to_cbet, self.flop_cbet_faced, 0.40)
    }

    pub fn turn_fold_to_cbet_ratio(&self) -> f64 {
        ratio_or(self.turn_fold_to_cbet, self.turn_cbet_faced, 0.40)
    }

    pub fn river_fold_to_bet_ratio(&self) -> f64 {
        ratio_or(self.river_fold_to_bet, self.river_bet_faced, 0.35)
    }

    pub fn late_street_fold_to_bet_ratio(&self) -> f64 {
        ratio_or(
            self.turn_fold_to_cbet + self.river_fold_to_bet,
            self.turn_cbet_faced + self.river_bet_faced,
            0.38,
        )
    }

    pub fn wtsd_ratio(&self) -> f64 {
        ratio_or(self.went_to_showdown, self.saw_flop, 0.30)
    }

    pub fn sb_vpip_ratio(&self) -> f64 {
        ratio_or(self.sb_vpip_hands, self.sb_total_hands, 0.70)
    }

    pub fn sb_pfr_ratio(&self) -> f64 {
        ratio_or(self.sb_pfr_hands, self.sb_total_hands, 0.50)
    }

    pub fn bb_vpip_ratio(&self) -> f64 {
        ratio_or(self.bb_vpip_hands, self.bb_total_hands, 0.55)
    }

    pub fn fold_to_3bet_ratio(&self) -> f64 {
        ratio_or(self.fold_to_3bet_count, self.faced_3bet_count, 0.50)
    }

    pub fn sb_limp_ratio(&self) -> f64 {
        ratio_or(
            self.sb_vpip_hands.saturating_sub(self.sb_pfr_hands),
            self.sb_total_hands,
            0.0,
        )
    }

    pub fn flop_check_ratio(&self) -> f64 {
        let checks = if self.flop_checks > 0 || self.flop_cbet_faced > 0 {
            self.flop_checks
        } else {
            self.flop_actions[1]
        };
        ratio_or(checks, checks + self.flop_actions[2], 0.50)
    }

    pub fn postflop_overbet_ratio(&self) -> f64 {
        ratio_or(self.postflop_overbets, self.postflop_bets_total, 0.0)
    }

    pub fn river_overbet_ratio(&self) -> f64 {
        let river_bets = self.river_actions[2].max(self.river_overbets);
        ratio_or(self.river_overbets, river_bets, 0.0)
    }

    pub fn is_overbet_bluffer(&self) -> bool {
        if !self.exploit_enabled {
            return false;
        }
        /* Value-heavy showdowns veto bluff classification for polarized value bettors */
        if self.showdown_large_monster_count >= 2
            && self.showdown_large_monster_count > self.showdown_bluff_count * 2
        {
            return false;
        }
        /* Passive or balanced opponents who merely use occasional 150% value sizes are not spammers */
        if self.total_actions() >= 12 && self.raise_ratio() < 0.30 {
            return false;
        }
        let pf_ob_ratio = self.postflop_overbet_ratio();
        let min_ob_ratio = if self.raise_ratio() >= 0.45 {
            0.30
        } else {
            0.45
        };
        let high_postflop_overbet = self.postflop_bets_total >= 4
            && self.postflop_overbets >= 3
            && pf_ob_ratio >= min_ob_ratio;
        let high_river_overbet = self.postflop_bets_total >= 4
            && self.river_overbets >= 2
            && self.river_overbet_ratio() >= 0.45
            && (self.total_hands <= 20 || pf_ob_ratio >= 0.25 || self.raise_ratio() >= 0.40);
        let early_overbet_burst = (2..=3).contains(&self.postflop_bets_total)
            && self.postflop_overbets >= 2
            && pf_ob_ratio >= 0.65;
        high_postflop_overbet || high_river_overbet || early_overbet_burst
    }

    /** Observed opponent VPIP/PFR pair supplied to `SubgameSolver` reach priors. */
    pub fn observed_subgame_vpip_pfr(&self) -> (Option<f64>, Option<f64>) {
        if self.is_overbet_bluffer() {
            (Some(self.vpip_ratio()), Some(self.pfr_ratio().max(0.50)))
        } else if self.total_hands >= 6 {
            (Some(self.vpip_ratio()), Some(self.pfr_ratio()))
        } else {
            (None, None)
        }
    }

    /** Opponent bluff-density multiplier passed to `SubgameSolver` reach likelihoods. */
    pub fn subgame_bluff_multiplier(&self) -> Option<f64> {
        if !self.exploit_enabled {
            None
        } else if self.is_overbet_bluffer() {
            let confirmed_maniac = self.smoothed_raise_ratio() >= 0.45
                || (self.showdown_hands >= 2 && self.showdown_bluff_rate() >= 0.35);
            let raw_mult = if confirmed_maniac {
                (1.5 + self.postflop_overbet_ratio() * 1.3).clamp(1.7, 2.6)
            } else {
                (1.2 + self.postflop_overbet_ratio() * 0.7).clamp(1.3, 1.8)
            };
            if self.showdown_hands == 0 {
                Some(raw_mult.min(1.65))
            } else {
                Some(raw_mult)
            }
        } else if self.total_actions() >= 12
            && self.smoothed_raise_ratio() > 0.40
            && self.showdown_large_monster_count <= self.showdown_bluff_count + 1
        {
            Some((1.2 + (self.smoothed_raise_ratio() - 0.35) * 3.0).clamp(1.2, 2.1))
        } else if self.showdown_hands >= 3
            && self.showdown_bluff_rate() > 0.40
            && self.showdown_large_monster_count <= self.showdown_bluff_count
        {
            Some(1.6)
        } else if self.total_actions() >= 12
            && self.smoothed_vpip() < 0.28
            && self.smoothed_raise_ratio() < 0.20
        {
            Some(0.55)
        } else {
            None
        }
    }

    /** EWMA recent VPIP rate (falls back to `0.50` when no recency mass has accumulated). */
    pub fn recent_vpip_ratio(&self) -> f64 {
        if self.ewma_hands > 1e-6 {
            (self.ewma_vpip / self.ewma_hands).clamp(0.0, 1.0)
        } else {
            0.50
        }
    }

    /** EWMA recent PFR rate (falls back to `0.25` when no recency mass has accumulated). */
    pub fn recent_pfr_ratio(&self) -> f64 {
        if self.ewma_hands > 1e-6 {
            (self.ewma_pfr / self.ewma_hands).clamp(0.0, 1.0)
        } else {
            0.25
        }
    }

    /** EWMA recent fold action frequency. */
    pub fn recent_fold_ratio(&self) -> f64 {
        if self.ewma_actions > 1e-6 {
            (self.ewma_folds / self.ewma_actions).clamp(0.0, 1.0)
        } else {
            0.33
        }
    }

    /** EWMA recent call/check action frequency. */
    pub fn recent_call_ratio(&self) -> f64 {
        if self.ewma_actions > 1e-6 {
            (self.ewma_calls / self.ewma_actions).clamp(0.0, 1.0)
        } else {
            0.42
        }
    }

    /** EWMA recent raise/bet action frequency. */
    pub fn recent_raise_ratio(&self) -> f64 {
        if self.ewma_actions > 1e-6 {
            (self.ewma_raises / self.ewma_actions).clamp(0.0, 1.0)
        } else {
            0.25
        }
    }

    /** EWMA recent flop fold-to-cbet frequency. */
    pub fn recent_flop_fold_to_cbet_ratio(&self) -> f64 {
        if self.ewma_flop_cbet_faced > 1e-6 {
            (self.ewma_flop_fold_cbet / self.ewma_flop_cbet_faced).clamp(0.0, 1.0)
        } else {
            0.42
        }
    }

    /** EWMA recent turn/river fold-to-bet frequency. */
    pub fn recent_late_fold_to_bet_ratio(&self) -> f64 {
        if self.ewma_late_faced > 1e-6 {
            (self.ewma_late_fold / self.ewma_late_faced).clamp(0.0, 1.0)
        } else {
            0.38
        }
    }

    /** Bayesian Beta-prior smoothed estimators blended with EWMA recency on larger samples. */
    pub fn smoothed_vpip(&self) -> f64 {
        let life = beta_smooth(
            self.vpip_hands,
            self.total_hands.max(self.vpip_hands),
            0.55,
            8.0,
        );
        if self.total_hands >= 60 {
            blend_recency(life, self.recent_vpip_ratio(), self.ewma_hands, 8.0)
        } else {
            life
        }
    }

    pub fn smoothed_pfr(&self) -> f64 {
        let life = beta_smooth(
            self.pfr_hands,
            self.total_hands.max(self.pfr_hands),
            0.32,
            8.0,
        );
        if self.total_hands >= 60 {
            blend_recency(life, self.recent_pfr_ratio(), self.ewma_hands, 8.0)
        } else {
            life
        }
    }

    pub fn smoothed_fold_ratio(&self) -> f64 {
        let life = beta_smooth(self.fold_count, self.total_actions(), 0.33, 12.0);
        if self.total_hands >= 60 && self.total_actions() >= 60 {
            blend_recency(life, self.recent_fold_ratio(), self.ewma_actions, 10.0)
        } else {
            life
        }
    }

    pub fn smoothed_call_ratio(&self) -> f64 {
        let life = beta_smooth(self.call_count, self.total_actions(), 0.42, 12.0);
        if self.total_hands >= 60 && self.total_actions() >= 60 {
            blend_recency(life, self.recent_call_ratio(), self.ewma_actions, 10.0)
        } else {
            life
        }
    }

    pub fn smoothed_raise_ratio(&self) -> f64 {
        let life = beta_smooth(self.raise_count, self.total_actions(), 0.25, 12.0);
        if self.total_hands >= 60 && self.total_actions() >= 60 {
            blend_recency(life, self.recent_raise_ratio(), self.ewma_actions, 10.0)
        } else {
            life
        }
    }

    pub fn smoothed_flop_fold_to_cbet(&self) -> f64 {
        let life = beta_smooth(self.flop_fold_to_cbet, self.flop_cbet_faced, 0.42, 5.0);
        if self.total_hands >= 60 && self.flop_cbet_faced >= 6 {
            blend_recency(
                life,
                self.recent_flop_fold_to_cbet_ratio(),
                self.ewma_flop_cbet_faced,
                3.0,
            )
        } else {
            life
        }
    }

    pub fn smoothed_turn_fold_to_cbet(&self) -> f64 {
        beta_smooth(self.turn_fold_to_cbet, self.turn_cbet_faced, 0.40, 5.0)
    }

    pub fn smoothed_river_fold_to_bet(&self) -> f64 {
        beta_smooth(self.river_fold_to_bet, self.river_bet_faced, 0.38, 5.0)
    }

    pub fn showdown_bluff_rate(&self) -> f64 {
        ratio_or(self.showdown_bluff_count, self.showdown_hands, 0.20)
    }

    pub fn flop_cbet_freq(&self) -> f64 {
        ratio_or(self.flop_cbet_made, self.flop_cbet_opps, 0.55)
    }

    pub fn turn_barrel_freq(&self) -> f64 {
        ratio_or(self.turn_barrel_made, self.turn_barrel_opps, 0.45)
    }

    pub fn overbet_value_rate(&self) -> f64 {
        ratio_or(
            self.showdown_overbet_value_hands,
            self.showdown_overbet_hands,
            0.50,
        )
    }

    pub fn small_bet_bluff_rate(&self) -> f64 {
        ratio_or(
            self.showdown_small_bet_bluffs,
            self.showdown_small_bet_hands,
            0.25,
        )
    }

    pub fn postflop_raise_rate(&self) -> f64 {
        let post_total = self.postflop_total_actions();
        let post_raises = self.flop_actions[2] + self.turn_actions[2] + self.river_actions[2];
        ratio_or(post_raises, post_total, 0.22)
    }

    pub fn smoothed_postflop_raise_rate(&self) -> f64 {
        let post_total = self.postflop_total_actions();
        let post_raises = self.flop_actions[2] + self.turn_actions[2] + self.river_actions[2];
        beta_smooth(post_raises, post_total, 0.22, 8.0)
    }

    pub fn smoothed_postflop_overbet_ratio(&self) -> f64 {
        beta_smooth(self.postflop_overbets, self.postflop_bets_total, 0.12, 6.0)
    }

    pub fn smoothed_overbet_value_rate(&self) -> f64 {
        beta_smooth(
            self.showdown_overbet_value_hands,
            self.showdown_overbet_hands,
            0.55,
            4.0,
        )
    }

    pub fn smoothed_small_bet_bluff_rate(&self) -> f64 {
        beta_smooth(
            self.showdown_small_bet_bluffs,
            self.showdown_small_bet_hands,
            0.25,
            4.0,
        )
    }

    /** Smooth sample-size-based Restricted Nash Response confidence `p` in `[0.0, 0.65]`. */
    pub fn subgame_rnr_confidence(&self) -> f64 {
        if !self.exploit_enabled {
            return 0.0;
        }
        if self.total_hands < 4 && !self.is_overbet_bluffer() && self.showdown_hands < 2 {
            return 0.0;
        }
        let n_post = self.postflop_total_actions() as f64;
        let n_fold = (self.flop_cbet_faced + self.turn_cbet_faced + self.river_bet_faced) as f64;
        let n_sd = self.showdown_hands as f64;
        let burst = if self.is_overbet_bluffer() { 6.0 } else { 0.0 };
        let eff = n_post * 0.45 + n_fold * 1.1 + n_sd * 2.5 + burst;
        let max_p = crate::cfr::subgame::RNR_MAX_LIVE_P;
        ((eff / (eff + 18.0)) * max_p).clamp(0.0, max_p)
    }

    /** Measured street-level opponent behavioral frequencies with Beta shrinkage for `SubgameSolver` node-locking. */
    pub fn subgame_street_profile(&self) -> Option<crate::cfr::subgame::OppStreetProfile> {
        if !self.exploit_enabled {
            return None;
        }
        let post_total = self.postflop_total_actions();
        let flop_fold_to_cbet =
            (self.flop_cbet_faced >= 2).then(|| self.smoothed_flop_fold_to_cbet());
        let turn_fold_to_barrel =
            (self.turn_cbet_faced >= 2).then(|| self.smoothed_turn_fold_to_cbet());
        let river_fold_to_bet =
            (self.river_bet_faced >= 2).then(|| self.smoothed_river_fold_to_bet());
        let postflop_raise_rate = (post_total >= 4).then(|| self.smoothed_postflop_raise_rate());
        let overbet_freq =
            (self.postflop_bets_total >= 2).then(|| self.smoothed_postflop_overbet_ratio());
        let overbet_value_rate =
            (self.showdown_overbet_hands >= 1).then(|| self.smoothed_overbet_value_rate());
        let small_bet_bluff_rate =
            (self.showdown_small_bet_hands >= 1).then(|| self.smoothed_small_bet_bluff_rate());

        let prof = crate::cfr::subgame::OppStreetProfile {
            flop_fold_to_cbet,
            turn_fold_to_barrel,
            river_fold_to_bet,
            postflop_raise_rate,
            overbet_freq,
            overbet_value_rate,
            small_bet_bluff_rate,
            rnr_confidence: Some(self.subgame_rnr_confidence()),
        };
        if prof.flop_fold_to_cbet.is_some()
            || prof.turn_fold_to_barrel.is_some()
            || prof.river_fold_to_bet.is_some()
            || prof.postflop_raise_rate.is_some()
            || prof.overbet_freq.is_some()
            || prof.overbet_value_rate.is_some()
            || prof.small_bet_bluff_rate.is_some()
        {
            Some(prof)
        } else {
            None
        }
    }

    /** Wilson score interval for statistical significance of frequency bounds.
     * Returns (`lower_bound`, `upper_bound`) at confidence level z (e.g. z=1.96 for 95%). */
    pub fn wilson_confidence(successes: u64, total: u64, z: f64) -> (f64, f64) {
        if total == 0 {
            return (0.0, 1.0);
        }
        let n = total as f64;
        let p_hat = successes as f64 / n;
        let z2 = z * z;
        let denom = 1.0 + z2 / n;
        let center = (p_hat + z2 / (2.0 * n)) / denom;
        let margin = (z / denom)
            * ((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))
                .max(0.0)
                .sqrt();
        ((center - margin).max(0.0), (center + margin).min(1.0))
    }

    /** Classifies opponent playstyle into a discrete archetype with confidence */
    pub fn classify_style(&self) -> (OpponentStyle, f64) {
        if self.total_hands < 3 {
            return (OpponentStyle::Unknown, 0.0);
        }
        let (vpip, pfr, fold, raise) = if self.total_hands >= 60 && self.ewma_hands >= 8.0 {
            (
                self.smoothed_vpip(),
                self.smoothed_pfr(),
                self.smoothed_fold_ratio(),
                self.smoothed_raise_ratio(),
            )
        } else {
            (
                self.vpip_ratio(),
                self.pfr_ratio(),
                self.fold_ratio(),
                self.raise_ratio(),
            )
        };

        let conf = (self.total_hands as f64 / (self.total_hands as f64 + 7.0)).min(0.95);

        if (pfr > 0.50 && raise > 0.42) || (pfr > 0.42 && raise > 0.48) {
            (OpponentStyle::Maniac, conf)
        } else if vpip > 0.60 && pfr < 0.20 && fold < 0.28 {
            (OpponentStyle::CallingStation, conf)
        } else if vpip < 0.22 && fold > 0.45 {
            (OpponentStyle::Rock, conf)
        } else if (0.18..=0.35).contains(&vpip) && (pfr >= 0.14 || raise >= 0.15) {
            (OpponentStyle::Tag, conf)
        } else if (vpip <= 0.35 && fold >= 0.40)
            || (vpip <= 0.40 && pfr < 0.12 && raise < 0.15 && fold >= 0.32)
        {
            (OpponentStyle::Rock, conf * 0.85)
        } else if ((0.35..=0.65).contains(&vpip) && (pfr >= 0.16 || raise >= 0.22))
            || (vpip > 0.65 && (pfr >= 0.25 || raise >= 0.28))
        {
            (OpponentStyle::Lag, conf)
        } else {
            (OpponentStyle::CallingStation, conf * 0.7)
        }
    }
}
