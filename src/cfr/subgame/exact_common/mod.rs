/*!
 * Shared Deterministic Range Clustering, Action-Tree Filtering, and Blocker Math
 * for Exact River, Turn, and Flop Solvers.
 */

mod carryover;
mod clustering;
mod equity_mats;
mod tree;

use super::{
    reach::{CachedStreetCfv, SolvedStreetPosterior},
    solver::OppStreetProfile,
};
use crate::game::config::HOLDEM_NUM_ACTIONS;

pub(super) const PRIOR_REGRET_WEIGHT: f64 = 2.0;

/** Shared configuration for exact River, Turn, and Flop subgame solvers. */
pub(super) struct ExactSolveParams<'a> {
    pub opp_prior_bias: Option<(f64, f64)>,
    pub opp_profile: Option<OppStreetProfile>,
    pub blueprint_root_opt: Option<&'a [f64; HOLDEM_NUM_ACTIONS]>,
    pub effective_max_depth: u8,
    pub effective_iterations: usize,
    pub threads: usize,
    pub safe_gadget: bool,
    pub compute_root_evs: bool,
    pub prior_opp_cfv: Option<&'a CachedStreetCfv>,
    pub icm_bf: f64,
    pub deadline: Option<std::time::Instant>,
}

/** Solved deterministic root distribution, per-action EVs, and optional street posterior. */
pub(super) struct ExactSolveResult {
    pub root_strategy: [f64; HOLDEM_NUM_ACTIONS],
    pub root_legal: [u8; HOLDEM_NUM_ACTIONS],
    pub root_legal_len: usize,
    pub root_action_evs: [f64; HOLDEM_NUM_ACTIONS],
    pub solved_posterior: Option<SolvedStreetPosterior>,
}

pub(super) use carryover::*;
pub(super) use clustering::*;
pub(super) use equity_mats::*;
pub(super) use tree::*;
