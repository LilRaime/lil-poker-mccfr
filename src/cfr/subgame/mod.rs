/*!
 * Real-Time Subgame Search (Subgame Solving) for Texas Hold'em.
 * Solves depth-limited subgame online at Turn/River nodes during live play.
 */

mod diagnostics;
mod exact_cfr;
mod exact_common;
mod flop;
mod leaf;
pub mod reach;
mod river;
mod root;
mod sampled;
pub mod solver;
mod traversal;
mod turn;

pub use diagnostics::SubgameExploitabilityReport;
pub use reach::{
    CachedStreetReach, NUM_HOLE_COMBOS, OpponentReachDistribution, ReachRequest, combo_index,
};
pub use solver::{OppStreetProfile, SubgameContext, SubgameRequest, SubgameSolver};
