/*!
 * Real-Time Subgame Search (Subgame Solving) for Texas Hold'em.
 * Solves depth-limited subgame online at Turn/River nodes during live play.
 */

mod leaf;
pub mod reach;
mod river;
mod root;
pub mod solver;
mod traversal;

pub use reach::{
    CachedStreetReach, NUM_HOLE_COMBOS, OpponentReachDistribution, ReachRequest, combo_index,
};
pub use solver::{
    OppStreetProfile, SubgameContext, SubgameExploitabilityReport, SubgameRequest, SubgameSolver,
};
