/*!
 * Real-Time Subgame Search (Subgame Solving) for Texas Hold'em.
 * Solves depth-limited subgame online at Turn/River nodes during live play.
 */

mod diagnostics;
mod exact_cfr;
mod exact_combo;
mod exact_common;
mod flop;
mod leaf;
pub mod leaf_net;
mod leaf_net_weights;
mod leaf_training;
pub mod multiway;
mod multiway_cfr;
pub mod reach;
mod river;
mod rnr;
mod root;
mod sampled;
pub mod solver;
mod traversal;
mod turn;

pub use diagnostics::SubgameExploitabilityReport;
pub use leaf_net::{
    LEAF_NET_H1, LEAF_NET_H2, LEAF_NET_IN, LeafFeatureInputs, LeafTrainConfig, LeafTrainMetrics,
    LeafTrainingSample, LeafValueNet, format_weights_rust_module, train_leaf_net,
};
pub use leaf_training::generate_leaf_training_dataset;
pub use multiway::{MultiwayEquityRequest, MultiwayEvalResult, solve_multiway_postflop};
pub use reach::{
    CachedStreetCfv, CachedStreetReach, NUM_HOLE_COMBOS, OpponentReachDistribution, ReachRequest,
    combo_index,
};
pub(crate) use rnr::RNR_MAX_LIVE_P;
pub use solver::{OppStreetProfile, SubgameContext, SubgameRequest, SubgameSolver};
