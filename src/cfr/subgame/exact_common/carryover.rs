/*! Cross-Street CFV Projection and Solved Street Posterior Assembly */

use super::{
    clustering::RangeBucket,
    tree::{StreetPosteriorWalkCfg, StreetPosteriorWalkCursor},
};
use crate::{
    cfr::subgame::{
        exact_cfr::{ExactTreeArena, MAX_EXACT_BUCKETS, OppCfvEvalCtx},
        reach::{
            CachedStreetCfv, NUM_HOLE_COMBOS, OpponentReachDistribution, SolvedStreetPosterior,
            StreetActionPosterior, combo_index,
        },
    },
    game::holdem::Card,
};

/** Projects cached 1326-combo prior-street opponent CFVs onto clustered dynamic buckets. */
pub(in crate::cfr::subgame) fn project_cfv_to_range_buckets(
    cfv: &CachedStreetCfv,
    opp_buckets: &[RangeBucket],
) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(opp_buckets.len());
    let mut any_valid = false;
    for rb in opp_buckets {
        let mut w_sum = 0.0f64;
        let mut v_sum = 0.0f64;
        for &(combo, w) in &rb.combos {
            if combo[0] == combo[1] || !w.is_finite() || w <= 0.0 {
                continue;
            }
            let v = cfv.cfvs[combo_index(combo[0], combo[1])];
            if v.is_finite() {
                w_sum += w;
                v_sum += w * v;
            }
        }
        if w_sum > 1e-12 {
            out.push(v_sum / w_sum);
            any_valid = true;
        } else {
            out.push(f64::NAN);
        }
    }
    any_valid.then_some(out)
}

/** Spec bundling range metadata needed to finalize a `SolvedStreetPosterior`. */
pub(in crate::cfr::subgame) struct StreetPosteriorSpec<'a> {
    pub round: u8,
    pub my_player: usize,
    pub board: &'a [Card],
    pub root_actions_len: usize,
    pub hero_buckets: &'a [RangeBucket],
    pub opp_buckets: &'a [RangeBucket],
    pub hero_dist: &'a OpponentReachDistribution,
    pub opp_dist: &'a OpponentReachDistribution,
}

/** Per-transition parameters for recording one `StreetActionPosterior` leaf path. */
pub(in crate::cfr::subgame) struct StreetTransitionMeta<'a> {
    pub hero_reach_init: &'a [f64],
    pub o_len: usize,
    pub transition_pot: i32,
    pub stack_size: i32,
}

/** Evaluates conditional opponent CFVs at a street transition node and appends the path posterior. */
pub(in crate::cfr::subgame) fn push_transition_street_posterior(
    walk_cfg: &StreetPosteriorWalkCfg<'_>,
    meta: &StreetTransitionMeta<'_>,
    cursor: &StreetPosteriorWalkCursor<'_>,
    out_paths: &mut Vec<StreetActionPosterior>,
    eval_opp_cfv: impl FnOnce(&[f64], &OppCfvEvalCtx<'_>, &mut [f64; MAX_EXACT_BUCKETS]),
) {
    if cursor.cur_len == 0 {
        return;
    }
    let h_len = meta.hero_reach_init.len();
    let o_len = meta.o_len;
    let mut h_cond = [0.0f64; MAX_EXACT_BUCKETS];
    let mut hero_mass = 0.0f64;
    for h in 0..h_len {
        let w = meta.hero_reach_init[h] * cursor.hero_mults[h];
        h_cond[h] = w;
        hero_mass += w;
    }
    let opp_cfvs = if hero_mass > 1e-12 {
        let inv = 1.0 / hero_mass;
        for w in &mut h_cond[..h_len] {
            *w *= inv;
        }
        let mut buf = [0.0f64; MAX_EXACT_BUCKETS];
        let eval_ctx = OppCfvEvalCtx {
            arena: walk_cfg.arena,
            o_len,
            my_player: walk_cfg.my_player,
            rnr_p: walk_cfg.rnr_p,
        };
        eval_opp_cfv(&h_cond[..h_len], &eval_ctx, &mut buf);
        buf[..o_len].to_vec()
    } else {
        Vec::new()
    };
    let opp_mults: Vec<f64> = cursor
        .opp_free_mults
        .iter()
        .zip(cursor.opp_fix_mults.iter())
        .map(|(&f, &x)| f + x)
        .collect();
    out_paths.push(StreetActionPosterior {
        suffix: cursor.cur_suffix,
        suffix_len: cursor.cur_len as u8,
        hero_mults: cursor.hero_mults.to_vec(),
        opp_mults,
        opp_cfvs,
        transition_pot: meta.transition_pot,
        transition_stack: meta.stack_size,
    });
}

/** Runs a caller-supplied street posterior walker and packages the collected paths into `SolvedStreetPosterior`. */
pub(in crate::cfr::subgame) fn collect_street_posterior_with_walker(
    spec: &StreetPosteriorSpec<'_>,
    arena: &ExactTreeArena,
    rnr_p: f64,
    walk_root: impl FnOnce(
        &StreetPosteriorWalkCfg<'_>,
        &StreetPosteriorWalkCursor<'_>,
        &mut Vec<StreetActionPosterior>,
    ),
) -> Option<SolvedStreetPosterior> {
    let walk_cfg = StreetPosteriorWalkCfg {
        arena,
        my_player: spec.my_player,
        rnr_p,
    };
    let init_hero = vec![1.0f64; spec.hero_buckets.len()];
    let init_opp_free = vec![1.0f64 - rnr_p; spec.opp_buckets.len()];
    let init_opp_fix = vec![rnr_p; spec.opp_buckets.len()];
    let cursor = StreetPosteriorWalkCursor {
        cur_suffix: [0; 4],
        cur_len: 0,
        hero_mults: &init_hero,
        opp_free_mults: &init_opp_free,
        opp_fix_mults: &init_opp_fix,
    };
    let mut paths = Vec::new();
    walk_root(&walk_cfg, &cursor, &mut paths);
    build_street_posterior_from_paths(spec, paths)
}

/** Maps a range's quantile buckets and 1326-combo distribution into fixed cross-street arrays. */
pub(in crate::cfr::subgame) fn build_street_posterior_from_paths(
    spec: &StreetPosteriorSpec<'_>,
    paths: Vec<StreetActionPosterior>,
) -> Option<SolvedStreetPosterior> {
    if paths.is_empty() {
        return None;
    }
    let map_side = |buckets: &[RangeBucket], dist: &OpponentReachDistribution| {
        let mut combo_bucket = Box::new([u16::MAX; NUM_HOLE_COMBOS]);
        for (b_idx, rb) in buckets.iter().enumerate() {
            let b_u16 = b_idx.min(u16::MAX as usize - 1) as u16;
            for &(combo, _) in &rb.combos {
                if combo[0] != combo[1] {
                    combo_bucket[combo_index(combo[0], combo[1])] = b_u16;
                }
            }
        }
        let mut base_weights = Box::new([1e-5f64; NUM_HOLE_COMBOS]);
        let inv = if dist.total_weight > 1e-12 {
            1.0 / dist.total_weight
        } else {
            1.0
        };
        for (&combo, &w) in dist.combos.iter().zip(dist.weights.iter()) {
            if combo[0] != combo[1] {
                base_weights[combo_index(combo[0], combo[1])] = (w * inv).max(1e-6);
            }
        }
        (combo_bucket, base_weights)
    };
    let (hero_combo_bucket, hero_base_weights) = map_side(spec.hero_buckets, spec.hero_dist);
    let (opp_combo_bucket, opp_base_weights) = map_side(spec.opp_buckets, spec.opp_dist);
    let mut board_prefix = [Card::default(); 5];
    let board_len = spec.board.len().min(5);
    board_prefix[..board_len].copy_from_slice(&spec.board[..board_len]);
    Some(SolvedStreetPosterior {
        round: spec.round,
        my_player: spec.my_player,
        board_prefix,
        board_len,
        root_actions_len: spec.root_actions_len,
        hero_combo_bucket,
        opp_combo_bucket,
        hero_base_weights,
        opp_base_weights,
        paths,
    })
}
