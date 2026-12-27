/*! Priority-Ordered Tactical Guards Architecture:
 * - context / helpers: precomputed decision context and zero-cost probability helpers
 * - subgame: Essential safety invariants for Turn/River online subgame solves
 * - Tier 1 (`tier1_preflop`, `tier1_postflop`): Soft value/sizing boosts, button steals, and blocker bluffs
 * - Tier 2 (`tier2_preflop`, `tier2_shove` & `tier2_caps`): Hard preflop discipline, shove defense, raise caps, and pot control
 * - Tier 3 (`station::apply_postflop_barrel_and_pot_commitment_guards`): Terminal barrel folds & pot-commitment rescue
 */
mod context;
mod guard_id;
mod helpers;
mod post_selection;
mod shared_postflop;
mod subgame;
mod tier1_postflop;
mod tier1_preflop;
mod tier2_caps;
mod tier2_preflop;
mod tier2_shove;
pub mod tuning;

use super::tracker::OpponentTracker;
use crate::{
    cfr::abstraction::preflop_strength_tier,
    game::config::{ALL_IN, CALL_CHECK, FOLD, ROUND_TURN},
};
pub(super) use context::{GuardContext, GuardInput};
pub use guard_id::{GuardId, GuardSet, GuardSetIter};
use helpers::shift_action_to;
pub(super) use helpers::{
    action_idx, apply_pot_commit_rescue, drain_action_frac, drain_where_frac, first_action_idx,
    force_action, zero_and_sum,
};
pub(super) use shared_postflop::{
    is_turn_commit_underpair_fold, is_turn_heavy_mid_pair_fold,
    is_turn_paired_or_flush_underpair_fold,
};
pub use tuning::GuardTuning;

impl OpponentTracker {
    pub(super) fn apply_preflop_and_postflop_guards(
        &self,
        probs: &mut [f64],
        input: GuardInput<'_>,
        reasons: &mut GuardSet,
    ) {
        let ctx = GuardContext::new(self, input);

        /* Standalone 6-max / HU preflop CFR solutions bypass HU preflop heuristics and coarse
         * discipline guards; retain only confirmed station value boosts, deep-jam exploit
         * call-offs, pot-commitment rescue, and extreme off-tree jam trash protection. */
        if ctx.is_preflop && (ctx.from_preflop_6max || ctx.from_preflop_hu) {
            if ctx.from_preflop_hu
                && ctx.to_call <= ctx.bb
                && ctx.profile.is_passive_station
                && self.is_guard_enabled(GuardId::PassiveStationBoost)
                && Self::apply_passive_station_boost(probs, &ctx)
            {
                reasons.insert(GuardId::PassiveStationBoost);
            }
            let pf_tier = preflop_strength_tier(ctx.bucket);
            let facing_deep_jam = ctx.to_call >= ctx.bb * 15
                && (ctx.is_allin_call
                    || !ctx.can_raise
                    || ctx.to_call >= ctx.bb * 25
                    || (ctx.my_chips > 0 && ctx.to_call * 2 >= ctx.my_chips));
            if facing_deep_jam && self.is_guard_enabled(GuardId::ShoveDefenseFold) {
                let exploit_shove_call = ctx.preflop_hand.is_aa_or_kk()
                    || (ctx.profile.is_extreme_shove_bot
                        && (pf_tier <= 3 || (pf_tier <= 4 && ctx.to_call <= ctx.bb * 35)))
                    || (ctx.profile.is_known_maniac
                        && (pf_tier <= 2 || (ctx.active_opponents == 1 && pf_tier <= 3)));
                if exploit_shove_call {
                    shift_action_to(probs, ctx.legal_actions, FOLD, &[CALL_CHECK, ALL_IN]);
                }
            }
            let trash_jam_bb = if ctx.from_preflop_6max { 12 } else { 15 };
            let off_tree_deep_jam_fold = facing_deep_jam
                && ctx.to_call >= ctx.bb * 28
                && ctx.pot_odds >= 0.34
                && !ctx.profile.is_extreme_shove_bot
                && !ctx.profile.is_known_maniac
                && pf_tier >= 4;
            if ((ctx.to_call >= ctx.bb * trash_jam_bb && pf_tier >= 7) || off_tree_deep_jam_fold)
                && !ctx.allow_pot_commit_rescue
                && self.is_guard_enabled(GuardId::ShoveDefenseFold)
                && force_action(probs, ctx.legal_actions, FOLD)
            {
                reasons.insert(GuardId::ShoveDefenseFold);
            }
            apply_pot_commit_rescue(
                self,
                probs,
                &ctx,
                reasons,
                GuardId::PotCommitTerminal,
                false,
            );
            return;
        }

        /* Priority Tier 1: Soft Value / Sizing Shifts & Situational Exploits */
        self.apply_tier1_soft_boosts(probs, &ctx, reasons);

        /* Turn/River SubgameSolver solutions keep essential safety invariants while preserving GTO equilibrium */
        if ctx.from_subgame && ctx.round >= ROUND_TURN {
            self.apply_subgame_postflop_guards(probs, &ctx, reasons);
            return;
        }

        /* Priority Tier 2A: Preflop Discipline & All-In / Heavy-Bet Shove Defense */
        self.apply_tier2_preflop_and_shove_defense(probs, &ctx, reasons);

        /* Priority Tier 2B: Postflop Hard Raise Caps, Draw Odds & Pot Control */
        self.apply_tier2_postflop_caps_and_pot_control(probs, &ctx, reasons);

        /* Multi-Way Table Adaptation (3 to 6 players active) — runs BEFORE Tier 3 so terminal
         * pot-commitment rescues cannot be overwritten by multi-way folds */
        if ctx.active_opponents >= 2
            && self.is_guard_enabled(GuardId::MultiwayAdapt)
            && Self::apply_multiway_adaptation(probs, &ctx)
        {
            reasons.insert(GuardId::MultiwayAdapt);
        }

        /* Priority Tier 3: Terminal Barrel Defense & Unconditional Pot-Commitment */
        self.apply_postflop_barrel_and_pot_commitment_guards(probs, &ctx, reasons);
    }
}
