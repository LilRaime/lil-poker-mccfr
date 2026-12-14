use super::ReachContext;
use crate::{
    cfr::{
        StrategySource,
        abstraction::{
            FNV_OFFSET_BASIS, FastBoardSummary, HistoryActions, action_to_char,
            action_to_char_coarse, compact_board_texture_char, compact_turn_texture_char,
            detect_draws, fnv1a_combine, mix_stack_prefix_hash, mix_texture_hash,
            postflop_equity_bucket_with_summary, postflop_extended_bucket_from_base_with_summary,
            stack_depth_candidates,
        },
    },
    game::{
        config::{
            ALL_IN, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_EXTENDED_EQUITY_BUCKETS,
            RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET, RAISE_POT, ROUND_FLOP, ROUND_RIVER,
            ROUND_TURN,
        },
        holdem::{Card, Rank, evaluate_7cards},
    },
};
use std::fmt::Write;

const PREFLOP_RAISE_CALL_SEQ: [u8; 2] = [RAISE_MIN, CALL_CHECK];
const PREFLOP_LIMP_CHECK_SEQ: [u8; 2] = [CALL_CHECK, CALL_CHECK];

/** Precomputed relative postflop blueprint likelihoods (`0..=111`) for one street. */
pub(super) struct StreetBpLikelihood {
    weights: [Option<f64>; NUM_EXTENDED_EQUITY_BUCKETS],
}

impl StreetBpLikelihood {
    #[inline(always)]
    fn lookup(&self, b_ext: usize, b_base: usize) -> Option<f64> {
        self.weights
            .get(b_ext)
            .copied()
            .flatten()
            .or_else(|| self.weights.get(b_base).copied().flatten())
    }
}

#[inline(always)]
fn effective_category_from_score(
    cand: [Card; 2],
    street_board: &[Card],
    score: u64,
    board_paired: bool,
) -> u64 {
    let cand_hits = cand[0].rank == cand[1].rank
        || street_board
            .iter()
            .any(|b| b.rank == cand[0].rank || b.rank == cand[1].rank);
    if board_paired && !cand_hits {
        0
    } else {
        score >> 32
    }
}

#[inline(always)]
fn hash_coarse_street_prefix(mut h: u64, tag: u8, actions: &[u8]) -> u64 {
    if !actions.is_empty() {
        h = fnv1a_combine(h, tag);
        for &a in actions {
            h = fnv1a_combine(h, action_to_char_coarse(a) as u8);
        }
        h = fnv1a_combine(h, b'|');
    }
    h
}

#[inline]
fn build_rich_prefix_hash(street: u8, pf_acts: &[u8], flop_acts: &[u8]) -> u64 {
    if street >= ROUND_RIVER {
        return FNV_OFFSET_BASIS;
    }
    let mut h = hash_coarse_street_prefix(FNV_OFFSET_BASIS, b'P', pf_acts);
    if street >= ROUND_TURN {
        h = hash_coarse_street_prefix(h, b'F', flop_acts);
    }
    h
}

struct PostflopKeySpec<'a> {
    prefix_hash: u64,
    pf_acts: &'a [u8],
    flop_acts: &'a [u8],
    street: u8,
    bucket: u8,
    tex_opt: Option<char>,
    stack_prefix: &'a str,
    street_prefix: &'a [u8],
}

#[inline(always)]
fn hash_postflop_bucket_key(spec: &PostflopKeySpec<'_>) -> u64 {
    let mut h = fnv1a_combine(spec.prefix_hash, spec.street);
    h = fnv1a_combine(h, b':');
    h = fnv1a_combine(h, spec.bucket);
    h = fnv1a_combine(h, b'/');
    for &a in spec.street_prefix {
        h = fnv1a_combine(h, a);
    }
    if let Some(tc) = spec.tex_opt {
        h = mix_texture_hash(h, tc);
    }
    mix_stack_prefix_hash(h, spec.stack_prefix)
}

#[inline]
fn format_postflop_bucket_key(out: &mut String, spec: &PostflopKeySpec<'_>) {
    out.clear();
    if !spec.stack_prefix.is_empty() {
        out.push_str(spec.stack_prefix);
    }
    if spec.street < ROUND_RIVER {
        if !spec.pf_acts.is_empty() {
            out.push_str("P:");
            for &a in spec.pf_acts {
                out.push(action_to_char_coarse(a));
            }
            out.push('|');
        }
        if spec.street >= ROUND_TURN && !spec.flop_acts.is_empty() {
            out.push_str("F:");
            for &a in spec.flop_acts {
                out.push(action_to_char_coarse(a));
            }
            out.push('|');
        }
    }
    let head = match spec.street {
        ROUND_FLOP => "F:B",
        ROUND_TURN => "T:B",
        ROUND_RIVER => "R:B",
        _ => "X:B",
    };
    out.push_str(head);
    if spec.bucket < 10 {
        out.push('0');
    }
    let _ = write!(out, "{}", spec.bucket);
    if let Some(tc) = spec.tex_opt {
        out.push(tc);
    }
    out.push('/');
    for &a in spec.street_prefix {
        out.push(action_to_char(a));
    }
}

#[inline]
fn valid_nonempty_probs(
    probs_opt: Option<[f64; HOLDEM_NUM_ACTIONS]>,
) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
    let probs = probs_opt?;
    let sum: f64 = probs.iter().sum();
    (sum > 1e-6).then_some(probs)
}

#[inline]
fn probe_single_key<S: StrategySource + ?Sized>(
    src: &S,
    hash_mode: bool,
    spec: &PostflopKeySpec<'_>,
    key_buf: &mut String,
) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
    if hash_mode {
        valid_nonempty_probs(src.lookup_hash(hash_postflop_bucket_key(spec)))
    } else {
        format_postflop_bucket_key(key_buf, spec);
        valid_nonempty_probs(src.lookup_key(key_buf))
    }
}

struct StreetKeyQuery<'a> {
    street: u8,
    bucket: u8,
    pf_acts: &'a [u8],
    flop_acts: &'a [u8],
    rich_prefix_hash: u64,
    rc_prefix_hash: u64,
    cc_or_rc_rc_prefix_hash: u64,
    street_prefix: &'a [u8],
    tex_opt: Option<char>,
    stack_cands: &'a [&'a str],
    hash_mode: bool,
}

fn lookup_street_bucket_probs<S: StrategySource + ?Sized>(
    src: &S,
    q: &StreetKeyQuery<'_>,
    key_buf: &mut String,
) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
    let make_spec = |prefix_hash, pf_acts, flop_acts, tex_opt, stack_prefix| PostflopKeySpec {
        prefix_hash,
        pf_acts,
        flop_acts,
        street: q.street,
        bucket: q.bucket,
        tex_opt,
        stack_prefix,
        street_prefix: q.street_prefix,
    };

    if q.street >= ROUND_RIVER {
        for &stack_pref in q.stack_cands {
            let spec = make_spec(FNV_OFFSET_BASIS, &[], &[], None, stack_pref);
            if let Some(p) = probe_single_key(src, q.hash_mode, &spec, key_buf) {
                return Some(p);
            }
        }
        return None;
    }

    let has_rich = !q.pf_acts.is_empty() || (q.street >= ROUND_TURN && !q.flop_acts.is_empty());
    if has_rich {
        for &stack_pref in q.stack_cands {
            let spec = make_spec(
                q.rich_prefix_hash,
                q.pf_acts,
                q.flop_acts,
                q.tex_opt,
                stack_pref,
            );
            if let Some(p) = probe_single_key(src, q.hash_mode, &spec, key_buf) {
                return Some(p);
            }
        }
        if q.tex_opt.is_some() {
            let spec = make_spec(q.rich_prefix_hash, q.pf_acts, q.flop_acts, None, "");
            if let Some(p) = probe_single_key(src, q.hash_mode, &spec, key_buf) {
                return Some(p);
            }
        }
    }

    if q.street == ROUND_FLOP {
        if q.pf_acts != PREFLOP_RAISE_CALL_SEQ {
            let spec = make_spec(
                q.rc_prefix_hash,
                &PREFLOP_RAISE_CALL_SEQ,
                &[],
                q.tex_opt,
                "",
            );
            if let Some(p) = probe_single_key(src, q.hash_mode, &spec, key_buf) {
                return Some(p);
            }
        }
        if q.pf_acts != PREFLOP_LIMP_CHECK_SEQ {
            let spec = make_spec(
                q.cc_or_rc_rc_prefix_hash,
                &PREFLOP_LIMP_CHECK_SEQ,
                &[],
                q.tex_opt,
                "",
            );
            if let Some(p) = probe_single_key(src, q.hash_mode, &spec, key_buf) {
                return Some(p);
            }
        }
    } else if q.street == ROUND_TURN {
        if q.pf_acts != PREFLOP_RAISE_CALL_SEQ || q.flop_acts != PREFLOP_LIMP_CHECK_SEQ {
            let spec = make_spec(
                q.rc_prefix_hash,
                &PREFLOP_RAISE_CALL_SEQ,
                &PREFLOP_LIMP_CHECK_SEQ,
                q.tex_opt,
                "",
            );
            if let Some(p) = probe_single_key(src, q.hash_mode, &spec, key_buf) {
                return Some(p);
            }
        }
        if q.pf_acts != PREFLOP_RAISE_CALL_SEQ || q.flop_acts != PREFLOP_RAISE_CALL_SEQ {
            let spec = make_spec(
                q.cc_or_rc_rc_prefix_hash,
                &PREFLOP_RAISE_CALL_SEQ,
                &PREFLOP_RAISE_CALL_SEQ,
                q.tex_opt,
                "",
            );
            if let Some(p) = probe_single_key(src, q.hash_mode, &spec, key_buf) {
                return Some(p);
            }
        }
    }

    let compact_tex = make_spec(FNV_OFFSET_BASIS, &[], &[], q.tex_opt, "");
    if let Some(p) = probe_single_key(src, q.hash_mode, &compact_tex, key_buf) {
        return Some(p);
    }
    if q.tex_opt.is_some() {
        let compact_plain = make_spec(FNV_OFFSET_BASIS, &[], &[], None, "");
        return probe_single_key(src, q.hash_mode, &compact_plain, key_buf);
    }
    None
}

#[inline]
fn action_likelihood_from_probs(probs: &[f64; HOLDEM_NUM_ACTIONS], act: u8) -> f64 {
    if act == CALL_CHECK {
        return probs[CALL_CHECK as usize].clamp(0.0, 1.0);
    }
    if act >= RAISE_MIN && (act as usize) < HOLDEM_NUM_ACTIONS {
        let idx = act as usize;
        let p_exact = probs[idx];
        let mut p_adj = 0.0f64;
        if act > RAISE_MIN {
            p_adj += probs[idx - 1];
        }
        if act < ALL_IN {
            p_adj += probs[idx + 1];
        }
        let p_any_raise: f64 = probs[RAISE_MIN as usize..HOLDEM_NUM_ACTIONS].iter().sum();
        return (0.55 * p_exact + 0.30 * (p_exact + p_adj).min(1.0) + 0.15 * p_any_raise)
            .clamp(0.0, 1.0);
    }
    0.5
}

/** Precomputes a relative blueprint action-likelihood table over all 112 buckets for one street. */
pub(super) fn precompute_street_bp_table<H: HistoryActions + ?Sized, S: StrategySource + ?Sized>(
    strategy_source: Option<&S>,
    street: u8,
    board: &[Card],
    history: &H,
    target_actions: &[(usize, u8)],
    eff_stack_bb: Option<i32>,
) -> Option<StreetBpLikelihood> {
    let src = strategy_source?;
    if src.is_empty() || target_actions.is_empty() {
        return None;
    }
    let min_board = match street {
        ROUND_FLOP => 3,
        ROUND_TURN => 4,
        ROUND_RIVER => 5,
        _ => return None,
    };
    if board.len() < min_board {
        return None;
    }
    if !target_actions.iter().any(|&(_, act)| act != FOLD) {
        return None;
    }

    let street_acts = history.actions_in_round((street - 1) as usize);
    let pf_acts = history.actions_in_round(0);
    let flop_acts = history.actions_in_round(1);
    let tex_opt = if street == ROUND_FLOP {
        Some(compact_board_texture_char(&board[..3]))
    } else if street == ROUND_TURN {
        Some(compact_turn_texture_char(&board[..4]))
    } else {
        None
    };
    let stack_cands = eff_stack_bb.map_or(&[""][..], stack_depth_candidates);
    let hash_mode = src.prefers_hash_lookup();
    let rich_prefix_hash = build_rich_prefix_hash(street, pf_acts, flop_acts);
    let (rc_prefix_hash, cc_or_rc_rc_prefix_hash) = if street == ROUND_FLOP {
        (
            build_rich_prefix_hash(ROUND_FLOP, &PREFLOP_RAISE_CALL_SEQ, &[]),
            build_rich_prefix_hash(ROUND_FLOP, &PREFLOP_LIMP_CHECK_SEQ, &[]),
        )
    } else if street == ROUND_TURN {
        (
            build_rich_prefix_hash(ROUND_TURN, &PREFLOP_RAISE_CALL_SEQ, &PREFLOP_LIMP_CHECK_SEQ),
            build_rich_prefix_hash(ROUND_TURN, &PREFLOP_RAISE_CALL_SEQ, &PREFLOP_RAISE_CALL_SEQ),
        )
    } else {
        (FNV_OFFSET_BASIS, FNV_OFFSET_BASIS)
    };

    let mut key_buf = if hash_mode {
        String::new()
    } else {
        String::with_capacity(48)
    };
    let mut raw = [1.0f64; NUM_EXTENDED_EQUITY_BUCKETS];
    let mut any_matched = [false; NUM_EXTENDED_EQUITY_BUCKETS];

    for &(act_idx, act) in target_actions {
        if act == FOLD || act_idx > street_acts.len() {
            continue;
        }
        let street_prefix = &street_acts[..act_idx];
        for b in 0..NUM_EXTENDED_EQUITY_BUCKETS {
            let query = StreetKeyQuery {
                street,
                bucket: b as u8,
                pf_acts,
                flop_acts,
                rich_prefix_hash,
                rc_prefix_hash,
                cc_or_rc_rc_prefix_hash,
                street_prefix,
                tex_opt,
                stack_cands,
                hash_mode,
            };
            if let Some(probs) = lookup_street_bucket_probs(src, &query, &mut key_buf) {
                raw[b] *= action_likelihood_from_probs(&probs, act);
                any_matched[b] = true;
            }
        }
    }

    let mut matched_count = 0usize;
    let mut max_bp = 0.0f64;
    for b in 0..NUM_EXTENDED_EQUITY_BUCKETS {
        if any_matched[b] {
            matched_count += 1;
            if raw[b] > max_bp {
                max_bp = raw[b];
            }
        }
    }
    if matched_count < 2 || max_bp <= 1e-4 {
        return None;
    }

    let mut weights = [None; NUM_EXTENDED_EQUITY_BUCKETS];
    let inv_max = 1.0 / max_bp;
    for b in 0..NUM_EXTENDED_EQUITY_BUCKETS {
        if any_matched[b] {
            weights[b] = Some((raw[b] * inv_max).clamp(0.03, 1.0));
        }
    }
    Some(StreetBpLikelihood { weights })
}

#[inline]
fn scaled_pair_raise_weight(base: f64, sizing: u8, bluff_mult: f64) -> f64 {
    if bluff_mult > 1.2 && sizing >= RAISE_HALF_POT {
        (base * bluff_mult.sqrt().clamp(1.0, 1.8)).min(0.85)
    } else {
        base
    }
}

#[inline]
fn scaled_air_raise_weight(base: f64, sizing: u8, ctx: &ReachContext) -> f64 {
    let sizing_mult = if sizing >= RAISE_HALF_POT {
        match ctx.overbet_value_rate {
            Some(vr) if vr >= 0.75 => 0.35,
            Some(vr) if vr <= 0.35 => 1.55,
            _ => 1.0,
        }
    } else if ctx.small_bet_bluff_rate.is_some_and(|br| br >= 0.45) {
        1.55
    } else {
        1.0
    };
    (base * ctx.bluff_mult * sizing_mult).min(0.55)
}

#[inline]
fn scaled_value_raise_weight(sizing: u8, ctx: &ReachContext) -> f64 {
    if sizing >= RAISE_HALF_POT && ctx.overbet_value_rate.is_some_and(|vr| vr >= 0.75) {
        1.20
    } else {
        1.0
    }
}

#[inline]
fn apply_active_bet_ratio_refinement(
    weight: f64,
    cat: u64,
    discrete_sizing: u8,
    is_active_street: bool,
    ctx: &ReachContext,
) -> f64 {
    let Some(ratio) = ctx.facing_bet_pot_ratio else {
        return weight;
    };
    if !is_active_street {
        return weight;
    }
    if ratio >= 1.45 {
        if cat >= 2 {
            (weight * 1.12).min(1.35)
        } else if cat == 1 && discrete_sizing != ALL_IN {
            weight * 0.72
        } else {
            weight
        }
    } else if ratio <= 0.35 && cat == 1 {
        (weight * 1.15).min(0.95)
    } else {
        weight
    }
}

struct StreetBlendCfg<'a> {
    cand: [Card; 2],
    street_board: &'a [Card],
    score: u64,
    summary: FastBoardSummary,
    is_pure_air: bool,
    opp_raised_street: bool,
    ctx: &'a ReachContext,
}

#[inline]
fn blend_bp_likelihood(
    heur_w: f64,
    bp_table: Option<&StreetBpLikelihood>,
    cfg: &StreetBlendCfg<'_>,
) -> f64 {
    let Some(bp) = bp_table else {
        return heur_w;
    };
    let b_base =
        postflop_equity_bucket_with_summary(cfg.cand, cfg.street_board, cfg.score, cfg.summary);
    let b_ext = postflop_extended_bucket_from_base_with_summary(
        b_base,
        cfg.cand,
        cfg.street_board,
        cfg.score,
        cfg.summary,
    );
    let Some(mut bp_w) = bp.lookup(b_ext, b_base) else {
        return heur_w;
    };
    if cfg.opp_raised_street && cfg.is_pure_air && (cfg.ctx.bluff_mult - 1.0).abs() > 0.05 {
        bp_w = (bp_w * cfg.ctx.bluff_mult.sqrt().clamp(0.55, 2.0)).clamp(0.02, 1.0);
    }
    let has_strong_read_deviation = (cfg.ctx.bluff_mult - 1.0).abs() > 0.50
        || cfg.ctx.overbet_value_rate.is_some()
        || cfg.ctx.small_bet_bluff_rate.is_some();
    let bp_alpha = if has_strong_read_deviation {
        0.45
    } else {
        0.65
    };
    (bp_alpha * bp_w + (1.0 - bp_alpha) * heur_w).max(0.02)
}

/** 2. Flop Bayesian Likelihood Update (active on Flop once opponent acts, and on Turn/River) */
pub(super) fn flop_likelihood(
    cand: [Card; 2],
    board: &[Card],
    round: u8,
    ctx: &ReachContext,
    bp_table: Option<&StreetBpLikelihood>,
    flop_summary: FastBoardSummary,
) -> f64 {
    if board.len() < 3 || (round < ROUND_TURN && !ctx.has_flop_actions) {
        return 1.0;
    }
    let flop_board = &board[..3];
    let score = evaluate_7cards(&cand, flop_board);
    let f_cat = effective_category_from_score(cand, flop_board, score, ctx.flop_board_paired);
    let (fd, sd) = detect_draws(&cand, flop_board);

    let heur_w = if ctx.opp_raised_flop {
        /* Bet-size aware Flop likelihood: larger sizing polarizes range toward 2P+ and combo draws */
        let w = if f_cat >= 2 {
            scaled_value_raise_weight(ctx.max_opp_raise_flop, ctx) /* Two pair+ */
        } else if f_cat == 1 {
            let base = match ctx.max_opp_raise_flop {
                ALL_IN => 0.25,
                RAISE_POT | RAISE_OVERBET => 0.38,
                RAISE_HALF_POT => 0.55,
                _ => 0.85,
            };
            scaled_pair_raise_weight(base, ctx.max_opp_raise_flop, ctx.bluff_mult)
        } else if fd && sd {
            0.95 /* Combo draw */
        } else if fd || sd {
            match ctx.max_opp_raise_flop {
                ALL_IN => 0.40,
                RAISE_POT | RAISE_OVERBET => 0.52,
                RAISE_HALF_POT => 0.65,
                _ => 0.75,
            }
        } else {
            let base = match ctx.max_opp_raise_flop {
                ALL_IN => 0.03,
                RAISE_POT | RAISE_OVERBET => 0.045,
                RAISE_HALF_POT => 0.06,
                _ => 0.08,
            };
            scaled_air_raise_weight(base, ctx.max_opp_raise_flop, ctx)
        };
        apply_active_bet_ratio_refinement(
            w,
            f_cat,
            ctx.max_opp_raise_flop,
            round == ROUND_FLOP,
            ctx,
        )
    } else if ctx.opp_called_flop {
        /* Opponent check-called on flop: mostly draws, middle pairs, floaters */
        if f_cat >= 3 {
            0.45 /* Sets/Straights/Flushes slowplaying */
        } else if f_cat >= 1 {
            0.95 /* One pair */
        } else if fd || sd {
            0.85 /* Flush/straight draws calling */
        } else {
            0.15 /* Floater air */
        }
    } else if f_cat >= 2 {
        0.30 /* Less likely to check monster */
    } else if f_cat == 1 {
        0.80 /* Marginal made hand */
    } else {
        0.70 /* Air checking */
    };

    blend_bp_likelihood(
        heur_w,
        bp_table,
        &StreetBlendCfg {
            cand,
            street_board: flop_board,
            score,
            summary: flop_summary,
            is_pure_air: f_cat == 0 && !fd && !sd,
            opp_raised_street: ctx.opp_raised_flop,
            ctx,
        },
    )
}

/** 3. Turn Bayesian Likelihood Update (active on Turn once opponent acts, and on River) */
pub(super) fn turn_likelihood(
    cand: [Card; 2],
    board: &[Card],
    round: u8,
    ctx: &ReachContext,
    bp_table: Option<&StreetBpLikelihood>,
    turn_summary: FastBoardSummary,
) -> f64 {
    if board.len() < 4 || (round < ROUND_RIVER && !ctx.has_turn_actions) {
        return 1.0;
    }
    let turn_board = &board[..4];
    let score = evaluate_7cards(&cand, turn_board);
    let t_cat = effective_category_from_score(cand, turn_board, score, ctx.turn_board_paired);
    let (fd, sd) = detect_draws(&cand, turn_board);

    let heur_w = if ctx.opp_raised_turn {
        /* Bet-size aware Turn barrel likelihood */
        let w = if t_cat >= 2 {
            scaled_value_raise_weight(ctx.max_opp_raise_turn, ctx)
        } else if t_cat == 1 {
            let base = match ctx.max_opp_raise_turn {
                ALL_IN => 0.15,
                RAISE_POT | RAISE_OVERBET => 0.28,
                RAISE_HALF_POT => 0.45,
                _ => 0.70,
            };
            scaled_pair_raise_weight(base, ctx.max_opp_raise_turn, ctx.bluff_mult)
        } else if fd || sd {
            match ctx.max_opp_raise_turn {
                ALL_IN => 0.30,
                RAISE_POT | RAISE_OVERBET => 0.42,
                RAISE_HALF_POT => 0.55,
                _ => 0.65,
            }
        } else {
            let base = match ctx.max_opp_raise_turn {
                ALL_IN => 0.02,
                RAISE_POT | RAISE_OVERBET => 0.03,
                RAISE_HALF_POT => 0.04,
                _ => 0.05,
            };
            scaled_air_raise_weight(base, ctx.max_opp_raise_turn, ctx)
        };
        apply_active_bet_ratio_refinement(
            w,
            t_cat,
            ctx.max_opp_raise_turn,
            round == ROUND_TURN,
            ctx,
        )
    } else if ctx.opp_called_turn {
        if t_cat >= 2 {
            if ctx.monotone_suit.is_some() && t_cat >= 5 {
                1.15 /* Made flush on 3-flush turn often flat-calls in position to trap! */
            } else {
                0.80
            }
        } else if t_cat == 1 {
            0.95
        } else if fd || sd {
            0.75
        } else {
            0.08
        }
    } else if t_cat >= 2 {
        0.25
    } else {
        0.75
    };

    blend_bp_likelihood(
        heur_w,
        bp_table,
        &StreetBlendCfg {
            cand,
            street_board: turn_board,
            score,
            summary: turn_summary,
            is_pure_air: t_cat == 0 && !fd && !sd,
            opp_raised_street: ctx.opp_raised_turn,
            ctx,
        },
    )
}

/** 3b. River Bayesian Likelihood Update (active when facing a River bet/raise, or checking line with blueprint) */
pub(super) fn river_likelihood(
    cand: [Card; 2],
    board: &[Card],
    round: u8,
    ctx: &ReachContext,
    bp_table: Option<&StreetBpLikelihood>,
    river_summary: FastBoardSummary,
) -> f64 {
    if round < ROUND_RIVER || board.len() < 5 {
        return 1.0;
    }
    if !ctx.opp_raised_river && (!ctx.has_river_actions || bp_table.is_none()) {
        return 1.0;
    }
    let river_board = &board[..5];
    let score = evaluate_7cards(&cand, river_board);
    let r_cat = effective_category_from_score(cand, river_board, score, ctx.river_board_paired);

    let heur_w = if ctx.opp_raised_river {
        let w = if r_cat >= 2 {
            scaled_value_raise_weight(ctx.max_opp_raise_river, ctx)
        } else if r_cat == 1 {
            let base = match ctx.max_opp_raise_river {
                ALL_IN => 0.12,
                RAISE_POT | RAISE_OVERBET => 0.20,
                RAISE_HALF_POT => 0.30,
                _ => 0.60,
            };
            scaled_pair_raise_weight(base, ctx.max_opp_raise_river, ctx.bluff_mult)
        } else {
            let base = match ctx.max_opp_raise_river {
                ALL_IN => 0.03,
                RAISE_POT | RAISE_OVERBET => 0.045,
                RAISE_HALF_POT => 0.06,
                _ => 0.08,
            };
            scaled_air_raise_weight(base, ctx.max_opp_raise_river, ctx)
        };
        apply_active_bet_ratio_refinement(w, r_cat, ctx.max_opp_raise_river, true, ctx)
    } else if r_cat >= 2 {
        0.45
    } else {
        0.85
    };

    blend_bp_likelihood(
        heur_w,
        bp_table,
        &StreetBlendCfg {
            cand,
            street_board: river_board,
            score,
            summary: river_summary,
            is_pure_air: r_cat == 0,
            opp_raised_street: ctx.opp_raised_river,
            ctx,
        },
    )
}

/** 4. Monotone Texture Blocker Adjustment */
pub(super) fn monotone_texture_multiplier(cand: [Card; 2], ctx: &ReachContext) -> f64 {
    let Some(mono_suit) = ctx.monotone_suit else {
        return 1.0;
    };
    let c0_mono = cand[0].suit == mono_suit;
    let c1_mono = cand[1].suit == mono_suit;
    let opp_aggressive = ctx.opp_raised_flop || ctx.opp_raised_turn || ctx.opp_raised_river;

    if opp_aggressive {
        if c0_mono && c1_mono {
            1.45 /* Made flush raising */
        } else if c0_mono || c1_mono {
            let mono_card = if c0_mono { cand[0] } else { cand[1] };
            if mono_card.rank == Rank::Ace {
                1.35 /* Nut flush draw / blocker */
            } else if mono_card.rank == Rank::King {
                1.20 /* 2nd nut flush draw */
            } else {
                1.05
            }
        } else {
            /* No flush card and aggressive on monotone board: less likely unless set */
            0.70
        }
    } else if ctx.opp_called_flop || ctx.opp_called_turn {
        if c0_mono || c1_mono {
            1.25 /* Calling with flush draw */
        } else {
            0.80 /* Calling without flush draw */
        }
    } else {
        1.00
    }
}

#[cfg(test)]
mod tests {
    use super::{
        PostflopKeySpec, build_rich_prefix_hash, format_postflop_bucket_key,
        hash_postflop_bucket_key,
    };
    use crate::{
        cfr::abstraction::hash_from_infoset_key_str,
        game::config::{
            CALL_CHECK, RAISE_HALF_POT, RAISE_MIN, RAISE_POT, ROUND_FLOP, ROUND_RIVER, ROUND_TURN,
        },
    };

    #[test]
    fn test_fast_postflop_reach_hash_matches_key_parser() {
        let pf = [RAISE_MIN, CALL_CHECK];
        let flop = [CALL_CHECK, RAISE_HALF_POT, CALL_CHECK];
        let mut buf = String::new();

        let flop_spec = PostflopKeySpec {
            prefix_hash: build_rich_prefix_hash(ROUND_FLOP, &pf, &flop),
            pf_acts: &pf,
            flop_acts: &[],
            street: ROUND_FLOP,
            bucket: 45,
            tex_opt: Some('w'),
            stack_prefix: "S45|",
            street_prefix: &[CALL_CHECK, RAISE_HALF_POT],
        };
        format_postflop_bucket_key(&mut buf, &flop_spec);
        assert_eq!(buf, "S45|P:rc|F:B45w/ch");
        assert_eq!(
            hash_postflop_bucket_key(&flop_spec),
            hash_from_infoset_key_str(&buf)
        );

        let turn_spec = PostflopKeySpec {
            prefix_hash: build_rich_prefix_hash(ROUND_TURN, &pf, &flop),
            pf_acts: &pf,
            flop_acts: &flop,
            street: ROUND_TURN,
            bucket: 9,
            tex_opt: Some('x'),
            stack_prefix: "S25|",
            street_prefix: &[RAISE_POT],
        };
        format_postflop_bucket_key(&mut buf, &turn_spec);
        assert_eq!(buf, "S25|P:rc|F:crc|T:B09x/p");
        assert_eq!(
            hash_postflop_bucket_key(&turn_spec),
            hash_from_infoset_key_str(&buf)
        );

        let river_spec = PostflopKeySpec {
            prefix_hash: build_rich_prefix_hash(ROUND_RIVER, &pf, &flop),
            pf_acts: &[],
            flop_acts: &[],
            street: ROUND_RIVER,
            bucket: 88,
            tex_opt: None,
            stack_prefix: "S15|",
            street_prefix: &[CALL_CHECK, RAISE_POT],
        };
        format_postflop_bucket_key(&mut buf, &river_spec);
        assert_eq!(buf, "S15|R:B88/cp");
        assert_eq!(
            hash_postflop_bucket_key(&river_spec),
            hash_from_infoset_key_str(&buf)
        );
    }
}
