/*! Zero-Allocation Blueprint Key Hashing and Postflop Likelihood Table Probing */

use std::fmt::Write;

use crate::{
    cfr::{
        StrategySource,
        abstraction::{
            FNV_OFFSET_BASIS, HistoryActions, action_to_char, action_to_char_coarse,
            compact_board_texture_char, compact_turn_texture_char, fnv1a_combine,
            mix_stack_prefix_hash, mix_texture_hash, stack_depth_candidates,
        },
    },
    game::{
        config::{
            ALL_IN, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_EMD_BUCKETS,
            NUM_EXTENDED_EQUITY_BUCKETS, RAISE_MIN, ROUND_FLOP, ROUND_RIVER, ROUND_TURN,
        },
        holdem::Card,
    },
};

const PREFLOP_RAISE_CALL_SEQ: [u8; 2] = [RAISE_MIN, CALL_CHECK];
const PREFLOP_LIMP_CHECK_SEQ: [u8; 2] = [CALL_CHECK, CALL_CHECK];

/** Precomputed relative postflop blueprint likelihoods (`0..=111` rule-based or `0..=199` K-Means + EMD) for one street. */
pub(super) struct StreetBpLikelihood {
    weights: Vec<Option<f64>>,
    emd: bool,
}

impl StreetBpLikelihood {
    #[inline(always)]
    pub(super) fn is_emd(&self) -> bool {
        self.emd
    }

    #[inline(always)]
    pub(super) fn lookup(&self, b_ext: usize, b_base: usize) -> Option<f64> {
        self.weights
            .get(b_ext)
            .copied()
            .flatten()
            .or_else(|| self.weights.get(b_base).copied().flatten())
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
    emd: bool,
}

#[inline(always)]
fn hash_postflop_bucket_key(spec: &PostflopKeySpec<'_>) -> u64 {
    let mut h = fnv1a_combine(spec.prefix_hash, spec.street);
    h = fnv1a_combine(h, if spec.emd { b'E' } else { b':' });
    h = fnv1a_combine(h, spec.bucket);
    h = fnv1a_combine(h, b'/');
    for &a in spec.street_prefix {
        h = fnv1a_combine(h, a);
    }
    if !spec.emd
        && let Some(tc) = spec.tex_opt
    {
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
    if spec.emd {
        let head = match spec.street {
            ROUND_FLOP => "F:E",
            ROUND_TURN => "T:E",
            ROUND_RIVER => "R:E",
            _ => "X:E",
        };
        out.push_str(head);
        if spec.bucket < 10 {
            out.push_str("00");
        } else if spec.bucket < 100 {
            out.push('0');
        }
        let _ = write!(out, "{}", spec.bucket);
    } else {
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
    emd: bool,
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
        emd: q.emd,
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
    let emd = src.is_emd();
    let num_buckets = if emd {
        NUM_EMD_BUCKETS
    } else {
        NUM_EXTENDED_EQUITY_BUCKETS
    };
    let tex_opt = if emd {
        None
    } else if street == ROUND_FLOP {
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
    let mut raw = vec![1.0f64; num_buckets];
    let mut any_matched = vec![false; num_buckets];

    for &(act_idx, act) in target_actions {
        if act == FOLD || act_idx > street_acts.len() {
            continue;
        }
        let street_prefix = &street_acts[..act_idx];
        for b in 0..num_buckets {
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
                emd,
            };
            if let Some(probs) = lookup_street_bucket_probs(src, &query, &mut key_buf) {
                raw[b] *= action_likelihood_from_probs(&probs, act);
                any_matched[b] = true;
            }
        }
    }

    let mut matched_count = 0usize;
    let mut max_bp = 0.0f64;
    for b in 0..num_buckets {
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

    let mut weights = vec![None; num_buckets];
    let inv_max = 1.0 / max_bp;
    for b in 0..num_buckets {
        if any_matched[b] {
            weights[b] = Some((raw[b] * inv_max).clamp(0.03, 1.0));
        }
    }
    Some(StreetBpLikelihood { weights, emd })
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
            emd: false,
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
            emd: false,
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
            emd: false,
        };
        format_postflop_bucket_key(&mut buf, &river_spec);
        assert_eq!(buf, "S15|R:B88/cp");
        assert_eq!(
            hash_postflop_bucket_key(&river_spec),
            hash_from_infoset_key_str(&buf)
        );

        /* Verify K-Means + EMD (`:E000..:E199`, separator byte `b'E'`) hash parity across streets. */
        let emd_flop = PostflopKeySpec {
            prefix_hash: build_rich_prefix_hash(ROUND_FLOP, &pf, &flop),
            pf_acts: &pf,
            flop_acts: &[],
            street: ROUND_FLOP,
            bucket: 7,
            tex_opt: None,
            stack_prefix: "S45|",
            street_prefix: &[CALL_CHECK, RAISE_HALF_POT],
            emd: true,
        };
        format_postflop_bucket_key(&mut buf, &emd_flop);
        assert_eq!(buf, "S45|P:rc|F:E007/ch");
        assert_eq!(
            hash_postflop_bucket_key(&emd_flop),
            hash_from_infoset_key_str(&buf)
        );

        let emd_turn = PostflopKeySpec {
            prefix_hash: build_rich_prefix_hash(ROUND_TURN, &pf, &flop),
            pf_acts: &pf,
            flop_acts: &flop,
            street: ROUND_TURN,
            bucket: 42,
            tex_opt: None,
            stack_prefix: "S25|",
            street_prefix: &[RAISE_POT],
            emd: true,
        };
        format_postflop_bucket_key(&mut buf, &emd_turn);
        assert_eq!(buf, "S25|P:rc|F:crc|T:E042/p");
        assert_eq!(
            hash_postflop_bucket_key(&emd_turn),
            hash_from_infoset_key_str(&buf)
        );

        let emd_river = PostflopKeySpec {
            prefix_hash: build_rich_prefix_hash(ROUND_RIVER, &pf, &flop),
            pf_acts: &[],
            flop_acts: &[],
            street: ROUND_RIVER,
            bucket: 199,
            tex_opt: None,
            stack_prefix: "S15|",
            street_prefix: &[CALL_CHECK, RAISE_POT],
            emd: true,
        };
        format_postflop_bucket_key(&mut buf, &emd_river);
        assert_eq!(buf, "S15|R:E199/cp");
        assert_eq!(
            hash_postflop_bucket_key(&emd_river),
            hash_from_infoset_key_str(&buf)
        );
    }
}
