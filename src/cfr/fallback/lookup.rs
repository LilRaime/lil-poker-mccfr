/*!
 * Hierarchical Information-Set Strategy Lookup and Multi-Stack Interpolation.
 */

use crate::{
    cfr::{
        StrategySource,
        abstraction::{
            EmdAbstraction, HistoryActions, append_texture_to_key, compact_board_texture_char,
            compact_turn_texture_char, get_holdem_infoset_key,
            get_holdem_infoset_key_emd_with_bucket, get_holdem_infoset_key_rich,
            get_holdem_infoset_key_rich_emd_with_bucket, get_holdem_infoset_key_rich_with_bucket,
            get_holdem_infoset_key_with_bucket, postflop_equity_bucket, postflop_extended_bucket,
            stack_depth_candidates,
        },
    },
    game::{
        config::{NUM_EMD_BUCKETS, NUM_EQUITY_BUCKETS, ROUND_FLOP, ROUND_TURN},
        holdem::Card,
    },
};

/**
 * Multi-tier hierarchical information set lookup.
 * Guarantees high hit rates (>98%) for models trained with rich history.
 */
pub fn lookup_strategy_hierarchical<'a, V>(
    get_fn: impl Fn(&str) -> Option<&'a V>,
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &(impl HistoryActions + ?Sized),
) -> Option<&'a V> {
    lookup_strategy_hierarchical_owned(get_fn, hole, board, round, history)
}

#[inline]
fn try_lookup_with_texture<V>(
    get_fn: &impl Fn(&str) -> Option<V>,
    key: &str,
    tex_opt: Option<char>,
) -> Option<V> {
    if let Some(tex) = tex_opt {
        let tk = append_texture_to_key(key, tex);
        if let Some(v) = get_fn(&tk) {
            return Some(v);
        }
    }
    get_fn(key)
}

fn lookup_adjacent_postflop_buckets<V>(
    get_fn: &impl Fn(&str) -> Option<V>,
    tex_opt: Option<char>,
    hole: [Card; 2],
    b_base: u8,
    round: u8,
    history: &(impl HistoryActions + ?Sized),
) -> Option<V> {
    let bucket = i32::from(b_base);
    for delta in [1i32, -1, 2, -2] {
        let nb = bucket + delta;
        if (0..NUM_EQUITY_BUCKETS as i32).contains(&nb) {
            let adj_rich = get_holdem_infoset_key_rich_with_bucket(&hole, nb as u8, round, history);
            if let Some(v) = try_lookup_with_texture(get_fn, &adj_rich, tex_opt) {
                return Some(v);
            }
            let adj_exact = get_holdem_infoset_key_with_bucket(&hole, nb as u8, round, history);
            if let Some(v) = try_lookup_with_texture(get_fn, &adj_exact, tex_opt) {
                return Some(v);
            }
        }
    }
    None
}

fn lookup_canonical_postflop_prefixes<V>(
    get_fn: &impl Fn(&str) -> Option<V>,
    tex_opt: Option<char>,
    base: &str,
    round: u8,
) -> Option<V> {
    if round == ROUND_TURN {
        for pref in ["P:rc|F:cc|", "P:rc|F:rc|", "P:cc|F:cc|"] {
            let k = format!("{pref}{base}");
            if let Some(v) = try_lookup_with_texture(get_fn, &k, tex_opt) {
                return Some(v);
            }
        }
    }
    let rc_key = format!("P:rc|{base}");
    if let Some(v) = try_lookup_with_texture(get_fn, &rc_key, tex_opt) {
        return Some(v);
    }
    let cc_key = format!("P:cc|{base}");
    try_lookup_with_texture(get_fn, &cc_key, tex_opt)
}

fn lookup_truncated_postflop_history<V>(
    get_fn: &impl Fn(&str) -> Option<V>,
    tex_opt: Option<char>,
    base: &str,
    round: u8,
) -> Option<V> {
    let slash_idx = base.find('/')?;
    let street_prefix = &base[..slash_idx];
    let acts = &base[slash_idx + 1..];
    let orig_facing_bet = acts.chars().last().is_some_and(|c| c != 'c');
    let mut end = acts.len();
    while end >= 2 {
        end -= 2;
        let sub_acts = &acts[..end];
        let sub_facing_bet = sub_acts.chars().last().is_some_and(|c| c != 'c');
        if orig_facing_bet != sub_facing_bet {
            continue;
        }
        let truncated_exact = format!("{street_prefix}/{sub_acts}");
        if round == ROUND_TURN {
            let t_rc_f_c = format!("P:rc|F:cc|{truncated_exact}");
            if let Some(v) = try_lookup_with_texture(get_fn, &t_rc_f_c, tex_opt) {
                return Some(v);
            }
        }
        let t_rc = format!("P:rc|{truncated_exact}");
        if let Some(v) = try_lookup_with_texture(get_fn, &t_rc, tex_opt) {
            return Some(v);
        }
        let t_cc = format!("P:cc|{truncated_exact}");
        if let Some(v) = try_lookup_with_texture(get_fn, &t_cc, tex_opt) {
            return Some(v);
        }
        if let Some(v) = try_lookup_with_texture(get_fn, &truncated_exact, tex_opt) {
            return Some(v);
        }
    }
    None
}

pub fn lookup_strategy_hierarchical_owned<V>(
    get_fn: impl Fn(&str) -> Option<V>,
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &(impl HistoryActions + ?Sized),
) -> Option<V> {
    let tex_opt = if round == ROUND_FLOP && !board.is_empty() {
        Some(compact_board_texture_char(board))
    } else if round == ROUND_TURN && board.len() >= 4 {
        Some(compact_turn_texture_char(board))
    } else {
        None
    };

    if round < ROUND_FLOP {
        let rich_key = get_holdem_infoset_key_rich(hole, board, round, history);
        if let Some(v) = try_lookup_with_texture(&get_fn, &rich_key, tex_opt) {
            return Some(v);
        }
        let exact_key = get_holdem_infoset_key(hole, board, round, history);
        return try_lookup_with_texture(&get_fn, &exact_key, tex_opt);
    }

    let b_base = postflop_equity_bucket(hole, board) as u8;
    let b_ext = postflop_extended_bucket(hole, board) as u8;

    if b_ext != b_base {
        let rich_ext = get_holdem_infoset_key_rich_with_bucket(hole, b_ext, round, history);
        if let Some(v) = try_lookup_with_texture(&get_fn, &rich_ext, tex_opt) {
            return Some(v);
        }
    }
    let rich_base = get_holdem_infoset_key_rich_with_bucket(hole, b_base, round, history);
    if let Some(v) = try_lookup_with_texture(&get_fn, &rich_base, tex_opt) {
        return Some(v);
    }

    let exact_ext_key = if b_ext != b_base {
        let k = get_holdem_infoset_key_with_bucket(hole, b_ext, round, history);
        if let Some(v) = try_lookup_with_texture(&get_fn, &k, tex_opt) {
            return Some(v);
        }
        Some(k)
    } else {
        None
    };
    let exact_base = get_holdem_infoset_key_with_bucket(hole, b_base, round, history);
    if let Some(v) = try_lookup_with_texture(&get_fn, &exact_base, tex_opt) {
        return Some(v);
    }

    if let Some(v) =
        lookup_adjacent_postflop_buckets(&get_fn, tex_opt, *hole, b_base, round, history)
    {
        return Some(v);
    }

    if let Some(ref ek_ext) = exact_ext_key
        && let Some(v) = lookup_canonical_postflop_prefixes(&get_fn, tex_opt, ek_ext, round)
    {
        return Some(v);
    }
    if let Some(v) = lookup_canonical_postflop_prefixes(&get_fn, tex_opt, &exact_base, round) {
        return Some(v);
    }

    if let Some(ref ek_ext) = exact_ext_key
        && let Some(v) = lookup_truncated_postflop_history(&get_fn, tex_opt, ek_ext, round)
    {
        return Some(v);
    }
    lookup_truncated_postflop_history(&get_fn, tex_opt, &exact_base, round)
}

/** Stack-aware hierarchical lookup for unified single-file multi-stack models:
 * probes 4-tier (`S15|`, `S25|`, `S45|`) and 3-tier (`S15|`, `S30|`) prefixes in priority order
 * before falling back to unprefixed 100 BB blueprint keys. */
pub fn lookup_strategy_hierarchical_with_stack<'a, V>(
    get_fn: impl Fn(&str) -> Option<&'a V>,
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &(impl HistoryActions + ?Sized),
    eff_stack_bb: i32,
) -> Option<&'a V> {
    lookup_strategy_hierarchical_owned_with_stack(get_fn, hole, board, round, history, eff_stack_bb)
}

pub fn lookup_strategy_hierarchical_owned_with_stack<V>(
    get_fn: impl Fn(&str) -> Option<V>,
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &(impl HistoryActions + ?Sized),
    eff_stack_bb: i32,
) -> Option<V> {
    for &prefix in stack_depth_candidates(eff_stack_bb) {
        if prefix.is_empty() {
            return lookup_strategy_hierarchical_owned(get_fn, hole, board, round, history);
        }
        if let Some(v) = lookup_strategy_hierarchical_owned(
            |k| {
                let prefixed = format!("{prefix}{k}");
                get_fn(&prefixed)
            },
            hole,
            board,
            round,
            history,
        ) {
            return Some(v);
        }
    }
    None
}

/** Smoothly interpolates strategies between adjacent 4-tier stack anchors (`15 / 25 / 45 / 100 BB`)
 * when `eff_stack_bb` lies strictly between two anchors that both exist in the blueprint;
 * otherwise delegates directly to `lookup_strategy_hierarchical_owned_with_stack`. */
pub fn lookup_strategy_stack_interpolated<S: AsRef<[f64]>>(
    get_fn: impl Fn(&str) -> Option<S>,
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &(impl HistoryActions + ?Sized),
    eff_stack_bb: i32,
) -> Option<Vec<f64>> {
    type StackAnchor<'a> = (i32, &'a str);
    let bracket: Option<(StackAnchor<'_>, StackAnchor<'_>)> =
        if eff_stack_bb > 15 && eff_stack_bb < 25 {
            Some(((15, "S15|"), (25, "S25|")))
        } else if eff_stack_bb > 25 && eff_stack_bb < 45 {
            Some(((25, "S25|"), (45, "S45|")))
        } else if eff_stack_bb > 45 && eff_stack_bb < 100 {
            Some(((45, "S45|"), (100, "")))
        } else {
            None
        };

    if let Some(((lo_bb, lo_pref), (hi_bb, hi_pref))) = bracket {
        let probe = |pref: &str| -> Option<Vec<f64>> {
            lookup_strategy_hierarchical_owned(
                |k| {
                    if pref.is_empty() {
                        get_fn(k).map(|s| s.as_ref().to_vec())
                    } else {
                        let prefixed = format!("{pref}{k}");
                        get_fn(&prefixed).map(|s| s.as_ref().to_vec())
                    }
                },
                hole,
                board,
                round,
                history,
            )
        };
        if let (Some(lo), Some(hi)) = (probe(lo_pref), probe(hi_pref)) {
            let n = lo.len().min(hi.len());
            if n > 0 {
                let w = ((hi_bb - eff_stack_bb) as f64 / (hi_bb - lo_bb) as f64).clamp(0.0, 1.0);
                let mut blended = vec![0.0f64; n];
                let mut sum = 0.0f64;
                for i in 0..n {
                    let v = (w * lo[i] + (1.0 - w) * hi[i]).max(0.0);
                    blended[i] = v;
                    sum += v;
                }
                if sum > 1e-12 {
                    let inv = 1.0 / sum;
                    for v in &mut blended {
                        *v *= inv;
                    }
                }
                return Some(blended);
            }
        }
    }

    lookup_strategy_hierarchical_owned_with_stack(
        |k| get_fn(k).map(|s| s.as_ref().to_vec()),
        hole,
        board,
        round,
        history,
        eff_stack_bb,
    )
}

/** Hierarchical lookup for K-Means + EMD (`:E000..:E199`, no texture char), using `emd_opt` or process global table. */
pub fn lookup_strategy_hierarchical_emd_with_table<V>(
    get_fn: impl Fn(&str) -> Option<V>,
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &(impl HistoryActions + ?Sized),
    emd_opt: Option<&EmdAbstraction>,
) -> Option<V> {
    if round < ROUND_FLOP {
        let rich_key = get_holdem_infoset_key_rich(hole, board, round, history);
        if let Some(v) = get_fn(&rich_key) {
            return Some(v);
        }
        let exact_key = get_holdem_infoset_key(hole, board, round, history);
        return get_fn(&exact_key);
    }

    let emd = emd_opt.or_else(|| EmdAbstraction::global().map(std::sync::Arc::as_ref))?;
    let b_emd = emd.bucket(round, *hole, board);

    let rich_key = get_holdem_infoset_key_rich_emd_with_bucket(b_emd, round, history);
    if let Some(v) = get_fn(&rich_key) {
        return Some(v);
    }
    let exact_key = get_holdem_infoset_key_emd_with_bucket(b_emd, round, history);
    if let Some(v) = get_fn(&exact_key) {
        return Some(v);
    }

    let b_i32 = i32::from(b_emd);
    for delta in [1i32, -1, 2, -2] {
        let nb = b_i32 + delta;
        if (0..NUM_EMD_BUCKETS as i32).contains(&nb) {
            let adj_rich = get_holdem_infoset_key_rich_emd_with_bucket(nb as u8, round, history);
            if let Some(v) = get_fn(&adj_rich) {
                return Some(v);
            }
            let adj_exact = get_holdem_infoset_key_emd_with_bucket(nb as u8, round, history);
            if let Some(v) = get_fn(&adj_exact) {
                return Some(v);
            }
        }
    }

    if let Some(v) = lookup_canonical_postflop_prefixes(&get_fn, None, &exact_key, round) {
        return Some(v);
    }
    lookup_truncated_postflop_history(&get_fn, None, &exact_key, round)
}

/** Hierarchical lookup for K-Means + EMD (`:E000..:E199`, no texture char) using the global table. */
pub fn lookup_strategy_hierarchical_emd_owned<V>(
    get_fn: impl Fn(&str) -> Option<V>,
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &(impl HistoryActions + ?Sized),
) -> Option<V> {
    lookup_strategy_hierarchical_emd_with_table(get_fn, hole, board, round, history, None)
}

/** Dispatches stack-aware hierarchical lookup for either rule-based (`LPCM0001..3`) or K-Means + EMD (`LPCM0004`/`LPCM0005`). */
pub fn lookup_strategy_source_hierarchical_with_stack<S: StrategySource + ?Sized>(
    src: &S,
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &(impl HistoryActions + ?Sized),
    eff_stack_bb: i32,
) -> Option<[f64; crate::game::config::HOLDEM_NUM_ACTIONS]> {
    let is_emd = src.is_emd();
    let emd_opt = src.emd_abstraction();
    for &prefix in stack_depth_candidates(eff_stack_bb) {
        let probe = |k: &str| {
            if prefix.is_empty() {
                src.lookup_key(k)
            } else {
                let prefixed = format!("{prefix}{k}");
                src.lookup_key(&prefixed)
            }
        };
        let found = if is_emd {
            lookup_strategy_hierarchical_emd_with_table(probe, hole, board, round, history, emd_opt)
        } else {
            lookup_strategy_hierarchical_owned(probe, hole, board, round, history)
        };
        if found.is_some() {
            return found;
        }
    }
    None
}

/** Dispatches stack-interpolated lookup across 4-tier anchors for both rule-based and K-Means + EMD sources. */
pub fn lookup_strategy_source_stack_interpolated<S: StrategySource + ?Sized>(
    src: &S,
    hole: &[Card; 2],
    board: &[Card],
    round: u8,
    history: &(impl HistoryActions + ?Sized),
    eff_stack_bb: i32,
) -> Option<[f64; crate::game::config::HOLDEM_NUM_ACTIONS]> {
    type StackAnchor<'a> = (i32, &'a str);
    let bracket: Option<(StackAnchor<'_>, StackAnchor<'_>)> =
        if eff_stack_bb > 15 && eff_stack_bb < 25 {
            Some(((15, "S15|"), (25, "S25|")))
        } else if eff_stack_bb > 25 && eff_stack_bb < 45 {
            Some(((25, "S25|"), (45, "S45|")))
        } else if eff_stack_bb > 45 && eff_stack_bb < 100 {
            Some(((45, "S45|"), (100, "")))
        } else {
            None
        };

    let is_emd = src.is_emd();
    let emd_opt = src.emd_abstraction();
    if let Some(((lo_bb, lo_pref), (hi_bb, hi_pref))) = bracket {
        let probe = |pref: &str| {
            let get_fn = |k: &str| {
                if pref.is_empty() {
                    src.lookup_key(k)
                } else {
                    let prefixed = format!("{pref}{k}");
                    src.lookup_key(&prefixed)
                }
            };
            if is_emd {
                lookup_strategy_hierarchical_emd_with_table(
                    get_fn, hole, board, round, history, emd_opt,
                )
            } else {
                lookup_strategy_hierarchical_owned(get_fn, hole, board, round, history)
            }
        };
        if let (Some(lo), Some(hi)) = (probe(lo_pref), probe(hi_pref)) {
            let w = ((hi_bb - eff_stack_bb) as f64 / (hi_bb - lo_bb) as f64).clamp(0.0, 1.0);
            let mut blended = [0.0f64; crate::game::config::HOLDEM_NUM_ACTIONS];
            let mut sum = 0.0f64;
            for i in 0..blended.len() {
                let v = (w * lo[i] + (1.0 - w) * hi[i]).max(0.0);
                blended[i] = v;
                sum += v;
            }
            if sum > 1e-12 {
                let inv = 1.0 / sum;
                for v in &mut blended {
                    *v *= inv;
                }
            }
            return Some(blended);
        }
    }

    lookup_strategy_source_hierarchical_with_stack(src, hole, board, round, history, eff_stack_bb)
}
