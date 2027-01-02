/*! Dynamic Semantic-Band Range Clustering for Exact River, Turn, and Flop Solvers */

use crate::{
    cfr::{
        abstraction::{
            BUCKET_FLUSH_MIN, BUCKET_OVERPAIR_MIN, BUCKET_STRAIGHT_MIN, BUCKET_TOP_PAIR_MIN,
            BUCKET_TRIPS_MIN, BUCKET_TWO_PAIR_MIN, BUCKET_WEAK_DRAW_MIN, BUCKET_WEAK_PAIR_MIN,
            PostflopBucket, postflop_equity_bucket_with_score,
        },
        subgame::reach::OpponentReachDistribution,
    },
    game::{
        config::{BIG_BLIND, NUM_SUITS, ROUND_FLOP, ROUND_RIVER, ROUND_TURN},
        holdem::{Card, evaluate_7cards},
    },
};

pub(in crate::cfr::subgame) const NUM_SEMANTIC_BANDS: usize = 5;
pub(in crate::cfr::subgame) const FLOP_TURN_BAND_PRIORITIES: [f64; NUM_SEMANTIC_BANDS] =
    [0.70, 1.35, 1.00, 1.45, 1.55];
pub(in crate::cfr::subgame) const RIVER_BAND_PRIORITIES: [f64; NUM_SEMANTIC_BANDS] =
    [0.75, 1.05, 1.35, 1.35, 1.50];

/** Lightweight Flop/Turn dominant-suit blocker mask for separating nut-blocker air from dead rag. */
struct StreetFeatureMask {
    flush_suit: Option<usize>,
    nut_rank: u8,
    second_nut_rank: u8,
}

impl StreetFeatureMask {
    fn from_board(board: &[Card]) -> Self {
        let mut suit_counts = [0u8; NUM_SUITS];
        let mut suit_masks = [0u16; NUM_SUITS];
        for &c in board {
            let s = c.suit as usize;
            suit_counts[s] += 1;
            suit_masks[s] |= 1u16 << (c.rank as usize);
        }
        let mut best_suit: Option<usize> = None;
        let mut best_cnt = 1u8;
        for (s, &cnt) in suit_counts.iter().enumerate() {
            if cnt > best_cnt {
                best_cnt = cnt;
                best_suit = Some(s);
            }
        }
        if let Some(fs) = best_suit {
            let unseen = 0x1FFFu16 & !suit_masks[fs];
            if unseen != 0 {
                let nut_rank = (15 - unseen.leading_zeros()) as u8;
                let unseen_no_nut = unseen & !(1u16 << nut_rank);
                let second_nut_rank = if unseen_no_nut != 0 {
                    (15 - unseen_no_nut.leading_zeros()) as u8
                } else {
                    nut_rank
                };
                return Self {
                    flush_suit: Some(fs),
                    nut_rank,
                    second_nut_rank,
                };
            }
        }
        Self {
            flush_suit: None,
            nut_rank: 0,
            second_nut_rank: 0,
        }
    }

    #[inline]
    fn sub_tag(&self, band: usize, combo: [Card; 2], base: u8) -> u8 {
        match band {
            0 => {
                if let Some(fs) = self.flush_suit {
                    let mut tag = 0u8;
                    for c in combo {
                        if c.suit as usize == fs {
                            let r = c.rank as u8;
                            if r == self.nut_rank {
                                return 2;
                            }
                            if r == self.second_nut_rank {
                                tag = 1;
                            }
                        }
                    }
                    tag
                } else {
                    0
                }
            }
            1 => {
                if base >= PostflopBucket::COMBO_DRAW_MIN {
                    3
                } else if base >= PostflopBucket::NUT_DRAW_MIN {
                    2
                } else if base >= PostflopBucket::FLUSH_OESD_DRAW_MIN {
                    1
                } else {
                    0
                }
            }
            2 => u8::from(base >= PostflopBucket::MID_UNDERPAIR_MIN),
            3 => {
                if base >= BUCKET_OVERPAIR_MIN as u8 {
                    2
                } else if base >= PostflopBucket::STRONG_DRY_TOP_PAIR_MIN {
                    1
                } else {
                    0
                }
            }
            _ => {
                if base >= BUCKET_FLUSH_MIN as u8 {
                    3
                } else if base >= BUCKET_STRAIGHT_MIN as u8 {
                    2
                } else if base >= BUCKET_TRIPS_MIN as u8 {
                    1
                } else {
                    0
                }
            }
        }
    }
}

#[inline]
pub(in crate::cfr::subgame) const fn street_semantic_band(base: u8) -> usize {
    if base < BUCKET_WEAK_DRAW_MIN as u8 {
        0
    } else if base < BUCKET_WEAK_PAIR_MIN as u8 {
        1
    } else if base < BUCKET_TOP_PAIR_MIN as u8 {
        2
    } else if base < BUCKET_TWO_PAIR_MIN as u8 {
        3
    } else {
        4
    }
}

/** Counts active combos with finite weight above `1e-12` in a reach distribution. */
#[inline]
pub(in crate::cfr::subgame) fn count_active_combos(dist: &OpponentReachDistribution) -> usize {
    dist.weights
        .iter()
        .filter(|&&w| w.is_finite() && w > 1e-12)
        .count()
}

/** Computes an adaptive per-side range bucket cap from street, depth, SPR, and range width. */
pub(in crate::cfr::subgame) fn dynamic_street_bucket_cap(
    round: u8,
    max_depth_streets: u8,
    pot: i32,
    eff_rem: i32,
    active_combos: usize,
) -> usize {
    let pot_safe = pot.max(1);
    let is_shallow = eff_rem <= pot_safe.saturating_mul(2);
    match round {
        ROUND_RIVER => {
            if is_shallow || pot >= BIG_BLIND * 12 || active_combos <= 140 {
                30
            } else {
                28
            }
        }
        ROUND_TURN => {
            if max_depth_streets <= 1 || is_shallow || active_combos <= 120 {
                18
            } else if eff_rem > pot_safe.saturating_mul(6) {
                14
            } else {
                16
            }
        }
        ROUND_FLOP => {
            if max_depth_streets <= 1 || is_shallow {
                18
            } else if eff_rem > pot_safe.saturating_mul(8) {
                14
            } else {
                16
            }
        }
        _ => 16,
    }
}

/**
 * Allocates up to `max_buckets` cluster slots across semantic bands proportional to
 * `mass^0.65 * priority`, capping each band at its distinct equivalence-class count
 * and redistributing surplus slots to unsaturated bands.
 */
pub(in crate::cfr::subgame) fn allocate_band_slots(
    band_masses: &[f64; NUM_SEMANTIC_BANDS],
    band_distinct: &[usize; NUM_SEMANTIC_BANDS],
    band_priorities: &[f64; NUM_SEMANTIC_BANDS],
    max_buckets: usize,
) -> [usize; NUM_SEMANTIC_BANDS] {
    let mut slots = [0usize; NUM_SEMANTIC_BANDS];
    if max_buckets == 0 {
        return slots;
    }

    let mut remaining = max_buckets;
    let mut order = [0usize, 1, 2, 3, 4];
    order.sort_by(|&a, &b| {
        band_priorities[b]
            .total_cmp(&band_priorities[a])
            .then_with(|| band_masses[b].total_cmp(&band_masses[a]))
    });
    for b in order {
        if remaining == 0 {
            break;
        }
        if band_distinct[b] > 0 && band_masses[b] > 0.0 {
            slots[b] = 1;
            remaining -= 1;
        }
    }

    while remaining > 0 {
        let mut best_band: Option<usize> = None;
        let mut best_score = -1.0f64;
        for b in 0..NUM_SEMANTIC_BANDS {
            if slots[b] >= band_distinct[b] || band_masses[b] <= 0.0 {
                continue;
            }
            let desired_weight = band_masses[b].powf(0.65) * band_priorities[b];
            let score = desired_weight / (slots[b] as f64 + 1.0);
            if score > best_score {
                best_score = score;
                best_band = Some(b);
            }
        }
        match best_band {
            Some(b) => {
                slots[b] += 1;
                remaining -= 1;
            }
            None => break,
        }
    }
    slots
}

/** Street-level quantile bucket holding normalized member hole combos. */
pub(in crate::cfr::subgame) struct RangeBucket {
    pub base_bucket: u8,
    pub combos: Vec<([Card; 2], f64)>,
}

/** Clustered Turn or Flop ranges with Hero's exact hand isolated in slot 0. */
pub(in crate::cfr::subgame) struct ClusteredStreetRanges {
    pub hero_buckets: Vec<RangeBucket>,
    pub opp_buckets: Vec<RangeBucket>,
    pub hero_bases: Vec<u8>,
    pub opp_bases: Vec<u8>,
    pub hero_reach_init: Vec<f64>,
    pub opp_reach_init: Vec<f64>,
}

#[inline(always)]
pub(in crate::cfr::subgame) fn card_id(c: Card) -> u8 {
    (c.rank as u8) * (NUM_SUITS as u8) + (c.suit as u8)
}

#[inline]
pub(in crate::cfr::subgame) fn same_hole_cards(a: [Card; 2], b: [Card; 2]) -> bool {
    (a[0] == b[0] && a[1] == b[1]) || (a[0] == b[1] && a[1] == b[0])
}

fn finalize_range_bucket(group: &[(u8, u64, [Card; 2], f64)]) -> (RangeBucket, f64) {
    let mut combos = Vec::with_capacity(group.len());
    let mut total_w = 0.0f64;
    for &(_, _, combo, w) in group {
        combos.push((combo, w));
        total_w += w;
    }
    /* Pick the weighted-median base bucket so leaf/blueprint lookups represent the cluster center. */
    let half_w = total_w * 0.5;
    let mut cum_w = 0.0f64;
    let mut median_base = group[group.len() / 2].0;
    for &(base, _, _, w) in group {
        cum_w += w;
        if cum_w >= half_w {
            median_base = base;
            break;
        }
    }
    let inv = if total_w > 1e-15 { 1.0 / total_w } else { 0.0 };
    for (_, w) in &mut combos {
        *w *= inv;
    }
    (
        RangeBucket {
            base_bucket: median_base,
            combos,
        },
        total_w,
    )
}

type StreetClusterEntry = (u8, u8, u64, [Card; 2], f64);

fn count_distinct_street_keys(entries: &[StreetClusterEntry]) -> usize {
    if entries.is_empty() {
        return 0;
    }
    let mut cnt = 1usize;
    for i in 1..entries.len() {
        let prev = (entries[i - 1].0, entries[i - 1].1, entries[i - 1].2);
        let cur = (entries[i].0, entries[i].1, entries[i].2);
        if cur != prev {
            cnt += 1;
        }
    }
    cnt
}

fn cluster_dynamic_street_range(
    entries: Vec<(usize, u8, u8, u64, [Card; 2], f64)>,
    max_buckets: usize,
) -> (Vec<RangeBucket>, Vec<f64>) {
    if entries.is_empty() || max_buckets == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut band_entries: [Vec<StreetClusterEntry>; NUM_SEMANTIC_BANDS] = Default::default();
    let mut band_masses = [0.0f64; NUM_SEMANTIC_BANDS];
    for (band, sub_tag, base, score, combo, w) in entries {
        band_entries[band].push((sub_tag, base, score, combo, w));
        band_masses[band] += w;
    }

    let mut band_distinct = [0usize; NUM_SEMANTIC_BANDS];
    for b in 0..NUM_SEMANTIC_BANDS {
        band_entries[b]
            .sort_unstable_by_key(|&(sub_tag, base, score, _, _)| (sub_tag, base, score));
        band_distinct[b] = count_distinct_street_keys(&band_entries[b]);
    }

    let slots = allocate_band_slots(
        &band_masses,
        &band_distinct,
        &FLOP_TURN_BAND_PRIORITIES,
        max_buckets,
    );

    let mut buckets = Vec::with_capacity(max_buckets);
    let mut weights = Vec::with_capacity(max_buckets);
    let mut scratch: Vec<(u8, u64, [Card; 2], f64)> = Vec::new();
    for b in 0..NUM_SEMANTIC_BANDS {
        let cap = slots[b];
        let list = &band_entries[b];
        if cap == 0 || list.is_empty() {
            continue;
        }
        let mut rem_w = band_masses[b];
        let exact_keys = band_distinct[b] <= cap;
        let mut emitted = 0usize;
        let mut start = 0usize;
        let mut cur_w = 0.0f64;

        for idx in 0..list.len() {
            cur_w += list[idx].4;
            let is_last = idx + 1 == list.len();
            let next_same_key = !is_last
                && (list[idx + 1].0, list[idx + 1].1, list[idx + 1].2)
                    == (list[idx].0, list[idx].1, list[idx].2);
            let sub_boundary = !is_last && list[idx + 1].0 != list[idx].0;
            let can_split = emitted + 1 < cap;
            let rem_slots = (cap - emitted).max(1) as f64;
            let dyn_target = (rem_w / rem_slots).max(1e-15);
            if is_last
                || (!next_same_key
                    && can_split
                    && (exact_keys
                        || cur_w >= dyn_target
                        || (sub_boundary && cur_w >= dyn_target * 0.25)))
            {
                scratch.clear();
                for &(_, base, score, combo, w) in &list[start..=idx] {
                    scratch.push((base, score, combo, w));
                }
                let (rb, bw) = finalize_range_bucket(&scratch);
                buckets.push(rb);
                weights.push(bw);
                emitted += 1;
                rem_w = (rem_w - bw).max(0.0);
                start = idx + 1;
                cur_w = 0.0;
            }
        }
    }
    (buckets, weights)
}

/** Clusters a single `OpponentReachDistribution` into up to `max_buckets` dynamic street buckets. */
pub(in crate::cfr::subgame) fn cluster_single_street_dist(
    board: &[Card],
    dist: &OpponentReachDistribution,
    max_buckets: usize,
    exclude_hole: Option<[Card; 2]>,
) -> (Vec<RangeBucket>, Vec<f64>) {
    let feature_mask = StreetFeatureMask::from_board(board);
    let mut entries = Vec::with_capacity(dist.combos.len());
    for (&combo, &w) in dist.combos.iter().zip(dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        if let Some(ex) = exclude_hole
            && same_hole_cards(combo, ex)
        {
            continue;
        }
        let score = evaluate_7cards(&combo, board);
        let base = postflop_equity_bucket_with_score(&combo, board, score) as u8;
        let band = street_semantic_band(base);
        let sub_tag = feature_mask.sub_tag(band, combo, base);
        entries.push((band, sub_tag, base, score, combo, w));
    }
    cluster_dynamic_street_range(entries, max_buckets)
}

pub(in crate::cfr::subgame) fn build_clustered_street_ranges(
    hole: [Card; 2],
    board: &[Card],
    opp_dist: &OpponentReachDistribution,
    hero_dist: &OpponentReachDistribution,
    max_buckets: usize,
) -> Option<ClusteredStreetRanges> {
    let feature_mask = StreetFeatureMask::from_board(board);
    let mut opp_entries = Vec::with_capacity(opp_dist.combos.len());
    for (&combo, &w) in opp_dist.combos.iter().zip(opp_dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        let score = evaluate_7cards(&combo, board);
        let base = postflop_equity_bucket_with_score(&combo, board, score) as u8;
        let band = street_semantic_band(base);
        let sub_tag = feature_mask.sub_tag(band, combo, base);
        opp_entries.push((band, sub_tag, base, score, combo, w));
    }
    let (opp_buckets, mut opp_reach_init) = cluster_dynamic_street_range(opp_entries, max_buckets);
    let opp_total: f64 = opp_reach_init.iter().sum();
    if opp_buckets.is_empty() || opp_total <= 1e-12 {
        return None;
    }
    let inv_opp = 1.0 / opp_total;
    for w in &mut opp_reach_init {
        *w *= inv_opp;
    }

    let hero_score = evaluate_7cards(&hole, board);
    let hero_base = postflop_equity_bucket_with_score(&hole, board, hero_score) as u8;
    let mut exact_hole_w = 0.0f64;
    let mut hero_entries = Vec::with_capacity(hero_dist.combos.len());
    for (&combo, &w) in hero_dist.combos.iter().zip(hero_dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        if same_hole_cards(combo, hole) {
            exact_hole_w += w;
            continue;
        }
        let score = evaluate_7cards(&combo, board);
        let base = postflop_equity_bucket_with_score(&combo, board, score) as u8;
        let band = street_semantic_band(base);
        let sub_tag = feature_mask.sub_tag(band, combo, base);
        hero_entries.push((band, sub_tag, base, score, combo, w));
    }
    let (mut other_hero_buckets, other_hero_weights) =
        cluster_dynamic_street_range(hero_entries, max_buckets);
    let mut hero_buckets = Vec::with_capacity(other_hero_buckets.len() + 1);
    let mut hero_reach_init = Vec::with_capacity(other_hero_weights.len() + 1);

    hero_buckets.push(RangeBucket {
        base_bucket: hero_base,
        combos: vec![(hole, 1.0)],
    });
    hero_reach_init.push(exact_hole_w.max(1e-4));
    hero_buckets.append(&mut other_hero_buckets);
    hero_reach_init.extend(other_hero_weights);

    let hero_total: f64 = hero_reach_init.iter().sum();
    let inv_hero = 1.0 / hero_total.max(1e-12);
    for w in &mut hero_reach_init {
        *w *= inv_hero;
    }

    let hero_bases: Vec<u8> = hero_buckets.iter().map(|b| b.base_bucket).collect();
    let opp_bases: Vec<u8> = opp_buckets.iter().map(|b| b.base_bucket).collect();
    Some(ClusteredStreetRanges {
        hero_buckets,
        opp_buckets,
        hero_bases,
        opp_bases,
        hero_reach_init,
        opp_reach_init,
    })
}
