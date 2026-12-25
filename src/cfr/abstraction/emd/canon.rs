/*!
 * Exact Suit-Isomorphic Flop Canonicalizer and Compact Prefix-Indexed Lookup Table.
 *
 * Maps all 52-card 5-card `(hole, flop)` hands into the exact `1,286,792` canonical
 * suit-isomorphic orbits using a 5-swap 26-bit suit-signature sorting network.
 */

use crate::game::holdem::{ALL_52_CARDS, Card};

/** Exact number of suit-isomorphic 5-card Texas Hold'em `(hole, flop)` orbits. */
pub const EXACT_CANONICAL_FLOPS: usize = 1_286_792;
/** Prefix directory length indexing the upper 16 bits of each 30-bit canonical flop code. */
pub const FLOP_DIR_LEN: usize = 65_537;

#[inline(always)]
fn sort_sig_desc(sig: &mut [u32; 4]) {
    if sig[0] < sig[1] {
        sig.swap(0, 1);
    }
    if sig[2] < sig[3] {
        sig.swap(2, 3);
    }
    if sig[0] < sig[2] {
        sig.swap(0, 2);
    }
    if sig[1] < sig[3] {
        sig.swap(1, 3);
    }
    if sig[1] < sig[2] {
        sig.swap(1, 2);
    }
}

/**
 * Computes the unique 30-bit suit-isomorphic canonical code for a 2-card hole hand
 * and 3-card flop board. Invariant under all 24 suit permutations and card reordering.
 */
#[inline(always)]
pub fn canonical_flop_code(hole: [Card; 2], board: [Card; 3]) -> u32 {
    let mut sig = [0u32; 4];
    sig[hole[0].suit as usize] |= 1u32 << (13 + hole[0].rank as u32);
    sig[hole[1].suit as usize] |= 1u32 << (13 + hole[1].rank as u32);
    sig[board[0].suit as usize] |= 1u32 << (board[0].rank as u32);
    sig[board[1].suit as usize] |= 1u32 << (board[1].rank as u32);
    sig[board[2].suit as usize] |= 1u32 << (board[2].rank as u32);

    sort_sig_desc(&mut sig);

    let mut h_ids = [0u32; 2];
    let mut h_len = 0usize;
    let mut b_ids = [0u32; 3];
    let mut b_len = 0usize;

    for (s, &s_bits) in sig.iter().enumerate() {
        if s_bits == 0 {
            continue;
        }
        let base = (s as u32) * 13;
        let mut hm = s_bits >> 13;
        while hm != 0 {
            let r = 31 - hm.leading_zeros();
            hm &= !(1u32 << r);
            if h_len < 2 {
                h_ids[h_len] = base + r;
                h_len += 1;
            }
        }
        let mut bm = s_bits & 0x1FFF;
        while bm != 0 {
            let r = 31 - bm.leading_zeros();
            bm &= !(1u32 << r);
            if b_len < 3 {
                b_ids[b_len] = base + r;
                b_len += 1;
            }
        }
    }

    (h_ids[0] << 24) | (h_ids[1] << 18) | (b_ids[0] << 12) | (b_ids[1] << 6) | b_ids[2]
}

/** Decodes a 30-bit canonical flop code back into canonical `(hole, board)` cards. */
#[inline]
pub fn decode_flop_code(code: u32) -> ([Card; 2], [Card; 3]) {
    let h0 = ((code >> 24) & 0x3F) as usize;
    let h1 = ((code >> 18) & 0x3F) as usize;
    let b0 = ((code >> 12) & 0x3F) as usize;
    let b1 = ((code >> 6) & 0x3F) as usize;
    let b2 = (code & 0x3F) as usize;
    (
        [ALL_52_CARDS[h0], ALL_52_CARDS[h1]],
        [ALL_52_CARDS[b0], ALL_52_CARDS[b1], ALL_52_CARDS[b2]],
    )
}

/**
 * Enumerates, sorts, and deduplicates all `1,286,792` canonical 5-card Texas Hold'em
 * `(hole, flop)` codes across all 169 canonical starting hands.
 */
pub fn enumerate_canonical_flops() -> Vec<u32> {
    let mut codes = Vec::with_capacity(EXACT_CANONICAL_FLOPS + 65_536);

    for r_hi in (0usize..13).rev() {
        /* 1. Pocket pairs: suits (0, 1) */
        let pair_h = [ALL_52_CARDS[r_hi], ALL_52_CARDS[13 + r_hi]];
        push_all_flops_for_hole(pair_h, &mut codes);

        /* 2. Suited and offsuit non-pairs */
        for r_lo in (0usize..r_hi).rev() {
            let suited_h = [ALL_52_CARDS[r_hi], ALL_52_CARDS[r_lo]];
            push_all_flops_for_hole(suited_h, &mut codes);

            let offsuit_h = [ALL_52_CARDS[r_hi], ALL_52_CARDS[13 + r_lo]];
            push_all_flops_for_hole(offsuit_h, &mut codes);
        }
    }

    codes.sort_unstable();
    codes.dedup();
    assert_eq!(
        codes.len(),
        EXACT_CANONICAL_FLOPS,
        "canonical flop orbit count must be exactly {EXACT_CANONICAL_FLOPS}"
    );
    codes
}

fn push_all_flops_for_hole(hole: [Card; 2], out: &mut Vec<u32>) {
    let h0_id = (hole[0].suit as usize) * 13 + (hole[0].rank as usize);
    let h1_id = (hole[1].suit as usize) * 13 + (hole[1].rank as usize);
    let mut rem = [ALL_52_CARDS[0]; 50];
    let mut len = 0usize;
    for (id, &c) in ALL_52_CARDS.iter().enumerate() {
        if id != h0_id && id != h1_id {
            rem[len] = c;
            len += 1;
        }
    }
    for i in 0..len {
        let b0 = rem[i];
        for j in (i + 1)..len {
            let b1 = rem[j];
            for &b2 in &rem[(j + 1)..len] {
                out.push(canonical_flop_code(hole, [b0, b1, b2]));
            }
        }
    }
}

/** Compact prefix-indexed lookup table mapping canonical flops to cluster IDs (`0..=199`). */
#[derive(Clone, Debug)]
pub struct FlopEmdLut {
    pub(super) dir: Box<[u32]>,
    pub(super) entries: Box<[u32]>,
}

impl FlopEmdLut {
    /** Builds the lookup table from strictly ascending canonical codes and parallel bucket IDs. */
    pub fn from_sorted_codes_and_buckets(codes: &[u32], buckets: &[u8]) -> Self {
        assert_eq!(codes.len(), buckets.len());
        let mut dir = vec![0u32; FLOP_DIR_LEN];
        let mut entries = Vec::with_capacity(codes.len());
        let mut cur_hi = 0usize;

        for (i, (&code, &bucket)) in codes.iter().zip(buckets.iter()).enumerate() {
            let hi = (code >> 14) as usize;
            while cur_hi < hi && cur_hi + 1 < FLOP_DIR_LEN {
                cur_hi += 1;
                dir[cur_hi] = i as u32;
            }
            let packed = ((code & 0x3FFF) << 8) | u32::from(bucket);
            entries.push(packed);
        }
        let total = codes.len() as u32;
        for slot in &mut dir[(cur_hi + 1)..FLOP_DIR_LEN] {
            *slot = total;
        }

        Self {
            dir: dir.into_boxed_slice(),
            entries: entries.into_boxed_slice(),
        }
    }

    /** Returns the number of canonical flop entries stored in the table. */
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /** Returns `true` when no flop entries are stored. */
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /** Returns approximate heap payload bytes (`dir + entries`). */
    #[inline]
    pub fn ram_bytes(&self) -> usize {
        (self.dir.len() + self.entries.len()) * std::mem::size_of::<u32>()
    }

    /** Zero-allocation O(log k) canonical flop cluster lookup (`~15 ns`). */
    #[inline]
    pub fn lookup(&self, hole: [Card; 2], board: [Card; 3]) -> u8 {
        let code = canonical_flop_code(hole, board);
        let hi = (code >> 14) as usize;
        if hi + 1 >= self.dir.len() {
            return 0;
        }
        let start = self.dir[hi] as usize;
        let end = self.dir[hi + 1] as usize;
        if start >= end || end > self.entries.len() {
            return 0;
        }
        let target = (code & 0x3FFF) << 8;
        let slice = &self.entries[start..end];
        let pos = slice.partition_point(|&e| (e & !0xFF) < target);
        if pos < slice.len() && (slice[pos] & !0xFF) == target {
            (slice[pos] & 0xFF) as u8
        } else {
            0
        }
    }
}
