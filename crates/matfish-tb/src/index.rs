//! Canonical symmetry folding and O(1) bijective indexing for all 5 tables.
//!
//! Pawnless tables fold White's king into the 10-square `D_4` triangle:
//! `a1, b1, c1, d1, b2, c2, d2, c3, d3, d4`.
//!
//! `KPK` folds White's pawn into files `a..=d` across ranks `2..=7` (`24` squares).
//!
//! `KBBK` canonicalizes bishop ordering `b1 < b2` into `2016` unordered pairs.

use crate::types::{apply_d4, flip_file, make_sq, sq_file, sq_rank};

/// The 10 canonical squares of the `D_4` triangle in fixed order.
pub const TRI_SQUARES: [u8; 10] = [
    make_sq(0, 0), // a1 (0)
    make_sq(1, 0), // b1 (1)
    make_sq(2, 0), // c1 (2)
    make_sq(3, 0), // d1 (3)
    make_sq(1, 1), // b2 (9)
    make_sq(2, 1), // c2 (10)
    make_sq(3, 1), // d2 (11)
    make_sq(2, 2), // c3 (18)
    make_sq(3, 2), // d3 (19)
    make_sq(3, 3), // d4 (27)
];

/// Map a square `0..64` to its triangle index `0..10`, or `255` if not in triangle.
pub const SQ_TO_TRI: [u8; 64] = {
    let mut lut = [255u8; 64];
    let mut i = 0usize;
    while i < 10 {
        lut[TRI_SQUARES[i] as usize] = i as u8;
        i += 1;
    }
    lut
};

/// Compute the deterministic `D_4` symmetry code mapping `wk` into `TRI_SQUARES`.
#[inline]
pub const fn wk_to_tri_sym(wk: u8) -> u8 {
    let mut f = sq_file(wk);
    let mut r = sq_rank(wk);
    let mut sym = 0u8;
    if f >= 4 {
        sym |= 1;
        f = 7 - f;
    }
    if r >= 4 {
        sym |= 2;
        r = 7 - r;
    }
    if r > f {
        sym |= 4;
    }
    sym
}

/// Number of unordered pairs of distinct squares `(b1, b2)` with `0 <= b1 < b2 < 64`.
pub const BISHOP_PAIRS: usize = 64 * 63 / 2; // 2016

/// Bijective pair index for `0 <= b1 < b2 < 64`.
#[inline]
pub const fn bishop_pair_index(b1: u8, b2: u8) -> usize {
    let (lo, hi) = if b1 < b2 {
        (b1 as usize, b2 as usize)
    } else {
        (b2 as usize, b1 as usize)
    };
    hi * (hi - 1) / 2 + lo
}

/// Precomputed lookup table mapping `0..2016` -> `(b1, b2)` with `b1 < b2`.
pub const PAIR_TO_BISHOPS: [(u8, u8); BISHOP_PAIRS] = {
    let mut lut = [(0u8, 0u8); BISHOP_PAIRS];
    let mut hi = 1u8;
    let mut idx = 0usize;
    while hi < 64 {
        let mut lo = 0u8;
        while lo < hi {
            lut[idx] = (lo, hi);
            idx += 1;
            lo += 1;
        }
        hi += 1;
    }
    lut
};

/// Exact table sizes (in 1-byte entries).
pub const KQK_SIZE: usize = 10 * 64 * 64 * 2; // 81,920
pub const KRK_SIZE: usize = 10 * 64 * 64 * 2; // 81,920
pub const KPK_SIZE: usize = 24 * 64 * 64 * 2; // 196,608
pub const KBBK_SIZE: usize = 10 * 64 * BISHOP_PAIRS * 2; // 2,580,480
pub const KBNK_SIZE: usize = 10 * 64 * 64 * 64 * 2; // 5,242,880

// ---- KQK / KRK (3-piece pawnless: wk, bk, p, stm) ----

/// Transpose a square across the `a1-h8` diagonal (`(file, rank) -> (rank, file)`).
#[inline]
pub const fn transpose_sq(sq: u8) -> u8 {
    make_sq(sq_rank(sq), sq_file(sq))
}

/// Canonicalize a 3-piece pawnless position into the `D_4` triangle with diagonal tie-breaking.
#[inline]
pub const fn canon_3piece_pawnless(wk: u8, bk: u8, p: u8) -> (usize, u8, u8) {
    let sym = wk_to_tri_sym(wk);
    let wk_t = apply_d4(wk, sym);
    let mut bk_t = apply_d4(bk, sym);
    let mut p_t = apply_d4(p, sym);
    if sq_file(wk_t) == sq_rank(wk_t) {
        let tbk = transpose_sq(bk_t);
        let tp = transpose_sq(p_t);
        if tbk < bk_t || (tbk == bk_t && tp < p_t) {
            bk_t = tbk;
            p_t = tp;
        }
    }
    (SQ_TO_TRI[wk_t as usize] as usize, bk_t, p_t)
}

#[inline]
pub const fn index_3piece_pawnless(wk: u8, bk: u8, p: u8, stm: usize) -> usize {
    let (wk_t, bk_t, p_t) = canon_3piece_pawnless(wk, bk, p);
    ((wk_t * 64 + bk_t as usize) * 64 + p_t as usize) * 2 + stm
}

#[inline]
pub const fn index_3piece_pawnless_canon(wk_tri: usize, bk: u8, p: u8, stm: usize) -> usize {
    ((wk_tri * 64 + bk as usize) * 64 + p as usize) * 2 + stm
}

#[inline]
pub const fn unindex_3piece_pawnless(idx: usize) -> (u8, u8, u8, usize) {
    let stm = idx & 1;
    let x = idx >> 1;
    let p = (x & 63) as u8;
    let x = x >> 6;
    let bk = (x & 63) as u8;
    let wk_tri = x >> 6;
    (TRI_SQUARES[wk_tri], bk, p, stm)
}

// ---- KPK (wk, bk, wp, stm) ----

/// Number of folded pawn squares (`a..d` x ranks `2..=7`).
pub const KPK_PAWN_SQUARES: usize = 24;

#[inline]
pub const fn kpk_pawn_index(wp: u8) -> usize {
    let r = sq_rank(wp);
    let f = sq_file(wp);
    debug_assert!(r >= 1 && r <= 6 && f <= 3);
    ((r - 1) * 4 + f) as usize
}

#[inline]
pub const fn kpk_index_to_pawn(p_idx: usize) -> u8 {
    let r = (p_idx / 4) as u8 + 1;
    let f = (p_idx % 4) as u8;
    make_sq(f, r)
}

#[inline]
pub const fn index_kpk(wk: u8, bk: u8, wp: u8, stm: usize) -> usize {
    let (wk_f, bk_f, wp_f) = if sq_file(wp) >= 4 {
        (flip_file(wk), flip_file(bk), flip_file(wp))
    } else {
        (wk, bk, wp)
    };
    let p_idx = kpk_pawn_index(wp_f);
    ((p_idx * 64 + wk_f as usize) * 64 + bk_f as usize) * 2 + stm
}

#[inline]
pub const fn unindex_kpk(idx: usize) -> (u8, u8, u8, usize) {
    let stm = idx & 1;
    let x = idx >> 1;
    let bk = (x & 63) as u8;
    let x = x >> 6;
    let wk = (x & 63) as u8;
    let p_idx = x >> 6;
    (wk, bk, kpk_index_to_pawn(p_idx), stm)
}

// ---- KBBK (wk, bk, b1, b2, stm) ----

#[inline]
pub const fn index_kbbk(wk: u8, bk: u8, b1: u8, b2: u8, stm: usize) -> usize {
    let sym = wk_to_tri_sym(wk);
    let wk_t = apply_d4(wk, sym);
    let mut bk_t = apply_d4(bk, sym);
    let b1_raw = apply_d4(b1, sym);
    let b2_raw = apply_d4(b2, sym);
    let (mut b1_t, mut b2_t) = if b1_raw < b2_raw {
        (b1_raw, b2_raw)
    } else {
        (b2_raw, b1_raw)
    };
    if sq_file(wk_t) == sq_rank(wk_t) {
        let tbk = transpose_sq(bk_t);
        let tb1_raw = transpose_sq(b1_t);
        let tb2_raw = transpose_sq(b2_t);
        let (tb1, tb2) = if tb1_raw < tb2_raw {
            (tb1_raw, tb2_raw)
        } else {
            (tb2_raw, tb1_raw)
        };
        if tbk < bk_t || (tbk == bk_t && tb1 < b1_t) || (tbk == bk_t && tb1 == b1_t && tb2 < b2_t) {
            bk_t = tbk;
            b1_t = tb1;
            b2_t = tb2;
        }
    }
    let pair = bishop_pair_index(b1_t, b2_t);
    ((SQ_TO_TRI[wk_t as usize] as usize * 64 + bk_t as usize) * BISHOP_PAIRS + pair) * 2 + stm
}

#[inline]
pub const fn unindex_kbbk(idx: usize) -> (u8, u8, u8, u8, usize) {
    let stm = idx & 1;
    let x = idx >> 1;
    let pair = x % BISHOP_PAIRS;
    let x = x / BISHOP_PAIRS;
    let bk = (x & 63) as u8;
    let wk_tri = x >> 6;
    let (b1, b2) = PAIR_TO_BISHOPS[pair];
    (TRI_SQUARES[wk_tri], bk, b1, b2, stm)
}

// ---- KBNK (wk, bk, b, n, stm) ----

#[inline]
pub const fn index_kbnk(wk: u8, bk: u8, b: u8, n: u8, stm: usize) -> usize {
    let sym = wk_to_tri_sym(wk);
    let wk_t = apply_d4(wk, sym);
    let mut bk_t = apply_d4(bk, sym);
    let mut b_t = apply_d4(b, sym);
    let mut n_t = apply_d4(n, sym);
    if sq_file(wk_t) == sq_rank(wk_t) {
        let tbk = transpose_sq(bk_t);
        let tb = transpose_sq(b_t);
        let tn = transpose_sq(n_t);
        if tbk < bk_t || (tbk == bk_t && tb < b_t) || (tbk == bk_t && tb == b_t && tn < n_t) {
            bk_t = tbk;
            b_t = tb;
            n_t = tn;
        }
    }
    (((SQ_TO_TRI[wk_t as usize] as usize * 64 + bk_t as usize) * 64 + b_t as usize) * 64
        + n_t as usize)
        * 2
        + stm
}

#[inline]
pub const fn unindex_kbnk(idx: usize) -> (u8, u8, u8, u8, usize) {
    let stm = idx & 1;
    let x = idx >> 1;
    let n = (x & 63) as u8;
    let x = x >> 6;
    let b = (x & 63) as u8;
    let x = x >> 6;
    let bk = (x & 63) as u8;
    let wk_tri = x >> 6;
    (TRI_SQUARES[wk_tri], bk, b, n, stm)
}
