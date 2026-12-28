//! Bitboard helpers, precomputed jump/pawn attack tables, and slider attack lookup.
//!
//! Slider attacks use hardware BMI2 `_pext_u64` when running on an `x86_64` CPU that
//! reports `bmi2` support, with an exact pure-Rust Hyperbola Quintessence fallback.
//! Initialization is deterministic and thread-safe via `OnceLock`.

use std::sync::OnceLock;

use crate::types::{Color, Square};

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_B: u64 = FILE_A << 1;
pub const FILE_C: u64 = FILE_A << 2;
pub const FILE_D: u64 = FILE_A << 3;
pub const FILE_E: u64 = FILE_A << 4;
pub const FILE_F: u64 = FILE_A << 5;
pub const FILE_G: u64 = FILE_A << 6;
pub const FILE_H: u64 = FILE_A << 7;

pub const NOT_FILE_A: u64 = !FILE_A;
pub const NOT_FILE_H: u64 = !FILE_H;
pub const NOT_FILE_AB: u64 = !(FILE_A | FILE_B);
pub const NOT_FILE_GH: u64 = !(FILE_G | FILE_H);

pub const RANK_1: u64 = 0x0000_0000_0000_00FF;
pub const RANK_2: u64 = RANK_1 << 8;
pub const RANK_3: u64 = RANK_1 << 16;
pub const RANK_4: u64 = RANK_1 << 24;
pub const RANK_5: u64 = RANK_1 << 32;
pub const RANK_6: u64 = RANK_1 << 40;
pub const RANK_7: u64 = RANK_1 << 48;
pub const RANK_8: u64 = RANK_1 << 56;

const fn build_knight_attacks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        let mut att = 0u64;
        att |= (b & NOT_FILE_H) << 17;
        att |= (b & NOT_FILE_A) << 15;
        att |= (b & NOT_FILE_GH) << 10;
        att |= (b & NOT_FILE_AB) << 6;
        att |= (b & NOT_FILE_H) >> 15;
        att |= (b & NOT_FILE_A) >> 17;
        att |= (b & NOT_FILE_GH) >> 6;
        att |= (b & NOT_FILE_AB) >> 10;
        table[sq] = att;
        sq += 1;
    }
    table
}

const fn build_king_attacks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        let mut att = ((b & NOT_FILE_H) << 1) | ((b & NOT_FILE_A) >> 1);
        let row = b | att;
        att |= (row << 8) | (row >> 8);
        table[sq] = att;
        sq += 1;
    }
    table
}

const fn build_pawn_attacks() -> [[u64; 64]; 2] {
    let mut table = [[0u64; 64]; 2];
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        // White pawn attacks north-east and north-west.
        table[0][sq] = ((b & NOT_FILE_H) << 9) | ((b & NOT_FILE_A) << 7);
        // Black pawn attacks south-east and south-west.
        table[1][sq] = ((b & NOT_FILE_H) >> 7) | ((b & NOT_FILE_A) >> 9);
        sq += 1;
    }
    table
}

const fn build_rank_masks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let r = sq >> 3;
        table[sq] = (RANK_1 << (r * 8)) & !(1u64 << sq);
        sq += 1;
    }
    table
}

const fn build_file_masks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = sq & 7;
        table[sq] = (FILE_A << f) & !(1u64 << sq);
        sq += 1;
    }
    table
}

const fn build_diag_masks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = (sq & 7) as i32;
        let r = (sq >> 3) as i32;
        let diff = r - f;
        let mut mask = 0u64;
        let mut tr = 0i32;
        while tr < 8 {
            let tf = tr - diff;
            if tf >= 0 && tf < 8 {
                let idx = (tr * 8 + tf) as usize;
                if idx != sq {
                    mask |= 1u64 << idx;
                }
            }
            tr += 1;
        }
        table[sq] = mask;
        sq += 1;
    }
    table
}

const fn build_anti_diag_masks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = (sq & 7) as i32;
        let r = (sq >> 3) as i32;
        let sum = r + f;
        let mut mask = 0u64;
        let mut tr = 0i32;
        while tr < 8 {
            let tf = sum - tr;
            if tf >= 0 && tf < 8 {
                let idx = (tr * 8 + tf) as usize;
                if idx != sq {
                    mask |= 1u64 << idx;
                }
            }
            tr += 1;
        }
        table[sq] = mask;
        sq += 1;
    }
    table
}

const fn build_rook_pext_masks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = sq & 7;
        let r = sq >> 3;
        let edges =
            ((RANK_1 | RANK_8) & !(RANK_1 << (r * 8))) | ((FILE_A | FILE_H) & !(FILE_A << f));
        let full = (RANK_1 << (r * 8)) | (FILE_A << f);
        table[sq] = full & !edges & !(1u64 << sq);
        sq += 1;
    }
    table
}

const fn build_bishop_pext_masks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let edges = RANK_1 | RANK_8 | FILE_A | FILE_H;
    let diag = build_diag_masks();
    let anti = build_anti_diag_masks();
    let mut sq = 0;
    while sq < 64 {
        table[sq] = (diag[sq] | anti[sq]) & !edges;
        sq += 1;
    }
    table
}

pub const KNIGHT_ATTACKS: [u64; 64] = build_knight_attacks();
pub const KING_ATTACKS: [u64; 64] = build_king_attacks();
pub const PAWN_ATTACKS: [[u64; 64]; 2] = build_pawn_attacks();

const RANK_MASKS_EX: [u64; 64] = build_rank_masks();
const FILE_MASKS_EX: [u64; 64] = build_file_masks();
const DIAG_MASKS_EX: [u64; 64] = build_diag_masks();
const ANTI_DIAG_MASKS_EX: [u64; 64] = build_anti_diag_masks();

const ROOK_PEXT_MASKS: [u64; 64] = build_rook_pext_masks();
const BISHOP_PEXT_MASKS: [u64; 64] = build_bishop_pext_masks();

/// Exact raycast rook attacks (used for PEXT table generation and verification tests).
pub fn rook_attacks_slow(sq: usize, occ: u64) -> u64 {
    let f = (sq & 7) as i32;
    let r = (sq >> 3) as i32;
    let mut att = 0u64;
    const DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    for (df, dr) in DIRS {
        let mut cf = f + df;
        let mut cr = r + dr;
        while (0..8).contains(&cf) && (0..8).contains(&cr) {
            let b = 1u64 << (cr * 8 + cf);
            att |= b;
            if (occ & b) != 0 {
                break;
            }
            cf += df;
            cr += dr;
        }
    }
    att
}

/// Exact raycast bishop attacks (used for PEXT table generation and verification tests).
pub fn bishop_attacks_slow(sq: usize, occ: u64) -> u64 {
    let f = (sq & 7) as i32;
    let r = (sq >> 3) as i32;
    let mut att = 0u64;
    const DIRS: [(i32, i32); 4] = [(1, 1), (-1, 1), (1, -1), (-1, -1)];
    for (df, dr) in DIRS {
        let mut cf = f + df;
        let mut cr = r + dr;
        while (0..8).contains(&cf) && (0..8).contains(&cr) {
            let b = 1u64 << (cr * 8 + cf);
            att |= b;
            if (occ & b) != 0 {
                break;
            }
            cf += df;
            cr += dr;
        }
    }
    att
}

/// Pure-Rust Hyperbola Quintessence along a single line mask that excludes `sq`.
#[inline(always)]
fn line_attacks_hq(sq: usize, occ: u64, mask_ex: u64) -> u64 {
    let s = 1u64 << sq;
    let o = occ & mask_ex;
    let fwd = o.wrapping_sub(s);
    let rev = o
        .reverse_bits()
        .wrapping_sub(s.reverse_bits())
        .reverse_bits();
    (fwd ^ rev) & mask_ex
}

/// Exact pure-Rust rook attacks via Hyperbola Quintessence (no lookup tables required).
#[inline(always)]
pub fn rook_attacks_hq(sq: Square, occ: u64) -> u64 {
    let i = sq.index();
    line_attacks_hq(i, occ, RANK_MASKS_EX[i]) | line_attacks_hq(i, occ, FILE_MASKS_EX[i])
}

/// Exact pure-Rust bishop attacks via Hyperbola Quintessence (no lookup tables required).
#[inline(always)]
pub fn bishop_attacks_hq(sq: Square, occ: u64) -> u64 {
    let i = sq.index();
    line_attacks_hq(i, occ, DIAG_MASKS_EX[i]) | line_attacks_hq(i, occ, ANTI_DIAG_MASKS_EX[i])
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pext_u64_sw(src: u64, mut mask: u64) -> u64 {
    let mut res = 0u64;
    let mut bit = 1u64;
    while mask != 0 {
        let lsb = mask.isolate_lowest_one();
        if (src & lsb) != 0 {
            res |= bit;
        }
        mask ^= lsb;
        bit <<= 1;
    }
    res
}

#[cfg(target_arch = "x86_64")]
struct PextTables {
    rook_offsets: [u32; 64],
    bishop_offsets: [u32; 64],
    rook_attacks: Box<[u64]>,
    bishop_attacks: Box<[u64]>,
}

#[cfg(target_arch = "x86_64")]
impl PextTables {
    fn build() -> Self {
        let mut rook_offsets = [0u32; 64];
        let mut bishop_offsets = [0u32; 64];
        let mut rook_total = 0usize;
        let mut bishop_total = 0usize;

        for sq in 0..64 {
            rook_offsets[sq] = rook_total as u32;
            rook_total += 1usize << ROOK_PEXT_MASKS[sq].count_ones();
            bishop_offsets[sq] = bishop_total as u32;
            bishop_total += 1usize << BISHOP_PEXT_MASKS[sq].count_ones();
        }

        let mut rook_attacks = vec![0u64; rook_total].into_boxed_slice();
        let mut bishop_attacks = vec![0u64; bishop_total].into_boxed_slice();

        for sq in 0..64 {
            let rmask = ROOK_PEXT_MASKS[sq];
            let rbase = rook_offsets[sq] as usize;
            let mut subset = 0u64;
            loop {
                let idx = pext_u64_sw(subset, rmask) as usize;
                rook_attacks[rbase + idx] = rook_attacks_slow(sq, subset);
                subset = subset.wrapping_sub(rmask) & rmask;
                if subset == 0 {
                    break;
                }
            }

            let bmask = BISHOP_PEXT_MASKS[sq];
            let bbase = bishop_offsets[sq] as usize;
            subset = 0;
            loop {
                let idx = pext_u64_sw(subset, bmask) as usize;
                bishop_attacks[bbase + idx] = bishop_attacks_slow(sq, subset);
                subset = subset.wrapping_sub(bmask) & bmask;
                if subset == 0 {
                    break;
                }
            }
        }

        Self {
            rook_offsets,
            bishop_offsets,
            rook_attacks,
            bishop_attacks,
        }
    }
}

struct SliderBackend {
    #[cfg(target_arch = "x86_64")]
    pext: Option<PextTables>,
}

static SLIDERS: OnceLock<SliderBackend> = OnceLock::new();

#[inline(always)]
fn sliders() -> &'static SliderBackend {
    SLIDERS.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        let pext = if std::arch::is_x86_feature_detected!("bmi2") {
            Some(PextTables::build())
        } else {
            None
        };
        SliderBackend {
            #[cfg(target_arch = "x86_64")]
            pext,
        }
    })
}

/// Eagerly initializes slider attack tables (optional; first lookup also initializes safely).
pub fn init() {
    let _ = sliders();
}

/// Returns `true` if the active backend uses hardware BMI2 `_pext_u64`.
pub fn has_bmi2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        sliders().pext.is_some()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn pext_index(occ: u64, mask: u64) -> usize {
    core::arch::x86_64::_pext_u64(occ, mask) as usize
}

/// Returns rook attacks from `sq` given board occupancy `occ`.
#[inline(always)]
pub fn rook_attacks(sq: Square, occ: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if let Some(ref tbl) = sliders().pext {
        let i = sq.index();
        // SAFETY: `tbl` is only `Some` when `is_x86_feature_detected!("bmi2")` returned true.
        // `pext_index` is bounded by `1 << ROOK_PEXT_MASKS[i].count_ones()`, matching table size.
        let idx = unsafe { pext_index(occ, ROOK_PEXT_MASKS[i]) };
        return tbl.rook_attacks[tbl.rook_offsets[i] as usize + idx];
    }
    rook_attacks_hq(sq, occ)
}

/// Returns bishop attacks from `sq` given board occupancy `occ`.
#[inline(always)]
pub fn bishop_attacks(sq: Square, occ: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if let Some(ref tbl) = sliders().pext {
        let i = sq.index();
        // SAFETY: `tbl` is only `Some` when `is_x86_feature_detected!("bmi2")` returned true.
        // `pext_index` is bounded by `1 << BISHOP_PEXT_MASKS[i].count_ones()`, matching table size.
        let idx = unsafe { pext_index(occ, BISHOP_PEXT_MASKS[i]) };
        return tbl.bishop_attacks[tbl.bishop_offsets[i] as usize + idx];
    }
    bishop_attacks_hq(sq, occ)
}

/// Returns queen attacks from `sq` given board occupancy `occ`.
#[inline(always)]
pub fn queen_attacks(sq: Square, occ: u64) -> u64 {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

/// Returns knight attacks from `sq`.
#[inline(always)]
pub const fn knight_attacks(sq: Square) -> u64 {
    KNIGHT_ATTACKS[sq.index()]
}

/// Returns king attacks from `sq`.
#[inline(always)]
pub const fn king_attacks(sq: Square) -> u64 {
    KING_ATTACKS[sq.index()]
}

/// Returns squares attacked by a pawn of `color` standing on `sq`.
#[inline(always)]
pub const fn pawn_attacks(color: Color, sq: Square) -> u64 {
    PAWN_ATTACKS[color.index()][sq.index()]
}

/// Returns the combined attacks of all pawns of `color` in bitboard `pawns`.
#[inline(always)]
pub const fn pawn_attacks_bb(color: Color, pawns: u64) -> u64 {
    match color {
        Color::White => ((pawns & NOT_FILE_H) << 9) | ((pawns & NOT_FILE_A) << 7),
        Color::Black => ((pawns & NOT_FILE_H) >> 7) | ((pawns & NOT_FILE_A) >> 9),
    }
}

/// Pops and returns the least-significant set square from `bb`.
/// Caller must ensure `*bb != 0`.
#[inline(always)]
pub fn pop_lsb(bb: &mut u64) -> Square {
    debug_assert!(*bb != 0);
    let sq = bb.trailing_zeros() as u8;
    *bb &= *bb - 1;
    Square(sq)
}

/// Returns the least-significant set square in `bb` (caller must ensure `bb != 0`).
#[inline(always)]
pub const fn lsb(bb: u64) -> Square {
    Square(bb.trailing_zeros() as u8)
}

#[inline(always)]
pub const fn popcount(bb: u64) -> u32 {
    bb.count_ones()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_rand(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn slider_backends_match_exact_raycast() {
        init();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;

        let fixed_occs = [
            0u64,
            u64::MAX,
            RANK_1,
            RANK_8,
            FILE_A,
            FILE_H,
            RANK_1 | RANK_8 | FILE_A | FILE_H,
            0xAA55_AA55_AA55_AA55,
            0x55AA_55AA_55AA_55AA,
            0x0081_4224_1818_2442,
        ];

        for sq_idx in 0..64u8 {
            let sq = Square(sq_idx);
            let sq_bb = 1u64 << sq_idx;

            for &occ in &fixed_occs {
                for &o in &[occ, occ | sq_bb, occ & !sq_bb] {
                    let r_slow = rook_attacks_slow(sq_idx as usize, o);
                    let b_slow = bishop_attacks_slow(sq_idx as usize, o);
                    assert_eq!(
                        rook_attacks_hq(sq, o),
                        r_slow,
                        "HQ rook sq={sq_idx} occ={o:#x}"
                    );
                    assert_eq!(
                        bishop_attacks_hq(sq, o),
                        b_slow,
                        "HQ bishop sq={sq_idx} occ={o:#x}"
                    );
                    assert_eq!(
                        rook_attacks(sq, o),
                        r_slow,
                        "active rook sq={sq_idx} occ={o:#x}"
                    );
                    assert_eq!(
                        bishop_attacks(sq, o),
                        b_slow,
                        "active bishop sq={sq_idx} occ={o:#x}"
                    );
                    assert_eq!(queen_attacks(sq, o), r_slow | b_slow);
                }
            }

            // Single-bit occupancies on every square.
            for bit in 0..64 {
                let o = 1u64 << bit;
                let r_slow = rook_attacks_slow(sq_idx as usize, o);
                let b_slow = bishop_attacks_slow(sq_idx as usize, o);
                assert_eq!(rook_attacks_hq(sq, o), r_slow);
                assert_eq!(bishop_attacks_hq(sq, o), b_slow);
                assert_eq!(rook_attacks(sq, o), r_slow);
                assert_eq!(bishop_attacks(sq, o), b_slow);
            }

            // Sparse and dense pseudo-random occupancies.
            for _ in 0..128 {
                let r1 = next_rand(&mut rng);
                let r2 = next_rand(&mut rng);
                for &o in &[r1, r1 & r2, r1 & r2 & next_rand(&mut rng)] {
                    let r_slow = rook_attacks_slow(sq_idx as usize, o);
                    let b_slow = bishop_attacks_slow(sq_idx as usize, o);
                    assert_eq!(rook_attacks_hq(sq, o), r_slow);
                    assert_eq!(bishop_attacks_hq(sq, o), b_slow);
                    assert_eq!(rook_attacks(sq, o), r_slow);
                    assert_eq!(bishop_attacks(sq, o), b_slow);
                }
            }
        }
    }

    #[test]
    fn jump_and_pawn_attacks_edges() {
        assert_eq!(knight_attacks(Square(0)), (1 << 10) | (1 << 17));
        assert_eq!(knight_attacks(Square(7)), (1 << 13) | (1 << 22));
        assert_eq!(knight_attacks(Square(56)), (1 << 41) | (1 << 50));
        assert_eq!(knight_attacks(Square(63)), (1 << 46) | (1 << 53));
        assert_eq!(knight_attacks(Square(27)).count_ones(), 8);

        assert_eq!(king_attacks(Square(0)).count_ones(), 3);
        assert_eq!(king_attacks(Square(63)).count_ones(), 3);
        assert_eq!(king_attacks(Square(4)).count_ones(), 5);
        assert_eq!(king_attacks(Square(27)).count_ones(), 8);

        // Pawns on corners and files A/H must never wrap.
        assert_eq!(
            pawn_attacks(Color::White, Square::from_uci("a2").unwrap()),
            Square::from_uci("b3").unwrap().bb()
        );
        assert_eq!(
            pawn_attacks(Color::White, Square::from_uci("h2").unwrap()),
            Square::from_uci("g3").unwrap().bb()
        );
        assert_eq!(
            pawn_attacks(Color::White, Square::from_uci("a8").unwrap()),
            0
        );
        assert_eq!(
            pawn_attacks(Color::Black, Square::from_uci("a7").unwrap()),
            Square::from_uci("b6").unwrap().bb()
        );
        assert_eq!(
            pawn_attacks(Color::Black, Square::from_uci("h7").unwrap()),
            Square::from_uci("g6").unwrap().bb()
        );
        assert_eq!(
            pawn_attacks(Color::Black, Square::from_uci("h1").unwrap()),
            0
        );
        assert_eq!(
            pawn_attacks_bb(
                Color::White,
                Square::from_uci("a2").unwrap().bb() | Square::from_uci("h2").unwrap().bb()
            ),
            Square::from_uci("b3").unwrap().bb() | Square::from_uci("g3").unwrap().bb()
        );
    }
}
