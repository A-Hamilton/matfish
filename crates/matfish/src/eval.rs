//! Clean-room tapered middlegame/endgame evaluation for `matfish`.
//!
//! Pure integer arithmetic, zero heap allocations, zero `unsafe`, and no
//! external dependencies. Score is always returned in centipawns from
//! `pos.side_to_move()`'s perspective, clamped strictly inside
//! `(-SCORE_MATE_IN_MAX, SCORE_MATE_IN_MAX)`.

use crate::position::Position;
use crate::types::{Color, Piece, SCORE_MATE_IN_MAX, Square};

const MAX_PHASE: i32 = 24;
const MAX_EVAL: i32 = SCORE_MATE_IN_MAX - 1;

const PHASE_INC: [i32; 6] = [0, 1, 1, 2, 4, 0];

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_B: u64 = FILE_A << 1;
const FILE_G: u64 = FILE_A << 6;
const FILE_H: u64 = FILE_A << 7;

// Little-endian bitboard layout: a1=bit 0 (dark), b1=bit 1 (light), a8=bit 56 (light).
const LIGHT_SQUARES: u64 = 0x55AA_55AA_55AA_55AA;
const DARK_SQUARES: u64 = 0xAA55_AA55_AA55_AA55;

const FILES: [u64; 8] = [
    FILE_A,
    FILE_A << 1,
    FILE_A << 2,
    FILE_A << 3,
    FILE_A << 4,
    FILE_A << 5,
    FILE_A << 6,
    FILE_A << 7,
];

const ADJACENT_FILES: [u64; 8] = build_adjacent_files();
const RANK_MASKS: [u64; 64] = build_rank_masks();
const FILE_MASKS: [u64; 64] = build_file_masks();
const DIAG_MASKS: [u64; 64] = build_diag_masks();
const ANTI_DIAG_MASKS: [u64; 64] = build_anti_diag_masks();
const KNIGHT_ATTACKS: [u64; 64] = build_knight_attacks();
const KING_ATTACKS: [u64; 64] = build_king_attacks();
const WHITE_PASSED_MASKS: [u64; 64] = build_passed_masks(true);
const BLACK_PASSED_MASKS: [u64; 64] = build_passed_masks(false);
const WHITE_AHEAD_FILE_MASKS: [u64; 64] = build_ahead_file_masks(true);
const BLACK_AHEAD_FILE_MASKS: [u64; 64] = build_ahead_file_masks(false);
const RANK_ATTACKS: [[u8; 64]; 8] = build_rank_attacks();

const fn build_adjacent_files() -> [u64; 8] {
    let mut out = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        if f > 0 {
            out[f] |= FILES[f - 1];
        }
        if f < 7 {
            out[f] |= FILES[f + 1];
        }
        f += 1;
    }
    out
}

const fn build_rank_masks() -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let r = sq >> 3;
        out[sq] = 0xFFu64 << (r * 8);
        sq += 1;
    }
    out
}

const fn build_file_masks() -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        out[sq] = FILES[sq & 7];
        sq += 1;
    }
    out
}

const fn build_diag_masks() -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let r0 = (sq >> 3) as i32;
        let f0 = (sq & 7) as i32;
        let key = r0 - f0;
        let mut mask = 0u64;
        let mut t = 0;
        while t < 64 {
            let r = t >> 3;
            let f = t & 7;
            if r - f == key {
                mask |= 1u64 << t;
            }
            t += 1;
        }
        out[sq] = mask;
        sq += 1;
    }
    out
}

const fn build_anti_diag_masks() -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let r0 = (sq >> 3) as i32;
        let f0 = (sq & 7) as i32;
        let key = r0 + f0;
        let mut mask = 0u64;
        let mut t = 0;
        while t < 64 {
            let r = t >> 3;
            let f = t & 7;
            if r + f == key {
                mask |= 1u64 << t;
            }
            t += 1;
        }
        out[sq] = mask;
        sq += 1;
    }
    out
}

const fn build_knight_attacks() -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        let mut a = 0u64;
        a |= (b & !FILE_A) << 15;
        a |= (b & !FILE_H) << 17;
        a |= (b & !(FILE_A | FILE_B)) << 6;
        a |= (b & !(FILE_G | FILE_H)) << 10;
        a |= (b & !FILE_H) >> 15;
        a |= (b & !FILE_A) >> 17;
        a |= (b & !(FILE_G | FILE_H)) >> 6;
        a |= (b & !(FILE_A | FILE_B)) >> 10;
        out[sq] = a;
        sq += 1;
    }
    out
}

const fn build_king_attacks() -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        let mut a = 0u64;
        let east = (b & !FILE_H) << 1;
        let west = (b & !FILE_A) >> 1;
        a |= east | west;
        let row = b | a;
        a |= (row << 8) | (row >> 8);
        out[sq] = a;
        sq += 1;
    }
    out
}

const fn build_passed_masks(is_white: bool) -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = sq & 7;
        let r = sq >> 3;
        let span = FILES[f] | ADJACENT_FILES[f];
        let ranks = if is_white {
            if r >= 7 { 0 } else { !0u64 << ((r + 1) * 8) }
        } else if r == 0 {
            0
        } else {
            (1u64 << (r * 8)) - 1
        };
        out[sq] = span & ranks;
        sq += 1;
    }
    out
}

const fn build_ahead_file_masks(is_white: bool) -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = sq & 7;
        let r = sq >> 3;
        let ranks = if is_white {
            if r >= 7 { 0 } else { !0u64 << ((r + 1) * 8) }
        } else if r == 0 {
            0
        } else {
            (1u64 << (r * 8)) - 1
        };
        out[sq] = FILES[f] & ranks;
        sq += 1;
    }
    out
}

const fn build_rank_attacks() -> [[u8; 64]; 8] {
    let mut out = [[0u8; 64]; 8];
    let mut f = 0;
    while f < 8 {
        let mut inner = 0;
        while inner < 64 {
            let occ = (inner as u8) << 1;
            let mut att = 0u8;
            let mut x = f + 1;
            while x < 8 {
                let bit = 1u8 << x;
                att |= bit;
                if (occ & bit) != 0 {
                    break;
                }
                x += 1;
            }
            if f > 0 {
                let mut x = f - 1;
                loop {
                    let bit = 1u8 << x;
                    att |= bit;
                    if (occ & bit) != 0 || x == 0 {
                        break;
                    }
                    x -= 1;
                }
            }
            out[f][inner] = att;
            inner += 1;
        }
        f += 1;
    }
    out
}

// Original tapered material values (centipawns), indexed by `Piece::index()`.
const MG_VALUE: [i32; 6] = [85, 325, 340, 490, 980, 0];
const EG_VALUE: [i32; 6] = [100, 295, 310, 525, 940, 0];

// Positional bonuses/penalties.
const BISHOP_PAIR_MG: i32 = 30;
const BISHOP_PAIR_EG: i32 = 50;

const DOUBLED_PAWN_MG: i32 = -12;
const DOUBLED_PAWN_EG: i32 = -20;

const ISOLATED_PAWN_MG: i32 = -14;
const ISOLATED_PAWN_EG: i32 = -16;

// Indexed by relative rank (0 = own back rank, 7 = promotion rank).
const PASSED_PAWN_MG: [i32; 8] = [0, 6, 12, 22, 40, 68, 105, 0];
const PASSED_PAWN_EG: [i32; 8] = [0, 12, 22, 38, 66, 110, 165, 0];
const PROTECTED_PASSER_MG: [i32; 8] = [0, 0, 6, 10, 18, 30, 48, 0];
const PROTECTED_PASSER_EG: [i32; 8] = [0, 0, 10, 18, 30, 50, 80, 0];
const CONNECTED_PAWN_MG: [i32; 8] = [0, 4, 6, 8, 12, 20, 32, 0];
const CONNECTED_PAWN_EG: [i32; 8] = [0, 3, 5, 8, 14, 26, 44, 0];

const KNIGHT_OUTPOST_CENTER_MG: i32 = 28;
const KNIGHT_OUTPOST_CENTER_EG: i32 = 18;
const KNIGHT_OUTPOST_FLANK_MG: i32 = 14;
const KNIGHT_OUTPOST_FLANK_EG: i32 = 8;

const ROOK_OPEN_FILE_MG: i32 = 24;
const ROOK_OPEN_FILE_EG: i32 = 14;
const ROOK_SEMI_OPEN_FILE_MG: i32 = 12;
const ROOK_SEMI_OPEN_FILE_EG: i32 = 8;
const ROOK_ON_7TH_MG: i32 = 22;
const ROOK_ON_7TH_EG: i32 = 34;

// Pawn-shield bonuses/penalties checked on relative ranks 2, 3, and 4 only.
const SHIELD_RANK2_CENTER_MG: i32 = 16;
const SHIELD_RANK2_SIDE_MG: i32 = 12;
const SHIELD_RANK3_CENTER_MG: i32 = 10;
const SHIELD_RANK3_SIDE_MG: i32 = 8;
const SHIELD_RANK4_MG: i32 = 3;
const SHIELD_RANK2_ADJ_K2_MG: i32 = 4;
const SHIELD_ADVANCED_GAP_MG: i32 = -6;
const SHIELD_SEMI_OPEN_FILE_MG: i32 = -12;
const SHIELD_OPEN_FILE_MG: i32 = -22;

// Safe-square mobility bonuses (excluding own occupancy and enemy pawn attacks).
const KNIGHT_MOB_MG: [i32; 9] = [-30, -18, -6, 2, 10, 16, 22, 26, 28];
const KNIGHT_MOB_EG: [i32; 9] = [-36, -22, -8, 2, 10, 16, 22, 26, 28];

const BISHOP_MOB_MG: [i32; 14] = [-32, -18, -6, 4, 12, 19, 25, 30, 34, 37, 39, 41, 42, 43];
const BISHOP_MOB_EG: [i32; 14] = [-38, -22, -8, 4, 13, 21, 28, 34, 39, 43, 46, 48, 50, 51];

const ROOK_MOB_MG: [i32; 15] = [-20, -12, -5, 1, 6, 11, 15, 19, 22, 25, 28, 30, 32, 34, 35];
const ROOK_MOB_EG: [i32; 15] = [-28, -16, -6, 2, 9, 16, 22, 27, 32, 36, 40, 43, 46, 48, 50];

const QUEEN_MOB_MG: [i32; 28] = [
    -30, -24, -18, -13, -8, -4, -1, 1, 3, 5, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 20,
    21, 21, 21, 21,
];
const QUEEN_MOB_EG: [i32; 28] = [
    -44, -36, -28, -21, -14, -8, -3, 1, 5, 9, 13, 17, 20, 23, 26, 28, 30, 32, 34, 35, 36, 37, 38,
    39, 40, 40, 41, 41,
];

// Non-linear king-zone danger curve (MG-dominant), indexed by capped attack units.
const KING_ATTACK_BONUS_MG: [i32; 25] = [
    0, 0, 4, 9, 16, 25, 36, 49, 64, 80, 98, 118, 139, 162, 186, 210, 234, 258, 280, 300, 318, 334,
    348, 360, 370,
];
const KNIGHT_KING_ATTACK: i32 = 2;
const BISHOP_KING_ATTACK: i32 = 2;
const ROOK_KING_ATTACK: i32 = 3;
const QUEEN_KING_ATTACK: i32 = 5;

// Threat & tension bonuses (pure bitboard ops).
const THREAT_PAWN_MINOR_MG: i32 = 32;
const THREAT_PAWN_MINOR_EG: i32 = 24;
const THREAT_PAWN_ROOK_MG: i32 = 44;
const THREAT_PAWN_ROOK_EG: i32 = 32;
const THREAT_PAWN_QUEEN_MG: i32 = 52;
const THREAT_PAWN_QUEEN_EG: i32 = 38;

const THREAT_MINOR_ROOK_MG: i32 = 24;
const THREAT_MINOR_ROOK_EG: i32 = 18;
const THREAT_MINOR_QUEEN_MG: i32 = 30;
const THREAT_MINOR_QUEEN_EG: i32 = 22;
const THREAT_ROOK_QUEEN_MG: i32 = 26;
const THREAT_ROOK_QUEEN_EG: i32 = 20;

const THREAT_HANGING_PAWN_MG: i32 = 5;
const THREAT_HANGING_PAWN_EG: i32 = 6;
const THREAT_HANGING_MINOR_MG: i32 = 7;
const THREAT_HANGING_MINOR_EG: i32 = 8;
const THREAT_HANGING_ROOK_MG: i32 = 11;
const THREAT_HANGING_ROOK_EG: i32 = 13;
const THREAT_HANGING_QUEEN_MG: i32 = 15;
const THREAT_HANGING_QUEEN_EG: i32 = 17;

const THREAT_WEAK_MINOR_MG: i32 = 5;
const THREAT_WEAK_MINOR_EG: i32 = 6;

// All piece-square tables are laid out from rank 8 (index 0..8) down to rank 1 (index 56..64).
// White mirrors vertically via `sq ^ 56`; Black indexes `sq` directly, guaranteeing exact
// vertical-mirror symmetry between colors: white(sq) == black(sq ^ 56).
#[rustfmt::skip]
const MG_PST: [[i32; 64]; 6] = [
    // Pawn
    [
          0,   0,   0,   0,   0,   0,   0,   0,
         52,  60,  58,  66,  66,  58,  60,  52,
         18,  20,  26,  34,  34,  26,  20,  18,
          6,   8,  14,  26,  26,  14,   8,   6,
         -2,   2,   8,  22,  22,   8,   2,  -2,
         -4,  -2,   2,   8,   8,   2,  -2,  -4,
         -8,   2,   4, -14, -14,   4,   2,  -8,
          0,   0,   0,   0,   0,   0,   0,   0,
    ],
    // Knight
    [
        -48, -32, -24, -20, -20, -24, -32, -48,
        -32, -16,  -2,   4,   4,  -2, -16, -32,
        -22,   2,  14,  20,  20,  14,   2, -22,
        -18,   6,  20,  28,  28,  20,   6, -18,
        -18,   4,  18,  24,  24,  18,   4, -18,
        -22,   2,  12,  16,  16,  12,   2, -22,
        -34, -18,  -4,   2,   2,  -4, -18, -34,
        -50, -34, -26, -22, -22, -26, -34, -50,
    ],
    // Bishop
    [
        -20, -10, -12, -10, -10, -12, -10, -20,
        -10,   4,   2,   4,   4,   2,   4, -10,
         -8,   6,  14,  14,  14,  14,   6,  -8,
         -8,   8,  12,  18,  18,  12,   8,  -8,
         -8,   6,  12,  16,  16,  12,   6,  -8,
         -8,  10,  12,  12,  12,  12,  10,  -8,
        -10,  14,   6,   6,   6,   6,  14, -10,
        -20, -10, -10, -10, -10, -10, -10, -20,
    ],
    // Rook
    [
          2,   6,   8,  10,  10,   8,   6,   2,
         16,  20,  22,  26,  26,  22,  20,  16,
         -4,   2,   4,   6,   6,   4,   2,  -4,
         -6,   0,   2,   4,   4,   2,   0,  -6,
         -8,  -2,   0,   2,   2,   0,  -2,  -8,
         -8,  -2,   0,   2,   2,   0,  -2,  -8,
         -8,   0,   2,   4,   4,   2,   0,  -8,
         -4,   0,   6,  10,  10,   6,   0,  -4,
    ],
    // Queen
    [
        -18, -12,  -8,  -4,  -4,  -8, -12, -18,
        -10,  -4,   2,   4,   4,   2,  -4, -10,
         -8,   0,   6,   8,   8,   6,   0,  -8,
         -4,   2,   6,  10,  10,   6,   2,  -4,
         -4,   2,   6,  10,  10,   6,   2,  -4,
         -8,   2,   4,   6,   6,   4,   2,  -8,
        -10,  -2,   2,   2,   2,   2,  -2, -10,
        -16, -10,  -6,   0,   0,  -6, -10, -16,
    ],
    // King
    [
        -40, -48, -48, -56, -56, -48, -48, -40,
        -38, -44, -44, -52, -52, -44, -44, -38,
        -34, -40, -40, -48, -48, -40, -40, -34,
        -28, -34, -36, -44, -44, -36, -34, -28,
        -20, -26, -28, -34, -34, -28, -26, -20,
        -10, -16, -20, -24, -24, -20, -16, -10,
         12,  14,   0,  -8,  -8,   0,  14,  12,
         16,  22,  24,  -2,  -2,  10,  30,  18,
    ],
];

#[rustfmt::skip]
const EG_PST: [[i32; 64]; 6] = [
    // Pawn
    [
          0,   0,   0,   0,   0,   0,   0,   0,
        125, 130, 128, 134, 134, 128, 130, 125,
         74,  76,  72,  74,  74,  72,  76,  74,
         44,  44,  40,  38,  38,  40,  44,  44,
         22,  20,  16,  14,  14,  16,  20,  22,
          8,   6,   4,   2,   2,   4,   6,   8,
          2,   2,   0,   0,   0,   0,   2,   2,
          0,   0,   0,   0,   0,   0,   0,   0,
    ],
    // Knight
    [
        -36, -24, -18, -14, -14, -18, -24, -36,
        -24, -12,  -2,   4,   4,  -2, -12, -24,
        -16,   0,  10,  14,  14,  10,   0, -16,
        -12,   4,  14,  20,  20,  14,   4, -12,
        -12,   4,  14,  20,  20,  14,   4, -12,
        -16,   0,  10,  14,  14,  10,   0, -16,
        -24, -12,  -2,   4,   4,  -2, -12, -24,
        -36, -24, -18, -14, -14, -18, -24, -36,
    ],
    // Bishop
    [
        -18, -10,  -8,  -6,  -6,  -8, -10, -18,
        -10,  -2,   2,   4,   4,   2,  -2, -10,
         -6,   2,   8,  10,  10,   8,   2,  -6,
         -6,   4,  10,  14,  14,  10,   4,  -6,
         -6,   4,  10,  14,  14,  10,   4,  -6,
         -6,   2,   8,  10,  10,   8,   2,  -6,
        -10,  -2,   2,   4,   4,   2,  -2, -10,
        -18, -10,  -8,  -6,  -6,  -8, -10, -18,
    ],
    // Rook
    [
          8,  10,  12,  12,  12,  12,  10,   8,
         16,  18,  20,  22,  22,  20,  18,  16,
          4,   6,   8,  10,  10,   8,   6,   4,
          2,   4,   6,   8,   8,   6,   4,   2,
          0,   2,   4,   6,   6,   4,   2,   0,
         -2,   0,   2,   4,   4,   2,   0,  -2,
         -6,  -4,  -2,   0,   0,  -2,  -4,  -6,
         -8,  -6,  -4,  -2,  -2,  -4,  -6,  -8,
    ],
    // Queen
    [
        -24, -16, -12,  -8,  -8, -12, -16, -24,
        -14,  -6,   0,   4,   4,   0,  -6, -14,
        -10,   0,   8,  14,  14,   8,   0, -10,
         -8,   4,  14,  20,  20,  14,   4,  -8,
         -8,   4,  14,  20,  20,  14,   4,  -8,
        -10,   0,   8,  14,  14,   8,   0, -10,
        -14,  -6,   0,   4,   4,   0,  -6, -14,
        -24, -16, -12,  -8,  -8, -12, -16, -24,
    ],
    // King
    [
        -42, -28, -18, -14, -14, -18, -28, -42,
        -26, -10,   0,   6,   6,   0, -10, -26,
        -18,   0,  14,  20,  20,  14,   0, -18,
        -14,   6,  20,  30,  30,  20,   6, -14,
        -14,   6,  20,  30,  30,  20,   6, -14,
        -18,   0,  14,  20,  20,  14,   0, -18,
        -26, -10,   0,   6,   6,   0, -10, -26,
        -44, -30, -20, -14, -14, -20, -30, -44,
    ],
];

#[inline(always)]
const fn pst_index(color: Color, sq: usize) -> usize {
    match color {
        Color::White => sq ^ 56,
        Color::Black => sq,
    }
}

#[inline(always)]
const fn rel_rank(color: Color, sq: usize) -> usize {
    let r = sq >> 3;
    match color {
        Color::White => r,
        Color::Black => 7 - r,
    }
}

#[inline(always)]
const fn pawn_attacks(color: Color, pawns: u64) -> u64 {
    match color {
        Color::White => ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9),
        Color::Black => ((pawns & !FILE_H) >> 7) | ((pawns & !FILE_A) >> 9),
    }
}

#[inline(always)]
fn line_attacks_bswap(slider: u64, occ: u64, mask: u64) -> u64 {
    let t = occ & mask & !slider;
    let forward = t.wrapping_sub(slider);
    let reverse = t
        .swap_bytes()
        .wrapping_sub(slider.swap_bytes())
        .swap_bytes();
    (forward ^ reverse) & mask
}

#[inline(always)]
fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let slider = 1u64 << sq;
    line_attacks_bswap(slider, occ, DIAG_MASKS[sq])
        | line_attacks_bswap(slider, occ, ANTI_DIAG_MASKS[sq])
}

#[inline(always)]
fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let slider = 1u64 << sq;
    let rank_shift = sq & 56;
    let occ_inner = ((occ >> (rank_shift + 1)) & 0x3F) as usize;
    let rank_att = (RANK_ATTACKS[sq & 7][occ_inner] as u64) << rank_shift;
    rank_att | line_attacks_bswap(slider, occ, FILE_MASKS[sq])
}

#[inline(always)]
const fn rel_rank_mask(color: Color, rr: usize) -> u64 {
    let r = match color {
        Color::White => rr,
        Color::Black => 7 - rr,
    };
    0xFFu64 << (r * 8)
}

#[inline(always)]
const fn king_ring(opp_color: Color, opp_ksq: usize) -> (u64, u64) {
    if opp_ksq >= 64 {
        return (0, 0);
    }
    let inner = KING_ATTACKS[opp_ksq] | (1u64 << opp_ksq);
    // Extend one rank toward the attacker's side (away from opponent's back rank).
    let ext = match opp_color {
        Color::Black => inner | (inner >> 8),
        Color::White => inner | (inner << 8),
    };
    (inner, ext)
}

#[inline(always)]
fn eval_pawn_shield(color: Color, ksq: usize, own_pawns: u64, opp_pawns: u64) -> i32 {
    let kr = rel_rank(color, ksq);
    if kr > 1 {
        return 0;
    }

    let kfile = ksq & 7;
    let center_file = kfile.clamp(1, 6);
    // Only credit shield pawns on relative ranks 2, 3, and 4 (never ranks 5-7).
    let r2_mask = rel_rank_mask(color, 1);
    let r3_mask = rel_rank_mask(color, 2);
    let r4_mask = rel_rank_mask(color, 3);

    let mut bonus = 0;
    let mut df = 0;
    while df < 3 {
        let f = center_file + df - 1;
        let fmask = FILES[f];
        let own_f = own_pawns & fmask;
        if kr == 0 && (own_f & r2_mask) != 0 {
            bonus += if df == 1 {
                SHIELD_RANK2_CENTER_MG
            } else {
                SHIELD_RANK2_SIDE_MG
            };
        } else if (own_f & r3_mask) != 0 {
            bonus += if df == 1 {
                SHIELD_RANK3_CENTER_MG
            } else {
                SHIELD_RANK3_SIDE_MG
            };
        } else if (own_f & r4_mask) != 0 {
            bonus += SHIELD_RANK4_MG;
        } else if own_f == 0 {
            bonus += if (opp_pawns & fmask) == 0 {
                SHIELD_OPEN_FILE_MG
            } else {
                SHIELD_SEMI_OPEN_FILE_MG
            };
        } else if kr == 1 && (own_f & r2_mask) != 0 {
            bonus += SHIELD_RANK2_ADJ_K2_MG;
        } else {
            // Own pawn pushed past rank 4 leaves the king exposed.
            bonus += SHIELD_ADVANCED_GAP_MG;
        }
        df += 1;
    }
    bonus
}

#[inline(always)]
fn eval_threats(
    opp_pieces: &[u64; 6],
    own_all_att: u64,
    opp_all_att: u64,
    own_pawn_att: u64,
    opp_pawn_att: u64,
    own_minor_att: u64,
    own_rook_att: u64,
) -> (i32, i32) {
    let opp_pawns = opp_pieces[Piece::Pawn.index()];
    let opp_minors = opp_pieces[Piece::Knight.index()] | opp_pieces[Piece::Bishop.index()];
    let opp_rooks = opp_pieces[Piece::Rook.index()];
    let opp_queens = opp_pieces[Piece::Queen.index()];

    let mut mg = 0i32;
    let mut eg = 0i32;

    // Enemy non-pawn pieces attacked by our pawns.
    let pm = (own_pawn_att & opp_minors).count_ones() as i32;
    let pr = (own_pawn_att & opp_rooks).count_ones() as i32;
    let pq = (own_pawn_att & opp_queens).count_ones() as i32;
    mg += pm * THREAT_PAWN_MINOR_MG + pr * THREAT_PAWN_ROOK_MG + pq * THREAT_PAWN_QUEEN_MG;
    eg += pm * THREAT_PAWN_MINOR_EG + pr * THREAT_PAWN_ROOK_EG + pq * THREAT_PAWN_QUEEN_EG;

    // Lower-value pieces attacking higher-value pieces.
    let mr = (own_minor_att & opp_rooks).count_ones() as i32;
    let mq = (own_minor_att & opp_queens).count_ones() as i32;
    let rq = (own_rook_att & opp_queens).count_ones() as i32;
    mg += mr * THREAT_MINOR_ROOK_MG + mq * THREAT_MINOR_QUEEN_MG + rq * THREAT_ROOK_QUEEN_MG;
    eg += mr * THREAT_MINOR_ROOK_EG + mq * THREAT_MINOR_QUEEN_EG + rq * THREAT_ROOK_QUEEN_EG;

    // Hanging enemy pieces (attacked by us, undefended by any enemy piece/pawn).
    let hanging = own_all_att & !opp_all_att;
    let hp = (hanging & opp_pawns).count_ones() as i32;
    let hm = (hanging & opp_minors).count_ones() as i32;
    let hr = (hanging & opp_rooks).count_ones() as i32;
    let hq = (hanging & opp_queens).count_ones() as i32;
    mg += hp * THREAT_HANGING_PAWN_MG
        + hm * THREAT_HANGING_MINOR_MG
        + hr * THREAT_HANGING_ROOK_MG
        + hq * THREAT_HANGING_QUEEN_MG;
    eg += hp * THREAT_HANGING_PAWN_EG
        + hm * THREAT_HANGING_MINOR_EG
        + hr * THREAT_HANGING_ROOK_EG
        + hq * THREAT_HANGING_QUEEN_EG;

    // Lightly-defended tension: enemy minors attacked by us, defended, not pawn-defended.
    let weak_minors = (opp_minors & own_all_att & opp_all_att & !opp_pawn_att).count_ones() as i32;
    mg += weak_minors * THREAT_WEAK_MINOR_MG;
    eg += weak_minors * THREAT_WEAK_MINOR_EG;

    (mg, eg)
}

struct SideEval {
    mg: i32,
    eg: i32,
    phase: i32,
    all_att: u64,
    minor_att: u64,
    rook_att: u64,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_side(
    color: Color,
    own_pieces: &[u64; 6],
    own_pawns: u64,
    opp_pawns: u64,
    own_pawn_att: u64,
    opp_pawn_att: u64,
    own_occ: u64,
    all_occ: u64,
    own_ksq: usize,
    opp_ksq: usize,
) -> SideEval {
    let mut mg = 0i32;
    let mut eg = 0i32;
    let mut phase = 0i32;

    let safe_mask = !(own_occ | opp_pawn_att);
    let (opp_king_inner, opp_king_ext) = king_ring(color.flip(), opp_ksq);
    let mut king_attack_units = 0i32;

    let mut minor_att = 0u64;
    let mut rook_att_all = 0u64;
    let mut queen_att_all = 0u64;

    // Pawns: material, PST, passed (+ rank-scaled protected), connected, isolated.
    let mut bb = own_pawns;
    let passed_table = match color {
        Color::White => &WHITE_PASSED_MASKS,
        Color::Black => &BLACK_PASSED_MASKS,
    };
    let ahead_table = match color {
        Color::White => &WHITE_AHEAD_FILE_MASKS,
        Color::Black => &BLACK_AHEAD_FILE_MASKS,
    };
    while bb != 0 {
        let sq = bb.trailing_zeros() as usize;
        let sq_bb = 1u64 << sq;
        bb &= bb - 1;
        let idx = pst_index(color, sq);
        mg += MG_VALUE[Piece::Pawn.index()] + MG_PST[Piece::Pawn.index()][idx];
        eg += EG_VALUE[Piece::Pawn.index()] + EG_PST[Piece::Pawn.index()][idx];

        let f = sq & 7;
        let rr = rel_rank(color, sq);
        let defended = (own_pawn_att & sq_bb) != 0;
        let phalanx = (own_pawns & RANK_MASKS[sq] & ADJACENT_FILES[f]) != 0;

        if (own_pawns & ADJACENT_FILES[f]) == 0 {
            mg += ISOLATED_PAWN_MG;
            eg += ISOLATED_PAWN_EG;
        } else if defended || phalanx {
            mg += CONNECTED_PAWN_MG[rr];
            eg += CONNECTED_PAWN_EG[rr];
        }

        // Only score the front-most pawn of a file as passed to avoid double-counting.
        if (opp_pawns & passed_table[sq]) == 0 && (own_pawns & ahead_table[sq]) == 0 {
            mg += PASSED_PAWN_MG[rr];
            eg += PASSED_PAWN_EG[rr];
            if defended {
                mg += PROTECTED_PASSER_MG[rr];
                eg += PROTECTED_PASSER_EG[rr];
            }
        }
    }

    // Doubled pawn penalty per file (extra pawns beyond the first).
    let mut f = 0;
    while f < 8 {
        let cnt = (own_pawns & FILES[f]).count_ones() as i32;
        if cnt > 1 {
            let extra = cnt - 1;
            mg += extra * DOUBLED_PAWN_MG;
            eg += extra * DOUBLED_PAWN_EG;
        }
        f += 1;
    }

    // Knights: material, PST, outposts, safe mobility, king-zone pressure.
    let mut knights = own_pieces[Piece::Knight.index()];
    while knights != 0 {
        let sq = knights.trailing_zeros() as usize;
        let sq_bb = 1u64 << sq;
        knights &= knights - 1;
        let idx = pst_index(color, sq);
        mg += MG_VALUE[Piece::Knight.index()] + MG_PST[Piece::Knight.index()][idx];
        eg += EG_VALUE[Piece::Knight.index()] + EG_PST[Piece::Knight.index()][idx];
        phase += PHASE_INC[Piece::Knight.index()];

        let f = sq & 7;
        let rr = rel_rank(color, sq);
        if (3..=5).contains(&rr)
            && (own_pawn_att & sq_bb) != 0
            && (opp_pawns & passed_table[sq] & ADJACENT_FILES[f]) == 0
        {
            if (2..=5).contains(&f) {
                mg += KNIGHT_OUTPOST_CENTER_MG;
                eg += KNIGHT_OUTPOST_CENTER_EG;
            } else {
                mg += KNIGHT_OUTPOST_FLANK_MG;
                eg += KNIGHT_OUTPOST_FLANK_EG;
            }
        }

        let att = KNIGHT_ATTACKS[sq];
        minor_att |= att;
        let mob = (att & safe_mask).count_ones() as usize;
        mg += KNIGHT_MOB_MG[mob];
        eg += KNIGHT_MOB_EG[mob];
        if (att & opp_king_inner) != 0 {
            king_attack_units += KNIGHT_KING_ATTACK;
        } else if (att & opp_king_ext) != 0 {
            king_attack_units += KNIGHT_KING_ATTACK / 2;
        }
    }

    // Bishops: material, PST, mildly pawn-scaled bishop pair, safe mobility, king-zone pressure.
    let bishops_bb = own_pieces[Piece::Bishop.index()];
    if (bishops_bb & LIGHT_SQUARES) != 0 && (bishops_bb & DARK_SQUARES) != 0 {
        let total_pawns = (own_pawns | opp_pawns).count_ones() as i32;
        let bp_adj = 8 - total_pawns;
        mg += BISHOP_PAIR_MG + bp_adj / 2;
        eg += BISHOP_PAIR_EG + bp_adj;
    }
    let mut bishops = bishops_bb;
    while bishops != 0 {
        let sq = bishops.trailing_zeros() as usize;
        bishops &= bishops - 1;
        let idx = pst_index(color, sq);
        mg += MG_VALUE[Piece::Bishop.index()] + MG_PST[Piece::Bishop.index()][idx];
        eg += EG_VALUE[Piece::Bishop.index()] + EG_PST[Piece::Bishop.index()][idx];
        phase += PHASE_INC[Piece::Bishop.index()];

        let att = bishop_attacks(sq, all_occ);
        minor_att |= att;
        let mob = (att & safe_mask).count_ones() as usize;
        mg += BISHOP_MOB_MG[mob];
        eg += BISHOP_MOB_EG[mob];
        if (att & opp_king_inner) != 0 {
            king_attack_units += BISHOP_KING_ATTACK;
        } else if (att & opp_king_ext) != 0 {
            king_attack_units += BISHOP_KING_ATTACK / 2;
        }
    }

    // Rooks: material, PST, open/semi-open file, rook on 7th, safe mobility, king-zone pressure.
    let mut rooks = own_pieces[Piece::Rook.index()];
    while rooks != 0 {
        let sq = rooks.trailing_zeros() as usize;
        rooks &= rooks - 1;
        let idx = pst_index(color, sq);
        mg += MG_VALUE[Piece::Rook.index()] + MG_PST[Piece::Rook.index()][idx];
        eg += EG_VALUE[Piece::Rook.index()] + EG_PST[Piece::Rook.index()][idx];
        phase += PHASE_INC[Piece::Rook.index()];

        let fmask = FILES[sq & 7];
        if (own_pawns & fmask) == 0 {
            if (opp_pawns & fmask) == 0 {
                mg += ROOK_OPEN_FILE_MG;
                eg += ROOK_OPEN_FILE_EG;
            } else {
                mg += ROOK_SEMI_OPEN_FILE_MG;
                eg += ROOK_SEMI_OPEN_FILE_EG;
            }
        }
        if rel_rank(color, sq) == 6
            && ((opp_ksq < 64 && rel_rank(color, opp_ksq) >= 6)
                || (opp_pawns & RANK_MASKS[sq]) != 0)
        {
            mg += ROOK_ON_7TH_MG;
            eg += ROOK_ON_7TH_EG;
        }

        let att = rook_attacks(sq, all_occ);
        rook_att_all |= att;
        let mob = (att & safe_mask).count_ones() as usize;
        mg += ROOK_MOB_MG[mob];
        eg += ROOK_MOB_EG[mob];
        if (att & opp_king_inner) != 0 {
            king_attack_units += ROOK_KING_ATTACK;
        } else if (att & opp_king_ext) != 0 {
            king_attack_units += ROOK_KING_ATTACK / 2;
        }
    }

    // Queens: material, PST, phase, safe mobility, king-zone pressure.
    let mut queens = own_pieces[Piece::Queen.index()];
    let has_queen = queens != 0;
    while queens != 0 {
        let sq = queens.trailing_zeros() as usize;
        queens &= queens - 1;
        let idx = pst_index(color, sq);
        mg += MG_VALUE[Piece::Queen.index()] + MG_PST[Piece::Queen.index()][idx];
        eg += EG_VALUE[Piece::Queen.index()] + EG_PST[Piece::Queen.index()][idx];
        phase += PHASE_INC[Piece::Queen.index()];

        let att = bishop_attacks(sq, all_occ) | rook_attacks(sq, all_occ);
        queen_att_all |= att;
        let mob = (att & safe_mask).count_ones() as usize;
        mg += QUEEN_MOB_MG[mob];
        eg += QUEEN_MOB_EG[mob];
        if (att & opp_king_inner) != 0 {
            king_attack_units += QUEEN_KING_ATTACK;
        } else if (att & opp_king_ext) != 0 {
            king_attack_units += QUEEN_KING_ATTACK / 2;
        }
    }

    // King: PST + middlegame pawn shield.
    let mut own_king_att = 0u64;
    if own_ksq < 64 {
        let idx = pst_index(color, own_ksq);
        mg += MG_PST[Piece::King.index()][idx];
        eg += EG_PST[Piece::King.index()][idx];
        mg += eval_pawn_shield(color, own_ksq, own_pawns, opp_pawns);
        own_king_att = KING_ATTACKS[own_ksq];
    }

    // Smooth non-linear king-zone danger (halved when attacker has no queen).
    let mut king_danger =
        KING_ATTACK_BONUS_MG[king_attack_units.min(KING_ATTACK_BONUS_MG.len() as i32 - 1) as usize];
    if !has_queen {
        king_danger /= 2;
    }
    mg += king_danger;
    eg += king_danger / 8;

    SideEval {
        mg,
        eg,
        phase,
        all_att: own_pawn_att | minor_att | rook_att_all | queen_att_all | own_king_att,
        minor_att,
        rook_att: rook_att_all,
    }
}

#[inline]
fn evaluate_raw(
    stm: Color,
    pieces: &[[u64; 6]; 2],
    occ: [u64; 2],
    all_occ: u64,
    kings: [Square; 2],
) -> i32 {
    let w_pawns = pieces[Color::White.index()][Piece::Pawn.index()];
    let b_pawns = pieces[Color::Black.index()][Piece::Pawn.index()];
    let w_pawn_att = pawn_attacks(Color::White, w_pawns);
    let b_pawn_att = pawn_attacks(Color::Black, b_pawns);

    let wk = kings[Color::White.index()].index();
    let bk = kings[Color::Black.index()].index();

    let w = eval_side(
        Color::White,
        &pieces[Color::White.index()],
        w_pawns,
        b_pawns,
        w_pawn_att,
        b_pawn_att,
        occ[Color::White.index()],
        all_occ,
        wk,
        bk,
    );
    let b = eval_side(
        Color::Black,
        &pieces[Color::Black.index()],
        b_pawns,
        w_pawns,
        b_pawn_att,
        w_pawn_att,
        occ[Color::Black.index()],
        all_occ,
        bk,
        wk,
    );

    let (w_tmg, w_teg) = eval_threats(
        &pieces[Color::Black.index()],
        w.all_att,
        b.all_att,
        w_pawn_att,
        b_pawn_att,
        w.minor_att,
        w.rook_att,
    );
    let (b_tmg, b_teg) = eval_threats(
        &pieces[Color::White.index()],
        b.all_att,
        w.all_att,
        b_pawn_att,
        w_pawn_att,
        b.minor_att,
        b.rook_att,
    );

    let mg = (w.mg + w_tmg) - (b.mg + b_tmg);
    let eg = (w.eg + w_teg) - (b.eg + b_teg);
    let phase = (w.phase + b.phase).min(MAX_PHASE);
    let eg_phase = MAX_PHASE - phase;

    // Taper smoothly between middlegame and endgame using i64 intermediate to avoid overflow.
    let blended = ((mg as i64 * phase as i64) + (eg as i64 * eg_phase as i64)) / MAX_PHASE as i64;
    let white_score = blended.clamp(-MAX_EVAL as i64, MAX_EVAL as i64) as i32;

    match stm {
        Color::White => white_score,
        Color::Black => -white_score,
    }
}

/// Evaluates `pos` in centipawns from `pos.side_to_move()`'s perspective.
///
/// Always clamped strictly inside `(-SCORE_MATE_IN_MAX, SCORE_MATE_IN_MAX)`.
pub fn evaluate(pos: &Position) -> i32 {
    let pieces = [
        [
            pos.pieces(Color::White, Piece::Pawn),
            pos.pieces(Color::White, Piece::Knight),
            pos.pieces(Color::White, Piece::Bishop),
            pos.pieces(Color::White, Piece::Rook),
            pos.pieces(Color::White, Piece::Queen),
            pos.pieces(Color::White, Piece::King),
        ],
        [
            pos.pieces(Color::Black, Piece::Pawn),
            pos.pieces(Color::Black, Piece::Knight),
            pos.pieces(Color::Black, Piece::Bishop),
            pos.pieces(Color::Black, Piece::Rook),
            pos.pieces(Color::Black, Piece::Queen),
            pos.pieces(Color::Black, Piece::King),
        ],
    ];
    let occ = [pos.occupancy(Color::White), pos.occupancy(Color::Black)];
    let kings = [pos.king_square(Color::White), pos.king_square(Color::Black)];

    evaluate_raw(pos.side_to_move(), &pieces, occ, pos.all_occupancy(), kings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BENCH_FENS, STARTPOS_FEN};

    fn mirror_fen(fen: &str) -> String {
        let mut parts = fen.split_whitespace();
        let placement = parts.next().expect("missing board placement");
        let stm = match parts.next().unwrap_or("w") {
            "w" => "b",
            "b" => "w",
            other => panic!("invalid stm: {other}"),
        };
        let rows: Vec<String> = placement
            .split('/')
            .rev()
            .map(|row| {
                row.chars()
                    .map(|ch| {
                        if ch.is_ascii_uppercase() {
                            ch.to_ascii_lowercase()
                        } else if ch.is_ascii_lowercase() {
                            ch.to_ascii_uppercase()
                        } else {
                            ch
                        }
                    })
                    .collect()
            })
            .collect();
        format!("{} {} - - 0 1", rows.join("/"), stm)
    }

    fn toggle_stm_fen(fen: &str) -> String {
        let mut parts = fen.split_whitespace();
        let placement = parts.next().expect("missing board placement");
        let stm = match parts.next().unwrap_or("w") {
            "w" => "b",
            "b" => "w",
            other => panic!("invalid stm: {other}"),
        };
        format!("{placement} {stm} - - 0 1")
    }

    struct TestBoard {
        stm: Color,
        pieces: [[u64; 6]; 2],
        occ: [u64; 2],
        all_occ: u64,
        kings: [Square; 2],
    }

    impl TestBoard {
        fn from_fen(fen: &str) -> Self {
            let mut parts = fen.split_whitespace();
            let placement = parts.next().expect("missing board placement");
            let stm = match parts.next().unwrap_or("w") {
                "w" => Color::White,
                "b" => Color::Black,
                other => panic!("invalid stm: {other}"),
            };

            let mut pieces = [[0u64; 6]; 2];
            let mut occ = [0u64; 2];
            let mut kings = [Square(Square::NONE); 2];

            for (ri, row) in placement.split('/').enumerate() {
                let rank = 7 - ri;
                let mut file = 0usize;
                for ch in row.chars() {
                    if let Some(d) = ch.to_digit(10) {
                        file += d as usize;
                    } else {
                        let (c, p) = Piece::from_char(ch).expect("invalid piece char");
                        let sq = Square::from_file_rank(file as u8, rank as u8);
                        pieces[c.index()][p.index()] |= sq.bb();
                        occ[c.index()] |= sq.bb();
                        if p == Piece::King {
                            kings[c.index()] = sq;
                        }
                        file += 1;
                    }
                }
            }

            Self {
                stm,
                pieces,
                occ,
                all_occ: occ[0] | occ[1],
                kings,
            }
        }

        fn mirror_swap(&self) -> Self {
            let mut pieces = [[0u64; 6]; 2];
            let mut occ = [0u64; 2];
            for c in [Color::White, Color::Black] {
                let nc = c.flip();
                for p in Piece::ALL {
                    let flipped = self.pieces[c.index()][p.index()].swap_bytes();
                    pieces[nc.index()][p.index()] = flipped;
                    occ[nc.index()] |= flipped;
                }
            }
            let flip_king = |sq: Square| {
                if sq.index() < 64 {
                    sq.flip_rank()
                } else {
                    Square(Square::NONE)
                }
            };
            Self {
                stm: self.stm.flip(),
                pieces,
                occ,
                all_occ: occ[0] | occ[1],
                kings: [
                    flip_king(self.kings[Color::Black.index()]),
                    flip_king(self.kings[Color::White.index()]),
                ],
            }
        }

        fn eval(&self) -> i32 {
            evaluate_raw(self.stm, &self.pieces, self.occ, self.all_occ, self.kings)
        }
    }

    fn naive_ray_attacks(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
        let mut att = 0u64;
        let r0 = (sq >> 3) as i32;
        let f0 = (sq & 7) as i32;
        for &(dr, df) in dirs {
            let mut r = r0 + dr;
            let mut f = f0 + df;
            while (0..8).contains(&r) && (0..8).contains(&f) {
                let bit = 1u64 << (r * 8 + f);
                att |= bit;
                if (occ & bit) != 0 {
                    break;
                }
                r += dr;
                f += df;
            }
        }
        att
    }

    #[test]
    fn slider_attacks_match_naive_rays() {
        let bishop_dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
        let rook_dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];
        let occupancies = [
            0u64,
            !0u64,
            0x0081_4224_1818_2442u64,
            0x55AA_55AA_55AA_55AAu64,
            0x0000_183C_3C18_0000u64,
            0x8000_0000_0000_0001u64,
        ];

        for sq in 0..64 {
            for &occ in &occupancies {
                let occ_with = occ | (1u64 << sq);
                let occ_without = occ & !(1u64 << sq);
                assert_eq!(
                    bishop_attacks(sq, occ_with),
                    naive_ray_attacks(sq, occ_with, &bishop_dirs),
                    "bishop mismatch sq={sq} occ={occ_with:#x}"
                );
                assert_eq!(
                    bishop_attacks(sq, occ_without),
                    naive_ray_attacks(sq, occ_without, &bishop_dirs),
                    "bishop(no slider) mismatch sq={sq} occ={occ_without:#x}"
                );
                assert_eq!(
                    rook_attacks(sq, occ_with),
                    naive_ray_attacks(sq, occ_with, &rook_dirs),
                    "rook mismatch sq={sq} occ={occ_with:#x}"
                );
                assert_eq!(
                    rook_attacks(sq, occ_without),
                    naive_ray_attacks(sq, occ_without, &rook_dirs),
                    "rook(no slider) mismatch sq={sq} occ={occ_without:#x}"
                );
            }
        }
    }

    #[test]
    fn startpos_is_exact_zero() {
        let pos = TestBoard::from_fen(STARTPOS_FEN);
        assert_eq!(pos.eval(), 0);
        assert_eq!(pos.mirror_swap().eval(), 0);
    }

    #[test]
    fn exact_color_flip_symmetry() {
        let extra = [
            "r1bqkb1r/pp3ppp/2n1pn2/2pp4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 0 6",
            "4k3/8/8/3P4/8/8/4K3/8 b - - 0 1",
            "r3k2r/pppq1ppp/2n1bn2/3p4/3P4/2NBBN2/PPP1QPPP/R3K2R b KQkq - 0 9",
            "6k1/5pp1/4r2p/p7/8/1P3N1P/P4PP1/6K1 w - - 0 28",
        ];
        for fen in BENCH_FENS.iter().chain(extra.iter()) {
            let b = TestBoard::from_fen(fen);
            let m = b.mirror_swap();
            let s1 = b.eval();
            let s2 = m.eval();
            // Flipping the board vertically and swapping colors keeps the same side-to-move score!
            assert_eq!(s1, s2, "stm symmetry failed for {fen}: {s1} vs {s2}");

            // Keeping the same board but toggling side to move MUST negate the score exactly.
            let toggled = TestBoard {
                stm: b.stm.flip(),
                pieces: b.pieces,
                occ: b.occ,
                all_occ: b.all_occ,
                kings: b.kings,
            };
            assert_eq!(s1, -toggled.eval(), "stm negation failed for {fen}");
        }
    }

    #[test]
    fn prefers_bishop_pair_over_knight_pair() {
        let bishop_pair = TestBoard::from_fen("4k3/8/8/8/3BB3/8/8/4K3 w - - 0 1");
        let knight_pair = TestBoard::from_fen("4k3/8/8/8/3NN3/8/8/4K3 w - - 0 1");
        assert!(
            bishop_pair.eval() > knight_pair.eval(),
            "expected bishop pair ({}) > knight pair ({})",
            bishop_pair.eval(),
            knight_pair.eval()
        );

        let balanced_b_vs_n = TestBoard::from_fen("4k3/pp4pp/8/3n1n2/3B1B2/8/PP4PP/4K3 w - - 0 1");
        assert!(
            balanced_b_vs_n.eval() > 40,
            "expected bishop pair advantage > 40, got {}",
            balanced_b_vs_n.eval()
        );
    }

    #[test]
    fn prefers_passed_pawn_and_advancement() {
        let passed = TestBoard::from_fen("4k3/8/4P3/8/8/8/8/4K3 w - - 0 1");
        let blocked = TestBoard::from_fen("4k3/4p3/4P3/8/8/8/8/4K3 w - - 0 1");
        let passer_closer = TestBoard::from_fen("4k3/4P3/8/8/8/8/8/4K3 w - - 0 1");
        let passer_back = TestBoard::from_fen("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1");

        assert!(passed.eval() > blocked.eval());
        assert!(passer_closer.eval() > passer_back.eval());
    }

    #[test]
    fn penalizes_doubled_and_isolated_pawns() {
        let healthy = TestBoard::from_fen("4k3/8/8/8/3PP3/8/8/4K3 w - - 0 1");
        let doubled = TestBoard::from_fen("4k3/8/8/3P4/3P4/8/8/4K3 w - - 0 1");
        let isolated = TestBoard::from_fen("4k3/8/8/8/P6P/8/8/4K3 w - - 0 1");

        assert!(healthy.eval() > doubled.eval());
        assert!(healthy.eval() > isolated.eval());
    }

    #[test]
    fn rewards_rook_on_open_file() {
        let open_file = TestBoard::from_fen("4k3/p1pppppp/8/8/8/8/P1PPPPPP/1R2K3 w - - 0 1");
        let closed_file = TestBoard::from_fen("4k3/pppppppp/8/8/8/8/PPPPPPPP/1R2K3 w - - 0 1");
        assert!(
            open_file.eval() > closed_file.eval(),
            "open={} closed={}",
            open_file.eval(),
            closed_file.eval()
        );
    }

    #[test]
    fn clamps_extreme_scores_inside_mate_bound() {
        // Extreme synthetic board with dozens of White queens vs lone Black king.
        let extreme_white = TestBoard {
            stm: Color::White,
            pieces: [
                [0, 0, 0, 0, !(1u64 << 4) & !(1u64 << 60), 1u64 << 4],
                [0, 0, 0, 0, 0, 1u64 << 60],
            ],
            occ: [!(1u64 << 60), 1u64 << 60],
            all_occ: !0u64,
            kings: [Square(4), Square(60)],
        };
        let sw = extreme_white.eval();
        assert_eq!(sw, SCORE_MATE_IN_MAX - 1);
        assert!(sw < SCORE_MATE_IN_MAX && sw > -SCORE_MATE_IN_MAX);

        let extreme_black_stm = TestBoard {
            stm: Color::Black,
            ..extreme_white
        };
        let sb = extreme_black_stm.eval();
        assert_eq!(sb, -(SCORE_MATE_IN_MAX - 1));
        assert!(sb < SCORE_MATE_IN_MAX && sb > -SCORE_MATE_IN_MAX);
    }

    #[test]
    fn evaluate_position_integration_and_symmetry() {
        let start = Position::from_fen(STARTPOS_FEN).expect("valid startpos");
        assert_eq!(evaluate(&start), 0);

        for fen in BENCH_FENS {
            let pos = Position::from_fen(fen).expect("valid bench FEN");
            let mirrored = Position::from_fen(&mirror_fen(fen)).expect("valid mirrored FEN");
            let s = evaluate(&pos);
            assert!(
                s > -SCORE_MATE_IN_MAX && s < SCORE_MATE_IN_MAX,
                "score out of bounds for {fen}: {s}"
            );
            assert_eq!(
                s,
                evaluate(&mirrored),
                "Position mirror symmetry failed for {fen}"
            );
            if !pos.in_check() {
                let toggled = Position::from_fen(&toggle_stm_fen(fen)).expect("valid toggled FEN");
                assert_eq!(
                    s,
                    -evaluate(&toggled),
                    "Position stm negation failed for {fen}"
                );
            }
        }

        // Verify empty / missing-king synthetic board returns 0 cleanly.
        let empty = TestBoard {
            stm: Color::White,
            pieces: [[0; 6]; 2],
            occ: [0; 2],
            all_occ: 0,
            kings: [Square(Square::NONE); 2],
        };
        assert_eq!(empty.eval(), 0);
    }

    #[test]
    fn lookup_tables_and_random_sliders_are_exact() {
        let knight_dirs = [
            (2, 1),
            (2, -1),
            (-2, 1),
            (-2, -1),
            (1, 2),
            (1, -2),
            (-1, 2),
            (-1, -2),
        ];
        let king_dirs = [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ];
        let bishop_dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
        let rook_dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];

        let naive_jumps = |sq: usize, dirs: &[(i32, i32)]| -> u64 {
            let r0 = (sq >> 3) as i32;
            let f0 = (sq & 7) as i32;
            let mut m = 0u64;
            for &(dr, df) in dirs {
                let r = r0 + dr;
                let f = f0 + df;
                if (0..8).contains(&r) && (0..8).contains(&f) {
                    m |= 1u64 << (r * 8 + f);
                }
            }
            m
        };

        for sq in 0..64 {
            assert_eq!(
                KNIGHT_ATTACKS[sq],
                naive_jumps(sq, &knight_dirs),
                "KNIGHT_ATTACKS[{sq}]"
            );
            assert_eq!(
                KING_ATTACKS[sq],
                naive_jumps(sq, &king_dirs),
                "KING_ATTACKS[{sq}]"
            );

            let r0 = (sq >> 3) as i32;
            let f0 = (sq & 7) as i32;
            let mut wp = 0u64;
            let mut bp = 0u64;
            let mut wa = 0u64;
            let mut ba = 0u64;
            for t in 0..64 {
                let r = t >> 3;
                let f = t & 7;
                if (f - f0).abs() <= 1 {
                    if r > r0 {
                        wp |= 1u64 << t;
                    }
                    if r < r0 {
                        bp |= 1u64 << t;
                    }
                }
                if f == f0 {
                    if r > r0 {
                        wa |= 1u64 << t;
                    }
                    if r < r0 {
                        ba |= 1u64 << t;
                    }
                }
            }
            assert_eq!(WHITE_PASSED_MASKS[sq], wp, "WHITE_PASSED_MASKS[{sq}]");
            assert_eq!(BLACK_PASSED_MASKS[sq], bp, "BLACK_PASSED_MASKS[{sq}]");
            assert_eq!(
                WHITE_AHEAD_FILE_MASKS[sq], wa,
                "WHITE_AHEAD_FILE_MASKS[{sq}]"
            );
            assert_eq!(
                BLACK_AHEAD_FILE_MASKS[sq], ba,
                "BLACK_AHEAD_FILE_MASKS[{sq}]"
            );
            assert_eq!(
                RANK_MASKS[sq],
                0xFFu64 << ((sq >> 3) * 8),
                "RANK_MASKS[{sq}]"
            );
            assert_eq!(FILE_MASKS[sq], FILE_A << (sq & 7), "FILE_MASKS[{sq}]");
            assert_eq!(
                pawn_attacks(Color::White, 1u64 << sq).swap_bytes(),
                pawn_attacks(Color::Black, 1u64 << (sq ^ 56)),
                "pawn_attacks symmetry sq={sq}"
            );
            assert_eq!(
                pst_index(Color::White, sq),
                pst_index(Color::Black, sq ^ 56),
                "pst_index symmetry sq={sq}"
            );
            let is_light = ((sq >> 3) + (sq & 7)) % 2 == 1;
            assert_eq!(
                (LIGHT_SQUARES & (1u64 << sq)) != 0,
                is_light,
                "LIGHT_SQUARES sq={sq}"
            );
            assert_eq!(
                (DARK_SQUARES & (1u64 << sq)) != 0,
                !is_light,
                "DARK_SQUARES sq={sq}"
            );
        }

        // PST left-right symmetry (MG king intentionally favors kingside vs queenside castling).
        for p in 0..6 {
            for r in 0..8 {
                for f in 0..4 {
                    let a = r * 8 + f;
                    let b = r * 8 + (7 - f);
                    assert_eq!(EG_PST[p][a], EG_PST[p][b], "EG_PST[{p}] r={r} f={f}");
                    if p != Piece::King.index() {
                        assert_eq!(MG_PST[p][a], MG_PST[p][b], "MG_PST[{p}] r={r} f={f}");
                    }
                }
            }
        }

        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        for sq in 0..64 {
            for b in 0..64 {
                let occ = 1u64 << b;
                assert_eq!(
                    bishop_attacks(sq, occ),
                    naive_ray_attacks(sq, occ, &bishop_dirs)
                );
                assert_eq!(
                    rook_attacks(sq, occ),
                    naive_ray_attacks(sq, occ, &rook_dirs)
                );
            }
            for i in 0..64 {
                let occ = match i % 4 {
                    0 => next() & next() & next(),
                    1 => next() | next(),
                    2 => {
                        next()
                            & (DIAG_MASKS[sq]
                                | ANTI_DIAG_MASKS[sq]
                                | RANK_MASKS[sq]
                                | FILE_MASKS[sq])
                    }
                    _ => next(),
                };
                assert_eq!(
                    bishop_attacks(sq, occ),
                    naive_ray_attacks(sq, occ, &bishop_dirs)
                );
                assert_eq!(
                    rook_attacks(sq, occ),
                    naive_ray_attacks(sq, occ, &rook_dirs)
                );
            }
            for _ in 0..16 {
                let pawns = next();
                let opp = next();
                assert_eq!(
                    eval_pawn_shield(Color::White, sq, pawns, opp),
                    eval_pawn_shield(Color::Black, sq ^ 56, pawns.swap_bytes(), opp.swap_bytes()),
                    "eval_pawn_shield symmetry sq={sq} pawns={pawns:#x} opp={opp:#x}"
                );
            }
            let (wi, we) = king_ring(Color::Black, sq);
            let (bi, be) = king_ring(Color::White, sq ^ 56);
            assert_eq!(wi.swap_bytes(), bi, "king_ring inner symmetry sq={sq}");
            assert_eq!(we.swap_bytes(), be, "king_ring ext symmetry sq={sq}");
        }
    }

    #[test]
    fn bishop_pair_requires_opposite_colors_and_pawn_shield_rewards_cover() {
        // Two opposite-color bishops (a1=dark, b1=light) vs two same-color bishops (a1=dark, c3=dark).
        let opp_color = Position::from_fen("4k3/8/8/8/8/8/8/BB2K3 w - - 0 1").unwrap();
        let same_color = Position::from_fen("4k3/8/8/8/8/2B5/8/B3K3 w - - 0 1").unwrap();
        assert!(
            evaluate(&opp_color) > evaluate(&same_color),
            "opp={} same={}",
            evaluate(&opp_color),
            evaluate(&same_color)
        );

        // Shielded castled king vs bare king with queens on board (middlegame phase).
        let shielded = Position::from_fen("3qk3/8/8/8/8/8/5PPP/3Q2K1 w - - 0 1").unwrap();
        let exposed = Position::from_fen("3qk3/8/8/8/8/8/8/3Q2K1 w - - 0 1").unwrap();
        assert!(evaluate(&shielded) > evaluate(&exposed));
        let g1 = Square::from_uci("g1").unwrap().index();
        assert!(
            eval_pawn_shield(Color::White, g1, 0x0000_0000_0000_E000, 0)
                > eval_pawn_shield(Color::White, g1, 0, 0)
        );
    }

    #[test]
    fn pawn_shield_rank_decay_and_open_vs_semi_open_files() {
        let g1 = Square::from_uci("g1").unwrap().index();
        let g8 = Square::from_uci("g8").unwrap().index();
        let f_h_r2 = Square::from_uci("f2").unwrap().bb() | Square::from_uci("h2").unwrap().bb();

        let s_r2 = eval_pawn_shield(
            Color::White,
            g1,
            f_h_r2 | Square::from_uci("g2").unwrap().bb(),
            0,
        );
        let s_r3 = eval_pawn_shield(
            Color::White,
            g1,
            f_h_r2 | Square::from_uci("g3").unwrap().bb(),
            0,
        );
        let s_r4 = eval_pawn_shield(
            Color::White,
            g1,
            f_h_r2 | Square::from_uci("g4").unwrap().bb(),
            0,
        );
        let s_r5 = eval_pawn_shield(
            Color::White,
            g1,
            f_h_r2 | Square::from_uci("g5").unwrap().bb(),
            0,
        );
        let s_r7 = eval_pawn_shield(
            Color::White,
            g1,
            f_h_r2 | Square::from_uci("g7").unwrap().bb(),
            0,
        );
        let s_semi = eval_pawn_shield(
            Color::White,
            g1,
            f_h_r2,
            Square::from_uci("g7").unwrap().bb(),
        );
        let s_open = eval_pawn_shield(Color::White, g1, f_h_r2, 0);

        assert!(s_r2 > s_r3, "r2={s_r2} r3={s_r3}");
        assert!(s_r3 > s_r4, "r3={s_r3} r4={s_r4}");
        assert!(s_r4 > s_r5, "r4={s_r4} r5={s_r5}");
        assert_eq!(
            s_r5, s_r7,
            "pushed pawn past rank 4 gets identical gap penalty"
        );
        assert!(s_r7 > s_semi, "r7={s_r7} semi={s_semi}");
        assert!(s_semi > s_open, "semi={s_semi} open={s_open}");

        // Exact mirror for Black king on g8.
        let b_r2 = eval_pawn_shield(
            Color::Black,
            g8,
            (f_h_r2 | Square::from_uci("g2").unwrap().bb()).swap_bytes(),
            0,
        );
        let b_r7 = eval_pawn_shield(
            Color::Black,
            g8,
            (f_h_r2 | Square::from_uci("g7").unwrap().bb()).swap_bytes(),
            0,
        );
        assert_eq!(s_r2, b_r2);
        assert_eq!(s_r7, b_r7);

        // King on rank 2 (g2) must not credit a pawn on rank 7 (g7) either.
        let g2 = Square::from_uci("g2").unwrap().index();
        let k2_r3 = eval_pawn_shield(
            Color::White,
            g2,
            f_h_r2 | Square::from_uci("g3").unwrap().bb(),
            0,
        );
        let k2_r4 = eval_pawn_shield(
            Color::White,
            g2,
            f_h_r2 | Square::from_uci("g4").unwrap().bb(),
            0,
        );
        let k2_r7 = eval_pawn_shield(
            Color::White,
            g2,
            f_h_r2 | Square::from_uci("g7").unwrap().bb(),
            0,
        );
        assert!(k2_r3 > k2_r4 && k2_r4 > k2_r7);
    }

    #[test]
    fn knight_outpost_requires_rank_support_and_no_enemy_pawn_ahead() {
        // White knight on d5 supported by c4 pawn, no Black pawns on c/e ahead of rank 5.
        let outpost = TestBoard::from_fen("4k3/p6p/8/3N4/2P5/8/8/4K3 w - - 0 1");
        // Same position except Black pawn on e6 can kick the knight on d5.
        let kickable = TestBoard::from_fen("4k3/p6p/4p3/3N4/2P5/8/8/4K3 w - - 0 1");
        // Verify outpost bonus directly via eval_side delta with same pawn count:
        // move Black pawn from e6 (can attack d5) to d6 (cannot kick d5).
        let blocked_not_kickable = TestBoard::from_fen("4k3/p6p/3p4/3N4/2P5/8/8/4K3 w - - 0 1");
        // Knight supported on rank 5 with no adjacent enemy pawn ahead gets outpost bonus.
        assert!(
            blocked_not_kickable.eval() > kickable.eval(),
            "outpost={} kickable={}",
            blocked_not_kickable.eval(),
            kickable.eval()
        );
        // Removing Black's kick-pawn altogether also lifts eval cleanly.
        assert!(outpost.eval() > kickable.eval());

        // Verify outpost bonus directly via eval_side delta with same pawn count.
        let mut only_outpost_diff = TestBoard::from_fen("4k3/8/8/3N4/2P5/8/8/4K3 w - - 0 1");
        let w_outpost_side = eval_side(
            Color::White,
            &only_outpost_diff.pieces[0],
            only_outpost_diff.pieces[0][0],
            0,
            pawn_attacks(Color::White, only_outpost_diff.pieces[0][0]),
            0,
            only_outpost_diff.occ[0],
            only_outpost_diff.all_occ,
            only_outpost_diff.kings[0].index(),
            only_outpost_diff.kings[1].index(),
        );
        // Add Black pawn on c6 so it stops the outpost bonus (still doesn't attack d5 directly!).
        only_outpost_diff = TestBoard::from_fen("4k3/8/2p5/3N4/2P5/8/8/4K3 w - - 0 1");
        let w_denied_side = eval_side(
            Color::White,
            &only_outpost_diff.pieces[0],
            only_outpost_diff.pieces[0][0],
            only_outpost_diff.pieces[1][0],
            pawn_attacks(Color::White, only_outpost_diff.pieces[0][0]),
            pawn_attacks(Color::Black, only_outpost_diff.pieces[1][0]),
            only_outpost_diff.occ[0],
            only_outpost_diff.all_occ,
            only_outpost_diff.kings[0].index(),
            only_outpost_diff.kings[1].index(),
        );
        assert!(
            w_outpost_side.mg - w_denied_side.mg >= KNIGHT_OUTPOST_CENTER_MG,
            "expected outpost MG >= {KNIGHT_OUTPOST_CENTER_MG}, got {}",
            w_outpost_side.mg - w_denied_side.mg
        );
        assert!(
            w_outpost_side.eg - w_denied_side.eg >= KNIGHT_OUTPOST_CENTER_EG,
            "expected outpost EG >= {KNIGHT_OUTPOST_CENTER_EG}, got {}",
            w_outpost_side.eg - w_denied_side.eg
        );

        // Mirror symmetry for Black knight outpost on d4.
        let b_outpost = TestBoard::from_fen("4k3/8/8/2p5/3n4/8/8/4K3 b - - 0 1");
        let w_mirrored = TestBoard::from_fen("4k3/8/8/3N4/2P5/8/8/4K3 w - - 0 1");
        assert_eq!(b_outpost.eval(), w_mirrored.eval());

        // Flank outpost (b5) gets smaller bonus than central outpost (d5),
        // and ranks 3 / 7 or unsupported knights must NOT receive the outpost bonus.
        let eval_w = |fen: &str| {
            let b = TestBoard::from_fen(fen);
            eval_side(
                Color::White,
                &b.pieces[0],
                b.pieces[0][0],
                b.pieces[1][0],
                pawn_attacks(Color::White, b.pieces[0][0]),
                pawn_attacks(Color::Black, b.pieces[1][0]),
                b.occ[0],
                b.all_occ,
                b.kings[0].index(),
                b.kings[1].index(),
            )
        };
        let flank_ok = eval_w("4k3/8/8/1N6/P7/8/8/4K3 w - - 0 1");
        let flank_denied = eval_w("4k3/8/2p5/1N6/P7/8/8/4K3 w - - 0 1");
        assert_eq!(
            flank_ok.mg - flank_denied.mg,
            KNIGHT_OUTPOST_FLANK_MG,
            "flank outpost MG mismatch"
        );
        assert_eq!(
            flank_ok.eg - flank_denied.eg,
            KNIGHT_OUTPOST_FLANK_EG,
            "flank outpost EG mismatch"
        );

        // Keep a Black pawn on c7 in both FENs so White's c2 pawn is never passed.
        let r3_ok = eval_w("4k3/2p5/8/8/8/3N4/2P5/4K3 w - - 0 1");
        let r3_with_pawn = eval_w("4k3/2p5/8/8/2p5/3N4/2P5/4K3 w - - 0 1");
        assert_eq!(
            r3_ok.mg, r3_with_pawn.mg,
            "rank 3 should not get outpost bonus"
        );

        // Rank 7 knight (d7) is outside rr in 3..=5 so must NOT receive the outpost bonus.
        // Compare total eval_side against exact non-outpost components.
        let r7 = TestBoard::from_fen("4k3/3N4/2P5/8/8/8/8/4K3 w - - 0 1");
        let r7_s = eval_w("4k3/3N4/2P5/8/8/8/8/4K3 w - - 0 1");
        let d7 = Square::from_uci("d7").unwrap().index();
        let c6 = Square::from_uci("c6").unwrap().index();
        let c6_idx = pst_index(Color::White, c6);
        let d7_idx = pst_index(Color::White, d7);
        let e1_idx = pst_index(Color::White, Square::from_uci("e1").unwrap().index());
        let r7_mob = (KNIGHT_ATTACKS[d7] & !r7.occ[0]).count_ones() as usize;
        let expected_r7_mg = MG_VALUE[0]
            + MG_PST[0][c6_idx]
            + ISOLATED_PAWN_MG
            + PASSED_PAWN_MG[5]
            + MG_VALUE[1]
            + MG_PST[1][d7_idx]
            + KNIGHT_MOB_MG[r7_mob]
            + MG_PST[5][e1_idx]
            + 3 * SHIELD_OPEN_FILE_MG
            + (KING_ATTACK_BONUS_MG[KNIGHT_KING_ATTACK as usize] / 2);
        assert_eq!(
            r7_s.mg, expected_r7_mg,
            "rank 7 should not get outpost bonus"
        );

        // Unsupported knight on d5 (pawn on b4 instead of c4; Black b7 prevents b4 being passed)
        // gets no outpost bonus, and adding Black c6 does not attack any d5 knight jump squares.
        let unsup_free = eval_w("4k3/1p6/8/3N4/1P6/8/8/4K3 w - - 0 1");
        let unsup_c6 = eval_w("4k3/1p6/2p5/3N4/1P6/8/8/4K3 w - - 0 1");
        assert_eq!(
            unsup_free.mg, unsup_c6.mg,
            "unsupported knight should not lose any outpost bonus when c6 is added"
        );
    }

    #[test]
    fn protected_passed_pawns_and_connected_pawns() {
        // Protected passer on 6th rank vs unprotected passer on 6th (helper pawn moved to a-file).
        let prot_6 = TestBoard::from_fen("4k3/8/4P3/3P4/8/8/8/4K3 w - - 0 1");
        let unprot_6 = TestBoard::from_fen("4k3/8/4P3/P7/8/8/8/4K3 w - - 0 1");
        assert!(
            prot_6.eval() > unprot_6.eval(),
            "prot_6={} unprot_6={}",
            prot_6.eval(),
            unprot_6.eval()
        );

        // Protected passer bonus scales higher on rank 6 than rank 4.
        let prot_4 = TestBoard::from_fen("4k3/8/8/8/4P3/3P4/8/4K3 w - - 0 1");
        let unprot_4 = TestBoard::from_fen("4k3/8/8/8/4P3/P7/8/4K3 w - - 0 1");
        let gain_6 = prot_6.eval() - unprot_6.eval();
        let gain_4 = prot_4.eval() - unprot_4.eval();
        assert!(gain_6 > gain_4, "gain_6={gain_6} gain_4={gain_4}");

        // Connected phalanx (d4+e4) > isolated split pawns (b4+g4).
        let phalanx = TestBoard::from_fen("4k3/8/8/8/3PP3/8/8/4K3 w - - 0 1");
        let disconnected = TestBoard::from_fen("4k3/8/8/8/1P4P1/8/8/4K3 w - - 0 1");
        assert!(phalanx.eval() > disconnected.eval());

        // Isolate CONNECTED_PAWN directly (neither side is isolated, same PST/passed diff accounted for):
        // White pawns on d4+e4 (phalanx) vs d4+e6 (neither phalanx nor defended).
        // Compare rank-4 pawn bonus directly: d4+e4 gives 2 * CONNECTED_PAWN[3];
        // d4+e4 vs d4+e2? Better: d4+c4 vs d4+c6 — check exact eval_side delta with c4->c5 (defended by d4)!
        // Moving White's d-pawn doesn't move c4; compare c4+d5 (d5 defended) vs c4+d6 (not defended, not phalanx).
        // Subtract exact PST + PASSED delta: remainder MUST equal CONNECTED_PAWN[4].
        let eval_w = |fen: &str| {
            let b = TestBoard::from_fen(fen);
            eval_side(
                Color::White,
                &b.pieces[0],
                b.pieces[0][0],
                b.pieces[1][0],
                pawn_attacks(Color::White, b.pieces[0][0]),
                pawn_attacks(Color::Black, b.pieces[1][0]),
                b.occ[0],
                b.all_occ,
                b.kings[0].index(),
                b.kings[1].index(),
            )
        };
        // Put Black pawns on c7 and d7 so neither c4 nor d5/d6 is passed.
        let conn = eval_w("4k3/2pp4/8/3P4/2P5/8/8/4K3 w - - 0 1");
        let unconn = eval_w("4k3/2pp4/3P4/8/2P5/8/8/4K3 w - - 0 1");
        let d5_idx = pst_index(Color::White, Square::from_uci("d5").unwrap().index());
        let d6_idx = pst_index(Color::White, Square::from_uci("d6").unwrap().index());
        let pst_diff_mg = MG_PST[0][d5_idx] - MG_PST[0][d6_idx];
        let pst_diff_eg = EG_PST[0][d5_idx] - EG_PST[0][d6_idx];
        assert_eq!(conn.mg - unconn.mg - pst_diff_mg, CONNECTED_PAWN_MG[4]);
        assert_eq!(conn.eg - unconn.eg - pst_diff_eg, CONNECTED_PAWN_EG[4]);
    }

    #[test]
    fn king_zone_attack_danger_includes_queen_and_is_non_linear() {
        let eval_w = |b: &TestBoard| {
            eval_side(
                Color::White,
                &b.pieces[0],
                b.pieces[0][0],
                b.pieces[1][0],
                pawn_attacks(Color::White, b.pieces[0][0]),
                pawn_attacks(Color::Black, b.pieces[1][0]),
                b.occ[0],
                b.all_occ,
                b.kings[0].index(),
                b.kings[1].index(),
            )
        };

        // Passive queen on h1 is blocked by White's own pawns on g2/h2 and king on g1.
        // Extended-only queen on a6 attacks f6/g6/h6 (rank 6) but NOT inner 3x3 (f7-h8).
        // Inner-ring queen on a7 attacks f7 inside Black king's 3x3 ring (unattacked by f7/g7/h7).
        let passive = TestBoard::from_fen("6k1/5ppp/8/8/8/8/5PPP/6KQ w - - 0 1");
        let ext_only = TestBoard::from_fen("6k1/5ppp/Q7/8/8/8/5PPP/6K1 w - - 0 1");
        let inner = TestBoard::from_fen("6k1/Q4ppp/8/8/8/8/5PPP/6K1 w - - 0 1");
        let coord = TestBoard::from_fen("6k1/Q4ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1");
        let rook_only = TestBoard::from_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1");

        // Sanity: verify h1 truly misses the extended king ring and a6 hits only extended rank 6.
        let (bk_inner, bk_ext) = king_ring(Color::Black, Square::from_uci("g8").unwrap().index());
        let h1_att = bishop_attacks(Square::from_uci("h1").unwrap().index(), passive.all_occ)
            | rook_attacks(Square::from_uci("h1").unwrap().index(), passive.all_occ);
        let a6_att = bishop_attacks(Square::from_uci("a6").unwrap().index(), ext_only.all_occ)
            | rook_attacks(Square::from_uci("a6").unwrap().index(), ext_only.all_occ);
        let a7_att = bishop_attacks(Square::from_uci("a7").unwrap().index(), inner.all_occ)
            | rook_attacks(Square::from_uci("a7").unwrap().index(), inner.all_occ);
        assert_eq!(
            h1_att & bk_ext,
            0,
            "h1 queen should not hit extended king ring"
        );
        assert_eq!(
            a6_att & bk_inner,
            0,
            "a6 queen should not hit inner 3x3 king ring"
        );
        assert_ne!(a6_att & bk_ext, 0, "a6 queen should hit extended king ring");
        assert_ne!(
            a7_att & bk_inner,
            0,
            "a7 queen should hit inner 3x3 king ring"
        );

        // Verify non-linear table growth for Q(5)+R(3)=8 units vs Q(5)=5 + R(3)=3.
        assert!(
            KING_ATTACK_BONUS_MG[QUEEN_KING_ATTACK as usize + ROOK_KING_ATTACK as usize]
                > KING_ATTACK_BONUS_MG[QUEEN_KING_ATTACK as usize]
                    + KING_ATTACK_BONUS_MG[ROOK_KING_ATTACK as usize]
        );
        // Inner king-ring attack beats passive queen and extended-only queen.
        assert!(
            inner.eval() > passive.eval(),
            "inner={} passive={}",
            inner.eval(),
            passive.eval()
        );
        assert!(
            inner.eval() > ext_only.eval(),
            "inner={} ext={}",
            inner.eval(),
            ext_only.eval()
        );
        assert!(eval_w(&inner).mg > eval_w(&ext_only).mg);
        assert!(eval_w(&coord).mg > eval_w(&rook_only).mg);
        assert!(inner.eval() < SCORE_MATE_IN_MAX);

        // Verify queenless king-zone danger is halved: compare exact eval_side delta when
        // moving White's rook from a6 (hitting f6 in extended ring) to a7 (hitting f7 in inner ring),
        // with and without a passive White queen on h1 (boxed in by g1/g2/h2).
        let eval_w_r = |fen: &str| {
            let b = TestBoard::from_fen(fen);
            eval_side(
                Color::White,
                &b.pieces[0],
                b.pieces[0][0],
                b.pieces[1][0],
                pawn_attacks(Color::White, b.pieces[0][0]),
                pawn_attacks(Color::Black, b.pieces[1][0]),
                b.occ[0],
                b.all_occ,
                b.kings[0].index(),
                b.kings[1].index(),
            )
        };
        let r_inner_noq = eval_w_r("6k1/R4ppp/8/8/8/8/5PPP/6K1 w - - 0 1");
        let r_ext_noq = eval_w_r("6k1/5ppp/R7/8/8/8/5PPP/6K1 w - - 0 1");
        let r_inner_q = eval_w_r("6k1/R4ppp/8/8/8/8/5PPP/6KQ w - - 0 1");
        let r_ext_q = eval_w_r("6k1/5ppp/R7/8/8/8/5PPP/6KQ w - - 0 1");
        // Qh1 does not touch Black king ring (boxed in by g1/g2/h2).
        let (bk_inner2, bk_ext2) = king_ring(Color::Black, Square::from_uci("g8").unwrap().index());
        let qh1_occ = TestBoard::from_fen("6k1/5ppp/R7/8/8/8/5PPP/6KQ w - - 0 1").all_occ;
        let qh1_att = bishop_attacks(Square::from_uci("h1").unwrap().index(), qh1_occ)
            | rook_attacks(Square::from_uci("h1").unwrap().index(), qh1_occ);
        assert_eq!(qh1_att & bk_ext2, 0);
        assert_eq!(bk_inner2 & qh1_att, 0);
        // Inner ring gives R=3 (9 MG with Q, 4 MG without Q); ext gives R=1 (0 MG either way).
        let q_delta = r_inner_q.mg - r_ext_q.mg;
        let noq_delta = r_inner_noq.mg - r_ext_noq.mg;
        assert!(
            q_delta > noq_delta,
            "q_delta={q_delta} noq_delta={noq_delta}"
        );
        assert!(q_delta - noq_delta >= KING_ATTACK_BONUS_MG[3] - KING_ATTACK_BONUS_MG[3] / 2);
    }

    #[test]
    fn pawn_attack_excluded_mobility_and_queen_mobility() {
        let eval_w = |b: &TestBoard| {
            eval_side(
                Color::White,
                &b.pieces[0],
                b.pieces[0][0],
                b.pieces[1][0],
                pawn_attacks(Color::White, b.pieces[0][0]),
                pawn_attacks(Color::Black, b.pieces[1][0]),
                b.occ[0],
                b.all_occ,
                b.kings[0].index(),
                b.kings[1].index(),
            )
        };

        // White knight on d4 jumps to {b3,c2,e2,f3,b5,c6,e6,f5}.
        // Put White king on h3 (no pawn shield files) so semi-open file penalties do not confound mobility.
        // Black pawns on b7/f7 attack c6/e6 (knight destinations!), while a7/h7 do not.
        let n_restricted = TestBoard::from_fen("4k3/1p3p2/8/8/3N4/7K/8/8 w - - 0 1");
        let n_free = TestBoard::from_fen("4k3/p6p/8/8/3N4/7K/8/8 w - - 0 1");
        assert!(
            eval_w(&n_free).mg > eval_w(&n_restricted).mg
                && eval_w(&n_free).eg > eval_w(&n_restricted).eg,
            "knight free=({},{}) restricted=({},{})",
            eval_w(&n_free).mg,
            eval_w(&n_free).eg,
            eval_w(&n_restricted).mg,
            eval_w(&n_restricted).eg
        );

        // Queen mobility: open central queen on d4 vs hemmed-in queen on a1 blocked by own pawns (equal material).
        let q_open = TestBoard::from_fen("4k3/8/8/8/3Q4/7K/6PP/8 w - - 0 1");
        let q_boxed = TestBoard::from_fen("4k3/8/8/8/8/7K/PP6/Q7 w - - 0 1");
        assert!(
            eval_w(&q_open).mg > eval_w(&q_boxed).mg && q_open.eval() > q_boxed.eval(),
            "q_open={} q_boxed={}",
            q_open.eval(),
            q_boxed.eval()
        );

        // Queen mobility drops when enemy pawn attacks take away safe squares (no blocker difference!).
        // Black pawns on c6/d6/e6 control c5/d5/e5 on White queen's rays, while a6/b6/h6 do not.
        // Put White king on h3 so pawn shield files do not interact.
        let q_cut = TestBoard::from_fen("4k3/8/2ppp3/8/3Q4/7K/8/8 w - - 0 1");
        let q_uncut = TestBoard::from_fen("4k3/8/pp5p/8/3Q4/7K/8/8 w - - 0 1");
        let uncut_mob = (bishop_attacks(Square::from_uci("d4").unwrap().index(), q_uncut.all_occ)
            | rook_attacks(Square::from_uci("d4").unwrap().index(), q_uncut.all_occ))
            & !(q_uncut.occ[0] | pawn_attacks(Color::Black, q_uncut.pieces[1][0]));
        let cut_mob = (bishop_attacks(Square::from_uci("d4").unwrap().index(), q_cut.all_occ)
            | rook_attacks(Square::from_uci("d4").unwrap().index(), q_cut.all_occ))
            & !(q_cut.occ[0] | pawn_attacks(Color::Black, q_cut.pieces[1][0]));
        assert!(
            uncut_mob.count_ones() > cut_mob.count_ones(),
            "expected fewer safe queen squares: uncut={} cut={}",
            uncut_mob.count_ones(),
            cut_mob.count_ones()
        );
        assert!(
            eval_w(&q_uncut).mg > eval_w(&q_cut).mg && eval_w(&q_uncut).eg > eval_w(&q_cut).eg,
            "queen uncut=({},{}) cut=({},{})",
            eval_w(&q_uncut).mg,
            eval_w(&q_uncut).eg,
            eval_w(&q_cut).mg,
            eval_w(&q_cut).eg
        );
    }

    #[test]
    fn rook_on_7th_and_threats() {
        // Rook on 7th rank with enemy king trapped on 8th and pawns on 7th vs rook on 6th.
        let r7 = TestBoard::from_fen("4k3/1p3pR1/8/8/8/8/8/4K3 w - - 0 1");
        let r6 = TestBoard::from_fen("4k3/1p3p2/6R1/8/8/8/8/4K3 w - - 0 1");
        assert!(r7.eval() > r6.eval(), "r7={} r6={}", r7.eval(), r6.eval());

        // Pawn attacking enemy knight scores higher than non-attacking pawn.
        let threat = TestBoard::from_fen("4k3/8/8/3n4/4P3/8/8/4K3 w - - 0 1");
        let no_threat = TestBoard::from_fen("4k3/8/8/3n4/3P4/8/8/4K3 w - - 0 1");
        assert!(
            threat.eval() > no_threat.eval(),
            "threat={} no_threat={}",
            threat.eval(),
            no_threat.eval()
        );

        // Hanging enemy rook vs defended enemy rook (by king).
        let hanging = TestBoard::from_fen("4k3/r7/8/8/8/8/8/R3K3 w - - 0 1");
        let defended = TestBoard::from_fen("1k6/r7/8/8/8/8/8/R3K3 w - - 0 1");
        assert!(
            hanging.eval() > defended.eval(),
            "hanging={} defended={}",
            hanging.eval(),
            defended.eval()
        );

        // Minor attacking enemy rook beats passive minor.
        let minor_att_r = TestBoard::from_fen("4k3/r7/8/8/3B4/8/8/4K3 w - - 0 1");
        let minor_pass = TestBoard::from_fen("4k3/r7/8/8/8/3B4/8/4K3 w - - 0 1");
        assert!(
            minor_att_r.eval() > minor_pass.eval(),
            "att={} pass={}",
            minor_att_r.eval(),
            minor_pass.eval()
        );

        // Rook on 7th rank with enemy king on 7th and NO pawns on 7th vs rook on 6th.
        let r7_king_only = TestBoard::from_fen("8/4k1R1/8/8/8/8/8/4K3 w - - 0 1");
        let r6_king_only = TestBoard::from_fen("8/4k3/6R1/8/8/8/8/4K3 w - - 0 1");
        assert!(
            r7_king_only.eval() > r6_king_only.eval(),
            "r7_king_only={} r6_king_only={}",
            r7_king_only.eval(),
            r6_king_only.eval()
        );

        // Hanging enemy minor must score strictly HIGHER than defended-but-not-by-pawn weak minor,
        // which in turn scores higher than a pawn-defended minor.
        const _: () = assert!(THREAT_HANGING_MINOR_MG > THREAT_WEAK_MINOR_MG);
        const _: () = assert!(THREAT_HANGING_MINOR_EG > THREAT_WEAK_MINOR_EG);
        let hang_n = eval_threats(
            &TestBoard::from_fen("4k3/8/8/3n4/8/8/8/4K3 w - - 0 1").pieces[1],
            Square::from_uci("d5").unwrap().bb(),
            0,
            0,
            0,
            Square::from_uci("d5").unwrap().bb(),
            0,
        );
        let weak_n = eval_threats(
            &TestBoard::from_fen("4k3/8/8/3n4/8/8/8/4K3 w - - 0 1").pieces[1],
            Square::from_uci("d5").unwrap().bb(),
            Square::from_uci("d5").unwrap().bb(),
            0,
            0,
            Square::from_uci("d5").unwrap().bb(),
            0,
        );
        let safe_n = eval_threats(
            &TestBoard::from_fen("4k3/8/8/3n4/8/8/8/4K3 w - - 0 1").pieces[1],
            Square::from_uci("d5").unwrap().bb(),
            Square::from_uci("d5").unwrap().bb(),
            0,
            Square::from_uci("d5").unwrap().bb(),
            Square::from_uci("d5").unwrap().bb(),
            0,
        );
        assert!(hang_n.0 > weak_n.0 && weak_n.0 > safe_n.0);
        assert!(hang_n.1 > weak_n.1 && weak_n.1 > safe_n.1);

        // Pawn attacking enemy rook/queen, minor attacking queen, rook attacking queen.
        let p_att_r = TestBoard::from_fen("4k3/8/8/3r4/4P3/8/8/4K3 w - - 0 1");
        let p_no_r = TestBoard::from_fen("4k3/8/8/3r4/3P4/8/8/4K3 w - - 0 1");
        assert!(p_att_r.eval() > p_no_r.eval());

        let p_att_q = TestBoard::from_fen("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1");
        let p_no_q = TestBoard::from_fen("4k3/8/8/3q4/3P4/8/8/4K3 w - - 0 1");
        assert!(p_att_q.eval() > p_no_q.eval());

        let m_att_q = TestBoard::from_fen("4k3/q7/8/8/3B4/8/8/4K3 w - - 0 1");
        let m_no_q = TestBoard::from_fen("4k3/q7/8/8/8/3B4/8/4K3 w - - 0 1");
        assert!(m_att_q.eval() > m_no_q.eval());

        let r_att_q = TestBoard::from_fen("4k3/q7/8/8/8/8/8/R3K3 w - - 0 1");
        let r_no_q = TestBoard::from_fen("4k3/q7/8/8/8/8/8/1R2K3 w - - 0 1");
        assert!(r_att_q.eval() > r_no_q.eval());
    }

    #[test]
    fn bishop_pair_scales_mildly_with_pawn_count() {
        // Isolate bishop pair bonus directly with no pieces attacking each other:
        // compare identical BB positions with 0 pawns vs 16 pawns (starting ranks).
        let bp_open = TestBoard::from_fen("4k3/8/8/8/8/8/8/BB2K3 w - - 0 1");
        let bp_closed = TestBoard::from_fen("4k3/pppppppp/8/8/8/8/PPPPPPPP/BB2K3 w - - 0 1");
        // Verify bishop pair bonus is strictly stronger when fewer pawns are on board.
        let pair_delta = |b: &TestBoard| {
            let mut single = b.pieces;
            single[0][Piece::Bishop.index()] = Square::from_uci("a1").unwrap().bb();
            let s_pair = eval_side(
                Color::White,
                &b.pieces[0],
                b.pieces[0][0],
                b.pieces[1][0],
                pawn_attacks(Color::White, b.pieces[0][0]),
                pawn_attacks(Color::Black, b.pieces[1][0]),
                b.occ[0],
                b.all_occ,
                b.kings[0].index(),
                b.kings[1].index(),
            );
            let s_single = eval_side(
                Color::White,
                &single[0],
                single[0][0],
                single[1][0],
                pawn_attacks(Color::White, single[0][0]),
                pawn_attacks(Color::Black, single[1][0]),
                single[0][0] | single[0][2] | single[0][5],
                single[0][0] | single[0][2] | single[0][5] | b.occ[1],
                b.kings[0].index(),
                b.kings[1].index(),
            );
            (s_pair.mg - s_single.mg, s_pair.eg - s_single.eg)
        };
        let (open_mg, open_eg) = pair_delta(&bp_open);
        let (closed_mg, closed_eg) = pair_delta(&bp_closed);
        assert!(
            open_mg > closed_mg,
            "open_mg={open_mg} closed_mg={closed_mg}"
        );
        assert!(
            open_eg > closed_eg,
            "open_eg={open_eg} closed_eg={closed_eg}"
        );
    }
}
