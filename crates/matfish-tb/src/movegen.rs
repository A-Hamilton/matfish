//! Exact move generation, check detection, legality checks, and predecessor generation
//! for `KQK`, `KRK`, `KPK`, `KBBK`, and `KBNK`.

use crate::index::{
    index_3piece_pawnless, index_kbbk, index_kbnk, index_kpk, unindex_3piece_pawnless,
    unindex_kbbk, unindex_kbnk, unindex_kpk,
};
use crate::types::{Color, PieceKind, TbKind, kings_adjacent, make_sq, sq_file, sq_rank};

pub const NO_PIECE: u8 = 255;

/// Internal board state for any of the 5 supported tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pos {
    pub wk: u8,
    pub bk: u8,
    /// `Q` (KQK), `R` (KRK), `P` (KPK), `B1` (KBBK), `B` (KBNK).
    pub p1: u8,
    /// `NO_PIECE` for 3-piece tables, `B2` (KBBK), `N` (KBNK).
    pub p2: u8,
    pub stm: Color,
}

const KING_DIRS: [(i8, i8); 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];

const ROOK_DIRS: [(i8, i8); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];
const QUEEN_DIRS: [(i8, i8); 8] = KING_DIRS;
const KNIGHT_DIRS: [(i8, i8); 8] = [
    (-2, -1),
    (-2, 1),
    (-1, -2),
    (-1, 2),
    (1, -2),
    (1, 2),
    (2, -1),
    (2, 1),
];

#[inline]
const fn step_sq(sq: u8, df: i8, dr: i8) -> Option<u8> {
    let f = sq_file(sq) as i8 + df;
    let r = sq_rank(sq) as i8 + dr;
    if f >= 0 && f < 8 && r >= 0 && r < 8 {
        Some(make_sq(f as u8, r as u8))
    } else {
        None
    }
}

#[inline]
const fn strictly_between_1d(a: u8, b: u8, m: u8) -> bool {
    (a < m && m < b) || (b < m && m < a)
}

#[inline]
const fn is_between_orth(a: u8, b: u8, mid: u8) -> bool {
    let af = sq_file(a);
    let ar = sq_rank(a);
    let bf = sq_file(b);
    let br = sq_rank(b);
    let mf = sq_file(mid);
    let mr = sq_rank(mid);
    if ar == br && mr == ar {
        strictly_between_1d(af, bf, mf)
    } else if af == bf && mf == af {
        strictly_between_1d(ar, br, mr)
    } else {
        false
    }
}

#[inline]
const fn is_between_diag(a: u8, b: u8, mid: u8) -> bool {
    let af = sq_file(a) as i32;
    let ar = sq_rank(a) as i32;
    let bf = sq_file(b) as i32;
    let br = sq_rank(b) as i32;
    let mf = sq_file(mid) as i32;
    let mr = sq_rank(mid) as i32;
    let df = bf - af;
    let dr = br - ar;
    if df == 0 || df.abs() != dr.abs() {
        return false;
    }
    let dm_f = mf - af;
    let dm_r = mr - ar;
    if dm_f * dr != dm_r * df {
        return false;
    }
    strictly_between_1d(af as u8, bf as u8, mf as u8)
        && strictly_between_1d(ar as u8, br as u8, mr as u8)
}

#[inline]
pub const fn rook_attacks(from: u8, target: u8, blocker1: u8, blocker2: u8) -> bool {
    if from == target {
        return false;
    }
    let same_line = sq_file(from) == sq_file(target) || sq_rank(from) == sq_rank(target);
    if !same_line {
        return false;
    }
    if blocker1 != NO_PIECE && is_between_orth(from, target, blocker1) {
        return false;
    }
    if blocker2 != NO_PIECE && is_between_orth(from, target, blocker2) {
        return false;
    }
    true
}

#[inline]
pub const fn bishop_attacks(from: u8, target: u8, blocker1: u8, blocker2: u8) -> bool {
    if from == target {
        return false;
    }
    let df = sq_file(from).abs_diff(sq_file(target));
    let dr = sq_rank(from).abs_diff(sq_rank(target));
    if df != dr {
        return false;
    }
    if blocker1 != NO_PIECE && is_between_diag(from, target, blocker1) {
        return false;
    }
    if blocker2 != NO_PIECE && is_between_diag(from, target, blocker2) {
        return false;
    }
    true
}

#[inline]
pub const fn queen_attacks(from: u8, target: u8, blocker1: u8, blocker2: u8) -> bool {
    rook_attacks(from, target, blocker1, blocker2)
        || bishop_attacks(from, target, blocker1, blocker2)
}

#[inline]
pub const fn knight_attacks(from: u8, target: u8) -> bool {
    let df = sq_file(from).abs_diff(sq_file(target));
    let dr = sq_rank(from).abs_diff(sq_rank(target));
    (df == 1 && dr == 2) || (df == 2 && dr == 1)
}

#[inline]
pub const fn pawn_attacks(wp: u8, target: u8) -> bool {
    let pr = sq_rank(wp);
    let tr = sq_rank(target);
    tr == pr + 1 && sq_file(wp).abs_diff(sq_file(target)) == 1
}

/// True if `target` is attacked by any White piece (excluding White's king).
#[inline]
pub const fn attacked_by_white_pieces(kind: TbKind, pos: Pos, target: u8) -> bool {
    match kind {
        TbKind::Kqk => queen_attacks(pos.p1, target, pos.wk, NO_PIECE),
        TbKind::Krk => rook_attacks(pos.p1, target, pos.wk, NO_PIECE),
        TbKind::Kpk => pawn_attacks(pos.p1, target),
        TbKind::Kbbk => {
            bishop_attacks(pos.p1, target, pos.wk, pos.p2)
                || bishop_attacks(pos.p2, target, pos.wk, pos.p1)
        }
        TbKind::Kbnk => {
            bishop_attacks(pos.p1, target, pos.wk, pos.p2) || knight_attacks(pos.p2, target)
        }
    }
}

/// True if `target` is attacked by any remaining White piece after Black captures the piece on `target`.
///
/// Used when checking if Black's king can legally capture a White piece on `target`:
/// White's king defends `target` via `kings_adjacent(pos.wk, target)`, and for 4-piece
/// tables the OTHER White piece can also defend `target`.
#[inline]
pub const fn black_king_attacked_at(kind: TbKind, pos: Pos, target: u8) -> bool {
    if kings_adjacent(pos.wk, target) {
        return true;
    }
    match kind {
        TbKind::Kqk => target != pos.p1 && queen_attacks(pos.p1, target, pos.wk, NO_PIECE),
        TbKind::Krk => target != pos.p1 && rook_attacks(pos.p1, target, pos.wk, NO_PIECE),
        TbKind::Kpk => target != pos.p1 && pawn_attacks(pos.p1, target),
        TbKind::Kbbk => {
            if target == pos.p1 {
                bishop_attacks(pos.p2, target, pos.wk, NO_PIECE)
            } else if target == pos.p2 {
                bishop_attacks(pos.p1, target, pos.wk, NO_PIECE)
            } else {
                bishop_attacks(pos.p1, target, pos.wk, pos.p2)
                    || bishop_attacks(pos.p2, target, pos.wk, pos.p1)
            }
        }
        TbKind::Kbnk => {
            if target == pos.p1 {
                knight_attacks(pos.p2, target)
            } else if target == pos.p2 {
                bishop_attacks(pos.p1, target, pos.wk, NO_PIECE)
            } else {
                bishop_attacks(pos.p1, target, pos.wk, pos.p2) || knight_attacks(pos.p2, target)
            }
        }
    }
}

/// True if Black's king is currently in check.
#[inline]
pub const fn is_black_in_check(kind: TbKind, pos: Pos) -> bool {
    attacked_by_white_pieces(kind, pos, pos.bk)
}

/// True if `pos` is a legal position in table `kind`.
#[inline]
pub const fn is_legal(kind: TbKind, pos: Pos) -> bool {
    if pos.wk >= 64 || pos.bk >= 64 || pos.p1 >= 64 {
        return false;
    }
    if pos.wk == pos.bk || pos.wk == pos.p1 || pos.bk == pos.p1 {
        return false;
    }
    if kings_adjacent(pos.wk, pos.bk) {
        return false;
    }
    match kind {
        TbKind::Kpk => {
            let r = sq_rank(pos.p1);
            if r == 0 || r == 7 {
                return false;
            }
        }
        TbKind::Kbbk | TbKind::Kbnk => {
            if pos.p2 >= 64 || pos.p2 == pos.wk || pos.p2 == pos.bk || pos.p2 == pos.p1 {
                return false;
            }
        }
        TbKind::Kqk | TbKind::Krk => {}
    }
    // Side NOT to move cannot be in check.
    // White's king is never in check when kings are non-adjacent.
    !(matches!(pos.stm, Color::White) && is_black_in_check(kind, pos))
}

/// Canonical table index for a legal `pos` in table `kind`.
#[inline]
pub const fn pos_index(kind: TbKind, pos: Pos) -> usize {
    let stm = pos.stm.index();
    match kind {
        TbKind::Kqk | TbKind::Krk => index_3piece_pawnless(pos.wk, pos.bk, pos.p1, stm),
        TbKind::Kpk => index_kpk(pos.wk, pos.bk, pos.p1, stm),
        TbKind::Kbbk => index_kbbk(pos.wk, pos.bk, pos.p1, pos.p2, stm),
        TbKind::Kbnk => index_kbnk(pos.wk, pos.bk, pos.p1, pos.p2, stm),
    }
}

/// Decode a canonical table index back to a `Pos`.
#[inline]
pub const fn index_to_pos(kind: TbKind, idx: usize) -> Pos {
    match kind {
        TbKind::Kqk | TbKind::Krk => {
            let (wk, bk, p1, stm) = unindex_3piece_pawnless(idx);
            Pos {
                wk,
                bk,
                p1,
                p2: NO_PIECE,
                stm: Color::from_index(stm),
            }
        }
        TbKind::Kpk => {
            let (wk, bk, p1, stm) = unindex_kpk(idx);
            Pos {
                wk,
                bk,
                p1,
                p2: NO_PIECE,
                stm: Color::from_index(stm),
            }
        }
        TbKind::Kbbk => {
            let (wk, bk, p1, p2, stm) = unindex_kbbk(idx);
            Pos {
                wk,
                bk,
                p1,
                p2,
                stm: Color::from_index(stm),
            }
        }
        TbKind::Kbnk => {
            let (wk, bk, p1, p2, stm) = unindex_kbnk(idx);
            Pos {
                wk,
                bk,
                p1,
                p2,
                stm: Color::from_index(stm),
            }
        }
    }
}

/// Transition produced by a single legal move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveResult {
    /// Stays inside the same table at `next`.
    SameTable(Pos),
    /// Black captured a White piece, entering `KK`/`KBK`/`KNK` (exact draw).
    CaptureDraw,
    /// White promoted the pawn in `KPK` to `promo_kind`.
    Promote {
        wk: u8,
        bk: u8,
        sq: u8,
        promo: PieceKind,
    },
}

/// Enumerate all legal moves from a legal `pos` in table `kind`, calling `f` for each move.
#[inline]
pub fn for_each_legal_move<F>(kind: TbKind, pos: Pos, mut f: F)
where
    F: FnMut(u8, u8, Option<PieceKind>, MoveResult),
{
    match pos.stm {
        Color::White => {
            // 1. White king moves.
            for (df, dr) in KING_DIRS {
                if let Some(to) = step_sq(pos.wk, df, dr)
                    && to != pos.p1
                    && to != pos.p2
                    && !kings_adjacent(to, pos.bk)
                {
                    let next = Pos {
                        wk: to,
                        bk: pos.bk,
                        p1: pos.p1,
                        p2: pos.p2,
                        stm: Color::Black,
                    };
                    f(pos.wk, to, None, MoveResult::SameTable(next));
                }
            }
            // 2. White piece moves.
            match kind {
                TbKind::Kqk => {
                    for_each_slide(pos.p1, &QUEEN_DIRS, pos.wk, pos.bk, NO_PIECE, |to| {
                        let next = Pos {
                            wk: pos.wk,
                            bk: pos.bk,
                            p1: to,
                            p2: NO_PIECE,
                            stm: Color::Black,
                        };
                        f(pos.p1, to, None, MoveResult::SameTable(next));
                    });
                }
                TbKind::Krk => {
                    for_each_slide(pos.p1, &ROOK_DIRS, pos.wk, pos.bk, NO_PIECE, |to| {
                        let next = Pos {
                            wk: pos.wk,
                            bk: pos.bk,
                            p1: to,
                            p2: NO_PIECE,
                            stm: Color::Black,
                        };
                        f(pos.p1, to, None, MoveResult::SameTable(next));
                    });
                }
                TbKind::Kpk => {
                    let pf = sq_file(pos.p1);
                    let pr = sq_rank(pos.p1);
                    let one_up = make_sq(pf, pr + 1);
                    if one_up != pos.wk && one_up != pos.bk {
                        if pr == 6 {
                            for promo in [
                                PieceKind::Queen,
                                PieceKind::Rook,
                                PieceKind::Bishop,
                                PieceKind::Knight,
                            ] {
                                f(
                                    pos.p1,
                                    one_up,
                                    Some(promo),
                                    MoveResult::Promote {
                                        wk: pos.wk,
                                        bk: pos.bk,
                                        sq: one_up,
                                        promo,
                                    },
                                );
                            }
                        } else {
                            let next = Pos {
                                wk: pos.wk,
                                bk: pos.bk,
                                p1: one_up,
                                p2: NO_PIECE,
                                stm: Color::Black,
                            };
                            f(pos.p1, one_up, None, MoveResult::SameTable(next));
                            if pr == 1 {
                                let two_up = make_sq(pf, 3);
                                if two_up != pos.wk && two_up != pos.bk {
                                    let next2 = Pos {
                                        wk: pos.wk,
                                        bk: pos.bk,
                                        p1: two_up,
                                        p2: NO_PIECE,
                                        stm: Color::Black,
                                    };
                                    f(pos.p1, two_up, None, MoveResult::SameTable(next2));
                                }
                            }
                        }
                    }
                }
                TbKind::Kbbk => {
                    for_each_slide(pos.p1, &BISHOP_DIRS, pos.wk, pos.bk, pos.p2, |to| {
                        let next = Pos {
                            wk: pos.wk,
                            bk: pos.bk,
                            p1: to,
                            p2: pos.p2,
                            stm: Color::Black,
                        };
                        f(pos.p1, to, None, MoveResult::SameTable(next));
                    });
                    for_each_slide(pos.p2, &BISHOP_DIRS, pos.wk, pos.bk, pos.p1, |to| {
                        let next = Pos {
                            wk: pos.wk,
                            bk: pos.bk,
                            p1: pos.p1,
                            p2: to,
                            stm: Color::Black,
                        };
                        f(pos.p2, to, None, MoveResult::SameTable(next));
                    });
                }
                TbKind::Kbnk => {
                    for_each_slide(pos.p1, &BISHOP_DIRS, pos.wk, pos.bk, pos.p2, |to| {
                        let next = Pos {
                            wk: pos.wk,
                            bk: pos.bk,
                            p1: to,
                            p2: pos.p2,
                            stm: Color::Black,
                        };
                        f(pos.p1, to, None, MoveResult::SameTable(next));
                    });
                    for (df, dr) in KNIGHT_DIRS {
                        if let Some(to) = step_sq(pos.p2, df, dr)
                            && to != pos.wk
                            && to != pos.bk
                            && to != pos.p1
                        {
                            let next = Pos {
                                wk: pos.wk,
                                bk: pos.bk,
                                p1: pos.p1,
                                p2: to,
                                stm: Color::Black,
                            };
                            f(pos.p2, to, None, MoveResult::SameTable(next));
                        }
                    }
                }
            }
        }
        Color::Black => {
            for (df, dr) in KING_DIRS {
                if let Some(to) = step_sq(pos.bk, df, dr)
                    && !black_king_attacked_at(kind, pos, to)
                {
                    if to == pos.p1 || to == pos.p2 {
                        f(pos.bk, to, None, MoveResult::CaptureDraw);
                    } else {
                        let next = Pos {
                            wk: pos.wk,
                            bk: to,
                            p1: pos.p1,
                            p2: pos.p2,
                            stm: Color::White,
                        };
                        f(pos.bk, to, None, MoveResult::SameTable(next));
                    }
                }
            }
        }
    }
}

#[inline]
fn for_each_slide<F>(from: u8, dirs: &[(i8, i8)], b1: u8, b2: u8, b3: u8, mut f: F)
where
    F: FnMut(u8),
{
    for &(df, dr) in dirs {
        let mut cur = from;
        while let Some(next) = step_sq(cur, df, dr) {
            if next == b1 || next == b2 || next == b3 {
                break;
            }
            f(next);
            cur = next;
        }
    }
}

/// Enumerate all legal same-table predecessors of a legal `pos` in table `kind`.
///
/// NOTE: May emit multiple pre-images that canonicalize to the same index; the solver
/// deduplicates by canonical index when decrementing `rem_moves`.
#[inline]
pub fn for_each_predecessor<F>(kind: TbKind, pos: Pos, mut f: F)
where
    F: FnMut(Pos),
{
    match pos.stm {
        Color::Black => {
            // Previous move was White.
            // 1. White king un-move.
            for (df, dr) in KING_DIRS {
                if let Some(prev_wk) = step_sq(pos.wk, df, dr) {
                    let prev = Pos {
                        wk: prev_wk,
                        bk: pos.bk,
                        p1: pos.p1,
                        p2: pos.p2,
                        stm: Color::White,
                    };
                    if is_legal(kind, prev) {
                        f(prev);
                    }
                }
            }
            // 2. White piece un-move.
            match kind {
                TbKind::Kqk => {
                    for_each_slide(pos.p1, &QUEEN_DIRS, pos.wk, pos.bk, NO_PIECE, |prev_p1| {
                        let prev = Pos {
                            wk: pos.wk,
                            bk: pos.bk,
                            p1: prev_p1,
                            p2: NO_PIECE,
                            stm: Color::White,
                        };
                        if is_legal(kind, prev) {
                            f(prev);
                        }
                    });
                }
                TbKind::Krk => {
                    for_each_slide(pos.p1, &ROOK_DIRS, pos.wk, pos.bk, NO_PIECE, |prev_p1| {
                        let prev = Pos {
                            wk: pos.wk,
                            bk: pos.bk,
                            p1: prev_p1,
                            p2: NO_PIECE,
                            stm: Color::White,
                        };
                        if is_legal(kind, prev) {
                            f(prev);
                        }
                    });
                }
                TbKind::Kpk => {
                    let pf = sq_file(pos.p1);
                    let pr = sq_rank(pos.p1);
                    if pr >= 2 {
                        let prev_one = make_sq(pf, pr - 1);
                        let prev = Pos {
                            wk: pos.wk,
                            bk: pos.bk,
                            p1: prev_one,
                            p2: NO_PIECE,
                            stm: Color::White,
                        };
                        if is_legal(kind, prev) {
                            f(prev);
                        }
                        if pr == 3 && prev_one != pos.wk && prev_one != pos.bk {
                            let prev_two = make_sq(pf, 1);
                            let prev2 = Pos {
                                wk: pos.wk,
                                bk: pos.bk,
                                p1: prev_two,
                                p2: NO_PIECE,
                                stm: Color::White,
                            };
                            if is_legal(kind, prev2) {
                                f(prev2);
                            }
                        }
                    }
                }
                TbKind::Kbbk => {
                    for_each_slide(pos.p1, &BISHOP_DIRS, pos.wk, pos.bk, pos.p2, |prev_p1| {
                        let prev = Pos {
                            wk: pos.wk,
                            bk: pos.bk,
                            p1: prev_p1,
                            p2: pos.p2,
                            stm: Color::White,
                        };
                        if is_legal(kind, prev) {
                            f(prev);
                        }
                    });
                    for_each_slide(pos.p2, &BISHOP_DIRS, pos.wk, pos.bk, pos.p1, |prev_p2| {
                        let prev = Pos {
                            wk: pos.wk,
                            bk: pos.bk,
                            p1: pos.p1,
                            p2: prev_p2,
                            stm: Color::White,
                        };
                        if is_legal(kind, prev) {
                            f(prev);
                        }
                    });
                }
                TbKind::Kbnk => {
                    for_each_slide(pos.p1, &BISHOP_DIRS, pos.wk, pos.bk, pos.p2, |prev_p1| {
                        let prev = Pos {
                            wk: pos.wk,
                            bk: pos.bk,
                            p1: prev_p1,
                            p2: pos.p2,
                            stm: Color::White,
                        };
                        if is_legal(kind, prev) {
                            f(prev);
                        }
                    });
                    for (df, dr) in KNIGHT_DIRS {
                        if let Some(prev_p2) = step_sq(pos.p2, df, dr) {
                            let prev = Pos {
                                wk: pos.wk,
                                bk: pos.bk,
                                p1: pos.p1,
                                p2: prev_p2,
                                stm: Color::White,
                            };
                            if is_legal(kind, prev) {
                                f(prev);
                            }
                        }
                    }
                }
            }
        }
        Color::White => {
            // Previous move was Black king move (non-capture).
            for (df, dr) in KING_DIRS {
                if let Some(prev_bk) = step_sq(pos.bk, df, dr) {
                    let prev = Pos {
                        wk: pos.wk,
                        bk: prev_bk,
                        p1: pos.p1,
                        p2: pos.p2,
                        stm: Color::Black,
                    };
                    if is_legal(kind, prev) {
                        f(prev);
                    }
                }
            }
        }
    }
}
