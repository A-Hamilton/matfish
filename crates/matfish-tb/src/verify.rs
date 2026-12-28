//! Independent forward-only mathematical proof verifier for solved endgame tables.
//!
//! Does NOT share predecessor generation or edge-counting state with the solver.
//! For every legal canonical state across all tables, it verifies:
//! - `Loss(0)`: side to move is in check and has 0 legal moves (exact checkmate).
//! - `Win(d)` (`d > 0`): `d` is odd, and there EXISTS at least one legal move reaching
//!   `Loss(d - 1)` (either in the same table or via promotion into a child table).
//! - `Loss(d)` (`d > 0`): `d` is even, side to move has >= 1 legal move, and EVERY legal
//!   move reaches `Win(d')` with `d' <= d - 1` and `max(d') == d - 1`.
//! - `Draw`: NO legal move reaches `Loss(..)`, and if there are 0 legal moves then side
//!   to move is NOT in check (exact stalemate).

use crate::movegen::{
    MoveResult, NO_PIECE, Pos, for_each_legal_move, index_to_pos, is_black_in_check, is_legal,
    pos_index,
};
use crate::solver::table_size;
use crate::types::{Color, PieceKind, TbError, TbKind, Wdl, decode_entry};

/// Per-table verification summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableVerifyStats {
    pub kind: TbKind,
    pub verified_states: usize,
    pub checkmates: usize,
    pub stalemates: usize,
    pub win_states: usize,
    pub draw_states: usize,
    pub loss_states: usize,
    pub max_dtm_white: u8,
    pub max_dtm_black: u8,
}

/// Complete verification report across all 5 stored tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyReport {
    pub tables: Vec<TableVerifyStats>,
}

/// Independently verify a single table `kind` against exact chess rules.
pub fn verify_table(
    kind: TbKind,
    data: &[u8],
    kqk: &[u8],
    krk: &[u8],
) -> Result<TableVerifyStats, TbError> {
    let expected = table_size(kind);
    if data.len() != expected {
        return Err(TbError::VerifyFailed {
            kind,
            index: 0,
            message: format!("expected {expected} bytes, got {}", data.len()),
        });
    }

    let mut verified_states = 0usize;
    let mut checkmates = 0usize;
    let mut stalemates = 0usize;
    let mut win_states = 0usize;
    let mut draw_states = 0usize;
    let mut loss_states = 0usize;
    let mut max_dtm_white = 0u8;
    let mut max_dtm_black = 0u8;

    for idx in 0..expected {
        let pos = index_to_pos(kind, idx);
        let legal = is_legal(kind, pos);
        let canon = legal && pos_index(kind, pos) == idx;
        let entry = decode_entry(data[idx]);

        if !canon {
            if entry.is_some() {
                return Err(TbError::VerifyFailed {
                    kind,
                    index: idx,
                    message: format!(
                        "non-canonical/illegal position {pos:?} (legal={legal}) has non-invalid entry {entry:?}"
                    ),
                });
            }
            continue;
        }

        let Some((wdl, dtm)) = entry else {
            return Err(TbError::VerifyFailed {
                kind,
                index: idx,
                message: format!("legal position {pos:?} is marked ENTRY_INVALID"),
            });
        };

        verified_states += 1;

        let mut move_count = 0usize;
        let mut has_loss_exact = false;
        let mut has_any_loss = false;
        let mut all_win = true;
        let mut max_child_win = 0u8;
        let mut best_child_loss: Option<u8> = None;
        let mut illegal_child: Option<String> = None;

        for_each_legal_move(kind, pos, |_from, _to, _promo, res| {
            if illegal_child.is_some() {
                return;
            }
            move_count += 1;
            let child = match res {
                MoveResult::SameTable(next) => {
                    if !is_legal(kind, next) {
                        illegal_child = Some(format!("illegal same-table child {next:?}"));
                        return;
                    }
                    let ni = pos_index(kind, next);
                    decode_entry(data[ni])
                }
                MoveResult::CaptureDraw => Some((Wdl::Draw, 0)),
                MoveResult::Promote { wk, bk, sq, promo } => match promo {
                    PieceKind::Queen => {
                        let cpos = Pos {
                            wk,
                            bk,
                            p1: sq,
                            p2: NO_PIECE,
                            stm: Color::Black,
                        };
                        if !is_legal(TbKind::Kqk, cpos) {
                            illegal_child = Some(format!("illegal KQK promo child {cpos:?}"));
                            return;
                        }
                        let ci = pos_index(TbKind::Kqk, cpos);
                        decode_entry(kqk[ci])
                    }
                    PieceKind::Rook => {
                        let cpos = Pos {
                            wk,
                            bk,
                            p1: sq,
                            p2: NO_PIECE,
                            stm: Color::Black,
                        };
                        if !is_legal(TbKind::Krk, cpos) {
                            illegal_child = Some(format!("illegal KRK promo child {cpos:?}"));
                            return;
                        }
                        let ci = pos_index(TbKind::Krk, cpos);
                        decode_entry(krk[ci])
                    }
                    PieceKind::Bishop | PieceKind::Knight => Some((Wdl::Draw, 0)),
                    PieceKind::Pawn | PieceKind::King => {
                        illegal_child = Some(format!("invalid promotion kind {promo:?}"));
                        return;
                    }
                },
            };

            match child {
                Some((Wdl::Loss, dc)) => {
                    has_any_loss = true;
                    if dtm > 0 && dc == dtm - 1 {
                        has_loss_exact = true;
                    }
                    best_child_loss = Some(match best_child_loss {
                        Some(prev) => prev.min(dc),
                        None => dc,
                    });
                    all_win = false;
                }
                Some((Wdl::Win, dc)) => {
                    if dc > max_child_win {
                        max_child_win = dc;
                    }
                }
                Some((Wdl::Draw, _)) => {
                    all_win = false;
                }
                None => {
                    illegal_child = Some(format!("move from {pos:?} resolved to ENTRY_INVALID"));
                    all_win = false;
                }
            }
        });

        if let Some(msg) = illegal_child {
            return Err(TbError::VerifyFailed {
                kind,
                index: idx,
                message: msg,
            });
        }

        let in_check = matches!(pos.stm, Color::Black) && is_black_in_check(kind, pos);

        match (wdl, dtm) {
            (Wdl::Loss, 0) => {
                if !in_check || move_count != 0 {
                    return Err(TbError::VerifyFailed {
                        kind,
                        index: idx,
                        message: format!(
                            "Loss(0) is not checkmate: in_check={in_check}, moves={move_count}, pos={pos:?}"
                        ),
                    });
                }
                checkmates += 1;
                loss_states += 1;
            }
            (Wdl::Win, d) => {
                if d == 0 || d & 1 == 0 {
                    return Err(TbError::VerifyFailed {
                        kind,
                        index: idx,
                        message: format!("Win({d}) has invalid parity/zero for {pos:?}"),
                    });
                }
                if !has_loss_exact {
                    return Err(TbError::VerifyFailed {
                        kind,
                        index: idx,
                        message: format!(
                            "Win({d}) has no legal move to Loss({}), best_loss={best_child_loss:?}, pos={pos:?}",
                            d - 1
                        ),
                    });
                }
                if let Some(best_dc) = best_child_loss
                    && best_dc != d - 1
                {
                    return Err(TbError::VerifyFailed {
                        kind,
                        index: idx,
                        message: format!(
                            "Win({d}) is non-optimal: faster mate exists via Loss({best_dc}), pos={pos:?}"
                        ),
                    });
                }
                win_states += 1;
                if d > max_dtm_white {
                    max_dtm_white = d;
                }
            }
            (Wdl::Loss, d) => {
                if d == 0 || d & 1 == 1 {
                    return Err(TbError::VerifyFailed {
                        kind,
                        index: idx,
                        message: format!("Loss({d}) has invalid parity for {pos:?}"),
                    });
                }
                if move_count == 0 {
                    return Err(TbError::VerifyFailed {
                        kind,
                        index: idx,
                        message: format!(
                            "Loss({d}) has 0 legal moves (should be 0/Draw), pos={pos:?}"
                        ),
                    });
                }
                if !all_win || max_child_win != d - 1 {
                    return Err(TbError::VerifyFailed {
                        kind,
                        index: idx,
                        message: format!(
                            "Loss({d}) violated: all_win={all_win}, max_child_win={max_child_win}, pos={pos:?}"
                        ),
                    });
                }
                loss_states += 1;
                if d > max_dtm_black {
                    max_dtm_black = d;
                }
            }
            (Wdl::Draw, 0) => {
                if has_any_loss {
                    return Err(TbError::VerifyFailed {
                        kind,
                        index: idx,
                        message: format!(
                            "Draw has winning move to Loss({best_child_loss:?}), pos={pos:?}"
                        ),
                    });
                }
                if move_count == 0 {
                    if in_check {
                        return Err(TbError::VerifyFailed {
                            kind,
                            index: idx,
                            message: format!(
                                "Draw with 0 moves is in check (checkmate!), pos={pos:?}"
                            ),
                        });
                    }
                    stalemates += 1;
                }
                draw_states += 1;
            }
            (Wdl::Draw, d) => {
                return Err(TbError::VerifyFailed {
                    kind,
                    index: idx,
                    message: format!("Draw has non-zero dtm={d} for {pos:?}"),
                });
            }
        }
    }

    Ok(TableVerifyStats {
        kind,
        verified_states,
        checkmates,
        stalemates,
        win_states,
        draw_states,
        loss_states,
        max_dtm_white,
        max_dtm_black,
    })
}
