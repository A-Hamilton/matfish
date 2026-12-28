//! Exact linear-time edge-counting retrograde endgame solver.

use crate::index::{KBBK_SIZE, KBNK_SIZE, KPK_SIZE, KQK_SIZE, KRK_SIZE};
use crate::movegen::{
    MoveResult, Pos, for_each_legal_move, for_each_predecessor, index_to_pos, is_black_in_check,
    is_legal, pos_index,
};
use crate::types::{
    Color, ENTRY_DRAW, ENTRY_INVALID, MAX_DTM, PieceKind, TbError, TbKind, Wdl, decode_entry,
};

/// Return the canonical table length (in 1-byte entries) for `kind`.
pub const fn table_size(kind: TbKind) -> usize {
    match kind {
        TbKind::Kqk => KQK_SIZE,
        TbKind::Krk => KRK_SIZE,
        TbKind::Kpk => KPK_SIZE,
        TbKind::Kbbk => KBBK_SIZE,
        TbKind::Kbnk => KBNK_SIZE,
    }
}

/// Statistics collected during retrograde solving.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolveStats {
    pub kind: TbKind,
    pub total_entries: usize,
    pub legal_states: usize,
    pub win_states: usize,
    pub draw_states: usize,
    pub loss_states: usize,
    pub max_dtm_white: u8,
    pub max_dtm_black: u8,
}

/// Solve table `kind` using exact retrograde analysis.
///
/// For `TbKind::Kpk`, `kqk` and `krk` must be provided (already solved) to evaluate
/// pawn promotions exactly.
pub fn solve_table(
    kind: TbKind,
    kqk: Option<&[u8]>,
    krk: Option<&[u8]>,
) -> Result<(Vec<u8>, SolveStats), TbError> {
    let size = table_size(kind);
    let mut table = vec![ENTRY_INVALID; size];
    // Sentinel semantics while `table[idx] == ENTRY_INVALID`:
    //   rem_moves[idx] == 0   => illegal / already resolved
    //   rem_moves[idx] == 255 => unresolved legal state with a known draw/win exit (cannot lose)
    //   rem_moves[idx] 1..254 => unresolved legal state with that many distinct canonical successors left
    let mut rem_moves = vec![0u8; size];

    let mut cur_wave: Vec<u32> = Vec::new();
    let mut next_wave: Vec<u32> = Vec::new();
    let mut promo_buckets: Vec<Vec<u32>> = vec![Vec::new(); MAX_DTM as usize + 1];
    let mut remaining_promos: usize = 0;

    let mut succs: Vec<u32> = Vec::with_capacity(64);
    let mut preds: Vec<u32> = Vec::with_capacity(64);

    let mut legal_states: usize = 0;

    // Pass 1: classify immediate terminals (checkmates & stalemates) and count unique successors.
    for idx in 0..size {
        let pos = index_to_pos(kind, idx);
        if !is_legal(kind, pos) || pos_index(kind, pos) != idx {
            continue;
        }
        legal_states += 1;

        succs.clear();
        let mut total_moves = 0usize;
        let mut has_draw_exit = false;
        let mut best_promo_win: Option<u8> = None;

        for_each_legal_move(kind, pos, |_from, _to, _promo, res| {
            total_moves += 1;
            match res {
                MoveResult::SameTable(next) => {
                    let ni = pos_index(kind, next) as u32;
                    if !succs.contains(&ni) {
                        succs.push(ni);
                    }
                }
                MoveResult::CaptureDraw => {
                    has_draw_exit = true;
                }
                MoveResult::Promote { wk, bk, sq, promo } => {
                    let child_entry = match promo {
                        PieceKind::Queen => {
                            let child = kqk.expect("KQK required to solve KPK");
                            let ci = pos_index(
                                TbKind::Kqk,
                                Pos {
                                    wk,
                                    bk,
                                    p1: sq,
                                    p2: crate::movegen::NO_PIECE,
                                    stm: Color::Black,
                                },
                            );
                            decode_entry(child[ci])
                        }
                        PieceKind::Rook => {
                            let child = krk.expect("KRK required to solve KPK");
                            let ci = pos_index(
                                TbKind::Krk,
                                Pos {
                                    wk,
                                    bk,
                                    p1: sq,
                                    p2: crate::movegen::NO_PIECE,
                                    stm: Color::Black,
                                },
                            );
                            decode_entry(child[ci])
                        }
                        PieceKind::Bishop | PieceKind::Knight => Some((Wdl::Draw, 0)),
                        PieceKind::Pawn | PieceKind::King => unreachable!(),
                    };
                    match child_entry {
                        Some((Wdl::Loss, dc)) => {
                            let d = dc.saturating_add(1);
                            best_promo_win = Some(match best_promo_win {
                                Some(prev) => prev.min(d),
                                None => d,
                            });
                        }
                        Some((Wdl::Draw, _)) | Some((Wdl::Win, _)) => {
                            has_draw_exit = true;
                        }
                        None => {
                            panic!(
                                "illegal child promotion lookup in KPK: wk={wk} bk={bk} sq={sq} promo={promo:?}"
                            );
                        }
                    }
                }
            }
        });

        if total_moves == 0 {
            if matches!(pos.stm, Color::Black) && is_black_in_check(kind, pos) {
                table[idx] = 0; // Loss(0) checkmate
                cur_wave.push(idx as u32);
            } else {
                table[idx] = ENTRY_DRAW; // Stalemate
            }
        } else {
            if let Some(d) = best_promo_win {
                if d > MAX_DTM || d & 1 == 0 {
                    return Err(TbError::DtmOverflow { kind, index: idx });
                }
                promo_buckets[d as usize].push(idx as u32);
                remaining_promos += 1;
            }
            if has_draw_exit || succs.is_empty() {
                rem_moves[idx] = 255;
            } else {
                debug_assert!(succs.len() < 255);
                rem_moves[idx] = succs.len() as u8;
            }
        }
    }

    // Pass 2: exact wave-by-wave retrograde BFS.
    let mut d: usize = 0;
    loop {
        if cur_wave.is_empty() && remaining_promos == 0 {
            break;
        }
        if d > MAX_DTM as usize {
            return Err(TbError::DtmOverflow { kind, index: 0 });
        }

        if d & 1 == 1 {
            let bucket = std::mem::take(&mut promo_buckets[d]);
            remaining_promos -= bucket.len();
            for s in bucket {
                let si = s as usize;
                if table[si] == ENTRY_INVALID && rem_moves[si] != 0 {
                    table[si] = d as u8;
                    rem_moves[si] = 0;
                    cur_wave.push(s);
                }
            }
        }

        next_wave.clear();
        if d & 1 == 0 {
            // Even d => Loss(d): any unresolved legal predecessor wins immediately in d + 1.
            for &s in &cur_wave {
                let pos = index_to_pos(kind, s as usize);
                for_each_predecessor(kind, pos, |prev| {
                    let pi = pos_index(kind, prev);
                    if table[pi] == ENTRY_INVALID && rem_moves[pi] != 0 {
                        if d + 1 > MAX_DTM as usize {
                            return;
                        }
                        table[pi] = (d + 1) as u8;
                        rem_moves[pi] = 0;
                        next_wave.push(pi as u32);
                    }
                });
            }
            if d + 1 > MAX_DTM as usize && !cur_wave.is_empty() {
                // Verify no predecessor was silently dropped due to DTM overflow.
                for &s in &cur_wave {
                    let pos = index_to_pos(kind, s as usize);
                    let mut dropped = false;
                    for_each_predecessor(kind, pos, |prev| {
                        let pi = pos_index(kind, prev);
                        if table[pi] == ENTRY_INVALID && rem_moves[pi] != 0 {
                            dropped = true;
                        }
                    });
                    if dropped {
                        return Err(TbError::DtmOverflow {
                            kind,
                            index: s as usize,
                        });
                    }
                }
            }
        } else {
            // Odd d => Win(d): decrement unique canonical predecessor counts; 0 => Loss(d + 1).
            for &s in &cur_wave {
                let pos = index_to_pos(kind, s as usize);
                preds.clear();
                for_each_predecessor(kind, pos, |prev| {
                    let pi = pos_index(kind, prev) as u32;
                    if !preds.contains(&pi) {
                        preds.push(pi);
                    }
                });
                for &p in &preds {
                    let pi = p as usize;
                    if table[pi] == ENTRY_INVALID && rem_moves[pi] != 0 && rem_moves[pi] != 255 {
                        rem_moves[pi] -= 1;
                        if rem_moves[pi] == 0 {
                            if d + 1 > MAX_DTM as usize {
                                return Err(TbError::DtmOverflow { kind, index: pi });
                            }
                            table[pi] = (d + 1) as u8;
                            next_wave.push(p);
                        }
                    }
                }
            }
        }

        std::mem::swap(&mut cur_wave, &mut next_wave);
        d += 1;
    }

    // Pass 3: remaining unresolved legal states are exact draws; collect summary stats.
    let mut win_states = 0usize;
    let mut draw_states = 0usize;
    let mut loss_states = 0usize;
    let mut max_dtm_white = 0u8;
    let mut max_dtm_black = 0u8;

    for idx in 0..size {
        if table[idx] == ENTRY_INVALID {
            if rem_moves[idx] != 0 {
                table[idx] = ENTRY_DRAW;
                draw_states += 1;
            }
        } else if table[idx] == ENTRY_DRAW {
            draw_states += 1;
        } else if table[idx] & 1 == 1 {
            win_states += 1;
            if table[idx] > max_dtm_white {
                max_dtm_white = table[idx];
            }
        } else {
            loss_states += 1;
            if table[idx] > max_dtm_black {
                max_dtm_black = table[idx];
            }
        }
    }

    Ok((
        table,
        SolveStats {
            kind,
            total_entries: size,
            legal_states,
            win_states,
            draw_states,
            loss_states,
            max_dtm_white,
            max_dtm_black,
        },
    ))
}
