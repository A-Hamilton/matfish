//! Clean-room pure-Rust, self-certifying endgame tablebase solver and O(1) lookup library.
//!
//! Supported endgames:
//! - **3-piece complete**: `KQK`, `KRK`, `KPK`, `KBK` (exact draw, 0 bytes), `KNK` (exact draw, 0 bytes)
//! - **2-piece trivial**: `KK` (exact draw, 0 bytes)
//! - **4-piece key wins**: `KBBK` (both same-colored and opposite-colored bishops), `KBNK`
//!
//! All stored tables use 1 byte per entry with exact parity-encoded DTM (`0..=253` plies),
//! `254` for illegal/unreachable states, and `255` for exact draws.

#![forbid(unsafe_code)]

pub mod format;
pub mod index;
pub mod movegen;
pub mod solver;
pub mod types;
pub mod verify;

use std::fs;
use std::path::Path;
use std::time::Instant;

use format::{TableFileStats, compute_max_dtm, decode_mftb, encode_mftb};
use movegen::{
    MoveResult, NO_PIECE, Pos, bishop_attacks, for_each_legal_move, is_legal, knight_attacks,
    pos_index,
};
use solver::{SolveStats, solve_table};
pub use types::{
    Color, ENTRY_DRAW, ENTRY_INVALID, MAX_DTM, Piece, PieceKind, TbError, TbKind, TbMove, Wdl,
    decode_entry, encode_entry, format_square, format_uci_move, parse_square,
};
use types::{flip_rank, kings_adjacent};
use verify::{VerifyReport, verify_table};

/// Loaded or freshly generated endgame tablebases providing O(1) exact probes.
#[derive(Clone, Debug)]
pub struct Tablebases {
    kqk: Vec<u8>,
    krk: Vec<u8>,
    kpk: Vec<u8>,
    kbbk: Vec<u8>,
    kbnk: Vec<u8>,
}

/// Combined stats for generating a full tablebase set.
#[derive(Clone, Debug)]
pub struct GenerationReport {
    pub tables: Vec<(SolveStats, std::time::Duration)>,
}

/// Normalized position mapped to the White-is-stronger internal orientation.
enum Normalized {
    DrawZeroBytes,
    Table {
        kind: TbKind,
        pos: Pos,
        flipped: bool,
    },
}

impl Tablebases {
    /// Generate all 5 stored tables in dependency order (`KQK`, `KRK`, `KPK`, `KBBK`, `KBNK`).
    pub fn generate_all() -> Result<(Self, GenerationReport), TbError> {
        let mut stats = Vec::with_capacity(5);

        let t0 = Instant::now();
        let (kqk, s_kqk) = solve_table(TbKind::Kqk, None, None)?;
        stats.push((s_kqk, t0.elapsed()));

        let t1 = Instant::now();
        let (krk, s_krk) = solve_table(TbKind::Krk, None, None)?;
        stats.push((s_krk, t1.elapsed()));

        let t2 = Instant::now();
        let (kpk, s_kpk) = solve_table(TbKind::Kpk, Some(&kqk), Some(&krk))?;
        stats.push((s_kpk, t2.elapsed()));

        let t3 = Instant::now();
        let (kbbk, s_kbbk) = solve_table(TbKind::Kbbk, None, None)?;
        stats.push((s_kbbk, t3.elapsed()));

        let t4 = Instant::now();
        let (kbnk, s_kbnk) = solve_table(TbKind::Kbnk, None, None)?;
        stats.push((s_kbnk, t4.elapsed()));

        Ok((
            Self {
                kqk,
                krk,
                kpk,
                kbbk,
                kbnk,
            },
            GenerationReport { tables: stats },
        ))
    }

    /// Borrow the raw canonical byte slice for a stored table.
    pub fn raw_table(&self, kind: TbKind) -> &[u8] {
        match kind {
            TbKind::Kqk => &self.kqk,
            TbKind::Krk => &self.krk,
            TbKind::Kpk => &self.kpk,
            TbKind::Kbbk => &self.kbbk,
            TbKind::Kbnk => &self.kbnk,
        }
    }

    /// Independently prove exact mathematical correctness of every legal state in all tables.
    pub fn verify_all(&self) -> Result<VerifyReport, TbError> {
        let mut tables = Vec::with_capacity(5);
        for kind in TbKind::ALL {
            let report = verify_table(kind, self.raw_table(kind), &self.kqk, &self.krk)?;
            tables.push(report);
        }
        Ok(VerifyReport { tables })
    }

    /// Save all 5 tables as compact `.mftb` files into `dir`.
    pub fn save_dir(&self, dir: &Path) -> Result<Vec<TableFileStats>, TbError> {
        fs::create_dir_all(dir).map_err(|e| TbError::Io(e.to_string()))?;
        let mut out = Vec::with_capacity(5);
        for kind in TbKind::ALL {
            let raw = self.raw_table(kind);
            let (max_w, max_b) = compute_max_dtm(raw);
            let (bytes, stats) = encode_mftb(kind, raw, max_w, max_b);
            let path = dir.join(kind.filename());
            fs::write(&path, bytes).map_err(|e| TbError::Io(format!("{}: {e}", path.display())))?;
            out.push(stats);
        }
        Ok(out)
    }

    /// Load and checksum-verify all 5 `.mftb` files from `dir`.
    pub fn load_dir(dir: &Path) -> Result<Self, TbError> {
        let load_one = |kind: TbKind| -> Result<Vec<u8>, TbError> {
            let path = dir.join(kind.filename());
            let bytes =
                fs::read(&path).map_err(|e| TbError::Io(format!("{}: {e}", path.display())))?;
            let (_, raw) = decode_mftb(&bytes, Some(kind))?;
            Ok(raw)
        };
        Ok(Self {
            kqk: load_one(TbKind::Kqk)?,
            krk: load_one(TbKind::Krk)?,
            kpk: load_one(TbKind::Kpk)?,
            kbbk: load_one(TbKind::Kbbk)?,
            kbnk: load_one(TbKind::Kbnk)?,
        })
    }

    /// O(1) exact tablebase probe for any supported piece placement and side to move.
    ///
    /// Returns `Some((wdl, dtm_plies))` relative to `side_to_move`, or `None` if the
    /// position is illegal or not covered by the supported endgames.
    pub fn probe(&self, pieces: &[Piece], side_to_move: Color) -> Option<(Wdl, u8)> {
        match normalize_position(pieces, side_to_move)? {
            Normalized::DrawZeroBytes => Some((Wdl::Draw, 0)),
            Normalized::Table { kind, pos, .. } => self.probe_pos(kind, pos),
        }
    }

    /// Convenience probe accepting a FEN string (uses piece placement and side to move).
    pub fn probe_fen(&self, fen: &str) -> Option<(Wdl, u8)> {
        let (pieces, stm) = parse_fen(fen)?;
        self.probe(&pieces, stm)
    }

    /// Find a DTM-optimal legal move for a position in one of the 5 stored tables.
    ///
    /// Returns `(best_move, wdl_after_best_move_for_stm, dtm_plies_for_stm)`.
    pub fn best_move(&self, pieces: &[Piece], side_to_move: Color) -> Option<(TbMove, Wdl, u8)> {
        let Normalized::Table { kind, pos, flipped } = normalize_position(pieces, side_to_move)?
        else {
            return None;
        };

        let mut best: Option<(TbMove, Wdl, u8)> = None;

        for_each_legal_move(kind, pos, |from, to, promo, res| {
            let child = match res {
                MoveResult::SameTable(next) => self.probe_pos(kind, next),
                MoveResult::CaptureDraw => Some((Wdl::Draw, 0)),
                MoveResult::Promote { wk, bk, sq, promo } => match promo {
                    PieceKind::Queen => self.probe_pos(
                        TbKind::Kqk,
                        Pos {
                            wk,
                            bk,
                            p1: sq,
                            p2: NO_PIECE,
                            stm: Color::Black,
                        },
                    ),
                    PieceKind::Rook => self.probe_pos(
                        TbKind::Krk,
                        Pos {
                            wk,
                            bk,
                            p1: sq,
                            p2: NO_PIECE,
                            stm: Color::Black,
                        },
                    ),
                    PieceKind::Bishop | PieceKind::Knight => Some((Wdl::Draw, 0)),
                    PieceKind::Pawn | PieceKind::King => None,
                },
            };

            let Some((child_wdl, child_dtm)) = child else {
                return;
            };

            // Convert child's perspective (opponent to move) to current side-to-move.
            let (cand_wdl, cand_dtm) = match child_wdl {
                Wdl::Loss => (Wdl::Win, child_dtm.saturating_add(1)),
                Wdl::Draw => (Wdl::Draw, 0),
                Wdl::Win => (Wdl::Loss, child_dtm.saturating_add(1)),
            };

            let mv = TbMove {
                from: if flipped { flip_rank(from) } else { from },
                to: if flipped { flip_rank(to) } else { to },
                promotion: promo,
            };

            let replace = match best {
                None => true,
                Some((_, best_wdl, best_dtm)) => {
                    is_better_move(cand_wdl, cand_dtm, best_wdl, best_dtm)
                }
            };
            if replace {
                best = Some((mv, cand_wdl, cand_dtm));
            }
        });

        best
    }

    #[inline]
    fn probe_pos(&self, kind: TbKind, pos: Pos) -> Option<(Wdl, u8)> {
        if !is_legal(kind, pos) {
            return None;
        }
        let idx = pos_index(kind, pos);
        decode_entry(self.raw_table(kind)[idx])
    }
}

#[inline]
fn is_better_move(cand_wdl: Wdl, cand_dtm: u8, best_wdl: Wdl, best_dtm: u8) -> bool {
    match (cand_wdl, best_wdl) {
        (Wdl::Win, Wdl::Win) => cand_dtm < best_dtm,
        (Wdl::Win, _) => true,
        (Wdl::Draw, Wdl::Loss) => true,
        (Wdl::Loss, Wdl::Loss) => cand_dtm > best_dtm,
        _ => false,
    }
}

fn normalize_position(pieces: &[Piece], side_to_move: Color) -> Option<Normalized> {
    if pieces.len() < 2 || pieces.len() > 4 {
        return None;
    }

    let mut occupied = 0u64;
    let mut wk: Option<u8> = None;
    let mut bk: Option<u8> = None;
    let mut w_other = [(PieceKind::Pawn, 0u8); 2];
    let mut w_len = 0usize;
    let mut b_other = [(PieceKind::Pawn, 0u8); 2];
    let mut b_len = 0usize;

    for &p in pieces {
        if p.square >= 64 {
            return None;
        }
        let bit = 1u64 << p.square;
        if occupied & bit != 0 {
            return None;
        }
        occupied |= bit;

        match (p.color, p.kind) {
            (Color::White, PieceKind::King) => {
                if wk.replace(p.square).is_some() {
                    return None;
                }
            }
            (Color::Black, PieceKind::King) => {
                if bk.replace(p.square).is_some() {
                    return None;
                }
            }
            (Color::White, kind) => {
                if w_len >= 2 {
                    return None;
                }
                w_other[w_len] = (kind, p.square);
                w_len += 1;
            }
            (Color::Black, kind) => {
                if b_len >= 2 {
                    return None;
                }
                b_other[b_len] = (kind, p.square);
                b_len += 1;
            }
        }
    }

    let wk_sq = wk?;
    let bk_sq = bk?;
    if kings_adjacent(wk_sq, bk_sq) {
        return None;
    }

    // Both sides having extra material is outside the supported tables.
    if w_len > 0 && b_len > 0 {
        return None;
    }

    // KK: exact draw (0 bytes).
    if w_len == 0 && b_len == 0 {
        return Some(Normalized::DrawZeroBytes);
    }

    // Flip colors vertically if Black holds the stronger material.
    let (flipped, n_wk, n_bk, stm, other, n_len) = if b_len > 0 {
        let mut flipped_other = b_other;
        for item in flipped_other.iter_mut().take(b_len) {
            item.1 = flip_rank(item.1);
        }
        (
            true,
            flip_rank(bk_sq),
            flip_rank(wk_sq),
            side_to_move.flip(),
            flipped_other,
            b_len,
        )
    } else {
        (false, wk_sq, bk_sq, side_to_move, w_other, w_len)
    };

    match n_len {
        1 => match other[0] {
            (PieceKind::Bishop, b_sq) => {
                if matches!(stm, Color::White) && bishop_attacks(b_sq, n_bk, n_wk, NO_PIECE) {
                    return None;
                }
                Some(Normalized::DrawZeroBytes)
            }
            (PieceKind::Knight, n_sq) => {
                if matches!(stm, Color::White) && knight_attacks(n_sq, n_bk) {
                    return None;
                }
                Some(Normalized::DrawZeroBytes)
            }
            (PieceKind::Queen, sq) => {
                let pos = Pos {
                    wk: n_wk,
                    bk: n_bk,
                    p1: sq,
                    p2: NO_PIECE,
                    stm,
                };
                is_legal(TbKind::Kqk, pos).then_some(Normalized::Table {
                    kind: TbKind::Kqk,
                    pos,
                    flipped,
                })
            }
            (PieceKind::Rook, sq) => {
                let pos = Pos {
                    wk: n_wk,
                    bk: n_bk,
                    p1: sq,
                    p2: NO_PIECE,
                    stm,
                };
                is_legal(TbKind::Krk, pos).then_some(Normalized::Table {
                    kind: TbKind::Krk,
                    pos,
                    flipped,
                })
            }
            (PieceKind::Pawn, sq) => {
                let pos = Pos {
                    wk: n_wk,
                    bk: n_bk,
                    p1: sq,
                    p2: NO_PIECE,
                    stm,
                };
                is_legal(TbKind::Kpk, pos).then_some(Normalized::Table {
                    kind: TbKind::Kpk,
                    pos,
                    flipped,
                })
            }
            (PieceKind::King, _) => None,
        },
        2 => match (other[0], other[1]) {
            ((PieceKind::Bishop, b1), (PieceKind::Bishop, b2)) => {
                let pos = Pos {
                    wk: n_wk,
                    bk: n_bk,
                    p1: b1,
                    p2: b2,
                    stm,
                };
                is_legal(TbKind::Kbbk, pos).then_some(Normalized::Table {
                    kind: TbKind::Kbbk,
                    pos,
                    flipped,
                })
            }
            ((PieceKind::Bishop, b), (PieceKind::Knight, n))
            | ((PieceKind::Knight, n), (PieceKind::Bishop, b)) => {
                let pos = Pos {
                    wk: n_wk,
                    bk: n_bk,
                    p1: b,
                    p2: n,
                    stm,
                };
                is_legal(TbKind::Kbnk, pos).then_some(Normalized::Table {
                    kind: TbKind::Kbnk,
                    pos,
                    flipped,
                })
            }
            _ => None,
        },
        _ => None,
    }
}

/// Parse piece placement and side to move from a FEN string.
pub fn parse_fen(fen: &str) -> Option<(Vec<Piece>, Color)> {
    let mut parts = fen.split_whitespace();
    let board = parts.next()?;
    let stm = match parts.next()? {
        "w" => Color::White,
        "b" => Color::Black,
        _ => return None,
    };

    let mut pieces = Vec::new();
    let mut rank: i8 = 7;
    let mut file: u8 = 0;

    for ch in board.chars() {
        match ch {
            '/' => {
                if file != 8 || rank == 0 {
                    return None;
                }
                rank -= 1;
                file = 0;
            }
            '1'..='8' => {
                let step = ch as u8 - b'0';
                file += step;
                if file > 8 {
                    return None;
                }
            }
            _ => {
                if file >= 8 {
                    return None;
                }
                let (color, kind) = match ch {
                    'P' => (Color::White, PieceKind::Pawn),
                    'N' => (Color::White, PieceKind::Knight),
                    'B' => (Color::White, PieceKind::Bishop),
                    'R' => (Color::White, PieceKind::Rook),
                    'Q' => (Color::White, PieceKind::Queen),
                    'K' => (Color::White, PieceKind::King),
                    'p' => (Color::Black, PieceKind::Pawn),
                    'n' => (Color::Black, PieceKind::Knight),
                    'b' => (Color::Black, PieceKind::Bishop),
                    'r' => (Color::Black, PieceKind::Rook),
                    'q' => (Color::Black, PieceKind::Queen),
                    'k' => (Color::Black, PieceKind::King),
                    _ => return None,
                };
                pieces.push(Piece {
                    color,
                    kind,
                    square: types::make_sq(file, rank as u8),
                });
                file += 1;
            }
        }
    }

    if rank != 0 || file != 8 {
        return None;
    }
    Some((pieces, stm))
}
