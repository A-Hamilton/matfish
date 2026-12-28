//! Thin, 50-move-safe glue wrapping `matfish_tb::Tablebases` for `matfish::position::Position`.

use std::path::{Path, PathBuf};

use matfish_tb::{Color as TbColor, Piece as TbPiece, PieceKind as TbPieceKind, TbMove};
pub use matfish_tb::{Tablebases, Wdl};

use crate::movegen::generate_legal;
use crate::position::Position;
use crate::types::{Color, Move, MoveList, Piece, SCORE_MATE, Square};

/// Default relative directories searched when auto-loading `.mftb` files.
pub const DEFAULT_TB_DIRS: &[&str] = &["crates/matfish-tb/data", "data"];

/// Try to load `.mftb` tablebases from `path`.
pub fn load_dir(path: &Path) -> Result<Tablebases, String> {
    Tablebases::load_dir(path)
        .map_err(|e| format!("failed to load tablebases from '{}': {e}", path.display()))
}

/// Search common relative locations (and relative to the executable) for a valid `.mftb` directory.
pub fn auto_load() -> Option<(Tablebases, PathBuf)> {
    let mut candidates: Vec<PathBuf> = DEFAULT_TB_DIRS.iter().map(PathBuf::from).collect();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.extend(exe_relative_tb_candidates(dir));
    }

    for cand in candidates {
        if cand.join("KQK.mftb").is_file()
            && let Ok(tb) = Tablebases::load_dir(&cand)
        {
            return Some((tb, cand));
        }
    }
    None
}

/// Candidate `.mftb` directories derived from the executable's parent directory.
/// Covers:
/// - `<dir>/data` and `<dir>/../data` (packaged installs)
/// - `<dir>/../../../matfish-tb/data` (`crates/matfish/target/{debug,release}/matfish.exe`)
/// - `<dir>/../../../../matfish-tb/data` (`crates/matfish/target/<triple>/{debug,release}/matfish.exe`)
/// - `<dir>/../../../../crates/matfish-tb/data` (workspace `target/<triple>/{debug,release}/matfish.exe`)
/// - `<dir>/../../../crates/matfish-tb/data` (workspace `target/{debug,release}/matfish.exe`)
fn exe_relative_tb_candidates(dir: &Path) -> Vec<PathBuf> {
    let mut out = vec![dir.join("data"), dir.join("..").join("data")];
    let up3 = dir.join("..").join("..").join("..");
    let up4 = up3.join("..");
    // `crates/matfish/target/{debug,release}` -> `crates/matfish-tb/data`
    out.push(up3.join("matfish-tb").join("data"));
    // `crates/matfish/target/<triple>/{debug,release}` -> `crates/matfish-tb/data`
    out.push(up4.join("matfish-tb").join("data"));
    // workspace `target/{debug,release}` -> `crates/matfish-tb/data`
    out.push(up3.join("crates").join("matfish-tb").join("data"));
    // workspace `target/<triple>/{debug,release}` -> `crates/matfish-tb/data`
    out.push(up4.join("crates").join("matfish-tb").join("data"));
    out
}

#[inline(always)]
const fn map_color(c: Color) -> TbColor {
    match c {
        Color::White => TbColor::White,
        Color::Black => TbColor::Black,
    }
}

#[inline(always)]
const fn map_piece(p: Piece) -> TbPieceKind {
    match p {
        Piece::Pawn => TbPieceKind::Pawn,
        Piece::Knight => TbPieceKind::Knight,
        Piece::Bishop => TbPieceKind::Bishop,
        Piece::Rook => TbPieceKind::Rook,
        Piece::Queen => TbPieceKind::Queen,
        Piece::King => TbPieceKind::King,
    }
}

#[inline(always)]
const fn unmap_promo(p: Option<TbPieceKind>) -> Option<Piece> {
    match p {
        Some(TbPieceKind::Knight) => Some(Piece::Knight),
        Some(TbPieceKind::Bishop) => Some(Piece::Bishop),
        Some(TbPieceKind::Rook) => Some(Piece::Rook),
        Some(TbPieceKind::Queen) => Some(Piece::Queen),
        _ => None,
    }
}

/// Eligibility check matching `matfish-tb` constraints (<= 4 pieces, no castling, no EP).
#[inline(always)]
pub fn is_probeable(pos: &Position) -> bool {
    pos.all_occupancy().count_ones() <= 4 && pos.castling() == 0 && pos.ep_square() == Square::NONE
}

/// Extract up to 4 pieces from `pos` into a stack buffer (zero heap allocation).
#[inline]
fn extract_pieces(pos: &Position) -> ([TbPiece; 4], usize) {
    let mut buf = [TbPiece {
        color: TbColor::White,
        kind: TbPieceKind::King,
        square: 0,
    }; 4];
    let mut len = 0usize;
    for color in [Color::White, Color::Black] {
        let tb_color = map_color(color);
        for piece in Piece::ALL {
            let tb_kind = map_piece(piece);
            let mut bb = pos.pieces(color, piece);
            while bb != 0 {
                let sq = bb.trailing_zeros() as u8;
                bb &= bb - 1;
                if len >= 4 {
                    return (buf, 5);
                }
                buf[len] = TbPiece {
                    color: tb_color,
                    kind: tb_kind,
                    square: sq,
                };
                len += 1;
            }
        }
    }
    (buf, len)
}

/// Exact 50-move-rule guard: only trust a TB win/loss DTM when it finishes strictly before ply 100.
#[inline(always)]
pub const fn within_fifty_move_rule(halfmove: u16, dtm: u8) -> bool {
    halfmove as u32 + dtm as u32 <= 99
}

/// Raw tablebase WDL/DTM probe (no 50-move filter applied).
///
/// Returns `Some((wdl, dtm_plies))` from `pos.side_to_move()`'s perspective when eligible and covered.
#[inline]
pub fn probe_raw(tb: &Tablebases, pos: &Position) -> Option<(Wdl, u8)> {
    if !is_probeable(pos) {
        return None;
    }
    let (pieces, len) = extract_pieces(pos);
    if len > 4 {
        return None;
    }
    tb.probe(&pieces[..len], map_color(pos.side_to_move()))
}

/// 50-move-safe tablebase WDL/DTM probe.
///
/// Returns `None` for wins/losses whose pure DTM would exceed the 50-move rule
/// (`halfmove + dtm > 99`), so search falls back to normal alpha-beta in those cases.
#[inline]
pub fn probe_wdl_dtm(tb: &Tablebases, pos: &Position) -> Option<(Wdl, u8)> {
    let (wdl, dtm) = probe_raw(tb, pos)?;
    match wdl {
        Wdl::Draw => Some((Wdl::Draw, 0)),
        Wdl::Win | Wdl::Loss => {
            if within_fifty_move_rule(pos.halfmove(), dtm) {
                Some((wdl, dtm))
            } else {
                None
            }
        }
    }
}

/// 50-move-safe exact alpha-beta score from `pos.side_to_move()`'s perspective at `ply`.
#[inline]
pub fn probe_score(tb: &Tablebases, pos: &Position, ply: usize) -> Option<i32> {
    let (wdl, dtm) = probe_wdl_dtm(tb, pos)?;
    let score = match wdl {
        Wdl::Win => SCORE_MATE - ply as i32 - dtm as i32,
        Wdl::Loss => -SCORE_MATE + ply as i32 + dtm as i32,
        Wdl::Draw => 0,
    };
    Some(score)
}

/// Convert a `TbMove` to a 100%-exact legal `matfish::types::Move` by matching `generate_legal`.
fn match_legal_move(pos: &mut Position, tb_mv: TbMove) -> Option<Move> {
    let target_from = Square(tb_mv.from);
    let target_to = Square(tb_mv.to);
    let target_promo = unmap_promo(tb_mv.promotion);

    let mut legal = MoveList::new();
    generate_legal(pos, &mut legal);
    legal
        .as_slice()
        .iter()
        .copied()
        .find(|m| m.from() == target_from && m.to() == target_to && m.promotion() == target_promo)
}

/// 50-move-safe root tablebase lookup returning `(legal_best_move, wdl, dtm_plies)`.
///
/// Returns `None` when ineligible, unsupported, drawn by 0-byte table (`KK`/`KBK`/`KNK`),
/// or when a `Win`/`Loss` DTM fails the 50-move guard (`halfmove + dtm > 99`).
pub fn root_best_move(tb: &Tablebases, pos: &mut Position) -> Option<(Move, Wdl, u8)> {
    if !is_probeable(pos) {
        return None;
    }
    let (pieces, len) = extract_pieces(pos);
    if len > 4 {
        return None;
    }
    let (tb_mv, wdl, dtm) = tb.best_move(&pieces[..len], map_color(pos.side_to_move()))?;
    match wdl {
        Wdl::Draw => {}
        Wdl::Win | Wdl::Loss => {
            if !within_fifty_move_rule(pos.halfmove(), dtm) {
                return None;
            }
        }
    }
    let mv = match_legal_move(pos, tb_mv)?;
    Some((mv, wdl, dtm))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    fn tbs() -> &'static Tablebases {
        static TB: OnceLock<Tablebases> = OnceLock::new();
        TB.get_or_init(|| {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("matfish-tb")
                .join("data");
            load_dir(&dir).expect("crates/matfish-tb/data must contain .mftb files")
        })
    }

    fn play_out_tb(tb: &Tablebases, fen: &str, expected_dtm: u8) {
        let mut pos = Position::from_fen(fen).unwrap();
        let (wdl, dtm) = probe_raw(tb, &pos).unwrap();
        assert_eq!(
            (wdl, dtm),
            (Wdl::Win, expected_dtm),
            "unexpected probe for {fen}"
        );

        let mut remaining = expected_dtm;
        while remaining > 0 {
            let (mv, mw, md) = root_best_move(tb, &mut pos).unwrap_or_else(|| {
                panic!(
                    "missing TB root move at remaining={remaining} fen={}",
                    pos.to_fen()
                )
            });
            assert_eq!(md, remaining);
            let mut legal = MoveList::new();
            generate_legal(&mut pos, &mut legal);
            assert!(
                legal.as_slice().contains(&mv),
                "TB move {} not in legal moves for {}",
                mv.to_uci(),
                pos.to_fen()
            );
            assert!(pos.make_move(mv));
            remaining -= 1;
            if mw == Wdl::Win && remaining == 0 {
                assert!(pos.in_check(), "final move must deliver checkmate");
                let mut reply = MoveList::new();
                generate_legal(&mut pos, &mut reply);
                assert!(reply.is_empty(), "final position must be checkmate");
            }
        }
    }

    #[test]
    fn kqk_and_krk_exact_probe_and_root_move() {
        let tb = tbs();

        // KQK mate-in-1 (Qg7#)
        let mut kqk1 = Position::from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 0 1").unwrap();
        assert_eq!(probe_wdl_dtm(tb, &kqk1), Some((Wdl::Win, 1)));
        let (mv, wdl, dtm) = root_best_move(tb, &mut kqk1).unwrap();
        assert_eq!((wdl, dtm), (Wdl::Win, 1));
        assert!(kqk1.make_move(mv));
        assert!(kqk1.in_check());
        let mut reply = MoveList::new();
        generate_legal(&mut kqk1, &mut reply);
        assert!(reply.is_empty());

        // Flipped Black-stronger KQK mate-in-1
        let mut kqk1_b = Position::from_fen("8/8/8/8/8/5kq1/8/7K b - - 0 1").unwrap();
        assert_eq!(probe_wdl_dtm(tb, &kqk1_b), Some((Wdl::Win, 1)));
        let (mv_b, wdl_b, dtm_b) = root_best_move(tb, &mut kqk1_b).unwrap();
        assert_eq!((wdl_b, dtm_b), (Wdl::Win, 1));
        assert!(kqk1_b.make_move(mv_b));
        assert!(kqk1_b.in_check());
        reply.clear();
        generate_legal(&mut kqk1_b, &mut reply);
        assert!(reply.is_empty());

        // KRK win with playout
        let krk_fen = "8/8/8/4k3/8/8/4K3/4R3 w - - 0 1";
        let krk_pos = Position::from_fen(krk_fen).unwrap();
        let (krk_wdl, krk_dtm) = probe_wdl_dtm(tb, &krk_pos).unwrap();
        assert_eq!(krk_wdl, Wdl::Win);
        assert!(krk_dtm % 2 == 1 && krk_dtm <= 31);
        play_out_tb(tb, krk_fen, krk_dtm);
    }

    #[test]
    fn kbnk_mate_in_33_playout() {
        let tb = tbs();
        // Find a true DTM=65 (mate-in-33) KBNK position directly from the tablebase
        // and play it out to checkmate through `matfish::tb::root_best_move`.
        let raw = tb.raw_table(matfish_tb::TbKind::Kbnk);
        let idx = raw
            .iter()
            .position(|&b| b == 65)
            .expect("KBNK table must contain a mate-in-33 (dtm=65) position");
        let tpos = matfish_tb::movegen::index_to_pos(matfish_tb::TbKind::Kbnk, idx);
        let mut board = [[None; 8]; 8];
        let place = |board: &mut [[Option<char>; 8]; 8], sq: u8, ch: char| {
            board[(sq >> 3) as usize][(sq & 7) as usize] = Some(ch);
        };
        place(&mut board, tpos.wk, 'K');
        place(&mut board, tpos.bk, 'k');
        place(&mut board, tpos.p1, 'B');
        place(&mut board, tpos.p2, 'N');
        let mut fen = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for &cell in &board[r] {
                match cell {
                    Some(ch) => {
                        if empty > 0 {
                            fen.push((b'0' + empty) as char);
                            empty = 0;
                        }
                        fen.push(ch);
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                fen.push((b'0' + empty) as char);
            }
            if r > 0 {
                fen.push('/');
            }
        }
        fen.push_str(match tpos.stm {
            TbColor::White => " w - - 0 1",
            TbColor::Black => " b - - 0 1",
        });

        let pos = Position::from_fen(&fen).unwrap();
        assert_eq!(probe_wdl_dtm(tb, &pos), Some((Wdl::Win, 65)));
        assert_eq!(probe_score(tb, &pos, 0), Some(SCORE_MATE - 65));
        assert_eq!(probe_score(tb, &pos, 4), Some(SCORE_MATE - 69));
        play_out_tb(tb, &fen, 65);
    }

    #[test]
    fn kpk_rook_underpromotion_beats_queen_stalemate() {
        let tb = tbs();
        // White underpromotion b7b8r (b7b8q is stalemate!)
        let mut wpos = Position::from_fen("8/1P6/8/8/8/8/5K2/7k w - - 0 1").unwrap();
        assert_eq!(probe_wdl_dtm(tb, &wpos), Some((Wdl::Win, 3)));
        let (wmv, wwdl, wdtm) = root_best_move(tb, &mut wpos).unwrap();
        assert_eq!((wwdl, wdtm), (Wdl::Win, 3));
        assert_eq!(wmv.to_uci(), "b7b8r");
        assert_eq!(wmv.promotion(), Some(Piece::Rook));
        assert_eq!(wmv.flag(), Move::promo_flag(Piece::Rook, false));
        play_out_tb(tb, "8/1P6/8/8/8/8/5K2/7k w - - 0 1", 3);

        // Black underpromotion b2b1r (mirror orientation!)
        let mut bpos = Position::from_fen("7K/5k2/8/8/8/8/1p6/8 b - - 0 1").unwrap();
        assert_eq!(probe_wdl_dtm(tb, &bpos), Some((Wdl::Win, 3)));
        let (bmv, bwdl, bdtm) = root_best_move(tb, &mut bpos).unwrap();
        assert_eq!((bwdl, bdtm), (Wdl::Win, 3));
        assert_eq!(bmv.to_uci(), "b2b1r");
        assert_eq!(bmv.promotion(), Some(Piece::Rook));
        assert_eq!(bmv.flag(), Move::promo_flag(Piece::Rook, false));
        play_out_tb(tb, "7K/5k2/8/8/8/8/1p6/8 b - - 0 1", 3);
    }

    #[test]
    fn draws_kbk_knk_kk_and_fifty_move_guard() {
        let tb = tbs();
        for fen in [
            "8/8/4k3/8/8/4K3/8/8 w - - 0 1",
            "8/8/4k3/8/8/4K3/4B3/8 w - - 0 1",
            "8/8/4k3/8/8/4K3/4N3/8 b - - 0 1",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(probe_wdl_dtm(tb, &pos), Some((Wdl::Draw, 0)));
            assert_eq!(probe_score(tb, &pos, 5), Some(0));
        }

        // 50-move fallback: halfmove=90 with KRK Win(dtm=21) and Loss(dtm=20)
        let raw_krk = tb.raw_table(matfish_tb::TbKind::Krk);
        let idx = raw_krk
            .iter()
            .position(|&b| b == 21)
            .expect("KRK must contain a dtm=21 position");
        let tpos = matfish_tb::movegen::index_to_pos(matfish_tb::TbKind::Krk, idx);
        let mut board = [[None; 8]; 8];
        board[(tpos.wk >> 3) as usize][(tpos.wk & 7) as usize] = Some('K');
        board[(tpos.bk >> 3) as usize][(tpos.bk & 7) as usize] = Some('k');
        board[(tpos.p1 >> 3) as usize][(tpos.p1 & 7) as usize] = Some('R');
        let mut fen_base = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for &cell in &board[r] {
                match cell {
                    Some(ch) => {
                        if empty > 0 {
                            fen_base.push((b'0' + empty) as char);
                            empty = 0;
                        }
                        fen_base.push(ch);
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                fen_base.push((b'0' + empty) as char);
            }
            if r > 0 {
                fen_base.push('/');
            }
        }
        let stm_ch = if tpos.stm == TbColor::White { 'w' } else { 'b' };

        // halfmove=78 + dtm=21 = 99 <= 99 -> trusted!
        let mut pos_ok = Position::from_fen(&format!("{fen_base} {stm_ch} - - 78 50")).unwrap();
        assert_eq!(probe_wdl_dtm(tb, &pos_ok), Some((Wdl::Win, 21)));
        assert!(root_best_move(tb, &mut pos_ok).is_some());

        // halfmove=79 + dtm=21 = 100 > 99 -> NOT trusted!
        let mut pos_over = Position::from_fen(&format!("{fen_base} {stm_ch} - - 79 50")).unwrap();
        assert_eq!(probe_raw(tb, &pos_over), Some((Wdl::Win, 21)));
        assert_eq!(probe_wdl_dtm(tb, &pos_over), None);
        assert_eq!(probe_score(tb, &pos_over, 1), None);
        assert_eq!(root_best_move(tb, &mut pos_over), None);

        // halfmove=90 + dtm=21 = 111 > 99 -> NOT trusted!
        let mut pos_90 = Position::from_fen(&format!("{fen_base} {stm_ch} - - 90 50")).unwrap();
        assert_eq!(probe_wdl_dtm(tb, &pos_90), None);
        assert_eq!(root_best_move(tb, &mut pos_90), None);

        // Also test Loss(dtm=20) with halfmove=90 -> NOT trusted, halfmove=79 -> trusted!
        let idx_loss = raw_krk
            .iter()
            .position(|&b| b == 20)
            .expect("KRK must contain a dtm=20 loss position");
        let lpos = matfish_tb::movegen::index_to_pos(matfish_tb::TbKind::Krk, idx_loss);
        let mut lboard = [[None; 8]; 8];
        lboard[(lpos.wk >> 3) as usize][(lpos.wk & 7) as usize] = Some('K');
        lboard[(lpos.bk >> 3) as usize][(lpos.bk & 7) as usize] = Some('k');
        lboard[(lpos.p1 >> 3) as usize][(lpos.p1 & 7) as usize] = Some('R');
        let mut lfen_base = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for &cell in &lboard[r] {
                match cell {
                    Some(ch) => {
                        if empty > 0 {
                            lfen_base.push((b'0' + empty) as char);
                            empty = 0;
                        }
                        lfen_base.push(ch);
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                lfen_base.push((b'0' + empty) as char);
            }
            if r > 0 {
                lfen_base.push('/');
            }
        }
        let lstm_ch = if lpos.stm == TbColor::White { 'w' } else { 'b' };
        let mut lpos_ok = Position::from_fen(&format!("{lfen_base} {lstm_ch} - - 79 50")).unwrap();
        assert_eq!(probe_wdl_dtm(tb, &lpos_ok), Some((Wdl::Loss, 20)));
        assert_eq!(probe_score(tb, &lpos_ok, 2), Some(-SCORE_MATE + 22));
        assert!(root_best_move(tb, &mut lpos_ok).is_some());

        let mut lpos_90 = Position::from_fen(&format!("{lfen_base} {lstm_ch} - - 90 50")).unwrap();
        assert_eq!(probe_raw(tb, &lpos_90), Some((Wdl::Loss, 20)));
        assert_eq!(probe_wdl_dtm(tb, &lpos_90), None);
        assert_eq!(probe_score(tb, &lpos_90, 2), None);
        assert_eq!(root_best_move(tb, &mut lpos_90), None);

        // Exact boundary check helper (including halfmove=90 + dtm=20).
        assert!(within_fifty_move_rule(79, 20));
        assert!(!within_fifty_move_rule(80, 20));
        assert!(!within_fifty_move_rule(90, 20));
    }

    #[test]
    fn exe_relative_tb_candidates_resolve_cargo_layouts() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let expected_dir = manifest_dir
            .join("..")
            .join("matfish-tb")
            .join("data")
            .canonicalize()
            .expect("crates/matfish-tb/data must exist");

        let release_dir = manifest_dir.join("target").join("release");
        let found_release = exe_relative_tb_candidates(&release_dir)
            .into_iter()
            .any(|c| c.canonicalize().ok().as_ref() == Some(&expected_dir));
        assert!(
            found_release,
            "release exe dir {} did not resolve to {}",
            release_dir.display(),
            expected_dir.display()
        );

        let triple_release_dir = manifest_dir
            .join("target")
            .join("x86_64-pc-windows-gnu")
            .join("release");
        let found_triple = exe_relative_tb_candidates(&triple_release_dir)
            .into_iter()
            .any(|c| c.canonicalize().ok().as_ref() == Some(&expected_dir));
        assert!(
            found_triple,
            "triple release exe dir {} did not resolve to {}",
            triple_release_dir.display(),
            expected_dir.display()
        );
    }
}
