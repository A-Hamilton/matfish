//! Standard perft and divide move-generation verification routines.

use crate::movegen::generate_pseudo_legal;
use crate::position::Position;
use crate::types::{Move, MoveList};

/// Counts leaf nodes reachable from `pos` at exact ply `depth`.
pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut moves = MoveList::new();
    generate_pseudo_legal(pos, &mut moves);

    let mut nodes = 0u64;
    if depth == 1 {
        for &mv in moves.as_slice() {
            if pos.make_move(mv) {
                nodes += 1;
                pos.unmake_move();
            }
        }
        return nodes;
    }

    for &mv in moves.as_slice() {
        if pos.make_move(mv) {
            nodes += perft(pos, depth - 1);
            pos.unmake_move();
        }
    }
    nodes
}

/// Returns per-root-move perft node counts at `depth`.
pub fn divide(pos: &mut Position, depth: u32) -> Vec<(Move, u64)> {
    if depth == 0 {
        return Vec::new();
    }
    let mut moves = MoveList::new();
    generate_pseudo_legal(pos, &mut moves);
    let mut out = Vec::with_capacity(moves.len());
    for &mv in moves.as_slice() {
        if pos.make_move(mv) {
            let count = perft(pos, depth - 1);
            pos.unmake_move();
            out.push((mv, count));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{generate_captures, generate_legal, parse_uci_move};
    use crate::types::{BENCH_FENS, STARTPOS_FEN, Square};

    fn assert_perft_suite(name: &str, fen: &str, expected: &[u64]) {
        let mut pos = Position::from_fen(fen).expect("valid perft FEN");
        let start_hash = pos.hash();
        let start_fen = pos.to_fen();

        for (i, &exp) in expected.iter().enumerate() {
            let depth = (i + 1) as u32;
            let got = perft(&mut pos, depth);
            assert_eq!(got, exp, "{name} depth {depth} mismatch");
            assert_eq!(pos.hash(), start_hash, "{name} hash drift at depth {depth}");
            assert_eq!(pos.hash(), pos.compute_hash());
            assert_eq!(pos.to_fen(), start_fen, "{name} FEN drift at depth {depth}");
        }
    }

    #[test]
    fn perft_startpos() {
        assert_perft_suite(
            "startpos",
            STARTPOS_FEN,
            &[20, 400, 8_902, 197_281, 4_865_609],
        );
    }

    #[test]
    fn perft_kiwipete() {
        assert_perft_suite(
            "kiwipete",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            &[48, 2_039, 97_862, 4_085_603],
        );
    }

    #[test]
    fn perft_position3() {
        assert_perft_suite(
            "position3",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            &[14, 191, 2_812, 43_238, 674_624],
        );
    }

    #[test]
    fn perft_position4() {
        assert_perft_suite(
            "position4",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            &[6, 264, 9_467, 422_333],
        );
    }

    #[test]
    fn perft_position5() {
        assert_perft_suite(
            "position5",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            &[44, 1_486, 62_379, 2_103_487],
        );
    }

    #[test]
    fn perft_position6() {
        assert_perft_suite(
            "position6",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            &[46, 2_079, 89_890, 3_894_594],
        );
    }

    #[test]
    fn divide_sums_to_perft() {
        let mut pos = Position::startpos();
        let div = divide(&mut pos, 3);
        assert_eq!(div.len(), 20);
        let sum: u64 = div.iter().map(|&(_, n)| n).sum();
        assert_eq!(sum, 8_902);
        assert!(divide(&mut pos, 0).is_empty());
        assert_eq!(perft(&mut pos, 0), 1);
    }

    #[test]
    fn fen_round_trip_and_validation() {
        for &fen in BENCH_FENS {
            let pos = Position::from_fen(fen).expect("valid bench FEN");
            assert_eq!(pos.to_fen(), fen);
            assert_eq!(pos.hash(), pos.compute_hash());
        }

        // 4-field FEN defaults clocks to 0 / 1.
        let p4 =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -").unwrap();
        assert_eq!(p4.to_fen(), STARTPOS_FEN);

        // Invalid FENs rejected cleanly.
        assert!(Position::from_fen("invalid").is_err());
        assert!(Position::from_fen("8/8/8/8/8/8/8/8 w - - 0 1").is_err());
        assert!(
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1").is_err()
        );
        assert!(
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w X - 0 1").is_err()
        );
        assert!(
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KK - 0 1").is_err()
        );
        assert!(
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w kqk - 0 1").is_err()
        );
        assert!(
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e4 0 1")
                .is_err()
        );
        assert!(
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 0").is_err()
        );
        // Bogus en passant squares (missing opposing pawn or occupied target) must be rejected.
        assert!(Position::from_fen("4k3/8/8/4P3/8/8/8/4K3 w - d6 0 1").is_err());
        assert!(Position::from_fen("4k3/8/3p4/3pP3/8/8/8/4K3 w - d6 0 1").is_err());
        assert!(Position::from_fen("4k3/8/3K4/3pP3/8/8/8/8 w - d6 0 1").is_err());
        assert!(Position::from_fen("4k3/8/8/8/3p4/8/8/4K3 b - e3 0 1").is_err());
        assert!(Position::from_fen("4k3/8/8/8/3pP3/4P3/8/4K3 b - e3 0 1").is_err());
    }

    #[test]
    fn max_clocks_and_non_ascii_uci_move() {
        let mut pos =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 65535 65535")
                .unwrap();
        let start_fen = pos.to_fen();
        let start_hash = pos.hash();

        // Non-ASCII UTF-8 strings of byte len 4/5 must return None instead of panicking on char boundaries.
        assert!(parse_uci_move(&mut pos, "eé4").is_none());
        assert!(parse_uci_move(&mut pos, "e2eé").is_none());
        assert!(parse_uci_move(&mut pos, "éé").is_none());

        // Quiet moves at u16::MAX clocks must neither panic in debug nor wrap to 0 in release.
        let nf3 = parse_uci_move(&mut pos, "g1f3").unwrap();
        assert!(pos.make_move(nf3));
        assert_eq!(pos.halfmove(), u16::MAX);
        assert_eq!(pos.fullmove(), u16::MAX);
        let nf6 = parse_uci_move(&mut pos, "g8f6").unwrap();
        assert!(pos.make_move(nf6));
        assert_eq!(pos.halfmove(), u16::MAX);
        assert_eq!(pos.fullmove(), u16::MAX);
        assert_eq!(pos.hash(), pos.compute_hash());
        assert!(pos.to_fen().ends_with(" 65535 65536"));

        pos.unmake_move();
        pos.unmake_move();
        assert_eq!(pos.to_fen(), start_fen);
        assert_eq!(pos.hash(), start_hash);
        assert_eq!(pos.halfmove(), u16::MAX);
        assert_eq!(pos.fullmove(), u16::MAX);
    }

    #[test]
    fn board_state_invariants_after_special_moves() {
        let assert_invariants = |pos: &Position| {
            let mut white_occ = 0u64;
            let mut black_occ = 0u64;
            for sq_idx in 0..64u8 {
                let sq = Square(sq_idx);
                let bb = sq.bb();
                match pos.piece_on(sq) {
                    Some((c, p)) => {
                        assert_ne!(pos.pieces(c, p) & bb, 0);
                        if c == crate::types::Color::White {
                            white_occ |= bb;
                        } else {
                            black_occ |= bb;
                        }
                        if p == crate::types::Piece::King {
                            assert_eq!(pos.king_square(c), sq);
                        }
                    }
                    None => {
                        assert_eq!(pos.all_occupancy() & bb, 0);
                    }
                }
            }
            assert_eq!(pos.occupancy(crate::types::Color::White), white_occ);
            assert_eq!(pos.occupancy(crate::types::Color::Black), black_occ);
            assert_eq!(pos.all_occupancy(), white_occ | black_occ);
            assert_eq!(white_occ & black_occ, 0);
            assert_eq!(pos.hash(), pos.compute_hash());
        };

        let mut pos =
            Position::from_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1")
                .unwrap();
        assert_invariants(&pos);
        for u in ["d2d4", "b2a1q", "d1a1", "a3b2"] {
            let mv = parse_uci_move(&mut pos, u).unwrap();
            assert!(pos.make_move(mv));
            assert_invariants(&pos);
        }
        for _ in 0..4 {
            pos.unmake_move();
            assert_invariants(&pos);
        }

        // EP + castling + rook capture stripping castling rights.
        let mut pos2 = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        assert_invariants(&pos2);
        for u in ["e1g1", "h3g2", "a2a4", "b4a3", "e2a6", "e8g8"] {
            let mv = parse_uci_move(&mut pos2, u).unwrap();
            assert!(pos2.make_move(mv));
            assert_invariants(&pos2);
        }
        for _ in 0..6 {
            pos2.unmake_move();
            assert_invariants(&pos2);
        }
    }

    #[test]
    fn zobrist_and_fen_round_trip_special_moves() {
        // Exercises double pushes, EP, captures, castling, rook capture stripping rights, promotions.
        let cases = [
            (
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                vec!["e1g1", "h3g2", "a2a4", "b4a3", "e2a6"],
            ),
            (
                "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
                vec!["d2d4", "b2a1q", "d1a1", "a3b2"],
            ),
            (
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                vec!["e1c1", "e8g8"],
            ),
        ];

        for (fen, ucis) in cases {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut snapshots = vec![(pos.to_fen(), pos.hash())];
            for u in &ucis {
                let mv = parse_uci_move(&mut pos, u)
                    .unwrap_or_else(|| panic!("move {u} illegal in {}", pos.to_fen()));
                assert!(pos.make_move(mv));
                assert_eq!(pos.hash(), pos.compute_hash(), "hash mismatch after {u}");
                snapshots.push((pos.to_fen(), pos.hash()));
            }
            for i in (0..ucis.len()).rev() {
                pos.unmake_move();
                assert_eq!(pos.to_fen(), snapshots[i].0);
                assert_eq!(pos.hash(), snapshots[i].1);
                assert_eq!(pos.hash(), pos.compute_hash());
            }
        }
    }

    #[test]
    fn castling_ep_and_promotion_edge_cases() {
        // Queenside castling allowed when b1 is attacked, blocked when c1/d1/e1 attacked.
        let mut b1_attacked = Position::from_fen("1r2k3/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
        assert!(parse_uci_move(&mut b1_attacked, "e1c1").is_some());
        assert!(parse_uci_move(&mut b1_attacked, "e1g1").is_some());

        let mut c1_attacked = Position::from_fen("2r1k3/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
        assert!(parse_uci_move(&mut c1_attacked, "e1c1").is_none());

        let mut d1_attacked = Position::from_fen("3rk3/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
        assert!(parse_uci_move(&mut d1_attacked, "e1c1").is_none());

        let mut in_check = Position::from_fen("4rk2/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
        assert!(parse_uci_move(&mut in_check, "e1c1").is_none());
        assert!(parse_uci_move(&mut in_check, "e1g1").is_none());

        // Capturing an unmoved rook strips the opponent's castling right.
        let mut cap_rook = Position::from_fen("r3k2r/8/8/8/8/8/7R/4K3 w kq - 0 1").unwrap();
        let mv = parse_uci_move(&mut cap_rook, "h2h8").unwrap();
        assert!(cap_rook.make_move(mv));
        assert_eq!(cap_rook.castling(), 8); // only 'q' remains
        assert_eq!(cap_rook.hash(), cap_rook.compute_hash());
        cap_rook.unmake_move();
        assert_eq!(cap_rook.castling(), 12);

        // Horizontal en passant pin (b5xc6 exposes White king on a5 to Black rook on h5).
        let mut ep_pin = Position::from_fen("8/8/8/KPp4r/8/8/8/4k3 w - c6 0 1").unwrap();
        assert!(parse_uci_move(&mut ep_pin, "b5c6").is_none());

        // Legal en passant removes captured pawn and updates ep_square.
        let mut ep_ok = Position::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        let ep_mv = parse_uci_move(&mut ep_ok, "e5d6").unwrap();
        assert!(ep_mv.is_ep());
        assert_eq!(ep_ok.captured_piece(ep_mv), Some(crate::types::Piece::Pawn));
        assert!(ep_ok.make_move(ep_mv));
        assert!(ep_ok.piece_on(Square::from_uci("d5").unwrap()).is_none());
        assert_eq!(ep_ok.ep_square(), Square::NONE);
        assert_eq!(ep_ok.hash(), ep_ok.compute_hash());
        ep_ok.unmake_move();
        assert!(ep_ok.piece_on(Square::from_uci("d5").unwrap()).is_some());
        assert_eq!(ep_ok.ep_square(), Square::from_uci("d6").unwrap().0);

        // All four underpromotions parse and execute.
        let mut promo = Position::from_fen("3q2k1/4P3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        for p in ["n", "b", "r", "q"] {
            let u_push = format!("e7e8{p}");
            let u_cap = format!("e7d8{p}");
            let u_cap_upper = format!("e7d8{}", p.to_ascii_uppercase());
            let mp = parse_uci_move(&mut promo, &u_push).unwrap();
            assert!(mp.is_promotion() && !mp.is_capture());
            assert!(promo.make_move(mp));
            assert_eq!(promo.hash(), promo.compute_hash());
            promo.unmake_move();

            let mc = parse_uci_move(&mut promo, &u_cap).unwrap();
            assert_eq!(parse_uci_move(&mut promo, &u_cap_upper), Some(mc));
            assert!(mc.is_promotion() && mc.is_capture());
            assert!(promo.make_move(mc));
            assert_eq!(promo.hash(), promo.compute_hash());
            promo.unmake_move();
        }
        assert!(parse_uci_move(&mut promo, "e7e8k").is_none());
        assert!(parse_uci_move(&mut promo, "e7e8").is_none());
    }

    #[test]
    fn null_move_and_repetition_detection() {
        let mut pos = Position::startpos();
        // Create ep square with 1. e4.
        let e4 = parse_uci_move(&mut pos, "e2e4").unwrap();
        assert!(pos.make_move(e4));
        assert_eq!(pos.ep_square(), Square::from_uci("e3").unwrap().0);
        let before_fen = pos.to_fen();
        let before_hash = pos.hash();
        let before_hm = pos.halfmove();
        let before_fm = pos.fullmove();

        pos.make_null_move();
        assert_eq!(pos.ep_square(), Square::NONE);
        assert_eq!(pos.side_to_move(), crate::types::Color::White);
        assert_eq!(pos.hash(), pos.compute_hash());
        pos.undo_null_move();

        assert_eq!(pos.to_fen(), before_fen);
        assert_eq!(pos.hash(), before_hash);
        assert_eq!(pos.halfmove(), before_hm);
        assert_eq!(pos.fullmove(), before_fm);

        // Two-fold repetition via knight shuffle.
        let mut rep = Position::startpos();
        assert!(!rep.is_repetition());
        for u in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            let mv = parse_uci_move(&mut rep, u).unwrap();
            assert!(rep.make_move(mv));
        }
        assert!(rep.is_repetition());

        // Null move prevents false repetition across null boundary.
        rep.make_null_move();
        assert!(!rep.is_repetition());
        rep.undo_null_move();
        assert!(rep.is_repetition());

        // Irreversible pawn move clears repetition window.
        let a3 = parse_uci_move(&mut rep, "a2a3").unwrap();
        assert!(rep.make_move(a3));
        assert!(!rep.is_repetition());
    }

    #[test]
    fn generate_captures_matches_tactical_subset() {
        let fens = [
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        ];
        for fen in fens {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut legal = MoveList::new();
            generate_legal(&mut pos, &mut legal);
            let mut expected: Vec<u16> = legal
                .as_slice()
                .iter()
                .copied()
                .filter(|m| m.is_tactical())
                .map(|m| m.0)
                .collect();
            expected.sort_unstable();

            let mut caps = MoveList::new();
            generate_captures(&pos, &mut caps);
            let mut got = Vec::new();
            for &mv in caps.as_slice() {
                assert!(
                    mv.is_tactical(),
                    "non-tactical move {} in generate_captures",
                    mv.to_uci()
                );
                assert!(!mv.is_castle());
                if pos.make_move(mv) {
                    pos.unmake_move();
                    got.push(mv.0);
                }
            }
            got.sort_unstable();
            assert_eq!(got, expected, "tactical move mismatch for {fen}");
        }
    }
}
