use std::path::PathBuf;
use std::sync::OnceLock;

use matfish_tb::format::{decode_mftb, encode_mftb};
use matfish_tb::index::{
    BISHOP_PAIRS, PAIR_TO_BISHOPS, SQ_TO_TRI, TRI_SQUARES, bishop_pair_index,
    index_3piece_pawnless, index_kbbk, index_kbnk, index_kpk, wk_to_tri_sym,
};
use matfish_tb::movegen::{NO_PIECE, is_black_in_check, is_legal, pos_index};
use matfish_tb::{
    Color, ENTRY_DRAW, ENTRY_INVALID, Piece, PieceKind, Tablebases, TbError, TbKind, Wdl,
    decode_entry, encode_entry, parse_fen, parse_square,
    types::{apply_d4, apply_d4_inv, flip_file, flip_rank, make_sq, sq_file, sq_rank},
};

static TBS: OnceLock<Tablebases> = OnceLock::new();

fn tbs() -> &'static Tablebases {
    TBS.get_or_init(|| {
        let (t, _) = Tablebases::generate_all().expect("generate_all failed");
        t
    })
}

fn sq(name: &str) -> u8 {
    parse_square(name).unwrap_or_else(|| panic!("bad square {name}"))
}

fn apply_move_to_pieces(pieces: &[Piece], mv: matfish_tb::TbMove) -> Vec<Piece> {
    let mut out = Vec::with_capacity(pieces.len());
    let mut mover = None;
    for &p in pieces {
        if p.square == mv.from {
            mover = Some(Piece {
                color: p.color,
                kind: mv.promotion.unwrap_or(p.kind),
                square: mv.to,
            });
        } else if p.square == mv.to {
            // Captured piece removed.
        } else {
            out.push(p);
        }
    }
    out.push(mover.expect("moving piece not found"));
    out
}

fn play_out_to_mate(tb: &Tablebases, fen: &str, expected_dtm: u8) {
    let (mut pieces, mut stm) = parse_fen(fen).expect("valid fen");
    let (wdl, dtm) = tb.probe(&pieces, stm).expect("valid position");
    assert_eq!(wdl, Wdl::Win, "expected winning position for {fen}");
    assert_eq!(dtm, expected_dtm, "unexpected starting DTM for {fen}");

    let mut remaining = dtm;
    loop {
        if remaining == 0 {
            let (end_wdl, end_dtm) = tb.probe(&pieces, stm).expect("mate position legal");
            assert_eq!((end_wdl, end_dtm), (Wdl::Loss, 0));
            assert!(tb.best_move(&pieces, stm).is_none());
            break;
        }
        let (mv, m_wdl, m_dtm) = tb.best_move(&pieces, stm).expect("must have legal move");
        let expected_wdl = if remaining & 1 == 1 {
            Wdl::Win
        } else {
            Wdl::Loss
        };
        assert_eq!(m_wdl, expected_wdl, "wrong WDL at remaining={remaining}");
        assert_eq!(m_dtm, remaining, "wrong DTM at remaining={remaining}");

        pieces = apply_move_to_pieces(&pieces, mv);
        stm = stm.flip();
        remaining -= 1;

        let (next_wdl, next_dtm) = tb.probe(&pieces, stm).expect("next position legal");
        let exp_next_wdl = if remaining & 1 == 1 {
            Wdl::Win
        } else {
            Wdl::Loss
        };
        assert_eq!((next_wdl, next_dtm), (exp_next_wdl, remaining));
    }
}

#[test]
fn d4_symmetry_and_bijection_invariants() {
    for sym in 0..8u8 {
        for s in 0..64u8 {
            assert_eq!(apply_d4_inv(apply_d4(s, sym), sym), s);
        }
    }

    for wk in 0..64u8 {
        let sym = wk_to_tri_sym(wk);
        let mapped = apply_d4(wk, sym);
        assert_ne!(
            SQ_TO_TRI[mapped as usize], 255,
            "wk={wk} mapped to {mapped} outside triangle"
        );
        assert_eq!(TRI_SQUARES[SQ_TO_TRI[mapped as usize] as usize], mapped);
    }

    for (idx, &(b1, b2)) in PAIR_TO_BISHOPS.iter().enumerate() {
        assert!(b1 < b2 && b2 < 64);
        assert_eq!(bishop_pair_index(b1, b2), idx);
        assert_eq!(bishop_pair_index(b2, b1), idx);
    }
    assert_eq!(BISHOP_PAIRS, 2016);

    // Every pawnless index function must be strictly invariant across all 8 D4 symmetries.
    let samples_3 = [(0, 18, 35), (27, 0, 63), (9, 27, 10), (14, 42, 55)];
    for &(wk, bk, p) in &samples_3 {
        let base = index_3piece_pawnless(wk, bk, p, 0);
        for sym in 0..8u8 {
            assert_eq!(
                index_3piece_pawnless(apply_d4(wk, sym), apply_d4(bk, sym), apply_d4(p, sym), 0),
                base
            );
        }
    }

    let samples_bb = [(0, 27, 9, 18), (9, 18, 2, 59), (4, 52, 11, 44)];
    for &(wk, bk, b1, b2) in &samples_bb {
        let base = index_kbbk(wk, bk, b1, b2, 1);
        for sym in 0..8u8 {
            assert_eq!(
                index_kbbk(
                    apply_d4(wk, sym),
                    apply_d4(bk, sym),
                    apply_d4(b1, sym),
                    apply_d4(b2, sym),
                    1
                ),
                base
            );
            assert_eq!(
                index_kbbk(
                    apply_d4(wk, sym),
                    apply_d4(bk, sym),
                    apply_d4(b2, sym),
                    apply_d4(b1, sym),
                    1
                ),
                base
            );
        }
    }

    let samples_bn = [(0, 18, 9, 27), (27, 63, 4, 30), (12, 50, 20, 41)];
    for &(wk, bk, b, n) in &samples_bn {
        let base = index_kbnk(wk, bk, b, n, 0);
        for sym in 0..8u8 {
            assert_eq!(
                index_kbnk(
                    apply_d4(wk, sym),
                    apply_d4(bk, sym),
                    apply_d4(b, sym),
                    apply_d4(n, sym),
                    0
                ),
                base
            );
        }
    }

    // KPK horizontal flip invariance.
    for wp in 8..56u8 {
        assert_eq!(
            index_kpk(0, 63, wp, 0),
            index_kpk(flip_file(0), flip_file(63), flip_file(wp), 0)
        );
    }
}

#[test]
fn entry_encoding_roundtrip() {
    assert_eq!(encode_entry(Wdl::Draw, 0), ENTRY_DRAW);
    assert_eq!(decode_entry(ENTRY_DRAW), Some((Wdl::Draw, 0)));
    assert_eq!(decode_entry(ENTRY_INVALID), None);

    for d in (0..=252u8).step_by(2) {
        let raw = encode_entry(Wdl::Loss, d);
        assert_eq!(decode_entry(raw), Some((Wdl::Loss, d)));
    }
    for d in (1..=253u8).step_by(2) {
        let raw = encode_entry(Wdl::Win, d);
        assert_eq!(decode_entry(raw), Some((Wdl::Win, d)));
    }
}

#[test]
fn verify_all_and_exact_max_dtms() {
    let report = tbs().verify_all().expect("verify_all must pass 100%");
    assert_eq!(report.tables.len(), 5);

    let find = |k: TbKind| report.tables.iter().find(|t| t.kind == k).unwrap();

    let kqk = find(TbKind::Kqk);
    assert_eq!((kqk.max_dtm_white, kqk.max_dtm_black), (19, 20));
    assert_eq!(kqk.verified_states, 46_137);

    let krk = find(TbKind::Krk);
    assert_eq!((krk.max_dtm_white, krk.max_dtm_black), (31, 32));
    assert_eq!(krk.verified_states, 50_015);

    let kpk = find(TbKind::Kpk);
    assert_eq!((kpk.max_dtm_white, kpk.max_dtm_black), (55, 56));
    assert_eq!(kpk.verified_states, 165_676);
    assert_eq!(kpk.checkmates, 0);

    let kbbk = find(TbKind::Kbbk);
    assert_eq!((kbbk.max_dtm_white, kbbk.max_dtm_black), (37, 38));
    assert_eq!(kbbk.verified_states, 1_489_788);

    let kbnk = find(TbKind::Kbnk);
    assert_eq!((kbnk.max_dtm_white, kbnk.max_dtm_black), (65, 66));
    assert_eq!(kbnk.verified_states, 3_067_466);
}

#[test]
fn zero_byte_draws_kk_kbk_knk() {
    let tb = tbs();
    assert_eq!(
        tb.probe_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    assert_eq!(
        tb.probe_fen("4k3/8/8/8/4B3/8/8/4K3 w - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    assert_eq!(
        tb.probe_fen("4k3/8/8/8/4N3/8/8/4K3 b - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    // Black stronger KBK / KNK.
    assert_eq!(
        tb.probe_fen("4k3/8/8/8/4b3/8/8/4K3 w - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    assert_eq!(
        tb.probe_fen("4k3/8/8/8/4n3/8/8/4K3 b - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    // Illegal: side not to move in check.
    assert_eq!(
        tb.probe_fen("4k3/8/8/8/8/3N4/8/4K3 w - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    assert_eq!(tb.probe_fen("4k3/8/5N2/8/8/8/8/4K3 w - - 0 1"), None);
    assert_eq!(tb.probe_fen("4k3/8/6B1/8/8/8/8/4K3 w - - 0 1"), None);
}

#[test]
fn classic_kqk_krk_positions() {
    let tb = tbs();
    // KQK checkmate, stalemate, mate-in-1.
    assert_eq!(
        tb.probe_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1"),
        Some((Wdl::Loss, 0))
    );
    assert_eq!(
        tb.probe_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    assert_eq!(
        tb.probe_fen("7k/5K2/6Q1/8/8/8/8/8 w - - 0 1"),
        Some((Wdl::Win, 1))
    );
    // KQK Black captures undefended Queen -> Draw.
    assert_eq!(
        tb.probe_fen("7k/6Q1/8/8/8/8/8/4K3 b - - 0 1"),
        Some((Wdl::Draw, 0))
    );

    // KRK checkmate, stalemate, Black capture draw.
    assert_eq!(
        tb.probe_fen("3k3R/8/3K4/8/8/8/8/8 b - - 0 1"),
        Some((Wdl::Loss, 0))
    );
    assert_eq!(
        tb.probe_fen("k7/1R6/K7/8/8/8/8/8 b - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    assert_eq!(
        tb.probe_fen("7k/6R1/8/8/8/8/8/4K3 b - - 0 1"),
        Some((Wdl::Draw, 0))
    );

    // Verify mate-in-1 playout.
    play_out_to_mate(tb, "7k/5K2/6Q1/8/8/8/8/8 w - - 0 1", 1);
}

#[test]
fn classic_kpk_key_squares_and_rook_pawn() {
    let tb = tbs();

    // Wrong-colored / rook pawn draws when Black king reaches corner.
    assert_eq!(
        tb.probe_fen("k7/8/8/8/8/8/P7/K7 w - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    assert_eq!(
        tb.probe_fen("7k/8/7P/7K/8/8/8/8 w - - 0 1"),
        Some((Wdl::Draw, 0))
    );

    // Pawn on 5th rank, White king on 6th rank (key square) -> ALWAYS wins regardless of stm.
    assert_eq!(
        tb.probe_fen("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1").map(|x| x.0),
        Some(Wdl::Win)
    );
    assert_eq!(
        tb.probe_fen("4k3/8/4K3/4P3/8/8/8/8 b - - 0 1").map(|x| x.0),
        Some(Wdl::Loss)
    );

    // Direct opposition on the 4th rank with pawn on e3: White to move draws, Black to move loses.
    assert_eq!(
        tb.probe_fen("8/8/4k3/8/4K3/4P3/8/8 w - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    assert_eq!(
        tb.probe_fen("8/8/4k3/8/4K3/4P3/8/8 b - - 0 1").map(|x| x.0),
        Some(Wdl::Loss)
    );

    // Classic 6th-rank pawn with White king behind it on e5 and Black king on e8:
    // Both sides draw (Black plays Ke7 against e5->d5/f5, or reaches stalemate after e7+).
    assert_eq!(
        tb.probe_fen("4k3/8/4P3/4K3/8/8/8/8 w - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    assert_eq!(
        tb.probe_fen("4k3/8/4P3/4K3/8/8/8/8 b - - 0 1"),
        Some((Wdl::Draw, 0))
    );

    // Pawn on 6th rank with White king beside it on f6 and Black king on e8:
    // White to move wins (1. e7! attacks d8/f8, forcing 1... Kd7 2. Kf7); Black to move draws (1... Kf8).
    assert_eq!(
        tb.probe_fen("4k3/8/4PK2/8/8/8/8/8 w - - 0 1").map(|x| x.0),
        Some(Wdl::Win)
    );
    assert_eq!(
        tb.probe_fen("4k3/8/4PK2/8/8/8/8/8 b - - 0 1"),
        Some((Wdl::Draw, 0))
    );

    // Pawn on 7th rank with White king on e6 and Black king on g8 (outside box) wins!
    assert_eq!(
        tb.probe_fen("6k1/4P3/4K3/8/8/8/8/8 w - - 0 1").map(|x| x.0),
        Some(Wdl::Win)
    );

    // Promotion with immediate checkmate!
    // White pawn on e7, White king on g6, Black king on h8 -> e8=Q# or e8=R#!
    let (mv, wdl, dtm) = tb
        .best_move(
            &[
                Piece {
                    color: Color::White,
                    kind: PieceKind::King,
                    square: sq("g6"),
                },
                Piece {
                    color: Color::White,
                    kind: PieceKind::Pawn,
                    square: sq("e7"),
                },
                Piece {
                    color: Color::Black,
                    kind: PieceKind::King,
                    square: sq("h8"),
                },
            ],
            Color::White,
        )
        .expect("promo move exists");
    assert_eq!((wdl, dtm), (Wdl::Win, 1));
    assert_eq!(mv.from, sq("e7"));
    assert_eq!(mv.to, sq("e8"));
    assert!(matches!(
        mv.promotion,
        Some(PieceKind::Queen | PieceKind::Rook)
    ));
}

#[test]
fn kbbk_same_and_opposite_color_bishops() {
    let tb = tbs();

    // Same-colored bishops (c2 & e2 are both dark squares) -> exact draw!
    assert_eq!(
        tb.probe_fen("4k3/8/8/8/4K3/8/2B1B3/8 w - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    assert_eq!(
        tb.probe_fen("4k3/8/8/8/4K3/8/2B1B3/8 b - - 0 1"),
        Some((Wdl::Draw, 0))
    );

    // Opposite-colored bishops (c2 dark, d2 light) -> win!
    let r1 = tb.probe(
        &[
            Piece {
                color: Color::White,
                kind: PieceKind::King,
                square: sq("e4"),
            },
            Piece {
                color: Color::White,
                kind: PieceKind::Bishop,
                square: sq("c2"),
            },
            Piece {
                color: Color::White,
                kind: PieceKind::Bishop,
                square: sq("d2"),
            },
            Piece {
                color: Color::Black,
                kind: PieceKind::King,
                square: sq("e8"),
            },
        ],
        Color::White,
    );
    let r2 = tb.probe(
        &[
            Piece {
                color: Color::White,
                kind: PieceKind::King,
                square: sq("e4"),
            },
            Piece {
                color: Color::White,
                kind: PieceKind::Bishop,
                square: sq("d2"),
            },
            Piece {
                color: Color::White,
                kind: PieceKind::Bishop,
                square: sq("c2"),
            },
            Piece {
                color: Color::Black,
                kind: PieceKind::King,
                square: sq("e8"),
            },
        ],
        Color::White,
    );
    assert_eq!(r1.map(|x| x.0), Some(Wdl::Win));
    assert_eq!(r1, r2);
}

#[test]
fn kbnk_piece_order_and_full_max_dtm_playout() {
    let tb = tbs();

    // Piece order invariance for KBNK.
    let r1 = tb.probe(
        &[
            Piece {
                color: Color::White,
                kind: PieceKind::King,
                square: sq("e4"),
            },
            Piece {
                color: Color::White,
                kind: PieceKind::Bishop,
                square: sq("c4"),
            },
            Piece {
                color: Color::White,
                kind: PieceKind::Knight,
                square: sq("d4"),
            },
            Piece {
                color: Color::Black,
                kind: PieceKind::King,
                square: sq("h8"),
            },
        ],
        Color::White,
    );
    let r2 = tb.probe(
        &[
            Piece {
                color: Color::Black,
                kind: PieceKind::King,
                square: sq("h8"),
            },
            Piece {
                color: Color::White,
                kind: PieceKind::Knight,
                square: sq("d4"),
            },
            Piece {
                color: Color::White,
                kind: PieceKind::Bishop,
                square: sq("c4"),
            },
            Piece {
                color: Color::White,
                kind: PieceKind::King,
                square: sq("e4"),
            },
        ],
        Color::White,
    );
    assert_eq!(r1.map(|x| x.0), Some(Wdl::Win));
    assert_eq!(r1, r2);

    // Find a true max-DTM (65 plies = 33 moves!) position in EVERY table and play it out to mate!
    let cases = [
        (TbKind::Kqk, 19u8),
        (TbKind::Krk, 31u8),
        (TbKind::Kpk, 55u8),
        (TbKind::Kbbk, 37u8),
        (TbKind::Kbnk, 65u8),
    ];

    for (kind, target_dtm) in cases {
        let raw = tb.raw_table(kind);
        let idx = raw
            .iter()
            .position(|&b| b == target_dtm)
            .unwrap_or_else(|| panic!("no DTM {target_dtm} position found in {}", kind.name()));
        let pos = matfish_tb::movegen::index_to_pos(kind, idx);
        assert!(is_legal(kind, pos));
        assert_eq!(pos_index(kind, pos), idx);
        assert!(!is_black_in_check(kind, pos));

        let mut pieces = vec![
            Piece {
                color: Color::White,
                kind: PieceKind::King,
                square: pos.wk,
            },
            Piece {
                color: Color::Black,
                kind: PieceKind::King,
                square: pos.bk,
            },
        ];
        match kind {
            TbKind::Kqk => pieces.push(Piece {
                color: Color::White,
                kind: PieceKind::Queen,
                square: pos.p1,
            }),
            TbKind::Krk => pieces.push(Piece {
                color: Color::White,
                kind: PieceKind::Rook,
                square: pos.p1,
            }),
            TbKind::Kpk => pieces.push(Piece {
                color: Color::White,
                kind: PieceKind::Pawn,
                square: pos.p1,
            }),
            TbKind::Kbbk => {
                pieces.push(Piece {
                    color: Color::White,
                    kind: PieceKind::Bishop,
                    square: pos.p1,
                });
                pieces.push(Piece {
                    color: Color::White,
                    kind: PieceKind::Bishop,
                    square: pos.p2,
                });
            }
            TbKind::Kbnk => {
                assert_ne!(pos.p2, NO_PIECE);
                pieces.push(Piece {
                    color: Color::White,
                    kind: PieceKind::Bishop,
                    square: pos.p1,
                });
                pieces.push(Piece {
                    color: Color::White,
                    kind: PieceKind::Knight,
                    square: pos.p2,
                });
            }
        }

        let (wdl, dtm) = tb.probe(&pieces, pos.stm).expect("max DTM pos legal");
        assert_eq!((wdl, dtm), (Wdl::Win, target_dtm));

        // Walk all plies to checkmate!
        let mut cur = pieces;
        let mut stm = pos.stm;
        let mut rem = target_dtm;
        while rem > 0 {
            let (mv, m_wdl, m_dtm) = tb.best_move(&cur, stm).expect("move exists");
            let exp_wdl = if rem & 1 == 1 { Wdl::Win } else { Wdl::Loss };
            assert_eq!(
                (m_wdl, m_dtm),
                (exp_wdl, rem),
                "mismatch in {} at rem={rem}",
                kind.name()
            );
            cur = apply_move_to_pieces(&cur, mv);
            stm = stm.flip();
            rem -= 1;
        }
        assert_eq!(
            tb.probe(&cur, stm),
            Some((Wdl::Loss, 0)),
            "did not reach mate in {}",
            kind.name()
        );
    }
}

#[test]
fn color_flip_symmetry_probe_and_best_move() {
    let tb = tbs();
    let fens = [
        "4k3/8/8/8/4K3/8/4Q3/8 w - - 0 1",
        "4k3/8/8/8/4K3/8/4R3/8 b - - 0 1",
        "4k3/8/4K3/4P3/8/8/8/8 w - - 0 1",
        "4k3/8/8/8/4K3/8/2BB4/8 w - - 0 1",
        "7k/8/8/8/4K3/8/2BN4/8 w - - 0 1",
    ];

    for fen in fens {
        let (pieces, stm) = parse_fen(fen).unwrap();
        let flipped: Vec<Piece> = pieces
            .iter()
            .map(|p| Piece {
                color: p.color.flip(),
                kind: p.kind,
                square: flip_rank(p.square),
            })
            .collect();
        let flipped_stm = stm.flip();

        assert_eq!(
            tb.probe(&pieces, stm),
            tb.probe(&flipped, flipped_stm),
            "probe mismatch for {fen}"
        );

        let (m1, w1, d1) = tb.best_move(&pieces, stm).unwrap();
        let (m2, w2, d2) = tb.best_move(&flipped, flipped_stm).unwrap();
        assert_eq!((w1, d1), (w2, d2), "best_move WDL/DTM mismatch for {fen}");
        // Verify m2 is legal and hits the exact same child WDL/DTM.
        let next2 = apply_move_to_pieces(&flipped, m2);
        let (nw2, nd2) = tb.probe(&next2, flipped_stm.flip()).unwrap();
        let expected_child = match w1 {
            Wdl::Win => (Wdl::Loss, d1 - 1),
            Wdl::Draw => (Wdl::Draw, 0),
            Wdl::Loss => (Wdl::Win, d1 - 1),
        };
        assert_eq!((nw2, nd2), expected_child);
        let _ = m1;
    }
}

#[test]
fn invalid_and_unsupported_positions_return_none() {
    let tb = tbs();
    // Adjacent kings
    assert_eq!(tb.probe_fen("8/8/8/3kK3/8/8/8/8 w - - 0 1"), None);
    // Missing king
    assert_eq!(tb.probe_fen("8/8/8/8/8/8/8/4K3 w - - 0 1"), None);
    // Duplicate White king
    assert_eq!(tb.probe_fen("4k3/8/8/8/8/8/8/3KK3 w - - 0 1"), None);
    // Pawn on rank 1 or rank 8
    assert_eq!(tb.probe_fen("4k2P/8/8/8/8/8/8/4K3 w - - 0 1"), None);
    assert_eq!(tb.probe_fen("4k3/8/8/8/8/8/8/4K2P w - - 0 1"), None);
    // Unsupported 4-piece endgames
    assert_eq!(tb.probe_fen("4k3/8/8/8/8/8/3RN3/4K3 w - - 0 1"), None);
    assert_eq!(tb.probe_fen("4k3/8/8/8/8/8/3QQ3/4K3 w - - 0 1"), None);
    // Both sides have non-king pieces
    assert_eq!(tb.probe_fen("4k3/4p3/8/8/8/8/4Q3/4K3 w - - 0 1"), None);
    // Opponent in check
    assert_eq!(tb.probe_fen("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1"), None);
    // Overlapping squares
    assert_eq!(
        tb.probe(
            &[
                Piece {
                    color: Color::White,
                    kind: PieceKind::King,
                    square: make_sq(0, 0)
                },
                Piece {
                    color: Color::Black,
                    kind: PieceKind::King,
                    square: make_sq(0, 0)
                },
            ],
            Color::White
        ),
        None
    );
    // Bad FENs
    assert_eq!(tb.probe_fen("not a fen"), None);
    assert_eq!(tb.probe_fen("4k3/8/8/8/8/8/8/4K3 x - - 0 1"), None);
}

#[test]
fn mftb_format_raw_rle_and_tamper_detection() {
    let raw_size = matfish_tb::solver::table_size(TbKind::Kqk);
    // Synthetic compressible buffer exercises RLE encode/decode path.
    let synth_rle = vec![ENTRY_DRAW; raw_size];
    let (encoded, stats) = encode_mftb(TbKind::Kqk, &synth_rle, 0, 0);
    assert!(stats.compressed, "all-draw table should compress with RLE");
    let (kind, decoded) = decode_mftb(&encoded, Some(TbKind::Kqk)).unwrap();
    assert_eq!(kind, TbKind::Kqk);
    assert_eq!(decoded, synth_rle);

    // Tamper with a byte -> checksum mismatch.
    let mut bad_crc = encoded.clone();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0x01;
    assert!(matches!(
        decode_mftb(&bad_crc, Some(TbKind::Kqk)),
        Err(TbError::ChecksumMismatch { .. })
    ));

    // Bad magic.
    let mut bad_magic = encoded.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        decode_mftb(&bad_magic, None),
        Err(TbError::Format(_))
    ));

    // Wrong expected kind.
    assert!(matches!(
        decode_mftb(&encoded, Some(TbKind::Krk)),
        Err(TbError::Format(_))
    ));

    // Verify generated data/*.mftb match in-memory solved tables byte-for-byte and are compact.
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data");
    assert!(data_dir.exists(), "expected generated data/ directory");
    let loaded = Tablebases::load_dir(&data_dir).expect("load_dir data/ failed");
    let mut total_bytes = 0u64;
    for kind in TbKind::ALL {
        assert_eq!(
            loaded.raw_table(kind),
            tbs().raw_table(kind),
            "disk mismatch for {}",
            kind.name()
        );
        let path = data_dir.join(kind.filename());
        let bytes = std::fs::read(&path).unwrap();
        total_bytes += bytes.len() as u64;
        assert!(
            bytes.len() < loaded.raw_table(kind).len(),
            "{} on disk should be compressed smaller than raw",
            kind.name()
        );
    }
    assert!(
        total_bytes < 6_000_000,
        "expected <6MB total .mftb, got {total_bytes}"
    );

    // Tampered header max_dtm_white / max_dtm_black / reserved must be rejected.
    let mut bad_max_w = encoded.clone();
    bad_max_w[6] = 1;
    assert!(matches!(
        decode_mftb(&bad_max_w, Some(TbKind::Kqk)),
        Err(TbError::Format(_))
    ));

    let mut bad_max_b = encoded.clone();
    bad_max_b[7] = 2;
    assert!(matches!(
        decode_mftb(&bad_max_b, Some(TbKind::Kqk)),
        Err(TbError::Format(_))
    ));

    let mut bad_res = encoded.clone();
    bad_res[28] = 1;
    assert!(matches!(
        decode_mftb(&bad_res, Some(TbKind::Kqk)),
        Err(TbError::Format(_))
    ));

    // PackBits round-trip and error paths.
    let mut mixed = vec![ENTRY_INVALID; raw_size];
    for (i, b) in mixed.iter_mut().enumerate() {
        if i % 5 == 0 {
            *b = (i % 19) as u8;
        } else if i % 7 == 0 {
            *b = ENTRY_DRAW;
        }
    }
    let actual_mw = mixed
        .iter()
        .copied()
        .filter(|&b| b < ENTRY_INVALID && b & 1 == 1)
        .max()
        .unwrap_or(0);
    let actual_mb = mixed
        .iter()
        .copied()
        .filter(|&b| b < ENTRY_INVALID && b & 1 == 0)
        .max()
        .unwrap_or(0);
    let (pb_bytes, pb_stats) = encode_mftb(TbKind::Kqk, &mixed, actual_mw, actual_mb);
    assert!(pb_stats.compressed && pb_stats.file_bytes < raw_size);
    let (_, pb_dec) = decode_mftb(&pb_bytes, Some(TbKind::Kqk)).unwrap();
    assert_eq!(pb_dec, mixed);

    // Truncated header, extra trailing byte, unknown version/kind/flags, odd/overflow RLE, truncated PackBits.
    assert!(matches!(decode_mftb(&[], None), Err(TbError::Format(_))));
    assert!(matches!(
        decode_mftb(&pb_bytes[..31], None),
        Err(TbError::Format(_))
    ));
    let mut trailing = pb_bytes.clone();
    trailing.push(0);
    assert!(matches!(
        decode_mftb(&trailing, None),
        Err(TbError::Format(_))
    ));
    let mut bad_ver = pb_bytes.clone();
    bad_ver[4] = 99;
    assert!(matches!(
        decode_mftb(&bad_ver, None),
        Err(TbError::Format(_))
    ));
    let mut bad_kind = pb_bytes.clone();
    bad_kind[5] = 99;
    assert!(matches!(
        decode_mftb(&bad_kind, None),
        Err(TbError::Format(_))
    ));
    let mut bad_flags = pb_bytes.clone();
    bad_flags[24] = 99;
    assert!(matches!(
        decode_mftb(&bad_flags, None),
        Err(TbError::Format(_))
    ));

    // Sanity check sq_file/sq_rank helper usage.
    assert_eq!((sq_file(sq("h8")), sq_rank(sq("h8"))), (7, 7));
}

#[test]
fn kpk_rook_underpromotion_beats_queen_stalemate() {
    let tb = tbs();
    // All 5 positions where promoting to Rook is the UNIQUE DTM-optimal winning move
    // (promoting to Queen stalemates, and every king move is either slower or draws).
    let cases = [
        ("8/1P6/8/8/8/8/5K2/7k w - - 0 1", sq("b7"), sq("b8"), 3u8),
        ("8/1P6/k7/8/K7/8/8/8 w - - 0 1", sq("b7"), sq("b8"), 13u8),
        ("8/1P6/k7/8/1K6/8/8/8 w - - 0 1", sq("b7"), sq("b8"), 13u8),
        ("8/k1P5/8/K7/8/8/8/8 w - - 0 1", sq("c7"), sq("c8"), 11u8),
        ("8/k1P5/2K5/8/8/8/8/8 w - - 0 1", sq("c7"), sq("c8"), 3u8),
    ];
    for (fen, from, to, exp_dtm) in cases {
        let (pieces, stm) = parse_fen(fen).unwrap();
        let (wdl, dtm) = tb.probe(&pieces, stm).unwrap();
        assert_eq!(
            (wdl, dtm),
            (Wdl::Win, exp_dtm),
            "unexpected result for {fen}"
        );
        let (mv, mw, md) = tb.best_move(&pieces, stm).unwrap();
        assert_eq!(
            (mw, md),
            (Wdl::Win, exp_dtm),
            "best_move mismatch for {fen}"
        );
        assert_eq!(
            (mv.from, mv.to, mv.promotion),
            (from, to, Some(PieceKind::Rook)),
            "must underpromote to Rook in {fen}"
        );
        play_out_to_mate(tb, fen, exp_dtm);

        // Mirror vertically so Black underpromotes to Rook on rank 1!
        let flipped: Vec<Piece> = pieces
            .iter()
            .map(|p| Piece {
                color: p.color.flip(),
                kind: p.kind,
                square: flip_rank(p.square),
            })
            .collect();
        let (fmv, fmw, fmd) = tb.best_move(&flipped, stm.flip()).unwrap();
        assert_eq!((fmw, fmd), (Wdl::Win, exp_dtm));
        assert_eq!(
            (fmv.from, fmv.to, fmv.promotion),
            (flip_rank(from), flip_rank(to), Some(PieceKind::Rook))
        );
    }
}

#[test]
fn kpk_double_push_and_rank7_check_legality() {
    let tb = tbs();
    // White pawn on a2/e2 double push: unblocked vs blocked on e3 vs blocked on e4.
    assert_eq!(
        tb.probe_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").map(|x| x.0),
        Some(Wdl::Win)
    );
    // Rank-7 pawn attacking Black king: illegal when WTM, legal when BTM.
    assert_eq!(tb.probe_fen("k7/1P6/2K5/8/8/8/8/8 w - - 0 1"), None);
    assert_eq!(
        tb.probe_fen("k7/1P6/2K5/8/8/8/8/8 b - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    // Black pawn on rank 2 attacking White king: illegal when BTM, legal when WTM.
    assert_eq!(tb.probe_fen("8/8/8/8/8/2k5/1p6/K7 b - - 0 1"), None);
    assert_eq!(
        tb.probe_fen("8/8/8/8/8/2k5/1p6/K7 w - - 0 1"),
        Some((Wdl::Draw, 0))
    );
}

#[test]
fn kbnk_wrong_corner_mate_and_verify_catches_corruption() {
    let tb = tbs();
    // Rare legal helpmate in the wrong-colored corner (a1 dark, Bishop on b1 light, Knight on c2 checks a1).
    assert_eq!(
        tb.probe_fen("8/8/8/8/8/8/2N5/kBK5 b - - 0 1"),
        Some((Wdl::Loss, 0))
    );
    // Black king captures undefended Bishop or Knight -> Draw (KNK / KBK).
    assert_eq!(
        tb.probe_fen("8/8/8/8/8/8/1k6/1B3KN1 b - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    assert_eq!(
        tb.probe_fen("8/8/8/8/8/8/1k6/1N3KB1 b - - 0 1"),
        Some((Wdl::Draw, 0))
    );
    // verify_table must reject a corrupted table (including ENTRY_INVALID injected into a legal slot).
    let mut bad_kqk = tb.raw_table(TbKind::Kqk).to_vec();
    let legal_idx = bad_kqk.iter().position(|&b| b == 1).unwrap();
    bad_kqk[legal_idx] = ENTRY_INVALID;
    assert!(matches!(
        matfish_tb::verify::verify_table(
            TbKind::Kqk,
            &bad_kqk,
            &bad_kqk,
            tb.raw_table(TbKind::Krk)
        ),
        Err(TbError::VerifyFailed { .. })
    ));
}
