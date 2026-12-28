//! Pseudo-legal, legal, capture/promotion move generation and UCI move parsing.

use crate::bitboard::{
    NOT_FILE_A, NOT_FILE_H, RANK_2, RANK_3, RANK_6, RANK_7, bishop_attacks, king_attacks,
    knight_attacks, pawn_attacks, pop_lsb, rook_attacks,
};
use crate::position::{CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ, Position};
use crate::types::{Color, Move, MoveList, Piece, Square};

const PROMO_PIECES: [Piece; 4] = [Piece::Queen, Piece::Rook, Piece::Bishop, Piece::Knight];

#[inline(always)]
fn push_promotions(list: &mut MoveList, from: Square, to: Square, capture: bool) {
    for &p in &PROMO_PIECES {
        list.push(Move::new(from, to, Move::promo_flag(p, capture)));
    }
}

fn generate_pawns(pos: &Position, list: &mut MoveList, captures_only: bool) {
    let us = pos.side_to_move();
    let them = us.flip();
    let pawns = pos.pieces(us, Piece::Pawn);
    let empty = !pos.all_occupancy();
    let enemies = pos.occupancy(them);

    match us {
        Color::White => {
            let promo_pawns = pawns & RANK_7;
            let non_promo_pawns = pawns & !RANK_7;

            // Quiet single and double pushes (skip non-promoting pushes in captures_only mode).
            if !captures_only {
                let mut single = (non_promo_pawns << 8) & empty;
                let mut double = ((single & RANK_3) << 8) & empty;
                while single != 0 {
                    let to = pop_lsb(&mut single);
                    list.push(Move::new(Square(to.0 - 8), to, Move::FLAG_QUIET));
                }
                while double != 0 {
                    let to = pop_lsb(&mut double);
                    list.push(Move::new(Square(to.0 - 16), to, Move::FLAG_DOUBLE_PUSH));
                }
            }

            // Quiet promotions (included in both full and capture/tactical generation).
            let mut promo_push = (promo_pawns << 8) & empty;
            while promo_push != 0 {
                let to = pop_lsb(&mut promo_push);
                push_promotions(list, Square(to.0 - 8), to, false);
            }

            // Non-promoting captures.
            let mut cap_l = ((non_promo_pawns & NOT_FILE_A) << 7) & enemies;
            let mut cap_r = ((non_promo_pawns & NOT_FILE_H) << 9) & enemies;
            while cap_l != 0 {
                let to = pop_lsb(&mut cap_l);
                list.push(Move::new(Square(to.0 - 7), to, Move::FLAG_CAPTURE));
            }
            while cap_r != 0 {
                let to = pop_lsb(&mut cap_r);
                list.push(Move::new(Square(to.0 - 9), to, Move::FLAG_CAPTURE));
            }

            // Capture-promotions.
            let mut pcap_l = ((promo_pawns & NOT_FILE_A) << 7) & enemies;
            let mut pcap_r = ((promo_pawns & NOT_FILE_H) << 9) & enemies;
            while pcap_l != 0 {
                let to = pop_lsb(&mut pcap_l);
                push_promotions(list, Square(to.0 - 7), to, true);
            }
            while pcap_r != 0 {
                let to = pop_lsb(&mut pcap_r);
                push_promotions(list, Square(to.0 - 9), to, true);
            }
        }
        Color::Black => {
            let promo_pawns = pawns & RANK_2;
            let non_promo_pawns = pawns & !RANK_2;

            if !captures_only {
                let mut single = (non_promo_pawns >> 8) & empty;
                let mut double = ((single & RANK_6) >> 8) & empty;
                while single != 0 {
                    let to = pop_lsb(&mut single);
                    list.push(Move::new(Square(to.0 + 8), to, Move::FLAG_QUIET));
                }
                while double != 0 {
                    let to = pop_lsb(&mut double);
                    list.push(Move::new(Square(to.0 + 16), to, Move::FLAG_DOUBLE_PUSH));
                }
            }

            let mut promo_push = (promo_pawns >> 8) & empty;
            while promo_push != 0 {
                let to = pop_lsb(&mut promo_push);
                push_promotions(list, Square(to.0 + 8), to, false);
            }

            let mut cap_l = ((non_promo_pawns & NOT_FILE_A) >> 9) & enemies;
            let mut cap_r = ((non_promo_pawns & NOT_FILE_H) >> 7) & enemies;
            while cap_l != 0 {
                let to = pop_lsb(&mut cap_l);
                list.push(Move::new(Square(to.0 + 9), to, Move::FLAG_CAPTURE));
            }
            while cap_r != 0 {
                let to = pop_lsb(&mut cap_r);
                list.push(Move::new(Square(to.0 + 7), to, Move::FLAG_CAPTURE));
            }

            let mut pcap_l = ((promo_pawns & NOT_FILE_A) >> 9) & enemies;
            let mut pcap_r = ((promo_pawns & NOT_FILE_H) >> 7) & enemies;
            while pcap_l != 0 {
                let to = pop_lsb(&mut pcap_l);
                push_promotions(list, Square(to.0 + 9), to, true);
            }
            while pcap_r != 0 {
                let to = pop_lsb(&mut pcap_r);
                push_promotions(list, Square(to.0 + 7), to, true);
            }
        }
    }

    // En passant captures.
    let ep = pos.ep_square();
    if ep != Square::NONE {
        let ep_sq = Square(ep);
        let mut attackers = pawn_attacks(them, ep_sq) & pawns;
        while attackers != 0 {
            let from = pop_lsb(&mut attackers);
            list.push(Move::new(from, ep_sq, Move::FLAG_EN_PASSANT));
        }
    }
}

fn generate_castling(pos: &Position, list: &mut MoveList) {
    let us = pos.side_to_move();
    let them = us.flip();
    let rights = pos.castling();
    let all = pos.all_occupancy();
    let rooks = pos.pieces(us, Piece::Rook);
    let ksq = pos.king_square(us);

    match us {
        Color::White => {
            if ksq.0 != 4 || pos.is_square_attacked(Square(4), them) {
                return;
            }
            if (rights & CASTLE_WK) != 0
                && (rooks & (1u64 << 7)) != 0
                && (all & ((1u64 << 5) | (1u64 << 6))) == 0
                && !pos.is_square_attacked(Square(5), them)
                && !pos.is_square_attacked(Square(6), them)
            {
                list.push(Move::new(Square(4), Square(6), Move::FLAG_CASTLE_KING));
            }
            if (rights & CASTLE_WQ) != 0
                && (rooks & 1u64) != 0
                && (all & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                && !pos.is_square_attacked(Square(3), them)
                && !pos.is_square_attacked(Square(2), them)
            {
                list.push(Move::new(Square(4), Square(2), Move::FLAG_CASTLE_QUEEN));
            }
        }
        Color::Black => {
            if ksq.0 != 60 || pos.is_square_attacked(Square(60), them) {
                return;
            }
            if (rights & CASTLE_BK) != 0
                && (rooks & (1u64 << 63)) != 0
                && (all & ((1u64 << 61) | (1u64 << 62))) == 0
                && !pos.is_square_attacked(Square(61), them)
                && !pos.is_square_attacked(Square(62), them)
            {
                list.push(Move::new(Square(60), Square(62), Move::FLAG_CASTLE_KING));
            }
            if (rights & CASTLE_BQ) != 0
                && (rooks & (1u64 << 56)) != 0
                && (all & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                && !pos.is_square_attacked(Square(59), them)
                && !pos.is_square_attacked(Square(58), them)
            {
                list.push(Move::new(Square(60), Square(58), Move::FLAG_CASTLE_QUEEN));
            }
        }
    }
}

#[inline(always)]
fn push_piece_moves(
    list: &mut MoveList,
    from: Square,
    mut attacks: u64,
    enemies: u64,
    captures_only: bool,
) {
    let mut caps = attacks & enemies;
    while caps != 0 {
        let to = pop_lsb(&mut caps);
        list.push(Move::new(from, to, Move::FLAG_CAPTURE));
    }
    if !captures_only {
        attacks &= !enemies;
        while attacks != 0 {
            let to = pop_lsb(&mut attacks);
            list.push(Move::new(from, to, Move::FLAG_QUIET));
        }
    }
}

fn generate_internal(pos: &Position, list: &mut MoveList, captures_only: bool) {
    list.clear();
    let us = pos.side_to_move();
    let them = us.flip();
    let friendly = pos.occupancy(us);
    let enemies = pos.occupancy(them);
    let all = pos.all_occupancy();
    let target_mask = if captures_only { enemies } else { !friendly };

    generate_pawns(pos, list, captures_only);

    let mut knights = pos.pieces(us, Piece::Knight);
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        push_piece_moves(
            list,
            from,
            knight_attacks(from) & target_mask,
            enemies,
            captures_only,
        );
    }

    let mut bishops = pos.pieces(us, Piece::Bishop);
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        push_piece_moves(
            list,
            from,
            bishop_attacks(from, all) & target_mask,
            enemies,
            captures_only,
        );
    }

    let mut rooks = pos.pieces(us, Piece::Rook);
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        push_piece_moves(
            list,
            from,
            rook_attacks(from, all) & target_mask,
            enemies,
            captures_only,
        );
    }

    let mut queens = pos.pieces(us, Piece::Queen);
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let att = (bishop_attacks(from, all) | rook_attacks(from, all)) & target_mask;
        push_piece_moves(list, from, att, enemies, captures_only);
    }

    let ksq = pos.king_square(us);
    push_piece_moves(
        list,
        ksq,
        king_attacks(ksq) & target_mask,
        enemies,
        captures_only,
    );

    if !captures_only && pos.castling() != 0 {
        generate_castling(pos, list);
    }
}

/// Generates all pseudo-legal moves (castling rights and transit-check rules are enforced).
pub fn generate_pseudo_legal(pos: &Position, list: &mut MoveList) {
    generate_internal(pos, list, false);
}

/// Generates all tactical moves: captures, en passant, and all promotions (quiet and capture).
pub fn generate_captures(pos: &Position, list: &mut MoveList) {
    generate_internal(pos, list, true);
}

/// Generates all strictly legal moves for `pos`.
pub fn generate_legal(pos: &mut Position, list: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(pos, &mut pseudo);
    list.clear();
    for &mv in pseudo.as_slice() {
        if pos.is_legal_pseudo(mv) {
            list.push(mv);
        }
    }
}

/// Parses a UCI move string (e.g. `"e2e4"`, `"e7e8q"`) against the legal moves of `pos`.
pub fn parse_uci_move(pos: &mut Position, s: &str) -> Option<Move> {
    let s = s.trim();
    if !s.is_ascii() {
        return None;
    }
    let b = s.as_bytes();
    if b.len() != 4 && b.len() != 5 {
        return None;
    }
    let from = Square::from_uci(&s[0..2])?;
    let to = Square::from_uci(&s[2..4])?;
    let promo = if b.len() == 5 {
        match b[4].to_ascii_lowercase() {
            b'n' => Some(Piece::Knight),
            b'b' => Some(Piece::Bishop),
            b'r' => Some(Piece::Rook),
            b'q' => Some(Piece::Queen),
            _ => return None,
        }
    } else {
        None
    };

    let mut legal = MoveList::new();
    generate_legal(pos, &mut legal);
    legal
        .as_slice()
        .iter()
        .find(|&&mv| mv.from() == from && mv.to() == to && mv.promotion() == promo)
        .copied()
}
