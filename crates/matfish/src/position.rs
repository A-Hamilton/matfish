//! Board representation, FEN codec, incremental Zobrist hashing, and zero-alloc make/unmake.

use crate::bitboard::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks};
use crate::types::{Color, Move, Piece, STARTPOS_FEN, Square};

/// Maximum plies stored in the fixed-size internal undo stack (zero heap allocation).
pub const MAX_HISTORY: usize = 1024;

/// Piece values for Static Exchange Evaluation (centipawns):
/// `[Pawn, Knight, Bishop, Rook, Queen, King]`.
pub const SEE_VALUES: [i32; 6] = [100, 325, 340, 500, 975, 20_000];

#[inline(always)]
const fn same_diag(a: Square, b: Square) -> bool {
    let df = (a.file() as i8 - b.file() as i8).abs();
    let dr = (a.rank() as i8 - b.rank() as i8).abs();
    df == dr && df != 0
}

#[inline(always)]
const fn same_ortho(a: Square, b: Square) -> bool {
    (a.file() == b.file() || a.rank() == b.rank()) && a.0 != b.0
}

pub const CASTLE_WK: u8 = 1;
pub const CASTLE_WQ: u8 = 2;
pub const CASTLE_BK: u8 = 4;
pub const CASTLE_BQ: u8 = 8;

const NO_PIECE: u8 = 6;

const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct ZobristKeys {
    piece: [[[u64; 64]; 6]; 2],
    castling: [u64; 16],
    ep_file: [u64; 8],
    side: u64,
}

const fn build_zobrist_keys() -> ZobristKeys {
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let mut piece = [[[0u64; 64]; 6]; 2];
    let mut c = 0;
    while c < 2 {
        let mut p = 0;
        while p < 6 {
            let mut s = 0;
            while s < 64 {
                piece[c][p][s] = splitmix64(&mut seed);
                s += 1;
            }
            p += 1;
        }
        c += 1;
    }
    let mut castling = [0u64; 16];
    let mut i = 0;
    while i < 16 {
        castling[i] = splitmix64(&mut seed);
        i += 1;
    }
    let mut ep_file = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        ep_file[f] = splitmix64(&mut seed);
        f += 1;
    }
    let side = splitmix64(&mut seed);
    ZobristKeys {
        piece,
        castling,
        ep_file,
        side,
    }
}

const ZOBRIST: ZobristKeys = build_zobrist_keys();

const fn build_castling_mask() -> [u8; 64] {
    let mut m = [0xFu8; 64];
    m[0] &= !CASTLE_WQ; // a1
    m[4] &= !(CASTLE_WK | CASTLE_WQ); // e1
    m[7] &= !CASTLE_WK; // h1
    m[56] &= !CASTLE_BQ; // a8
    m[60] &= !(CASTLE_BK | CASTLE_BQ); // e8
    m[63] &= !CASTLE_BK; // h8
    m
}

const CASTLING_MASK: [u8; 64] = build_castling_mask();

#[derive(Copy, Clone)]
struct Undo {
    hash: u64,
    mv: Move,
    captured: u8,
    castling: u8,
    ep_square: u8,
    halfmove: u16,
}

impl Undo {
    const EMPTY: Undo = Undo {
        hash: 0,
        mv: Move::NONE,
        captured: NO_PIECE,
        castling: 0,
        ep_square: Square::NONE,
        halfmove: 0,
    };
}

/// Complete chess position with incremental bitboards, mailbox, Zobrist hash, and undo stack.
#[derive(Clone)]
pub struct Position {
    pieces: [[u64; 6]; 2],
    occ: [u64; 2],
    all_occ: u64,
    mailbox: [Option<(Color, Piece)>; 64],
    king_sq: [Square; 2],
    side: Color,
    castling: u8,
    ep_square: u8,
    halfmove: u16,
    fullmove: u32,
    hash: u64,
    history: [Undo; MAX_HISTORY],
    hist_len: usize,
}

impl Position {
    fn empty() -> Self {
        Self {
            pieces: [[0u64; 6]; 2],
            occ: [0u64; 2],
            all_occ: 0,
            mailbox: [None; 64],
            king_sq: [Square(0), Square(0)],
            side: Color::White,
            castling: 0,
            ep_square: Square::NONE,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            history: [Undo::EMPTY; MAX_HISTORY],
            hist_len: 0,
        }
    }

    pub fn startpos() -> Position {
        Self::from_fen(STARTPOS_FEN).expect("valid STARTPOS_FEN")
    }

    pub fn from_fen(fen: &str) -> Result<Position, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() != 4 && parts.len() != 6 {
            return Err(format!("expected 4 or 6 FEN fields, got {}", parts.len()));
        }

        let mut pos = Position::empty();
        let mut rank: i32 = 7;
        let mut file: i32 = 0;
        let mut king_counts = [0u8; 2];

        for ch in parts[0].chars() {
            match ch {
                '/' => {
                    if file != 8 {
                        return Err(format!("incomplete FEN rank before '/' (file {file})"));
                    }
                    rank -= 1;
                    if rank < 0 {
                        return Err("too many ranks in FEN".to_string());
                    }
                    file = 0;
                }
                '1'..='8' => {
                    file += (ch as u8 - b'0') as i32;
                    if file > 8 {
                        return Err("FEN rank overflows 8 files".to_string());
                    }
                }
                _ => {
                    let Some((color, piece)) = Piece::from_char(ch) else {
                        return Err(format!("invalid FEN piece char '{ch}'"));
                    };
                    if file >= 8 || rank < 0 {
                        return Err("FEN piece outside board".to_string());
                    }
                    let sq = Square::from_file_rank(file as u8, rank as u8);
                    pos.put_piece(color, piece, sq);
                    if piece == Piece::King {
                        king_counts[color.index()] += 1;
                        pos.king_sq[color.index()] = sq;
                    }
                    file += 1;
                }
            }
        }
        if rank != 0 || file != 8 {
            return Err("incomplete FEN piece placement".to_string());
        }
        if king_counts[0] != 1 || king_counts[1] != 1 {
            return Err(format!(
                "expected exactly one king per side, got white={} black={}",
                king_counts[0], king_counts[1]
            ));
        }

        pos.side = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(format!("invalid side to move '{other}'")),
        };

        if parts[2] != "-" {
            for ch in parts[2].chars() {
                let flag = match ch {
                    'K' => CASTLE_WK,
                    'Q' => CASTLE_WQ,
                    'k' => CASTLE_BK,
                    'q' => CASTLE_BQ,
                    other => return Err(format!("invalid castling char '{other}'")),
                };
                if (pos.castling & flag) != 0 {
                    return Err(format!("duplicate castling char '{ch}'"));
                }
                pos.castling |= flag;
            }
        }

        if parts[3] != "-" {
            let Some(ep) = Square::from_uci(parts[3]) else {
                return Err(format!("invalid en passant square '{}'", parts[3]));
            };
            let ep_rank = ep.rank();
            if (pos.side == Color::White && ep_rank != 5)
                || (pos.side == Color::Black && ep_rank != 2)
            {
                return Err(format!(
                    "en passant square '{}' has invalid rank for side {:?}",
                    parts[3], pos.side
                ));
            }
            if pos.piece_on(ep).is_some() {
                return Err(format!("en passant square '{}' is occupied", parts[3]));
            }
            let pawn_sq = Square(ep.0 ^ 8);
            if pos.piece_on(pawn_sq) != Some((pos.side.flip(), Piece::Pawn)) {
                return Err(format!(
                    "en passant square '{}' has no opposing pawn on {}",
                    parts[3],
                    std::str::from_utf8(&pawn_sq.to_uci()).unwrap_or("?")
                ));
            }
            pos.ep_square = ep.0;
        }

        if parts.len() == 6 {
            pos.halfmove = parts[4]
                .parse::<u16>()
                .map_err(|_| format!("invalid halfmove clock '{}'", parts[4]))?;
            let fm = parts[5]
                .parse::<u16>()
                .map_err(|_| format!("invalid fullmove number '{}'", parts[5]))?;
            if fm == 0 {
                return Err("fullmove number must be >= 1".to_string());
            }
            pos.fullmove = fm as u32;
        }

        let opp = pos.side_to_move().flip();
        if pos.is_square_attacked(pos.king_square(opp), pos.side_to_move()) {
            return Err("side not to move is already in check".to_string());
        }
        pos.hash = pos.compute_hash();
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::with_capacity(80);
        for rank in (0..8u8).rev() {
            let mut empty = 0u8;
            for file in 0..8u8 {
                let sq = Square::from_file_rank(file, rank);
                match self.mailbox[sq.index()] {
                    Some((color, piece)) => {
                        if empty > 0 {
                            s.push((b'0' + empty) as char);
                            empty = 0;
                        }
                        s.push(piece.piece_char(color));
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }

        s.push(' ');
        s.push(if self.side == Color::White { 'w' } else { 'b' });

        s.push(' ');
        if self.castling == 0 {
            s.push('-');
        } else {
            if (self.castling & CASTLE_WK) != 0 {
                s.push('K');
            }
            if (self.castling & CASTLE_WQ) != 0 {
                s.push('Q');
            }
            if (self.castling & CASTLE_BK) != 0 {
                s.push('k');
            }
            if (self.castling & CASTLE_BQ) != 0 {
                s.push('q');
            }
        }

        s.push(' ');
        if self.ep_square == Square::NONE {
            s.push('-');
        } else {
            let u = Square(self.ep_square).to_uci();
            s.push(u[0] as char);
            s.push(u[1] as char);
        }

        s.push(' ');
        s.push_str(&self.halfmove.to_string());
        s.push(' ');
        s.push_str(&self.fullmove.to_string());
        s
    }

    #[inline(always)]
    pub fn side_to_move(&self) -> Color {
        self.side
    }

    #[inline(always)]
    pub fn hash(&self) -> u64 {
        self.hash
    }

    #[inline(always)]
    pub fn halfmove(&self) -> u16 {
        self.halfmove
    }

    #[inline(always)]
    pub fn fullmove(&self) -> u16 {
        self.fullmove.min(u16::MAX as u32) as u16
    }

    #[inline(always)]
    pub fn ep_square(&self) -> u8 {
        self.ep_square
    }

    #[inline(always)]
    pub fn castling(&self) -> u8 {
        self.castling
    }

    #[inline(always)]
    pub fn pieces(&self, color: Color, piece: Piece) -> u64 {
        self.pieces[color.index()][piece.index()]
    }

    #[inline(always)]
    pub fn occupancy(&self, color: Color) -> u64 {
        self.occ[color.index()]
    }

    #[inline(always)]
    pub fn all_occupancy(&self) -> u64 {
        self.all_occ
    }

    #[inline(always)]
    pub fn piece_on(&self, sq: Square) -> Option<(Color, Piece)> {
        self.mailbox[sq.index()]
    }

    #[inline(always)]
    pub fn king_square(&self, color: Color) -> Square {
        self.king_sq[color.index()]
    }

    /// Recomputes the full Zobrist hash from scratch (used by `from_fen` and tests).
    pub fn compute_hash(&self) -> u64 {
        let mut h = 0u64;
        for c in 0..2 {
            for p in 0..6 {
                let mut bb = self.pieces[c][p];
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    bb &= bb - 1;
                    h ^= ZOBRIST.piece[c][p][sq];
                }
            }
        }
        h ^= ZOBRIST.castling[(self.castling & 0xF) as usize];
        if self.ep_square != Square::NONE {
            h ^= ZOBRIST.ep_file[(self.ep_square & 7) as usize];
        }
        if self.side == Color::Black {
            h ^= ZOBRIST.side;
        }
        h
    }

    #[inline(always)]
    pub fn is_square_attacked(&self, sq: Square, by: Color) -> bool {
        let b = by.index();
        let occ = self.all_occ;

        if (pawn_attacks(by.flip(), sq) & self.pieces[b][Piece::Pawn.index()]) != 0 {
            return true;
        }
        if (knight_attacks(sq) & self.pieces[b][Piece::Knight.index()]) != 0 {
            return true;
        }
        if (king_attacks(sq) & self.pieces[b][Piece::King.index()]) != 0 {
            return true;
        }
        let diag_sliders =
            self.pieces[b][Piece::Bishop.index()] | self.pieces[b][Piece::Queen.index()];
        if diag_sliders != 0 && (bishop_attacks(sq, occ) & diag_sliders) != 0 {
            return true;
        }
        let ortho_sliders =
            self.pieces[b][Piece::Rook.index()] | self.pieces[b][Piece::Queen.index()];
        ortho_sliders != 0 && (rook_attacks(sq, occ) & ortho_sliders) != 0
    }

    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.is_square_attacked(self.king_sq[self.side.index()], self.side.flip())
    }

    /// Returns a bitboard of all White and Black pieces attacking `sq` with blocker
    /// occupancy `occ`. Callers removing attackers from `occ` (e.g. SEE) should mask
    /// the returned bitboard with `& occ`.
    #[inline(always)]
    pub fn attackers_to(&self, sq: Square, occ: u64) -> u64 {
        let w_pawns = pawn_attacks(Color::Black, sq) & self.pieces[0][Piece::Pawn.index()];
        let b_pawns = pawn_attacks(Color::White, sq) & self.pieces[1][Piece::Pawn.index()];
        let knights = knight_attacks(sq)
            & (self.pieces[0][Piece::Knight.index()] | self.pieces[1][Piece::Knight.index()]);
        let kings = king_attacks(sq)
            & (self.pieces[0][Piece::King.index()] | self.pieces[1][Piece::King.index()]);
        let queens = self.pieces[0][Piece::Queen.index()] | self.pieces[1][Piece::Queen.index()];
        let diag = bishop_attacks(sq, occ)
            & (self.pieces[0][Piece::Bishop.index()]
                | self.pieces[1][Piece::Bishop.index()]
                | queens);
        let ortho = rook_attacks(sq, occ)
            & (self.pieces[0][Piece::Rook.index()] | self.pieces[1][Piece::Rook.index()] | queens);
        w_pawns | b_pawns | knights | kings | diag | ortho
    }

    #[inline(always)]
    fn is_square_attacked_with(&self, sq: Square, by: Color, occ: u64, captured_bb: u64) -> bool {
        let b = by.index();
        let not_cap = !captured_bb;

        if (pawn_attacks(by.flip(), sq) & self.pieces[b][Piece::Pawn.index()] & not_cap) != 0 {
            return true;
        }
        if (knight_attacks(sq) & self.pieces[b][Piece::Knight.index()] & not_cap) != 0 {
            return true;
        }
        if (king_attacks(sq) & self.pieces[b][Piece::King.index()] & not_cap) != 0 {
            return true;
        }
        let diag_sliders = (self.pieces[b][Piece::Bishop.index()]
            | self.pieces[b][Piece::Queen.index()])
            & not_cap;
        if diag_sliders != 0 && (bishop_attacks(sq, occ) & diag_sliders) != 0 {
            return true;
        }
        let ortho_sliders =
            (self.pieces[b][Piece::Rook.index()] | self.pieces[b][Piece::Queen.index()]) & not_cap;
        ortho_sliders != 0 && (rook_attacks(sq, occ) & ortho_sliders) != 0
    }

    #[inline(always)]
    fn least_valuable_attacker(&self, attackers: u64, color: Color) -> Option<(Piece, u64)> {
        let c = color.index();
        for piece in Piece::ALL {
            let subset = attackers & self.pieces[c][piece.index()];
            if subset != 0 {
                let lsb_bb = subset.isolate_lowest_one();
                return Some((piece, lsb_bb));
            }
        }
        None
    }

    /// Exact, zero-alloc Static Exchange Evaluation score (in centipawns) for `mv`.
    ///
    /// Positive values indicate material gained by the side to move after optimal
    /// recaptures on the destination square. Models full X-ray slider discovery,
    /// en passant, promotions, and prevents a king from capturing a defended piece.
    pub fn see_score(&self, mv: Move) -> i32 {
        if mv.is_none() || mv.is_castle() {
            return 0;
        }

        let from = mv.from();
        let to = mv.to();
        let us = self.side;
        let mut stm = us.flip();

        let Some((moving_color, moving_piece)) = self.mailbox[from.index()] else {
            return 0;
        };
        if moving_color != us {
            return 0;
        }

        let mut gain = [0i32; 32];
        let mut d = 0usize;

        let mut occ = self.all_occ ^ from.bb();
        let victim_value = if mv.is_ep() {
            occ ^= Square(to.0 ^ 8).bb();
            SEE_VALUES[Piece::Pawn.index()]
        } else if let Some((_, cap_piece)) = self.mailbox[to.index()] {
            SEE_VALUES[cap_piece.index()]
        } else {
            0
        };
        occ |= to.bb();

        let (promo_delta, mut last_piece) = if let Some(promo) = mv.promotion() {
            (
                SEE_VALUES[promo.index()] - SEE_VALUES[Piece::Pawn.index()],
                promo,
            )
        } else {
            (0, moving_piece)
        };

        let mut attackers = self.attackers_to(to, occ) & occ;
        if moving_piece == Piece::King && (attackers & self.occ[stm.index()]) != 0 {
            return victim_value - SEE_VALUES[Piece::King.index()];
        }

        gain[0] = victim_value + promo_delta;

        let queens = self.pieces[0][Piece::Queen.index()] | self.pieces[1][Piece::Queen.index()];
        let diag_sliders =
            self.pieces[0][Piece::Bishop.index()] | self.pieces[1][Piece::Bishop.index()] | queens;
        let ortho_sliders =
            self.pieces[0][Piece::Rook.index()] | self.pieces[1][Piece::Rook.index()] | queens;

        loop {
            let stm_attackers = attackers & self.occ[stm.index()];
            if stm_attackers == 0 {
                break;
            }
            let Some((att_piece, att_bb)) = self.least_valuable_attacker(stm_attackers, stm) else {
                break;
            };

            occ ^= att_bb;
            if matches!(
                att_piece,
                Piece::Pawn | Piece::Bishop | Piece::Queen | Piece::King
            ) {
                attackers |= bishop_attacks(to, occ) & diag_sliders;
            }
            if matches!(att_piece, Piece::Rook | Piece::Queen | Piece::King) {
                attackers |= rook_attacks(to, occ) & ortho_sliders;
            }
            attackers &= occ;

            // A king may not capture onto a square still attacked by the opponent.
            if att_piece == Piece::King && (attackers & self.occ[stm.flip().index()]) != 0 {
                break;
            }

            d += 1;
            debug_assert!(d < gain.len());
            gain[d] = SEE_VALUES[last_piece.index()] - gain[d - 1];
            last_piece = att_piece;
            stm = stm.flip();
        }

        while d > 0 {
            gain[d - 1] = -(-gain[d - 1]).max(gain[d]);
            d -= 1;
        }

        gain[0]
    }

    /// Fast early-exit Static Exchange Evaluation threshold test (`see_score(mv) >= threshold`).
    pub fn see(&self, mv: Move, threshold: i32) -> bool {
        if mv.is_none() || mv.is_castle() {
            return 0 >= threshold;
        }
        if threshold > 25_000 {
            return false;
        }
        if threshold < -25_000 {
            return true;
        }

        let from = mv.from();
        let to = mv.to();
        let us = self.side;

        let Some((moving_color, moving_piece)) = self.mailbox[from.index()] else {
            return 0 >= threshold;
        };
        if moving_color != us {
            return 0 >= threshold;
        }

        let mut occ = self.all_occ ^ from.bb();
        let victim_value = if mv.is_ep() {
            occ ^= Square(to.0 ^ 8).bb();
            SEE_VALUES[Piece::Pawn.index()]
        } else if let Some((_, cap_piece)) = self.mailbox[to.index()] {
            SEE_VALUES[cap_piece.index()]
        } else {
            0
        };
        occ |= to.bb();

        let (promo_delta, piece_on_to) = if let Some(promo) = mv.promotion() {
            (
                SEE_VALUES[promo.index()] - SEE_VALUES[Piece::Pawn.index()],
                promo,
            )
        } else {
            (0, moving_piece)
        };

        let mut swap = victim_value + promo_delta - threshold;
        if swap < 0 {
            return false;
        }

        swap = SEE_VALUES[piece_on_to.index()] - swap;
        if swap <= 0 {
            return true;
        }

        let mut attackers = self.attackers_to(to, occ) & occ;
        let mut stm = us.flip();
        if moving_piece == Piece::King && (attackers & self.occ[stm.index()]) != 0 {
            return (victim_value - SEE_VALUES[Piece::King.index()]) >= threshold;
        }

        let queens = self.pieces[0][Piece::Queen.index()] | self.pieces[1][Piece::Queen.index()];
        let diag_sliders =
            self.pieces[0][Piece::Bishop.index()] | self.pieces[1][Piece::Bishop.index()] | queens;
        let ortho_sliders =
            self.pieces[0][Piece::Rook.index()] | self.pieces[1][Piece::Rook.index()] | queens;

        let mut res: i32 = 1;

        loop {
            let stm_attackers = attackers & self.occ[stm.index()];
            if stm_attackers == 0 {
                break;
            }
            let Some((att_piece, att_bb)) = self.least_valuable_attacker(stm_attackers, stm) else {
                break;
            };

            occ ^= att_bb;
            if matches!(
                att_piece,
                Piece::Pawn | Piece::Bishop | Piece::Queen | Piece::King
            ) {
                attackers |= bishop_attacks(to, occ) & diag_sliders;
            }
            if matches!(att_piece, Piece::Rook | Piece::Queen | Piece::King) {
                attackers |= rook_attacks(to, occ) & ortho_sliders;
            }
            attackers &= occ;

            // A king may not capture onto a square still attacked by the opponent.
            if att_piece == Piece::King && (attackers & self.occ[stm.flip().index()]) != 0 {
                break;
            }

            res ^= 1;
            swap = SEE_VALUES[att_piece.index()] - swap;
            if swap < res {
                break;
            }

            stm = stm.flip();
        }

        res != 0
    }

    /// Returns `true` if playing `mv` leaves the opponent's king in check, without
    /// modifying the position. Handles direct checks, discovered checks, en passant
    /// discovered checks, castling rook checks, and promotion checks.
    ///
    /// Assumes the opponent's king is not already in check in `self`.
    pub fn gives_check(&self, mv: Move) -> bool {
        if mv.is_none() {
            return false;
        }

        let us = self.side;
        let them = us.flip();
        let u = us.index();
        let from = mv.from();
        let to = mv.to();
        let from_bb = from.bb();
        let to_bb = to.bb();
        let opp_ksq = self.king_sq[them.index()];
        let opp_ksq_bb = opp_ksq.bb();

        let Some((moving_color, orig_piece)) = self.mailbox[from.index()] else {
            return false;
        };
        if moving_color != us {
            return false;
        }

        let flag = mv.flag();

        if flag == Move::FLAG_CASTLE_KING || flag == Move::FLAG_CASTLE_QUEEN {
            let (r_from, r_to) = match (us, flag) {
                (Color::White, Move::FLAG_CASTLE_KING) => (Square(7), Square(5)),
                (Color::White, _) => (Square(0), Square(3)),
                (Color::Black, Move::FLAG_CASTLE_KING) => (Square(63), Square(61)),
                (Color::Black, _) => (Square(56), Square(59)),
            };
            let r_from_bb = r_from.bb();
            let r_to_bb = r_to.bb();
            let occ_after = (self.all_occ ^ from_bb ^ r_from_bb) | to_bb | r_to_bb;
            let diag = self.pieces[u][Piece::Bishop.index()] | self.pieces[u][Piece::Queen.index()];
            let ortho = ((self.pieces[u][Piece::Rook.index()]
                | self.pieces[u][Piece::Queen.index()])
                & !r_from_bb)
                | r_to_bb;
            return (ortho != 0 && (rook_attacks(opp_ksq, occ_after) & ortho) != 0)
                || (diag != 0 && (bishop_attacks(opp_ksq, occ_after) & diag) != 0);
        }

        if flag == Move::FLAG_EN_PASSANT {
            let cap_sq = Square(to.0 ^ 8);
            let occ_after = (self.all_occ ^ from_bb ^ cap_sq.bb()) | to_bb;
            if (pawn_attacks(us, to) & opp_ksq_bb) != 0 {
                return true;
            }
            let diag = self.pieces[u][Piece::Bishop.index()] | self.pieces[u][Piece::Queen.index()];
            let ortho = self.pieces[u][Piece::Rook.index()] | self.pieces[u][Piece::Queen.index()];
            return (diag != 0 && (bishop_attacks(opp_ksq, occ_after) & diag) != 0)
                || (ortho != 0 && (rook_attacks(opp_ksq, occ_after) & ortho) != 0);
        }

        let moved_piece = mv.promotion().unwrap_or(orig_piece);
        let occ_after = (self.all_occ ^ from_bb) | to_bb;

        // Direct check by the moved (or promoted) piece at `to`.
        let direct = match moved_piece {
            Piece::Pawn => (pawn_attacks(us, to) & opp_ksq_bb) != 0,
            Piece::Knight => (knight_attacks(to) & opp_ksq_bb) != 0,
            Piece::Bishop => {
                same_diag(to, opp_ksq) && (bishop_attacks(to, occ_after) & opp_ksq_bb) != 0
            }
            Piece::Rook => {
                same_ortho(to, opp_ksq) && (rook_attacks(to, occ_after) & opp_ksq_bb) != 0
            }
            Piece::Queen => {
                (same_diag(to, opp_ksq) && (bishop_attacks(to, occ_after) & opp_ksq_bb) != 0)
                    || (same_ortho(to, opp_ksq) && (rook_attacks(to, occ_after) & opp_ksq_bb) != 0)
            }
            Piece::King => false,
        };
        if direct {
            return true;
        }

        // Discovered check through vacated `from`.
        if same_diag(from, opp_ksq) {
            let diag = (self.pieces[u][Piece::Bishop.index()]
                | self.pieces[u][Piece::Queen.index()])
                & !from_bb;
            if diag != 0 && (bishop_attacks(opp_ksq, occ_after) & diag) != 0 {
                return true;
            }
        } else if same_ortho(from, opp_ksq) {
            let ortho = (self.pieces[u][Piece::Rook.index()]
                | self.pieces[u][Piece::Queen.index()])
                & !from_bb;
            if ortho != 0 && (rook_attacks(opp_ksq, occ_after) & ortho) != 0 {
                return true;
            }
        }

        false
    }

    /// Returns `true` if a pseudo-legal move `mv` (generated by `generate_pseudo_legal`)
    /// leaves the moving side's king out of check, without modifying the position.
    #[inline]
    pub fn is_legal_pseudo(&self, mv: Move) -> bool {
        if mv.is_none() {
            return false;
        }

        let us = self.side;
        let them = us.flip();
        let from = mv.from();
        let to = mv.to();

        let Some((color, piece)) = self.mailbox[from.index()] else {
            return false;
        };
        if color != us {
            return false;
        }

        let flag = mv.flag();
        if flag == Move::FLAG_CASTLE_KING || flag == Move::FLAG_CASTLE_QUEEN {
            let transit = Square((from.0 + to.0) >> 1);
            return !self.is_square_attacked(from, them)
                && !self.is_square_attacked(transit, them)
                && !self.is_square_attacked(to, them);
        }

        let from_bb = from.bb();
        let to_bb = to.bb();

        if flag == Move::FLAG_EN_PASSANT {
            let cap_bb = Square(to.0 ^ 8).bb();
            let occ_after = (self.all_occ ^ from_bb ^ cap_bb) | to_bb;
            return !self.is_square_attacked_with(
                self.king_sq[us.index()],
                them,
                occ_after,
                cap_bb,
            );
        }

        let occ_after = (self.all_occ ^ from_bb) | to_bb;
        let cap_bb = if (flag & 4) != 0 { to_bb } else { 0 };
        let ksq = if piece == Piece::King {
            to
        } else {
            self.king_sq[us.index()]
        };
        !self.is_square_attacked_with(ksq, them, occ_after, cap_bb)
    }

    /// Returns `true` if the current position hash appeared earlier since the last
    /// irreversible move or null move.
    #[inline]
    pub fn is_repetition(&self) -> bool {
        let max_back = self.halfmove as usize;
        let min_idx = self.hist_len.saturating_sub(max_back);
        let mut idx = match self.hist_len.checked_sub(2) {
            Some(i) => i,
            None => return false,
        };
        loop {
            if idx < min_idx {
                return false;
            }
            if self.history[idx].hash == self.hash {
                return true;
            }
            if idx < 2 {
                return false;
            }
            idx -= 2;
        }
    }

    #[inline(always)]
    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        let c = color.index();
        (self.pieces[c][Piece::Knight.index()]
            | self.pieces[c][Piece::Bishop.index()]
            | self.pieces[c][Piece::Rook.index()]
            | self.pieces[c][Piece::Queen.index()])
            != 0
    }

    #[inline(always)]
    pub fn captured_piece(&self, mv: Move) -> Option<Piece> {
        if mv.is_ep() {
            Some(Piece::Pawn)
        } else if mv.is_capture() {
            self.mailbox[mv.to().index()].map(|(_, p)| p)
        } else {
            None
        }
    }

    #[inline(always)]
    fn put_piece(&mut self, color: Color, piece: Piece, sq: Square) {
        let bb = sq.bb();
        let c = color.index();
        let p = piece.index();
        self.pieces[c][p] |= bb;
        self.occ[c] |= bb;
        self.all_occ |= bb;
        self.mailbox[sq.index()] = Some((color, piece));
    }

    #[inline(always)]
    fn remove_piece(&mut self, color: Color, piece: Piece, sq: Square) {
        let bb = sq.bb();
        let c = color.index();
        let p = piece.index();
        self.pieces[c][p] ^= bb;
        self.occ[c] ^= bb;
        self.all_occ ^= bb;
        self.mailbox[sq.index()] = None;
    }

    #[inline(always)]
    fn move_piece_hashed(&mut self, color: Color, piece: Piece, from: Square, to: Square) {
        let move_bb = from.bb() | to.bb();
        let c = color.index();
        let p = piece.index();
        self.pieces[c][p] ^= move_bb;
        self.occ[c] ^= move_bb;
        self.all_occ ^= move_bb;
        self.mailbox[from.index()] = None;
        self.mailbox[to.index()] = Some((color, piece));
        self.hash ^= ZOBRIST.piece[c][p][from.index()] ^ ZOBRIST.piece[c][p][to.index()];
    }

    /// Plays `mv` on the board. Returns `false` and restores state if it leaves the
    /// moving side's king in check.
    pub fn make_move(&mut self, mv: Move) -> bool {
        debug_assert!(self.hist_len < MAX_HISTORY);

        let us = self.side;
        let them = us.flip();
        let from = mv.from();
        let to = mv.to();
        let flag = mv.flag();

        let (moving_color, moving_piece) =
            self.mailbox[from.index()].expect("make_move called on empty source square");
        debug_assert_eq!(moving_color, us);

        let mut undo = Undo {
            hash: self.hash,
            mv,
            captured: NO_PIECE,
            castling: self.castling,
            ep_square: self.ep_square,
            halfmove: self.halfmove,
        };

        // Clear previous EP and castling contributions from incremental hash.
        if self.ep_square != Square::NONE {
            self.hash ^= ZOBRIST.ep_file[(self.ep_square & 7) as usize];
        }
        self.hash ^= ZOBRIST.castling[(self.castling & 0xF) as usize];

        let mut reset_halfmove = moving_piece == Piece::Pawn;

        // Handle captures (including en passant).
        if flag == Move::FLAG_EN_PASSANT {
            let cap_sq = Square(to.0 ^ 8);
            self.remove_piece(them, Piece::Pawn, cap_sq);
            self.hash ^= ZOBRIST.piece[them.index()][Piece::Pawn.index()][cap_sq.index()];
            undo.captured = Piece::Pawn as u8;
            reset_halfmove = true;
        } else if (flag & 4) != 0 {
            let (cap_color, cap_piece) =
                self.mailbox[to.index()].expect("capture move missing target piece");
            debug_assert_eq!(cap_color, them);
            self.remove_piece(them, cap_piece, to);
            self.hash ^= ZOBRIST.piece[them.index()][cap_piece.index()][to.index()];
            undo.captured = cap_piece as u8;
            reset_halfmove = true;
        }

        // Move the piece (or replace pawn with promoted piece).
        if let Some(promo) = mv.promotion() {
            self.remove_piece(us, Piece::Pawn, from);
            self.hash ^= ZOBRIST.piece[us.index()][Piece::Pawn.index()][from.index()];
            self.put_piece(us, promo, to);
            self.hash ^= ZOBRIST.piece[us.index()][promo.index()][to.index()];
        } else {
            self.move_piece_hashed(us, moving_piece, from, to);
            if moving_piece == Piece::King {
                self.king_sq[us.index()] = to;
            }
        }

        // Handle castling rook move.
        if flag == Move::FLAG_CASTLE_KING {
            let (r_from, r_to) = if us == Color::White {
                (Square(7), Square(5))
            } else {
                (Square(63), Square(61))
            };
            self.move_piece_hashed(us, Piece::Rook, r_from, r_to);
        } else if flag == Move::FLAG_CASTLE_QUEEN {
            let (r_from, r_to) = if us == Color::White {
                (Square(0), Square(3))
            } else {
                (Square(56), Square(59))
            };
            self.move_piece_hashed(us, Piece::Rook, r_from, r_to);
        }

        // Update en passant square.
        if flag == Move::FLAG_DOUBLE_PUSH {
            let ep = (from.0 + to.0) >> 1;
            self.ep_square = ep;
            self.hash ^= ZOBRIST.ep_file[(ep & 7) as usize];
        } else {
            self.ep_square = Square::NONE;
        }

        // Update castling rights.
        self.castling &= CASTLING_MASK[from.index()] & CASTLING_MASK[to.index()];
        self.hash ^= ZOBRIST.castling[(self.castling & 0xF) as usize];

        // Update clocks and side to move.
        self.halfmove = if reset_halfmove {
            0
        } else {
            self.halfmove.saturating_add(1)
        };
        if us == Color::Black {
            self.fullmove += 1;
        }
        self.side = them;
        self.hash ^= ZOBRIST.side;

        self.history[self.hist_len] = undo;
        self.hist_len += 1;

        if self.is_square_attacked(self.king_sq[us.index()], them) {
            self.unmake_move();
            return false;
        }
        true
    }

    /// Reverts the last move played via `make_move` (or `make_null_move`).
    pub fn unmake_move(&mut self) {
        debug_assert!(self.hist_len > 0);
        self.hist_len -= 1;
        let undo = self.history[self.hist_len];

        let them = self.side;
        let us = them.flip();
        self.side = us;
        if us == Color::Black {
            self.fullmove -= 1;
        }

        self.hash = undo.hash;
        self.castling = undo.castling;
        self.ep_square = undo.ep_square;
        self.halfmove = undo.halfmove;

        let mv = undo.mv;
        if mv.is_none() {
            return;
        }

        let from = mv.from();
        let to = mv.to();
        let flag = mv.flag();

        // Undo castling rook move first so squares are restored cleanly.
        if flag == Move::FLAG_CASTLE_KING {
            let (r_from, r_to) = if us == Color::White {
                (Square(7), Square(5))
            } else {
                (Square(63), Square(61))
            };
            self.remove_piece(us, Piece::Rook, r_to);
            self.put_piece(us, Piece::Rook, r_from);
        } else if flag == Move::FLAG_CASTLE_QUEEN {
            let (r_from, r_to) = if us == Color::White {
                (Square(0), Square(3))
            } else {
                (Square(56), Square(59))
            };
            self.remove_piece(us, Piece::Rook, r_to);
            self.put_piece(us, Piece::Rook, r_from);
        }

        // Move the piece back (unpromoting if needed).
        if let Some(promo) = mv.promotion() {
            self.remove_piece(us, promo, to);
            self.put_piece(us, Piece::Pawn, from);
        } else {
            let (_, piece) = self.mailbox[to.index()].expect("unmake_move missing moved piece");
            self.remove_piece(us, piece, to);
            self.put_piece(us, piece, from);
            if piece == Piece::King {
                self.king_sq[us.index()] = from;
            }
        }

        // Restore captured piece (including en passant).
        if flag == Move::FLAG_EN_PASSANT {
            let cap_sq = Square(to.0 ^ 8);
            self.put_piece(them, Piece::Pawn, cap_sq);
        } else if undo.captured != NO_PIECE {
            let cap_piece = Piece::from_u8(undo.captured).expect("valid captured piece");
            self.put_piece(them, cap_piece, to);
        }
    }

    /// Passes the turn (null-move pruning). Must be paired with `undo_null_move`.
    pub fn make_null_move(&mut self) {
        debug_assert!(self.hist_len < MAX_HISTORY);

        let undo = Undo {
            hash: self.hash,
            mv: Move::NONE,
            captured: NO_PIECE,
            castling: self.castling,
            ep_square: self.ep_square,
            halfmove: self.halfmove,
        };
        self.history[self.hist_len] = undo;
        self.hist_len += 1;

        if self.ep_square != Square::NONE {
            self.hash ^= ZOBRIST.ep_file[(self.ep_square & 7) as usize];
            self.ep_square = Square::NONE;
        }
        // Reset halfmove so repetition checks never bridge across a null move.
        self.halfmove = 0;
        if self.side == Color::Black {
            self.fullmove += 1;
        }
        self.side = self.side.flip();
        self.hash ^= ZOBRIST.side;
    }

    /// Reverts a null move made with `make_null_move`.
    pub fn undo_null_move(&mut self) {
        debug_assert!(self.hist_len > 0);
        debug_assert!(self.history[self.hist_len - 1].mv.is_none());
        self.unmake_move();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{generate_legal, generate_pseudo_legal, parse_uci_move};
    use crate::types::{BENCH_FENS, MoveList};

    const PERFT_FENS: &[(&str, &str)] = &[
        ("startpos", STARTPOS_FEN),
        (
            "kiwipete",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ),
        ("position3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
        (
            "position4",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ),
        (
            "position5",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ),
        (
            "position6",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        ),
    ];

    fn sq(s: &str) -> Square {
        Square::from_uci(s).unwrap()
    }

    fn see_oracle_rec(pos: &Position, to: Square, mut occ: u64, stm: Color, on_to: Piece) -> i32 {
        let attackers = pos.attackers_to(to, occ) & occ;
        let stm_att = attackers & pos.occupancy(stm);
        if stm_att == 0 {
            return 0;
        }
        let Some((att_piece, att_bb)) = pos.least_valuable_attacker(stm_att, stm) else {
            return 0;
        };
        occ ^= att_bb;
        let opp_att = pos.attackers_to(to, occ) & occ & pos.occupancy(stm.flip());
        if att_piece == Piece::King && opp_att != 0 {
            return 0;
        }
        let capture_gain =
            SEE_VALUES[on_to.index()] - see_oracle_rec(pos, to, occ, stm.flip(), att_piece);
        capture_gain.max(0)
    }

    fn see_oracle(pos: &Position, mv: Move) -> i32 {
        if mv.is_none() || mv.is_castle() {
            return 0;
        }
        let from = mv.from();
        let to = mv.to();
        let us = pos.side_to_move();
        let Some((moving_color, moving_piece)) = pos.piece_on(from) else {
            return 0;
        };
        if moving_color != us {
            return 0;
        }
        let mut occ = pos.all_occupancy() ^ from.bb();
        let victim = if mv.is_ep() {
            occ ^= Square(to.0 ^ 8).bb();
            SEE_VALUES[Piece::Pawn.index()]
        } else if let Some((_, cap_piece)) = pos.piece_on(to) {
            SEE_VALUES[cap_piece.index()]
        } else {
            0
        };
        occ |= to.bb();
        let (promo_delta, piece_on_to) = if let Some(promo) = mv.promotion() {
            (
                SEE_VALUES[promo.index()] - SEE_VALUES[Piece::Pawn.index()],
                promo,
            )
        } else {
            (0, moving_piece)
        };
        let them = us.flip();
        if moving_piece == Piece::King
            && (pos.attackers_to(to, occ) & occ & pos.occupancy(them)) != 0
        {
            return victim - SEE_VALUES[Piece::King.index()];
        }
        victim + promo_delta - see_oracle_rec(pos, to, occ, them, piece_on_to)
    }

    fn assert_see_consistent(pos: &Position, mv: Move) {
        let score = pos.see_score(mv);
        let oracle = see_oracle(pos, mv);
        assert_eq!(
            score,
            oracle,
            "see_score != oracle: fen='{}' mv={} score={score} oracle={oracle}",
            pos.to_fen(),
            mv.to_uci()
        );
        assert!(
            pos.see(mv, score),
            "see(mv, score) failed: fen='{}' mv={} score={score}",
            pos.to_fen(),
            mv.to_uci()
        );
        assert!(
            !pos.see(mv, score + 1),
            "see(mv, score+1) failed: fen='{}' mv={} score={score}",
            pos.to_fen(),
            mv.to_uci()
        );
        for th in [
            i32::MIN,
            -25_001,
            -20_000,
            -1_000,
            -500,
            -325,
            -100,
            -1,
            0,
            1,
            100,
            325,
            500,
            975,
            1_000,
            20_000,
            25_001,
            i32::MAX,
            score - 1,
            score,
            score + 1,
        ] {
            assert_eq!(
                pos.see(mv, th),
                score >= th,
                "see mismatch: fen='{}' mv={} score={score} th={th}",
                pos.to_fen(),
                mv.to_uci()
            );
        }
    }

    #[test]
    fn attackers_to_basic_and_xray() {
        // White pawn d4, Black pawn d6, White rook e1, Black rook e8, White knight c4, Black bishop g7.
        // Target e5: attacked by d4 (W P), d6 (B P), e1 (W R), e8 (B R), c4 (W N), g7 (B B).
        let pos = Position::from_fen("4r1k1/6b1/3p4/8/2NP4/8/8/4R1K1 w - - 0 1").unwrap();
        let e5 = sq("e5");
        let att = pos.attackers_to(e5, pos.all_occupancy());
        let expected = sq("d4").bb()
            | sq("d6").bb()
            | sq("e1").bb()
            | sq("e8").bb()
            | sq("c4").bb()
            | sq("g7").bb();
        assert_eq!(att, expected);

        // With a blocker on e4, the White rook on e1 is masked, while removing e4 from occ uncovers it.
        let pos_blk = Position::from_fen("4r1k1/6b1/3p4/8/2NPP3/8/8/4R1K1 w - - 0 1").unwrap();
        let att_blk = pos_blk.attackers_to(e5, pos_blk.all_occupancy());
        assert_eq!(att_blk & sq("e1").bb(), 0);
        let occ_no_e4 = pos_blk.all_occupancy() ^ sq("e4").bb();
        let att_xray = pos_blk.attackers_to(e5, occ_no_e4);
        assert_ne!(att_xray & sq("e1").bb(), 0);

        // King attacks adjacent square.
        let pos_k = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(
            pos_k.attackers_to(sq("e2"), pos_k.all_occupancy()),
            sq("e1").bb()
        );
        assert_eq!(
            pos_k.attackers_to(sq("d7"), pos_k.all_occupancy()),
            sq("e8").bb()
        );
    }

    #[test]
    fn see_captures_xrays_ep_promotions_and_king() {
        // 1. Simple winning capture: undefended Black knight on e5 taken by White pawn d4.
        let mut pos = Position::from_fen("4k3/8/8/4n3/3P4/8/8/4K3 w - - 0 1").unwrap();
        let mv = parse_uci_move(&mut pos, "d4e5").unwrap();
        assert_eq!(pos.see_score(mv), 325);
        assert_see_consistent(&pos, mv);

        // 2. Simple losing capture: White queen takes Black pawn defended by Black pawn.
        let mut pos = Position::from_fen("4k3/8/3p4/4p3/4Q3/8/8/4K3 w - - 0 1").unwrap();
        let mv = parse_uci_move(&mut pos, "e4e5").unwrap();
        assert_eq!(pos.see_score(mv), 100 - 975);
        assert_see_consistent(&pos, mv);

        // 3. Defended pawn traded equally: White PxP defended by Black P.
        let mut pos = Position::from_fen("4k3/8/3p4/4p3/3P4/8/8/4K3 w - - 0 1").unwrap();
        let mv = parse_uci_move(&mut pos, "d4e5").unwrap();
        assert_eq!(pos.see_score(mv), 0);
        assert_see_consistent(&pos, mv);

        // 4. X-ray rook battery (R+R vs R) on a pawn.
        let mut pos = Position::from_fen("4rk2/8/8/4p3/8/8/4R3/4RK2 w - - 0 1").unwrap();
        let mv = parse_uci_move(&mut pos, "e2e5").unwrap();
        assert_eq!(pos.see_score(mv), 100);
        assert_see_consistent(&pos, mv);

        // 5. X-ray rook battery (R+R vs R) on an undefended rook (no pawn): wins R.
        let mut pos = Position::from_fen("4rk2/8/8/4r3/8/8/4R3/4RK2 w - - 0 1").unwrap();
        let mv = parse_uci_move(&mut pos, "e2e5").unwrap();
        assert_eq!(pos.see_score(mv), 500);
        assert_see_consistent(&pos, mv);

        // 6. X-ray diagonal battery (B+Q vs B).
        let mut pos = Position::from_fen("7k/6b1/8/4p3/3B4/2Q5/8/K7 w - - 0 1").unwrap();
        let mv = parse_uci_move(&mut pos, "d4e5").unwrap();
        assert_eq!(pos.see_score(mv), 100);
        assert_see_consistent(&pos, mv);

        // 7. X-ray diagonal battery where Black also backs up with Q on h8.
        let mut pos = Position::from_fen("7q/6b1/8/4p3/3B4/2Q5/8/K6k w - - 0 1").unwrap();
        let mv = parse_uci_move(&mut pos, "d4e5").unwrap();
        // d4xe5 (+100), g7xe5 (-340), c3xe5 (+340), h8xe5 (-975) -> White stops after g7xe5 at -240.
        assert_eq!(pos.see_score(mv), -240);
        assert_see_consistent(&pos, mv);

        // 8. En passant win and defended loss.
        let mut pos = Position::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        let mv = parse_uci_move(&mut pos, "e5d6").unwrap();
        assert_eq!(pos.see_score(mv), 100);
        assert_see_consistent(&pos, mv);

        let mut pos = Position::from_fen("4k3/4p3/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        let mv = parse_uci_move(&mut pos, "e5d6").unwrap();
        assert_eq!(pos.see_score(mv), 0);
        assert_see_consistent(&pos, mv);

        // En passant uncovering an X-ray rook attacking d6 along the d-file (behind captured d5!).
        let mut pos = Position::from_fen("3rk3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        let mv = parse_uci_move(&mut pos, "e5d6").unwrap();
        assert_eq!(pos.see_score(mv), 0);
        assert_see_consistent(&pos, mv);

        // 9. Promotion capture (undefended and defended) + quiet promotion.
        let mut pos = Position::from_fen("3r2k1/4P3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let mv_cap = parse_uci_move(&mut pos, "e7d8q").unwrap();
        assert_eq!(pos.see_score(mv_cap), 500 + (975 - 100));
        assert_see_consistent(&pos, mv_cap);

        let mv_push = parse_uci_move(&mut pos, "e7e8q").unwrap();
        // Defended by Black rook on d8: gain 875 - 975 = -100.
        assert_eq!(pos.see_score(mv_push), -100);
        assert_see_consistent(&pos, mv_push);

        // Quiet promotion with X-ray White rook on e1 behind the pawn on e7!
        let mut pos = Position::from_fen("3r2k1/4P3/8/8/8/8/8/4RK2 w - - 0 1").unwrap();
        let mv_push_xray = parse_uci_move(&mut pos, "e7e8q").unwrap();
        // e7e8=Q (+875), d8xe8 (-975), e1xe8 (+500) -> +400 (won R for P).
        assert_eq!(pos.see_score(mv_push_xray), 400);
        assert_see_consistent(&pos, mv_push_xray);

        // 10. King cannot capture defended piece (even as a recapturer in a chain!).
        // White pawn d4 takes Black pawn e5 defended by Black pawn d6; White king on f4 is the only White defender.
        // White king CANNOT recapture d4xe5->d6xe5->Kf4xe5? Wait: Black has pawn f6 backing e5!
        let mut pos = Position::from_fen("4k3/8/3p1p2/4p3/3P1K2/8/8/8 w - - 0 1").unwrap();
        let mv = parse_uci_move(&mut pos, "d4e5").unwrap();
        // d4xe5 (+100), d6xe5 (-100), f4xe5 would be illegal because f6 defends e5 -> score is 0!
        assert_eq!(pos.see_score(mv), 0);
        assert_see_consistent(&pos, mv);

        // White king on e4 directly attacking Black pawn on e5 defended by Black rook on e8 (pseudo-legal move).
        let pos_k_def = Position::from_fen("4r1k1/8/8/4p3/4K3/8/8/8 w - - 0 1").unwrap();
        let kxe5 = Move::new(sq("e4"), sq("e5"), Move::FLAG_CAPTURE);
        assert!(pos_k_def.see_score(kxe5) < -10_000);
        assert!(!pos_k_def.see(kxe5, 0));
        assert_see_consistent(&pos_k_def, kxe5);

        // Black king CANNOT capture White Q on e5 because White R on e1 X-rays through White Q on e4!
        let mut pos_k_blocked = Position::from_fen("8/8/5k2/4p3/4Q3/8/8/4R2K w - - 0 1").unwrap();
        let qxe5 = parse_uci_move(&mut pos_k_blocked, "e4e5").unwrap();
        assert_eq!(pos_k_blocked.see_score(qxe5), 100);
        assert_see_consistent(&pos_k_blocked, qxe5);

        // Also test King capture of UNDEFENDED piece IS legal and gains piece value.
        let mut pos_k_free = Position::from_fen("8/8/5k2/4p3/4Q3/8/8/7K w - - 0 1").unwrap();
        let qxe5_free = parse_uci_move(&mut pos_k_free, "e4e5").unwrap();
        assert_eq!(pos_k_free.see_score(qxe5_free), 100 - 975);
        assert_see_consistent(&pos_k_free, qxe5_free);

        // 11. Castling has SEE score 0.
        let mut pos_castle = Position::from_fen("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
        let oo = parse_uci_move(&mut pos_castle, "e1g1").unwrap();
        assert_eq!(pos_castle.see_score(oo), 0);
        assert_see_consistent(&pos_castle, oo);

        // 12. Move::NONE safety when a1 holds friendly or enemy piece.
        let start = Position::startpos();
        assert_eq!(start.see_score(Move::NONE), 0);
        assert!(start.see(Move::NONE, 0));
        assert!(!start.see(Move::NONE, 1));
        assert!(!start.gives_check(Move::NONE));
        assert!(!start.is_legal_pseudo(Move::NONE));
        let enemy_a1 = Position::from_fen("4k3/8/8/8/8/8/8/r3K3 w - - 0 1").unwrap();
        assert_eq!(enemy_a1.see_score(Move::NONE), 0);
        assert!(enemy_a1.see(Move::NONE, 0));
        assert!(!enemy_a1.see(Move::NONE, 1));
        assert!(!enemy_a1.gives_check(Move::NONE));
        assert!(!enemy_a1.is_legal_pseudo(Move::NONE));

        // 13. King capture into square defended solely by enemy King while our Queen defends `to`.
        let pos_kk = Position::from_fen("8/8/5k2/4p3/4K3/8/8/4Q3 w - - 0 1").unwrap();
        let kxe5_kk = Move::new(sq("e4"), sq("e5"), Move::FLAG_CAPTURE);
        assert_eq!(pos_kk.see_score(kxe5_kk), 100 - 20_000);
        assert!(!pos_kk.see(kxe5_kk, 0));
        assert_see_consistent(&pos_kk, kxe5_kk);

        // King capture into square defended by enemy Rook while our Queen defends `to`.
        let pos_kr = Position::from_fen("4r1k1/8/8/4p3/4K3/8/8/4Q3 w - - 0 1").unwrap();
        let kxe5_kr = Move::new(sq("e4"), sq("e5"), Move::FLAG_CAPTURE);
        assert_eq!(pos_kr.see_score(kxe5_kr), 100 - 20_000);
        assert!(!pos_kr.see(kxe5_kr, 0));
        assert_see_consistent(&pos_kr, kxe5_kr);

        // 14. Black king cannot escape by stepping back along checking White bishop's ray (g7-f6-e5).
        let pos_k_xray = Position::from_fen("8/6B1/5k2/4Q3/8/8/8/K7 b - - 0 1").unwrap();
        let kxe5_kx = Move::new(sq("f6"), sq("e5"), Move::FLAG_CAPTURE);
        assert_eq!(pos_k_xray.see_score(kxe5_kx), 975 - 20_000);
        assert!(!pos_k_xray.see(kxe5_kx, 0));
        assert_see_consistent(&pos_k_xray, kxe5_kx);

        // 15. Deep mixed battery (P+B+Q vs P+B+Q) and 3-rook battery (R+R+R vs R+R).
        let mut pos_diag_deep =
            Position::from_fen("7q/6b1/5p2/4p3/3P4/2B5/1Q6/K6k w - - 0 1").unwrap();
        let d4e5_deep = parse_uci_move(&mut pos_diag_deep, "d4e5").unwrap();
        assert_eq!(pos_diag_deep.see_score(d4e5_deep), 0);
        assert_see_consistent(&pos_diag_deep, d4e5_deep);

        let mut pos_3r = Position::from_fen("4r1k1/4r3/8/4p3/8/4R3/4R3/4RK2 w - - 0 1").unwrap();
        let r3e5 = parse_uci_move(&mut pos_3r, "e3e5").unwrap();
        assert_eq!(pos_3r.see_score(r3e5), 100);
        assert_see_consistent(&pos_3r, r3e5);

        // 16. Underpromotions (quiet & capture, defended & undefended, with X-ray).
        let mut pos_up = Position::from_fen("3r2k1/4P3/8/8/8/8/8/4RK2 w - - 0 1").unwrap();
        for u in ["e7e8n", "e7e8b", "e7e8r", "e7d8n", "e7d8b", "e7d8r"] {
            let mv = parse_uci_move(&mut pos_up, u).unwrap();
            assert_see_consistent(&pos_up, mv);
        }

        // 17. Black en passant with file X-ray (both defended and counter-defended).
        let mut pos_bep = Position::from_fen("4r1k1/8/8/8/3pP3/8/8/4RK2 b - e3 0 1").unwrap();
        let bep = parse_uci_move(&mut pos_bep, "d4e3").unwrap();
        assert_eq!(pos_bep.see_score(bep), 100);
        assert_see_consistent(&pos_bep, bep);
        let mut pos_bep_def = Position::from_fen("3k4/8/8/8/3pP3/8/8/4RK2 b - e3 0 1").unwrap();
        let bep_def = parse_uci_move(&mut pos_bep_def, "d4e3").unwrap();
        assert_eq!(pos_bep_def.see_score(bep_def), 0);
        assert_see_consistent(&pos_bep_def, bep_def);

        // 18. MAX_HISTORY safety check.
        const _: () = assert!(MAX_HISTORY >= 1024);
    }

    #[test]
    fn see_and_see_score_consistent_across_bench_and_perft_fens() {
        for &fen in BENCH_FENS {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut legal = MoveList::new();
            generate_legal(&mut pos, &mut legal);
            for &mv in legal.as_slice() {
                assert_see_consistent(&pos, mv);
            }
        }
        // Check depth-2 positions (includes captures, EP, promotions, castling, pins).
        for &(_, fen) in PERFT_FENS {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut root = MoveList::new();
            generate_legal(&mut pos, &mut root);
            for &rmv in root.as_slice() {
                assert!(pos.make_move(rmv));
                let mut replies = MoveList::new();
                generate_legal(&mut pos, &mut replies);
                for &mv in replies.as_slice() {
                    assert_see_consistent(&pos, mv);
                }
                pos.unmake_move();
            }
        }
    }

    #[test]
    fn gives_check_exhaustive_perft_positions() {
        fn check_node(pos: &mut Position, depth: u32, checked_moves: &mut u64) {
            let mut legal = MoveList::new();
            generate_legal(pos, &mut legal);
            for &mv in legal.as_slice() {
                let fast = pos.gives_check(mv);
                assert!(pos.make_move(mv));
                let actual = pos.in_check();
                assert_eq!(
                    fast,
                    actual,
                    "gives_check mismatch for {} (fast={fast}, actual={actual})",
                    mv.to_uci()
                );
                *checked_moves += 1;
                if depth > 1 {
                    check_node(pos, depth - 1, checked_moves);
                }
                pos.unmake_move();
            }
        }

        let mut total = 0u64;
        for &(name, fen) in PERFT_FENS {
            let mut pos = Position::from_fen(fen).unwrap();
            // Depth 3 for startpos/position3/position4, depth 2 for kiwipete/position5/position6.
            let depth = if matches!(name, "startpos" | "position3" | "position4") {
                3
            } else {
                2
            };
            let before = total;
            check_node(&mut pos, depth, &mut total);
            assert!(total > before, "no moves checked for {name}");
        }

        // Targeted special check positions:
        // 1. Castling rook check (O-O and O-O-O).
        let mut oo_check = Position::from_fen("5k2/8/8/8/8/8/8/4K2R w K - 0 1").unwrap();
        let oo = parse_uci_move(&mut oo_check, "e1g1").unwrap();
        assert!(oo_check.gives_check(oo));
        assert!(oo_check.make_move(oo));
        assert!(oo_check.in_check());

        let mut ooo_check = Position::from_fen("3k4/8/8/8/8/8/8/R3K3 w Q - 0 1").unwrap();
        let ooo = parse_uci_move(&mut ooo_check, "e1c1").unwrap();
        assert!(ooo_check.gives_check(ooo));
        assert!(ooo_check.make_move(ooo));
        assert!(ooo_check.in_check());

        // 2. En passant discovered check (horizontal rook check through BOTH pawns!).
        let mut ep_disc = Position::from_fen("8/8/8/R2pP2k/8/8/8/4K3 w - d6 0 1").unwrap();
        let ep_mv = parse_uci_move(&mut ep_disc, "e5d6").unwrap();
        assert!(ep_disc.gives_check(ep_mv));
        assert!(ep_disc.make_move(ep_mv));
        assert!(ep_disc.in_check());

        // 3. En passant vertical discovered check through captured pawn.
        let mut ep_vdisc = Position::from_fen("3k4/8/8/3pP3/8/8/8/3RK3 w - d6 0 1").unwrap();
        let ep_vmv = parse_uci_move(&mut ep_vdisc, "e5d6").unwrap();
        // Pawn lands on d6, blocking the d-file rook! So NOT check!
        assert!(!ep_vdisc.gives_check(ep_vmv));
        assert!(ep_vdisc.make_move(ep_vmv));
        assert!(!ep_vdisc.in_check());

        // 4. Promotion checks (Q/R/B/N).
        let mut promo = Position::from_fen("6k1/4P3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        for u in ["e7e8q", "e7e8r", "e7e8b", "e7e8n"] {
            let mv = parse_uci_move(&mut promo, u).unwrap();
            let fast = promo.gives_check(mv);
            assert!(promo.make_move(mv));
            assert_eq!(fast, promo.in_check(), "promo gives_check mismatch for {u}");
            promo.unmake_move();
        }
        // Knight promotion giving check.
        let mut npromo = Position::from_fen("8/4P3/5k2/8/8/8/8/4K3 w - - 0 1").unwrap();
        let n_mv = parse_uci_move(&mut npromo, "e7e8n").unwrap();
        assert!(npromo.gives_check(n_mv));
        assert!(npromo.make_move(n_mv));
        assert!(npromo.in_check());

        // 5. Double check (discovered rook + direct knight).
        let mut dbl_pos = Position::from_fen("4k3/8/4N3/8/8/8/8/4RK2 w - - 0 1").unwrap();
        let nc7 = parse_uci_move(&mut dbl_pos, "e6c7").unwrap();
        assert!(dbl_pos.gives_check(nc7));
        assert!(dbl_pos.make_move(nc7));
        assert!(dbl_pos.in_check());

        // 6. Black castling rook checks (O-O, O-O-O) and rank-1/rank-8 rook checks.
        let mut boo_check = Position::from_fen("4k2r/8/8/8/8/8/8/5K2 b k - 0 1").unwrap();
        let boo = parse_uci_move(&mut boo_check, "e8g8").unwrap();
        assert!(boo_check.gives_check(boo));
        assert!(boo_check.make_move(boo));
        assert!(boo_check.in_check());

        let mut booo_check = Position::from_fen("r3k3/8/8/8/8/8/8/3K4 b q - 0 1").unwrap();
        let booo = parse_uci_move(&mut booo_check, "e8c8").unwrap();
        assert!(booo_check.gives_check(booo));
        assert!(booo_check.make_move(booo));
        assert!(booo_check.in_check());

        let mut ooo_rank1 = Position::from_fen("8/8/8/8/8/8/8/R3K2k w Q - 0 1").unwrap();
        let ooo_r1 = parse_uci_move(&mut ooo_rank1, "e1c1").unwrap();
        assert!(ooo_rank1.gives_check(ooo_r1));
        assert!(ooo_rank1.make_move(ooo_r1));
        assert!(ooo_rank1.in_check());

        // 7. Diagonal EP discovered check (White and Black) & horizontal Black EP discovered check.
        let mut ep_diag = Position::from_fen("6k1/8/8/3pP3/2B5/8/8/4K3 w - d6 0 1").unwrap();
        let ep_dmv = parse_uci_move(&mut ep_diag, "e5d6").unwrap();
        assert!(ep_diag.gives_check(ep_dmv));
        assert!(ep_diag.make_move(ep_dmv));
        assert!(ep_diag.in_check());

        let mut ep_b_diag = Position::from_fen("4k3/1b6/8/8/3pP3/8/8/7K b - e3 0 1").unwrap();
        let ep_bdmv = parse_uci_move(&mut ep_b_diag, "d4e3").unwrap();
        assert!(ep_b_diag.gives_check(ep_bdmv));
        assert!(ep_b_diag.make_move(ep_bdmv));
        assert!(ep_b_diag.in_check());

        let mut ep_b_horiz = Position::from_fen("4k3/8/8/8/r2pP2K/8/8/8 b - e3 0 1").unwrap();
        let ep_bh = parse_uci_move(&mut ep_b_horiz, "d4e3").unwrap();
        assert!(ep_b_horiz.gives_check(ep_bh));
        assert!(ep_b_horiz.make_move(ep_bh));
        assert!(ep_b_horiz.in_check());

        // EP where moved pawn lands on `to` blocking its own diagonal discovered check.
        let mut ep_self_block = Position::from_fen("1k6/8/8/3pP3/8/6B1/8/4K3 w - d6 0 1").unwrap();
        let ep_sb = parse_uci_move(&mut ep_self_block, "e5d6").unwrap();
        assert!(!ep_self_block.gives_check(ep_sb));
        assert!(ep_self_block.make_move(ep_sb));
        assert!(!ep_self_block.in_check());

        // 8. Black promotion checks & promotion with discovered check.
        let mut bpromo = Position::from_fen("4k3/8/8/8/8/8/4p3/6K1 b - - 0 1").unwrap();
        for u in ["e2e1q", "e2e1r", "e2e1b", "e2e1n"] {
            let mv = parse_uci_move(&mut bpromo, u).unwrap();
            let fast = bpromo.gives_check(mv);
            assert!(bpromo.make_move(mv));
            assert_eq!(
                fast,
                bpromo.in_check(),
                "bpromo gives_check mismatch for {u}"
            );
            bpromo.unmake_move();
        }
        let mut promo_disc = Position::from_fen("3rk3/4P3/8/8/8/8/8/4R2K w - - 0 1").unwrap();
        let pd = parse_uci_move(&mut promo_disc, "e7d8n").unwrap();
        assert!(promo_disc.gives_check(pd));
        assert!(promo_disc.make_move(pd));
        assert!(promo_disc.in_check());

        // 9. All BENCH_FENS depth 2.
        for &fen in BENCH_FENS {
            let mut pos = Position::from_fen(fen).unwrap();
            check_node(&mut pos, 2, &mut total);
        }

        assert!(total > 20_000, "expected >20k checked moves, got {total}");
    }

    #[test]
    fn is_legal_pseudo_matches_make_move_exhaustively() {
        fn check_node(pos: &mut Position, depth: u32) {
            let mut pseudo = MoveList::new();
            generate_pseudo_legal(pos, &mut pseudo);
            for &mv in pseudo.as_slice() {
                let fast = pos.is_legal_pseudo(mv);
                let actual = pos.make_move(mv);
                assert_eq!(
                    fast,
                    actual,
                    "is_legal_pseudo mismatch in '{}' for {} (fast={fast}, actual={actual})",
                    pos.to_fen(),
                    mv.to_uci()
                );
                if actual {
                    if depth > 1 {
                        check_node(pos, depth - 1);
                    }
                    pos.unmake_move();
                }
            }
        }

        for &(name, fen) in PERFT_FENS {
            let mut pos = Position::from_fen(fen).unwrap();
            let depth = if name == "startpos" || name == "position3" {
                3
            } else {
                2
            };
            check_node(&mut pos, depth);
        }

        for &fen in BENCH_FENS {
            let mut pos = Position::from_fen(fen).unwrap();
            check_node(&mut pos, 2);
        }
    }
}
