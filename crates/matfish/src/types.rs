//! Core value types for `matfish` (shared contract across board, movegen, eval, search, and UCI).

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Piece {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl Piece {
    pub const ALL: [Piece; 6] = [
        Piece::Pawn,
        Piece::Knight,
        Piece::Bishop,
        Piece::Rook,
        Piece::Queen,
        Piece::King,
    ];

    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn from_u8(v: u8) -> Option<Piece> {
        match v {
            0 => Some(Piece::Pawn),
            1 => Some(Piece::Knight),
            2 => Some(Piece::Bishop),
            3 => Some(Piece::Rook),
            4 => Some(Piece::Queen),
            5 => Some(Piece::King),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn from_char(c: char) -> Option<(Color, Piece)> {
        match c {
            'P' => Some((Color::White, Piece::Pawn)),
            'N' => Some((Color::White, Piece::Knight)),
            'B' => Some((Color::White, Piece::Bishop)),
            'R' => Some((Color::White, Piece::Rook)),
            'Q' => Some((Color::White, Piece::Queen)),
            'K' => Some((Color::White, Piece::King)),
            'p' => Some((Color::Black, Piece::Pawn)),
            'n' => Some((Color::Black, Piece::Knight)),
            'b' => Some((Color::Black, Piece::Bishop)),
            'r' => Some((Color::Black, Piece::Rook)),
            'q' => Some((Color::Black, Piece::Queen)),
            'k' => Some((Color::Black, Piece::King)),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn promo_char(self) -> char {
        match self {
            Piece::Knight => 'n',
            Piece::Bishop => 'b',
            Piece::Rook => 'r',
            Piece::Queen => 'q',
            _ => '?',
        }
    }

    #[inline(always)]
    pub const fn piece_char(self, color: Color) -> char {
        let ch = match self {
            Piece::Pawn => 'P',
            Piece::Knight => 'N',
            Piece::Bishop => 'B',
            Piece::Rook => 'R',
            Piece::Queen => 'Q',
            Piece::King => 'K',
        };
        match color {
            Color::White => ch,
            Color::Black => (ch as u8 + 32) as char,
        }
    }
}

/// Square index `0..64` (A1=0, H1=7, A8=56, H8=63).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Square(pub u8);

impl Square {
    pub const NONE: u8 = 64;

    #[inline(always)]
    pub const fn from_file_rank(file: u8, rank: u8) -> Square {
        Square((rank << 3) | file)
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline(always)]
    pub const fn file(self) -> u8 {
        self.0 & 7
    }

    #[inline(always)]
    pub const fn rank(self) -> u8 {
        self.0 >> 3
    }

    #[inline(always)]
    pub const fn bb(self) -> u64 {
        1u64 << (self.0 & 63)
    }

    #[inline(always)]
    pub const fn flip_rank(self) -> Square {
        Square(self.0 ^ 56)
    }

    pub fn from_uci(s: &str) -> Option<Square> {
        let b = s.as_bytes();
        if b.len() != 2 {
            return None;
        }
        let file = b[0].wrapping_sub(b'a');
        let rank = b[1].wrapping_sub(b'1');
        if file < 8 && rank < 8 {
            Some(Square::from_file_rank(file, rank))
        } else {
            None
        }
    }

    pub fn to_uci(self) -> [u8; 2] {
        [b'a' + self.file(), b'1' + self.rank()]
    }
}

/// Packed 16-bit move:
/// - bits 0..6: from square (0..63)
/// - bits 6..12: to square (0..63)
/// - bits 12..16: flags (0=quiet, 1=double push, 2=king castle, 3=queen castle,
///   4=capture, 5=en passant, 8..11=quiet promo N/B/R/Q, 12..15=cap promo N/B/R/Q)
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);

    pub const FLAG_QUIET: u16 = 0;
    pub const FLAG_DOUBLE_PUSH: u16 = 1;
    pub const FLAG_CASTLE_KING: u16 = 2;
    pub const FLAG_CASTLE_QUEEN: u16 = 3;
    pub const FLAG_CAPTURE: u16 = 4;
    pub const FLAG_EN_PASSANT: u16 = 5;
    pub const FLAG_PROMO_BASE: u16 = 8;
    pub const FLAG_PROMO_CAP_BASE: u16 = 12;

    #[inline(always)]
    pub const fn new(from: Square, to: Square, flag: u16) -> Move {
        Move((from.0 as u16) | ((to.0 as u16) << 6) | ((flag & 0xF) << 12))
    }

    #[inline(always)]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn from(self) -> Square {
        Square((self.0 & 0x3F) as u8)
    }

    #[inline(always)]
    pub const fn to(self) -> Square {
        Square(((self.0 >> 6) & 0x3F) as u8)
    }

    #[inline(always)]
    pub const fn flag(self) -> u16 {
        self.0 >> 12
    }

    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        (self.flag() & 4) != 0
    }

    #[inline(always)]
    pub const fn is_ep(self) -> bool {
        self.flag() == Self::FLAG_EN_PASSANT
    }

    #[inline(always)]
    pub const fn is_castle(self) -> bool {
        let f = self.flag();
        f == Self::FLAG_CASTLE_KING || f == Self::FLAG_CASTLE_QUEEN
    }

    #[inline(always)]
    pub const fn is_promotion(self) -> bool {
        (self.flag() & 8) != 0
    }

    #[inline(always)]
    pub const fn is_tactical(self) -> bool {
        (self.flag() & 12) != 0
    }

    #[inline(always)]
    pub const fn promotion(self) -> Option<Piece> {
        if self.is_promotion() {
            Piece::from_u8(((self.flag() & 3) + 1) as u8)
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn promo_flag(promo: Piece, capture: bool) -> u16 {
        let offset = (promo.index() - 1) as u16;
        if capture {
            Self::FLAG_PROMO_CAP_BASE + offset
        } else {
            Self::FLAG_PROMO_BASE + offset
        }
    }

    pub fn to_uci(self) -> String {
        if self.is_none() {
            return "0000".to_string();
        }
        let f = self.from().to_uci();
        let t = self.to().to_uci();
        let mut s = String::with_capacity(5);
        s.push(f[0] as char);
        s.push(f[1] as char);
        s.push(t[0] as char);
        s.push(t[1] as char);
        if let Some(p) = self.promotion() {
            s.push(p.promo_char());
        }
        s
    }
}

/// Fixed-capacity stack move list (zero heap allocation inside search/perft).
#[derive(Clone)]
pub struct MoveList {
    moves: [Move; 256],
    len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            moves: [Move::NONE; 256],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < 256);
        self.moves[self.len] = mv;
        self.len += 1;
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }

    #[inline(always)]
    pub fn get(&self, idx: usize) -> Move {
        self.moves[idx]
    }

    #[inline(always)]
    pub fn swap(&mut self, i: usize, j: usize) {
        self.moves.swap(i, j);
    }
}

/// Search / eval score constants (centipawns; mate scores sit near +/-32000).
pub const SCORE_INF: i32 = 32_000;
pub const SCORE_MATE: i32 = 31_000;
pub const SCORE_MATE_IN_MAX: i32 = SCORE_MATE - 256;
pub const SCORE_NONE: i32 = -32_500;
pub const MAX_PLY: usize = 128;

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

pub const BENCH_FENS: &[&str] = &[
    STARTPOS_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqk2r/pp2bppp/2n1pn2/2pp4/3P4/2NBPN2/PPP2PPP/R1BQK2R w KQkq - 4 7",
    "2r3k1/1q1nbppp/r3p3/3pP3/pPpP4/P1Q2N2/2RN1PPP/2R4K b - b3 0 23",
    "6k1/5pp1/p2r3p/1p1p4/3P4/2P2P1P/PP3RP1/6K1 w - - 0 31",
    "r2q1rk1/pb1nbppp/1pn1p3/2ppP3/3P4/2PB1N2/PP1N1PPP/R1BQ1RK1 w - - 0 10",
    "3r2k1/p4ppp/1p2pn2/3q4/3P4/1PN1P3/P3QPPP/2R3K1 w - - 2 22",
    "r1b2rk1/pp1n1ppp/2pbpn2/8/2BP4/2N1PN2/PP3PPP/R1BQ1RK1 w - - 0 10",
];
