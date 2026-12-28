//! Core types, square geometry, D4 dihedral symmetry, and 1-byte WDL/DTM encoding.

/// Raw table byte representing an illegal / unreachable state.
pub const ENTRY_INVALID: u8 = 254;
/// Raw table byte representing an exact draw (`Wdl::Draw`, `dtm = 0`).
pub const ENTRY_DRAW: u8 = 255;
/// Maximum representable DTM ply distance (`0..=253`).
pub const MAX_DTM: u8 = 253;

/// Side to move or piece color.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline]
    pub const fn flip(self) -> Self {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Self {
        if idx == 0 { Color::White } else { Color::Black }
    }
}

/// Chess piece kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PieceKind {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

/// A piece placed on a square (`0..64`, `a1=0`, `h1=7`, `a8=56`, `h8=63`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Piece {
    pub color: Color,
    pub kind: PieceKind,
    pub square: u8,
}

/// Game-theoretic outcome from the perspective of the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wdl {
    Loss,
    Draw,
    Win,
}

/// A legal move returned by `Tablebases::best_move`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TbMove {
    pub from: u8,
    pub to: u8,
    pub promotion: Option<PieceKind>,
}

/// Supported stored tablebase kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TbKind {
    Kqk = 1,
    Krk = 2,
    Kpk = 3,
    Kbbk = 4,
    Kbnk = 5,
}

impl TbKind {
    pub const ALL: [TbKind; 5] = [
        TbKind::Kqk,
        TbKind::Krk,
        TbKind::Kpk,
        TbKind::Kbbk,
        TbKind::Kbnk,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            TbKind::Kqk => "KQK",
            TbKind::Krk => "KRK",
            TbKind::Kpk => "KPK",
            TbKind::Kbbk => "KBBK",
            TbKind::Kbnk => "KBNK",
        }
    }

    pub const fn filename(self) -> &'static str {
        match self {
            TbKind::Kqk => "KQK.mftb",
            TbKind::Krk => "KRK.mftb",
            TbKind::Kpk => "KPK.mftb",
            TbKind::Kbbk => "KBBK.mftb",
            TbKind::Kbnk => "KBNK.mftb",
        }
    }

    pub const fn from_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(TbKind::Kqk),
            2 => Some(TbKind::Krk),
            3 => Some(TbKind::Kpk),
            4 => Some(TbKind::Kbbk),
            5 => Some(TbKind::Kbnk),
            _ => None,
        }
    }
}

/// Encode `(Wdl, dtm)` into a single byte.
///
/// Encoding:
/// - `0..=253`: parity encodes WDL directly!
///   - even `d` -> `Loss(d)` (`0` = checkmate, `2` = mated in 1, ...)
///   - odd  `d` -> `Win(d)` (`1` = mate in 1, `3` = mate in 2, ...)
/// - `254`: `ENTRY_INVALID` (illegal / unreachable)
/// - `255`: `ENTRY_DRAW` (`Wdl::Draw`, `dtm = 0`)
#[inline]
pub const fn encode_entry(wdl: Wdl, dtm: u8) -> u8 {
    match wdl {
        Wdl::Draw => ENTRY_DRAW,
        Wdl::Win => {
            debug_assert!(dtm & 1 == 1 && dtm <= MAX_DTM);
            dtm
        }
        Wdl::Loss => {
            debug_assert!(dtm & 1 == 0 && dtm <= MAX_DTM);
            dtm
        }
    }
}

/// Decode a raw table byte into `Option<(Wdl, u8)>`.
/// Returns `None` for `ENTRY_INVALID` (`254`).
#[inline]
pub const fn decode_entry(raw: u8) -> Option<(Wdl, u8)> {
    match raw {
        ENTRY_INVALID => None,
        ENTRY_DRAW => Some((Wdl::Draw, 0)),
        d if d & 1 == 1 => Some((Wdl::Win, d)),
        d => Some((Wdl::Loss, d)),
    }
}

/// Extract file (`0..8`, `a..h`) of a square.
#[inline]
pub const fn sq_file(sq: u8) -> u8 {
    sq & 7
}

/// Extract rank (`0..8`, `1..8`) of a square.
#[inline]
pub const fn sq_rank(sq: u8) -> u8 {
    sq >> 3
}

/// Construct square index from `(file, rank)`.
#[inline]
pub const fn make_sq(file: u8, rank: u8) -> u8 {
    (rank << 3) | file
}

/// Flip square horizontally (`a<->h`, `b<->g`, ...).
#[inline]
pub const fn flip_file(sq: u8) -> u8 {
    sq ^ 7
}

/// Flip square vertically (`1<->8`, `2<->7`, ...).
#[inline]
pub const fn flip_rank(sq: u8) -> u8 {
    sq ^ 56
}

/// True if two squares are the same or orthogonally/diagonally adjacent.
#[inline]
pub const fn kings_adjacent(a: u8, b: u8) -> bool {
    let df = sq_file(a).abs_diff(sq_file(b));
    let dr = sq_rank(a).abs_diff(sq_rank(b));
    df <= 1 && dr <= 1
}

/// Apply one of the 8 symmetries of the dihedral group `D_4`.
///
/// Bit 0: horizontal flip (`file -> 7 - file`)
/// Bit 1: vertical flip (`rank -> 7 - rank`)
/// Bit 2: diagonal transpose (`(file, rank) -> (rank, file)`)
#[inline]
pub const fn apply_d4(sq: u8, sym: u8) -> u8 {
    let mut f = sq_file(sq);
    let mut r = sq_rank(sq);
    if sym & 1 != 0 {
        f = 7 - f;
    }
    if sym & 2 != 0 {
        r = 7 - r;
    }
    if sym & 4 != 0 {
        std::mem::swap(&mut f, &mut r);
    }
    make_sq(f, r)
}

/// Inverse of `apply_d4`.
#[inline]
pub const fn apply_d4_inv(sq: u8, sym: u8) -> u8 {
    let mut f = sq_file(sq);
    let mut r = sq_rank(sq);
    if sym & 4 != 0 {
        std::mem::swap(&mut f, &mut r);
    }
    if sym & 2 != 0 {
        r = 7 - r;
    }
    if sym & 1 != 0 {
        f = 7 - f;
    }
    make_sq(f, r)
}

/// Parse an algebraic square name like `"e4"` into `0..64`.
pub fn parse_square(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() != 2 {
        return None;
    }
    let f = b[0].wrapping_sub(b'a');
    let r = b[1].wrapping_sub(b'1');
    if f < 8 && r < 8 {
        Some(make_sq(f, r))
    } else {
        None
    }
}

/// Format a square `0..64` as algebraic coordinates like `"e4"`.
pub fn format_square(sq: u8) -> [u8; 2] {
    [b'a' + sq_file(sq), b'1' + sq_rank(sq)]
}

/// Format a move as UCI text (e.g. `"e7e8q"`).
pub fn format_uci_move(mv: TbMove) -> String {
    let from = format_square(mv.from);
    let to = format_square(mv.to);
    let mut out = String::with_capacity(5);
    out.push(from[0] as char);
    out.push(from[1] as char);
    out.push(to[0] as char);
    out.push(to[1] as char);
    if let Some(promo) = mv.promotion {
        let ch = match promo {
            PieceKind::Queen => 'q',
            PieceKind::Rook => 'r',
            PieceKind::Bishop => 'b',
            PieceKind::Knight => 'n',
            PieceKind::Pawn | PieceKind::King => '?',
        };
        out.push(ch);
    }
    out
}

/// Errors produced by tablebase loading, saving, or verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TbError {
    Io(String),
    Format(String),
    ChecksumMismatch {
        kind: TbKind,
        expected: u64,
        actual: u64,
    },
    DtmOverflow {
        kind: TbKind,
        index: usize,
    },
    VerifyFailed {
        kind: TbKind,
        index: usize,
        message: String,
    },
}

impl std::fmt::Display for TbError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TbError::Io(msg) => write!(f, "tablebase I/O error: {msg}"),
            TbError::Format(msg) => write!(f, "tablebase format error: {msg}"),
            TbError::ChecksumMismatch {
                kind,
                expected,
                actual,
            } => write!(
                f,
                "{} checksum mismatch: expected {expected:#018x}, got {actual:#018x}",
                kind.name()
            ),
            TbError::DtmOverflow { kind, index } => {
                write!(
                    f,
                    "{} DTM overflow (>253 plies) at index {index}",
                    kind.name()
                )
            }
            TbError::VerifyFailed {
                kind,
                index,
                message,
            } => write!(
                f,
                "{} verification failed at index {index}: {message}",
                kind.name()
            ),
        }
    }
}

impl std::error::Error for TbError {}
