//! Clean-room quantized SCReLU NNUE evaluation for `matfish`.
//!
//! Architecture: `(768 -> HL) x 2 -> 1`, where `HL` is a multiple of 16 up to
//! [`MAX_HL`] (512). Matches `crates/matfish/scripts/train_nnue.py`'s `.mfnn`
//! v1 binary format and exact integer arithmetic bit-for-bit.
//!
//! Feature indexing (768 per perspective):
//! - White perspective: `piece_color_rel * 384 + piece_type * 64 + sq`
//!   (`0` = White, `1` = Black; `P=0, N=1, B=2, R=3, Q=4, K=5`; `A1=0..H8=63`).
//! - Black perspective: flip piece color and mirror square vertically (`sq ^ 56`).
//!
//! Exact integer SCReLU forward formula (side-to-move centipawns):
//! - `c = clamp(acc, 0, qa)`
//! - `sum_i64 = sum_{j=0..hl-1} ((c_stm[j] * w_stm[j]) as i64 * c_stm[j] as i64)`
//!   `+ ((c_ntm[j] * w_ntm[j]) as i64 * c_ntm[j] as i64)`
//! - `eval_cp = ((sum_i64 / qa) + out_bias) * scale / (qa * qb)` (truncating
//!   toward zero, computed with `i128` for the final multiply/divide to prevent
//!   overflow for any valid `u32`/`i32` header values), clamped strictly inside
//!   `(-SCORE_MATE_IN_MAX, SCORE_MATE_IN_MAX)`.
//!
//! Runtime-dispatched AVX2 kernels are isolated strictly inside `unsafe` blocks
//! guarded by `is_x86_feature_detected!("avx2")` and validated invariants. A
//! safe scalar fallback guarantees bit-identical output on all architectures.

use std::path::Path;

use crate::position::Position;
use crate::types::{Color, Move, Piece, SCORE_MATE_IN_MAX, Square};

/// Magic bytes at offset 0 of every `.mfnn` file.
pub const MFNN_MAGIC: [u8; 4] = *b"MFNN";
/// Supported `.mfnn` binary format versions.
pub const MFNN_VERSION: u32 = 1;
/// Supported `.mfnn` v2 binary format version (king-bucketed + PSQT + out buckets).
pub const MFNN_V2_VERSION: u32 = 2;
/// Header size in bytes (v1): `magic(4) + version(4) + hl(4) + qa(4) + qb(4) + scale(4)`.
pub const MFNN_HEADER_BYTES: usize = 24;
/// Header size in bytes (v2): `magic(4) + version(4) + hl(4) + kb(4) + ob(4) + qa(4) + qb(4) + scale(4)`.
pub const MFNN_V2_HEADER_BYTES: usize = 32;
/// Fixed header + `out_bias(i32)` overhead bytes (`24 + 4`).
pub const MFNN_FIXED_BYTES: usize = 28;
/// Payload bytes per hidden unit (v1): `768*2 (ft_w) + 2 (ft_b) + 2*2 (out_w)`.
pub const MFNN_BYTES_PER_HL: usize = 1542;

/// Number of input features per perspective (`2 colors * 6 piece types * 64 squares`).
pub const NUM_FEATURES: usize = 768;
/// Maximum king buckets supported by v2 networks.
pub const KING_BUCKETS_V2: usize = 4;
/// Maximum material output buckets supported by v2 networks.
pub const MAX_OUT_BUCKETS: usize = 8;
/// Fixed-point denominator for v2 PSQT skip weights (`0.125 cp` precision).
pub const PSQT_Q: i32 = 8;
/// Maximum supported hidden layer width per perspective (multiple of 16).
pub const MAX_HL: usize = 512;
/// Number of `i16` lanes in one 256-bit AVX2 register.
const SIMD_WIDTH: usize = 16;

/// 32-byte-aligned block of 16 `i16` weights (`size == align == 32`).
///
/// Storing `ft_weight` as `Box<[Align32Block]>` guarantees 32-byte alignment
/// for every feature row (since `hl % 16 == 0`) with zero unsafe allocation.
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Align32Block([i16; SIMD_WIDTH]);

impl Align32Block {
    const ZERO: Self = Self([0i16; SIMD_WIDTH]);
}

/// 32-byte-aligned output-layer weight pair for one material bucket.
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct OutBucketWeights([[i16; MAX_HL]; 2]);

impl OutBucketWeights {
    const ZERO: Self = Self([[0i16; MAX_HL]; 2]);
}

const _: () =
    assert!(std::mem::size_of::<Align32Block>() == SIMD_WIDTH * std::mem::size_of::<i16>());
const _: () = assert!(std::mem::align_of::<Align32Block>() == 32);
const _: () = assert!(std::mem::align_of::<OutBucketWeights>() == 32);

/// Computes the king bucket (`0..4`) and horizontal mirror mask (`0` or `7`)
/// from a perspective-relative king square.
#[inline(always)]
pub const fn king_bucket_and_mirror(king_sq_persp: u8) -> (usize, u8) {
    let rank = king_sq_persp >> 3;
    let file = king_sq_persp & 7;
    let mirror = if file >= 4 { 7 } else { 0 };
    let mf = file ^ mirror;
    let bucket = if rank == 0 {
        if mf <= 1 { 0 } else { 1 }
    } else if rank <= 2 {
        2
    } else {
        3
    };
    (bucket, mirror)
}

/// Maps total piece count to a material output bucket in `0..out_buckets`.
#[inline(always)]
pub const fn output_bucket(piece_count: usize, out_buckets: usize) -> usize {
    if out_buckets <= 1 {
        return 0;
    }
    let b = piece_count.saturating_sub(2) / 4;
    if b >= out_buckets { out_buckets - 1 } else { b }
}

/// Computes the base feature index in `0..768` for a piece viewed from `perspective`.
#[inline(always)]
pub const fn feature_index(
    perspective: Color,
    piece_color: Color,
    piece: Piece,
    sq: Square,
) -> usize {
    let (color_rel, sq_rel) = match perspective {
        Color::White => (piece_color.index(), sq.index()),
        Color::Black => (piece_color.index() ^ 1, sq.index() ^ 56),
    };
    color_rel * 384 + piece.index() * 64 + sq_rel
}

/// Computes the v2 king-bucketed, horizontally-mirrored feature index.
#[inline(always)]
pub const fn feature_index_v2(
    perspective: Color,
    piece_color: Color,
    piece: Piece,
    sq: Square,
    k_bucket: usize,
    mirror: u8,
) -> usize {
    let (color_rel, sq_rel) = match perspective {
        Color::White => (piece_color.index(), (sq.index() ^ (mirror as usize))),
        Color::Black => (
            piece_color.index() ^ 1,
            ((sq.index() ^ 56) ^ (mirror as usize)),
        ),
    };
    k_bucket * NUM_FEATURES + color_rel * 384 + piece.index() * 64 + sq_rel
}

/// Quantized SCReLU NNUE network (supports both `.mfnn` v1 and king-bucketed v2).
#[repr(C, align(32))]
#[derive(Clone, Debug)]
pub struct Network {
    ft_bias: [i16; MAX_HL],
    /// `[bucket]` -> `[[stm; MAX_HL], [ntm; MAX_HL]]`.
    out_weight: Box<[OutBucketWeights]>,
    /// Row-major `[king_buckets * NUM_FEATURES][hl]` stored as 32-byte-aligned blocks.
    ft_weight: Box<[Align32Block]>,
    /// Optional v2 PSQT skip table `[NUM_FEATURES][out_buckets]` (empty for v1).
    psqt_weight: Box<[[i16; MAX_OUT_BUCKETS]]>,
    version: u32,
    hl: usize,
    king_buckets: usize,
    out_buckets: usize,
    qa: u32,
    qb: u32,
    scale: u32,
    out_bias: [i32; MAX_OUT_BUCKETS],
    has_avx2: bool,
}

impl Network {
    /// Loads and validates a `.mfnn` v1 network file from disk.
    pub fn load_file(path: &Path) -> Result<Network, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read NNUE file '{}': {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Parses and strictly validates a `.mfnn` v1 binary payload.
    pub fn from_bytes(bytes: &[u8]) -> Result<Network, String> {
        if bytes.len() < MFNN_FIXED_BYTES {
            return Err(format!(
                "NNUE file too small: {} bytes (minimum {MFNN_FIXED_BYTES})",
                bytes.len()
            ));
        }

        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };

        if bytes[0..4] != MFNN_MAGIC {
            return Err(format!(
                "invalid NNUE magic: {:?} (expected {:?})",
                &bytes[0..4],
                MFNN_MAGIC
            ));
        }

        let version = read_u32(4);
        if version == MFNN_V2_VERSION {
            return Self::from_bytes_v2(bytes);
        }
        if version != MFNN_VERSION {
            return Err(format!(
                "unsupported NNUE version: {version} (expected {MFNN_VERSION} or {MFNN_V2_VERSION})"
            ));
        }

        let hl_u32 = read_u32(8);
        if hl_u32 < SIMD_WIDTH as u32
            || hl_u32 > MAX_HL as u32
            || !(hl_u32 as usize).is_multiple_of(SIMD_WIDTH)
        {
            return Err(format!(
                "invalid NNUE hidden width hl={hl_u32} (must be multiple of {SIMD_WIDTH} in {SIMD_WIDTH}..={MAX_HL})"
            ));
        }
        let hl = hl_u32 as usize;

        let qa = read_u32(12);
        let qb = read_u32(16);
        let scale = read_u32(20);

        if qa == 0 || qa > i16::MAX as u32 {
            return Err(format!(
                "invalid NNUE qa={qa} (must be in 1..={})",
                i16::MAX
            ));
        }
        if qb == 0 {
            return Err("invalid NNUE qb=0 (must be >= 1)".to_string());
        }
        if scale == 0 {
            return Err("invalid NNUE scale=0 (must be >= 1)".to_string());
        }
        if (qa as i64).checked_mul(qb as i64).is_none() {
            return Err(format!("NNUE qa*qb overflows i64: qa={qa}, qb={qb}"));
        }

        // Exact bound matching train_nnue.py so `clamp(acc, 0, qa) * out_w` fits in `i16`.
        let out_w_limit = 127i32.min((i16::MAX as i32) / (qa as i32));
        if out_w_limit < 1 {
            return Err(format!("NNUE qa={qa} leaves no room for out_weight in i16"));
        }

        let expected_len = hl
            .checked_mul(MFNN_BYTES_PER_HL)
            .and_then(|n| n.checked_add(MFNN_FIXED_BYTES))
            .ok_or_else(|| "NNUE expected byte size overflows usize".to_string())?;
        if bytes.len() != expected_len {
            return Err(format!(
                "NNUE byte length mismatch: got {}, expected {expected_len} for hl={hl}",
                bytes.len()
            ));
        }

        let mut off = MFNN_HEADER_BYTES;
        let blocks_per_row = hl / SIMD_WIDTH;
        let mut ft_weight = vec![Align32Block::ZERO; NUM_FEATURES * blocks_per_row];
        for block in &mut ft_weight {
            for lane in &mut block.0 {
                *lane = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
                off += 2;
            }
        }

        let mut ft_bias = [0i16; MAX_HL];
        for slot in &mut ft_bias[..hl] {
            *slot = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
            off += 2;
        }

        let mut out_weight = vec![OutBucketWeights::ZERO; 1];
        for (half, side_buf) in out_weight[0].0.iter_mut().enumerate() {
            for (j, slot) in side_buf[..hl].iter_mut().enumerate() {
                let w = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
                off += 2;
                let w_i32 = w as i32;
                if w_i32.abs() > out_w_limit {
                    let side = if half == 0 { "stm" } else { "ntm" };
                    return Err(format!(
                        "NNUE out_weight[{side}][{j}]={w} exceeds |w| <= {out_w_limit} for qa={qa}"
                    ));
                }
                *slot = w;
            }
        }

        let mut out_bias = [0i32; MAX_OUT_BUCKETS];
        out_bias[0] =
            i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        debug_assert_eq!(off + 4, expected_len);

        Ok(Self {
            ft_bias,
            out_weight: out_weight.into_boxed_slice(),
            ft_weight: ft_weight.into_boxed_slice(),
            psqt_weight: Box::new([]),
            version: MFNN_VERSION,
            hl,
            king_buckets: 1,
            out_buckets: 1,
            qa,
            qb,
            scale,
            out_bias,
            has_avx2: detect_avx2(),
        })
    }

    fn from_bytes_v2(bytes: &[u8]) -> Result<Network, String> {
        if bytes.len() < MFNN_V2_HEADER_BYTES {
            return Err(format!(
                "NNUE v2 file too small: {} bytes (minimum {MFNN_V2_HEADER_BYTES})",
                bytes.len()
            ));
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let hl_u32 = read_u32(8);
        let kb_u32 = read_u32(12);
        let ob_u32 = read_u32(16);
        let qa = read_u32(20);
        let qb = read_u32(24);
        let scale = read_u32(28);

        if hl_u32 < SIMD_WIDTH as u32
            || hl_u32 > MAX_HL as u32
            || !(hl_u32 as usize).is_multiple_of(SIMD_WIDTH)
        {
            return Err(format!("invalid NNUE v2 hl={hl_u32}"));
        }
        if kb_u32 != KING_BUCKETS_V2 as u32 {
            return Err(format!(
                "invalid NNUE v2 king_buckets={kb_u32} (expected {KING_BUCKETS_V2})"
            ));
        }
        if ob_u32 == 0 || ob_u32 > MAX_OUT_BUCKETS as u32 {
            return Err(format!(
                "invalid NNUE v2 out_buckets={ob_u32} (must be 1..={MAX_OUT_BUCKETS})"
            ));
        }
        if qa == 0 || qa > i16::MAX as u32 || qb == 0 || scale == 0 {
            return Err(format!(
                "invalid NNUE v2 quant params: qa={qa} qb={qb} scale={scale}"
            ));
        }
        if (qa as i64).checked_mul(qb as i64).is_none() {
            return Err(format!("NNUE v2 qa*qb overflows i64: qa={qa}, qb={qb}"));
        }
        let out_w_limit = 127i32.min((i16::MAX as i32) / (qa as i32));
        if out_w_limit < 1 {
            return Err(format!(
                "NNUE v2 qa={qa} leaves no room for out_weight in i16"
            ));
        }

        let hl = hl_u32 as usize;
        let kb = kb_u32 as usize;
        let ob = ob_u32 as usize;
        let ft_bytes = kb
            .checked_mul(NUM_FEATURES)
            .and_then(|n| n.checked_mul(hl))
            .and_then(|n| n.checked_mul(2));
        let expected_len = MFNN_V2_HEADER_BYTES
            .checked_add(ft_bytes.ok_or_else(|| "NNUE v2 ft size overflow".to_string())?)
            .and_then(|n| n.checked_add(hl * 2))
            .and_then(|n| n.checked_add(ob * 2 * hl * 2))
            .and_then(|n| n.checked_add(ob * 4))
            .and_then(|n| n.checked_add(NUM_FEATURES * ob * 2))
            .ok_or_else(|| "NNUE v2 expected byte size overflow".to_string())?;
        if bytes.len() != expected_len {
            return Err(format!(
                "NNUE v2 byte length mismatch: got {}, expected {expected_len}",
                bytes.len()
            ));
        }

        let mut off = MFNN_V2_HEADER_BYTES;
        let blocks_per_row = hl / SIMD_WIDTH;
        let mut ft_weight = vec![Align32Block::ZERO; kb * NUM_FEATURES * blocks_per_row];
        for block in &mut ft_weight {
            for lane in &mut block.0 {
                *lane = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
                off += 2;
            }
        }
        let mut ft_bias = [0i16; MAX_HL];
        for slot in &mut ft_bias[..hl] {
            *slot = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
            off += 2;
        }
        let mut out_weight = vec![OutBucketWeights::ZERO; ob];
        for (b, bucket) in out_weight.iter_mut().enumerate() {
            for (half, side_buf) in bucket.0.iter_mut().enumerate() {
                for (j, slot) in side_buf[..hl].iter_mut().enumerate() {
                    let w = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    off += 2;
                    if (w as i32).abs() > out_w_limit {
                        return Err(format!(
                            "NNUE v2 out_weight[{b}][{half}][{j}]={w} exceeds |w| <= {out_w_limit}"
                        ));
                    }
                    *slot = w;
                }
            }
        }
        let mut out_bias = [0i32; MAX_OUT_BUCKETS];
        for slot in &mut out_bias[..ob] {
            *slot =
                i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            off += 4;
        }
        let mut psqt_weight = vec![[0i16; MAX_OUT_BUCKETS]; NUM_FEATURES];
        for row in &mut psqt_weight {
            for slot in &mut row[..ob] {
                *slot = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
                off += 2;
            }
        }
        debug_assert_eq!(off, expected_len);

        Ok(Self {
            ft_bias,
            out_weight: out_weight.into_boxed_slice(),
            ft_weight: ft_weight.into_boxed_slice(),
            psqt_weight: psqt_weight.into_boxed_slice(),
            version: MFNN_V2_VERSION,
            hl,
            king_buckets: kb,
            out_buckets: ob,
            qa,
            qb,
            scale,
            out_bias,
            has_avx2: detect_avx2(),
        })
    }

    #[inline(always)]
    pub fn version(&self) -> u32 {
        self.version
    }

    #[inline(always)]
    pub fn is_v2(&self) -> bool {
        self.version == MFNN_V2_VERSION
    }

    #[inline(always)]
    pub fn king_buckets(&self) -> usize {
        self.king_buckets
    }

    #[inline(always)]
    pub fn out_buckets(&self) -> usize {
        self.out_buckets
    }

    #[inline(always)]
    pub fn hl(&self) -> usize {
        self.hl
    }

    #[inline(always)]
    pub fn qa(&self) -> u32 {
        self.qa
    }

    #[inline(always)]
    pub fn qb(&self) -> u32 {
        self.qb
    }

    #[inline(always)]
    pub fn scale(&self) -> u32 {
        self.scale
    }

    #[inline(always)]
    pub fn out_bias(&self) -> i32 {
        self.out_bias[0]
    }

    /// Returns `true` if AVX2 SIMD kernels are enabled on this CPU/build.
    #[inline(always)]
    pub fn has_avx2(&self) -> bool {
        use_avx2(self)
    }

    #[inline(always)]
    fn ft_row_blocks(&self, feature: usize) -> &[Align32Block] {
        let blocks_per_row = self.hl / SIMD_WIDTH;
        let start = feature * blocks_per_row;
        &self.ft_weight[start..start + blocks_per_row]
    }

    #[inline(always)]
    fn ft_row_ptr(&self, feature: usize) -> *const i16 {
        // Derive pointer from the full row sub-slice so provenance covers all `hl` `i16`s
        // (sound under Stacked Borrows / Tree Borrows, unlike indexing a single block).
        self.ft_row_blocks(feature).as_ptr() as *const i16
    }
}

/// Dual-perspective feature transformer accumulator (zero heap allocation, L1-friendly).
///
/// `vals[0]` holds the White perspective and `vals[1]` holds the Black perspective.
/// Only `vals[p][..net.hl()]` are maintained and read; both rows are 32-byte aligned
/// because `MAX_HL * size_of::<i16>() == 1024` is a multiple of 32.
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Accumulator {
    pub vals: [[i16; MAX_HL]; 2],
    pub psqt: [[i32; MAX_OUT_BUCKETS]; 2],
    pub k_bucket: [u8; 2],
    pub mirror: [u8; 2],
}

impl Default for Accumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl Accumulator {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            vals: [[0i16; MAX_HL]; 2],
            psqt: [[0i32; MAX_OUT_BUCKETS]; 2],
            k_bucket: [0u8; 2],
            mirror: [0u8; 2],
        }
    }

    #[inline(always)]
    pub fn as_slice(&self, perspective: Color, hl: usize) -> &[i16] {
        &self.vals[perspective.index()][..hl]
    }

    #[inline(always)]
    pub fn evaluate_psqt_sum(&self, stm: Color, out_bucket: usize) -> i32 {
        let (stm_idx, ntm_idx) = match stm {
            Color::White => (0, 1),
            Color::Black => (1, 0),
        };
        self.psqt[stm_idx][out_bucket] - self.psqt[ntm_idx][out_bucket]
    }

    #[inline(always)]
    fn refresh_single_perspective(&mut self, net: &Network, pos: &Position, persp: Color) {
        let p_idx = persp.index();
        let hl = net.hl;
        let (kb, mir) = if net.is_v2() {
            let ksq = pos.king_square(persp);
            let ksq_p = match persp {
                Color::White => ksq.0,
                Color::Black => ksq.0 ^ 56,
            };
            king_bucket_and_mirror(ksq_p)
        } else {
            (0, 0)
        };
        self.k_bucket[p_idx] = kb as u8;
        self.mirror[p_idx] = mir;

        let has_psqt = !net.psqt_weight.is_empty();
        if has_psqt {
            self.psqt[p_idx] = [0i32; MAX_OUT_BUCKETS];
        }

        let mut feats = [0usize; 32];
        let mut n = 0usize;
        let mut initialized = false;
        let ob = net.out_buckets;

        for color in [Color::White, Color::Black] {
            for piece in Piece::ALL {
                let mut bb = pos.pieces(color, piece);
                while bb != 0 {
                    let sq = Square(bb.trailing_zeros() as u8);
                    bb &= bb - 1;
                    if has_psqt {
                        let base_f = feature_index(persp, color, piece, sq);
                        let row = &net.psqt_weight[base_f];
                        for b in 0..ob {
                            self.psqt[p_idx][b] += row[b] as i32;
                        }
                        feats[n] = feature_index_v2(persp, color, piece, sq, kb, mir);
                    } else {
                        feats[n] = feature_index(persp, color, piece, sq);
                    }
                    n += 1;
                    if n == 32 {
                        if !initialized {
                            refresh_perspective(net, &mut self.vals[p_idx][..hl], &feats[..n]);
                            initialized = true;
                        } else {
                            apply_delta_perspective(
                                net,
                                &mut self.vals[p_idx][..hl],
                                &feats[..n],
                                &[],
                            );
                        }
                        n = 0;
                    }
                }
            }
        }

        if !initialized {
            refresh_perspective(net, &mut self.vals[p_idx][..hl], &feats[..n]);
        } else if n > 0 {
            apply_delta_perspective(net, &mut self.vals[p_idx][..hl], &feats[..n], &[]);
        }
    }

    /// Recomputes both perspective accumulators from scratch for `pos`.
    pub fn refresh(&mut self, net: &Network, pos: &Position) {
        self.refresh_single_perspective(net, pos, Color::White);
        self.refresh_single_perspective(net, pos, Color::Black);
    }

    /// Incrementally applies arbitrary feature additions and removals in place.
    ///
    /// Panics if any feature index is `>= net.king_buckets * NUM_FEATURES`.
    pub fn apply_delta(
        &mut self,
        net: &Network,
        adds_w: &[usize],
        rems_w: &[usize],
        adds_b: &[usize],
        rems_b: &[usize],
    ) {
        let max_feat = net.king_buckets * NUM_FEATURES;
        for &f in adds_w.iter().chain(rems_w).chain(adds_b).chain(rems_b) {
            assert!(f < max_feat, "NNUE feature index out of bounds: {f}");
        }
        let hl = net.hl;
        apply_delta_perspective(net, &mut self.vals[0][..hl], adds_w, rems_w);
        apply_delta_perspective(net, &mut self.vals[1][..hl], adds_b, rems_b);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn update_side_incremental(
        &mut self,
        net: &Network,
        parent: &Accumulator,
        persp: Color,
        mv: Move,
        us: Color,
        moved: Piece,
        captured: Option<Piece>,
    ) {
        let p_idx = persp.index();
        let hl = net.hl;
        let from = mv.from();
        let to = mv.to();
        let them = us.flip();
        let kb = parent.k_bucket[p_idx] as usize;
        let mir = parent.mirror[p_idx];
        self.k_bucket[p_idx] = kb as u8;
        self.mirror[p_idx] = mir;
        let has_psqt = !net.psqt_weight.is_empty();
        let ob = net.out_buckets;
        let psqt_add_sub = |dst: &mut [i32; MAX_OUT_BUCKETS],
                            src: &[i32; MAX_OUT_BUCKETS],
                            adds: &[usize],
                            rems: &[usize]| {
            *dst = *src;
            for &f in adds {
                let row = &net.psqt_weight[f];
                for b in 0..ob {
                    dst[b] += row[b] as i32;
                }
            }
            for &f in rems {
                let row = &net.psqt_weight[f];
                for b in 0..ob {
                    dst[b] -= row[b] as i32;
                }
            }
        };

        if mv.is_castle() {
            debug_assert_eq!(moved, Piece::King);
            let (r_from, r_to) = match (us, mv.flag()) {
                (Color::White, Move::FLAG_CASTLE_KING) => (Square(7), Square(5)),
                (Color::White, Move::FLAG_CASTLE_QUEEN) => (Square(0), Square(3)),
                (Color::Black, Move::FLAG_CASTLE_KING) => (Square(63), Square(61)),
                (Color::Black, Move::FLAG_CASTLE_QUEEN) => (Square(56), Square(59)),
                _ => unreachable!("invalid castling move flag"),
            };
            let a0 = feature_index_v2(persp, us, Piece::King, to, kb, mir);
            let a1 = feature_index_v2(persp, us, Piece::Rook, r_to, kb, mir);
            let r0 = feature_index_v2(persp, us, Piece::King, from, kb, mir);
            let r1 = feature_index_v2(persp, us, Piece::Rook, r_from, kb, mir);
            add2_sub2_from_parent(
                net,
                &mut self.vals[p_idx][..hl],
                &parent.vals[p_idx][..hl],
                a0,
                a1,
                r0,
                r1,
            );
            if has_psqt {
                psqt_add_sub(
                    &mut self.psqt[p_idx],
                    &parent.psqt[p_idx],
                    &[
                        feature_index(persp, us, Piece::King, to),
                        feature_index(persp, us, Piece::Rook, r_to),
                    ],
                    &[
                        feature_index(persp, us, Piece::King, from),
                        feature_index(persp, us, Piece::Rook, r_from),
                    ],
                );
            }
            return;
        }

        let placed = mv.promotion().unwrap_or(moved);
        if mv.is_ep() {
            let cap_sq = Square(to.0 ^ 8);
            let a0 = feature_index_v2(persp, us, Piece::Pawn, to, kb, mir);
            let r0 = feature_index_v2(persp, us, Piece::Pawn, from, kb, mir);
            let r1 = feature_index_v2(persp, them, Piece::Pawn, cap_sq, kb, mir);
            add1_sub2_from_parent(
                net,
                &mut self.vals[p_idx][..hl],
                &parent.vals[p_idx][..hl],
                a0,
                r0,
                r1,
            );
            if has_psqt {
                psqt_add_sub(
                    &mut self.psqt[p_idx],
                    &parent.psqt[p_idx],
                    &[feature_index(persp, us, Piece::Pawn, to)],
                    &[
                        feature_index(persp, us, Piece::Pawn, from),
                        feature_index(persp, them, Piece::Pawn, cap_sq),
                    ],
                );
            }
            return;
        }

        if mv.is_capture() {
            let cap_piece = captured.expect("capture move must supply captured piece");
            let a0 = feature_index_v2(persp, us, placed, to, kb, mir);
            let r0 = feature_index_v2(persp, us, moved, from, kb, mir);
            let r1 = feature_index_v2(persp, them, cap_piece, to, kb, mir);
            add1_sub2_from_parent(
                net,
                &mut self.vals[p_idx][..hl],
                &parent.vals[p_idx][..hl],
                a0,
                r0,
                r1,
            );
            if has_psqt {
                psqt_add_sub(
                    &mut self.psqt[p_idx],
                    &parent.psqt[p_idx],
                    &[feature_index(persp, us, placed, to)],
                    &[
                        feature_index(persp, us, moved, from),
                        feature_index(persp, them, cap_piece, to),
                    ],
                );
            }
            return;
        }

        let a0 = feature_index_v2(persp, us, placed, to, kb, mir);
        let r0 = feature_index_v2(persp, us, moved, from, kb, mir);
        add1_sub1_from_parent(
            net,
            &mut self.vals[p_idx][..hl],
            &parent.vals[p_idx][..hl],
            a0,
            r0,
        );
        if has_psqt {
            psqt_add_sub(
                &mut self.psqt[p_idx],
                &parent.psqt[p_idx],
                &[feature_index(persp, us, placed, to)],
                &[feature_index(persp, us, moved, from)],
            );
        }
    }

    /// Computes this accumulator from `parent` by applying `mv` in a single fused pass.
    /// For v2 networks, prefer [`Self::apply_move_from_parent_with_pos`] so king bucket
    /// transitions refresh the moving side's perspective cleanly.
    #[inline]
    pub fn apply_move_from_parent(
        &mut self,
        net: &Network,
        parent: &Accumulator,
        mv: Move,
        us: Color,
        moved: Piece,
        captured: Option<Piece>,
    ) {
        self.update_side_incremental(net, parent, Color::White, mv, us, moved, captured);
        self.update_side_incremental(net, parent, Color::Black, mv, us, moved, captured);
    }

    /// Computes this accumulator from `parent` using post-move `pos` when a v2 king
    /// move crosses a king-bucket boundary or the horizontal mirror line.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn apply_move_from_parent_with_pos(
        &mut self,
        net: &Network,
        parent: &Accumulator,
        pos_after: &Position,
        mv: Move,
        us: Color,
        moved: Piece,
        captured: Option<Piece>,
    ) {
        if net.is_v2() && moved == Piece::King {
            let p_idx = us.index();
            let to_persp = match us {
                Color::White => mv.to().0,
                Color::Black => mv.to().0 ^ 56,
            };
            let (new_kb, new_mir) = king_bucket_and_mirror(to_persp);
            if new_kb as u8 != parent.k_bucket[p_idx] || new_mir != parent.mirror[p_idx] {
                self.refresh_single_perspective(net, pos_after, us);
                self.update_side_incremental(net, parent, us.flip(), mv, us, moved, captured);
                return;
            }
        }
        self.update_side_incremental(net, parent, Color::White, mv, us, moved, captured);
        self.update_side_incremental(net, parent, Color::Black, mv, us, moved, captured);
    }

    /// Evaluates the accumulator from `stm`'s perspective in centipawns (bucket 0).
    #[inline]
    pub fn evaluate(&self, net: &Network, stm: Color) -> i32 {
        self.evaluate_with_count(net, stm, 32)
    }

    /// Evaluates the accumulator from `stm`'s perspective using `piece_count`
    /// to select the material output bucket (v2) and include PSQT skip terms.
    #[inline]
    pub fn evaluate_with_count(&self, net: &Network, stm: Color, piece_count: usize) -> i32 {
        let hl = net.hl;
        let ob = output_bucket(piece_count, net.out_buckets);
        let (stm_idx, ntm_idx) = match stm {
            Color::White => (0, 1),
            Color::Black => (1, 0),
        };
        let acc_stm = &self.vals[stm_idx][..hl];
        let acc_ntm = &self.vals[ntm_idx][..hl];
        let ow = &net.out_weight[ob].0;
        let sum_i64 = if use_avx2(net) {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                unsafe {
                    screlu_dot_avx2(
                        acc_stm,
                        acc_ntm,
                        &ow[0][..hl],
                        &ow[1][..hl],
                        hl,
                        net.qa as i32,
                    )
                }
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            {
                unreachable!()
            }
        } else {
            screlu_dot_scalar(
                acc_stm,
                acc_ntm,
                &ow[0][..hl],
                &ow[1][..hl],
                hl,
                net.qa as i32,
            )
        };

        let nn_cp = finalize_score(sum_i64, net.out_bias[ob], net.qa, net.qb, net.scale);
        if net.psqt_weight.is_empty() {
            nn_cp
        } else {
            let psqt_sum = self.psqt[stm_idx][ob] - self.psqt[ntm_idx][ob];
            let psqt_cp = psqt_sum / (2 * PSQT_Q);
            let limit = SCORE_MATE_IN_MAX - 1;
            (nn_cp + psqt_cp).clamp(-limit, limit)
        }
    }
}

/// Convenience full refresh + evaluation for `pos` (side-to-move centipawns).
#[inline]
pub fn evaluate_position(net: &Network, pos: &Position) -> i32 {
    let mut acc = Accumulator::new();
    acc.refresh(net, pos);
    acc.evaluate_with_count(
        net,
        pos.side_to_move(),
        pos.all_occupancy().count_ones() as usize,
    )
}

#[inline(always)]
fn finalize_score(sum_i64: i64, out_bias: i32, qa: u32, qb: u32, scale: u32) -> i32 {
    let qa_i64 = qa as i64;
    let qb_i64 = qb as i64;
    let num_i128 = ((sum_i64 / qa_i64) + out_bias as i64) as i128 * (scale as i128);
    let denom_i128 = (qa_i64 * qb_i64) as i128;
    let raw = num_i128 / denom_i128;
    let limit = (SCORE_MATE_IN_MAX - 1) as i128;
    raw.clamp(-limit, limit) as i32
}

#[inline(always)]
fn detect_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline(always)]
fn use_avx2(net: &Network) -> bool {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx2"
    ))]
    {
        let _ = net;
        true
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "avx2")
    ))]
    {
        net.has_avx2
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = net;
        false
    }
}

#[inline]
fn refresh_perspective(net: &Network, dst: &mut [i16], active: &[usize]) {
    let hl = net.hl;
    if use_avx2(net) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            unsafe { refresh_perspective_avx2(net, dst, active, hl) };
            return;
        }
    }
    refresh_perspective_scalar(net, dst, active, hl);
}

#[inline]
fn apply_delta_perspective(net: &Network, dst: &mut [i16], adds: &[usize], rems: &[usize]) {
    if adds.is_empty() && rems.is_empty() {
        return;
    }
    let hl = net.hl;
    if use_avx2(net) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            unsafe { apply_delta_perspective_avx2(net, dst, adds, rems, hl) };
            return;
        }
    }
    apply_delta_perspective_scalar(net, dst, adds, rems, hl);
}

#[inline]
fn add1_sub1_from_parent(net: &Network, dst: &mut [i16], src: &[i16], a0: usize, r0: usize) {
    let hl = net.hl;
    if use_avx2(net) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            unsafe { add1_sub1_avx2(dst, src, net.ft_row_ptr(a0), net.ft_row_ptr(r0), hl) };
            return;
        }
    }
    add1_sub1_scalar(dst, src, net.ft_row_blocks(a0), net.ft_row_blocks(r0), hl);
}

#[inline]
fn add1_sub2_from_parent(
    net: &Network,
    dst: &mut [i16],
    src: &[i16],
    a0: usize,
    r0: usize,
    r1: usize,
) {
    let hl = net.hl;
    if use_avx2(net) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            unsafe {
                add1_sub2_avx2(
                    dst,
                    src,
                    net.ft_row_ptr(a0),
                    net.ft_row_ptr(r0),
                    net.ft_row_ptr(r1),
                    hl,
                )
            };
            return;
        }
    }
    add1_sub2_scalar(
        dst,
        src,
        net.ft_row_blocks(a0),
        net.ft_row_blocks(r0),
        net.ft_row_blocks(r1),
        hl,
    );
}

#[inline]
fn add2_sub2_from_parent(
    net: &Network,
    dst: &mut [i16],
    src: &[i16],
    a0: usize,
    a1: usize,
    r0: usize,
    r1: usize,
) {
    let hl = net.hl;
    if use_avx2(net) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            unsafe {
                add2_sub2_avx2(
                    dst,
                    src,
                    net.ft_row_ptr(a0),
                    net.ft_row_ptr(a1),
                    net.ft_row_ptr(r0),
                    net.ft_row_ptr(r1),
                    hl,
                )
            };
            return;
        }
    }
    add2_sub2_scalar(
        dst,
        src,
        net.ft_row_blocks(a0),
        net.ft_row_blocks(a1),
        net.ft_row_blocks(r0),
        net.ft_row_blocks(r1),
        hl,
    );
}

// ---------------------------------------------------------------------------
// Scalar reference kernels (two's-complement wrapping `i16` matches AVX2)
// ---------------------------------------------------------------------------

fn refresh_perspective_scalar(net: &Network, dst: &mut [i16], active: &[usize], hl: usize) {
    dst[..hl].copy_from_slice(&net.ft_bias[..hl]);
    for &f in active {
        let row = net.ft_row_blocks(f);
        for (b, blk) in row.iter().enumerate() {
            let d = &mut dst[b * SIMD_WIDTH..(b + 1) * SIMD_WIDTH];
            for lane in 0..SIMD_WIDTH {
                d[lane] = d[lane].wrapping_add(blk.0[lane]);
            }
        }
    }
}

fn apply_delta_perspective_scalar(
    net: &Network,
    dst: &mut [i16],
    adds: &[usize],
    rems: &[usize],
    hl: usize,
) {
    debug_assert!(dst.len() >= hl);
    for &f in adds {
        let row = net.ft_row_blocks(f);
        for (b, blk) in row.iter().enumerate() {
            let d = &mut dst[b * SIMD_WIDTH..(b + 1) * SIMD_WIDTH];
            for lane in 0..SIMD_WIDTH {
                d[lane] = d[lane].wrapping_add(blk.0[lane]);
            }
        }
    }
    for &f in rems {
        let row = net.ft_row_blocks(f);
        for (b, blk) in row.iter().enumerate() {
            let d = &mut dst[b * SIMD_WIDTH..(b + 1) * SIMD_WIDTH];
            for lane in 0..SIMD_WIDTH {
                d[lane] = d[lane].wrapping_sub(blk.0[lane]);
            }
        }
    }
}

#[inline]
fn add1_sub1_scalar(
    dst: &mut [i16],
    src: &[i16],
    a0: &[Align32Block],
    r0: &[Align32Block],
    hl: usize,
) {
    debug_assert_eq!(a0.len() * SIMD_WIDTH, hl);
    debug_assert_eq!(r0.len() * SIMD_WIDTH, hl);
    for b in 0..a0.len() {
        let base = b * SIMD_WIDTH;
        let d = &mut dst[base..base + SIMD_WIDTH];
        let s = &src[base..base + SIMD_WIDTH];
        for lane in 0..SIMD_WIDTH {
            d[lane] = s[lane]
                .wrapping_add(a0[b].0[lane])
                .wrapping_sub(r0[b].0[lane]);
        }
    }
}

#[inline]
fn add1_sub2_scalar(
    dst: &mut [i16],
    src: &[i16],
    a0: &[Align32Block],
    r0: &[Align32Block],
    r1: &[Align32Block],
    hl: usize,
) {
    debug_assert_eq!(a0.len() * SIMD_WIDTH, hl);
    debug_assert_eq!(r0.len() * SIMD_WIDTH, hl);
    debug_assert_eq!(r1.len() * SIMD_WIDTH, hl);
    for b in 0..a0.len() {
        let base = b * SIMD_WIDTH;
        let d = &mut dst[base..base + SIMD_WIDTH];
        let s = &src[base..base + SIMD_WIDTH];
        for lane in 0..SIMD_WIDTH {
            d[lane] = s[lane]
                .wrapping_add(a0[b].0[lane])
                .wrapping_sub(r0[b].0[lane])
                .wrapping_sub(r1[b].0[lane]);
        }
    }
}

#[inline]
fn add2_sub2_scalar(
    dst: &mut [i16],
    src: &[i16],
    a0: &[Align32Block],
    a1: &[Align32Block],
    r0: &[Align32Block],
    r1: &[Align32Block],
    hl: usize,
) {
    debug_assert_eq!(a0.len() * SIMD_WIDTH, hl);
    debug_assert_eq!(a1.len() * SIMD_WIDTH, hl);
    debug_assert_eq!(r0.len() * SIMD_WIDTH, hl);
    debug_assert_eq!(r1.len() * SIMD_WIDTH, hl);
    for b in 0..a0.len() {
        let base = b * SIMD_WIDTH;
        let d = &mut dst[base..base + SIMD_WIDTH];
        let s = &src[base..base + SIMD_WIDTH];
        for lane in 0..SIMD_WIDTH {
            d[lane] = s[lane]
                .wrapping_add(a0[b].0[lane])
                .wrapping_add(a1[b].0[lane])
                .wrapping_sub(r0[b].0[lane])
                .wrapping_sub(r1[b].0[lane]);
        }
    }
}

fn screlu_dot_scalar(
    acc_stm: &[i16],
    acc_ntm: &[i16],
    out_w_stm: &[i16],
    out_w_ntm: &[i16],
    hl: usize,
    qa: i32,
) -> i64 {
    let mut sum_i64 = 0i64;
    for j in 0..hl {
        let c_s = (acc_stm[j] as i32).clamp(0, qa);
        let cw_s = c_s * out_w_stm[j] as i32;
        sum_i64 += (cw_s as i64) * (c_s as i64);

        let c_n = (acc_ntm[j] as i32).clamp(0, qa);
        let cw_n = c_n * out_w_ntm[j] as i32;
        sum_i64 += (cw_n as i64) * (c_n as i64);
    }
    sum_i64
}

// ---------------------------------------------------------------------------
// AVX2 kernels (isolated `unsafe`, 32-byte aligned loads/stores)
// ---------------------------------------------------------------------------

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn refresh_perspective_avx2(net: &Network, dst: &mut [i16], active: &[usize], hl: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    debug_assert!(hl.is_multiple_of(SIMD_WIDTH) && hl <= MAX_HL);
    debug_assert_eq!(dst.as_ptr() as usize % 32, 0);
    debug_assert_eq!(net.ft_bias.as_ptr() as usize % 32, 0);

    let mut off = 0usize;
    // Tile 8 YMM registers (128 `i16` = 256 bytes) at a time to avoid register spills.
    while off + 128 <= hl {
        unsafe {
            let bias_ptr = net.ft_bias.as_ptr().add(off);
            let mut v0 = _mm256_load_si256(bias_ptr as *const __m256i);
            let mut v1 = _mm256_load_si256(bias_ptr.add(16) as *const __m256i);
            let mut v2 = _mm256_load_si256(bias_ptr.add(32) as *const __m256i);
            let mut v3 = _mm256_load_si256(bias_ptr.add(48) as *const __m256i);
            let mut v4 = _mm256_load_si256(bias_ptr.add(64) as *const __m256i);
            let mut v5 = _mm256_load_si256(bias_ptr.add(80) as *const __m256i);
            let mut v6 = _mm256_load_si256(bias_ptr.add(96) as *const __m256i);
            let mut v7 = _mm256_load_si256(bias_ptr.add(112) as *const __m256i);

            for &f in active {
                let row = net.ft_row_ptr(f).add(off);
                v0 = _mm256_add_epi16(v0, _mm256_load_si256(row as *const __m256i));
                v1 = _mm256_add_epi16(v1, _mm256_load_si256(row.add(16) as *const __m256i));
                v2 = _mm256_add_epi16(v2, _mm256_load_si256(row.add(32) as *const __m256i));
                v3 = _mm256_add_epi16(v3, _mm256_load_si256(row.add(48) as *const __m256i));
                v4 = _mm256_add_epi16(v4, _mm256_load_si256(row.add(64) as *const __m256i));
                v5 = _mm256_add_epi16(v5, _mm256_load_si256(row.add(80) as *const __m256i));
                v6 = _mm256_add_epi16(v6, _mm256_load_si256(row.add(96) as *const __m256i));
                v7 = _mm256_add_epi16(v7, _mm256_load_si256(row.add(112) as *const __m256i));
            }

            let out = dst.as_mut_ptr().add(off);
            _mm256_store_si256(out as *mut __m256i, v0);
            _mm256_store_si256(out.add(16) as *mut __m256i, v1);
            _mm256_store_si256(out.add(32) as *mut __m256i, v2);
            _mm256_store_si256(out.add(48) as *mut __m256i, v3);
            _mm256_store_si256(out.add(64) as *mut __m256i, v4);
            _mm256_store_si256(out.add(80) as *mut __m256i, v5);
            _mm256_store_si256(out.add(96) as *mut __m256i, v6);
            _mm256_store_si256(out.add(112) as *mut __m256i, v7);
        }
        off += 128;
    }

    while off < hl {
        unsafe {
            let mut v = _mm256_load_si256(net.ft_bias.as_ptr().add(off) as *const __m256i);
            for &f in active {
                let row = net.ft_row_ptr(f).add(off);
                v = _mm256_add_epi16(v, _mm256_load_si256(row as *const __m256i));
            }
            _mm256_store_si256(dst.as_mut_ptr().add(off) as *mut __m256i, v);
        }
        off += 16;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn apply_delta_perspective_avx2(
    net: &Network,
    dst: &mut [i16],
    adds: &[usize],
    rems: &[usize],
    hl: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    debug_assert!(hl.is_multiple_of(SIMD_WIDTH) && hl <= MAX_HL);
    debug_assert_eq!(dst.as_ptr() as usize % 32, 0);

    let mut off = 0usize;
    while off < hl {
        unsafe {
            let ptr = dst.as_mut_ptr().add(off);
            let mut v = _mm256_load_si256(ptr as *const __m256i);
            for &f in adds {
                v = _mm256_add_epi16(
                    v,
                    _mm256_load_si256(net.ft_row_ptr(f).add(off) as *const __m256i),
                );
            }
            for &f in rems {
                v = _mm256_sub_epi16(
                    v,
                    _mm256_load_si256(net.ft_row_ptr(f).add(off) as *const __m256i),
                );
            }
            _mm256_store_si256(ptr as *mut __m256i, v);
        }
        off += 16;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn add1_sub1_avx2(dst: &mut [i16], src: &[i16], a0: *const i16, r0: *const i16, hl: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    debug_assert!(hl.is_multiple_of(SIMD_WIDTH) && hl <= MAX_HL);
    debug_assert_eq!(dst.as_ptr() as usize % 32, 0);
    debug_assert_eq!(src.as_ptr() as usize % 32, 0);

    let mut off = 0usize;
    while off < hl {
        unsafe {
            let v = _mm256_load_si256(src.as_ptr().add(off) as *const __m256i);
            let va0 = _mm256_load_si256(a0.add(off) as *const __m256i);
            let vr0 = _mm256_load_si256(r0.add(off) as *const __m256i);
            let out = _mm256_sub_epi16(_mm256_add_epi16(v, va0), vr0);
            _mm256_store_si256(dst.as_mut_ptr().add(off) as *mut __m256i, out);
        }
        off += 16;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn add1_sub2_avx2(
    dst: &mut [i16],
    src: &[i16],
    a0: *const i16,
    r0: *const i16,
    r1: *const i16,
    hl: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    debug_assert!(hl.is_multiple_of(SIMD_WIDTH) && hl <= MAX_HL);
    debug_assert_eq!(dst.as_ptr() as usize % 32, 0);
    debug_assert_eq!(src.as_ptr() as usize % 32, 0);

    let mut off = 0usize;
    while off < hl {
        unsafe {
            let v = _mm256_load_si256(src.as_ptr().add(off) as *const __m256i);
            let va0 = _mm256_load_si256(a0.add(off) as *const __m256i);
            let vr0 = _mm256_load_si256(r0.add(off) as *const __m256i);
            let vr1 = _mm256_load_si256(r1.add(off) as *const __m256i);
            let out = _mm256_sub_epi16(_mm256_sub_epi16(_mm256_add_epi16(v, va0), vr0), vr1);
            _mm256_store_si256(dst.as_mut_ptr().add(off) as *mut __m256i, out);
        }
        off += 16;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn add2_sub2_avx2(
    dst: &mut [i16],
    src: &[i16],
    a0: *const i16,
    a1: *const i16,
    r0: *const i16,
    r1: *const i16,
    hl: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    debug_assert!(hl.is_multiple_of(SIMD_WIDTH) && hl <= MAX_HL);
    debug_assert_eq!(dst.as_ptr() as usize % 32, 0);
    debug_assert_eq!(src.as_ptr() as usize % 32, 0);

    let mut off = 0usize;
    while off < hl {
        unsafe {
            let v = _mm256_load_si256(src.as_ptr().add(off) as *const __m256i);
            let va0 = _mm256_load_si256(a0.add(off) as *const __m256i);
            let va1 = _mm256_load_si256(a1.add(off) as *const __m256i);
            let vr0 = _mm256_load_si256(r0.add(off) as *const __m256i);
            let vr1 = _mm256_load_si256(r1.add(off) as *const __m256i);
            let added = _mm256_add_epi16(_mm256_add_epi16(v, va0), va1);
            let out = _mm256_sub_epi16(_mm256_sub_epi16(added, vr0), vr1);
            _mm256_store_si256(dst.as_mut_ptr().add(off) as *mut __m256i, out);
        }
        off += 16;
    }
}

/// Exact AVX2 SCReLU dot product matching `screlu_dot_scalar` bit-for-bit.
///
/// Overflow proof:
/// - `Network::from_bytes` enforces `|out_w| <= min(127, 32767 / qa)` and
///   `1 <= qa <= 32767`, so `c = clamp(acc, 0, qa) >= 0` and `|c * w| <= 32767`
///   (exact in `i16` for `_mm256_mullo_epi16`).
/// - Each `_mm256_madd_epi16(cw, c)` pair sums two products of magnitude
///   `<= 32767 * qa`. Even at `qa = 32767`, `2 * 32767^2 = 2_147_352_578 < i32::MAX`.
/// - Fast path (`qa <= 255`): `|pair| <= 2 * 255 * 127 * 255 = 16_516_350`. Across
///   `hl <= 512`, each perspective executes `<= 32` iterations, so each `i32` lane
///   in `sum_s` / `sum_n` has magnitude `<= 528_523_200` (< 25% of `i32::MAX`).
///   Both accumulators are widened to `i64` for the final horizontal reduction.
/// - General path (`qa > 255`): widens every `_mm256_madd_epi16` result immediately
///   to `i64`, preventing any `i32` overflow even at `qa = 32767`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn screlu_dot_avx2(
    acc_stm: &[i16],
    acc_ntm: &[i16],
    out_w_stm: &[i16],
    out_w_ntm: &[i16],
    hl: usize,
    qa: i32,
) -> i64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    debug_assert!(hl.is_multiple_of(SIMD_WIDTH) && hl <= MAX_HL);
    debug_assert_eq!(acc_stm.as_ptr() as usize % 32, 0);
    debug_assert_eq!(acc_ntm.as_ptr() as usize % 32, 0);
    debug_assert_eq!(out_w_stm.as_ptr() as usize % 32, 0);
    debug_assert_eq!(out_w_ntm.as_ptr() as usize % 32, 0);

    unsafe {
        let zero = _mm256_setzero_si256();
        let qa_vec = _mm256_set1_epi16(qa as i16);

        if qa <= 255 {
            let mut sum_s = _mm256_setzero_si256();
            let mut sum_n = _mm256_setzero_si256();

            let mut off = 0usize;
            while off < hl {
                let a_s = _mm256_load_si256(acc_stm.as_ptr().add(off) as *const __m256i);
                let c_s = _mm256_min_epi16(_mm256_max_epi16(a_s, zero), qa_vec);
                let w_s = _mm256_load_si256(out_w_stm.as_ptr().add(off) as *const __m256i);
                let cw_s = _mm256_mullo_epi16(c_s, w_s);
                sum_s = _mm256_add_epi32(sum_s, _mm256_madd_epi16(cw_s, c_s));

                let a_n = _mm256_load_si256(acc_ntm.as_ptr().add(off) as *const __m256i);
                let c_n = _mm256_min_epi16(_mm256_max_epi16(a_n, zero), qa_vec);
                let w_n = _mm256_load_si256(out_w_ntm.as_ptr().add(off) as *const __m256i);
                let cw_n = _mm256_mullo_epi16(c_n, w_n);
                sum_n = _mm256_add_epi32(sum_n, _mm256_madd_epi16(cw_n, c_n));

                off += 16;
            }

            let mut lanes_s = [0i32; 8];
            let mut lanes_n = [0i32; 8];
            _mm256_storeu_si256(lanes_s.as_mut_ptr() as *mut __m256i, sum_s);
            _mm256_storeu_si256(lanes_n.as_mut_ptr() as *mut __m256i, sum_n);
            let mut total = 0i64;
            for i in 0..8 {
                total += lanes_s[i] as i64 + lanes_n[i] as i64;
            }
            total
        } else {
            let mut sum_i64 = _mm256_setzero_si256();
            let mut off = 0usize;
            while off < hl {
                let a_s = _mm256_load_si256(acc_stm.as_ptr().add(off) as *const __m256i);
                let c_s = _mm256_min_epi16(_mm256_max_epi16(a_s, zero), qa_vec);
                let w_s = _mm256_load_si256(out_w_stm.as_ptr().add(off) as *const __m256i);
                let p_s = _mm256_madd_epi16(_mm256_mullo_epi16(c_s, w_s), c_s);
                sum_i64 =
                    _mm256_add_epi64(sum_i64, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p_s)));
                sum_i64 = _mm256_add_epi64(
                    sum_i64,
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(p_s)),
                );

                let a_n = _mm256_load_si256(acc_ntm.as_ptr().add(off) as *const __m256i);
                let c_n = _mm256_min_epi16(_mm256_max_epi16(a_n, zero), qa_vec);
                let w_n = _mm256_load_si256(out_w_ntm.as_ptr().add(off) as *const __m256i);
                let p_n = _mm256_madd_epi16(_mm256_mullo_epi16(c_n, w_n), c_n);
                sum_i64 =
                    _mm256_add_epi64(sum_i64, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p_n)));
                sum_i64 = _mm256_add_epi64(
                    sum_i64,
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(p_n)),
                );

                off += 16;
            }

            let mut lanes = [0i64; 4];
            _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, sum_i64);
            lanes[0] + lanes[1] + lanes[2] + lanes[3]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift64(u64);

    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_range(&mut self, lo: i32, hi: i32) -> i32 {
            let span = (hi - lo + 1) as u64;
            lo + (self.next_u64() % span) as i32
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_mfnn_bytes(
        hl: usize,
        qa: u32,
        qb: u32,
        scale: u32,
        ft_w: &[i16],
        ft_b: &[i16],
        out_w: &[i16],
        out_b: i32,
    ) -> Vec<u8> {
        let mut buf = Vec::with_capacity(MFNN_FIXED_BYTES + hl * MFNN_BYTES_PER_HL);
        buf.extend_from_slice(&MFNN_MAGIC);
        buf.extend_from_slice(&MFNN_VERSION.to_le_bytes());
        buf.extend_from_slice(&(hl as u32).to_le_bytes());
        buf.extend_from_slice(&qa.to_le_bytes());
        buf.extend_from_slice(&qb.to_le_bytes());
        buf.extend_from_slice(&scale.to_le_bytes());
        for &v in ft_w {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in ft_b {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in out_w {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&out_b.to_le_bytes());
        buf
    }

    #[allow(clippy::too_many_arguments)]
    fn make_random_network_bytes(
        seed: u64,
        hl: usize,
        qa: u32,
        qb: u32,
        scale: u32,
        ft_lo: i32,
        ft_hi: i32,
        out_b: i32,
    ) -> Vec<u8> {
        let mut rng = XorShift64(seed);
        let out_w_limit = 127i32.min(32767 / qa as i32);
        let ft_w: Vec<i16> = (0..NUM_FEATURES * hl)
            .map(|_| rng.next_range(ft_lo, ft_hi) as i16)
            .collect();
        let ft_b: Vec<i16> = (0..hl)
            .map(|_| rng.next_range(ft_lo, ft_hi) as i16)
            .collect();
        let out_w: Vec<i16> = (0..2 * hl)
            .map(|_| rng.next_range(-out_w_limit, out_w_limit) as i16)
            .collect();
        build_mfnn_bytes(hl, qa, qb, scale, &ft_w, &ft_b, &out_w, out_b)
    }

    #[test]
    fn header_and_bounds_validation() {
        let hl = 16;
        let valid = make_random_network_bytes(1, hl, 255, 64, 400, -100, 100, 123);
        let net = Network::from_bytes(&valid).expect("valid network");
        assert_eq!(net.hl(), hl);
        assert_eq!(net.qa(), 255);
        assert_eq!(net.qb(), 64);
        assert_eq!(net.scale(), 400);
        assert_eq!(net.out_bias(), 123);

        // Truncated file.
        assert!(Network::from_bytes(&valid[..10]).is_err());
        assert!(Network::from_bytes(&valid[..valid.len() - 1]).is_err());

        // Trailing garbage byte.
        let mut extra = valid.clone();
        extra.push(0);
        assert!(Network::from_bytes(&extra).is_err());

        // Bad magic.
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(Network::from_bytes(&bad_magic).is_err());

        // Bad version.
        let mut bad_ver = valid.clone();
        bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(Network::from_bytes(&bad_ver).is_err());

        // Invalid hl (0, non-multiple of 16, > MAX_HL).
        for bad_hl in [0u32, 8, 24, 528] {
            let mut b = valid.clone();
            b[8..12].copy_from_slice(&bad_hl.to_le_bytes());
            assert!(
                Network::from_bytes(&b).is_err(),
                "expected err for hl={bad_hl}"
            );
        }

        // Invalid qa / qb / scale.
        for (off, val) in [(12, 0u32), (12, 32768u32), (16, 0u32), (20, 0u32)] {
            let mut b = valid.clone();
            b[off..off + 4].copy_from_slice(&val.to_le_bytes());
            assert!(Network::from_bytes(&b).is_err());
        }

        // out_weight exceeding min(127, 32767 / qa).
        let out_w_off = MFNN_HEADER_BYTES + (NUM_FEATURES * hl + hl) * 2;
        let mut bad_ow = valid.clone();
        bad_ow[out_w_off..out_w_off + 2].copy_from_slice(&128i16.to_le_bytes());
        assert!(Network::from_bytes(&bad_ow).is_err());
        bad_ow[out_w_off..out_w_off + 2].copy_from_slice(&(-128i16).to_le_bytes());
        assert!(Network::from_bytes(&bad_ow).is_err());

        // Stricter bound when qa=300: 32767 / 300 = 109.
        let valid_300 = make_random_network_bytes(2, hl, 300, 64, 400, -50, 50, 0);
        assert!(Network::from_bytes(&valid_300).is_ok());
        let mut bad_300 = valid_300.clone();
        bad_300[out_w_off..out_w_off + 2].copy_from_slice(&110i16.to_le_bytes());
        assert!(Network::from_bytes(&bad_300).is_err());

        // Extreme i16::MIN out_weight must be rejected without abs() overflow panic.
        let mut min_ow = valid.clone();
        min_ow[out_w_off..out_w_off + 2].copy_from_slice(&i16::MIN.to_le_bytes());
        assert!(Network::from_bytes(&min_ow).is_err());
    }

    #[test]
    fn avx2_equals_scalar_exact() {
        let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
        for &(hl, qa, ft_lo, ft_hi, out_b) in &[
            (16, 255, -32768, 32767, -5000),
            (64, 255, -32768, 32767, 0),
            (256, 255, -32768, 32767, 77777),
            (512, 255, -32768, 32767, -123456),
            (256, 512, -32768, 32767, -42),
            (64, 32767, -32768, 32767, 17),
        ] {
            let bytes = make_random_network_bytes(
                0x1111_0000 ^ (hl as u64) ^ ((qa as u64) << 16),
                hl,
                qa,
                64,
                400,
                ft_lo,
                ft_hi,
                out_b,
            );
            let net = Network::from_bytes(&bytes).unwrap();
            let pos = Position::from_fen(
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            )
            .unwrap();

            let mut acc_s = Accumulator::new();
            let mut acc_v = Accumulator::new();
            let mut fw = Vec::new();
            let mut fb = Vec::new();
            for c in [Color::White, Color::Black] {
                for p in Piece::ALL {
                    let mut bb = pos.pieces(c, p);
                    while bb != 0 {
                        let sq = Square(bb.trailing_zeros() as u8);
                        bb &= bb - 1;
                        fw.push(feature_index(Color::White, c, p, sq));
                        fb.push(feature_index(Color::Black, c, p, sq));
                    }
                }
            }

            refresh_perspective_scalar(&net, &mut acc_s.vals[0][..hl], &fw, hl);
            refresh_perspective_scalar(&net, &mut acc_s.vals[1][..hl], &fb, hl);

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if is_x86_feature_detected!("avx2") {
                unsafe {
                    refresh_perspective_avx2(&net, &mut acc_v.vals[0][..hl], &fw, hl);
                    refresh_perspective_avx2(&net, &mut acc_v.vals[1][..hl], &fb, hl);
                }
                assert_eq!(
                    &acc_s.vals[0][..hl],
                    &acc_v.vals[0][..hl],
                    "refresh W mismatch hl={hl}"
                );
                assert_eq!(
                    &acc_s.vals[1][..hl],
                    &acc_v.vals[1][..hl],
                    "refresh B mismatch hl={hl}"
                );

                // Extreme direct accumulator values spanning i16::MIN..=i16::MAX.
                for j in 0..hl {
                    acc_s.vals[0][j] = rng.next_range(-32768, 32767) as i16;
                    acc_s.vals[1][j] = rng.next_range(-32768, 32767) as i16;
                }
                let dot_s = screlu_dot_scalar(
                    &acc_s.vals[0][..hl],
                    &acc_s.vals[1][..hl],
                    &net.out_weight[0].0[0][..hl],
                    &net.out_weight[0].0[1][..hl],
                    hl,
                    qa as i32,
                );
                let dot_v = unsafe {
                    screlu_dot_avx2(
                        &acc_s.vals[0][..hl],
                        &acc_s.vals[1][..hl],
                        &net.out_weight[0].0[0][..hl],
                        &net.out_weight[0].0[1][..hl],
                        hl,
                        qa as i32,
                    )
                };
                assert_eq!(dot_s, dot_v, "screlu dot mismatch hl={hl} qa={qa}");

                // Extreme worst-case saturation: all lanes clamped to qa with max |out_w|.
                let mut sat_acc = Accumulator::new();
                sat_acc.vals[0][..hl].fill(i16::MAX);
                sat_acc.vals[1][..hl].fill(i16::MAX);
                let dot_sat_s = screlu_dot_scalar(
                    &sat_acc.vals[0][..hl],
                    &sat_acc.vals[1][..hl],
                    &net.out_weight[0].0[0][..hl],
                    &net.out_weight[0].0[1][..hl],
                    hl,
                    qa as i32,
                );
                let dot_sat_v = unsafe {
                    screlu_dot_avx2(
                        &sat_acc.vals[0][..hl],
                        &sat_acc.vals[1][..hl],
                        &net.out_weight[0].0[0][..hl],
                        &net.out_weight[0].0[1][..hl],
                        hl,
                        qa as i32,
                    )
                };
                assert_eq!(dot_sat_s, dot_sat_v, "sat dot mismatch hl={hl} qa={qa}");

                // Verify add/sub delta kernels match scalar bit-for-bit.
                let adds = [0usize, 17, 767];
                let rems = [3usize, 384];
                let mut d_s = acc_s;
                let mut d_v = acc_s;
                apply_delta_perspective_scalar(&net, &mut d_s.vals[0][..hl], &adds, &rems, hl);
                unsafe {
                    apply_delta_perspective_avx2(&net, &mut d_v.vals[0][..hl], &adds, &rems, hl);
                }
                assert_eq!(&d_s.vals[0][..hl], &d_v.vals[0][..hl]);

                let mut p_s = Accumulator::new();
                let mut p_v = Accumulator::new();
                add1_sub1_scalar(
                    &mut p_s.vals[0][..hl],
                    &acc_s.vals[0][..hl],
                    net.ft_row_blocks(5),
                    net.ft_row_blocks(9),
                    hl,
                );
                unsafe {
                    add1_sub1_avx2(
                        &mut p_v.vals[0][..hl],
                        &acc_s.vals[0][..hl],
                        net.ft_row_ptr(5),
                        net.ft_row_ptr(9),
                        hl,
                    )
                };
                assert_eq!(&p_s.vals[0][..hl], &p_v.vals[0][..hl]);

                add1_sub2_scalar(
                    &mut p_s.vals[0][..hl],
                    &acc_s.vals[0][..hl],
                    net.ft_row_blocks(5),
                    net.ft_row_blocks(9),
                    net.ft_row_blocks(400),
                    hl,
                );
                unsafe {
                    add1_sub2_avx2(
                        &mut p_v.vals[0][..hl],
                        &acc_s.vals[0][..hl],
                        net.ft_row_ptr(5),
                        net.ft_row_ptr(9),
                        net.ft_row_ptr(400),
                        hl,
                    )
                };
                assert_eq!(&p_s.vals[0][..hl], &p_v.vals[0][..hl]);

                add2_sub2_scalar(
                    &mut p_s.vals[0][..hl],
                    &acc_s.vals[0][..hl],
                    net.ft_row_blocks(5),
                    net.ft_row_blocks(12),
                    net.ft_row_blocks(9),
                    net.ft_row_blocks(400),
                    hl,
                );
                unsafe {
                    add2_sub2_avx2(
                        &mut p_v.vals[0][..hl],
                        &acc_s.vals[0][..hl],
                        net.ft_row_ptr(5),
                        net.ft_row_ptr(12),
                        net.ft_row_ptr(9),
                        net.ft_row_ptr(400),
                        hl,
                    )
                };
                assert_eq!(&p_s.vals[0][..hl], &p_v.vals[0][..hl]);
            }
        }
    }

    #[test]
    fn incremental_matches_full_refresh_all_move_types() {
        let hl = 256;
        let bytes =
            make_random_network_bytes(0x9E37_79B9_7F4A_7C15, hl, 255, 64, 400, -400, 400, -15);
        let net = Network::from_bytes(&bytes).unwrap();

        let cases: &[(&str, Move, Piece, Option<Piece>)] = &[
            // White quiet move (Nf3)
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                Move::new(
                    Square::from_uci("g1").unwrap(),
                    Square::from_uci("f3").unwrap(),
                    Move::FLAG_QUIET,
                ),
                Piece::Knight,
                None,
            ),
            // White double pawn push (e4)
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                Move::new(
                    Square::from_uci("e2").unwrap(),
                    Square::from_uci("e4").unwrap(),
                    Move::FLAG_DOUBLE_PUSH,
                ),
                Piece::Pawn,
                None,
            ),
            // White capture (exd5)
            (
                "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",
                Move::new(
                    Square::from_uci("e4").unwrap(),
                    Square::from_uci("d5").unwrap(),
                    Move::FLAG_CAPTURE,
                ),
                Piece::Pawn,
                Some(Piece::Pawn),
            ),
            // White en passant (exd6)
            (
                "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
                Move::new(
                    Square::from_uci("e5").unwrap(),
                    Square::from_uci("d6").unwrap(),
                    Move::FLAG_EN_PASSANT,
                ),
                Piece::Pawn,
                Some(Piece::Pawn),
            ),
            // Black en passant (dxe3)
            (
                "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 2",
                Move::new(
                    Square::from_uci("d4").unwrap(),
                    Square::from_uci("e3").unwrap(),
                    Move::FLAG_EN_PASSANT,
                ),
                Piece::Pawn,
                Some(Piece::Pawn),
            ),
            // White kingside castling
            (
                "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                Move::new(
                    Square::from_uci("e1").unwrap(),
                    Square::from_uci("g1").unwrap(),
                    Move::FLAG_CASTLE_KING,
                ),
                Piece::King,
                None,
            ),
            // White queenside castling
            (
                "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                Move::new(
                    Square::from_uci("e1").unwrap(),
                    Square::from_uci("c1").unwrap(),
                    Move::FLAG_CASTLE_QUEEN,
                ),
                Piece::King,
                None,
            ),
            // Black kingside castling
            (
                "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
                Move::new(
                    Square::from_uci("e8").unwrap(),
                    Square::from_uci("g8").unwrap(),
                    Move::FLAG_CASTLE_KING,
                ),
                Piece::King,
                None,
            ),
            // Black queenside castling
            (
                "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
                Move::new(
                    Square::from_uci("e8").unwrap(),
                    Square::from_uci("c8").unwrap(),
                    Move::FLAG_CASTLE_QUEEN,
                ),
                Piece::King,
                None,
            ),
            // White quiet promotion (e8=Q)
            (
                "4k3/4P3/8/8/8/8/8/4K3 w - - 0 1",
                Move::new(
                    Square::from_uci("e7").unwrap(),
                    Square::from_uci("e8").unwrap(),
                    Move::promo_flag(Piece::Queen, false),
                ),
                Piece::Pawn,
                None,
            ),
            // White capture promotion (exd8=N)
            (
                "3rk3/4P3/8/8/8/8/8/4K3 w - - 0 1",
                Move::new(
                    Square::from_uci("e7").unwrap(),
                    Square::from_uci("d8").unwrap(),
                    Move::promo_flag(Piece::Knight, true),
                ),
                Piece::Pawn,
                Some(Piece::Rook),
            ),
            // Black capture promotion (bxa1=B)
            (
                "4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1",
                Move::new(
                    Square::from_uci("b2").unwrap(),
                    Square::from_uci("a1").unwrap(),
                    Move::promo_flag(Piece::Bishop, true),
                ),
                Piece::Pawn,
                Some(Piece::Rook),
            ),
        ];

        for &(fen, mv, moved, captured) in cases {
            let mut pos = Position::from_fen(fen).unwrap();
            let us = pos.side_to_move();
            let mut parent = Accumulator::new();
            parent.refresh(&net, &pos);

            let mut inc = Accumulator::new();
            inc.apply_move_from_parent(&net, &parent, mv, us, moved, captured);

            assert!(
                pos.make_move(mv),
                "move {} must be legal on {fen}",
                mv.to_uci()
            );

            let mut full = Accumulator::new();
            full.refresh(&net, &pos);

            assert_eq!(
                &inc.vals[0][..hl],
                &full.vals[0][..hl],
                "white acc mismatch after {} on {fen}",
                mv.to_uci()
            );
            assert_eq!(
                &inc.vals[1][..hl],
                &full.vals[1][..hl],
                "black acc mismatch after {} on {fen}",
                mv.to_uci()
            );
            assert_eq!(
                inc.evaluate(&net, pos.side_to_move()),
                full.evaluate(&net, pos.side_to_move()),
                "eval mismatch after {} on {fen}",
                mv.to_uci()
            );
        }
    }

    #[test]
    fn negative_truncating_division_and_clamp() {
        // Exact negative truncating division toward zero (not floor division).
        // sum_i64 = -300, qa = 255 -> -300 / 255 = -1 (floor would be -2).
        // (-1 + 0) * 400 / (255 * 64) = -400 / 16320 = 0.
        assert_eq!(finalize_score(-300, 0, 255, 64, 400), 0);
        // sum_i64 = -255 * 100 = -25500, out_bias = -10 -> (-100 - 10) * 400 / 16320
        // = -44000 / 16320 = -2 (floor would be -3).
        assert_eq!(finalize_score(-25500, -10, 255, 64, 400), -2);
        // Extreme bias with large scale uses i128 without overflow and clamps inside (-SCORE_MATE_IN_MAX, SCORE_MATE_IN_MAX).
        assert_eq!(
            finalize_score(0, i32::MAX, 255, 64, u32::MAX),
            SCORE_MATE_IN_MAX - 1
        );
        assert_eq!(
            finalize_score(0, i32::MIN, 255, 64, u32::MAX),
            -(SCORE_MATE_IN_MAX - 1)
        );
    }

    #[test]
    fn feature_index_matches_spec() {
        // White pawn on A1 = 0 -> white persp 0, black persp 384 + 56 = 440.
        assert_eq!(
            feature_index(Color::White, Color::White, Piece::Pawn, Square(0)),
            0
        );
        assert_eq!(
            feature_index(Color::Black, Color::White, Piece::Pawn, Square(0)),
            440
        );
        // Black king on E8 = 60 -> white persp 384 + 5*64 + 60 = 764, black persp 5*64 + 4 = 324.
        assert_eq!(
            feature_index(Color::White, Color::Black, Piece::King, Square(60)),
            764
        );
        assert_eq!(
            feature_index(Color::Black, Color::Black, Piece::King, Square(60)),
            324
        );
    }

    #[test]
    fn apply_delta_valid_overlap_and_bounds() {
        let hl = 64;
        let bytes =
            make_random_network_bytes(0x55AA_1234_5678_9ABC, hl, 255, 64, 400, -200, 200, 9);
        let net = Network::from_bytes(&bytes).unwrap();
        let pos = Position::startpos();

        let mut base = Accumulator::new();
        base.refresh(&net, &pos);

        // Empty delta must be a no-op.
        let mut empty = base;
        empty.apply_delta(&net, &[], &[], &[], &[]);
        assert_eq!(&empty.vals[0][..hl], &base.vals[0][..hl]);
        assert_eq!(&empty.vals[1][..hl], &base.vals[1][..hl]);

        // Duplicate/overlapping add+rem must cancel exactly mod 2^16.
        let mut a = base;
        let mut b = base;
        a.apply_delta(&net, &[5, 5, 400], &[5], &[12, 500], &[12]);
        b.apply_delta(&net, &[5, 400], &[], &[500], &[]);
        assert_eq!(&a.vals[0][..hl], &b.vals[0][..hl]);
        assert_eq!(&a.vals[1][..hl], &b.vals[1][..hl]);

        // Out-of-bounds feature indices must panic across all four slices.
        for case in 0..4 {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut tmp = base;
                match case {
                    0 => tmp.apply_delta(&net, &[NUM_FEATURES], &[], &[], &[]),
                    1 => tmp.apply_delta(&net, &[], &[NUM_FEATURES], &[], &[]),
                    2 => tmp.apply_delta(&net, &[], &[], &[NUM_FEATURES], &[]),
                    _ => tmp.apply_delta(&net, &[], &[], &[], &[NUM_FEATURES]),
                }
            }));
            assert!(
                res.is_err(),
                "expected panic for out-of-bounds slice {case}"
            );
        }
    }

    #[test]
    fn refresh_many_pieces_and_scalar_dispatch() {
        let hl = 256;
        let bytes =
            make_random_network_bytes(0xD00D_F00D_1337_4242, hl, 255, 64, 400, -150, 150, -7);
        let net_auto = Network::from_bytes(&bytes).unwrap();
        let mut net_scalar = net_auto.clone();
        net_scalar.has_avx2 = false;

        // 48-piece board forces the `> 32`-piece flush path in `Accumulator::refresh`.
        let fen48 = "rnbqkbnr/pppppppp/pppppppp/8/8/PPPPPPPP/PPPPPPPP/RNBQKBNR w - - 0 1";
        let pos = Position::from_fen(fen48).unwrap();

        let mut acc_auto = Accumulator::new();
        acc_auto.refresh(&net_auto, &pos);

        let mut acc_scalar = Accumulator::new();
        acc_scalar.refresh(&net_scalar, &pos);

        assert_eq!(&acc_auto.vals[0][..hl], &acc_scalar.vals[0][..hl]);
        assert_eq!(&acc_auto.vals[1][..hl], &acc_scalar.vals[1][..hl]);
        assert_eq!(
            acc_auto.evaluate(&net_auto, pos.side_to_move()),
            acc_scalar.evaluate(&net_scalar, pos.side_to_move())
        );

        // Verify public API matches an independent brute-force sum across all 48 pieces.
        let mut exp_w = net_auto.ft_bias[..hl].to_vec();
        let mut exp_b = net_auto.ft_bias[..hl].to_vec();
        for c in [Color::White, Color::Black] {
            for p in Piece::ALL {
                let mut bb = pos.pieces(c, p);
                while bb != 0 {
                    let sq = Square(bb.trailing_zeros() as u8);
                    bb &= bb - 1;
                    let fw = feature_index(Color::White, c, p, sq);
                    let fb = feature_index(Color::Black, c, p, sq);
                    let rw = net_auto.ft_row_blocks(fw);
                    let rb = net_auto.ft_row_blocks(fb);
                    for j in 0..hl {
                        exp_w[j] = exp_w[j].wrapping_add(rw[j / SIMD_WIDTH].0[j % SIMD_WIDTH]);
                        exp_b[j] = exp_b[j].wrapping_add(rb[j / SIMD_WIDTH].0[j % SIMD_WIDTH]);
                    }
                }
            }
        }
        assert_eq!(&acc_auto.vals[0][..hl], exp_w.as_slice());
        assert_eq!(&acc_auto.vals[1][..hl], exp_b.as_slice());

        // Verify runtime scalar dispatch matches AVX2 through `apply_delta` and `apply_move_from_parent`.
        let mv = Move::new(
            Square::from_uci("a3").unwrap(),
            Square::from_uci("a4").unwrap(),
            Move::FLAG_QUIET,
        );
        let mut child_auto = Accumulator::new();
        let mut child_scalar = Accumulator::new();
        child_auto.apply_move_from_parent(
            &net_auto,
            &acc_auto,
            mv,
            Color::White,
            Piece::Pawn,
            None,
        );
        child_scalar.apply_move_from_parent(
            &net_scalar,
            &acc_scalar,
            mv,
            Color::White,
            Piece::Pawn,
            None,
        );
        assert_eq!(&child_auto.vals[0][..hl], &child_scalar.vals[0][..hl]);
        assert_eq!(&child_auto.vals[1][..hl], &child_scalar.vals[1][..hl]);
        child_auto.apply_delta(&net_auto, &[11], &[29], &[55], &[700]);
        child_scalar.apply_delta(&net_scalar, &[11], &[29], &[55], &[700]);
        assert_eq!(&child_auto.vals[0][..hl], &child_scalar.vals[0][..hl]);
        assert_eq!(&child_auto.vals[1][..hl], &child_scalar.vals[1][..hl]);
        assert_eq!(
            child_auto.evaluate(&net_auto, Color::Black),
            child_scalar.evaluate(&net_scalar, Color::Black)
        );
    }

    fn build_v2_bytes(hl: usize, qa: u32, qb: u32, scale: u32, seed: u64) -> Vec<u8> {
        let kb = KING_BUCKETS_V2;
        let ob = MAX_OUT_BUCKETS;
        let mut rng = XorShift64(seed);
        let out_w_limit = 127i32.min(32767 / qa as i32);
        let mut buf = Vec::new();
        buf.extend_from_slice(&MFNN_MAGIC);
        buf.extend_from_slice(&MFNN_V2_VERSION.to_le_bytes());
        buf.extend_from_slice(&(hl as u32).to_le_bytes());
        buf.extend_from_slice(&(kb as u32).to_le_bytes());
        buf.extend_from_slice(&(ob as u32).to_le_bytes());
        buf.extend_from_slice(&qa.to_le_bytes());
        buf.extend_from_slice(&qb.to_le_bytes());
        buf.extend_from_slice(&scale.to_le_bytes());
        for _ in 0..(kb * NUM_FEATURES * hl) {
            buf.extend_from_slice(&(rng.next_range(-120, 120) as i16).to_le_bytes());
        }
        for _ in 0..hl {
            buf.extend_from_slice(&(rng.next_range(-80, 80) as i16).to_le_bytes());
        }
        for _ in 0..(ob * 2 * hl) {
            buf.extend_from_slice(
                &(rng.next_range(-out_w_limit, out_w_limit) as i16).to_le_bytes(),
            );
        }
        for _ in 0..ob {
            buf.extend_from_slice(&rng.next_range(-500, 500).to_le_bytes());
        }
        for _ in 0..(NUM_FEATURES * ob) {
            buf.extend_from_slice(&(rng.next_range(-400, 400) as i16).to_le_bytes());
        }
        buf
    }

    #[test]
    fn v2_king_buckets_psqt_and_incremental_parity() {
        assert_eq!(king_bucket_and_mirror(0), (0, 0)); // a1
        assert_eq!(king_bucket_and_mirror(1), (0, 0)); // b1
        assert_eq!(king_bucket_and_mirror(2), (1, 0)); // c1
        assert_eq!(king_bucket_and_mirror(3), (1, 0)); // d1
        assert_eq!(king_bucket_and_mirror(4), (1, 7)); // e1 -> mirror d1
        assert_eq!(king_bucket_and_mirror(6), (0, 7)); // g1 -> mirror b1
        assert_eq!(king_bucket_and_mirror(7), (0, 7)); // h1 -> mirror a1
        assert_eq!(king_bucket_and_mirror(12), (2, 7)); // e2
        assert_eq!(king_bucket_and_mirror(27), (3, 0)); // d4
        assert_eq!(king_bucket_and_mirror(28), (3, 7)); // e4

        assert_eq!(output_bucket(2, 8), 0);
        assert_eq!(output_bucket(5, 8), 0);
        assert_eq!(output_bucket(6, 8), 1);
        assert_eq!(output_bucket(32, 8), 7);

        let hl = 32;
        let bytes = build_v2_bytes(hl, 255, 64, 400, 0xCAFE_BABE);
        assert!(Network::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let net = Network::from_bytes(&bytes).expect("valid v2 network");
        assert!(net.is_v2());
        assert_eq!(net.king_buckets(), 4);
        assert_eq!(net.out_buckets(), 8);

        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ];
        for fen in fens {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut root_acc = Accumulator::new();
            root_acc.refresh(&net, &pos);
            let mut moves = crate::types::MoveList::new();
            crate::movegen::generate_legal(&mut pos, &mut moves);
            for i in 0..moves.len() {
                let mv = moves.get(i);
                let us = pos.side_to_move();
                let moved = pos.piece_on(mv.from()).unwrap().1;
                let cap = pos.captured_piece(mv);
                assert!(pos.make_move(mv));
                let mut inc = Accumulator::new();
                inc.apply_move_from_parent_with_pos(&net, &root_acc, &pos, mv, us, moved, cap);
                let mut fresh = Accumulator::new();
                fresh.refresh(&net, &pos);
                assert_eq!(
                    inc.k_bucket,
                    fresh.k_bucket,
                    "bucket mismatch on {} in {fen}",
                    mv.to_uci()
                );
                assert_eq!(
                    inc.mirror,
                    fresh.mirror,
                    "mirror mismatch on {} in {fen}",
                    mv.to_uci()
                );
                assert_eq!(
                    &inc.vals[0][..hl],
                    &fresh.vals[0][..hl],
                    "W val mismatch on {} in {fen}",
                    mv.to_uci()
                );
                assert_eq!(
                    &inc.vals[1][..hl],
                    &fresh.vals[1][..hl],
                    "B val mismatch on {} in {fen}",
                    mv.to_uci()
                );
                assert_eq!(
                    inc.psqt,
                    fresh.psqt,
                    "psqt mismatch on {} in {fen}",
                    mv.to_uci()
                );
                let pc = pos.all_occupancy().count_ones() as usize;
                assert_eq!(
                    inc.evaluate_with_count(&net, pos.side_to_move(), pc),
                    fresh.evaluate_with_count(&net, pos.side_to_move(), pc),
                    "eval mismatch on {} in {fen}",
                    mv.to_uci()
                );
                pos.unmake_move();
            }
        }
    }
}
