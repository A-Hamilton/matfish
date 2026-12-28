//! Compact binary `.mftb` serializer / deserializer with FNV-1a checksum and optional RLE.
//!
//! Header layout (32 bytes, little-endian):
//! - `[0..4]`:   Magic `b"MFTB"`
//! - `[4]`:      Format version (`1`)
//! - `[5]`:      Table kind id (`1..=5`)
//! - `[6]`:      `max_dtm_white` (`u8`)
//! - `[7]`:      `max_dtm_black` (`u8`)
//! - `[8..12]`:  `raw_len` (`u32 LE`)
//! - `[12..16]`: `payload_len` (`u32 LE`)
//! - `[16..24]`: `fnv1a_64(raw)` (`u64 LE`)
//! - `[24..28]`: `flags` (`u32 LE`, `0 = raw`, `1 = rle_pairs`, `2 = packbits`)
//! - `[28..32]`: `reserved` (`0u32`)

use crate::solver::table_size;
use crate::types::{ENTRY_INVALID, TbError, TbKind};

pub const MAGIC: &[u8; 4] = b"MFTB";
pub const FORMAT_VERSION: u8 = 1;
pub const HEADER_SIZE: usize = 32;

const FLAG_RAW: u32 = 0;
const FLAG_RLE_PAIRS: u32 = 1;
const FLAG_PACKBITS: u32 = 2;

/// Compute `(max_dtm_white, max_dtm_black)` from a raw solved table slice.
pub(crate) fn compute_max_dtm(raw: &[u8]) -> (u8, u8) {
    let mut max_w = 0u8;
    let mut max_b = 0u8;
    for &b in raw {
        if b < ENTRY_INVALID {
            if b & 1 == 1 {
                if b > max_w {
                    max_w = b;
                }
            } else if b > max_b {
                max_b = b;
            }
        }
    }
    (max_w, max_b)
}

/// Metadata about a saved `.mftb` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableFileStats {
    pub kind: TbKind,
    pub raw_bytes: usize,
    pub file_bytes: usize,
    pub compressed: bool,
    pub checksum: u64,
    pub max_dtm_white: u8,
    pub max_dtm_black: u8,
}

/// Deterministic 64-bit FNV-1a hash for integrity checking.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Simple run-length encoding as `(count_minus_1: u8, value: u8)` pairs.
fn rle_encode(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() / 2);
    let mut i = 0;
    while i < raw.len() {
        let val = raw[i];
        let mut run = 1usize;
        while i + run < raw.len() && raw[i + run] == val && run < 256 {
            run += 1;
        }
        out.push((run - 1) as u8);
        out.push(val);
        i += run;
    }
    out
}

/// Decode `(count_minus_1: u8, value: u8)` pairs into `raw_len` bytes.
fn rle_decode(payload: &[u8], raw_len: usize) -> Result<Vec<u8>, TbError> {
    if payload.len() % 2 != 0 {
        return Err(TbError::Format("odd RLE payload length".to_string()));
    }
    let mut out = Vec::with_capacity(raw_len);
    for chunk in payload.as_chunks::<2>().0 {
        let run = chunk[0] as usize + 1;
        let val = chunk[1];
        if out.len() + run > raw_len {
            return Err(TbError::Format(
                "RLE payload expands beyond raw_len".to_string(),
            ));
        }
        out.resize(out.len() + run, val);
    }
    if out.len() != raw_len {
        return Err(TbError::Format(format!(
            "RLE payload decoded to {} bytes, expected {raw_len}",
            out.len()
        )));
    }
    Ok(out)
}

/// Standard PackBits byte codec:
/// - `0..=127`: copy next `n + 1` literal bytes
/// - `128..=255`: repeat next byte `257 - n` times (`2..=129`)
fn packbits_encode(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    let n = raw.len();
    while i < n {
        let mut j = i + 1;
        while j < n && raw[j] == raw[i] && j - i < 128 {
            j += 1;
        }
        if j - i >= 3 {
            out.push((257 - (j - i)) as u8);
            out.push(raw[i]);
            i = j;
        } else {
            let lit_start = i;
            while i < n && i - lit_start < 128 {
                if i + 2 < n && raw[i] == raw[i + 1] && raw[i] == raw[i + 2] {
                    break;
                }
                i += 1;
            }
            out.push((i - lit_start - 1) as u8);
            out.extend_from_slice(&raw[lit_start..i]);
        }
    }
    out
}

fn packbits_decode(payload: &[u8], raw_len: usize) -> Result<Vec<u8>, TbError> {
    let mut out = Vec::with_capacity(raw_len);
    let mut i = 0;
    while i < payload.len() {
        let ctrl = payload[i];
        i += 1;
        if ctrl <= 127 {
            let count = ctrl as usize + 1;
            if i + count > payload.len() {
                return Err(TbError::Format(
                    "truncated PackBits literal run".to_string(),
                ));
            }
            if out.len() + count > raw_len {
                return Err(TbError::Format(
                    "PackBits literal run expands beyond raw_len".to_string(),
                ));
            }
            out.extend_from_slice(&payload[i..i + count]);
            i += count;
        } else {
            let count = 257 - ctrl as usize;
            if i >= payload.len() {
                return Err(TbError::Format("truncated PackBits repeat run".to_string()));
            }
            if out.len() + count > raw_len {
                return Err(TbError::Format(
                    "PackBits repeat run expands beyond raw_len".to_string(),
                ));
            }
            let val = payload[i];
            i += 1;
            out.resize(out.len() + count, val);
        }
    }
    if out.len() != raw_len {
        return Err(TbError::Format(format!(
            "PackBits payload decoded to {} bytes, expected {raw_len}",
            out.len()
        )));
    }
    Ok(out)
}

/// Serialize a solved table to `.mftb` bytes (picks smallest of raw, RLE, and PackBits).
pub fn encode_mftb(
    kind: TbKind,
    raw: &[u8],
    max_dtm_white: u8,
    max_dtm_black: u8,
) -> (Vec<u8>, TableFileStats) {
    let rle = rle_encode(raw);
    let pb = packbits_encode(raw);
    let (flags, payload): (u32, &[u8]) = if pb.len() < raw.len() && pb.len() <= rle.len() {
        (FLAG_PACKBITS, &pb)
    } else if rle.len() < raw.len() {
        (FLAG_RLE_PAIRS, &rle)
    } else {
        (FLAG_RAW, raw)
    };
    let checksum = fnv1a_64(raw);

    let mut buf = Vec::with_capacity(HEADER_SIZE + payload.len());
    buf.extend_from_slice(MAGIC);
    buf.push(FORMAT_VERSION);
    buf.push(kind as u8);
    buf.push(max_dtm_white);
    buf.push(max_dtm_black);
    buf.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(payload);

    let stats = TableFileStats {
        kind,
        raw_bytes: raw.len(),
        file_bytes: buf.len(),
        compressed: flags != FLAG_RAW,
        checksum,
        max_dtm_white,
        max_dtm_black,
    };
    (buf, stats)
}

/// Deserialize and checksum-verify `.mftb` bytes.
pub fn decode_mftb(
    bytes: &[u8],
    expected_kind: Option<TbKind>,
) -> Result<(TbKind, Vec<u8>), TbError> {
    if bytes.len() < HEADER_SIZE {
        return Err(TbError::Format(
            "file smaller than 32-byte header".to_string(),
        ));
    }
    if &bytes[0..4] != MAGIC {
        return Err(TbError::Format("invalid MFTB magic bytes".to_string()));
    }
    let version = bytes[4];
    if version != FORMAT_VERSION {
        return Err(TbError::Format(format!(
            "unsupported format version {version}"
        )));
    }
    let kind = TbKind::from_id(bytes[5])
        .ok_or_else(|| TbError::Format(format!("unknown table id {}", bytes[5])))?;
    if let Some(exp) = expected_kind
        && exp != kind
    {
        return Err(TbError::Format(format!(
            "expected table {}, found {}",
            exp.name(),
            kind.name()
        )));
    }

    let header_max_w = bytes[6];
    let header_max_b = bytes[7];
    let raw_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let payload_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let expected_checksum = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    let flags = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let reserved = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);

    if reserved != 0 {
        return Err(TbError::Format(format!(
            "non-zero reserved header field {reserved:#x}"
        )));
    }
    if raw_len != table_size(kind) {
        return Err(TbError::Format(format!(
            "{} raw_len mismatch: header={raw_len}, expected={}",
            kind.name(),
            table_size(kind)
        )));
    }
    if bytes.len() != HEADER_SIZE + payload_len {
        return Err(TbError::Format(format!(
            "payload length mismatch: file={}, expected={}",
            bytes.len(),
            HEADER_SIZE + payload_len
        )));
    }

    let payload = &bytes[HEADER_SIZE..];
    let raw = match flags {
        FLAG_RAW => {
            if payload_len != raw_len {
                return Err(TbError::Format("raw payload_len != raw_len".to_string()));
            }
            payload.to_vec()
        }
        FLAG_RLE_PAIRS => rle_decode(payload, raw_len)?,
        FLAG_PACKBITS => packbits_decode(payload, raw_len)?,
        _ => return Err(TbError::Format(format!("unsupported flags {flags:#x}"))),
    };

    let actual_checksum = fnv1a_64(&raw);
    if actual_checksum != expected_checksum {
        return Err(TbError::ChecksumMismatch {
            kind,
            expected: expected_checksum,
            actual: actual_checksum,
        });
    }

    let (actual_max_w, actual_max_b) = compute_max_dtm(&raw);
    if header_max_w != actual_max_w || header_max_b != actual_max_b {
        return Err(TbError::Format(format!(
            "{} header max_dtm mismatch: header=({header_max_w},{header_max_b}), actual=({actual_max_w},{actual_max_b})",
            kind.name()
        )));
    }

    Ok((kind, raw))
}
