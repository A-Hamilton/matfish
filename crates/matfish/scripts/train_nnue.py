#!/usr/bin/env python3
"""GPU PyTorch trainer & .mfnn exporter for matfish's clean-room NNUE.

Architecture:
    (768 -> HL) x 2 -> 1   (default HL = 256, perspective SCReLU)

Feature indexing (768 per perspective):
    White perspective: piece_color_rel * 384 + piece_type * 64 + sq
      - piece_color_rel: 0 = White piece, 1 = Black piece
      - piece_type:      P=0, N=1, B=2, R=3, Q=4, K=5
      - sq:              rank * 8 + file  (A1=0 .. H8=63)
    Black perspective: mirror square vertically (sq ^ 56) and flip color
      - piece_color_rel: 0 = Black piece, 1 = White piece

Exact .mfnn binary layout (little-endian):
    Header (24 bytes):
        magic:   4 bytes  b"MFNN"
        version: u32      1
        hl:      u32      hidden layer width (e.g. 256)
        qa:      u32      255
        qb:      u32      64
        scale:   u32      400
    Payload:
        ft_weight:  [768 * hl] i16   row-major [feature][j], round(w * QA)
        ft_bias:    [hl]       i16   round(b * QA)
        out_weight: [2 * hl]   i16   [stm_0..stm_{hl-1}, ntm_0..ntm_{hl-1}],
                                     round(w * QB) clamped to [-127, 127]
        out_bias:   [1]        i32   round(b * QA * QB)
    Total bytes = 28 + 1542 * hl   (394,780 bytes for hl = 256)

Exact quantized integer evaluation spec (matches Rust i16/i32/i64 EXACTLY):
    acc_w[j] = ft_bias[j] + sum_{f in active_w} ft_weight[f * hl + j]   (i16)
    acc_b[j] = ft_bias[j] + sum_{f in active_b} ft_weight[f * hl + j]   (i16)
    acc_stm, acc_ntm = (acc_w, acc_b) if stm == White else (acc_b, acc_w)

    sum_i64 = 0
    for j in 0..hl:
        c_s  = clamp(acc_stm[j], 0, QA)         # 0..255
        cw_s = c_s * out_weight[j]              # fits in i16 [-32385, 32385]
        sum_i64 += cw_s * c_s                   # fits in i32 [-8258175, 8258175]

        c_n  = clamp(acc_ntm[j], 0, QA)         # 0..255
        cw_n = c_n * out_weight[hl + j]         # fits in i16 [-32385, 32385]
        sum_i64 += cw_n * c_n                   # fits in i32 [-8258175, 8258175]

    # Signed truncating division toward zero (Rust `/` on i64):
    eval_cp = ((sum_i64 / QA) + out_bias_i64) * SCALE / (QA * QB)

AVX2 note:
    `_mm256_mullo_epi16(c, w)` computes `c * w` in i16 with zero overflow
    because |w| <= 127 and 0 <= c <= 255 -> |c*w| <= 32385 <= 32767.
    `_mm256_madd_epi16(cw, c)` multiplies by `c` and sums adjacent pairs
    into i32 lanes (|pair| <= 16,516,350), which can then be widened to i64
    for exact bit-identical summation with this Python reference.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MFNN_MAGIC = b"MFNN"
MFNN_VERSION = 1
DEFAULT_QA = 255
DEFAULT_QB = 64
DEFAULT_SCALE = 400
MAX_ACTIVE = 32
PAD_IDX = 768

PIECE_MAP = {
    "P": (0, 0), "N": (0, 1), "B": (0, 2), "R": (0, 3), "Q": (0, 4), "K": (0, 5),
    "p": (1, 0), "n": (1, 1), "b": (1, 2), "r": (1, 3), "q": (1, 4), "k": (1, 5),
}

EXACT_INT_FORMULA = (
    "sum_i64 = sum_{j=0..hl-1} ((clamp(acc_stm[j],0,QA)*out_w[j])*clamp(acc_stm[j],0,QA) "
    "+ (clamp(acc_ntm[j],0,QA)*out_w[hl+j])*clamp(acc_ntm[j],0,QA)); "
    "eval_cp = ((sum_i64 / QA) + out_bias_i64) * SCALE / (QA * QB)  [trunc-div toward 0]"
)


def trunc_div_int(a: int, b: int) -> int:
    """Exact signed integer division truncating toward zero (matches Rust `/`)."""
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def np_trunc_div_i64(a: np.ndarray, b: int) -> np.ndarray:
    """Vectorized exact signed integer division truncating toward zero."""
    return np.sign(a) * (np.abs(a) // b)


def fen_to_features(fen: str) -> tuple[list[int], list[int], int]:
    """Return (active_w, active_b, stm) where stm is 0=White, 1=Black."""
    parts = fen.split()
    if len(parts) < 2:
        raise ValueError(f"Invalid FEN: {fen!r}")
    ranks = parts[0].split("/")
    if len(ranks) != 8:
        raise ValueError(f"Invalid FEN ranks: {fen!r}")
    active_w: list[int] = []
    active_b: list[int] = []
    for r_idx, rank_str in enumerate(ranks):
        r = 7 - r_idx
        f = 0
        for ch in rank_str:
            if ch.isdigit():
                f += int(ch)
            else:
                color, pt = PIECE_MAP[ch]
                sq = r * 8 + f
                # White perspective: color 0->0, 1->1
                active_w.append(color * 384 + pt * 64 + sq)
                # Black perspective: color flipped, square mirrored vertically
                active_b.append((color ^ 1) * 384 + pt * 64 + (sq ^ 56))
                f += 1
        if f != 8:
            raise ValueError(f"Invalid FEN rank width: {fen!r}")
    if len(active_w) > MAX_ACTIVE:
        raise ValueError(f"More than {MAX_ACTIVE} pieces in FEN: {fen!r}")
    stm = 0 if parts[1] == "w" else 1
    return active_w, active_b, stm


def load_dataset(
    data_path: Path,
    cache_npz: Path | None = None,
    max_samples: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load dataset from .npz, .tsv, or .jsonl into packed numpy arrays.

    Returns (w_feats, b_feats, stm, cp, wdl, fens).
    Note: `fens` may be stored in .npz as object/str array or loaded from text.
    """
    if data_path.suffix.lower() == ".npz":
        z = np.load(data_path, allow_pickle=True)
        w_feats = z["w_feats"].astype(np.int16)
        b_feats = z["b_feats"].astype(np.int16)
        stm = z["stm"].astype(np.uint8)
        cp = z["cp"].astype(np.float32)
        wdl = z["wdl"].astype(np.float32)
        fens = [str(s) for s in z["fens"].tolist()] if "fens" in z else [""] * len(cp)
        finite = np.isfinite(cp) & np.isfinite(wdl)
        if not np.all(finite):
            bad_n = int((~finite).sum())
            print(f"[data] Skipped {bad_n} non-finite rows from {data_path}.")
            w_feats = w_feats[finite]
            b_feats = b_feats[finite]
            stm = stm[finite]
            cp = cp[finite]
            wdl = wdl[finite]
            fens = [f for f, ok in zip(fens, finite.tolist()) if ok]
        wdl = np.clip(wdl, 0.0, 1.0)
        if len(cp) == 0:
            raise RuntimeError(f"No valid finite training positions loaded from {data_path}")
        if max_samples > 0 and len(cp) > max_samples:
            w_feats = w_feats[:max_samples]
            b_feats = b_feats[:max_samples]
            stm = stm[:max_samples]
            cp = cp[:max_samples]
            wdl = wdl[:max_samples]
            fens = fens[:max_samples]
        return w_feats, b_feats, stm, cp, wdl, fens

    if cache_npz is not None and cache_npz.exists():
        src_stat = data_path.stat()
        cache_fresh = cache_npz.stat().st_mtime >= src_stat.st_mtime
        if cache_fresh:
            try:
                with np.load(cache_npz, allow_pickle=True) as cz:
                    if "source_size" in cz and int(cz["source_size"]) != src_stat.st_size:
                        cache_fresh = False
            except Exception:
                cache_fresh = False
        if cache_fresh:
            print(f"[data] Loading cached NPZ: {cache_npz}")
            return load_dataset(cache_npz, cache_npz=None, max_samples=max_samples)
        print(f"[data] Cache {cache_npz} is stale relative to {data_path}; rebuilding.")

    is_jsonl = data_path.suffix.lower() == ".jsonl"
    w_list: list[np.ndarray] = []
    b_list: list[np.ndarray] = []
    stm_list: list[int] = []
    cp_list: list[float] = []
    wdl_list: list[float] = []
    fens: list[str] = []

    skipped = 0
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                if is_jsonl:
                    obj = json.loads(line)
                    fen = obj["fen"]
                    score_cp = float(obj["cp"])
                    w_val = float(obj["wdl"])
                else:
                    parts = line.split("\t")
                    if len(parts) < 2:
                        skipped += 1
                        continue
                    fen = parts[0]
                    score_cp = float(parts[1])
                    if len(parts) >= 3:
                        w_val = float(parts[2])
                    else:
                        w_val = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, score_cp / 400.0))))
                if not (math.isfinite(score_cp) and math.isfinite(w_val)):
                    skipped += 1
                    continue
                w_val = min(1.0, max(0.0, w_val))
                aw, ab, s = fen_to_features(fen)
            except Exception:
                skipped += 1
                continue

            wf = np.full(MAX_ACTIVE, PAD_IDX, dtype=np.int16)
            bf = np.full(MAX_ACTIVE, PAD_IDX, dtype=np.int16)
            wf[: len(aw)] = aw
            bf[: len(ab)] = ab
            w_list.append(wf)
            b_list.append(bf)
            stm_list.append(s)
            cp_list.append(score_cp)
            wdl_list.append(w_val)
            fens.append(fen)

            if max_samples > 0 and len(cp_list) >= max_samples:
                break

    if not cp_list:
        raise RuntimeError(f"No valid training positions loaded from {data_path}")
    if skipped:
        print(f"[data] Skipped {skipped} malformed lines.")

    w_feats = np.stack(w_list, axis=0)
    b_feats = np.stack(b_list, axis=0)
    stm = np.asarray(stm_list, dtype=np.uint8)
    cp = np.asarray(cp_list, dtype=np.float32)
    wdl = np.asarray(wdl_list, dtype=np.float32)

    if cache_npz is not None and max_samples == 0:
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_npz,
            w_feats=w_feats,
            b_feats=b_feats,
            stm=stm,
            cp=cp,
            wdl=wdl,
            fens=np.asarray(fens, dtype=object),
            source_size=np.int64(data_path.stat().st_size),
        )
        print(f"[data] Saved packed NPZ cache to {cache_npz}")

    return w_feats, b_feats, stm, cp, wdl, fens


class NNUE(nn.Module):
    """(768 -> HL) x 2 -> 1 perspective SCReLU NNUE."""

    def __init__(self, hl: int = 256, scale: float = float(DEFAULT_SCALE)) -> None:
        super().__init__()
        self.hl = hl
        self.scale = scale
        self.ft_weight = nn.Parameter(torch.empty(768, hl))
        self.ft_bias = nn.Parameter(torch.zeros(hl))
        self.out_weight = nn.Parameter(torch.empty(2 * hl))
        self.out_bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("zero_row", torch.zeros(1, hl), persistent=False)

        # Scaled init so ~50% of pre-activations start cleanly in (0, 1)
        nn.init.normal_(self.ft_weight, mean=0.0, std=0.5 / math.sqrt(32.0))
        nn.init.constant_(self.ft_bias, 0.0)
        nn.init.normal_(self.out_weight, mean=0.0, std=1.0 / math.sqrt(2.0 * hl))
        nn.init.constant_(self.out_bias, 0.0)

    def forward_cp(self, w_feats: torch.Tensor, b_feats: torch.Tensor, stm: torch.Tensor) -> torch.Tensor:
        w_pad = torch.cat([self.ft_weight, self.zero_row], dim=0)
        acc_w = F.embedding_bag(w_feats, w_pad, mode="sum") + self.ft_bias
        acc_b = F.embedding_bag(b_feats, w_pad, mode="sum") + self.ft_bias

        is_b = (stm == 1).unsqueeze(1)
        acc_stm = torch.where(is_b, acc_b, acc_w)
        acc_ntm = torch.where(is_b, acc_w, acc_b)

        s_stm = torch.clamp(acc_stm, 0.0, 1.0).square()
        s_ntm = torch.clamp(acc_ntm, 0.0, 1.0).square()
        hidden = torch.cat([s_stm, s_ntm], dim=1)
        raw = hidden @ self.out_weight + self.out_bias.squeeze(0)
        return raw * self.scale

    @torch.no_grad()
    def clamp_weights_(self, ft_bound: float, out_bound: float, bias_bound: float = 10.0) -> None:
        self.ft_weight.clamp_(-ft_bound, ft_bound)
        self.ft_bias.clamp_(-ft_bound, ft_bound)
        self.out_weight.clamp_(-out_bound, out_bound)
        self.out_bias.clamp_(-bias_bound, bias_bound)


def quantize_model(
    model: NNUE,
    qa: int = DEFAULT_QA,
    qb: int = DEFAULT_QB,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Quantize float parameters into exact little-endian integer arrays."""
    ft_w = model.ft_weight.detach().float().cpu().numpy()
    ft_b = model.ft_bias.detach().float().cpu().numpy()
    out_w = model.out_weight.detach().float().cpu().numpy()
    out_b = float(model.out_bias.detach().float().cpu().item())

    out_w_limit = min(127, 32767 // qa)
    if out_w_limit < 1:
        raise ValueError(f"qa={qa} is too large to keep c*out_w within i16")
    ft_w_q = np.clip(np.rint(ft_w * qa), -32767, 32767).astype(np.int16)
    ft_b_q = np.clip(np.rint(ft_b * qa), -32767, 32767).astype(np.int16)
    out_w_q = np.clip(np.rint(out_w * qb), -out_w_limit, out_w_limit).astype(np.int16)
    out_b_q = int(np.clip(np.rint(out_b * qa * qb), -2_000_000_000, 2_000_000_000))
    return ft_w_q, ft_b_q, out_w_q, out_b_q


def write_mfnn(
    path: Path,
    hl: int,
    qa: int,
    qb: int,
    scale: int,
    ft_w_q: np.ndarray,
    ft_b_q: np.ndarray,
    out_w_q: np.ndarray,
    out_b_q: int,
) -> int:
    """Write exact .mfnn binary format. Returns byte count written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sIIIII", MFNN_MAGIC, MFNN_VERSION, hl, qa, qb, scale)
    with path.open("wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(ft_w_q, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(ft_b_q, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(out_w_q, dtype="<i2").tobytes())
        f.write(struct.pack("<i", int(out_b_q)))
    expected = 28 + 1542 * hl
    actual = path.stat().st_size
    if actual != expected:
        raise RuntimeError(f".mfnn byte size mismatch: wrote {actual}, expected {expected}")
    return actual


def read_mfnn(path: Path) -> tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray, int]:
    """Read and validate .mfnn file back from disk."""
    data = path.read_bytes()
    if len(data) < 28:
        raise ValueError(f".mfnn file too small: {len(data)} bytes")
    magic, version, hl, qa, qb, scale = struct.unpack_from("<4sIIIII", data, 0)
    if magic != MFNN_MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    if version != MFNN_VERSION:
        raise ValueError(f"Unsupported version: {version}")
    expected = 28 + 1542 * hl
    if len(data) != expected:
        raise ValueError(f"Size mismatch: got {len(data)}, expected {expected}")

    off = 24
    ft_w_count = 768 * hl
    ft_w_q = np.frombuffer(data, dtype="<i2", count=ft_w_count, offset=off).reshape(768, hl).astype(np.int16, copy=True)
    off += ft_w_count * 2
    ft_b_q = np.frombuffer(data, dtype="<i2", count=hl, offset=off).astype(np.int16, copy=True)
    off += hl * 2
    out_w_q = np.frombuffer(data, dtype="<i2", count=2 * hl, offset=off).astype(np.int16, copy=True)
    off += 2 * hl * 2
    (out_b_q,) = struct.unpack_from("<i", data, off)
    return hl, qa, qb, scale, ft_w_q, ft_b_q, out_w_q, int(out_b_q)


def eval_quant_scalar_i64(
    active_w: list[int],
    active_b: list[int],
    stm: int,
    ft_w_q: np.ndarray,
    ft_b_q: np.ndarray,
    out_w_q: np.ndarray,
    out_b_q: int,
    qa: int,
    qb: int,
    scale: int,
) -> tuple[int, dict[str, int]]:
    """Exact scalar reference matching Rust i16/i32/i64 integer math bit-for-bit."""
    hl = ft_b_q.shape[0]
    acc_w = [int(ft_b_q[j]) for j in range(hl)]
    acc_b = [int(ft_b_q[j]) for j in range(hl)]
    for f in active_w:
        row = ft_w_q[f]
        for j in range(hl):
            acc_w[j] += int(row[j])
    for f in active_b:
        row = ft_w_q[f]
        for j in range(hl):
            acc_b[j] += int(row[j])

    acc_min = min(min(acc_w), min(acc_b))
    acc_max = max(max(acc_w), max(acc_b))
    if acc_min < -32768 or acc_max > 32767:
        raise OverflowError(f"Accumulator i16 overflow: [{acc_min}, {acc_max}]")

    acc_stm, acc_ntm = (acc_w, acc_b) if stm == 0 else (acc_b, acc_w)

    sum_i64 = 0
    cw_min, cw_max = 0, 0
    prod_min, prod_max = 0, 0
    for j in range(hl):
        c_s = min(max(acc_stm[j], 0), qa)
        cw_s = c_s * int(out_w_q[j])
        if cw_s < -32768 or cw_s > 32767:
            raise OverflowError(f"cw_s i16 overflow: {cw_s}")
        p_s = cw_s * c_s
        if p_s < -2147483648 or p_s > 2147483647:
            raise OverflowError(f"prod_s i32 overflow: {p_s}")
        sum_i64 += p_s

        c_n = min(max(acc_ntm[j], 0), qa)
        cw_n = c_n * int(out_w_q[hl + j])
        if cw_n < -32768 or cw_n > 32767:
            raise OverflowError(f"cw_n i16 overflow: {cw_n}")
        p_n = cw_n * c_n
        if p_n < -2147483648 or p_n > 2147483647:
            raise OverflowError(f"prod_n i32 overflow: {p_n}")
        sum_i64 += p_n

        cw_min = min(cw_min, cw_s, cw_n)
        cw_max = max(cw_max, cw_s, cw_n)
        prod_min = min(prod_min, p_s, p_n)
        prod_max = max(prod_max, p_s, p_n)

    num = (trunc_div_int(sum_i64, qa) + int(out_b_q)) * scale
    eval_cp = trunc_div_int(num, qa * qb)
    stats = {
        "acc_min": acc_min,
        "acc_max": acc_max,
        "cw_min": cw_min,
        "cw_max": cw_max,
        "prod_min": prod_min,
        "prod_max": prod_max,
        "sum_i64": sum_i64,
    }
    return eval_cp, stats


def eval_quant_batch_i64(
    w_feats: np.ndarray,
    b_feats: np.ndarray,
    stm: np.ndarray,
    ft_w_q: np.ndarray,
    ft_b_q: np.ndarray,
    out_w_q: np.ndarray,
    out_b_q: int,
    qa: int,
    qb: int,
    scale: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Vectorized exact int64 evaluation matching eval_quant_scalar_i64."""
    hl = ft_b_q.shape[0]
    w_pad = np.vstack([ft_w_q.astype(np.int32), np.zeros((1, hl), dtype=np.int32)])
    b_i32 = ft_b_q.astype(np.int32)
    ow_s = out_w_q[:hl].astype(np.int32)
    ow_n = out_w_q[hl:].astype(np.int32)

    n = w_feats.shape[0]
    out_cp = np.empty(n, dtype=np.int64)
    acc_min, acc_max = 32767, -32768
    cw_min, cw_max = 32767, -32768
    prod_min, prod_max = 2147483647, -2147483648

    chunk = 1024
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        wf = w_feats[start:end]
        bf = b_feats[start:end]
        s = stm[start:end]

        acc_w = w_pad[wf].sum(axis=1, dtype=np.int32) + b_i32
        acc_b = w_pad[bf].sum(axis=1, dtype=np.int32) + b_i32
        acc_min = min(acc_min, int(acc_w.min()), int(acc_b.min()))
        acc_max = max(acc_max, int(acc_w.max()), int(acc_b.max()))

        is_b = (s == 1)[:, None]
        acc_stm = np.where(is_b, acc_b, acc_w)
        acc_ntm = np.where(is_b, acc_w, acc_b)

        c_s = np.clip(acc_stm, 0, qa)
        c_n = np.clip(acc_ntm, 0, qa)
        cw_s = c_s * ow_s
        cw_n = c_n * ow_n
        cw_min = min(cw_min, int(cw_s.min()), int(cw_n.min()))
        cw_max = max(cw_max, int(cw_s.max()), int(cw_n.max()))

        p_s = cw_s * c_s
        p_n = cw_n * c_n
        prod_min = min(prod_min, int(p_s.min()), int(p_n.min()))
        prod_max = max(prod_max, int(p_s.max()), int(p_n.max()))

        sum_i64 = p_s.sum(axis=1, dtype=np.int64) + p_n.sum(axis=1, dtype=np.int64)
        num = (np_trunc_div_i64(sum_i64, qa) + np.int64(out_b_q)) * np.int64(scale)
        out_cp[start:end] = np_trunc_div_i64(num, qa * qb)

    stats = {
        "acc_min": acc_min,
        "acc_max": acc_max,
        "cw_min": cw_min,
        "cw_max": cw_max,
        "prod_min": prod_min,
        "prod_max": prod_max,
    }
    return out_cp, stats


def worst_case_32pc_acc_bound(ft_w_q: np.ndarray, ft_b_q: np.ndarray) -> int:
    """Upper bound on |acc[j]| over ANY possible <=32-piece board state."""
    abs_w = np.abs(ft_w_q.astype(np.int64))
    top32 = np.partition(abs_w, abs_w.shape[0] - MAX_ACTIVE, axis=0)[-MAX_ACTIVE:, :].sum(axis=0)
    bound = np.abs(ft_b_q.astype(np.int64)) + top32
    return int(bound.max())


def eval_float_batch(
    model: NNUE,
    w_feats: np.ndarray,
    b_feats: np.ndarray,
    stm: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    model.eval()
    n = w_feats.shape[0]
    preds = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            wt = torch.from_numpy(w_feats[start:end]).to(device=device, dtype=torch.long)
            bt = torch.from_numpy(b_feats[start:end]).to(device=device, dtype=torch.long)
            st = torch.from_numpy(stm[start:end]).to(device=device, dtype=torch.uint8)
            preds[start:end] = model.forward_cp(wt, bt, st).cpu().numpy()
    return preds


def pick_reference_indices(val_idx: np.ndarray, stm: np.ndarray, k: int = 5) -> list[int]:
    """Pick up to k diverse validation indices (mixing White- and Black-to-move)."""
    if len(val_idx) <= k:
        return [int(i) for i in val_idx]
    whites = [int(i) for i in val_idx if stm[i] == 0]
    blacks = [int(i) for i in val_idx if stm[i] == 1]
    picked: list[int] = []
    wi, bi = 0, 0
    while len(picked) < k and (wi < len(whites) or bi < len(blacks)):
        if wi < len(whites):
            picked.append(whites[wi])
            wi += 1
        if len(picked) < k and bi < len(blacks):
            picked.append(blacks[bi])
            bi += 1
    return picked


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train matfish SCReLU NNUE on GPU and export .mfnn.")
    p.add_argument("--data", type=Path, required=True, help="Training dataset (.tsv, .jsonl, or .npz).")
    p.add_argument("--out", type=Path, required=True, help="Output .mfnn binary path.")
    p.add_argument("--cache-npz", type=Path, default=None, help="Optional NPZ cache path for fast reloads.")
    p.add_argument("--hl", type=int, default=256, help="Hidden layer width (per perspective).")
    p.add_argument("--qa", type=int, default=DEFAULT_QA, help="Feature accumulator quant scale (default 255).")
    p.add_argument("--qb", type=int, default=DEFAULT_QB, help="Output weight quant scale (default 64).")
    p.add_argument("--scale", type=int, default=DEFAULT_SCALE, help="Output centipawn scale (default 400).")
    p.add_argument("--eval-k", type=float, default=350.0, help="Sigmoid K for WDL loss (default 350.0).")
    p.add_argument(
        "--loss",
        choices=("wdl_mse", "wdl_bce", "huber", "whuber", "hybrid"),
        default="hybrid",
        help="Training objective (default hybrid = weighted SmoothL1 + BCEWithLogits).",
    )
    p.add_argument("--huber-beta", type=float, default=0.75, help="SmoothL1 beta in pawns (default 0.75).")
    p.add_argument("--weight-scale", type=float, default=400.0, help="CP decay scale for weighted Huber (default 400.0).")
    p.add_argument("--bce-weight", type=float, default=2.0, help="Weight on BCEWithLogits term in hybrid loss (default 2.0).")
    p.add_argument("--hflip", action="store_true", help="Random horizontal flip augmentation on castling-free positions.")
    p.add_argument(
        "--wdl-lambda",
        type=float,
        default=1.0,
        help="Target blend: lambda * sigmoid(cp/eval_k) + (1-lambda) * wdl (default 1.0 = pure teacher cp).",
    )
    p.add_argument("--epochs", type=int, default=40, help="Number of training epochs.")
    p.add_argument("--batch-size", type=int, default=4096, help="Mini-batch size.")
    p.add_argument("--lr", type=float, default=2e-3, help="Initial AdamW learning rate.")
    p.add_argument("--min-lr", type=float, default=1e-5, help="Final cosine annealing learning rate.")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (default 1e-4).")
    p.add_argument("--val-frac", type=float, default=0.1, help="Held-out validation fraction.")
    p.add_argument("--max-val-quant-check", type=int, default=4096, help="Max val rows for quant-vs-float RMSE.")
    p.add_argument("--max-samples", type=int, default=0, help="Optional cap on loaded samples (0 = all).")
    p.add_argument("--ft-clamp", type=float, default=1.98, help="QAT clamp bound for ft_weight and ft_bias.")
    p.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, or cpu.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--no-meta", action="store_true", help="Do not write companion .meta.json.")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    random_seed = args.seed
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[train] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    if args.qa <= 0 or args.qa > 32767 or args.qb <= 0 or args.qb > 32767 or args.scale <= 0 or args.hl <= 0:
        print("Error: --hl, --scale must be > 0 and --qa, --qb in [1, 32767].", file=sys.stderr)
        return 2
    if not (0.0 <= args.wdl_lambda <= 1.0):
        print("Error: --wdl-lambda must be in [0.0, 1.0].", file=sys.stderr)
        return 2
    if args.epochs <= 0 or args.batch_size <= 0 or args.lr <= 0.0 or args.min_lr < 0.0 or args.eval_k <= 0.0:
        print("Error: --epochs, --batch-size, --lr, --eval-k must be > 0 and --min-lr >= 0.", file=sys.stderr)
        return 2
    if args.huber_beta <= 0.0 or args.weight_scale <= 0.0 or args.bce_weight < 0.0:
        print("Error: --huber-beta and --weight-scale must be > 0 and --bce-weight >= 0.", file=sys.stderr)
        return 2
    if not (0.0 < args.val_frac < 1.0):
        print("Error: --val-frac must be in (0.0, 1.0).", file=sys.stderr)
        return 2
    if args.ft_clamp <= 0.0:
        print("Error: --ft-clamp must be > 0.", file=sys.stderr)
        return 2

    t_load0 = time.perf_counter()
    w_feats, b_feats, stm, cp, wdl, fens = load_dataset(
        args.data, cache_npz=args.cache_npz, max_samples=args.max_samples
    )
    n_total = len(cp)
    dt_load = time.perf_counter() - t_load0
    print(
        f"[data] Loaded {n_total} positions in {dt_load:.2f}s | "
        f"cp mean={cp.mean():.1f}, std={cp.std():.1f}, min={cp.min():.0f}, max={cp.max():.0f} | "
        f"wdl mean={wdl.mean():.3f}"
    )

    if n_total < 2:
        print("Error: Need at least 2 positions for train/val split.", file=sys.stderr)
        return 2

    rng = np.random.default_rng(random_seed)
    perm = rng.permutation(n_total)
    n_val = max(1, min(n_total - 1, int(round(n_total * args.val_frac))))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    n_train = len(tr_idx)
    print(f"[data] Split: train={n_train}, val={n_val} | loss={args.loss} lam={args.wdl_lambda} hflip={args.hflip}")

    # Move entire packed dataset to GPU VRAM (int64 feature indices -> 512 bytes/pos -> 1M pos = 512 MB)
    w_tr = torch.from_numpy(w_feats[tr_idx]).to(device=device, dtype=torch.long)
    b_tr = torch.from_numpy(b_feats[tr_idx]).to(device=device, dtype=torch.long)
    s_tr = torch.from_numpy(stm[tr_idx]).to(device=device, dtype=torch.uint8)
    cp_tr = torch.from_numpy(cp[tr_idx]).to(device=device, dtype=torch.float32)
    wdl_tr = torch.from_numpy(wdl[tr_idx]).to(device=device, dtype=torch.float32)
    if args.hflip:
        no_castle_arr = np.fromiter((len(f.split()) >= 3 and f.split()[2] == "-" for f in fens), dtype=bool, count=n_total)
        nc_tr = torch.from_numpy(no_castle_arr[tr_idx]).to(device=device)
        print(f"[data] Castling-free (hflip-safe) train fraction: {float(nc_tr.float().mean().item()) * 100.0:.1f}%")
    else:
        nc_tr = None

    w_va = torch.from_numpy(w_feats[val_idx]).to(device=device, dtype=torch.long)
    b_va = torch.from_numpy(b_feats[val_idx]).to(device=device, dtype=torch.long)
    s_va = torch.from_numpy(stm[val_idx]).to(device=device, dtype=torch.uint8)
    cp_va = torch.from_numpy(cp[val_idx]).to(device=device, dtype=torch.float32)
    wdl_va = torch.from_numpy(wdl[val_idx]).to(device=device, dtype=torch.float32)

    eval_k = float(args.eval_k)
    inv_eval_k = 1.0 / eval_k
    lam = float(args.wdl_lambda)
    inv_wscale = 1.0 / float(args.weight_scale)
    huber_beta = float(args.huber_beta)
    bce_weight = float(args.bce_weight)
    loss_kind = args.loss
    target_tr = lam * torch.sigmoid(cp_tr * inv_eval_k) + (1.0 - lam) * wdl_tr
    target_va = lam * torch.sigmoid(cp_va * inv_eval_k) + (1.0 - lam) * wdl_va

    def compute_loss(pred_cp: torch.Tensor, cp_t: torch.Tensor, wdl_t: torch.Tensor) -> torch.Tensor:
        if loss_kind == "wdl_mse":
            pred_wdl = torch.sigmoid(pred_cp * inv_eval_k)
            return torch.mean((pred_wdl - wdl_t) ** 2)
        if loss_kind == "wdl_bce":
            return F.binary_cross_entropy_with_logits(pred_cp * inv_eval_k, wdl_t)
        if loss_kind == "huber":
            return F.smooth_l1_loss(pred_cp * 0.01, cp_t * 0.01, beta=huber_beta)
        per = F.smooth_l1_loss(pred_cp * 0.01, cp_t * 0.01, beta=huber_beta, reduction="none")
        w = 1.0 / (1.0 + (cp_t * inv_wscale).square())
        h_loss = (w * per).sum() / w.sum()
        if loss_kind == "whuber":
            return h_loss
        b_loss = F.binary_cross_entropy_with_logits(pred_cp * inv_eval_k, wdl_t)
        return h_loss + bce_weight * b_loss

    # Quantization-aware bounds: guarantees c * w fits in i16!
    out_w_limit = min(127, 32767 // args.qa)
    if out_w_limit < 1:
        print(f"Error: --qa {args.qa} is too large to keep c*out_w within i16.", file=sys.stderr)
        return 2
    out_clamp = min(1.98, float(out_w_limit) / float(args.qb))
    ft_clamp = float(args.ft_clamp)

    model = NNUE(hl=args.hl, scale=float(args.scale)).to(device)
    model.clamp_weights_(ft_bound=ft_clamp, out_bound=out_clamp)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.min_lr)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = copy.deepcopy(model.state_dict())
    batch_size = min(args.batch_size, n_train)

    t_train0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n_train, device=device)
        tr_loss_sum = 0.0
        seen = 0
        t_ep0 = time.perf_counter()

        for start in range(0, n_train, batch_size):
            idx = order[start : start + batch_size]
            bs = idx.shape[0]
            wb = w_tr[idx]
            bb = b_tr[idx]
            if nc_tr is not None:
                flip = (torch.rand(bs, device=device) < 0.5) & nc_tr[idx]
                if bool(flip.any().item()):
                    fu = flip.unsqueeze(1)
                    wb = torch.where(fu, torch.where(wb >= PAD_IDX, wb, wb ^ 7), wb)
                    bb = torch.where(fu, torch.where(bb >= PAD_IDX, bb, bb ^ 7), bb)
            optimizer.zero_grad(set_to_none=True)
            pred_cp = model.forward_cp(wb, bb, s_tr[idx])
            loss = compute_loss(pred_cp, cp_tr[idx], target_tr[idx])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            optimizer.step()
            model.clamp_weights_(ft_bound=ft_clamp, out_bound=out_clamp)
            tr_loss_sum += float(loss.detach().item()) * bs
            seen += bs

        scheduler.step()
        tr_loss = tr_loss_sum / max(1, seen)

        model.eval()
        val_loss_sum = 0.0
        val_sq_cp_err = 0.0
        val_abs_eq_err = 0.0
        val_eq_seen = 0
        val_seen = 0
        with torch.no_grad():
            for start in range(0, n_val, args.batch_size):
                end = min(n_val, start + args.batch_size)
                bs = end - start
                cp_b = cp_va[start:end]
                pred_cp = model.forward_cp(w_va[start:end], b_va[start:end], s_va[start:end])
                v_loss = compute_loss(pred_cp, cp_b, target_va[start:end])
                if not torch.isfinite(v_loss):
                    raise RuntimeError(f"Non-finite validation loss at epoch {epoch}: {v_loss.item()}")
                val_loss_sum += float(v_loss.item()) * bs
                diff = pred_cp - cp_b
                val_sq_cp_err += float(torch.sum(diff * diff).item())
                eq_m = cp_b.abs() <= 300.0
                if bool(eq_m.any().item()):
                    val_abs_eq_err += float(torch.sum(diff[eq_m].abs()).item())
                    val_eq_seen += int(eq_m.sum().item())
                val_seen += bs

        val_loss = val_loss_sum / max(1, val_seen)
        val_cp_rmse = math.sqrt(val_sq_cp_err / max(1, val_seen))
        val_eq_mae = (val_abs_eq_err / val_eq_seen) if val_eq_seen > 0 else 0.0
        dt_ep = max(1e-6, time.perf_counter() - t_ep0)
        cur_lr = scheduler.get_last_lr()[0]
        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            marker = " *"

        if epoch == 1 or epoch == args.epochs or args.epochs <= 20 or epoch % max(1, args.epochs // 10) == 0 or marker:
            print(
                f"[ep {epoch:3d}/{args.epochs}] tr_loss={tr_loss:.6f} val_loss={val_loss:.6f} "
                f"val_cp_rmse={val_cp_rmse:.1f} eq_mae={val_eq_mae:.1f} lr={cur_lr:.2e} {n_train / dt_ep:.0f} pos/s{marker}"
            )

    dt_train = max(1e-6, time.perf_counter() - t_train0)
    print(
        f"[train] Finished {args.epochs} epochs in {dt_train:.2f}s "
        f"({(n_train * args.epochs) / dt_train:.0f} pos/s avg) | best_epoch={best_epoch} best_val_mse={best_val_loss:.6f}"
    )

    model.load_state_dict(best_state)
    model.eval()

    # Quantize & export .mfnn
    ft_w_q, ft_b_q, out_w_q, out_b_q = quantize_model(model, qa=args.qa, qb=args.qb)
    bytes_written = write_mfnn(
        args.out,
        hl=args.hl,
        qa=args.qa,
        qb=args.qb,
        scale=args.scale,
        ft_w_q=ft_w_q,
        ft_b_q=ft_b_q,
        out_w_q=out_w_q,
        out_b_q=out_b_q,
    )
    print(f"[export] Wrote {args.out} ({bytes_written} bytes)")

    # Re-read from disk to prove serialization integrity
    r_hl, r_qa, r_qb, r_scale, r_ft_w, r_ft_b, r_out_w, r_out_b = read_mfnn(args.out)
    assert (r_hl, r_qa, r_qb, r_scale) == (args.hl, args.qa, args.qb, args.scale)
    assert np.array_equal(r_ft_w, ft_w_q)
    assert np.array_equal(r_ft_b, ft_b_q)
    assert np.array_equal(r_out_w, out_w_q)
    assert r_out_b == out_b_q

    # Overflow safety check (mathematical upper bound for ANY <=32-piece position!)
    wc_bound = worst_case_32pc_acc_bound(r_ft_w, r_ft_b)
    if wc_bound > 32767:
        print(f"[WARN] Worst-case 32-piece |acc| bound {wc_bound} exceeds i16 max 32767!", file=sys.stderr)

    # Quantized-vs-float RMSE check on held-out validation split
    check_idx = val_idx[: min(len(val_idx), args.max_val_quant_check)]
    float_val_cp = eval_float_batch(model, w_feats[check_idx], b_feats[check_idx], stm[check_idx], device)
    quant_val_cp, q_stats = eval_quant_batch_i64(
        w_feats[check_idx], b_feats[check_idx], stm[check_idx],
        r_ft_w, r_ft_b, r_out_w, r_out_b, r_qa, r_qb, r_scale,
    )
    q_diff = quant_val_cp.astype(np.float64) - float_val_cp.astype(np.float64)
    q_rmse = float(np.sqrt(np.mean(q_diff ** 2)))
    q_max_abs = float(np.max(np.abs(q_diff)))
    val_cp_rmse_float = float(np.sqrt(np.mean((float_val_cp - cp[check_idx]) ** 2)))
    val_cp_rmse_quant = float(np.sqrt(np.mean((quant_val_cp - cp[check_idx]) ** 2)))

    print(
        f"[verify] Quant vs Float (n={len(check_idx)} val): rmse={q_rmse:.3f} cp, max_abs={q_max_abs:.3f} cp | "
        f"val_rmse_float={val_cp_rmse_float:.2f} cp, val_rmse_quant={val_cp_rmse_quant:.2f} cp"
    )
    print(
        f"[verify] Ranges: acc_i16=[{q_stats['acc_min']}, {q_stats['acc_max']}] (wc_32pc_abs<={wc_bound}), "
        f"cw_i16=[{q_stats['cw_min']}, {q_stats['cw_max']}], prod_i32=[{q_stats['prod_min']}, {q_stats['prod_max']}]"
    )
    if q_stats["acc_min"] < -32768 or q_stats["acc_max"] > 32767:
        raise OverflowError("Validation accumulator overflowed i16!")
    if q_stats["cw_min"] < -32768 or q_stats["cw_max"] > 32767:
        raise OverflowError("Validation c*w overflowed i16!")

    # Exact 5-position reference table verified with scalar pure-Python i64 evaluator
    ref_indices = pick_reference_indices(val_idx, stm, k=5)
    ref_table: list[dict[str, Any]] = []
    print("\n=== 5-POSITION RUST PARITY REFERENCE TABLE ===")
    for rank_i, gi in enumerate(ref_indices, start=1):
        fen = fens[gi]
        aw = [int(x) for x in w_feats[gi].tolist() if int(x) != PAD_IDX]
        ab = [int(x) for x in b_feats[gi].tolist() if int(x) != PAD_IDX]
        s = int(stm[gi])
        f_cp = float(eval_float_batch(model, w_feats[gi : gi + 1], b_feats[gi : gi + 1], stm[gi : gi + 1], device)[0])
        q_cp, r_stats = eval_quant_scalar_i64(aw, ab, s, r_ft_w, r_ft_b, r_out_w, r_out_b, r_qa, r_qb, r_scale)
        # Cross-check scalar reference against vectorized evaluator
        q_vec, _ = eval_quant_batch_i64(
            w_feats[gi : gi + 1], b_feats[gi : gi + 1], stm[gi : gi + 1],
            r_ft_w, r_ft_b, r_out_w, r_out_b, r_qa, r_qb, r_scale,
        )
        assert q_cp == int(q_vec[0]), f"Scalar vs vector mismatch: {q_cp} != {int(q_vec[0])}"
        entry = {
            "index": rank_i,
            "fen": fen,
            "stm": "w" if s == 0 else "b",
            "teacher_cp": float(cp[gi]),
            "float_cp": round(f_cp, 4),
            "quant_i64_cp": int(q_cp),
            "sum_i64": int(r_stats["sum_i64"]),
            "active_w": aw,
            "active_b": ab,
        }
        ref_table.append(entry)
        print(
            f"  [{rank_i}] stm={entry['stm']} teacher={entry['teacher_cp']:+6.0f} "
            f"float={entry['float_cp']:+8.2f} quant_i64={entry['quant_i64_cp']:+5d} | {fen}"
        )
        print(f"      active_w ({len(aw)}): {aw}")
        print(f"      active_b ({len(ab)}): {ab}")

    if not args.no_meta:
        meta_path = args.out.with_suffix(args.out.suffix + ".meta.json")
        meta = {
            "format": "MFNN",
            "version": MFNN_VERSION,
            "mfnn_path": str(args.out),
            "mfnn_bytes": bytes_written,
            "architecture": {
                "input_features": 768,
                "hl": args.hl,
                "perspectives": 2,
                "activation": "SCReLU",
                "qa": args.qa,
                "qb": args.qb,
                "scale": args.scale,
                "exact_integer_formula": EXACT_INT_FORMULA,
            },
            "training": {
                "data": str(args.data),
                "total_positions": n_total,
                "train_positions": n_train,
                "val_positions": n_val,
                "epochs": args.epochs,
                "best_epoch": best_epoch,
                "batch_size": batch_size,
                "lr": args.lr,
                "min_lr": args.min_lr,
                "weight_decay": args.weight_decay,
                "eval_k": eval_k,
                "wdl_lambda": lam,
                "ft_clamp": ft_clamp,
                "out_clamp": out_clamp,
                "seed": random_seed,
                "device": str(device),
                "train_seconds": round(dt_train, 3),
                "avg_pos_per_sec": round((n_train * args.epochs) / dt_train, 1),
            },
            "metrics": {
                "best_val_wdl_mse": best_val_loss,
                "val_cp_rmse_float": val_cp_rmse_float,
                "val_cp_rmse_quant": val_cp_rmse_quant,
                "quant_vs_float_rmse_cp": q_rmse,
                "quant_vs_float_max_abs_cp": q_max_abs,
                "worst_case_32pc_acc_bound": wc_bound,
                "val_ranges": q_stats,
                "out_bias_i32": int(r_out_b),
            },
            "reference_positions": ref_table,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"\n[export] Wrote metadata JSON: {meta_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
