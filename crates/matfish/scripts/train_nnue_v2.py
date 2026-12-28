#!/usr/bin/env python3
"""GPU PyTorch trainer & .mfnn v2 exporter for matfish's clean-room NNUE v2.

Architecture (MFNN v2):
    - Input:  (KING_BUCKETS * 768 -> HL) x 2 perspectives with horizontal king mirroring
              When a perspective's own king is on files e..h (file >= 4), all squares
              in that perspective are mirrored horizontally (`sq ^ 7`) so own king is
              always on files a..d.
      King bucket (from own perspective, after vertical flip for Black & file mirror):
              0: rank == 0 and file <= 1   (a1, b1 / h1, g1 castled wing)
              1: rank == 0 and file >= 2   (c1, d1 / f1, e1 back-rank center)
              2: rank in (1, 2)            (2nd-3rd rank shelter / slightly lifted)
              3: rank >= 3                 (active / exposed king)
    - PSQT:   direct (768 -> OUT_BUCKETS) per-perspective skip table (unbucketed by king)
              quantized as `i16` at scale `PSQT_Q = 8` (0.125 cp resolution, +-4095 cp/piece).
    - Output: OUT_BUCKETS = 8 material buckets:
              `bucket = min(7, max(0, (piece_count - 2) // 4))`
              Each bucket has `out_weight[bucket][2 * HL]` (i16) and `out_bias[bucket]` (i32).

Exact .mfnn v2 binary layout (little-endian):
    Header (32 bytes):
        magic:        4 bytes  b"MFNN"
        version:      u32      2
        hl:           u32      hidden layer width (multiple of 16, <= 512)
        king_buckets: u32      4
        out_buckets:  u32      8
        qa:           u32      255
        qb:           u32      64
        scale:        u32      400
    Payload:
        ft_weight:    [king_buckets * 768 * hl] i16   row-major [bucket * 768 + feat][j]
        ft_bias:      [hl]                      i16
        out_weight:   [out_buckets * 2 * hl]    i16   row-major [b][stm_0..hl-1, ntm_0..hl-1]
        out_bias:     [out_buckets]             i32
        psqt_weight:  [768 * out_buckets]       i16   row-major [feat][b], round(w_cp * 8)

Exact quantized integer evaluation formula (matches Rust bit-for-bit):
    sum_i64 = sum_{j=0..hl-1} ((clamp(acc_stm[j],0,QA)*ow_s[j])*clamp(acc_stm[j],0,QA)
                             + (clamp(acc_ntm[j],0,QA)*ow_n[j])*clamp(acc_ntm[j],0,QA))
    nn_cp   = ((sum_i64 / QA) + out_bias[b]) * SCALE / (QA * QB)   [trunc-div toward 0]
    psqt_cp = (sum_i32(psqt_stm[b]) - sum_i32(psqt_ntm[b])) / (2 * 8) [trunc-div toward 0]
    eval_cp = nn_cp + psqt_cp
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
MFNN_V2_VERSION = 2
KING_BUCKETS = 4
OUT_BUCKETS = 8
PSQT_Q = 8
DEFAULT_QA = 255
DEFAULT_QB = 64
DEFAULT_SCALE = 400
MAX_ACTIVE = 32
PAD_BASE = 768
PAD_V2 = KING_BUCKETS * 768  # 3072

PIECE_MAP = {
    "P": (0, 0), "N": (0, 1), "B": (0, 2), "R": (0, 3), "Q": (0, 4), "K": (0, 5),
    "p": (1, 0), "n": (1, 1), "b": (1, 2), "r": (1, 3), "q": (1, 4), "k": (1, 5),
}


def king_bucket_and_mirror(king_sq_persp: int) -> tuple[int, int]:
    """Return (bucket in 0..3, hflip_mask 0 or 7) from perspective king square."""
    rank = king_sq_persp >> 3
    file_ = king_sq_persp & 7
    mirror = 7 if file_ >= 4 else 0
    mf = file_ ^ mirror
    if rank == 0:
        bucket = 0 if mf <= 1 else 1
    elif rank <= 2:
        bucket = 2
    else:
        bucket = 3
    return bucket, mirror


def output_bucket(piece_count: int) -> int:
    return min(OUT_BUCKETS - 1, max(0, (piece_count - 2) // 4))


def trunc_div_int(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def np_trunc_div_i64(a: np.ndarray, b: int) -> np.ndarray:
    return np.sign(a) * (np.abs(a) // b)


def fen_to_features_v2(
    fen: str,
) -> tuple[list[int], list[int], list[int], list[int], int, int]:
    """Return (ft_w, ft_b, psqt_w, psqt_b, stm, out_bucket)."""
    parts = fen.split()
    if len(parts) < 2:
        raise ValueError(f"Invalid FEN: {fen!r}")
    ranks = parts[0].split("/")
    if len(ranks) != 8:
        raise ValueError(f"Invalid FEN ranks: {fen!r}")

    pieces: list[tuple[int, int, int]] = []
    wk_sq = -1
    bk_sq = -1
    for r_idx, rank_str in enumerate(ranks):
        r = 7 - r_idx
        f = 0
        for ch in rank_str:
            if ch.isdigit():
                f += int(ch)
            else:
                color, pt = PIECE_MAP[ch]
                sq = r * 8 + f
                pieces.append((color, pt, sq))
                if pt == 5:
                    if color == 0:
                        wk_sq = sq
                    else:
                        bk_sq = sq
                f += 1
        if f != 8:
            raise ValueError(f"Invalid FEN rank width: {fen!r}")

    if wk_sq < 0 or bk_sq < 0:
        raise ValueError(f"Missing king in FEN: {fen!r}")
    if len(pieces) > MAX_ACTIVE:
        raise ValueError(f"More than {MAX_ACTIVE} pieces in FEN: {fen!r}")

    wb, wm = king_bucket_and_mirror(wk_sq)
    bb, bm = king_bucket_and_mirror(bk_sq ^ 56)

    ft_w: list[int] = []
    ft_b: list[int] = []
    psqt_w: list[int] = []
    psqt_b: list[int] = []
    for color, pt, sq in pieces:
        pw = color * 384 + pt * 64 + sq
        pb = (color ^ 1) * 384 + pt * 64 + (sq ^ 56)
        psqt_w.append(pw)
        psqt_b.append(pb)
        ft_w.append(wb * 768 + color * 384 + pt * 64 + (sq ^ wm))
        ft_b.append(bb * 768 + (color ^ 1) * 384 + pt * 64 + ((sq ^ 56) ^ bm))

    stm = 0 if parts[1] == "w" else 1
    return ft_w, ft_b, psqt_w, psqt_b, stm, output_bucket(len(pieces))


def base_to_v2_arrays(
    w_base: np.ndarray,
    b_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized conversion from unbucketed 768-feature NPZ arrays to v2 arrays!

    Returns (ft_w_v2, ft_b_v2, out_bucket) directly on CPU in < 1 second for 4M rows.
    """
    n = w_base.shape[0]
    piece_count = (w_base < PAD_BASE).sum(axis=1)
    ob = np.clip((piece_count - 2) // 4, 0, OUT_BUCKETS - 1).astype(np.uint8)

    def convert_side(feats: np.ndarray) -> np.ndarray:
        # Own king feature is color_rel=0, pt=5 -> feature index in [320, 383]
        is_own_k = (feats >= 320) & (feats < 384)
        k_pos = is_own_k.argmax(axis=1)
        k_feat = feats[np.arange(n), k_pos]
        k_sq = (k_feat - 320).astype(np.int32)
        kr = k_sq >> 3
        kf = k_sq & 7
        mirror = np.where(kf >= 4, 7, 0).astype(np.int16)
        mf = kf ^ mirror
        bucket = np.where(kr == 0, np.where(mf <= 1, 0, 1), np.where(kr <= 2, 2, 3)).astype(np.int16)
        is_pad = feats >= PAD_BASE
        out = bucket[:, None] * 768 + (feats ^ mirror[:, None])
        out = np.where(is_pad, PAD_V2, out).astype(np.int16)
        return out

    return convert_side(w_base), convert_side(b_base), ob


def load_tsv_or_npz(data_path: Path, cache_npz: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Reuse train_nnue.py's packed base NPZ format (768 features) for speed & compatibility."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import train_nnue as tn
    w_base, b_base, stm, cp, _wdl, fens = tn.load_dataset(data_path, cache_npz=cache_npz)
    return w_base, b_base, stm, cp, fens


class NNUEv2(nn.Module):
    """(4*768 -> HL) x 2 + PSQT(768 -> 8) -> 8 material output buckets."""

    def __init__(self, hl: int = 256, scale: float = float(DEFAULT_SCALE)) -> None:
        super().__init__()
        self.hl = hl
        self.scale = scale
        self.ft_weight = nn.Parameter(torch.empty(PAD_V2, hl))
        self.ft_bias = nn.Parameter(torch.zeros(hl))
        self.out_weight = nn.Parameter(torch.empty(OUT_BUCKETS, 2 * hl))
        self.out_bias = nn.Parameter(torch.zeros(OUT_BUCKETS))
        # Store PSQT in normalized units (multiplied by self.scale in forward_cp)
        # so AdamW lr matches ft_weight cleanly instead of moving ~0.002 cp/step!
        self.psqt_weight = nn.Parameter(torch.zeros(768, OUT_BUCKETS))
        self.register_buffer("zero_ft", torch.zeros(1, hl), persistent=False)
        self.register_buffer("zero_psqt", torch.zeros(1, OUT_BUCKETS), persistent=False)

        nn.init.normal_(self.ft_weight, mean=0.0, std=0.5 / math.sqrt(32.0))
        nn.init.constant_(self.ft_bias, 0.0)
        nn.init.normal_(self.out_weight, mean=0.0, std=1.0 / math.sqrt(2.0 * hl))
        nn.init.constant_(self.out_bias, 0.0)

    def forward_cp(
        self,
        ft_w: torch.Tensor,
        ft_b: torch.Tensor,
        psqt_w: torch.Tensor,
        psqt_b: torch.Tensor,
        stm: torch.Tensor,
        ob: torch.Tensor,
    ) -> torch.Tensor:
        w_pad = torch.cat([self.ft_weight, self.zero_ft], dim=0)
        acc_w = F.embedding_bag(ft_w, w_pad, mode="sum") + self.ft_bias
        acc_b = F.embedding_bag(ft_b, w_pad, mode="sum") + self.ft_bias

        is_b = (stm == 1).unsqueeze(1)
        acc_stm = torch.where(is_b, acc_b, acc_w)
        acc_ntm = torch.where(is_b, acc_w, acc_b)

        s_stm = torch.clamp(acc_stm, 0.0, 1.0).square()
        s_ntm = torch.clamp(acc_ntm, 0.0, 1.0).square()
        hidden = torch.cat([s_stm, s_ntm], dim=1)

        ob_l = ob.long()
        ow = self.out_weight[ob_l]
        obias = self.out_bias[ob_l]
        nn_cp = ((hidden * ow).sum(dim=1) + obias) * self.scale

        p_pad = torch.cat([self.psqt_weight, self.zero_psqt], dim=0)
        pw = F.embedding_bag(psqt_w, p_pad, mode="sum")
        pb = F.embedding_bag(psqt_b, p_pad, mode="sum")
        p_stm = torch.where(is_b, pb, pw)
        p_ntm = torch.where(is_b, pw, pb)
        # Gather selected output bucket (difference preserves opposite-sign material values!)
        idx_b = ob_l.unsqueeze(1)
        psqt_cp = (p_stm.gather(1, idx_b) - p_ntm.gather(1, idx_b)).squeeze(1) * (0.5 * self.scale)
        return nn_cp + psqt_cp

    @torch.no_grad()
    def clamp_weights_(self, ft_bound: float, out_bound: float, bias_bound: float = 10.0) -> None:
        self.ft_weight.clamp_(-ft_bound, ft_bound)
        self.ft_bias.clamp_(-ft_bound, ft_bound)
        self.out_weight.clamp_(-out_bound, out_bound)
        self.out_bias.clamp_(-bias_bound, bias_bound)
        self.psqt_weight.clamp_(-8.5, 8.5)


def quantize_v2(
    model: NNUEv2,
    qa: int = DEFAULT_QA,
    qb: int = DEFAULT_QB,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ft_w = model.ft_weight.detach().float().cpu().numpy()
    ft_b = model.ft_bias.detach().float().cpu().numpy()
    out_w = model.out_weight.detach().float().cpu().numpy()
    out_b = model.out_bias.detach().float().cpu().numpy()
    psqt_w = model.psqt_weight.detach().float().cpu().numpy() * model.scale

    out_w_limit = min(127, 32767 // qa)
    ft_w_q = np.clip(np.rint(ft_w * qa), -32767, 32767).astype(np.int16)
    ft_b_q = np.clip(np.rint(ft_b * qa), -32767, 32767).astype(np.int16)
    out_w_q = np.clip(np.rint(out_w * qb), -out_w_limit, out_w_limit).astype(np.int16)
    out_b_q = np.clip(np.rint(out_b * qa * qb), -2_000_000_000, 2_000_000_000).astype(np.int32)
    psqt_q = np.clip(np.rint(psqt_w * PSQT_Q), -32767, 32767).astype(np.int16)
    return ft_w_q, ft_b_q, out_w_q, out_b_q, psqt_q


def expected_v2_bytes(hl: int, king_buckets: int = KING_BUCKETS, out_buckets: int = OUT_BUCKETS) -> int:
    return (
        32
        + king_buckets * 768 * hl * 2
        + hl * 2
        + out_buckets * 2 * hl * 2
        + out_buckets * 4
        + 768 * out_buckets * 2
    )


def write_mfnn_v2(
    path: Path,
    hl: int,
    qa: int,
    qb: int,
    scale: int,
    ft_w_q: np.ndarray,
    ft_b_q: np.ndarray,
    out_w_q: np.ndarray,
    out_b_q: np.ndarray,
    psqt_q: np.ndarray,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<4sIIIIIII", MFNN_MAGIC, MFNN_V2_VERSION, hl, KING_BUCKETS, OUT_BUCKETS, qa, qb, scale
    )
    with path.open("wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(ft_w_q, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(ft_b_q, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(out_w_q, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(out_b_q, dtype="<i4").tobytes())
        f.write(np.ascontiguousarray(psqt_q, dtype="<i2").tobytes())
    exp = expected_v2_bytes(hl)
    actual = path.stat().st_size
    if actual != exp:
        raise RuntimeError(f".mfnn v2 byte size mismatch: wrote {actual}, expected {exp}")
    return actual


def eval_quant_scalar_v2(
    ft_w: list[int],
    ft_b: list[int],
    psqt_w: list[int],
    psqt_b: list[int],
    stm: int,
    ob: int,
    ft_w_q: np.ndarray,
    ft_b_q: np.ndarray,
    out_w_q: np.ndarray,
    out_b_q: np.ndarray,
    psqt_q: np.ndarray,
    qa: int,
    qb: int,
    scale: int,
) -> int:
    hl = ft_b_q.shape[0]
    acc_w = [int(ft_b_q[j]) for j in range(hl)]
    acc_b = [int(ft_b_q[j]) for j in range(hl)]
    for f in ft_w:
        row = ft_w_q[f]
        for j in range(hl):
            acc_w[j] += int(row[j])
    for f in ft_b:
        row = ft_w_q[f]
        for j in range(hl):
            acc_b[j] += int(row[j])

    acc_stm, acc_ntm = (acc_w, acc_b) if stm == 0 else (acc_b, acc_w)
    ow_s = out_w_q[ob, :hl]
    ow_n = out_w_q[ob, hl:]
    sum_i64 = 0
    for j in range(hl):
        c_s = min(max(acc_stm[j], 0), qa)
        sum_i64 += (c_s * int(ow_s[j])) * c_s
        c_n = min(max(acc_ntm[j], 0), qa)
        sum_i64 += (c_n * int(ow_n[j])) * c_n

    nn_num = (trunc_div_int(sum_i64, qa) + int(out_b_q[ob])) * scale
    nn_cp = trunc_div_int(nn_num, qa * qb)

    ps_w = sum(int(psqt_q[f, ob]) for f in psqt_w)
    ps_b = sum(int(psqt_q[f, ob]) for f in psqt_b)
    ps_tot = (ps_w - ps_b) if stm == 0 else (ps_b - ps_w)
    psqt_cp = trunc_div_int(ps_tot, 2 * PSQT_Q)
    return nn_cp + psqt_cp


def main() -> int:
    p = argparse.ArgumentParser(description="Train matfish NNUE v2 (king-bucketed + PSQT + out buckets).")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache-npz", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hl", type=int, default=256)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--eval-k", type=float, default=350.0)
    p.add_argument("--huber-beta", type=float, default=0.75)
    p.add_argument("--weight-scale", type=float, default=400.0)
    p.add_argument("--bce-weight", type=float, default=2.0)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v2] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    t0 = time.perf_counter()
    w_base, b_base, stm, cp, fens = load_tsv_or_npz(args.data, cache_npz=args.cache_npz)
    ft_w, ft_b, ob = base_to_v2_arrays(w_base, b_base)
    n_total = len(cp)
    print(f"[v2] Loaded & bucketed {n_total} positions in {time.perf_counter() - t0:.2f}s | ob hist={np.bincount(ob, minlength=8).tolist()}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_total)
    n_val = max(1, int(round(n_total * args.val_frac)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    n_train = len(tr_idx)

    # Keep packed int16 arrays in RAM if >3M rows? 4M * 32 * 4 * 2 bytes = 1.0 GB in int16!
    # In int64 on GPU, 4M * 32 * 4 * 8 bytes = 4.1 GB -> fits easily in 8 GB RTX 3060 Ti VRAM!
    # Even better: keep int16 on GPU (1.0 GB VRAM!) and cast each batch to long!
    ft_w_tr = torch.from_numpy(ft_w[tr_idx]).to(device, dtype=torch.int16)
    ft_b_tr = torch.from_numpy(ft_b[tr_idx]).to(device, dtype=torch.int16)
    pw_tr = torch.from_numpy(w_base[tr_idx]).to(device, dtype=torch.int16)
    pb_tr = torch.from_numpy(b_base[tr_idx]).to(device, dtype=torch.int16)
    s_tr = torch.from_numpy(stm[tr_idx]).to(device, dtype=torch.uint8)
    ob_tr = torch.from_numpy(ob[tr_idx]).to(device, dtype=torch.uint8)
    cp_tr = torch.from_numpy(cp[tr_idx]).to(device, dtype=torch.float32)

    ft_w_va = torch.from_numpy(ft_w[val_idx]).to(device, dtype=torch.int16)
    ft_b_va = torch.from_numpy(ft_b[val_idx]).to(device, dtype=torch.int16)
    pw_va = torch.from_numpy(w_base[val_idx]).to(device, dtype=torch.int16)
    pb_va = torch.from_numpy(b_base[val_idx]).to(device, dtype=torch.int16)
    s_va = torch.from_numpy(stm[val_idx]).to(device, dtype=torch.uint8)
    ob_va = torch.from_numpy(ob[val_idx]).to(device, dtype=torch.uint8)
    cp_va = torch.from_numpy(cp[val_idx]).to(device, dtype=torch.float32)

    inv_k = 1.0 / float(args.eval_k)
    inv_ws = 1.0 / float(args.weight_scale)
    beta = float(args.huber_beta)
    bce_w = float(args.bce_weight)
    tgt_va = torch.sigmoid(cp_va * inv_k)

    def compute_loss(pred_cp: torch.Tensor, cb: torch.Tensor, tb: torch.Tensor) -> torch.Tensor:
        per = F.smooth_l1_loss(pred_cp * 0.01, cb * 0.01, beta=beta, reduction="none")
        w = 1.0 / (1.0 + (cb * inv_ws).square())
        h_loss = (w * per).sum() / w.sum()
        b_loss = F.binary_cross_entropy_with_logits(pred_cp * inv_k, tb)
        return h_loss + bce_w * b_loss

    model = NNUEv2(hl=args.hl, scale=float(DEFAULT_SCALE)).to(device)
    out_clamp = min(1.98, float(min(127, 32767 // DEFAULT_QA)) / float(DEFAULT_QB))
    ft_clamp = 1.98
    model.clamp_weights_(ft_clamp, out_clamp)

    # Separate weight decay: zero WD on PSQT (piece material values shouldn't decay to 0)
    opt = torch.optim.AdamW([
        {"params": [model.ft_weight, model.ft_bias, model.out_weight, model.out_bias], "weight_decay": args.weight_decay},
        {"params": [model.psqt_weight], "weight_decay": 0.0},
    ], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.min_lr)

    best_val = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    bs = min(args.batch_size, n_train)

    t_train0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n_train, device=device)
        tr_sum = 0.0
        seen = 0
        t_ep0 = time.perf_counter()
        for start in range(0, n_train, bs):
            idx = order[start : start + bs]
            n_b = idx.shape[0]
            cb = cp_tr[idx]
            tb = torch.sigmoid(cb * inv_k)
            opt.zero_grad(set_to_none=True)
            pred = model.forward_cp(
                ft_w_tr[idx].long(), ft_b_tr[idx].long(),
                pw_tr[idx].long(), pb_tr[idx].long(),
                s_tr[idx], ob_tr[idx],
            )
            loss = compute_loss(pred, cb, tb)
            loss.backward()
            opt.step()
            model.clamp_weights_(ft_clamp, out_clamp)
            tr_sum += float(loss.detach().item()) * n_b
            seen += n_b
        sched.step()

        model.eval()
        v_sum = 0.0
        sq_err = 0.0
        eq_err = 0.0
        eq_n = 0
        v_seen = 0
        with torch.no_grad():
            for start in range(0, n_val, 8192):
                end = min(n_val, start + 8192)
                cb = cp_va[start:end]
                pred = model.forward_cp(
                    ft_w_va[start:end].long(), ft_b_va[start:end].long(),
                    pw_va[start:end].long(), pb_va[start:end].long(),
                    s_va[start:end], ob_va[start:end],
                )
                vl = compute_loss(pred, cb, tgt_va[start:end])
                nb = end - start
                v_sum += float(vl.item()) * nb
                diff = pred - cb
                sq_err += float(torch.sum(diff * diff).item())
                em = cb.abs() <= 300.0
                if bool(em.any().item()):
                    eq_err += float(torch.sum(diff[em].abs()).item())
                    eq_n += int(em.sum().item())
                v_seen += nb

        v_loss = v_sum / v_seen
        v_rmse = math.sqrt(sq_err / v_seen)
        v_eq = (eq_err / eq_n) if eq_n else 0.0
        dt_ep = max(1e-6, time.perf_counter() - t_ep0)
        mark = ""
        if v_loss < best_val:
            best_val = v_loss
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            mark = " *"
        if ep == 1 or ep == args.epochs or ep % 5 == 0 or mark:
            print(
                f"[v2 ep {ep:3d}/{args.epochs}] tr={tr_sum/seen:.6f} val={v_loss:.6f} "
                f"rmse={v_rmse:.1f} eq_mae={v_eq:.1f} lr={sched.get_last_lr()[0]:.2e} {n_train/dt_ep:.0f} pos/s{mark}",
                flush=True,
            )

    dt_train = time.perf_counter() - t_train0
    model.load_state_dict(best_state)
    model.eval()
    ft_wq, ft_bq, out_wq, out_bq, psqt_q = quantize_v2(model, DEFAULT_QA, DEFAULT_QB)
    bytes_w = write_mfnn_v2(
        args.out, args.hl, DEFAULT_QA, DEFAULT_QB, DEFAULT_SCALE,
        ft_wq, ft_bq, out_wq, out_bq, psqt_q,
    )
    print(f"[v2] Done in {dt_train:.1f}s | best_ep={best_ep} best_val={best_val:.6f} | wrote {args.out} ({bytes_w} B)")

    # Write 5-position Rust parity metadata
    refs: list[dict[str, Any]] = []
    for k in range(5):
        gi = int(val_idx[k])
        fen = fens[gi]
        afw, afb, apw, apb, s, o = fen_to_features_v2(fen)
        q_cp = eval_quant_scalar_v2(
            afw, afb, apw, apb, s, o, ft_wq, ft_bq, out_wq, out_bq, psqt_q,
            DEFAULT_QA, DEFAULT_QB, DEFAULT_SCALE,
        )
        refs.append({"index": k + 1, "fen": fen, "stm": "w" if s == 0 else "b", "out_bucket": o, "quant_i64_cp": q_cp, "teacher_cp": float(cp[gi])})
        print(f"  [ref {k+1}] ob={o} teacher={cp[gi]:+6.0f} quant={q_cp:+5d} | {fen}")

    meta_path = args.out.with_suffix(args.out.suffix + ".meta.json")
    meta_path.write_text(json.dumps({
        "format": "MFNN",
        "version": MFNN_V2_VERSION,
        "hl": args.hl,
        "king_buckets": KING_BUCKETS,
        "out_buckets": OUT_BUCKETS,
        "psqt_q": PSQT_Q,
        "qa": DEFAULT_QA,
        "qb": DEFAULT_QB,
        "scale": DEFAULT_SCALE,
        "bytes": bytes_w,
        "data": str(args.data),
        "n_total": n_total,
        "epochs": args.epochs,
        "best_epoch": best_ep,
        "best_val_loss": best_val,
        "train_seconds": round(dt_train, 2),
        "reference_positions": refs,
    }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
