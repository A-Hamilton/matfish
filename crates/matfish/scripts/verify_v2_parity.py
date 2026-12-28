#!/usr/bin/env python3
"""Verify exact centipawn parity between a trained `.mfnn` v2 network and the Rust engine."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import gen_nnue_data as gd  # noqa: E402
import train_nnue_v2 as tv2  # noqa: E402


def parse_args() -> argparse.Namespace:
    repo_root = SCRIPTS_DIR.parents[2]
    default_engine = repo_root / "target" / "release" / (
        "matfish.exe" if sys.platform == "win32" else "matfish"
    )
    p = argparse.ArgumentParser(
        description="Verify exact centipawn parity for a .mfnn v2 network against matfish."
    )
    p.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to a .mfnn v2 binary (with matching .meta.json beside it).",
    )
    p.add_argument(
        "--engine",
        type=Path,
        default=default_engine,
        help="Path to the compiled matfish UCI executable.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    model_path: Path = args.model.resolve()
    meta_path = model_path.with_suffix(model_path.suffix + ".meta.json")
    engine_path: Path = args.engine.resolve()

    if not model_path.is_file():
        print(f"Error: model file not found: {model_path}", file=sys.stderr)
        return 2
    if not engine_path.is_file():
        print(f"Error: engine binary not found: {engine_path}", file=sys.stderr)
        return 2

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    data = model_path.read_bytes()
    _magic, _ver, hl, kb, ob, qa, qb, scale = struct.unpack_from("<4sIIIIIII", data, 0)
    off = 32
    ft_w = np.frombuffer(data, dtype="<i2", count=kb * 768 * hl, offset=off).reshape(kb * 768, hl)
    off += kb * 768 * hl * 2
    ft_b = np.frombuffer(data, dtype="<i2", count=hl, offset=off)
    off += hl * 2
    out_w = np.frombuffer(data, dtype="<i2", count=ob * 2 * hl, offset=off).reshape(ob, 2 * hl)
    off += ob * 2 * hl * 2
    out_b = np.frombuffer(data, dtype="<i4", count=ob, offset=off)
    off += ob * 4
    psqt = np.frombuffer(data, dtype="<i2", count=768 * ob, offset=off).reshape(768, ob)
    if off + 768 * ob * 2 != len(data):
        raise ValueError(f"Unexpected .mfnn v2 byte size: {len(data)}")

    print(f"Loaded v2: hl={hl} kb={kb} ob={ob} qa={qa} qb={qb} scale={scale} bytes={len(data)}")
    print("PSQT learned piece values (avg over 64 sq, opening vs endgame bucket):")
    for pt, nm in [(0, "P"), (1, "N"), (2, "B"), (3, "R"), (4, "Q")]:
        o_v = psqt[pt * 64 : (pt + 1) * 64, ob - 1].mean() / tv2.PSQT_Q
        e_v = psqt[pt * 64 : (pt + 1) * 64, 0].mean() / tv2.PSQT_Q
        print(f"  {nm}: opening={o_v:+6.1f} cp | endgame={e_v:+6.1f} cp")

    proc = subprocess.Popen(
        [str(engine_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(
        "uci\n"
        "setoption name UseNNUE value true\n"
        f"setoption name EvalFile value {model_path}\n"
        "setoption name UseTB value false\n"
        "isready\n"
    )
    proc.stdin.flush()
    while "readyok" not in proc.stdout.readline():
        pass

    test_fens = [r["fen"] for r in meta.get("reference_positions", [])]
    test_fens += [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "4k3/8/8/8/8/8/4K3/4R2q w - - 0 1",
    ]
    for fen in test_fens:
        proc.stdin.write(f"ucinewgame\nposition fen {fen}\ngo depth 1\n")
        proc.stdin.flush()
        bm = sc = None
        while True:
            line = proc.stdout.readline()
            if " score cp " in line:
                toks = line.split()
                sc = int(toks[toks.index("cp") + 1])
            elif " score mate " in line:
                toks = line.split()
                sc = f"M{toks[toks.index('mate') + 1]}"
            if line.startswith("bestmove"):
                bm = line.split()[1]
                break
        board = gd.Board.from_fen(fen)
        py_before = tv2.eval_quant_scalar_v2(
            *tv2.fen_to_features_v2(fen), ft_w, ft_b, out_w, out_b, psqt, qa, qb, scale
        )
        after_ok = ""
        if bm and bm not in ("(none)", "0000") and isinstance(sc, int):
            board.push(board.parse_uci(bm))
            py_after = -tv2.eval_quant_scalar_v2(
                *tv2.fen_to_features_v2(board.to_fen()),
                ft_w,
                ft_b,
                out_w,
                out_b,
                psqt,
                qa,
                qb,
                scale,
            )
            after_ok = f" | py_after={py_after:+5d} diff={sc - py_after:+d}"
        print(f"  py_before={py_before:+5d} | rust_d1={str(sc):>5s} ({bm}){after_ok} | {fen[:36]}")

    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.wait(timeout=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
