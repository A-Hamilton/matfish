#!/usr/bin/env python3
"""Fast parallel UCI match runner with Elo delta, 95% CI, and LOS."""
import argparse
import concurrent.futures
import math
import subprocess
import time

OPENINGS = [
    ["e2e4", "e7e5", "g1f3", "b8c6"],
    ["e2e4", "c7c5", "g1f3", "d7d6"],
    ["e2e4", "e7e6", "d2d4", "d7d5"],
    ["e2e4", "c7c6", "d2d4", "d7d5"],
    ["e2e4", "e7e5", "f1b5", "a7a6"],
    ["e2e4", "e7e5", "f1c4", "g8f6"],
    ["d2d4", "d7d5", "c2c4", "e7e6"],
    ["d2d4", "d7d5", "c2c4", "c7c6"],
    ["d2d4", "g8f6", "c2c4", "g7g6"],
    ["d2d4", "g8f6", "c2c4", "e7e6"],
    ["d2d4", "f7f5", "g2g3", "g8f6"],
    ["c2c4", "e7e5", "b1c3", "g8f6"],
    ["c2c4", "g8f6", "b1c3", "e7e6"],
    ["g1f3", "d7d5", "d2d4", "g8f6"],
    ["g1f3", "g8f6", "c2c4", "c7c5"],
    ["e2e4", "d7d5", "e4d5", "d8d5"],
    ["e2e4", "d7d6", "d2d4", "g8f6"],
    ["e2e4", "g7g6", "d2d4", "f8g7"],
    ["d2d4", "d7d5", "g1f3", "g8f6", "c1f4", "c7c5"],
    ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "d7d5"],
    ["e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "d7d6"],
    ["c2c4", "c7c5", "g1f3", "g8f6", "b1c3", "b8c6"],
    ["b2b3", "e7e5", "c1b2", "b8c6"],
]


def parse_opts(items):
    opts = []
    for item in items:
        k, v = item.split("=", 1)
        opts.append((k.strip(), v.strip()))
    return opts


def start_engine(path, opts):
    proc = subprocess.Popen(
        [path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )

    def send(cmd):
        proc.stdin.write(cmd + "\n")
        proc.stdin.flush()

    def wait_for(tok):
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{path} exited waiting for {tok}")
            if tok in line:
                return line.strip()

    send("uci")
    wait_for("uciok")
    for k, v in opts:
        send(f"setoption name {k} value {v}")
    send("isready")
    wait_for("readyok")
    return proc, send


def play_one(args):
    a_path, a_opts, b_path, b_opts, op, a_white, go_cmd, max_plies, win_adj = args
    w_path, w_opts = (a_path, a_opts) if a_white else (b_path, b_opts)
    b_path2, b_opts2 = (b_path, b_opts) if a_white else (a_path, a_opts)
    wp, ws = start_engine(w_path, w_opts)
    bp, bs = start_engine(b_path2, b_opts2)
    moves = list(op)
    last_score = (None, None)
    win_streak = [0, 0]  # [white, black]
    winner = "D"
    reason = "ply_cap"
    try:
        while len(moves) < max_plies:
            stm_w = (len(moves) % 2 == 0)
            pr, s = (wp, ws) if stm_w else (bp, bs)
            s("position startpos" + (" moves " + " ".join(moves) if moves else ""))
            s(go_cmd)
            cp = mate = None
            bm = None
            while True:
                line = pr.stdout.readline()
                if not line:
                    raise RuntimeError("engine EOF during go")
                if line.startswith("info ") and " score " in line:
                    toks = line.split()
                    idx = toks.index("score")
                    if idx + 2 < len(toks):
                        if toks[idx + 1] == "cp":
                            cp = int(toks[idx + 2])
                            mate = None
                        elif toks[idx + 1] == "mate":
                            mate = int(toks[idx + 2])
                            cp = None
                if line.startswith("bestmove"):
                    bm = line.split()[1]
                    break
            if bm in ("(none)", "0000"):
                pcp, pmate = last_score
                if (pmate is not None and pmate == 1) or (mate is not None and mate <= 0):
                    winner = "B" if stm_w else "W"
                    reason = "mate"
                elif pcp is not None and pcp > 500:
                    winner = "B" if stm_w else "W"
                    reason = "mate_est"
                else:
                    winner = "D"
                    reason = "stalemate"
                break
            if win_adj is not None and mate is not None and abs(mate) <= 3:
                if mate > 0:
                    winner = "W" if stm_w else "B"
                else:
                    winner = "B" if stm_w else "W"
                reason = "mate_adj"
                break
            if win_adj is not None and cp is not None:
                slot = 0 if stm_w else 1
                if cp >= win_adj:
                    win_streak[slot] += 1
                    win_streak[1 - slot] = 0
                elif cp <= -win_adj:
                    win_streak[1 - slot] += 1
                    win_streak[slot] = 0
                else:
                    win_streak[slot] = 0
                if win_streak[0] >= 5:
                    winner = "W"
                    reason = "adj"
                    break
                if win_streak[1] >= 5:
                    winner = "B"
                    reason = "adj"
                    break
            last_score = (cp, mate)
            moves.append(bm)
    finally:
        for pr, sn in ((wp, ws), (bp, bs)):
            try:
                sn("quit")
                pr.wait(timeout=2)
            except Exception:
                pr.kill()
    if winner == "D":
        return 0.5, reason
    a_won = (winner == "W") == a_white
    return (1.0 if a_won else 0.0), reason


def stats(w, d, l):
    n = w + d + l
    if n == 0:
        return 0.0, 0.0, 0.0, 0.5
    s = (w + 0.5 * d) / n
    s_clamped = min(max(s, 1e-6), 1.0 - 1e-6)
    elo = -400.0 * math.log10(1.0 / s_clamped - 1.0)
    var = (w * (1.0 - s) ** 2 + d * (0.5 - s) ** 2 + l * (0.0 - s) ** 2) / max(n - 1, 1)
    se = math.sqrt(var / n)
    lo = min(max(s - 1.96 * se, 1e-6), 1.0 - 1e-6)
    hi = min(max(s + 1.96 * se, 1e-6), 1.0 - 1e-6)
    elo_lo = -400.0 * math.log10(1.0 / lo - 1.0)
    elo_hi = -400.0 * math.log10(1.0 / hi - 1.0)
    # Likelihood of Superiority (normal approximation)
    if se > 0:
        z = (s - 0.5) / se
        los = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    else:
        los = 1.0 if s > 0.5 else (0.0 if s < 0.5 else 0.5)
    return elo, elo_lo, elo_hi, los


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a_path")
    ap.add_argument("b_path")
    ap.add_argument("--a-opt", action="append", default=[])
    ap.add_argument("--b-opt", action="append", default=[])
    ap.add_argument("--games", type=int, default=48, help="Must be even for paired colors")
    ap.add_argument("--movetime", type=int, default=50)
    ap.add_argument("--nodes", type=int, default=0)
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--win-adj", type=int, default=700)
    ap.add_argument("--label", default="A vs B")
    args = ap.parse_args()

    a_opts = parse_opts(args.a_opt)
    b_opts = parse_opts(args.b_opt)
    if args.nodes > 0:
        go_cmd = f"go nodes {args.nodes}"
    elif args.depth > 0:
        go_cmd = f"go depth {args.depth}"
    else:
        go_cmd = f"go movetime {args.movetime}"

    jobs = []
    for i in range(args.games):
        op = OPENINGS[(i // 2) % len(OPENINGS)]
        a_white = (i % 2 == 0)
        jobs.append((args.a_path, a_opts, args.b_path, b_opts, op, a_white, go_cmd, args.max_plies, args.win_adj or None))

    t0 = time.time()
    w = d = l = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for score, _ in pool.map(play_one, jobs):
            if score == 1.0:
                w += 1
            elif score == 0.5:
                d += 1
            else:
                l += 1
    elo, lo, hi, los = stats(w, d, l)
    pct = 100.0 * (w + 0.5 * d) / max(w + d + l, 1)
    print(f"[{args.label}] n={w+d+l} W={w} D={d} L={l} score={pct:.1f}% Elo={elo:+.1f} [{lo:+.1f}, {hi:+.1f}] LOS={100*los:.1f}% ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
