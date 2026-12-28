#!/usr/bin/env python3
"""Clean-room NNUE training data generator using an external Stockfish 19 teacher.

Generates diverse, non-check, non-terminal chess positions via randomized
opening plies followed by persistent multi-worker Stockfish 19 self-play
rollouts. Strictly uses Stockfish 19 as an external UCI process producing
side-to-move centipawn scores and WDL estimates (zero GPL/AGPL code).

Output formats:
  - TSV (default):   <fen>\t<score_cp>\t<wdl>\n
  - JSONL (.jsonl):  {"fen": "...", "cp": <int>, "wdl": <float>}\n

Both `score_cp` and `wdl` are strictly from the side-to-move perspective:
  - score_cp: signed int centipawns (positive favors side to move)
  - wdl:      float in [0.0, 1.0] (1.0 = stm win, 0.5 = draw, 0.0 = stm loss)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Piece encoding: 0 = empty, 1..6 = White P,N,B,R,Q,K, 7..12 = Black p,n,b,r,q,k
EMPTY = 0
WHITE = 0
BLACK = 1

P, N, B, R, Q, K = 0, 1, 2, 3, 4, 5
PIECE_CHARS = ".PNBRQKpnbrqk"
CHAR_TO_PIECE = {ch: i for i, ch in enumerate(PIECE_CHARS) if i > 0}
PROMO_CHARS = {N: "n", B: "b", R: "r", Q: "q"}
CHAR_TO_PROMO = {"n": N, "b": B, "r": R, "q": Q}

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# Castling bit flags
CASTLE_WK = 1
CASTLE_WQ = 2
CASTLE_BK = 4
CASTLE_BQ = 8

# Offsets for (dr, df)
KNIGHT_OFFSETS = (
    (-2, -1), (-2, 1), (-1, -2), (-1, 2),
    (1, -2), (1, 2), (2, -1), (2, 1),
)
KING_OFFSETS = (
    (-1, -1), (-1, 0), (-1, 1), (0, -1),
    (0, 1), (1, -1), (1, 0), (1, 1),
)
BISHOP_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
ROOK_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
QUEEN_DIRS = BISHOP_DIRS + ROOK_DIRS

SQ_NAMES = [f"{chr(97 + (sq & 7))}{(sq >> 3) + 1}" for sq in range(64)]

# Castling rights mask applied per square touched (from or to)
CASTLE_MASK = [15] * 64
CASTLE_MASK[0] &= ~CASTLE_WQ   # a1
CASTLE_MASK[4] &= ~(CASTLE_WK | CASTLE_WQ)  # e1
CASTLE_MASK[7] &= ~CASTLE_WK   # h1
CASTLE_MASK[56] &= ~CASTLE_BQ  # a8
CASTLE_MASK[60] &= ~(CASTLE_BK | CASTLE_BQ) # e8
CASTLE_MASK[63] &= ~CASTLE_BK  # h8

DEFAULT_SF_PATH = shutil.which("stockfish") or "stockfish"

DEPTH_RE = re.compile(r"\bdepth (\d+)")
SCORE_CP_RE = re.compile(r"\bscore cp (-?\d+)")
SCORE_MATE_RE = re.compile(r"\bscore mate (-?\d+)")
WDL_RE = re.compile(r"\bwdl (\d+) (\d+) (\d+)")


def cp_to_wdl(cp: int, k: float = 400.0) -> float:
    x = max(-20.0, min(20.0, cp / k))
    return 1.0 / (1.0 + math.exp(-x))


def parse_sq(s: str) -> int:
    return (int(s[1]) - 1) * 8 + (ord(s[0]) - 97)


def move_to_uci(mv: tuple[int, int, int]) -> str:
    fr, to, promo = mv
    if promo:
        return SQ_NAMES[fr] + SQ_NAMES[to] + PROMO_CHARS[promo]
    return SQ_NAMES[fr] + SQ_NAMES[to]


class Board:
    """Minimal self-contained chess board and legal move generator."""

    __slots__ = ("board", "stm", "castling", "ep", "halfmove", "fullmove", "kings")

    def __init__(self) -> None:
        self.board = [EMPTY] * 64
        self.stm = WHITE
        self.castling = 0
        self.ep = -1
        self.halfmove = 0
        self.fullmove = 1
        self.kings = [4, 60]

    @classmethod
    def from_fen(cls, fen: str) -> "Board":
        parts = fen.split()
        if len(parts) < 4:
            raise ValueError(f"Invalid FEN: {fen!r}")
        b = cls()
        b.board = [EMPTY] * 64
        ranks = parts[0].split("/")
        if len(ranks) != 8:
            raise ValueError(f"Invalid FEN ranks: {fen!r}")
        kings = [-1, -1]
        for r_idx, rank_str in enumerate(ranks):
            r = 7 - r_idx
            f = 0
            for ch in rank_str:
                if ch.isdigit():
                    f += int(ch)
                else:
                    p = CHAR_TO_PIECE[ch]
                    sq = r * 8 + f
                    b.board[sq] = p
                    if p == 6:
                        kings[WHITE] = sq
                    elif p == 12:
                        kings[BLACK] = sq
                    f += 1
            if f != 8:
                raise ValueError(f"Invalid FEN rank width: {fen!r}")
        if kings[0] < 0 or kings[1] < 0:
            raise ValueError(f"Missing king in FEN: {fen!r}")
        b.kings = kings
        b.stm = WHITE if parts[1] == "w" else BLACK
        c = 0
        if "K" in parts[2]:
            c |= CASTLE_WK
        if "Q" in parts[2]:
            c |= CASTLE_WQ
        if "k" in parts[2]:
            c |= CASTLE_BK
        if "q" in parts[2]:
            c |= CASTLE_BQ
        b.castling = c
        b.ep = -1 if parts[3] == "-" else parse_sq(parts[3])
        b.halfmove = int(parts[4]) if len(parts) >= 5 else 0
        b.fullmove = int(parts[5]) if len(parts) >= 6 else 1
        return b

    @classmethod
    def startpos(cls) -> "Board":
        return cls.from_fen(START_FEN)

    def copy(self) -> "Board":
        b = Board.__new__(Board)
        b.board = self.board.copy()
        b.stm = self.stm
        b.castling = self.castling
        b.ep = self.ep
        b.halfmove = self.halfmove
        b.fullmove = self.fullmove
        b.kings = [self.kings[0], self.kings[1]]
        return b

    def fen_key(self) -> str:
        """Position identity key (first 4 FEN fields)."""
        rows = []
        bd = self.board
        for r in range(7, -1, -1):
            base = r * 8
            empty = 0
            row_parts = []
            for f in range(8):
                p = bd[base + f]
                if p == EMPTY:
                    empty += 1
                else:
                    if empty:
                        row_parts.append(str(empty))
                        empty = 0
                    row_parts.append(PIECE_CHARS[p])
            if empty:
                row_parts.append(str(empty))
            rows.append("".join(row_parts))
        stm_ch = "w" if self.stm == WHITE else "b"
        c_str = ""
        if self.castling & CASTLE_WK:
            c_str += "K"
        if self.castling & CASTLE_WQ:
            c_str += "Q"
        if self.castling & CASTLE_BK:
            c_str += "k"
        if self.castling & CASTLE_BQ:
            c_str += "q"
        if not c_str:
            c_str = "-"
        ep_str = "-" if self.ep < 0 else SQ_NAMES[self.ep]
        return f"{'/'.join(rows)} {stm_ch} {c_str} {ep_str}"

    def to_fen(self) -> str:
        return f"{self.fen_key()} {self.halfmove} {self.fullmove}"

    def is_attacked(self, sq: int, by_color: int) -> bool:
        bd = self.board
        r = sq >> 3
        f = sq & 7
        base = by_color * 6

        # Pawns
        pawn = base + 1
        if by_color == WHITE:
            pr = r - 1
            if pr >= 0:
                if f > 0 and bd[pr * 8 + f - 1] == pawn:
                    return True
                if f < 7 and bd[pr * 8 + f + 1] == pawn:
                    return True
        else:
            pr = r + 1
            if pr <= 7:
                if f > 0 and bd[pr * 8 + f - 1] == pawn:
                    return True
                if f < 7 and bd[pr * 8 + f + 1] == pawn:
                    return True

        # Knights
        knight = base + 2
        for dr, df in KNIGHT_OFFSETS:
            nr = r + dr
            nf = f + df
            if 0 <= nr < 8 and 0 <= nf < 8 and bd[nr * 8 + nf] == knight:
                return True

        # Kings
        king = base + 6
        for dr, df in KING_OFFSETS:
            nr = r + dr
            nf = f + df
            if 0 <= nr < 8 and 0 <= nf < 8 and bd[nr * 8 + nf] == king:
                return True

        # Bishops / Queens
        bishop = base + 3
        queen = base + 5
        for dr, df in BISHOP_DIRS:
            nr = r + dr
            nf = f + df
            while 0 <= nr < 8 and 0 <= nf < 8:
                p = bd[nr * 8 + nf]
                if p != EMPTY:
                    if p == bishop or p == queen:
                        return True
                    break
                nr += dr
                nf += df

        # Rooks / Queens
        rook = base + 4
        for dr, df in ROOK_DIRS:
            nr = r + dr
            nf = f + df
            while 0 <= nr < 8 and 0 <= nf < 8:
                p = bd[nr * 8 + nf]
                if p != EMPTY:
                    if p == rook or p == queen:
                        return True
                    break
                nr += dr
                nf += df

        return False

    def is_in_check(self, color: Optional[int] = None) -> bool:
        c = self.stm if color is None else color
        return self.is_attacked(self.kings[c], c ^ 1)

    def _make_inplace(self, fr: int, to: int, promo: int) -> tuple[int, int, int, int, int]:
        """Make move in-place returning undo info (piece, captured, old_castle, old_ep, old_half)."""
        bd = self.board
        piece = bd[fr]
        captured = bd[to]
        old_castle = self.castling
        old_ep = self.ep
        old_half = self.halfmove
        pt = (piece - 1) % 6
        us = self.stm

        bd[fr] = EMPTY
        self.ep = -1

        # En passant capture
        if pt == P and to == old_ep:
            cap_sq = to - 8 if us == WHITE else to + 8
            bd[cap_sq] = EMPTY
            captured = -1  # sentinel for EP

        # Place piece (or promoted piece)
        if promo:
            bd[to] = us * 6 + promo + 1
        else:
            bd[to] = piece

        # Double pawn push sets EP square
        if pt == P:
            self.halfmove = 0
            if abs(to - fr) == 16:
                self.ep = (fr + to) >> 1
        elif captured != EMPTY:
            self.halfmove = 0
        else:
            self.halfmove += 1

        # King move & castling rook move
        if pt == K:
            self.kings[us] = to
            if to - fr == 2:  # O-O
                bd[fr + 1] = bd[fr + 3]
                bd[fr + 3] = EMPTY
            elif fr - to == 2:  # O-O-O
                bd[fr - 1] = bd[fr - 4]
                bd[fr - 4] = EMPTY

        self.castling &= CASTLE_MASK[fr] & CASTLE_MASK[to]
        if us == BLACK:
            self.fullmove += 1
        self.stm = us ^ 1
        return (piece, captured, old_castle, old_ep, old_half)

    def _undo_inplace(self, fr: int, to: int, promo: int, undo: tuple[int, int, int, int, int]) -> None:
        piece, captured, old_castle, old_ep, old_half = undo
        us = self.stm ^ 1
        self.stm = us
        if us == BLACK:
            self.fullmove -= 1
        self.castling = old_castle
        self.ep = old_ep
        self.halfmove = old_half

        bd = self.board
        pt = (piece - 1) % 6
        bd[fr] = piece
        if captured == -1:  # EP
            bd[to] = EMPTY
            cap_sq = to - 8 if us == WHITE else to + 8
            bd[cap_sq] = (us ^ 1) * 6 + 1
        else:
            bd[to] = captured

        if pt == K:
            self.kings[us] = fr
            if to - fr == 2:
                bd[fr + 3] = bd[fr + 1]
                bd[fr + 1] = EMPTY
            elif fr - to == 2:
                bd[fr - 4] = bd[fr - 1]
                bd[fr - 1] = EMPTY

    def push(self, mv: tuple[int, int, int]) -> None:
        self._make_inplace(mv[0], mv[1], mv[2])

    def parse_uci(self, uci: str) -> tuple[int, int, int]:
        fr = parse_sq(uci[0:2])
        to = parse_sq(uci[2:4])
        promo = CHAR_TO_PROMO[uci[4].lower()] if len(uci) >= 5 else 0
        return (fr, to, promo)

    def is_capture_or_promo(self, mv: tuple[int, int, int]) -> bool:
        fr, to, promo = mv
        if promo:
            return True
        if self.board[to] != EMPTY:
            return True
        pt = (self.board[fr] - 1) % 6
        return pt == P and to == self.ep

    def pseudo_legal_moves(self) -> list[tuple[int, int, int]]:
        bd = self.board
        us = self.stm
        them = us ^ 1
        us_lo = us * 6 + 1
        us_hi = us_lo + 5
        them_lo = them * 6 + 1
        them_hi = them_lo + 5
        moves: list[tuple[int, int, int]] = []

        for sq in range(64):
            p = bd[sq]
            if not (us_lo <= p <= us_hi):
                continue
            pt = p - us_lo
            r = sq >> 3
            f = sq & 7

            if pt == P:
                if us == WHITE:
                    to = sq + 8
                    if bd[to] == EMPTY:
                        if r == 6:
                            moves.append((sq, to, Q))
                            moves.append((sq, to, R))
                            moves.append((sq, to, B))
                            moves.append((sq, to, N))
                        else:
                            moves.append((sq, to, 0))
                            if r == 1 and bd[sq + 16] == EMPTY:
                                moves.append((sq, sq + 16, 0))
                    if f > 0:
                        to = sq + 7
                        if them_lo <= bd[to] <= them_hi:
                            if r == 6:
                                moves.append((sq, to, Q))
                                moves.append((sq, to, R))
                                moves.append((sq, to, B))
                                moves.append((sq, to, N))
                            else:
                                moves.append((sq, to, 0))
                        elif to == self.ep:
                            moves.append((sq, to, 0))
                    if f < 7:
                        to = sq + 9
                        if them_lo <= bd[to] <= them_hi:
                            if r == 6:
                                moves.append((sq, to, Q))
                                moves.append((sq, to, R))
                                moves.append((sq, to, B))
                                moves.append((sq, to, N))
                            else:
                                moves.append((sq, to, 0))
                        elif to == self.ep:
                            moves.append((sq, to, 0))
                else:
                    to = sq - 8
                    if bd[to] == EMPTY:
                        if r == 1:
                            moves.append((sq, to, Q))
                            moves.append((sq, to, R))
                            moves.append((sq, to, B))
                            moves.append((sq, to, N))
                        else:
                            moves.append((sq, to, 0))
                            if r == 6 and bd[sq - 16] == EMPTY:
                                moves.append((sq, sq - 16, 0))
                    if f > 0:
                        to = sq - 9
                        if them_lo <= bd[to] <= them_hi:
                            if r == 1:
                                moves.append((sq, to, Q))
                                moves.append((sq, to, R))
                                moves.append((sq, to, B))
                                moves.append((sq, to, N))
                            else:
                                moves.append((sq, to, 0))
                        elif to == self.ep:
                            moves.append((sq, to, 0))
                    if f < 7:
                        to = sq - 7
                        if them_lo <= bd[to] <= them_hi:
                            if r == 1:
                                moves.append((sq, to, Q))
                                moves.append((sq, to, R))
                                moves.append((sq, to, B))
                                moves.append((sq, to, N))
                            else:
                                moves.append((sq, to, 0))
                        elif to == self.ep:
                            moves.append((sq, to, 0))

            elif pt == N:
                for dr, df in KNIGHT_OFFSETS:
                    nr = r + dr
                    nf = f + df
                    if 0 <= nr < 8 and 0 <= nf < 8:
                        to = nr * 8 + nf
                        tp = bd[to]
                        if tp == EMPTY or (them_lo <= tp <= them_hi):
                            moves.append((sq, to, 0))

            elif pt == B or pt == R or pt == Q:
                dirs = BISHOP_DIRS if pt == B else (ROOK_DIRS if pt == R else QUEEN_DIRS)
                for dr, df in dirs:
                    nr = r + dr
                    nf = f + df
                    while 0 <= nr < 8 and 0 <= nf < 8:
                        to = nr * 8 + nf
                        tp = bd[to]
                        if tp == EMPTY:
                            moves.append((sq, to, 0))
                        else:
                            if them_lo <= tp <= them_hi:
                                moves.append((sq, to, 0))
                            break
                        nr += dr
                        nf += df

            else:  # King
                for dr, df in KING_OFFSETS:
                    nr = r + dr
                    nf = f + df
                    if 0 <= nr < 8 and 0 <= nf < 8:
                        to = nr * 8 + nf
                        tp = bd[to]
                        if tp == EMPTY or (them_lo <= tp <= them_hi):
                            moves.append((sq, to, 0))

                if us == WHITE and sq == 4:
                    if (self.castling & CASTLE_WK) and bd[5] == EMPTY and bd[6] == EMPTY:
                        if (
                            not self.is_attacked(4, BLACK)
                            and not self.is_attacked(5, BLACK)
                            and not self.is_attacked(6, BLACK)
                        ):
                            moves.append((4, 6, 0))
                    if (self.castling & CASTLE_WQ) and bd[3] == EMPTY and bd[2] == EMPTY and bd[1] == EMPTY:
                        if (
                            not self.is_attacked(4, BLACK)
                            and not self.is_attacked(3, BLACK)
                            and not self.is_attacked(2, BLACK)
                        ):
                            moves.append((4, 2, 0))
                elif us == BLACK and sq == 60:
                    if (self.castling & CASTLE_BK) and bd[61] == EMPTY and bd[62] == EMPTY:
                        if (
                            not self.is_attacked(60, WHITE)
                            and not self.is_attacked(61, WHITE)
                            and not self.is_attacked(62, WHITE)
                        ):
                            moves.append((60, 62, 0))
                    if (self.castling & CASTLE_BQ) and bd[59] == EMPTY and bd[58] == EMPTY and bd[57] == EMPTY:
                        if (
                            not self.is_attacked(60, WHITE)
                            and not self.is_attacked(59, WHITE)
                            and not self.is_attacked(58, WHITE)
                        ):
                            moves.append((60, 58, 0))

        return moves

    def legal_moves(self) -> list[tuple[int, int, int]]:
        us = self.stm
        legal: list[tuple[int, int, int]] = []
        for mv in self.pseudo_legal_moves():
            undo = self._make_inplace(mv[0], mv[1], mv[2])
            if not self.is_attacked(self.kings[us], us ^ 1):
                legal.append(mv)
            self._undo_inplace(mv[0], mv[1], mv[2], undo)
        return legal

    def is_insufficient_material(self) -> bool:
        bishops = []
        knights = 0
        for sq, p in enumerate(self.board):
            if p == EMPTY or p == 6 or p == 12:
                continue
            pt = (p - 1) % 6
            if pt in (P, R, Q):
                return False
            if pt == N:
                knights += 1
            elif pt == B:
                bishops.append(((sq >> 3) + (sq & 7)) & 1)
        if knights == 0 and len(bishops) == 0:
            return True
        if knights == 1 and len(bishops) == 0:
            return True
        if knights == 0 and len(bishops) == 1:
            return True
        if knights == 0 and len(bishops) == 2 and bishops[0] == bishops[1]:
            return True
        return False

    def perft(self, depth: int) -> int:
        if depth == 0:
            return 1
        total = 0
        us = self.stm
        if depth == 1:
            for mv in self.pseudo_legal_moves():
                undo = self._make_inplace(mv[0], mv[1], mv[2])
                if not self.is_attacked(self.kings[us], us ^ 1):
                    total += 1
                self._undo_inplace(mv[0], mv[1], mv[2], undo)
            return total
        for mv in self.pseudo_legal_moves():
            undo = self._make_inplace(mv[0], mv[1], mv[2])
            if not self.is_attacked(self.kings[us], us ^ 1):
                total += self.perft(depth - 1)
            self._undo_inplace(mv[0], mv[1], mv[2], undo)
        return total


def run_perft_self_test() -> None:
    checks = [
        (START_FEN, 1, 20),
        (START_FEN, 2, 400),
        (START_FEN, 3, 8902),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            1,
            48,
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            2,
            2039,
        ),
        (
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            3,
            2812,
        ),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            2,
            264,
        ),
    ]
    for fen, depth, expected in checks:
        b = Board.from_fen(fen)
        got = b.perft(depth)
        if got != expected:
            raise AssertionError(f"Perft mismatch for {fen} depth {depth}: got {got}, expected {expected}")
    print(f"[self-test] All {len(checks)} perft checks passed.")


@dataclass
class SFResult:
    bestmove: str
    score_cp: Optional[int]
    is_mate: bool
    mate_in: Optional[int]
    sf_wdl: Optional[float]


class StockfishWorker:
    """Persistent single-threaded Stockfish 19 UCI wrapper."""

    def __init__(self, sf_path: str, hash_mb: int = 16) -> None:
        kwargs: dict = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        self.proc = subprocess.Popen([sf_path], **kwargs)
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._send("uci")
        self._wait_for("uciok")
        self._send("setoption name Threads value 1")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send("setoption name UCI_ShowWDL value true")
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, cmd: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, token: str) -> None:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"Stockfish terminated unexpectedly while waiting for {token!r}")
            if line.strip() == token:
                return

    def new_game(self) -> None:
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def evaluate(self, fen: str, nodes: int, depth: int) -> SFResult:
        self._send(f"position fen {fen}")
        if depth > 0:
            self._send(f"go depth {depth}")
        else:
            self._send(f"go nodes {nodes}")

        assert self.proc.stdout is not None
        exact_val: Optional[int] = None
        exact_is_mate = False
        exact_depth = -1
        bound_val: Optional[int] = None
        bound_is_mate = False
        bound_depth = -1
        exact_wdl: Optional[float] = None
        bound_wdl: Optional[float] = None
        bestmove = "(none)"

        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish terminated unexpectedly during search")
            line = line.strip()
            if line.startswith("info "):
                is_bound = ("upperbound" in line) or ("lowerbound" in line)
                m_depth = DEPTH_RE.search(line)
                cur_depth = int(m_depth.group(1)) if m_depth else 0
                m_mate = SCORE_MATE_RE.search(line)
                if m_mate:
                    mv = int(m_mate.group(1))
                    if is_bound:
                        bound_val = mv
                        bound_is_mate = True
                        bound_depth = cur_depth
                    else:
                        exact_val = mv
                        exact_is_mate = True
                        exact_depth = cur_depth
                else:
                    m_cp = SCORE_CP_RE.search(line)
                    if m_cp:
                        mv = int(m_cp.group(1))
                        if is_bound:
                            bound_val = mv
                            bound_is_mate = False
                            bound_depth = cur_depth
                        else:
                            exact_val = mv
                            exact_is_mate = False
                            exact_depth = cur_depth
                m_wdl = WDL_RE.search(line)
                if m_wdl:
                    w, d, l = int(m_wdl.group(1)), int(m_wdl.group(2)), int(m_wdl.group(3))
                    tot = w + d + l
                    if tot > 0:
                        w_val = (w + 0.5 * d) / tot
                        if is_bound:
                            bound_wdl = w_val
                        else:
                            exact_wdl = w_val
            elif line.startswith("bestmove "):
                parts = line.split()
                bestmove = parts[1] if len(parts) >= 2 else "(none)"
                break

        use_bound_mate = bound_val is not None and bound_is_mate and bound_depth > exact_depth
        if use_bound_mate:
            mate_in = bound_val
            sf_wdl = 1.0 if (mate_in is not None and mate_in > 0) else (0.0 if (mate_in is not None and mate_in < 0) else None)
            return SFResult(bestmove=bestmove, score_cp=None, is_mate=True, mate_in=mate_in, sf_wdl=sf_wdl)
        if exact_val is not None:
            if exact_is_mate:
                sf_wdl = 1.0 if exact_val > 0 else (0.0 if exact_val < 0 else None)
                return SFResult(bestmove=bestmove, score_cp=None, is_mate=True, mate_in=exact_val, sf_wdl=sf_wdl)
            sf_wdl = exact_wdl if exact_wdl is not None else bound_wdl
            return SFResult(bestmove=bestmove, score_cp=exact_val, is_mate=False, mate_in=None, sf_wdl=sf_wdl)
        if bound_val is not None:
            if bound_is_mate:
                sf_wdl = 1.0 if bound_val > 0 else (0.0 if bound_val < 0 else None)
                return SFResult(bestmove=bestmove, score_cp=None, is_mate=True, mate_in=bound_val, sf_wdl=sf_wdl)
            return SFResult(bestmove=bestmove, score_cp=bound_val, is_mate=False, mate_in=None, sf_wdl=bound_wdl)
        return SFResult(bestmove=bestmove, score_cp=None, is_mate=False, mate_in=None, sf_wdl=None)

    def close(self) -> None:
        if self.proc.poll() is not None:
            return
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write("quit\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=2.0)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
            except Exception:
                pass


def _put_with_stop(
    out_q: "queue.Queue[list[tuple[str, str, int, float]]]",
    batch: list[tuple[str, str, int, float]],
    stop_event: threading.Event,
) -> bool:
    """Enqueue batch without deadlocking if stop_event fires while queue is full."""
    while not stop_event.is_set():
        try:
            out_q.put(batch, timeout=0.2)
            return True
        except queue.Full:
            continue
    return False


def worker_loop(
    worker_id: int,
    args: argparse.Namespace,
    out_q: "queue.Queue[list[tuple[str, str, int, float]]]",
    stop_event: threading.Event,
    error_holder: list[BaseException],
) -> None:
    rng = random.Random(args.seed + worker_id * 1_000_003)
    sf: Optional[StockfishWorker] = None
    try:
        sf = StockfishWorker(args.stockfish, hash_mb=args.hash)
        while not stop_event.is_set():
            board = Board.startpos()
            opening_plies = rng.randint(args.opening_min, args.opening_max)
            failed_opening = False
            for _ in range(opening_plies):
                moves = board.legal_moves()
                if not moves:
                    failed_opening = True
                    break
                board.push(rng.choice(moves))
            if failed_opening:
                continue

            sf.new_game()
            seen_in_game: dict[str, int] = {}
            game_records: list[tuple[str, str, int, float, int]] = []  # key, fen, cp, sf_wdl, stm
            adjud_count = 0
            adjud_sign = 0
            game_winner: Optional[int] = None  # WHITE, BLACK, or -1 for draw

            for ply in range(args.max_plies):
                if stop_event.is_set():
                    break
                if board.halfmove >= 100 or board.is_insufficient_material():
                    game_winner = -1
                    break
                fkey = board.fen_key()
                cnt = seen_in_game.get(fkey, 0) + 1
                seen_in_game[fkey] = cnt
                if cnt >= 3:
                    game_winner = -1
                    break

                legal = board.legal_moves()
                if not legal:
                    if board.is_in_check():
                        game_winner = board.stm ^ 1
                    else:
                        game_winner = -1
                    break

                fen = board.to_fen()
                res = sf.evaluate(fen, nodes=args.nodes, depth=args.depth)

                # Optional opening balance filter on the first evaluated position
                if (
                    ply == 0
                    and args.max_opening_cp > 0
                    and (res.is_mate or res.score_cp is None or abs(res.score_cp) > args.max_opening_cp)
                ):
                    break

                if res.is_mate or res.score_cp is None:
                    # Record exact game winner when Stockfish reports a forced mate
                    if res.is_mate and res.mate_in is not None:
                        if res.mate_in > 0:
                            game_winner = board.stm
                        elif res.mate_in < 0:
                            game_winner = board.stm ^ 1
                        else:
                            game_winner = (board.stm ^ 1) if board.is_in_check() else -1
                    else:
                        game_winner = None
                    break

                cp = res.score_cp
                sf_wdl = res.sf_wdl if res.sf_wdl is not None else cp_to_wdl(cp, k=args.wdl_k)

                # White-POV sign for win/loss adjudication
                w_cp = cp if board.stm == WHITE else -cp
                if abs(w_cp) >= args.adjudicate_cp:
                    s = 1 if w_cp > 0 else -1
                    if s == adjud_sign:
                        adjud_count += 1
                    else:
                        adjud_sign = s
                        adjud_count = 1
                    if adjud_count >= 4:
                        game_winner = WHITE if adjud_sign > 0 else BLACK
                        # Still consider saving this position before breaking
                        keep_this = (
                            not board.is_in_check()
                            and abs(cp) <= args.max_cp
                            and res.bestmove != "(none)"
                        )
                        if keep_this and args.quiet_only:
                            bm = board.parse_uci(res.bestmove)
                            if board.is_capture_or_promo(bm):
                                keep_this = False
                        if keep_this:
                            if args.wdl_source == "sf":
                                _put_with_stop(out_q, [(fkey, fen, cp, sf_wdl)], stop_event)
                            else:
                                game_records.append((fkey, fen, cp, sf_wdl, board.stm))
                        break
                else:
                    adjud_count = 0
                    adjud_sign = 0

                # Decide whether to keep this position
                keep = (
                    not board.is_in_check()
                    and abs(cp) <= args.max_cp
                    and res.bestmove != "(none)"
                )
                if keep and args.quiet_only:
                    bm = board.parse_uci(res.bestmove)
                    if board.is_capture_or_promo(bm):
                        keep = False

                if keep:
                    if args.wdl_source == "sf":
                        _put_with_stop(out_q, [(fkey, fen, cp, sf_wdl)], stop_event)
                    else:
                        game_records.append((fkey, fen, cp, sf_wdl, board.stm))

                if res.bestmove == "(none)":
                    break

                # Advance rollout (small epsilon random move for position diversity)
                if args.epsilon > 0.0 and rng.random() < args.epsilon:
                    board.push(rng.choice(legal))
                else:
                    bm = board.parse_uci(res.bestmove)
                    if bm not in legal:
                        break
                    board.push(bm)

            # Flush buffered game records when using game outcome / blend WDL
            if game_records and args.wdl_source != "sf" and not stop_event.is_set():
                # Never silently substitute sf_wdl when caller asked strictly for game outcomes
                if args.wdl_source == "game" and game_winner is None:
                    continue
                batch: list[tuple[str, str, int, float]] = []
                for fkey, fen, cp, sf_wdl, stm in game_records:
                    if game_winner is None:
                        game_wdl = sf_wdl
                    elif game_winner == -1:
                        game_wdl = 0.5
                    else:
                        game_wdl = 1.0 if stm == game_winner else 0.0

                    if args.wdl_source == "game":
                        final_wdl = game_wdl
                    else:  # blend
                        final_wdl = 0.5 * sf_wdl + 0.5 * game_wdl
                    batch.append((fkey, fen, cp, final_wdl))
                _put_with_stop(out_q, batch, stop_event)
    except BaseException as exc:
        error_holder.append(exc)
        stop_event.set()
    finally:
        if sf is not None:
            sf.close()


def load_existing_keys(path: Path) -> tuple[set[str], int]:
    keys: set[str] = set()
    count = 0
    if not path.exists():
        return keys, count
    is_jsonl = path.suffix.lower() == ".jsonl"
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if is_jsonl:
                try:
                    obj = json.loads(line)
                    fen = obj["fen"]
                except Exception:
                    continue
            else:
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                fen = parts[0]
            fparts = fen.split()
            if len(fparts) >= 4:
                keys.add(" ".join(fparts[:4]))
            count += 1
    return keys, count


def format_record(fen: str, cp: int, wdl: float, is_jsonl: bool) -> str:
    if is_jsonl:
        return json.dumps({"fen": fen, "cp": cp, "wdl": round(wdl, 5)}, separators=(",", ":")) + "\n"
    return f"{fen}\t{cp}\t{wdl:.5f}\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate NNUE training data using Stockfish 19.")
    p.add_argument("--out", type=Path, help="Output file path (.tsv or .jsonl).")
    p.add_argument("--positions", type=int, default=100_000, help="Number of NEW positions to generate.")
    p.add_argument("--workers", type=int, default=4, help="Number of parallel Stockfish 19 worker processes.")
    p.add_argument("--nodes", type=int, default=10_000, help="Stockfish nodes per position (ignored if --depth > 0).")
    p.add_argument("--depth", type=int, default=0, help="Stockfish fixed depth (overrides --nodes if > 0).")
    p.add_argument("--hash", type=int, default=16, help="Hash size in MB per Stockfish worker.")
    p.add_argument("--stockfish", type=str, default=str(DEFAULT_SF_PATH), help="Path to Stockfish binary.")
    p.add_argument("--opening-min", type=int, default=4, help="Min random opening plies per game.")
    p.add_argument("--opening-max", type=int, default=12, help="Max random opening plies per game.")
    p.add_argument("--max-plies", type=int, default=140, help="Max rollout plies per game.")
    p.add_argument("--max-cp", type=int, default=2000, help="Skip positions with |score_cp| > max_cp.")
    p.add_argument("--max-opening-cp", type=int, default=700, help="Restart game if first eval |cp| > this (0 disables).")
    p.add_argument("--adjudicate-cp", type=int, default=1500, help="Adjudicate win/loss after 4 plies >= this.")
    p.add_argument("--epsilon", type=float, default=0.05, help="Probability of random legal move during rollout.")
    p.add_argument("--quiet-only", action="store_true", help="Skip positions whose SF bestmove is a capture or promotion.")
    p.add_argument(
        "--wdl-source",
        choices=("sf", "game", "blend"),
        default="sf",
        help="WDL column source: sf (SF19 UCI_ShowWDL, fast flush), game (rollout result), blend (50/50).",
    )
    p.add_argument("--wdl-k", type=float, default=400.0, help="Sigmoid scale K for fallback cp->wdl.")
    p.add_argument("--append", action="store_true", help="Append to existing output file and deduplicate against it.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--log-every", type=int, default=1000, help="Print progress every N new positions.")
    p.add_argument("--self-test", action="store_true", help="Run movegen perft self-test and exit.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        run_perft_self_test()
        return 0

    if args.out is None:
        print("Error: --out is required unless --self-test is used.", file=sys.stderr)
        return 2
    resolved_sf = shutil.which(args.stockfish) or (
        args.stockfish if Path(args.stockfish).is_file() else None
    )
    if resolved_sf is None:
        print(f"Error: Stockfish binary not found: {args.stockfish}", file=sys.stderr)
        return 2
    args.stockfish = resolved_sf
    if args.positions <= 0:
        print("Error: --positions must be > 0.", file=sys.stderr)
        return 2
    if args.workers <= 0:
        print("Error: --workers must be > 0.", file=sys.stderr)
        return 2
    if args.depth <= 0 and args.nodes <= 0:
        print("Error: either --depth > 0 or --nodes > 0 is required.", file=sys.stderr)
        return 2
    if args.hash <= 0:
        print("Error: --hash must be > 0.", file=sys.stderr)
        return 2
    if args.opening_min < 0 or args.opening_max < args.opening_min:
        print("Error: require 0 <= --opening-min <= --opening-max.", file=sys.stderr)
        return 2
    if args.max_plies <= 0:
        print("Error: --max-plies must be > 0.", file=sys.stderr)
        return 2
    if args.max_cp < 0:
        print("Error: --max-cp must be >= 0.", file=sys.stderr)
        return 2
    if args.max_opening_cp < 0:
        print("Error: --max-opening-cp must be >= 0.", file=sys.stderr)
        return 2
    if args.adjudicate_cp <= 0:
        print("Error: --adjudicate-cp must be > 0.", file=sys.stderr)
        return 2
    if not (0.0 <= args.epsilon <= 1.0):
        print("Error: --epsilon must be in [0.0, 1.0].", file=sys.stderr)
        return 2
    if args.wdl_k <= 0.0:
        print("Error: --wdl-k must be > 0.", file=sys.stderr)
        return 2
    if args.log_every <= 0:
        print("Error: --log-every must be > 0.", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    is_jsonl = args.out.suffix.lower() == ".jsonl"

    seen_keys: set[str] = set()
    existing_count = 0
    if args.append and args.out.exists():
        seen_keys, existing_count = load_existing_keys(args.out)
        print(f"[gen] Appending to {args.out}: loaded {existing_count} existing positions ({len(seen_keys)} unique keys).")
    mode = "a" if args.append else "w"

    stop_event = threading.Event()
    out_q: "queue.Queue[list[tuple[str, str, int, float]]]" = queue.Queue(maxsize=max(64, args.workers * 16))
    error_holder: list[BaseException] = []

    written = 0
    dupes = 0
    t0 = time.perf_counter()
    next_log = args.log_every

    search_desc = f"depth={args.depth}" if args.depth > 0 else f"nodes={args.nodes}"
    print(
        f"[gen] Starting: target={args.positions} new positions | workers={args.workers} | "
        f"{search_desc} | wdl={args.wdl_source} | quiet_only={args.quiet_only} | out={args.out}"
    )

    with args.out.open(mode, encoding="utf-8", buffering=1) as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(worker_loop, wid, args, out_q, stop_event, error_holder)
                for wid in range(args.workers)
            ]
            try:
                while written < args.positions:
                    if error_holder and out_q.empty():
                        break
                    try:
                        batch = out_q.get(timeout=0.25)
                    except queue.Empty:
                        if all(f.done() for f in futs):
                            break
                        continue

                    for fkey, fen, cp, wdl in batch:
                        if fkey in seen_keys:
                            dupes += 1
                            continue
                        seen_keys.add(fkey)
                        fout.write(format_record(fen, cp, wdl, is_jsonl))
                        written += 1
                        if written >= next_log:
                            dt = max(1e-6, time.perf_counter() - t0)
                            print(
                                f"[gen] {written}/{args.positions} (+{existing_count} prev) | "
                                f"{written / dt:.1f} pos/s | dupes={dupes}"
                            )
                            next_log += args.log_every
                        if written >= args.positions:
                            break
            except KeyboardInterrupt:
                print("\n[gen] Interrupted; stopping workers cleanly...")
            finally:
                stop_event.set()
                # Drain queue briefly so worker threads blocked on put() unblock immediately
                deadline = time.perf_counter() + 5.0
                while not all(f.done() for f in futs) and time.perf_counter() < deadline:
                    try:
                        out_q.get(timeout=0.1)
                    except queue.Empty:
                        pass
                fout.flush()

    dt = max(1e-6, time.perf_counter() - t0)
    print(
        f"[gen] Done: wrote {written} new positions (total={existing_count + written}) "
        f"in {dt:.2f}s ({written / dt:.1f} pos/s), dupes={dupes}."
    )
    if error_holder:
        print(f"[gen] Worker error: {error_holder[0]!r}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
