# matfish

`matfish` is a clean-room pure-Rust UCI chess engine paired with `matfish-tb`, a self-certifying retrograde endgame tablebase solver and `O(1)` lookup library. Both crates use **zero third-party Rust dependencies** and build as a single Cargo workspace.

> **IP / Clean-room note:** `matfish` and `matfish-tb` are original pure-Rust implementations with no GPL/AGPL code copied. Dual-licensed under `MIT OR Apache-2.0`. Official Stockfish 19 is used strictly as an external UCI teacher process for offline training data generation and as an external sparring opponent for Elo calibration; no Stockfish code or binaries are included in this repository.

---

## Repository Layout

- `crates/matfish` — UCI chess engine binary and library (`bitboard`, `position`, `movegen`, `search`, `tt`, `nnue`, `eval`, `tb`, `perft`, `uci`).
  - `data/matfish_hl256_quiet4m.mfnn` — Default embedded quantized SCReLU NNUE network (394,780 bytes) + its `.meta.json` training record.
  - `scripts/` — Production Python tooling:
    - `gen_nnue_data.py` — Multi-worker external Stockfish UCI data generator.
    - `train_nnue.py` — PyTorch GPU trainer and `.mfnn` v1 exporter.
    - `train_nnue_v2.py` — Experimental king-bucketed + PSQT `.mfnn` v2 trainer.
    - `verify_v2_parity.py` — Exact Python/Rust parity verifier for `.mfnn` v2 networks.
    - `match_elo.py` — Paired-color parallel UCI match runner with Elo delta, 95% CI, and LOS.
- `crates/matfish-tb` — `#![forbid(unsafe_code)]` retrograde endgame tablebase crate (`format`, `index`, `movegen`, `solver`, `types`, `verify`).
  - `data/*.mftb` — 5 precomputed, self-certified PackBits-compressed DTM tablebase files (5.67 MB total: `KQK`, `KRK`, `KPK`, `KBBK`, `KBNK`).

---

## Architecture

- **Board & Movegen (`crates/matfish/src/{bitboard,position,movegen}.rs`)**
  - Bitboards with BMI2 `_pext_u64` and Hyperbola Quintessence slider backends (verified exact against raycasting).
  - Legal/pseudo-legal move generation (~97M `perft` NPS on startpos depth 5), exact `attackers_to`, `gives_check`, and X-ray/EP/promotion/king-safe Static Exchange Evaluation (`see` / `see_score`).
- **Search (`crates/matfish/src/{search,tt}.rs`)**
  - Alpha-beta PVS, iterative deepening, aspiration windows, and a lockless atomic XOR transposition table with static eval caching.
  - Lazy SMP with reusable per-thread heuristics and accumulator stacks.
  - IIR, improving heuristic, reverse futility pruning, razoring, null-move pruning, ProbCut, singular/double extensions, LMP, futility pruning, quiet-check exemptions, continuation history, history malus, SEE ordering/pruning, and smooth time allocation.
- **Evaluation (`crates/matfish/src/{nnue,eval}.rs`)**
  - Embedded **394,780-byte** quantized SCReLU NNUE (`(768 -> 256) x 2 -> 1`, `QA=255, QB=64, SCALE=400`) with incremental `i16` dual-perspective accumulators and runtime-dispatched AVX2 `_mm256_madd_epi16` kernels (scalar fallback is bit-identical).
  - The `.mfnn` loader also supports **v2** (4 king buckets with horizontal king mirroring, PSQT skip head, 8 material output buckets), kept disabled by default because it lost to v1 at equal time in testing.
  - Full clean-room tapered HCE fallback (`UseNNUE=false`) with pawn-excluded mobility, king-zone danger, pawn shield, outposts, protected/connected passers, and rook-on-7th.
- **Endgame Tablebase (`crates/matfish-tb`)**
  - `#![forbid(unsafe_code)]`, 0 external crates.
  - Self-certified retrograde DTM tables (`verify_all()` proved `4,819,082 / 4,819,082` canonical legal states), PackBits-compressed on disk (`8.18 MB` raw -> `5.67 MB`): `KQK`, `KRK`, `KPK` (including `=R` underpromotions avoiding `=Q` stalemate), `KBBK`, `KBNK`.
  - Probed at root, `alpha_beta`, and `qsearch` with strict 50-move (`halfmove <= 99`) guards (never cached in TT because Zobrist omits the halfmove clock).

---

## Quick Start

Requires Rust stable (edition 2024).

```bash
# Build release binaries (engine + tablebase generator)
cargo build --workspace --release

# Run all tests (88 matfish + 14 matfish-tb)
cargo test --workspace --release

# Quick fixed-depth benchmark
printf "bench 10\nquit\n" | ./target/release/matfish

# Launch UCI loop (auto-loads crates/matfish-tb/data/*.mftb when run from repo root)
./target/release/matfish
```

On Windows PowerShell:

```powershell
cargo build --workspace --release
cargo test --workspace --release
"bench 10`nquit`n" | & .\target\release\matfish.exe
```

For maximum speed on your local CPU, build with `RUSTFLAGS="-C target-cpu=native"` (measured `+6.1%` NPS on Arrow Lake: `4.29M -> 4.55M` NPS on `bench 10` with identical node counts).

### UCI Options

Key options exposed by `matfish`:

- `Hash` (MB, default `16`)
- `Threads` (1..=64, default `1`)
- `UseNNUE` (`true`/`false`, default `true`)
- `EvalFile` (path to `.mfnn` file, defaults to embedded `matfish_hl256_quiet4m.mfnn`)
- `UseTB` (`true`/`false`, default `true`)
- `MFTBPath` (directory containing `.mftb` files, auto-detected from `crates/matfish-tb/data` or `data`)

---

## Benchmarks & Elo Ladder

Matches were run with [match_elo.py](crates/matfish/scripts/match_elo.py) using paired colors across 24 balanced openings at `40 ms/move` on an Intel Core Ultra 7 270K Plus (8 P-cores + 16 E-cores) + NVIDIA GeForce RTX 3060 Ti.

- **Fixed-depth bench (`1T`, `UseNNUE=true, UseTB=true`):**
  - `bench 8`: `485,923` nodes / `110 ms` (`4.42M NPS`) — M1 was `1,620,662`, M2 was `440,982`, M3 was `263,434`.
  - `bench 10`: `1,414,113` nodes / `338 ms` (`4.18M NPS`) — **-24.5% fewer nodes** than M3 (`1,872,736`).

### Engine Progression (`1T` unless noted)

| Match | Games | W–D–L | Score | Elo Delta (95% CI) | LOS |
|---|---:|---|---:|---|---|
| `M2 (HCE)` vs `M1` (`1T`) | 96 | `54–32–10` | `72.9%` | `+172.0 [+116.2, +237.7]` | `100.0%` |
| `M3_old (1m, bad loss)` vs `M2` (`1T`) | 48 | `0–1–47` | `1.0%` | `-791.1` | `0.0%` |
| `M3 (quiet2m HL256)` vs `M2` (`1T`) | 96 | `59–15–22` | `69.3%` | `+141.2 [+76.9, +216.4]` | `100.0%` |
| `M4 (quiet4m HL256)` vs `M3 (quiet2m)` (`1T`) | 64 | `36–18–10` | `70.3%` | `+149.8 [+78.6, +235.4]` | `100.0%` |
| **`M4 (quiet4m HL256)` vs `M2` (`1T`)** | **64** | **`43–13–8`** | **`77.3%`** | **`+213.3 [+136.0, +316.1]`** | **`100.0%`** |

### Lazy SMP Scaling (`M3` verified; same search core as `M4`)

| Match | Games | W–D–L | Score | Elo Delta (95% CI) | LOS |
|---|---:|---|---:|---|---|
| `M3 (4T)` vs `M3 (1T)` | 48 | `25–21–2` | `74.0%` | `+181.3 [+113.0, +265.9]` | `100.0%` |
| `M3 (8T)` vs `M3 (4T)` | 48 | `19–26–3` | `66.7%` | `+120.4 [+57.8, +191.7]` | `100.0%` |

### Stockfish 19 Sparring Ladder (`M4 8T` vs `SF19 1T`, `40 ms/move`)

| Opponent | Games | W–D–L | Score | Elo Delta (95% CI) | Implied Anchor |
|---|---:|---|---:|---|---|
| `SF19 UCI_Elo 2800` | 24 | `11–8–5` | `62.5%` | `+88.7 [-23.5, +223.8]` | `~2,889` |
| `SF19 UCI_Elo 3000` | 24 | `1–13–10` | `31.2%` | `-137.0 [-243.7, -50.6]` | `~2,863` |
| `SF19 UCI_Elo 3190` | 24 | `0–10–14` | `20.8%` | `-231.9 [-367.5, -139.7]` | `~2,958` |

*(With `n=24` games per tier, confidence intervals span roughly ±120–150 Elo; treat the SF19 anchor as an approximate range rather than a precise rating.)*

---

## Engineering Notes & Rejected Experiments

Every change was gated on head-to-head Elo rather than offline validation loss alone:

1. **Diagnosing and fixing the `-791.1 Elo` NNUE failure (`+932.3 Elo` turnaround):**
   - Isolation (`UseNNUE=false, UseTB=true`) tied M2 (`3–6–3` at `d4`), and Python/Rust parity matched to `0 cp`, ruling out runtime/search bugs.
   - Switching from `MSE(sigmoid(cp/400))` blended with noisy `0/1` game outcomes (`val_cp_rmse = 303.4 cp`) to pure Stockfish `cp` (`--wdl-lambda 1.0`) with CP-weighted `SmoothL1` + `2.0 * BCEWithLogits` + horizontal-flip augmentation on 2M quiet, balanced positions (`--quiet-only --max-opening-cp 300`) dropped `val_cp_rmse` to `122.4 cp` and swung `1T` Elo from `-791.1` to `+141.2`.
   - Doubling clean quiet data (`2M -> 4M`) added another `+149.8 Elo` (`LOS=100.0%`) at identical `395 KB` binary size (`val_cp_rmse_quant = 123.19 cp`, `quant_vs_float_rmse = 10.01 cp`, `wc_32pc_abs <= 16,298`).
2. **`HL=256` beat `HL=512` at equal time (`+77.2 Elo`, `LOS=98.9%`):**
   - `HL=512` reached slightly lower RMSE (`119.87` vs `123.19 cp`) but lost `13–24–27` (`-77.2 Elo`) at `40 ms/move` due to slower accumulator/eval throughput and a larger cache footprint.
3. **MFNN v2 (4 king buckets + PSQT + 8 output buckets) — rejected as default:**
   - Verified `0 cp` parity across 8/8 quiet positions after fixing two trainer bugs (`p_stm + p_ntm` cancelling material, and unscaled centipawn-space `psqt_weight` barely moving at `lr=2e-3`).
   - Lost `7–9–32` (`-200.6 Elo`) to v1 at `40 ms/move` (`-172.0 Elo` at `d1`) despite lower validation RMSE (`81.9` vs `89.3 cp`), because 4 disjoint king buckets and 8 unshared output buckets spread 2M positions too thinly (`72k` rows in `ob=0`). Loader/trainer remain in tree for larger-dataset experiments.
4. **Other Elo-gated rejections:**
   - Dynamic NMP + RFP `depth <= 7` + quadratic LMP `depth <= 4`: lost `21–44–31` (`-36.3 Elo`, `LOS=8.2%`, `n=96`) — reverted.
   - Dynamic NMP alone: lost `20–46–30` (`-36.3 Elo`, `LOS=7.8%`, `n=96`) — reverted.
   - `100` epochs vs `60` epochs on 4M quiet positions: lower RMSE (`122.01` vs `123.19 cp`) but lost `20–49–27` (`-25.4 Elo`, `LOS=15.4%`, `n=96`) — kept `60` epochs.

---

## Reproducing Data, Training & Tablebases

```bash
# Regenerate and independently prove all 5 .mftb tablebase files
cargo run --release -p matfish-tb -- crates/matfish-tb/data

# Generate 4M quiet balanced positions using an external Stockfish binary on PATH (or pass --stockfish /path/to/stockfish)
python3 crates/matfish/scripts/gen_nnue_data.py \
  --out crates/matfish/data/sf19_quiet_4m.tsv \
  --positions 4000000 --workers 12 --nodes 4000 \
  --opening-min 2 --opening-max 8 --max-opening-cp 300 \
  --adjudicate-cp 1200 --max-cp 1600 --epsilon 0.03 \
  --quiet-only --wdl-source sf --seed 20261228

# Train and export the default quantized SCReLU NNUE (.mfnn v1)
python3 crates/matfish/scripts/train_nnue.py \
  --data crates/matfish/data/sf19_quiet_4m.tsv \
  --cache-npz crates/matfish/data/sf19_quiet_4m.npz \
  --out crates/matfish/data/matfish_hl256_quiet4m.mfnn \
  --hl 256 --loss hybrid --wdl-lambda 1.0 --eval-k 350 \
  --huber-beta 0.75 --weight-scale 400 --bce-weight 2.0 \
  --hflip --epochs 60 --batch-size 4096 --lr 2e-3 \
  --weight-decay 1e-4 --val-frac 0.04

# Paired-color Elo match between two UCI binaries
python3 crates/matfish/scripts/match_elo.py \
  ./target/release/matfish /path/to/opponent \
  --games 64 --movetime 40 --workers 4 --label "matfish_vs_opponent"
```

---

## License

Dual-licensed under either of:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
