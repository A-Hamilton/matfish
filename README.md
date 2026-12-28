# matfish

A pure-Rust UCI chess engine written from scratch, paired with `matfish-tb`, an exact endgame tablebase solver and `O(1)` lookup crate. Both build in one Cargo workspace with **zero third-party Rust dependencies**.

Dual-licensed under `MIT OR Apache-2.0`. No GPL/AGPL code is included — Stockfish 19 was only ever run as an external UCI process to label training positions and play sparring games.

![How matfish works](docs/assets/architecture.png)

## Quick start

Needs Rust stable (edition 2024).

```bash
cargo build --workspace --release
cargo test --workspace --release

# Quick fixed-depth check
printf "bench 10\nquit\n" | ./target/release/matfish

# Run UCI loop (auto-loads crates/matfish-tb/data/*.mftb from the repo root)
./target/release/matfish
```

On Windows PowerShell:

```powershell
cargo build --workspace --release
cargo test --workspace --release
"bench 10`nquit`n" | & .\target\release\matfish.exe
```

If you want extra speed on your own machine, add `RUSTFLAGS="-C target-cpu=native"` (`+6.1%` NPS on `bench 10` with the exact same node count).

### UCI options

| Option | Default | What it does |
|---|---|---|
| `Hash` | `16` | Transposition table size (MB) |
| `Threads` | `1` | Lazy SMP worker count (`1..=64`) |
| `UseNNUE` | `true` | Turn off to fall back to the tapered HCE eval |
| `EvalFile` | embedded | Load a custom `.mfnn` network |
| `UseTB` | `true` | Probe `matfish-tb` during search |
| `MFTBPath` | auto | Directory holding `.mftb` files |

## How it plays

![Measured Elo progression](docs/assets/elo-progression.png)

All matches ran with [match_elo.py](crates/matfish/scripts/match_elo.py): paired colors across 24 balanced openings at `40 ms/move`, on an Intel Core Ultra 7 270K Plus (8P + 16E) and RTX 3060 Ti.

**Fixed-depth bench** (`1T`, `UseNNUE=true`, `UseTB=true`):

- `bench 8`: `485,923` nodes in `110 ms` (`4.42M NPS`). M1 took `1.62M` nodes, M2 took `441k`, M3 took `263k`.
- `bench 10`: `1,414,113` nodes in `338 ms` (`4.18M NPS`) — **24.5% fewer nodes** than M3 (`1,872,736`).

### Version progression

| Match | Games | W–D–L | Score | Elo (95% CI) | LOS |
|---|---:|---|---:|---|---:|
| M2 (HCE) vs M1 (`1T`) | 96 | 54–32–10 | 72.9% | +172.0 [+116.2, +237.7] | 100.0% |
| M3 old (1M, bad loss) vs M2 (`1T`) | 48 | 0–1–47 | 1.0% | −791.1 | 0.0% |
| M3 (2M quiet) vs M2 (`1T`) | 96 | 59–15–22 | 69.3% | +141.2 [+76.9, +216.4] | 100.0% |
| M4 (4M quiet) vs M3 (`1T`) | 64 | 36–18–10 | 70.3% | +149.8 [+78.6, +235.4] | 100.0% |
| **M4 (4M quiet) vs M2 (`1T`)** | **64** | **43–13–8** | **77.3%** | **+213.3 [+136.0, +316.1]** | **100.0%** |

### Thread scaling (Lazy SMP)

Measured on M3 (same search core as M4):

| Match | Games | W–D–L | Score | Elo (95% CI) | LOS |
|---|---:|---|---:|---|---:|
| `4T` vs `1T` | 48 | 25–21–2 | 74.0% | +181.3 [+113.0, +265.9] | 100.0% |
| `8T` vs `4T` | 48 | 19–26–3 | 66.7% | +120.4 [+57.8, +191.7] | 100.0% |

### Against Stockfish 19

![Stockfish 19 sparring ladder](docs/assets/sf19-ladder.png)

`M4 (8T)` vs `SF19 (1T)` at `40 ms/move`, 24 games per tier. With only 24 games per matchup, the 95% confidence intervals are wide (±120–150 Elo), so treat the ~2,860–2,960 anchor as a rough ballpark rather than an exact rating.

## What didn't work

![What we kept and what we threw out](docs/assets/decisions.png)

Lower validation loss did not automatically mean a stronger engine, so every change had to beat the previous binary head-to-head at `40 ms/move`:

- **Why the first NNUE dropped −791 Elo:** Search and parity were both fine (disabling NNUE tied M2, and Python matched Rust to `0 cp`). The problem was the training target: `MSE(sigmoid)` mixed with noisy `0/1` game outcomes on non-quiet positions (`303.4 cp` RMSE). Switching to pure Stockfish `cp` on 2M quiet, balanced positions with CP-weighted `SmoothL1 + 2.0 * BCEWithLogits` and horizontal flips dropped RMSE to `122.4 cp` and flipped `1T` play from `−791` to `+141` vs M2.
- **Doubling quiet data (`2M → 4M`):** Added another `+149.8 Elo` (`LOS=100%`) without changing the `395 KB` binary footprint (`123.19 cp` quantized RMSE, `10.01 cp` quant-vs-float RMSE).
- **`HL=512` vs `HL=256`:** Bigger net had slightly lower RMSE (`119.87` vs `123.19 cp`), then lost `13–24–27` (`−77.2 Elo`) on speed and cache footprint. Kept `HL=256`.
- **100 vs 60 epochs (4M):** Lower RMSE (`122.01 cp`), lost `20–49–27` (`−25.4 Elo`, `n=96`). Kept `60`.
- **MFNN v2 (4 king buckets + PSQT + 8 output buckets):** Parity matched `0 cp` after fixing two trainer bugs, and val RMSE beat v1 (`81.9` vs `89.3 cp`), but it lost `7–9–32` (`−200.6 Elo`) at `40 ms/move`. Two million rows is just too thin for 4 disjoint king buckets and 8 output buckets. The loader and trainer are still in the repo for bigger runs later.
- **More aggressive pruning:** Dynamic NMP + RFP `d<=7` + LMP `d<=4` lost `−36.3 Elo` (`n=96`), and dynamic NMP alone also lost `−36.3 Elo` (`n=96`). Both reverted.

## Under the hood

```text
crates/matfish/
  src/
    bitboard.rs, position.rs, movegen.rs  # BMI2 PEXT + HQ sliders, ~97M perft NPS, full SEE
    search.rs, tt.rs                      # PVS, Lazy SMP, lockless XOR-TT, NMP, ProbCut, SE, LMR
    nnue.rs, eval.rs                      # AVX2 SCReLU (768->256)x2->1 + tapered HCE fallback
    tb.rs, uci.rs, perft.rs               # 50-move-safe TB probing, UCI loop, perft
  data/matfish_hl256_quiet4m.mfnn         # Embedded default net (394,780 B) + .meta.json
  scripts/                                # Data gen, PyTorch trainers, parity check, Elo runner

crates/matfish-tb/
  src/                                    # #![forbid(unsafe_code)] retrograde solver + verifier
  data/*.mftb                             # KQK, KRK, KPK, KBBK, KBNK (5.67 MB PackBits, 8.18 MB raw)
```

A few details worth calling out:

- The scalar NNUE path is bit-identical to the runtime-dispatched AVX2 `_mm256_madd_epi16` path.
- `matfish-tb` checks all `4,819,082` canonical legal states with `verify_all()`, including KPK underpromotions (`=R` when `=Q` stalemates).
- Tablebase scores are never stored in the TT because Zobrist keys omit the halfmove clock; probes run with strict `halfmove <= 99` guards instead.

## Reproducing the data and tables

```bash
# Rebuild and verify all 5 .mftb tablebases
cargo run --release -p matfish-tb -- crates/matfish-tb/data

# Generate 4M quiet balanced positions (external Stockfish on PATH or --stockfish)
python3 crates/matfish/scripts/gen_nnue_data.py \
  --out crates/matfish/data/sf19_quiet_4m.tsv \
  --positions 4000000 --workers 12 --nodes 4000 \
  --opening-min 2 --opening-max 8 --max-opening-cp 300 \
  --adjudicate-cp 1200 --max-cp 1600 --epsilon 0.03 \
  --quiet-only --wdl-source sf --seed 20261228

# Train and export the default .mfnn v1 network
python3 crates/matfish/scripts/train_nnue.py \
  --data crates/matfish/data/sf19_quiet_4m.tsv \
  --cache-npz crates/matfish/data/sf19_quiet_4m.npz \
  --out crates/matfish/data/matfish_hl256_quiet4m.mfnn \
  --hl 256 --loss hybrid --wdl-lambda 1.0 --eval-k 350 \
  --huber-beta 0.75 --weight-scale 400 --bce-weight 2.0 \
  --hflip --epochs 60 --batch-size 4096 --lr 2e-3 \
  --weight-decay 1e-4 --val-frac 0.04

# Run a paired-color Elo match
python3 crates/matfish/scripts/match_elo.py \
  ./target/release/matfish /path/to/opponent \
  --games 64 --movetime 40 --workers 4 --label "matfish_vs_opponent"
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), your choice.
