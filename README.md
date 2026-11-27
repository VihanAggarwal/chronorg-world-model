# ChronoRG & KSSO — Novel World Model Primitives

Research prototypes and empirical benchmarks for two novel world-model primitives developed through iterative adversarial refinement:

1. **`ChronoRG` (Causal Renormalization-Group World Model)** — Breaks the $O(T)$ autoregressive rollout & planning wall via **Distributional Chapman-Kolmogorov Semigroup Bootstrapping**, **Multi-Scale Compactified Horizon Clocks** ($s_j = 1 - e^{-\alpha/\tau_j}$), and **$O(\log T)$ Semigroup-Exact Quotient Flow-Matching Bisection**.
2. **`KSSO` & `Scattering Attention` (Kinetic-Sphere Scattering Operator)** — Single-pass, zero-solver non-smooth contact/friction/multi-body scattering primitives with exact algebraic passivity ($\Delta E \le 0$), exact momentum conservation, and exact 1-homogeneity on the unit kinetic sphere $\mathbb{S}^{d-1}_M$.

---

## Repository Contents

### Flagship `ChronoRG` Suite ($O(\log T)$ World Modeling & Planning)
- `chronorg_v4_bestpaper.py` — **ChronoRG v4**: Multi-scale log-spaced compactified clocks ($\tau \in \{0.5, 2, 8, 32, 128\}$), explicit semigroup associativity regularization, EMA Chapman-Kolmogorov bootstrapping (trained ONLY on $T=16$), and $O(\log T)$ Quotient Flow-Matching Bisection benchmarked against **Stabilized LayerNorm FlatWM**, **$O(T)$ MPPI**, and **$O(T)$ Colored-Noise iCEM** at $T=64, 256, 1024$.
- `chronorg_v5_ablations.py` — **4-Way Component Ablation Table**: isolates Associativity Regularization, Multi-Scale Clocks, Beam Search (`beam=4` vs `beam=1`), and Leaf Polish.
- `chronorg_v5_pixel_maze_100.py` — **$N=100$ Episode Raw-Pixel Sparse-Reward U-Maze Benchmark** (with 95% Wilson CIs & failure-mode breakdown) comparing `Myopic Flat-H15`, `TD-Flat-H15` (Bellman $V_\phi$ critic), `Flat-H128` MPPI, and `Pixel-ChronoRG v5` from raw `24x24` pixels (zero $(x, y)$ labels).
- `chronorg_pixel_maze.py` — Earlier 20-episode raw-pixel U-Maze prototype (`35%` vs `25%` Flat-H128 / `0%` Myopic H15).
- `chronorg_v3_flow_plan.py` / `chronorg_v2_breakthrough.py` / `chronorg_exp.py` — Progressive iterations of `ChronoRG` (v1 → v3).

### `KSSO` & `Scattering Attention` Suite (Non-Smooth Physics & Conservation)
- `ksso.py` — `KSSOLayer`, `KSSOWorldModel`, `CoercivePolyakKSSOWorldModel` (`CP-KSSO`), and MLP/ResMLP baselines.
- `benchmark.py` — 3 progressive OOD physics benchmarks: (1) 2D Non-Associative Coulomb Stick-Slip (`10x` & `100x` OOD), (2) 2-Body Collision (unseen `5x` mass ratio + `5x` velocity), (3) 50-Step Multi-Contact 2D Room (`5x` OOD actions).
- `pixel_benchmark.py` — Unsupervised `24x24` Pixel-to-Latent `CP-KSSO` vs. `Pixel-RSSM` (Dreamer-style) vs. `Pixel-ResMLP`.
- `scattering_attention_bench.py` — $O(N)$ QR-Slot & $O(N^2)$ Mass-Laplacian **Scattering Attention** vs. PyTorch `MultiheadAttention` on multi-body $N=6 \to N=16$ zero-shot collisions (`5x` OOD velocity).

### Falsified / Killed Tracks (For Ablations & Negative Results)
- `dual_moreau_bench.py` — Domain-agnostic Dual-Moreau Reflected Resolvent falsification test.
- `kairos_exp.py` — Track 1 (`KAIROS` continuous-time event-driven unitary scattering — killed due to event-swap gradient cliffs).
- `vaf_exp.py` — Track 2 (`VAF` parallel spacetime Proximal Gauss-Newton — killed as flagship due to $O(T d^3)$ scaling).

---

## Verified Key Results (CPU PyTorch)

### 1. `ChronoRG v4/v5` — 64× Horizon Extrapolation & $T=256$ Control (Trained ONLY on $T=16$)
| Method | $T=256$ MSE | $T=1024$ MSE (64×) | $T=256$ True-Sim Goal Dist | Speed |
| :--- | :---: | :---: | :---: | :---: |
| `Random Baseline` | — | — | `1.990` | — |
| `Stabilized LayerNorm FlatWM` + `O(T) MPPI` | `2.482` | `34.003` | `0.388` | `82.3 ms/plan` |
| `Stabilized LayerNorm FlatWM` + `O(T) iCEM` | `2.482` | `34.003` | `0.233` | `124.4 ms/plan` |
| **`ChronoRG v5` (`beam=1` + Quotient Flow + Polish)** | **`1.076`** *(2.3×)* | **`1.004`** *(33.9×)* | **`0.210`** *(Beats iCEM)* | **`~8–20 ms`** *(6×–15× faster)* |
| `  w/o Leaf Polish` | `1.076` | `1.004` | `0.247` | — |
| `  w/o Multi-Scale Clocks` | `0.865` | `0.936` | **`3.463`** *(16.5× collapse)* | — |

### 2. `KSSO` & `Scattering Attention`
- **2D Coulomb Stick-Slip (`100x` OOD):** `KSSO` achieves **334× lower MSE** than MLP/ResMLP with **`0.00` energy violation**.
- **2-Body Collision (`5x` unseen mass ratio + `5x` velocity):** `KSSO` achieves **21,000× lower MSE** than MLP and **760× lower momentum error** with **`0.00` energy violation**.
- **Multi-Body `Scattering Attention` ($N=6 \to N=16$ zero-shot + `5x` velocity):** `O(N^2) ScatAttn` runs **faster** than PyTorch `MultiheadAttention`, achieves **6.9×–8.5× lower OOD MSE**, **`2.26e-6` momentum error** (10,000,000× better), and **`0.00` energy violation**.

---

## Honest Open Gaps & Next Steps (From Adversarial Review)
1. **Pixel U-Maze statistical separation:** Current $N=100$ run (`15.0% [9.3, 23.3]` vs `10.0% [5.5, 17.4]` for `TD-Flat-H15` & `Flat-H128`) is underpowered ($p \approx 0.28$), though `Pixel-ChronoRG v5` cleared the left corridor `100%` of the time (`0/85` stuck left) at `3.6x` speedup (`9.3 ms` vs `33.1 ms`). Fixing the U-turn bottleneck is the next immediate step.
2. **Beam exploitation:** `beam=4` (`0.448`) underperformed `beam=1` (`0.210`) on $T=256$ control due to coarse-scale model exploitation; investigate uncertainty-penalized beam scoring.
3. **GPU-scale validation:** Scale `ChronoRG` to **OGBench** (`pointmaze-giant`, `antmaze-large`, `visual-cube`) and **ManiSkill3** against **TD-MPC2**, **DreamerV3**, **QRL**, and **Hierarchical Diffuser**.

---

## Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy
python chronorg_v4_bestpaper.py
python chronorg_v5_ablations.py
python chronorg_v5_pixel_maze_100.py
python benchmark.py
python scattering_attention_bench.py
```
