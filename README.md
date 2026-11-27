# World-Model Test-Time Adaptation & Latent MRAC Benchmarks (`BE-LGN` / `CC-AMD`)

Empirical benchmarks, ablations, and documented negative results for zero-shot test-time adaptation of nominal proprioceptive world models in **MuJoCo 4.0.1** (`Hopper-v5`, `Walker2d-v5`, `HalfCheetah-v5`), alongside archived earlier prototypes (`ChronoRG`, `KSSO`).

---

## 1. What This Repository Actually Implements (Explicit Prior-Art Attribution)

Rather than claiming standalone mathematical primitives from scratch, the current MuJoCo experiments (`mujoco_cc_amd_benchmark.py`, `mujoco_be_lgn_master.py`, `latent_be_lgn_highreturn.py`) evaluate **latent-space compositions of established ideas from adaptive control, sim-to-real transfer, Bayesian model selection, and motor control**:

1. **`BE-LGN` (Subspace Laplace + Conformal Gate + Pseudoinverse Reallocation):**
   - **Subspace Laplace model selection:** Closed-form Laplace log-Bayes-factor (*MacKay, 1992; Immer et al., 2021; Daxberger et al., 2021*) over three candidate tangent subspaces of a frozen dynamics ensemble (`M1`: linear input action matrix $a \mapsto (I + A_a)a$; `M2`: top-$K$ Fisher hidden-layer eigenmodes; `M3`: penultimate ridge/BLR), computed via forward-mode AD (`torch.func.jacfwd`).
   - **Split-conformal change threshold:** Calibrates the structural gate $\hat{\eta}_{1-\alpha}$ on held-out nominal rollouts (*Vovk et al., 2005; Volkhonskiy et al., 2017*) to handle finite-capacity neural approximation bias.
   - **Actuator reallocation & anchored TTT:** Applies damped pseudoinverse reallocation (*Zhang & Jiang, 2008*) when `M1` triggers, paired in `CC-AMD` with `L2-SP` / MAP-anchored slow dynamics updates (*Li et al., 2018; Smith, Ghazizadeh & Shadmehr, 2006*).
2. **`Mirror-Dream` (`CMD` — Multi-Step Latent Model-Reference Adaptive Control):**
   - **Direct relation to MRAC & inverse-dynamics transfer:** Rolling out a nominal reference trajectory $z^{\text{ref}}_{1:L}$ under $(f_0, \pi_0)$ and training a residual policy $\pi_\omega$ under $(\hat{f}, \pi_\omega)$ to track $z^{\text{ref}}_{1:L}$ + $D_\theta(z^{\text{ref}}_{1:L})$ is **Model-Reference Adaptive Control (MRAC)** (*Whitaker, 1958; Landau, 1979; Ioannou & Sun, 1996*) and a multi-step pathwise analogue of **Christiano et al. (2016)** ([arXiv:1610.03518](https://arxiv.org/abs/1610.03518)) and **Grounded Action Transformation** (*Hanna & Stone, 2017*) executed inside an online-adapted latent model.
   - **Role in this repo:** Used strictly as a **controlled ablation against Dreamer-style online scalar value maximization (`R + γV`)** to isolate why scalar value-dreaming degrades online on nominal/shifted bipeds (`THEORY.md`).

See [`THEORY.md`](THEORY.md) for mathematical details, explicit assumptions, and failure-mode analysis.

---

## 2. 5-Seed Closed-Loop MuJoCo 4.0.1 Results (`mujoco_cc_amd_benchmark.py`)

**Protocol:** Single nominal 48D Residual-LayerNorm 3-ensemble world model + deterministic reflex policy $\pi_0(z)$ trained per seed (`5` seeds $\times$ `2` eval episodes per shift; `150`-step episodes; surprise shift injected at `t = 25`; post-shift return accumulated over `t = 25..150`, max `125` steps; rolling `N = 16` transition buffer updated every `8` steps; **zero online MPPI** at test time). Raw machine outputs are saved in:
- [`results_cc_amd_Hopper-v5.json`](results_cc_amd_Hopper-v5.json)
- [`results_cc_amd_Walker2d-v5.json`](results_cc_amd_Walker2d-v5.json)
- [`results_cc_amd_HalfCheetah-v5.json`](results_cc_amd_HalfCheetah-v5.json)

*(Note: `Model-Free Online PG` is a privileged baseline that observes true environment rewards at test time; all world-model methods receive zero test-time rewards. `MAP-TTT + Value-Dream (R+V)` uses the exact same `L2-SP`/MAP-anchored Adam world-model update as `MAP-TTT + Mirror-Dream`, isolating the policy objective `max(R + γV)` vs. latent MRAC reference tracking).*

### 2A. `Hopper-v5` (3-DOF Monoped — Post-Shift Return `Mean ± Std`, 5 Seeds)

| Method | Nominal `1.0x` | Gravity `1.45x` + Damp | Heavy Torso `2.2x` | Act `0.45x` + Mass `1.5x` | Cross-Coupled `35°` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Frozen Habit pi_0` | `425.1 ± 13.4` (`120.1` st) | `243.8 ± 8.1` (`74.7` st) | `345.3 ± 19.0` (`103.6` st) | `171.4 ± 1.8` (`69.0` st) | `76.5 ± 65.0` (`35.7` st) |
| `Model-Free Online PG` *(uses reward)* | `420.6 ± 22.1` | `256.8 ± 26.5` | `383.2 ± 39.6` | `166.8 ± 0.4` | `200.6 ± 115.3` |
| `MAP-TTT + Value-Dream (R+V)` | `285.1 ± 121.1` (`92.5` st) | `223.7 ± 74.2` | `280.7 ± 130.2` | `152.7 ± 59.0` | `121.0 ± 136.9` |
| `BLR + Mirror-Dream` | **`441.7 ± 7.3`** (`123.8` st) | `257.6 ± 8.9` | `390.5 ± 43.5` | **`172.1 ± 1.7`** | `188.8 ± 28.1` |
| `MAP-TTT + Mirror-Dream` | `435.1 ± 12.7` (`123.9` st) | **`263.9 ± 5.6`** (`79.8` st) | **`402.0 ± 36.7`** (`113.9` st) | `171.8 ± 2.9` | `249.8 ± 28.7` |
| `BE-LGN (No Dreaming)` | `425.1 ± 13.4` (`0` `M1`) | `243.8 ± 8.1` | `332.8 ± 36.8` | `163.0 ± 2.9` | `262.8 ± 10.5` |
| `CC-AMD (BE-LGN + Mirror)` | `436.9 ± 10.6` (`0` `M1`) | `252.9 ± 9.7` (`76.9` st) | `395.6 ± 45.2` (`113.3` st) | `165.7 ± 1.9` | **`317.6 ± 46.4`** (`106.1` st) |

### 2B. `Walker2d-v5` (6-DOF Biped — Post-Shift Return `Mean ± Std`, 5 Seeds)

| Method | Nominal `1.0x` | Gravity `1.45x` + Damp | Heavy Torso `2.2x` | Act `0.45x` + Mass `1.5x` | Cross-Coupled `35°` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Frozen Habit pi_0` | **`305.9 ± 24.8`** (`123.4` st) | `261.0 ± 32.6` (`102.0` st) | **`296.6 ± 27.8`** (`118.4` st) | `207.6 ± 7.4` | `50.9 ± 19.6` (`48.5` st) |
| `Model-Free Online PG` *(uses reward)* | `272.1 ± 19.7` | `249.7 ± 40.7` | `268.7 ± 54.8` | `195.8 ± 17.1` | `88.6 ± 54.4` |
| `MAP-TTT + Value-Dream (R+V)` | `151.6 ± 37.0` (`106.7` st) | `178.4 ± 47.6` | `155.5 ± 44.0` | `180.2 ± 36.1` | `181.8 ± 63.4` |
| `BLR + Mirror-Dream` | `302.0 ± 23.1` | `262.7 ± 33.1` | `288.4 ± 39.4` | `196.7 ± 13.5` | `141.7 ± 120.0` |
| `MAP-TTT + Mirror-Dream` | `279.1 ± 41.9` | **`279.6 ± 42.0`** (`109.3` st) | `254.7 ± 48.7` | **`207.8 ± 16.3`** | `118.1 ± 106.6` |
| `BE-LGN (No Dreaming)` | **`305.9 ± 24.8`** (`0` `M1`) | `261.0 ± 32.6` | **`296.6 ± 27.8`** (`0` `M1`) | **`207.8 ± 7.2`** | **`204.6 ± 96.1`** (`97.4` st) |
| `CC-AMD (BE-LGN + Mirror)` | `266.2 ± 33.0` (`7` `M1`) | `254.0 ± 45.5` | `248.3 ± 45.8` | `193.3 ± 22.7` | `155.4 ± 107.8` (`82.6` st) |

### 2C. `HalfCheetah-v5` (6-DOF Sprinting Quadruped — Post-Shift Return `Mean ± Std`, 5 Seeds)

| Method | Nominal `1.0x` | Gravity `1.45x` + Damp | Heavy Torso `2.2x` | Act `0.45x` + Mass `1.5x` | Cross-Coupled `35°` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Frozen Habit pi_0` | **`515.3 ± 38.1`** | `14.3 ± 6.8` | **`395.7 ± 84.2`** | **`19.6 ± 6.0`** | `217.0 ± 12.8` |
| `Model-Free Online PG` *(uses reward)* | `395.0 ± 95.4` | `18.7 ± 11.0` | `303.7 ± 89.0` | `13.5 ± 10.8` | `163.0 ± 45.4` |
| `MAP-TTT + Value-Dream (R+V)` | `313.6 ± 96.6` | `19.8 ± 22.6` | `306.0 ± 109.8` | `6.1 ± 4.8` | `151.7 ± 38.0` |
| `BLR + Mirror-Dream` | `446.8 ± 82.0` | `17.0 ± 10.7` | `305.7 ± 129.9` | `16.0 ± 6.7` | **`231.6 ± 44.4`** |
| `MAP-TTT + Mirror-Dream` | `392.0 ± 105.9` | `11.4 ± 7.1` | `233.6 ± 127.7` | `4.7 ± 7.9` | `212.3 ± 26.6` |
| `BE-LGN (No Dreaming)` | **`515.3 ± 38.1`** (`0` `M1`) | **`23.3 ± 20.1`** | **`395.7 ± 84.2`** (`0` `M1`) | **`19.6 ± 6.0`** | `205.5 ± 46.3` |
| `CC-AMD (BE-LGN + Mirror)` | `428.1 ± 122.6` (`0` `M1`) | `9.0 ± 6.2` | `280.4 ± 82.2` | `6.6 ± 11.1` | `219.6 ± 58.5` |

---

## 3. Unvarnished Takeaways & Limitations (What Works vs. What Fails)

1. **Online Scalar Value-Dreaming (`R + γV`) Consistently Degrades Online Policies (`3/3` Envs):**
   - Holding world-model adaptation fixed (`MAP-TTT`), updating a policy online via Dreamer-style scalar return (`MAP-TTT + Value-Dream`) loses `-32.9%` on `Hopper-v5` Nominal (`425.1 → 285.1`), `-50.4%` on `Walker2d-v5` Nominal (`305.9 → 151.6`), and `-39.1%` on `HalfCheetah-v5` Nominal (`515.3 → 313.6`) due to optimistic OOD value/continuation extrapolation. *(Note: an earlier `-57%` nominal drop observed in Latent MPPI came from unanchored Adam TTT with $\lambda = 0$, which is fixed in [`latent_be_lgn_highreturn.py`](latent_be_lgn_highreturn.py) by `L2-SP` anchoring).*
2. **Split-Conformal `BE-LGN (No Dreaming)` Preserves Nominal Performance (`0` False `M1` Triggers Across All 3 Envs), While `Cross-Coupled 35°` Gains Reflect Structural Fault Matching:**
   - `BE-LGN (No Dreaming)` matches `Frozen` identically on Nominal across `Hopper-v5` (`425.1`), `Walker2d-v5` (`305.9`), and `HalfCheetah-v5` (`515.3`), and recovers `Cross-Coupled 35°` on bipeds (`Hopper-v5`: `76.5 → 262.8`; `Walker2d-v5`: `50.9 → 204.6`).
   - **Important caveat:** `Cross-Coupled 35°` applies a linear orthogonal rotation to action channels, which directly matches hypothesis `M1`'s parameterization $a \mapsto (I + A_a)a$. This validates zero-shot latent actuator system identification, *not* general nonlinear physics adaptation.
3. **`Mirror-Dream` (`CC-AMD` / `MAP-TTT + Mirror`) Helps `Hopper-v5`, Ties Privileged `Online PG`, and Hurts `Walker2d-v5` / `HalfCheetah-v5`:**
   - On 3-DOF `Hopper-v5`, `MAP-TTT + Mirror-Dream` and `CC-AMD` improve over `Frozen` on `Gravity 1.45x + Damping` (`263.9 ± 5.6` / `252.9 ± 9.7` vs `243.8 ± 8.1`) and `Heavy Torso 2.2x` (`402.0 ± 36.7` / `395.6 ± 45.2` vs `345.3 ± 19.0`) without test-time rewards—matching privileged `Model-Free Online PG` (`256.8` / `383.2`), while `MAP-TTT + Mirror-Dream` slightly outperforms `CC-AMD` on pure non-actuator shifts because `CC-AMD` uses stronger prior shrinkage when `M0` is selected.
   - On 6-DOF `Walker2d-v5` and bang-bang torque-saturated `HalfCheetah-v5`, online `Mirror-Dream` **underperforms `Frozen` and `BE-LGN (No Dreaming)`** on Nominal (`Walker2d`: `266.2` vs `305.9`; `HalfCheetah`: `428.1` vs `515.3`) and `Heavy Torso 2.2x` (`Walker2d`: `248.3` vs `296.6`; `HalfCheetah`: `280.4` vs `395.7`). On `Walker2d-v5`, online residual policy updates break split-conformal exchangeability (`7` false `M1` triggers on Nominal); on `HalfCheetah-v5`, forcing a torque-saturated quadruped to chase an unreachable nominal sprint trajectory slows forward velocity.
4. **Torque Saturation & Missing Multi-Physics Baselines:**
   - Under `Actuator 0.45x + Mass 1.5x`, all methods saturate physical joint torque limits (`~165–172` on `Hopper-v5`, `~193–208` on `Walker2d-v5`, `~5–20` on `HalfCheetah-v5`).
   - Standard multi-physics / sim-to-real baselines not yet included in `mujoco_cc_amd_benchmark.py`: **RMA** (*Kumar et al., 2021*), **Domain Randomization**, **online model adaptation + MPC** (*Nagabandi et al., 2019*; partially evaluated on `HalfCheetah-v5` in [`latent_be_lgn_highreturn.py`](latent_be_lgn_highreturn.py)), and **1-step learned inverse dynamics** (*Christiano et al., 2016*).

---

## 4. Additional MuJoCo Benchmarks in This Repository

- [`mujoco_be_lgn_master.py`](mujoco_be_lgn_master.py) — **8-Shift Open-Loop `H = 25` Rollout Benchmark** (`HalfCheetah-v5` & `Hopper-v5`, 3 seeds, `N = 15` adaptation steps): compares `Frozen`, `Adam TTT`, `Last-Layer BLR`, `M1` only, `M2` only, and `BE-LGN`. *(Includes documented negative result on `Hopper-v5` `Friction 0.25x`, where `N = 15` steps under-sample discontinuous stick-slip transitions).*
- [`latent_be_lgn_highreturn.py`](latent_be_lgn_highreturn.py) & [`tdmpc2_latent_be_lgn.py`](tdmpc2_latent_be_lgn.py) — **Online Latent MPPI + Split-Conformal `BE-LGN`** on `HalfCheetah-v5` (`120`-step episodes, shift at `t = 40`), comparing `Frozen`, `L2-SP`/MAP-anchored `TTT`, `Last-Layer BLR`, and `Latent BE-LGN`.
- [`mujoco_fwbd_dreaming_bench.py`](mujoco_fwbd_dreaming_bench.py) — **5-Seed Offline Sleep Consolidation Benchmark** (`Hopper-v5` & `Walker2d-v5`): documents a **Speed–Fragility trade-off** where uniform forward value-dreaming increases unperturbed speed while reducing impulse-shove survival, alongside a **negative result** showing isotropic state-noise + CEM matches or outperforms Frank-Wolfe cliff selection (`FWBD`).

---

## 5. Archive & Post-Mortem on Earlier Toy Prototypes (`ChronoRG` & `KSSO`)

Earlier scripts in the root directory (`chronorg_*.py`, `ksso.py`, `benchmark.py`, `scattering_attention_bench.py`) are retained strictly for reproducibility and audit history. Post-mortem evaluation identified two decisive flaws in those earlier prototypes:
1. **`ChronoRG` (`chronorg_v4_bestpaper.py`, `chronorg_v5_ablations.py`):** The synthetic 2D environment applied `0.985` per-step velocity damping and `0.8` bounce restitution, causing initial conditions to wash out by $T \approx 256$; predicting the mean final state (`0.83` MSE) or linear regression on recent actions (`0.13` MSE) beat `ChronoRG` (`1.004` MSE), and `beam=4` (`0.448`) underperformed `iCEM` (`0.233`).
2. **`KSSO` (`ksso.py`, `benchmark.py`):** `KSSO` embedded the exact textbook two-body impulse update used by `benchmark.py` to generate synthetic collision data, winning by structural construction rather than general contact learning.

---

## 6. Reproducing the MuJoCo Benchmarks

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy "gymnasium[mujoco]"

# 5-seed closed-loop CC-AMD / BE-LGN / Mirror-Dream benchmark (writes results_cc_amd_<env>.json)
python mujoco_cc_amd_benchmark.py Hopper-v5 5
python mujoco_cc_amd_benchmark.py Walker2d-v5 5
python mujoco_cc_amd_benchmark.py HalfCheetah-v5 5

# 8-shift open-loop H=25 BE-LGN rollout benchmark
python mujoco_be_lgn_master.py

# Latent MPPI + Split-Conformal BE-LGN + MAP-TTT on HalfCheetah-v5
python latent_be_lgn_highreturn.py

# 5-seed offline sleep dreaming benchmark
python mujoco_fwbd_dreaming_bench.py
```
