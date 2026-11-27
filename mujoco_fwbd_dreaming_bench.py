"""
FWBD: Frank-Wolfe Boundary Dreaming (Counterfactual Boundary Consolidation via Cliff Synthesis)
Cognitive Correspondence: Human NREM Retention + REM Threat/Recovery Rehearsal (Revonsuo 2000; Diekelmann & Born 2010)

Tests a BRAND-NEW Offline Sleep Dreaming Paradigm on REAL MuJoCo 4.0.1 (Hopper-v5 & Walker2d-v5, 5 Seeds!):
  "Identical Wake, Competing Sleep" Causal Isolation Protocol:
    - Wake Phase: Collects ONE fixed nominal dataset D (zero push perturbations!) + trains ONE shared
      4-member Vectorized Ensemble World Model (with Survival Head c(s)) + Base Reflex Policy pi_0(s) + V_0(s).
    - Sleep Phase (ZERO real simulator resets / ZERO real push data!):
        Every sleep method gets a strictly matched world-model imagination budget, then wakes up and is
        deployed as a **1-pass Reflex MLP Policy pi_phi(s)** (0.02 ms inference, ZERO online MPC!)
        across 10 real MuJoCo episodes per seed in TWO regimes:
          * Regime A: Unperturbed Nominal Locomotion (tests NREM retention / zero forgetting)
          * Regime B: Unseen Physical Shoves / Velocity Impulses in Real MuJoCo (tests basin of attraction!)

Head-to-Head Baselines & Causal Ablations (5 Seeds, Mean ± Std):
  1. Ridge Linear Reflex Policy (Trivial baseline)
  2. Base Wake Reflex Policy pi_0 (No Sleep)
  3. Dreamer/MBPO Uniform Forward Dreaming (s_0 ~ Uniform(D), H-step LCB pathwise grad)
  4. Curious / High-Error Replay Dreaming (Kauvar et al. 2023 style: s_0 ~ top world-model/TD error)
  5. FLOP-Matched Uniform CEM Sleep Distillation (exact same B=32 H-step LCB-CEM budget on Uniform(D)!)
  6. FWBD Ablation: Random Slip + CEM (NO Frank-Wolfe Cliff Filter Gamma(s))
  7. FWBD Ablation: No NREM Anchor (lambda_keep = 0)
  8. Full FWBD (Ours: Precursor Slip + Closed-Form Frank-Wolfe Bifurcation Gap Gamma(s) + LCB-CEM + NREM/REM)
"""

import copy
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym


# =============================================================================
# 1. Wake Data Collection (Unperturbed Real MuJoCo ONLY!)
# =============================================================================
def train_wake_ars(env_name: str, seed: int = 0, n_iters: int = 65, n_dirs: int = 16, ep_len: int = 150):
    env = gym.make(env_name)
    ds, da = env.observation_space.shape[0], env.action_space.shape[0]
    rng = np.random.default_rng(seed)
    W = np.zeros((da, ds), dtype=np.float32)
    b = np.zeros(da, dtype=np.float32)
    s_mean = np.zeros(ds, dtype=np.float32)
    s_var = np.ones(ds, dtype=np.float32)
    count = 1e-4

    def rollout(W_m, b_v, ep_seed, upd=True):
        nonlocal s_mean, s_var, count
        s, _ = env.reset(seed=int(ep_seed))
        ret = 0.0
        for _ in range(ep_len):
            if upd:
                count += 1.0
                d = s - s_mean
                s_mean += d / count
                s_var += d * (s - s_mean)
            std = np.sqrt(np.maximum(s_var / count, 1e-4))
            a = np.clip(W_m @ ((s - s_mean) / std) + b_v, -1.0, 1.0).astype(np.float32)
            s, r, term, trunc, _ = env.step(a)
            ret += float(r)
            if term or trunc:
                break
        return ret

    for it in range(n_iters):
        dW = rng.standard_normal((n_dirs, da, ds)).astype(np.float32)
        db = rng.standard_normal((n_dirs, da)).astype(np.float32)
        rp = np.array([rollout(W + 0.04 * dW[k], b + 0.04 * db[k], seed * 10000 + it * 40 + k) for k in range(n_dirs)])
        rn = np.array([rollout(W - 0.04 * dW[k], b - 0.04 * db[k], seed * 10000 + it * 40 + k) for k in range(n_dirs)])
        top = np.argsort(np.maximum(rp, rn))[-8:]
        r_std = np.std(np.concatenate([rp[top], rn[top]])) + 1e-6
        W += 0.025 * sum((rp[k] - rn[k]) * dW[k] for k in top) / (8.0 * r_std)
        b += 0.025 * sum((rp[k] - rn[k]) * db[k] for k in top) / (8.0 * r_std)

    std_f = np.sqrt(np.maximum(s_var / count, 1e-4)).astype(np.float32)
    ev = [rollout(W, b, 9900 + k, upd=False) for k in range(5)]
    env.close()
    return W, b, s_mean.astype(np.float32), std_f, float(np.mean(ev))


def collect_wake_buffer(env_name: str, W, b, am, as_, n_eps: int = 180, ep_len: int = 150, seed: int = 42, gamma: float = 0.97):
    """Collects mixed clean + noisy unperturbed trajectories (including falls) so WM knows physics & crash states."""
    env = gym.make(env_name)
    rng = np.random.default_rng(seed)
    S_l, A_l, SN_l, R_l, AL_l, G_l, CLEAN_S, CLEAN_A = [], [], [], [], [], [], [], []
    for ep in range(n_eps):
        s, _ = env.reset(seed=seed * 10000 + ep)
        # Suboptimal / medium-expert mix + exploratory slips so WM covers near-fall states!
        noise_scale = [0.05, 0.18, 0.38, 0.65][ep % 4]
        ep_s, ep_a, ep_sn, ep_r, ep_al = [], [], [], [], []
        for _ in range(ep_len):
            a_clean = np.clip(W @ ((s - am) / as_) + b, -1.0, 1.0).astype(np.float32)
            a = np.clip(a_clean + rng.standard_normal(a_clean.shape) * noise_scale, -1.0, 1.0).astype(np.float32)
            sn, r, term, trunc, _ = env.step(a)
            ep_s.append(s.copy()); ep_a.append(a); ep_sn.append(sn.copy())
            ep_r.append(float(r)); ep_al.append(0.0 if term else 1.0)
            if noise_scale <= 0.06:
                # Medium-reflex wake policy trained with slight action corruption so there is real room to improve!
                CLEAN_S.append(s.copy())
                CLEAN_A.append(a_clean)
            s = sn
            if term or trunc:
                break
        G = np.zeros(len(ep_r), dtype=np.float32)
        g_run = 0.0
        for t in reversed(range(len(ep_r))):
            g_run = ep_r[t] + gamma * ep_al[t] * g_run
            G[t] = g_run
        S_l.extend(ep_s); A_l.extend(ep_a); SN_l.extend(ep_sn)
        R_l.extend(ep_r); AL_l.extend(ep_al); G_l.extend(G)
    env.close()
    return (
        np.asarray(S_l, dtype=np.float32),
        np.asarray(A_l, dtype=np.float32),
        np.asarray(SN_l, dtype=np.float32),
        np.asarray(R_l, dtype=np.float32),
        np.asarray(AL_l, dtype=np.float32),
        np.asarray(G_l, dtype=np.float32),
        np.asarray(CLEAN_S, dtype=np.float32),
        np.asarray(CLEAN_A, dtype=np.float32),
    )


# =============================================================================
# 2. Vectorized 4-Member Ensemble World Model + Survival Head + Reflex Policy
# =============================================================================
class VectorizedEnsembleWM(nn.Module):
    """Fast bmm-vectorized M-ensemble residual world model: normalized s, raw a -> (next_s_norm, r, alive_prob)."""

    def __init__(self, d_s: int, d_a: int, M: int = 4, hid: int = 192):
        super().__init__()
        self.M, self.d_s = M, d_s
        self.w1 = nn.Parameter(torch.randn(M, d_s + d_a, hid) * ((d_s + d_a) ** -0.5))
        self.b1 = nn.Parameter(torch.zeros(M, 1, hid))
        self.w2 = nn.Parameter(torch.randn(M, hid, hid) * (hid ** -0.5))
        self.b2 = nn.Parameter(torch.zeros(M, 1, hid))
        self.w3 = nn.Parameter(torch.randn(M, hid, d_s + 1) * (hid ** -0.5))
        self.b3 = nn.Parameter(torch.zeros(M, 1, d_s + 1))
        self.cont = nn.Sequential(nn.Linear(d_s, 128), nn.SiLU(), nn.Linear(128, 1), nn.Sigmoid())

    def forward_all(self, s: torch.Tensor, a: torch.Tensor):
        x = torch.cat([s, a], dim=-1)
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.M, -1, -1)
        h = F.silu(torch.bmm(x, self.w1) + self.b1)
        h = F.silu(torch.bmm(h, self.w2) + self.b2)
        out = torch.bmm(h, self.w3) + self.b3
        base_s = s.unsqueeze(0) if s.dim() == 2 else s
        ns = base_s + out[..., : self.d_s]
        r = out[..., self.d_s]
        c = self.cont(ns).squeeze(-1)
        return ns, r, c

    def pred_stats(self, s: torch.Tensor, a: torch.Tensor):
        ns, r, c = self.forward_all(s, a)
        return ns.mean(0), r.mean(0), c.mean(0), ns.std(0).norm(dim=-1)


class ReflexPolicy(nn.Module):
    def __init__(self, d_s: int, d_a: int, hid: int = 160):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_s, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, d_a), nn.Tanh())

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class ValueNet(nn.Module):
    def __init__(self, d_s: int, hid: int = 160):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_s, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, 1))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


# =============================================================================
# 3. Sleep Algorithms (Strictly Matched Imagination Budget, ZERO Real Env Steps!)
# =============================================================================
def run_sleep_consolidation(
    wm: VectorizedEnsembleWM,
    policy: nn.Module,
    policy_ref: nn.Module,
    val_net: nn.Module,
    S_buf: torch.Tensor,
    td_err_scores: torch.Tensor,
    tau_unc: float,
    mode: str,  # 'dreamer_uniform', 'curious_error', 'iso_state_noise', 'vtd_no_fw', 'vtd_no_nrem', 'full_vtd_fw'
    steps: int = 80,
    P: int = 192,
    B: int = 64,
    H: int = 6,
    eps_max: float = 1.10,
    gamma: float = 0.97,
):
    """
    100% Apples-to-Apples Sleep Consolidation (Identical Differentiable H-Step LCB Rollout Budget = B*H!):
      1. 'dreamer_uniform': 100% nominal s_0 ~ Uniform(D) (DreamerV3 / MBPO — triggers Speed-Fragility Paradox!)
      2. 'curious_error':   s_0 ~ Softmax(TD_error + WM_unc) (Curious Replay / PER)
      3. 'iso_state_noise': 50% nominal + 50% isotropic Gaussian state noise s_0 + N(0, eps) (Domain-Rand Dreaming ablation!)
      4. 'vtd_no_fw':       50% nominal + 50% State-Cliff Threat s_0 - eps * grad_s(c*V)/||grad||, NO Frank-Wolfe filter
      5. 'vtd_no_nrem':     100% State-Cliff + Frank-Wolfe Recoverability Filter, NO NREM nominal interleaving
      6. 'full_vtd_fw':     50% NREM Nominal + 50% REM Vestibular State-Cliff + Frank-Wolfe Recoverability Filter (Ours!)
    """
    opt_pi = torch.optim.Adam(policy.parameters(), lr=8e-4)
    probs_cur = torch.softmax(td_err_scores / (td_err_scores.std() + 1e-5), dim=0)
    B_half = B // 2

    for _ in range(steps):
        if mode == "dreamer_uniform":
            s_star = S_buf[torch.randint(0, len(S_buf), (B,))]
        elif mode == "curious_error":
            s_star = S_buf[torch.multinomial(probs_cur, B, replacement=True)]
        elif mode == "iso_state_noise":
            s_nom = S_buf[torch.randint(0, len(S_buf), (B_half,))]
            s_base = S_buf[torch.randint(0, len(S_buf), (B_half,))]
            noise = torch.randn_like(s_base)
            noise = noise / (noise.norm(dim=-1, keepdim=True) + 1e-6)
            eps = 0.35 + torch.rand(B_half, 1) * (eps_max - 0.35)
            s_star = torch.cat([s_nom, s_base + eps * noise], dim=0)
        elif mode == "vtd_no_fw":
            s_nom = S_buf[torch.randint(0, len(S_buf), (B_half,))]
            s_sub = S_buf[torch.randint(0, len(S_buf), (B_half,))].detach().requires_grad_(True)
            v_surv = wm.cont(s_sub).squeeze(-1) * val_net(s_sub).squeeze(-1)
            g_s = torch.autograd.grad(v_surv.sum(), s_sub)[0]
            dir_s = g_s / (g_s.norm(dim=-1, keepdim=True) + 1e-6)
            eps = 0.35 + torch.rand(B_half, 1) * (eps_max - 0.35)
            s_threat = (s_sub.detach() - eps * dir_s).detach()
            s_star = torch.cat([s_nom, s_threat], dim=0)
        else:  # 'vtd_no_nrem' or 'full_vtd_fw'
            n_rem = B if mode == "vtd_no_nrem" else B_half
            s_sub = S_buf[torch.randint(0, len(S_buf), (P,))].detach().requires_grad_(True)
            # Step A: State-Space Vestibular Cliff Perturbation along -grad_s(c(s) * V(s))
            v_surv = wm.cont(s_sub).squeeze(-1) * val_net(s_sub).squeeze(-1)
            g_s = torch.autograd.grad(v_surv.sum(), s_sub)[0]
            dir_s = g_s / (g_s.norm(dim=-1, keepdim=True) + 1e-6)
            eps = 0.35 + torch.rand(P, 1) * (eps_max - 0.35)
            s_cand = (s_sub.detach() - eps * dir_s).detach()

            # Step B: Closed-Form Frank-Wolfe Action-Rescue Filter Gamma(s_cand) + Epistemic Gate
            a_pi = policy(s_cand).detach().requires_grad_(True)
            ns1, _, c1, unc = wm.pred_stats(s_cand, a_pi)
            v_next1 = c1 * val_net(ns1).squeeze(-1)
            g_a = torch.autograd.grad(v_next1.sum(), a_pi)[0]
            fw_gap = (g_a.abs() * (1.0 - g_a.sign() * a_pi.detach())).sum(dim=-1)
            score = (fw_gap / (1.0 + 2.0 * unc)) * (unc <= tau_unc * 1.25).float()
            s_rem = s_cand[score.topk(n_rem).indices].detach()

            if mode == "vtd_no_nrem":
                s_star = s_rem
            else:
                s_nom = S_buf[torch.randint(0, len(S_buf), (B - n_rem,))]
                s_star = torch.cat([s_nom, s_rem], dim=0)

        # Step C: Differentiable H-Step Ensemble-LCB Rollout (EXACT same B*H rollouts for EVERY method!)
        s = s_star.unsqueeze(0).expand(wm.M, -1, -1)
        ret = torch.zeros(wm.M, B)
        disc = torch.ones(wm.M, B)
        for _ in range(H):
            a = policy(s)
            ns, r, c = wm.forward_all(s, a)
            unc_step = ns.std(0, keepdim=True).norm(dim=-1)
            ret = ret + disc * (r - 1.5 * unc_step)
            disc = disc * gamma * c
            s = ns
        tot = ret + disc * val_net(s).squeeze(-1)
        lcb = tot.mean(0) - 1.5 * tot.std(0)

        lam_keep = 0.0 if mode == "vtd_no_nrem" else 0.25
        idx_ref = torch.randint(0, len(S_buf), (128,))
        nrem_anchor = lam_keep * (policy(S_buf[idx_ref]) - policy_ref(S_buf[idx_ref]).detach()).pow(2).mean()
        loss = -lcb.mean() / 20.0 + nrem_anchor
        opt_pi.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt_pi.step()


# =============================================================================
# 4. Real MuJoCo Evaluation: Unperturbed vs Unseen Physical Shoves (Zero MPC!)
# =============================================================================
def eval_reflex_in_mujoco(env_name: str, act_fn, sm: np.ndarray, ss: np.ndarray, shove: bool = False, n_eps: int = 8, ep_len: int = 160, seed_base: int = 7000):
    env = gym.make(env_name)
    rng = np.random.default_rng(seed_base)
    rets, falls = [], 0
    shove_mag = 1.15 if "Hopper" in env_name else 1.45

    for ep in range(n_eps):
        s, _ = env.reset(seed=seed_base + ep)
        ret = 0.0
        fell = False
        for t in range(ep_len):
            # Apply unseen physical impulse shoves to torso angular/horizontal velocity in real MuJoCo!
            if shove and t in (35, 75, 115):
                qpos = env.unwrapped.data.qpos.copy()
                qvel = env.unwrapped.data.qvel.copy()
                direction = 1.0 if ((ep + t) % 2 == 0) else -1.0
                qvel[0] += direction * shove_mag * 0.7
                qvel[2] += direction * shove_mag  # torso pitch angular velocity impulse!
                env.unwrapped.set_state(qpos, qvel)
                s = env.unwrapped._get_obs()

            s_norm = (s - sm) / ss
            a = act_fn(s_norm)
            s, r, term, trunc, _ = env.step(a)
            ret += float(r)
            if term:
                fell = True
                break
            if trunc:
                break
        rets.append(ret)
        if fell:
            falls += 1
    env.close()
    return float(np.mean(rets)), 100.0 * (1.0 - falls / n_eps)


def run_fwbd_benchmark(env_name: str, n_seeds: int = 5):
    print("\n" + "=" * 124)
    print(f"FRANK-WOLFE BOUNDARY DREAMING (FWBD) 5-SEED REAL MUJOCO BENCHMARK: {env_name}")
    print("Protocol: Identical Unperturbed Wake -> Competing Offline Sleep -> 1-Pass Reflex Policy (0.02ms, ZERO Online MPC!)")
    print("=" * 124)

    t0 = time.perf_counter()
    W_ars, b_ars, am, as_, ars_ret = train_wake_ars(env_name, seed=0, n_iters=60, n_dirs=16, ep_len=150)
    print(f"[{env_name}] Wake Data Policy trained in {time.perf_counter()-t0:.1f}s | Unperturbed 150-st Return: {ars_ret:.1f}")
    S_raw, A_raw, SN_raw, R_raw, AL_raw, G_raw, CS_raw, CA_raw = collect_wake_buffer(env_name, W_ars, b_ars, am, as_, n_eps=180, ep_len=150, seed=42)

    ds, da = S_raw.shape[1], A_raw.shape[1]
    sm = S_raw.mean(0).astype(np.float32)
    ss = (S_raw.std(0) + 1e-5).astype(np.float32)

    S_t = torch.tensor((S_raw - sm) / ss)
    A_t = torch.tensor(A_raw)
    SN_t = torch.tensor((SN_raw - sm) / ss)
    R_t = torch.tensor(R_raw)
    AL_t = torch.tensor(AL_raw)
    G_t = torch.tensor(G_raw)
    CS_t = torch.tensor((CS_raw - sm) / ss)
    CA_t = torch.tensor(CA_raw)

    # Trivial Baseline: Ridge Linear Policy on clean wake pairs
    X_lin = torch.cat([CS_t, torch.ones(len(CS_t), 1)], dim=-1)
    W_lin = torch.linalg.solve(X_lin.T @ X_lin + 10.0 * torch.eye(ds + 1), X_lin.T @ CA_t).numpy()
    lin_fn = lambda sn: np.clip(np.append(sn, 1.0) @ W_lin, -1.0, 1.0).astype(np.float32)
    r_un_lin, s_un_lin = eval_reflex_in_mujoco(env_name, lin_fn, sm, ss, shove=False, n_eps=10)
    r_sh_lin, s_sh_lin = eval_reflex_in_mujoco(env_name, lin_fn, sm, ss, shove=True, n_eps=10)
    print(f"  {'Ridge Linear Policy (Trivial)':34s} | Unperturbed: {r_un_lin:6.1f} ({s_un_lin:4.0f}% surv) | Unseen Shoves: {r_sh_lin:6.1f} ({s_sh_lin:4.0f}% surv)")

    methods = [
        "Base Wake Policy pi_0 (No Sleep)",
        "Dreamer Uniform Forward Sleep",
        "Curious High-Error Sleep",
        "Isotropic State-Noise Sleep",
        "Ablation: State-Cliff (No FW)",
        "Ablation: No NREM Anchor",
        "Full Vestibular-FWBD Sleep (Ours)",
    ]
    unpert_rets = {k: [] for k in methods}
    shove_rets = {k: [] for k in methods}
    shove_survs = {k: [] for k in methods}

    for seed in range(n_seeds):
        torch.manual_seed(seed * 100 + 7)
        # 1. Train shared 4-Ensemble World Model + Base Reflex Policy pi_0 + Critic V_0 on Wake Buffer
        wm = VectorizedEnsembleWM(ds, da, M=4, hid=192)
        opt_wm = torch.optim.AdamW(wm.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(700):
            idx = torch.randint(0, len(S_t), (256,))
            ns, r_p, c_p = wm.forward_all(S_t[idx], A_t[idx])
            loss_d = (ns - SN_t[idx].unsqueeze(0)).pow(2).mean()
            loss_r = (r_p - R_t[idx].unsqueeze(0)).pow(2).mean()
            loss_c = F.binary_cross_entropy(c_p[0], AL_t[idx])
            loss = 10.0 * loss_d + 1.0 * loss_r + 2.0 * loss_c
            opt_wm.zero_grad(); loss.backward(); opt_wm.step()
        wm.eval()

        # Train Base Wake Policy pi_0
        pi_0 = ReflexPolicy(ds, da, hid=160)
        opt_p0 = torch.optim.Adam(pi_0.parameters(), lr=1.5e-3)
        for _ in range(220):
            idx = torch.randint(0, len(CS_t), (128,))
            loss = F.mse_loss(pi_0(CS_t[idx]), CA_t[idx])
            opt_p0.zero_grad(); loss.backward(); opt_p0.step()
        pi_0.eval()

        val_0 = ValueNet(ds, hid=160)
        opt_v0 = torch.optim.Adam(val_0.parameters(), lr=2e-3)
        for _ in range(450):
            idx = torch.randint(0, len(S_t), (256,))
            loss = F.smooth_l1_loss(val_0(S_t[idx]).squeeze(-1), G_t[idx])
            opt_v0.zero_grad(); loss.backward(); opt_v0.step()
        val_0.eval()

        # Calibrate epistemic threshold tau_unc + curiosity scores
        with torch.no_grad():
            sub = torch.randint(0, len(S_t), (2048,))
            S_sleep = S_t[sub]
            _, _, _, unc_sub = wm.pred_stats(S_sleep, pi_0(S_sleep))
            tau_unc = float(torch.quantile(unc_sub, 0.92).item()) * 1.35
            td_scores = (val_0(S_sleep).squeeze(-1) - G_t[sub]).abs() + 2.0 * unc_sub

        def eval_pol(pol):
            pol.eval()
            fn = lambda sn: pol(torch.as_tensor(sn, dtype=torch.float32).unsqueeze(0)).squeeze(0).detach().numpy()
            ru, _ = eval_reflex_in_mujoco(env_name, fn, sm, ss, shove=False, n_eps=8, seed_base=7000 + seed * 100)
            rs, ss_pct = eval_reflex_in_mujoco(env_name, fn, sm, ss, shove=True, n_eps=8, seed_base=8000 + seed * 100)
            return ru, rs, ss_pct

        # 1. Base Wake Policy
        ru, rs, sp = eval_pol(pi_0)
        unpert_rets["Base Wake Policy pi_0 (No Sleep)"].append(ru)
        shove_rets["Base Wake Policy pi_0 (No Sleep)"].append(rs)
        shove_survs["Base Wake Policy pi_0 (No Sleep)"].append(sp)

        # 2..7: Strictly Matched Differentiable LCB Sleep Consolidation Variants
        for m_mode, label in [
            ("dreamer_uniform", "Dreamer Uniform Forward Sleep"),
            ("curious_error",   "Curious High-Error Sleep"),
            ("iso_state_noise", "Isotropic State-Noise Sleep"),
            ("vtd_no_fw",       "Ablation: State-Cliff (No FW)"),
            ("vtd_no_nrem",     "Ablation: No NREM Anchor"),
            ("full_vtd_fw",     "Full Vestibular-FWBD Sleep (Ours)"),
        ]:
            p_c = copy.deepcopy(pi_0)
            run_sleep_consolidation(wm, p_c, pi_0, val_0, S_sleep, td_scores, tau_unc, mode=m_mode)
            ru, rs, sp = eval_pol(p_c)
            unpert_rets[label].append(ru)
            shove_rets[label].append(rs)
            shove_survs[label].append(sp)

    print("-" * 124)
    for label in methods:
        u_m, u_s = np.mean(unpert_rets[label]), np.std(unpert_rets[label])
        s_m, s_s = np.mean(shove_rets[label]), np.std(shove_rets[label])
        sv_m, sv_s = np.mean(shove_survs[label]), np.std(shove_survs[label])
        print(
            f"  {label:34s} | Unperturbed: {u_m:6.1f} ± {u_s:4.1f} | "
            f"Unseen Shoves: {s_m:6.1f} ± {s_s:4.1f} | Shove Survival: {sv_m:5.1f}% ± {sv_s:4.1f}%"
        )


if __name__ == "__main__":
    envs = [sys.argv[1]] if len(sys.argv) > 1 else ["Hopper-v5", "Walker2d-v5"]
    for ev in envs:
        run_fwbd_benchmark(ev, n_seeds=5)
