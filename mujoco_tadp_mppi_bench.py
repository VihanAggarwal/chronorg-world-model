"""
Real MuJoCo Active Planning (MPPI) Exploitation Benchmark:
Tests Trajectory-Adjoint Delta-Method Planning (TADP) on 3 real MuJoCo 4.0.1 environments:
  - HalfCheetah-v5 (locomotion, contact push-off exploitation)
  - Pusher-v5      (object manipulation, phantom puck-push exploitation)
  - Hopper-v5      (unstable balance + footstrike impacts)

Head-to-head baselines (3 seeds x 5 eval episodes, Mean ± Std):
  1. Random Policy (trivial floor)
  2. 1-Step ResMLP MPPI (rho = 0, unregularized baseline)
  3. Per-Step Last-Layer Laplace MPPI (critical ablation: same model & L, no rollout adjoint)
  4. 5-Ensemble ResMLP MPPI (pessimistic mean - rho*std, 5x training & inference cost)
  5. TADP MPPI (Ours: single SkipResMLP, exact trajectory-adjoint Gauss-Newton lower bound)

Reports:
  - Real MuJoCo Episodic Return (higher is better)
  - Exploitation Gap: E[R_pred(a*) - R_true_1step_or_Hstep] (closer to 0 is better)
  - CPU Wall-Clock Time (train + plan ms/step)
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym


# =============================================================================
# 1. Offline Dataset Collection (Real MuJoCo C-Engine)
# =============================================================================
def collect_offline_data(env_name: str, n_transitions: int = 12000, seed: int = 0):
    env = gym.make(env_name)
    rng = np.random.default_rng(seed)
    act_low, act_high = env.action_space.low, env.action_space.high

    S, A, DS, R = [], [], [], []
    ep = 0
    while len(S) < n_transitions:
        s, _ = env.reset(seed=int(seed * 10000 + ep))
        ep += 1
        a = rng.uniform(act_low, act_high) * 0.5
        # Mix 50% smooth OU exploration, 50% higher-amplitude uniform exploration
        smooth_mode = (ep % 2 == 0)
        for t in range(100):
            if smooth_mode:
                if t % 3 == 0:
                    a = 0.6 * a + 0.4 * rng.uniform(act_low, act_high) * 0.8
            else:
                a = rng.uniform(act_low, act_high) * 0.85
            a_c = np.clip(a, act_low, act_high).astype(np.float32)
            sn, rew, term, trunc, _ = env.step(a_c)
            S.append(s.copy())
            A.append(a_c)
            DS.append((sn - s).copy())
            R.append(float(rew))
            s = sn
            if len(S) >= n_transitions or term or trunc:
                break
    env.close()
    return (
        np.asarray(S, dtype=np.float32),
        np.asarray(A, dtype=np.float32),
        np.asarray(DS, dtype=np.float32),
        np.asarray(R, dtype=np.float32),
    )


# =============================================================================
# 2. Skip-Augmented 1-Step ResMLP + TADP / Laplace Statistics
# =============================================================================
class SkipResMLP(nn.Module):
    def __init__(self, ds: int, da: int, dh: int = 128):
        super().__init__()
        self.ds, self.da, self.dh = ds, da, dh
        self.net = nn.Sequential(
            nn.Linear(ds + da, dh), nn.SiLU(),
            nn.Linear(dh, dh), nn.SiLU(),
        )
        self.D = dh + ds + da + 1
        self.W = nn.Parameter(torch.empty(ds + 1, self.D))
        nn.init.xavier_uniform_(self.W)

    def features(self, s_bar: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s_bar, a], dim=-1)
        ones = torch.ones(*x.shape[:-1], 1, device=x.device, dtype=x.dtype)
        return torch.cat([self.net(x), x, ones], dim=-1)

    def forward(self, s_bar: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.features(s_bar, a) @ self.W.T


def train_model(S_t, A_t, Y_t, ds, da, seed=0, epochs=35, bs=256):
    torch.manual_seed(seed)
    model = SkipResMLP(ds, da, dh=128)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    N = len(S_t)
    for _ in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            pred = model(S_t[idx], A_t[idx])
            loss = F.mse_loss(pred, Y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def fit_tadp_stats(model: SkipResMLP, S_bar: torch.Tensor, A: torch.Tensor, Y: torch.Tensor, lam: float = 1.0):
    phi = model.features(S_bar, A)  # (N, D)
    resid = Y - phi @ model.W.T     # (N, ds + 1)
    sigma_hat = resid.pow(2).mean(dim=0).sqrt().clamp_min(1e-4)
    Lambda = phi.T @ phi + lam * torch.eye(model.D, device=phi.device)
    L = torch.linalg.cholesky(Lambda)
    return L, sigma_hat


# =============================================================================
# 3. MPPI Scorers: Vanilla, Per-Step Laplace, 5-Ensemble, TADP
# =============================================================================
@torch.no_grad()
def score_vanilla(model, s0, a_seq, stats, gamma=0.99):
    H, K, _ = a_seq.shape
    s = s0.unsqueeze(0).expand(K, -1)
    R = torch.zeros(K)
    disc = 1.0
    for t in range(H):
        s_bar = (s - stats["mu_s"]) / stats["std_s"]
        y = model(s_bar, a_seq[t])
        r = y[:, -1] * stats["std_r"] + stats["mu_r"]
        R = R + disc * r
        s = s + y[:, :-1] * stats["std_ds"] + stats["mu_ds"]
        disc *= gamma
    return R, R


@torch.no_grad()
def score_per_step_laplace(model, s0, a_seq, stats, L, beta=1.0, gamma=0.99):
    H, K, _ = a_seq.shape
    s = s0.unsqueeze(0).expand(K, -1)
    R = torch.zeros(K)
    pen = torch.zeros(K)
    disc = 1.0
    for t in range(H):
        s_bar = (s - stats["mu_s"]) / stats["std_s"]
        phi = model.features(s_bar, a_seq[t])
        y = phi @ model.W.T
        psi = torch.linalg.solve_triangular(L, phi.T, upper=False).T
        pen = pen + disc * psi.norm(dim=-1)
        r = y[:, -1] * stats["std_r"] + stats["mu_r"]
        R = R + disc * r
        s = s + y[:, :-1] * stats["std_ds"] + stats["mu_ds"]
        disc *= gamma
    return R - beta * pen, R


@torch.no_grad()
def score_ensemble(models, s0, a_seq, stats, rho=1.5, gamma=0.99):
    Rs = []
    for m in models:
        r_m, _ = score_vanilla(m, s0, a_seq, stats, gamma=gamma)
        Rs.append(r_m)
    Rs = torch.stack(Rs, dim=0)  # (M, K)
    mean_R = Rs.mean(dim=0)
    std_R = Rs.std(dim=0)
    return mean_R - rho * std_R, mean_R


def score_tadp(model, s0, a_seq, stats, L, sigma_hat, rho=2.0, gamma=0.99):
    H, K, _ = a_seq.shape
    s = s0.unsqueeze(0).expand(K, -1)
    ys, phis = [], []
    R = torch.zeros(K)
    disc = 1.0
    for t in range(H):
        s_bar = (s - stats["mu_s"]) / stats["std_s"]
        phi_t = model.features(s_bar, a_seq[t])
        y_t = phi_t @ model.W.T
        ys.append(y_t)
        phis.append(phi_t.detach())
        r = y_t[:, -1] * stats["std_r"] + stats["mu_r"]
        R = R + disc * r
        s = s + y_t[:, :-1] * stats["std_ds"] + stats["mu_ds"]
        disc *= gamma

    alphas = torch.stack(torch.autograd.grad(R.sum(), ys), dim=0)  # (H, K, ds+1)
    phi_traj = torch.stack(phis, dim=0)                            # (H, K, D)
    psi = torch.linalg.solve_triangular(
        L, phi_traj.reshape(-1, model.D).T, upper=False
    ).T.reshape(H, K, model.D)
    G_white = torch.einsum("hkj,hkd->kjd", alphas, psi)            # (K, ds+1, D)
    sigma_tadp = (G_white * sigma_hat[None, :, None]).flatten(1).norm(dim=1)
    return R.detach() - rho * sigma_tadp, R.detach()


# =============================================================================
# 4. MPPI Planner Loop & Real MuJoCo Evaluation
# =============================================================================
def mppi_plan(s0_np, scorer_fn, da, act_low, act_high, mean_a, H=12, K=64, iters=3, temp=0.5, noise_std=0.45):
    s0 = torch.as_tensor(s0_np, dtype=torch.float32)
    low = torch.as_tensor(act_low, dtype=torch.float32)
    high = torch.as_tensor(act_high, dtype=torch.float32)

    for _ in range(iters):
        eps = torch.randn(H, K, da) * noise_std
        a_cand = torch.clamp(mean_a.unsqueeze(1) + eps, low, high)
        scores, pred_R = scorer_fn(s0, a_cand)
        # Guard against NaN/Inf in explosive unregularized rollouts
        scores = torch.nan_to_num(scores, nan=-1e6, posinf=1e6, neginf=-1e6)
        s_max = scores.max()
        w = torch.softmax((scores - s_max) / max(temp, 1e-3), dim=0)  # (K,)
        mean_a = torch.einsum("k,hkd->hd", w, a_cand).clamp(low, high)

    # Evaluate predicted H-step return of final chosen plan
    with torch.enable_grad():
        _, pred_final = scorer_fn(s0, mean_a.unsqueeze(1))
    return mean_a[0].detach().numpy(), float(pred_final[0].item()), mean_a


def evaluate_policy(env_name, scorer_fn, n_eps=5, max_steps=60, H=12, K=64, iters=3, seed_base=5000):
    env = gym.make(env_name)
    act_low, act_high = env.action_space.low, env.action_space.high
    da = env.action_space.shape[0]
    ep_returns = []
    pred_H_vals, true_H_vals = [], []
    t_plan_total = 0.0
    n_steps_total = 0

    for ep in range(n_eps):
        s, _ = env.reset(seed=seed_base + ep)
        mean_a = torch.zeros(H, da)
        ep_rew = 0.0
        rews = []
        ep_preds = []
        for t in range(max_steps):
            if scorer_fn is None:
                a = env.action_space.sample()
                pred_r = 0.0
            else:
                t0 = time.perf_counter()
                a, pred_r, mean_a = mppi_plan(s, scorer_fn, da, act_low, act_high, mean_a, H=H, K=K, iters=iters)
                t_plan_total += time.perf_counter() - t0
                # Warm-start shift
                mean_a = torch.cat([mean_a[1:], torch.zeros(1, da)], dim=0)
            s, r, term, trunc, _ = env.step(a)
            ep_rew += float(r)
            rews.append(float(r))
            ep_preds.append(pred_r)
            n_steps_total += 1
            if term or trunc:
                break
        ep_returns.append(ep_rew)
        # Compute H-step discounted exploitation gap on valid prefixes
        for t in range(max(0, len(rews) - H)):
            true_H = sum((0.99 ** k) * rews[t + k] for k in range(H))
            pred_H_vals.append(ep_preds[t])
            true_H_vals.append(true_H)

    env.close()
    ms_per_step = 1000.0 * t_plan_total / max(n_steps_total, 1)
    gap = float(np.mean(np.array(pred_H_vals) - np.array(true_H_vals))) if pred_H_vals else 0.0
    return float(np.mean(ep_returns)), gap, ms_per_step


def run_benchmark(env_name: str, n_seeds: int = 3, max_steps: int = 60):
    print("\n" + "=" * 102)
    print(f"REAL MUJOCO MPPI EXPLOITATION BENCHMARK: {env_name} | {n_seeds} Seeds x 5 Eval Eps | max_steps={max_steps}")
    print("=" * 102)

    S, A, DS, R = collect_offline_data(env_name, n_transitions=10000, seed=42)
    ds, da = S.shape[1], A.shape[1]
    stats = {
        "mu_s": torch.tensor(S.mean(0)),
        "std_s": torch.tensor(S.std(0) + 1e-6),
        "mu_ds": torch.tensor(DS.mean(0)),
        "std_ds": torch.tensor(DS.std(0) + 1e-6),
        "mu_r": torch.tensor(float(R.mean())),
        "std_r": torch.tensor(float(R.std() + 1e-6)),
    }
    S_bar = (torch.tensor(S) - stats["mu_s"]) / stats["std_s"]
    A_t = torch.tensor(A)
    Y_t = torch.cat([
        (torch.tensor(DS) - stats["mu_ds"]) / stats["std_ds"],
        ((torch.tensor(R) - stats["mu_r"]) / stats["std_r"]).unsqueeze(-1),
    ], dim=-1)

    # Random floor
    rand_ret, _, _ = evaluate_policy(env_name, None, n_eps=10, max_steps=max_steps, seed_base=9000)
    print(f"{'Random Policy (Floor)':34s} | Return: {rand_ret:8.2f}")

    results = {k: [] for k in ["1-Step ResMLP (rho=0)", "Per-Step Laplace (beta=1.0)", "5-Ensemble (rho=1.5)", "TADP (Ours, rho=2.0)"]}
    gaps = {k: [] for k in results}
    times = {k: [] for k in results}
    train_times = {"single": [], "ens5": []}

    for seed in range(n_seeds):
        t0 = time.perf_counter()
        m0 = train_model(S_bar, A_t, Y_t, ds, da, seed=seed * 10)
        t_single = time.perf_counter() - t0
        L, sigma_hat = fit_tadp_stats(m0, S_bar, A_t, Y_t, lam=1.0)
        train_times["single"].append(t_single)

        # 5-Ensemble (reuses m0 + 4 more models)
        t0 = time.perf_counter()
        ens = [m0] + [train_model(S_bar, A_t, Y_t, ds, da, seed=seed * 10 + j) for j in range(1, 5)]
        train_times["ens5"].append(t_single + (time.perf_counter() - t0))

        # Scale Laplace beta by std_r so it's roughly comparable across envs
        lap_beta = float(stats["std_r"].item())

        scorers = {
            "1-Step ResMLP (rho=0)": lambda s0, a_seq, m=m0: score_vanilla(m, s0, a_seq, stats),
            "Per-Step Laplace (beta=1.0)": lambda s0, a_seq, m=m0, L_=L, b=lap_beta: score_per_step_laplace(m, s0, a_seq, stats, L_, beta=b),
            "5-Ensemble (rho=1.5)": lambda s0, a_seq, ms=ens: score_ensemble(ms, s0, a_seq, stats, rho=1.5),
            "TADP (Ours, rho=2.0)": lambda s0, a_seq, m=m0, L_=L, sh=sigma_hat: score_tadp(m, s0, a_seq, stats, L_, sh, rho=2.0),
        }

        for name, fn in scorers.items():
            ret, gap, ms = evaluate_policy(env_name, fn, n_eps=5, max_steps=max_steps, seed_base=5000 + seed * 100)
            results[name].append(ret)
            gaps[name].append(gap)
            times[name].append(ms)

    for name in results:
        r_m, r_s = np.mean(results[name]), np.std(results[name])
        g_m = np.mean(gaps[name])
        ms_m = np.mean(times[name])
        tr_t = np.mean(train_times["ens5"] if "Ensemble" in name else train_times["single"])
        print(f"{name:34s} | Return: {r_m:7.2f} ± {r_s:5.2f} | ExploitGap: {g_m:+8.2f} | Plan: {ms_m:5.1f} ms/st | Train: {tr_t:4.1f}s")


if __name__ == "__main__":
    run_benchmark("HalfCheetah-v5", n_seeds=3, max_steps=60)
    run_benchmark("Pusher-v5", n_seeds=3, max_steps=60)
    run_benchmark("Hopper-v5", n_seeds=3, max_steps=60)
