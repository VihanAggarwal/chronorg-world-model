"""
Real MuJoCo Multi-Step World Model Benchmark (Hopper-v5 & HalfCheetah-v5)
Evaluates 3 anti-hype inventions head-to-head against ALL trivial & strong baselines:
  Baselines:
    1. Predict Mean (always predict mean state)
    2. Direct Linear Regression: (s_0, a_{0:H-1}) -> s_H
    3. Direct MLP: (s_0, a_{0:H-1}) -> s_H
    4. 1-Step ResMLP (rolled out H steps)
    5. 1-Step ResMLP + Isotropic Contraction (L = I ablation of ANJC)
    6. Multi-Step ResMLP (trained on H_tr=10 step rollouts)
  Proposed Methods:
    7. 1-Step ResMLP + ANJC (Anisotropic Normal-Space Jacobian Contraction, 0 test overhead)
    8. LFCCL (Latent Friction-Cone Complementarity Layer)
    9. BDCR (Block-Defect-Corrected Rollout, K=5)

Reported as Mean ± Std across 3 seeds on 1-step, 20-step, and 50-step open-loop rollouts!
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
from scipy.spatial import cKDTree

device = "cpu"


# =============================================================================
# 1. Real MuJoCo Data Collection (Independent C Physics Engine!)
# =============================================================================
def collect_mujoco_episodes(env_name: str, n_episodes: int, ep_len: int = 80, seed: int = 0):
    """Collect smooth exploratory trajectories (piecewise-constant + correlated actions) in real MuJoCo."""
    env = gym.make(env_name)
    rng = np.random.default_rng(seed)
    all_s, all_a = [], []
    act_low, act_high = env.action_space.low, env.action_space.high

    for ep in range(n_episodes):
        s, _ = env.reset(seed=int(seed * 1000 + ep))
        ep_s, ep_a = [s.copy()], []
        a = rng.uniform(act_low, act_high) * 0.6
        for t in range(ep_len):
            # Temporally correlated smooth exploratory actions (keeps Hopper alive longer + rich contacts)
            if t % 4 == 0:
                a = 0.5 * a + 0.5 * rng.uniform(act_low, act_high) * 0.7
            a_clip = np.clip(a, act_low, act_high).astype(np.float32)
            s_next, _, terminated, truncated, _ = env.step(a_clip)
            ep_a.append(a_clip)
            ep_s.append(s_next.copy())
            if terminated or truncated:
                # Re-sample short terminated episodes so every episode has full length ep_len
                break
        if len(ep_a) == ep_len:
            all_s.append(np.stack(ep_s))   # [ep_len+1, ds]
            all_a.append(np.stack(ep_a))   # [ep_len, da]
    env.close()
    return np.stack(all_s).astype(np.float32), np.stack(all_a).astype(np.float32)


def collect_exact_episodes(env_name: str, target_n: int, ep_len: int = 60, seed: int = 0):
    """Ensure exactly target_n full-length episodes (retries terminated Hopper episodes)."""
    S_list, A_list = [], []
    attempt = 0
    while len(S_list) < target_n:
        s_b, a_b = collect_mujoco_episodes(env_name, n_episodes=target_n * 2, ep_len=ep_len, seed=seed + attempt * 17)
        for i in range(len(s_b)):
            if len(S_list) < target_n:
                S_list.append(s_b[i])
                A_list.append(a_b[i])
        attempt += 1
        if attempt > 20:
            break
    return np.stack(S_list), np.stack(A_list)


# =============================================================================
# 2. Models
# =============================================================================
class ResMLP(nn.Module):
    def __init__(self, ds: int, da: int, h: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ds + da, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, ds),
        )

    def forward(self, s, a):
        return s + self.net(torch.cat([s, a], dim=-1))

    def rollout(self, s0, actions):
        s, out = s0, []
        for t in range(actions.shape[1]):
            s = self.forward(s, actions[:, t])
            out.append(s)
        return torch.stack(out, dim=1)


class DirectMLP(nn.Module):
    """Maps (s_0, a_{0:H-1}) directly to s_H."""

    def __init__(self, ds: int, da: int, H: int, h: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ds + H * da, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, ds),
        )

    def forward(self, s0, a_seq):
        return self.net(torch.cat([s0, a_seq.reshape(s0.shape[0], -1)], dim=-1))


class LatentFrictionConeLayer(nn.Module):
    """LFCCL: Black-box predictor-corrector friction-cone complementarity layer."""

    def __init__(self, ds: int, da: int, h: int = 160, K: int = 10, M: int = 4):
        super().__init__()
        self.ds, self.K, self.M = ds, K, M
        self.smooth = nn.Sequential(
            nn.Linear(ds + da, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, ds)
        )
        self.viol = nn.Sequential(nn.Linear(2 * ds + da, h // 2), nn.SiLU(), nn.Linear(h // 2, 2 * K))
        nn.init.constant_(self.viol[-1].bias[:K], -0.5)
        self.L = nn.Parameter(0.1 * torch.randn(2 * K, 2 * K))
        self.log_mu = nn.Parameter(torch.zeros(K))
        self.B_net = nn.Sequential(nn.Linear(ds, h // 2), nn.SiLU(), nn.Linear(h // 2, ds * 2 * K))
        nn.init.normal_(self.B_net[-1].weight, std=1e-2)
        nn.init.zeros_(self.B_net[-1].bias)

    def forward(self, s, a):
        s_free = s + self.smooth(torch.cat([s, a], -1))
        rn, rt = self.viol(torch.cat([s_free, s, a], -1)).chunk(2, dim=-1)
        G = self.L @ self.L.T + 0.1 * torch.eye(2 * self.K, device=s.device)
        eta = 1.0 / (0.1 + (self.L * self.L).sum())
        mu = F.softplus(self.log_mu)
        ln, lt = torch.zeros_like(rn), torch.zeros_like(rt)
        for _ in range(self.M):
            gn, gt = (torch.cat([ln, lt], -1) @ G).chunk(2, dim=-1)
            ln = F.relu(ln + eta * (rn - gn))
            bound = mu * ln
            lt = torch.clamp(lt + eta * (rt - gt), -bound, bound)
        B = self.B_net(s).view(*s.shape[:-1], self.ds, 2 * self.K)
        return s_free + torch.einsum("...dk,...k->...d", B, torch.cat([ln, lt], -1))

    def rollout(self, s0, actions):
        s, out = s0, []
        for t in range(actions.shape[1]):
            s = self.forward(s, actions[:, t])
            out.append(s)
        return torch.stack(out, dim=1)


class BlockDefectWorldModel(nn.Module):
    """BDCR: Fine 1-step integration + K-step macro defect corrector."""

    def __init__(self, ds: int, da: int, K: int = 5, h: int = 160):
        super().__init__()
        self.K = K
        self.fine = nn.Sequential(
            nn.Linear(ds + da, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, ds)
        )
        self.corrector = nn.Sequential(
            nn.Linear(2 * ds + K * da, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, ds)
        )
        nn.init.zeros_(self.corrector[-1].weight)
        nn.init.zeros_(self.corrector[-1].bias)

    def rollout(self, s0, actions):
        B, H, _ = actions.shape
        s, preds = s0, []
        for start in range(0, H, self.K):
            end = min(start + self.K, H)
            s_anchor = s
            for t in range(start, end):
                s = s + self.fine(torch.cat([s, actions[:, t]], dim=-1))
                if t < end - 1 or (end - start) < self.K:
                    preds.append(s)
            if (end - start) == self.K:
                a_blk = actions[:, start:end].reshape(B, -1)
                s = s + self.corrector(torch.cat([s_anchor, s - s_anchor, a_blk], dim=-1))
                preds.append(s)
        return torch.stack(preds, dim=1)


@torch.no_grad()
def precompute_normal_roots(S: torch.Tensor, k: int = 48, eps: float = 0.05) -> torch.Tensor:
    """ANJC: Precompute local inverse-covariance square-roots L_t = W_t^{1/2} via k-NN."""
    S_np = S.cpu().numpy()
    idx = cKDTree(S_np).query(S_np, k=k + 1)[1][:, 1:]
    nbrs = S[torch.as_tensor(idx, device=S.device)]
    centered = nbrs - nbrs.mean(dim=1, keepdim=True)
    cov = (centered.transpose(1, 2) @ centered) / k
    scale = cov.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
    evals, evecs = torch.linalg.eigh(cov / (scale + 1e-8))
    w_sqrt = torch.sqrt(eps / (evals.clamp_min(0.0) + eps))
    return (evecs * w_sqrt.unsqueeze(1)) @ evecs.transpose(1, 2)


# =============================================================================
# 3. Multi-Seed Benchmark Runner
# =============================================================================
def run_env_benchmark(env_name: str, n_seeds: int = 3, H_eval: int = 50):
    print("\n" + "=" * 96)
    print(f"REAL MUJOCO BENCHMARK: {env_name} | H={H_eval} Open-Loop Rollout | {n_seeds} Seeds (Mean ± Std)")
    print("=" * 96)

    # Collect independent train (200 eps) & test (80 eps) datasets from MuJoCo C engine
    S_tr_raw, A_tr_raw = collect_exact_episodes(env_name, target_n=180, ep_len=H_eval, seed=10)
    S_te_raw, A_te_raw = collect_exact_episodes(env_name, target_n=60, ep_len=H_eval, seed=999)
    ds, da = S_tr_raw.shape[-1], A_tr_raw.shape[-1]

    # Standardize using train stats ONLY
    s_mean = S_tr_raw.reshape(-1, ds).mean(0)
    s_std = S_tr_raw.reshape(-1, ds).std(0) + 1e-6
    a_mean = A_tr_raw.reshape(-1, da).mean(0)
    a_std = A_tr_raw.reshape(-1, da).std(0) + 1e-6

    S_tr = torch.tensor((S_tr_raw - s_mean) / s_std)
    A_tr = torch.tensor((A_tr_raw - a_mean) / a_std)
    S_te = torch.tensor((S_te_raw - s_mean) / s_std)
    A_te = torch.tensor((A_te_raw - a_mean) / a_std)

    # Flat 1-step pairs
    s0_1 = S_tr[:, :-1].reshape(-1, ds)
    a0_1 = A_tr.reshape(-1, da)
    s1_1 = S_tr[:, 1:].reshape(-1, ds)

    # Precompute ANJC local normal roots once for the training states
    t_knn = time.time()
    L_tr = precompute_normal_roots(s0_1, k=48, eps=0.05)
    print(f"Dataset: {len(S_tr)} train / {len(S_te)} test eps (ds={ds}, da={da}) | ANJC k-NN precompute: {time.time()-t_knn:.1f}s")

    # --- Trivial Baseline 1: Predict Mean ---
    mean_sH = S_tr[:, -1].mean(0, keepdim=True)
    mean_all = S_tr[:, 1:].mean(dim=(0, 1), keepdim=True)
    mse_mean_1 = F.mse_loss(S_tr[:, 1:].mean(dim=(0, 1)).expand_as(S_te[:, 1]), S_te[:, 1]).item()
    mse_mean_20 = F.mse_loss(mean_all.expand_as(S_te[:, 1:21]), S_te[:, 1:21]).item()
    mse_mean_50 = F.mse_loss(mean_sH.expand_as(S_te[:, -1]), S_te[:, -1]).item()
    print(f"{'Predict Mean (Trivial)':26s} | 1-st: {mse_mean_1:.4f} | 20-st avg: {mse_mean_20:.4f} | H={H_eval} term: {mse_mean_50:.4f}")

    # --- Trivial Baseline 2: Direct Ridge Linear Regression (s_0, a_{0:H-1}) -> s_H ---
    X_lin_tr = torch.cat([S_tr[:, 0], A_tr.reshape(len(S_tr), -1), torch.ones(len(S_tr), 1)], dim=-1)
    X_lin_te = torch.cat([S_te[:, 0], A_te.reshape(len(S_te), -1), torch.ones(len(S_te), 1)], dim=-1)
    W_lin = torch.linalg.solve(X_lin_tr.T @ X_lin_tr + 10.0 * torch.eye(X_lin_tr.shape[1]), X_lin_tr.T @ S_tr[:, -1])
    mse_lin_50 = F.mse_loss(X_lin_te @ W_lin, S_te[:, -1]).item()
    # 1-step Linear Regression rolled out
    X1_tr = torch.cat([s0_1, a0_1, torch.ones(len(s0_1), 1)], dim=-1)
    W1_lin = torch.linalg.solve(X1_tr.T @ X1_tr + 1.0 * torch.eye(X1_tr.shape[1]), X1_tr.T @ s1_1)
    s_cur = S_te[:, 0]
    preds_l = []
    for t in range(H_eval):
        s_cur = torch.cat([s_cur, A_te[:, t], torch.ones(len(S_te), 1)], dim=-1) @ W1_lin
        preds_l.append(s_cur)
    preds_l = torch.stack(preds_l, dim=1)
    print(
        f"{'Linear Reg (1-st rollout)':26s} | 1-st: {F.mse_loss(preds_l[:, 0], S_te[:, 1]):.4f} | "
        f"20-st avg: {F.mse_loss(preds_l[:, :20], S_te[:, 1:21]):.4f} | H={H_eval} term: {F.mse_loss(preds_l[:, -1], S_te[:, -1]):.4f} "
        f"(Direct LinReg term: {mse_lin_50:.4f})"
    )

    # --- Neural Models across n_seeds ---
    methods = [
        "Direct MLP (s0, a->sH)",
        "1-Step ResMLP",
        "1-Step ResMLP + Iso (L=I)",
        "1-Step ResMLP + ANJC",
        "LFCCL (1-Step Contact)",
        "Multi-Step ResMLP (H=10)",
        "BDCR (K=5, H=10)",
    ]
    results = {m: {"1": [], "20": [], "50": []} for m in methods}

    for seed in range(n_seeds):
        torch.manual_seed(seed)

        # 1. Direct MLP
        dmlp = DirectMLP(ds, da, H_eval)
        opt = torch.optim.AdamW(dmlp.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(400):
            idx = torch.randint(0, len(S_tr), (64,))
            loss = F.mse_loss(dmlp(S_tr[idx, 0], A_tr[idx]), S_tr[idx, -1])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            results["Direct MLP (s0, a->sH)"]["1"].append(float("nan"))
            results["Direct MLP (s0, a->sH)"]["20"].append(float("nan"))
            results["Direct MLP (s0, a->sH)"]["50"].append(F.mse_loss(dmlp(S_te[:, 0], A_te), S_te[:, -1]).item())

        # 2-5. 1-Step Models (ResMLP, Isotropic, ANJC, LFCCL)
        for m_name in ["1-Step ResMLP", "1-Step ResMLP + Iso (L=I)", "1-Step ResMLP + ANJC", "LFCCL (1-Step Contact)"]:
            torch.manual_seed(seed)
            model = LatentFrictionConeLayer(ds, da) if "LFCCL" in m_name else ResMLP(ds, da)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            for _ in range(700):
                idx = torch.randint(0, len(s0_1), (256,))
                sb, ab, s1b = s0_1[idx], a0_1[idx], s1_1[idx]
                pred = model(sb, ab)
                loss = F.mse_loss(pred, s1b)
                if "ANJC" in m_name:
                    z = torch.randn_like(sb)
                    delta = torch.bmm(L_tr[idx], z.unsqueeze(-1)).squeeze(-1)
                    pred_p = model(sb + 0.05 * delta, ab)
                    loss = loss + 0.05 * F.mse_loss(pred_p, pred.detach()) / (0.05 ** 2)
                elif "Iso" in m_name:
                    delta = torch.randn_like(sb)
                    pred_p = model(sb + 0.05 * delta, ab)
                    loss = loss + 0.05 * F.mse_loss(pred_p, pred.detach()) / (0.05 ** 2)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            model.eval()
            with torch.no_grad():
                p = model.rollout(S_te[:, 0], A_te)
                results[m_name]["1"].append(F.mse_loss(p[:, 0], S_te[:, 1]).item())
                results[m_name]["20"].append(F.mse_loss(p[:, :20], S_te[:, 1:21]).item())
                results[m_name]["50"].append(F.mse_loss(p[:, -1], S_te[:, -1]).item())

        # 6-7. Multi-Step Models (H_tr=10): Multi-Step ResMLP vs. BDCR (K=5)
        for m_name in ["Multi-Step ResMLP (H=10)", "BDCR (K=5, H=10)"]:
            torch.manual_seed(seed)
            model = BlockDefectWorldModel(ds, da, K=5, h=160) if "BDCR" in m_name else ResMLP(ds, da, h=224)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            for _ in range(500):
                ep = torch.randint(0, len(S_tr), (64,))
                ts = torch.randint(0, H_eval - 10, (1,)).item()
                p = model.rollout(S_tr[ep, ts], A_tr[ep, ts : ts + 10])
                loss = F.mse_loss(p, S_tr[ep, ts + 1 : ts + 11])
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.eval()
            with torch.no_grad():
                p = model.rollout(S_te[:, 0], A_te)
                results[m_name]["1"].append(F.mse_loss(p[:, 0], S_te[:, 1]).item())
                results[m_name]["20"].append(F.mse_loss(p[:, :20], S_te[:, 1:21]).item())
                results[m_name]["50"].append(F.mse_loss(p[:, -1], S_te[:, -1]).item())

    for m_name in methods:
        r = results[m_name]
        def fmt(vals):
            if np.isnan(vals[0]):
                return "      —      "
            return f"{np.mean(vals):6.4f}±{np.std(vals):.4f}"
        print(f"{m_name:26s} | 1-st: {fmt(r['1'])} | 20-st avg: {fmt(r['20'])} | H={H_eval} term: {fmt(r['50'])}")


if __name__ == "__main__":
    run_env_benchmark("Hopper-v5", n_seeds=3, H_eval=50)
    run_env_benchmark("HalfCheetah-v5", n_seeds=3, H_eval=50)
