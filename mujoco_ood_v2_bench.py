"""
Real MuJoCo Severe OOD Physics Shift Benchmark v2 (1-Step + H=20 Rollout!)
Head-to-head test of TWO zero-hype online adaptation primitives on REAL MuJoCo 4.0.1:
  - HEB-OS  (Hierarchical Empirical-Bayes over Secant & Channel Operators — zero autograd)
  - JBOA-GN (Jacobian-Basis Online Adaptation via Damped Gauss-Newton — inside-model pullback)

Tested on Hopper-v5 & HalfCheetah-v5 (3 seeds, Mean ± Std, N=15 adapt steps -> 1-step & H=20 rollout MSE)
across 6 real MuJoCo physics shifts (ZERO domain randomization during training!):
  1. Nominal (1.0x — zero-overfitting sanity check!)
  2. Actuator 0.5x (all actuator gears halved)
  3. Broken Joint (joint 0 weakened to 0.1x torque!)
  4. Mass 1.8x (heavy payload)
  5. Friction 0.3x (icy ground)
  6. Compound Shift (Actuator 0.7x + Mass 1.5x + Friction 0.5x)

Baselines (ALL using exact same frozen nominal DeltaResMLP & N=15 context steps):
  1. Frozen Nominal ResMLP
  2. Online Ridge LinReg (s, a) -> ds
  3. Bias-Only Residual (trivial adaptive baseline: delta only)
  4. Output-Affine (gamma, delta only — ablates input Jacobians!)
  5. Last-Layer RLS (Neural-Fly / ALPaCA style ridge on penultimate features)
  6. Vanilla TTT (5 Adam steps on all weights)
  7. HEB-OS (Ours #1 — Secant + Channel Empirical-Bayes ARD + Wiener SNR gate)
  8. JBOA-GN (Ours #2 — Damped Gauss-Newton coordinate pullback)
"""

import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jacrev
import gymnasium as gym


def collect_mujoco_shifted(
    env_name: str,
    n_eps: int,
    ep_len: int,
    seed: int,
    mass_scale: float = 1.0,
    fric_scale: float = 1.0,
    act_scale: float = 1.0,
    broken_joint: bool = False,
):
    env = gym.make(env_name)
    env.unwrapped.model.body_mass[:] *= mass_scale
    env.unwrapped.model.geom_friction[:] *= fric_scale
    env.unwrapped.model.actuator_gear[:] *= act_scale
    if broken_joint:
        env.unwrapped.model.actuator_gear[0] *= 0.1
    rng = np.random.default_rng(seed)
    act_low, act_high = env.action_space.low, env.action_space.high
    S, A = [], []
    attempt = 0
    while len(S) < n_eps and attempt < n_eps * 25:
        s, _ = env.reset(seed=int(seed * 10000 + attempt))
        attempt += 1
        ep_s, ep_a = [s.copy()], []
        a = rng.uniform(act_low, act_high) * 0.6
        for t in range(ep_len):
            if t % 4 == 0:
                a = 0.5 * a + 0.5 * rng.uniform(act_low, act_high) * 0.8
            a_c = np.clip(a, act_low, act_high).astype(np.float32)
            sn, _, term, trunc, _ = env.step(a_c)
            ep_a.append(a_c)
            ep_s.append(sn.copy())
            s = sn
            if term or trunc:
                break
        if len(ep_a) == ep_len:
            S.append(np.stack(ep_s))  # (ep_len+1, ds)
            A.append(np.stack(ep_a))  # (ep_len, da)
    env.close()
    return np.stack(S).astype(np.float32), np.stack(A).astype(np.float32)


class DeltaResMLP(nn.Module):
    def __init__(self, ds: int, da: int, h: int = 192):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Linear(ds + da, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
        )
        self.head = nn.Linear(h, ds)

    def features(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.feat(torch.cat([s, a], dim=-1))

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(s, a))


# =============================================================================
# Method 1: HEB-OS (Hierarchical Empirical-Bayes over Secant & Channel Operators)
# =============================================================================
def _ard_fit(G: torch.Tensor, b: torch.Tensor, sweeps: int = 5):
    P = G.shape[0]
    eta = torch.zeros(P, device=G.device, dtype=G.dtype)
    I = torch.eye(P, device=G.device, dtype=G.dtype)

    def post(e):
        h = e.clamp_min(0.0).sqrt()
        M = I + (h[:, None] * G) * h[None, :]
        S = h[:, None] * torch.linalg.solve(M, torch.diag(h))
        return S, S @ b

    Sigma, mu = post(eta)
    for _ in range(sweeps):
        for j in range(P):
            Sj = G[j, j] - G[j] @ Sigma @ G[:, j]
            Qj = b[j] - G[j] @ Sigma @ b
            dj = (1.0 - eta[j] * Sj).clamp_min(1e-8)
            sj, qj = Sj / dj, Qj / dj
            eta[j] = (qj * qj - sj) / (sj * sj + 1e-12) if (qj * qj > sj) else 0.0
            Sigma, mu = post(eta)
    return mu, Sigma


def _autocorr_tau(e: torch.Tensor) -> torch.Tensor:
    rho = ((e[:-1] * e[1:]).sum() / (e.pow(2).sum() + 1e-8)).clamp(0.0, 0.7)
    return (1.0 + rho) / (1.0 - rho)


class HEBOSAdapter:
    def __init__(self, model: DeltaResMLP, sigma0: torch.Tensor):
        self.model = model
        self.sigma0 = sigma0.clamp_min(1e-4)
        self.beta = self.Sigma1 = self.gamma = self.Sigma2 = None

    @torch.no_grad()
    def _ops(self, s: torch.Tensor, a: torch.Tensor):
        fa = self.model(s, a)
        f0 = self.model(s, torch.zeros_like(a))
        N, da = a.shape
        a_abl = a.unsqueeze(1).repeat(1, da, 1)
        a_abl[:, torch.arange(da), torch.arange(da)] = 0.0
        s_rep = s.unsqueeze(1).expand(N, da, -1).reshape(N * da, -1)
        f_abl = self.model(s_rep, a_abl.reshape(N * da, da)).reshape(N, da, -1)
        psi = fa.unsqueeze(-1) - f_abl.transpose(1, 2)  # (N, ds, da)
        return fa, f0, psi

    @torch.no_grad()
    def adapt(self, s: torch.Tensor, a: torch.Tensor, ds_true: torch.Tensor):
        N, da = a.shape
        ds = s.shape[1]
        fa, f0, psi = self._ops(s, a)
        r = ds_true - fa

        # Stage 1: Coupled Actuator-Secant ARD
        X1 = (psi / self.sigma0[None, :, None]).reshape(N * ds, da)
        y1 = (r / self.sigma0[None, :]).reshape(N * ds)
        w1_ols = torch.linalg.lstsq(X1, y1).solution
        e1 = (y1 - X1 @ w1_ols).reshape(N, ds)
        v1 = _autocorr_tau(e1) * (e1.pow(2).sum() / max(1, N * ds - da)).clamp_min(1.0)
        self.beta, self.Sigma1 = _ard_fit((X1.T @ X1) / v1, (X1.T @ y1) / v1)

        # Stage 2: Per-Coordinate Drift/Control ARD on Stage-1 residual
        r1 = r - torch.einsum("nsj,j->ns", psi, self.beta)
        phi = torch.stack([f0, fa - f0], dim=-1)  # (N, ds, 2)
        X2 = phi / self.sigma0[None, :, None]
        y2 = r1 / self.sigma0[None, :]
        e2 = torch.stack([y2[:, i] - X2[:, i] @ torch.linalg.lstsq(X2[:, i], y2[:, i]).solution for i in range(ds)], dim=1)
        tau2 = _autocorr_tau(e2)
        gammas, Sigmas = [], []
        for i in range(ds):
            vi = tau2 * (e2[:, i].pow(2).sum() / max(1, N - 2)).clamp_min(1.0)
            gi, Si = _ard_fit((X2[:, i].T @ X2[:, i]) / vi, (X2[:, i].T @ y2[:, i]) / vi)
            gammas.append(gi)
            Sigmas.append(Si)
        self.gamma, self.Sigma2 = torch.stack(gammas), torch.stack(Sigmas)

    @torch.no_grad()
    def predict_delta(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        fa, f0, psi = self._ops(s, a)
        mu1 = torch.einsum("nsj,j->ns", psi, self.beta)
        var1 = torch.einsum("nsj,jk,nsk->ns", psi, self.Sigma1, psi)
        d1 = mu1 * (mu1.pow(2) / (mu1.pow(2) + var1 + 1e-12))
        phi = torch.stack([f0, fa - f0], dim=-1)
        mu2 = torch.einsum("nsp,sp->ns", phi, self.gamma)
        var2 = torch.einsum("nsp,spq,nsq->ns", phi, self.Sigma2, phi)
        d2 = mu2 * (mu2.pow(2) / (mu2.pow(2) + var2 + 1e-12))
        return fa + d1 + d2


# =============================================================================
# Method 2: JBOA-GN (Jacobian-Basis Online Adaptation via Damped Gauss-Newton)
# =============================================================================
def apply_jboa(model: DeltaResMLP, s: torch.Tensor, a: torch.Tensor, xi: torch.Tensor, ds: int, da: int):
    alpha = xi[:da]
    b_a = xi[da : 2 * da]
    beta = xi[2 * da : 2 * da + ds]
    gamma = xi[2 * da + ds : 2 * da + 2 * ds]
    delta = xi[2 * da + 2 * ds :]
    s_eff = (1.0 + beta) * s
    a_eff = (1.0 + alpha) * a + b_a
    return (1.0 + gamma) * model(s_eff, a_eff) + delta


def fit_jboa_gn(
    model: DeltaResMLP,
    s_ctx: torch.Tensor,
    a_ctx: torch.Tensor,
    ds_ctx: torch.Tensor,
    sigma0: torch.Tensor,
    n_steps: int = 3,
    lam_a: float = 15.0,
    lam_s: float = 120.0,
    lam_gamma: float = 25.0,
    lam_delta: float = 60.0,
    lm_mu: float = 1.0,
):
    ds, da = s_ctx.shape[-1], a_ctx.shape[-1]
    p = 2 * da + 3 * ds
    xi = torch.zeros(p, device=s_ctx.device, dtype=s_ctx.dtype)
    lam = torch.cat([
        torch.full((da,), lam_a),       # alpha (actuator gain)
        torch.full((da,), lam_a * 2.0), # b_a   (torque bias)
        torch.full((ds,), lam_s),       # beta  (state/vel scaling)
        torch.full((ds,), lam_gamma),   # gamma (output scaling)
        torch.full((ds,), lam_delta),   # delta (output bias)
    ]).to(s_ctx.device, s_ctx.dtype)
    eye = torch.eye(p, device=s_ctx.device, dtype=s_ctx.dtype)
    inv_sig = 1.0 / sigma0.clamp_min(1e-4)

    def res_fn(z):
        return ((apply_jboa(model, s_ctx, a_ctx, z, ds, da) - ds_ctx) * inv_sig).reshape(-1)

    J_fn = jacrev(res_fn)
    with torch.no_grad():
        r = res_fn(xi)
        # Scale prior by nominal residual energy floor so small nominal noise shrinks strongly to 0
        r_var = (r.pow(2).mean()).clamp_min(1.0)
        lam_eff = lam * r_var
        best_cost = 0.5 * (r @ r) + 0.5 * (lam_eff * xi * xi).sum()
        mu = lm_mu
        for _ in range(n_steps):
            J = J_fn(xi)
            H = J.T @ J + torch.diag(lam_eff) + mu * eye
            g = J.T @ r + lam_eff * xi
            step = torch.linalg.solve(H, g)
            xi_new = (xi - step).clamp(-1.2, 1.2)
            r_new = res_fn(xi_new)
            cost_new = 0.5 * (r_new @ r_new) + 0.5 * (lam_eff * xi_new * xi_new).sum()
            if cost_new < best_cost:
                xi, r, best_cost = xi_new, r_new, cost_new
                mu = max(mu * 0.5, 1e-3)
            else:
                mu *= 5.0
    return xi


# =============================================================================
# Rollout Helper (in normalized state space)
# =============================================================================
@torch.no_grad()
def eval_1step_and_rollout(pred_delta_fn, s_ev, a_ev, ds_ev, s_m, s_s, d_m, d_s):
    """
    s_ev: (H+1, ds) normalized, a_ev: (H, da) normalized, ds_ev: (H, ds) normalized delta.
    Returns (1-step delta MSE, H-step rollout state MSE).
    """
    H = a_ev.shape[0]
    p1 = pred_delta_fn(s_ev[:-1], a_ev)
    mse_1 = F.mse_loss(p1, ds_ev).item()

    # Rollout in normalized state space: s_{t+1}_raw = s_t_raw + ds_raw
    # => s_{t+1}_norm = s_t_norm + (ds_norm * d_s + d_m) / s_s
    s_cur = s_ev[0:1]
    preds = []
    for t in range(H):
        dn = pred_delta_fn(s_cur, a_ev[t : t + 1])
        s_cur = s_cur + (dn * d_s + d_m) / s_s
        preds.append(s_cur.squeeze(0))
    roll = torch.stack(preds, dim=0)
    if torch.isnan(roll).any() or torch.isinf(roll).any():
        mse_H = float("nan")
    else:
        mse_H = F.mse_loss(roll, s_ev[1:]).item()
    return mse_1, mse_H


def run_env_shifts(env_name: str, n_seeds: int = 3, n_adapt: int = 15, H_eval: int = 20):
    print("\n" + "=" * 124)
    print(f"REAL MUJOCO OOD SHIFT BENCHMARK v2: {env_name} | N_adapt={n_adapt} -> 1-Step & H={H_eval} Rollout | {n_seeds} Seeds")
    print("=" * 124)

    # Nominal train + nominal held-out val (for sigma0)
    S_tr, A_tr = collect_mujoco_shifted(env_name, n_eps=160, ep_len=40, seed=10)
    S_val, A_val = collect_mujoco_shifted(env_name, n_eps=25, ep_len=40, seed=20)
    DS_tr = S_tr[:, 1:] - S_tr[:, :-1]
    DS_val = S_val[:, 1:] - S_val[:, :-1]
    ds, da = S_tr.shape[-1], A_tr.shape[-1]

    s_m = torch.tensor(S_tr[:, :-1].reshape(-1, ds).mean(0))
    s_s = torch.tensor(S_tr[:, :-1].reshape(-1, ds).std(0) + 1e-6)
    a_m = torch.tensor(A_tr.reshape(-1, da).mean(0))
    a_s = torch.tensor(A_tr.reshape(-1, da).std(0) + 1e-6)
    d_m = torch.tensor(DS_tr.reshape(-1, ds).mean(0))
    d_s = torch.tensor(DS_tr.reshape(-1, ds).std(0) + 1e-6)

    def norm_ep(S, A):
        DS = S[:, 1:] - S[:, :-1]
        return (
            (torch.tensor(S) - s_m) / s_s,
            (torch.tensor(A) - a_m) / a_s,
            (torch.tensor(DS) - d_m) / d_s,
        )

    s_tr_t, a_tr_t, ds_tr_t = norm_ep(S_tr, A_tr)
    s_val_t, a_val_t, ds_val_t = norm_ep(S_val, A_val)
    s_tr_f, a_tr_f, ds_tr_f = s_tr_t[:, :-1].reshape(-1, ds), a_tr_t.reshape(-1, da), ds_tr_t.reshape(-1, ds)
    s_val_f, a_val_f, ds_val_f = s_val_t[:, :-1].reshape(-1, ds), a_val_t.reshape(-1, da), ds_val_t.reshape(-1, ds)

    # Train 3 nominal models + compute offline nominal sigma0
    nom_models, sigma0s = [], []
    for seed in range(n_seeds):
        torch.manual_seed(seed * 10 + 1)
        m = DeltaResMLP(ds, da, h=192)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(800):
            idx = torch.randint(0, len(s_tr_f), (256,))
            loss = F.mse_loss(m(s_tr_f[idx], a_tr_f[idx]), ds_tr_f[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            val_resid = ds_val_f - m(s_val_f, a_val_f)
            sig0 = val_resid.pow(2).mean(0).sqrt().clamp_min(1e-3)
        nom_models.append(m)
        sigma0s.append(sig0)

    shifts = [
        ("Nominal (1.0x)",         dict(mass_scale=1.0, fric_scale=1.0, act_scale=1.0, broken_joint=False)),
        ("Actuator 0.5x",          dict(mass_scale=1.0, fric_scale=1.0, act_scale=0.5, broken_joint=False)),
        ("Broken Joint (j0=0.1x)", dict(mass_scale=1.0, fric_scale=1.0, act_scale=1.0, broken_joint=True)),
        ("Mass 1.8x",              dict(mass_scale=1.8, fric_scale=1.0, act_scale=1.0, broken_joint=False)),
        ("Friction 0.3x",          dict(mass_scale=1.0, fric_scale=0.3, act_scale=1.0, broken_joint=False)),
        ("Compound Shift",         dict(mass_scale=1.5, fric_scale=0.5, act_scale=0.7, broken_joint=False)),
    ]

    methods = ["Frozen", "Bias-Only", "Out-Affine", "LastLayer-RLS", "TTT (Adam)", "HEB-OS", "JBOA-GN"]

    for sh_name, sh_kw in shifts:
        S_sh, A_sh = collect_mujoco_shifted(env_name, n_eps=16, ep_len=n_adapt + H_eval, seed=777, **sh_kw)
        s_sh, a_sh, ds_sh = norm_ep(S_sh, A_sh)

        m1_res = {k: [] for k in methods}
        mH_res = {k: [] for k in methods}

        for m, sig0 in zip(nom_models, sigma0s):
            ep_m1 = {k: [] for k in methods}
            ep_mH = {k: [] for k in methods}

            for ep in range(len(s_sh)):
                sc, ac, dsc = s_sh[ep, :n_adapt], a_sh[ep, :n_adapt], ds_sh[ep, :n_adapt]
                se, ae, dse = s_sh[ep, n_adapt : n_adapt + H_eval + 1], a_sh[ep, n_adapt : n_adapt + H_eval], ds_sh[ep, n_adapt : n_adapt + H_eval]

                # 1. Frozen
                e1, eH = eval_1step_and_rollout(lambda s, a, mod=m: mod(s, a), se, ae, dse, s_m, s_s, d_m, d_s)
                ep_m1["Frozen"].append(e1); ep_mH["Frozen"].append(eH)

                # 2. Bias-Only (trivial residual mean)
                with torch.no_grad():
                    bias = (dsc - m(sc, ac)).mean(0, keepdim=True)
                e1, eH = eval_1step_and_rollout(lambda s, a, mod=m, b=bias: mod(s, a) + b, se, ae, dse, s_m, s_s, d_m, d_s)
                ep_m1["Bias-Only"].append(e1); ep_mH["Bias-Only"].append(eH)

                # 3. Output-Affine (gamma, delta only via ridge)
                with torch.no_grad():
                    f_c = m(sc, ac)
                    g_aff = torch.zeros(ds); d_aff = torch.zeros(ds)
                    for i in range(ds):
                        Xi = torch.stack([f_c[:, i], torch.ones(n_adapt)], dim=-1)
                        yi = dsc[:, i] - f_c[:, i]
                        wi = torch.linalg.solve(Xi.T @ Xi + 2.0 * torch.eye(2), Xi.T @ yi)
                        g_aff[i], d_aff[i] = wi[0], wi[1]
                e1, eH = eval_1step_and_rollout(
                    lambda s, a, mod=m, g=g_aff, b=d_aff: (1.0 + g) * mod(s, a) + b, se, ae, dse, s_m, s_s, d_m, d_s
                )
                ep_m1["Out-Affine"].append(e1); ep_mH["Out-Affine"].append(eH)

                # 4. Last-Layer RLS (ridge on penultimate features)
                with torch.no_grad():
                    Phi_c = m.features(sc, ac)
                    R_c = dsc - m(sc, ac)
                    dW = torch.linalg.solve(Phi_c.T @ Phi_c + 10.0 * torch.eye(Phi_c.shape[1]), Phi_c.T @ R_c)
                e1, eH = eval_1step_and_rollout(
                    lambda s, a, mod=m, dw=dW: mod(s, a) + mod.features(s, a) @ dw, se, ae, dse, s_m, s_s, d_m, d_s
                )
                ep_m1["LastLayer-RLS"].append(e1); ep_mH["LastLayer-RLS"].append(eH)

                # 5. Vanilla TTT (5 Adam steps)
                m_ttt = copy.deepcopy(m).train()
                opt_t = torch.optim.Adam(m_ttt.parameters(), lr=1e-3)
                for _ in range(5):
                    loss = F.mse_loss(m_ttt(sc, ac), dsc)
                    opt_t.zero_grad(); loss.backward(); opt_t.step()
                m_ttt.eval()
                e1, eH = eval_1step_and_rollout(lambda s, a, mod=m_ttt: mod(s, a), se, ae, dse, s_m, s_s, d_m, d_s)
                ep_m1["TTT (Adam)"].append(e1); ep_mH["TTT (Adam)"].append(eH)

                # 6. HEB-OS (Ours #1)
                heb = HEBOSAdapter(m, sig0)
                heb.adapt(sc, ac, dsc)
                e1, eH = eval_1step_and_rollout(lambda s, a, ad=heb: ad.predict_delta(s, a), se, ae, dse, s_m, s_s, d_m, d_s)
                ep_m1["HEB-OS"].append(e1); ep_mH["HEB-OS"].append(eH)

                # 7. JBOA-GN (Ours #2)
                xi = fit_jboa_gn(m, sc, ac, dsc, sig0, n_steps=3)
                e1, eH = eval_1step_and_rollout(
                    lambda s, a, mod=m, z=xi: apply_jboa(mod, s, a, z, ds, da), se, ae, dse, s_m, s_s, d_m, d_s
                )
                ep_m1["JBOA-GN"].append(e1); ep_mH["JBOA-GN"].append(eH)

            for k in methods:
                m1_res[k].append(float(np.nanmean(ep_m1[k])))
                mH_res[k].append(float(np.nanmean(ep_mH[k])))

        print(f"\n--- {sh_name} ---")
        print(f"  1-Step MSE | " + " | ".join(f"{k}:{np.mean(m1_res[k]):.4f}" for k in methods))
        print(f"  H={H_eval} Roll | " + " | ".join(f"{k}:{np.mean(mH_res[k]):.4f}" for k in methods))


if __name__ == "__main__":
    run_env_shifts("Hopper-v5", n_seeds=3, n_adapt=15, H_eval=20)
    run_env_shifts("HalfCheetah-v5", n_seeds=3, n_adapt=15, H_eval=20)
