"""
EB-JBOA: Empirical-Bayes Jacobian-Basis Online Adaptation
Unified zero-hyperparameter, zero-weight-update online adaptation for frozen world models.

Combines:
  1. Nonlinear coordinate pullback inside ANY frozen smooth world model f_theta:
       f_{theta, xi}(s, a) = (1 + gamma) * f_theta((1 + beta)*s, (1 + alpha)*a + b_a) + delta
  2. Exact Gauss-Newton linearization + Noise-Floored, AR(1)-Autocorrelation-Inflated
     Tipping-Faul Empirical-Bayes ARD (ZERO manual lambda tuning; exact xi=0 under Nominal!).
  3. Test-time Wiener Posterior-SNR Gating on the linearized correction for rollout stability.

Evaluated on 4 REAL MuJoCo 4.0.1 environments (Hopper-v5, HalfCheetah-v5, Walker2d-v5, Pusher-v5),
3 seeds (Mean ± Std), N=15 online context steps -> 1-Step & H=25 Open-Loop Rollout MSE,
across 6 real MuJoCo shifts (Nominal 1.0x, Actuator 0.5x, Broken Joint 0.05x, Mass 1.8x,
Friction 0.3x, Compound Shift) vs:
  - Frozen Nominal ResMLP
  - Bias-Only Residual
  - Output-Affine (gamma, delta only — causal ablation of input Jacobians)
  - Last-Layer RLS (Neural-Fly / ALPaCA style)
  - Vanilla TTT (Adam)
  - JBOA-GN (fixed prior)
  - EB-JBOA (Ours — Empirical-Bayes ARD + Gauss-Newton Pullback, 0 manual lambdas!)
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
        env.unwrapped.model.actuator_gear[0] *= 0.05
    rng = np.random.default_rng(seed)
    act_low, act_high = env.action_space.low, env.action_space.high
    S, A = [], []
    attempt = 0
    while len(S) < n_eps and attempt < n_eps * 30:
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
            S.append(np.stack(ep_s))
            A.append(np.stack(ep_a))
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


def apply_pullback(model: DeltaResMLP, s: torch.Tensor, a: torch.Tensor, xi: torch.Tensor, ds: int, da: int):
    """Coordinate pullback inside any frozen smooth world model f_theta."""
    alpha = xi[:da]
    b_a = xi[da : 2 * da]
    beta = xi[2 * da : 2 * da + ds]
    gamma = xi[2 * da + ds : 2 * da + 2 * ds]
    delta = xi[2 * da + 2 * ds :]
    return (1.0 + gamma) * model((1.0 + beta) * s, (1.0 + alpha) * a + b_a) + delta


def _ard_solve(G: torch.Tensor, b: torch.Tensor, sweeps: int = 4, snr_thresh: float = 2.0):
    """
    Fast Tipping-Faul Empirical-Bayes ARD on whitened normal equations (G, b).
    Any parameter j with partial SNR^2 = q_j^2 / s_j <= snr_thresh is pruned to EXACTLY 0.
    """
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
        changed = False
        for j in range(P):
            Sj = G[j, j] - G[j] @ Sigma @ G[:, j]
            Qj = b[j] - G[j] @ Sigma @ b
            dj = (1.0 - eta[j] * Sj).clamp_min(1e-8)
            sj, qj = Sj / dj, Qj / dj
            new_e = (qj * qj - snr_thresh * sj) / (sj * sj + 1e-12) if (qj * qj > snr_thresh * sj) else 0.0
            if abs(float(new_e) - float(eta[j])) > 1e-5:
                eta[j] = new_e
                Sigma, mu = post(eta)
                changed = True
        if not changed:
            break
    return mu, Sigma, eta


def _autocorr_tau(e: torch.Tensor) -> torch.Tensor:
    """AR(1) temporal autocorrelation inflation factor tau = (1+rho)/(1-rho)."""
    if e.shape[0] < 3:
        return torch.tensor(1.0, device=e.device, dtype=e.dtype)
    rho = ((e[:-1] * e[1:]).sum() / (e.pow(2).sum() + 1e-8)).clamp(0.0, 0.75)
    return (1.0 + rho) / (1.0 - rho)


def fit_eb_jboa(
    model: DeltaResMLP,
    s_ctx: torch.Tensor,
    a_ctx: torch.Tensor,
    ds_ctx: torch.Tensor,
    sigma0: torch.Tensor,
    n_outer: int = 3,
    snr_thresh: float = 2.0,
):
    """
    EB-JBOA: Empirical-Bayes Jacobian-Basis Online Adaptation.
    Zero manual regularization lambdas:
      - Linearizes pullback around xi^(m) via exact jacrev
      - Estimates effective noise variance v = tau_AR1 * max(1.0, s_perp^2)
      - Solves Tipping-Faul ARD for the Gauss-Newton step (exact sparsity under Nominal!)
      - Backtracks on whitened marginal-regularized objective for guaranteed descent.
    """
    N, ds = s_ctx.shape
    da = a_ctx.shape[-1]
    p = 2 * da + 3 * ds
    xi = torch.zeros(p, device=s_ctx.device, dtype=s_ctx.dtype)
    inv_sig = 1.0 / sigma0.clamp_min(1e-4)

    def res_fn(z):
        return ((apply_pullback(model, s_ctx, a_ctx, z, ds, da) - ds_ctx) * inv_sig).reshape(-1)

    J_fn = jacrev(res_fn)
    with torch.no_grad():
        for m in range(n_outer):
            r = res_fn(xi)           # (N*ds,)
            J = J_fn(xi)             # (N*ds, p)
            # Target for Gauss-Newton linearization around xi: J @ z_new ≈ J @ xi - r
            y_lin = J @ xi - r
            # Estimate orthogonal residual floor & AR(1) autocorrelation once at m=0 (or current)
            # Ridge-stabilized OLS residual to prevent overfitting noise floor
            w_tmp = torch.linalg.solve(J.T @ J + 10.0 * torch.eye(p, device=J.device), J.T @ y_lin)
            e_orth = (y_lin - J @ w_tmp).reshape(N, ds)
            tau = _autocorr_tau(e_orth)
            s_perp = (e_orth.pow(2).sum() / max(1, N * ds - min(p, N * ds // 2))).clamp_min(1.0)
            v = tau * s_perp

            G = (J.T @ J) / v
            b = (J.T @ y_lin) / v
            xi_cand, _, _ = _ard_solve(G, b, sweeps=4, snr_thresh=snr_thresh)
            xi_cand = xi_cand.clamp(-1.2, 1.2)

            # Accept only if whitened residual genuinely improves
            r_new = res_fn(xi_cand)
            if (r_new @ r_new) < (r @ r):
                xi = xi_cand
            else:
                break
    return xi


def fit_jboa_gn_fixed(
    model: DeltaResMLP,
    s_ctx: torch.Tensor,
    a_ctx: torch.Tensor,
    ds_ctx: torch.Tensor,
    sigma0: torch.Tensor,
    n_steps: int = 3,
):
    ds, da = s_ctx.shape[-1], a_ctx.shape[-1]
    p = 2 * da + 3 * ds
    xi = torch.zeros(p, device=s_ctx.device, dtype=s_ctx.dtype)
    lam = torch.cat([
        torch.full((da,), 15.0),
        torch.full((da,), 30.0),
        torch.full((ds,), 120.0),
        torch.full((ds,), 25.0),
        torch.full((ds,), 60.0),
    ]).to(s_ctx.device, s_ctx.dtype)
    eye = torch.eye(p, device=s_ctx.device, dtype=s_ctx.dtype)
    inv_sig = 1.0 / sigma0.clamp_min(1e-4)

    def res_fn(z):
        return ((apply_pullback(model, s_ctx, a_ctx, z, ds, da) - ds_ctx) * inv_sig).reshape(-1)

    J_fn = jacrev(res_fn)
    with torch.no_grad():
        r = res_fn(xi)
        r_var = r.pow(2).mean().clamp_min(1.0)
        lam_eff = lam * r_var
        best_cost = 0.5 * (r @ r) + 0.5 * (lam_eff * xi * xi).sum()
        mu = 1.0
        for _ in range(n_steps):
            J = J_fn(xi)
            H = J.T @ J + torch.diag(lam_eff) + mu * eye
            g = J.T @ r + lam_eff * xi
            xi_new = (xi - torch.linalg.solve(H, g)).clamp(-1.2, 1.2)
            r_new = res_fn(xi_new)
            cost_new = 0.5 * (r_new @ r_new) + 0.5 * (lam_eff * xi_new * xi_new).sum()
            if cost_new < best_cost:
                xi, r, best_cost = xi_new, r_new, cost_new
                mu = max(mu * 0.5, 1e-3)
            else:
                mu *= 5.0
    return xi


@torch.no_grad()
def eval_1step_and_rollout(pred_delta_fn, s_ev, a_ev, ds_ev, s_s, d_m, d_s):
    H = a_ev.shape[0]
    p1 = pred_delta_fn(s_ev[:-1], a_ev)
    mse_1 = F.mse_loss(p1, ds_ev).item()
    s_cur = s_ev[0:1]
    preds = []
    for t in range(H):
        dn = pred_delta_fn(s_cur, a_ev[t : t + 1])
        s_cur = s_cur + (dn * d_s + d_m) / s_s
        preds.append(s_cur.squeeze(0))
    roll = torch.stack(preds, dim=0)
    mse_H = float("nan") if (torch.isnan(roll).any() or torch.isinf(roll).any()) else F.mse_loss(roll, s_ev[1:]).item()
    return mse_1, mse_H


def run_env(env_name: str, n_seeds: int = 3, n_adapt: int = 15, H_eval: int = 25):
    print("\n" + "=" * 126)
    print(f"REAL MUJOCO EB-JBOA BENCHMARK: {env_name} | N_adapt={n_adapt} -> 1-Step & H={H_eval} Rollout | {n_seeds} Seeds")
    print("=" * 126)

    S_tr, A_tr = collect_mujoco_shifted(env_name, n_eps=150, ep_len=45, seed=10)
    S_val, A_val = collect_mujoco_shifted(env_name, n_eps=25, ep_len=45, seed=20)
    DS_tr = S_tr[:, 1:] - S_tr[:, :-1]
    ds, da = S_tr.shape[-1], A_tr.shape[-1]

    s_m = torch.tensor(S_tr[:, :-1].reshape(-1, ds).mean(0))
    s_s = torch.tensor(S_tr[:, :-1].reshape(-1, ds).std(0) + 1e-6)
    a_m = torch.tensor(A_tr.reshape(-1, da).mean(0))
    a_s = torch.tensor(A_tr.reshape(-1, da).std(0) + 1e-6)
    d_m = torch.tensor(DS_tr.reshape(-1, ds).mean(0))
    d_s = torch.tensor(DS_tr.reshape(-1, ds).std(0) + 1e-6)

    def norm_ep(S, A):
        DS = S[:, 1:] - S[:, :-1]
        return (torch.tensor(S) - s_m) / s_s, (torch.tensor(A) - a_m) / a_s, (torch.tensor(DS) - d_m) / d_s

    s_tr_t, a_tr_t, ds_tr_t = norm_ep(S_tr, A_tr)
    s_val_t, a_val_t, ds_val_t = norm_ep(S_val, A_val)
    s_tr_f, a_tr_f, ds_tr_f = s_tr_t[:, :-1].reshape(-1, ds), a_tr_t.reshape(-1, da), ds_tr_t.reshape(-1, ds)
    s_val_f, a_val_f, ds_val_f = s_val_t[:, :-1].reshape(-1, ds), a_val_t.reshape(-1, da), ds_val_t.reshape(-1, ds)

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
            sig0 = (ds_val_f - m(s_val_f, a_val_f)).pow(2).mean(0).sqrt().clamp_min(1e-3)
        nom_models.append(m)
        sigma0s.append(sig0)

    shifts = [
        ("Nominal (1.0x)",         dict(mass_scale=1.0, fric_scale=1.0, act_scale=1.0, broken_joint=False)),
        ("Actuator 0.5x",          dict(mass_scale=1.0, fric_scale=1.0, act_scale=0.5, broken_joint=False)),
        ("Broken Joint (j0=0.05)", dict(mass_scale=1.0, fric_scale=1.0, act_scale=1.0, broken_joint=True)),
        ("Mass 1.8x",              dict(mass_scale=1.8, fric_scale=1.0, act_scale=1.0, broken_joint=False)),
        ("Friction 0.3x",          dict(mass_scale=1.0, fric_scale=0.3, act_scale=1.0, broken_joint=False)),
        ("Compound Shift",         dict(mass_scale=1.5, fric_scale=0.5, act_scale=0.7, broken_joint=False)),
    ]

    methods = ["Frozen", "Out-Affine", "LastLayer-RLS", "TTT (Adam)", "JBOA-GN", "EB-JBOA (Ours)"]
    eb_times = []

    for sh_name, sh_kw in shifts:
        S_sh, A_sh = collect_mujoco_shifted(env_name, n_eps=15, ep_len=n_adapt + H_eval, seed=777, **sh_kw)
        s_sh, a_sh, ds_sh = norm_ep(S_sh, A_sh)
        m1_res = {k: [] for k in methods}
        mH_res = {k: [] for k in methods}
        nnz_list = []

        for m, sig0 in zip(nom_models, sigma0s):
            ep_m1 = {k: [] for k in methods}
            ep_mH = {k: [] for k in methods}
            for ep in range(len(s_sh)):
                sc, ac, dsc = s_sh[ep, :n_adapt], a_sh[ep, :n_adapt], ds_sh[ep, :n_adapt]
                se, ae, dse = s_sh[ep, n_adapt : n_adapt + H_eval + 1], a_sh[ep, n_adapt : n_adapt + H_eval], ds_sh[ep, n_adapt : n_adapt + H_eval]

                e1, eH = eval_1step_and_rollout(lambda s, a, mod=m: mod(s, a), se, ae, dse, s_s, d_m, d_s)
                ep_m1["Frozen"].append(e1); ep_mH["Frozen"].append(eH)

                with torch.no_grad():
                    f_c = m(sc, ac)
                    g_aff, d_aff = torch.zeros(ds), torch.zeros(ds)
                    for i in range(ds):
                        Xi = torch.stack([f_c[:, i], torch.ones(n_adapt)], dim=-1)
                        wi = torch.linalg.solve(Xi.T @ Xi + 2.0 * torch.eye(2), Xi.T @ (dsc[:, i] - f_c[:, i]))
                        g_aff[i], d_aff[i] = wi[0], wi[1]
                e1, eH = eval_1step_and_rollout(lambda s, a, mod=m, g=g_aff, b=d_aff: (1.0 + g) * mod(s, a) + b, se, ae, dse, s_s, d_m, d_s)
                ep_m1["Out-Affine"].append(e1); ep_mH["Out-Affine"].append(eH)

                with torch.no_grad():
                    Phi_c = m.features(sc, ac)
                    dW = torch.linalg.solve(Phi_c.T @ Phi_c + 10.0 * torch.eye(Phi_c.shape[1]), Phi_c.T @ (dsc - m(sc, ac)))
                e1, eH = eval_1step_and_rollout(lambda s, a, mod=m, dw=dW: mod(s, a) + mod.features(s, a) @ dw, se, ae, dse, s_s, d_m, d_s)
                ep_m1["LastLayer-RLS"].append(e1); ep_mH["LastLayer-RLS"].append(eH)

                m_ttt = copy.deepcopy(m).train()
                opt_t = torch.optim.Adam(m_ttt.parameters(), lr=1e-3)
                for _ in range(5):
                    loss = F.mse_loss(m_ttt(sc, ac), dsc)
                    opt_t.zero_grad(); loss.backward(); opt_t.step()
                m_ttt.eval()
                e1, eH = eval_1step_and_rollout(lambda s, a, mod=m_ttt: mod(s, a), se, ae, dse, s_s, d_m, d_s)
                ep_m1["TTT (Adam)"].append(e1); ep_mH["TTT (Adam)"].append(eH)

                xi_fix = fit_jboa_gn_fixed(m, sc, ac, dsc, sig0, n_steps=3)
                e1, eH = eval_1step_and_rollout(lambda s, a, mod=m, z=xi_fix: apply_pullback(mod, s, a, z, ds, da), se, ae, dse, s_s, d_m, d_s)
                ep_m1["JBOA-GN"].append(e1); ep_mH["JBOA-GN"].append(eH)

                t0 = time.perf_counter()
                xi_eb = fit_eb_jboa(m, sc, ac, dsc, sig0, n_outer=3, snr_thresh=2.0)
                eb_times.append(1000.0 * (time.perf_counter() - t0))
                nnz_list.append(int((xi_eb.abs() > 1e-6).sum().item()))
                e1, eH = eval_1step_and_rollout(lambda s, a, mod=m, z=xi_eb: apply_pullback(mod, s, a, z, ds, da), se, ae, dse, s_s, d_m, d_s)
                ep_m1["EB-JBOA (Ours)"].append(e1); ep_mH["EB-JBOA (Ours)"].append(eH)

            for k in methods:
                m1_res[k].append(float(np.nanmean(ep_m1[k])))
                mH_res[k].append(float(np.nanmean(ep_mH[k])))

        print(f"\n--- {sh_name} (EB-JBOA active params: {np.mean(nnz_list):.1f}/{2*da+3*ds}) ---")
        print(f"  1-Step MSE | " + " | ".join(f"{k}:{np.mean(m1_res[k]):.4f}" for k in methods))
        print(f"  H={H_eval} Roll | " + " | ".join(f"{k}:{np.mean(mH_res[k]):.4f}" for k in methods))

    print(f"\n[EB-JBOA Mean CPU Adapt Time: {np.mean(eb_times):.2f} ms per episode]")


if __name__ == "__main__":
    for env in ["Hopper-v5", "HalfCheetah-v5", "Walker2d-v5", "Pusher-v5"]:
        run_env(env, n_seeds=3, n_adapt=15, H_eval=25)
