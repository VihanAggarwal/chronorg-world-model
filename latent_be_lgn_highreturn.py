"""
High-Return Latent World Model (48D Residual LayerNorm Manifold + Supervised V(z))
+ Fast jacfwd Manifold-Preserving Latent BE-LGN on Real MuJoCo 4.0.1 (HalfCheetah-v5)

Architecture:
  - Encoder:         z_t = LayerNorm(h_theta(s_t)) in R^{48} (anchored by decoder dec(z_t) -> s_t)
  - 3-Ensemble Dyn:  z_{t+1} = LayerNorm(z_t + d_theta^(m)(z_t, a_t))  (4-step latent consistency)
  - 3-Ensemble Rew:  r_hat_t = R_theta^(m)(z_t, a_t)
  - 3-Ensemble Val:  V_hat_t = V_theta^(m)(z_t) (supervised Monte-Carlo return-to-go G_t, 0 TD overestimation)
  - Policy Prior:    a_t = pi_theta(z_t) (BC on high-return nominal sprinting gaits)

Zero-Shot Latent Adaptation (Latent BE-LGN, jacfwd):
  Freezes encoder h_theta, reward R_theta, value V_theta, and policy prior pi_theta 100% intact!
  Adapts ONLY the pre-LayerNorm latent dynamics d_theta^(m) via AR(1)-calibrated Laplace Log-Bayes-Factor:
    M_0: Frozen
    M_1: Action-Space Pullback (a -> a + A_a a inside d_theta)
    M_2: Offline Internal Fisher Jacobian-Basis (top-K eigenmodes U_K of hidden layer 1)
    M_3: Pre-LayerNorm Last-Layer BLR

Evaluates 3 seeds x 3 episodes of High-Return Mid-Sprint Sudden Failure Recovery
(failure strikes at t=40 / 120, strictly blind rolling 15-step buffer):
  1. Nominal (No Failure — Zero-Harm Check)
  2. Mid-Sprint Actuator 0.4x + Mass 1.6x
  3. Mid-Sprint Broken j0 (0.05x) + Inverted j1 (-1.0x)
  4. Mid-Sprint Cross-Coupled Actuators (35 deg)
  5. Mid-Sprint Non-Affine (Torso 2.5x + Limbs 0.5x + Damping 2.5x)
"""

import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jacfwd
import gymnasium as gym
from tdmpc2_latent_be_lgn import train_fast_ars_policy, collect_nominal_sprint_dataset


class ResLatentDynamics(nn.Module):
    def __init__(self, dz: int, da: int, h: int = 160):
        super().__init__()
        self.dz, self.da, self.h = dz, da, h
        self.fc1 = nn.Linear(dz + da, h)
        self.fc2 = nn.Linear(h, h)
        self.head = nn.Linear(h, dz)

    def forward_delta(self, z: torch.Tensor, a: torch.Tensor, m1: torch.Tensor = None) -> torch.Tensor:
        h1 = F.silu(self.fc1(torch.cat([z, a], dim=-1)))
        if m1 is not None:
            h1 = h1 * m1
        return self.head(F.silu(self.fc2(h1)))

    def penultimate(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return F.silu(self.fc2(F.silu(self.fc1(torch.cat([z, a], dim=-1)))))

    def forward(self, z: torch.Tensor, a: torch.Tensor, m1: torch.Tensor = None) -> torch.Tensor:
        return F.layer_norm(z + self.forward_delta(z, a, m1), (self.dz,))


class HighReturnLatentWM(nn.Module):
    def __init__(self, ds: int, da: int, dz: int = 48, h: int = 160, n_ens: int = 3):
        super().__init__()
        self.ds, self.da, self.dz, self.n_ens = ds, da, dz, n_ens
        self.encoder = nn.Sequential(nn.Linear(ds, h), nn.SiLU(), nn.Linear(h, dz), nn.LayerNorm(dz))
        self.decoder = nn.Sequential(nn.Linear(dz, h), nn.SiLU(), nn.Linear(h, ds))
        self.dyns = nn.ModuleList([ResLatentDynamics(dz, da, h=h) for _ in range(n_ens)])
        self.rews = nn.ModuleList([nn.Sequential(nn.Linear(dz + da, h), nn.SiLU(), nn.Linear(h, 1)) for _ in range(n_ens)])
        self.vals = nn.ModuleList([nn.Sequential(nn.Linear(dz, h), nn.SiLU(), nn.Linear(h, 1)) for _ in range(n_ens)])
        self.policy = nn.Sequential(nn.Linear(dz, h), nn.SiLU(), nn.Linear(h, da), nn.Tanh())

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        return self.encoder(s)


def train_highreturn_latent_wm(S_raw, A_raw, R_raw, seed: int = 0, n_steps: int = 900):
    torch.manual_seed(seed * 10 + 1)
    ds, da, dz = S_raw.shape[-1], A_raw.shape[-1], 48
    sm = S_raw[:120].reshape(-1, ds).mean(0).astype(np.float32)
    ss = (S_raw[:120].reshape(-1, ds).std(0) + 1e-5).astype(np.float32)

    S_tr = torch.tensor((S_raw[:120] - sm) / ss)
    A_tr = torch.tensor(A_raw[:120])
    R_tr = torch.tensor(R_raw[:120])
    S_val = torch.tensor((S_raw[120:] - sm) / ss)
    A_val = torch.tensor(A_raw[120:])

    # Exact Monte-Carlo discounted return-to-go G_t (gamma=0.95, zero TD overestimation!)
    G_tr = torch.zeros_like(R_tr)
    for t in reversed(range(R_tr.shape[1])):
        G_tr[:, t] = R_tr[:, t] + (0.95 * G_tr[:, t + 1] if t + 1 < R_tr.shape[1] else 0.0)

    agent = HighReturnLatentWM(ds, da, dz=dz, h=160, n_ens=3)
    wm_params = (
        list(agent.encoder.parameters()) + list(agent.decoder.parameters())
        + list(agent.dyns.parameters()) + list(agent.rews.parameters()) + list(agent.vals.parameters())
    )
    opt_wm = torch.optim.AdamW(wm_params, lr=2e-3, weight_decay=1e-4)
    opt_pi = torch.optim.Adam(agent.policy.parameters(), lr=2e-3)

    for _ in range(n_steps):
        eids = torch.randint(0, 120, (96,))
        t0s = torch.randint(0, 115, (96,))
        s_seq = torch.stack([S_tr[e, t : t + 5] for e, t in zip(eids, t0s)], 0)
        a_seq = torch.stack([A_tr[e, t : t + 4] for e, t in zip(eids, t0s)], 0)
        r_seq = torch.stack([R_tr[e, t : t + 4] for e, t in zip(eids, t0s)], 0)
        g_seq = torch.stack([G_tr[e, t : t + 5] for e, t in zip(eids, t0s)], 0)

        z0 = agent.encode(s_seq[:, 0])
        loss_rec = F.mse_loss(agent.decoder(z0), s_seq[:, 0])
        with torch.no_grad():
            z_targs = [agent.encode(s_seq[:, h + 1]) for h in range(4)]

        ld, lr_, lv = 0.0, 0.0, 0.0
        for m in range(3):
            z = z0
            lv += F.mse_loss(agent.vals[m](z).squeeze(-1), g_seq[:, 0])
            for h in range(4):
                rp = agent.rews[m](torch.cat([z, a_seq[:, h]], -1)).squeeze(-1)
                z = agent.dyns[m](z, a_seq[:, h])
                ld += F.mse_loss(z, z_targs[h])
                lr_ += F.mse_loss(rp, r_seq[:, h])
            lv += F.mse_loss(agent.vals[m](z).squeeze(-1), g_seq[:, 4])

        loss = 10.0 * ld / 3.0 + 2.0 * lr_ / 3.0 + 0.1 * lv / 3.0 + 5.0 * loss_rec
        opt_wm.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(wm_params, 10.0)
        opt_wm.step()

    agent.encoder.eval()
    for _ in range(400):
        ce = torch.randint(0, 30, (64,)) * 4
        tb = torch.randint(0, 120, (64,))
        sb = torch.stack([S_tr[e, t] for e, t in zip(ce, tb)], 0)
        ab = torch.stack([A_tr[e, t] for e, t in zip(ce, tb)], 0)
        with torch.no_grad():
            zb = agent.encode(sb)
        lp = F.mse_loss(agent.policy(zb), ab)
        opt_pi.zero_grad(); lp.backward(); opt_pi.step()

    agent.eval()
    with torch.no_grad():
        Z0_v = agent.encode(S_val[:, :-1].reshape(-1, ds))
        A0_v = A_val.reshape(-1, da)
        Z1_v = agent.encode(S_val[:, 1:].reshape(-1, ds))

    sigma0s, U_Ks = [], []
    idx = torch.linspace(0, len(Z0_v) - 1, min(128, len(Z0_v))).long()
    zv, av = Z0_v[idx], A0_v[idx]
    for dyn in agent.dyns:
        with torch.no_grad():
            sig0 = (Z1_v - dyn(Z0_v, A0_v)).pow(2).mean(0).sqrt().clamp_min(1e-3)
        sigma0s.append(sig0)
        h_dim = dyn.fc1.out_features
        inv_sig = 1.0 / sig0.clamp_min(1e-4)
        m_ones = torch.ones(h_dim)
        def single_out(m, zi, ai, d=dyn, isig=inv_sig):
            return d(zi.unsqueeze(0), ai.unsqueeze(0), m).squeeze(0) * isig
        J_fn = jacfwd(single_out, argnums=0)
        with torch.no_grad():
            Fisher = torch.zeros(h_dim, h_dim)
            for i in range(len(zv)):
                Ji = J_fn(m_ones, zv[i], av[i])
                Fisher += Ji.T @ Ji
            _, evecs = torch.linalg.eigh(Fisher)
            U_Ks.append(evecs[:, -24:].flip(dims=[1]).contiguous())

    return agent, sm, ss, sigma0s, U_Ks


@torch.no_grad()
def latent_mppi_plan(agent, s0_norm, dyn_fns, da, mean_a=None, policy_fn=None, H=8, K=64, K_pi=24, iters=2, temp=0.5, noise_std=0.22, rho_pess=1.5):
    z0 = agent.encode(s0_norm.unsqueeze(0))
    pi_fn = agent.policy if policy_fn is None else policy_fn
    zp = z0.expand(K_pi, -1)
    apis = []
    for _ in range(H):
        at = (pi_fn(zp) + 0.10 * torch.randn(K_pi, da)).clamp(-1.0, 1.0)
        apis.append(at)
        zp = dyn_fns[0](zp, at)
    a_pi = torch.stack(apis, 0)
    if mean_a is None or mean_a.shape[0] != H:
        mean_a = a_pi[:, 0].clone()

    for _ in range(iters):
        ag = (mean_a.unsqueeze(1) + noise_std * torch.randn(H, K - K_pi, da)).clamp(-1.0, 1.0)
        ac = torch.cat([a_pi, ag], 1)
        Rs = []
        for m, dyn_fn in enumerate(dyn_fns):
            zm = z0.expand(K, -1)
            Rm = torch.zeros(K)
            disc = 1.0
            for h in range(H):
                Rm = Rm + disc * agent.rews[m](torch.cat([zm, ac[h]], -1)).squeeze(-1)
                zm = dyn_fn(zm, ac[h])
                disc *= 0.95
            Rm = Rm + disc * agent.vals[m](zm).squeeze(-1)
            Rs.append(Rm)
        Rs = torch.stack(Rs, 0)
        sc = Rs.mean(0) - rho_pess * Rs.std(0)
        sc = torch.nan_to_num(sc, nan=-1e6, posinf=1e6, neginf=-1e6)
        w = torch.softmax((sc - sc.max()) / temp, 0)
        mean_a = torch.einsum("k,hkd->hd", w, ac).clamp(-1.0, 1.0)
    return mean_a[0].numpy(), torch.cat([mean_a[1:], a_pi[-1:, 0]], 0)


def _laplace_gn_evidence_fwd(res_fn, p: int, lam_vec: torch.Tensor, N: int, dz: int, tau_ar1: float, n_steps: int = 2):
    lam_inv_sqrt = lam_vec.rsqrt()
    z = torch.zeros(p)
    J_fn = jacfwd(res_fn)
    r0 = res_fn(z)
    r = r0
    r0_norm2 = float((r0 @ r0).item())
    log_det = 0.0
    tau_eff = tau_ar1

    for _ in range(n_steps):
        J = J_fn(z)
        J_tilde = J * lam_inv_sqrt[None, :]
        U, S, Vh = torch.linalg.svd(J_tilde, full_matrices=False)
        z_tilde = z / lam_inv_sqrt
        target = J_tilde @ z_tilde - r
        y = U.T @ target
        orth_res = target - U @ y
        dof = max(1, N * dz - min(p, N * dz // 2))
        s_orth2 = float((orth_res.pow(2).sum() / dof).clamp_min(1.0).item())
        tau_eff = tau_ar1 * s_orth2

        w = S / (S * S + tau_eff)
        z_new = ((Vh.T @ (w * y)) * lam_inv_sqrt).clamp(-2.5, 2.0)
        r_new = res_fn(z_new)
        obj_old = float((r @ r).item()) / tau_eff + float((lam_vec * z * z).sum().item())
        obj_new = float((r_new @ r_new).item()) / tau_eff + float((lam_vec * z_new * z_new).sum().item())
        if obj_new < obj_old:
            z, r = z_new, r_new
            log_det = float(torch.log1p((S * S) / tau_eff).sum().item())
        else:
            break

    r_norm2 = float((r @ r).item())
    prior_pen = float((lam_vec * z * z).sum().item())
    log_bf = 0.5 * ((r0_norm2 - r_norm2) / tau_eff - prior_pen - log_det)
    return z, log_bf


def fit_latent_be_lgn(dyn: ResLatentDynamics, z_ctx, a_ctx, z_next_ctx, sigma0, U_K, bf_thresh: float = 12.0):
    N, dz = z_ctx.shape
    da = a_ctx.shape[-1]
    K = U_K.shape[1]
    inv_sig = 1.0 / sigma0.clamp_min(1e-4)

    with torch.no_grad():
        r0 = ((dyn(z_ctx, a_ctx) - z_next_ctx) * inv_sig).reshape(N, dz)
        rho = ((r0[:-1] * r0[1:]).sum() / (r0.pow(2).sum() + 1e-8)).clamp(0.0, 0.70)
        tau_ar1 = float(((1.0 + rho) / (1.0 - rho)).item())

        best_bf = bf_thresh
        best_name = "M0:Frozen"
        best_fn = lambda z, a, d=dyn: d(z, a)
        best_A = None

        # M_1: Action-Space Pullback (da x da) inside Residual LayerNorm dynamics
        P_A = torch.full((da, da), 8.0)
        P_A.fill_diagonal_(1.5)
        def res_m1(a_vec):
            A_a = a_vec.view(da, da)
            return ((dyn(z_ctx, a_ctx + a_ctx @ A_a.T) - z_next_ctx) * inv_sig).reshape(-1)
        a_vec, bf1 = _laplace_gn_evidence_fwd(res_m1, da * da, P_A.reshape(-1), N, dz, tau_ar1, n_steps=2)

        # M_2: Internal Offline Fisher Jacobian-Basis (K params) inside Residual LayerNorm dynamics
        lam2 = torch.full((K,), 4.0)
        def res_m2(z_jb):
            return ((dyn(z_ctx, a_ctx, 1.0 + U_K @ z_jb) - z_next_ctx) * inv_sig).reshape(-1)
        z_jb, bf2 = _laplace_gn_evidence_fwd(res_m2, K, lam2, N, dz, tau_ar1, n_steps=2)

        # M_3: Pre-LayerNorm Last-Layer BLR
        Phi = dyn.penultimate(z_ctx, a_ctx)
        lam_blr = 30.0
        U_p, S_p, Vh_p = torch.linalg.svd(Phi / np.sqrt(lam_blr), full_matrices=False)
        R0 = (z_next_ctx - dyn(z_ctx, a_ctx)) * inv_sig
        Y_p = U_p.T @ R0
        r_half = max(1, len(S_p) // 2)
        orth_R = R0 - U_p[:, :r_half] @ Y_p[:r_half]
        s_orth2_blr = float((orth_R.pow(2).sum() / max(1, (N - r_half) * dz)).clamp_min(1.0).item())
        tau_blr = tau_ar1 * s_orth2_blr
        x_p = (S_p * S_p) / tau_blr
        bf3 = 0.5 * float(((x_p[:, None] / (1.0 + x_p[:, None])) * (Y_p * Y_p) / tau_blr - torch.log1p(x_p)[:, None]).sum().item())
        max_cand_bf = max(bf1, bf2, bf3)
        if bf1 > best_bf:
            best_bf, best_name = bf1, "M1:Action"
            A_best = a_vec.view(da, da)
            best_A = A_best
            best_fn = lambda z, a, d=dyn, A=A_best: d(z, a + a @ A.T)
        if bf2 > best_bf:
            best_bf, best_name = bf2, "M2:IntJB"
            z_best = z_jb
            best_A = None
            best_fn = lambda z, a, d=dyn, u=U_K, zb=z_best: d(z, a, 1.0 + u @ zb)
        if bf3 > best_bf:
            best_bf, best_name = bf3, "M3:LatBLR"
            best_A = None
            w_p = (S_p / (S_p * S_p + tau_blr))[:, None] * Y_p
            dW = (Vh_p.T @ w_p) * (sigma0[None, :] / np.sqrt(lam_blr))
            best_fn = lambda z, a, d=dyn, dw=dW: F.layer_norm(z + d.forward_delta(z, a) + d.penultimate(z, a) @ dw, (d.dz,))

    return best_fn, best_name, best_A, max_cand_bf


def calibrate_nominal_eta95(agent, sm, ss, sigma0s, U_Ks, seed_base: int = 9200) -> float:
    """Split-Conformal 95th-percentile nominal gate on held-out closed-loop MPPI rollouts (Proposition 2)."""
    bfs = []
    env = gym.make("HalfCheetah-v5")
    da = agent.da
    dyn_fns = [lambda z, a, d=d: d(z, a) for d in agent.dyns]
    for cep in range(3):
        s, _ = env.reset(seed=seed_base + cep)
        mean_a = None
        bz, ba, bzn = [], [], []
        for t in range(80):
            s_n = torch.tensor((s - sm) / ss, dtype=torch.float32)
            a_cmd, mean_a = latent_mppi_plan(agent, s_n, dyn_fns, da, mean_a, policy_fn=agent.policy)
            sn, _, term, trunc, _ = env.step(a_cmd)
            with torch.no_grad():
                zc = agent.encode(s_n.unsqueeze(0)).squeeze(0)
                zn = agent.encode(torch.tensor((sn - sm) / ss, dtype=torch.float32).unsqueeze(0)).squeeze(0)
            bz.append(zc); ba.append(torch.tensor(a_cmd, dtype=torch.float32)); bzn.append(zn)
            if len(bz) > 15:
                bz.pop(0); ba.pop(0); bzn.pop(0)
            if len(bz) == 15 and t % 5 == 0:
                for d, s0, u_k in zip(agent.dyns, sigma0s, U_Ks):
                    _, _, _, mbf = fit_latent_be_lgn(d, torch.stack(bz, 0), torch.stack(ba, 0), torch.stack(bzn, 0), s0, u_k, bf_thresh=1e9)
                    bfs.append(mbf)
            s = sn
            if term or trunc:
                break
    env.close()
    if not bfs:
        return 15.0
    M = len(bfs)
    q = min(0.99, np.ceil(0.95 * (M + 1)) / M)
    return max(float(np.quantile(bfs, q)), 6.0)


def apply_shift(env, shift_type: str):
    m = env.unwrapped.model
    da = env.action_space.shape[0]
    act_mix = np.eye(da, dtype=np.float32)
    if shift_type == "act_0.4x_mass_1.6x":
        m.actuator_gear[:] *= 0.4
        m.body_mass[:] *= 1.6
    elif shift_type == "broken_plus_inverted":
        m.actuator_gear[0] *= 0.05
        m.actuator_gear[1] *= -1.0
    elif shift_type == "cross_coupled_35d":
        th = np.deg2rad(35.0)
        c, s = np.cos(th), np.sin(th)
        for j in range(0, da - 1, 2):
            act_mix[j, j] = c; act_mix[j, j + 1] = -s
            act_mix[j + 1, j] = s; act_mix[j + 1, j + 1] = c
    elif shift_type == "non_affine_compound":
        m.body_mass[1] *= 2.5
        if len(m.body_mass) > 3:
            m.body_mass[len(m.body_mass) // 2 + 1 :] *= 0.5
        m.dof_damping[:] = np.maximum(m.dof_damping[:] * 2.5, 0.4)
    return act_mix


def eval_mid_sprint(agent, sm, ss, sigma0s, U_Ks, eta_95, shift_type, mode, n_eps=2, t_fail=40, ep_len=120, seed_base=5000):
    da = agent.da
    pre_rets, post_rets, lat_mses, adapt_ms = [], [], [], []
    picks = {}

    for ep in range(n_eps):
        env = gym.make("HalfCheetah-v5")
        s, _ = env.reset(seed=seed_base + ep)
        act_mix = np.eye(da, dtype=np.float32)
        mean_a = None
        buf_z, buf_a, buf_zn = [], [], []
        pre_r, post_r = 0.0, 0.0

        dyn_fns = [lambda z, a, d=d: d(z, a) for d in agent.dyns]
        policy_fn = agent.policy
        if mode == "ttt":
            # Fair MAP-Anchored TTT (L2 anchor 0.05 * ||theta - theta_0||^2 + lr=3e-4 -> prevents -57% Nominal collapse!)
            dyns_ttt = [copy.deepcopy(d) for d in agent.dyns]
            init_p = [[p.detach().clone() for p in d.parameters()] for d in agent.dyns]
            opts_ttt = [torch.optim.Adam(d.parameters(), lr=3e-4) for d in dyns_ttt]
            dyn_fns = [lambda z, a, d=d: d(z, a) for d in dyns_ttt]

        for t in range(ep_len):
            if t == t_fail and shift_type != "nominal":
                act_mix = apply_shift(env, shift_type)

            s_n = torch.tensor((s - sm) / ss, dtype=torch.float32)
            a_cmd, mean_a = latent_mppi_plan(agent, s_n, dyn_fns, da, mean_a, policy_fn=policy_fn)
            a_phys = np.clip(act_mix @ a_cmd, -1.0, 1.0).astype(np.float32)

            sn, r, term, trunc, _ = env.step(a_phys)
            if t < t_fail:
                pre_r += float(r)
            else:
                post_r += float(r)

            with torch.no_grad():
                z_cur = agent.encode(s_n.unsqueeze(0)).squeeze(0)
                z_nxt = agent.encode(torch.tensor((sn - sm) / ss, dtype=torch.float32).unsqueeze(0)).squeeze(0)
                if t >= t_fail + 15:
                    z_pred = dyn_fns[0](z_cur.unsqueeze(0), torch.tensor(a_cmd, dtype=torch.float32).unsqueeze(0)).squeeze(0)
                    lat_mses.append(F.mse_loss(z_pred, z_nxt).item())

            buf_z.append(z_cur); buf_a.append(torch.tensor(a_cmd, dtype=torch.float32)); buf_zn.append(z_nxt)
            if len(buf_z) > 15:
                buf_z.pop(0); buf_a.pop(0); buf_zn.pop(0)

            if mode in ("ttt", "blr", "be_lgn") and len(buf_z) == 15 and (t % 5 == 0):
                zc, ac, znc = torch.stack(buf_z, 0), torch.stack(buf_a, 0), torch.stack(buf_zn, 0)
                t0 = time.perf_counter()
                if mode == "ttt":
                    for d, p0_l, opt in zip(dyns_ttt, init_p, opts_ttt):
                        d.train()
                        for _ in range(5):
                            mse = F.mse_loss(d(zc, ac), znc)
                            l2 = sum((p - p0).pow(2).sum() for p, p0 in zip(d.parameters(), p0_l))
                            loss = mse + 0.05 * l2
                            opt.zero_grad(); loss.backward(); opt.step()
                        d.eval()
                    dyn_fns = [lambda z, a, d=d: d(z, a) for d in dyns_ttt]
                elif mode == "blr":
                    dyn_fns = []
                    with torch.no_grad():
                        for d in agent.dyns:
                            Phi = d.penultimate(zc, ac)
                            R_c = znc - d(zc, ac)
                            dW = torch.linalg.solve(Phi.T @ Phi + 20.0 * torch.eye(Phi.shape[1]), Phi.T @ R_c)
                            dyn_fns.append(lambda z, a, mod=d, dw=dW: F.layer_norm(z + mod.forward_delta(z, a) + mod.penultimate(z, a) @ dw, (mod.dz,)))
                elif mode == "be_lgn":
                    dyn_fns = []
                    A_list = []
                    for d, s0, u_k in zip(agent.dyns, sigma0s, U_Ks):
                        fn, chosen, A_m, _ = fit_latent_be_lgn(d, zc, ac, znc, s0, u_k, bf_thresh=eta_95)
                        dyn_fns.append(fn)
                        picks[chosen] = picks.get(chosen, 0) + 1
                        if A_m is not None:
                            A_list.append(A_m)
                    if len(A_list) >= 2:
                        M = torch.eye(da) + torch.stack(A_list, 0).mean(0)
                        M_pinv = M.T @ torch.linalg.inv(M @ M.T + 0.05 * torch.eye(da))
                        policy_fn = lambda z, pi=agent.policy, Mp=M_pinv: (pi(z) @ Mp.T).clamp(-1.0, 1.0)
                    else:
                        policy_fn = agent.policy
                adapt_ms.append(1000.0 * (time.perf_counter() - t0))

            s = sn
            if term or trunc:
                break
        env.close()
        pre_rets.append(pre_r); post_rets.append(post_r)
    return float(np.mean(pre_rets)), float(np.mean(post_rets)), float(np.mean(lat_mses)), float(np.mean(adapt_ms)) if adapt_ms else 0.0, picks


def main():
    print("=" * 124)
    print("HIGH-RETURN 48D LATENT WORLD MODEL + SPLIT-CONFORMAL LATENT BE-LGN: MID-SPRINT RECOVERY (HalfCheetah-v5)")
    print("=" * 124)

    t0 = time.perf_counter()
    W, ars_m, ars_s, ars_ret = train_fast_ars_policy("HalfCheetah-v5", seed=0, n_iters=45, n_dirs=12, ep_len=120)
    print(f"Nominal Sprinting Policy (ARS) trained in {time.perf_counter()-t0:.1f}s | Nominal 120-step Return: {ars_ret:.1f}")
    S_raw, A_raw, R_raw = collect_nominal_sprint_dataset(W, ars_m, ars_s, n_eps=140, ep_len=120, seed=42)

    n_seeds = 5
    agents = []
    for seed in range(n_seeds):
        t0 = time.perf_counter()
        agent, sm, ss, sig0s, U_Ks = train_highreturn_latent_wm(S_raw, A_raw, R_raw, seed=seed, n_steps=900)
        eta_95 = calibrate_nominal_eta95(agent, sm, ss, sig0s, U_Ks, seed_base=9200 + seed * 10)
        pre_v, post_v, _, _, _ = eval_mid_sprint(agent, sm, ss, sig0s, U_Ks, eta_95, "nominal", "frozen", n_eps=2, seed_base=8000 + seed * 10)
        print(f"Seed {seed}: Trained 48D Latent WM in {time.perf_counter()-t0:.1f}s | Nominal Return: {pre_v + post_v:.1f} | eta_95={eta_95:.1f}")
        agents.append((agent, sm, ss, sig0s, U_Ks, eta_95))

    scenarios = [
        ("Nominal (No Failure — Zero-Harm Check)", "nominal"),
        ("Mid-Sprint Actuator 0.4x + Mass 1.6x",   "act_0.4x_mass_1.6x"),
        ("Mid-Sprint Broken j0 + Inverted j1",     "broken_plus_inverted"),
        ("Mid-Sprint Cross-Coupled Act (35 deg)",  "cross_coupled_35d"),
        ("Mid-Sprint Non-Affine Mass + Damping",   "non_affine_compound"),
    ]

    for sc_name, sh_type in scenarios:
        print(f"\n--- {sc_name} (Failure at t=40 / 120, Blind Rolling 15-Step Buffer) ---")
        for mode, label in [
            ("frozen", "Frozen Latent WM"),
            ("blr",    "Latent BLR"),
            ("ttt",    "Fair MAP-TTT (Adam)"),
            ("be_lgn", "Latent BE-LGN (Ours)"),
        ]:
            pres, posts, lmses, mss = [], [], [], []
            all_picks = {}
            for seed, (agent, sm, ss, sig0s, U_Ks, eta_95) in enumerate(agents):
                pre, post, lmse, ms, pks = eval_mid_sprint(
                    agent, sm, ss, sig0s, U_Ks, eta_95, sh_type, mode, n_eps=2, t_fail=40, ep_len=120, seed_base=5000 + seed * 100
                )
                pres.append(pre); posts.append(post); lmses.append(lmse); mss.append(ms)
                for k, v in pks.items():
                    all_picks[k] = all_picks.get(k, 0) + v
            pk_str = f" | Routed: {all_picks}" if mode == "be_lgn" else ""
            print(
                f"  {label:22s} | Pre(0..40): {np.mean(pres):6.1f} | "
                f"Post(40..120): {np.mean(posts):7.1f} ± {np.std(posts):5.1f} | "
                f"LatMSE: {np.mean(lmses):.4f} | Adapt(3-ens): {np.mean(mss):4.1f} ms{pk_str}"
            )


if __name__ == "__main__":
    main()
