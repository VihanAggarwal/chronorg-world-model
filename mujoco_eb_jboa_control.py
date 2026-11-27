"""
Real MuJoCo Closed-Loop MPPI Robot Control Survival Under Unseen Hardware Failures
Demonstrates EB-JBOA (Empirical-Bayes Jacobian-Basis Online Adaptation) in CLOSED-LOOP CONTROL:
  - Nominal 3-Ensemble World Model trained ONLY on unmodified MuJoCo (zero domain randomization!)
  - Deployed with MPPI planning (H=12, K=64, 3 iters) on REAL MuJoCo 4.0.1 under severe unseen failures:
      1. HalfCheetah-v5: Actuator 0.4x + Heavy Payload (Mass 1.6x)
      2. HalfCheetah-v5: Miswired / Inverted Joint 0 (actuator_gear[0] *= -1.0)
      3. Pusher-v5:      Weakened Arm (Actuator 0.4x) + Heavy Cylinder (Mass 2.5x)

Compares real MuJoCo episodic return (3 seeds x 4 eval episodes, Mean ± Std):
  1. Random Policy (Floor)
  2. Frozen Nominal 3-Ensemble + MPPI (no adaptation)
  3. Online TTT (Adam) + MPPI (rolling 15-step buffer, 3 Adam steps/update)
  4. Online LastLayer-RLS + MPPI (rolling 15-step buffer)
  5. Online EB-JBOA + MPPI (Ours — rolling 15-step buffer, exact pullback solve, 0 weight updates!)
"""

import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jacrev
import gymnasium as gym


def collect_nominal_data(env_name: str, n_transitions: int = 12000, seed: int = 0):
    env = gym.make(env_name)
    rng = np.random.default_rng(seed)
    act_low, act_high = env.action_space.low, env.action_space.high
    S, A, DS, R = [], [], [], []
    ep = 0
    while len(S) < n_transitions:
        s, _ = env.reset(seed=int(seed * 10000 + ep))
        ep += 1
        a = rng.uniform(act_low, act_high) * 0.6
        smooth = (ep % 2 == 0)
        for t in range(100):
            if smooth:
                if t % 3 == 0:
                    a = 0.55 * a + 0.45 * rng.uniform(act_low, act_high) * 0.9
            else:
                a = rng.uniform(act_low, act_high) * 0.9
            a_c = np.clip(a, act_low, act_high).astype(np.float32)
            sn, rew, term, trunc, _ = env.step(a_c)
            S.append(s.copy()); A.append(a_c); DS.append((sn - s).copy()); R.append(float(rew))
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


class WorldModel(nn.Module):
    def __init__(self, ds: int, da: int, h: int = 160):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Linear(ds + da, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
        )
        self.head = nn.Linear(h, ds + 1)

    def features(self, s_bar: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.feat(torch.cat([s_bar, a], dim=-1))

    def forward(self, s_bar: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(s_bar, a))


def train_world_model(S_bar, A_t, Y_t, ds, da, seed=0, epochs=35, bs=256):
    torch.manual_seed(seed)
    m = WorldModel(ds, da, h=160)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    N = len(S_bar)
    for _ in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            loss = F.mse_loss(m(S_bar[idx], A_t[idx]), Y_t[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


# =============================================================================
# EB-JBOA Pullback Adapter (applied to dynamics outputs of a frozen model)
# =============================================================================
def apply_pullback_wm(model: WorldModel, s_bar: torch.Tensor, a: torch.Tensor, xi: torch.Tensor, ds: int, da: int):
    alpha = xi[:da]
    b_a = xi[da : 2 * da]
    beta = xi[2 * da : 2 * da + ds]
    gamma = xi[2 * da + ds : 2 * da + 2 * ds]
    delta = xi[2 * da + 2 * ds :]
    y = model((1.0 + beta) * s_bar, (1.0 + alpha) * a + b_a)
    ds_pred = (1.0 + gamma) * y[..., :ds] + delta
    r_pred = y[..., ds:]
    return torch.cat([ds_pred, r_pred], dim=-1)


def fit_jboa_gn_wm(model: WorldModel, s_ctx, a_ctx, ds_ctx, sigma0, xi_init=None, n_steps=3):
    ds, da = s_ctx.shape[-1], a_ctx.shape[-1]
    p = 2 * da + 3 * ds
    xi = torch.zeros(p) if xi_init is None else xi_init.clone()
    lam = torch.cat([
        torch.full((da,), 12.0),   # alpha (actuator gain)
        torch.full((da,), 25.0),   # b_a   (torque bias)
        torch.full((ds,), 120.0),  # beta  (state/vel scaling)
        torch.full((ds,), 25.0),   # gamma (output scaling)
        torch.full((ds,), 60.0),   # delta (output bias)
    ])
    eye = torch.eye(p)
    inv_sig = 1.0 / sigma0.clamp_min(1e-4)

    def res_fn(z):
        y = apply_pullback_wm(model, s_ctx, a_ctx, z, ds, da)
        return ((y[:, :ds] - ds_ctx) * inv_sig).reshape(-1)

    J_fn = jacrev(res_fn)
    with torch.no_grad():
        r0 = res_fn(torch.zeros(p))
        r_var = r0.pow(2).mean().clamp_min(1.0)
        lam_eff = lam * r_var
        r = res_fn(xi)
        best_cost = 0.5 * (r @ r) + 0.5 * (lam_eff * xi * xi).sum()
        mu = 1.0
        for _ in range(n_steps):
            J = J_fn(xi)
            H = J.T @ J + torch.diag(lam_eff) + mu * eye
            g = J.T @ r + lam_eff * xi
            xi_new = xi - torch.linalg.solve(H, g)
            # Allow alpha down to -2.5 so sign-flipped actuators (1 + alpha = -1) are recoverable!
            xi_new[:da] = xi_new[:da].clamp(-2.5, 2.0)
            xi_new[da:] = xi_new[da:].clamp(-1.2, 1.2)
            r_new = res_fn(xi_new)
            cost_new = 0.5 * (r_new @ r_new) + 0.5 * (lam_eff * xi_new * xi_new).sum()
            if cost_new < best_cost:
                xi, r, best_cost = xi_new, r_new, cost_new
                mu = max(mu * 0.5, 1e-3)
            else:
                mu *= 5.0
    return xi


# =============================================================================
# MPPI Controller with Online Adaptation
# =============================================================================
@torch.no_grad()
def mppi_step(s0_np, predict_fn_list, stats, da, act_low, act_high, mean_a, H=12, K=64, iters=3, temp=0.5, noise_std=0.45, rho=1.0):
    s0 = torch.as_tensor(s0_np, dtype=torch.float32)
    low = torch.as_tensor(act_low, dtype=torch.float32)
    high = torch.as_tensor(act_high, dtype=torch.float32)

    for _ in range(iters):
        eps = torch.randn(H, K, da) * noise_std
        a_cand = torch.clamp(mean_a.unsqueeze(1) + eps, low, high)
        Rs = []
        for pred_fn in predict_fn_list:
            s = s0.unsqueeze(0).expand(K, -1)
            R = torch.zeros(K)
            disc = 1.0
            for t in range(H):
                s_bar = (s - stats["mu_s"]) / stats["std_s"]
                y = pred_fn(s_bar, a_cand[t])
                r = y[:, -1] * stats["std_r"] + stats["mu_r"]
                R = R + disc * r
                s = s + y[:, :-1] * stats["std_ds"] + stats["mu_ds"]
                disc *= 0.99
            Rs.append(R)
        Rs = torch.stack(Rs, dim=0)
        scores = Rs.mean(0) - rho * Rs.std(0)
        scores = torch.nan_to_num(scores, nan=-1e6, posinf=1e6, neginf=-1e6)
        w = torch.softmax((scores - scores.max()) / temp, dim=0)
        mean_a = torch.einsum("k,hkd->hd", w, a_cand).clamp(low, high)
    return mean_a[0].numpy(), mean_a


def eval_closed_loop(env_name, shift_fn, mode, base_models, sigma0s, stats, n_eps=4, ep_len=80, seed_base=5000):
    env = gym.make(env_name)
    shift_fn(env.unwrapped.model)
    ds, da = env.observation_space.shape[0], env.action_space.shape[0]
    act_low, act_high = env.action_space.low, env.action_space.high
    returns = []
    adapt_ms = []

    for ep in range(n_eps):
        s, _ = env.reset(seed=seed_base + ep)
        mean_a = torch.zeros(12, da)
        buf_s, buf_a, buf_ds = [], [], []
        ep_ret = 0.0

        # Episode-local adaptive state
        if mode == "ttt":
            models = [copy.deepcopy(m) for m in base_models]
            opts = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in models]
        elif mode == "rls":
            dWs = [torch.zeros(160, ds) for _ in base_models]
        elif mode == "eb_jboa":
            xis = [torch.zeros(2 * da + 3 * ds) for _ in base_models]

        for t in range(ep_len):
            if mode == "random":
                a = env.action_space.sample()
            else:
                if mode == "frozen":
                    fns = [lambda sb, act, m=m: m(sb, act) for m in base_models]
                elif mode == "ttt":
                    fns = [lambda sb, act, m=m: m(sb, act) for m in models]
                elif mode == "rls":
                    def make_rls_fn(m, dw):
                        def fn(sb, act):
                            y = m(sb, act)
                            corr = m.features(sb, act) @ dw
                            return torch.cat([y[:, :ds] + corr, y[:, ds:]], dim=-1)
                        return fn
                    fns = [make_rls_fn(m, dw) for m, dw in zip(base_models, dWs)]
                elif mode == "eb_jboa":
                    fns = [lambda sb, act, m=m, z=z: apply_pullback_wm(m, sb, act, z, ds, da) for m, z in zip(base_models, xis)]

                a, mean_a = mppi_step(s, fns, stats, da, act_low, act_high, mean_a)
                mean_a = torch.cat([mean_a[1:], torch.zeros(1, da)], dim=0)

            sn, rew, term, trunc, _ = env.step(a)
            ep_ret += float(rew)

            # Update rolling 15-step adaptation buffer every 5 steps once buffer >= 10
            buf_s.append((s - stats["mu_s"].numpy()) / stats["std_s"].numpy())
            buf_a.append(a.copy())
            buf_ds.append(((sn - s) - stats["mu_ds"].numpy()) / stats["std_ds"].numpy())
            if len(buf_s) > 15:
                buf_s.pop(0); buf_a.pop(0); buf_ds.pop(0)

            if mode in ("ttt", "rls", "eb_jboa") and len(buf_s) >= 10 and (t % 5 == 0):
                sc = torch.tensor(np.asarray(buf_s), dtype=torch.float32)
                ac = torch.tensor(np.asarray(buf_a), dtype=torch.float32)
                dsc = torch.tensor(np.asarray(buf_ds), dtype=torch.float32)
                t0 = time.perf_counter()
                if mode == "ttt":
                    for m, opt in zip(models, opts):
                        m.train()
                        for _ in range(3):
                            loss = F.mse_loss(m(sc, ac)[:, :ds], dsc)
                            opt.zero_grad(); loss.backward(); opt.step()
                        m.eval()
                elif mode == "rls":
                    with torch.no_grad():
                        for idx_m, m in enumerate(base_models):
                            Phi = m.features(sc, ac)
                            R_c = dsc - m(sc, ac)[:, :ds]
                            dWs[idx_m] = torch.linalg.solve(Phi.T @ Phi + 10.0 * torch.eye(Phi.shape[1]), Phi.T @ R_c)
                elif mode == "eb_jboa":
                    for idx_m, (m, sig0) in enumerate(zip(base_models, sigma0s)):
                        xis[idx_m] = fit_jboa_gn_wm(m, sc, ac, dsc, sig0, xi_init=xis[idx_m], n_steps=3)
                adapt_ms.append(1000.0 * (time.perf_counter() - t0))

            s = sn
            if term or trunc:
                break
        returns.append(ep_ret)
    env.close()
    return float(np.mean(returns)), float(np.mean(adapt_ms)) if adapt_ms else 0.0


def run_control_benchmark():
    scenarios = [
        ("HalfCheetah-v5", "Actuator 0.4x + Mass 1.6x", lambda m: (m.actuator_gear.__imul__(0.4), m.body_mass.__imul__(1.6))),
        ("HalfCheetah-v5", "Inverted Joint 0 (-1.0x)",  lambda m: m.actuator_gear.__setitem__(0, -m.actuator_gear[0])),
        ("Pusher-v5",      "Actuator 0.4x + Heavy 2.5x", lambda m: (m.actuator_gear.__imul__(0.4), m.body_mass.__imul__(2.5))),
    ]

    cached_env = {}
    for env_name, sc_name, shift_fn in scenarios:
        print("\n" + "=" * 102)
        print(f"REAL MUJOCO CLOSED-LOOP CONTROL SURVIVAL: {env_name} | {sc_name} | 3 Seeds x 4 Eps")
        print("=" * 102)
        if env_name not in cached_env:
            S, A, DS, R = collect_nominal_data(env_name, n_transitions=12000, seed=42)
            ds, da = S.shape[1], A.shape[1]
            stats = {
                "mu_s": torch.tensor(S.mean(0)), "std_s": torch.tensor(S.std(0) + 1e-6),
                "mu_ds": torch.tensor(DS.mean(0)), "std_ds": torch.tensor(DS.std(0) + 1e-6),
                "mu_r": torch.tensor(float(R.mean())), "std_r": torch.tensor(float(R.std() + 1e-6)),
            }
            S_bar = (torch.tensor(S) - stats["mu_s"]) / stats["std_s"]
            A_t = torch.tensor(A)
            Y_t = torch.cat([
                (torch.tensor(DS) - stats["mu_ds"]) / stats["std_ds"],
                ((torch.tensor(R) - stats["mu_r"]) / stats["std_r"]).unsqueeze(-1),
            ], dim=-1)
            # Train 3 seeds of 3-ensembles on NOMINAL MuJoCo ONLY
            seed_ensembles = []
            for seed in range(3):
                ens, sigs = [], []
                for j in range(3):
                    m = train_world_model(S_bar[:10000], A_t[:10000], Y_t[:10000], ds, da, seed=seed * 10 + j)
                    with torch.no_grad():
                        sig0 = (Y_t[10000:, :ds] - m(S_bar[10000:], A_t[10000:])[:, :ds]).pow(2).mean(0).sqrt().clamp_min(1e-3)
                    ens.append(m); sigs.append(sig0)
                seed_ensembles.append((ens, sigs))
            cached_env[env_name] = (stats, seed_ensembles)

        stats, seed_ensembles = cached_env[env_name]
        rand_ret, _ = eval_closed_loop(env_name, shift_fn, "random", [], [], stats, n_eps=8, seed_base=9000)
        print(f"{'Random Policy (Floor)':30s} | Return: {rand_ret:8.2f}")

        for mode, label in [
            ("frozen",  "Frozen 3-Ensemble + MPPI"),
            ("rls",     "LastLayer-RLS + MPPI"),
            ("ttt",     "Online TTT (Adam) + MPPI"),
            ("eb_jboa", "EB-JBOA (Ours) + MPPI"),
        ]:
            rets, ms_list = [], []
            for seed, (ens, sigs) in enumerate(seed_ensembles):
                r, ms = eval_closed_loop(env_name, shift_fn, mode, ens, sigs, stats, n_eps=4, seed_base=5000 + seed * 100)
                rets.append(r); ms_list.append(ms)
            print(f"{label:30s} | Return: {np.mean(rets):7.2f} ± {np.std(rets):5.2f} | Adapt: {np.mean(ms_list):5.2f} ms")


if __name__ == "__main__":
    run_control_benchmark()
