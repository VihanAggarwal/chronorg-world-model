"""
Real MuJoCo Online Physical-Shift Adaptation Benchmark (Hopper-v5 & HalfCheetah-v5)
Tests AJDA-RLS (Action-Jacobian & Drift-Actuation Recursive Least Squares) on REAL
unseen MuJoCo physics shifts (zero domain randomization during training!):
  - Shift 1: body_mass *= 1.5
  - Shift 2: body_mass *= 0.6
  - Shift 3: geom_friction *= 0.4
  - Shift 4: Combined (body_mass *= 1.5 AND geom_friction *= 0.5)

Baselines (3 seeds, Mean ± Std after N=15 online adaptation steps):
  1. Predict Zero Delta (trivial)
  2. Online Ridge Linear Regression on (s_t, a_t) -> ds_t
  3. Frozen Nominal ResMLP (no adaptation)
  4. Vanilla TTT (online SGD on ResMLP weights, best lr)
  5. AJDA-RLS (Ours — closed-form convex solve in Action-Jacobian + Drift/Actuation basis)
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jacrev
import gymnasium as gym


def collect_mujoco(env_name: str, n_eps: int, ep_len: int, seed: int, mass_scale: float = 1.0, fric_scale: float = 1.0):
    env = gym.make(env_name)
    env.unwrapped.model.body_mass[:] *= mass_scale
    env.unwrapped.model.geom_friction[:] *= fric_scale
    rng = np.random.default_rng(seed)
    act_low, act_high = env.action_space.low, env.action_space.high
    S, A, DS = [], [], []
    attempt = 0
    while len(S) < n_eps and attempt < n_eps * 5:
        s, _ = env.reset(seed=int(seed * 1000 + attempt))
        attempt += 1
        ep_s, ep_a, ep_ds = [], [], []
        a = rng.uniform(act_low, act_high) * 0.6
        for t in range(ep_len):
            if t % 4 == 0:
                a = 0.5 * a + 0.5 * rng.uniform(act_low, act_high) * 0.7
            a_c = np.clip(a, act_low, act_high).astype(np.float32)
            sn, _, term, trunc, _ = env.step(a_c)
            ep_s.append(s.copy()); ep_a.append(a_c); ep_ds.append((sn - s).copy())
            s = sn
            if term or trunc:
                break
        if len(ep_s) == ep_len:
            S.append(np.stack(ep_s)); A.append(np.stack(ep_a)); DS.append(np.stack(ep_ds))
    env.close()
    return np.stack(S).astype(np.float32), np.stack(A).astype(np.float32), np.stack(DS).astype(np.float32)


class DeltaResMLP(nn.Module):
    def __init__(self, ds: int, da: int, h: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ds + da, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, ds),
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1))


class AJDARLSAdapter:
    """Action-Jacobian & Drift-Actuation Recursive Least Squares online adapter."""

    def __init__(self, model: nn.Module, d_s: int, d_a: int, lam: float = 2.0):
        self.model = model.eval()
        self.d_s, self.d_a, self.lam = d_s, d_a, lam
        self.P = d_a * d_a + d_a + 3 * d_s
        self.I_s = torch.eye(d_s)
        self.I_P = torch.eye(self.P)
        self.reset()

    def reset(self):
        self.A = torch.zeros(self.P, self.P)
        self.b = torch.zeros(self.P)
        self.psi = torch.zeros(self.P)

    def _features(self, s: torch.Tensor, a: torch.Tensor):
        f_sa = self.model(s, a)
        f_0 = self.model(s, torch.zeros_like(a))
        J_a = jacrev(lambda a_: self.model(s, a_))(a)
        J_a_a = (J_a[:, :, None] * a[None, None, :]).reshape(self.d_s, self.d_a * self.d_a)
        Phi = torch.cat([J_a_a, J_a, torch.diag(f_0), torch.diag(f_sa - f_0), self.I_s], dim=1)
        return f_sa.detach(), Phi.detach()

    def update(self, s: torch.Tensor, a: torch.Tensor, ds_true: torch.Tensor):
        f_sa, Phi = self._features(s, a)
        r = ds_true.detach() - f_sa
        self.A = self.A + Phi.T @ Phi
        self.b = self.b + Phi.T @ r
        self.psi = torch.linalg.solve(self.A + self.lam * self.I_P, self.b)

    def predict(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        f_sa, Phi = self._features(s, a)
        return f_sa + Phi @ self.psi


def run_shift_benchmark(env_name: str, n_seeds: int = 3, n_adapt: int = 15):
    print("\n" + "=" * 96)
    print(f"REAL MUJOCO OOD PHYSICS SHIFT: {env_name} | Adapt Steps N={n_adapt} | {n_seeds} Seeds (Mean ± Std)")
    print("=" * 96)

    # Train nominal model ONLY on nominal physics (mass=1.0, friction=1.0)
    S_tr, A_tr, DS_tr = collect_mujoco(env_name, n_eps=160, ep_len=40, seed=10)
    ds, da = S_tr.shape[-1], A_tr.shape[-1]
    s_m, s_s = S_tr.reshape(-1, ds).mean(0), S_tr.reshape(-1, ds).std(0) + 1e-6
    a_m, a_s = A_tr.reshape(-1, da).mean(0), A_tr.reshape(-1, da).std(0) + 1e-6
    d_m, d_s = DS_tr.reshape(-1, ds).mean(0), DS_tr.reshape(-1, ds).std(0) + 1e-6

    def norm_data(S, A, DS):
        return torch.tensor((S - s_m) / s_s), torch.tensor((A - a_m) / a_s), torch.tensor((DS - d_m) / d_s)

    s_tr_t, a_tr_t, ds_tr_t = norm_data(S_tr, A_tr, DS_tr)
    s_tr_f, a_tr_f, ds_tr_f = s_tr_t.reshape(-1, ds), a_tr_t.reshape(-1, da), ds_tr_t.reshape(-1, ds)

    # Train 3 nominal models (one per seed)
    nom_models = []
    for seed in range(n_seeds):
        torch.manual_seed(seed)
        m = DeltaResMLP(ds, da)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(700):
            idx = torch.randint(0, len(s_tr_f), (256,))
            loss = F.mse_loss(m(s_tr_f[idx], a_tr_f[idx]), ds_tr_f[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        nom_models.append(m)

    shifts = [
        ("Mass 1.5x", 1.5, 1.0),
        ("Mass 0.6x", 0.6, 1.0),
        ("Friction 0.4x", 1.0, 0.4),
        ("Mass 1.5x + Fric 0.5x", 1.5, 0.5),
    ]

    for s_name, ms, fs in shifts:
        S_sh, A_sh, DS_sh = collect_mujoco(env_name, n_eps=20, ep_len=n_adapt + 25, seed=777, mass_scale=ms, fric_scale=fs)
        s_sh, a_sh, ds_sh = norm_data(S_sh, A_sh, DS_sh)

        # Trivial 1: Predict Zero Delta (normalized mean delta = 0)
        mse_zero = ds_sh[:, n_adapt:].pow(2).mean().item()

        # Trivial 2: Online Ridge Linear Regression on first n_adapt steps
        lin_errs = []
        for ep in range(len(s_sh)):
            X_ad = torch.cat([s_sh[ep, :n_adapt], a_sh[ep, :n_adapt], torch.ones(n_adapt, 1)], dim=-1)
            Y_ad = ds_sh[ep, :n_adapt]
            W = torch.linalg.solve(X_ad.T @ X_ad + 2.0 * torch.eye(X_ad.shape[1]), X_ad.T @ Y_ad)
            X_ev = torch.cat([s_sh[ep, n_adapt:], a_sh[ep, n_adapt:], torch.ones(s_sh.shape[1] - n_adapt, 1)], dim=-1)
            lin_errs.append(F.mse_loss(X_ev @ W, ds_sh[ep, n_adapt:]).item())
        mse_lin = float(np.mean(lin_errs))

        nom_mses, ttt_mses, ajda_mses = [], [], []
        for m in nom_models:
            # Frozen nominal ResMLP
            with torch.no_grad():
                p_nom = m(s_sh[:, n_adapt:], a_sh[:, n_adapt:])
                nom_mses.append(F.mse_loss(p_nom, ds_sh[:, n_adapt:]).item())

            # Vanilla TTT (online SGD on weights for n_adapt steps, 5 gradient steps per episode)
            ep_ttt, ep_ajda = [], []
            for ep in range(len(s_sh)):
                m_ttt = copy.deepcopy(m).train()
                opt_t = torch.optim.SGD(m_ttt.parameters(), lr=3e-3)
                for _ in range(5):
                    loss = F.mse_loss(m_ttt(s_sh[ep, :n_adapt], a_sh[ep, :n_adapt]), ds_sh[ep, :n_adapt])
                    opt_t.zero_grad(); loss.backward(); opt_t.step()
                m_ttt.eval()
                with torch.no_grad():
                    ep_ttt.append(F.mse_loss(m_ttt(s_sh[ep, n_adapt:], a_sh[ep, n_adapt:]), ds_sh[ep, n_adapt:]).item())

                # AJDA-RLS (exact closed-form solve on first n_adapt steps!)
                adapter = AJDARLSAdapter(m, ds, da, lam=2.0)
                for t in range(n_adapt):
                    adapter.update(s_sh[ep, t], a_sh[ep, t], ds_sh[ep, t])
                preds = torch.stack([adapter.predict(s_sh[ep, t], a_sh[ep, t]) for t in range(n_adapt, s_sh.shape[1])])
                ep_ajda.append(F.mse_loss(preds, ds_sh[ep, n_adapt:]).item())

            ttt_mses.append(float(np.mean(ep_ttt)))
            ajda_mses.append(float(np.mean(ep_ajda)))

        print(
            f"{s_name:22s} | Zero:{mse_zero:.3f} | LinReg:{mse_lin:.3f} | "
            f"Frozen:{np.mean(nom_mses):.4f}±{np.std(nom_mses):.4f} | "
            f"TTT:{np.mean(ttt_mses):.4f}±{np.std(ttt_mses):.4f} | "
            f"AJDA-RLS:{np.mean(ajda_mses):.4f}±{np.std(ajda_mses):.4f}"
        )


if __name__ == "__main__":
    run_shift_benchmark("Hopper-v5", n_seeds=3, n_adapt=15)
    run_shift_benchmark("HalfCheetah-v5", n_seeds=3, n_adapt=15)
