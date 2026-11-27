"""
ChronoRG v2.1: Strictly Scale-Invariant Distributional Chapman-Kolmogorov Shortcut-RG
(Fixes the two bugs from v2.0: removes k_emb to restore exact Wilsonian scale-invariance,
and conditions top-down bisection on (z_start, z_target, u_parent)!)

Tested on:
  Exp A: 16x (T=256) & 64x (T=1024) Horizon Extrapolation on Stochastic Non-Smooth Contact
         Physics (hard floor bounces + fast microscopic contact chatter + process noise),
         trained ONLY on T=16!
  Exp B: Zero-Shot O(log T) Top-Down Bisection Goal-Reaching Control (T=64 in 6 passes!)
         validated inside the TRUE ground-truth non-smooth simulator!
"""

import copy
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# 1. Stochastic Non-Smooth Contact Environment (Hard Floor + Fast Chatter + Noise)
# =============================================================================
def step_env(z: torch.Tensor, a: torch.Tensor, dt: float = 0.05, noise_std: float = 0.005):
    x, vx, y, vy, f1, f2 = z.unbind(-1)
    vx = 0.985 * vx + dt * (a[:, 0] - 0.15 * x)
    vy = 0.985 * vy + dt * (a[:, 1] - 0.8)
    x = x + dt * vx
    y = y + dt * vy
    hit = (y < 0.0).float()
    y = torch.where(hit > 0, -y, y)
    vy = torch.where(hit > 0, -0.80 * vy, vy)
    # Fast irrelevant micro-vibration excited by each hard contact
    c, s = math.cos(1.7), math.sin(1.7)
    nf1 = 0.72 * (c * f1 - s * f2) + 0.4 * hit * vy.abs()
    nf2 = 0.72 * (s * f1 + c * f2)
    z_next = torch.stack([x, vx, y, vy, nf1, nf2], dim=-1)
    if noise_std > 0.0:
        z_next = z_next + noise_std * torch.randn_like(z_next)
        z_next[:, 2] = z_next[:, 2].clamp_min(0.0)
    return z_next


@torch.no_grad()
def rollout_env(B: int, T: int, noise_std: float = 0.005):
    z = torch.zeros(B, 6, device=device)
    z[:, 0] = torch.empty(B, device=device).uniform_(-1.0, 1.0)
    z[:, 2] = torch.empty(B, device=device).uniform_(0.3, 1.5)
    z[:, 1::2] = torch.empty(B, 3, device=device).uniform_(-0.5, 0.5)
    a = torch.zeros(B, T, 2, device=device)
    for t in range(0, T, 4):
        a[:, t : t + 4] = 0.7 * torch.randn(B, 1, 2, device=device)
    zs = [z]
    for t in range(T):
        z = step_env(z, a[:, t], noise_std=noise_std)
        zs.append(z)
    return torch.stack(zs, dim=1), a


# =============================================================================
# 2. Strictly Scale-Invariant ChronoRG v2.1 (NO k_emb -> True Wilsonian RG!)
# =============================================================================
class ChronoRGv2(nn.Module):
    def __init__(self, d: int = 6, d_a: int = 2, d_c: int = 16):
        super().__init__()
        self.d, self.nb, self.dc = d, d // 2, d_c
        self.u_dim = 2 * self.nb + d + d_c

        self.enc_a = nn.Sequential(
            nn.Linear(d_a, 64), nn.SiLU(),
            nn.Linear(64, self.u_dim),
        )
        self.dec_a = nn.Sequential(
            nn.Linear(self.u_dim, 64), nn.SiLU(),
            nn.Linear(64, d_a),
        )
        # Strictly scale-invariant nonlinear contact/stochastic kernel (NO k_emb!)
        self.phi_net = nn.Sequential(
            nn.Linear(d + d_c, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, 2 * d),
        )
        # Strictly scale-invariant bounded Wilson RG beta-flow
        self.rg_c = nn.Sequential(
            nn.Linear(2 * d_c + 2 * d, 64), nn.SiLU(),
            nn.Linear(64, 2 * d_c),
        )
        # Goal-aware top-down amortized bisection policy: (z_start, z_target, u_parent) -> (u_L, u_R)
        self.bisect_net = nn.Sequential(
            nn.Linear(2 * d + self.u_dim, 96), nn.SiLU(),
            nn.Linear(96, 96), nn.SiLU(),
            nn.Linear(96, 2 * self.u_dim),
        )

    def _pack_u(self, u):
        return torch.cat(u, dim=-1)

    def _unpack_u(self, flat):
        nb, d = self.nb, self.d
        alpha = F.softplus(flat[..., :nb])
        omega = flat[..., nb : 2 * nb]
        b = flat[..., 2 * nb : 2 * nb + d]
        c = torch.tanh(flat[..., 2 * nb + d :])
        return alpha, omega, b, c

    def encode_action(self, a: torch.Tensor):
        h = self.enc_a(a)
        nb, d = self.nb, self.d
        alpha = F.softplus(h[..., :nb] - 3.5)         # strictly >= 0 (dissipative!)
        omega = 0.25 * torch.tanh(h[..., nb : 2 * nb])
        b = h[..., 2 * nb : 2 * nb + d]
        c = torch.tanh(h[..., 2 * nb + d :])
        return alpha, omega, b, c

    def _apply_logpolar(self, alpha: torch.Tensor, omega: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        r = torch.exp(-alpha.clamp(0.0, 20.0))        # strictly in (0, 1] -> exact stability at T=2^20!
        ca, sa = r * torch.cos(omega), r * torch.sin(omega)
        zp = z.view(*z.shape[:-1], self.nb, 2)
        zx, zy = zp[..., 0], zp[..., 1]
        return torch.stack([ca * zx - sa * zy, sa * zx + ca * zy], dim=-1).reshape_as(z)

    def rg_fuse(self, uL, uR):
        alL, omL, bL, cL = uL
        alR, omR, bR, cR = uR
        al = (alL + alR).clamp(0.0, 20.0)
        om = omL + omR
        b = self._apply_logpolar(alR, omR, bL) + bR
        out = self.rg_c(torch.cat([cL, cR, bL, bR], dim=-1))
        gate = torch.sigmoid(out[..., : self.dc])
        delta = 0.2 * torch.tanh(out[..., self.dc :])
        c = torch.tanh(gate * cL + (1.0 - gate) * cR + delta)
        return al, om, b, c

    def transition_dist(self, z: torch.Tensor, u):
        al, om, b, c = u
        lin = self._apply_logpolar(al, om, z) + b
        out = self.phi_net(torch.cat([z, c], dim=-1))
        d_mu, log_std = out.chunk(2, dim=-1)
        mu = lin + 2.0 * torch.tanh(0.5 * d_mu)       # bounded nonlinear contact correction!
        std = F.softplus(log_std) + 0.02
        return mu, std

    def sample_next(self, z: torch.Tensor, u, deterministic: bool = False):
        mu, std = self.transition_dist(z, u)
        return mu if deterministic else mu + std * torch.randn_like(std)

    def jump(self, z0: torch.Tensor, a_seq: torch.Tensor):
        K = int(math.log2(a_seq.shape[1]))
        u = self.encode_action(a_seq)
        for _ in range(K):
            u = self.rg_fuse(tuple(x[:, 0::2] for x in u), tuple(x[:, 1::2] for x in u))
        return self.sample_next(z0, tuple(x.squeeze(1) for x in u), deterministic=True)

    def bisect_u(self, z_start: torch.Tensor, z_target: torch.Tensor, u_parent):
        inp = torch.cat([z_start, z_target, self._pack_u(u_parent)], dim=-1)
        fL, fR = self.bisect_net(inp).chunk(2, dim=-1)
        return self._unpack_u(fL), self._unpack_u(fR)

    @torch.no_grad()
    def plan_leftmost_action(self, z0: torch.Tensor, z_goal: torch.Tensor, u_pool, K: int = 6):
        M = u_pool[0].shape[0]
        z_rep = z0.unsqueeze(0).expand(M, -1)
        mu_T, _ = self.transition_dist(z_rep, u_pool)
        dist = (mu_T[:, [0, 2]] - z_goal[[0, 2]]).norm(dim=-1)
        best = dist.argmin()
        u_cur = tuple(x[best : best + 1] for x in u_pool)
        z_cur = z0.unsqueeze(0)
        z_tgt = mu_T[best : best + 1]
        for _ in range(K):
            u_cur, _ = self.bisect_u(z_cur, z_tgt, u_cur)
            z_tgt, _ = self.transition_dist(z_cur, u_cur)
        return self.dec_a(self._pack_u(u_cur)).squeeze(0)


class FlatWorldModel(nn.Module):
    def __init__(self, d: int = 6, d_a: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + d_a, 96), nn.SiLU(),
            nn.Linear(96, 96), nn.SiLU(),
            nn.Linear(96, d),
        )

    def forward(self, z, a):
        return z + self.net(torch.cat([z, a], dim=-1))

    def rollout(self, z0, a_seq):
        z = z0
        for t in range(a_seq.shape[1]):
            z = self.forward(z, a_seq[:, t])
        return z


def gaussian_nll(target, mu, std):
    return (0.5 * ((target - mu) / std) ** 2 + torch.log(std)).mean()


def main():
    print("=" * 94)
    print("ChronoRG v2.1: SCALE-INVARIANT CHAPMAN-KOLMOGOROV SHORTCUT-RG + O(log T) BISECTION")
    print("=" * 94)

    rg = ChronoRGv2(d=6, d_a=2, d_c=16).to(device)
    rg_ema = copy.deepcopy(rg).eval()
    flat = FlatWorldModel(d=6, d_a=2).to(device)
    opt_rg = torch.optim.AdamW(rg.parameters(), lr=3e-3)
    opt_fl = torch.optim.AdamW(flat.parameters(), lr=3e-3)

    t0 = time.time()
    for step in range(450):
        zs, a = rollout_env(B=128, T=16, noise_std=0.005)

        opt_fl.zero_grad()
        l_fl = F.mse_loss(flat(zs[:, :-1].reshape(-1, 6), a.reshape(-1, 2)), zs[:, 1:].reshape(-1, 6))
        l_fl = l_fl + F.mse_loss(flat.rollout(zs[:, 0], a), zs[:, -1])
        l_fl.backward(); opt_fl.step()

        opt_rg.zero_grad()
        u = rg.encode_action(a)
        loss_rg = F.mse_loss(rg.dec_a(rg._pack_u(u)), a)
        mu0, std0 = rg.transition_dist(zs[:, :-1], u)
        loss_rg = loss_rg + 0.2 * gaussian_nll(zs[:, 1:], mu0, std0) + 2.0 * F.mse_loss(mu0, zs[:, 1:])

        # Dyadic RG scales k=0..3 (T=2,4,8,16) + Chapman-Kolmogorov EMA + Bisection
        for k in range(4):
            uL = tuple(x[:, 0::2] for x in u)
            uR = tuple(x[:, 1::2] for x in u)
            u_next = rg.rg_fuse(uL, uR)
            z_in = zs[:, 0 : -1 : 2 ** (k + 1)]
            z_gt = zs[:, 2 ** (k + 1) :: 2 ** (k + 1)]

            mu_p, std_p = rg.transition_dist(z_in, u_next)
            loss_rg = loss_rg + 0.2 * gaussian_nll(z_gt, mu_p, std_p) + 2.0 * F.mse_loss(mu_p, z_gt)

            with torch.no_grad():
                z_mid = rg_ema.sample_next(z_in, tuple(x.detach() for x in uL), deterministic=False)
                z_ck = rg_ema.sample_next(z_mid, tuple(x.detach() for x in uR), deterministic=True)
            loss_rg = loss_rg + 0.5 * F.mse_loss(mu_p, z_ck)

            pL, pR = rg.bisect_u(z_in, z_gt, tuple(x.detach() for x in u_next))
            loss_rg = loss_rg + 0.5 * (
                F.mse_loss(rg._pack_u(pL), rg._pack_u(uL).detach())
                + F.mse_loss(rg._pack_u(pR), rg._pack_u(uR).detach())
            )
            u = u_next

        # Self-consistent EMA bootstrap k=4..7 (T=32..256, ZERO ground truth!)
        u_boot = tuple(x.squeeze(1) for x in u)
        z_boot = zs[:, 0]
        for k in range(4, 7):
            perm = torch.randperm(u_boot[0].shape[0], device=device)
            uL, uR = u_boot, tuple(x[perm] for x in u_boot)
            u_next = rg.rg_fuse(uL, uR)
            with torch.no_grad():
                z_mid = rg_ema.sample_next(z_boot, tuple(x.detach() for x in uL), deterministic=True)
                z_ck = rg_ema.sample_next(z_mid, tuple(x.detach() for x in uR), deterministic=True)
            mu_b, std_b = rg.transition_dist(z_boot, u_next)
            loss_rg = loss_rg + 0.5 * F.mse_loss(mu_b, z_ck) + 0.05 * gaussian_nll(z_ck, mu_b, std_b)
            pL, pR = rg.bisect_u(z_boot, z_ck, tuple(x.detach() for x in u_next))
            loss_rg = loss_rg + 0.3 * (
                F.mse_loss(rg._pack_u(pL), rg._pack_u(uL).detach())
                + F.mse_loss(rg._pack_u(pR), rg._pack_u(uR).detach())
            )
            u_boot = u_next

        loss_rg.backward()
        torch.nn.utils.clip_grad_norm_(rg.parameters(), 2.0)
        opt_rg.step()

        with torch.no_grad():
            for p, p_ema in zip(rg.parameters(), rg_ema.parameters()):
                p_ema.data.mul_(0.97).add_(p.data, alpha=0.03)

    print(f"Training done in {time.time() - t0:.1f}s (Trained ONLY on T=16!)\n")

    rg.eval(); flat.eval()
    print("--- EXP A: Zero-Shot 4x (T=64), 16x (T=256), and 64x (T=1024) Horizon Extrapolation ---")
    with torch.no_grad():
        for T_test in (64, 256, 1024):
            K = int(math.log2(T_test))
            zs_te, a_te = rollout_env(B=256, T=T_test, noise_std=0.005)
            t0 = time.perf_counter(); pred_fl = flat.rollout(zs_te[:, 0], a_te); t_fl = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter(); pred_rg = rg.jump(zs_te[:, 0], a_te);      t_rg = (time.perf_counter() - t0) * 1e3
            mse_fl = F.mse_loss(pred_fl[:, :4], zs_te[:, -1, :4]).item()
            mse_rg = F.mse_loss(pred_rg[:, :4], zs_te[:, -1, :4]).item()
            print(
                f"T={T_test:4d} ({T_test//16:2d}x train) | "
                f"Flat ({T_test:4d} steps): MSE={mse_fl:9.4f}, {t_fl:6.1f}ms | "
                f"ChronoRG v2.1 ({K:2d} steps): MSE={mse_rg:7.4f}, {t_rg:5.1f}ms"
            )

    print("\n--- EXP B: Zero-Shot O(log T) Receding-Horizon Bisection Planning (T=64 in 6 passes) ---")
    with torch.no_grad():
        _, a_pool = rollout_env(B=512, T=64, noise_std=0.0)
        u_pool = rg.encode_action(a_pool)
        for _ in range(6):
            u_pool = rg.rg_fuse(tuple(x[:, 0::2] for x in u_pool), tuple(x[:, 1::2] for x in u_pool))
        u_pool = tuple(x.squeeze(1) for x in u_pool)

        zs_g, _ = rollout_env(B=24, T=64, noise_std=0.0)
        errs_rand, errs_rg = [], []
        for i in range(24):
            z_start, z_goal = zs_g[i, 0], zs_g[i, -1]
            z_r = z_start.clone().unsqueeze(0)
            for _ in range(64):
                z_r = step_env(z_r, 0.7 * torch.randn(1, 2, device=device), noise_std=0.0)
            errs_rand.append((z_r[0, [0, 2]] - z_goal[[0, 2]]).norm().item())

            z_c = z_start.clone()
            for t in range(64):
                if t % 4 == 0:
                    a_cmd = rg.plan_leftmost_action(z_c, z_goal, u_pool, K=6).clamp(-2.0, 2.0)
                z_c = step_env(z_c.unsqueeze(0), a_cmd.unsqueeze(0), noise_std=0.0).squeeze(0)
            errs_rg.append((z_c[[0, 2]] - z_goal[[0, 2]]).norm().item())

        print(f"True-Sim Goal Dist (T=64, 24 trials) | Random: {sum(errs_rand)/len(errs_rand):.3f} | ChronoRG v2.1 O(log T) Planner: {sum(errs_rg)/len(errs_rg):.3f}")


if __name__ == "__main__":
    main()
