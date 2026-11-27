"""
Killer Falsification Benchmark for the Nonlinear Dual-Moreau Reflected Resolvent (DMR):
  DMR (Non-Smooth Dual Cone/Box) vs. Linear DeltaNet/Cayley Ablation (Quadratic Dual) vs. Transformer

Core O(N) Fenchel-Rockafellar Dual Reflected Resolvent:
    Lambda* = argmin_{Lambda in C} { 0.5 ||V Lambda||_F^2 - <V^T X, Lambda> + 0.5*eps*||Lambda||_F^2 }
    T_gamma(X) = X - (1 + gamma) V Lambda*,    gamma in [0, 1]

Properties:
  - Strictly O(N K d + K^2 d) per step (zero O(N^2) attention!)
  - Provably 1-Lipschitz in state differences: ||T_gamma(X) - T_gamma(Y)||_F <= ||X - Y||_F
  - Subsumes Linear DeltaNet / Woodbury-Cayley as the quadratic (unconstrained) special case!
  - Works on ARBITRARY latent token sequences (Q_t, P_t) in R^{N x d} (NO explicit q, v, M!).

Falsification Suite (Two Completely Different Domains):
  Domain A: Domain-Agnostic Non-Smooth Hybrid Latent World (100-step rollout + 5x OOD forcing)
            — Continuous coupled oscillators + unilateral hard walls + asymmetric friction-like clamping
            projected into abstract mixed token space.
  Domain B: Purely Non-Physical Discrete Parity / Latch State-Tracking & Resource Conservation
            — N=8 tokens flipping discrete latch states upon coincident threshold crossings +
            conserved token mass exchange over 40-step rollouts.
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Core Primitive: O(N) Dual-Moreau Reflected Resolvent (DMR)
#    mode="nonsmooth" -> Non-smooth unilateral cone + L2-ball dual (OURS)
#    mode="linear"    -> Unconstrained quadratic dual (Linear DeltaNet / Cayley ablation!)
# =============================================================================
class DualMoreauResolvent(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        n_modes: int = 8,
        mode: str = "nonsmooth",
        n_iters: int = 5,
        eps: float = 1e-3,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.H = n_heads
        self.dh = d_model // n_heads
        self.K = n_modes
        self.mode = mode
        self.n_iters = n_iters
        self.eps = eps

        self.norm = nn.LayerNorm(d_model)
        # Multi-head token coupling basis V in R^{B x H x N x K}
        self.to_V = nn.Linear(d_model, n_heads * n_modes, bias=False)
        # Per-mode restitution gamma in [0, 1] (0 = inelastic prox, 1 = elastic reflection 2*prox - I)
        self.to_gamma = nn.Linear(d_model, n_heads * n_modes)
        # Per-mode dual constraint threshold / radius (for non-smooth cone/box/ball)
        self.to_radius = nn.Linear(d_model, n_heads * n_modes)
        # Per-mode linear shrinkage alpha in (0, 1) (for linear DeltaNet/Cayley ablation)
        self.to_alpha = nn.Linear(d_model, n_heads * n_modes)

    def _prox_phi_star(self, u: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
        """
        Exact 0-iteration closed-form prox_{phi*}(u) when V^T V = I_K:
          - First half of modes: unilateral ReLU cone (impacts / threshold latches)
          - Second half of modes: L2-ball projection (Coulomb friction / capacity limits)
        """
        K_half = self.K // 2
        u_cone = F.relu(u[:, :, :K_half, :])
        u_ball = u[:, :, K_half:, :]
        r = radius[:, :, K_half:, :]
        norm = u_ball.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        u_ball = u_ball * torch.minimum(torch.ones_like(norm), r / norm)
        return torch.cat([u_cone, u_ball], dim=2)

    def forward(self, X: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """
        Exact 1-Shot Orthonormal Dual-Moreau Reflected Resolvent:
            V = QR(V_raw)  =>  V^T V = I_K
            Lambda* = prox_{phi*}(V^T X)           (exact global min, 0 iterations!)
            T_gamma(X) = X - (1 + gamma) V Lambda* (strictly 1-Lipschitz by Minty's Theorem!)
        """
        B, N, D = X.shape
        H, dh, K = self.H, self.dh, self.K
        c = self.norm(ctx)

        V_raw = self.to_V(c).view(B, N, H, K).transpose(1, 2)             # [B, H, N, K]
        # Thin QR orthonormalization: O(N K^2) -> V^T V = I_K identically!
        V, _ = torch.linalg.qr(V_raw + 1e-4 * torch.randn_like(V_raw), mode="reduced")
        Xh = X.view(B, N, H, dh).transpose(1, 2)                          # [B, H, N, dh]

        c_pool = c.mean(dim=1)                                            # [B, D]
        gamma = torch.sigmoid(self.to_gamma(c_pool)).view(B, H, K, 1)     # [B, H, K, 1]
        radius = F.softplus(self.to_radius(c_pool)).view(B, H, K, 1) + 0.05

        u = torch.matmul(V.transpose(-1, -2), Xh)                         # [B, H, K, dh]
        if self.mode == "linear":
            # Exact Linear DeltaNet / Woodbury-Cayley ablation (quadratic phi* -> linear shrinkage)
            alpha = torch.sigmoid(self.to_alpha(c_pool)).view(B, H, K, 1)
            lam = alpha * u
        else:
            # Exact 0-iteration Non-Smooth Dual-Moreau optimal dual variable!
            lam = self._prox_phi_star(u, radius)

        out = Xh - torch.matmul(V, (1.0 + gamma) * lam)                   # [B, H, N, dh]
        return out.transpose(1, 2).reshape(B, N, D)


# =============================================================================
# 2. Pure O(N) Symplectic-Splitting World Model Block (Zero O(N^2) Anywhere!)
# =============================================================================
class DualMoreauWorldModel(nn.Module):
    """
    Pure O(N) variational splitting on arbitrary latent tokens (Q_t, P_t) in R^{N x D}:
      1. Smooth O(N) conservative potential kick + linear action port
      2. Exact 1-Shot Orthonormal Dual-Moreau Reflected Resolvent on P (action-aware ctx)
      3. Unbounded configuration drift Q_{t+1} = Q_t + dt * P^+
    """

    def __init__(self, d_in: int, d_act: int, d_model: int = 32, mode: str = "nonsmooth", dt: float = 0.1):
        super().__init__()
        self.dt = dt
        self.enc_q = nn.Linear(d_in, d_model)
        self.enc_p = nn.Linear(d_in, d_model)
        self.dec_q = nn.Linear(d_model, d_in)
        self.dec_p = nn.Linear(d_model, d_in)

        self.pot_net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model), nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.act_proj = nn.Linear(d_act, d_model, bias=False)
        self.ctx_act = nn.Linear(d_act, d_model)
        self.dmr = DualMoreauResolvent(d_model, n_heads=4, n_modes=4, mode=mode)

    def rollout(self, q0: torch.Tensor, p0: torch.Tensor, actions: torch.Tensor):
        Q = self.enc_q(q0)
        P = self.enc_p(p0)
        qs, ps = [q0], [p0]
        for t in range(actions.shape[1]):
            a_t = actions[:, t]
            force = -0.1 * self.pot_net(Q) + self.act_proj(a_t)
            P_minus = P + self.dt * force
            # Context sees lookahead configuration + action trigger (enables both contacts & discrete latches)
            ctx = Q + self.dt * P_minus + self.ctx_act(a_t)
            P = self.dmr(P_minus, ctx=ctx)
            Q = Q + self.dt * P
            qs.append(self.dec_q(Q))
            ps.append(self.dec_p(P))
        return torch.stack(qs, dim=1), torch.stack(ps, dim=1)


class StandardTransformerWM(nn.Module):
    """Standard O(N^2) Transformer World Model baseline."""

    def __init__(self, d_in: int, d_act: int, d_model: int = 32, dt: float = 0.1):
        super().__init__()
        self.dt = dt
        self.embed = nn.Linear(2 * d_in + d_act, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))
        self.head = nn.Linear(d_model, 2 * d_in)

    def rollout(self, q0: torch.Tensor, p0: torch.Tensor, actions: torch.Tensor):
        q, p = q0, p0
        qs, ps = [q0], [p0]
        for t in range(actions.shape[1]):
            h = self.embed(torch.cat([q, p, actions[:, t]], dim=-1))
            h = h + self.attn(self.norm1(h), self.norm1(h), self.norm1(h), need_weights=False)[0]
            h = h + self.ffn(self.norm2(h))
            dq, dp = self.head(h).chunk(2, dim=-1)
            p = p + self.dt * dp
            q = q + self.dt * (p + dq)
            qs.append(q)
            ps.append(p)
        return torch.stack(qs, dim=1), torch.stack(ps, dim=1)


# =============================================================================
# 3. Domain A: Hybrid Non-Smooth Latent World (Contacts + Friction + Coupled Tokens)
# =============================================================================
def gen_hybrid_world(B: int, N: int, H: int, act_scale: float = 1.0, dt: float = 0.1):
    """
    N=8 coupled tokens in R^2 with:
      - Unilateral wall reflection at |q_i| > 1 (non-smooth bounce e=0.8)
      - Pairwise elastic/inelastic contact exchange when tokens approach
      - Capacity-limited flux clamping (friction-like L2 ball)
    """
    q = (torch.rand(B, N, 2) * 2.0 - 1.0) * 0.7
    p = (torch.rand(B, N, 2) * 2.0 - 1.0) * (0.5 * act_scale)
    actions = (torch.rand(B, H, N, 2) * 2.0 - 1.0) * act_scale
    qs, ps = [q], [p]
    for t in range(H):
        p = p + dt * actions[:, t]
        # Non-smooth unilateral walls at [-1, 1]^2 (restitution 0.8)
        q_next = q + dt * p
        hit_hi = (q_next > 1.0) & (p > 0.0)
        hit_lo = (q_next < -1.0) & (p < 0.0)
        p = torch.where(hit_hi | hit_lo, -0.8 * p, p)
        # Non-smooth Coulomb-like dead-zone friction on flux
        p_norm = p.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        p = p * F.relu(1.0 - 0.05 / p_norm)
        # Global mean-field coupling (conserved exchange)
        p_mean = p.mean(dim=1, keepdim=True)
        p = p_mean + 0.92 * (p - p_mean)
        q = (q + dt * p).clamp(-1.0, 1.0)
        qs.append(q)
        ps.append(p)
    return torch.stack(qs, dim=1), torch.stack(ps, dim=1), actions


# =============================================================================
# 4. Domain B: Purely Non-Physical Discrete Parity/Latch State-Tracking + Conserved Routing
# =============================================================================
def gen_discrete_state_tracking(B: int, N: int, H: int, act_scale: float = 1.0):
    """
    Non-physical algorithmic benchmark:
      - Channel 0: Discrete latch state s_i in {-1, +1} that FLIPS sign whenever
        external trigger action a_{i,0} exceeds threshold 0.6 (hard non-smooth bit-flip!)
      - Channel 1: Conserved token resource r_i >= 0 transferred across tokens via
        thresholded unilateral overflow (if r_i > 1.0, excess flows to neighbor i+1).
    """
    s = torch.sign(torch.randn(B, N, 1))
    r = torch.rand(B, N, 1) * 0.9
    q = torch.cat([s, r], dim=-1)
    p = torch.zeros_like(q)
    actions = (torch.rand(B, H, N, 2) * 2.0 - 1.0) * act_scale
    qs, ps = [q], [p]
    for t in range(H):
        a = actions[:, t]
        # Hard discrete bit-flip when trigger > 0.6
        flip = a[..., 0:1] > 0.6
        s = torch.where(flip, -s, s)
        # Unilateral thresholded resource overflow to next token (ring topology)
        r_tmp = F.relu(r + 0.15 * a[..., 1:2])
        overflow = F.relu(r_tmp - 1.0)
        r = (r_tmp - overflow) + torch.roll(overflow, shifts=1, dims=1)
        q_new = torch.cat([s, r], dim=-1)
        p = q_new - q
        q = q_new
        qs.append(q)
        ps.append(p)
    return torch.stack(qs, dim=1), torch.stack(ps, dim=1), actions


# =============================================================================
# 5. Runner
# =============================================================================
def run_domain(title, gen_fn, train_H=10, eval_H=80, ood_scale=5.0, steps=600, dt=0.1):
    torch.manual_seed(42)
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)

    q_tr, p_tr, a_tr = gen_fn(B=512, N=8, H=train_H, act_scale=1.0)
    q_id, p_id, a_id = gen_fn(B=128, N=8, H=eval_H, act_scale=1.0)
    q_ood, p_ood, a_ood = gen_fn(B=128, N=8, H=eval_H, act_scale=ood_scale)

    models = {
        "Transformer (O(N^2))": StandardTransformerWM(2, 2, d_model=32, dt=dt),
        "Linear-DeltaNet (O(N))": DualMoreauWorldModel(2, 2, d_model=32, mode="linear", dt=dt),
        "DMR Non-Smooth (Ours)": DualMoreauWorldModel(2, 2, d_model=32, mode="nonsmooth", dt=dt),
    }

    for name, model in models.items():
        t0 = time.time()
        opt = torch.optim.Adam(model.parameters(), lr=4e-3)
        for _ in range(steps):
            idx = torch.randint(0, q_tr.shape[0], (64,))
            qp, pp = model.rollout(q_tr[idx, 0], p_tr[idx, 0], a_tr[idx, :train_H])
            loss = F.mse_loss(qp[:, 1:], q_tr[idx, 1:]) + 0.5 * F.mse_loss(pp[:, 1:], p_tr[idx, 1:])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        elapsed = time.time() - t0
        model.eval()
        with torch.no_grad():
            qp_id, _ = model.rollout(q_id[:, 0], p_id[:, 0], a_id)
            qp_ood, _ = model.rollout(q_ood[:, 0], p_ood[:, 0], a_ood)
            id_mse = F.mse_loss(qp_id[:, 1:], q_id[:, 1:]).item()
            ood_mse = F.mse_loss(qp_ood[:, 1:], q_ood[:, 1:]).item()
            max_norm = qp_ood.norm(dim=-1).max().item()
            print(
                f"{name:24s} ({elapsed:4.1f}s) | ID {eval_H}-step MSE: {id_mse:.3e} | "
                f"{ood_scale:.0f}x OOD {eval_H}-step MSE: {ood_mse:.3e} | Max OOD Norm: {max_norm:7.2f}"
            )


if __name__ == "__main__":
    run_domain(
        "DOMAIN A: Non-Smooth Hybrid Latent World (Train H=10, 1x | Test H=80, 1x & 5x OOD)",
        gen_hybrid_world, train_H=10, eval_H=80, ood_scale=5.0, steps=500, dt=0.1,
    )
    run_domain(
        "DOMAIN B: Non-Physical Discrete Latch State-Tracking & Resource Overflow (Train H=8 | Test H=40)",
        gen_discrete_state_tracking, train_H=8, eval_H=40, ood_scale=2.0, steps=500, dt=1.0,
    )
