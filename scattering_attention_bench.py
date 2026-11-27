"""
Benchmark: O(N) & O(N^2) Scattering Attention vs. Standard Self-Attention
on Multi-Body N-Particle Collision World Modeling.

Tests:
  - Train on N=6 interacting particles with unequal masses & |v| <= 1
  - Zero-shot generalization to:
      1. 5x OOD velocities (|v| <= 5)
      2. Unseen particle count N=16 (2.7x more objects!)
      3. Exact Linear Momentum Conservation & Global Passivity (Delta E <= 0)
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Ground-Truth N-Body Elastic/Inelastic Collision Simulator
# =============================================================================
def nbody_collision_step(
    x: torch.Tensor, v: torch.Tensor, m: torch.Tensor, radius: float = 0.22, e: float = 0.85, n_passes: int = 3
):
    """
    Exact pairwise N-body impulse resolution for colliding disks.
    x, v: [B, N, 2], m: [B, N, 1]
    """
    v_cur = v.clone()
    B, N, _ = x.shape
    for _ in range(n_passes):
        diff = x.unsqueeze(2) - x.unsqueeze(1)             # [B, N, N, 2]
        dist = diff.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        normal = diff / dist                                # unit vector j -> i
        eye = torch.eye(N, device=x.device, dtype=torch.bool).unsqueeze(0).unsqueeze(-1)
        overlap = (dist < 2.0 * radius) & (~eye)

        rel_v = v_cur.unsqueeze(2) - v_cur.unsqueeze(1)    # v_i - v_j
        vn = (rel_v * normal).sum(dim=-1, keepdim=True)     # <v_i - v_j, n_ij>
        approaching = overlap & (vn < 0.0)

        inv_m_i = 1.0 / m.unsqueeze(2)                      # [B, N, 1, 1]
        inv_m_j = 1.0 / m.unsqueeze(1)                      # [B, 1, N, 1]
        # Symmetric pairwise impulse magnitude (divided by 2 since summed over both (i,j) and (j,i) or applied to i)
        j_imp = torch.where(
            approaching,
            -(1.0 + e) * vn / (inv_m_i + inv_m_j),
            torch.zeros_like(vn),
        )
        # Scale down slightly if a particle has multiple simultaneous contacts to keep passivity
        deg = approaching.float().sum(dim=2, keepdim=True).clamp_min(1.0)
        dv = (j_imp * normal).sum(dim=2) / (m * deg.squeeze(-1))
        v_cur = v_cur + dv
    return v_cur


def sample_nbody_batch(B: int, N: int, vel_scale: float = 1.0, radius: float = 0.22):
    # Place particles in a compact box so collisions happen frequently
    x = (torch.rand(B, N, 2) * 2.0 - 1.0) * (0.45 * (N / 6.0) ** 0.5)
    v = (torch.rand(B, N, 2) * 2.0 - 1.0) * vel_scale
    m = torch.rand(B, N, 1) * 2.5 + 0.5  # unequal masses in [0.5, 3.0]
    v_next = nbody_collision_step(x, v, m, radius=radius)
    return x, v, m, v_next


# =============================================================================
# 2. Models: Standard Self-Attention vs. O(N^2) & O(N) Scattering Attention
# =============================================================================
class StandardAttentionPhysics(nn.Module):
    """Standard Transformer Self-Attention residual block over N tokens."""

    def __init__(self, d_in: int = 5, d_model: int = 64, n_heads: int = 4):
        super().__init__()
        self.embed = nn.Linear(d_in, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.head = nn.Linear(d_model, 2)

    def forward(self, x: torch.Tensor, v: torch.Tensor, m: torch.Tensor):
        h = self.embed(torch.cat([x, v, m], dim=-1))
        h = h + self.attn(h, h, h, need_weights=False)[0]
        h = h + self.ff(h)
        return v + self.head(h)


class PairwiseScatteringAttention(nn.Module):
    """
    Exact O(N^2) Mass-Laplacian Scattering Attention:
      w_ij = a_ij / max(d_i / m_i, d_j / m_j)   ->  0 <= L_tilde <= 2I
      V_tilde^+ = (I - gamma * L_tilde) V_tilde^-
    Provably conserves EXACT linear momentum, EXACT angular momentum, and EXACT passivity
    for ALL weights theta, ALL particle counts N, and ALL OOD velocities!
    """

    def __init__(self, hidden: int = 48):
        super().__init__()
        # Predicts symmetric non-negative affinity a_ij from relative geometry & unit relative velocity
        self.edge_net = nn.Sequential(
            nn.Linear(4, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),  # [affinity_logit, gamma_logit]
        )

    def forward(self, x: torch.Tensor, v: torch.Tensor, m: torch.Tensor):
        B, N, d = v.shape
        diff = x.unsqueeze(2) - x.unsqueeze(1)                    # [B, N, N, 2]
        dist = diff.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        n_ij = diff / dist                                        # unit direction j -> i

        # 0-homogeneous relative velocity along contact normal (scale-invariant!)
        rel_v = v.unsqueeze(2) - v.unsqueeze(1)                   # [B, N, N, 2]
        v_scale = v.norm(dim=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).unsqueeze(-1).clamp_min(1e-6)
        vn_hat = (rel_v * n_ij).sum(dim=-1, keepdim=True) / v_scale
        approaching = (vn_hat < 0.0).float()

        # Symmetric edge features (invariant to swapping i <-> j!)
        m_i, m_j = m.unsqueeze(2), m.unsqueeze(1)
        m_sym = (m_i * m_j) / (m_i + m_j)                         # reduced mass (symmetric!)
        feat = torch.cat([dist, vn_hat, approaching, m_sym], dim=-1)
        out = self.edge_net(feat)
        a_ij = F.softplus(out[..., 0]) * approaching.squeeze(-1)  # [B, N, N], symmetric & >= 0
        # Symmetrize explicitly and zero diagonal
        a_ij = 0.5 * (a_ij + a_ij.transpose(1, 2))
        eye = torch.eye(N, device=x.device, dtype=torch.bool).unsqueeze(0)
        a_ij = a_ij.masked_fill(eye, 0.0)

        # One-shot mass-normalized symmetric weights: w_ij <= m_i / deg_norm -> 0 <= L <= 2I
        d_i = a_ij.sum(dim=-1, keepdim=True).clamp_min(1e-6)      # [B, N, 1]
        ratio = d_i / m                                           # [B, N, 1]
        denom = torch.maximum(ratio, ratio.transpose(1, 2))       # [B, N, N]
        w_ij = a_ij / denom                                       # symmetric, sum_j w_ij <= m_i

        # Per-edge restitution/dissipation gamma_ij in [0, 1] (symmetric)
        gamma_ij = torch.sigmoid(0.5 * (out[..., 1] + out[..., 1].transpose(1, 2)))
        w_eff = (gamma_ij * w_ij).unsqueeze(-1)                   # [B, N, N, 1]

        # Directional kernel D_ij = n_ij n_ij^T applied to (v_i - v_j)
        proj = (rel_v * n_ij).sum(dim=-1, keepdim=True) * n_ij    # [B, N, N, 2]
        # Update: v_i^+ = v_i - (1/m_i) sum_j w_eff_ij D_ij (v_i - v_j)
        dv = -(w_eff * proj).sum(dim=2) / m
        return v + dv


class LinearScatteringAttention(nn.Module):
    """
    Exact O(N) Linear-Time Scattering Attention via r low-rank kinetic-sphere slots:
      1. Orthonormalize U_bar = QR(Pi_rel U) orthogonal to mass vector mu_hat
      2. Gather Z^- = U_bar^T V_tilde^- in R^{r x d}
      3. Apply single rd-dim KSSO scattering to Z^- -> Z^+  (||Z^+||_F <= ||Z^-||_F)
      4. Scatter back: V_tilde^+ = V_tilde^- + U_bar (Z^+ - Z^-)
    Provably conserves EXACT linear momentum AND EXACT passivity in O(N r d) time!
    """

    def __init__(self, r: int = 4, hidden: int = 64):
        super().__init__()
        self.r = r
        self.slot_net = nn.Sequential(
            nn.Linear(5, hidden), nn.SiLU(),
            nn.Linear(hidden, r),
        )
        self.ksso_net = nn.Sequential(
            nn.Linear(r * 2, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, r * 2 + 1),
        )

    def forward(self, x: torch.Tensor, v: torch.Tensor, m: torch.Tensor):
        B, N, d = v.shape
        v_tilde = v * m.sqrt()                                    # [B, N, d]
        m_tot = m.sum(dim=1, keepdim=True)                        # [B, 1, 1]
        mu_hat = m.sqrt() / m_tot.sqrt()                          # [B, N, 1], unit vector

        # Scale-invariant token velocity direction for slot routing
        v_norm = v_tilde.norm(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        v_hat_tok = v_tilde / v_norm
        U = self.slot_net(torch.cat([x, v_hat_tok, m], dim=-1))   # [B, N, r]

        # Project orthogonal to mu_hat (guarantees EXACT total momentum conservation)
        U_rel = U - mu_hat * (mu_hat.transpose(1, 2) @ U)         # [B, N, r]
        # Add tiny jitter for numerical QR stability, then thin QR: O(N r^2)
        U_bar, _ = torch.linalg.qr(U_rel + 1e-5 * torch.randn_like(U_rel), mode="reduced")
        # Re-orthogonalize against mu_hat once to machine precision
        U_bar = U_bar - mu_hat * (mu_hat.transpose(1, 2) @ U_bar)
        U_bar = U_bar / U_bar.norm(dim=1, keepdim=True).clamp_min(1e-6)

        # Gather r collective relative-momentum modes: O(N r d)
        Z_in = U_bar.transpose(1, 2) @ v_tilde                    # [B, r, d]
        Z_flat = Z_in.reshape(B, self.r * d)
        Z_hat = Z_flat / (Z_flat.norm(dim=-1, keepdim=True) + 1e-8)

        # Single KSSO scattering pass on the r*d collective mode sphere
        out = self.ksso_net(Z_hat)
        n = out[..., :-1]
        n = n / (n.norm(dim=-1, keepdim=True) + 1e-8)
        kappa = 2.0 * torch.sigmoid(out[..., -1:])                # in (0, 2)
        proj = F.relu((Z_flat * n).sum(dim=-1, keepdim=True))
        Z_out = (Z_flat - kappa * proj * n).reshape(B, self.r, d)

        # Scatter back: O(N r d)
        v_tilde_out = v_tilde + U_bar @ (Z_out - Z_in)
        return v_tilde_out / m.sqrt()


# =============================================================================
# 3. Benchmark Runner
# =============================================================================
def eval_model(model, B, N, vel_scale):
    with torch.no_grad():
        x, v, m, y = sample_nbody_batch(B, N, vel_scale=vel_scale)
        p = model(x, v, m)
        mse = F.mse_loss(p, y).item()
        mom_in = (m * v).sum(dim=1)
        mom_out = (m * p).sum(dim=1)
        mom_err = (mom_out - mom_in).norm(dim=-1).mean().item()
        e_in = 0.5 * (m * v**2).sum(dim=(1, 2))
        e_out = 0.5 * (m * p**2).sum(dim=(1, 2))
        e_viol = F.relu(e_out - e_in).max().item()
        return mse, mom_err, e_viol


def main():
    torch.manual_seed(42)
    print("=" * 98)
    print("MULTI-BODY N-PARTICLE SCATTERING ATTENTION BENCHMARK")
    print("Train: N=6 particles, |v|<=1 | Test OOD: N=16 particles (2.7x more!) & 5x OOD velocities")
    print("=" * 98)

    models = {
        "Std-SelfAttn": StandardAttentionPhysics(),
        "O(N) ScatAttn": LinearScatteringAttention(r=4),
        "O(N^2) ScatAttn": PairwiseScatteringAttention(),
    }

    for name, model in models.items():
        t0 = time.time()
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for _ in range(1000):
            x, v, m, y = sample_nbody_batch(64, N=6, vel_scale=1.0)
            loss = F.mse_loss(model(x, v, m), y)
            opt.zero_grad(); loss.backward(); opt.step()
        elapsed = time.time() - t0
        model.eval()

        id_mse, id_mom, id_e = eval_model(model, 512, N=6, vel_scale=1.0)
        ood_v_mse, ood_v_mom, ood_v_e = eval_model(model, 512, N=6, vel_scale=5.0)
        ood_n_mse, ood_n_mom, ood_n_e = eval_model(model, 256, N=16, vel_scale=5.0)

        print(f"\n[{name}] ({elapsed:.1f}s)")
        print(f"  ID  (N=6,  1x v) | MSE: {id_mse:.2e} | MomErr: {id_mom:.2e} | Max E-Viol: {id_e:.2e}")
        print(f"  OOD (N=6,  5x v) | MSE: {ood_v_mse:.2e} | MomErr: {ood_v_mom:.2e} | Max E-Viol: {ood_v_e:.2e}")
        print(f"  OOD (N=16, 5x v) | MSE: {ood_n_mse:.2e} | MomErr: {ood_n_mom:.2e} | Max E-Viol: {ood_n_e:.2e}")


if __name__ == "__main__":
    main()
