"""
Empirical Benchmark Suite for Kinetic-Sphere Scattering Operator (KSSO).

Runs 3 progressive non-smooth physics OOD benchmarks:
  1. 2D Non-Associative Coulomb Stick-Slip (Train: |v| <= 1, Test: 10x & 100x OOD forces)
  2. 2-Body Elastic Collision (Train: m=(1,1), Test: 5x unseen mass ratio m=(5,1) + 5x OOD vel)
  3. 50-Step Multi-Contact World Model Rollout (2D Box-in-Room: Walls + Floor + Corner + Gravity
     + Coulomb Friction + Bounce; Train: |a| <= 2, Test: 5x OOD actions |a| <= 10)
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from ksso import KSSOLayer, KSSOWorldModel, BaselineWorldModel, CoercivePolyakKSSOWorldModel


# =============================================================================
# Experiment 1: 2D Non-Associative Coulomb Stick-Slip
# =============================================================================
def coulomb_step(v_free: torch.Tensor, mu: float = 0.4) -> torch.Tensor:
    vx, vy = v_free[:, 0], v_free[:, 1]
    in_contact = vy < 0.0
    vn_imp = torch.where(in_contact, -vy, torch.zeros_like(vy))
    vx_post = torch.where(
        in_contact,
        torch.sign(vx) * F.relu(vx.abs() - mu * vn_imp),
        vx,
    )
    vy_post = torch.where(in_contact, torch.zeros_like(vy), vy)
    return torch.stack([vx_post, vy_post], dim=-1)


# =============================================================================
# Experiment 2: 2-Body Elastic Collision (Mass-Ratio & Velocity OOD)
# =============================================================================
def collision_2body_step(v_free: torch.Tensor, m: torch.Tensor, e: float = 0.8) -> torch.Tensor:
    v1, v2 = v_free[:, 0], v_free[:, 1]
    m1, m2 = m[:, 0], m[:, 1]
    closing = F.relu(v1 - v2)
    j = (1.0 + e) * closing / (1.0 / m1 + 1.0 / m2)
    return torch.stack([v1 - j / m1, v2 + j / m2], dim=-1)


class SingleStepBaseline(nn.Module):
    def __init__(self, dim: int, hidden: int = 64, residual: bool = False):
        super().__init__()
        self.residual = residual
        self.net = nn.Sequential(
            nn.Linear(dim * 2, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, v_free, M_diag=None):
        if M_diag is None:
            M_diag = torch.ones_like(v_free)
        out = self.net(torch.cat([v_free, M_diag], dim=-1))
        return (v_free + out if self.residual else out), None


def run_exp1_and_2():
    torch.manual_seed(42)

    # --- Experiment 1 ---
    print("=" * 82)
    print("EXP 1: 2D Non-Associative Coulomb Stick-Slip (Train: [-1, 1], Test: 10x & 100x OOD)")
    print("=" * 82)
    models = {
        "MLP": SingleStepBaseline(2, residual=False),
        "ResMLP": SingleStepBaseline(2, residual=True),
        "KSSO (Ours)": KSSOLayer(2),
    }
    for name, model in models.items():
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for _ in range(1500):
            v = torch.rand(256, 2) * 2.0 - 1.0
            y = coulomb_step(v)
            pred, _ = model(v)
            loss = F.mse_loss(pred, y)
            opt.zero_grad(); loss.backward(); opt.step()

        with torch.no_grad():
            def eval_scale(scale):
                v = (torch.rand(2048, 2) * 2.0 - 1.0) * scale
                y = coulomb_step(v)
                p, _ = model(v)
                mse = F.mse_loss(p, y).item()
                e_viol = F.relu(0.5 * (p**2).sum(-1) - 0.5 * (v**2).sum(-1)).max().item()
                return mse, e_viol

            m1, e1 = eval_scale(1.0)
            m10, e10 = eval_scale(10.0)
            m100, e100 = eval_scale(100.0)
            print(
                f"{name:12s} | ID MSE: {m1:.2e} | 10x OOD: {m10:.2e} | 100x OOD: {m100:.2e} | Max E-Viol(100x): {e100:.2e}"
            )

    # --- Experiment 2 ---
    print("\n" + "=" * 82)
    print("EXP 2: 2-Body Collision (Train: m=(1,1), |v|<=1; Test: m=(5,1) + 5x OOD Velocity)")
    print("=" * 82)
    models2 = {
        "MLP": SingleStepBaseline(2, residual=False),
        "ResMLP": SingleStepBaseline(2, residual=True),
        "KSSO (Ours)": KSSOLayer(2),
    }
    for name, model in models2.items():
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for _ in range(1500):
            v = torch.rand(256, 2) * 2.0 - 1.0
            m = torch.ones(256, 2)
            y = collision_2body_step(v, m)
            pred, _ = model(v, M_diag=m)
            loss = F.mse_loss(pred, y)
            opt.zero_grad(); loss.backward(); opt.step()

        with torch.no_grad():
            v_id = torch.rand(2048, 2) * 2.0 - 1.0
            m_id = torch.ones(2048, 2)
            p_id, _ = model(v_id, M_diag=m_id)
            mse_id = F.mse_loss(p_id, collision_2body_step(v_id, m_id)).item()

            v_ood = (torch.rand(2048, 2) * 2.0 - 1.0) * 5.0
            m_ood = torch.tensor([[5.0, 1.0]]).expand(2048, 2).clone()
            y_ood = collision_2body_step(v_ood, m_ood)
            p_ood, _ = model(v_ood, M_diag=m_ood)
            mse_ood = F.mse_loss(p_ood, y_ood).item()
            mom_in = (m_ood * v_ood).sum(-1)
            mom_out = (m_ood * p_ood).sum(-1)
            mom_err = (mom_out - mom_in).abs().mean().item()
            e_viol = F.relu(0.5 * (m_ood * p_ood**2).sum(-1) - 0.5 * (m_ood * v_ood**2).sum(-1)).max().item()
            print(
                f"{name:12s} | ID MSE: {mse_id:.2e} | OOD MSE: {mse_ood:.2e} | Mom Err: {mom_err:.2e} | Max E-Viol: {e_viol:.2e}"
            )


# =============================================================================
# Experiment 3: 50-Step Multi-Contact 2D Box-in-Room World Model
#   Box in [-1, 1] x [0, 2] with gravity, floor Coulomb stick-slip,
#   elastic side walls (e=0.6), and multi-contact corners!
# =============================================================================
def room_sim_step(q: torch.Tensor, v: torch.Tensor, a: torch.Tensor, dt: float = 0.05):
    """Exact non-smooth 2D box-in-room step with gravity, floor friction, and elastic walls."""
    g = torch.tensor([0.0, -3.0], device=q.device)
    v_free = v + dt * (g + a)
    q_ghost = q + dt * v_free
    vx, vy = v_free[:, 0].clone(), v_free[:, 1].clone()
    xg, yg = q_ghost[:, 0], q_ghost[:, 1]

    # Floor contact (yg <= 0.0 and moving down) with Coulomb friction mu=0.35
    on_floor = (yg <= 0.0) & (vy < 0.0)
    vn_floor = torch.where(on_floor, -vy, torch.zeros_like(vy))
    vx = torch.where(on_floor, torch.sign(vx) * F.relu(vx.abs() - 0.35 * vn_floor), vx)
    vy = torch.where(on_floor, torch.zeros_like(vy), vy)

    # Left wall (xg <= -1.0 and vx < 0) and Right wall (xg >= 1.0 and vx > 0), elastic e=0.6
    hit_left = (xg <= -1.0) & (vx < 0.0)
    hit_right = (xg >= 1.0) & (vx > 0.0)
    vx = torch.where(hit_left | hit_right, -0.6 * vx, vx)

    v_next = torch.stack([vx, vy], dim=-1)
    q_next = q + dt * v_next
    q_next = torch.stack([q_next[:, 0].clamp(-1.0, 1.0), q_next[:, 1].clamp(0.0, 2.0)], dim=-1)
    return q_next, v_next


def sample_room_trajectories(B: int, H: int, action_scale: float, dt: float = 0.05):
    q = torch.stack([torch.rand(B) * 1.8 - 0.9, torch.rand(B) * 1.2 + 0.02], dim=-1)
    v = (torch.rand(B, 2) * 2.0 - 1.0) * (0.8 * action_scale)
    actions = (torch.rand(B, H, 2) * 2.0 - 1.0) * action_scale
    qs, vs = [q], [v]
    for t in range(H):
        q, v = room_sim_step(q, v, actions[:, t], dt=dt)
        qs.append(q)
        vs.append(v)
    return torch.stack(qs, dim=1), torch.stack(vs, dim=1), actions


def run_exp3():
    torch.manual_seed(42)
    print("\n" + "=" * 82)
    print("EXP 3: 50-Step Multi-Contact 2D Room World Model (Train: |a|<=2, Test: 5x OOD |a|<=10)")
    print("=" * 82)

    dt = 0.05
    # Generate fixed training dataset (4000 transitions + short 5-step rollouts)
    q_tr, v_tr, a_tr = sample_room_trajectories(B=1024, H=10, action_scale=2.0, dt=dt)

    # Held-out 50-step ID and 5x OOD test rollouts
    q_id, v_id, a_id = sample_room_trajectories(B=256, H=50, action_scale=2.0, dt=dt)
    q_ood, v_ood, a_ood = sample_room_trajectories(B=256, H=50, action_scale=10.0, dt=dt)

    models = {
        "MLP-WM": BaselineWorldModel(2, 2, hidden=64, dt=dt, residual=False),
        "ResMLP-WM": BaselineWorldModel(2, 2, hidden=64, dt=dt, residual=True),
        "KSSO-WM": KSSOWorldModel(2, 2, hidden=64, dt=dt),
        "CP-KSSO": CoercivePolyakKSSOWorldModel(2, 2, K=16, dt=dt, n_sweeps=3, hidden=64),
    }

    for name, model in models.items():
        t0 = time.time()
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for step in range(1200):
            idx = torch.randint(0, q_tr.shape[0], (128,))
            t_start = torch.randint(0, 6, (1,)).item()
            # 5-step rollout supervision
            q_pred, v_pred = model.rollout(q_tr[idx, t_start], v_tr[idx, t_start], a_tr[idx, t_start:t_start + 5])
            loss = F.mse_loss(v_pred[:, 1:], v_tr[idx, t_start + 1:t_start + 6]) + \
                   5.0 * F.mse_loss(q_pred[:, 1:], q_tr[idx, t_start + 1:t_start + 6])
            opt.zero_grad(); loss.backward(); opt.step()

        elapsed = time.time() - t0
        model.eval()
        with torch.no_grad():
            q_p_id, v_p_id = model.rollout(q_id[:, 0], v_id[:, 0], a_id)
            q_p_ood, v_p_ood = model.rollout(q_ood[:, 0], v_ood[:, 0], a_ood)

            id_q_mse = F.mse_loss(q_p_id, q_id).item()
            ood_q_mse = F.mse_loss(q_p_ood, q_ood).item()
            ood_v_mse = F.mse_loss(v_p_ood, v_ood).item()

            # Wall / floor penetration violation on 5x OOD 50-step rollout
            pen_x = F.relu(q_p_ood[..., 0].abs() - 1.0)
            pen_y = F.relu(-q_p_ood[..., 1])
            max_pen = (pen_x + pen_y).max().item()
            mean_pen = (pen_x + pen_y).mean().item()

            print(
                f"{name:10s} ({elapsed:4.1f}s) | ID 50-step q-MSE: {id_q_mse:.3e} | "
                f"5x OOD q-MSE: {ood_q_mse:.3e} | 5x OOD v-MSE: {ood_v_mse:.3e} | "
                f"OOD Wall Pen (mean/max): {mean_pen:.3f}/{max_pen:.3f}"
            )


if __name__ == "__main__":
    run_exp1_and_2()
    run_exp3()
