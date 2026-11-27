"""
Unsupervised Pixel-to-Latent World Model Benchmark:
  Pixel-CP-KSSO (Ours) vs. Pixel-ResMLP vs. Pixel-RSSM (Dreamer-style)

Trained STRICTLY from raw 32x32 rendered frames + actions (ZERO ground-truth q, v supervision!).
Evaluated on 30-step open-loop pixel rollouts for both In-Distribution (|a| <= 2)
and 5x Out-of-Distribution forces (|a| <= 10).
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from ksso import CoercivePolyakKSSOWorldModel


# =============================================================================
# 1. Anti-Aliased 32x32 2D Box-in-Room Environment
# =============================================================================
BOX_R = 0.16
WALL_W = 0.06
ROOM_L = 1.0 - BOX_R - WALL_W  # 0.78


RES = 24


def make_grid(res: int = RES, device="cpu"):
    coords = torch.linspace(-1.0, 1.0, res, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    wall = ((xx.abs() > (1.0 - WALL_W)) | (yy.abs() > (1.0 - WALL_W))).float() * 0.35
    return xx, yy, wall


def render_frames(q: torch.Tensor, xx: torch.Tensor, yy: torch.Tensor, wall: torch.Tensor) -> torch.Tensor:
    """Vectorized anti-aliased 24x24 renderer. q: [..., 2] -> frames: [..., 1, RES, RES]."""
    orig_shape = q.shape[:-1]
    qf = q.reshape(-1, 2)
    dx = (xx.unsqueeze(0) - qf[:, 0:1].unsqueeze(-1)).abs()
    dy = (yy.unsqueeze(0) - qf[:, 1:2].unsqueeze(-1)).abs()
    sdf = BOX_R - torch.maximum(dx, dy)
    box = torch.sigmoid(sdf / 0.03)
    img = (wall.unsqueeze(0) + box).clamp(0.0, 1.0)
    return img.view(*orig_shape, 1, xx.shape[0], xx.shape[1])


def step_room_gt(q: torch.Tensor, v: torch.Tensor, u: torch.Tensor, dt: float = 0.05, n_sub: int = 4):
    """Exact substepped 2D box-in-room physics with gravity, restitution e=0.85, and contact friction."""
    h = dt / n_sub
    g = torch.tensor([0.0, -2.0], device=q.device)
    e = 0.85
    eta_t = 0.90
    q, v = q.clone(), v.clone()
    for _ in range(n_sub):
        v = v + h * (g + u)
        q = q + h * v
        for ax in (0, 1):
            hi = q[:, ax] > ROOM_L
            lo = q[:, ax] < -ROOM_L
            hit = hi | lo
            q[:, ax] = torch.where(hi, 2.0 * ROOM_L - q[:, ax], q[:, ax])
            q[:, ax] = torch.where(lo, -2.0 * ROOM_L - q[:, ax], q[:, ax])
            v[:, ax] = torch.where(hit, -e * v[:, ax], v[:, ax])
            v[:, 1 - ax] = torch.where(hit, eta_t * v[:, 1 - ax], v[:, 1 - ax])
    return q, v


def generate_pixel_dataset(n_ep: int, steps: int, action_scale: float, dt: float = 0.05, hold: int = 4):
    xx, yy, wall = make_grid(RES)
    q = (torch.rand(n_ep, 2) * 2.0 - 1.0) * (ROOM_L * 0.75)
    v = (torch.rand(n_ep, 2) * 2.0 - 1.0) * (0.6 * action_scale)
    actions = torch.zeros(n_ep, steps, 2)
    for t in range(0, steps, hold):
        a_block = (torch.rand(n_ep, 1, 2) * 2.0 - 1.0) * action_scale
        actions[:, t : t + hold] = a_block

    qs, vs = [q], [v]
    for t in range(steps):
        q, v = step_room_gt(q, v, actions[:, t], dt=dt)
        qs.append(q)
        vs.append(v)
    qs = torch.stack(qs, dim=1)
    vs = torch.stack(vs, dim=1)
    imgs = render_frames(qs, xx, yy, wall)
    return imgs, actions, qs, vs


# =============================================================================
# 2. Shared Equivariant Spatial Softmax Encoder & Spatial Broadcast Decoder
# =============================================================================
class SpatialSoftmaxEncoder(nn.Module):
    def __init__(self, tau: float = 0.2):
        super().__init__()
        self.tau = tau
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        coords = torch.linspace(-1.0, 1.0, RES // 2)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("xx", xx.reshape(1, 1, -1))
        self.register_buffer("yy", yy.reshape(1, 1, -1))

    def forward(self, img: torch.Tensor):
        logits = self.conv(img).reshape(img.shape[0], 1, -1) / self.tau
        probs = F.softmax(logits, dim=-1)
        zx = (probs * self.xx).sum(-1)
        zy = (probs * self.yy).sum(-1)
        z_q = torch.cat([zx, zy], dim=-1)
        var = (probs * ((self.xx - zx.unsqueeze(-1)) ** 2 + (self.yy - zy.unsqueeze(-1)) ** 2)).sum(-1).mean()
        return z_q, var


class SpatialBroadcastDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        coords = torch.linspace(-1.0, 1.0, RES)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("xx", xx.unsqueeze(0).unsqueeze(0))
        self.register_buffer("yy", yy.unsqueeze(0).unsqueeze(0))
        self.net = nn.Sequential(
            nn.Conv2d(5, 24, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(24, 1, kernel_size=1),
        )

    def forward_logits(self, z_q: torch.Tensor):
        B = z_q.shape[0]
        xx = self.xx.expand(B, -1, -1, -1)
        yy = self.yy.expand(B, -1, -1, -1)
        dx = xx - z_q[:, 0].view(B, 1, 1, 1)
        dy = yy - z_q[:, 1].view(B, 1, 1, 1)
        rad = -(dx * dx + dy * dy)
        return self.net(torch.cat([xx, yy, dx, dy, rad], dim=1))

    def forward(self, z_q: torch.Tensor):
        return torch.sigmoid(self.forward_logits(z_q))


# =============================================================================
# 3. Three Latent World Models Sharing Identical Encoder/Decoder
# =============================================================================
class LatentResMLPDynamics(nn.Module):
    def __init__(self, d: int = 2, a_dim: int = 2, hidden: int = 64, dt: float = 0.05):
        super().__init__()
        self.dt = dt
        self.net = nn.Sequential(
            nn.Linear(2 * d + a_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * d),
        )

    def rollout(self, q0, v0, actions):
        qs, vs = [q0], [v0]
        q, v = q0, v0
        for t in range(actions.shape[1]):
            delta = self.net(torch.cat([q, v, actions[:, t]], dim=-1))
            q = q + delta[:, :2]
            v = v + delta[:, 2:]
            qs.append(q)
            vs.append(v)
        return torch.stack(qs, dim=1), torch.stack(vs, dim=1)


class LatentRSSM(nn.Module):
    """Dreamer-style Recurrent State-Space Model (GRU + stochastic Gaussian latent)."""

    def __init__(self, obs_dim: int = 2, a_dim: int = 2, h_dim: int = 64, s_dim: int = 16):
        super().__init__()
        self.h_dim, self.s_dim = h_dim, s_dim
        self.gru = nn.GRUCell(s_dim + a_dim, h_dim)
        self.prior_net = nn.Sequential(nn.Linear(h_dim, 64), nn.SiLU(), nn.Linear(64, 2 * s_dim))
        self.post_net = nn.Sequential(nn.Linear(h_dim + obs_dim, 64), nn.SiLU(), nn.Linear(64, 2 * s_dim))
        self.readout = nn.Linear(h_dim + s_dim, obs_dim)

    def _dist(self, stats):
        mean, logstd = stats.chunk(2, dim=-1)
        std = F.softplus(logstd) + 0.05
        return mean, std

    def observe_and_imagine(self, z_obs: torch.Tensor, actions: torch.Tensor, ctx: int = 2):
        B, T, _ = z_obs.shape
        h = torch.zeros(B, self.h_dim, device=z_obs.device)
        s = torch.zeros(B, self.s_dim, device=z_obs.device)
        kl_loss = 0.0
        preds = []
        for t in range(T):
            if t > 0:
                h = self.gru(torch.cat([s, actions[:, t - 1]], dim=-1), h)
            p_m, p_s = self._dist(self.prior_net(h))
            if t < ctx:
                q_m, q_s = self._dist(self.post_net(torch.cat([h, z_obs[:, t]], dim=-1)))
                s = q_m + q_s * torch.randn_like(q_s) if self.training else q_m
                kl = (torch.log(p_s / q_s) + (q_s**2 + (q_m - p_m) ** 2) / (2 * p_s**2) - 0.5).sum(-1)
                kl_loss = kl_loss + F.relu(kl - 0.1).mean()
            else:
                s = p_m + p_s * torch.randn_like(p_s) if self.training else p_m
            preds.append(self.readout(torch.cat([h, s], dim=-1)))
        return torch.stack(preds, dim=1), kl_loss / ctx


# =============================================================================
# 4. Pixel-Only Evaluation Metrics (Zero Privileged Latent Access!)
# =============================================================================
def eval_pixel_rollout(pred_imgs: torch.Tensor, true_imgs: torch.Tensor, true_qs: torch.Tensor):
    xx, yy, wall = make_grid(RES, device=pred_imgs.device)
    pix_mse = F.mse_loss(pred_imgs, true_imgs).item()

    fg_pred = (pred_imgs.squeeze(2) - wall.view(1, 1, RES, RES)).clamp(0.0, 1.0)
    fg_true = (true_imgs.squeeze(2) - wall.view(1, 1, RES, RES)).clamp(0.0, 1.0)

    mass_pred = fg_pred.sum(dim=(-2, -1))
    mass_true = fg_true.sum(dim=(-2, -1)).clamp_min(1e-5)

    cx = (fg_pred * xx.view(1, 1, RES, RES)).sum(dim=(-2, -1)) / (mass_pred + 1e-6)
    cy = (fg_pred * yy.view(1, 1, RES, RES)).sum(dim=(-2, -1)) / (mass_pred + 1e-6)
    q_dec = torch.stack([cx, cy], dim=-1)

    pos_mae = (q_dec - true_qs).norm(dim=-1).mean().item()
    vanished = mass_pred < 0.5 * mass_true
    pen = (cx.abs() > ROOM_L + 0.05) | (cy.abs() > ROOM_L + 0.05) | vanished
    pen_rate = 100.0 * pen.float().mean().item()
    return pix_mse, pos_mae, pen_rate


# =============================================================================
# 5. Main Benchmark Runner
# =============================================================================
def main():
    torch.manual_seed(42)
    dt = 0.05
    print(f"Generating anti-aliased {RES}x{RES} pixel datasets (ID |a|<=2, 5x OOD |a|<=10)...")
    imgs_tr, act_tr, qs_tr, _ = generate_pixel_dataset(n_ep=120, steps=40, action_scale=2.0, dt=dt)
    imgs_id, act_id, qs_id, _ = generate_pixel_dataset(n_ep=24, steps=32, action_scale=2.0, dt=dt)
    imgs_ood, act_ood, qs_ood, _ = generate_pixel_dataset(n_ep=24, steps=32, action_scale=10.0, dt=dt)

    # Phase 1: Train ONE shared unsupervised Spatial Softmax AE on raw ID pixels ONLY
    print("Phase 1: Unsupervised Visual AE warmup (raw pixels only, zero q/v labels)...")
    t0 = time.time()
    enc = SpatialSoftmaxEncoder(tau=0.5)
    dec = SpatialBroadcastDecoder()
    ae_opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-2)
    flat_imgs = imgs_tr.reshape(-1, 1, RES, RES)
    bg_mean = flat_imgs.mean(dim=0, keepdim=True)  # purely unsupervised temporal mean
    for _ in range(350):
        idx = torch.randint(0, flat_imgs.shape[0], (64,))
        batch = flat_imgs[idx]
        zq, var = enc(batch - bg_mean)
        logits = dec.forward_logits(zq)
        loss = F.binary_cross_entropy_with_logits(logits, batch) + 1e-4 * var
        ae_opt.zero_grad(); loss.backward(); ae_opt.step()

    with torch.no_grad():
        zq_check, _ = enc(imgs_id[:, :10].reshape(-1, 1, RES, RES) - bg_mean)
        recon_check = dec(zq_check).view(24, 10, 1, RES, RES)
        ae_mse, ae_pos, _ = eval_pixel_rollout(recon_check, imgs_id[:, :10], qs_id[:, :10])
    print(f"  AE warmup done in {time.time() - t0:.1f}s | Recon PixMSE: {ae_mse:.2e} | Decoded PosMAE: {ae_pos:.4f}")

    # Pre-encode all sequences with the frozen unsupervised encoder
    with torch.no_grad():
        def encode_seq(imgs):
            B, T = imgs.shape[:2]
            z, _ = enc(imgs.reshape(B * T, 1, RES, RES) - bg_mean)
            return z.view(B, T, 2)

        zq_tr = encode_seq(imgs_tr)
        zv_tr = (zq_tr[:, 1:] - zq_tr[:, :-1]) / dt
        zq_id = encode_seq(imgs_id)
        zv_id = (zq_id[:, 1:] - zq_id[:, :-1]) / dt
        zq_ood = encode_seq(imgs_ood)
        zv_ood = (zq_ood[:, 1:] - zq_ood[:, :-1]) / dt

    print("\n" + "=" * 96)
    print("PIXEL-TO-LATENT 30-STEP OPEN-LOOP BENCHMARK (Zero q/v labels | Train |a|<=2, Test 5x OOD)")
    print("=" * 96)

    for name, dyn in [
        ("Pixel-ResMLP", LatentResMLPDynamics(2, 2, hidden=64, dt=dt)),
        ("Pixel-CP-KSSO", CoercivePolyakKSSOWorldModel(2, 2, K=16, dt=dt, n_sweeps=3, hidden=64)),
    ]:
        t0 = time.time()
        opt = torch.optim.Adam(dyn.parameters(), lr=4e-3)
        H = 8
        for _ in range(1000):
            ep = torch.randint(0, zq_tr.shape[0], (64,))
            ts = torch.randint(1, zq_tr.shape[1] - H - 1, (1,)).item()
            q0 = zq_tr[ep, ts]
            v0 = zv_tr[ep, ts - 1]
            a_seq = act_tr[ep, ts : ts + H]
            q_p, v_p = dyn.rollout(q0, v0, a_seq)
            loss = 5.0 * F.mse_loss(q_p[:, 1:], zq_tr[ep, ts + 1 : ts + H + 1]) + \
                   0.5 * F.mse_loss(v_p[:, 1:], zv_tr[ep, ts : ts + H])
            opt.zero_grad(); loss.backward(); opt.step()

        elapsed = time.time() - t0
        dyn.eval()
        with torch.no_grad():
            def eval_split(zq, zv, act, imgs, qs):
                q_p, _ = dyn.rollout(zq[:, 1], zv[:, 0], act[:, 1:31])
                B, T = q_p[:, 1:].shape[:2]
                pred_imgs = dec(q_p[:, 1:].reshape(B * T, 2)).view(B, T, 1, RES, RES)
                return eval_pixel_rollout(pred_imgs, imgs[:, 2:32], qs[:, 2:32])

            id_pix, id_pos, id_pen = eval_split(zq_id, zv_id, act_id, imgs_id, qs_id)
            ood_pix, ood_pos, ood_pen = eval_split(zq_ood, zv_ood, act_ood, imgs_ood, qs_ood)
            print(
                f"{name:14s} ({elapsed:4.1f}s) | ID PixMSE: {id_pix:.2e} PosMAE: {id_pos:.3f} | "
                f"5x OOD PixMSE: {ood_pix:.2e} PosMAE: {ood_pos:.3f} WallPen/Vanish: {ood_pen:5.1f}%"
            )

    t0 = time.time()
    rssm = LatentRSSM(obs_dim=2, a_dim=2, h_dim=64, s_dim=16)
    opt = torch.optim.Adam(rssm.parameters(), lr=4e-3)
    H = 8
    for _ in range(1000):
        ep = torch.randint(0, zq_tr.shape[0], (64,))
        ts = torch.randint(0, zq_tr.shape[1] - (H + 2), (1,)).item()
        z_seq = zq_tr[ep, ts : ts + H + 2]
        a_seq = act_tr[ep, ts : ts + H + 1]
        z_pred, kl = rssm.observe_and_imagine(z_seq, a_seq, ctx=2)
        loss = 5.0 * F.mse_loss(z_pred, z_seq) + 0.05 * kl
        opt.zero_grad(); loss.backward(); opt.step()

    elapsed = time.time() - t0
    rssm.eval()
    with torch.no_grad():
        def eval_rssm(zq, act, imgs, qs):
            z_pred, _ = rssm.observe_and_imagine(zq[:, :32], act[:, :31], ctx=2)
            B, T = z_pred[:, 2:32].shape[:2]
            pred_imgs = dec(z_pred[:, 2:32].reshape(B * T, 2)).view(B, T, 1, RES, RES)
            return eval_pixel_rollout(pred_imgs, imgs[:, 2:32], qs[:, 2:32])

        id_pix, id_pos, id_pen = eval_rssm(zq_id, act_id, imgs_id, qs_id)
        ood_pix, ood_pos, ood_pen = eval_rssm(zq_ood, act_ood, imgs_ood, qs_ood)
        print(
            f"{'Pixel-RSSM':14s} ({elapsed:4.1f}s) | ID PixMSE: {id_pix:.2e} PosMAE: {id_pos:.3f} | "
            f"5x OOD PixMSE: {ood_pix:.2e} PosMAE: {ood_pos:.3f} WallPen/Vanish: {ood_pen:5.1f}%"
        )


if __name__ == "__main__":
    main()
