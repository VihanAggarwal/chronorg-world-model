import math, torch, torch.nn as nn, torch.nn.functional as F

def sample_world(B=64, N=20, n_moving=4, T_max=3.0):
    x0 = torch.rand(B, N) * 1.6 - 0.8
    v0 = torch.zeros(B, N)
    v0[:, :n_moving] = (torch.rand(B, n_moving) * 1.2 + 0.6) * torch.sign(torch.randn(B, n_moving))
    T = torch.rand(B, 1) * (T_max - 0.5) + 0.5
    u = x0 + v0 * T
    period = ((u + 1.0) / 2.0).floor()
    rem = (u + 1.0) - 2.0 * period
    xT = torch.where((period.long() % 2) == 0, rem - 1.0, 1.0 - rem)
    return x0, v0, T, xT

class KAIROS(nn.Module):
    def __init__(self, d=32, tau_min=0.05):
        super().__init__()
        self.d, self.tau_min = d, tau_min
        self.enc_z = nn.Linear(2, 2 * d)
        self.enc_w = nn.Linear(2, d)
        self.enc_tau = nn.Linear(2, 1)
        self.Wq = nn.Linear(2 * d, 2 * d, bias=False)
        self.Wk = nn.Linear(2 * d, 2 * d, bias=False)
        self.theta = nn.Parameter(torch.tensor(2.0))
        self.scatter_u = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, 2 * d))
        self.scatter_phi = nn.Linear(4 * d, 1)
        self.update_w = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.update_tau = nn.Sequential(nn.Linear(5 * d, d), nn.SiLU(), nn.Linear(d, 1))
        self.dec = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1))

    def _to_c(self, r): return torch.complex(r[..., :self.d], r[..., self.d:])
    def _to_r(self, c): return torch.cat([c.real, c.imag], dim=-1)

    def forward(self, x0, v0, T, max_events=6, beta=0.08, hard=False):
        B, N = x0.shape
        inp = torch.stack([x0, v0], dim=-1)
        z = F.normalize(self._to_c(self.enc_z(inp)), dim=-1)
        w = self.enc_w(inp)
        t = torch.zeros(B, N, device=x0.device)
        t_hat = self.tau_min + F.softplus(self.enc_tau(inp).squeeze(-1))
        active_updates = 0.0

        for _ in range(max_events):
            t_min = t_hat.min(dim=1, keepdim=True).values
            t_star = torch.minimum(t_min, T)
            if hard and (t_min >= T).all(): break
            z_tilde = z * torch.exp(1j * w * (t_star - t).unsqueeze(-1))

            zr = self._to_r(z_tilde)
            p = torch.exp(-(t_hat - t_star) / beta)
            if hard: p = (t_hat <= t_star + 1e-6).float() * (t_min < T).float()
            q = (p.unsqueeze(-1) * self.Wq(zr)).sum(dim=1, keepdim=True) / (p.sum(1, keepdim=True).unsqueeze(-1) + 1e-6)
            aff = (self.Wk(zr) * q).sum(dim=-1) / math.sqrt(2 * self.d)
            g_lc = (aff > self.theta).float() if hard else torch.sigmoid((aff - self.theta) / beta)
            g = torch.maximum(p, g_lc * (t_min < T).float())
            active_updates += g.sum().item()

            ctx = torch.cat([zr, q.expand_as(zr)], dim=-1)
            u = F.normalize(self._to_c(self.scatter_u(ctx)), dim=-1)
            phi = math.pi * torch.tanh(self.scatter_phi(ctx).squeeze(-1))
            coeff = torch.exp(1j * g * phi) - 1.0
            proj = (u.conj() * z_tilde).sum(dim=-1, keepdim=True)
            z = z_tilde + coeff.unsqueeze(-1) * proj * u
            w = (1 - g.unsqueeze(-1)) * w + g.unsqueeze(-1) * self.update_w(torch.cat([self._to_r(z), q.expand_as(zr)], -1))

            t = (1 - g) * t + g * t_star
            tau_next = self.tau_min + F.softplus(self.update_tau(torch.cat([self._to_r(z), w, q.expand_as(zr)], -1)).squeeze(-1))
            t_hat = (1 - g) * t_hat + g * (t_star + tau_next)

        zT = z * torch.exp(1j * w * (T - t).unsqueeze(-1))
        return self.dec(self._to_r(zT)).squeeze(-1), zT, active_updates / (B * N)

class FixedClockBaseline(nn.Module):
    def __init__(self, d=64, dt=0.1):
        super().__init__()
        self.dt = dt
        self.enc = nn.Linear(2, d)
        self.step_net = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.dec = nn.Linear(d, 1)

    def forward(self, x0, v0, T):
        h = self.enc(torch.stack([x0, v0], dim=-1))
        steps = int(T.max().item() / self.dt)
        for s in range(steps):
            mask = ((s + 1) * self.dt <= T).float().unsqueeze(-1)
            h = h + mask * self.dt * self.step_net(h)
        return self.dec(h).squeeze(-1), h, float(steps)

if __name__ == "__main__":
    torch.manual_seed(0)
    kairos, base = KAIROS(), FixedClockBaseline()
    opt_k, opt_b = torch.optim.AdamW(kairos.parameters(), 3e-3), torch.optim.AdamW(base.parameters(), 3e-3)
    for step in range(400):
        x0, v0, T, xT = sample_world()
        beta = max(0.02, 0.25 * (0.992 ** step))
        pred_k, _, _ = kairos(x0, v0, T, beta=beta)
        pred_b, _, _ = base(x0, v0, T)
        loss_k, loss_b = F.mse_loss(pred_k, xT), F.mse_loss(pred_b, xT)
        opt_k.zero_grad(); loss_k.backward(); opt_k.step()
        opt_b.zero_grad(); loss_b.backward(); opt_b.step()

    with torch.no_grad():
        x0, v0, T, xT = sample_world(B=256)
        pk, _, upd_k = kairos(x0, v0, T, beta=1e-3, hard=True)
        pb, _, upd_b = base(x0, v0, T)
        _, z_10k, _ = kairos(x0[:4], v0[:4], torch.full((4, 1), 10000.0), max_events=50, hard=True)
        _, h_10k, _ = base(x0[:4], v0[:4], torch.full((4, 1), 100.0))
        norm_err = (z_10k.norm(dim=-1) - 1.0).abs().max().item()
        print("=== TRACK 1: KAIROS (Event-Driven Causal Scattering) ===")
        print(f"Sub-Frame MSE   | KAIROS: {F.mse_loss(pk, xT):.5f}  vs Fixed-Clock: {F.mse_loss(pb, xT):.5f}")
        print(f"Updates / Token | KAIROS: {upd_k:.2f}      vs Fixed-Clock: {upd_b:.1f}")
        print(f"Stability       | KAIROS ||z(10^4)||-1 = {norm_err:.2e} vs Fixed-Clock ||h(100)|| = {h_10k.norm(dim=-1).max():.2e}")
