import time, math, torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

def step_env(z, a, dt=0.05):
    x, vx, y, vy, f1, f2 = z.unbind(-1)
    vx = 0.992 * vx + dt * (a[:, 0] - 0.15 * x)
    vy = 0.992 * vy + dt * (a[:, 1] - 0.8)
    x, y = x + dt * vx, y + dt * vy
    hit = (y < 0.0).float()
    y = torch.where(hit > 0, -y, y)
    vy = torch.where(hit > 0, -0.82 * vy, vy)
    c, s = math.cos(1.7), math.sin(1.7)
    nf1 = 0.72 * (c * f1 - s * f2) + 0.4 * hit * vy.abs()
    nf2 = 0.72 * (s * f1 + c * f2)
    return torch.stack([x, vx, y, vy, nf1, nf2], dim=-1)

@torch.no_grad()
def rollout_env(B, T):
    z = torch.zeros(B, 6, device=device)
    z[:, 0] = torch.empty(B, device=device).uniform_(-1, 1)
    z[:, 2] = torch.empty(B, device=device).uniform_(0.3, 1.5)
    z[:, 1::2] = torch.empty(B, 3, device=device).uniform_(-0.5, 0.5)
    a = 0.6 * torch.randn(B, T, 2, device=device)
    zs = [z]
    for t in range(T):
        z = step_env(z, a[:, t])
        zs.append(z)
    return torch.stack(zs, dim=1), a

class ChronoRG(nn.Module):
    def __init__(self, d=6, d_a=2, d_c=16):
        super().__init__()
        self.d, self.nb, self.dc = d, d // 2, d_c
        self.lam_logits = nn.Parameter(torch.tensor([3.0, 3.0, 0.0]))
        self.enc_a = nn.Sequential(nn.Linear(d_a, 64), nn.SiLU(), nn.Linear(64, 2 * self.nb + d + d_c))
        self.w1 = nn.Linear(d, 48)
        self.b1 = nn.Linear(d_c, 48)
        self.g1 = nn.Linear(d_c, 48)
        self.w2 = nn.Linear(48, d)
        self.rg_c = nn.Sequential(nn.Linear(2 * d_c + 2 * d, 64), nn.SiLU(), nn.Linear(64, 2 * d_c))

    def lam(self):
        return torch.sigmoid(self.lam_logits).repeat_interleave(2)

    def r_z(self, z, k=1):
        return z * (self.lam() ** k)

    def _make_block_A(self, raw):
        r = torch.sigmoid(raw[..., :self.nb] + 2.5)
        th = 0.5 * torch.tanh(raw[..., self.nb:])
        c, s = r * torch.cos(th), r * torch.sin(th)
        A = torch.zeros(*raw.shape[:-1], self.d, self.d, device=raw.device)
        for i in range(self.nb):
            A[..., 2*i, 2*i], A[..., 2*i, 2*i+1] = c[..., i], -s[..., i]
            A[..., 2*i+1, 2*i], A[..., 2*i+1, 2*i+1] = s[..., i], c[..., i]
        return A

    def encode_action(self, a):
        h = self.enc_a(a)
        A = self._make_block_A(h[..., :2*self.nb])
        b = h[..., 2*self.nb:2*self.nb+self.d]
        c = torch.tanh(h[..., 2*self.nb+self.d:])
        return A, b, c

    def phi(self, z, u):
        A, b, c = u
        lin = torch.einsum("...ij,...j->...i", A, z) + b
        psi = self.w2(F.relu(self.w1(z) + self.b1(c)) * torch.sigmoid(self.g1(c)))
        return lin + psi

    def rg_fuse(self, uL, uR):
        AL, bL, cL = uL
        AR, bR, cR = uR
        A = AR @ AL
        b = self.lam() * (torch.einsum("...ij,...j->...i", AR, bL) + bR)
        out = self.rg_c(torch.cat([cL, cR, bL, bR], dim=-1))
        gate, delta = torch.sigmoid(out[..., :self.dc]), 0.25 * torch.tanh(out[..., self.dc:])
        c = gate * cL + (1.0 - gate) * cR + delta
        return A, b, c

    def jump(self, z0, a_seq):
        K = int(math.log2(a_seq.shape[1]))
        u = self.encode_action(a_seq)
        for _ in range(K):
            uL = tuple(x[:, 0::2] for x in u)
            uR = tuple(x[:, 1::2] for x in u)
            u = self.rg_fuse(uL, uR)
        u_root = tuple(x.squeeze(1) for x in u)
        return self.phi(self.r_z(z0, K), u_root)

class FlatWorldModel(nn.Module):
    def __init__(self, d=6, d_a=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + d_a, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, d))
    def forward(self, z, a): return z + self.net(torch.cat([z, a], dim=-1))
    def rollout(self, z0, a_seq):
        z = z0
        for t in range(a_seq.shape[1]): z = self.forward(z, a_seq[:, t])
        return z

if __name__ == "__main__":
    print("=== TRACK 3: ChronoRG (Causal Renormalization-Group O(log T) World Model) ===")
    rg, flat = ChronoRG().to(device), FlatWorldModel().to(device)
    opt_rg = torch.optim.AdamW(rg.parameters(), lr=3e-3)
    opt_fl = torch.optim.AdamW(flat.parameters(), lr=3e-3)

    for step in range(500):
        zs, a = rollout_env(B=128, T=16)
        opt_fl.zero_grad()
        loss_fl = F.mse_loss(flat(zs[:, :-1].reshape(-1, 6), a.reshape(-1, 2)), zs[:, 1:].reshape(-1, 6))
        loss_fl = loss_fl + F.mse_loss(flat.rollout(zs[:, 0], a), zs[:, -1])
        loss_fl.backward(); opt_fl.step()

        opt_rg.zero_grad()
        u = rg.encode_action(a)
        loss_rg = F.mse_loss(rg.phi(zs[:, :-1], u), zs[:, 1:])
        for k in range(4):
            uL, uR = tuple(x[:, 0::2] for x in u), tuple(x[:, 1::2] for x in u)
            u_next = rg.rg_fuse(uL, uR)
            z_in = zs[:, 0:-1:2**(k+1)]
            lhs = rg.r_z(rg.phi(rg.phi(rg.r_z(z_in, k), uL), uR), 1)
            rhs = rg.phi(rg.r_z(z_in, k + 1), u_next)
            z_gt = rg.r_z(zs[:, 2**(k+1)::2**(k+1)], k + 1)
            loss_rg = loss_rg + F.mse_loss(lhs, rhs) + F.mse_loss(rhs, z_gt)
            u = u_next
        u_boot = tuple(x.squeeze(1) for x in u)
        for k in range(4, 8):
            perm = torch.randperm(u_boot[0].shape[0], device=device)
            uL, uR = u_boot, tuple(x[perm] for x in u_boot)
            u_next = rg.rg_fuse(uL, uR)
            z_rand = zs[:, 0]
            lhs = rg.r_z(rg.phi(rg.phi(rg.r_z(z_rand, k), uL), uR), 1)
            rhs = rg.phi(rg.r_z(z_rand, k + 1), u_next)
            loss_rg = loss_rg + 0.5 * F.mse_loss(lhs, rhs)
            u_boot = u_next
        loss_rg = loss_rg + 0.2 * ((1.0 - rg.lam()[:4]) ** 2).mean()
        loss_rg.backward(); opt_rg.step()

    with torch.no_grad():
        zs_test, a_test = rollout_env(B=512, T=256)
        t0 = time.perf_counter(); pred_fl = flat.rollout(zs_test[:, 0], a_test); t_fl = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter(); pred_rg = rg.jump(zs_test[:, 0], a_test);      t_rg = (time.perf_counter() - t0) * 1e3
        mse_fl = F.mse_loss(pred_fl[:, :4], zs_test[:, -1, :4]).item()
        mse_rg = F.mse_loss(pred_rg[:, :4], rg.r_z(zs_test[:, -1], 8)[:, :4]).item()
        print(f"Learned RG eigenvalues lambda: {[round(v, 3) for v in rg.lam().tolist()]}")
        print(f"T=256 (16x train) | Flat (256 steps): MSE={mse_fl:.4f}, {t_fl:.2f}ms | ChronoRG (8 steps): MSE={mse_rg:.4f}, {t_rg:.2f}ms")
