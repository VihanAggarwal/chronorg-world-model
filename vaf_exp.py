import torch, torch.nn as nn, torch.nn.functional as F
from torch.func import vmap, jacrev

torch.manual_seed(0)
DT, DZ, DA = 0.1, 4, 2

def true_step(z, a, e=0.8):
    p, v = z[..., :2], z[..., 2:]
    v_new = v + DT * (a + torch.tensor([0.0, -2.0], device=z.device))
    p_new = p + DT * v_new
    hit = p_new[..., 1] < 0.0
    p_new = torch.stack([p_new[..., 0], torch.where(hit, -p_new[..., 1], p_new[..., 1])], -1)
    v_new = torch.stack([v_new[..., 0], torch.where(hit, -e * v_new[..., 1], v_new[..., 1])], -1)
    return torch.cat([p_new, v_new], -1)

def sample_dataset(B=1024, T=16):
    z = torch.cat([torch.randn(B, 1), torch.rand(B, 1) * 1.5 + 0.2, torch.randn(B, 2)], -1)
    A = torch.randn(B, T, DA) * 2.5
    Z = [z]
    for t in range(T):
        z = true_step(z, A[:, t])
        Z.append(z)
    return torch.stack(Z, 1), A

class VAFModel(nn.Module):
    def __init__(self, hidden=64, planes=8):
        super().__init__()
        self.vnet = nn.Sequential(nn.Linear(DZ + DA, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, DZ))
        self.W = nn.Parameter(torch.randn(planes, DZ) * 0.5)
        self.b = nn.Parameter(torch.zeros(planes))
        self.e_logit = nn.Parameter(torch.zeros(planes))

    def moreau_reflect(self, w):
        Wn = F.normalize(self.W, dim=-1)
        e = torch.sigmoid(self.e_logit)
        pen = F.relu(w @ Wn.T + self.b)
        return w - ((1.0 + e) * pen) @ Wn

    def residual_edge(self, z_t, z_tp1, a_t):
        z_mid = 0.5 * (z_t + z_tp1)
        w = z_t + DT * self.vnet(torch.cat([z_mid, a_t], -1))
        return z_tp1 - self.moreau_reflect(w)

    def pack(self, Z, A): return torch.cat([Z.reshape(-1), A.reshape(-1)])
    def unpack(self, X, T):
        nz = (T + 1) * DZ
        return X[:nz].reshape(T + 1, DZ), X[nz:].reshape(T, DA)

    def solve(self, X0, T, prox_fn, iters=20, rho=1.0):
        X, Y, U = X0.clone(), X0.clone(), torch.zeros_like(X0)
        nz = (T + 1) * DZ
        jac_edge = vmap(jacrev(self.residual_edge, argnums=(0, 1, 2)))
        for _ in range(iters):
            Z, A = self.unpack(X, T)
            R = vmap(self.residual_edge)(Z[:-1], Z[1:], A)
            J0, J1, Ja = jac_edge(Z[:-1], Z[1:], A)
            J = torch.zeros(T * DZ, X.numel(), device=X.device)
            for t in range(T):
                r = slice(t * DZ, (t + 1) * DZ)
                J[r, t * DZ:(t + 1) * DZ] = J0[t]
                J[r, (t + 1) * DZ:(t + 2) * DZ] = J1[t]
                J[r, nz + t * DA:nz + (t + 1) * DA] = Ja[t]
            H = J.T @ J + rho * torch.eye(X.numel(), device=X.device)
            g = J.T @ R.reshape(-1) + rho * (X - Y + U)
            X = X - torch.linalg.solve(H, g)
            Y = prox_fn(X + U)
            U = U + X - Y
        return self.unpack(Y, T)

if __name__ == "__main__":
    print("=== TRACK 2: VAF (Variational Action Flow) ===")
    Z_data, A_data = sample_dataset(B=1024, T=16)
    model = VAFModel()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(400):
        idx = torch.randint(0, len(Z_data), (256,))
        z0, z1, a = Z_data[idx, :-1].reshape(-1, DZ), Z_data[idx, 1:].reshape(-1, DZ), A_data[idx].reshape(-1, DA)
        loss = vmap(model.residual_edge)(z0, z1, a).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"[Train] Action Residual MSE: {loss.item():.6f}")

    T = 16
    Z_test, A_test = sample_dataset(B=1, T=T)
    z_init, z_goal, a_true = Z_test[0, 0], Z_test[0, -1], A_test[0]

    def make_init(z0, zT=None):
        Z0 = torch.linspace(0, 1, T + 1)[:, None] * (zT - z0) + z0 if zT is not None else z0.repeat(T + 1, 1)
        return model.pack(Z0, torch.zeros(T, DA))

    with torch.no_grad():
        def prox_fwd(X):
            Z, A = model.unpack(X, T); Z[0] = z_init; A[:] = a_true; return model.pack(Z, A)
        Z_fwd, _ = model.solve(make_init(z_init), T, prox_fwd, iters=15, rho=2.0)
        print(f"[1. Forward Sim]        Trajectory MSE: {F.mse_loss(Z_fwd, Z_test[0]).item():.5f}")

        def prox_plan(X):
            Z, A = model.unpack(X, T); Z[0] = z_init; Z[-1] = z_goal
            A = A / (1.0 + 0.02)
            return model.pack(Z, A)
        Z_plan, A_plan = model.solve(make_init(z_init, z_goal), T, prox_plan, iters=25, rho=1.0)
        z_exec = z_init.clone()
        for t in range(T): z_exec = true_step(z_exec, A_plan[t])
        print(f"[2. Zero-Shot Planning] True-Sim Goal Pos Err: {(z_exec[:2] - z_goal[:2]).norm().item():.4f}")

        def prox_inpaint(X):
            Z, A = model.unpack(X, T); Z[0], Z[T//2], Z[-1] = z_init, Z_test[0, T//2], z_goal
            return model.pack(Z, A / 1.02)
        Z_inp, _ = model.solve(make_init(z_init, z_goal), T, prox_inpaint, iters=20, rho=1.0)
        print(f"[3. Frame Inpainting]   Pos MSE: {F.mse_loss(Z_inp[:, :2], Z_test[0, :, :2]).item():.5f}")

        obs_c, obs_r = Z_plan[T//2, :2].clone(), 0.35
        def prox_ood_obs(X):
            Z, A = model.unpack(X, T); Z[0] = z_init; Z[-1] = z_goal
            diff = Z[1:-1, :2] - obs_c
            dist = diff.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            Z[1:-1, :2] = torch.where(dist < obs_r, obs_c + diff / dist * obs_r, Z[1:-1, :2])
            return model.pack(Z, A / 1.02)
        Z_obs, A_obs = model.solve(make_init(z_init, z_goal), T, prox_ood_obs, iters=30, rho=1.0)
        z_exec, min_clr = z_init.clone(), 1e9
        for t in range(T):
            z_exec = true_step(z_exec, A_obs[t])
            if t < T - 1: min_clr = min(min_clr, (z_exec[:2] - obs_c).norm().item() - obs_r)
        print(f"[4. OOD Obstacle Plan]  True-Sim Goal Err: {(z_exec[:2] - z_goal[:2]).norm().item():.4f} | Min Clearance: {min_clr:+.4f}")
