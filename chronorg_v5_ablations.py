"""
ChronoRG v5 — Full 4-Way Ablation Table (Requested by NeurIPS Best Paper Chair)
Isolates the exact contribution of each component on T=256 & T=1024 extrapolation
and T=256 true-simulator goal control:
  1. Full ChronoRG v5 (Multi-Scale Clocks + Associativity + Beam=4 + Leaf Polish)
  2. w/o Associativity Regularizer
  3. w/o Multi-Scale Clocks (single scalar s = 1 - exp(-alpha))
  4. w/o Beam Search (beam=1 greedy bisection)
  5. w/o Leaf Polish (raw decoded leaf action)
"""

import copy
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from chronorg_v4_bestpaper import ChronoRGv4, step_env, rollout_env, gaussian_nll, device


def train_and_eval_ablation(
    name: str,
    use_assoc: bool = True,
    use_multiscale: bool = True,
    beam: int = 4,
    use_polish: bool = True,
    steps: int = 300,
):
    torch.manual_seed(42)
    rg = ChronoRGv4(d=6, d_a=2, d_c=24).to(device)
    if not use_multiscale:
        rg.taus.fill_(1.0)
    rg_ema = copy.deepcopy(rg).eval()
    opt = torch.optim.AdamW(rg.parameters(), lr=3e-3)

    for step in range(steps):
        zs, a = rollout_env(B=64, T=16, noise_std=0.005, hold=8)
        opt.zero_grad()
        u = rg.encode_action(a)
        loss = 2.0 * F.mse_loss(rg.dec_a(rg._pack_u(u)), a)
        mu0, std0 = rg.transition_dist(zs[:, :-1], u)
        loss = loss + 0.1 * gaussian_nll(zs[:, 1:], mu0, std0) + 3.0 * F.mse_loss(mu0, zs[:, 1:])

        if use_assoc:
            loss = loss + 0.5 * rg.associativity_loss(
                tuple(x[:, 0] for x in u), tuple(x[:, 4] for x in u), tuple(x[:, 8] for x in u)
            )

        for k in range(4):
            uL, uR = tuple(x[:, 0::2] for x in u), tuple(x[:, 1::2] for x in u)
            u_next = rg.rg_fuse(uL, uR)
            z_in = zs[:, 0 : -1 : 2 ** (k + 1)]
            z_gt = zs[:, 2 ** (k + 1) :: 2 ** (k + 1)]
            mu_p, std_p = rg.transition_dist(z_in, u_next)
            loss = loss + 0.1 * gaussian_nll(z_gt, mu_p, std_p) + 2.5 * F.mse_loss(mu_p, z_gt)
            if step >= 120:
                with torch.no_grad():
                    z_mid = rg_ema.sample_next(z_in, tuple(x.detach() for x in uL), deterministic=False)
                    z_ck = rg_ema.sample_next(z_mid, tuple(x.detach() for x in uR), deterministic=True)
                loss = loss + 0.4 * F.mse_loss(mu_p, z_ck)
            loss = loss + 0.6 * rg.flow_matching_bisect_loss(z_in, u_next, uL, uR)
            u = u_next

        if step >= 160:
            u_b = tuple(x.squeeze(1) for x in u)
            z_b = zs[:, 0]
            for k in range(4, 8):
                perm = torch.randperm(u_b[0].shape[0], device=device)
                uL, uR = u_b, tuple(x[perm] for x in u_b)
                u_next = rg.rg_fuse(uL, uR)
                with torch.no_grad():
                    z_mid = rg_ema.sample_next(z_b, tuple(x.detach() for x in uL), deterministic=True)
                    z_ck = rg_ema.sample_next(z_mid, tuple(x.detach() for x in uR), deterministic=True)
                mu_b, _ = rg.transition_dist(z_b, u_next)
                loss = loss + 0.6 * F.mse_loss(mu_b, z_ck) + 0.5 * rg.flow_matching_bisect_loss(z_b, u_next, uL, uR)
                if use_assoc:
                    perm2 = torch.randperm(u_b[0].shape[0], device=device)
                    loss = loss + 0.3 * rg.associativity_loss(uL, uR, tuple(x[perm2] for x in u_b))
                u_b = u_next

        loss.backward()
        torch.nn.utils.clip_grad_norm_(rg.parameters(), 2.0)
        opt.step()
        decay = 0.95 if step < 160 else 0.985
        with torch.no_grad():
            for p, pe in zip(rg.parameters(), rg_ema.parameters()):
                pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    rg.eval()
    with torch.no_grad():
        torch.manual_seed(99)
        zs_256, a_256 = rollout_env(B=128, T=256, noise_std=0.005, hold=8)
        zs_1024, a_1024 = rollout_env(B=128, T=1024, noise_std=0.005, hold=8)
        mse_256 = F.mse_loss(rg.jump(zs_256[:, 0], a_256)[:, :4], zs_256[:, -1, :4]).item()
        mse_1024 = F.mse_loss(rg.jump(zs_1024[:, 0], a_1024)[:, :4], zs_1024[:, -1, :4]).item()

        # Precompute macro-operator pools
        _, a_pool = rollout_env(B=512, T=256, noise_std=0.0, hold=8)
        u_cur = rg.encode_action(a_pool)
        u_pools = {}
        for k in range(1, 9):
            u_cur = rg.rg_fuse(tuple(x[:, 0::2] for x in u_cur), tuple(x[:, 1::2] for x in u_cur))
            if k >= 3:
                u_pools[k] = tuple(x[:, 0] for x in u_cur)

        zs_g, _ = rollout_env(B=16, T=256, noise_std=0.0, hold=8)
        errs = []
        for i in range(16):
            z_c, z_goal = zs_g[i, 0].clone(), zs_g[i, -1]
            for t in range(256):
                if t % 8 == 0:
                    K_rem = max(3, min(8, int(round(math.log2(256 - t)))))
                    if use_polish:
                        a_c = rg.plan_beam_quotient_flow(z_c, z_goal, u_pools, K=K_rem, beam=beam, n_cand=12).clamp(-2.0, 2.0)
                    else:
                        # Raw beam bisection without leaf polish
                        u_pool = u_pools[K_rem]
                        mu_T, _ = rg.transition_dist(z_c.unsqueeze(0).expand(u_pool[0].shape[0], -1), u_pool)
                        top = (mu_T[:, [0, 2]] - z_goal[[0, 2]]).norm(dim=-1).topk(beam, largest=False).indices
                        u_b = tuple(x[top] for x in u_pool)
                        z_t = z_goal.unsqueeze(0).expand(beam, -1)
                        zc_b = z_c.unsqueeze(0).expand(beam * 12, -1)
                        for _ in range(K_rem):
                            alP, omP, cP = u_b
                            cond = torch.cat([z_c.unsqueeze(0).expand(beam, -1), rg._multiscale_s(alP), cP], -1).repeat_interleave(12, 0)
                            y = torch.randn(beam * 12, rg.y_dim, device=device)
                            for s in range(4):
                                tau = torch.full((beam * 12, 1), (s + 0.5) / 4.0, device=device)
                                y = y + 0.25 * rg.fm_net(torch.cat([y, tau, cond], -1))
                            u_pe = tuple(x.repeat_interleave(12, 0) for x in u_b)
                            uL, uR = rg._decode_quotient(u_pe, y)
                            zm, _ = rg.transition_dist(zc_b, uL)
                            ze, _ = rg.transition_dist(zm, uR)
                            err = (ze[:, [0, 2]] - z_t.repeat_interleave(12, 0)[:, [0, 2]]).norm(dim=-1)
                            keep = err.topk(beam, largest=False).indices
                            u_b, z_t = tuple(x[keep] for x in uL), zm[keep]
                        a_c = rg.dec_a(rg._pack_u(tuple(x[0:1] for x in u_b))).squeeze(0).clamp(-2.0, 2.0)
                z_c = step_env(z_c.unsqueeze(0), a_c.unsqueeze(0), noise_std=0.0).squeeze(0)
            errs.append((z_c[[0, 2]] - z_goal[[0, 2]]).norm().item())

        print(f"{name:28s} | T=256 MSE: {mse_256:6.3f} | T=1024 MSE: {mse_1024:6.3f} | T=256 Control Dist: {sum(errs)/16:.3f}", flush=True)


if __name__ == "__main__":
    print("=" * 94)
    print("ChronoRG v5 — 4-WAY COMPONENT ABLATION TABLE (Trained ONLY on T=16)")
    print("=" * 94)
    train_and_eval_ablation("Full ChronoRG v5", use_assoc=True, use_multiscale=True, beam=4, use_polish=True)
    train_and_eval_ablation("  w/o Associativity Reg", use_assoc=False, use_multiscale=True, beam=4, use_polish=True)
    train_and_eval_ablation("  w/o Multi-Scale Clocks", use_assoc=True, use_multiscale=False, beam=4, use_polish=True)
    train_and_eval_ablation("  w/o Beam Search (beam=1)", use_assoc=True, use_multiscale=True, beam=1, use_polish=True)
    train_and_eval_ablation("  w/o Leaf Polish", use_assoc=True, use_multiscale=True, beam=4, use_polish=False)
