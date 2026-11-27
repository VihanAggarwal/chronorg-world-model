# Theoretical Analysis & Positioning of `BE-LGN` and `CC-AMD` (Cerebellar-Cortical Awake Mirror Micro-Dreaming)

This document provides a rigorous, non-overclaimed mathematical treatment of **Bayesian-Evidence Laplace-Gauss-Newton Subspace Adaptation (`BE-LGN`)** and **Cerebellar-Cortical Awake Mirror Micro-Dreaming (`CC-AMD`)**, explicitly addressing model approximation bias, geometric vs. distributional manifold preservation, OOD value hallucination in standard RL dreaming, and exact positioning relative to prior literature.

---

## 1. Explicit Positioning Against Prior Literature

`BE-LGN` and `CC-AMD` are **compositions and latent-space adaptations of established primitives** from adaptive control, sim-to-real transfer, Bayesian model selection, and computational motor neuroscience—not standalone mathematical primitives from scratch:
1. **Model-Reference Adaptive Control (MRAC) & Inverse-Dynamics Sim-to-Real** (*Whitaker, 1958; Landau, 1979; Ioannou & Sun, 1996; Christiano et al., 2016 [arXiv:1610.03518]; Hanna & Stone, 2017 [Grounded Action Transformation]*): Querying a nominal reference model for a desired trajectory and adapting actions so the perturbed plant tracks the nominal reference is classical MRAC, brought into deep RL sim-to-real by Christiano et al. (2016) (1-step learned inverse dynamics) and Hanna & Stone (2017) (action grounding). `Mirror-Dream` (`CMD`) instantiates multi-step latent/proprioceptive MRAC via pathwise differentiation through `tanh`-saturated rollouts inside an online-adapted ensemble world model.
2. **Bayesian Occam's Razor, Subspace Laplace & Conformal Change Detection** (*MacKay, 1992; Vovk et al., 2005; Volkhonskiy et al., 2017; Immer et al., 2021; Daxberger et al., 2021*): Classical marginal-likelihood model selection penalizes parameter dimension via the Laplace log-determinant. Here it is applied to heteroscedastic ensemble-whitened multi-step latent rollouts, with decision thresholds calibrated via split-conformal quantiles on held-out nominal trajectories to account for neural model misspecification.
3. **Fault-Tolerant Control & Pseudoinverse Control Reallocation** (*Zhang & Jiang, 2008; Johansen & Fossen, 2013*): Classical control reallocation estimates an actuator effectiveness matrix $M$ and applies $M^\dagger u_{\text{nom}}$. Note an important structural caveat: because $\mathcal{M}_1$ explicitly parameterizes linear input transformations $a \mapsto (I + A_a)a$, its strong gains on rotated/cross-coupled actuators (`Cross-Coupled 35°`) reflect a direct structural match to the fault family rather than general nonlinear adaptation.
4. **Anchored Fine-Tuning, Online Model-Based Adaptation & Two-State Motor Learning** (*Wolpert, Miall & Kawato, 1998; Smith, Ghazizadeh & Shadmehr, 2006; Kirkpatrick et al., 2017 [EWC]; Li et al., 2018 [L2-SP]; Nagabandi et al., 2019; Kumar et al., 2021 [RMA]*): Pairing fast actuator coordinate alignment with slow prior-anchored (`L2-SP` / MAP) dynamics updates mirrors Smith et al.'s (2006) two-state fast/slow cerebellar model. Unlike RMA or meta-RL (Nagabandi et al., 2019), we study single-task nominal models without multi-physics meta-training, though online MPC over adapted models and RMA remain important missing baselines for future comparison.

---

## 2. Remark 1 (Geometric vs. Distributional Latent Manifold Preservation)

Let $z_t = h_\theta(s_t) \in \mathcal{M}_{\text{geom}}$ denote the output of a normalized latent encoder—either the product of probability simplices $(\Delta^{V-1})^G$ (`SimNorm` in TD-MPC2) or the LayerNorm hypersphere $\sqrt{d_z}\,\mathbb{S}^{d_z-1}$.

* **Geometric Preservation (Exact):** Because every hypothesis $\mathcal{M}_k$ perturbs inputs, hidden activations, or pre-normalization logits *prior* to the terminal projection $\Pi_{\mathcal{M}_{\text{geom}}}$, every adapted multi-step rollout satisfies $\hat{z}_{t+h} \in \mathcal{M}_{\text{geom}}$ identically.
* **Distributional Caveat (Why Nominal Calibration & Reference Tracking Matter):** Frozen reward, value, and continuation heads $(R_\theta, V_\theta, c_\theta)$ are calibrated only on the *empirical nominal data submanifold* $\mathcal{M}_{\text{data}} \subsetneq \mathcal{M}_{\text{geom}}$. Even a perturbation that lowers 1-step latent MSE on a short nominal window by fitting local approximation bias can push $H$-step rollouts off $\mathcal{M}_{\text{data}}$, degrading value estimates $V_\theta(\hat{z}_{t+H})$ and continuation predictions $c_\theta(\hat{z}_{t+H})$.

---

## 3. Proposition 1 (Split-Conformal Nominal Gate Under Misspecified Learned Models)

Let $\tilde{r} = \Sigma_{\text{het}}^{-1/2}(z_{\text{targ}} - f_\theta^{(k\text{-step})}(z, a))$ denote the heteroscedastic ensemble-whitened $k$-step rollout residual over an $N$-step online window $\mathcal{W}_N$, where $\Sigma_{\text{het}}(z, a) = k\Sigma_0 + c_{\text{ens}}\operatorname{Var}_m(d_{\theta_m}^{(k\text{-step})}(z, a))$ down-weights nominal contact-impact uncertainty. Let $\tilde{J}_k = \Sigma_{\text{het}}^{-1/2} J_{\xi_k} \Lambda_k^{-1/2} = U S V^\top$ be the thin SVD of subspace $\mathcal{M}_k$ ($p_k$ parameters) with singular values $s_1, \dots, s_{p_k}$ and projections $y_j = u_j^\top \tilde{r}$. At nominal variance scale $\tau_0$, the Laplace Log-Bayes-Factor statistic is:
$$\Delta\mathcal{L}_k(\mathcal{W}_N) = \frac{1}{2}\sum_{j=1}^{p_k} \left[\frac{x_j}{1+x_j}\frac{y_j^2}{\tau_0} - \log(1+x_j)\right], \qquad x_j = \frac{s_j^2}{\tau_0}.$$

1. **Well-Specified Null ($\xi^* = 0$, zero approximation bias):** If $\mathbb{E}[y_j^2] \le \tau_0$, then since $\frac{x}{1+x} - \log(1+x) < 0$ strictly for all $x > 0$ (MacKay, 1992), $\mathbb{E}[\Delta\mathcal{L}_k] < 0$.
2. **Misspecified Learned World Model (Non-Zero Nominal Approximation Bias $b_\theta(z,a) \neq 0$):** In any finite-capacity neural world model, nominal residuals decompose as $\tilde{r} = \tilde{b}_\theta + \tilde{\epsilon}$, so $\mathbb{E}_{\mathcal{E}_0}[y_j^2] = \mu_{0,j}^2 + \tau_0 \ge \tau_0$, which can make $\Delta\mathcal{L}_k(\mathcal{W}_N) > 0$ on nominal trajectories. Furthermore, contact-impact spikes inflate both actuator ($\mathcal{M}_1$) and internal ($\mathcal{M}_2, \mathcal{M}_3$) log-evidences simultaneously, partially cancelling in the structural contrast $\Delta\mathcal{L}_{\text{act}}(\mathcal{W}_N) = \Delta\mathcal{L}_1(\mathcal{W}_N) - \max(0, \Delta\mathcal{L}_2(\mathcal{W}_N), \Delta\mathcal{L}_3(\mathcal{W}_N))$.
3. **Split-Conformal Nominal Gate (Distribution-Match Requirement):** Let $\{\mathcal{W}_N^{(m)}\}_{m=1}^M$ be $M$ held-out nominal rollout windows on $\mathcal{E}_0$, and define:
   $$\hat{\eta}_{1-\alpha} = \operatorname{Quantile}_{\lceil(1-\alpha)(M+1)\rceil / M}\!\left(\left\{S(\mathcal{W}_N^{(m)})\right\}_{m=1}^M\right).$$
   By exchangeability (Vovk et al., 2005), triggering reallocation when $S(\mathcal{W}_N) > \hat{\eta}_{1-\alpha}$ bounds the nominal false-trigger rate at $\le \alpha$ *provided the online policy induces the same window distribution as calibration*. **Important empirical caveat:** when `BE-LGN` is combined with an online-updating policy (`Mirror-Dream`), policy updates break strict exchangeability on higher-DOF systems (`Walker2d-v5`, $d_a = 6$), causing non-zero `M1` false triggers (`7` windows across 5 seeds) whereas `BE-LGN (No Dreaming)` maintains `0` false `M1` triggers across all three environments.

---

## 4. Theorem 2 (Bias–Variance–Pooling Decomposition Across Adaptation Subspaces)

Suppose under a shifted environment $\mathcal{E}$, the true whitened transition shift over distribution $\mathcal{P}_{\mathcal{E}}$ is $\delta^*(z, a) \in \mathbb{R}^{d}$, and consider linearized subspace $\mathcal{M}_k$ with Jacobian $J_k(z, a) \in \mathbb{R}^{d \times p_k}$, prior precision $\Lambda_k$, and effective dimension $d_{\text{eff}}(\mathcal{M}_k) = \sum_{j=1}^{p_k} \frac{s_j^2}{s_j^2 + \tau_{\text{eff}}}$.

Under fixed-design sub-Gaussian noise with effective independent sample count $N_{\text{eff}} = N / \tau_{\text{AR1}}$, the whitened excess prediction risk of the Laplace MAP estimator $\hat{\xi}_k$ decomposes into **Approximation Bias + Prior Shrinkage Bias + Estimation Variance**:
$$\mathbb{E}\!\left[\|\delta^* - J_k \hat{\xi}_k\|_2^2\right] \;\lesssim\; \underbrace{\inf_{\xi \in \mathbb{R}^{p_k}} \mathbb{E}\!\left[\|\delta^* - J_k \xi\|_2^2\right]}_{\text{Subspace Approximation Bias } \mathcal{B}_k^2} \;+\; \underbrace{\frac{\tau_{\text{eff}} \|\xi_k^{\text{opt}}\|_{\Lambda_k}^2}{N_{\text{eff}} \cdot d}}_{\text{Prior Shrinkage Bias}} \;+\; \underbrace{\frac{\tau_{\text{eff}} \, d_{\text{eff}}(\mathcal{M}_k)}{N_{\text{eff}} \cdot d}}_{\text{Pooled Estimation Variance}}.$$

**Key Consequences (Explaining Both Wins and Failure Modes):**
1. **Multi-Output Pooling ($1/d$ Variance Reduction):** Subspaces $\mathcal{M}_1$ ($p_1 = d_a^2$) and $\mathcal{M}_2$ ($p_2 = K$) share a single low-dimensional vector across all $d$ output coordinates simultaneously, dividing estimation variance by $N_{\text{eff}} d$, whereas unconstrained Last-Layer BLR fits $d_h$ parameters independently per output coordinate ($p_{\text{BLR}} = d_h d$).
2. **When Approximation Bias $\mathcal{B}_k^2$ Dominates:** Discontinuous contact-mode shifts (such as `Hopper-v5` icy friction `0.25x`) have large $\mathcal{B}_k^2$ across all smooth nominal tangent subspaces.

---

## 5. Remark 2 (Latent Multi-Step MRAC / Inverse-Dynamics View of Mirror Dreaming & Its Failure Modes)

Consider a nominal forward model $f_0$, decoder $D_\theta$, and nominal habit $\pi_0(z)$, alongside an online-adapted forward model $\hat{f}$ and residual-modulated policy $\pi_\omega(z) = \tanh(\operatorname{atanh}(\pi_{\text{base}}(z)) + \Delta u_\omega(z))$ initialized at $\Delta u_0(z) \equiv 0$.

1. **Why Online Scalar Value-Maximizing Imagination (`Dreamer` / `R+V`) Degrades:** Because nominal expert datasets under-sample falling states, learned value and continuation heads $(\hat{V}_\theta, \hat{c}_\theta)$ exhibit optimistic out-of-distribution extrapolation outside the nominal gait tube, causing online gradient ascent on scalar imagined return $\hat{G}_{\hat{f}}(\pi_\omega)$ to lose `-33%` to `-50%` return even on unshifted Nominal dynamics across `Hopper-v5`, `Walker2d-v5`, and `HalfCheetah-v5`.
2. **Latent MRAC Objective & Trivial Nominal Stationarity:** Minimizing the $L$-step reference-tracking discrepancy (a latent multi-step analogue of MRAC [Landau, 1979] and Christiano et al. [2016]):
   $$\mathcal{L}_{\text{CMD}}(\omega; z_0, \hat{f}) = \frac{1}{L}\sum_{h=1}^{L} \gamma^{h-1} \Big[ \|\Sigma_z^{-1/2}(\hat{z}_h(\omega) - z^{\text{ref}}_h)\|_2^2 + \|D_\theta(\hat{z}_h(\omega)) - D_\theta(z^{\text{ref}}_h)\|_2^2 + \lambda_u \|\Delta u_\omega(\hat{z}_{h-1})\|_2^2 \Big]$$
   trivially satisfies $\mathcal{L}_{\text{CMD}}(0; z_0, f_0) = 0$ and $\nabla_\omega \mathcal{L}_{\text{CMD}}(0; z_0, f_0) = \mathbf{0}$ whenever $\hat{f} = f_0$ and $\pi_{\text{base}} = \pi_0$. For $L=1$ linearized around $a_0 = \pi_0(z_0)$ under shift $\hat{f} = f_0 + \delta_{\text{phys}}$, the optimal action step reduces to damped Gauss-Newton inverse dynamics $\Delta a_0^* = -(J_a^\top W J_a + \tilde{\lambda}_u I)^{-1} J_a^\top W \, \delta_{\text{phys}}(z_0, a_0)$.
3. **Why Reference Tracking Is Not Universally Optimal (Explaining `HalfCheetah-v5` & `Walker2d-v5`):** When the nominal gait is already bang-bang torque-saturated (`HalfCheetah-v5` at `515` return) or when heavier gravity/loads make the unshifted nominal trajectory physically unreachable within $[-1, 1]^{d_a}$, forcing the adapted system to chase an infeasible nominal reference trajectory degrades sprinting speed relative to keeping the base reflex policy fixed (`BE-LGN No-Dream`).
