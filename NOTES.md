# Reading Card & Reproduction Audit Notes (`arXiv:2611.02174v2`)

## 1. Pass 1–3 SciML Summary

- **Paper:** *Beyond Unit-Circle Eigenvalues: Invariant Bases for Stable State Space Dynamics* ([arXiv:2611.02174v2](https://arxiv.org/abs/2611.02174v2))
- **Authors:** Jiaqian Zhu, Yang Zhang, Junhua Ding, Xiaowei Yu
- **Upstream Repository:** [`Jiaqian-Janelle/NeurIPS26-Kronecker-Cayley-Stable-State-Space-Dynamics`](https://github.com/Jiaqian-Janelle/NeurIPS26-Kronecker-Cayley-Stable-State-Space-Dynamics) @ `7591d56f386664f0c52a3775ff05a71bec3ddf83` (**MIT License**)
- **Primary Target Claim:** **Table 20 (Page 30) & Table 23 (Page 31)** — 1,000-step N-body rollout conservation across `charged` ($N=5, 3\text{D}$), `gravity` ($N=10, 3\text{D}$), and `spring` ($N=5, 2\text{D}$) over seeds `42, 43, 44`, comparing `KC` (`FastKCCore` + `tied` linear decoder) against `level_b`, `level_c`, `free`, `lru`, and `kc` with an `unconstrained` MLP decoder (`KC-fd`).
- **Core Idea:** Constraining eigenvalues alone ($|d_k| = 1$, Levels B/C or LRU) enforces only norm invariance while allowing summed subspace quantities ($\sum_i z_i$) and coupled modes to drift. Defining $L(z, a)$ as a symmetric zero-row-sum Laplacian over $N$ object slots and advancing $z \mapsto (\operatorname{Cay}(L) \otimes I_m) z$ makes the step unitary while strictly conserving $\sum_i z_i$ and a $2m^2$-dimensional family of Hermitian quadratic forms (Corollary 4). With a shared per-particle linear readout (`tied`), exact latent zero-mode invariance maps directly to exact linear momentum conservation $\Delta P = 0$ over arbitrary horizons.

---

## 2. Pass 3 Formula ↔ Code Audit Table

| Component / Claim | Paper Statement (`arXiv:2611.02174v2`) | Pinned Implementation (`@ 7591d56f`) | Static Audit Finding & Offline Evidence |
|---|---|---|---|
| **Laplacian sign convention** | Eq. 5: $L = D - W$, SPD with zero row sums | `kc/interaction_kernel.py` (`InteractionKernel`) & `kc/kc_fast.py:42` (`L[i,i] = -W.sum(-1)`) | Negated Laplacian; `Cay(-L) = Cay(L)^{-1}`, unitary with identical invariant eigenspace (`ker(L) = span{1}`). Verified in `self_check`. |
| **Kronecker-Cayley identity** | $\operatorname{Cay}(L \otimes I_m) = \operatorname{Cay}(L) \otimes I_m$ | `kc/cayley.py:9-29`, `kc/kc_fast.py:45-51` | Verified to `< 1e-12` in `float64` (`self_check` & `tests/test_kc.py`). |
| **Protocol 1 training objective vs linear momentum** | Per-particle encoder $(x_i, v_i) \mapsto z_i$ + tied linear decoder | `training/nbody_train.py:147`: `F.mse_loss(preds[..., :dim], Ytr[idx])` | **AUDIT HOOK #1 (Confirmed 0.0 gradient):** Training supervises **only position** (`:dim`); the velocity head weights `dec.weight[dim:]` and bias `dec.bias[dim:]` receive **exact `0.0` gradient** (`untrained_vel_weight_max_grad_pos_loss = 0.0`). Even with untrained random velocity weights, `tied` keeps $\|P(T)-P(1)\| \approx 0$ (`< 1e-5` in `self_check`), whereas predictive `p1_vel_mse` is untested upstream. Planned control: `--supervise-vel`. |
| **Batch size discrepancy** | `configs/nbody_egnn.yaml`: `optim: {batch_size: 32, epochs: 200}` | `training/nbody_train.py:144`: hardcoded `range(0, len(Xtr0), 100)` | **AUDIT HOOK #2:** Live training script uses `batch_size=100`, not `32`. Our harness defaults to `100` for upstream parity and adds `--batch-size 32` as a controlled check. |
| **Protocol 2 precision asymmetry & `float32` state truncation** | Sec. 5 / `configs/nbody_egnn.yaml`: KC rollout in `float64` | `training/nbody_train.py:101,160` + `kc/kc_fast.py:42,50` (`rollout(x0, 1000, fp="float64")` solves `Cay(L)` in `cdouble`, then casts `.to(z.dtype)` back to `complex64` with `float32` `L` row sums) | **AUDIT HOOK #3:** Diagonal baselines (`level_b`, `level_c`, `free`, `lru`) run Protocol 2 in `float32`, while even `FastKCCore(..., fp="float64")` keeps latent state `z` in `complex64` and `build_L` row sums in `float32`, explaining why Table 20 KC drift plateaus around `~1e-6` (`2.99e-5` vs `1.91e-4` for `all_fp32`, and `< 1e-12` when end-to-end `float64`/`cdouble` in `self_check`) instead of `1e-14`. Our harness supports `--rollout-fp upstream`, `all_fp64`, and `all_fp32`. |
| **Dataset download script & sources** | Uses EGNN `charged`/`gravity` and NRI `spring` (`3000/2000/2000` split) | `data/download_public.sh` prints instructions only (no automated fetch) | **AUDIT HOOK #4:** Pinned the three upstream MIT simulators (`egnn @ e9ca6c0c`, `Steerable-E3-GNN @ 1b95898f`, `NRI @ e63fcb01`) directly in `data/fetch.sh --generate-nbody` with Table 22 reference checks (`charged5_initvel1` 3D, `gravity10_initvel1` 3D CoM, `springs5` 2D). |

---

## 3. Execution Status (`NOT RUN` for GPU Experiments)

- **Offline scaffold, upstream `test_kc.py`, algebraic/gradient `self_check`, and synthetic unit tests:** Completed locally.
- **Full N-body dataset generation, 6-fit `charged` L4 pilot, and 54-fit Table 20/23 sweep:** **NOT RUN** (pending owner authorization for Modal execution).
