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
| **Laplacian sign convention** | Eq. 5: $L = D - W$, SPD with zero row sums | `kc/interaction_kernel.py` (`InteractionKernel`) & `kc/kc_fast.py:40` (`L[:, idx, idx] = -W.sum(-1)`) | Negated Laplacian; `Cay(-L) = Cay(L)^{-1}`, unitary with identical invariant eigenspace (`ker(L) = span{1}`). Verified in `self_check`. |
| **Kronecker-Cayley identity** | $\operatorname{Cay}(L \otimes I_m) = \operatorname{Cay}(L) \otimes I_m$ | `kc/cayley.py:11-35`, `kc/kc_fast.py:43-50` | Verified to `< 1e-12` in `float64` (`self_check` & `tests/test_kc.py`). |
| **Protocol 1 training objective vs linear momentum** | Per-particle encoder $(x_i, v_i) \mapsto z_i$ + tied linear decoder | `training/nbody_train.py:141`: `F.mse_loss(preds[..., :dim], Ytr[idx])` | Position-only training gives the tied decoder's velocity rows and bias an exact zero direct gradient. The tied model's decoded momentum drift stays below `1e-5` in `self_check`. Option 1 tracks short-horizon velocity MSE and tests direct supervision with `--supervise-vel`. |
| **Batch size discrepancy** | `configs/nbody_egnn.yaml`: `optim: {batch_size: 32, epochs: 200}` | `training/nbody_train.py:138`: hardcoded `range(0, len(Xtr0), 100)` | **AUDIT HOOK #2:** Live training script uses `batch_size=100`, not `32`. Our harness defaults to `100` for upstream parity and adds `--batch-size 32` as a controlled check. |
| **Protocol 2 precision asymmetry & `float32` state truncation** | Sec. 5 / `configs/nbody_egnn.yaml`: KC rollout in `float64` | `training/nbody_train.py:95,154` + `kc/kc_fast.py:40,50` (`rollout(x0, 1000, fp="float64")` solves `Cay(L)` in `cdouble`, then casts `.to(z.dtype)` back to `complex64` with `float32` `L` row sums) | **AUDIT HOOK #3:** Diagonal baselines (`level_b`, `level_c`, `free`, `lru`) run Protocol 2 in `float32`, while even `FastKCCore(..., fp="float64")` keeps latent state `z` in `complex64` and `build_L` row sums in `float32`, explaining why Table 20 KC drift plateaus around `~1e-6` (`2.20e-5` vs `1.36e-4` for `all_fp32` in the seeded 200-step `self_check` zero-mode test, and `< 1e-12` when end-to-end `float64`/`cdouble` in `self_check`) instead of `1e-14`. Our harness supports `--rollout-fp upstream`, `all_fp64`, and `all_fp32`. |
| **Dataset download script & sources** | Uses EGNN `charged`/`gravity` and NRI `spring` (`3000/2000/2000` split) | `data/download_public.sh` prints instructions only (no automated fetch) | **AUDIT HOOK #4:** Pinned the three upstream MIT simulators (`egnn @ e9ca6c0c`, `Steerable-E3-GNN @ 1b95898f`, `NRI @ e63fcb01`) directly in `data/fetch.sh --generate-nbody` with Table 22 reference checks (`charged5_initvel1` 3D, `gravity10_initvel1` 3D CoM, `springs5` 2D). |

---

## 3. Execution Status

- **Offline scaffold, upstream `test_kc.py`, algebraic/gradient `self_check`, and synthetic unit tests:** Completed locally.
- **Table 20/23 sweep and charged seed-42 controls:** see [Paper report](PAPER_REPORT.md) for the completed matrix, benchmarks, and verdict.

### Full dataset and charged seed-42 L4 pilot

Modal 1.6.4 built the pinned Linux Python 3.12 image and ran the detached pilot under app `ap-PgVer7NOR0LGlvK8S82LyM`. Modal cloud runs use `modal.Image.debian_slim(python_version="3.12")` (`modal_app.py:40`, Debian 12 Bookworm with Python 3.12), while `submission.yaml` declares the pinned `python:3.12-bookworm` digest as the local base image. The fit workers reported PyTorch 2.11.0+cu130, CUDA 13.0, and NVIDIA L4. The Windows CLI used `PYTHONUTF8=1` after the initial console encoding error ended the first launch before it created any runtime containers.

**Dataset.** Modal Volume `neurips26-kc-ssm-logs` contains all three `3000/2000/2000` train/validation/test splits under `/data/nbody_full/`. The downloaded manifest matches the JSON printed by the generation job byte for byte. Manifest SHA-256 is `5954ae7d10391390c15bdf9716280ce6cdc80670ede31265ed05f122350e146f`. Each test position and velocity array also matched its manifest hash.

| System | Linear momentum drift, pilot / Table 22 | Angular momentum drift, pilot / Table 22 | Total energy drift, pilot / Table 22 |
|---|---:|---:|---:|
| Charged | 2.0544e-4 / 1.7e-4 | 1.6541e-2 / 1.8e-2 | 0.60787 / 1.26 |
| Gravity | 3.4856e-14 / 4.0e-14 | 7.1703e-14 / 7.9e-14 | 0.28998 / 7.2 |
| Spring | 2.7550e-15 / 3.4e-15 | 1.3308e-14 / 2.4e-14 | 5.3105e-5 / 9.8e-5 |

The pilot measurements average endpoint differences over the first 20 generated test trajectories. Total energy was recomputed using each pinned simulator's energy helper. The manifest stores kinetic-energy drift. Momentum follows the published pattern, with measurable charged drift and near-machine-precision gravity and spring drift. Total-energy parity remains unverified, especially for gravity. The paper does not identify the 20 reference trajectories.

**Six-fit pilot.** `/vol/runs/kc-pilot-v1/pilot-complete.json` records all six charged seed-42 fits. The orchestrator took 1,994.945 s including full dataset generation. The six audits record 998.542 s of combined training and evaluation. Each fit used 200 epochs, batch size 100, position-only supervision, and the upstream rollout precision. Protocol 2 uses the first 256 test trajectories and 1,000 model steps.

| Arm | P2 linear drift, pilot / Table 23 | P2 angular drift, pilot / Table 23 | P1 position MSE | P1 velocity MSE | P1 momentum error vs GT | Train s | Eval s | Total s | Peak CUDA MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `level_b` | 3.04739 / 3.32 | 10.9291 / 11.5 | 0.0569602 | 0.908991 | 2.48784 | 82.462 | 0.403 | 82.865 | 166.674 |
| `level_c` | 3.16384 / 3.13 | 10.4445 / 10.4 | 0.0576621 | 1.06590 | 2.49495 | 127.982 | 0.933 | 128.914 | 166.670 |
| `free` | 3.62688 / 3.56 | 16.8858 / 16.7 | 0.0621681 | 0.908871 | 2.39063 | 93.524 | 0.503 | 94.027 | 166.715 |
| `lru` | 7.57702 / 7.61 | 24.3425 / 24.7 | 0.455995 | 1.98988 | 4.45436 | 88.042 | 0.467 | 88.510 | 166.674 |
| `kc_fd` | 2.26339 / 2.27 | 19.0234 / 18.6 | 0.0425203 | 2.86517 | 7.53315 | 298.340 | 1.745 | 300.085 | 166.918 |
| `kc` | 1.82673e-6 / 1.9e-6 | 1.74342 / 1.77 | 2.75749 | 0.602191 | 2.58607 | 302.265 | 1.877 | 304.142 | 166.704 |

All 12 Table 23 comparisons are within 8.22% of the published seed-42 values. In the tied KC fit, the momentum of the decoded trajectory drifted by 1.83e-6 over 1,000 steps. At the supervised horizon, its mean momentum error against ground truth was 2.586 and its position MSE was the highest among the six arms.

Modal reported USD 0.46041052 in pre-credit app usage (L4 0.27000213, CPU 0.13564004, memory 0.05469170, network egress 0.00007665) for the dataset and pilot. Billing was reconciled by app ID.

| Pre-sweep configuration | Fit-time estimate | Six-slot wall estimate | L4 worker cost estimate |
|---|---:|---:|---:|
| 54 fits, reuse dataset | 2.496 L4 h | 25.17–33.05 min | USD 2.24–2.95 |
| Six fits with velocity supervision | 0.277 L4 h | 5.07–5.94 min | USD 0.25–0.33 |
| Six fits at batch size 32 | 0.866 L4 h | 15.82–16.69 min | USD 0.78–0.86 |
| Six fits with FP64 evaluation | 0.292 L4 h | 5.35–6.23 min | USD 0.26–0.34 |

These scenarios reuse charged seed-42 arm timings. The higher figure includes the pilot's mean excess billed L4 time per fit, 52.50 s. The 54-fit scenario assumes six concurrent L4 slots with longest jobs scheduled first and adds about USD 0.07 for the sweep orchestrator at the longer wall estimate. Velocity supervision assumes unchanged timing, the batch-size scenario scales train time by `94/30` optimizer steps per epoch, and FP64 keeps train time fixed with an illustrative 10× evaluation time. Gravity's ten particles, other seeds, and queueing can change these estimates.

### Option 1 execution and metric conventions

- **Dataset and checkpoints.** The run used the existing `nbody_full` Volume dataset after checking the manifest SHA-256 locally and in the orchestrator. Its six charged seed-42 primary audits reused the six pilot epoch-200 checkpoints. The remaining primary cells trained under the executable configuration of 200 epochs and batch 100. Precision evaluation also reused the charged seed-42 weights.
- **Cloud scheduling.** A six-slot queue front-loaded the estimated longest KC and KC-fd work. The coordinator persisted call IDs, timings and state changes on the Volume. The budget window was 4,500 s across attempts, with a 1,750 s fit deadline and an outer 12-hour Modal orchestrator timeout. Workers committed training checkpoints every 20 epochs and on the final epoch. The first app canceled six calls when zero-timeout polling raised Python's built-in `TimeoutError`. The replacement resumed the same receipt and used its original budget deadline.
- **Precision.** The initial precision batch exposed a default-FP32 phase allocation in Level C distinct from the KC Laplacian and latent casts. A follow-up reran just Level C's FP64 evaluation with an FP64 phase vector and the same charged seed-42 checkpoint. The original Level C FP64 attempt is included in billing.
- **Level C phase dtype provenance.** Twelve Level C audits leave `p2_level_c_phase_dtype` blank because they ran with the default FP32 phases before that field was logged: the nine primary fits in `figures/kc_nbody_per_fit.csv` and the `batch_32`, `supervise_vel` and `all_fp32` controls in `figures/kc_nbody_controls.csv`. The controls `primary` row is the charged seed-42 primary fit and is also blank. The corrected `all_fp64` control logged `torch.float64`. The current `audit_kc.py` logs `torch.float32` for the default path.
- **Scope.** Paper tables use the finite-only geometric mean of per-seed endpoint drift. Code-level spring “energy” is the absolute change in decoded kinetic energy. The two training interventions affect one charged seed. At fixed epochs, batch 32 changes both batch composition and the number of optimizer updates.
- **Center of mass.** The Protocol 1 displacement is anchored to the observed frame 30. The Protocol 2 drift is anchored to the decoded step 0. This distinction preserves visibility into an offset at decoding time even when the learned recurrence freezes the decoded CoM thereafter.
- **Billing and closure.** Modal reported USD 3.31699195 before credits across the three sweep apps: the initial attempt, completed sweep, and Level C reevaluation. Their L4 charges of USD 2.71713393 at USD 0.74/h imply 3.6718 billed L4 hours. Including the dataset and pilot app `ap-PgVer7NOR0LGlvK8S82LyM`, the four-app project total is USD 3.77740247, with L4 charges of USD 2.98713606, or 4.0367 billed L4 hours. `compute.gpu_hours` in `submission.yaml` uses the four-app L4 total. The complete sweep wall interval was 2,380.146 s, including the app restart and correction. All three sweep apps reported zero tasks after stopping, and the container list was empty. All six copied primary checkpoints matched the pilot checkpoint hashes.
- **Static validation.** The official validator returned eight passing gates and zero errors. It used the bundled demo claim list and warned about the anchored claim. Three numerical warnings compare its arithmetic means with the paper's geometric means. The package retains both the exact observations and the recomputed geometric means. The agent trace is linked under `provenance.trace`.
