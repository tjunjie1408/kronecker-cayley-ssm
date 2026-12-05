# What Kronecker–Cayley conserves in N-body rollouts

Independent reproduction of Tables 20 and 23 in *Beyond Unit-Circle Eigenvalues: Invariant Bases for Stable State Space Dynamics*, arXiv:2611.02174v2. [Paper, pp. 30–31](https://arxiv.org/pdf/2611.02174v2#page=30)

**Verdict — verified for the upstream numerical protocol.** All 42 Table 20 aggregates fall within 11% of the reported values. All 123 finite Table 23 pairs fall within 50%, and the three missing cells occur in the same places. Tied KC reproduces the linear-momentum floor in all three systems. The trajectory and energy interpretations have additional limits described below.

## Experiment

The primary matrix uses charged, gravity, and spring trajectories, six transitions or readouts, and seeds 42–44. The pinned training script uses 200 epochs and batches of 100. Protocol 1 starts at observed frame 30, supervises positions at frames 31–40, and scores position and velocity at frame 40. Protocol 2 advances the learned recurrence 1,000 times on the first 256 test trajectories and compares decoded endpoints. These are distinct evaluation horizons.

For Protocol 1, the predicted and observed CoM displacements both use the same observed frame-30 reference. The reported CoM error compares the two centers at frame 40. Protocol 2 compares the predicted CoM at step 1000 with the **decoded** step-0 CoM. A tied decoder can give a constant decoded center that is already offset from the observed center at initialization.

The dataset manifest matched SHA-256 `5954ae7d10391390c15bdf9716280ce6cdc80670ede31265ed05f122350e146f`. The six charged seed-42 rows use the pilot's epoch-200 checkpoints and were reevaluated to add CoM metrics. All precision variants use the same trained weights. Protocol 1 stays at training precision during those evaluations.

## Results

The tables give measured seeds 42–44, the measured finite-only geometric mean, and the paper's geometric mean. An em dash denotes a non-finite endpoint statistic. The per-fit CSV contains the full-precision observations and paper targets by seed.

### Linear momentum

| System | Arm | 42 | 43 | 44 | GM | Paper GM |
|---|---|---|---|---|---|---|
| charged | level_b | 3.05 | 3.24 | 3.34 | 3.21 | 3.29 |
| charged | level_c | 3.16 | 2.67 | 2.69 | 2.83 | 2.66 |
| charged | free | 3.63 | 4.16 | 5.01e+11 | 1.96e+04 | 1.9e+04 |
| charged | lru | 7.58 | 6.18 | 5.57 | 6.39 | 6.41 |
| charged | kc_fd | 2.26 | 3.61 | 4.71 | 3.38 | 3.14 |
| charged | kc | 1.83e-06 | 2.14e-06 | 2.46e-06 | 2.13e-06 | 2.2e-06 |
| gravity | level_b | 4.11 | 4.26 | 3.81 | 4.06 | 4.06 |
| gravity | level_c | 3.83 | 4.43 | 3.54 | 3.92 | 3.92 |
| gravity | free | — | 3.3 | 6.69e+06 | 4.7e+03 | 4.7e+03 |
| gravity | lru | 4.15 | 4.78 | 5.22 | 4.7 | 4.7 |
| gravity | kc_fd | 6.72 | 9.61 | 8.1 | 8.05 | 7.28 |
| gravity | kc | 2.93e-06 | 4e-06 | 3.7e-06 | 3.51e-06 | 3.6e-06 |
| spring | level_b | 1.21 | 1.38 | 1.16 | 1.25 | 1.25 |
| spring | level_c | 1.03 | 1.66 | 1.46 | 1.36 | 1.36 |
| spring | free | 3.47 | 7.03 | 7.38 | 5.64 | 5.64 |
| spring | lru | 3.93 | 4.44 | 3.13 | 3.79 | 3.79 |
| spring | kc_fd | 0.514 | 2.69 | 2.34 | 1.48 | 1.49 |
| spring | kc | 9.27e-07 | 2.68e-06 | 1.62e-06 | 1.59e-06 | 1.6e-06 |

### Angular momentum

| System | Arm | 42 | 43 | 44 | GM | Paper GM |
|---|---|---|---|---|---|---|
| charged | level_b | 10.9 | 7.58 | 10.4 | 9.52 | 10.4 |
| charged | level_c | 10.4 | 8.15 | 8.05 | 8.81 | 9.1 |
| charged | free | 16.9 | 25.3 | — | 20.7 | 20 |
| charged | lru | 24.3 | 28 | 25.7 | 26 | 26.1 |
| charged | kc_fd | 19 | 13 | 13.8 | 15 | 13.7 |
| charged | kc | 1.74 | 1.37 | 0.765 | 1.22 | 1.22 |
| gravity | level_b | 14.8 | 19.9 | 18 | 17.4 | 17.4 |
| gravity | level_c | 18.3 | 11.6 | 18.4 | 15.7 | 15.7 |
| gravity | free | — | 32.8 | 9.72e+13 | 5.65e+07 | 5.7e+07 |
| gravity | lru | 15.6 | 16 | 47.1 | 22.8 | 22.8 |
| gravity | kc_fd | 17.3 | 25 | 21.9 | 21.2 | 20 |
| gravity | kc | 3.52 | 0.797 | 0.847 | 1.33 | 1.31 |
| spring | level_b | 0.867 | 1.26 | 0.859 | 0.978 | 0.978 |
| spring | level_c | 1.43 | 1.36 | 2.89 | 1.77 | 1.77 |
| spring | free | 3.44 | 2.85 | 22.7 | 6.06 | 6.06 |
| spring | lru | 2.72 | 6.2 | 5.05 | 4.4 | 4.4 |
| spring | kc_fd | 0.741 | 2.6 | 2.12 | 1.6 | 1.6 |
| spring | kc | 0.429 | 0.309 | 0.263 | 0.327 | 0.327 |

### Spring kinetic energy

| System | Arm | 42 | 43 | 44 | GM | Paper GM |
|---|---|---|---|---|---|---|
| spring | level_b | 0.259 | 0.431 | 0.3 | 0.323 | 0.323 |
| spring | level_c | 0.305 | 0.404 | 0.409 | 0.369 | 0.369 |
| spring | free | 5.13 | 17.9 | 21.8 | 12.6 | 12.6 |
| spring | lru | 1.57 | 1.51 | 1.52 | 1.53 | 1.53 |
| spring | kc_fd | 0.143 | 2.78 | 1.9 | 0.91 | 0.927 |
| spring | kc | 0.0928 | 0.222 | 0.0927 | 0.124 | 0.124 |

## Center of mass and causal controls

Tied KC has the highest Protocol 1 position MSE in every system. Its Protocol 2 decoded CoM drift lies between 2.61×10⁻⁷ and 4.11×10⁻⁷ across system-level geometric means. In gravity, the tied KC prediction has a frame-40 CoM error of 0.507 even though the reference CoM moves only 5.82×10⁻⁸. The gravity prediction therefore illustrates an initial CoM offset. Charged and spring also have measurable ground-truth translation at the short horizon. Values below are geometric means across seeds.

| System | Arm | P1 pos. MSE | P1 vel. MSE | P1 momentum error | P1 CoM error | P1 pred. displacement | P1 GT displacement | P2 CoM drift |
|---|---|---|---|---|---|---|---|---|
| charged | kc | 2.79 | 0.492 | 2.13 | 0.797 | 0.637 | 0.208 | 4.11e-07 |
| charged | kc_fd | 0.264 | 4.05 | 6.96 | 0.0999 | 0.136 | 0.208 | 0.0338 |
| gravity | kc | 2.7 | 0.947 | 3.57 | 0.507 | 0.507 | 5.82e-08 | 2.61e-07 |
| gravity | kc_fd | 0.686 | 2.36 | 5.49 | 0.0664 | 0.0664 | 5.82e-08 | 0.0698 |
| spring | kc | 0.344 | 0.185 | 1.5 | 0.366 | 0.195 | 0.2 | 2.74e-07 |
| spring | kc_fd | 0.0524 | 0.545 | 1.94 | 0.0898 | 0.12 | 0.2 | 0.045 |

**Velocity supervision.** Joint position and velocity MSE improves short-horizon velocity MSE across all six arms. Tied KC's velocity MSE falls from 0.602 to 0.274 and its ground-truth momentum error from 2.586 to 0.874. Position MSE stays near 2.77 and decoded CoM drift stays near 4×10⁻⁷. KC-fd reduces both velocity error and momentum drift, with higher position MSE.

**Batch size.** Changing 100 to 32 yields 18,800 instead of 6,000 optimizer updates over 200 epochs. Tied KC keeps its momentum floor and similar position MSE. The free diagonal's linear-momentum endpoint becomes non-finite, despite slightly better short-horizon position MSE. The intervention changes both batching and the update budget.

| Arm | Vel. control P1 vel. MSE | Vel. control P1 pos. MSE | Vel. control P2 momentum drift | Batch 32 P1 pos. MSE | Batch 32 P2 momentum drift |
|---|---|---|---|---|---|
| level_b | 0.909 → 0.17 | 0.057 → 0.0556 | 3.05 → 3.99 | 0.057 → 0.053 | 3.05 → 3.73 |
| level_c | 1.07 → 0.17 | 0.0577 → 0.0567 | 3.16 → 3.33 | 0.0577 → 0.054 | 3.16 → 3.24 |
| free | 0.909 → 0.171 | 0.0622 → 0.0587 | 3.63 → 4.13e+07 | 0.0622 → 0.0541 | 3.63 → — |
| lru | 1.99 → 0.223 | 0.456 → 0.661 | 7.58 → 1.43 | 0.456 → 0.474 | 7.58 → 6.32 |
| kc_fd | 2.87 → 0.139 | 0.0425 → 0.0853 | 2.26 → 0.482 | 0.0425 → 0.0476 | 2.26 → 1.08 |
| kc | 0.602 → 0.274 | 2.76 → 2.77 | 1.83e-06 → 8.97e-07 | 2.76 → 2.72 | 1.83e-06 → 2.04e-06 |

**Precision.** The values below are FP32 / upstream / end-to-end FP64. With unchanged weights, tied KC's linear-momentum drift drops from 1.83×10⁻⁶ upstream to 1.23×10⁻¹⁴ in full FP64. In the same precision change, KC-fd's latent drift drops from 9.42×10⁻⁶ to 7.81×10⁻¹⁴ while its decoded drift stays near 2.26. The diagonal controls retain macroscopic drift across precisions. The precision effect isolates numerical roundoff in the tied KC readout from structural drift in the other readouts.

| Arm | Linear momentum drift | Zero-mode drift | CoM drift |
|---|---|---|---|
| level_b | 3.05 / 3.05 / 3.05 | 13.1 / 13.1 / 13.1 | 1.21 / 1.21 / 1.21 |
| level_c | 3.16 / 3.16 / 3.16 | 13.1 / 13.1 / 13.1 | 0.999 / 0.999 / 0.999 |
| free | 3.63 / 3.63 / 3.63 | 24.3 / 24.3 / 24.3 | 0.95 / 0.95 / 0.95 |
| lru | 7.58 / 7.58 / 7.58 | 23.4 / 23.4 / 23.4 | 1.19 / 1.19 / 1.19 |
| kc_fd | 2.26 / 2.26 / 2.26 | 0.000233 / 9.42e-06 / 7.81e-14 | 0.0344 / 0.0344 / 0.0344 |
| kc | 6.37e-06 / 1.83e-06 / 1.23e-14 | 2.48e-05 / 6.91e-06 / 4.51e-14 | 1.58e-06 / 3.71e-07 / 2.84e-15 |

The Level C `p2_level_c_phase_dtype` column is blank for twelve audits, which ran with the default FP32 phases before that field was logged: the nine primary fits in the per-fit CSV and the `batch_32`, `supervise_vel` and `all_fp32` controls. The controls `primary` row repeats the charged seed-42 primary fit. The corrected `all_fp64` control logged `torch.float64`, and the current harness logs `torch.float32` for the default path.

## Reviewer audit

| Dimension | Evidence and interpretation |
|---|---|
| Mathematical mechanism | A zero-row-sum Laplacian leaves the particle-summed latent unchanged. Since a shared affine readout commutes with summation up to its fixed bias, the same invariant applies to the sums of decoded positions and velocities. The free decoder can break either readout property while preserving the latent invariant. |
| Implementation fidelity | The executable uses batch 100, while the config specifies 32. The upstream rollout uses an FP64 Cayley solve in KC but stores the state in complex64 and constructs the Laplacian in FP32. For a genuinely FP64 Level C diagnostic, the frozen and rotating phases also require an FP64 vector. |
| Statistical scope | Each primary cell has three paired seeds. Controls use charged seed 42. The finite-only geometric mean follows Table 20 and can hide divergent seeds, so the per-seed tables retain missing endpoints explicitly. The 50% relative tolerance is a descriptive comparison threshold for the published aggregates. |
| Physical interpretation | The tied architecture constrains decoded CoM and linear momentum together, although physical CoM can translate at constant nonzero velocity. Position-only training leaves the tied velocity rows with zero direct gradient. The upstream `phys` function emits kinetic energy, while the paper explains the spring energy result using the quadratic potential. The numerical energy comparison therefore concerns the implementation's reported statistic. |

## Evidence

- [Exact per-fit observations and Table 23 targets](figures/kc_nbody_per_fit.csv)
- [Table 20 aggregates](figures/kc_nbody_summary.csv) and [all seed-42 controls](figures/kc_nbody_controls.csv)
- [Conservation and accuracy figure](figures/kc_nbody_pareto.png) and [control figure](figures/kc_nbody_controls.png)
- [Machine-readable results](claims/nbody_conservation/results.json), [scrubbed run logs](claims/nbody_conservation/logs/sweep.log), and [itemized billing](claims/nbody_conservation/logs/billing_summary.json)
