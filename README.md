---
title: Kronecker–Cayley N-body Conservation
sdk: static
license: apache-2.0
tags: [neurips2026-repro, paper-2611.02174]
---

# Kronecker–Cayley Stable SSM · N-Body Conservation (`arXiv:2611.02174v2`)

Independent reproduction and code-level audit of *Beyond Unit-Circle Eigenvalues: Invariant Bases for Stable State Space Dynamics* ([arXiv:2611.02174v2](https://arxiv.org/abs/2611.02174v2)), targeting **Table 20 (Page 30)** and **Table 23 (Page 31)**: 1,000-step linear momentum, angular momentum, and spring energy drift across `charged`, `gravity`, and `spring` N-body systems (seeds `42, 43, 44`).

The [paper report](PAPER_REPORT.md) gives the verdict, comparisons, and charged seed-42 interventions. The [per-fit CSV](figures/kc_nbody_per_fit.csv), [control CSV](figures/kc_nbody_controls.csv), and [billing summary](claims/nbody_conservation/logs/billing_summary.json) provide the underlying values.

## Verdict & Verified Scope

- **Verdict:** `verified` under the pinned upstream protocol across 54 primary runs (3 systems × 6 arms × 3 seeds), plus 12 charged seed-42 training controls and 12 precision evaluations (78 runs and evaluations total; `4.0367 L4 GPU-h`, `$3.7774` recorded Modal billing).
- **Core findings:** All 42 Table 20 geometric means matched within `10.64%` of the paper, and all Table 23 non-finite cells matched. Tied Kronecker–Cayley retained linear momentum drift at `1.59e-6` to `3.51e-6` across systems, but froze decoded center of mass (yielding the worst frame-40 position MSE on every system), and the upstream spring energy metric measures kinetic-energy drift only.

| System & Arm (Table 20, 3-seed geom. mean drift) | Metric | Paper | Reproduced (Modal L4) |
|---|---|---:|---:|
| `charged` — `kc` (tied) | Linear momentum | 2.20e-6 | 2.13e-6 |
| `charged` — `kc_fd` (untied) | Linear momentum | 3.14 | 3.38 |
| `gravity` — `kc` (tied) | Linear momentum | 3.60e-6 | 3.51e-6 |
| `gravity` — `kc_fd` (untied) | Linear momentum | 7.28 | 8.05 |
| `spring` — `kc` (tied) | Linear momentum | 1.60e-6 | 1.59e-6 |
| `spring` — `kc` (tied) | Spring kinetic energy | 0.124 | 0.124 |
| `spring` — `kc_fd` (untied) | Linear momentum | 1.49 | 1.48 |

## Pinned Upstream Repositories (All MIT-Licensed)

- **Paper codebase:** [`Jiaqian-Janelle/NeurIPS26-Kronecker-Cayley-Stable-State-Space-Dynamics`](https://github.com/Jiaqian-Janelle/NeurIPS26-Kronecker-Cayley-Stable-State-Space-Dynamics) @ `7591d56f386664f0c52a3775ff05a71bec3ddf83`
- **N-body dataset generators:**
  - `charged5_initvel1` (3D, $N=5$): [`vgsatorras/egnn`](https://github.com/vgsatorras/egnn) @ `e9ca6c0c3e1d30a7598efbd66034121b4af8dccc`
  - `gravity10_initvel1` (3D CoM, $N=10$): [`RobDHess/Steerable-E3-GNN`](https://github.com/RobDHess/Steerable-E3-GNN) @ `1b95898f6f18204b510ae127d7f38cd29f610f4d`
  - `springs5` (2D, $N=5$): [`ethanfetaya/NRI`](https://github.com/ethanfetaya/NRI) @ `e63fcb0144bca60eb1cffed9a94489de928d6c23`

## Static Audit Highlights

1. Position-only MSE leaves the tied decoder's velocity rows with zero direct gradient. The tied readout maps the invariant latent sum to both decoded total momentum and decoded center of mass. Protocol 1 independently tracks position and velocity accuracy, ground-truth momentum error, and center-of-mass position.
2. The executable batch size is `100`. The upstream config specifies `32`. The controls compare those sizes, direct velocity supervision, and three Protocol 2 precision paths using the same trained weights.
3. The upstream spring energy metric is kinetic-energy drift. The paper's physical interpretation also discusses spring potential energy.

## Local Setup & Offline Checks

```bash
# CPU-only Linux: install the CPU wheel first so pip does not pull the CUDA build.
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0'
python -m pip install -r env/requirements.txt
bash data/fetch.sh
bash claims/nbody_conservation/run.sh --mode self_check
PYTHONPATH=data/upstream/kronecker-cayley python -m pytest -v data/upstream/kronecker-cayley/tests/test_kc.py tests/test_kc_audit.py
```

See [NOTES.md](NOTES.md) for the Pass 1–3 audit table and [`modal_app.py`](modal_app.py) for decoupled Modal dataset generation, L4 pilot, and Table 20/23 sweep entrypoints.

To rebuild the exhibits from the 78 audit JSON files, point `--output-dir` at their common directory. The directory should contain the accepted Option 1 audits.

```bash
bash claims/nbody_conservation/run.sh --mode aggregate \
  --output-dir outputs/nbody --results claims/nbody_conservation/results.json --verdict verified
python claims/nbody_conservation/src/plot_kc_nbody.py --figures-dir figures
```
