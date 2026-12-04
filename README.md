# Kronecker–Cayley Stable SSM · N-Body Conservation (`arXiv:2611.02174v2`)

**Status: Scaffolded & offline-verified (GPU dataset generation, L4 Pilot, and Table 20/23 sweep NOT RUN)**

Independent reproduction and code-level audit of *Beyond Unit-Circle Eigenvalues: Invariant Bases for Stable State Space Dynamics* ([arXiv:2611.02174v2](https://arxiv.org/abs/2611.02174v2)), targeting **Table 20 (Page 30)** and **Table 23 (Page 31)**: 1,000-step linear momentum, angular momentum, and spring energy drift across `charged`, `gravity`, and `spring` N-body systems (seeds `42, 43, 44`).

## Pinned Upstream Repositories (All MIT-Licensed)

- **Paper codebase:** [`Jiaqian-Janelle/NeurIPS26-Kronecker-Cayley-Stable-State-Space-Dynamics`](https://github.com/Jiaqian-Janelle/NeurIPS26-Kronecker-Cayley-Stable-State-Space-Dynamics) @ `7591d56f386664f0c52a3775ff05a71bec3ddf83`
- **N-body dataset generators:**
  - `charged5_initvel1` (3D, $N=5$): [`vgsatorras/egnn`](https://github.com/vgsatorras/egnn) @ `e9ca6c0c3e1d30a7598efbd66034121b4af8dccc`
  - `gravity10_initvel1` (3D CoM, $N=10$): [`RobDHess/Steerable-E3-GNN`](https://github.com/RobDHess/Steerable-E3-GNN) @ `1b95898f6f18204b510ae127d7f38cd29f610f4d`
  - `springs5` (2D, $N=5$): [`ethanfetaya/NRI`](https://github.com/ethanfetaya/NRI) @ `e63fcb0144bca60eb1cffed9a94489de928d6c23`

## Static Audit Highlights

1. **Untrained Velocity Readout (`training/nbody_train.py:147`):** Position-only MSE loss leaves the velocity rows of the tied linear decoder (`dec.weight[dim:]`, `dec.bias[dim:]`) with **identically zero gradient**. Conservation of decoded linear momentum under `tied` relies purely on algebraic zero-mode conservation ($\sum_i z_i = \text{const}$), not accurate velocity rollout; our harness logs independent `p1_vel_mse` and supports `--supervise-vel` controls.
2. **Protocol Controls:** Adds explicit controls for batch size (`100` script vs. `32` `configs/nbody_egnn.yaml`) and rollout precision (`upstream` KC-only `float64` vs. uniform `all_fp64` and `all_fp32`).

## Local Setup & Offline Checks

```bash
python -m pip install -r env/requirements.txt
bash data/fetch.sh
bash claims/nbody_conservation/run.sh --mode self_check
PYTHONPATH=data/upstream/kronecker-cayley python -m pytest -v data/upstream/kronecker-cayley/tests/test_kc.py tests/test_kc_audit.py
```

See [NOTES.md](NOTES.md) for the Pass 1–3 audit table and [`modal_app.py`](modal_app.py) for decoupled Modal dataset generation, L4 pilot, and Table 20/23 sweep entrypoints.
