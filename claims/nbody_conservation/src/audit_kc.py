"""Independent reproduction and audit harness for Kronecker-Cayley N-body conservation (arXiv:2611.02174v2)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCHEMA_VERSION = "kc_nbody_audit/v1"
PAPER_ID = "2611.02174"
CLAIM_ID = "2611.02174/nbody_conservation"
UPSTREAM_SHA = "7591d56f386664f0c52a3775ff05a71bec3ddf83"

REPO_ROOT = Path(__file__).resolve().parents[3]
UPSTREAM_KC_DIR = REPO_ROOT / "data" / "upstream" / "kronecker-cayley"

ARM_SPECS: dict[str, dict[str, str]] = {
    "level_b": {"arm": "level_b", "decoder": "tied", "paper_label": "B"},
    "level_c": {"arm": "level_c", "decoder": "tied", "paper_label": "C"},
    "free": {"arm": "free", "decoder": "tied", "paper_label": "free"},
    "lru": {"arm": "lru", "decoder": "tied", "paper_label": "LRU"},
    "kc_fd": {"arm": "kc", "decoder": "unconstrained", "paper_label": "KC-fd"},
    "kc": {"arm": "kc", "decoder": "tied", "paper_label": "KC"},
}

SYSTEMS = ("charged", "gravity", "spring")
SEEDS = (42, 43, 44)

# Reference tables from arXiv:2611.02174v2 (Table 20, Table 22, Table 23).
TABLE20_PAPER: dict[str, dict[str, dict[str, float]]] = {
    "linmom": {
        "charged": {"level_b": 3.29, "level_c": 2.66, "free": 1.9e4, "lru": 6.41, "kc_fd": 3.14, "kc": 2.2e-6},
        "gravity": {"level_b": 4.06, "level_c": 3.92, "free": 4.7e3, "lru": 4.70, "kc_fd": 7.28, "kc": 3.6e-6},
        "spring": {"level_b": 1.25, "level_c": 1.36, "free": 5.64, "lru": 3.79, "kc_fd": 1.49, "kc": 1.6e-6},
    },
    "angmom": {
        "charged": {"level_b": 10.4, "level_c": 9.10, "free": 20.0, "lru": 26.1, "kc_fd": 13.7, "kc": 1.22},
        "gravity": {"level_b": 17.4, "level_c": 15.7, "free": 5.7e7, "lru": 22.8, "kc_fd": 20.0, "kc": 1.31},
        "spring": {"level_b": 0.978, "level_c": 1.77, "free": 6.06, "lru": 4.40, "kc_fd": 1.60, "kc": 0.327},
    },
    "energy": {
        "spring": {"level_b": 0.323, "level_c": 0.369, "free": 12.6, "lru": 1.53, "kc_fd": 0.927, "kc": 0.124},
    },
}

TABLE23_PAPER: dict[str, dict[str, dict[str, list[float | None]]]] = {
    "linmom": {
        "charged": {
            "level_b": [3.32, 3.13, 3.42],
            "level_c": [3.13, 2.31, 2.61],
            "free": [3.56, 4.00, 5.1e11],
            "lru": [7.61, 6.24, 5.55],
            "kc_fd": [2.27, 4.31, 3.15],
            "kc": [1.9e-6, 2.1e-6, 2.6e-6],
        },
        "gravity": {
            "level_b": [4.11, 4.26, 3.81],
            "level_c": [3.83, 4.43, 3.54],
            "free": [None, 3.30, 6.7e6],
            "lru": [4.15, 4.78, 5.22],
            "kc_fd": [6.25, 7.74, 7.96],
            "kc": [3.0e-6, 4.3e-6, 3.5e-6],
        },
        "spring": {
            "level_b": [1.21, 1.38, 1.16],
            "level_c": [1.03, 1.66, 1.46],
            "free": [3.47, 7.03, 7.38],
            "lru": [3.93, 4.44, 3.13],
            "kc_fd": [0.514, 2.69, 2.38],
            "kc": [8.6e-7, 2.5e-6, 1.8e-6],
        },
    },
    "angmom": {
        "charged": {
            "level_b": [11.5, 8.84, 10.9],
            "level_c": [10.4, 9.28, 7.82],
            "free": [16.7, 24.0, None],
            "lru": [24.7, 28.0, 25.7],
            "kc_fd": [18.6, 14.0, 9.89],
            "kc": [1.77, 1.37, 0.753],
        },
        "gravity": {
            "level_b": [14.8, 19.9, 18.0],
            "level_c": [18.3, 11.6, 18.4],
            "free": [None, 32.8, 9.7e13],
            "lru": [15.6, 16.0, 47.1],
            "kc_fd": [16.3, 22.1, 22.3],
            "kc": [3.53, 0.757, 0.846],
        },
        "spring": {
            "level_b": [0.867, 1.26, 0.859],
            "level_c": [1.43, 1.36, 2.89],
            "free": [3.44, 2.85, 22.7],
            "lru": [2.72, 6.20, 5.05],
            "kc_fd": [0.741, 2.60, 2.12],
            "kc": [0.429, 0.309, 0.263],
        },
    },
    "energy": {
        "spring": {
            "level_b": [0.259, 0.431, 0.300],
            "level_c": [0.305, 0.404, 0.409],
            "free": [5.13, 17.9, 21.8],
            "lru": [1.57, 1.51, 1.52],
            "kc_fd": [0.143, 2.78, 2.00],
            "kc": [0.0928, 0.222, 0.0927],
        },
    },
}

TABLE22_PAPER: dict[str, dict[str, tuple[float, float | None]]] = {
    "charged": {"energy": (1.26, 0.69), "linmom": (1.7e-4, 1.05), "angmom": (0.018, 1.47)},
    "gravity": {"energy": (7.2, 13.0), "linmom": (4.0e-14, None), "angmom": (7.9e-14, 6.58)},
    "spring": {"energy": (9.8e-5, 0.63), "linmom": (3.4e-15, 1.09), "angmom": (2.4e-14, 0.43)},
}


def ensure_upstream_on_path() -> Path:
    """Add the pinned build-time upstream repo to sys.path."""
    if not UPSTREAM_KC_DIR.is_dir():
        raise FileNotFoundError(
            f"Missing pinned upstream checkout at {UPSTREAM_KC_DIR}. Run data/fetch.sh first."
        )
    s = str(UPSTREAM_KC_DIR)
    if s not in sys.path:
        sys.path.insert(0, s)
    return UPSTREAM_KC_DIR


def canonical_arm_key(arm: str, decoder: str) -> str:
    """Map (arm, decoder) to canonical ARM_SPECS key."""
    if arm == "kc" and decoder == "unconstrained":
        return "kc_fd"
    if arm in ARM_SPECS and ARM_SPECS[arm]["decoder"] == decoder:
        return arm
    raise ValueError(f"Unsupported arm/decoder combination: arm={arm!r}, decoder={decoder!r}")


def finite_geometric_mean(values: list[float | None]) -> tuple[float | None, int, int]:
    """Compute geometric mean over finite positive values (preserving Table 20 '*' semantics)."""
    valid = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n_tot = len(values)
    n_fin = len(valid)
    if n_fin == 0:
        return None, 0, n_tot
    if any(v <= 0.0 for v in valid):
        return 0.0, n_fin, n_tot
    return math.exp(sum(math.log(v) for v in valid) / n_fin), n_fin, n_tot


def _safe_float(val: float) -> float | None:
    f = float(val)
    return f if math.isfinite(f) else None


def _peak_rss_mib() -> float | None:
    try:
        import resource

        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(raw) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(raw) / 1024.0
    except Exception:  # noqa: BLE001
        return None


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def run_self_check() -> dict[str, Any]:
    """Verify KC algebraic invariants, zero-grad untrained velocity head, and precision bounds."""
    ensure_upstream_on_path()
    from kc.kc_fast import FastKCCore
    from kc.transition import KroneckerCayley, cayley
    from training.nbody_train import Model as UpstreamModel, phys as compute_phys

    rng = torch.Generator().manual_seed(0)

    # 1. Unitarity and Kronecker identity in float64.
    B, N, m = 3, 5, 8
    raw = torch.randn(B, N, N, dtype=torch.float64, generator=rng)
    L_sym = 0.5 * (raw + raw.transpose(-1, -2))
    W = L_sym.clone()
    idx = torch.arange(N)
    W[:, idx, idx] = 0.0
    L_lap = W.clone()
    L_lap[:, idx, idx] = -W.sum(dim=-1)

    U = cayley(L_lap)
    ident = torch.eye(N, dtype=torch.cdouble).expand_as(U)
    unitary_err = float((U.conj().transpose(-1, -2) @ U - ident).abs().max().item())

    Im = torch.eye(m, dtype=torch.float64)
    L_kron = torch.kron(L_lap[0], Im).unsqueeze(0)
    lhs = cayley(L_kron)[0]
    rhs = torch.kron(U[0].contiguous(), Im.to(torch.cdouble))
    kron_err = float((lhs - rhs).abs().max().item())

    # 2. FastKCCore zero-mode preservation: upstream float32-state/float64-solve vs all-float32 vs true float64.
    torch.manual_seed(0)
    core = FastKCCore(N * m, N, action_dim=4, solve_fp="float32").eval()
    z0 = torch.complex(
        torch.randn(8, N * m, dtype=torch.float32, generator=rng),
        torch.randn(8, N * m, dtype=torch.float32, generator=rng),
    )
    a0 = torch.zeros(8, 4, dtype=torch.float32)

    def _roll_zero_mode(mod: Any, z_init: torch.Tensor, a_in: torch.Tensor, fp_mode: str, steps: int = 200) -> float:
        z = z_init.clone()
        q0 = z.reshape(z.shape[0], N, m).sum(dim=1)
        with torch.no_grad():
            for _ in range(steps):
                z = mod.cayley(z, mod.build_L(z, a_in), fp=fp_mode)
        qT = z.reshape(z.shape[0], N, m).sum(dim=1)
        return float((qT - q0).abs().max().item())

    zmode_err_fp64 = _roll_zero_mode(core, z0, a0, "float64", steps=200)
    zmode_err_fp32 = _roll_zero_mode(core, z0, a0, "float32", steps=200)

    core_d = FastKCCore(N * m, N, action_dim=4, solve_fp="float64").eval().double()
    core_d.load_state_dict({k: v.double() for k, v in core.state_dict().items()})
    zmode_err_true_fp64 = _roll_zero_mode(core_d, z0.to(torch.cdouble), a0.double(), "float64", steps=200)

    # 3. Direct KroneckerCayley step norm check.
    kc_op = KroneckerCayley(N, m)
    z_d = z0.to(torch.cdouble)
    z_next_d = kc_op(z_d, L_lap[0:1].expand(8, -1, -1))
    kc_zmode_err = float(
        (z_next_d.reshape(8, N, m).sum(dim=1) - z_d.reshape(8, N, m).sum(dim=1)).abs().max().item()
    )

    # 4. Audit Hook #1: Upstream position-only loss leaves tied decoder velocity weights untrained.
    dim = 3
    torch.manual_seed(42)
    m_pos = UpstreamModel("kc", N=N, dim=dim, m=m, decoder="tied")
    x0 = torch.randn(4, N, 2 * dim)
    target = torch.randn(4, 2, N, 2 * dim)
    preds, _ = m_pos.rollout(x0, 2)
    loss_pos = F.mse_loss(preds[..., :dim], target[..., :dim])
    m_pos.zero_grad()
    loss_pos.backward()

    vel_w_grad_pos_only = float(m_pos.dec.weight.grad[dim:, :].abs().max().item())
    vel_b_grad_pos_only = float(m_pos.dec.bias.grad[dim:].abs().max().item())
    pos_w_grad_pos_only = float(m_pos.dec.weight.grad[:dim, :].abs().max().item())

    torch.manual_seed(42)
    m_vel = UpstreamModel("kc", N=N, dim=dim, m=m, decoder="tied")
    preds_v, _ = m_vel.rollout(x0, 2)
    loss_full = F.mse_loss(preds_v, target)
    m_vel.zero_grad()
    loss_full.backward()
    vel_w_grad_supervised = float(m_vel.dec.weight.grad[dim:, :].abs().max().item())

    # 5. Audit Hook #3: Tied linear decoder keeps momentum conserved even before training; free decoder breaks it.
    torch.manual_seed(42)
    m_tied = UpstreamModel("kc", N=N, dim=dim, m=m, decoder="tied").eval()
    m_free = UpstreamModel("kc", N=N, dim=dim, m=m, decoder="unconstrained").eval()
    with torch.no_grad():
        _, lats_t = m_tied.rollout(x0, 200, fp="float64")
        d0_t, dT_t = m_tied.decode(lats_t[0]), m_tied.decode(lats_t[-1])
        _, p0_t, _ = compute_phys(d0_t[..., :dim], d0_t[..., dim:])
        _, pT_t, _ = compute_phys(dT_t[..., :dim], dT_t[..., dim:])
        tied_p_drift = float((pT_t - p0_t).norm(dim=-1).mean().item())

        _, lats_f = m_free.rollout(x0, 200, fp="float64")
        d0_f, dT_f = m_free.decode(lats_f[0]), m_free.decode(lats_f[-1])
        _, p0_f, _ = compute_phys(d0_f[..., :dim], d0_f[..., dim:])
        _, pT_f, _ = compute_phys(dT_f[..., :dim], dT_f[..., dim:])
        free_p_drift = float((pT_f - p0_f).norm(dim=-1).mean().item())

    passed = (
        unitary_err < 1e-12
        and kron_err < 1e-12
        and kc_zmode_err < 1e-12
        and zmode_err_true_fp64 < 1e-11
        and zmode_err_fp64 < 1e-4
        and zmode_err_fp64 < zmode_err_fp32
        and vel_w_grad_pos_only == 0.0
        and vel_b_grad_pos_only == 0.0
        and pos_w_grad_pos_only > 0.0
        and vel_w_grad_supervised > 0.0
        and tied_p_drift < 1e-5
        and free_p_drift > 1e-2
    )

    return {
        "schema": "kc_self_check/v1",
        "upstream_sha": UPSTREAM_SHA,
        "unitary_max_err": unitary_err,
        "kronecker_identity_max_err": kron_err,
        "kc_step_zero_mode_max_err_fp64": kc_zmode_err,
        "fast_kc_200steps_zmode_err_true_fp64": zmode_err_true_fp64,
        "fast_kc_200steps_zmode_err_fp64": zmode_err_fp64,
        "fast_kc_200steps_zmode_err_fp32": zmode_err_fp32,
        "untrained_vel_weight_max_grad_pos_loss": vel_w_grad_pos_only,
        "untrained_vel_bias_max_grad_pos_loss": vel_b_grad_pos_only,
        "pos_weight_max_grad_pos_loss": pos_w_grad_pos_only,
        "vel_weight_max_grad_supervised_loss": vel_w_grad_supervised,
        "tied_decoder_200step_linmom_drift": tied_p_drift,
        "unconstrained_decoder_200step_linmom_drift": free_p_drift,
        "passed": passed,
    }


def com_distance(left: torch.Tensor, right: torch.Tensor) -> float | None:
    """Mean per-trajectory distance between particle-averaged positions."""
    return _safe_float((left.mean(dim=1) - right.mean(dim=1)).norm(dim=-1).mean().item())


def run_fit(
    *,
    output_dir: Path,
    system: str,
    arm: str,
    decoder: str,
    seed: int,
    data_root: Path,
    epochs: int = 200,
    batch_size: int = 100,
    supervise_vel: bool = False,
    rollout_fp: str = "upstream",
    rollout_steps: int = 1000,
    protocol2_batch: int = 256,
    commit_checkpoint: Callable[[], None] | None = None,
    evaluation_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Execute one controlled (system, arm, decoder, seed) run and write atomic audit.json."""
    ensure_upstream_on_path()
    from kc.kc_fast import FastKCCore
    from kc.levels import LevelC_UnitCircleZeroMode
    from training.nbody_train import SYS, Model as UpstreamModel, load as load_nbody_split, phys as compute_phys

    if system not in SYS:
        raise ValueError(f"Unknown system: {system}")
    if rollout_fp not in ("upstream", "all_fp64", "all_fp32"):
        raise ValueError(f"Unsupported rollout_fp: {rollout_fp}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    cfg = SYS[system]
    N, dim, m = cfg["N"], cfg["dim"], 8
    loc, vel = load_nbody_split(system, "train", str(data_root))
    tloc, tvel = load_nbody_split(system, "test", str(data_root))

    F0, FT = 30, 40

    def _state(L: np.ndarray, V: np.ndarray, f: int) -> torch.Tensor:
        return torch.tensor(np.concatenate([L[:, f], V[:, f]], axis=-1), device=device)

    Xtr0 = _state(loc, vel, F0)
    if supervise_vel:
        Ytr = torch.tensor(np.concatenate([loc[:, F0 + 1 : FT + 1], vel[:, F0 + 1 : FT + 1]], axis=-1), device=device)
    else:
        Ytr = torch.tensor(loc[:, F0 + 1 : FT + 1], device=device)

    model = UpstreamModel(arm, N, dim, m, decoder).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "last.ckpt"
    fit_config = (UPSTREAM_SHA, str(data_root), system, arm, decoder, seed, epochs, batch_size, supervise_vel)
    first_epoch = 0
    prior_train_s = 0.0
    final_train_loss = None
    resume_checkpoint = evaluation_checkpoint
    if resume_checkpoint is None and commit_checkpoint is not None and checkpoint.is_file():
        resume_checkpoint = checkpoint
    if resume_checkpoint is not None:
        state = torch.load(resume_checkpoint, map_location="cpu", weights_only=True)
        if state["fit_config"] != fit_config:
            raise ValueError(f"Checkpoint configuration mismatch: {resume_checkpoint}")
        model.load_state_dict(state["model"])
        first_epoch = state["epochs_done"]
        if evaluation_checkpoint is not None:
            if first_epoch != epochs:
                raise ValueError(f"Evaluation requires a completed checkpoint: {evaluation_checkpoint}")
        else:
            opt.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["cpu_rng"])
            if device == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"])
        prior_train_s = state["train_s"]
        final_train_loss = state["final_train_loss"]

    t0 = time.perf_counter()
    for epoch in range(first_epoch, epochs):
        perm = torch.randperm(len(Xtr0), device=device)
        for s0 in range(0, len(Xtr0), batch_size):
            idx = perm[s0 : s0 + batch_size]
            preds, _ = model.rollout(Xtr0[idx], FT - F0)
            target = Ytr[idx]
            loss = F.mse_loss(preds, target) if supervise_vel else F.mse_loss(preds[..., :dim], target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            final_train_loss = float(loss.detach().item())

        if commit_checkpoint is not None and ((epoch + 1) % 20 == 0 or epoch + 1 == epochs):
            train_s = prior_train_s + time.perf_counter() - t0
            pending = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "fit_config": fit_config,
                    "epochs_done": epoch + 1,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                    "train_s": train_s,
                    "final_train_loss": final_train_loss,
                },
                pending,
            )
            pending.replace(checkpoint)
            print(f"Committed training epoch {epoch + 1}/{epochs} ({train_s:.2f} train seconds)", flush=True)
            commit_checkpoint()
            prior_train_s = train_s
            t0 = time.perf_counter()

    if device == "cuda":
        torch.cuda.synchronize()
    train_elapsed_s = prior_train_s + time.perf_counter() - t0

    model.eval()
    eval_t0 = time.perf_counter()
    with torch.no_grad():
        x_test0 = _state(tloc, tvel, F0)
        gt_pos_T = torch.tensor(tloc[:, FT], device=device)
        gt_vel_T = torch.tensor(tvel[:, FT], device=device)
        preds_p1, _ = model.rollout(x_test0, FT - F0)
        pred_last = preds_p1[:, -1]
        p1_pos_mse = _safe_float(F.mse_loss(pred_last[..., :dim], gt_pos_T).item())
        p1_vel_mse = _safe_float(F.mse_loss(pred_last[..., dim:], gt_vel_T).item())
        pred_p1_mom = pred_last[..., dim:].sum(dim=1)
        gt_p1_mom = gt_vel_T.sum(dim=1)
        p1_linmom_err = _safe_float((pred_p1_mom - gt_p1_mom).norm(dim=-1).mean().item())
        com_err = com_distance(pred_last[..., :dim], gt_pos_T)
        com_pred_disp = com_distance(pred_last[..., :dim], x_test0[..., :dim])
        com_gt_disp = com_distance(gt_pos_T, x_test0[..., :dim])

        x_p2 = x_test0[: min(protocol2_batch, len(x_test0))]
        if rollout_fp == "upstream":
            fp_arg = "float64" if isinstance(model.core, FastKCCore) else None
        elif rollout_fp == "all_fp64":
            fp_arg = "float64"
            x_p2 = x_p2.to(torch.float64)
            model = model.to(torch.float64)
        else:
            fp_arg = "float32"

        if rollout_fp == "all_fp64":
            z = model.encode(x_p2)
            assert z.dtype == torch.cdouble
            a = torch.zeros(x_p2.shape[0], 4, dtype=torch.float64, device=device)
            level_c_multiplier = None
            if isinstance(model.core, LevelC_UnitCircleZeroMode):
                # Upstream allocates the full phase vector with the default float32 dtype.
                theta = model.core.theta_free.unsqueeze(0) + model.core.act_net(a) * 0.1
                theta = F.pad(theta.reshape(z.shape[0], N, m - 1), (1, 0)).reshape(z.shape)
                assert theta.dtype == torch.float64
                level_c_multiplier = torch.exp(1j * theta)
            lats = [z]
            for _ in range(rollout_steps):
                if isinstance(model.core, FastKCCore):
                    laplacian = model.core.build_L(z, a)
                    assert laplacian.dtype == torch.float64
                    z = model.core.cayley(z, laplacian, fp=fp_arg)
                elif level_c_multiplier is not None:
                    z = z * level_c_multiplier
                else:
                    z = model.core(z, a)
                lats.append(z)
        else:
            _, lats = model.rollout(x_p2, rollout_steps, fp=fp_arg)

        def _zeromode(z: torch.Tensor) -> torch.Tensor:
            return z.reshape(z.shape[0], N, m).sum(dim=1)

        dec_dtype = model.dec[0].weight.dtype if decoder == "unconstrained" else model.dec.weight.dtype
        target_complex_dtype = torch.cdouble if dec_dtype == torch.float64 else torch.cfloat
        d0 = model.decode(lats[0].to(target_complex_dtype))
        dh = model.decode(lats[rollout_steps].to(target_complex_dtype))
        E0, P0, L0 = compute_phys(d0[..., :dim], d0[..., dim:])
        E, P, L = compute_phys(dh[..., :dim], dh[..., dim:])
        Q0 = _zeromode(lats[0])
        QT = _zeromode(lats[rollout_steps])

        linmom_drift = _safe_float((P - P0).norm(dim=-1).mean().item())
        angmom_drift = _safe_float(
            (L - L0).norm(dim=-1).mean().item() if L.shape[-1] > 1 else (L - L0).abs().mean().item()
        )
        energy_drift = _safe_float((E - E0).abs().mean().item())
        zero_mode_drift = _safe_float((QT - Q0).norm(dim=-1).mean().item())
        rollout_com_drift = com_distance(dh[..., :dim], d0[..., :dim])

        dec_pos_norm_0 = _safe_float(d0[..., :dim].norm(dim=-1).mean().item())
        dec_pos_norm_T = _safe_float(dh[..., :dim].norm(dim=-1).mean().item())
        dec_vel_norm_0 = _safe_float(d0[..., dim:].norm(dim=-1).mean().item())
        dec_vel_norm_T = _safe_float(dh[..., dim:].norm(dim=-1).mean().item())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    eval_elapsed_s = time.perf_counter() - eval_t0

    nonfinite_metrics = [
        k
        for k, v in (
            ("p1_pos_mse", p1_pos_mse),
            ("p1_vel_mse", p1_vel_mse),
            ("linmom_drift", linmom_drift),
            ("angmom_drift", angmom_drift),
            ("energy_drift", energy_drift),
            ("zero_mode_drift", zero_mode_drift),
            ("com_err_vs_gt", com_err),
            ("com_pred_disp", com_pred_disp),
            ("com_gt_disp", com_gt_disp),
            ("com_drift", rollout_com_drift),
        )
        if v is None
    ]

    peak_cuda_mib = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0) if torch.cuda.is_available() else None
    )

    payload = {
        "schema": SCHEMA_VERSION,
        "paper_id": PAPER_ID,
        "upstream_sha": UPSTREAM_SHA,
        "arm_key": canonical_arm_key(arm, decoder),
        "system": system,
        "arm": arm,
        "decoder": decoder,
        "seed": seed,
        "config": {
            "N": N,
            "dim": dim,
            "m": m,
            "epochs": epochs,
            "batch_size": batch_size,
            "supervise_vel": supervise_vel,
            "rollout_fp": rollout_fp,
            "rollout_steps": rollout_steps,
            "protocol2_batch": len(x_p2),
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "timing": {
            "train_elapsed_s": train_elapsed_s,
            "eval_elapsed_s": eval_elapsed_s,
            "evaluation_only": evaluation_checkpoint is not None,
            "total_elapsed_s": train_elapsed_s + eval_elapsed_s,
        },
        "resources": {
            "peak_rss_mib": _peak_rss_mib(),
            "peak_cuda_mib": peak_cuda_mib,
        },
        "protocol1": {
            "pos_mse": p1_pos_mse,
            "vel_mse": p1_vel_mse,
            "linmom_err_vs_gt": p1_linmom_err,
            "com_err_vs_gt": com_err,
            "com_pred_disp": com_pred_disp,
            "com_gt_disp": com_gt_disp,
            "final_train_loss": _safe_float(final_train_loss) if final_train_loss is not None else None,
        },
        "protocol2": {
            "linmom_drift": linmom_drift,
            "angmom_drift": angmom_drift,
            "energy_drift": energy_drift,
            "zero_mode_drift": zero_mode_drift,
            "com_drift": rollout_com_drift,
            "latent_dtype": str(lats[-1].dtype),
            "laplacian_dtype": str(x_p2.dtype) if isinstance(model.core, FastKCCore) else None,
            "level_c_phase_dtype": (
                "torch.float64" if rollout_fp == "all_fp64" else "torch.float32"
            ) if isinstance(model.core, LevelC_UnitCircleZeroMode) else None,
            "decoded_pos_norm_start": dec_pos_norm_0,
            "decoded_pos_norm_end": dec_pos_norm_T,
            "decoded_vel_norm_start": dec_vel_norm_0,
            "decoded_vel_norm_end": dec_vel_norm_T,
            "nonfinite_metrics": nonfinite_metrics,
        },
    }
    write_json_atomic(output_dir / "audit.json", payload)
    return payload


VARIANTS = {
    (100, False, "upstream"): "primary",
    (100, True, "upstream"): "supervise_vel",
    (32, False, "upstream"): "batch_32",
    (100, False, "all_fp32"): "all_fp32",
    (100, False, "all_fp64"): "all_fp64",
}
P1_METRICS = ("pos_mse", "vel_mse", "linmom_err_vs_gt", "com_err_vs_gt", "com_pred_disp", "com_gt_disp")
P2_METRICS = ("linmom_drift", "angmom_drift", "energy_drift", "zero_mode_drift", "com_drift")
QUANTITIES = {
    "linmom": ("linmom_drift", "linear momentum"),
    "angmom": ("angmom_drift", "angular momentum"),
    "energy": ("energy_drift", "kinetic energy"),
}


def _fit_row(audit: dict[str, Any], variant: str) -> dict[str, Any]:
    return {
        "variant": variant,
        **{key: audit[key] for key in ("system", "arm_key", "arm", "decoder", "seed")},
        **{f"p1_{key}": audit["protocol1"].get(key) for key in P1_METRICS},
        **{key: audit["protocol2"].get(key) for key in P2_METRICS},
        "p2_latent_dtype": audit["protocol2"].get("latent_dtype"),
        "p2_laplacian_dtype": audit["protocol2"].get("laplacian_dtype"),
        "p2_level_c_phase_dtype": audit["protocol2"].get("level_c_phase_dtype"),
        **{key: audit["timing"][key] for key in ("train_elapsed_s", "eval_elapsed_s")},
        "evaluation_only": audit["timing"].get("evaluation_only", False),
        "total_elapsed_s": audit["timing"]["total_elapsed_s"],
        "peak_cuda_mib": audit["resources"]["peak_cuda_mib"],
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def run_aggregate(
    runs_dir: Path, figures_dir: Path, logs_dir: Path, results_path: Path | None = None,
    verdict: str = "inconclusive",
) -> dict[str, Any]:
    """Join real audits and Table 20/23 targets by variant, system, arm and seed."""
    fits: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    expected = {
        (variant, system, arm, seed)
        for variant in VARIANTS.values() for system in SYSTEMS for arm in ARM_SPECS for seed in SEEDS
        if variant == "primary" or (system, seed) == ("charged", 42)
    }
    for path in sorted(runs_dir.rglob("audit.json")):
        audit = json.loads(path.read_text(encoding="utf-8"))
        if audit.get("schema") != SCHEMA_VERSION:
            if results_path is not None:
                raise ValueError(f"Unexpected audit schema: {path}")
            continue
        config = audit["config"]
        variant = VARIANTS.get((config["batch_size"], config["supervise_vel"], config["rollout_fp"]))
        key = (variant, audit["system"], audit["arm_key"], audit["seed"])
        if key not in expected or config["epochs"] != 200:
            if results_path is not None:
                raise ValueError(f"Unexpected Option 1 audit: {path}")
            continue
        if key in fits or audit["arm_key"] != canonical_arm_key(audit["arm"], audit["decoder"]):
            raise ValueError(f"Invalid or duplicate audit identity: {path}")
        row = _fit_row(audit, variant)
        if results_path is not None:
            if (
                audit["upstream_sha"] != UPSTREAM_SHA
                or (config["rollout_steps"], config["protocol2_batch"]) != (1000, 256)
                or any(metric not in audit["protocol1"] for metric in P1_METRICS)
                or any(metric not in audit["protocol2"] for metric in P2_METRICS)
            ):
                raise ValueError(f"Audit is missing the full Option 1 evaluation: {path}")
            if variant in ("all_fp32", "all_fp64") and not row["evaluation_only"]:
                raise ValueError(f"Precision control must be evaluation-only: {path}")
            if variant == "all_fp64" and row["arm_key"] == "level_c" and row["p2_level_c_phase_dtype"] != "torch.float64":
                raise ValueError(f"Level C precision control requires an FP64 phase vector: {path}")
        fits[key] = row

    if results_path is not None and fits.keys() != expected:
        raise ValueError(f"Missing Option 1 audits: {sorted(expected - fits.keys())}")
    primary = [row for key, row in sorted(fits.items()) if key[0] == "primary"]
    controls = [row for row in fits.values() if (row["system"], row["seed"]) == ("charged", 42)]
    controls.sort(key=lambda row: (row["variant"], row["arm_key"]))
    per_fit_rows = []
    for row in primary:
        system, arm, seed = (row[key] for key in ("system", "arm_key", "seed"))
        targets = {
            f"paper_{metric}": TABLE23_PAPER[metric].get(system, {}).get(arm, [None] * len(SEEDS))[SEEDS.index(seed)]
            for metric in QUANTITIES
        }
        per_fit_rows.append({**row, **targets})

    summary_rows = []
    quantities = []
    for system in SYSTEMS:
        for arm in ARM_SPECS:
            cell = [fits[("primary", system, arm, seed)] for seed in SEEDS if ("primary", system, arm, seed) in fits]
            if not cell:
                continue
            summary = {"system": system, "arm_key": arm, "n_seeds": len(cell)}
            for key in (*(f"p1_{name}" for name in P1_METRICS), *P2_METRICS):
                mean, finite, _ = finite_geometric_mean([row[key] for row in cell])
                summary[f"{key}_geom_mean"] = mean
                summary[f"{key}_finite_seeds"] = finite
            for metric, (key, unit) in QUANTITIES.items():
                target = TABLE20_PAPER[metric].get(system, {}).get(arm)
                summary[f"paper_{metric}"] = target
                if target is None:
                    continue
                values = [row[key] for row in cell]
                paper_seeds = TABLE23_PAPER[metric][system][arm]
                quantities.append({
                    "key": f"{system}_{arm}_{key}", "paper_value": target,
                    # The stock validator only accepts an entirely numeric measured array.
                    "measured": values if all(value is not None for value in values) else None,
                    "per_seed": [
                        {"seed": row["seed"], "measured": row[key], "paper": paper_seeds[SEEDS.index(row["seed"])]}
                        for row in cell
                    ],
                    "unit": unit, "direction": "lower_is_better", "tolerance": {"rel": 0.5},
                    "geom_mean": summary[f"{key}_geom_mean"],
                    "finite_seeds": summary[f"{key}_finite_seeds"],
                })
            summary_rows.append(summary)

    figures_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(figures_dir / "kc_nbody_per_fit.csv", per_fit_rows)
    _write_csv(figures_dir / "kc_nbody_summary.csv", summary_rows)
    _write_csv(figures_dir / "kc_nbody_controls.csv", controls)
    summary = {
        "schema": "kc_nbody_aggregate/v1", "primary_fit_count": len(primary),
        "total_audit_records": len(fits), "summary": summary_rows, "controls": controls,
    }
    write_json_atomic(logs_dir / "summary.json", summary)
    if results_path is not None:
        write_json_atomic(results_path, {
            "schema": "neurips26-repro/results/v1", "claim_id": CLAIM_ID, "upstream_revision": UPSTREAM_SHA,
            "verdict": verdict, "scale": "full", "seeds": list(SEEDS), "n_fits": len(primary),
            "quantities": quantities,
            "figure": {
                "anchor": "Tables 20 and 23", "plot": "figures/kc_nbody_pareto.png",
                "data": "figures/kc_nbody_per_fit.csv",
            },
        })
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("self_check", "fit", "aggregate"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/nbody"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--logs-dir", type=Path, default=Path("claims/nbody_conservation/logs"))
    parser.add_argument("--results", type=Path)
    parser.add_argument("--verdict", choices=("verified", "inconclusive", "falsified"), default="inconclusive")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/nbody"))
    parser.add_argument("--system", choices=SYSTEMS, default="charged")
    parser.add_argument("--arm", choices=("kc", "free", "level_b", "level_c", "lru"), default="kc")
    parser.add_argument("--decoder", choices=("tied", "unconstrained"), default="tied")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--supervise-vel", action="store_true")
    parser.add_argument("--rollout-fp", choices=("upstream", "all_fp64", "all_fp32"), default="upstream")
    parser.add_argument("--rollout-steps", type=int, default=1000)
    args = parser.parse_args()

    if args.mode == "self_check":
        res = run_self_check()
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    if args.mode == "fit":
        res = run_fit(
            output_dir=args.output_dir,
            system=args.system,
            arm=args.arm,
            decoder=args.decoder,
            seed=args.seed,
            data_root=args.data_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            supervise_vel=args.supervise_vel,
            rollout_fp=args.rollout_fp,
            rollout_steps=args.rollout_steps,
        )
        print(json.dumps(res, allow_nan=False))
        return 0
    res = run_aggregate(args.output_dir, args.figures_dir, args.logs_dir, args.results, args.verdict)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
