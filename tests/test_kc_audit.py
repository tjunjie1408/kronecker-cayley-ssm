"""Offline unit and diagnostic contract tests for Kronecker-Cayley N-body audit."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "claims" / "nbody_conservation" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import audit_kc  # noqa: E402


def test_table20_matches_table23_finite_geomeans() -> None:
    """Every published Table 20 entry must equal the finite geometric mean of Table 23 seeds."""
    for metric, sys_map in audit_kc.TABLE20_PAPER.items():
        for system, arm_map in sys_map.items():
            for arm_key, paper_val in arm_map.items():
                seeds = audit_kc.TABLE23_PAPER[metric][system][arm_key]
                gmean, n_fin, n_tot = audit_kc.finite_geometric_mean(seeds)
                assert gmean is not None and n_fin >= 2 and n_tot == 3
                rel_err = abs(gmean - paper_val) / paper_val
                assert rel_err < 0.03, (
                    f"{metric}/{system}/{arm_key}: geomean={gmean:.6g}, table20={paper_val:.6g}"
                )


def test_finite_geometric_mean_excludes_nonfinite_markers() -> None:
    gmean, n_fin, n_tot = audit_kc.finite_geometric_mean([None, 3.30, 6.7e6])
    assert n_fin == 2 and n_tot == 3
    assert math.isclose(gmean, math.sqrt(3.30 * 6.7e6), rel_tol=1e-12)
    empty_g, e_fin, e_tot = audit_kc.finite_geometric_mean([None, float("nan"), float("inf")])
    assert empty_g is None and e_fin == 0 and e_tot == 3


def test_self_check_algebraic_and_velocity_gradient_proof() -> None:
    """Verify KC algebraic invariants and zero velocity-head gradients under position-only MSE."""
    res = audit_kc.run_self_check()
    assert res["passed"] is True
    assert res["unitary_max_err"] < 1e-12
    assert res["kronecker_identity_max_err"] < 1e-12
    assert res["kc_step_zero_mode_max_err_fp64"] < 1e-12
    assert res["fast_kc_200steps_zmode_err_true_fp64"] < 1e-11
    assert res["fast_kc_200steps_zmode_err_fp64"] < 1e-4
    assert res["fast_kc_200steps_zmode_err_fp64"] < res["fast_kc_200steps_zmode_err_fp32"]
    assert res["untrained_vel_weight_max_grad_pos_loss"] == 0.0
    assert res["untrained_vel_bias_max_grad_pos_loss"] == 0.0
    assert res["pos_weight_max_grad_pos_loss"] > 0.0
    assert res["vel_weight_max_grad_supervised_loss"] > 0.0
    assert res["tied_decoder_200step_linmom_drift"] < 1e-5
    assert res["unconstrained_decoder_200step_linmom_drift"] > 1e-2


def test_smoke_fit_and_aggregate_synthetic_offline(tmp_path: Path) -> None:
    """Run a tiny 2-epoch synthetic fit offline for KC/tied and KC/unconstrained and aggregate."""
    data_root = tmp_path / "data"
    charged_dir = data_root / "charged"
    charged_dir.mkdir(parents=True)

    rng = np.random.default_rng(123)
    # Upstream shape before transpose: (samples, frames=45, dim=3, N=5)
    for split, count in (("train", 16), ("test", 8)):
        loc = rng.normal(size=(count, 45, 3, 5)).astype(np.float32)
        vel = rng.normal(size=(count, 45, 3, 5)).astype(np.float32)
        np.save(charged_dir / f"loc_{split}_charged5_initvel1.npy", loc)
        np.save(charged_dir / f"vel_{split}_charged5_initvel1.npy", vel)

    runs_dir = tmp_path / "runs"
    for decoder in ("tied", "unconstrained"):
        fit_dir = runs_dir / "charged" / decoder
        out = audit_kc.run_fit(
            output_dir=fit_dir,
            system="charged",
            arm="kc",
            decoder=decoder,
            seed=42,
            data_root=data_root,
            epochs=2,
            batch_size=8,
            rollout_steps=50,
            protocol2_batch=8,
        )
        assert (fit_dir / "audit.json").is_file()
        assert out["schema"] == audit_kc.SCHEMA_VERSION
        assert out["protocol2"]["nonfinite_metrics"] == []
        assert out["protocol2"]["linmom_drift"] is not None
        if decoder == "tied":
            assert out["protocol2"]["linmom_drift"] < 1e-4
        else:
            assert out["protocol2"]["linmom_drift"] > 1e-3

    # Verify JSON round-trip validity on serialized audit.json
    parsed = json.loads((runs_dir / "charged" / "tied" / "audit.json").read_text(encoding="utf-8"))
    assert parsed["arm_key"] == "kc"
    assert parsed["config"]["rollout_steps"] == 50


def test_fit_checkpoint_resumes_training(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    charged_dir = data_root / "charged"
    charged_dir.mkdir(parents=True)
    rng = np.random.default_rng(51)
    for split in ("train", "test"):
        for kind in ("loc", "vel"):
            values = rng.normal(size=(4, 45, 3, 5)).astype(np.float32)
            np.save(charged_dir / f"{kind}_{split}_charged5_initvel1.npy", values)

    fit_kwargs = dict(
        system="charged",
        arm="level_b",
        decoder="tied",
        seed=42,
        data_root=data_root,
        epochs=21,
        batch_size=2,
        rollout_steps=3,
        protocol2_batch=4,
    )
    uninterrupted = audit_kc.run_fit(output_dir=tmp_path / "uninterrupted", **fit_kwargs)
    resumed_dir = tmp_path / "resumed"
    resumed_dir.mkdir()

    def interrupt_after_checkpoint() -> None:
        assert (resumed_dir / "last.ckpt").is_file()
        raise InterruptedError("Simulated preemption")

    with pytest.raises(InterruptedError, match="Simulated preemption"):
        audit_kc.run_fit(output_dir=resumed_dir, commit_checkpoint=interrupt_after_checkpoint, **fit_kwargs)
    assert not (resumed_dir / "audit.json").exists()
    resumed = audit_kc.run_fit(output_dir=resumed_dir, commit_checkpoint=lambda: None, **fit_kwargs)
    assert resumed["protocol1"] == uninterrupted["protocol1"]
    assert resumed["protocol2"] == uninterrupted["protocol2"]
