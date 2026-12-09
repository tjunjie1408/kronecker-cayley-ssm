"""Offline unit and diagnostic contract tests for Kronecker-Cayley N-body audit."""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
import torch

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


def test_com_distance_averages_particle_positions_before_norm() -> None:
    initial = torch.zeros(2, 2, 2, dtype=torch.float64)
    endpoint = torch.tensor([[[3.0, 4.0], [3.0, 4.0]], [[7.0, 1.0], [-7.0, -1.0]]])
    assert audit_kc.com_distance(initial, endpoint) == 2.5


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


def test_self_check_is_deterministic() -> None:
    assert audit_kc.run_self_check() == audit_kc.run_self_check()


def test_smoke_fit_synthetic_offline(tmp_path: Path) -> None:
    """Run a tiny 2-epoch synthetic fit offline for KC/tied and KC/unconstrained."""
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
            assert out["protocol2"]["com_drift"] < 1e-5
        else:
            assert out["protocol2"]["linmom_drift"] > 1e-3
        p1 = out["protocol1"]
        assert p1["com_gt_disp"] > 0.1
        assert abs(p1["com_pred_disp"] - p1["com_gt_disp"]) <= p1["com_err_vs_gt"] + 1e-6
        assert p1["com_err_vs_gt"] <= p1["com_pred_disp"] + p1["com_gt_disp"] + 1e-6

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


@pytest.mark.parametrize("arm", ["kc", "level_c"])
def test_fp64_uses_completed_checkpoint_without_training(tmp_path, monkeypatch, arm):
    data = tmp_path / "data"
    (data / "charged").mkdir(parents=True)
    rng = np.random.default_rng(42)
    for split in ("train", "test"):
        for field in ("loc", "vel"):
            np.save(data / "charged" / f"{field}_{split}_charged5_initvel1.npy",
                    rng.normal(size=(4, 45, 3, 5)).astype(np.float32))
    kwargs = dict(system="charged", arm=arm, decoder="tied", seed=42, data_root=data,
                  epochs=1, batch_size=2, rollout_steps=20)
    baseline = audit_kc.run_fit(output_dir=tmp_path / "fit", commit_checkpoint=lambda: None, **kwargs)

    def unexpected_step(*_args, **_kwargs):
        pytest.fail("An evaluation-only control called the optimizer")

    monkeypatch.setattr(torch.optim.Adam, "step", unexpected_step)
    audit = audit_kc.run_fit(output_dir=tmp_path / "eval", rollout_fp="all_fp64",
                             evaluation_checkpoint=tmp_path / "fit/last.ckpt", **kwargs)
    assert audit["timing"]["evaluation_only"]
    assert baseline["protocol1"] == audit["protocol1"]
    assert audit["protocol2"]["latent_dtype"] == "torch.complex128"
    if arm == "kc":
        assert audit["protocol2"]["laplacian_dtype"] == "torch.float64"
        assert audit["protocol2"]["linmom_drift"] < 1e-12
    else:
        assert audit["protocol2"]["level_c_phase_dtype"] == "torch.float64"
        assert baseline["protocol2"]["level_c_phase_dtype"] == "torch.float32"


def test_aggregate_preserves_missing_seeds_and_csv_consistency(tmp_path):
    runs, figures, logs = (tmp_path / folder for folder in ("runs", "figures", "logs"))
    for config, variant in audit_kc.VARIANTS.items():
        for system in audit_kc.SYSTEMS:
            for arm_key, arm in audit_kc.ARM_SPECS.items():
                for seed in audit_kc.SEEDS:
                    if variant != "primary" and (system, seed) != ("charged", 42):
                        continue
                    p2 = dict.fromkeys(audit_kc.P2_METRICS, float(seed - 41))
                    if (variant, system, arm_key, seed) == ("primary", "gravity", "free", 42):
                        p2["linmom_drift"] = None
                    p2.update(latent_dtype="torch.complex128", laplacian_dtype=None,
                              level_c_phase_dtype="torch.float64")
                    audit_kc.write_json_atomic(runs / variant / system / arm_key / str(seed) / "audit.json", {
                        "schema": audit_kc.SCHEMA_VERSION, "upstream_sha": audit_kc.UPSTREAM_SHA,
                        "system": system, "arm_key": arm_key, "seed": seed,
                        "arm": arm["arm"], "decoder": arm["decoder"],
                        "config": {**dict(zip(("batch_size", "supervise_vel", "rollout_fp"), config)),
                                   "epochs": 200, "rollout_steps": 1000, "protocol2_batch": 256},
                        "timing": {"train_elapsed_s": 3, "eval_elapsed_s": 2, "total_elapsed_s": 5,
                                   "evaluation_only": variant in ("all_fp32", "all_fp64")},
                        "resources": {"peak_cuda_mib": 100},
                        "protocol1": dict.fromkeys(audit_kc.P1_METRICS, 1.0), "protocol2": p2,
                    })
    result_file = tmp_path / "results.json"
    summary = audit_kc.run_aggregate(runs, figures, logs, result_file)
    results = json.loads(result_file.read_text(encoding="utf-8"))
    assert (summary["primary_fit_count"], summary["total_audit_records"]) == (54, 78)
    assert all(q["tolerance"] == {"rel": 0.5} for q in results["quantities"])
    gravity_free = next(q for q in results["quantities"] if q["key"] == "gravity_free_linmom_drift")
    assert gravity_free["measured"] is None
    assert [r["measured"] for r in gravity_free["per_seed"]] == [None, 2.0, 3.0]
    assert gravity_free["geom_mean"] == pytest.approx(math.sqrt(6))
    with (figures / "kc_nbody_per_fit.csv").open(newline="", encoding="utf-8") as stream:
        per_fit = list(csv.DictReader(stream))
    with (figures / "kc_nbody_summary.csv").open(newline="", encoding="utf-8") as stream:
        aggregate = {(r["system"], r["arm_key"]): r for r in csv.DictReader(stream)}
    with (figures / "kc_nbody_controls.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 30
    assert len(per_fit) == 54
    assert float(aggregate["gravity", "free"]["linmom_drift_geom_mean"]) == gravity_free["geom_mean"]
    assert next(r["linmom_drift"] for r in per_fit
                if (r["system"], r["arm_key"], r["seed"]) == ("gravity", "free", "42")) == ""
    (runs / "primary/charged/kc/43/audit.json").unlink()
    with pytest.raises(ValueError, match="Missing Option 1 audits"):
        audit_kc.run_aggregate(runs, figures, logs, result_file)


def test_billing_summary_reconciles_by_app_and_resource():
    path = ROOT / "claims/nbody_conservation/logs/billing_summary.json"
    if not path.is_file():
        pytest.skip("The full Modal sweep billing artifact is absent")
    summary = json.loads(path.read_text(encoding="utf-8"))
    per_app, per_resource = defaultdict(Decimal), defaultdict(Decimal)
    for row in summary["rows"]:
        per_app[row["app_id"]] += Decimal(row["usd"])
        per_resource[row["resource"]] += Decimal(row["usd"])
    assert dict(per_app) == {k: Decimal(v) for k, v in summary["app_totals_usd"].items()}
    assert dict(per_resource) == {k: Decimal(v) for k, v in summary["resource_totals_usd"].items()}
    assert Decimal(0) < sum(per_app.values()) == sum(per_resource.values()) == Decimal(summary["total_usd"]) <= 8
    assert Decimal(summary["l4_billed_hours"]) == per_resource["L4"] / Decimal(summary["l4_rate_usd_per_hour"])


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []
        self.scripts: list[str] = []
        self._in_script = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script":
            self._in_script = True
            self.scripts.append("")
            self.refs.append(attrs.get("src") or "")
        elif tag == "link":
            self.refs.append(attrs.get("href") or "")

    def handle_endtag(self, tag):
        if tag == "script":
            self._in_script = False

    def handle_data(self, data):
        if self._in_script:
            self.scripts[-1] += data


def test_index_html_has_no_external_cdn_and_parses_js(tmp_path):
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    parser = _PageParser()
    parser.feed(page)
    assert parser.scripts, "index.html must keep its inline renderer"
    assert not [ref for ref in parser.refs if ref.startswith(("http://", "https://", "//"))]
    assert "cdn.jsdelivr.net" not in page
    assert not re.search(r"\d+vh\b", page)
    script = "\n".join(parser.scripts)
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write", script)
    node = shutil.which("node")
    if node:
        source = tmp_path / "inline.js"
        source.write_text(script, encoding="utf-8")
        check = subprocess.run([node, "--check", str(source)], capture_output=True, text=True)
        assert check.returncode == 0, check.stderr
    else:
        assert script.count("{") == script.count("}")


def test_tracked_files_use_lf_have_no_fc_ids_and_reconcile_four_apps():
    yaml = pytest.importorskip("yaml")
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
    assert "* text=auto eol=lf" in attributes and "*.png binary" in attributes
    if not (ROOT / ".git").exists() or shutil.which("git") is None:
        pytest.skip("Tracked-file checks need the Git checkout")
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True)
    for name in filter(None, listing.stdout.decode("utf-8").split("\0")):
        path = ROOT / name
        if path.suffix.lower() == ".png" or not path.is_file():
            continue
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF in {name}"
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM in {name}"

    call_id = re.compile(r"fc[-][0-9A-Za-z]{10,}")
    manifest_path = ROOT / "submission.yaml"
    logs = ROOT / "claims/nbody_conservation/logs"
    for path in [manifest_path, *(p for p in logs.rglob("*") if p.is_file())]:
        assert not call_id.search(path.read_text(encoding="utf-8")), f"Modal call ID in {path.name}"

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    billing = json.loads((logs / "billing_summary.json").read_text(encoding="utf-8"))
    job_ids = manifest["compute"]["job_ids"]
    assert sorted(job_ids) == sorted([
        "ap-PgVer7NOR0LGlvK8S82LyM", "ap-ubpqJqyYjGlO6M1xqc2nFL",
        "ap-6zdvuJOMxv6bG7lrKv95yY", "ap-p0u7g1rShHXPhdfvmDZsbJ",
    ])
    assert set(job_ids) == set(billing["app_totals_usd"])
    l4_hours = Decimal(billing["resource_totals_usd"]["L4"]) / Decimal(billing["l4_rate_usd_per_hour"])
    assert math.isclose(manifest["compute"]["gpu_hours"], float(l4_hours), rel_tol=1e-12)
    provenance = manifest["provenance"]
    assert (provenance["harness"], provenance["models"]) == ("codex", ["gpt-6.2-sol"])
    assert provenance["trace"] == "https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/tjunjie1408-neurips26-repro-agent-traces"
