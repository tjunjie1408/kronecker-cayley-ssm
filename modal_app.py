"""Decoupled Modal serverless GPU/CPU runner for Kronecker-Cayley N-body reproduction (arXiv:2611.02174v2)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parent
WORKDIR = "/reproduction"
ENTRYPOINT = "claims/nbody_conservation/run.sh"
VOL_MOUNT = Path("/vol")

CPU = 2
MEMORY_MIB = 8192
FIT_TIMEOUT_S = 1800
DATA_TIMEOUT_S = 1800
SWEEP_TIMEOUT_S = 12 * 3600

app = modal.App("neurips26-kc-ssm")
volume = modal.Volume.from_name("neurips26-kc-ssm-logs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .workdir(WORKDIR)
    .add_local_file(ROOT / "env/requirements.txt", f"{WORKDIR}/env/requirements.txt", copy=True)
    .run_commands("python -m pip install --no-cache-dir -r env/requirements.txt")
    .add_local_file(ROOT / "data/fetch.sh", f"{WORKDIR}/data/fetch.sh", copy=True)
    .run_commands("bash data/fetch.sh")
    .add_local_file(ROOT / ENTRYPOINT, f"{WORKDIR}/{ENTRYPOINT}", copy=True)
    .add_local_dir(
        ROOT / "claims/nbody_conservation/src",
        f"{WORKDIR}/claims/nbody_conservation/src",
        copy=True,
    )
    .env({"MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"})
)

PRIMARY_ARMS: tuple[tuple[str, str, str], ...] = (
    ("level_b", "level_b", "tied"),
    ("level_c", "level_c", "tied"),
    ("free", "free", "tied"),
    ("lru", "lru", "tied"),
    ("kc_fd", "kc", "unconstrained"),
    ("kc", "kc", "tied"),
)


def _valid_audit(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if data.get("schema") == "kc_nbody_audit/v1" and "protocol2" in data else None


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=DATA_TIMEOUT_S,
    volumes={str(VOL_MOUNT): volume},
)
def generate_nbody_datasets(split_scale: str = "full", force: bool = False) -> dict[str, Any]:
    """Generate and persist pinned EGNN/SEGNN/NRI N-body .npy splits onto the Modal Volume."""
    data_dir = VOL_MOUNT / "data" / f"nbody_{split_scale}"
    manifest_path = data_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    cmd = ["bash", "data/fetch.sh", "--generate-nbody", "--split-scale", split_scale, "--data-root", str(data_dir)]
    try:
        proc = subprocess.run(cmd, cwd=WORKDIR, check=True, capture_output=True, text=True)
    finally:
        volume.commit()
    return {"manifest": json.loads(manifest_path.read_text(encoding="utf-8")), "stdout_tail": proc.stdout[-1500:]}


@app.function(
    image=image,
    gpu="L4",
    cpu=CPU,
    memory=MEMORY_MIB,
    timeout=FIT_TIMEOUT_S,
    volumes={str(VOL_MOUNT): volume},
)
def run_fit_gpu(
    run_id: str,
    system: str,
    arm_key: str,
    arm: str,
    decoder: str,
    seed: int,
    split_scale: str = "full",
    epochs: int = 200,
    batch_size: int = 100,
    supervise_vel: bool = False,
    rollout_fp: str = "upstream",
) -> dict[str, Any]:
    """Run one (system, arm, decoder, seed) fit with idempotent resume on Modal Volume."""
    data_dir = VOL_MOUNT / "data" / f"nbody_{split_scale}"
    out_dir = VOL_MOUNT / "runs" / run_id / system / arm_key / f"seed{seed}"
    audit_path = out_dir / "audit.json"

    existing = _valid_audit(audit_path)
    if existing is not None:
        return existing

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "bash",
        ENTRYPOINT,
        "--mode",
        "fit",
        "--output-dir",
        str(out_dir),
        "--data-root",
        str(data_dir),
        "--system",
        system,
        "--arm",
        arm,
        "--decoder",
        decoder,
        "--seed",
        str(seed),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--rollout-fp",
        rollout_fp,
    ]
    if supervise_vel:
        cmd.append("--supervise-vel")

    log_path = out_dir / "fit.log"
    try:
        proc = subprocess.run(cmd, cwd=WORKDIR, capture_output=True, text=True)
        log_path.write_text(proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else ""), encoding="utf-8")
        proc.check_returncode()
    finally:
        volume.commit()

    result = _valid_audit(audit_path)
    if result is None:
        raise RuntimeError(f"Expected {audit_path} after fit exited cleanly")
    return result


@app.function(
    image=image,
    cpu=CPU,
    memory=4096,
    timeout=SWEEP_TIMEOUT_S,
    volumes={str(VOL_MOUNT): volume},
)
def orchestrate_pilot(run_id: str = "kc-pilot-v1", system: str = "charged", seed: int = 42) -> dict[str, Any]:
    """Run 6 Table 20 arms on 1 system x 1 seed on L4 GPUs after ensuring dataset generation."""
    t0 = time.perf_counter()
    data_info = generate_nbody_datasets.remote(split_scale="full")
    jobs = [
        run_fit_gpu.spawn(run_id, system, arm_key, arm, decoder, seed)
        for arm_key, arm, decoder in PRIMARY_ARMS
    ]
    results = [j.get() for j in jobs]
    elapsed = time.perf_counter() - t0
    summary = {
        "run_id": run_id,
        "system": system,
        "seed": seed,
        "fits": len(results),
        "wall_elapsed_s": elapsed,
        "results": [
            {
                "arm_key": r["arm_key"],
                "train_s": r["timing"]["train_elapsed_s"],
                "total_s": r["timing"]["total_elapsed_s"],
                "peak_cuda_mib": r["resources"]["peak_cuda_mib"],
                "p1_pos_mse": r["protocol1"]["pos_mse"],
                "p1_vel_mse": r["protocol1"]["vel_mse"],
                "linmom_drift": r["protocol2"]["linmom_drift"],
                "angmom_drift": r["protocol2"]["angmom_drift"],
            }
            for r in results
        ],
        "dataset_ready": bool(data_info),
    }
    marker = VOL_MOUNT / "runs" / run_id / "pilot-complete.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return summary


@app.function(
    image=image,
    cpu=CPU,
    memory=4096,
    timeout=SWEEP_TIMEOUT_S,
    volumes={str(VOL_MOUNT): volume},
)
def orchestrate_sweep(
    run_id: str = "kc-sweep-t20-v1",
    batch_size: int = 100,
    supervise_vel: bool = False,
    rollout_fp: str = "upstream",
) -> dict[str, Any]:
    """Run the 54-fit Table 20/23 N-body conservation matrix detached on Modal."""
    t0 = time.perf_counter()
    generate_nbody_datasets.remote(split_scale="full")
    jobs = [
        run_fit_gpu.spawn(
            run_id,
            system,
            arm_key,
            arm,
            decoder,
            seed,
            "full",
            200,
            batch_size,
            supervise_vel,
            rollout_fp,
        )
        for system in ("charged", "gravity", "spring")
        for arm_key, arm, decoder in PRIMARY_ARMS
        for seed in (42, 43, 44)
    ]
    results = [j.get() for j in jobs]
    elapsed = time.perf_counter() - t0
    marker = VOL_MOUNT / "runs" / run_id / "sweep-complete.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_id": run_id,
        "fits": len(results),
        "wall_elapsed_s": elapsed,
        "batch_size": batch_size,
        "supervise_vel": supervise_vel,
        "rollout_fp": rollout_fp,
    }
    marker.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return summary
