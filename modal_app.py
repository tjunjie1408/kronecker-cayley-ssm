"""Decoupled Modal serverless GPU/CPU runner for Kronecker-Cayley N-body reproduction (arXiv:2611.02174v2)."""

from __future__ import annotations

import hashlib
import json
import shutil
import signal
import subprocess
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parent
WORKDIR = "/reproduction"
ENTRYPOINT = "claims/nbody_conservation/run.sh"
VOL_MOUNT = Path("/vol")

CPU = 2
MEMORY_MIB = 8192
FIT_TIMEOUT_S = 1750
DATA_TIMEOUT_S = 1900
PILOT_TIMEOUT_S = 4000
SWEEP_TIMEOUT_S = 12 * 3600
IDLE_WINDOW_S = 5
SWEEP_SLOTS = 6
# At verified list prices, six workers for this entire window cost under $6.75
# even counting both requested vCPUs as physical cores and charging all memory.
SWEEP_BUDGET_WINDOW_S = 4500
SWEEP_RUN_ID = "kc-sweep-t20-v1"
DATASET_SHA256 = "5954ae7d10391390c15bdf9716280ce6cdc80670ede31265ed05f122350e146f"

app = modal.App("neurips26-kc-ssm")
volume = modal.Volume.from_name("neurips26-kc-ssm-logs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .workdir(WORKDIR)
    .add_local_file(ROOT / "env/requirements.txt", f"{WORKDIR}/env/requirements.txt", copy=True)
    .run_commands("python -m pip install --no-cache-dir -r env/requirements.txt")
    .run_commands('python -m pip check && python -c "import torch; assert torch.version.cuda, torch.__version__"')
    .add_local_file(ROOT / "data/fetch.sh", f"{WORKDIR}/data/fetch.sh", copy=True)
    .run_commands("bash data/fetch.sh")
    .add_local_file(ROOT / ENTRYPOINT, f"{WORKDIR}/{ENTRYPOINT}", copy=True)
    .add_local_dir(
        ROOT / "claims/nbody_conservation/src",
        f"{WORKDIR}/claims/nbody_conservation/src",
        copy=True,
    )
    .env({"MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": WORKDIR})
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
    cpu=(4, 4),
    memory=(8192, 8192),
    timeout=DATA_TIMEOUT_S,
    scaledown_window=IDLE_WINDOW_S,
    volumes={str(VOL_MOUNT): volume},
)
def generate_nbody_datasets(split_scale: str = "full", force: bool = False) -> dict[str, Any]:
    """Generate and persist pinned EGNN/SEGNN/NRI N-body .npy splits onto the Modal Volume."""
    data_dir = VOL_MOUNT / "data" / f"nbody_{split_scale}"
    manifest_path = data_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    cmd = ["bash", "data/fetch.sh", "--generate-nbody", "--split-scale", split_scale, "--data-root", str(data_dir)]
    data_dir.mkdir(parents=True, exist_ok=True)
    log_path = data_dir / "generation.log"
    try:
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=WORKDIR, stdout=log, stderr=subprocess.STDOUT, timeout=DATA_TIMEOUT_S - 10)
        if proc.returncode:
            raise RuntimeError(log_path.read_text(encoding="utf-8")[-4000:])
    finally:
        volume.commit()
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@app.function(
    image=image,
    gpu="L4",
    cpu=(CPU, CPU),
    memory=(MEMORY_MIB, MEMORY_MIB),
    timeout=FIT_TIMEOUT_S,
    max_containers=SWEEP_SLOTS,
    scaledown_window=IDLE_WINDOW_S,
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
    checkpoint_run: str | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Run one (system, arm, decoder, seed) fit with idempotent resume on Modal Volume."""
    data_dir = VOL_MOUNT / "data" / f"nbody_{split_scale}"
    out_dir = VOL_MOUNT / "runs" / run_id / system / arm_key / f"seed{seed}"
    audit_path = out_dir / "audit.json"
    volume.reload()
    existing = _valid_audit(audit_path)
    if existing is not None:
        expected = (epochs, batch_size, supervise_vel, rollout_fp)
        config = existing["config"]
        identity = (system, arm_key, arm, decoder, seed)
        if (
            expected != tuple(config[k] for k in ("epochs", "batch_size", "supervise_vel", "rollout_fp"))
            or identity != tuple(existing[k] for k in ("system", "arm_key", "arm", "decoder", "seed"))
        ):
            raise ValueError(f"Existing audit has a different fit configuration: {audit_path}")
        if deadline is not None and "com_drift" not in existing["protocol2"]:
            raise ValueError(f"Existing audit lacks CoM diagnostics: {audit_path}")
        return existing

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "fit.log"
    checkpoint = None
    if deadline is not None:
        remaining = deadline - time.time()
        if remaining <= 0:
            raise RuntimeError("Option 1 budget window has closed")

        def budget_timeout(_signum: int, _frame: Any) -> None:
            raise RuntimeError("Option 1 budget window has closed")

        signal.signal(signal.SIGALRM, budget_timeout)
        signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        import torch

        from claims.nbody_conservation.src.audit_kc import run_fit

        if checkpoint_run is not None:
            checkpoint = VOL_MOUNT / "runs" / checkpoint_run / system / arm_key / f"seed{seed}" / "last.ckpt"
            if run_id == SWEEP_RUN_ID:
                destination = out_dir / "last.ckpt"
                pending = destination.with_suffix(".tmp")
                shutil.copyfile(checkpoint, pending)
                pending.replace(destination)
                checkpoint = destination
                volume.commit()
        with log_path.open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch could not access CUDA in the L4 worker")
            print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}")
            result = run_fit(
                output_dir=out_dir,
                system=system,
                arm=arm,
                decoder=decoder,
                seed=seed,
                data_root=data_dir,
                epochs=epochs,
                batch_size=batch_size,
                supervise_vel=supervise_vel,
                rollout_fp=rollout_fp,
                commit_checkpoint=volume.commit,
                evaluation_checkpoint=checkpoint,
            )
            print(json.dumps(result, indent=2))
    except Exception:
        import traceback

        with log_path.open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        raise
    finally:
        if deadline is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
        volume.commit()

    result = _valid_audit(audit_path)
    if result is None:
        raise RuntimeError(f"Expected {audit_path} after fit exited cleanly")
    return result


@app.function(
    image=image,
    cpu=(0.5, 0.5),
    memory=(512, 512),
    timeout=PILOT_TIMEOUT_S,
    scaledown_window=IDLE_WINDOW_S,
    volumes={str(VOL_MOUNT): volume},
)
def orchestrate_pilot(run_id: str = "kc-pilot-v1", system: str = "charged", seed: int = 42) -> dict[str, Any]:
    """Run 6 Table 20 arms on 1 system x 1 seed on L4 GPUs after ensuring dataset generation."""
    t0 = time.perf_counter()
    run_dir = VOL_MOUNT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / "pilot-complete.json"
    if marker.is_file():
        return json.loads(marker.read_text(encoding="utf-8"))
    receipt_path = run_dir / "pilot-calls.json"
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (receipt["system"], receipt["seed"]) != (system, seed):
            raise ValueError(f"Pilot configuration mismatch: {receipt_path}")
    else:
        receipt = {"system": system, "seed": seed, "data": None, "fits": {}, "fit_deadline": None}

    def save_receipt() -> None:
        pending = receipt_path.with_suffix(".tmp")
        pending.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
        pending.replace(receipt_path)
        volume.commit()

    if receipt["data"] is None:
        receipt["data"] = generate_nbody_datasets.spawn(split_scale="full").object_id
        save_receipt()
    data_info = modal.FunctionCall.from_id(receipt["data"]).get()
    if receipt["fit_deadline"] is None:
        receipt["fit_deadline"] = time.time() + FIT_TIMEOUT_S
        save_receipt()

    jobs = []
    for arm_key, arm, decoder in PRIMARY_ARMS:
        fit_id = receipt["fits"].get(arm_key)
        if fit_id is None:
            if time.time() >= receipt["fit_deadline"]:
                raise TimeoutError("Pilot GPU window expired before all arms launched")
            job = run_fit_gpu.spawn(run_id, system, arm_key, arm, decoder, seed)
            receipt["fits"][arm_key] = job.object_id
            save_receipt()
        else:
            job = modal.FunctionCall.from_id(fit_id)
        jobs.append(job)

    results = []
    errors = []
    for job in jobs:
        try:
            results.append(job.get(timeout=max(0, receipt["fit_deadline"] - time.time())))
        except Exception as error:
            errors.append(f"{job.object_id}: {error}")
            if isinstance(error, modal.exception.TimeoutError):
                job.cancel(terminate_containers=True)
    if errors:
        raise RuntimeError("Pilot failed:\n" + "\n".join(errors))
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
    marker.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return summary


def _control_jobs(run_id: str, arm_key: str, arm: str, decoder: str):
    """Charged seed-42 interventions and evaluation-only precision variants."""
    for suffix, batch, velocity, precision, checkpoint in (
        ("bs32", 32, False, "upstream", None),
        ("vel", 100, True, "upstream", None),
        ("fp32", 100, False, "all_fp32", "kc-pilot-v1"),
        ("fp64", 100, False, "all_fp64", "kc-pilot-v1"),
    ):
        yield (f"{run_id}-{suffix}", "charged", arm_key, arm, decoder, 42, "full", 200,
               batch, velocity, precision, checkpoint)


def _sweep_jobs(run_id: str, controls: bool):
    jobs = []
    priority = {"kc": 304, "kc_fd": 300, "level_c": 129, "free": 94, "lru": 89, "level_b": 83}
    for key, arm, decoder in PRIMARY_ARMS:
        estimate = priority[key]
        for system in ("charged", "gravity", "spring"):
            for seed in (42, 43, 44):
                checkpoint = "kc-pilot-v1" if (system, seed) == ("charged", 42) else None
                job = (run_id, system, key, arm, decoder, seed, "full", 200, 100, False, "upstream", checkpoint)
                jobs.append((10 if checkpoint else estimate * (1.4 if system == "gravity" else 1), job))
        if controls:
            for job, multiplier in zip(_control_jobs(run_id, key, arm, decoder), (94 / 30, 1, 0.04, 0.04)):
                jobs.append((estimate * multiplier, job))
    return [job for _, job in sorted(jobs, key=lambda pair: pair[0], reverse=True)]


def _persist_receipt(target: Path, payload: dict[str, Any]) -> None:
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(target)
    volume.commit()


@app.function(
    cpu=(0.5, 0.5),
    memory=(512, 512),
    timeout=SWEEP_TIMEOUT_S,
    scaledown_window=IDLE_WINDOW_S,
    volumes={str(VOL_MOUNT): volume},
)
def orchestrate_sweep(run_id: str = SWEEP_RUN_ID, controls: bool = True, resume_canceled: bool = False) -> dict[str, Any]:
    """Run the Table 20/23 matrix and its controls under one shared budget window."""
    if run_id != SWEEP_RUN_ID:
        raise ValueError(f"Option 1 uses the fixed run ID {SWEEP_RUN_ID}")
    volume.reload()
    manifest = VOL_MOUNT / "data/nbody_full/manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != DATASET_SHA256:
        raise ValueError("Existing N-body dataset manifest does not match Option 1")

    specs = _sweep_jobs(run_id, controls)
    run_dir = VOL_MOUNT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "sweep-calls.json"
    marker = run_dir / "sweep-complete.json"
    if path.is_file():
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt["specs"] != [list(spec) for spec in specs]:
            raise ValueError("The persisted sweep matrix differs from the requested matrix")
        if marker.is_file():
            return json.loads(marker.read_text(encoding="utf-8"))
    else:
        started = time.time()
        receipt = {
            "run_id": run_id, "dataset_sha256": DATASET_SHA256, "specs": specs, "calls": {},
            "started": started, "deadline": started + SWEEP_BUDGET_WINDOW_S,
        }
    calls = receipt["calls"]
    deadline = receipt["deadline"]
    if resume_canceled:
        attempts = receipt.setdefault("previous_attempts", {})
        for index, call in list(calls.items()):
            if call["state"] == "canceled":
                attempts.setdefault(index, []).append(calls.pop(index))

    def save() -> None:
        _persist_receipt(path, receipt)

    active = {
        index: modal.FunctionCall.from_id(call["id"])
        for index, call in calls.items() if call["state"] == "running"
    }
    save()
    try:
        while len(calls) < len(specs) or active:
            if time.time() >= deadline - 15:
                raise TimeoutError("Budget window reached; canceling remaining GPU work")
            for index, spec in enumerate(specs):
                key = str(index)
                if len(active) >= SWEEP_SLOTS:
                    break
                if key not in calls:
                    started = time.time()
                    job = run_fit_gpu.spawn(*spec, deadline=deadline)
                    active[key] = job
                    calls[key] = {"id": job.object_id, "state": "running", "started": started}
                    save()
            for index, job in list(active.items()):
                call = calls[index]
                try:
                    result = job.get(timeout=0)
                except TimeoutError:
                    if time.time() - call["started"] < FIT_TIMEOUT_S:
                        continue
                    raise TimeoutError(f"Fit exceeded its deadline: {job.object_id}") from None
                call.update(state="completed", ended=time.time(), timing=result["timing"])
                del active[index]
                save()
            if active:
                time.sleep(2)
        if any(call["state"] != "completed" for call in calls.values()):
            raise RuntimeError("Sweep contains canceled or failed fits")
        summary = {
            "run_id": run_id, "primary_fits": 54, "control_fits": 12 if controls else 0,
            "precision_evaluations": 12 if controls else 0,
            "wall_elapsed_s": time.time() - receipt["started"],
        }
        _persist_receipt(marker, summary)
        return summary
    finally:
        for index, job in active.items():
            try:
                job.cancel(terminate_containers=True)
            except Exception as exc:
                calls[index].update(state="cancel_failed", error=repr(exc), ended=time.time())
            else:
                calls[index].update(state="canceled", ended=time.time())
            save()
        volume.commit()


@app.local_entrypoint()
def option_one() -> None:
    """Launch the detached primary sweep plus all three control groups."""
    print(json.dumps(orchestrate_sweep.remote(controls=True), indent=2))


@app.function(
    cpu=(0.5, 0.5),
    memory=(512, 512),
    timeout=SWEEP_TIMEOUT_S,
    scaledown_window=IDLE_WINDOW_S,
    volumes={str(VOL_MOUNT): volume},
)
def correct_level_c_precision() -> dict[str, Any]:
    """Repeat only Level C FP64 evaluation after the initial sweep has completed."""
    volume.reload()
    sweep = VOL_MOUNT / "runs" / SWEEP_RUN_ID
    if not (sweep / "sweep-complete.json").is_file():
        raise RuntimeError("Wait for the main sweep to release its GPU slots")
    manifest = VOL_MOUNT / "data/nbody_full/manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != DATASET_SHA256:
        raise ValueError("Existing N-body dataset manifest does not match Option 1")
    original = json.loads((sweep / "sweep-calls.json").read_text(encoding="utf-8"))
    deadline = original["deadline"]
    path = sweep / "level-c-fp64-call.json"
    if path.is_file():
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt["state"] != "running":
            return receipt
        job = modal.FunctionCall.from_id(receipt["id"])
    else:
        if time.time() >= deadline - 30:
            raise TimeoutError("Original Option 1 budget window is closing")
        job = run_fit_gpu.spawn(
            f"{SWEEP_RUN_ID}-fp64-level-c", "charged", "level_c", "level_c", "tied", 42,
            rollout_fp="all_fp64", checkpoint_run=SWEEP_RUN_ID, deadline=deadline,
        )
        receipt = {"id": job.object_id, "started": time.time(), "state": "running"}
    try:
        _persist_receipt(path, receipt)
        result = job.get(timeout=min(FIT_TIMEOUT_S, max(0.0, deadline - time.time() - 15)))
        if result["protocol2"]["level_c_phase_dtype"] != "torch.float64":
            raise RuntimeError("Level C phase vector was evaluated at the wrong precision")
        receipt.update(state="completed", timing=result["timing"])
    finally:
        if receipt["state"] == "running":
            try:
                job.cancel(terminate_containers=True)
            except Exception as exc:
                receipt.update(state="cancel_failed", error=repr(exc))
            else:
                receipt["state"] = "canceled"
        receipt["ended"] = time.time()
        _persist_receipt(path, receipt)
    return receipt
