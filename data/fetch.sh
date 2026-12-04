#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
DATA_DIR="$PWD"
REPO_ROOT="$(dirname -- "$DATA_DIR")"

GENERATE_NBODY=0
SPLIT_SCALE="full"
NBODY_OUT="$DATA_DIR/raw/nbody"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --generate-nbody)
            GENERATE_NBODY=1
            shift
            ;;
        --split-scale)
            SPLIT_SCALE="${2:?missing value for --split-scale}"
            shift 2
            ;;
        --data-root)
            NBODY_OUT="${2:?missing value for --data-root}"
            shift 2
            ;;
        *)
            echo "Usage: data/fetch.sh [--generate-nbody] [--split-scale full|smoke] [--data-root PATH]" >&2
            exit 2
            ;;
    esac
done

fetch_git_pin() {
    local name=$1
    local remote=$2
    local revision=$3
    local target="$DATA_DIR/upstream/$name"

    mkdir -p "$DATA_DIR/upstream"
    if [[ ! -e "$DATA_DIR/upstream/.gitignore" ]]; then
        printf '*\n' > "$DATA_DIR/upstream/.gitignore"
    fi

    if [[ -e "$target" ]]; then
        if [[ -e "$target/.git" ]] &&
            [[ "$(git -C "$target" rev-parse HEAD)" == "$revision" ]] &&
            [[ -z "$(git -C "$target" status --porcelain --untracked-files=all)" ]]; then
            printf 'Using pinned upstream %s @ %s\n' "$name" "$revision"
            return 0
        fi
        printf 'Expected a clean checkout at %s (%s)\n' "$target" "$revision" >&2
        return 1
    fi

    local scratch
    scratch="$(mktemp -d "$DATA_DIR/upstream/.fetch.XXXXXX")"
    trap 'rm -rf -- "$scratch"' RETURN
    git -C "$scratch" init --quiet
    git -C "$scratch" -c core.autocrlf=false fetch --quiet --depth 1 "$remote" "$revision"
    git -C "$scratch" -c core.autocrlf=false checkout --quiet --detach FETCH_HEAD
    [[ "$(git -C "$scratch" rev-parse HEAD)" == "$revision" ]]
    mv -T -- "$scratch" "$target"
    printf 'Fetched pinned upstream %s @ %s\n' "$name" "$revision"
}

fetch_git_pin "kronecker-cayley" "https://github.com/Jiaqian-Janelle/NeurIPS26-Kronecker-Cayley-Stable-State-Space-Dynamics.git" "7591d56f386664f0c52a3775ff05a71bec3ddf83"
fetch_git_pin "egnn" "https://github.com/vgsatorras/egnn.git" "e9ca6c0c3e1d30a7598efbd66034121b4af8dccc"
fetch_git_pin "segnn" "https://github.com/RobDHess/Steerable-E3-GNN.git" "1b95898f6f18204b510ae127d7f38cd29f610f4d"
fetch_git_pin "nri" "https://github.com/ethanfetaya/NRI.git" "e63fcb0144bca60eb1cffed9a94489de928d6c23"

if [[ "$GENERATE_NBODY" == "0" ]]; then
    exit 0
fi

case "$SPLIT_SCALE" in
    full)
        NUM_TRAIN=3000
        NUM_VALID=2000
        NUM_TEST=2000
        ;;
    smoke)
        NUM_TRAIN=64
        NUM_VALID=32
        NUM_TEST=32
        ;;
    *)
        echo "Unsupported --split-scale: $SPLIT_SCALE (expected full or smoke)" >&2
        exit 2
        ;;
esac

if [[ "$NBODY_OUT" != /* && ! "$NBODY_OUT" =~ ^[A-Za-z]:[/\\] ]]; then
    NBODY_OUT="$REPO_ROOT/$NBODY_OUT"
fi

PYTHON_BIN="${PYTHON:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

export MPLBACKEND=Agg
mkdir -p "$NBODY_OUT/charged" "$NBODY_OUT/gravity" "$NBODY_OUT/spring"

generate_one_system() {
    local sub=$1
    local script=$2
    shift 2
    local out_sub="$NBODY_OUT/$sub"
    local work
    work="$(mktemp -d "$NBODY_OUT/.gen_${sub}.XXXXXX")"
    trap 'rm -rf -- "$work"' RETURN
    (
        cd "$work"
        "$PYTHON_BIN" -u "$script" "$@"
    )
    mv -f "$work"/*.npy "$out_sub"/
}

# Keep each simulator's seed and split order while using separate cores.
generate_one_system "charged" \
    "$DATA_DIR/upstream/egnn/n_body_system/dataset/generate_dataset.py" \
    --simulation charged --n_balls 5 --initial_vel 1 \
    --num-train "$NUM_TRAIN" --num-valid "$NUM_VALID" --num-test "$NUM_TEST" \
    --length 5000 --length_test 5000 --sample-freq 100 --seed 42 &
charged_pid=$!

generate_one_system "gravity" \
    "$DATA_DIR/upstream/segnn/nbody/dataset/generate_dataset.py" \
    --simulation gravity --n_balls 10 --initial_vel 1 \
    --num-train "$NUM_TRAIN" --num-valid "$NUM_VALID" --num-test "$NUM_TEST" \
    --length 5000 --length_test 5000 --sample-freq 100 --seed 42 &
gravity_pid=$!

generate_one_system "spring" \
    "$DATA_DIR/upstream/nri/data/generate_dataset.py" \
    --simulation springs --n-balls 5 \
    --num-train "$NUM_TRAIN" --num-valid "$NUM_VALID" --num-test "$NUM_TEST" \
    --length 5000 --length-test 5000 --sample-freq 100 --seed 42 &
spring_pid=$!

generation_failed=0
for pid in "$charged_pid" "$gravity_pid" "$spring_pid"; do
    wait "$pid" || generation_failed=1
done
if [[ "$generation_failed" == 1 ]]; then
    exit 1
fi

"$PYTHON_BIN" - "$NBODY_OUT" "$NUM_TRAIN" "$NUM_VALID" "$NUM_TEST" <<'PY'
import hashlib, json, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
split_counts = dict(zip(("train", "valid", "test"), map(int, sys.argv[2:]), strict=True))
specs = {
    "charged": ("charged5_initvel1", True),
    "gravity": ("gravity10_initvel1", False),
    "spring": ("springs5", True),
}
manifest = {}
for sub, (suf, transpose_dimN) in specs.items():
    d = root / sub
    hashes = {}
    for split, count in split_counts.items():
        for kind in ("loc", "vel"):
            p = d / f"{kind}_{split}_{suf}.npy"
            if np.load(p, mmap_mode="r").shape[0] != count:
                raise ValueError(f"Unexpected trajectory count in {p}")
            hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    tloc = np.load(d / f"loc_test_{suf}.npy")[:20]
    tvel = np.load(d / f"vel_test_{suf}.npy")[:20]
    if transpose_dimN:
        tloc = tloc.transpose(0, 1, 3, 2)
        tvel = tvel.transpose(0, 1, 3, 2)
    P = tvel.sum(axis=2)
    KE = 0.5 * (tvel ** 2).sum(axis=(2, 3))
    if tloc.shape[-1] == 3:
        L = np.cross(tloc, tvel).sum(axis=2)
    else:
        L = (tloc[..., 0] * tvel[..., 1] - tloc[..., 1] * tvel[..., 0]).sum(axis=2, keepdims=True)
    manifest[sub] = {
        "split_counts": split_counts,
        "shape_loc_test20": list(tloc.shape),
        "p0_mag_mean": float(np.linalg.norm(P[:, 0], axis=-1).mean()),
        "linmom_drift_end_mean": float(np.linalg.norm(P[:, -1] - P[:, 0], axis=-1).mean()),
        "angmom_drift_end_mean": float(np.linalg.norm(L[:, -1] - L[:, 0], axis=-1).mean()),
        "ke_drift_end_mean": float(np.abs(KE[:, -1] - KE[:, 0]).mean()),
        "sha256": hashes,
    }
pending = root / "manifest.tmp"
pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
pending.replace(root / "manifest.json")
print(json.dumps(manifest, indent=2))
PY
