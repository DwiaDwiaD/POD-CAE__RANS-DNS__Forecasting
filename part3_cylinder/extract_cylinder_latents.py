#!/usr/bin/env python3
"""Encode full-resolution oscillating-cylinder multisine runs with the trained CAE (v2).

STEP 2 of 3.  For every one of the 12 multisine runs this script writes

    <key>_latent.npy   (N_time, latent_dim)   float32   CAE latent trajectory, every snapshot
    <key>_y.npy        (N_time,)              float64   imposed cylinder displacement y(t)  [m]
    <key>_cy.npy       (N_time,)              float64   lift coefficient (diagnostic only)

plus latent_metadata.json.

Why y(t) is exported: in this benchmark the cylinder motion is IMPOSED, so y(t) is a known
input of the system at prediction time.  The wake response cannot be forecast over ~1900
steps from the initial state alone (the old LSTM tried), but it can be forecast when the known
forcing is fed to the model.  lstm_cylinder_rollout.py uses these files as the exogenous input.

The model architecture, split (train / val / test) and normaliser are read from the CAE output
folder, so they cannot drift out of sync with the CAE training run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

try:
    from cae_cylinder_fast import (
        CylinderCAE,
        DEFAULT_TEST_KEYS,
        DEFAULT_VAL_KEYS,
        EXPECTED_NX,
        EXPECTED_NY,
        MULTISINE_KEYS,
        _make_grid_mapping,
        configure_torch_threads,
        find_cae_checkpoint,
        load_cae,
        load_normalizer_file,
    )
except ImportError as exc:
    raise ImportError(
        "Could not import cae_cylinder_fast.py (v2). Keep this extraction script in the "
        "same folder as cae_cylinder_fast.py."
    ) from exc


def field_time_length(dataset: h5py.Dataset, n_points: int) -> tuple[int, int]:
    """Return (number_of_frames, point_axis) for a 2-D HDF5 field."""
    if dataset.ndim != 2:
        raise ValueError(f"{dataset.name} must be 2-D; found shape {dataset.shape}.")
    if dataset.shape[0] == n_points:
        return int(dataset.shape[1]), 0
    if dataset.shape[1] == n_points:
        return int(dataset.shape[0]), 1
    raise ValueError(
        f"{dataset.name} has shape {dataset.shape}; neither dimension equals the {n_points} grid points."
    )


def read_field_chunk(dataset: h5py.Dataset, point_axis: int, start: int, stop: int) -> np.ndarray:
    """Read a time range and return float32 with shape (frames, points)."""
    if point_axis == 0:  # stored as (points, time)
        result = np.asarray(dataset[:, start:stop], dtype=np.float32).T
    else:                # stored as (time, points)
        result = np.asarray(dataset[start:stop, :], dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite values found in {dataset.name}, frames {start}:{stop}.")
    return np.ascontiguousarray(result)


def read_series(group: h5py.Group, name: str, n_frames: int, required: bool) -> np.ndarray | None:
    """Read a 1 x N / N x 1 / N MATLAB vector as float64 (N,)."""
    if name not in group:
        if required:
            raise KeyError(f"{group.name} has no '{name}' dataset.")
        return None
    values = np.asarray(group[name][()], dtype=np.float64).reshape(-1)
    if values.size != n_frames:
        raise ValueError(f"{group.name}/{name} has {values.size} samples; expected {n_frames}.")
    if not np.isfinite(values).all():
        raise ValueError(f"{group.name}/{name} contains non-finite values.")
    return values


def encode_one_run(run_group: h5py.Group, key: str, point_order: np.ndarray, n_points: int,
                   mean_field: np.ndarray, std: np.ndarray, model: CylinderCAE,
                   device: torch.device, output_dir: Path, batch_size: int, chunk_size: int,
                   dt: float) -> dict:
    if "Vx_grid" not in run_group or "Vy_grid" not in run_group:
        raise KeyError(f"{run_group.name} must contain Vx_grid and Vy_grid.")
    vx_ds, vy_ds = run_group["Vx_grid"], run_group["Vy_grid"]
    nt, vx_axis = field_time_length(vx_ds, n_points)
    nt_y, vy_axis = field_time_length(vy_ds, n_points)
    if nt != nt_y:
        raise ValueError(f"Vx/Vy frame counts differ in {key}: {nt} vs {nt_y}.")

    # Imposed displacement (required) and lift coefficient (optional diagnostic).
    y = read_series(run_group, "y", nt, required=True)
    cy = read_series(run_group, "cy", nt, required=False)
    measured_dt = None
    t = read_series(run_group, "time", nt, required=False)
    if t is not None and nt > 1:
        measured_dt = float(np.median(np.diff(t)))
        if abs(measured_dt - dt) > 1e-3 * dt:
            print(f"  WARNING {key}: time vector implies dt={measured_dt:g} s but --dt={dt:g} s.", flush=True)
    np.save(output_dir / f"{key}_y.npy", y)
    if cy is not None:
        np.save(output_dir / f"{key}_cy.npy", cy)

    latent_path = output_dir / f"{key}_latent.npy"
    latent_map = np.lib.format.open_memmap(latent_path, mode="w+", dtype=np.float32,
                                           shape=(nt, model.latent_dim))
    mean = mean_field[None]
    scale = std[None, :, None, None]
    written = 0
    with torch.inference_mode():
        for chunk_start in range(0, nt, chunk_size):
            chunk_stop = min(chunk_start + chunk_size, nt)
            vx = read_field_chunk(vx_ds, vx_axis, chunk_start, chunk_stop)
            vy = read_field_chunk(vy_ds, vy_axis, chunk_start, chunk_stop)
            if vx.shape != vy.shape:
                raise ValueError(f"Vx/Vy chunk shapes differ in {key}: {vx.shape}/{vy.shape}.")
            # Same point -> image mapping as the CAE training arrays.
            vx_grid = vx[:, point_order].reshape(-1, EXPECTED_NY, EXPECTED_NX)
            vy_grid = vy[:, point_order].reshape(-1, EXPECTED_NY, EXPECTED_NX)
            physical = np.stack((vx_grid, vy_grid), axis=1).astype(np.float32, copy=False)
            normalized = ((physical - mean) / scale).astype(np.float32, copy=False)
            for local_start in range(0, len(normalized), batch_size):
                batch = np.ascontiguousarray(normalized[local_start:local_start + batch_size])
                latent = model.encode(torch.from_numpy(batch).to(device)).cpu().numpy().astype(np.float32)
                g0 = chunk_start + local_start
                latent_map[g0:g0 + len(latent)] = latent
                written += len(latent)
    latent_map.flush()
    del latent_map
    if written != nt:
        raise RuntimeError(f"Only encoded {written}/{nt} frames for {key}.")
    print(f"Saved {key}: {nt} frames | y range [{y.min():+.4f}, {y.max():+.4f}] m -> {latent_path.name}", flush=True)
    return {"frames": nt, "measured_dt": measured_dt}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract full-resolution CAE latent sequences and forcing y(t).")
    p.add_argument("--mat-file", type=Path, required=True)
    p.add_argument("--cae-dir", type=Path, default=Path("cae_cylinder_fast_output"))
    p.add_argument("--latent-dim", type=int, default=None,
                   help="Only needed if the CAE folder holds checkpoints for several latent sizes.")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Default: <cae-dir>/latent_sequences")
    p.add_argument("--test-keys", nargs="+", default=None, choices=list(MULTISINE_KEYS),
                   help="Default: read from cae_summary.json (must match the CAE training split).")
    p.add_argument("--val-keys", nargs="+", default=None, choices=list(MULTISINE_KEYS),
                   help="Default: read from cae_summary.json.")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=None)
    p.add_argument("--dt", type=float, default=0.025, help="Snapshot interval [s] (README: 40 Hz).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.chunk_size < 1 or args.dt <= 0:
        raise ValueError("batch-size/chunk-size must be positive and dt must be > 0.")
    if not args.mat_file.is_file():
        raise FileNotFoundError(f"MATLAB dataset not found: {args.mat_file}")

    summary_path = args.cae_dir / "cae_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    test_keys = list(args.test_keys or summary.get("test_keys") or DEFAULT_TEST_KEYS)
    val_keys = list(args.val_keys or summary.get("val_keys") or DEFAULT_VAL_KEYS)
    if summary:
        if summary.get("test_keys") and sorted(test_keys) != sorted(summary["test_keys"]):
            raise ValueError(f"--test-keys {test_keys} disagree with the CAE run {summary['test_keys']}.")
        if summary.get("val_keys") and sorted(val_keys) != sorted(summary["val_keys"]):
            raise ValueError(f"--val-keys {val_keys} disagree with the CAE run {summary['val_keys']}.")
    if set(test_keys) & set(val_keys):
        raise ValueError("test-keys and val-keys must be disjoint.")
    train_keys = [k for k in MULTISINE_KEYS if k not in test_keys and k not in val_keys]

    output_dir = args.output_dir or (args.cae_dir / "latent_sequences")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = find_cae_checkpoint(args.cae_dir, args.latent_dim)
    normalizer_path = args.cae_dir / "cae_normalizer.npz"

    configure_torch_threads(args.num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    model, ckpt = load_cae(checkpoint_path, device)
    latent_dim = model.latent_dim
    mean_field, std = load_normalizer_file(normalizer_path)

    print("\nLATENT EXTRACTION SPLIT", flush=True)
    print(f"  CAE-training runs ({len(train_keys)}): {train_keys}", flush=True)
    print(f"  Validation run(s) : {val_keys}", flush=True)
    print(f"  Test run(s)       : {test_keys}", flush=True)
    print(f"  Latent dimension  : {latent_dim}  | checkpoint: {checkpoint_path.name}", flush=True)
    print(f"  Output            : {output_dir.resolve()}", flush=True)

    frame_info: dict[str, dict] = {}
    with h5py.File(args.mat_file, "r") as h5:
        try:
            multisines = h5["data_structure"]["multisines"]
        except KeyError as exc:
            raise KeyError("Could not find data_structure/multisines in the MAT file.") from exc
        missing = [k for k in MULTISINE_KEYS if k not in multisines]
        if missing:
            raise KeyError(f"Missing experiments in MAT file: {missing}")

        grid_points = np.asarray(multisines[MULTISINE_KEYS[0]]["grid_points"][()], dtype=np.float64)
        x_values, y_values, iy, ix = _make_grid_mapping(grid_points)
        point_order = np.argsort(iy * EXPECTED_NX + ix)
        n_points = EXPECTED_NX * EXPECTED_NY
        for key in MULTISINE_KEYS:
            gp = np.asarray(multisines[key]["grid_points"][()], dtype=np.float64)
            if gp.shape != grid_points.shape or not np.allclose(gp, grid_points, rtol=0, atol=1e-12):
                raise ValueError(f"Grid coordinates in {key} differ from the reference grid.")

        for key in MULTISINE_KEYS:
            frame_info[key] = encode_one_run(
                multisines[key], key, point_order, n_points, mean_field, std, model, device,
                output_dir, args.batch_size, args.chunk_size, args.dt)

    metadata = {
        "dataset": str(args.mat_file.resolve()),
        "cae_checkpoint": str(checkpoint_path.resolve()),
        "normalizer": str(normalizer_path.resolve()),
        "latent_dim": latent_dim,
        "input_fields": ["Vx", "Vy"],
        "grid_shape_yx": [EXPECTED_NY, EXPECTED_NX],
        "snapshot_interval_seconds": args.dt,
        "sampling_frequency_hz": 1.0 / args.dt,
        "encoding_resolution": "every original snapshot; no temporal subsampling",
        "training_keys": train_keys,
        "val_keys": val_keys,
        "test_keys": test_keys,
        "frame_counts": {k: v["frames"] for k, v in frame_info.items()},
        "files": {k: f"{k}_latent.npy" for k in MULTISINE_KEYS},
        "forcing_files": {k: f"{k}_y.npy" for k in MULTISINE_KEYS},
        "forcing_description": "imposed cross-flow cylinder displacement y(t) in metres; known input at forecast time",
        "lift_files": {k: f"{k}_cy.npy" for k in MULTISINE_KEYS},
        "array_layout": "(time, latent_dimension)",
    }
    metadata_path = output_dir / "latent_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved metadata: {metadata_path}", flush=True)
    print("Latent extraction complete.", flush=True)
    print("Next: python lstm_cylinder_rollout.py --latent-dir "
          f"{output_dir} --cae-dir {args.cae_dir}", flush=True)


if __name__ == "__main__":
    main()
