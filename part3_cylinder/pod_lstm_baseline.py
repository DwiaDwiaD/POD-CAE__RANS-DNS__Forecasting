#!/usr/bin/env python3
"""POD-32 + forced-LSTM baseline for the oscillating-cylinder benchmark.

The POD spatial basis is fitted ONLY on the 10 training runs.  The same forced
autoregressive LSTM implementation and training protocol used by the CAE-LSTM
are applied to the 32 POD coefficients.

Evaluations: teacher-forced one-step, one uninterrupted autonomous rollout,
and 20 overlapping 10-second forecasts.  Every field metric is fluctuation
relative L2 using the CAE training mean field as its denominator.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import cylinder_pod_baseline as pod
import lstm_cylinder_rollout as lstm
from cae_cylinder_fast import load_normalizer_file


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mat-file", type=Path, required=True)
    p.add_argument("--cae-dir", type=Path, default=Path("cae_backup"))
    p.add_argument("--latent-dir", type=Path, default=Path("cae_cylinder_fast_output/latent_sequences"))
    p.add_argument("--lstm-output-dir", type=Path, default=Path("lstm_cylinder_output"),
                   help="Existing CAE-LSTM run; its selected config and ensemble count are reused.")
    p.add_argument("--test-field", type=Path, default=Path("test_fields_fullres/A0p25_1_VxVy.npy"))
    p.add_argument("--output-dir", type=Path, default=Path("pod_lstm_output"))
    p.add_argument("--modes", type=int, default=32)
    p.add_argument("--pod-stride", type=int, default=4)
    p.add_argument("--epochs-per-stage", type=int, default=16)
    p.add_argument("--windows-per-epoch", type=int, default=3072)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-unrolled", type=int, default=8192)
    p.add_argument("--num-threads", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def make_training_args(summary: dict, args) -> SimpleNamespace:
    horizons = [int(v) for v in summary.get("horizon_curriculum", [8, 16, 32, 64, 128, 256])]
    return SimpleNamespace(
        loss_beta=0.5, state_clip=8.0, ema_decay=0.99,
        lr=1e-3, lr_min=5e-5, stage_lr_decay=0.8, weight_decay=1e-4,
        grad_clip=1.0, epochs_per_stage=args.epochs_per_stage,
        windows_per_epoch=args.windows_per_epoch, batch_size=args.batch_size,
        max_unrolled=args.max_unrolled, noise=0.02, tf_weight=0.25, tf_burn=8,
        val_horizon=256, val_window_stride=10,
        horizon_list=horizons, seed=args.seed,
    )


def lift_fields(coeff: np.ndarray, mean: np.ndarray, std: np.ndarray,
                phi: np.ndarray) -> np.ndarray:
    return pod.lift(np.asarray(coeff, dtype=np.float64), mean, std, phi).astype(np.float32)


def field_metric(pred: np.ndarray, truth: np.ndarray, mean: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)[None]
    err = np.square(pred - truth).sum(axis=(0, 2, 3))
    flu = np.square(truth - mean).sum(axis=(0, 2, 3))
    return {
        "Vx": float(np.sqrt(err[0] / max(flu[0], 1e-30))),
        "Vy": float(np.sqrt(err[1] / max(flu[1], 1e-30))),
    }


def per_frame_metric(pred: np.ndarray, truth: np.ndarray, mean: np.ndarray) -> np.ndarray:
    denom = np.square(np.asarray(truth, dtype=np.float64) - mean[None]).sum(axis=(2, 3))
    numer = np.square(np.asarray(pred, dtype=np.float64) - truth).sum(axis=(2, 3))
    return np.sqrt(numer / np.maximum(denom, 1e-30))


def denormalize_prediction(pred_norm: np.ndarray, member: dict) -> np.ndarray:
    norm = member["norm"]
    return pred_norm * norm.z_std + norm.z_mean


def main():
    args = parse_args()
    for path, label in [
        (args.mat_file, "MAT file"),
        (args.cae_dir / "cae_normalizer.npz", "CAE normalizer"),
        (args.lstm_output_dir / "lstm_rollout_summary.json", "existing CAE-LSTM summary"),
        (args.test_field, "full-resolution test fields"),
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = args.latent_dir / "latent_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Latent metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    lstm_summary = json.loads((args.lstm_output_dir / "lstm_rollout_summary.json").read_text(encoding="utf-8"))
    test_key = lstm_summary.get("test_key", "A0p25_1")
    if test_key != "A0p25_1":
        raise ValueError(f"This comparison package is configured for A0p25_1; found {test_key}.")
    val_keys = list(lstm_summary.get("val_keys", ["A0p20_2"]))
    if len(val_keys) != 1:
        raise ValueError(f"Expected the original single validation run A0p20_2; found {val_keys}.")
    val_key = val_keys[0]
    train_keys = list(lstm_summary.get("train_keys", pod.TRAIN_KEYS))
    if set(train_keys) != set(pod.TRAIN_KEYS):
        raise ValueError("Train split differs from cylinder_pod_baseline.py; refusing an inconsistent comparison.")

    # Reuse the actual CAE-LSTM architecture and ensemble count, so only the
    # spatial representation (CAE latent vs POD coefficients) changes.
    cfg_data = lstm_summary.get("config")
    if not cfg_data:
        raise ValueError("Existing LSTM summary lacks the selected model config.")
    cfg = lstm.Config(**cfg_data)
    ensemble_size = int(lstm_summary.get("ensemble_size", 1))
    if ensemble_size < 1:
        ensemble_size = 1
    horizons = [int(v) for v in lstm_summary.get("horizon_curriculum", [8, 16, 32, 64, 128, 256])]
    print("POD + LSTM baseline", flush=True)
    print(f"  Device: {'cuda' if torch.cuda.is_available() else 'cpu'}", flush=True)
    print(f"  POD modes: {args.modes} | POD training stride: {args.pod_stride}", flush=True)
    print(f"  Reused CAE-LSTM config: {cfg} | ensemble={ensemble_size}", flush=True)
    print(f"  Split: train={len(train_keys)} runs | val={val_key} | test={test_key}", flush=True)

    lstm.set_seed(args.seed)
    lstm.configure_torch_threads(args.num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean_field, field_std = load_normalizer_file(args.cae_dir / "cae_normalizer.npz")
    mean_field = mean_field.astype(np.float64)
    field_std = field_std.astype(np.float64)
    dt = float(metadata.get("snapshot_interval_seconds", 0.025))

    # Load the field records and fit the POD spatial basis using training runs only.
    print("\nLoading velocity fields from MAT file...", flush=True)
    field_runs = pod.load_runs(args.mat_file)
    print(f"\nFitting POD basis from training runs only (r={args.modes})...", flush=True)
    phi, energy = pod.fit_pod(field_runs, mean_field, field_std, args.modes, args.pod_stride)
    if phi.shape[1] != args.modes:
        raise RuntimeError(f"POD returned {phi.shape[1]} modes; expected exactly {args.modes}.")
    print(f"  Energy captured by {args.modes} modes: {100*np.sum(energy[:args.modes]):.4f}%", flush=True)

    # Project every run into the common 32-dimensional POD coefficient space.
    coefficient_runs = {}
    y_runs = {}
    for key in pod.MULTISINE_KEYS:
        coeff = pod.project(field_runs[key]["V"], mean_field, field_std, phi)
        y = np.asarray(field_runs[key]["y"], dtype=np.float64)
        if len(coeff) != len(y):
            raise ValueError(f"{key}: POD coefficient and forcing lengths differ.")
        coefficient_runs[key] = coeff.astype(np.float32)
        y_runs[key] = y
        print(f"  Projected {key}: {coeff.shape}", flush=True)
    del field_runs
    gc.collect()

    basis_path = args.output_dir / f"pod_basis_{args.modes}.npz"
    np.savez_compressed(basis_path, phi=phi, energy=energy, mean_field=mean_field, field_std=field_std,
                        training_keys=np.asarray(train_keys), pod_stride=args.pod_stride)

    # Create exactly the same Run objects consumed by the existing LSTM training code.
    runs = {
        key: lstm.Run(key, coefficient_runs[key], y_runs[key])
        for key in pod.MULTISINE_KEYS
    }
    train_runs = [runs[k] for k in train_keys]
    val_runs = [runs[val_key]]
    test_run = runs[test_key]
    if test_run.z.shape[1] != args.modes:
        raise RuntimeError("POD coefficient dimension does not match requested mode count.")

    train_args = make_training_args(lstm_summary, args)
    if horizons != train_args.horizon_list:
        raise RuntimeError("Horizon configuration mismatch.")
    L = int(cfg.lookback)
    N = len(test_run.z)
    H = min(400, N - L)
    stride = 80
    if H != 400:
        raise ValueError(f"Test run too short for 10-second forecasts: N={N}, lookback={L}.")
    origins = np.arange(0, N - L - H + 1, stride, dtype=np.int64)
    if len(origins) != 20:
        raise ValueError(f"Expected 20 ten-second forecast starts; got {len(origins)}.")
    print(f"  Evaluation: one-step + {(N-L)*dt:.2f}s uninterrupted + {len(origins)} x {H*dt:.1f}s windows",
          flush=True)

    # Select epoch on validation, then refit the selected architecture on train+validation.
    selector = lstm.fit_member(cfg, train_runs, val_runs, train_args, dt, args.seed, device,
                               label="POD-LSTM-select")
    best_epoch = int(selector["best_epoch"])
    print(f"  Selected epoch {best_epoch}; refitting {ensemble_size} member(s) on train+validation.",
          flush=True)
    members = []
    models = []
    for i in range(ensemble_size):
        member = lstm.fit_member(
            cfg, train_runs + val_runs, [], train_args, dt,
            args.seed + 1000 * (i + 1), device, stop_epoch=best_epoch,
            label=f"POD-LSTM-refit{i}",
        )
        member["selection_val_loss"] = selector["best_val"]
        member["history"] = selector["history"]
        members.append(member)
        lstm.save_member(args.output_dir / f"pod_lstm_member_{i}.pth", member,
                         train_args.state_clip, True)
        models.append(lstm.instantiate(member, train_args.state_clip, device))
        gc.collect()

    # Test data and fixed train-mean denominator.
    zn_en = [lstm.normalize_run(test_run, member["norm"], dt) for member in members]
    target_coeff = test_run.z[L:].astype(np.float32)
    target_fields = np.asarray(np.load(args.test_field, mmap_mode="r")[L:], dtype=np.float32)
    if target_fields.shape != (N-L, 2, pod.NY, pod.NX):
        raise ValueError(f"Unexpected test field shape after warm-up: {target_fields.shape}.")

    # 1) Teacher-forced one-step: each context comes from the true POD coefficients.
    one_step_coeffs = []
    auto_coeffs = []
    window_coeffs = []
    for model, member, (zn, en) in zip(models, members, zn_en):
        one_n = lstm.predict_one_step_norm(model, zn, en, L, device)
        one_step_coeffs.append(denormalize_prediction(one_n, member))
        auto_n = lstm.predict_autonomous_norm(model, zn, en, L, device)
        auto_coeffs.append(denormalize_prediction(auto_n, member))
        win_n = lstm.predict_windows_norm(model, zn, en, L, H, origins, device)
        norm = member["norm"]
        window_coeffs.append(win_n * norm.z_std + norm.z_mean)

    one_step_coeff = np.mean(one_step_coeffs, axis=0)
    auto_coeff = np.mean(auto_coeffs, axis=0)
    win_coeff = np.mean(window_coeffs, axis=0)

    one_step_fields = lift_fields(one_step_coeff, mean_field, field_std, phi)
    auto_fields = lift_fields(auto_coeff, mean_field, field_std, phi)
    pod_floor_fields = lift_fields(target_coeff, mean_field, field_std, phi)

    one_step_metric = field_metric(one_step_fields, target_fields, mean_field)
    auto_metric = field_metric(auto_fields, target_fields, mean_field)
    floor_metric = field_metric(pod_floor_fields, target_fields, mean_field)

    # Accumulate the 20 windows one at a time to avoid materialising an
    # approximately 0.8-GB (20,400,2,61,105) float64 tensor.
    truth_mem = np.load(args.test_field, mmap_mode="r")
    win_err = np.zeros((H, 2), dtype=np.float64)
    win_flu = np.zeros((H, 2), dtype=np.float64)
    for j, origin in enumerate(origins):
        start = int(origin + L)
        pred_window = lift_fields(win_coeff[j], mean_field, field_std, phi).astype(np.float64)
        true_window = np.asarray(truth_mem[start:start + H], dtype=np.float64)
        win_err += np.square(pred_window - true_window).sum(axis=(2, 3))
        win_flu += np.square(true_window - mean_field[None]).sum(axis=(2, 3))
        del pred_window, true_window
    lead = np.sqrt(win_err / np.maximum(win_flu, 1e-30))
    win_metric = {
        "Vx": float(np.sqrt(win_err[:, 0].sum() / max(win_flu[:, 0].sum(), 1e-30))),
        "Vy": float(np.sqrt(win_err[:, 1].sum() / max(win_flu[:, 1].sum(), 1e-30))),
    }

    auto_per_frame = per_frame_metric(auto_fields, target_fields, mean_field)
    floor_per_frame = per_frame_metric(pod_floor_fields, target_fields, mean_field)
    np.save(args.output_dir / f"{test_key}_pod_lstm_autonomous_fields.npy",
            auto_fields.transpose(0, 2, 3, 1).astype(np.float32))
    np.save(args.output_dir / f"{test_key}_pod_lstm_autonomous_coefficients.npy",
            auto_coeff.astype(np.float32))
    np.save(args.output_dir / f"{test_key}_pod_lstm_one_step_coefficients.npy",
            one_step_coeff.astype(np.float32))
    np.savez_compressed(args.output_dir / "pod_lstm_arrays.npz",
                        lead=lead, per_frame=auto_per_frame, floor_frame=floor_per_frame,
                        pod_energy=energy, origins=origins)

    with (args.output_dir / f"{test_key}_pod_lstm_autonomous_error.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["forecast_time_s", "Vx_fluct_rel_l2", "Vy_fluct_rel_l2",
                         "Vx_POD_floor", "Vy_POD_floor"])
        for i in range(len(auto_per_frame)):
            writer.writerow([(i+1)*dt, *auto_per_frame[i].tolist(), *floor_per_frame[i].tolist()])
    with (args.output_dir / f"{test_key}_pod_lstm_windowed_error.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lead_step", "lead_time_s", "Vx_fluct_rel_l2", "Vy_fluct_rel_l2"])
        for i in range(H):
            writer.writerow([i+1, (i+1)*dt, *lead[i].tolist()])

    summary = {
        "method": "POD-32 + forced autoregressive LSTM",
        "test_key": test_key,
        "split": {"train": train_keys, "val": val_key, "test": test_key},
        "pod_modes": int(args.modes),
        "pod_training_stride": int(args.pod_stride),
        "pod_energy_captured": float(np.sum(energy[:args.modes])),
        "forcing_features": ["y", "dy_dt"],
        "config": {"hidden": cfg.hidden, "layers": cfg.layers, "lookback": cfg.lookback,
                   "dropout": cfg.dropout},
        "ensemble_size": int(ensemble_size),
        "best_validation_epoch": best_epoch,
        "best_validation_score": float(selector["best_val"]),
        "horizon_curriculum": horizons,
        "one_step_fields_fluct_rel_l2": one_step_metric,
        "autonomous_fields_fluct_rel_l2": auto_metric,
        "pod_projection_floor_fluct_rel_l2": floor_metric,
        "windowed_10s_fields_fluct_rel_l2": win_metric,
        "windowed_protocol": {"n_starts": int(len(origins)), "horizon_frames": int(H),
                              "horizon_seconds": float(H*dt), "start_stride_frames": int(stride)},
        "windowed_by_lead_step": {str(k): lead[k-1].tolist() for k in (1, 10, 40, 100, 200, 400)},
        "metric_definition": "fluctuation relative L2 = ||prediction-truth|| / ||truth-training_mean_field||",
        "note": "POD basis fitted using training runs only; the test run is projected but never used to fit modes.",
    }
    (args.output_dir / "pod_lstm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nPOD+LSTM RESULTS (fluctuation relative L2, Vx / Vy)", flush=True)
    print(f"  Teacher-forced one-step : {one_step_metric['Vx']:.4f} / {one_step_metric['Vy']:.4f}", flush=True)
    print(f"  Autonomous 49-s rollout : {auto_metric['Vx']:.4f} / {auto_metric['Vy']:.4f}", flush=True)
    print(f"  POD-32 projection floor : {floor_metric['Vx']:.4f} / {floor_metric['Vy']:.4f}", flush=True)
    print(f"  20 x 10-s forecasts     : {win_metric['Vx']:.4f} / {win_metric['Vy']:.4f}", flush=True)
    print(f"  Summary: {args.output_dir / 'pod_lstm_summary.json'}", flush=True)

    del models, members, runs, coefficient_runs, y_runs
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
