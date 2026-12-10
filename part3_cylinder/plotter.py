#!/usr/bin/env python3
"""Generate final CAE-LSTM / POD-LSTM / CAE-linear comparison tables and figures."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lstm_cylinder_rollout as lstm
from cae_cylinder_fast import find_cae_checkpoint, load_cae, load_normalizer_file


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--mat-file", type=Path, default=None)
    p.add_argument("--test-key", default="A0p25_1")
    p.add_argument("--snapshot-time", type=float, default=29.0,
                   help="Seconds after autonomous rollout start for the field snapshot.")
    p.add_argument("--device", default=None, choices=["cuda", "cpu"])
    return p.parse_args()


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required results file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    data = np.genfromtxt(path, delimiter=",", names=True)
    if data.shape == ():
        data = np.array([data], dtype=data.dtype)
    return {name: np.asarray(data[name]) for name in data.dtype.names}


def decode_latents(cae, latents: np.ndarray, mean: np.ndarray, std: np.ndarray,
                   device: torch.device, batch_size: int = 128) -> np.ndarray:
    chunks = []
    cae.eval()
    with torch.inference_mode():
        for start in range(0, len(latents), batch_size):
            z = torch.as_tensor(np.asarray(latents[start:start+batch_size], dtype=np.float32),
                                device=device)
            x = cae.decode(z).cpu().numpy()
            chunks.append(x * std[None, :, None, None] + mean[None])
    return np.concatenate(chunks, axis=0)


def field_fluct_rel(pred: np.ndarray, truth: np.ndarray, mean: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    den = np.square(truth - mean[None]).sum(axis=(0, 2, 3))
    err = np.square(pred - truth).sum(axis=(0, 2, 3))
    return {"Vx": float(np.sqrt(err[0] / max(den[0], 1e-30))),
            "Vy": float(np.sqrt(err[1] / max(den[1], 1e-30)))}


def calculate_cae_lstm_one_step(root: Path, key: str, test_fields: np.ndarray,
                                device: torch.device) -> dict:
    """Decode teacher-forced one-step predictions from the EXISTING trained LSTM checkpoints."""
    latent_dir = root / "cae_cylinder_fast_output" / "latent_sequences"
    lstm_dir = root / "lstm_cylinder_output"
    cae_dir = root / "cae_backup"
    metadata = lstm.load_metadata(latent_dir)
    latent_dim = int(metadata["latent_dim"])
    dt = float(metadata.get("snapshot_interval_seconds", 0.025))
    z = np.asarray(np.load(latent_dir / f"{key}_latent.npy"), dtype=np.float32)
    y_path = latent_dir / f"{key}_y.npy"
    y = np.asarray(np.load(y_path), dtype=np.float64) if y_path.is_file() else None
    ckpts = sorted(lstm_dir.glob("lstm_member_*.pth"))
    if not ckpts:
        raise FileNotFoundError(f"No saved CAE-LSTM members found in {lstm_dir}.")
    members = [lstm.load_member(path, device) for path in ckpts]
    lookback = int(members[0]["cfg"].lookback)
    run = lstm.Run(key, z, y if members[0]["use_forcing"] else None)
    pred_members = []
    for member in members:
        model = lstm.instantiate(member, member["state_clip"], device)
        zn, en = lstm.normalize_run(run, member["norm"], dt)
        pred_n = lstm.predict_one_step_norm(model, zn, en, lookback, device)
        pred_members.append(pred_n * member["norm"].z_std + member["norm"].z_mean)
        del model
    pred_latent = np.mean(pred_members, axis=0).astype(np.float32)
    cae_checkpoint = find_cae_checkpoint(cae_dir, latent_dim=latent_dim)
    cae, _ = load_cae(cae_checkpoint, device)
    mean_field, field_std = load_normalizer_file(cae_dir / "cae_normalizer.npz")
    pred_fields = decode_latents(cae, pred_latent, mean_field, field_std, device)
    result = field_fluct_rel(pred_fields, np.asarray(test_fields[lookback:], dtype=np.float32), mean_field)
    return {"metrics": result, "lookback": lookback, "predicted_latent": pred_latent,
            "cae": cae, "mean_field": mean_field, "field_std": field_std}


def method_metric_rows(one_step: dict, lstm_summary: dict, pod_summary: dict,
                       linear_summary: dict) -> list[dict]:
    lstm_auto = lstm_summary["test_results"]["autonomous_fields_ensemble_mean"]["fluctuation_relative_l2"]
    lstm_win = lstm_summary["test_results"]["windowed"]["fluctuation_relative_l2_over_all_leads"]
    pod_auto = pod_summary["autonomous_fields_fluct_rel_l2"]
    pod_win = pod_summary["windowed_10s_fields_fluct_rel_l2"]
    linear = linear_summary["linear_latent_model"]
    methods = {
        "CAE + LSTM": {
            "One-step": one_step,
            "49-s autonomous": lstm_auto,
            "20 x 10-s windows": lstm_win,
        },
        "POD-32 + LSTM": {
            "One-step": pod_summary["one_step_fields_fluct_rel_l2"],
            "49-s autonomous": pod_auto,
            "20 x 10-s windows": pod_win,
        },
        "CAE + Linear": {
            "One-step": linear["one_step_fields_fluct_rel_l2"],
            "49-s autonomous": linear["autonomous_fields_fluct_rel_l2"],
            "20 x 10-s windows": linear["windowed_10s_fluct_rel_l2"],
        },
    }
    rows = []
    for method, scopes in methods.items():
        for scope, vals in scopes.items():
            rows.append({"method": method, "forecast": scope,
                         "Vx_percent": 100.0 * float(vals["Vx"]),
                         "Vy_percent": 100.0 * float(vals["Vy"])})
    return rows


def save_tables(out_dir: Path, rows: list[dict], test_key: str):
    csv_path = out_dir / "comparison_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "forecast", "Vx_percent", "Vy_percent"])
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "comparison_metrics.json").write_text(
        json.dumps({"test_key": test_key, "metric": "fluctuation relative L2 [%]", "results": rows},
                   indent=2), encoding="utf-8")
    lines = [
        f"# Cylinder ROM comparison — held-out run {test_key}",
        "",
        "Metric: fluctuation relative L2 [%] = 100 × ||prediction − truth||₂ / ||truth − training-mean-field||₂.",
        "",
        "| Method | Forecast | Vx error [%] | Vy error [%] |",
        "|---|---|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['method']} | {r['forecast']} | {r['Vx_percent']:.3f} | {r['Vy_percent']:.3f} |")
    (out_dir / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_windowed(out_dir: Path, root: Path, key: str):
    lstm_csv = read_csv(root / "lstm_cylinder_output" / f"{key}_windowed_error_by_lead.csv")
    linear_npz = np.load(root / "cae_linear_output" / "cylinder_baseline_arrays.npz")
    pod_npz = np.load(root / "pod_lstm_output" / "pod_lstm_arrays.npz")
    lin = np.asarray(linear_npz["lead_linear"])
    pod_lead = np.asarray(pod_npz["lead"])
    t = np.arange(1, 401) * 0.025

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    ax.plot(lstm_csv["lead_time_s"], 100*lstm_csv["Vx_fluct_rel_l2"], label="CAE + LSTM (Vx)")
    ax.plot(lstm_csv["lead_time_s"], 100*lstm_csv["Vy_fluct_rel_l2"], "--", label="CAE + LSTM (Vy)")
    ax.plot(t, 100*pod_lead[:, 0], label="POD-32 + LSTM (Vx)")
    ax.plot(t, 100*pod_lead[:, 1], "--", label="POD-32 + LSTM (Vy)")
    ax.plot(t, 100*lin[:, 0], label="CAE + Linear (Vx)")
    ax.plot(t, 100*lin[:, 1], "--", label="CAE + Linear (Vy)")
    ax.set_xlabel("Forecast lead time [s]")
    ax.set_ylabel("Fluctuation relative L2 error [%]")
    ax.set_title(f"{key}: 10-s windowed forecasts (20 starts)")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_windowed_forecast.png", dpi=200)
    plt.close(fig)


def plot_autonomous(out_dir: Path, root: Path, key: str):
    lstm_csv = read_csv(root / "lstm_cylinder_output" / f"{key}_rollout_error_by_horizon.csv")
    linear_csv = read_csv(root / "cae_linear_output" / f"{key}_linear_autonomous_error.csv")
    pod_csv = read_csv(root / "pod_lstm_output" / f"{key}_pod_lstm_autonomous_error.csv")
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    time_l = lstm_csv["forecast_time_s"]
    time_c = linear_csv["forecast_time_s"]
    time_p = pod_csv["forecast_time_s"]
    for i, (channel, floor_col) in enumerate((("Vx", "Vx_floor_fluct_rel_l2"),
                                               ("Vy", "Vy_floor_fluct_rel_l2"))):
        c = f"{channel}_fluct_rel_l2"
        axes[i].semilogy(time_l, 100*lstm_csv[c], label="CAE + LSTM")
        axes[i].semilogy(time_p, 100*pod_csv[c], label="POD-32 + LSTM")
        axes[i].semilogy(time_c, 100*linear_csv[c], label="CAE + Linear")
        if floor_col in lstm_csv:
            axes[i].semilogy(time_l, 100*lstm_csv[floor_col], ":", label="CAE reconstruction floor")
        pod_floor_col = f"{channel}_POD_floor"
        if pod_floor_col in pod_csv:
            axes[i].semilogy(time_p, 100*pod_csv[pod_floor_col], "-.", label="POD-32 projection floor")
        axes[i].set_ylabel(f"{channel} fluctuation error [%]")
        axes[i].grid(True, alpha=0.3, which="both")
        axes[i].legend(fontsize=8)
    axes[-1].set_xlabel("Time from rollout start [s]")
    fig.suptitle(f"{key}: uninterrupted autonomous rollout")
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_autonomous_rollout.png", dpi=200)
    plt.close(fig)


def plot_metric_bars(out_dir: Path, rows: list[dict]):
    scopes = ["One-step", "49-s autonomous", "20 x 10-s windows"]
    methods = ["CAE + LSTM", "POD-32 + LSTM", "CAE + Linear"]
    x = np.arange(len(methods))
    width = 0.24
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    for ax, scope in zip(axes, scopes):
        vals = {(r["method"], "Vx"): r["Vx_percent"] for r in rows if r["forecast"] == scope}
        vals.update({(r["method"], "Vy"): r["Vy_percent"] for r in rows if r["forecast"] == scope})
        vx = [vals[(m, "Vx")] for m in methods]
        vy = [vals[(m, "Vy")] for m in methods]
        ax.bar(x - width/2, vx, width, label="Vx")
        ax.bar(x + width/2, vy, width, label="Vy")
        ax.set_title(scope)
        ax.set_xticks(x, ["CAE-LSTM", "POD-LSTM", "CAE-Linear"], rotation=20)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Fluctuation relative L2 error [%]")
    axes[-1].legend()
    fig.suptitle("Held-out test-run comparison")
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_metric_bars.png", dpi=200)
    plt.close(fig)


def get_coordinates(mat_file: Path | None):
    if mat_file is None or not mat_file.is_file():
        return None, None
    import h5py
    with h5py.File(mat_file, "r") as h5:
        gp = np.asarray(h5["data_structure"]["multisines"]["A0p05_1"]["grid_points"][()], dtype=np.float64)
    gp = np.squeeze(gp)
    if gp.shape[0] == 2:
        x, y = gp[0], gp[1]
    else:
        x, y = gp[:, 0], gp[:, 1]
    return np.unique(x), np.unique(y)


def plot_snapshot(out_dir: Path, root: Path, key: str, frame_seconds: float,
                  test_fields: np.ndarray, cae_result: dict, device: torch.device,
                  mat_file: Path | None):
    dt = 0.025
    lookback = int(cae_result["lookback"])
    source_frame = lookback + int(round(frame_seconds / dt))
    if source_frame >= len(test_fields):
        raise ValueError(f"Snapshot at {frame_seconds}s maps to frame {source_frame}, outside test run.")
    pred_idx = source_frame - lookback
    mean = cae_result["mean_field"]
    truth = np.asarray(test_fields[source_frame], dtype=np.float32)

    # CAE reconstruction from the true test latent at the same physical instant.
    latent_path = root / "cae_cylinder_fast_output" / "latent_sequences" / f"{key}_latent.npy"
    latent = np.asarray(np.load(latent_path)[source_frame:source_frame+1], dtype=np.float32)
    cae_recon = decode_latents(cae_result["cae"], latent, mean, cae_result["field_std"], device)[0]

    field_paths = {
        "CAE + LSTM": root / "lstm_cylinder_output" / f"{key}_autonomous_rollout_fields.npy",
        "POD-32 + LSTM": root / "pod_lstm_output" / f"{key}_pod_lstm_autonomous_fields.npy",
        "CAE + Linear": root / "cae_linear_output" / f"{key}_linear_rollout_fields.npy",
    }
    predictions = {}
    for label, path in field_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Predicted field file missing: {path}")
        array = np.load(path, mmap_mode="r")
        frame = np.asarray(array[pred_idx], dtype=np.float32)
        # Saved rollout fields use (ny,nx,2); baseline internals use (2,ny,nx).
        if frame.shape[-1] == 2:
            frame = frame.transpose(2, 0, 1)
        predictions[label] = frame

    x, y = get_coordinates(mat_file)
    if x is not None and y is not None:
        extent = [float(x.min()), float(x.max()), float(y.min()), float(y.max())]
        xlabel, ylabel = "x/D", "y/D"
    else:
        extent = [0, truth.shape[-1]-1, 0, truth.shape[-2]-1]
        xlabel, ylabel = "grid x-index", "grid y-index"

    # POD projection floor for this frame: project the true field onto the
    # train-fitted 32-mode basis, then reconstruct it.
    basis_path = root / "pod_lstm_output" / "pod_basis_32.npz"
    if not basis_path.is_file():
        raise FileNotFoundError(f"Saved 32-mode POD basis missing: {basis_path}")
    with np.load(basis_path) as basis:
        phi = np.asarray(basis["phi"], dtype=np.float64)
        pod_mean = np.asarray(basis["mean_field"], dtype=np.float64)
        pod_std = np.asarray(basis["field_std"], dtype=np.float64)
    q = ((truth.astype(np.float64) - pod_mean) / pod_std[:, None, None]).reshape(-1)
    coeff = q @ phi
    pod_projection = ((coeff @ phi.T).reshape(2, 61, 105) *
                      pod_std[:, None, None] + pod_mean)

    views = [
        ("CFD truth", truth[1] - mean[1]),
        ("CAE reconstruction", cae_recon[1] - mean[1]),
        ("POD-32 projection", pod_projection[1] - mean[1]),
        ("CAE + LSTM", predictions["CAE + LSTM"][1] - mean[1]),
        ("POD-32 + LSTM", predictions["POD-32 + LSTM"][1] - mean[1]),
        ("CAE + Linear", predictions["CAE + Linear"][1] - mean[1]),
    ]
    vmax = float(np.nanpercentile(np.abs(views[0][1]), 99))
    fig, axes = plt.subplots(1, len(views), figsize=(20, 3.8), sharex=True, sharey=True)
    im = None
    for ax, (title, field) in zip(axes, views):
        im = ax.imshow(field, origin="lower", extent=extent, cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, aspect="auto", interpolation="bilinear")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)
    fig.colorbar(im, ax=axes, label="Vy fluctuation [m/s]", shrink=0.85)
    fig.suptitle(f"{key}: wake fields at {frame_seconds:.1f} s into autonomous forecast")
    fig.subplots_adjust(left=0.035, right=0.92, bottom=0.16, top=0.82, wspace=0.16)
    fig.savefig(out_dir / "wake_snapshot_comparison.png", dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    root = args.root.resolve()
    key = args.test_key
    paths = {
        "LSTM summary": root / "lstm_cylinder_output" / "lstm_rollout_summary.json",
        "POD-LSTM summary": root / "pod_lstm_output" / "pod_lstm_summary.json",
        "CAE-linear summary": root / "cae_linear_output" / "cylinder_baseline_summary.json",
        "test field": root / "test_fields_fullres" / f"{key}_VxVy.npy",
        "CAE checkpoint": root / "cae_backup" / "cylinder_CAE_fast_latent32_best.pth",
    }
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{label} missing: {path}")
    out_dir = root / "comparison_plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    lstm_summary = load_json(paths["LSTM summary"])
    pod_summary = load_json(paths["POD-LSTM summary"])
    linear_summary = load_json(paths["CAE-linear summary"])
    test_fields = np.load(paths["test field"], mmap_mode="r")
    if lstm_summary.get("test_key") != key:
        raise ValueError(f"CAE-LSTM summary test_key is not {key}.")
    lstm_window = lstm_summary.get("test_results", {}).get("windowed", {})
    pod_window = pod_summary.get("windowed_protocol", {})
    linear_window = linear_summary.get("windowed_protocol", {})
    for label, meta in (("CAE+LSTM", lstm_window), ("POD+LSTM", pod_window),
                        ("CAE+Linear", linear_window)):
        if int(meta.get("n_starts", -1)) != 20 or int(meta.get("horizon_frames", -1)) != 400:
            raise ValueError(f"{label} must have exactly 20 starts and a 400-frame (10 s) horizon.")
    if int(pod_summary.get("pod_modes", -1)) != 32:
        raise ValueError(f"POD-LSTM must use exactly 32 modes; found {pod_summary.get('pod_modes')}.")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print("Calculating CAE+LSTM teacher-forced one-step field error from saved checkpoints...", flush=True)
    cae_one_step = calculate_cae_lstm_one_step(root, key, test_fields, device)

    rows = method_metric_rows(cae_one_step["metrics"], lstm_summary, pod_summary, linear_summary)
    save_tables(out_dir, rows, key)
    plot_windowed(out_dir, root, key)
    plot_autonomous(out_dir, root, key)
    plot_metric_bars(out_dir, rows)
    plot_snapshot(out_dir, root, key, args.snapshot_time, test_fields, cae_one_step, device, args.mat_file)

    print("\nFINAL COMPARISON — fluctuation relative L2 [%]", flush=True)
    for r in rows:
        print(f"  {r['method']:14s} | {r['forecast']:20s} | Vx={r['Vx_percent']:.3f}% | Vy={r['Vy_percent']:.3f}%",
              flush=True)
    print(f"\nFigures and tables saved to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
