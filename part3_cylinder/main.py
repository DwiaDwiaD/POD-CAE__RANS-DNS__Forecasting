#!/usr/bin/env python3
"""Run the final comparison pipeline using the already-trained CAE and CAE-LSTM.

This driver DOES NOT retrain the CAE, re-extract CAE latents, or retrain CAE+LSTM.
It reuses the folders already present in this submission:
  cae_backup/
  cae_cylinder_fast_output/latent_sequences/
  lstm_cylinder_output/
  test_fields_fullres/

It then:
  1) trains/evaluates CAE-latent + linear ARX,
  2) fits a train-only 32-mode POD basis and trains/evaluates POD-32 + LSTM.

Run plotter.py separately after this finishes.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TEST_KEY = "A0p25_1"


def find_mat_file(value: str | None) -> Path:
    if value:
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"MAT file not found: {path}")
        return path
    candidates = list(Path("/kaggle/input").rglob("oscillating_cylinder_benchmark_dataset_v4.mat"))
    candidates += list(ROOT.rglob("oscillating_cylinder_benchmark_dataset_v4.mat"))
    # de-duplicate while preserving order
    found = list(dict.fromkeys(p.resolve() for p in candidates if p.is_file()))
    if len(found) == 1:
        return found[0]
    if not found:
        raise FileNotFoundError(
            "Could not auto-find oscillating_cylinder_benchmark_dataset_v4.mat. "
            "Pass --mat-file /path/to/oscillating_cylinder_benchmark_dataset_v4.mat."
        )
    raise RuntimeError("Multiple MAT files found; select one with --mat-file:\n" +
                       "\n".join(str(p) for p in found))


def check_file(path: Path, label: str):
    if not path.is_file():
        raise FileNotFoundError(f"{label} missing: {path}")


def run_stage(name: str, command: list[str], log_path: Path, log_handle):
    print(f"\n{'='*78}\n{name}\n{'='*78}", flush=True)
    print("COMMAND:", " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as stage_log:
        proc = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=os.environ.copy()
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            stage_log.write(line)
            stage_log.flush()
            log_handle.write(line)
            log_handle.flush()
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"{name} failed with exit code {code}. See {log_path}")
    print(f"{name}: completed successfully.", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mat-file", default=None,
                   help="Full benchmark MAT file. Auto-detected in Kaggle /kaggle/input if omitted.")
    p.add_argument("--root", type=Path, default=ROOT,
                   help="Project root containing the saved CAE/LSTM folders.")
    p.add_argument("--pod-stride", type=int, default=4,
                   help="Temporal stride used to fit the train-only POD basis.")
    p.add_argument("--pod-epochs-per-stage", type=int, default=16)
    p.add_argument("--pod-windows-per-epoch", type=int, default=3072)
    p.add_argument("--pod-batch-size", type=int, default=128)
    p.add_argument("--pod-max-unrolled", type=int, default=8192)
    p.add_argument("--num-threads", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    root = args.root.expanduser().resolve()
    mat_file = find_mat_file(args.mat_file)
    py = sys.executable

    cae_dir = root / "cae_backup"
    latent_dir = root / "cae_cylinder_fast_output" / "latent_sequences"
    lstm_dir = root / "lstm_cylinder_output"
    test_field = root / "test_fields_fullres" / f"{TEST_KEY}_VxVy.npy"
    linear_out = root / "cae_linear_output"
    pod_lstm_out = root / "pod_lstm_output"

    # -------------------------------------------------------------------------
    # Existing artifacts are reused. These are hard prerequisites; main.py
    # will not silently rerun expensive CAE/LSTM training or latent extraction.
    # -------------------------------------------------------------------------
    for path, label in [
        (cae_dir / "cylinder_CAE_fast_latent32_best.pth", "trained CAE checkpoint"),
        (cae_dir / "cae_normalizer.npz", "CAE normalizer"),
        (cae_dir / "cae_summary.json", "CAE summary"),
        (latent_dir / "latent_metadata.json", "latent metadata"),
        (lstm_dir / "lstm_rollout_summary.json", "trained CAE-LSTM summary"),
        (lstm_dir / f"{TEST_KEY}_autonomous_rollout_fields.npy", "CAE-LSTM autonomous fields"),
        (lstm_dir / f"{TEST_KEY}_rollout_error_by_horizon.csv", "CAE-LSTM autonomous error history"),
        (lstm_dir / f"{TEST_KEY}_windowed_error_by_lead.csv", "CAE-LSTM windowed error history"),
        (test_field, "full-resolution test fields"),
        (mat_file, "oscillating-cylinder MAT dataset"),
        (root / "cae_cylinder_fast.py", "CAE source"),
        (root / "lstm_cylinder_rollout.py", "LSTM source"),
        (root / "cylinder_pod_baseline.py", "POD/ARX helper source"),
        (root / "cylinder_linear_baseline.py", "CAE-linear baseline source"),
        (root / "pod_lstm_baseline.py", "POD-LSTM baseline source"),
    ]:
        check_file(path, label)

    lstm_summary = json.loads(
        (lstm_dir / "lstm_rollout_summary.json").read_text(encoding="utf-8")
    )
    if lstm_summary.get("test_key") != TEST_KEY:
        raise ValueError(f"Expected existing CAE-LSTM test_key={TEST_KEY}; found {lstm_summary.get('test_key')}.")
    win_meta = lstm_summary.get("test_results", {}).get("windowed", {})
    if int(win_meta.get("n_starts", -1)) != 20 or int(win_meta.get("horizon_frames", -1)) != 400:
        raise ValueError("Existing CAE-LSTM result must use 20 starts x 400 frames (20 x 10 seconds).")
    lstm_members = sorted(lstm_dir.glob("lstm_member_*.pth"))
    if len(lstm_members) != int(lstm_summary.get("ensemble_size", len(lstm_members))):
        raise ValueError("Number of saved CAE-LSTM member checkpoints does not match the summary.")
    latent_meta = json.loads((latent_dir / "latent_metadata.json").read_text(encoding="utf-8"))
    if TEST_KEY not in latent_meta.get("test_keys", [TEST_KEY]):
        raise ValueError(f"Latent metadata does not identify {TEST_KEY} as the test run.")
    required_keys = list(lstm_summary.get("train_keys", [])) + list(lstm_summary.get("val_keys", [])) + [TEST_KEY]
    for key in required_keys:
        check_file(latent_dir / f"{key}_latent.npy", f"{key} latent sequence")
        check_file(latent_dir / f"{key}_y.npy", f"{key} forcing sequence")
    linear_out.mkdir(parents=True, exist_ok=True)
    pod_lstm_out.mkdir(parents=True, exist_ok=True)
    log_path = root / "main_pipeline.log"

    print("FINAL CYLINDER ROM COMPARISON", flush=True)
    print(f"Project root : {root}", flush=True)
    print(f"MAT file     : {mat_file}", flush=True)
    print(f"Test run     : {TEST_KEY}", flush=True)
    print(f"CAE          : REUSE {cae_dir}", flush=True)
    print(f"Latents      : REUSE {latent_dir}", flush=True)
    print(f"CAE + LSTM   : REUSE {lstm_dir}", flush=True)
    print("\nThe following stages are intentionally NOT executed:", flush=True)
    print("  [SKIPPED] cae_cylinder_fast.py           (existing CAE checkpoint reused)", flush=True)
    print("  [SKIPPED] extract_cylinder_latents.py    (existing 12-run latents reused)", flush=True)
    print("  [SKIPPED] lstm_cylinder_rollout.py       (existing CAE-LSTM model/results reused)", flush=True)

    with log_path.open("w", encoding="utf-8") as log:
        log.write("Final cylinder ROM comparison pipeline\n")
        log.write(f"MAT file: {mat_file}\n")
        log.write(f"Project root: {root}\n")

        linear_cmd = [
            py, "-u", str(root / "cylinder_linear_baseline.py"),
            "--latent-dir", str(latent_dir),
            "--cae-dir", str(cae_dir),
            "--test-field", str(test_field),
            "--lstm-summary", str(lstm_dir / "lstm_rollout_summary.json"),
            "--output-dir", str(linear_out),
        ]
        run_stage("CAE + Linear baseline", linear_cmd, root / "cae_linear_stage.log", log)

        pod_cmd = [
            py, "-u", str(root / "pod_lstm_baseline.py"),
            "--mat-file", str(mat_file),
            "--cae-dir", str(cae_dir),
            "--latent-dir", str(latent_dir),
            "--lstm-output-dir", str(lstm_dir),
            "--test-field", str(test_field),
            "--output-dir", str(pod_lstm_out),
            "--modes", "32",
            "--pod-stride", str(args.pod_stride),
            "--epochs-per-stage", str(args.pod_epochs_per_stage),
            "--windows-per-epoch", str(args.pod_windows_per_epoch),
            "--batch-size", str(args.pod_batch_size),
            "--max-unrolled", str(args.pod_max_unrolled),
            "--seed", str(args.seed),
        ]
        if args.num_threads is not None:
            pod_cmd += ["--num-threads", str(args.num_threads)]
        run_stage("POD-32 + LSTM baseline", pod_cmd, root / "pod_lstm_stage.log", log)

    print("\nBASELINE COMPUTATIONS COMPLETED.", flush=True)
    print(f"  CAE + Linear : {linear_out}", flush=True)
    print(f"  POD-32 + LSTM: {pod_lstm_out}", flush=True)
    print("\nNext, generate the final tables and figures:", flush=True)
    print(f'  {py} "{root / "plotter.py"}" --root "{root}" --mat-file "{mat_file}"', flush=True)
    print(f"Pipeline log: {log_path}", flush=True)


if __name__ == "__main__":
    main()
