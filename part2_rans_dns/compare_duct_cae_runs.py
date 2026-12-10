#!/usr/bin/env python3
r"""Compare square-duct RANS->DNS CAE runs from their output directories.

The tool accepts one or more run directories containing run_summary.json.
If duct_test_predictions_physical.npz is present, it recomputes metrics directly
from the saved physical predictions/targets (preferred). Otherwise it falls
back to the metrics already stored in run_summary.json.

Outputs:
  comparison_metrics_long.csv   CAE/RANS/TKE metrics, pooled and per case
  comparison_metrics_pooled.csv Pooled metrics in a compact table
  comparison_vs_rans.csv        CAE improvement/worsening relative to RANS
  comparison_report.md          Human-readable report
  cae_relative_l2.png           CAE relative-L2 comparison across DNS outputs
  rans_vs_cae_relative_l2.png   Direct RANS baselines vs every CAE run
  cae_r2.png                    CAE R2 comparison across DNS outputs

Examples (Windows PowerShell):
  python compare_duct_cae_runs.py .\duct_cae_5conv_all_mappable_baselines_run `
      .\duct_cae_5conv_residual_um_all_mappable_run `
      .\duct_cae_5conv_residual_um_multiscale_all_mappable_run

  python compare_duct_cae_runs.py .\ --output .\comparison_results

The second form recursively discovers run_summary.json files below the folder.
A single run can also be supplied; it will be compared against its own RANS
baseline. For comparisons between networks, supply at least two run folders.

Requirements: Python 3.9+, NumPy. Matplotlib is optional (for PNG plots).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

METRIC_COLUMNS = (
    "rmse",
    "relative_l2_percent",
    "bias",
    "r2",
    "correlation",
)
DEFAULT_OUTPUTS = ("um", "vm", "wm", "uu", "uv", "uw", "vv", "vw", "ww")


@dataclass
class RunData:
    path: Path
    label: str
    summary: dict[str, Any]
    cases: list[str]
    outputs: list[str]
    # (scope, quantity, method) -> metrics. scope is ALL or a case name.
    metrics: dict[tuple[str, str, str], dict[str, float]] = field(default_factory=dict)
    source: str = "json"
    predictions: np.ndarray | None = None
    targets: np.ndarray | None = None


def _safe_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def calculate_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Use the same physical-space definitions as the training scripts."""
    p = np.asarray(prediction, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f"Prediction/target shape mismatch: {p.shape} vs {t.shape}")
    if p.size == 0 or not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError("Cannot calculate metrics for empty or non-finite arrays.")
    error = p - t
    rmse = float(np.sqrt(np.mean(error * error)))
    denom = float(np.linalg.norm(t))
    rel_l2 = float(np.linalg.norm(error) / denom * 100.0) if denom > 0 else float("nan")
    ss_tot = float(np.sum((t - np.mean(t)) ** 2))
    ss_res = float(np.sum(error ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    if np.std(p) > 0 and np.std(t) > 0:
        corr = float(np.corrcoef(p.ravel(), t.ravel())[0, 1])
    else:
        corr = float("nan")
    return {
        "rmse": rmse,
        "relative_l2_percent": rel_l2,
        "bias": float(np.mean(error)),
        "r2": r2,
        "correlation": corr,
    }


def _derive_tke(fields: np.ndarray, output_names: list[str]) -> np.ndarray | None:
    needed = ("uu", "vv", "ww")
    if not all(name in output_names for name in needed):
        return None
    idx = [output_names.index(name) for name in needed]
    return 0.5 * (fields[:, idx[0]] + fields[:, idx[1]] + fields[:, idx[2]])


def _add_metric(
    run: RunData, scope: str, quantity: str, method: str,
    prediction: np.ndarray, target: np.ndarray,
) -> None:
    run.metrics[(scope, quantity, method)] = calculate_metrics(prediction, target)


def _summary_cases(summary: dict[str, Any]) -> list[str]:
    tr = summary.get("test_results", {})
    cases = tr.get("test_cases") or summary.get("test_cases") or []
    return [str(x) for x in cases]


def _summary_outputs(summary: dict[str, Any]) -> list[str]:
    names = summary.get("output_names")
    if names:
        return [str(x) for x in names]
    return list(DEFAULT_OUTPUTS)


def _label_for(summary: dict[str, Any], folder: Path) -> str:
    mode = str(summary.get("prediction_mode", ""))
    experiment = str(summary.get("experiment", ""))
    loss = summary.get("loss", {})
    if mode == "residual_um":
        if isinstance(loss, dict) and "um_multiscale_weight" in loss:
            return "Residual um + multiscale"
        return "Residual um"
    if "baseline" in experiment.lower():
        return "Baseline CAE"
    return experiment or folder.name


def _find_archive(run_dir: Path, summary: dict[str, Any]) -> Path | None:
    candidates: list[Path] = [run_dir / "duct_test_predictions_physical.npz"]
    prediction_file = summary.get("test_results", {}).get("prediction_file")
    if prediction_file:
        # Saved paths may have Windows separators even when inspected elsewhere.
        raw = str(prediction_file)
        candidates.append(run_dir / Path(raw.replace("\\", "/")).name)
        candidates.append(Path(raw))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _load_json_metrics(run: RunData) -> None:
    tr = run.summary.get("test_results", {})
    cae_all = tr.get("per_channel", {})
    cae_cases = tr.get("per_case", {})
    rans = tr.get("rans_baseline", {})
    rans_all = rans.get("per_channel", {})
    rans_cases = rans.get("per_case", {})

    for quantity, metrics in cae_all.items():
        if isinstance(metrics, dict):
            run.metrics[("ALL", str(quantity), "CAE")] = {
                key: _safe_float(metrics.get(key)) for key in METRIC_COLUMNS
            }
    for case, qmap in cae_cases.items():
        if not isinstance(qmap, dict):
            continue
        for quantity, metrics in qmap.items():
            if isinstance(metrics, dict):
                run.metrics[(str(case), str(quantity), "CAE")] = {
                    key: _safe_float(metrics.get(key)) for key in METRIC_COLUMNS
                }

    for quantity, metrics in rans_all.items():
        if isinstance(metrics, dict):
            run.metrics[("ALL", str(quantity), "RANS")] = {
                key: _safe_float(metrics.get(key)) for key in METRIC_COLUMNS
            }
    for case, qmap in rans_cases.items():
        if not isinstance(qmap, dict):
            continue
        for quantity, metrics in qmap.items():
            if isinstance(metrics, dict):
                run.metrics[(str(case), str(quantity), "RANS")] = {
                    key: _safe_float(metrics.get(key)) for key in METRIC_COLUMNS
                }

    tke = tr.get("derived_tke", {})
    for method, metrics in tke.get("per_channel", {}).items():
        if isinstance(metrics, dict):
            run.metrics[("ALL", "k_TKE", str(method))] = {
                key: _safe_float(metrics.get(key)) for key in METRIC_COLUMNS
            }
    for case, method_map in tke.get("per_case", {}).items():
        if not isinstance(method_map, dict):
            continue
        for method, metrics in method_map.items():
            if isinstance(metrics, dict):
                run.metrics[(str(case), "k_TKE", str(method))] = {
                    key: _safe_float(metrics.get(key)) for key in METRIC_COLUMNS
                }


def _load_archive_metrics(run: RunData, archive_path: Path) -> None:
    with np.load(archive_path, allow_pickle=False) as z:
        required = {"predictions", "targets", "test_cases", "output_names"}
        missing = required.difference(z.files)
        if missing:
            raise ValueError(f"{archive_path}: prediction archive missing {sorted(missing)}")
        predictions = np.asarray(z["predictions"], dtype=np.float64)
        targets = np.asarray(z["targets"], dtype=np.float64)
        cases = [str(x) for x in z["test_cases"].tolist()]
        outputs = [str(x) for x in z["output_names"].tolist()]
        if predictions.shape != targets.shape or predictions.ndim != 4:
            raise ValueError(
                f"{archive_path}: expected predictions/targets with matching (case,channel,y,z) shape; "
                f"got {predictions.shape} and {targets.shape}"
            )
        if predictions.shape[:2] != (len(cases), len(outputs)):
            raise ValueError(f"{archive_path}: array dimensions do not match case/output metadata")
        if set(cases) != set(run.cases) and run.cases:
            raise ValueError(
                f"{archive_path}: test cases {cases} disagree with run_summary.json {run.cases}"
            )
        run.cases = cases
        run.outputs = outputs
        run.predictions = predictions
        run.targets = targets

        for ch, quantity in enumerate(outputs):
            _add_metric(run, "ALL", quantity, "CAE", predictions[:, ch], targets[:, ch])
            for i, case in enumerate(cases):
                _add_metric(run, case, quantity, "CAE", predictions[i, ch], targets[i, ch])

        if "rans_baselines" in z.files and "rans_baseline_names" in z.files:
            baselines = np.asarray(z["rans_baselines"], dtype=np.float64)
            baseline_names = [str(x) for x in z["rans_baseline_names"].tolist()]
            if baselines.ndim != 4 or baselines.shape[0] != len(cases) or baselines.shape[1] != len(baseline_names):
                raise ValueError(f"{archive_path}: invalid rans_baselines shape {baselines.shape}")
            for b, quantity in enumerate(baseline_names):
                if quantity not in outputs:
                    raise ValueError(f"{archive_path}: RANS baseline {quantity} has no DNS target channel")
                target_ch = outputs.index(quantity)
                _add_metric(run, "ALL", quantity, "RANS", baselines[:, b], targets[:, target_ch])
                for i, case in enumerate(cases):
                    _add_metric(run, case, quantity, "RANS", baselines[i, b], targets[i, target_ch])

        # TKE arrays are saved explicitly by the all-mappable scripts. If absent,
        # derive DNS/CAE TKE from stresses and use saved JSON for the RANS-k score.
        if all(key in z.files for key in ("tke_dns", "tke_cae", "tke_rans")):
            tke_dns = np.asarray(z["tke_dns"], dtype=np.float64)
            tke_cae = np.asarray(z["tke_cae"], dtype=np.float64)
            tke_rans = np.asarray(z["tke_rans"], dtype=np.float64)
            _add_metric(run, "ALL", "k_TKE", "CAE", tke_cae, tke_dns)
            _add_metric(run, "ALL", "k_TKE", "RANS", tke_rans, tke_dns)
            for i, case in enumerate(cases):
                _add_metric(run, case, "k_TKE", "CAE", tke_cae[i], tke_dns[i])
                _add_metric(run, case, "k_TKE", "RANS", tke_rans[i], tke_dns[i])


def load_run(run_dir: Path, label_override: str | None = None) -> RunData:
    summary_path = run_dir / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"No run_summary.json found in {run_dir}")
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    cases = _summary_cases(summary)
    outputs = _summary_outputs(summary)
    label = label_override or _label_for(summary, run_dir)
    run = RunData(run_dir, label, summary, cases, outputs)
    _load_json_metrics(run)
    archive = _find_archive(run_dir, summary)
    if archive:
        # Archive metrics replace JSON metrics; this avoids mixing metrics made
        # by different script versions and uses one calculation throughout.
        _load_json_metrics_into_temp = dict(run.metrics)
        run.metrics.clear()
        try:
            _load_archive_metrics(run, archive)
            run.source = f"NPZ: {archive.name}"
            # Some older archives lack the TKE arrays. Preserve JSON TKE metrics.
            for key, value in _load_json_metrics_into_temp.items():
                if key[1] == "k_TKE" and key not in run.metrics:
                    run.metrics[key] = value
        except Exception:
            run.metrics = _load_json_metrics_into_temp
            raise
    else:
        run.source = "run_summary.json"
    if not run.cases:
        raise ValueError(f"No test_cases found in {summary_path}")
    return run


def discover_run_dirs(path: Path) -> list[Path]:
    if (path / "run_summary.json").is_file():
        return [path]
    found = sorted(p.parent for p in path.rglob("run_summary.json"))
    # Ignore comparison output directories if this script is run repeatedly.
    found = [p for p in found if "comparison" not in p.name.lower()]
    return found


def align_and_validate_runs(runs: list[RunData], allow_mismatch: bool) -> list[str]:
    reference_cases = runs[0].cases
    reference_outputs = runs[0].outputs
    for run in runs[1:]:
        if set(run.cases) != set(reference_cases):
            raise ValueError(
                "Runs do not use the same test cases.\n"
                f"  {runs[0].label}: {reference_cases}\n"
                f"  {run.label}: {run.cases}\n"
                "Do not compare pooled errors from different test cases."
            )
        if set(run.outputs) != set(reference_outputs):
            raise ValueError(
                f"Output channel mismatch: {runs[0].label} has {reference_outputs}; "
                f"{run.label} has {run.outputs}"
            )

    # Reorder archive-backed arrays and recalculate their records in a common case order.
    # The scripts in this project currently use the same order, but this keeps the
    # comparator safe if a future run changes it.
    for run in runs:
        if run.predictions is not None and run.targets is not None:
            if run.cases != reference_cases:
                case_order = [run.cases.index(c) for c in reference_cases]
                run.predictions = run.predictions[case_order]
                run.targets = run.targets[case_order]
                run.cases = list(reference_cases)
            if run.outputs != reference_outputs:
                channel_order = [run.outputs.index(q) for q in reference_outputs]
                run.predictions = run.predictions[:, channel_order]
                run.targets = run.targets[:, channel_order]
                run.outputs = list(reference_outputs)
    archive_runs = [r for r in runs if r.targets is not None]
    if len(archive_runs) >= 2:
        ref = archive_runs[0]
        for other in archive_runs[1:]:
            same = ref.targets.shape == other.targets.shape and np.allclose(
                ref.targets, other.targets, rtol=1e-6, atol=1e-8, equal_nan=False
            )
            if not same and not allow_mismatch:
                raise ValueError(
                    "The saved DNS targets differ between run archives, so direct model-to-model "
                    "comparison would not be controlled. Check that the runs use identical DNS "
                    "data/preprocessing. To proceed knowingly, pass --allow-mismatched-targets."
                )
            if not same:
                print(
                    f"WARNING: DNS targets differ between {ref.label} and {other.label}; "
                    "their metrics are not strictly comparable.", file=sys.stderr
                )
    elif len(archive_runs) < len(runs):
        print(
            "WARNING: at least one run has no prediction NPZ. Test-case names are checked, "
            "but DNS target arrays cannot be cross-verified for every run; using JSON metrics "
            "where necessary.",
            file=sys.stderr,
        )

    # RANS is the same physical baseline in every controlled run. Warn if the
    # reported RANS scores differ; the RANS bar plot uses the first available run.
    baseline_runs = [r for r in runs if any(k[0] == "ALL" and k[2] == "RANS" for k in r.metrics)]
    if len(baseline_runs) > 1:
        baseline_quantities = sorted({
            key[1] for r in baseline_runs for key in r.metrics
            if key[0] == "ALL" and key[2] == "RANS"
        })
        for quantity in baseline_quantities:
            values = [
                r.metrics.get(("ALL", quantity, "RANS"), {}).get("relative_l2_percent", np.nan)
                for r in baseline_runs
            ]
            finite = [float(v) for v in values if math.isfinite(float(v))]
            if len(finite) > 1 and max(finite) - min(finite) > 1e-5:
                print(
                    f"WARNING: RANS baseline RelL2 for {quantity} differs across runs: "
                    f"{dict((r.label, r.metrics.get(('ALL', quantity, 'RANS'), {}).get('relative_l2_percent')) for r in baseline_runs)}. "
                    "Check that the runs used the same RANS and DNS arrays.",
                    file=sys.stderr,
                )
    return reference_cases


def build_rows(runs: list[RunData], cases: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        for (scope, quantity, method), metrics in sorted(run.metrics.items()):
            if scope != "ALL" and scope not in cases:
                continue
            row: dict[str, Any] = {
                "run": run.label,
                "run_directory": str(run.path),
                "experiment": run.summary.get("experiment", ""),
                "prediction_mode": run.summary.get("prediction_mode", "direct"),
                "loss": json.dumps(run.summary.get("loss", ""), ensure_ascii=False),
                "scope": scope,
                "quantity": quantity,
                "method": method,
                "metric_source": run.source,
            }
            row.update({m: metrics.get(m, float("nan")) for m in METRIC_COLUMNS})
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def make_pooled_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r["scope"] == "ALL"]


def make_vs_rans_rows(runs: list[RunData], quantities: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        for quantity in quantities:
            cae = run.metrics.get(("ALL", quantity, "CAE"))
            rans = run.metrics.get(("ALL", quantity, "RANS"))
            if not cae:
                continue
            row: dict[str, Any] = {"run": run.label, "quantity": quantity}
            row["cae_relative_l2_percent"] = cae.get("relative_l2_percent", float("nan"))
            row["rans_relative_l2_percent"] = rans.get("relative_l2_percent", float("nan")) if rans else float("nan")
            row["cae_minus_rans_relative_l2_percentage_points"] = (
                row["cae_relative_l2_percent"] - row["rans_relative_l2_percent"]
                if rans else float("nan")
            )
            row["relative_l2_improvement_vs_rans_percent"] = (
                100.0 * (row["rans_relative_l2_percent"] - row["cae_relative_l2_percent"])
                / row["rans_relative_l2_percent"]
                if rans and row["rans_relative_l2_percent"] > 0 else float("nan")
            )
            row["cae_rmse"] = cae.get("rmse", float("nan"))
            row["rans_rmse"] = rans.get("rmse", float("nan")) if rans else float("nan")
            rows.append(row)
    return rows


def _fmt(value: Any, digits: int = 3) -> str:
    v = _safe_float(value)
    return "—" if not math.isfinite(v) else f"{v:.{digits}f}"


def write_report(path: Path, runs: list[RunData], pooled: list[dict[str, Any]], vs_rans: list[dict[str, Any]], cases: list[str]) -> None:
    lines: list[str] = [
        "# CAE run comparison", "",
        f"Runs compared: {len(runs)}", f"Common test cases: {', '.join(cases)}", "",
        "Metrics are calculated in physical units. Relative L2 is pooled over all test cases and grid points.",
        "Lower RMSE / relative L2 is better; higher R² / correlation is better. Bias is prediction minus DNS.",
        "Validation losses are deliberately not ranked because the multiscale run uses a different composite objective.", "",
        "## Run configurations", "",
        "| Run | Prediction mode | Loss | Selected epoch | Device | Metric source |",
        "|---|---|---|---:|---|---|",
    ]
    for run in runs:
        lines.append(
            f"| {run.label} | {run.summary.get('prediction_mode', 'direct')} | "
            f"{str(run.summary.get('loss', 'field MSE')).replace('|', '/')} | "
            f"{run.summary.get('selected_epoch', '—')} | {run.summary.get('device', '—')} | {run.source} |"
        )
    lines += ["", "## Pooled CAE metrics", "", "| Quantity | " + " | ".join(r.label for r in runs) + " |", "|---|" + "|".join(["---:"] * len(runs)) + "|"]
    quantities = list(DEFAULT_OUTPUTS) + ["k_TKE"]
    for q in quantities:
        vals = []
        for run in runs:
            m = run.metrics.get(("ALL", q, "CAE"))
            vals.append(_fmt(m.get("relative_l2_percent")) + "%" if m else "—")
        if any(v != "—" for v in vals):
            lines.append(f"| {q} | " + " | ".join(vals) + " |")
    lines += ["", "## Direct RANS comparison", "", "Positive improvement means the CAE has lower relative-L2 error than RANS.", "", "| Run | Quantity | RANS RelL2 | CAE RelL2 | CAE improvement vs RANS |", "|---|---|---:|---:|---:|"]
    for r in vs_rans:
        imp = _fmt(r["relative_l2_improvement_vs_rans_percent"]) + "%" if math.isfinite(_safe_float(r["relative_l2_improvement_vs_rans_percent"])) else "—"
        rans_text = _fmt(r["rans_relative_l2_percent"])
        rans_text = rans_text + "%" if rans_text != "—" else "—"
        lines.append(
            f"| {r['run']} | {r['quantity']} | {rans_text} | "
            f"{_fmt(r['cae_relative_l2_percent'])}% | {imp} |"
        )
    lines += ["", "## Pooled metric detail", "", "| Run | Quantity | Method | RelL2 (%) | RMSE | R² | Corr. | Bias |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in pooled:
        lines.append(
            f"| {r['run']} | {r['quantity']} | {r['method']} | "
            f"{_fmt(r['relative_l2_percent'])} | {_fmt(r['rmse'], 6)} | {_fmt(r['r2'], 4)} | "
            f"{_fmt(r['correlation'], 4)} | {_fmt(r['bias'], 6)} |"
        )
    lines += [
        "", "## Interpretation notes", "",
        "- Compare CAE rows between runs for the same quantity; their test cases and DNS target arrays were checked when NPZ archives were available.",
        "- For quantities with a RANS row, compare each CAE result against its RANS baseline. The baseline should be identical across runs if their RANS inputs and test data are identical.",
        "- The `k_TKE` quantity is derived as 0.5 × (uu + vv + ww) for DNS and CAE and compared with the RANS `k` field.",
        "- This report compares scalar metrics. It does not measure spatial spectra, gradient errors, or low-pass behaviour; run the separate spatial diagnostic script for those.",
        "- These test cases have already been used during model development. Treat this as a development comparison, not an untouched final generalisation estimate.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def make_plots(out_dir: Path, runs: list[RunData]) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib not installed; skipping PNG plots. Install with: pip install matplotlib")
        return False

    quantities = [q for q in DEFAULT_OUTPUTS + ("k_TKE",)
                  if any(("ALL", q, "CAE") in r.metrics for r in runs)]
    if not quantities:
        return False
    x = np.arange(len(quantities), dtype=float)
    width = 0.78 / max(1, len(runs))

    # CAE-only relative-L2 comparison, one series per network run.
    fig, ax = plt.subplots(figsize=(max(10, 1.05 * len(quantities)), 6))
    for i, run in enumerate(runs):
        vals = [run.metrics.get(("ALL", q, "CAE"), {}).get("relative_l2_percent", np.nan) for q in quantities]
        ax.bar(x + (i - (len(runs) - 1) / 2) * width, vals, width, label=run.label)
    ax.set_xticks(x, quantities)
    ax.set_ylabel("Relative L2 error (%)")
    ax.set_title("CAE prediction error against DNS (lower is better)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "cae_relative_l2.png", dpi=180)
    plt.close(fig)

    # Include a single RANS-baseline series, sourced from the first run that has it.
    baseline_run = next((r for r in runs if any(("ALL", q, "RANS") in r.metrics for q in quantities)), None)
    fig, ax = plt.subplots(figsize=(max(10, 1.05 * len(quantities)), 6))
    series_labels = ["RANS baseline"] if baseline_run else []
    if baseline_run:
        vals = [baseline_run.metrics.get(("ALL", q, "RANS"), {}).get("relative_l2_percent", np.nan) for q in quantities]
        ax.bar(x - (len(runs) * width) / 2, vals, width, label="RANS baseline", hatch="//", alpha=0.65)
    for i, run in enumerate(runs):
        offset = (i - (len(runs) - 1) / 2) * width
        if baseline_run:
            offset += width / 2
        vals = [run.metrics.get(("ALL", q, "CAE"), {}).get("relative_l2_percent", np.nan) for q in quantities]
        ax.bar(x + offset, vals, width, label=run.label)
    ax.set_xticks(x, quantities)
    ax.set_ylabel("Relative L2 error (%)")
    ax.set_title("RANS baseline and CAE predictions against DNS (lower is better)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "rans_vs_cae_relative_l2.png", dpi=180)
    plt.close(fig)

    # CAE R2.
    fig, ax = plt.subplots(figsize=(max(10, 1.05 * len(quantities)), 6))
    for i, run in enumerate(runs):
        vals = [run.metrics.get(("ALL", q, "CAE"), {}).get("r2", np.nan) for q in quantities]
        ax.bar(x + (i - (len(runs) - 1) / 2) * width, vals, width, label=run.label)
    ax.axhline(0.0, linewidth=0.8)
    ax.set_xticks(x, quantities)
    ax.set_ylabel("R²")
    ax.set_title("CAE coefficient of determination against DNS (higher is better)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "cae_r2.png", dpi=180)
    plt.close(fig)

    # Per-quantity panels avoid making low-error channels unreadable when one
    # quantity (e.g. vv) has a much larger relative error than the others.
    ncols = 5
    nrows = int(math.ceil(len(quantities) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.4 * nrows), squeeze=False)
    for qi, quantity in enumerate(quantities):
        ax = axes[qi // ncols, qi % ncols]
        vals: list[float] = []
        labels: list[str] = []
        baseline = next((r.metrics.get(("ALL", quantity, "RANS")) for r in runs
                          if r.metrics.get(("ALL", quantity, "RANS")) is not None), None)
        if baseline is not None:
            vals.append(baseline.get("relative_l2_percent", np.nan))
            labels.append("RANS")
        for run in runs:
            metric = run.metrics.get(("ALL", quantity, "CAE"))
            if metric is not None:
                vals.append(metric.get("relative_l2_percent", np.nan))
                labels.append(run.label)
        positions = np.arange(len(vals))
        ax.bar(positions, vals)
        ax.set_xticks(positions, labels, rotation=35, ha="right")
        ax.set_title(quantity)
        ax.set_ylabel("Rel. L2 (%)")
        ax.grid(axis="y", alpha=0.25)
    for qi in range(len(quantities), nrows * ncols):
        axes[qi // ncols, qi % ncols].set_visible(False)
    fig.suptitle("Relative-L2 error by quantity (each panel has its own scale)")
    fig.tight_layout()
    fig.savefig(out_dir / "relative_l2_by_quantity.png", dpi=180)
    plt.close(fig)

    # Case-resolved comparisons for all nine outputs and derived TKE.
    case_quantities = [q for q in quantities if any(
        (case, q, "CAE") in r.metrics for r in runs for case in r.cases
    )]
    if case_quantities:
        ncols_case = 3
        nrows_case = int(math.ceil(len(case_quantities) / ncols_case))
        fig, axes = plt.subplots(nrows_case, ncols_case,
                                 figsize=(5.2 * ncols_case, 3.8 * nrows_case),
                                 squeeze=False)
        for qi, quantity in enumerate(case_quantities):
            ax = axes[qi // ncols_case, qi % ncols_case]
            local_cases = runs[0].cases
            positions = np.arange(len(local_cases), dtype=float)
            case_width = 0.78 / max(1, len(runs))
            for ri, run in enumerate(runs):
                vals = [run.metrics.get((case, quantity, "CAE"), {}).get(
                    "relative_l2_percent", np.nan) for case in local_cases]
                offset = (ri - (len(runs) - 1) / 2) * case_width
                ax.bar(positions + offset, vals, case_width, label=run.label)
            ax.set_xticks(positions, [c.replace("DUCT_", "") for c in local_cases])
            ax.set_title(quantity)
            ax.set_ylabel("Rel. L2 (%)")
            ax.grid(axis="y", alpha=0.25)
        for qi in range(len(case_quantities), nrows_case * ncols_case):
            axes[qi // ncols_case, qi % ncols_case].set_visible(False)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Per-test-case CAE relative-L2 error")
        fig.tight_layout()
        fig.savefig(out_dir / "per_case_relative_l2.png", dpi=180)
        plt.close(fig)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare square-duct CAE run_summary.json files and prediction archives."
    )
    # parser.add_argument(
    #     "run_dirs", nargs="+", type=Path,
    #     help="Run directories (each contains run_summary.json), or one parent folder to search recursively.",
    # )
    parser.add_argument(
        "--output", type=Path, default=Path("duct_cae_comparison"),
        help="Directory for comparison CSVs, report and plots (default: ./duct_cae_comparison).",
    )
    parser.add_argument(
        "--labels", nargs="+", default=None,
        help="Optional display names, one per resolved run directory, in the same order.",
    )
    parser.add_argument(
        "--allow-mismatched-targets", action="store_true",
        help="Allow comparison even if archived DNS target arrays differ (not recommended).",
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="Write CSV/Markdown only; do not create PNG plots."
    )
    return parser.parse_args()


def main(run_dirs) -> int:
    args = parse_args()
    resolved: list[Path] = []
    for item in run_dirs:
        # item = item.expanduser().resolve()
        item = Path(item)
        if not item.exists():
            raise FileNotFoundError(f"Run directory does not exist: {item}")
        found = discover_run_dirs(item) if item.is_dir() else ([item.parent] if item.name == "run_summary.json" else [])
        if not found:
            raise FileNotFoundError(f"No run_summary.json found in or below: {item}")
        resolved.extend(found)
    # Preserve order while removing duplicates.
    unique: list[Path] = []
    seen: set[Path] = set()
    for p in resolved:
        if p not in seen:
            unique.append(p)
            seen.add(p)
    if args.labels and len(args.labels) != len(unique):
        raise ValueError(f"Received {len(args.labels)} labels for {len(unique)} run directories.")

    runs = [load_run(p, args.labels[i] if args.labels else None) for i, p in enumerate(unique)]
    cases = align_and_validate_runs(runs, args.allow_mismatched_targets)
    args.output.expanduser().resolve().mkdir(parents=True, exist_ok=True)
    out_dir = args.output.expanduser().resolve()

    rows = build_rows(runs, cases)
    columns = [
        "run", "run_directory", "experiment", "prediction_mode", "loss", "scope",
        "quantity", "method", "metric_source", *METRIC_COLUMNS,
    ]
    write_csv(out_dir / "comparison_metrics_long.csv", rows, columns)
    pooled = make_pooled_rows(rows)
    write_csv(out_dir / "comparison_metrics_pooled.csv", pooled, columns)

    quantities = list(DEFAULT_OUTPUTS) + ["k_TKE"]
    vs_rans = make_vs_rans_rows(runs, quantities)
    vs_cols = [
        "run", "quantity", "rans_relative_l2_percent", "cae_relative_l2_percent",
        "cae_minus_rans_relative_l2_percentage_points", "relative_l2_improvement_vs_rans_percent",
        "rans_rmse", "cae_rmse",
    ]
    write_csv(out_dir / "comparison_vs_rans.csv", vs_rans, vs_cols)
    write_report(out_dir / "comparison_report.md", runs, pooled, vs_rans, cases)
    if not args.no_plots:
        make_plots(out_dir, runs)

    print("\nCOMPARISON COMPLETE")
    print(f"Runs: {len(runs)}")
    for run in runs:
        print(f"  {run.label}: {run.path} [{run.source}]")
    print(f"Common test cases: {', '.join(cases)}")
    print(f"Output: {out_dir}")
    print("  comparison_report.md")
    print("  comparison_metrics_pooled.csv")
    print("  comparison_metrics_long.csv")
    print("  comparison_vs_rans.csv")
    if not args.no_plots:
        print("  cae_relative_l2.png")
        print("  rans_vs_cae_relative_l2.png")
        print("  cae_r2.png")
        print("  relative_l2_by_quantity.png")
        print("  per_case_relative_l2.png")
    return 0


if __name__ == "__main__":
    run_dirs = ['duct_cae_5conv_all_mappable_baselines_run', 'duct_cae_5conv_residual_um_all_mappable_run', 'duct_cae_5conv_residual_um_multiscale_all_mappable_run']
    try:
        raise SystemExit(main(run_dirs))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
