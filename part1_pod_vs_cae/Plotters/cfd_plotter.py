#!/usr/bin/env python3
"""
EigenFlow unified CFD plotting utility.

This replaces the separate original/POD/CAE snapshot and video generators.

Expected dataset format (the current Main_Codes convention):
    X.shape = (n_snapshots, nx, ny, n_channels)

Expected run_all.py outputs:
    results/<dataset>/
        <dataset>_POD_modes_<r>.npy
        <dataset>_CAE_latentdim_<z>.npy
        <dataset>_CAE_train_test_split.npz

The CAE reconstruction contains TEST snapshots only.  The saved test_indices
file is therefore used to map CAE reconstructions back to their original
global snapshot numbers.

Examples:
    python cfd_plotter.py \
        --input ../Main_Codes/dataset/separated_simulations_full_domain/training/simulation_001.npy \
        --results ../Main_Codes/results/simulation_001 \
        --output simulation_001_plots \
        --fields u v Vmag vorticity \
        --video

    python cfd_plotter.py \
        --input .../simulation_001.npy \
        --results .../results/simulation_001 \
        --output .../plots \
        --pod-modes 10 --cae-latent 100
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter


# ---------------------------------------------------------------------------
# Defaults / naming
# ---------------------------------------------------------------------------

DEFAULT_FIELD_NAMES = {
    1: ["Field"],
    2: ["u", "v"],
    3: ["u", "v", "w"],
    4: ["u", "v", "w", "p"],
}

SUPPORTED_DERIVED = {"Vmag", "vorticity"}


# ---------------------------------------------------------------------------
# Dataset / result discovery
# ---------------------------------------------------------------------------

def load_dataset(path: Path) -> np.ndarray:
    """Load a 4-D CFD dataset with shape (N,H,W,C)."""
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found:\n{path}")

    if path.suffix.lower() == ".npy":
        data = np.load(path)
    elif path.suffix.lower() == ".npz":
        with np.load(path) as archive:
            if "X" in archive.files:
                data = archive["X"]
            elif len(archive.files) == 1:
                data = archive[archive.files[0]]
            else:
                raise ValueError(
                    f"{path} contains multiple arrays. "
                    "Store the dataset under key 'X'."
                )
    else:
        raise ValueError("Input dataset must be .npy or .npz.")

    data = np.asarray(data)
    if data.ndim != 4:
        raise ValueError(
            "Expected dataset shape (n_snapshots, nx, ny, n_channels), "
            f"got {data.shape}."
        )

    if 0 in data.shape:
        raise ValueError(f"Dataset contains an empty dimension: {data.shape}")

    return data.astype(np.float64, copy=False)


def _number_from_name(path: Path, token: str) -> int | None:
    m = re.search(rf"{re.escape(token)}_(\d+)", path.stem, re.IGNORECASE)
    return int(m.group(1)) if m else None


def discover_result(results_dir: Path, dataset_name: str, kind: str,
                    requested: int | None = None) -> tuple[Path, int]:
    """
    Find a POD/CAE reconstruction file.

    kind='POD' -> <name>_POD_modes_<r>.npy
    kind='CAE' -> <name>_CAE_latentdim_<z>.npy
    """
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found:\n{results_dir}")

    if kind == "POD":
        pattern = f"{dataset_name}_POD_modes_*.npy"
        token = "POD_modes"
    elif kind == "CAE":
        pattern = f"{dataset_name}_CAE_latentdim_*.npy"
        token = "CAE_latentdim"
    else:
        raise ValueError(kind)

    candidates = []
    for p in results_dir.glob(pattern):
        number = _number_from_name(p, token)
        if number is not None:
            candidates.append((number, p))

    if not candidates:
        raise FileNotFoundError(
            f"No {kind} reconstruction files found in {results_dir}\n"
            f"Expected pattern: {pattern}"
        )

    candidates.sort()
    if requested is None:
        number, path = candidates[-1]  # highest available value
    else:
        matches = [(n, p) for n, p in candidates if n == requested]
        if not matches:
            available = [n for n, _ in candidates]
            raise FileNotFoundError(
                f"Requested {kind} value {requested} not found. "
                f"Available: {available}"
            )
        number, path = matches[0]

    return path, number


def load_cae_test_indices(results_dir: Path, dataset_name: str) -> np.ndarray:
    split_file = results_dir / f"{dataset_name}_CAE_train_test_split.npz"
    if not split_file.exists():
        raise FileNotFoundError(
            "CAE reconstruction is test-set only, but the train/test split "
            f"file was not found:\n{split_file}"
        )

    with np.load(split_file) as archive:
        if "test_indices" not in archive.files:
            raise KeyError(
                f"{split_file} does not contain 'test_indices'. "
                f"Available keys: {archive.files}"
            )
        indices = np.asarray(archive["test_indices"], dtype=int).reshape(-1)

    # The train/test split is commonly generated with a random permutation,
    # so test_indices is NOT necessarily chronological.  The CAE
    # reconstruction has the same ordering as test_indices, therefore the
    # same permutation must be applied to both.
    order = np.argsort(indices, kind="stable")
    return indices[order], order


# ---------------------------------------------------------------------------
# Mesh / coordinates
# ---------------------------------------------------------------------------

def regular_grid(nx: int, ny: int):
    """Create an index-based structured grid for interpolated/synthetic data."""
    x = np.arange(nx, dtype=float)
    y = np.arange(ny, dtype=float)
    return np.meshgrid(x, y, indexing="ij")


def load_mesh(mesh_path: Path | None, nx: int, ny: int):
    """
    Load optional structured coordinates from .npz.

    Supported .npz keys:
        x, y
    where x/y may be 1-D or 2-D.

    If no mesh is supplied, an index grid is used. This is intentional:
    the current simulation/synthetic data are already on a structured grid.
    """
    if mesh_path is None:
        return regular_grid(nx, ny), "index_grid"

    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh file not found:\n{mesh_path}")

    if mesh_path.suffix.lower() != ".npz":
        raise ValueError(
            "For this unified structured-data plotter, mesh coordinates should "
            "be supplied as .npz with keys 'x' and 'y'. For raw unstructured "
            "CFD meshes, export node coordinates/connectivity first."
        )

    with np.load(mesh_path) as archive:
        if "x" not in archive.files or "y" not in archive.files:
            raise ValueError(
                f"{mesh_path} must contain 'x' and 'y'. "
                f"Available keys: {archive.files}"
            )
        x = np.asarray(archive["x"], dtype=float)
        y = np.asarray(archive["y"], dtype=float)

    if x.ndim == y.ndim == 1:
        if len(x) != nx or len(y) != ny:
            raise ValueError(
                f"Mesh lengths ({len(x)}, {len(y)}) do not match "
                f"dataset grid ({nx}, {ny})."
            )
        x, y = np.meshgrid(x, y, indexing="ij")
    elif x.shape != (nx, ny) or y.shape != (nx, ny):
        raise ValueError(
            f"2-D mesh coordinates must have shape ({nx}, {ny}); "
            f"got x={x.shape}, y={y.shape}."
        )

    return (x, y), str(mesh_path)


# ---------------------------------------------------------------------------
# Field handling
# ---------------------------------------------------------------------------

def default_channel_names(n_channels: int) -> list[str]:
    if n_channels in DEFAULT_FIELD_NAMES:
        return DEFAULT_FIELD_NAMES[n_channels]
    return [f"ch{i}" for i in range(n_channels)]


def normalize_field_name(name: str) -> str:
    return name.strip()


def build_field(data: np.ndarray, field_name: str,
                channel_names: list[str], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Return field with shape (N,H,W).

    Direct channels use their supplied channel name.
    Derived fields:
        Vmag      = sqrt(u^2 + v^2)
        vorticity = dv/dx - du/dy
    """
    name = normalize_field_name(field_name)

    lookup = {n.lower(): i for i, n in enumerate(channel_names)}

    if name.lower() in lookup:
        return data[..., lookup[name.lower()]]

    if name.lower() in {"vmag", "velocity_magnitude", "velocity magnitude"}:
        if "u" not in lookup or "v" not in lookup:
            raise ValueError("Vmag requires channels named 'u' and 'v'.")
        u = data[..., lookup["u"]]
        v = data[..., lookup["v"]]
        return np.sqrt(u * u + v * v)

    if name.lower() in {"vorticity", "omega", "ω"}:
        if "u" not in lookup or "v" not in lookup:
            raise ValueError("Vorticity requires channels named 'u' and 'v'.")

        u = data[..., lookup["u"]]
        v = data[..., lookup["v"]]

        # np.gradient supports nonuniform 1-D coordinates. Use x along axis 1
        # and y along axis 2, matching data shape (N,H,W).
        x1 = x[:, 0]
        y1 = y[0, :]
        dv_dy_axis = np.gradient(v, y1, axis=2, edge_order=1)
        du_dx_axis = np.gradient(u, x1, axis=1, edge_order=1)

        # For x-y coordinates with u = x velocity and v = y velocity:
        # omega_z = dv/dx - du/dy.
        dv_dx = np.gradient(v, x1, axis=1, edge_order=1)
        du_dy = np.gradient(u, y1, axis=2, edge_order=1)
        return dv_dx - du_dy

    raise ValueError(
        f"Unknown field '{field_name}'. Available channels: {channel_names}; "
        f"derived: Vmag, vorticity."
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def relative_l2_per_snapshot(original: np.ndarray,
                             reconstructed: np.ndarray) -> np.ndarray:
    """Relative L2 error for each snapshot of arrays shaped (N,H,W)."""
    a = original.reshape(original.shape[0], -1)
    b = reconstructed.reshape(reconstructed.shape[0], -1)
    num = np.linalg.norm(a - b, axis=1)
    den = np.linalg.norm(a, axis=1)
    den = np.where(den == 0.0, 1.0, den)
    return num / den


def overall_relative_l2(original: np.ndarray,
                        reconstructed: np.ndarray) -> float:
    den = np.linalg.norm(original)
    if den == 0:
        return 0.0
    return float(np.linalg.norm(original - reconstructed) / den)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def common_limits(*arrays: np.ndarray, symmetric: bool = False):
    lo = min(float(np.nanmin(a)) for a in arrays)
    hi = max(float(np.nanmax(a)) for a in arrays)

    if symmetric:
        m = max(abs(lo), abs(hi))
        lo, hi = -m, m

    if np.isclose(lo, hi):
        pad = 1.0 if lo == 0 else abs(lo) * 0.05
        lo -= pad
        hi += pad

    return lo, hi


def contour_panel(ax, x, y, field, title, vmin, vmax, cmap="viridis",
                  levels=40):
    cf = ax.contourf(
        x, y, field,
        levels=levels,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    return cf


def save_contour(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def add_single_colorbar(fig, axes, mappable, label):
    cbar = fig.colorbar(mappable, ax=axes, fraction=0.035, pad=0.035)
    cbar.set_label(label)


# ---------------------------------------------------------------------------
# Individual plot families
# ---------------------------------------------------------------------------

def plot_original(original: np.ndarray, x: np.ndarray, y: np.ndarray,
                  field_name: str, output_dir: Path,
                  max_frames: int | None = None):
    n = original.shape[0] if max_frames is None else min(max_frames, original.shape[0])
    lo, hi = common_limits(original[:n])

    for i in range(n):
        fig, ax = plt.subplots(figsize=(7, 5.5))
        cf = contour_panel(ax, x, y, original[i],
                           f"Original CFD — {field_name} — Snapshot {i}",
                           lo, hi)
        add_single_colorbar(fig, [ax], cf, field_name)
        fig.suptitle("EigenFlow Original Field", fontsize=15, fontweight="bold")
        save_contour(fig, output_dir / f"snapshot_{i:05d}.png")


def plot_reconstruction_comparison(original: np.ndarray, reconstructed: np.ndarray,
                                   x: np.ndarray, y: np.ndarray,
                                   field_name: str, method_label: str,
                                   parameter_label: str, output_dir: Path,
                                   global_indices: np.ndarray | None = None,
                                   max_frames: int | None = None):
    """
    Generate Original | Reconstruction | Absolute Error | L2 history.
    """
    n = original.shape[0]
    if max_frames is not None:
        n = min(n, max_frames)

    original = original[:n]
    reconstructed = reconstructed[:n]
    if global_indices is None:
        global_indices = np.arange(n)
    else:
        global_indices = np.asarray(global_indices)[:n]

    errors = relative_l2_per_snapshot(original, reconstructed) * 100.0
    lo, hi = common_limits(original, reconstructed)
    err_hi = float(np.nanmax(np.abs(original - reconstructed)))
    if np.isclose(err_hi, 0):
        err_hi = 1.0

    for frame in range(n):
        error_field = np.abs(original[frame] - reconstructed[frame])

        fig = plt.figure(figsize=(15, 8.5))
        gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.8],
                              hspace=0.32, wspace=0.28)

        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])
        ax2 = fig.add_subplot(gs[0, 2])
        axh = fig.add_subplot(gs[1, :])

        cf0 = contour_panel(
            ax0, x, y, original[frame],
            f"Original — snapshot {int(global_indices[frame])}",
            lo, hi
        )
        cf1 = contour_panel(
            ax1, x, y, reconstructed[frame],
            f"{method_label} — {parameter_label}",
            lo, hi
        )
        cf2 = contour_panel(
            ax2, x, y, error_field,
            "Absolute Error",
            0.0, err_hi, cmap="magma"
        )

        add_single_colorbar(fig, [ax0, ax1], cf0, field_name)
        add_single_colorbar(fig, [ax2], cf2, "|error|")

        history_x = global_indices[:frame + 1]
        axh.plot(global_indices, errors, linestyle="--", linewidth=1.2,
                 alpha=0.35, label="Complete error history")
        axh.plot(history_x, errors[:frame + 1], linewidth=2.2,
                 label="Relative L2 error")
        axh.plot([global_indices[frame]], [errors[frame]], marker="o",
                 markersize=7, linestyle="None", label="Current snapshot")
        axh.axvline(global_indices[frame], linestyle="--", linewidth=1.2)
        axh.set_xlabel("Global snapshot index")
        axh.set_ylabel("Relative L2 error (%)")
        axh.set_title(f"{method_label} Reconstruction Error", fontweight="bold")
        axh.grid(True, alpha=0.3)
        axh.legend(loc="upper right")

        overall = overall_relative_l2(original, reconstructed) * 100.0
        fig.suptitle(
            f"{method_label} vs Original CFD — {field_name}\n"
            f"{parameter_label} | Snapshot {int(global_indices[frame])} | "
            f"Current L2 = {errors[frame]:.4f}% | "
            f"Overall L2 = {overall:.4f}%",
            fontsize=15, fontweight="bold"
        )

        save_contour(fig, output_dir / f"comparison_{int(global_indices[frame]):05d}.png")

    return errors, overall_relative_l2(original, reconstructed)


def plot_three_way(original: np.ndarray, cae: np.ndarray, pod: np.ndarray,
                   x: np.ndarray, y: np.ndarray, field_name: str,
                   cae_label: str, pod_label: str, output_dir: Path,
                   global_indices: np.ndarray, max_frames: int | None = None):
    """
    Generate Original | CAE | POD | CAE error | POD error | L2 histories.
    """
    n = original.shape[0]
    if max_frames is not None:
        n = min(n, max_frames)

    original = original[:n]
    cae = cae[:n]
    pod = pod[:n]
    global_indices = np.asarray(global_indices)[:n]

    cae_errors = relative_l2_per_snapshot(original, cae) * 100.0
    pod_errors = relative_l2_per_snapshot(original, pod) * 100.0

    lo, hi = common_limits(original, cae, pod)
    cae_err_max = float(np.nanmax(np.abs(original - cae)))
    pod_err_max = float(np.nanmax(np.abs(original - pod)))
    err_hi = max(cae_err_max, pod_err_max)
    if np.isclose(err_hi, 0):
        err_hi = 1.0

    for frame in range(n):
        cae_error = np.abs(original[frame] - cae[frame])
        pod_error = np.abs(original[frame] - pod[frame])

        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.85],
                              hspace=0.34, wspace=0.28)

        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])
        ax2 = fig.add_subplot(gs[0, 2])
        ax3 = fig.add_subplot(gs[1, 0])
        ax4 = fig.add_subplot(gs[1, 1])
        ax5 = fig.add_subplot(gs[1, 2])

        cf0 = contour_panel(ax0, x, y, original[frame],
                            f"Original — snapshot {int(global_indices[frame])}",
                            lo, hi)
        cf1 = contour_panel(ax1, x, y, cae[frame], cae_label,
                            lo, hi)
        cf2 = contour_panel(ax2, x, y, pod[frame], pod_label,
                            lo, hi)
        cf3 = contour_panel(ax3, x, y, cae_error, "CAE Absolute Error",
                            0.0, err_hi, cmap="magma")
        cf4 = contour_panel(ax4, x, y, pod_error, "POD Absolute Error",
                            0.0, err_hi, cmap="magma")

        add_single_colorbar(fig, [ax0, ax1, ax2], cf0, field_name)
        add_single_colorbar(fig, [ax3, ax4], cf3, "|error|")

        ax5.plot(global_indices, cae_errors, linewidth=2.0,
                 label="CAE relative L2")
        ax5.plot(global_indices, pod_errors, linewidth=2.0,
                 linestyle="--", label="POD relative L2")
        ax5.plot([global_indices[frame]], [cae_errors[frame]],
                 marker="o", markersize=6, linestyle="None")
        ax5.plot([global_indices[frame]], [pod_errors[frame]],
                 marker="s", markersize=6, linestyle="None")
        ax5.axvline(global_indices[frame], linestyle="--", linewidth=1.0)
        ax5.set_xlabel("Global snapshot index")
        ax5.set_ylabel("Relative L2 error (%)")
        ax5.set_title("CAE vs POD Error History", fontweight="bold")
        ax5.grid(True, alpha=0.3)
        ax5.legend(loc="upper right")

        cae_overall = overall_relative_l2(original, cae) * 100.0
        pod_overall = overall_relative_l2(original, pod) * 100.0

        fig.suptitle(
            f"Original vs CAE vs POD — {field_name}\n"
            f"Snapshot {int(global_indices[frame])} | "
            f"CAE L2 = {cae_errors[frame]:.4f}% | "
            f"POD L2 = {pod_errors[frame]:.4f}%",
            fontsize=15, fontweight="bold"
        )

        # Add overall values without changing the six-panel layout.
        fig.text(
            0.5, 0.012,
            f"Overall L2: CAE = {cae_overall:.4f}% | POD = {pod_overall:.4f}%",
            ha="center", fontsize=10
        )

        save_contour(
            fig,
            output_dir / f"comparison_{int(global_indices[frame]):05d}.png"
        )

    return cae_errors, pod_errors


# ---------------------------------------------------------------------------
# Video creation
# ---------------------------------------------------------------------------

def make_video(image_dir: Path, output_file: Path, fps: int):
    # Numeric sorting is important for names such as snapshot_2.png,
    # snapshot_10.png. The current code zero-pads names, so lexicographic
    # sorting is already safe; keep an explicit numeric key for robustness.
    def frame_number(path: Path):
        m = re.search(r"(\\d+)(?=\\.png$)", path.name)
        return int(m.group(1)) if m else -1

    files = sorted(image_dir.glob("*.png"), key=frame_number)
    if not files:
        raise FileNotFoundError(f"No PNG frames found in {image_dir}")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Uses Matplotlib's FFMpegWriter directly: imageio is no longer required.
    writer = FFMpegWriter(
        fps=fps,
        metadata={
            "title": "EigenFlow CFD reconstruction comparison",
            "artist": "Python / Matplotlib",
        },
        bitrate=3000,
    )

    import matplotlib.image as mpimg

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.axis("off")

    with writer.saving(fig, str(output_file), dpi=120):
        for p in files:
            frame = mpimg.imread(p)
            ax.clear()
            ax.axis("off")
            ax.imshow(frame)
            writer.grab_frame()

    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Unified Original/POD/CAE CFD contour plotting tool."
    )
    p.add_argument("--input", required=True,
                   help="Original dataset .npy/.npz, shape (N,H,W,C).")
    p.add_argument("--results", required=True,
                   help="Main_Codes/results/<dataset> directory.")
    p.add_argument("--output", required=True,
                   help="Output directory for this plotting run.")
    p.add_argument("--dataset-name", default=None,
                   help="Dataset name. Default: input filename stem.")
    p.add_argument("--pod-modes", type=int, default=None,
                   help="POD mode count. Default: highest available result.")
    p.add_argument("--cae-latent", type=int, default=None,
                   help="CAE latent dimension. Default: highest available result.")
    p.add_argument("--channel-names", nargs="+", default=None,
                   help="Names for channels, e.g. u v p.")
    p.add_argument("--fields", nargs="+",
                   default=None,
                   help="Fields to plot, e.g. u v Vmag vorticity.")
    p.add_argument("--mesh", default=None,
                   help="Optional structured mesh .npz containing x and y.")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Only generate the first K frames (useful for testing).")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--video", action="store_true",
                   help="Create MP4 videos from generated PNG frames.")
    p.add_argument(
        "--video-only",
        action="store_true",
        help=(
            "Generate videos only. PNG frames are created in a temporary "
            "directory and deleted after each MP4 is written."
        ),
    )
    p.add_argument("--no-original", action="store_true")
    p.add_argument("--no-pod", action="store_true")
    p.add_argument("--no-cae", action="store_true")
    p.add_argument("--no-comparison", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    input_path = Path(args.input).resolve()
    results_dir = Path(args.results).resolve()
    output_dir = Path(args.output).resolve()
    dataset_name = args.dataset_name or input_path.stem

    data = load_dataset(input_path)
    n_snapshots, nx, ny, n_channels = data.shape

    channel_names = args.channel_names or default_channel_names(n_channels)
    if len(channel_names) != n_channels:
        raise ValueError(
            f"Expected {n_channels} channel names, got {len(channel_names)}."
        )

    fields = args.fields
    if fields is None:
        fields = channel_names[:min(2, n_channels)]
        if "u" in [n.lower() for n in channel_names] and "v" in [n.lower() for n in channel_names]:
            fields = ["u", "v", "Vmag", "vorticity"]

    (x, y), mesh_description = load_mesh(
        Path(args.mesh).resolve() if args.mesh else None, nx, ny
    )

    # --video-only implies --video.
    make_videos = args.video or args.video_only

    # In video-only mode the normal output directory contains only metadata
    # and the final MP4 files. PNG frames live in a temporary directory.
    actual_output_dir = output_dir
    temp_output_dir = None
    if args.video_only:
        temp_output_dir = Path(
            tempfile.mkdtemp(prefix="eigenflow_video_frames_")
        )
        actual_output_dir = temp_output_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    # Metadata makes the plotting run reproducible.
    metadata = {
        "input": str(input_path),
        "results": str(results_dir),
        "dataset_name": dataset_name,
        "shape": list(data.shape),
        "channel_names": channel_names,
        "fields": fields,
        "mesh": mesh_description,
        "pod_modes_requested": args.pod_modes,
        "cae_latent_requested": args.cae_latent,
        "max_frames": args.max_frames,
    }

    pod_data = pod_param = None
    cae_data = cae_param = None
    cae_indices = None

    if not args.no_pod:
        pod_path, pod_param = discover_result(
            results_dir, dataset_name, "POD", args.pod_modes
        )
        pod_data = np.load(pod_path)
        if pod_data.shape != data.shape:
            raise ValueError(
                f"POD reconstruction shape {pod_data.shape} does not match "
                f"original {data.shape}."
            )
        metadata["pod_file"] = str(pod_path)
        metadata["pod_modes"] = pod_param

    if not args.no_cae:
        cae_path, cae_param = discover_result(
            results_dir, dataset_name, "CAE", args.cae_latent
        )
        cae_data = np.load(cae_path)

        # Sort the test snapshots chronologically by their original/global
        # snapshot number, and apply exactly the same permutation to the CAE
        # reconstruction array.
        cae_indices, cae_order = load_cae_test_indices(
            results_dir, dataset_name
        )
        cae_data = cae_data[cae_order]

        expected_shape = (len(cae_indices), nx, ny, n_channels)
        if cae_data.shape != expected_shape:
            raise ValueError(
                f"CAE reconstruction shape {cae_data.shape} does not match "
                f"expected test shape {expected_shape}."
            )
        metadata["cae_file"] = str(cae_path)
        metadata["cae_latent_dim"] = cae_param
        metadata["cae_test_indices"] = cae_indices.tolist()
        metadata["cae_test_indices_sorted"] = True

    with open(output_dir / "plot_run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=" * 72)
    print("EigenFlow unified plotting")
    print("=" * 72)
    print("Dataset       :", input_path)
    print("Shape         :", data.shape)
    print("Channels      :", channel_names)
    print("Fields        :", fields)
    print("Mesh          :", mesh_description)
    if pod_data is not None:
        print(f"POD           : r={pod_param} -> {metadata['pod_file']}")
    if cae_data is not None:
        print(f"CAE           : z={cae_param} -> {metadata['cae_file']}")
        print("CAE test snaps:", len(cae_indices))
    print("Output        :", output_dir)

    for field in fields:
        original_field = build_field(data, field, channel_names, x, y)

        if not args.no_original:
            plot_original(
                original_field, x, y, field,
                actual_output_dir / "Original" / field,
                args.max_frames
            )

        if pod_data is not None and not args.no_pod:
            pod_field = build_field(pod_data, field, channel_names, x, y)
            plot_reconstruction_comparison(
                original_field, pod_field, x, y, field,
                "POD", f"r = {pod_param}",
                actual_output_dir / "POD" / field,
                global_indices=np.arange(n_snapshots),
                max_frames=args.max_frames
            )

        if cae_data is not None and not args.no_cae:
            cae_field = build_field(cae_data, field, channel_names, x, y)
            original_test_field = original_field[cae_indices]

            plot_reconstruction_comparison(
                original_test_field, cae_field, x, y, field,
                "CAE", f"latent dimension z = {cae_param}",
                actual_output_dir / "CAE" / field,
                global_indices=cae_indices,
                max_frames=args.max_frames
            )

        if (
            pod_data is not None
            and cae_data is not None
            and not args.no_comparison
        ):
            # Three-way comparison is only meaningful on CAE test snapshots.
            pod_test_field = build_field(pod_data, field, channel_names, x, y)[cae_indices]
            cae_field = build_field(cae_data, field, channel_names, x, y)
            original_test_field = original_field[cae_indices]

            plot_three_way(
                original_test_field,
                cae_field,
                pod_test_field,
                x, y, field,
                f"CAE (z = {cae_param})",
                f"POD (r = {pod_param})",
                actual_output_dir / "CAE_vs_POD" / field,
                global_indices=cae_indices,
                max_frames=args.max_frames
            )

    if make_videos:
        # Each directory contains only PNGs belonging to one plot family.
        for directory in actual_output_dir.rglob("*"):
            if directory.is_dir():
                frames = list(directory.glob("*.png"))
                if frames:
                    video_name = directory.name + ".mp4"

                    # In video-only mode, write MP4s to the real requested
                    # output directory while frames remain temporary.
                    if args.video_only:
                        relative_parent = directory.relative_to(actual_output_dir).parent
                        video_dir = output_dir / relative_parent
                    else:
                        video_dir = directory.parent

                    video_path = video_dir / video_name

                    try:
                        make_video(directory, video_path, args.fps)
                        print("Video created:", video_path)
                    except Exception as exc:
                        print(
                            f"[WARNING] Could not create video for {directory}: {exc}\n"
                            "PNG frames were still generated."
                        )

    if temp_output_dir is not None:
        shutil.rmtree(temp_output_dir, ignore_errors=True)
        print("Temporary video frames removed.")

    print("\nDone.")
    if args.video_only:
        print("Videos are under:", output_dir)
    else:
        print("All plots are under:", output_dir)


if __name__ == "__main__":
    main()
