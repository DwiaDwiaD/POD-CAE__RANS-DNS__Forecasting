#!/usr/bin/env python3
"""Convolutional autoencoder (CAE) for the oscillating-cylinder multisine benchmark (v2).

Pipeline position: STEP 1 of 3
    1. cae_cylinder_fast.py        (this file)  train the CAE on Vx/Vy wake fields
    2. extract_cylinder_latents.py              encode every run + export displacement y(t)
    3. lstm_cylinder_rollout.py                 forced autoregressive LSTM in latent space

What changed relative to v1 (and why)
-------------------------------------
* Latent bottleneck is now LINEAR (v1 ended in a LeakyReLU, which distorts the latent
  coordinates that the LSTM later has to forecast) and smaller by default (32 instead of 128).
  A Re=100 wake driven by one scalar input lives on a low-dimensional manifold; a compact,
  smooth latent space is far easier to forecast over 1900 steps than a redundant 128-d one.
* GroupNorm + residual 3x3 refinement convs in the deeper stages, wider channels
  (32-64-128-256).  GroupNorm has no train/eval discrepancy (unlike BatchNorm).
* Latent-noise regularisation: the decoder is also trained on slightly perturbed latents so it
  stays accurate when the LSTM's predicted latents are a little off (this is what the field
  error in a rollout actually depends on).
* A tiny L2 penalty on the latent fixes the scale gauge of the latent space.
* Validation uses WHOLE held-out runs (default A0p20_2) instead of the last 20 % of every
  training run.  The multisine excitation is periodic with P = 10 s and each record is ~50 s,
  so the tail of a record repeats an excitation the network already trained on: the old
  split was leaky and made validation look better than it was.
* Cosine learning-rate schedule with warm-up, more epochs, default frame stride 2 (v1: 5),
  everything kept in RAM as one normalised tensor (no per-sample Python overhead).
* Checkpoints store the full model config, so later scripts rebuild the exact architecture
  (`CylinderCAE.from_checkpoint`). v1 checkpoints are NOT compatible - retrain.

Splits (defaults)
-----------------
    test : A0p25_1            (never touched: not in normaliser, training or validation)
    val  : A0p20_2            (whole run, used for early stopping / model selection)
    train: the remaining 10 multisine runs
Test and validation runs are kept at full temporal resolution; training runs use every
`--frame-stride`-th snapshot.

Usage
-----
    python cae_cylinder_fast.py --mat-file oscillating_cylinder_benchmark_dataset_v4.mat
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SEED = 42
MULTISINE_KEYS = (
    "A0p05_1", "A0p05_2",
    "A0p10_1", "A0p10_2",
    "A0p15_1", "A0p15_2",
    "A0p20_1", "A0p20_2",
    "A0p25_1", "A0p25_2",
    "A0p30_1", "A0p30_2",
)
DEFAULT_TEST_KEYS = ("A0p25_1",)
DEFAULT_VAL_KEYS = ("A0p20_2",)
CHANNEL_NAMES = ("Vx", "Vy")
EXPECTED_NY, EXPECTED_NX = 61, 105
N_GRID_POINTS = EXPECTED_NY * EXPECTED_NX  # 6405
LATENT_DIM = 32
CHANNELS = (32, 64, 128, 256)
REFINE_FROM = 2          # encoder stages >= this index get a residual 3x3 refinement conv
DEFAULT_FRAME_STRIDE = 2
FEATURE_MAP = (4, 7)     # spatial size of the deepest feature map for a 64 x 112 padded input


# ----------------------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch_threads(num_threads: int | None = None) -> None:
    if num_threads is None:
        num_threads = int(os.environ.get("TORCH_NUM_THREADS", str(os.cpu_count() or 12)))
    torch.set_num_threads(max(1, int(num_threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _read_matlab_field(
    group: h5py.Group, field_name: str, n_points: int, frame_stride: int = 1
) -> np.ndarray:
    """Return one HDF5 field as float32 (sampled_Nt, n_points).

    The dataset is sliced BEFORE conversion to NumPy, so skipped snapshots are never loaded.
    """
    if field_name not in group:
        raise KeyError(f"Missing {field_name!r} in HDF5 group {group.name}.")
    if frame_stride < 1:
        raise ValueError("frame_stride must be positive.")
    dataset = group[field_name]
    if dataset.ndim == 2 and dataset.shape[0] == n_points:
        result = np.asarray(dataset[:, ::frame_stride], dtype=np.float32).T
    elif dataset.ndim == 2 and dataset.shape[1] == n_points:
        result = np.asarray(dataset[::frame_stride, :], dtype=np.float32)
    else:
        raw = np.squeeze(np.asarray(dataset[()], dtype=np.float32))
        if raw.ndim != 2:
            raise ValueError(
                f"{group.name}/{field_name} must be 2-D after squeeze; got {raw.shape}."
            )
        if raw.shape[0] == n_points:
            result = raw[:, ::frame_stride].T
        elif raw.shape[1] == n_points:
            result = raw[::frame_stride, :]
        else:
            raise ValueError(
                f"{group.name}/{field_name} has shape {raw.shape}; expected one dimension "
                f"to equal {n_points} grid points."
            )
    if not np.isfinite(result).all():
        raise ValueError(f"{group.name}/{field_name} contains NaN or infinite values.")
    return np.ascontiguousarray(result, dtype=np.float32)


def _make_grid_mapping(grid_points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a point-index -> (iy, ix) mapping from (x, y) coordinate columns."""
    gp = np.squeeze(np.asarray(grid_points, dtype=np.float64))
    if gp.ndim != 2:
        raise ValueError(f"grid_points must be 2-D; received {gp.shape}.")
    if gp.shape == (2, N_GRID_POINTS):
        x_coord, y_coord = gp[0], gp[1]
    elif gp.shape == (N_GRID_POINTS, 2):
        x_coord, y_coord = gp[:, 0], gp[:, 1]
    else:
        raise ValueError(f"Expected grid_points shape (2,{N_GRID_POINTS}) or ({N_GRID_POINTS},2); got {gp.shape}.")
    if not np.isfinite(gp).all():
        raise ValueError("grid_points contains NaN or infinite coordinates.")

    x_values = np.unique(x_coord)
    y_values = np.unique(y_coord)
    if len(x_values) != EXPECTED_NX or len(y_values) != EXPECTED_NY:
        raise ValueError(
            "The coordinate grid does not match the benchmark's 105 x 61 grid: "
            f"found nx={len(x_values)}, ny={len(y_values)}."
        )
    ix = np.searchsorted(x_values, x_coord)
    iy = np.searchsorted(y_values, y_coord)
    pairs = np.stack((iy, ix), axis=1)
    if np.unique(pairs, axis=0).shape[0] != N_GRID_POINTS:
        raise ValueError("grid_points contains duplicate or missing Cartesian grid locations.")
    return x_values.astype(np.float64), y_values.astype(np.float64), iy, ix


def preprocess_multisines(
    mat_file: Path,
    processed_dir: Path,
    experiment_keys: Sequence[str],
    frame_stride: int = 1,
    full_resolution_keys: Sequence[str] = (),
) -> Dict[str, Path]:
    """Convert runs to mmap-friendly (Nt, 2, 61, 105) arrays.

    Runs listed in `full_resolution_keys` (test + validation) keep every snapshot; the others
    are strided while reading the HDF5 file.
    """
    if not mat_file.exists():
        raise FileNotFoundError(f"MATLAB dataset not found: {mat_file.resolve()}")
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_paths: Dict[str, Path] = {}

    with h5py.File(mat_file, "r") as h5:
        try:
            multisine_group = h5["data_structure"]["multisines"]
        except KeyError as exc:
            raise KeyError(
                "Could not find data_structure/multisines in the .mat file. "
                "Check that this is the Oscillating Cylinder Benchmark v4 file."
            ) from exc

        missing = [key for key in experiment_keys if key not in multisine_group]
        if missing:
            raise KeyError(f"Missing multisine experiment(s) {missing}. Available: {sorted(multisine_group.keys())}")

        first_group = multisine_group[experiment_keys[0]]
        if "grid_points" not in first_group:
            raise KeyError(f"Missing grid_points in {first_group.name}.")
        grid_points = np.asarray(first_group["grid_points"][()], dtype=np.float64)
        x_values, y_values, iy, ix = _make_grid_mapping(grid_points)
        ny, nx = len(y_values), len(x_values)

        for key in experiment_keys:
            run = multisine_group[key]
            if "grid_points" not in run:
                raise KeyError(f"Missing grid_points in {run.name}.")
            gp = np.asarray(run["grid_points"][()], dtype=np.float64)
            if gp.shape != grid_points.shape or not np.allclose(gp, grid_points, rtol=0, atol=1e-12):
                raise ValueError(f"Grid coordinates in {key} differ from {experiment_keys[0]}.")

        np.savez(processed_dir / "wake_grid_coordinates.npz", x=x_values, y=y_values)
        # point_order[j] = index of the grid point that sits at flattened image position j.
        point_order = np.argsort(iy * nx + ix)

        for key in experiment_keys:
            run = multisine_group[key]
            key_stride = 1 if key in full_resolution_keys else frame_stride
            vx = _read_matlab_field(run, "Vx_grid", N_GRID_POINTS, key_stride)
            vy = _read_matlab_field(run, "Vy_grid", N_GRID_POINTS, key_stride)
            if vx.shape != vy.shape:
                raise ValueError(f"Vx/Vy time dimensions do not match in {key}: {vx.shape}/{vy.shape}.")
            nt = vx.shape[0]
            out_path = processed_dir / f"{key}_VxVy.npy"
            mapped = np.lib.format.open_memmap(
                out_path, mode="w+", dtype=np.float32, shape=(nt, 2, ny, nx)
            )
            mapped[:, 0] = vx[:, point_order].reshape(nt, ny, nx)
            mapped[:, 1] = vy[:, point_order].reshape(nt, ny, nx)
            mapped.flush()
            del mapped
            output_paths[key] = out_path
            print(f"Preprocessed {key:8s}: {nt:5d} snapshots (stride {key_stride}) -> {out_path}", flush=True)

    return output_paths


# ----------------------------------------------------------------------------------------
# Normalisation
# ----------------------------------------------------------------------------------------
class CylinderNormalizer:
    """Spatial mean-field removal plus one fluctuation standard deviation per velocity component."""

    def __init__(self, mean_field: np.ndarray | None = None, std: np.ndarray | None = None):
        self.mean_field = mean_field
        self.std = std

    def fit(self, arrays: Dict[str, np.ndarray], train_keys: Sequence[str], chunk_size: int = 128):
        ny, nx = EXPECTED_NY, EXPECTED_NX
        total_frames = sum(int(arrays[k].shape[0]) for k in train_keys)
        if total_frames == 0:
            raise ValueError("No CAE training frames were supplied to fit the normalizer.")

        sum_field = np.zeros((2, ny, nx), dtype=np.float64)
        for key in train_keys:
            data = arrays[key]
            for start in range(0, data.shape[0], chunk_size):
                batch = np.asarray(data[start:start + chunk_size], dtype=np.float64)
                if not np.isfinite(batch).all():
                    raise ValueError(f"Non-finite training data found in {key}.")
                sum_field += batch.sum(axis=0)
        mean_field = sum_field / total_frames

        sum_sq = np.zeros(2, dtype=np.float64)
        for key in train_keys:
            data = arrays[key]
            for start in range(0, data.shape[0], chunk_size):
                batch = np.asarray(data[start:start + chunk_size], dtype=np.float64)
                sum_sq += np.square(batch - mean_field[None]).sum(axis=(0, 2, 3))
        std = np.maximum(np.sqrt(sum_sq / (total_frames * ny * nx)), 1e-8)
        self.mean_field = mean_field.astype(np.float32)
        self.std = std.astype(np.float32)
        return self

    def transform(self, field: np.ndarray) -> np.ndarray:
        if self.mean_field is None or self.std is None:
            raise RuntimeError("Normalizer has not been fitted.")
        if field.ndim == 4:
            return ((field - self.mean_field[None]) / self.std[None, :, None, None]).astype(np.float32)
        return ((field - self.mean_field) / self.std[:, None, None]).astype(np.float32)

    def inverse(self, normalized: np.ndarray) -> np.ndarray:
        if self.mean_field is None or self.std is None:
            raise RuntimeError("Normalizer has not been fitted.")
        return (normalized * self.std[None, :, None, None] + self.mean_field[None]).astype(np.float32)

    def save(self, path: Path) -> None:
        if self.mean_field is None or self.std is None:
            raise RuntimeError("Cannot save an unfitted normalizer.")
        np.savez(path, mean_field=self.mean_field, std=self.std)


def load_normalizer_file(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load (mean_field[2,61,105], std[2]) written by CylinderNormalizer.save."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Normalizer not found: {path}")
    with np.load(path) as data:
        mean_field = np.asarray(data["mean_field"], dtype=np.float32)
        std = np.asarray(data["std"], dtype=np.float32)
    if mean_field.shape != (2, EXPECTED_NY, EXPECTED_NX):
        raise ValueError(f"Unexpected mean_field shape: {mean_field.shape}")
    if std.shape != (2,) or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError(f"Unexpected normalizer std: {std}")
    return mean_field, std


def load_normalized_frames(
    arrays: Dict[str, np.ndarray], keys: Sequence[str], stride: int,
    normalizer: CylinderNormalizer, chunk_size: int = 256,
) -> torch.Tensor:
    """Concatenate every `stride`-th frame of the given runs into one normalised float32 tensor."""
    parts: List[np.ndarray] = []
    for key in keys:
        view = arrays[key][::stride]
        for start in range(0, view.shape[0], chunk_size):
            chunk = np.asarray(view[start:start + chunk_size], dtype=np.float32)
            parts.append(normalizer.transform(chunk))
    if not parts:
        raise ValueError("No frames were loaded.")
    return torch.from_numpy(np.ascontiguousarray(np.concatenate(parts, axis=0)))


# ----------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------
def _gn(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:   # largest divisor <= 8, so any channel count works
        groups -= 1
    return nn.GroupNorm(num_groups=groups, num_channels=channels)


class Refine(nn.Module):
    """Residual 3x3 conv: x + act(norm(conv(x)))."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm = _gn(channels)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.norm(self.conv(x)))


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, refine: bool):
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            _gn(out_channels),
            nn.LeakyReLU(0.1),
        ]
        if refine:
            layers.append(Refine(out_channels))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, refine: bool):
        super().__init__()
        layers: List[nn.Module] = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            _gn(out_channels),
            nn.LeakyReLU(0.1),
        ]
        if refine:
            layers.append(Refine(out_channels))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CylinderCAE(nn.Module):
    """CAE for the two velocity components on the 61 x 105 wake grid.

    Input 2x61x105 -> zero-pad to 2x64x112 -> 4 stride-2 stages -> C4 x 4 x 7 -> linear latent.
    The latent layer has NO activation.
    """

    def __init__(self, latent_dim: int = LATENT_DIM, channels: Sequence[int] = CHANNELS,
                 refine_from: int = REFINE_FROM):
        super().__init__()
        channels = tuple(int(c) for c in channels)
        if len(channels) != 4:
            raise ValueError("channels must contain exactly four entries.")
        self.grid_shape = (EXPECTED_NY, EXPECTED_NX)
        self.in_channels = 2
        self.latent_dim = int(latent_dim)
        self.channels = channels
        self.refine_from = int(refine_from)
        c1, c2, c3, c4 = channels
        r = self.refine_from
        self.feature_channels = c4
        flat = c4 * FEATURE_MAP[0] * FEATURE_MAP[1]
        self.encoder = nn.Sequential(
            DownBlock(2, c1, r <= 0),
            DownBlock(c1, c2, r <= 1),
            DownBlock(c2, c3, r <= 2),
            DownBlock(c3, c4, r <= 3),
        )
        self.encoder_fc = nn.Linear(flat, self.latent_dim)
        self.decoder_fc = nn.Sequential(nn.Linear(self.latent_dim, flat), nn.LeakyReLU(0.1))
        self.decoder = nn.Sequential(
            UpBlock(c4, c3, r <= 2),
            UpBlock(c3, c2, r <= 1),
            UpBlock(c2, c1, r <= 0),
            nn.ConvTranspose2d(c1, 2, kernel_size=4, stride=2, padding=1),
        )
        self.apply(self._initialise)

    # -- configuration round trip -------------------------------------------------------
    def config(self) -> dict:
        return {"latent_dim": self.latent_dim, "channels": list(self.channels),
                "refine_from": self.refine_from}

    @classmethod
    def from_checkpoint(cls, checkpoint: dict) -> "CylinderCAE":
        cfg = checkpoint.get("model_config")
        if cfg is None:
            raise ValueError(
                "This checkpoint has no 'model_config' entry: it was written by the old v1 "
                "cae_cylinder_fast.py, whose architecture is incompatible. Retrain the CAE "
                "with this version."
            )
        return cls(latent_dim=int(cfg["latent_dim"]), channels=tuple(cfg["channels"]),
                   refine_from=int(cfg["refine_from"]))

    @staticmethod
    def _initialise(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, a=0.1, mode="fan_in", nonlinearity="leaky_relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _pad(x: torch.Tensor) -> torch.Tensor:
        # F.pad order: left, right, top, bottom. Zero is the normalised mean state.
        return F.pad(x, (0, 7, 0, 3), mode="constant", value=0.0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (2, EXPECTED_NY, EXPECTED_NX):
            raise ValueError(f"Expected input (batch,2,61,105), received {tuple(x.shape)}.")
        features = self.encoder(self._pad(x))
        if tuple(features.shape[1:]) != (self.feature_channels, *FEATURE_MAP):
            raise RuntimeError(f"Unexpected encoder feature shape: {tuple(features.shape[1:])}.")
        return self.encoder_fc(features.flatten(start_dim=1))

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        features = self.decoder_fc(latent).view(latent.shape[0], self.feature_channels, *FEATURE_MAP)
        reconstructed = self.decoder(features)
        return reconstructed[:, :, :EXPECTED_NY, :EXPECTED_NX]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(x)
        return self.decode(latent), latent


# ----------------------------------------------------------------------------------------
# Checkpoint helpers shared with the other two scripts
# ----------------------------------------------------------------------------------------
def find_cae_checkpoint(cae_dir: Path, latent_dim: int | None = None) -> Path:
    cae_dir = Path(cae_dir)
    if latent_dim is not None:
        path = cae_dir / f"cylinder_CAE_fast_latent{latent_dim}_best.pth"
        if not path.is_file():
            raise FileNotFoundError(f"CAE checkpoint not found: {path}")
        return path
    candidates = sorted(cae_dir.glob("cylinder_CAE_fast_latent*_best.pth"))
    if not candidates:
        raise FileNotFoundError(f"No cylinder_CAE_fast_latent*_best.pth found in {cae_dir}.")
    if len(candidates) > 1:
        raise ValueError(
            f"Several CAE checkpoints in {cae_dir}: {[c.name for c in candidates]}. "
            "Pass --latent-dim to choose one."
        )
    return candidates[0]


def load_cae(checkpoint_path: Path, device: torch.device) -> Tuple[CylinderCAE, dict]:
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:  # older PyTorch without weights_only
        ckpt = torch.load(checkpoint_path, map_location=device)
    model = CylinderCAE.from_checkpoint(ckpt).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, ckpt


# ----------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------
def iterate_batches(X: torch.Tensor, batch_size: int, shuffle: bool, device: torch.device):
    n = X.shape[0]
    order = torch.randperm(n) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        yield X[order[start:start + batch_size]].to(device)


def run_epoch(model: CylinderCAE, X: torch.Tensor, device: torch.device, batch_size: int,
              optimizer: torch.optim.Optimizer | None = None, scheduler=None,
              latent_noise: float = 0.0, latent_l2: float = 0.0, grad_clip: float = 1.0) -> float:
    """One pass over X. Returns the mean CLEAN reconstruction MSE (normalised units)."""
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    for x in iterate_batches(X, batch_size, shuffle=training, device=device):
        if training:
            optimizer.zero_grad(set_to_none=True)
            z = model.encode(x)
            recon = model.decode(z)
            rec = F.mse_loss(recon, x)
            loss = rec
            if latent_noise > 0 and x.shape[0] >= 4:
                half = x.shape[0] // 2
                zs = z[:half]
                scale = zs.detach().std(dim=0, keepdim=True).clamp_min(1e-6)
                noisy = zs + torch.randn_like(zs) * scale * latent_noise
                loss = loss + 0.5 * F.mse_loss(model.decode(noisy), x[:half])
            if latent_l2 > 0:
                loss = loss + latent_l2 * z.pow(2).mean()
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        else:
            with torch.no_grad():
                recon, _ = model(x)
                rec = F.mse_loss(recon, x)
        total += float(rec.detach()) * x.numel()
        count += x.numel()
    if count == 0:
        raise RuntimeError("A CAE epoch received no snapshots.")
    return total / count


def train_cae(model: CylinderCAE, X_train: torch.Tensor, X_val: torch.Tensor, device: torch.device,
              epochs: int, batch_size: int, learning_rate: float, weight_decay: float,
              patience: int, latent_noise: float, latent_l2: float,
              checkpoint_path: Path, extra_meta: dict) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(X_train.shape[0] / batch_size)
    total_steps = epochs * steps_per_epoch
    warmup = max(1, min(2 * steps_per_epoch, total_steps // 10))
    min_ratio = 0.01

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_history: List[float] = []
    val_history: List[float] = []
    lr_history: List[float] = []
    best_val, best_epoch, best_state, stale = float("inf"), 0, None, 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, X_train, device, batch_size, optimizer, scheduler,
                               latent_noise=latent_noise, latent_l2=latent_l2)
        val_loss = run_epoch(model, X_val, device, batch_size)
        lr = float(optimizer.param_groups[0]["lr"])
        train_history.append(train_loss)
        val_history.append(val_loss)
        lr_history.append(lr)

        improved = val_loss < best_val * (1.0 - 1e-3)
        if improved:
            best_val, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1

        elapsed = time.time() - t0
        eta = elapsed / epoch * (epochs - epoch)
        print(f"Epoch {epoch:4d}/{epochs} | Train MSE={train_loss:.4e} | Val MSE={val_loss:.4e} | "
              f"best={best_val:.4e}@{best_epoch} | LR={lr:.2e} | {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min",
              flush=True)
        if stale >= patience:
            print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}, val MSE={best_val:.4e}.", flush=True)
            break

    if best_state is None:
        raise RuntimeError("No valid CAE checkpoint was produced (validation loss never finite?).")
    model.load_state_dict(best_state)
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": model.config(),
        "grid_shape": model.grid_shape,
        "in_channels": model.in_channels,
        "latent_dim": model.latent_dim,
        "best_epoch": best_epoch,
        "best_val_mse": best_val,
        "train_history": train_history,
        "val_history": val_history,
        "learning_rate_history": lr_history,
        **extra_meta,
    }, checkpoint_path)
    np.savez(checkpoint_path.with_name("cae_training_history.npz"),
             train_loss=np.asarray(train_history), val_loss=np.asarray(val_history),
             learning_rate=np.asarray(lr_history), best_epoch=np.int64(best_epoch))
    return {"train_loss": train_history, "val_loss": val_history, "learning_rate": lr_history,
            "best_epoch": best_epoch, "best_val_mse": best_val}


def evaluate_runs(model: CylinderCAE, arrays: Dict[str, np.ndarray], keys: Sequence[str],
                  normalizer: CylinderNormalizer, device: torch.device,
                  output_dir: Path, batch_size: int) -> dict:
    """Full-resolution reconstruction metrics (and latent export) for held-out runs."""
    results = {}
    model.eval()
    mean_field = normalizer.mean_field.astype(np.float64)
    for key in keys:
        data = arrays[key]
        nt = int(data.shape[0])
        recon_path = output_dir / f"{key}_CAE_reconstruction.npy"
        latent_path = output_dir / f"{key}_CAE_latent.npy"
        recon_map = np.lib.format.open_memmap(recon_path, mode="w+", dtype=np.float32,
                                              shape=(nt, EXPECTED_NY, EXPECTED_NX, 2))
        latent_map = np.lib.format.open_memmap(latent_path, mode="w+", dtype=np.float32,
                                               shape=(nt, model.latent_dim))
        error_sq = np.zeros(2)
        original_sq = np.zeros(2)
        fluctuation_sq = np.zeros(2)
        with torch.no_grad():
            for start in range(0, nt, batch_size):
                stop = min(start + batch_size, nt)
                physical = np.asarray(data[start:stop], dtype=np.float32)
                x = torch.from_numpy(np.ascontiguousarray(normalizer.transform(physical))).to(device)
                reconstructed_norm, latent = model(x)
                reconstructed = normalizer.inverse(reconstructed_norm.cpu().numpy())
                diff = physical.astype(np.float64) - reconstructed.astype(np.float64)
                error_sq += np.square(diff).sum(axis=(0, 2, 3))
                original_sq += np.square(physical.astype(np.float64)).sum(axis=(0, 2, 3))
                fluctuation_sq += np.square(physical.astype(np.float64) - mean_field[None]).sum(axis=(0, 2, 3))
                recon_map[start:stop] = reconstructed.transpose(0, 2, 3, 1)
                latent_map[start:stop] = latent.cpu().numpy().astype(np.float32)
        recon_map.flush()
        latent_map.flush()
        del recon_map, latent_map
        rel = np.sqrt(error_sq / np.maximum(original_sq, 1e-30))
        fluct_rel = np.sqrt(error_sq / np.maximum(fluctuation_sq, 1e-30))
        results[key] = {
            "n_snapshots": nt,
            "relative_l2_physical": {CHANNEL_NAMES[i]: float(rel[i]) for i in range(2)},
            "relative_l2_fluctuation": {CHANNEL_NAMES[i]: float(fluct_rel[i]) for i in range(2)},
            "reconstruction_file": str(recon_path),
            "latent_file": str(latent_path),
        }
        print(f"Eval {key}: rel-L2 Vx={rel[0]:.4e}, Vy={rel[1]:.4e} | fluctuation rel-L2 "
              f"Vx={fluct_rel[0]:.4e}, Vy={fluct_rel[1]:.4e}", flush=True)
    return results


# ----------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a CAE on oscillating-cylinder multisine Vx/Vy fields.")
    p.add_argument("--mat-file", type=Path, required=True,
                   help="Path to oscillating_cylinder_benchmark_dataset_v4.mat")
    p.add_argument("--output-dir", type=Path, default=Path("cae_cylinder_fast_output"))
    p.add_argument("--test-keys", nargs="+", default=list(DEFAULT_TEST_KEYS), choices=list(MULTISINE_KEYS),
                   help="Complete runs held out from everything (normaliser, training, validation).")
    p.add_argument("--val-keys", nargs="+", default=list(DEFAULT_VAL_KEYS), choices=list(MULTISINE_KEYS),
                   help="Complete runs used only for early stopping / model selection.")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--frame-stride", type=int, default=DEFAULT_FRAME_STRIDE,
                   help="Use every Nth snapshot of the training runs (1 = all frames).")
    p.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    p.add_argument("--channels", type=int, nargs=4, default=list(CHANNELS), metavar=("C1", "C2", "C3", "C4"))
    p.add_argument("--refine-from", type=int, default=REFINE_FROM,
                   help="Encoder stages with index >= this get a residual 3x3 conv (0..4; 4 = none).")
    p.add_argument("--latent-noise", type=float, default=0.05,
                   help="Relative std of Gaussian noise added to the latent on half of each batch.")
    p.add_argument("--latent-l2", type=float, default=1e-4)
    p.add_argument("--num-threads", type=int, default=None)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--rebuild-cache", action="store_true",
                   help="Re-read the MATLAB file and rebuild the processed per-run .npy files.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.epochs, args.batch_size, args.frame_stride, args.latent_dim, args.patience) < 1:
        raise ValueError("epochs, batch-size, frame-stride, latent-dim and patience must be positive.")
    test_keys, val_keys = list(args.test_keys), list(args.val_keys)
    for name, keys in (("test-keys", test_keys), ("val-keys", val_keys)):
        if len(set(keys)) != len(keys):
            raise ValueError(f"{name} contains duplicates.")
    if set(test_keys) & set(val_keys):
        raise ValueError("test-keys and val-keys must be disjoint.")
    train_keys = [k for k in MULTISINE_KEYS if k not in test_keys and k not in val_keys]
    if not train_keys:
        raise ValueError("At least one experiment must remain for training.")

    set_seed(args.seed)
    configure_torch_threads(args.num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = args.output_dir / (
        f"processed_stride{args.frame_stride}_test_{'_'.join(test_keys)}_val_{'_'.join(val_keys)}")
    all_keys = list(MULTISINE_KEYS)

    print("\nEXPERIMENT SPLIT", flush=True)
    print(f"  Train ({len(train_keys)}): {train_keys}", flush=True)
    print(f"  Val   ({len(val_keys)}): {val_keys}", flush=True)
    print(f"  Test  ({len(test_keys)}): {test_keys}", flush=True)
    print(f"\nDevice: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    cache_paths = {key: processed_dir / f"{key}_VxVy.npy" for key in all_keys}
    if args.rebuild_cache or not all(p.exists() for p in cache_paths.values()):
        cache_paths = preprocess_multisines(
            args.mat_file, processed_dir, all_keys, frame_stride=args.frame_stride,
            full_resolution_keys=test_keys + val_keys,
        )
    else:
        print(f"Using existing preprocessed arrays in {processed_dir}", flush=True)

    arrays = {key: np.load(cache_paths[key], mmap_mode="r") for key in all_keys}
    for key, array in arrays.items():
        if array.ndim != 4 or tuple(array.shape[1:]) != (2, EXPECTED_NY, EXPECTED_NX):
            raise ValueError(f"Unexpected processed array shape for {key}: {array.shape}.")
        print(f"  {key}: {array.shape[0]} frames", flush=True)

    normalizer = CylinderNormalizer().fit(arrays, train_keys)
    normalizer_path = args.output_dir / "cae_normalizer.npz"
    normalizer.save(normalizer_path)
    print(f"\nTrain-fitted fluctuation stds (Vx, Vy): {normalizer.std.tolist()}", flush=True)

    # Training runs were strided while reading, so stride=1 here; validation runs are full
    # resolution and are strided for speed only.
    X_train = load_normalized_frames(arrays, train_keys, 1, normalizer)
    X_val = load_normalized_frames(arrays, val_keys, max(1, args.frame_stride), normalizer)
    print(f"CAE optimisation frames: {X_train.shape[0]} ({X_train.numel() * 4 / 1e9:.2f} GB in RAM)", flush=True)
    print(f"CAE validation frames  : {X_val.shape[0]}", flush=True)

    model = CylinderCAE(args.latent_dim, tuple(args.channels), args.refine_from).to(device)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    with torch.no_grad():
        probe = torch.zeros(2, 2, EXPECTED_NY, EXPECTED_NX, device=device)
        rec, lat = model(probe)
        assert tuple(rec.shape) == (2, 2, EXPECTED_NY, EXPECTED_NX)
        assert tuple(lat.shape) == (2, args.latent_dim)
    print(f"\nMODEL: {model.config()} | trainable parameters: {n_parameters:,}", flush=True)

    checkpoint_path = args.output_dir / f"cylinder_CAE_fast_latent{args.latent_dim}_best.pth"
    meta = {"train_keys": train_keys, "val_keys": val_keys, "test_keys": test_keys,
            "frame_stride": args.frame_stride}
    history = train_cae(
        model, X_train, X_val, device, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay, patience=args.patience,
        latent_noise=args.latent_noise, latent_l2=args.latent_l2,
        checkpoint_path=checkpoint_path, extra_meta=meta,
    )

    eval_results = evaluate_runs(model, arrays, test_keys + val_keys, normalizer, device,
                                 args.output_dir, 128)
    summary = {
        "dataset": str(args.mat_file),
        "dataset_class": "multisines",
        "grid_shape_yx": [EXPECTED_NY, EXPECTED_NX],
        "channels": list(CHANNEL_NAMES),
        "latent_dim": args.latent_dim,
        "model_config": model.config(),
        "normalization": "train-run spatial mean field removed; train-only global fluctuation std per component",
        "train_keys": train_keys,
        "val_keys": val_keys,
        "test_keys": test_keys,
        "frame_stride": args.frame_stride,
        "processed_dir": str(processed_dir.resolve()),
        "n_optimisation_snapshots": int(X_train.shape[0]),
        "n_validation_snapshots": int(X_val.shape[0]),
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "epochs_completed": len(history["train_loss"]),
        "best_epoch": history["best_epoch"],
        "best_validation_mse": history["best_val_mse"],
        "latent_noise": args.latent_noise,
        "latent_l2": args.latent_l2,
        "n_parameters": n_parameters,
        "device": str(device),
        "reconstruction_metrics_full_resolution": eval_results,
        "checkpoint": str(checkpoint_path.resolve()),
        "normalizer": str(normalizer_path.resolve()),
    }
    summary_path = args.output_dir / "cae_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved checkpoint : {checkpoint_path}", flush=True)
    print(f"Saved normalizer : {normalizer_path}", flush=True)
    print(f"Saved summary    : {summary_path}", flush=True)
    print("\nNext: python extract_cylinder_latents.py --mat-file <file.mat> "
          f"--cae-dir {args.output_dir}", flush=True)

    del model, X_train, X_val, arrays
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
