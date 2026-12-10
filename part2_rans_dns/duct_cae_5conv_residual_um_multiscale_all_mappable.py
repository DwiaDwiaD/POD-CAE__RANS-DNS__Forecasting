#!/usr/bin/env python3
"""Five-convolution-per-path supervised CAE for square-duct RANS -> DNS mapping.

This is an adaptation of the user's uploaded CAE implementation to the paired
square-duct dataset. It is NOT a self-reconstruction model: 17 RANS channels
are mapped to 9 DNS statistics channels on a 96 x 96 cross-sectional grid.

Architecture:
  Encoder: 5 Conv2d layers (17 -> 8 -> 16 -> 32 -> 48 -> 64)
           Four 2x average-pooling operations: 96 -> 48 -> 24 -> 12 -> 6.
           Dense bottleneck: 64*6*6 -> latent_dim.
  Decoder: Dense projection latent_dim -> 64*6*6, four nearest-neighbour
           upsampling operations and 5 Conv2d layers (the fifth is the final
           linear 9-channel output convolution).

Training protocol:
  * Official held-out test cases are never used for fitting, validation,
    normalization, symmetry checks, or model selection.
  * Two of the 13 official training cases are used as a case-level validation
    set for epoch/model selection.
  * The selected epoch/LR schedule is replayed in a fresh final fit using all
    13 official training cases, then the 3 test cases are evaluated once.
  * Per-channel z-score normalization is fitted only on the applicable training
    cases. Input and target channels are normalized separately.
  * Optional exact square-duct reflection augmentation uses only y- and
    z-reflections (D2 symmetry), not 90-degree rotations. This distinction is
    intentional because phi_t = <v'v'>/k is tied to the y/wall-normal component.
    Augmentation is enabled only if the raw fields pass a symmetry check.

Expected source data files are the original Kaggle dataset folders:
  <ROOT>/kepsilonphitf/kepsilonphitf_DUCT_XXXX_FIELD.npy
  <ROOT>/labels/DUCT_XXXX_FIELD.npy

The script deliberately loads the original physical-unit arrays rather than
using the previously prepared NPZ, because its normalization was fitted across
all 13 official training cases. We need a new fit excluding validation cases
for sound model selection.
"""

from __future__ import annotations

import copy
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# USER CONFIGURATION
# =============================================================================

ROOT = Path(os.environ.get("DUCT_DATASET_ROOT", ".")).expanduser().resolve()
MODEL_NAME = "kepsilonphitf"

ALL_CASES = [
    "DUCT_1100", "DUCT_1150", "DUCT_1250", "DUCT_1300",
    "DUCT_1350", "DUCT_1400", "DUCT_1500", "DUCT_1600",
    "DUCT_1800", "DUCT_2000", "DUCT_2205", "DUCT_2400",
    "DUCT_2600", "DUCT_2900", "DUCT_3200", "DUCT_3500",
]

# Three cases reserved for the final, one-time test.
TEST_CASES = ["DUCT_1150", "DUCT_2205", "DUCT_3500"]

# Two of the remaining 13 cases are reserved for case-level validation.
# These are not included in gradient updates during model selection.
VALIDATION_CASES = ["DUCT_1500", "DUCT_2900"]

# Input channel order must match the prepared dataset's metadata.
INPUT_NAMES = [
    "Ux", "Uy", "Uz",
    "k", "epsilon", "phit", "f",
    "Cy", "Cz", "wallDistance",
    "dUx_dy", "dUx_dz",
    "dUy_dy", "dUy_dz",
    "dUz_dy", "dUz_dz",
    "Re_b",
]

OUTPUT_NAMES = [
    "um", "vm", "wm",
    "uu", "uv", "uw",
    "vv", "vw", "ww",
]

# Only fields with a physically matching RANS quantity are included here.
# Mean velocities map directly: DNS (um, vm, wm) <- RANS (Ux, Uy, Uz).
# For this k-epsilon-phi_t-f model, phit = <v'v'>/k, hence vv = k*phit.
# The other five Reynolds-stress components have no direct RANS component
# fields in this dataset's listed feature files. In particular, R is the
# mean rotation-rate tensor, NOT the Reynolds-stress tensor.
RANS_BASELINE_DEFINITIONS = {
    "um": "Ux",
    "vm": "Uy",
    "wm": "Uz",
    "vv": "k * phit",
}

# Architecture: five Conv2d operations on the encoder path and five on the
# decoder path (including the final linear output convolution).
ENCODER_CHANNELS = (8, 16, 32, 48, 64)
LATENT_DIM = 64
KERNEL_SIZE = 3
EXPECTED_GRID = (96, 96)

# Training settings. These are reasonable initial settings, not tuned results.
SEED = 42
MAX_EPOCHS = 600
BATCH_SIZE = 4
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4
SCHEDULER_PATIENCE = 15
EARLY_STOPPING_PATIENCE = 55
MIN_DELTA = 1.0e-5
MIN_LR = 1.0e-6
GRADIENT_CLIP = 1.0
NUM_THREADS = int(os.environ.get("TORCH_NUM_THREADS", "8"))

# Reflection augmentation is switched on only after checking all official
# training cases (13 cases; the 3 final test cases are not inspected here).
TRY_REFLECTION_AUGMENTATION = True
SYMMETRY_RELATIVE_RMS_TOL = 0.03

# This variant writes to its own directory; it will not overwrite the baseline run.
OUTPUT_DIR = ROOT / "duct_cae_5conv_residual_um_multiscale_all_mappable_run"
EXPERIMENT_NAME = "square_duct_RANS_to_DNS_supervised_CAE_residual_um_multiscale_all_mappable"
RESIDUAL_OUTPUT_NAMES = ("um",)



# =============================================================================
# REPRODUCIBILITY / DEVICE
# =============================================================================


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch() -> torch.device:
    torch.set_num_threads(max(1, NUM_THREADS))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch may have initialized inter-op workers already.
        pass
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# RAW DATA LOADING AND SPATIAL RECONSTRUCTION
# =============================================================================


def _load_rans(case: str, field: str) -> np.ndarray:
    file_path = ROOT / MODEL_NAME / f"{MODEL_NAME}_{case}_{field}.npy"
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing RANS field: {file_path}")
    return np.load(file_path, allow_pickle=False)


def _load_dns(case: str, field: str) -> np.ndarray:
    file_path = ROOT / "labels" / f"{case}_{field}.npy"
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing DNS target: {file_path}")
    return np.load(file_path, allow_pickle=False)


def load_raw_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return raw X, raw Y, sorted y-grid, sorted z-grid.

    X, Y have channel-first shape (cases, channels, y, z).
    The exact point ordering is verified against the first case before mapping.
    """
    if not ROOT.is_dir():
        raise FileNotFoundError(
            f"Dataset root does not exist: {ROOT}\n"
            "Set DUCT_DATASET_ROOT or edit ROOT at the top of this script."
        )

    ref_case = ALL_CASES[0]
    cy_ref = np.asarray(_load_rans(ref_case, "Cy")).reshape(-1)
    cz_ref = np.asarray(_load_rans(ref_case, "Cz")).reshape(-1)

    y_grid = np.unique(cy_ref)
    z_grid = np.unique(cz_ref)
    ny, nz = len(y_grid), len(z_grid)
    n_cells = cy_ref.size

    if (ny, nz) != EXPECTED_GRID or n_cells != ny * nz:
        raise ValueError(
            f"Expected a complete {EXPECTED_GRID[0]}x{EXPECTED_GRID[1]} grid; "
            f"got {ny}x{nz} from {n_cells} points."
        )

    iy = np.searchsorted(y_grid, cy_ref)
    iz = np.searchsorted(z_grid, cz_ref)
    linear = iy * nz + iz
    if np.unique(linear).size != n_cells:
        raise ValueError("Reference coordinates do not form a unique Cartesian grid.")

    # The physical grid should be symmetric about y=0 and z=0 for the optional
    # reflection augmentation. We still permit training without augmentation
    # if this check fails.
    y_symmetric = np.allclose(y_grid, -y_grid[::-1], rtol=0.0, atol=1e-8)
    z_symmetric = np.allclose(z_grid, -z_grid[::-1], rtol=0.0, atol=1e-8)

    def to_grid(values: np.ndarray, label: str) -> np.ndarray:
        values = np.asarray(values)
        if values.ndim != 1 or values.size != n_cells:
            raise ValueError(
                f"{label}: expected a scalar array with {n_cells} entries; "
                f"received shape {values.shape}."
            )
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values found in {label}.")
        grid = np.empty((ny, nz), dtype=np.float32)
        grid[iy, iz] = values.astype(np.float32, copy=False)
        return grid

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []

    print("\nLOADING RAW PAIRED RANS-DNS FIELDS", flush=True)
    print(f"Dataset root : {ROOT}", flush=True)
    print(f"RANS model   : {MODEL_NAME}", flush=True)
    print(f"Grid         : {ny} x {nz}", flush=True)

    for case in ALL_CASES:
        cy = np.asarray(_load_rans(case, "Cy")).reshape(-1)
        cz = np.asarray(_load_rans(case, "Cz")).reshape(-1)
        if not np.array_equal(cy, cy_ref) or not np.array_equal(cz, cz_ref):
            raise ValueError(
                f"Coordinate order differs for {case}; refusing to pair fields by index."
            )

        x_fields: list[np.ndarray] = []
        for field in [
            "Ux", "Uy", "Uz", "k", "epsilon", "phit", "f",
            "Cy", "Cz", "wallDistance",
        ]:
            x_fields.append(to_grid(_load_rans(case, field), f"{case}:{field}"))

        # gradU[i, j] = d(U_i)/d(x_j). For a y-z duct cross-section, retain
        # both in-plane derivatives of all three mean-velocity components.
        grad_u = _load_rans(case, "gradU")
        if grad_u.shape != (n_cells, 3, 3):
            raise ValueError(
                f"{case}: expected gradU shape {(n_cells, 3, 3)}, "
                f"received {grad_u.shape}."
            )
        gradient_channels = [
            (0, 1, "dUx_dy"), (0, 2, "dUx_dz"),
            (1, 1, "dUy_dy"), (1, 2, "dUy_dz"),
            (2, 1, "dUz_dy"), (2, 2, "dUz_dz"),
        ]
        for velocity_component, coordinate_component, channel_name in gradient_channels:
            x_fields.append(
                to_grid(
                    grad_u[:, velocity_component, coordinate_component],
                    f"{case}:{channel_name}",
                )
            )

        re_b = float(case.split("_")[1])
        x_fields.append(np.full((ny, nz), re_b, dtype=np.float32))

        y_fields = [
            to_grid(_load_dns(case, field), f"{case}:DNS:{field}")
            for field in OUTPUT_NAMES
        ]

        x_case = np.stack(x_fields, axis=0)
        y_case = np.stack(y_fields, axis=0)

        if x_case.shape != (len(INPUT_NAMES), ny, nz):
            raise RuntimeError(f"Unexpected X shape for {case}: {x_case.shape}")
        if y_case.shape != (len(OUTPUT_NAMES), ny, nz):
            raise RuntimeError(f"Unexpected Y shape for {case}: {y_case.shape}")

        all_x.append(x_case)
        all_y.append(y_case)
        print(
            f"  {case}: X={tuple(x_case.shape)}, Y={tuple(y_case.shape)}",
            flush=True,
        )

    X = np.stack(all_x, axis=0).astype(np.float32, copy=False)
    Y = np.stack(all_y, axis=0).astype(np.float32, copy=False)

    if X.shape != (16, len(INPUT_NAMES), ny, nz):
        raise RuntimeError(f"Unexpected complete input shape: {X.shape}")
    if Y.shape != (16, 9, ny, nz):
        raise RuntimeError(f"Unexpected complete target shape: {Y.shape}")
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Non-finite values detected in the assembled dataset.")

    print(f"\nRaw X shape: {X.shape}", flush=True)
    print(f"Raw Y shape: {Y.shape}", flush=True)
    print(f"Symmetric y grid: {y_symmetric}; symmetric z grid: {z_symmetric}", flush=True)

    # Return symmetry flags via attributes on arrays is not possible; they are
    # cheap to recompute from y_grid/z_grid in main().
    return X, Y, y_grid.astype(np.float32), z_grid.astype(np.float32)


# =============================================================================
# TRAIN-ONLY PER-CHANNEL NORMALIZATION
# =============================================================================


class ChannelNormalizer:
    """Independent per-channel standardization for X and Y."""

    def __init__(self) -> None:
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_mean: np.ndarray | None = None
        self.y_std: np.ndarray | None = None

    @staticmethod
    def _stats(data: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        subset = data[indices].astype(np.float64, copy=False)
        if not np.isfinite(subset).all():
            raise ValueError("Training subset contains NaN or Inf.")
        mean = subset.mean(axis=(0, 2, 3), dtype=np.float64)
        std = subset.std(axis=(0, 2, 3), dtype=np.float64)
        # A near-constant channel is still retained, but it must not divide by 0.
        std = np.maximum(std, 1.0e-8)
        return mean.astype(np.float32), std.astype(np.float32)

    def fit(self, X: np.ndarray, Y: np.ndarray, indices: np.ndarray) -> "ChannelNormalizer":
        self.x_mean, self.x_std = self._stats(X, indices)
        self.y_mean, self.y_std = self._stats(Y, indices)
        return self

    def transform_x(self, X: np.ndarray) -> np.ndarray:
        self._check()
        return ((X - self.x_mean[None, :, None, None]) /
                self.x_std[None, :, None, None]).astype(np.float32, copy=False)

    def transform_y(self, Y: np.ndarray) -> np.ndarray:
        self._check()
        return ((Y - self.y_mean[None, :, None, None]) /
                self.y_std[None, :, None, None]).astype(np.float32, copy=False)

    def inverse_y(self, Y_normalized: np.ndarray) -> np.ndarray:
        self._check()
        return (Y_normalized * self.y_std[None, :, None, None] +
                self.y_mean[None, :, None, None]).astype(np.float32, copy=False)

    def _check(self) -> None:
        if any(v is None for v in (self.x_mean, self.x_std, self.y_mean, self.y_std)):
            raise RuntimeError("Normalizer has not been fitted.")

    def save(self, path: Path) -> None:
        self._check()
        np.savez_compressed(
            path,
            x_mean=self.x_mean,
            x_std=self.x_std,
            y_mean=self.y_mean,
            y_std=self.y_std,
            input_names=np.asarray(INPUT_NAMES),
            output_names=np.asarray(OUTPUT_NAMES),
        )


# =============================================================================
# D2 REFLECTION SYMMETRY: y- and z-reflections only
# =============================================================================

# Input-channel parity under y -> -y and z -> -z. Velocity components
# and their derivatives transform as vector/tensor components.
X_SIGN_Y = np.asarray(
    [1, -1, 1, 1, 1, 1, 1, -1, 1, 1, -1, 1, 1, -1, -1, 1, 1],
    dtype=np.float32,
)
X_SIGN_Z = np.asarray(
    [1, 1, -1, 1, 1, 1, 1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1],
    dtype=np.float32,
)

# Output channel parity. Reynolds stresses transform as a rank-2 tensor.
Y_SIGN_Y = np.asarray([1, -1, 1, 1, -1, 1, 1, -1, 1], dtype=np.float32)
Y_SIGN_Z = np.asarray([1, 1, -1, 1, 1, -1, 1, -1, 1], dtype=np.float32)


def _reflection_error(data: np.ndarray, spatial_axis: int, signs: np.ndarray) -> float:
    """RMS parity mismatch divided by channel RMS; data shape (C,H,W)."""
    mirrored = np.flip(data, axis=spatial_axis) * signs[:, None, None]
    diff_rms = np.sqrt(np.mean(np.square(data - mirrored), axis=(1, 2)))
    data_rms = np.sqrt(np.mean(np.square(data), axis=(1, 2)))
    ratios = diff_rms / np.maximum(data_rms, 1.0e-10)
    return float(np.max(ratios))


def check_reflection_symmetry(
    X: np.ndarray,
    Y: np.ndarray,
    official_train_indices: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
) -> tuple[bool, dict[str, float]]:
    """Check both reflections on official training cases only."""
    y_symmetric = np.allclose(y_grid, -y_grid[::-1], rtol=0.0, atol=1.0e-6)
    z_symmetric = np.allclose(z_grid, -z_grid[::-1], rtol=0.0, atol=1.0e-6)
    errors = {"y_reflection_max_relative_rms": 0.0,
              "z_reflection_max_relative_rms": 0.0}
    if not (y_symmetric and z_symmetric):
        return False, {"coordinate_grid_symmetric": 0.0}

    max_y = 0.0
    max_z = 0.0
    for idx in official_train_indices:
        max_y = max(max_y, _reflection_error(X[idx], -2, X_SIGN_Y))
        max_y = max(max_y, _reflection_error(Y[idx], -2, Y_SIGN_Y))
        max_z = max(max_z, _reflection_error(X[idx], -1, X_SIGN_Z))
        max_z = max(max_z, _reflection_error(Y[idx], -1, Y_SIGN_Z))

    errors["y_reflection_max_relative_rms"] = max_y
    errors["z_reflection_max_relative_rms"] = max_z
    enabled = max(max_y, max_z) <= SYMMETRY_RELATIVE_RMS_TOL
    return enabled, errors


def apply_reflections(
    x: np.ndarray,
    y: np.ndarray,
    reflect_y: bool,
    reflect_z: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a physically parity-correct y/z reflection to one CHW pair."""
    x_out = x
    y_out = y
    if reflect_y:
        x_out = np.flip(x_out, axis=1) * X_SIGN_Y[:, None, None]
        y_out = np.flip(y_out, axis=1) * Y_SIGN_Y[:, None, None]
    if reflect_z:
        x_out = np.flip(x_out, axis=2) * X_SIGN_Z[:, None, None]
        y_out = np.flip(y_out, axis=2) * Y_SIGN_Z[:, None, None]
    return np.ascontiguousarray(x_out), np.ascontiguousarray(y_out)


class PairedFieldDataset(Dataset):
    """Paired full-field samples with optional D2 reflection augmentation."""

    def __init__(
        self,
        X_raw: np.ndarray,
        Y_raw: np.ndarray,
        indices: np.ndarray,
        normalizer: ChannelNormalizer,
        augment_reflections: bool = False,
    ) -> None:
        self.X_raw = X_raw
        self.Y_raw = Y_raw
        self.indices = np.asarray(indices, dtype=np.int64)
        self.normalizer = normalizer
        self.augment_reflections = bool(augment_reflections)
        self.transforms = (
            [(False, False), (True, False), (False, True), (True, True)]
            if self.augment_reflections else [(False, False)]
        )

    def __len__(self) -> int:
        return len(self.indices) * len(self.transforms)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        case_slot = item // len(self.transforms)
        transform_slot = item % len(self.transforms)
        source_index = int(self.indices[case_slot])
        reflect_y, reflect_z = self.transforms[transform_slot]

        x = self.X_raw[source_index]
        y = self.Y_raw[source_index]
        if reflect_y or reflect_z:
            x, y = apply_reflections(x, y, reflect_y, reflect_z)

        x_norm = (x - self.normalizer.x_mean[:, None, None]) / self.normalizer.x_std[:, None, None]
        y_norm = (y - self.normalizer.y_mean[:, None, None]) / self.normalizer.y_std[:, None, None]

        # Residual learning is performed in normalized DNS-um units. Recover
        # physical RANS Ux from the input, then normalize it using DNS um stats.
        ux_index = INPUT_NAMES.index("Ux")
        um_index = OUTPUT_NAMES.index("um")
        rans_um_physical = x[ux_index]
        rans_um_norm = (
            rans_um_physical - self.normalizer.y_mean[um_index]
        ) / self.normalizer.y_std[um_index]
        rans_um_norm = rans_um_norm[None, ...]

        x_norm = np.ascontiguousarray(x_norm, dtype=np.float32)
        y_norm = np.ascontiguousarray(y_norm, dtype=np.float32)
        rans_um_norm = np.ascontiguousarray(rans_um_norm, dtype=np.float32)

        if (not np.isfinite(x_norm).all() or not np.isfinite(y_norm).all()
                or not np.isfinite(rans_um_norm).all()):
            raise ValueError("A normalized input/target/baseline sample contains NaN or Inf.")

        return (
            torch.from_numpy(x_norm),
            torch.from_numpy(y_norm),
            torch.from_numpy(rans_um_norm),
        )


# =============================================================================
# FIVE-CONVOLUTION ENCODER / FIVE-CONVOLUTION DECODER
# =============================================================================


class ConvELU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=1,
                padding=kernel_size // 2,
                padding_mode="zeros",
                bias=True,
            ),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SupervisedConvAutoencoder(nn.Module):
    """17-channel RANS encoder -> 9-channel DNS decoder for 96x96 fields."""

    ENCODER_CONV_COUNT = 5
    DECODER_CONV_COUNT = 5  # includes final linear output_conv

    def __init__(
        self,
        grid_shape: tuple[int, int] = EXPECTED_GRID,
        in_channels: int = len(INPUT_NAMES),
        out_channels: int = len(OUTPUT_NAMES),
        latent_dim: int = LATENT_DIM,
    ) -> None:
        super().__init__()
        if tuple(grid_shape) != EXPECTED_GRID:
            raise ValueError(f"This model expects {EXPECTED_GRID}; got {grid_shape}.")
        if in_channels != len(INPUT_NAMES) or out_channels != len(OUTPUT_NAMES):
            raise ValueError(
                f"Expected {len(INPUT_NAMES)} inputs and {len(OUTPUT_NAMES)} outputs; "
                f"got {in_channels} and {out_channels}."
            )
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")

        c1, c2, c3, c4, c5 = ENCODER_CHANNELS
        self.grid_shape = tuple(grid_shape)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.latent_dim = int(latent_dim)
        self.encoder_channels = ENCODER_CHANNELS
        self.feature_shape = (c5, 6, 6)
        self.flattened_size = int(np.prod(self.feature_shape))

        # Five encoder convolutions; the first preserves full 96x96 resolution.
        self.enc1 = ConvELU(in_channels, c1)  # 8 x 96 x 96
        self.enc2 = ConvELU(c1, c2)           # 16 x 96 x 96, then pool -> 48 x 48
        self.enc3 = ConvELU(c2, c3)           # 32 x 24 x 24 after pool
        self.enc4 = ConvELU(c3, c4)           # 48 x 12 x 12 after pool
        self.enc5 = ConvELU(c4, c5)           # 64 x 6 x 6 after pool

        self.encoder_fc = nn.Sequential(
            nn.Linear(self.flattened_size, self.latent_dim),
            nn.ELU(),
        )
        self.decoder_fc = nn.Sequential(
            nn.Linear(self.latent_dim, self.flattened_size),
            nn.ELU(),
        )

        # Four hidden decoder convolutions plus one final linear 9-channel conv.
        self.dec4 = ConvELU(c5, c4)  # 48 x 12 x 12
        self.dec3 = ConvELU(c4, c3)  # 32 x 24 x 24
        self.dec2 = ConvELU(c3, c2)  # 16 x 48 x 48
        self.dec1 = ConvELU(c2, c1)  # 8 x 96 x 96
        self.output_conv = nn.Conv2d(
            c1, out_channels, kernel_size=3, stride=1, padding=1, bias=True
        )  # linear output: 9 x 96 x 96

        self.apply(self._initialize_weights)

        # Start the residual um head at exactly zero correction. Before any
        # optimization, the um prediction is therefore precisely the RANS Ux
        # baseline; training learns only the required correction.
        with torch.no_grad():
            self.output_conv.weight[0].zero_()
            if self.output_conv.bias is not None:
                self.output_conv.bias[0].zero_()

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enc1(x)
        x = F.avg_pool2d(self.enc2(x), kernel_size=2, stride=2)  # 48 x 48
        x = F.avg_pool2d(self.enc3(x), kernel_size=2, stride=2)  # 24 x 24
        x = F.avg_pool2d(self.enc4(x), kernel_size=2, stride=2)  # 12 x 12
        x = F.avg_pool2d(self.enc5(x), kernel_size=2, stride=2)  # 6 x 6
        if tuple(x.shape[1:]) != self.feature_shape:
            raise RuntimeError(
                f"Encoder produced {tuple(x.shape[1:])}; expected {self.feature_shape}."
            )
        return self.encoder_fc(torch.flatten(x, start_dim=1))

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        x = self.decoder_fc(latent).view(latent.shape[0], *self.feature_shape)
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.dec4(x)  # 48 x 12 x 12
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.dec3(x)  # 32 x 24 x 24
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.dec2(x)  # 16 x 48 x 48
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.dec1(x)  # 8 x 96 x 96
        return self.output_conv(x)  # linear 9 x 96 x 96

    def forward(
        self,
        x: torch.Tensor,
        rans_um_baseline_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized DNS prediction with an explicit RANS um skip.

        Decoder channel 0 represents (DNS um - RANS Ux), expressed in the
        normalized units of DNS um. Channels 1:9 remain direct normalized DNS
        predictions. The baseline is supplied in normalized DNS-um units.
        """
        latent = self.encode(x)
        raw_output = self.decode(latent)
        if rans_um_baseline_norm.ndim == 3:
            rans_um_baseline_norm = rans_um_baseline_norm.unsqueeze(1)
        if rans_um_baseline_norm.shape != raw_output[:, 0:1].shape:
            raise ValueError(
                "RANS um baseline shape mismatch: "
                f"{tuple(rans_um_baseline_norm.shape)} vs {tuple(raw_output[:, 0:1].shape)}"
            )
        prediction = raw_output.clone()
        prediction[:, 0:1] = prediction[:, 0:1] + rans_um_baseline_norm
        return prediction, latent


# =============================================================================
# OBJECTIVE: FIELD MSE + UM MULTISCALE / GRADIENT MATCHING
# =============================================================================

# Initial experimental weights, not tuned values. Only um receives the extra
# spatial terms; the other eight outputs retain the baseline normalized MSE.
MULTISCALE_SIGMAS_CELLS = (1.0, 2.0, 4.0)
MULTISCALE_LOSS_WEIGHT = 0.50
UM_GRADIENT_LOSS_WEIGHT = 0.10


def _gaussian_blur_single_channel(field: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable-independent 2D Gaussian blur for Bx1xHxW tensors.

    Replicate padding avoids introducing artificial zero-valued boundaries.
    Sigma is specified in grid cells.
    """
    if field.ndim != 4 or field.shape[1] != 1:
        raise ValueError(f"Expected Bx1xHxW field; received {tuple(field.shape)}")
    if sigma <= 0:
        return field
    radius = max(1, int(np.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=field.device, dtype=field.dtype)
    kernel_1d = torch.exp(-0.5 * (coords / float(sigma)).square())
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d).view(1, 1, 2 * radius + 1, 2 * radius + 1)
    padded = F.pad(field, (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(padded, kernel_2d)


def calculate_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Normalized full-field MSE plus um-only multiscale and gradient losses."""
    field_loss = F.mse_loss(prediction, target)

    pred_um = prediction[:, 0:1]
    target_um = target[:, 0:1]
    lowpass_terms = [
        F.mse_loss(
            _gaussian_blur_single_channel(pred_um, sigma),
            _gaussian_blur_single_channel(target_um, sigma),
        )
        for sigma in MULTISCALE_SIGMAS_CELLS
    ]
    multiscale_loss = torch.stack(lowpass_terms).mean()

    # First differences in the two grid directions. These match the DNS
    # gradients; they do not merely penalize large gradients or smooth output.
    pred_dy = pred_um[:, :, 1:, :] - pred_um[:, :, :-1, :]
    target_dy = target_um[:, :, 1:, :] - target_um[:, :, :-1, :]
    pred_dz = pred_um[:, :, :, 1:] - pred_um[:, :, :, :-1]
    target_dz = target_um[:, :, :, 1:] - target_um[:, :, :, :-1]
    gradient_loss = 0.5 * (
        F.mse_loss(pred_dy, target_dy) + F.mse_loss(pred_dz, target_dz)
    )

    return (
        field_loss
        + MULTISCALE_LOSS_WEIGHT * multiscale_loss
        + UM_GRADIENT_LOSS_WEIGHT * gradient_loss
    )


# =============================================================================
# TRAINING / VALIDATION
# =============================================================================


def _run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0

    for x, y, rans_um_baseline_norm in loader:
        x = x.to(device, non_blocking=(device.type == "cuda"))
        y = y.to(device, non_blocking=(device.type == "cuda"))
        rans_um_baseline_norm = rans_um_baseline_norm.to(
            device, non_blocking=(device.type == "cuda")
        )
        optimizer.zero_grad(set_to_none=True)
        prediction, _ = model(x, rans_um_baseline_norm)
        loss = calculate_loss(prediction, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss encountered.")
        loss.backward()
        if GRADIENT_CLIP is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        optimizer.step()
        total_loss += float(loss.detach()) * x.shape[0]
        total_items += x.shape[0]

    if total_items == 0:
        raise RuntimeError("Training DataLoader yielded no batches.")
    return total_loss / total_items


@torch.no_grad()
def _run_validation(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_items = 0
    for x, y, rans_um_baseline_norm in loader:
        x = x.to(device, non_blocking=(device.type == "cuda"))
        y = y.to(device, non_blocking=(device.type == "cuda"))
        rans_um_baseline_norm = rans_um_baseline_norm.to(
            device, non_blocking=(device.type == "cuda")
        )
        prediction, _ = model(x, rans_um_baseline_norm)
        loss = calculate_loss(prediction, y)
        total_loss += float(loss) * x.shape[0]
        total_items += x.shape[0]
    if total_items == 0:
        raise RuntimeError("Validation DataLoader yielded no batches.")
    return total_loss / total_items


def make_loader(dataset: Dataset, shuffle: bool, batch_size: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator if shuffle else None,
        drop_last=False,
    )


def train_with_validation(
    X: np.ndarray,
    Y: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    use_augmentation: bool,
    device: torch.device,
    output_dir: Path,
) -> tuple[int, list[float], list[float], list[float], dict[str, torch.Tensor]]:
    """Select best epoch using held-out Reynolds-number cases."""
    normalizer = ChannelNormalizer().fit(X, Y, train_indices)
    train_ds = PairedFieldDataset(
        X, Y, train_indices, normalizer,
        augment_reflections=use_augmentation,
    )
    val_ds = PairedFieldDataset(
        X, Y, validation_indices, normalizer,
        augment_reflections=False,
    )
    train_loader = make_loader(train_ds, True, BATCH_SIZE, SEED)
    val_loader = make_loader(val_ds, False, 1, SEED)

    model = SupervisedConvAutoencoder().to(device)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\nMODEL SELECTION", flush=True)
    print(f"  Training cases   : {[ALL_CASES[i] for i in train_indices]}", flush=True)
    print(f"  Validation cases : {[ALL_CASES[i] for i in validation_indices]}", flush=True)
    print(f"  Augmentation     : {use_augmentation}", flush=True)
    print(f"  Train samples    : {len(train_ds)}", flush=True)
    print(f"  Validation cases: {len(val_ds)}", flush=True)
    print(f"  Device           : {device}", flush=True)
    print(f"  Parameters       : {n_parameters:,}", flush=True)
    print(f"  Encoder convs    : {model.ENCODER_CONV_COUNT}", flush=True)
    print(f"  Decoder convs    : {model.DECODER_CONV_COUNT}", flush=True)
    print(f"  Bottleneck       : {model.flattened_size} -> {model.latent_dim}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=SCHEDULER_PATIENCE,
        threshold=MIN_DELTA,
        threshold_mode="abs",
        min_lr=MIN_LR,
    )

    train_history: list[float] = []
    val_history: list[float] = []
    lr_history: list[float] = []
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    start_time = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        lr_this_epoch = float(optimizer.param_groups[0]["lr"])
        train_loss = _run_train_epoch(model, train_loader, optimizer, device)
        val_loss = _run_validation(model, val_loader, device)
        scheduler.step(val_loss)

        train_history.append(train_loss)
        val_history.append(val_loss)
        lr_history.append(lr_this_epoch)

        if val_loss < best_val - MIN_DELTA:
            best_val = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:4d}/{MAX_EPOCHS} | "
                f"Train={train_loss:.6e} | Val={val_loss:.6e} | "
                f"BestVal={best_val:.6e} (epoch {best_epoch}) | "
                f"LR={lr_this_epoch:.2e}",
                flush=True,
            )

        if no_improve >= EARLY_STOPPING_PATIENCE:
            print(
                f"Early stopping at epoch {epoch}; best validation epoch={best_epoch}, "
                f"best validation MSE={best_val:.6e}.",
                flush=True,
            )
            break

    if best_state is None:
        raise RuntimeError("Model selection did not produce a checkpoint.")

    history_path = output_dir / "model_selection_history.npz"
    np.savez_compressed(
        history_path,
        train_loss=np.asarray(train_history, dtype=np.float32),
        validation_loss=np.asarray(val_history, dtype=np.float32),
        learning_rate=np.asarray(lr_history, dtype=np.float64),
        best_epoch=np.int64(best_epoch),
        best_validation_loss=np.float64(best_val),
        train_cases=np.asarray([ALL_CASES[i] for i in train_indices]),
        validation_cases=np.asarray([ALL_CASES[i] for i in validation_indices]),
    )

    torch.save(
        {
            "model_state_dict": best_state,
            "grid_shape": EXPECTED_GRID,
            "input_names": INPUT_NAMES,
            "output_names": OUTPUT_NAMES,
            "prediction_mode": "residual_um",
            "residual_output_names": list(RESIDUAL_OUTPUT_NAMES),
            "residual_baseline": "RANS Ux transformed to normalized DNS um units",
            "latent_dim": LATENT_DIM,
            "encoder_channels": ENCODER_CHANNELS,
            "encoder_conv_count": 5,
            "decoder_conv_count": 5,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val,
        },
        output_dir / "model_selection_best.pth",
    )

    elapsed = time.time() - start_time
    print(
        f"Model selection complete in {elapsed / 60:.2f} min. "
        f"Best epoch={best_epoch}; best validation MSE={best_val:.6e}.",
        flush=True,
    )
    return best_epoch, train_history, val_history, lr_history, best_state


# =============================================================================
# FINAL REFIT USING ALL 13 OFFICIAL TRAINING CASES
# =============================================================================


def final_refit(
    X: np.ndarray,
    Y: np.ndarray,
    official_train_indices: np.ndarray,
    use_augmentation: bool,
    best_epoch: int,
    selected_lr_history: list[float],
    device: torch.device,
    output_dir: Path,
) -> tuple[SupervisedConvAutoencoder, ChannelNormalizer, list[float]]:
    """Refit on all 13 train cases for the selected number of epochs.

    The learning-rate history from the 11-train/2-validation model-selection
    stage is replayed, making epoch selection validation-driven while allowing
    the final model to use all 13 official training cases.
    """
    normalizer = ChannelNormalizer().fit(X, Y, official_train_indices)
    train_ds = PairedFieldDataset(
        X, Y, official_train_indices, normalizer,
        augment_reflections=use_augmentation,
    )
    train_loader = make_loader(train_ds, True, BATCH_SIZE, SEED + 1)

    model = SupervisedConvAutoencoder().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    final_train_history: list[float] = []
    print("\nFINAL REFIT", flush=True)
    print(f"  Cases       : {[ALL_CASES[i] for i in official_train_indices]}", flush=True)
    print(f"  Epochs      : {best_epoch}", flush=True)
    print(f"  Augmented samples: {len(train_ds)}", flush=True)

    start_time = time.time()
    for epoch in range(1, best_epoch + 1):
        lr = selected_lr_history[epoch - 1]
        for group in optimizer.param_groups:
            group["lr"] = lr
        train_loss = _run_train_epoch(model, train_loader, optimizer, device)
        final_train_history.append(train_loss)
        if epoch == 1 or epoch % 10 == 0 or epoch == best_epoch:
            print(
                f"Refit epoch {epoch:4d}/{best_epoch} | "
                f"Train={train_loss:.6e} | LR={lr:.2e}",
                flush=True,
            )

    elapsed = time.time() - start_time
    print(f"Final refit complete in {elapsed / 60:.2f} min.", flush=True)

    normalizer.save(output_dir / "final_normalization.npz")
    np.savez_compressed(
        output_dir / "final_refit_history.npz",
        train_loss=np.asarray(final_train_history, dtype=np.float32),
        learning_rate=np.asarray(selected_lr_history[:best_epoch], dtype=np.float64),
    )

    final_checkpoint = {
        "model_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },
        "grid_shape": EXPECTED_GRID,
        "in_channels": len(INPUT_NAMES),
        "out_channels": len(OUTPUT_NAMES),
        "input_names": INPUT_NAMES,
        "output_names": OUTPUT_NAMES,
        "prediction_mode": "residual_um",
        "residual_output_names": list(RESIDUAL_OUTPUT_NAMES),
        "residual_baseline_input_channel": "Ux",
        "residual_baseline_output_channel": "um",
        "residual_baseline": "physical DNS um = physical RANS Ux + predicted physical correction",
        "latent_dim": LATENT_DIM,
        "encoder_channels": ENCODER_CHANNELS,
        "encoder_conv_count": 5,
        "decoder_conv_count": 5,
        "feature_shape": model.feature_shape,
        "flattened_size": model.flattened_size,
        "best_epoch_from_validation": best_epoch,
        "rans_model": MODEL_NAME,
        "train_cases": [ALL_CASES[i] for i in official_train_indices],
        "normalization": {
            "x_mean": normalizer.x_mean,
            "x_std": normalizer.x_std,
            "y_mean": normalizer.y_mean,
            "y_std": normalizer.y_std,
        },
        "reflection_augmentation": use_augmentation,
    }
    torch.save(final_checkpoint, output_dir / "duct_rans_to_dns_cae_5conv_final.pth")
    return model, normalizer, final_train_history


# =============================================================================
# PHYSICAL-SPACE TEST EVALUATION
# =============================================================================


def calculate_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    prediction64 = np.asarray(prediction, dtype=np.float64)
    target64 = np.asarray(target, dtype=np.float64)
    error = prediction64 - target64
    rmse = float(np.sqrt(np.mean(np.square(error))))
    denominator = float(np.linalg.norm(target64))
    relative_l2 = float(np.linalg.norm(error) / denominator) if denominator > 0 else float("nan")
    target_std = float(np.std(target64))
    ss_tot = float(np.square(target64 - np.mean(target64)).sum())
    ss_res = float(np.square(error).sum())
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    if np.std(prediction64) > 0 and target_std > 0:
        correlation = float(np.corrcoef(prediction64.ravel(), target64.ravel())[0, 1])
    else:
        correlation = float("nan")
    return {
        "rmse": rmse,
        "relative_l2_percent": 100.0 * relative_l2,
        "bias": float(np.mean(error)),
        "r2": r2,
        "correlation": correlation,
    }


def build_rans_baselines(test_X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Build only physically matched RANS baselines for DNS output channels."""
    baseline_fields: dict[str, np.ndarray] = {}
    for output_name, definition in RANS_BASELINE_DEFINITIONS.items():
        if output_name not in OUTPUT_NAMES:
            raise ValueError(f"Unknown DNS output in RANS baseline: {output_name!r}")
        if definition in INPUT_NAMES:
            baseline_fields[output_name] = test_X[:, INPUT_NAMES.index(definition)]
        elif definition == "k * phit":
            baseline_fields[output_name] = (
                test_X[:, INPUT_NAMES.index("k")]
                * test_X[:, INPUT_NAMES.index("phit")]
            )
        else:
            raise ValueError(f"Unsupported RANS baseline definition: {definition!r}")
    names = list(RANS_BASELINE_DEFINITIONS)
    baselines = np.stack([baseline_fields[name] for name in names], axis=1)
    return baselines.astype(np.float32, copy=False), names


def derive_tke_from_stresses(fields: np.ndarray) -> np.ndarray:
    """Compute k = 1/2(uu + vv + ww) from channel-first nine-field arrays."""
    return 0.5 * (
        fields[:, OUTPUT_NAMES.index("uu")]
        + fields[:, OUTPUT_NAMES.index("vv")]
        + fields[:, OUTPUT_NAMES.index("ww")]
    )


@torch.no_grad()
def evaluate_test(
    model: nn.Module,
    X: np.ndarray,
    Y: np.ndarray,
    test_indices: np.ndarray,
    normalizer: ChannelNormalizer,
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    model.eval()
    test_X = X[test_indices]
    test_Y = Y[test_indices]
    x_norm = normalizer.transform_x(test_X)
    x_tensor = torch.from_numpy(np.ascontiguousarray(x_norm)).to(device)

    # The residual skip remains deliberately restricted to um -> RANS Ux.
    # vm/ wm are available as comparison baselines, but their RANS values are
    # known to be poor/near zero in this model and are not residualized here.
    ux_index = INPUT_NAMES.index("Ux")
    um_index = OUTPUT_NAMES.index("um")
    rans_um_physical = test_X[:, ux_index]
    rans_um_baseline_norm = (
        rans_um_physical - normalizer.y_mean[um_index]
    ) / normalizer.y_std[um_index]
    rans_um_baseline_norm = torch.from_numpy(
        np.ascontiguousarray(rans_um_baseline_norm[:, None], dtype=np.float32)
    ).to(device)
    prediction_norm, latents = model(x_tensor, rans_um_baseline_norm)
    pred_physical = normalizer.inverse_y(prediction_norm.cpu().numpy())

    rans_baselines, baseline_names = build_rans_baselines(test_X)
    test_cases = [ALL_CASES[i] for i in test_indices]
    result: dict[str, Any] = {
        "test_cases": test_cases,
        "per_case": {},
        "per_channel": {},
        "rans_baseline": {
            "definitions": dict(RANS_BASELINE_DEFINITIONS),
            "per_case": {},
            "per_channel": {},
        },
    }

    for case_slot, case in enumerate(test_cases):
        result["per_case"][case] = {}
        for channel, name in enumerate(OUTPUT_NAMES):
            result["per_case"][case][name] = calculate_metrics(
                pred_physical[case_slot, channel], test_Y[case_slot, channel]
            )
    for channel, name in enumerate(OUTPUT_NAMES):
        result["per_channel"][name] = calculate_metrics(
            pred_physical[:, channel], test_Y[:, channel]
        )

    for baseline_slot, output_name in enumerate(baseline_names):
        target_channel = OUTPUT_NAMES.index(output_name)
        result["rans_baseline"]["per_channel"][output_name] = calculate_metrics(
            rans_baselines[:, baseline_slot], test_Y[:, target_channel]
        )
        for case_slot, case in enumerate(test_cases):
            result["rans_baseline"]["per_case"].setdefault(case, {})[output_name] = (
                calculate_metrics(
                    rans_baselines[case_slot, baseline_slot],
                    test_Y[case_slot, target_channel],
                )
            )

    dns_tke = derive_tke_from_stresses(test_Y)
    cae_tke = derive_tke_from_stresses(pred_physical)
    rans_tke = test_X[:, INPUT_NAMES.index("k")]
    result["derived_tke"] = {
        "definition": "k = 0.5 * (uu + vv + ww)",
        "per_channel": {
            "CAE": calculate_metrics(cae_tke, dns_tke),
            "RANS": calculate_metrics(rans_tke, dns_tke),
        },
        "per_case": {},
    }
    for case_slot, case in enumerate(test_cases):
        result["derived_tke"]["per_case"][case] = {
            "CAE": calculate_metrics(cae_tke[case_slot], dns_tke[case_slot]),
            "RANS": calculate_metrics(rans_tke[case_slot], dns_tke[case_slot]),
        }

    prediction_file = output_dir / "duct_test_predictions_physical.npz"
    np.savez_compressed(
        prediction_file,
        predictions=pred_physical.astype(np.float32),
        targets=test_Y.astype(np.float32),
        rans_baselines=rans_baselines,
        rans_baseline_names=np.asarray(baseline_names),
        rans_baseline_definitions=np.asarray(
            [RANS_BASELINE_DEFINITIONS[name] for name in baseline_names]
        ),
        tke_dns=dns_tke.astype(np.float32),
        tke_cae=cae_tke.astype(np.float32),
        tke_rans=rans_tke.astype(np.float32),
        test_cases=np.asarray(test_cases),
        output_names=np.asarray(OUTPUT_NAMES),
    )
    result["prediction_file"] = str(prediction_file)
    np.save(output_dir / "duct_test_latent_vectors.npy", latents.cpu().numpy())
    return result


# =============================================================================
# OPTIONAL PLOTS
# =============================================================================


def save_training_plot(
    train_history: list[float],
    val_history: list[float],
    output_dir: Path,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; skipping loss plot.", flush=True)
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_history, label="Training MSE")
    ax.plot(val_history, label="Validation MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Normalized MSE")
    ax.set_title("Five-convolution residual-um CAE: multiscale model selection")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "model_selection_loss.png", dpi=180)
    plt.close(fig)


def _draw_comparison_panel(
    ax: Any,
    field: np.ndarray,
    title: str,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Draw one field with explicit limits so comparable panels share scales."""
    im = ax.pcolormesh(
        z_grid, y_grid, field, shading="auto", cmap="RdBu_r",
        vmin=vmin, vmax=vmax,
    )
    ax.set_title(title)
    ax.set_xlabel("z")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.tick_params(labelsize=8)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _nonzero_limit(value: float, floor: float = 1.0e-12) -> float:
    """Avoid degenerate colour limits for constant or zero-valued fields."""
    return max(float(value), floor)


def save_test_plot(
    predictions: np.ndarray,
    targets: np.ndarray,
    rans_baselines: np.ndarray,
    rans_baseline_names: list[str],
    rans_tke: np.ndarray,
    test_cases: list[str],
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    output_dir: Path,
) -> None:
    """Plot all nine outputs; show direct RANS panels only where a valid map exists."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; skipping test-field plots.", flush=True)
        return

    output_index = {name: i for i, name in enumerate(OUTPUT_NAMES)}
    baseline_index = {name: i for i, name in enumerate(rans_baseline_names)}
    field_labels = {
        "um": (r"DNS $u_m$", r"RANS $U_x$", r"CAE $u_m$"),
        "vm": (r"DNS $v_m$", r"RANS $U_y$", r"CAE $v_m$"),
        "wm": (r"DNS $w_m$", r"RANS $U_z$", r"CAE $w_m$"),
        "vv": (r"DNS $\overline{v'v'}$", r"RANS $k\phi_t$", r"CAE $\overline{v'v'}$"),
    }
    tke_dns_all = derive_tke_from_stresses(targets)
    tke_cae_all = derive_tke_from_stresses(predictions)

    for case_idx, case in enumerate(test_cases):
        # Generate a comparison for every requested DNS output.
        for name in OUTPUT_NAMES:
            dns = targets[case_idx, output_index[name]]
            cae = predictions[case_idx, output_index[name]]
            cae_error = cae - dns

            if name in baseline_index:
                rans = rans_baselines[case_idx, baseline_index[name]]
                rans_error = rans - dns
                field_min = min(float(np.min(dns)), float(np.min(rans)), float(np.min(cae)))
                field_max = max(float(np.max(dns)), float(np.max(rans)), float(np.max(cae)))
                if np.isclose(field_min, field_max):
                    pad = _nonzero_limit(abs(field_min) * 1.0e-6)
                    field_min -= pad
                    field_max += pad
                error_limit = _nonzero_limit(max(
                    float(np.max(np.abs(cae_error))),
                    float(np.max(np.abs(rans_error))),
                ))
                dns_label, rans_label, cae_label = field_labels.get(
                    name,
                    (f"DNS {name}", f"RANS {RANS_BASELINE_DEFINITIONS[name]}", f"CAE {name}"),
                )
                fig, axes = plt.subplots(1, 5, figsize=(22, 4.8), constrained_layout=True)
                for ax, field, title in zip(
                    axes[:3], (dns, rans, cae), (dns_label, rans_label, cae_label)
                ):
                    _draw_comparison_panel(
                        ax, field, title, y_grid, z_grid,
                        vmin=field_min, vmax=field_max,
                    )
                _draw_comparison_panel(
                    axes[3], cae_error, "CAE $-$ DNS", y_grid, z_grid,
                    vmin=-error_limit, vmax=error_limit,
                )
                _draw_comparison_panel(
                    axes[4], rans_error, "RANS $-$ DNS", y_grid, z_grid,
                    vmin=-error_limit, vmax=error_limit,
                )
                fig.suptitle(f"{case}: {name} — direct RANS baseline vs CAE", fontsize=13)
                fig.savefig(output_dir / f"{case}_{name}_rans_cae_comparison.png", dpi=180)
                plt.close(fig)
            else:
                field_min = min(float(np.min(dns)), float(np.min(cae)))
                field_max = max(float(np.max(dns)), float(np.max(cae)))
                if np.isclose(field_min, field_max):
                    pad = _nonzero_limit(abs(field_min) * 1.0e-6)
                    field_min -= pad
                    field_max += pad
                error_limit = _nonzero_limit(float(np.max(np.abs(cae_error))))
                fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), constrained_layout=True)
                for ax, field, title, vmin, vmax in (
                    (axes[0], dns, f"DNS {name}", field_min, field_max),
                    (axes[1], cae, f"CAE {name}", field_min, field_max),
                    (axes[2], cae_error, "CAE $-$ DNS", -error_limit, error_limit),
                ):
                    _draw_comparison_panel(
                        ax, field, title, y_grid, z_grid, vmin=vmin, vmax=vmax
                    )
                fig.suptitle(
                    f"{case}: {name} — no direct per-component RANS stress field available",
                    fontsize=12,
                )
                fig.savefig(output_dir / f"{case}_{name}_dns_cae_comparison.png", dpi=180)
                plt.close(fig)

        # TKE is an extra, derived comparison: it is the half-trace of the
        # Reynolds-stress tensor, not an independent tenth network output.
        dns_k = tke_dns_all[case_idx]
        cae_k = tke_cae_all[case_idx]
        rans_k = rans_tke[case_idx]
        cae_error = cae_k - dns_k
        rans_error = rans_k - dns_k
        field_min = min(float(np.min(dns_k)), float(np.min(rans_k)), float(np.min(cae_k)))
        field_max = max(float(np.max(dns_k)), float(np.max(rans_k)), float(np.max(cae_k)))
        if np.isclose(field_min, field_max):
            pad = _nonzero_limit(abs(field_min) * 1.0e-6)
            field_min -= pad
            field_max += pad
        error_limit = _nonzero_limit(max(
            float(np.max(np.abs(cae_error))), float(np.max(np.abs(rans_error)))
        ))
        fig, axes = plt.subplots(1, 5, figsize=(22, 4.8), constrained_layout=True)
        for ax, field, title in zip(
            axes[:3], (dns_k, rans_k, cae_k),
            ( r"DNS $k=\frac{1}{2}(uu+vv+ww)$", r"RANS $k$", r"CAE-derived $k$"),
        ):
            _draw_comparison_panel(
                ax, field, title, y_grid, z_grid,
                vmin=field_min, vmax=field_max,
            )
        _draw_comparison_panel(
            axes[3], cae_error, "CAE $-$ DNS", y_grid, z_grid,
            vmin=-error_limit, vmax=error_limit,
        )
        _draw_comparison_panel(
            axes[4], rans_error, "RANS $-$ DNS", y_grid, z_grid,
            vmin=-error_limit, vmax=error_limit,
        )
        fig.suptitle(f"{case}: turbulent kinetic energy — derived comparison", fontsize=13)
        fig.savefig(output_dir / f"{case}_tke_rans_cae_comparison.png", dpi=180)
        plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    device = configure_torch()

    # Exact split hierarchy. The test set remains untouched until final evaluation.
    test_cases = set(TEST_CASES)
    validation_cases = set(VALIDATION_CASES)
    official_train_cases = [c for c in ALL_CASES if c not in test_cases]
    model_train_cases = [c for c in official_train_cases if c not in validation_cases]

    if len(official_train_cases) != 13 or len(model_train_cases) != 11:
        raise RuntimeError("Unexpected case split; expected 13 official train, 11 fit, 2 validation.")
    if test_cases & validation_cases:
        raise RuntimeError("Validation and test cases overlap.")

    case_to_idx = {case: i for i, case in enumerate(ALL_CASES)}
    official_train_idx = np.asarray([case_to_idx[c] for c in official_train_cases], dtype=np.int64)
    model_train_idx = np.asarray([case_to_idx[c] for c in model_train_cases], dtype=np.int64)
    validation_idx = np.asarray([case_to_idx[c] for c in VALIDATION_CASES], dtype=np.int64)
    test_idx = np.asarray([case_to_idx[c] for c in TEST_CASES], dtype=np.int64)

    X, Y, y_grid, z_grid = load_raw_dataset()

    # Symmetry diagnostics use only the 13 official training cases; test fields
    # do not influence the augmentation decision.
    use_augmentation = False
    symmetry_metrics: dict[str, float] = {}
    if TRY_REFLECTION_AUGMENTATION:
        use_augmentation, symmetry_metrics = check_reflection_symmetry(
            X, Y, official_train_idx, y_grid, z_grid
        )
        print("\nREFLECTION SYMMETRY CHECK", flush=True)
        for key, value in symmetry_metrics.items():
            print(f"  {key}: {value:.6e}", flush=True)
        if use_augmentation:
            print(
                f"  D2 y/z reflection augmentation ENABLED "
                f"(tolerance={SYMMETRY_RELATIVE_RMS_TOL:.1%}).",
                flush=True,
            )
        else:
            print(
                "  Reflection augmentation DISABLED: symmetry check did not pass. "
                "Training will use the original fields only.",
                flush=True,
            )

    print("\nCASE SPLIT", flush=True)
    print(f"  Optimization train ({len(model_train_cases)}): {model_train_cases}", flush=True)
    print(f"  Validation ({len(VALIDATION_CASES)}): {VALIDATION_CASES}", flush=True)
    print(f"  Final test ({len(TEST_CASES)}): {TEST_CASES}", flush=True)

    # Stage 1: model/epoch selection using 11 fit cases and 2 validation cases.
    best_epoch, train_hist, val_hist, lr_hist, _ = train_with_validation(
        X=X,
        Y=Y,
        train_indices=model_train_idx,
        validation_indices=validation_idx,
        use_augmentation=use_augmentation,
        device=device,
        output_dir=OUTPUT_DIR,
    )
    save_training_plot(train_hist, val_hist, OUTPUT_DIR)

    # Stage 2: refit from scratch using all 13 official training cases.
    model, final_normalizer, final_train_hist = final_refit(
        X=X,
        Y=Y,
        official_train_indices=official_train_idx,
        use_augmentation=use_augmentation,
        best_epoch=best_epoch,
        selected_lr_history=lr_hist,
        device=device,
        output_dir=OUTPUT_DIR,
    )

    # Final test evaluation. Test cases are first used here.
    print("\nFINAL HELD-OUT TEST EVALUATION", flush=True)
    test_results = evaluate_test(
        model, X, Y, test_idx, final_normalizer, device, OUTPUT_DIR
    )

    print("\nPER-CHANNEL CAE TEST METRICS (physical units)", flush=True)
    print("Channel     RelL2(%)       RMSE           R2          Corr", flush=True)
    for name in OUTPUT_NAMES:
        m = test_results["per_channel"][name]
        print(
            f"{name:8s} {m['relative_l2_percent']:11.4f} "
            f"{m['rmse']:12.5e} {m['r2']:11.5f} {m['correlation']:11.5f}",
            flush=True,
        )

    print("\nDIRECT RANS BASELINE METRICS (physical units)", flush=True)
    for name, rans_metrics in test_results["rans_baseline"]["per_channel"].items():
        cae_metrics = test_results["per_channel"][name]
        print(
            f"{name}: RANS RelL2={rans_metrics['relative_l2_percent']:.4f}% | "
            f"CAE RelL2={cae_metrics['relative_l2_percent']:.4f}% | "
            f"RANS RMSE={rans_metrics['rmse']:.5e} | "
            f"CAE RMSE={cae_metrics['rmse']:.5e}",
            flush=True,
        )
        for case in test_results["test_cases"]:
            rans_case = test_results["rans_baseline"]["per_case"][case][name]
            cae_case = test_results["per_case"][case][name]
            print(
                f"  {case}: RANS RelL2={rans_case['relative_l2_percent']:.4f}% | "
                f"CAE RelL2={cae_case['relative_l2_percent']:.4f}%",
                flush=True,
            )

    print("\nDERIVED TKE COMPARISON (k = 0.5 * (uu + vv + ww))", flush=True)
    for method, metrics in test_results["derived_tke"]["per_channel"].items():
        print(
            f"{method}: RelL2={metrics['relative_l2_percent']:.4f}% | "
            f"RMSE={metrics['rmse']:.5e} | R2={metrics['r2']:.5f}",
            flush=True,
        )

    pred_file = OUTPUT_DIR / "duct_test_predictions_physical.npz"
    with np.load(pred_file) as archive:
        predictions = archive["predictions"]
        targets = archive["targets"]
        rans_baselines = archive["rans_baselines"]
        rans_baseline_names = archive["rans_baseline_names"].astype(str).tolist()
        rans_tke = archive["tke_rans"]
    save_test_plot(
        predictions, targets, rans_baselines, rans_baseline_names, rans_tke,
        TEST_CASES, y_grid, z_grid, OUTPUT_DIR,
    )

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary = {
        "experiment": EXPERIMENT_NAME,
        "prediction_mode": "residual_um",
        "residual_definition": "DNS um = RANS Ux + network-predicted correction",
        "comparison_baselines": "um=Ux, vm=Uy, wm=Uz, vv=k*phit; only um is residualized",
        "residual_outputs": list(RESIDUAL_OUTPUT_NAMES),
        "rans_model": MODEL_NAME,
        "grid_shape_y_z": list(EXPECTED_GRID),
        "input_names": INPUT_NAMES,
        "output_names": OUTPUT_NAMES,
        "direct_rans_baseline_definitions": RANS_BASELINE_DEFINITIONS,
        "n_input_channels": len(INPUT_NAMES),
        "n_output_channels": len(OUTPUT_NAMES),
        "encoder_convolution_layers": 5,
        "decoder_convolution_layers": 5,
        "encoder_channels": list(ENCODER_CHANNELS),
        "latent_dim": LATENT_DIM,
        "train_cases_for_final_refit": official_train_cases,
        "model_selection_train_cases": model_train_cases,
        "validation_cases": VALIDATION_CASES,
        "test_cases": TEST_CASES,
        "selected_epoch": best_epoch,
        "reflection_augmentation": use_augmentation,
        "symmetry_diagnostics": symmetry_metrics,
        "normalization": "per-channel z-score fitted on training cases only",
        "loss": {
            "base": "normalized full-field MSE",
            "um_multiscale_sigmas_cells": list(MULTISCALE_SIGMAS_CELLS),
            "um_multiscale_weight": MULTISCALE_LOSS_WEIGHT,
            "um_gradient_matching_weight": UM_GRADIENT_LOSS_WEIGHT,
        },
        "optimizer": "AdamW",
        "initial_learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "n_parameters": int(n_parameters),
        "device": str(device),
        "test_results": test_results,
        "final_checkpoint": str(OUTPUT_DIR / "duct_rans_to_dns_cae_5conv_final.pth"),
    }
    with (OUTPUT_DIR / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    print("\nRUN COMPLETE", flush=True)
    print(f"Output directory : {OUTPUT_DIR}", flush=True)
    print(f"Selected epoch   : {best_epoch}", flush=True)
    print(f"Parameters       : {n_parameters:,}", flush=True)
    print(f"Final checkpoint : {OUTPUT_DIR / 'duct_rans_to_dns_cae_5conv_final.pth'}", flush=True)
    print(f"Summary          : {OUTPUT_DIR / 'run_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
