#!/usr/bin/env python3

"""
Master driver for POD and CAE analysis.

Each dataset can be supplied in one of two ways:

1. A single ``file`` containing all snapshots. The driver creates (or loads)
   a deterministic random train/test split.
2. Separate ``train_file`` and ``test_file`` inputs. Every snapshot in each
   file is used for its designated split; no random split is generated.

POD bases are fitted only on their fitting partitions. Validation data are drawn
from the outer training partition and are used for model/latent-dimension
selection. The outer test partition is untouched until the final evaluation.
"""

from pathlib import Path
import traceback
import sys
import gc

import numpy as np

import POD
import CAE


# ============================================================
# DATASETS
# ============================================================

DATASETS = [
    # {
    #     "name": "test_X_test",
    #     # Option A: one complete file; random split controlled by TRAIN_FRACTION.
    #     "file": "X.npy",
    #     # Option B: provide BOTH train_file and test_file instead of "file".
    #     # "train_file": "path/to/train.npy",
    #     # "test_file": "path/to/test.npy",
    #     "log": "test_X.log",
    #     "start_ldim": 1,
    #     "max_ldim": 10,
    #     "step_ldim": 1,
    # },
    # Example using explicit, pre-separated datasets:
    {
        "name": "simulation_mini_001",
        "train_file": "dataset/french_fluid_dataset/reconstructed_test_full.npy",
        "test_file": "dataset/separated_simulations_full_domain/training/simulation_001.npy",
        "log": "simulation_mini.log",
        "start_ldim": 100,
        "max_ldim": 500,
        "step_ldim": 100,
    },
    # {
    #     "name": "simulation_001_test",
    #     "file": "dataset/separated_simulations_full_domain/training/simulation_001.npy",
    #     "log": "simulation_001.log",
    #     "start_ldim": 10,
    #     "max_ldim": 100,
    #     "step_ldim": 10,
    # },
]


# ============================================================
# WHAT TO RUN
# ============================================================

RUN_POD = True
RUN_CAE = True


# ============================================================
# POD SETTINGS
# ============================================================

POD_TARGET_ENERGY = 0.99
POD_SPECTRUM_MODES = 15
POD_CENTER = True


# ============================================================
# CAE SETTINGS
# ============================================================

CAE_KERNEL_SIZE = 3
CAE_ENC_CHANNELS_1 = 32
CAE_ENC_CHANNELS_2 = 32
CAE_ENC_CHANNELS_3 = 32

CAE_BATCH_SIZE = 32
CAE_EPOCHS = 1000
CAE_LEARNING_RATE = 1e-3
CAE_WEIGHT_DECAY = 1e-5

TRAIN_FRACTION = 0.9       # Used only when dataset has a single "file".
CAE_VALIDATION_FRACTION = 0.1  # Fraction of the outer training split held for validation.
random_validation = False   # Selects randomly if true, otherwise the tail end is selected for validation
CAE_SEED = 42
CAE_VALIDATION_SEED = 43    #only if 'random_validation' is true
CAE_PLOT = False

# False: restore the original stopping rule once CAE matches the validation
# error of the POD model retaining POD_TARGET_ENERGY (e.g. 99%) of fit-set energy.
# True: continue training the remaining configured latent dimensions only to
# complete the dimension-matched POD/CAE validation curve. The selected CAE
# dimension remains the first one that reaches the POD energy-target baseline.
CAE_FULL_DIMENSION_SWEEP = False


# ============================================================
# OUTPUTS
# ============================================================

OUTPUT_DIRECTORY = Path("results")

SAVE_CAE_MODEL = True
SAVE_SPLIT_INDICES = True


# ============================================================
# LOGGING
# ============================================================

class LogFile:
    def __init__(self, path: Path):
        self.path = path
        self.file = None

    def __enter__(self):
        self.file = self.path.open("w", encoding="utf-8", buffering=1)
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        if self.file is not None:
            self.file.flush()
            self.file.close()

    def write(self, text):
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.file.flush()


# ============================================================
# HELPERS
# ============================================================

def terminal(message=""):
    print(message, flush=True)


def _load_and_validate_file(input_file, label):
    input_file = Path(input_file)
    if not input_file.exists():
        raise FileNotFoundError(f"{label} file does not exist: {input_file.resolve()}")

    data, grid_shape, n_channels = CAE.load_snapshots(input_file)
    data = np.asarray(data)

    if data.ndim != 4:
        raise ValueError(
            f"{label} data must have shape (n_snapshots, nx, ny, n_channels); "
            f"got {data.shape}."
        )

    n_snapshots, nx, ny, actual_channels = data.shape
    if n_snapshots < 1:
        raise ValueError(f"{label} dataset contains zero snapshots.")
    if nx < 1 or ny < 1 or actual_channels < 1:
        raise ValueError(f"{label} dataset contains an empty dimension.")
    if int(n_channels) != actual_channels:
        raise ValueError(
            f"{label} loader reported {n_channels} channels, but array has "
            f"{actual_channels}."
        )
    if not np.isfinite(data).all():
        raise ValueError(f"{label} dataset contains NaN or infinite values.")

    return data, grid_shape


def validate_dataset(dataset):
    """Load either a single full dataset or a pre-separated train/test pair."""

    has_full_file = "file" in dataset and dataset["file"] is not None
    has_train_file = "train_file" in dataset and dataset["train_file"] is not None
    has_test_file = "test_file" in dataset and dataset["test_file"] is not None

    if has_full_file and (has_train_file or has_test_file):
        raise ValueError(
            f"Dataset '{dataset['name']}' must use either 'file' OR the pair "
            "'train_file' + 'test_file', not both."
        )

    if has_train_file != has_test_file:
        raise ValueError(
            f"Dataset '{dataset['name']}' must provide both 'train_file' and "
            "'test_file'."
        )

    if not has_full_file and not (has_train_file and has_test_file):
        raise ValueError(
            f"Dataset '{dataset['name']}' needs either 'file' or both "
            "'train_file' and 'test_file'."
        )

    if has_full_file:
        input_file = Path(dataset["file"])
        data, grid_shape = _load_and_validate_file(input_file, "Dataset")
        n_snapshots, nx, ny, n_channels = data.shape
        return {
            "mode": "random_split",
            "input_file": input_file,
            "data": data,
            "shape": data.shape,
            "sample_shape": (nx, ny, n_channels),
            "n_snapshots": n_snapshots,
            "nx": nx,
            "ny": ny,
            "n_channels": n_channels,
            "grid_shape": grid_shape,
        }

    train_file = Path(dataset["train_file"])
    test_file = Path(dataset["test_file"])
    if train_file.resolve() == test_file.resolve():
        raise ValueError("train_file and test_file point to the same file.")

    train_data, train_grid = _load_and_validate_file(train_file, "Training")
    test_data, test_grid = _load_and_validate_file(test_file, "Test")

    if train_data.shape[1:] != test_data.shape[1:]:
        raise ValueError(
            "Training and test arrays must have identical (nx, ny, channels) "
            f"dimensions; got {train_data.shape[1:]} and {test_data.shape[1:]}."
        )
    if not np.array_equal(train_grid, test_grid):
        raise ValueError(
            f"Training and test grid metadata differ: {train_grid} vs {test_grid}."
        )

    n_train, nx, ny, n_channels = train_data.shape
    n_test = test_data.shape[0]
    return {
        "mode": "explicit_split",
        "train_file": train_file,
        "test_file": test_file,
        "train_data": train_data,
        "test_data": test_data,
        "shape": (n_train + n_test, nx, ny, n_channels),
        "sample_shape": (nx, ny, n_channels),
        "n_snapshots": n_train + n_test,
        "n_train": n_train,
        "n_test": n_test,
        "nx": nx,
        "ny": ny,
        "n_channels": n_channels,
        "grid_shape": train_grid,
    }


# ============================================================
# OUTPUT HELPERS
# ============================================================

def save_pod_reconstruction(
    name, sample_shape, n_test, pod_reconstruction, n_modes, output_dir
):
    """Save the POD reconstruction of TEST snapshots only."""

    if pod_reconstruction is None:
        return

    nx, ny, n_channels = sample_shape
    expected = (n_channels * nx * ny, n_test)

    if pod_reconstruction.shape != expected:
        raise ValueError(
            f"Unexpected POD test reconstruction shape {pod_reconstruction.shape}; "
            f"expected {expected}."
        )

    pod_4d = (
        pod_reconstruction.reshape(n_channels, nx, ny, n_test)
        .transpose(3, 1, 2, 0)
        .astype(np.float32, copy=False)
    )

    pod_file = output_dir / f"{name}_POD_TEST_modes_{n_modes}.npy"
    np.save(pod_file, pod_4d)
    print(f"POD test reconstruction saved : {pod_file}")
    print(f"POD test reconstruction shape : {pod_4d.shape}")


def save_dimension_comparison(
    name,
    dimensions,
    pod_validation_errors,
    cae_validation_errors,
    pod_test_errors,
    selected_latent_dim,
    cae_test_error,
    n_spatial_dofs,
    n_training_snapshots,
    output_dir,
):
    """Save dimension-matched errors and POD's effective training storage ratio."""
    dimensions = np.asarray(dimensions, dtype=np.int64)
    n = len(dimensions)

    def _aligned(values):
        if values is None:
            return np.full(n, np.nan, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (n,):
            raise ValueError(f"Comparison curve has shape {values.shape}; expected {(n,)}.")
        return values

    cae_test_errors = np.full(n, np.nan, dtype=np.float64)
    selected_positions = np.flatnonzero(dimensions == selected_latent_dim)
    if selected_positions.size:
        cae_test_errors[selected_positions[0]] = float(cae_test_error)

    pod_test_curve = _aligned(pod_test_errors)
    pod_storage_ratios = np.full(n, np.nan, dtype=np.float64)
    original_training_values = int(n_spatial_dofs) * int(n_training_snapshots)
    if original_training_values > 0:
        for i, dimension in enumerate(dimensions):
            # Include the mean, spatial modes, and training-set modal coefficients.
            # This is a scalar-value ratio (not a byte ratio); both are float64
            # in the current POD implementation.
            if np.isfinite(pod_test_curve[i]):
                stored_values = (
                    int(n_spatial_dofs)
                    + int(n_spatial_dofs) * int(dimension)
                    + int(dimension) * int(n_training_snapshots)
                )
                pod_storage_ratios[i] = original_training_values / stored_values

    table = np.column_stack((
        dimensions,
        _aligned(pod_validation_errors),
        _aligned(cae_validation_errors),
        pod_test_curve,
        cae_test_errors,
        pod_storage_ratios,
    ))
    output_file = output_dir / f"{name}_dimension_matched_comparison.csv"
    np.savetxt(
        output_file,
        table,
        delimiter=",",
        header=(
            "reduced_dimension,pod_validation_relative_error,"
            "cae_validation_relative_error,pod_outer_test_relative_error,"
            "cae_outer_test_relative_error_selected_dimension_only,pod_training_storage_compression_ratio"
        ),
        comments="",
        fmt=["%d", "%.10e", "%.10e", "%.10e", "%.10e", "%.6f"],
    )
    print(f"Dimension-matched comparison saved: {output_file}")


def save_single_cae_reconstruction(
    name,
    sample_shape,
    cae_reconstruction,
    n_test,
    output_dir,
    latent_dim,
):
    """Save the CAE reconstruction for held-out test snapshots."""

    if cae_reconstruction is None:
        raise ValueError(f"CAE test reconstruction is missing for latent dimension {latent_dim}.")

    nx, ny, n_channels = sample_shape
    cae_reconstruction = np.asarray(cae_reconstruction, dtype=np.float32)
    expected = (n_test, nx, ny, n_channels)

    if cae_reconstruction.shape != expected:
        raise ValueError(
            f"Unexpected CAE reconstruction shape {cae_reconstruction.shape}; "
            f"expected {expected} for latent dimension {latent_dim}."
        )

    cae_file = output_dir / f"{name}_CAE_latentdim_{latent_dim}.npy"
    np.save(cae_file, cae_reconstruction)
    print(f"CAE test reconstruction saved : {cae_file}")
    print(f"CAE test reconstruction shape : {cae_reconstruction.shape}")


# ============================================================
# TRAIN/TEST SPLIT
# ============================================================

def get_or_create_train_test_split(name, n_snapshots, train_fraction, output_dir):
    """Create or load one deterministic random split for a single-file dataset."""

    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"TRAIN_FRACTION must be between 0 and 1, got {train_fraction}.")

    split_file = output_dir / f"{name}_train_test_split.npz"
    n_train = int(train_fraction * n_snapshots)
    n_test = n_snapshots - n_train
    if n_train < 1 or n_test < 1:
        raise ValueError(
            f"TRAIN_FRACTION={train_fraction} gives {n_train} training and "
            f"{n_test} test snapshots from {n_snapshots}; both sets must be non-empty."
        )

    if split_file.exists():
        with np.load(split_file) as archive:
            if "train_indices" not in archive or "test_indices" not in archive:
                raise ValueError(f"Existing split file is missing indices: {split_file}")

            train_indices = np.asarray(archive["train_indices"], dtype=np.int64)
            test_indices = np.asarray(archive["test_indices"], dtype=np.int64)
            saved_n_snapshots = (
                int(archive["n_snapshots"]) if "n_snapshots" in archive else n_snapshots
            )
            saved_train_fraction = (
                float(archive["train_fraction"]) if "train_fraction" in archive else None
            )

        if saved_n_snapshots != n_snapshots:
            raise ValueError(
                f"Split file {split_file} was created for {saved_n_snapshots} snapshots, "
                f"but the current dataset has {n_snapshots}."
            )
        if len(train_indices) != n_train or len(test_indices) != n_test:
            raise ValueError(
                f"Split file {split_file} has train/test sizes "
                f"{len(train_indices)}/{len(test_indices)}; expected {n_train}/{n_test}."
            )
        if saved_train_fraction is not None and not np.isclose(
            saved_train_fraction, train_fraction
        ):
            raise ValueError(
                f"Split file {split_file} uses train_fraction={saved_train_fraction}, "
                f"but TRAIN_FRACTION={train_fraction}."
            )
        terminal(f"Loaded train/test split : {split_file}")

    else:
        split_rng = np.random.default_rng(CAE_SEED)
        indices = split_rng.permutation(n_snapshots)
        train_indices = np.asarray(indices[:n_train], dtype=np.int64)
        test_indices = np.asarray(indices[n_train:], dtype=np.int64)

        if SAVE_SPLIT_INDICES:
            np.savez_compressed(
                split_file,
                train_indices=train_indices,
                test_indices=test_indices,
                n_snapshots=np.int64(n_snapshots),
                train_fraction=np.float64(train_fraction),
                seed=np.int64(CAE_SEED),
            )
            terminal(f"train/test split saved  : {split_file}")

    # Check exact coverage, bounds, uniqueness, and disjointness.
    if train_indices.ndim != 1 or test_indices.ndim != 1:
        raise ValueError(f"Train/test indices in {split_file} must be 1-D arrays.")
    combined = np.concatenate([train_indices, test_indices])
    if np.any(combined < 0) or np.any(combined >= n_snapshots):
        raise ValueError(f"Train/test indices in {split_file} contain out-of-range values.")
    if not np.array_equal(np.sort(combined), np.arange(n_snapshots)):
        raise ValueError(
            f"Train/test split must contain every snapshot exactly once: {split_file}"
        )
    if np.intersect1d(train_indices, test_indices).size != 0:
        raise ValueError(f"Train/test split contains overlapping indices: {split_file}")

    return train_indices, test_indices, split_file


def create_combined_cae_input(train_data, test_data, output_dir, name):
    """
    Write train snapshots followed by test snapshots for the existing CAE API.

    CAE.run_cae currently accepts one input file plus explicit train/test
    indices. This temporary file adapts separate user files to that interface;
    the POD computation never reads this combined file.
    """

    train_data = np.asarray(train_data)
    test_data = np.asarray(test_data)
    if train_data.shape[1:] != test_data.shape[1:]:
        raise ValueError("Cannot combine CAE inputs with different snapshot shapes.")

    combined_path = output_dir / f".{name}_temporary_cae_train_test.npy"
    if combined_path.exists():
        combined_path.unlink()

    combined_shape = (len(train_data) + len(test_data),) + train_data.shape[1:]
    combined_dtype = np.result_type(train_data.dtype, test_data.dtype)
    combined = np.lib.format.open_memmap(
        combined_path,
        mode="w+",
        dtype=combined_dtype,
        shape=combined_shape,
    )
    combined[:len(train_data)] = train_data
    combined[len(train_data):] = test_data
    combined.flush()
    del combined

    return combined_path


# ============================================================
# EXPERIMENT
# ============================================================

def run_experiment(dataset):
    name = dataset["name"]
    cae_start_latent_dim = dataset["start_ldim"]
    cae_max_latent_dim = dataset["max_ldim"]
    cae_latent_step = dataset["step_ldim"]
    output_dir = dataset["output_dir"]

    terminal()
    terminal("#" * 70)
    terminal(f"DATASET: {name}")
    terminal("#" * 70)
    terminal("Validating dataset...")
    info = validate_dataset(dataset)

    if info["mode"] == "random_split":
        terminal(f"Input file               : {info['input_file']}")
        train_indices, test_indices, _ = get_or_create_train_test_split(
            name=name,
            n_snapshots=info["n_snapshots"],
            train_fraction=TRAIN_FRACTION,
            output_dir=output_dir,
        )
        train_data = info["data"][train_indices]
        test_data = info["data"][test_indices]
        cae_input_file = info["input_file"]
        del info["data"]
    else:
        terminal(f"Training file            : {info['train_file']}")
        terminal(f"Test file                : {info['test_file']}")
        train_data = info["train_data"]
        test_data = info["test_data"]
        n_train = len(train_data)
        n_test = len(test_data)
        train_indices = np.arange(n_train, dtype=np.int64)
        test_indices = np.arange(n_train, n_train + n_test, dtype=np.int64)
        cae_input_file = None

    n_train = len(train_data)
    n_test = len(test_data)
    sample_shape = info["sample_shape"]
    terminal(f"Outer training snapshots : {n_train}")
    terminal(f"Held-out test snapshots  : {n_test}")
    terminal(f"Snapshot dimensions      : {sample_shape}")

    # Split ONLY the outer training partition. The held-out test indices are
    # never eligible for validation, early stopping, or latent-dimension choice.
    if random_validation:
        fit_local_indices, validation_local_indices = CAE.make_train_validation_split(
            np.arange(n_train, dtype=np.int64),
            validation_fraction=CAE_VALIDATION_FRACTION,
            seed=CAE_VALIDATION_SEED,
        )
    else:
        fit_local_indices = np.arange(int(n_train*(1-CAE_VALIDATION_FRACTION)))
        validation_local_indices = np.arange(int(n_train*(1-CAE_VALIDATION_FRACTION)), n_train)
    fit_indices = train_indices[fit_local_indices]
    validation_indices = train_indices[validation_local_indices]
    terminal(f"CAE fitting snapshots   : {len(fit_indices)}")
    terminal(f"Validation snapshots    : {len(validation_indices)}")

    if SAVE_SPLIT_INDICES:
        validation_split_file = output_dir / f"{name}_train_validation_split.npz"
        np.savez_compressed(
            validation_split_file,
            fit_indices=fit_indices,
            validation_indices=validation_indices,
            outer_train_indices=train_indices,
            validation_fraction=np.float64(CAE_VALIDATION_FRACTION),
            seed=np.int64(CAE_VALIDATION_SEED),
        )
        terminal(f"Train/validation split saved: {validation_split_file}")

    # Convert the inner split back to local positions in train_data for POD.
    fit_data = train_data[fit_local_indices]
    validation_data = train_data[validation_local_indices]

    pod_error = None
    n_pod_modes = None
    pod_validation_error = None
    n_pod_validation_modes = None
    comparison_dimensions = list(range(
        cae_start_latent_dim, cae_max_latent_dim + 1, cae_latent_step
    )) if RUN_POD and RUN_CAE else None
    pod_validation_mode_errors = None
    pod_test_mode_errors = None
    cae_validation_errors = {}
    temporary_cae_file = None
    selected_result = None
    selected_latent_dim = None

    try:
        # Adapt two explicit user files to the CAE module's one-file API.
        # The test part of this temporary file is still isolated by indices.
        if RUN_CAE and info["mode"] == "explicit_split":
            terminal("Preparing temporary combined input for CAE...")
            temporary_cae_file = create_combined_cae_input(
                train_data, test_data, output_dir, name
            )
            cae_input_file = temporary_cae_file

        if RUN_POD:
            terminal()
            terminal("POD: fit on the complete outer training partition; evaluate outer test...")
            pod_test_result = POD.run_pod(
                input_file=train_data,
                test_input_file=test_data,
                target_energy=POD_TARGET_ENERGY,
                spectrum_modes=POD_SPECTRUM_MODES,
                center=POD_CENTER,
                print_results=True,
                comparison_mode_counts=comparison_dimensions,
            )

            if pod_test_result.comparison_mode_errors is not None:
                pod_test_mode_errors = pod_test_result.comparison_mode_errors.copy()
            n_pod_modes = pod_test_result.selected_modes
            if (
                n_pod_modes is None
                or pod_test_result.test_error is None
                or pod_test_result.test_reconstruction is None
            ):
                raise RuntimeError("POD did not produce the held-out test evaluation.")

            pod_error = float(pod_test_result.test_error)
            terminal(
                f"Final POD: {n_pod_modes} modes; outer-test relative error = "
                f"{pod_error:.6e}"
            )
            save_pod_reconstruction(
                name=name,
                sample_shape=sample_shape,
                n_test=n_test,
                pod_reconstruction=pod_test_result.test_reconstruction,
                n_modes=n_pod_modes,
                output_dir=output_dir,
            )
            del pod_test_result
            gc.collect()

            if RUN_CAE:
                terminal()
                terminal(
                    f"POD {POD_TARGET_ENERGY * 100:.2f}%-energy reference: "
                    "fit on the fitting subset; "
                    "evaluate the validation subset..."
                )
                pod_validation_result = POD.run_pod(
                    input_file=fit_data,
                    test_input_file=validation_data,
                    target_energy=POD_TARGET_ENERGY,
                    spectrum_modes=POD_SPECTRUM_MODES,
                    center=POD_CENTER,
                    print_results=False,
                    comparison_mode_counts=comparison_dimensions,
                )
                if pod_validation_result.comparison_mode_errors is not None:
                    pod_validation_mode_errors = pod_validation_result.comparison_mode_errors.copy()
                n_pod_validation_modes = pod_validation_result.selected_modes
                pod_validation_error = float(pod_validation_result.test_error)
                terminal(
                    f"POD {POD_TARGET_ENERGY * 100:.2f}%-energy reference: "
                    f"{n_pod_validation_modes} modes; "
                    f"validation relative error = {pod_validation_error:.6e}"
                )
                del pod_validation_result
                gc.collect()

        # POD is finished with the in-memory arrays. CAE reloads the single
        # combined file (random split) or temporary adapter (explicit split).
        del fit_data, validation_data, train_data, test_data
        if info["mode"] == "explicit_split":
            del info["train_data"], info["test_data"]
        gc.collect()

        if RUN_CAE:
            terminal()
            sweep_mode = (
                "full configured sweep for dimension-matched diagnostics"
                if CAE_FULL_DIMENSION_SWEEP
                else "stop at the POD energy-target validation baseline"
            )
            terminal(
                f"CAE latent-dimension sweep ({cae_start_latent_dim} -> "
                f"{cae_max_latent_dim}) using VALIDATION error only; {sweep_mode}."
            )

            if info["mode"] == "random_split":
                cae_train_fraction = TRAIN_FRACTION
            else:
                # CAE checks the outer training count as int(train_fraction*n_total).
                n_total = n_train + n_test
                cae_train_fraction = n_train / n_total
                if int(cae_train_fraction * n_total) != n_train:
                    cae_train_fraction = np.nextafter(cae_train_fraction, 1.0)
                if int(cae_train_fraction * n_total) != n_train:
                    raise RuntimeError(
                        "Could not represent the explicit train/test split "
                        "using CAE's train_fraction interface."
                    )

            best_validation_error = float("inf")
            reached_pod_energy_target = False
            pod_validation_error_by_dimension = {}
            if comparison_dimensions is not None and pod_validation_mode_errors is not None:
                pod_validation_error_by_dimension = {
                    int(dimension): float(error)
                    for dimension, error in zip(
                        comparison_dimensions, pod_validation_mode_errors
                    )
                }

            for latent_dim in range(
                cae_start_latent_dim,
                cae_max_latent_dim + 1,
                cae_latent_step,
            ):
                terminal()
                terminal(f"Training CAE candidate (latent dimension = {latent_dim})...")

                model_path = (
                    output_dir / f"{name}_CAE_latentdim_{latent_dim}.pth"
                    if SAVE_CAE_MODEL else None
                )

                candidate = CAE.run_cae(
                    input_file=cae_input_file,
                    latent_dim=latent_dim,
                    kernel_size=CAE_KERNEL_SIZE,
                    enc_channels_1=CAE_ENC_CHANNELS_1,
                    enc_channels_2=CAE_ENC_CHANNELS_2,
                    enc_channels_3=CAE_ENC_CHANNELS_3,
                    batch_size=CAE_BATCH_SIZE,
                    epochs=CAE_EPOCHS,
                    learning_rate=CAE_LEARNING_RATE,
                    weight_decay=CAE_WEIGHT_DECAY,
                    train_fraction=cae_train_fraction,
                    train_indices=train_indices,
                    validation_indices=validation_indices,
                    test_indices=test_indices,
                    validation_fraction=CAE_VALIDATION_FRACTION,
                    output_model=model_path,
                    plot=CAE_PLOT,
                    evaluate_test=False,
                )

                validation_error = float(candidate["validation_global_error"])
                cae_validation_errors[int(latent_dim)] = validation_error
                pod_same_dimension_error = pod_validation_error_by_dimension.get(
                    int(latent_dim), float("nan")
                )
                matches_pod_energy_target = (
                    pod_validation_error is not None
                    and np.isfinite(pod_validation_error)
                    and validation_error <= pod_validation_error
                )
                pod_baseline_text = (
                    f"{pod_validation_error:.6e}"
                    if pod_validation_error is not None else "unavailable"
                )
                terminal(
                    f"CAE latent dim {latent_dim}: validation error = "
                    f"{validation_error:.6e}; POD "
                    f"{POD_TARGET_ENERGY * 100:.2f}%-energy baseline = "
                    f"{pod_baseline_text}; POD error at {latent_dim} modes = "
                    f"{pod_same_dimension_error:.6e}; best epoch = {candidate['best_epoch']}"
                )

                # Model selection uses the POD energy-target validation error,
                # not the dimension-matched POD error. The latter is recorded
                # only as a like-for-like diagnostic at this reduced dimension.
                keep_candidate = False
                stop_after_candidate = False
                if not reached_pod_energy_target and matches_pod_energy_target:
                    if selected_result is not None:
                        del selected_result["model"]
                        del selected_result
                    selected_result = candidate
                    selected_latent_dim = latent_dim
                    reached_pod_energy_target = True
                    keep_candidate = True
                    terminal(
                        f"POD {POD_TARGET_ENERGY * 100:.2f}%-energy validation "
                        f"baseline reached at CAE latent dimension {latent_dim}."
                    )
                    stop_after_candidate = not CAE_FULL_DIMENSION_SWEEP
                elif not reached_pod_energy_target and validation_error < best_validation_error:
                    if selected_result is not None:
                        del selected_result["model"]
                        del selected_result
                    selected_result = candidate
                    selected_latent_dim = latent_dim
                    best_validation_error = validation_error
                    keep_candidate = True

                if keep_candidate:
                    candidate["model"].to("cpu")
                    candidate["normalizer"].mean = candidate["normalizer"].mean.detach().cpu()
                    candidate["normalizer"].std = candidate["normalizer"].std.detach().cpu()
                else:
                    del candidate["model"]
                    del candidate
                gc.collect()

                if stop_after_candidate:
                    terminal(
                        "Stopping the CAE sweep at the POD energy-target baseline. "
                        "Set CAE_FULL_DIMENSION_SWEEP = True to continue the "
                        "dimension-matched validation comparison."
                    )
                    break

            if selected_result is None:
                raise RuntimeError("CAE sweep produced no candidate model.")

            if not reached_pod_energy_target:
                if pod_validation_error is not None:
                    terminal(
                        f"No tested CAE latent dimension reached the POD "
                        f"{POD_TARGET_ENERGY * 100:.2f}%-energy validation baseline; "
                        "selecting the lowest-validation-error candidate "
                        f"(latent dimension {selected_latent_dim})."
                    )
                else:
                    terminal(
                        "POD energy-target baseline unavailable; selecting the "
                        "lowest-validation-error CAE candidate "
                        f"(latent dimension {selected_latent_dim})."
                    )

            terminal()
            terminal(
                f"Finalizing selected CAE (latent dimension = {selected_latent_dim}). "
                "Refitting on the full outer training partition, then evaluating "
                "the held-out test set once..."
            )
            selected_model_path = (
                output_dir / f"{name}_CAE_latentdim_{selected_latent_dim}.pth"
                if SAVE_CAE_MODEL else None
            )
            # The validation-trained candidate is no longer needed. Refit the
            # selected architecture on all outer-training snapshots using the
            # validation-selected epoch count and LR schedule.
            del selected_result["model"]
            CAE.refit_cae_on_full_training(
                selected_result,
                input_file=cae_input_file,
                batch_size=CAE_BATCH_SIZE,
                output_model=selected_model_path,
            )
            CAE.evaluate_cae_test(selected_result, batch_size=CAE_BATCH_SIZE)
            cae_test_error = float(selected_result["global_error"])

            save_single_cae_reconstruction(
                name=name,
                sample_shape=sample_shape,
                cae_reconstruction=selected_result["test_reconstruction"],
                n_test=n_test,
                output_dir=output_dir,
                latent_dim=selected_latent_dim,
            )

            terminal()
            terminal("FINAL OUTER-TEST COMPARISON")
            terminal("=" * 60)
            if pod_error is not None:
                terminal(f"POD error ({n_pod_modes} modes)       : {pod_error:.6e}")
            terminal(
                f"CAE error ({selected_latent_dim} dims)       : {cae_test_error:.6e}"
            )
            terminal(
                f"CAE validation error                   : "
                f"{selected_result['validation_global_error']:.6e}"
            )

            if RUN_POD and comparison_dimensions is not None:
                pod_validation_curve = (
                    pod_validation_mode_errors
                    if pod_validation_mode_errors is not None
                    else np.full(len(comparison_dimensions), np.nan)
                )
                pod_test_curve = (
                    pod_test_mode_errors
                    if pod_test_mode_errors is not None
                    else np.full(len(comparison_dimensions), np.nan)
                )
                cae_validation_curve = np.asarray([
                    cae_validation_errors.get(int(dimension), np.nan)
                    for dimension in comparison_dimensions
                ], dtype=np.float64)

                terminal()
                terminal("DIMENSION-MATCHED POD / CAE COMPARISON")
                terminal("Errors are global relative Frobenius errors; POD and CAE use the same raw-field metric.")
                terminal("Dimension | POD val. | CAE val. | POD test | CAE test | POD storage")
                terminal("-" * 94)
                for i, dimension in enumerate(comparison_dimensions):
                    cae_test_at_dimension = (
                        cae_test_error if dimension == selected_latent_dim else float("nan")
                    )
                    pod_storage_ratio = float("nan")
                    if np.isfinite(pod_test_curve[i]):
                        spatial_dofs = int(np.prod(sample_shape))
                        original_values = spatial_dofs * n_train
                        stored_values = (
                            spatial_dofs
                            + spatial_dofs * int(dimension)
                            + int(dimension) * n_train
                        )
                        pod_storage_ratio = original_values / stored_values
                    terminal(
                        f"{dimension:9d} | {pod_validation_curve[i]:.6e} | "
                        f"{cae_validation_curve[i]:.6e} | {pod_test_curve[i]:.6e} | "
                        f"{cae_test_at_dimension:.6e} | {pod_storage_ratio:.3f}x"
                    )

                save_dimension_comparison(
                    name=name,
                    dimensions=comparison_dimensions,
                    pod_validation_errors=pod_validation_curve,
                    cae_validation_errors=cae_validation_curve,
                    pod_test_errors=pod_test_curve,
                    selected_latent_dim=selected_latent_dim,
                    cae_test_error=cae_test_error,
                    n_spatial_dofs=int(np.prod(sample_shape)),
                    n_training_snapshots=n_train,
                    output_dir=output_dir,
                )

            del selected_result["model"]
            del selected_result
            gc.collect()

    finally:
        if temporary_cae_file is not None and temporary_cae_file.exists():
            temporary_cae_file.unlink()
            terminal(f"Removed temporary CAE input : {temporary_cae_file}")

    terminal(f"Finished dataset: {name}")
    terminal()
    terminal("All configured experiments completed.")


# ============================================================
# MAIN
# ============================================================

def main():
    for dataset in DATASETS:
        output_dir = OUTPUT_DIRECTORY / dataset["name"]
        output_dir.mkdir(parents=True, exist_ok=True)
        log_file = output_dir / dataset["log"]
        dataset["output_dir"] = output_dir

        with LogFile(log_file) as log:
            old_stdout = sys.stdout
            old_stderr = sys.stderr

            try:
                sys.stdout = log
                sys.stderr = log
                print("AE646 POD / CAE EXPERIMENT LOG")
                print("=" * 80)
                print(f"Log file : {log_file.resolve()}\n")

                run_experiment(dataset=dataset)

                print("\n" + "=" * 80)
                print("EXPERIMENT COMPLETED SUCCESSFULLY")
                print("=" * 80)

            except Exception as exc:
                print("\n" + "=" * 80)
                print("EXPERIMENT FAILED")
                print("=" * 80)
                print(f"Exception type    : {type(exc).__name__}")
                print(f"Exception message : {exc}\n")
                print("TRACEBACK\n" + "-" * 80)
                traceback.print_exc()
                log.flush()

                sys.stdout = old_stdout
                sys.stderr = old_stderr
                terminal(f"Experiment failed. Full log: {log_file.resolve()}")
                raise SystemExit(1)

            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr

    terminal(f"Experiment finished. Full log: {log_file.resolve()}")


if __name__ == "__main__":
    main()
