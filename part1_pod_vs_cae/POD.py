#!/usr/bin/env python3

"""
Proper Orthogonal Decomposition (POD) for CFD snapshot data.

Input file convention
---------------------
The input dataset is a NumPy array with shape

    (n_snapshots, nx, ny, n_channels)

Each snapshot therefore has its physical two-dimensional grid and its
channels explicitly represented in the file.

POD itself operates on a two-dimensional snapshot matrix, so the loader
flattens each structured snapshot internally to

    (n_channels * nx * ny, n_snapshots)

before the SVD.  The user does not need to create or supply this matrix
manually.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import svd


# ============================================================
# POD result
# ============================================================

@dataclass
class PODResult:
    mean: np.ndarray
    modes: np.ndarray
    singular_values: np.ndarray
    eigenvalues: np.ndarray
    energy_fraction: np.ndarray
    cumulative_energy: np.ndarray
    # Populated by run_pod(); compute_pod() leaves these as None.
    selected_modes: int | None = None
    test_error: float | None = None
    test_mean_snapshot_error: float | None = None
    test_max_snapshot_error: float | None = None
    test_reconstruction: np.ndarray | None = None
    # Optional equal-dimension reconstruction curve on the evaluation split.
    # Errors are NaN when a requested dimension exceeds the available POD rank.
    comparison_mode_counts: np.ndarray | None = None
    comparison_mode_errors: np.ndarray | None = None


# ============================================================
# Compute POD
# ============================================================

def compute_pod(
    snapshots: np.ndarray,
    center: bool = True,
) -> PODResult:
    """
    Compute the POD basis using SVD.

    Parameters
    ----------
    snapshots : ndarray
        Snapshot matrix with shape:

            (n_dofs, n_snapshots)

    center : bool
        If True, subtract the temporal mean before computing POD.

    Returns
    -------
    PODResult
        Contains the complete available POD basis.

    Notes
    -----
    We intentionally compute ALL available modes here.

    The number of retained modes for reconstruction is chosen
    later. This prevents the common mistake of requesting, for
    example, the 101st mode after only storing 100 modes.
    """

    X = np.asarray(snapshots, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError(
            f"snapshots must be a 2D array, got shape {X.shape}"
        )

    n_dofs, n_snapshots = X.shape

    if n_dofs == 0:
        raise ValueError("snapshots contains zero spatial DOFs.")

    if n_snapshots == 0:
        raise ValueError("snapshots contains zero snapshots.")

    # --------------------------------------------------------
    # Mean field
    # --------------------------------------------------------

    if center:
        mean = np.mean(X, axis=1)
    else:
        mean = np.zeros(n_dofs, dtype=X.dtype)

    # --------------------------------------------------------
    # Fluctuation matrix
    # --------------------------------------------------------

    X_fluct = X - mean[:, None]

    # --------------------------------------------------------
    # SVD
    #
    # X_fluct = U @ diag(S) @ VT
    #
    # full_matrices=False gives only the mathematically useful
    # min(n_dofs, n_snapshots) singular vectors.
    # --------------------------------------------------------

    U, S, VT = svd(
        X_fluct,
        full_matrices=False,
        lapack_driver="gesdd",
    )

    # --------------------------------------------------------
    # POD eigenvalues
    #
    # The normalization by (N - 1) does not affect the relative
    # energy fractions, but gives the usual covariance-based
    # eigenvalue definition.
    # --------------------------------------------------------

    if n_snapshots > 1:
        eigenvalues = S**2 / (n_snapshots - 1)
    else:
        eigenvalues = S**2

    # --------------------------------------------------------
    # Modal energy
    # --------------------------------------------------------

    total_energy = np.sum(eigenvalues)

    if total_energy > 0.0:
        energy_fraction = eigenvalues / total_energy
        cumulative_energy = np.cumsum(energy_fraction)
    else:
        # Completely constant dataset after mean subtraction.
        energy_fraction = np.zeros_like(eigenvalues)
        cumulative_energy = np.zeros_like(eigenvalues)

    return PODResult(
        mean=mean,
        modes=U,
        singular_values=S,
        eigenvalues=eigenvalues,
        energy_fraction=energy_fraction,
        cumulative_energy=cumulative_energy,
    )


# ============================================================
# Number of modes for target energy
# ============================================================

def modes_for_energy(
    pod: PODResult,
    target: float,
) -> int:
    """
    Return the smallest number of POD modes whose cumulative
    energy reaches the requested target.

    Parameters
    ----------
    pod : PODResult
        POD result containing the COMPLETE spectrum.

    target : float
        Desired energy fraction.

        Example:
            0.90 -> 90%
            0.99 -> 99%
            0.999 -> 99.9%

    Returns
    -------
    int
        Number of required modes.
    """

    if not 0.0 < target <= 1.0:
        raise ValueError(
            f"target must satisfy 0 < target <= 1, got {target}"
        )

    if len(pod.cumulative_energy) == 0:
        raise ValueError("POD spectrum is empty.")

    # If all fluctuations are zero, there is technically no
    # energetic mode to retain.
    if pod.cumulative_energy[-1] == 0.0:
        return 0

    n_modes = int(
        np.searchsorted(
            pod.cumulative_energy,
            target,
            side="left",
        )
        + 1
    )

    return n_modes


# ============================================================
# POD projection
# ============================================================

def project_pod(
    snapshots: np.ndarray,
    pod: PODResult,
    n_modes: int | None = None,
) -> np.ndarray:
    """
    Project snapshots onto the POD basis.

    Parameters
    ----------
    snapshots : ndarray
        Shape = (n_dofs, n_snapshots)

    pod : PODResult
        POD result.

    n_modes : int or None
        Number of POD modes to use.

        None -> use all modes.

    Returns
    -------
    coefficients : ndarray
        Shape = (n_modes, n_snapshots)
    """

    X = np.asarray(snapshots, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError(
            f"snapshots must be 2D, got shape {X.shape}"
        )

    if X.shape[0] != pod.modes.shape[0]:
        raise ValueError(
            "Snapshot spatial dimension does not match POD basis."
        )

    max_modes = pod.modes.shape[1]

    if n_modes is None:
        n_modes = max_modes

    if not 0 <= n_modes <= max_modes:
        raise ValueError(
            f"n_modes must be between 0 and {max_modes}, got {n_modes}"
        )

    if n_modes == 0:
        return np.empty(
            (0, X.shape[1]),
            dtype=np.float64,
        )

    fluct = X - pod.mean[:, None]

    modes = pod.modes[:, :n_modes]

    # Since the POD modes are orthonormal:
    #
    # a = Phi^T (X - mean)

    coefficients = modes.T @ fluct

    return coefficients


# ============================================================
# Reconstruction
# ============================================================

def reconstruct_pod(
    coefficients: np.ndarray,
    pod: PODResult,
    n_modes: int | None = None,
) -> np.ndarray:
    """
    Reconstruct snapshots from POD coefficients.

    Parameters
    ----------
    coefficients : ndarray
        POD coefficients.

    pod : PODResult
        POD basis.

    n_modes : int or None
        Number of modes to use.

        None -> infer from coefficient matrix.

    Returns
    -------
    reconstruction : ndarray
        Shape = (n_dofs, n_snapshots)
    """

    coefficients = np.asarray(
        coefficients,
        dtype=np.float64,
    )

    if coefficients.ndim != 2:
        raise ValueError(
            f"coefficients must be 2D, got shape {coefficients.shape}"
        )

    max_modes = pod.modes.shape[1]

    if n_modes is None:
        n_modes = coefficients.shape[0]

    if not 0 <= n_modes <= max_modes:
        raise ValueError(
            f"n_modes must be between 0 and {max_modes}, got {n_modes}"
        )

    if coefficients.shape[0] < n_modes:
        raise ValueError(
            "Coefficient matrix contains fewer modes than requested."
        )

    if n_modes == 0:
        return np.repeat(
            pod.mean[:, None],
            coefficients.shape[1],
            axis=1,
        )

    modes = pod.modes[:, :n_modes]
    coeff = coefficients[:n_modes, :]

    reconstruction = (
        pod.mean[:, None]
        + modes @ coeff
    )

    return reconstruction


# ============================================================
# Direct truncated reconstruction
# ============================================================

def truncate_and_reconstruct(
    snapshots: np.ndarray,
    pod: PODResult,
    n_modes: int,
) -> np.ndarray:
    """
    Project and reconstruct snapshots using the first n_modes.

    This is equivalent to:

        coefficients = Phi_r^T (X - mean)

        X_r = mean + Phi_r coefficients

    Parameters
    ----------
    snapshots : ndarray
        Original snapshot matrix.

    pod : PODResult
        Complete POD result.

    n_modes : int
        Number of modes to retain.

    Returns
    -------
    reconstruction : ndarray
    """

    max_modes = pod.modes.shape[1]

    if not 0 <= n_modes <= max_modes:
        raise ValueError(
            f"n_modes must be between 0 and {max_modes}, got {n_modes}"
        )

    X = np.asarray(snapshots, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError(
            f"snapshots must be 2D, got shape {X.shape}"
        )

    if X.shape[0] != pod.modes.shape[0]:
        raise ValueError(
            "Snapshot spatial dimension does not match POD basis."
        )

    # Zero modes -> only mean field.
    if n_modes == 0:
        return np.repeat(
            pod.mean[:, None],
            X.shape[1],
            axis=1,
        )

    fluct = X - pod.mean[:, None]

    modes = pod.modes[:, :n_modes]

    coefficients = modes.T @ fluct

    reconstruction = (
        pod.mean[:, None]
        + modes @ coefficients
    )

    return reconstruction


# ============================================================
# Global relative L2 / Frobenius error
# ============================================================

def relative_l2_error(
    original: np.ndarray,
    reconstructed: np.ndarray,
) -> float:
    """
    Relative Frobenius norm error over the full dataset:

        ||X - X_rec||_F / ||X||_F
    """

    original = np.asarray(original)
    reconstructed = np.asarray(reconstructed)

    if original.shape != reconstructed.shape:
        raise ValueError(
            "original and reconstructed must have the same shape."
        )

    numerator = np.linalg.norm(
        original - reconstructed
    )

    denominator = np.linalg.norm(
        original
    )

    if denominator == 0.0:
        return 0.0

    return numerator / denominator


# ============================================================
# Relative reconstruction error versus retained POD dimension
# ============================================================

def relative_error_vs_modes(
    original: np.ndarray,
    pod: PODResult,
    mode_counts,
) -> np.ndarray:
    """
    Compute global relative Frobenius reconstruction error for several ranks.

    The POD mean and modes must already have been fitted on the fitting data.
    ``original`` is only projected onto that fixed basis. The metric is

        ||X - (mean + Phi_M Phi_M^T (X - mean))||_F / ||X||_F.

    The projection residual is evaluated from the captured modal coefficient
    energy, avoiding formation of a full reconstructed CFD dataset for every M.
    Counts larger than the available POD rank are returned as NaN.
    """
    X = np.asarray(original, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"original must be a 2D snapshot matrix, got {X.shape}.")
    if X.shape[0] != pod.modes.shape[0]:
        raise ValueError("Evaluation data spatial dimension does not match POD basis.")

    raw_counts = np.asarray(list(mode_counts))
    if raw_counts.ndim != 1:
        raise ValueError("mode_counts must be a one-dimensional sequence.")
    if not np.issubdtype(raw_counts.dtype, np.integer):
        try:
            numeric_counts = raw_counts.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("mode_counts must contain integers.") from exc
        if not np.all(np.isfinite(numeric_counts)) or not np.all(numeric_counts == np.floor(numeric_counts)):
            raise ValueError("mode_counts must contain finite integers.")
        counts = numeric_counts.astype(np.int64)
    else:
        counts = raw_counts.astype(np.int64, copy=False)
    if np.any(counts < 0):
        raise ValueError("mode_counts cannot contain negative values.")

    errors = np.full(len(counts), np.nan, dtype=np.float64)
    max_available = pod.modes.shape[1]
    valid_positions = np.flatnonzero(counts <= max_available)
    if valid_positions.size == 0:
        return errors

    max_requested = int(np.max(counts[valid_positions]))
    fluctuation = X - pod.mean[:, None]
    denominator = np.linalg.norm(X)
    if denominator == 0.0:
        errors[valid_positions] = 0.0
        return errors

    fluctuation_norm_squared = float(np.sum(fluctuation * fluctuation, dtype=np.float64))
    if max_requested == 0:
        captured_energy = np.zeros(1, dtype=np.float64)
    else:
        coefficients = pod.modes[:, :max_requested].T @ fluctuation
        modal_energy = np.sum(coefficients * coefficients, axis=1, dtype=np.float64)
        captured_energy = np.concatenate(([0.0], np.cumsum(modal_energy)))

    for position in valid_positions:
        count = int(counts[position])
        residual_squared = fluctuation_norm_squared - captured_energy[count]
        # Projection energy cannot exceed fluctuation energy in exact
        # arithmetic; clip tiny negative round-off at the zero boundary.
        residual_squared = max(residual_squared, 0.0)
        errors[position] = np.sqrt(residual_squared) / denominator

    return errors


# ============================================================
# Snapshot-wise relative errors
# ============================================================

def snapshot_relative_errors(
    original: np.ndarray,
    reconstructed: np.ndarray,
) -> np.ndarray:
    """
    Compute relative L2 error for every snapshot.
    """

    original = np.asarray(original)
    reconstructed = np.asarray(reconstructed)

    if original.shape != reconstructed.shape:
        raise ValueError(
            "original and reconstructed must have the same shape."
        )

    n_snapshots = original.shape[1]

    errors = np.empty(
        n_snapshots,
        dtype=np.float64,
    )

    for i in range(n_snapshots):

        original_norm = np.linalg.norm(
            original[:, i]
        )

        if original_norm == 0.0:
            errors[i] = 0.0
        else:
            errors[i] = (
                np.linalg.norm(
                    original[:, i] - reconstructed[:, i]
                )
                / original_norm
            )

    return errors


# ============================================================
# Print POD spectrum
# ============================================================

def print_pod_spectrum(
    pod: PODResult,
    n_modes: int = 10,
) -> None:
    """
    Print the first n POD modes and their energy fractions.
    """

    n = min(
        n_modes,
        len(pod.energy_fraction),
    )

    print()
    print("POD spectrum")
    print("-" * 60)

    for i in range(n):

        print(
            f"Mode {i + 1:4d}: "
            f"energy = {pod.energy_fraction[i]:.6e}, "
            f"cumulative = {pod.cumulative_energy[i]:.6f}"
        )


# ============================================================
# DATA LOADING
# ============================================================

def _validate_snapshot_array(data, source="input") -> np.ndarray:
    """Validate and convert snapshots shaped (n_snapshots, nx, ny, channels)."""

    try:
        data = np.asarray(data)
        # CFD snapshot fields are real-valued. Preserve float32 inputs here to
        # avoid an unnecessary full 4-D float64 copy; the flattened POD matrix
        # is promoted to float64 in snapshot_array_to_matrix().
        if not np.issubdtype(data.dtype, np.number):
            data = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} could not be converted to a numeric array.") from exc

    if np.iscomplexobj(data):
        raise ValueError(f"{source} contains complex values; POD input must be real-valued.")

    if data.ndim != 4:
        raise ValueError(
            f"{source} must have shape (n_snapshots, nx, ny, n_channels); "
            f"got shape {data.shape}."
        )

    n_snapshots, nx, ny, n_channels = data.shape
    if n_snapshots == 0:
        raise ValueError(f"{source} contains zero snapshots.")
    if nx == 0 or ny == 0:
        raise ValueError(f"{source} contains an empty spatial dimension.")
    if n_channels == 0:
        raise ValueError(f"{source} contains zero channels.")
    if not np.isfinite(data).all():
        raise ValueError(f"{source} contains NaN or infinite values.")

    return data


def _load_snapshot_array(input_file) -> np.ndarray:
    """Load a .npy/.npz CFD dataset with shape (snapshots, nx, ny, channels)."""

    path = Path(input_file)
    suffix = path.suffix.lower()

    if suffix == ".npy":
        data = np.load(path)
    elif suffix == ".npz":
        with np.load(path) as archive:
            if "X" in archive.files:
                data = archive["X"]
            elif len(archive.files) == 1:
                data = archive[archive.files[0]]
            else:
                raise ValueError(
                    f"{path} contains multiple arrays. "
                    "Store the snapshot array under key 'X'."
                )
    else:
        raise ValueError(
            "POD input must be a .npy or .npz NumPy array with shape "
            "(n_snapshots, nx, ny, n_channels)."
        )

    return _validate_snapshot_array(data, source=str(path))


def _coerce_snapshot_input(snapshot_input, source="input") -> np.ndarray:
    """Accept either a snapshot array or a path to a .npy/.npz file."""

    if isinstance(snapshot_input, (str, Path)):
        return _load_snapshot_array(snapshot_input)
    return _validate_snapshot_array(snapshot_input, source=source)


def snapshot_array_to_matrix(data: np.ndarray) -> np.ndarray:
    """
    Flatten structured snapshots into a POD matrix.

    Input shape : (n_snapshots, nx, ny, n_channels)
    Output shape: (n_channels * nx * ny, n_snapshots)
    """

    data = _validate_snapshot_array(data, source="snapshot data")
    n_snapshots, nx, ny, n_channels = data.shape

    # (snapshots, nx, ny, channels)
    # -> (channels, nx, ny, snapshots)
    # -> (channels*nx*ny, snapshots)
    return np.ascontiguousarray(
        data.transpose(3, 1, 2, 0), dtype=np.float64
    ).reshape(n_channels * nx * ny, n_snapshots)


def load_snapshots(input_file) -> np.ndarray:
    """Load a snapshot file and return its flattened 2-D POD matrix."""

    return snapshot_array_to_matrix(_load_snapshot_array(input_file))


# ============================================================
# HIGH-LEVEL POD RUNNER
# ============================================================

def run_pod(
    input_file,
    test_input_file=None,
    target_energy: float = 0.99,
    spectrum_modes: int = 15,
    center: bool = True,
    print_results: bool = True,
    plot: bool = False,
    comparison_mode_counts=None,
) -> PODResult:
    """
    Build the POD basis using TRAINING snapshots only.

    ``input_file`` is the training input (a .npy/.npz path or a 4-D array).
    If ``test_input_file`` is supplied, it is only projected onto the basis
    computed from the training data. It is never used to calculate the mean,
    SVD, singular values, eigenvalues, energy fractions, or retained mode count.

    The number of modes is selected from the *training* cumulative energy.
    The test reconstruction error is then evaluated using that frozen basis
    and the training mean.

    Returns the training-only PODResult for compatibility with the lower-level
    POD API. When an evaluation input is supplied, the result also contains the
    selected mode count, its reconstruction errors, and its reconstruction.
    If ``comparison_mode_counts`` is given, global relative errors are also
    evaluated at each requested rank using the same frozen training-only basis.
    """

    del plot  # Kept in the interface so the master script has a uniform API.

    train_data = _coerce_snapshot_input(input_file, source="training input")
    n_train, nx, ny, n_channels = train_data.shape
    X_train = snapshot_array_to_matrix(train_data)

    test_data = None
    X_test = None
    if test_input_file is not None:
        test_data = _coerce_snapshot_input(test_input_file, source="test input")
        if test_data.shape[1:] != train_data.shape[1:]:
            raise ValueError(
                "Training and test datasets must have identical spatial and channel "
                f"dimensions; got train {train_data.shape[1:]} and "
                f"test {test_data.shape[1:]}."
            )
        X_test = snapshot_array_to_matrix(test_data)

    if print_results:
        print()
        print("=" * 60)
        print("POD ANALYSIS (TRAINING-ONLY BASIS)")
        print("=" * 60)
        print(f"Training input            : {input_file if isinstance(input_file, (str, Path)) else '<in-memory array>'}")
        if test_input_file is not None:
            print(f"Test input                 : {test_input_file if isinstance(test_input_file, (str, Path)) else '<in-memory array>'}")
        print(f"Training array shape       : {train_data.shape}")
        if test_data is not None:
            print(f"Test array shape           : {test_data.shape}")
        print(f"Grid shape                 : ({nx}, {ny})")
        print(f"Number of channels         : {n_channels}")
        print(f"Number of spatial DOFs     : {X_train.shape[0]:,}")
        print(f"Training snapshots         : {X_train.shape[1]:,}")
        if X_test is not None:
            print(f"Test snapshots             : {X_test.shape[1]:,}")
        print(f"Training POD matrix shape  : {X_train.shape}")
        if X_test is not None:
            print(f"Test projection matrix     : {X_test.shape}")

    # CRITICAL: the decomposition sees X_train only.
    pod = compute_pod(X_train, center=center)
    n_modes = modes_for_energy(pod, target_energy)
    pod.selected_modes = n_modes

    # Evaluate the held-out snapshots regardless of whether console output is
    # enabled. Only the already-computed training mean/modes are used here.
    test_snapshot_errors = None
    if X_test is not None:
        X_test_rec = truncate_and_reconstruct(X_test, pod, n_modes)
        pod.test_error = float(relative_l2_error(X_test, X_test_rec))
        test_snapshot_errors = snapshot_relative_errors(X_test, X_test_rec)
        pod.test_mean_snapshot_error = float(np.mean(test_snapshot_errors))
        pod.test_max_snapshot_error = float(np.max(test_snapshot_errors))
        # The main driver saves this held-out reconstruction. Retain it here so
        # it does not need to form a second copy of the test POD matrix.
        pod.test_reconstruction = X_test_rec

        if comparison_mode_counts is not None:
            requested_counts = list(comparison_mode_counts)
            pod.comparison_mode_errors = relative_error_vs_modes(
                X_test, pod, requested_counts
            )
            pod.comparison_mode_counts = np.asarray(
                requested_counts, dtype=np.int64
            )

    if print_results:
        print_pod_spectrum(pod, n_modes=spectrum_modes)

        print()
        print("Required modes (training spectrum only)")
        print("-" * 60)

        for target in (0.90, 0.95, 0.99, 0.999):
            n_required = modes_for_energy(pod, target)
            print(
                f"{target * 100:7.2f}% training energy : "
                f"{n_required:4d} modes"
            )

        # Compute the global training reconstruction error from the discarded
        # singular values. This is algebraically identical to reconstructing
        # every training snapshot, but avoids another full-size matrix.
        discarded_singular_values = pod.singular_values[n_modes:]
        train_residual_norm = np.linalg.norm(discarded_singular_values)
        train_data_norm = np.linalg.norm(X_train)
        train_error = (
            train_residual_norm / train_data_norm if train_data_norm else 0.0
        )

        print()
        print(
            f"Using {n_modes} modes for "
            f"{target_energy * 100:.2f}% training-energy target."
        )
        print(f"Training relative reconstruction error: {train_error:.6e}")
        print(f"POD mode matrix shape                 : {pod.modes[:, :n_modes].shape}")
        print(f"Training coefficient matrix shape     : ({n_modes}, {X_train.shape[1]})")

        if X_test is not None:
            print()
            print("HELD-OUT TEST EVALUATION")
            print("-" * 60)
            print(f"POD modes selected from training data : {n_modes}")
            print(f"Test relative reconstruction error    : {pod.test_error:.6e}")
            print(f"Test mean snapshot error              : {pod.test_mean_snapshot_error:.6e}")
            print(f"Test maximum snapshot error           : {pod.test_max_snapshot_error:.6e}")

        # Preserve the original storage/compression estimate, now explicitly
        # based on the training matrix used to compute the POD basis.
        original_values = X_train.shape[0] * X_train.shape[1]
        compressed_values = (
            X_train.shape[0]
            + X_train.shape[0] * n_modes
            + n_modes * X_train.shape[1]
        )
        compression_ratio = (
            original_values / compressed_values if compressed_values else np.inf
        )
        print(f"Training original values              : {original_values:,}")
        print(f"Training POD representation values   : {compressed_values:,}")
        print(f"Training effective compression ratio : {compression_ratio:.2f}x")

    return pod


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run POD analysis on a snapshot matrix."
    )
    parser.add_argument("input_file", help="Input X file")
    parser.add_argument("--test-file", default=None, help="Optional held-out test .npy/.npz file")
    parser.add_argument("--target-energy", type=float, default=0.99)
    args = parser.parse_args()

    run_pod(
        args.input_file,
        test_input_file=args.test_file,
        target_energy=args.target_energy,
    )
