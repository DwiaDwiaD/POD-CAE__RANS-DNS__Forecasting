#!/usr/bin/env python3
"""Full-field convolutional autoencoder based on Guérin et al. (2026), Fig. 7.

Drop-in replacement for the existing CAE_tt.py interface.

Input
-----
.npy / .npz array shaped (n_snapshots, nx, ny, n_channels).
Each complete field is one training example. There is NO patching or domain
splitting. The network accepts arbitrary positive nx and ny; inputs are padded
on the high-index sides to multiples of eight inside the model and cropped
back to their original dimensions after decoding.

Encoder topology visible in Fig. 7
----------------------------------
For the paper's 64 x 32 x 4 example:
    64x32x4   -> Conv(32), stride 1 -> 64x32x32
    64x32x32  -> Conv(32), stride 1 -> 64x32x32
    64x32x32  -> Conv(32), stride 1 -> 64x32x32
    64x32x32  -> Conv(32), stride 2 -> 32x16x32
    32x16x32  -> Conv(64), stride 2 -> 16x8x64
    16x8x64   -> Conv(128), stride 2 -> 8x4x128
    Flatten: 4096 -> Dense(500) -> latent_dim

The channel counts, placement of the three stride-2 convolutions, flattened
size for the paper's illustrated input, and 500-unit dense layer follow Fig. 7.
The dense input size is calculated from the actual grid, so full 128 x 96 fields
are represented by a 16 x 12 x 128 feature tensor before flattening. The
article preview does not expose all implementation details (e.g. exact
activations, normalization layers, padding convention, and decoder layer
specification). ELU + BatchNorm and the mirrored decoder below are explicit
implementation choices, not claims about undisclosed details.

Data separation
---------------
The outer train/test split is performed at the original snapshot level.
Validation indices must be drawn from the outer training indices. Only fitting
snapshots determine the normalizer and gradient updates. Validation snapshots
are used for learning-rate scheduling, early stopping, and checkpoint
selection. Test snapshots are held as raw CPU tensors until
`evaluate_cae_test()` is explicitly called, normally after final refitting.

Public interface retained
-------------------------
load_snapshots, FieldNormalizer, ConvAutoencoder, relative_l2_error,
snapshot_relative_errors, channel_relative_l2_errors, train_autoencoder,
make_train_validation_split, refit_cae_on_full_training,
evaluate_cae_test, and run_cae.
"""
from __future__ import annotations

from pathlib import Path
import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# -----------------------------------------------------------------------------
# DEFAULTS
# -----------------------------------------------------------------------------
DEFAULT_N_CHANNELS = 4
DEFAULT_KERNEL_SIZE = 3
DEFAULT_LATENT_DIM = 50
DEFAULT_DENSE_DIM = 500
# Legacy names retained for main_tt.py imports; Fig. 7 fixes these widths.
DEFAULT_ENC_CHANNELS_1 = 32
DEFAULT_ENC_CHANNELS_2 = 32
DEFAULT_ENC_CHANNELS_3 = 32
DEFAULT_ENC_CHANNELS_4 = 64
DEFAULT_BATCH_SIZE = 8  # Full 128 x 96 fields use more activation memory than paper-sized patches.
DEFAULT_EPOCHS = 1000
DEFAULT_LEARNING_RATE = 1.0e-3
DEFAULT_WEIGHT_DECAY = 1.0e-5
DEFAULT_TRAIN_FRACTION = 0.8
DEFAULT_VALIDATION_FRACTION = 0.1
DEFAULT_EARLY_STOPPING_PATIENCE = 30
ENCODER_CHANNELS = (32, 32, 32, 32, 64, 128)
DOWNSAMPLE_FACTOR = 8
SEED = 42
VALIDATION_SEED = SEED + 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# -----------------------------------------------------------------------------
# DATA LOADING AND NORMALIZATION
# -----------------------------------------------------------------------------
def load_snapshots(input_file) -> tuple[np.ndarray, tuple[int, int], int]:
    """Load finite snapshots shaped (N, nx, ny, C); no grid-size restriction."""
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
                raise ValueError("For a multi-array .npz file, store the input under key 'X'.")
    else:
        raise ValueError("CAE input must be a .npy or .npz NumPy array.")

    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 4:
        raise ValueError(
            "Expected input shaped (n_snapshots, nx, ny, n_channels); "
            f"received {data.shape}."
        )
    n, nx, ny, channels = data.shape
    if min(n, nx, ny, channels) < 1:
        raise ValueError(f"Input has an empty dimension: {data.shape}.")
    if not np.isfinite(data).all():
        raise ValueError("Input contains NaN or infinite values.")
    return data, (nx, ny), channels


def _to_channel_first(data: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(data, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(data.transpose(0, 3, 1, 2)))
    if data.ndim != 4:
        raise ValueError("Expected a 4-D channel-first tensor shaped (N,C,nx,ny).")
    return data.contiguous()


class FieldNormalizer:
    """Train-only channel centering with one common RMS scale.

    `mean` and `std` retain their names for compatibility with the existing
    driver. The mean is channel-wise; std is a single common scale across all
    centred channels and spatial locations. The normalizer is fitted only on
    fitting data in the validation run, and on all outer-training data at refit.
    """

    def __init__(self):
        self.mean: Optional[torch.Tensor] = None
        self.std: Optional[torch.Tensor] = None

    def fit(self, x: torch.Tensor):
        if x.ndim != 4:
            raise ValueError("Normalizer expects (N,C,nx,ny) data.")
        if len(x) == 0:
            raise ValueError("Cannot fit the normalizer on an empty tensor.")
        self.mean = x.mean(dim=(0, 2, 3), keepdim=True)
        centered = x - self.mean
        scale = torch.sqrt(torch.mean(centered.square()))
        self.std = torch.where(
            scale > 1.0e-12, scale, torch.ones_like(scale)
        ).reshape(1, 1, 1, 1)

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            raise RuntimeError("Call fit() before transform().")
        return (x - self.mean) / self.std

    def inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            raise RuntimeError("Call fit() before inverse_transform().")
        return x * self.std + self.mean


# -----------------------------------------------------------------------------
# FULL-FIELD CONVOLUTIONAL AUTOENCODER
# -----------------------------------------------------------------------------
class ConvAutoencoder(nn.Module):
    """Full-field CAE using the convolutional encoder progression in Fig. 7.

    Inputs may have any positive spatial dimensions. Internally, the right and
    bottom edges are replicate-padded to multiples of 8 so that the three
    stride-2 convolutions and three mirrored transposed convolutions invert
    cleanly. The returned reconstruction is cropped to the original grid.

    Legacy channel arguments are accepted by the constructor for compatibility
    with older driver calls; the Fig. 7 channel sequence is fixed and they are
    intentionally not used.
    """

    def __init__(
        self,
        grid_shape: tuple[int, int],
        in_channels: int,
        latent_dim: int,
        kernel_size: int = DEFAULT_KERNEL_SIZE,
        enc_channels_1: int = 32,
        enc_channels_2: int = 32,
        enc_channels_3: int = 32,
        enc_channels_4: int = 64,
        dense_dim: int = DEFAULT_DENSE_DIM,
    ):
        super().__init__()
        del enc_channels_1, enc_channels_2, enc_channels_3, enc_channels_4
        nx, ny = map(int, grid_shape)
        if nx < 1 or ny < 1:
            raise ValueError(f"Grid dimensions must be positive; got {grid_shape}.")
        if in_channels < 1 or latent_dim < 1:
            raise ValueError("in_channels and latent_dim must be positive.")
        if kernel_size != 3:
            raise ValueError("The Fig. 7 convolutional topology uses 3 x 3 kernels.")
        if dense_dim != DEFAULT_DENSE_DIM:
            raise ValueError(f"The Fig. 7 dense-layer width is fixed at {DEFAULT_DENSE_DIM}.")

        self.grid_shape = (nx, ny)
        self.padded_shape = (
            ((nx + DOWNSAMPLE_FACTOR - 1) // DOWNSAMPLE_FACTOR) * DOWNSAMPLE_FACTOR,
            ((ny + DOWNSAMPLE_FACTOR - 1) // DOWNSAMPLE_FACTOR) * DOWNSAMPLE_FACTOR,
        )
        self.in_channels = int(in_channels)
        self.latent_dim = int(latent_dim)
        self.dense_dim = int(dense_dim)
        self.feature_shape = (
            128,
            self.padded_shape[0] // DOWNSAMPLE_FACTOR,
            self.padded_shape[1] // DOWNSAMPLE_FACTOR,
        )
        self.flattened_size = int(np.prod(self.feature_shape))
        self.kernel_size = 3

        # Encoder: three full-resolution convolutions, then three stride-2
        # convolutions. This reproduces the spatial/channel sequence in Fig. 7.
        self.enc_conv1 = nn.Conv2d(in_channels, 32, 3, stride=1, padding=1)
        self.enc_bn1 = nn.BatchNorm2d(32)
        self.enc_conv2 = nn.Conv2d(32, 32, 3, stride=1, padding=1)
        self.enc_bn2 = nn.BatchNorm2d(32)
        self.enc_conv3 = nn.Conv2d(32, 32, 3, stride=1, padding=1)
        self.enc_bn3 = nn.BatchNorm2d(32)
        self.enc_conv4 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.enc_bn4 = nn.BatchNorm2d(32)
        self.enc_conv5 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.enc_bn5 = nn.BatchNorm2d(64)
        self.enc_conv6 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.enc_bn6 = nn.BatchNorm2d(128)

        self.encoder_fc = nn.Sequential(
            nn.Linear(self.flattened_size, dense_dim),
            nn.ELU(inplace=True),
            nn.Linear(dense_dim, latent_dim),
        )
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, dense_dim),
            nn.ELU(inplace=True),
            nn.Linear(dense_dim, self.flattened_size),
            nn.ELU(inplace=True),
        )

        # Mirrored decoder: three x2 upsampling stages followed by the three
        # full-resolution convolutional stages.
        self.dec_up1 = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)
        self.dec_bn1 = nn.BatchNorm2d(64)
        self.dec_up2 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.dec_bn2 = nn.BatchNorm2d(32)
        self.dec_up3 = nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1)
        self.dec_bn3 = nn.BatchNorm2d(32)
        self.dec_conv4 = nn.Conv2d(32, 32, 3, stride=1, padding=1)
        self.dec_bn4 = nn.BatchNorm2d(32)
        self.dec_conv5 = nn.Conv2d(32, 32, 3, stride=1, padding=1)
        self.dec_bn5 = nn.BatchNorm2d(32)
        self.dec_conv6 = nn.Conv2d(32, in_channels, 3, stride=1, padding=1)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _pad_input(self, x: torch.Tensor) -> torch.Tensor:
        nx, ny = x.shape[-2:]
        pad_bottom = self.padded_shape[0] - nx
        pad_right = self.padded_shape[1] - ny
        if pad_bottom == 0 and pad_right == 0:
            return x
        return F.pad(x, (0, pad_right, 0, pad_bottom), mode="replicate")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self._pad_input(x)
        x = F.elu(self.enc_bn1(self.enc_conv1(x)))
        x = F.elu(self.enc_bn2(self.enc_conv2(x)))
        x = F.elu(self.enc_bn3(self.enc_conv3(x)))
        x = F.elu(self.enc_bn4(self.enc_conv4(x)))
        x = F.elu(self.enc_bn5(self.enc_conv5(x)))
        x = F.elu(self.enc_bn6(self.enc_conv6(x)))
        return self.encoder_fc(torch.flatten(x, start_dim=1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = self.decoder_fc(z).view(-1, *self.feature_shape)
        x = F.elu(self.dec_bn1(self.dec_up1(x)))
        x = F.elu(self.dec_bn2(self.dec_up2(x)))
        x = F.elu(self.dec_bn3(self.dec_up3(x)))
        x = F.elu(self.dec_bn4(self.dec_conv4(x)))
        x = F.elu(self.dec_bn5(self.dec_conv5(x)))
        x = self.dec_conv6(x)  # Linear output; no clipping.
        nx, ny = self.grid_shape
        return x[..., :nx, :ny]

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return self.decode(z), z


# -----------------------------------------------------------------------------
# METRICS
# -----------------------------------------------------------------------------
def relative_l2_error(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    numerator = torch.linalg.vector_norm(original - reconstructed)
    denominator = torch.linalg.vector_norm(original)
    return 0.0 if denominator.item() == 0.0 else float((numerator / denominator).item())


def snapshot_relative_errors(original: torch.Tensor, reconstructed: torch.Tensor) -> np.ndarray:
    if original.shape != reconstructed.shape or original.ndim != 4:
        raise ValueError("Expected matching (N,C,nx,ny) tensors.")
    numerator = torch.linalg.vector_norm((original - reconstructed).flatten(1), dim=1)
    denominator = torch.linalg.vector_norm(original.flatten(1), dim=1)
    errors = torch.where(denominator > 0, numerator / denominator, torch.zeros_like(denominator))
    return errors.detach().cpu().numpy().astype(np.float64)


def channel_relative_l2_errors(original: torch.Tensor, reconstructed: torch.Tensor) -> np.ndarray:
    if original.shape != reconstructed.shape or original.ndim != 4:
        raise ValueError("Expected matching (N,C,nx,ny) tensors.")
    errors = []
    for channel in range(original.shape[1]):
        truth = original[:, channel]
        pred = reconstructed[:, channel]
        denominator = torch.linalg.vector_norm(truth)
        numerator = torch.linalg.vector_norm(truth - pred)
        errors.append(0.0 if denominator.item() == 0.0 else (numerator / denominator).item())
    return np.asarray(errors, dtype=np.float64)


# -----------------------------------------------------------------------------
# TRAINING
# -----------------------------------------------------------------------------
def train_autoencoder(
    model,
    train_loader,
    validation_loader,
    epochs,
    learning_rate,
    weight_decay,
    device,
    patience=DEFAULT_EARLY_STOPPING_PATIENCE,
):
    """Fit on training batches; validation drives scheduler and checkpointing."""
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1.0e-6
    )
    loss_function = nn.MSELoss()
    train_losses, validation_losses, learning_rate_history = [], [], []
    best_validation_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(int(epochs)):
        learning_rate_history.append(float(optimizer.param_groups[0]["lr"]))
        model.train()
        running_train_loss = 0.0
        for (x,) in train_loader:
            x = x.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)
            reconstruction, _ = model(x)
            loss = loss_function(reconstruction, x)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * x.size(0)
        train_loss = running_train_loss / len(train_loader.dataset)

        model.eval()
        running_validation_loss = 0.0
        with torch.no_grad():
            for (x,) in validation_loader:
                x = x.to(device, non_blocking=(device.type == "cuda"))
                reconstruction, _ = model(x)
                loss = loss_function(reconstruction, x)
                running_validation_loss += loss.item() * x.size(0)
        validation_loss = running_validation_loss / len(validation_loader.dataset)
        scheduler.step(validation_loss)
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)

        if epoch % 10 == 0 or epoch == int(epochs) - 1:
            print(
                f"Epoch {epoch + 1:4d}/{epochs} | Train = {train_loss:.6e} | "
                f"Validation = {validation_loss:.6e} | "
                f"LR = {optimizer.param_groups[0]['lr']:.2e}"
            )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch + 1
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= int(patience):
                print(
                    f"Early stopping at epoch {epoch + 1}: no validation improvement "
                    f"for {patience} epochs."
                )
                break

    model.load_state_dict(best_model_wts)
    return train_losses, validation_losses, best_epoch, learning_rate_history


def make_train_validation_split(
    train_indices: np.ndarray,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    seed: int = VALIDATION_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    train_indices = np.asarray(train_indices, dtype=np.int64)
    if train_indices.ndim != 1 or len(train_indices) < 2:
        raise ValueError("At least two outer-training indices are required.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    n_validation = max(1, int(round(validation_fraction * len(train_indices))))
    n_validation = min(n_validation, len(train_indices) - 1)
    shuffled = np.random.default_rng(seed).permutation(train_indices)
    return shuffled[n_validation:].copy(), shuffled[:n_validation].copy()


def _make_loader(
    data: torch.Tensor,
    normalizer: FieldNormalizer,
    batch_size: int,
    shuffle: bool,
    device,
) -> DataLoader:
    normalized = normalizer.transform(data)
    return DataLoader(
        TensorDataset(normalized),
        batch_size=int(batch_size),
        shuffle=shuffle,
        drop_last=False,
        pin_memory=(torch.device(device).type == "cuda"),
        num_workers=0,
    )


def _reconstruct_in_batches(model, normalizer, data, batch_size, device):
    """Reconstruct full physical-unit fields; inputs/outputs remain on CPU."""
    if len(data) == 0:
        raise ValueError("Cannot reconstruct an empty dataset.")
    model.eval()
    reconstructions, latents = [], []
    use_pin = torch.device(device).type == "cuda"
    with torch.no_grad():
        for start in range(0, len(data), int(batch_size)):
            x_physical = data[start:start + int(batch_size)]
            x_normalized = normalizer.transform(x_physical).to(
                device, non_blocking=use_pin
            )
            reconstruction_normalized, latent = model(x_normalized)
            reconstruction_physical = normalizer.inverse_transform(
                reconstruction_normalized.detach().cpu()
            )
            reconstructions.append(reconstruction_physical)
            latents.append(latent.detach().cpu())
    return torch.cat(reconstructions, dim=0), torch.cat(latents, dim=0)


# -----------------------------------------------------------------------------
# FINAL REFIT ON ALL OUTER-TRAINING SNAPSHOTS
# -----------------------------------------------------------------------------
def refit_cae_on_full_training(
    cae_result: dict,
    input_file,
    batch_size: int = DEFAULT_BATCH_SIZE,
    output_model: str | Path | None = None,
):
    """Refit selected architecture on all outer-training snapshots only."""
    required = (
        "latent_dim", "train_indices", "best_epoch", "learning_rate_history",
        "device", "weight_decay", "kernel_size", "test_data",
    )
    missing = [key for key in required if key not in cae_result]
    if missing:
        raise KeyError(f"CAE result is missing required refit fields: {missing}")

    raw_data, grid_shape, n_channels = load_snapshots(input_file)
    data = _to_channel_first(raw_data)
    train_indices = np.asarray(cae_result["train_indices"], dtype=np.int64)
    if train_indices.ndim != 1 or len(train_indices) == 0:
        raise ValueError("Cannot refit: train_indices must be a non-empty 1-D array.")
    if np.any(train_indices < 0) or np.any(train_indices >= len(data)):
        raise ValueError("Cannot refit: train_indices contains an out-of-range index.")
    if len(np.unique(train_indices)) != len(train_indices):
        raise ValueError("Cannot refit: train_indices contains duplicate indices.")

    train_data = data[train_indices]
    normalizer = FieldNormalizer()
    normalizer.fit(train_data)
    device = torch.device(cae_result["device"])
    train_loader = _make_loader(train_data, normalizer, batch_size, True, device)

    refit_seed = SEED + int(cae_result["latent_dim"])
    torch.manual_seed(refit_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(refit_seed)

    model = ConvAutoencoder(
        grid_shape=grid_shape,
        in_channels=n_channels,
        latent_dim=int(cae_result["latent_dim"]),
        kernel_size=int(cae_result["kernel_size"]),
    ).to(device)

    n_epochs = int(cae_result["best_epoch"])
    lr_history = list(cae_result["learning_rate_history"])
    if n_epochs < 1 or len(lr_history) < n_epochs:
        raise ValueError(
            "Cannot refit: validation run did not retain the complete learning-rate "
            f"history for {n_epochs} epochs."
        )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(lr_history[0]),
        weight_decay=float(cae_result["weight_decay"]),
    )
    loss_function = nn.MSELoss()
    print(
        f"Refitting full-field CAE on all {len(train_data)} outer-training snapshots "
        f"for {n_epochs} epochs..."
    )
    for epoch in range(n_epochs):
        current_lr = float(lr_history[epoch])
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        model.train()
        running_loss = 0.0
        for (x,) in train_loader:
            x = x.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)
            reconstruction, _ = model(x)
            loss = loss_function(reconstruction, x)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
        if epoch % 10 == 0 or epoch == n_epochs - 1:
            mean_loss = running_loss / len(train_loader.dataset)
            print(
                f"Refit epoch {epoch + 1:4d}/{n_epochs} | "
                f"Train = {mean_loss:.6e} | LR = {current_lr:.2e}"
            )

    cae_result["model"] = model
    cae_result["normalizer"] = normalizer
    cae_result["device"] = device
    cae_result["final_fit_indices"] = train_indices.copy()
    cae_result["refit_epochs"] = n_epochs
    cae_result["is_refitted"] = True

    if output_model is not None:
        out_path = Path(output_model)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out_path)
        print(f"Final refitted model saved: {out_path.resolve()}")
    return cae_result


# -----------------------------------------------------------------------------
# HELD-OUT TEST EVALUATION
# -----------------------------------------------------------------------------
def evaluate_cae_test(cae_result: dict, batch_size: int = DEFAULT_BATCH_SIZE):
    """Evaluate a selected/refitted model on held-out test snapshots."""
    required = ("model", "normalizer", "test_data", "device")
    missing = [key for key in required if key not in cae_result]
    if missing:
        raise KeyError(f"CAE result is missing required test-evaluation fields: {missing}")
    if not cae_result.get("is_refitted", False):
        raise RuntimeError(
            "Test evaluation is permitted only after refit_cae_on_full_training(); "
            "this prevents test results from influencing candidate or epoch selection."
        )

    model = cae_result["model"]
    model.to(torch.device(cae_result["device"]))
    test_data = cae_result["test_data"]  # Raw physical-unit CPU tensor.
    reconstructed, latent = _reconstruct_in_batches(
        model, cae_result["normalizer"], test_data, batch_size, cae_result["device"]
    )
    global_error = relative_l2_error(test_data, reconstructed)
    snapshot_errors = snapshot_relative_errors(test_data, reconstructed)
    channel_errors = channel_relative_l2_errors(test_data, reconstructed)
    cae_result.update({
        "latent": latent.numpy(),
        "test_reconstruction": reconstructed.permute(0, 2, 3, 1).contiguous().numpy(),
        "snapshot_errors": snapshot_errors,
        "global_error": global_error,
        "test_channel_errors": channel_errors,
    })
    return cae_result


# -----------------------------------------------------------------------------
# HIGH-LEVEL RUNNER
# -----------------------------------------------------------------------------
def run_cae(
    input_file,
    n_channels: int | None = None,
    latent_dim: int = DEFAULT_LATENT_DIM,
    kernel_size: int = DEFAULT_KERNEL_SIZE,
    enc_channels_1: int = 32,
    enc_channels_2: int = 32,
    enc_channels_3: int = 32,
    batch_size: int = DEFAULT_BATCH_SIZE,
    epochs: int = DEFAULT_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    train_indices: np.ndarray | None = None,
    test_indices: np.ndarray | None = None,
    validation_indices: np.ndarray | None = None,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    device: torch.device | None = None,
    output_model: str | Path | None = None,
    plot: bool = False,
    print_model: bool = False,
    evaluate_test: bool = False,
):
    """Train one latent-size candidate with snapshot-level split isolation."""
    del n_channels, enc_channels_1, enc_channels_2, enc_channels_3, plot, print_model
    if evaluate_test:
        raise ValueError(
            "run_cae() is a candidate-training/validation step. Set evaluate_test=False; "
            "after selecting a candidate, call refit_cae_on_full_training() and then "
            "evaluate_cae_test()."
        )
    if device is None:
        device = DEVICE
    device = torch.device(device)
    if latent_dim < 1:
        raise ValueError("latent_dim must be >= 1.")
    if batch_size < 1 or epochs < 1:
        raise ValueError("batch_size and epochs must be positive.")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1.")

    raw_data, grid_shape, inferred_channels = load_snapshots(input_file)
    data = _to_channel_first(raw_data)
    n_total = len(data)
    n_train = int(train_fraction * n_total)
    if n_train < 2 or n_train >= n_total:
        raise ValueError(f"Invalid train_fraction={train_fraction} for {n_total} snapshots.")

    if train_indices is None and test_indices is None:
        indices = np.random.default_rng(SEED).permutation(n_total)
        train_indices = indices[:n_train].astype(np.int64)
        test_indices = indices[n_train:].astype(np.int64)
    elif train_indices is None or test_indices is None:
        raise ValueError("train_indices and test_indices must be supplied together.")
    else:
        train_indices = np.asarray(train_indices, dtype=np.int64)
        test_indices = np.asarray(test_indices, dtype=np.int64)
        if len(train_indices) != n_train or len(test_indices) != n_total - n_train:
            raise ValueError(
                "Supplied train/test index lengths do not agree with train_fraction: "
                f"{len(train_indices)} + {len(test_indices)} vs {n_train} + {n_total - n_train}."
            )

    train_indices = np.asarray(train_indices, dtype=np.int64)
    test_indices = np.asarray(test_indices, dtype=np.int64)
    if train_indices.ndim != 1 or test_indices.ndim != 1:
        raise ValueError("train_indices and test_indices must be one-dimensional.")
    if np.any(train_indices < 0) or np.any(train_indices >= n_total):
        raise ValueError("train_indices contains an out-of-range index.")
    if np.any(test_indices < 0) or np.any(test_indices >= n_total):
        raise ValueError("test_indices contains an out-of-range index.")
    if len(np.unique(train_indices)) != len(train_indices) or len(np.unique(test_indices)) != len(test_indices):
        raise ValueError("train_indices and test_indices must not contain duplicates.")
    if np.intersect1d(train_indices, test_indices).size:
        raise ValueError("Outer training and test indices overlap.")
    if len(np.unique(np.concatenate((train_indices, test_indices)))) != n_total:
        raise ValueError("Outer train and test indices must cover every snapshot exactly once.")

    if validation_indices is None:
        fit_indices, validation_indices = make_train_validation_split(
            train_indices, validation_fraction=validation_fraction
        )
    else:
        validation_indices = np.asarray(validation_indices, dtype=np.int64)
        if validation_indices.ndim != 1 or len(validation_indices) == 0:
            raise ValueError("validation_indices must be a non-empty one-dimensional array.")
        if np.any(validation_indices < 0) or np.any(validation_indices >= n_total):
            raise ValueError("validation_indices contains an out-of-range index.")
        if len(np.unique(validation_indices)) != len(validation_indices):
            raise ValueError("validation_indices contains duplicates.")
        if not np.isin(validation_indices, train_indices).all():
            raise ValueError("Every validation index must belong to the outer training partition.")
        fit_indices = train_indices[~np.isin(train_indices, validation_indices)]
        if len(fit_indices) == 0:
            raise ValueError("Validation split leaves no fitting snapshots.")
    if np.intersect1d(validation_indices, test_indices).size:
        raise ValueError("Validation and test indices overlap.")

    # Crucially, splitting precedes all training operations and each full field
    # is one sample. No patches are generated at any point.
    fit_data = data[fit_indices]
    validation_data = data[validation_indices]
    test_data = data[test_indices]  # raw, held-out CPU data

    normalizer = FieldNormalizer()
    normalizer.fit(fit_data)
    train_loader = _make_loader(fit_data, normalizer, batch_size, True, device)
    validation_loader = _make_loader(validation_data, normalizer, batch_size, False, device)

    run_seed = SEED + int(latent_dim)
    torch.manual_seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_seed)

    model = ConvAutoencoder(
        grid_shape=grid_shape,
        in_channels=inferred_channels,
        latent_dim=int(latent_dim),
        kernel_size=int(kernel_size),
    ).to(device)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_losses, validation_losses, best_epoch, lr_history = train_autoencoder(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        device=device,
    )

    validation_reconstructed, _ = _reconstruct_in_batches(
        model, normalizer, validation_data, batch_size, device
    )
    validation_global_error = relative_l2_error(validation_data, validation_reconstructed)
    validation_snapshot_errors = snapshot_relative_errors(validation_data, validation_reconstructed)
    validation_channel_errors = channel_relative_l2_errors(validation_data, validation_reconstructed)

    if output_model is not None:
        out_path = Path(output_model)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out_path)
        print(f"Model weights saved      : {out_path.resolve()}")

    result = {
        "model": model,
        "normalizer": normalizer,
        "device": device,
        "train_losses": train_losses,
        "validation_losses": validation_losses,
        "validation_global_error": validation_global_error,
        "validation_snapshot_errors": validation_snapshot_errors,
        "validation_channel_errors": validation_channel_errors,
        "best_epoch": best_epoch,
        "learning_rate_history": lr_history,
        "weight_decay": weight_decay,
        "kernel_size": kernel_size,
        # Legacy fields retained; Fig. 7 widths are fixed in ConvAutoencoder.
        "enc_channels_1": 32,
        "enc_channels_2": 32,
        "enc_channels_3": 32,
        "test_data": test_data,
        "latent": None,
        "is_refitted": False,
        "n_parameters": n_parameters,
        "n_nodes": data.shape[2] * data.shape[3],
        "grid_shape": tuple(grid_shape),
        "input_shape": raw_data.shape,
        "latent_dim": int(latent_dim),
        "train_indices": train_indices.copy(),
        "fit_indices": fit_indices.copy(),
        "validation_indices": validation_indices.copy(),
        "test_indices": test_indices.copy(),
        "architecture": "Guérin et al. (2026) Fig. 7 full-field encoder topology; mirrored full-field decoder",
    }
    return result


__all__ = [
    "load_snapshots", "FieldNormalizer", "ConvAutoencoder", "relative_l2_error",
    "snapshot_relative_errors", "channel_relative_l2_errors", "train_autoencoder",
    "make_train_validation_split", "refit_cae_on_full_training", "evaluate_cae_test",
    "run_cae",
]
