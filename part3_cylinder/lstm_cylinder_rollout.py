#!/usr/bin/env python3
"""Forced autoregressive LSTM reduced-order model in the CAE latent space (v2).

STEP 3 of 3.

The key change relative to v1
-----------------------------
In this benchmark the cylinder motion y(t) is IMPOSED, i.e. it is a known input of the system.
The wake therefore is a forced dynamical system:   z_{k+1} = F(z_k, history, y_k, y_{k+1}).
v1 ignored y entirely and tried to forecast ~1900 steps of a forced response from 20 frames of
the initial state: that is an ill-posed problem and no amount of tuning fixes it.
v2 feeds the known displacement (and its velocity) to the LSTM at every step - during the
warm-up context, during closed-loop training and during the autonomous test rollout.
Use --no-forcing to reproduce the unforced (autonomous-only) formulation of the lecture.

Model
-----
    input_k  = [ z_k (standardised), e_k, e_{k+1} ],   e_k = standardised [y_k, dy/dt_k]
    LSTM(hidden, layers) -> LayerNorm -> MLP head (also sees e_k, e_{k+1})
    z_{k+1}  = z_k + delta_scale * head(...)           (residual, increments are O(1))

Training (everything is closed-loop; no teacher forcing in the main loss)
--------------------------------------------------------------------------
* a context of `lookback` TRUE latents warms the LSTM up, then it free-runs for `horizon`
  steps feeding its own predictions back; loss = weighted MSE on the free-run steps
* horizon CURRICULUM 8 -> 16 -> ... -> 256 steps (stable, then long-range phase accuracy)
* a small teacher-forced one-step loss on the warm-up outputs for dense early signal
* Gaussian noise on the context, AdamW, per-stage cosine LR, gradient clipping, EMA weights
* validation = WHOLE held-out run(s) (default A0p20_2, never trained on).  The multisine has a
  10 s period inside a ~50 s record, so the old "last 20 % of each run" validation re-used an
  excitation the network had already seen.
* final models are refit on train+val for the best epoch found with validation, and an
  ensemble of seeds is averaged.

Evaluation on the held-out test run (A0p25_1 by default)
--------------------------------------------------------
 1. teacher-forced one-step error (baseline)
 2. ONE uninterrupted autonomous rollout from the first `lookback` frames (headline number)
 3. multi-start windowed forecasts: error versus lead time averaged over many starts
 4. the CAE reconstruction floor (decode the TRUE latents): no ROM can beat this number
All of 2 and 3 are also decoded to Vx/Vy fields.

Quick check (1-2 minutes, no data needed):   python lstm_cylinder_rollout.py --smoke-test
Recommended run:                              python lstm_cylinder_rollout.py --sweep
Fast run:                                     python lstm_cylinder_rollout.py --ensemble 1
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

try:
    from cae_cylinder_fast import (
        EXPECTED_NX,
        EXPECTED_NY,
        MULTISINE_KEYS,
        DEFAULT_TEST_KEYS,
        DEFAULT_VAL_KEYS,
        configure_torch_threads,
        find_cae_checkpoint,
        load_cae,
        load_normalizer_file,
    )
except ImportError as exc:
    raise ImportError(
        "Could not import cae_cylinder_fast.py (v2). Keep lstm_cylinder_rollout.py "
        "in the same folder as cae_cylinder_fast.py."
    ) from exc

DEFAULT_TEST_KEY = DEFAULT_TEST_KEYS[0]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------------------
# Data containers and normalisation
# ----------------------------------------------------------------------------------------
@dataclass
class Run:
    key: str
    z: np.ndarray                    # (N, d) float32 raw latent trajectory
    u: Optional[np.ndarray]          # (N,) float64 imposed displacement, or None (--no-forcing)


@dataclass
class Config:
    hidden: int = 256
    layers: int = 2
    lookback: int = 40
    dropout: float = 0.1


@dataclass
class Norm:
    z_mean: np.ndarray
    z_std: np.ndarray
    e_mean: np.ndarray
    e_std: np.ndarray
    delta_scale: np.ndarray
    loss_weights: np.ndarray

    def to_dict(self) -> dict:
        return {k: np.asarray(v) for k, v in self.__dict__.items()}

    @staticmethod
    def from_dict(d: dict) -> "Norm":
        return Norm(**{k: np.asarray(d[k]) for k in
                       ("z_mean", "z_std", "e_mean", "e_std", "delta_scale", "loss_weights")})


def raw_exo(run: Run, dt: float) -> np.ndarray:
    """Un-normalised exogenous features [y, dy/dt] with shape (N, 2), or (N, 0) without forcing."""
    if run.u is None:
        return np.zeros((len(run.z), 0), dtype=np.float64)
    velocity = np.gradient(run.u, dt)
    return np.stack([run.u, velocity], axis=1)


def fit_norm(runs: Sequence[Run], dt: float, beta: float) -> Norm:
    z = np.concatenate([r.z for r in runs]).astype(np.float64)
    z_mean = z.mean(axis=0)
    z_std_raw = z.std(axis=0)
    z_std = np.maximum(z_std_raw, 1e-2 * max(float(z_std_raw.max()), 1e-12))
    exo = np.concatenate([raw_exo(r, dt) for r in runs])
    if exo.shape[1] > 0:
        e_mean = exo.mean(axis=0)
        e_std = np.maximum(exo.std(axis=0), 1e-12)
    else:
        e_mean, e_std = np.zeros(0), np.ones(0)
    increments = np.concatenate([np.diff((r.z - z_mean) / z_std, axis=0) for r in runs])
    delta_scale = np.maximum(increments.std(axis=0), 1e-4)
    d = z.shape[1]
    var = z_std ** 2
    weights = (1.0 - beta) + beta * d * var / var.sum()   # mean(weights) == 1
    return Norm(z_mean.astype(np.float32), z_std.astype(np.float32), e_mean.astype(np.float32),
                e_std.astype(np.float32), delta_scale.astype(np.float32), weights.astype(np.float32))


def normalize_run(run: Run, norm: Norm, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    zn = ((run.z.astype(np.float64) - norm.z_mean) / norm.z_std).astype(np.float32)
    en = ((raw_exo(run, dt) - norm.e_mean) / norm.e_std).astype(np.float32)
    return np.ascontiguousarray(zn), np.ascontiguousarray(en)


class WindowBank:
    """All runs concatenated; windows are gathered by index arithmetic (never cross a run)."""

    def __init__(self, arrays: Sequence[Tuple[np.ndarray, np.ndarray]], lookback: int):
        zs = [a[0] for a in arrays]
        es = [a[1] for a in arrays]
        self.lengths = [len(z) for z in zs]
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)[:-1]]).astype(np.int64)
        self.Z = torch.from_numpy(np.ascontiguousarray(np.concatenate(zs))).float()
        self.E = torch.from_numpy(np.ascontiguousarray(np.concatenate(es))).float()
        self.lookback = int(lookback)

    def origins(self, horizon: int, stride: int = 1) -> np.ndarray:
        """Global index of the first context frame of every valid window."""
        span = self.lookback + horizon
        out = [off + np.arange(0, n - span + 1, stride, dtype=np.int64)
               for off, n in zip(self.offsets, self.lengths) if n >= span]
        if not out:
            raise ValueError(f"No run is long enough for lookback {self.lookback} + horizon {horizon}.")
        return np.concatenate(out).astype(np.int64)

    def get(self, origins: np.ndarray, horizon: int) -> Tuple[torch.Tensor, torch.Tensor]:
        span = self.lookback + horizon
        idx = torch.from_numpy(np.asarray(origins, dtype=np.int64))[:, None] + torch.arange(span)[None, :]
        return self.Z[idx], self.E[idx]


# ----------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------
class ForcedLatentLSTM(nn.Module):
    """Residual, forced, autoregressive LSTM.  Window convention for one training example:

        frames  [s-L, ..., s-1]   context (true latents)           e_win[:, :L]
        frames  [s, ..., s+H-1]   targets (closed-loop predictions)
    The step that predicts z_{t+1} consumes (z_t, e_t, e_{t+1}).
    """

    def __init__(self, latent_dim: int, exo_dim: int, hidden: int, layers: int, dropout: float,
                 delta_scale: np.ndarray, state_clip: float = 8.0):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.exo_dim = int(exo_dim)
        self.state_clip = float(state_clip)
        self.inp = nn.Linear(self.latent_dim + 2 * self.exo_dim, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden + 2 * self.exo_dim, hidden), nn.GELU(), nn.Linear(hidden, self.latent_dim))
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            self.head[-1].weight.mul_(0.1)
        self.register_buffer("delta_scale", torch.as_tensor(np.asarray(delta_scale), dtype=torch.float32))

    def _delta(self, out: torch.Tensor, e_now: torch.Tensor, e_next: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.norm(out))
        return self.head(torch.cat([h, e_now, e_next], dim=-1)) * self.delta_scale

    def warmup(self, z_ctx: torch.Tensor, e_now: torch.Tensor, e_next: torch.Tensor):
        """Teacher-forced pass over the context. Returns (one-step predictions, LSTM state).

        pred[:, j] is the prediction of frame (j+1) of the context window; the last entry
        predicts the first target frame.
        """
        x = self.inp(torch.cat([z_ctx, e_now, e_next], dim=-1))
        out, state = self.lstm(x)
        pred = z_ctx + self._delta(out, e_now, e_next)
        return pred.clamp(-self.state_clip, self.state_clip), state

    def rollout_from(self, first_pred: torch.Tensor, state, e_win: torch.Tensor,
                     lookback: int, horizon: int) -> torch.Tensor:
        """Closed-loop continuation. e_win must cover frames up to the last target frame."""
        preds = [first_pred]
        prev = first_pred
        for j in range(1, horizon):
            e_now = e_win[:, lookback + j - 1]
            e_next = e_win[:, lookback + j]
            x = self.inp(torch.cat([prev, e_now, e_next], dim=-1)).unsqueeze(1)
            out, state = self.lstm(x, state)
            prev = (prev + self._delta(out[:, 0], e_now, e_next)).clamp(-self.state_clip, self.state_clip)
            preds.append(prev)
        return torch.stack(preds, dim=1)


def forecast(model: ForcedLatentLSTM, z_win: torch.Tensor, e_win: torch.Tensor,
             lookback: int, horizon: int):
    """Warm up on z_win[:, :lookback], then free-run `horizon` steps. Returns (preds, warmup_preds)."""
    pred_ctx, state = model.warmup(z_win[:, :lookback], e_win[:, :lookback], e_win[:, 1:lookback + 1])
    preds = model.rollout_from(pred_ctx[:, -1], state, e_win, lookback, horizon)
    return preds, pred_ctx


def wmse(pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (((pred - target) ** 2) * w).mean()


class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)


# ----------------------------------------------------------------------------------------
# Validation helpers
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def eval_windows(model, bank: WindowBank, lookback: int, horizon: int, stride: int,
                 w: torch.Tensor, device: torch.device, batch_size: int = 64) -> float:
    model.eval()
    origins = bank.origins(horizon, stride)
    total, n = 0.0, 0
    for i in range(0, len(origins), batch_size):
        z, e = bank.get(origins[i:i + batch_size], horizon)
        z, e = z.to(device), e.to(device)
        preds, _ = forecast(model, z, e, lookback, horizon)
        total += float(wmse(preds, z[:, lookback:], w)) * len(z)
        n += len(z)
    return total / max(n, 1)


@torch.no_grad()
def predict_autonomous_norm(model, zn: np.ndarray, en: np.ndarray, lookback: int,
                            device: torch.device) -> np.ndarray:
    """One uninterrupted rollout of frames [lookback, N) seeded by the first `lookback` frames."""
    model.eval()
    z = torch.from_numpy(zn[None]).to(device)
    e = torch.from_numpy(en[None]).to(device)
    preds, _ = forecast(model, z, e, lookback, zn.shape[0] - lookback)
    return preds[0].cpu().numpy()


@torch.no_grad()
def predict_one_step_norm(model, zn: np.ndarray, en: np.ndarray, lookback: int,
                          device: torch.device, batch_size: int = 256) -> np.ndarray:
    """Teacher-forced one-step predictions of frames [lookback, N), each from a TRUE context."""
    model.eval()
    bank = WindowBank([(zn, en)], lookback)
    origins = bank.origins(1, 1)
    out = []
    for i in range(0, len(origins), batch_size):
        z, e = bank.get(origins[i:i + batch_size], 1)
        z, e = z.to(device), e.to(device)
        pred_ctx, _ = model.warmup(z[:, :lookback], e[:, :lookback], e[:, 1:lookback + 1])
        out.append(pred_ctx[:, -1].cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def predict_windows_norm(model, zn: np.ndarray, en: np.ndarray, lookback: int, horizon: int,
                         origins: np.ndarray, device: torch.device, batch_size: int = 32) -> np.ndarray:
    model.eval()
    bank = WindowBank([(zn, en)], lookback)
    out = []
    for i in range(0, len(origins), batch_size):
        z, e = bank.get(origins[i:i + batch_size], horizon)
        z, e = z.to(device), e.to(device)
        preds, _ = forecast(model, z, e, lookback, horizon)
        out.append(preds.cpu().numpy())
    return np.concatenate(out, axis=0)


# ----------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------
def fit_member(cfg: Config, train_runs: Sequence[Run], val_runs: Sequence[Run], args, dt: float,
               seed: int, device: torch.device, stop_epoch: Optional[int] = None,
               label: str = "") -> dict:
    """Train one LSTM.  With validation runs: keep the EMA weights of the best validation epoch.
    Without: keep the EMA weights at `stop_epoch` (or at the end) and stop there."""
    set_seed(seed)
    L = cfg.lookback
    norm = fit_norm(train_runs, dt, args.loss_beta)
    train_arrays = [normalize_run(r, norm, dt) for r in train_runs]
    train_bank = WindowBank(train_arrays, L)
    val_arrays = [normalize_run(r, norm, dt) for r in val_runs]
    val_bank = WindowBank(val_arrays, L) if val_arrays else None
    d = train_runs[0].z.shape[1]
    exo_dim = train_arrays[0][1].shape[1]

    model = ForcedLatentLSTM(d, exo_dim, cfg.hidden, cfg.layers, cfg.dropout,
                             norm.delta_scale, args.state_clip).to(device)
    ema = EMA(model, args.ema_decay)
    w = torch.as_tensor(norm.loss_weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(seed)

    horizons = list(args.horizon_list)
    eps = int(args.epochs_per_stage)
    total_epochs = len(horizons) * eps
    val_h = None
    if val_bank is not None:
        val_h = int(min(args.val_horizon, min(len(a[0]) for a in val_arrays) - L - 1))
        if val_h < 2:
            raise ValueError("Validation run(s) too short for the chosen lookback.")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[{label}] LSTM hidden={cfg.hidden} layers={cfg.layers} lookback={L} dropout={cfg.dropout} "
          f"| {n_params:,} parameters | train runs={len(train_runs)} val runs={len(val_runs)} | "
          f"{total_epochs} epochs, horizons {horizons}", flush=True)

    history = {"epoch": [], "horizon": [], "lr": [], "train_loss": [], "val_loss": [], "val_auto_rel": []}
    best_val, best_epoch, best_state = float("inf"), 0, None
    t0 = time.time()
    epoch = 0
    for stage_idx, horizon in enumerate(horizons):
        valid = train_bank.origins(horizon, 1)
        bs = int(min(args.batch_size, max(8, args.max_unrolled // horizon)))
        steps = int(math.ceil(args.windows_per_epoch / bs))
        lr_peak = args.lr * (args.stage_lr_decay ** stage_idx)
        lr_min = min(args.lr_min, lr_peak)
        for ep_in_stage in range(eps):
            epoch += 1
            model.train()
            chosen = rng.choice(valid, size=steps * bs, replace=len(valid) < steps * bs)
            total, count = 0.0, 0
            for step in range(steps):
                progress = (ep_in_stage * steps + step) / float(eps * steps)
                lr = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                z, e = train_bank.get(chosen[step * bs:(step + 1) * bs], horizon)
                z, e = z.to(device), e.to(device)
                z_ctx = z[:, :L]
                if args.noise > 0:
                    z_ctx = z_ctx + args.noise * torch.randn_like(z_ctx)
                pred_ctx, state = model.warmup(z_ctx, e[:, :L], e[:, 1:L + 1])
                preds = model.rollout_from(pred_ctx[:, -1], state, e, L, horizon)
                loss = wmse(preds, z[:, L:], w)
                if args.tf_weight > 0:
                    burn = min(args.tf_burn, L - 1)
                    loss = loss + args.tf_weight * wmse(pred_ctx[:, burn:], z[:, burn + 1:L + 1], w)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                ema.update(model)
                total += float(loss.detach())
                count += 1
            train_loss = total / max(count, 1)

            val_loss, val_auto = float("nan"), float("nan")
            if val_bank is not None:
                val_loss = eval_windows(ema.model, val_bank, L, val_h, args.val_window_stride, w, device)
                zn0, en0 = val_arrays[0]
                pn = predict_autonomous_norm(ema.model, zn0, en0, L, device)
                val_auto = float(np.linalg.norm(pn - zn0[L:]) / max(np.linalg.norm(zn0[L:]), 1e-12))
                if math.isfinite(val_loss) and val_loss < best_val:
                    best_val, best_epoch = val_loss, epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()}
            elif stop_epoch is None or epoch == stop_epoch:
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()}

            history["epoch"].append(epoch)
            history["horizon"].append(horizon)
            history["lr"].append(lr)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_auto_rel"].append(val_auto)
            elapsed = time.time() - t0
            eta = elapsed / epoch * (total_epochs - epoch)
            print(f"[{label}] ep {epoch:3d}/{total_epochs} H={horizon:3d} lr={lr:.2e} | train {train_loss:.4e} | "
                  f"val@{val_h} {val_loss:.4e} | val autonomous rel {val_auto:.3f} | best ep {best_epoch} | "
                  f"{elapsed / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)
            if val_bank is None and stop_epoch is not None and epoch >= stop_epoch:
                break
        if val_bank is None and stop_epoch is not None and epoch >= stop_epoch:
            break

    if best_state is None:
        raise RuntimeError(f"[{label}] no valid checkpoint (non-finite validation loss in every epoch?).")
    return {"state": best_state, "norm": norm, "cfg": cfg, "best_epoch": best_epoch,
            "best_val": best_val, "history": history, "latent_dim": d, "exo_dim": exo_dim,
            "seed": seed, "n_parameters": n_params}


def instantiate(member: dict, state_clip: float, device: torch.device) -> ForcedLatentLSTM:
    cfg = member["cfg"]
    model = ForcedLatentLSTM(member["latent_dim"], member["exo_dim"], cfg.hidden, cfg.layers,
                             cfg.dropout, member["norm"].delta_scale, state_clip).to(device)
    model.load_state_dict(member["state"], strict=True)
    model.eval()
    return model


def save_member(path: Path, member: dict, state_clip: float, use_forcing: bool) -> None:
    torch.save({
        "state": member["state"], "cfg": asdict(member["cfg"]), "norm": member["norm"].to_dict(),
        "latent_dim": member["latent_dim"], "exo_dim": member["exo_dim"], "seed": member["seed"],
        "best_epoch": member["best_epoch"], "best_val": member["best_val"],
        "history": member["history"], "n_parameters": member["n_parameters"],
        "state_clip": state_clip, "use_forcing": use_forcing,
    }, path)


def load_member(path: Path, device: torch.device) -> dict:
    try:
        ck = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ck = torch.load(path, map_location=device)
    return {"state": ck["state"], "cfg": Config(**ck["cfg"]), "norm": Norm.from_dict(ck["norm"]),
            "latent_dim": ck["latent_dim"], "exo_dim": ck["exo_dim"], "seed": ck["seed"],
            "best_epoch": ck["best_epoch"], "best_val": ck["best_val"], "history": ck["history"],
            "n_parameters": ck["n_parameters"], "state_clip": ck["state_clip"],
            "use_forcing": ck["use_forcing"]}


# ----------------------------------------------------------------------------------------
# Data loading (real and synthetic)
# ----------------------------------------------------------------------------------------
def load_metadata(latent_dir: Path) -> dict:
    path = latent_dir / "latent_metadata.json"
    if not path.is_file():
        raise FileNotFoundError(f"Latent metadata not found: {path}. Run extract_cylinder_latents.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_runs(latent_dir: Path, metadata: dict, keys: Sequence[str], latent_dim: int,
              use_forcing: bool) -> Dict[str, Run]:
    files = metadata.get("files", {})
    forcing = metadata.get("forcing_files", {})
    runs: Dict[str, Run] = {}
    for key in keys:
        z = np.asarray(np.load(latent_dir / files.get(key, f"{key}_latent.npy")), dtype=np.float32)
        if z.ndim != 2 or z.shape[1] != latent_dim:
            raise ValueError(f"{key} has latent shape {z.shape}; expected (time,{latent_dim}).")
        if not np.isfinite(z).all():
            raise ValueError(f"Non-finite values in latent sequence {key}.")
        u = None
        if use_forcing:
            fname = forcing.get(key, f"{key}_y.npy")
            path = latent_dir / fname
            if not path.is_file():
                raise FileNotFoundError(
                    f"Displacement file {path} not found. Re-run the v2 extract_cylinder_latents.py "
                    "(it exports y(t)), or pass --no-forcing.")
            u = np.asarray(np.load(path), dtype=np.float64).reshape(-1)
            if len(u) != len(z) or not np.isfinite(u).all():
                raise ValueError(f"{key}: displacement length {len(u)} != latent length {len(z)} or non-finite.")
        runs[key] = Run(key, z, u)
        print(f"  {key:8s}: z {z.shape}" + (f", y in [{u.min():+.4f},{u.max():+.4f}]" if u is not None else ""),
              flush=True)
    return runs


def synthetic_dataset(dt: float, n: int = 700, d: int = 6, seed: int = 0) -> Tuple[Dict[str, Run], dict]:
    """Small forced-oscillator stand-in for the real data, used only by --smoke-test."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    runs: Dict[str, Run] = {}
    for i, key in enumerate(MULTISINE_KEYS):
        amp = 0.004 * (1 + i // 2)
        freqs = np.arange(1, 16) * 0.3
        u = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f in freqs) * amp / np.sqrt(len(freqs))
        phase = np.cumsum(2 * np.pi * dt * (3.0 + 40.0 * u))
        feats = [np.sin(phase), np.cos(phase), 0.5 * np.sin(2 * phase), 0.5 * np.cos(2 * phase),
                 20 * u, 20 * u * np.sin(phase)]
        z = np.stack(feats[:d], axis=1) + 1e-3 * rng.standard_normal((n, d))
        runs[key] = Run(key, z.astype(np.float32), u.astype(np.float64))
    meta = {"latent_dim": d, "snapshot_interval_seconds": dt, "test_keys": [DEFAULT_TEST_KEY],
            "val_keys": list(DEFAULT_VAL_KEYS)}
    return runs, meta


# ----------------------------------------------------------------------------------------
# Field decoding / scoring
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def decode_and_score(cae, latents: np.ndarray, frame_idx: np.ndarray, truth, mean_field: np.ndarray,
                     field_std: np.ndarray, device: torch.device, batch_size: int,
                     save_path: Optional[Path] = None) -> dict:
    """Decode latents and compare with the true fields at `frame_idx`. Returns per-frame squared norms."""
    cae.eval()
    T = len(latents)
    err_sq = np.zeros((T, 2))
    truth_sq = np.zeros((T, 2))
    fluct_sq = np.zeros((T, 2))
    fmap = None
    if save_path is not None:
        fmap = np.lib.format.open_memmap(save_path, mode="w+", dtype=np.float32,
                                         shape=(T, EXPECTED_NY, EXPECTED_NX, 2))
    mean64 = mean_field.astype(np.float64)[None]
    for s in range(0, T, batch_size):
        e = min(s + batch_size, T)
        zb = torch.from_numpy(np.ascontiguousarray(latents[s:e], dtype=np.float32)).to(device)
        recon = cae.decode(zb).cpu().numpy() * field_std[None, :, None, None] + mean_field[None]
        t = np.asarray(truth[np.asarray(frame_idx[s:e])], dtype=np.float64)
        diff = t - recon.astype(np.float64)
        err_sq[s:e] = np.square(diff).sum(axis=(2, 3))
        truth_sq[s:e] = np.square(t).sum(axis=(2, 3))
        fluct_sq[s:e] = np.square(t - mean64).sum(axis=(2, 3))
        if fmap is not None:
            fmap[s:e] = recon.transpose(0, 2, 3, 1)
    if fmap is not None:
        fmap.flush()
        del fmap
    return {"err_sq": err_sq, "truth_sq": truth_sq, "fluct_sq": fluct_sq}


def summarize_scores(sc: dict) -> dict:
    T = len(sc["err_sq"])
    err, tru, flu = sc["err_sq"].sum(0), sc["truth_sq"].sum(0), sc["fluct_sq"].sum(0)
    rel = np.sqrt(err / np.maximum(tru, 1e-30))
    frel = np.sqrt(err / np.maximum(flu, 1e-30))
    rmse = np.sqrt(err / (T * EXPECTED_NY * EXPECTED_NX))
    names = ("Vx", "Vy")
    return {"physical_relative_l2": {n: float(rel[i]) for i, n in enumerate(names)},
            "fluctuation_relative_l2": {n: float(frel[i]) for i, n in enumerate(names)},
            "rmse": {n: float(rmse[i]) for i, n in enumerate(names)}}


def latent_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    err = pred.astype(np.float64) - target.astype(np.float64)
    return {"relative_l2": float(np.linalg.norm(err) / max(np.linalg.norm(target), 1e-12)),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "per_step_rmse": np.sqrt(np.mean(err ** 2, axis=1)),
            "per_step_relative_l2": np.linalg.norm(err, axis=1) / np.maximum(np.linalg.norm(target, axis=1), 1e-12)}


def find_field_array(args, test_key: str) -> Path:
    if args.processed_test_file is not None:
        path = Path(args.processed_test_file)
    else:
        summary_path = args.cae_dir / "cae_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"CAE summary not found: {summary_path} (or pass --processed-test-file).")
        pdir = Path(json.loads(summary_path.read_text(encoding="utf-8"))["processed_dir"])
        if not pdir.is_dir():
            pdir = args.cae_dir / pdir.name
        path = pdir / f"{test_key}_VxVy.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Full-resolution test fields not found: {path}. Pass --processed-test-file.")
    return path


def load_cae_context(args, metadata: dict, test_key: str, n_frames: int, device: torch.device) -> dict:
    ckpt_path = find_cae_checkpoint(args.cae_dir, int(metadata["latent_dim"]))
    cae, _ = load_cae(ckpt_path, device)
    mean_field, field_std = load_normalizer_file(args.cae_dir / "cae_normalizer.npz")
    truth = np.load(find_field_array(args, test_key), mmap_mode="r")
    if truth.ndim != 4 or tuple(truth.shape[1:]) != (2, EXPECTED_NY, EXPECTED_NX) or truth.shape[0] != n_frames:
        raise ValueError(f"Test field array shape {truth.shape} does not match {n_frames} latent frames "
                         "(the test run must be stored at full temporal resolution).")
    return {"cae": cae, "mean_field": mean_field, "field_std": field_std, "truth": truth}


# ----------------------------------------------------------------------------------------
# Test evaluation
# ----------------------------------------------------------------------------------------
def evaluate_test(members: List[dict], models: List[ForcedLatentLSTM], test_run: Run, dt: float,
                  args, cae_ctx: Optional[dict], out_dir: Path, device: torch.device) -> dict:
    L = members[0]["cfg"].lookback
    N, d = test_run.z.shape
    key = test_run.key
    target = test_run.z[L:].astype(np.float32)
    fidx = np.arange(L, N)

    def denorm(arr_norm: np.ndarray, norm: Norm) -> np.ndarray:
        return arr_norm * norm.z_std + norm.z_mean

    prepared = [normalize_run(test_run, m["norm"], dt) for m in members]

    # 1) teacher-forced one-step
    one_step = [denorm(predict_one_step_norm(mod, zn, en, L, device), m["norm"])
                for mod, m, (zn, en) in zip(models, members, prepared)]
    one_step_mean = np.mean(one_step, axis=0)
    one_step_metrics = latent_metrics(one_step_mean, target)

    # 2) autonomous rollout
    auto = [denorm(predict_autonomous_norm(mod, zn, en, L, device), m["norm"])
            for mod, m, (zn, en) in zip(models, members, prepared)]
    auto_mean = np.mean(auto, axis=0).astype(np.float32)
    auto_metrics = latent_metrics(auto_mean, target)
    member_auto_metrics = [latent_metrics(a, target) for a in auto]
    np.save(out_dir / f"{key}_autonomous_rollout_latent.npy", auto_mean)
    np.save(out_dir / f"{key}_rollout_target_latent.npy", target)
    for i, a in enumerate(auto):
        np.save(out_dir / f"{key}_autonomous_rollout_latent_member{i}.npy", a.astype(np.float32))

    # 3) multi-start windowed forecasts
    Hw = int(min(args.eval_horizon, N - L))
    origins = np.arange(0, N - L - Hw + 1, args.eval_start_stride, dtype=np.int64)
    win = [denorm(predict_windows_norm(mod, zn, en, L, Hw, origins, device), m["norm"])
           for mod, m, (zn, en) in zip(models, members, prepared)]
    win_mean = np.mean(win, axis=0).astype(np.float32)                     # (S, Hw, d)
    win_idx = origins[:, None] + L + np.arange(Hw)[None, :]                # (S, Hw) frame numbers
    win_true = test_run.z[win_idx].astype(np.float64)
    e = win_mean.astype(np.float64) - win_true
    lead_latent_rel = np.sqrt((e ** 2).sum(axis=(0, 2)) / np.maximum((win_true ** 2).sum(axis=(0, 2)), 1e-30))

    results = {
        "lookback_frames": L,
        "autonomous_rollout_frames": int(len(target)),
        "autonomous_rollout_seconds": float(len(target) * dt),
        "teacher_forced_one_step_latent": {k: one_step_metrics[k] for k in ("relative_l2", "rmse")},
        "autonomous_latent_ensemble_mean": {k: auto_metrics[k] for k in ("relative_l2", "rmse")},
        "autonomous_latent_per_member": [{k: m_[k] for k in ("relative_l2", "rmse")} for m_ in member_auto_metrics],
        "windowed": {"n_starts": int(len(origins)), "horizon_frames": Hw, "horizon_seconds": float(Hw * dt),
                     "start_stride_frames": int(args.eval_start_stride)},
    }

    lead_field_fluct = None
    auto_scores = None
    floor_scores = None
    win_scores = None
    if cae_ctx is not None:
        cae, mf, fs, truth = cae_ctx["cae"], cae_ctx["mean_field"], cae_ctx["field_std"], cae_ctx["truth"]
        bs = args.decode_batch
        floor_scores = decode_and_score(cae, target, fidx, truth, mf, fs, device, bs)
        auto_scores = decode_and_score(cae, auto_mean, fidx, truth, mf, fs, device, bs,
                                       save_path=out_dir / f"{key}_autonomous_rollout_fields.npy")
        results["cae_reconstruction_floor"] = summarize_scores(floor_scores)
        results["autonomous_fields_ensemble_mean"] = summarize_scores(auto_scores)
        if len(auto) > 1:
            results["autonomous_fields_per_member"] = [
                summarize_scores(decode_and_score(cae, a, fidx, truth, mf, fs, device, bs)) for a in auto]
        win_scores = decode_and_score(cae, win_mean.reshape(-1, d), win_idx.reshape(-1), truth, mf, fs, device, bs)
        S = len(origins)
        werr = win_scores["err_sq"].reshape(S, Hw, 2).sum(axis=0)
        wflu = win_scores["fluct_sq"].reshape(S, Hw, 2).sum(axis=0)
        lead_field_fluct = np.sqrt(werr / np.maximum(wflu, 1e-30))         # (Hw, 2)
        results["windowed"]["fluctuation_relative_l2_by_lead"] = {
            f"{int(k)}_steps": [float(lead_field_fluct[k - 1, 0]), float(lead_field_fluct[k - 1, 1])]
            for k in (1, 10, 40, 100, 200, 400) if k <= Hw}
        for ch, name in enumerate(("Vx", "Vy")):
            above = np.where(lead_field_fluct[:, ch] > 0.5)[0]
            results["windowed"][f"seconds_until_{name}_fluct_rel_l2_exceeds_0.5"] = float(
                (above[0] if len(above) else Hw) * dt)
        results["windowed"]["fluctuation_relative_l2_over_all_leads"] = {
            n: float(np.sqrt(werr[:, i].sum() / max(wflu[:, i].sum(), 1e-30))) for i, n in enumerate(("Vx", "Vy"))}

    # ---- files ----------------------------------------------------------------------
    steps = np.arange(1, len(target) + 1)
    with (out_dir / f"{key}_rollout_error_by_horizon.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        header = ["forecast_step", "forecast_time_s", "latent_rmse", "latent_relative_l2"]
        if auto_scores is not None:
            header += ["Vx_rel_l2", "Vy_rel_l2", "Vx_fluct_rel_l2", "Vy_fluct_rel_l2",
                       "Vx_floor_fluct_rel_l2", "Vy_floor_fluct_rel_l2"]
        wr.writerow(header)
        for i in range(len(target)):
            row = [int(steps[i]), float(steps[i] * dt), float(auto_metrics["per_step_rmse"][i]),
                   float(auto_metrics["per_step_relative_l2"][i])]
            if auto_scores is not None:
                a, fl = auto_scores, floor_scores
                row += [float(np.sqrt(a["err_sq"][i, c] / max(a["truth_sq"][i, c], 1e-30))) for c in range(2)]
                row += [float(np.sqrt(a["err_sq"][i, c] / max(a["fluct_sq"][i, c], 1e-30))) for c in range(2)]
                row += [float(np.sqrt(fl["err_sq"][i, c] / max(fl["fluct_sq"][i, c], 1e-30))) for c in range(2)]
            wr.writerow(row)
    with (out_dir / f"{key}_windowed_error_by_lead.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        header = ["lead_step", "lead_time_s", "latent_relative_l2"]
        if lead_field_fluct is not None:
            header += ["Vx_fluct_rel_l2", "Vy_fluct_rel_l2"]
        wr.writerow(header)
        for k in range(Hw):
            row = [k + 1, (k + 1) * dt, float(lead_latent_rel[k])]
            if lead_field_fluct is not None:
                row += [float(lead_field_fluct[k, 0]), float(lead_field_fluct[k, 1])]
            wr.writerow(row)

    plot_test(out_dir, key, dt, L, target, auto_mean, auto_metrics, lead_latent_rel, lead_field_fluct,
              auto_scores, floor_scores)
    return results


def plot_test(out_dir: Path, key: str, dt: float, L: int, target: np.ndarray, pred: np.ndarray,
              auto_metrics: dict, lead_latent_rel: np.ndarray, lead_field_fluct,
              auto_scores, floor_scores) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib unavailable; skipping plots (CSV/NPY/JSON outputs are saved).", flush=True)
        return
    t = (np.arange(len(target)) + L) * dt

    top = np.argsort(target.var(axis=0))[::-1][:4]
    fig, axes = plt.subplots(len(top), 1, figsize=(10, 2.2 * len(top)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, j in zip(axes, top):
        ax.plot(t, target[:, j], label="true", lw=1.2)
        ax.plot(t, pred[:, j], "--", label="autonomous rollout", lw=1.0)
        ax.set_ylabel(f"z[{j}]")
        ax.grid(True, alpha=0.3)
    axes[0].legend(ncol=2, fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"{key}: highest-variance latent coordinates")
    fig.tight_layout()
    fig.savefig(out_dir / f"{key}_latent_traces.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(t, np.maximum(auto_metrics["per_step_relative_l2"], 1e-8), label="autonomous latent rel-L2")
    if auto_scores is not None:
        for c, nme in enumerate(("Vx", "Vy")):
            ax.semilogy(t, np.maximum(np.sqrt(auto_scores["err_sq"][:, c] / np.maximum(auto_scores["fluct_sq"][:, c], 1e-30)), 1e-8),
                        label=f"{nme} field (fluctuation rel-L2)")
            ax.semilogy(t, np.maximum(np.sqrt(floor_scores["err_sq"][:, c] / np.maximum(floor_scores["fluct_sq"][:, c], 1e-30)), 1e-8),
                        ":", label=f"{nme} CAE floor")
    ax.set_xlabel("time (s)"); ax.set_ylabel("relative error"); ax.grid(True, alpha=0.3)
    ax.set_title("Autonomous rollout error"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out_dir / f"{key}_autonomous_error.png", dpi=150); plt.close(fig)

    lead_t = (np.arange(len(lead_latent_rel)) + 1) * dt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(lead_t, np.maximum(lead_latent_rel, 1e-8), label="latent rel-L2")
    if lead_field_fluct is not None:
        ax.semilogy(lead_t, np.maximum(lead_field_fluct[:, 0], 1e-8), label="Vx fluctuation rel-L2")
        ax.semilogy(lead_t, np.maximum(lead_field_fluct[:, 1], 1e-8), label="Vy fluctuation rel-L2")
    ax.set_xlabel("lead time (s)"); ax.set_ylabel("relative error"); ax.grid(True, alpha=0.3)
    ax.set_title("Multi-start windowed forecast error vs lead time"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / f"{key}_windowed_error.png", dpi=150); plt.close(fig)


def plot_history(out_dir: Path, history: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(history["epoch"], history["train_loss"], label="train (closed-loop, curriculum horizon)")
    val = np.asarray(history["val_loss"], dtype=float)
    if np.isfinite(val).any():
        ax.semilogy(history["epoch"], val, label="validation (fixed long horizon)")
    ax.set_xlabel("epoch"); ax.set_ylabel("weighted standardised MSE"); ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "lstm_training_history.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------
SWEEP_CONFIGS = [
    Config(128, 1, 40, 0.0),
    Config(256, 2, 40, 0.1),
    Config(256, 2, 80, 0.1),
    Config(384, 2, 40, 0.1),
    Config(256, 3, 40, 0.1),
    Config(512, 2, 40, 0.2),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Forced autoregressive LSTM ROM in the cylinder CAE latent space.")
    p.add_argument("--latent-dir", type=Path, default=Path("cae_cylinder_fast_output/latent_sequences"))
    p.add_argument("--cae-dir", type=Path, default=Path("cae_cylinder_fast_output"))
    p.add_argument("--output-dir", type=Path, default=Path("lstm_cylinder_rollout_output"))
    p.add_argument("--test-key", type=str, default=DEFAULT_TEST_KEY, choices=list(MULTISINE_KEYS))
    p.add_argument("--val-keys", nargs="+", default=None, choices=list(MULTISINE_KEYS),
                   help="Default: val_keys from the latent metadata (runs the CAE never trained on).")
    p.add_argument("--processed-test-file", type=Path, default=None,
                   help="Full-resolution (N,2,61,105) test-run field array (default: found via cae_summary.json).")
    p.add_argument("--no-forcing", action="store_true", help="Do not use y(t): unforced autonomous formulation.")
    p.add_argument("--latent-only", action="store_true", help="Skip decoding to velocity fields.")
    p.add_argument("--smoke-test", action="store_true", help="Tiny synthetic end-to-end check (no data needed).")
    p.add_argument("--eval-only", action="store_true", help="Skip training; evaluate checkpoints in --output-dir.")
    p.add_argument("--sweep", action="store_true", help="Pick hidden/layers/lookback from SWEEP_CONFIGS by validation.")
    # architecture
    p.add_argument("--hidden-size", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--lookback", type=int, default=40, help="True frames used to warm up / seed the rollout.")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--state-clip", type=float, default=8.0)
    # training
    p.add_argument("--horizons", type=str, default="8,16,32,64,128,256", help="Closed-loop horizon curriculum.")
    p.add_argument("--epochs-per-stage", type=int, default=16)
    p.add_argument("--windows-per-epoch", type=int, default=3072)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-unrolled", type=int, default=49152, help="Cap on batch*horizon (memory guard).")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-min", type=float, default=5e-5)
    p.add_argument("--stage-lr-decay", type=float, default=0.8)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.99)
    p.add_argument("--noise", type=float, default=0.02, help="Std of Gaussian noise on the standardised context.")
    p.add_argument("--tf-weight", type=float, default=0.25)
    p.add_argument("--tf-burn", type=int, default=8)
    p.add_argument("--loss-beta", type=float, default=0.5,
                   help="0 = every standardised latent dim weighted equally, 1 = weighted by variance.")
    p.add_argument("--val-horizon", type=int, default=256)
    p.add_argument("--val-window-stride", type=int, default=10)
    p.add_argument("--ensemble", type=int, default=3, help="Number of seeds averaged at test time.")
    p.add_argument("--no-refit", action="store_true",
                   help="Do not refit on train+val; each member uses train-only weights chosen by validation.")
    # evaluation
    p.add_argument("--eval-horizon", type=int, default=400, help="Windowed forecast length in frames (10 s).")
    p.add_argument("--eval-start-stride", type=int, default=80)
    p.add_argument("--decode-batch", type=int, default=128)
    p.add_argument("--num-threads", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def apply_smoke_overrides(args) -> None:
    args.hidden_size, args.num_layers, args.lookback = 48, 2, 12
    args.horizons, args.epochs_per_stage = "4,8,16", 3
    args.windows_per_epoch, args.batch_size = 192, 32
    args.val_horizon, args.eval_horizon, args.eval_start_stride = 24, 40, 40
    args.ensemble, args.latent_only, args.sweep = 2, True, False
    args.tf_burn = 4
    if str(args.output_dir) == "lstm_cylinder_rollout_output":
        args.output_dir = Path("lstm_smoke_output")


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        apply_smoke_overrides(args)
    args.horizon_list = [int(h) for h in args.horizons.split(",") if h.strip()]
    ints = [args.hidden_size, args.num_layers, args.lookback, args.epochs_per_stage, args.windows_per_epoch,
            args.batch_size, args.ensemble, args.eval_horizon, args.eval_start_stride, *args.horizon_list]
    if min(ints) < 1 or args.lookback < 2 or args.horizon_list != sorted(args.horizon_list):
        raise ValueError("Integer settings must be positive, lookback >= 2 and horizons increasing.")

    set_seed(args.seed)
    configure_torch_threads(args.num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    use_forcing = not args.no_forcing

    # ---- data --------------------------------------------------------------------------
    print("FORCED AUTOREGRESSIVE LATENT LSTM", flush=True)
    print(f"  Device: {device} | forcing y(t): {'ON' if use_forcing else 'OFF (--no-forcing)'}", flush=True)
    if args.smoke_test:
        runs, metadata = synthetic_dataset(0.025)
        print("  SMOKE TEST: synthetic latent data, field decoding disabled.", flush=True)
        if not use_forcing:
            for r in runs.values():
                r.u = None
    else:
        metadata = load_metadata(args.latent_dir)
    latent_dim = int(metadata["latent_dim"])
    dt = float(metadata.get("snapshot_interval_seconds", 0.025))
    test_key = args.test_key
    if test_key not in metadata.get("test_keys", [test_key]):
        raise ValueError(f"{test_key} is not a held-out test run in the latent metadata: {metadata.get('test_keys')}.")
    val_keys = list(args.val_keys or metadata.get("val_keys") or DEFAULT_VAL_KEYS)
    if test_key in val_keys:
        raise ValueError("The test run cannot also be a validation run.")
    train_keys = [k for k in MULTISINE_KEYS if k != test_key and k not in val_keys]
    if args.val_keys and set(val_keys) != set(metadata.get("val_keys", val_keys)):
        print("  NOTE: --val-keys differ from the CAE validation run; the CAE saw your validation run "
              "during training, so validation will be optimistic.", flush=True)
    if not args.smoke_test:
        print(f"  Loading latent sequences from {args.latent_dir}", flush=True)
        runs = load_runs(args.latent_dir, metadata, train_keys + val_keys + [test_key], latent_dim, use_forcing)
    print(f"  Latent dim {latent_dim} | dt {dt} s | train {train_keys} | val {val_keys} | test {test_key}", flush=True)
    train_runs = [runs[k] for k in train_keys]
    val_runs = [runs[k] for k in val_keys]
    test_run = runs[test_key]

    # ---- optional CAE decoding context (and a pre-flight check of the decode path) ------
    cae_ctx = None
    if not (args.latent_only or args.smoke_test):
        cae_ctx = load_cae_context(args, metadata, test_key, len(test_run.z), device)
        n_probe = min(128, len(test_run.z))
        probe = decode_and_score(cae_ctx["cae"], test_run.z[:n_probe], np.arange(n_probe), cae_ctx["truth"],
                                 cae_ctx["mean_field"], cae_ctx["field_std"], device, args.decode_batch)
        print(f"  Pre-flight: decoding TRUE latents of the first {n_probe} test frames gives fluctuation "
              f"rel-L2 {summarize_scores(probe)['fluctuation_relative_l2']}", flush=True)

    base_cfg = Config(args.hidden_size, args.num_layers, args.lookback, args.dropout)
    ckpt_paths = lambda: sorted(args.output_dir.glob("lstm_member_*.pth"))

    # ---- training ----------------------------------------------------------------------
    sweep_table = None
    if args.eval_only:
        members = [load_member(p, device) for p in ckpt_paths()]
        if not members:
            raise FileNotFoundError(f"No lstm_member_*.pth in {args.output_dir}.")
        args.state_clip = members[0]["state_clip"]
        print(f"  --eval-only: loaded {len(members)} member(s).", flush=True)
    else:
        for old in ckpt_paths():
            old.unlink()
        cfg = base_cfg
        if args.sweep:
            quick = copy.copy(args)
            quick.epochs_per_stage = max(2, args.epochs_per_stage // 2)
            sweep_table = []
            for i, cand in enumerate(SWEEP_CONFIGS):
                res = fit_member(cand, train_runs, val_runs, quick, dt, args.seed, device, label=f"sweep{i}")
                sweep_table.append({"config": asdict(cand), "best_val": res["best_val"], "best_epoch": res["best_epoch"]})
                print(f"  SWEEP {i}: {asdict(cand)} -> best val {res['best_val']:.4e} (epoch {res['best_epoch']})", flush=True)
                del res
                gc.collect()
            best = int(np.argmin([r["best_val"] for r in sweep_table]))
            cfg = SWEEP_CONFIGS[best]
            print(f"  SWEEP WINNER: {asdict(cfg)}", flush=True)
            (args.output_dir / "sweep_results.json").write_text(json.dumps(sweep_table, indent=2), encoding="utf-8")

        if args.no_refit:
            members = [fit_member(cfg, train_runs, val_runs, args, dt, args.seed + 1000 * i, device,
                                  label=f"member{i}") for i in range(args.ensemble)]
        else:
            selector = fit_member(cfg, train_runs, val_runs, args, dt, args.seed, device, label="select")
            best_epoch = selector["best_epoch"]
            print(f"  Validation selected epoch {best_epoch} (val loss {selector['best_val']:.4e}); "
                  f"refitting {args.ensemble} member(s) on train+val for {best_epoch} epochs.", flush=True)
            members = []
            for i in range(args.ensemble):
                m = fit_member(cfg, train_runs + val_runs, [], args, dt, args.seed + 1000 * (i + 1), device,
                               stop_epoch=best_epoch, label=f"refit{i}")
                m["selection_val_loss"] = selector["best_val"]
                m["history"] = selector["history"]      # keep the validated curves for the plots
                members.append(m)
        for i, m in enumerate(members):
            save_member(args.output_dir / f"lstm_member_{i}.pth", m, args.state_clip, use_forcing)
        print(f"  Saved {len(members)} checkpoint(s) to {args.output_dir}", flush=True)

    models = [instantiate(m, args.state_clip, device) for m in members]
    plot_history(args.output_dir, members[0]["history"])

    # ---- evaluation --------------------------------------------------------------------
    print("\nEVALUATING ON THE HELD-OUT TEST RUN", flush=True)
    results = evaluate_test(members, models, test_run, dt, args, cae_ctx, args.output_dir, device)

    summary = {
        "model": "forced residual autoregressive LSTM, closed-loop curriculum training, EMA, seed ensemble",
        "uses_forcing": use_forcing,
        "latent_dim": latent_dim,
        "config": asdict(members[0]["cfg"]),
        "ensemble_size": len(members),
        "refit_on_train_plus_val": bool(not args.no_refit and not args.eval_only),
        "best_epochs": [m["best_epoch"] for m in members],
        "horizon_curriculum": args.horizon_list,
        "train_keys": train_keys, "val_keys": val_keys, "test_key": test_key,
        "sweep": sweep_table,
        "n_parameters_per_member": members[0]["n_parameters"],
        "device": str(device),
        "test_results": results,
    }
    (args.output_dir / "lstm_rollout_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nRESULTS (test run " + test_key + ")", flush=True)
    print(f"  Teacher-forced one-step latent rel-L2   : {results['teacher_forced_one_step_latent']['relative_l2']:.4e}", flush=True)
    print(f"  Autonomous rollout latent rel-L2        : {results['autonomous_latent_ensemble_mean']['relative_l2']:.4e} "
          f"({results['autonomous_rollout_seconds']:.1f} s, one uninterrupted forecast)", flush=True)
    if "cae_reconstruction_floor" in results:
        fl = results["cae_reconstruction_floor"]["fluctuation_relative_l2"]
        au = results["autonomous_fields_ensemble_mean"]["fluctuation_relative_l2"]
        wi = results["windowed"]["fluctuation_relative_l2_over_all_leads"]
        print(f"  CAE floor (decode TRUE latents)  fluct rel-L2: Vx={fl['Vx']:.4e} Vy={fl['Vy']:.4e}", flush=True)
        print(f"  Autonomous rollout fields        fluct rel-L2: Vx={au['Vx']:.4e} Vy={au['Vy']:.4e}", flush=True)
        print(f"  Windowed {results['windowed']['horizon_seconds']:.0f}-s forecasts fluct rel-L2: "
              f"Vx={wi['Vx']:.4e} Vy={wi['Vy']:.4e}", flush=True)
    print(f"  Summary: {args.output_dir / 'lstm_rollout_summary.json'}", flush=True)

    del models, runs
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
