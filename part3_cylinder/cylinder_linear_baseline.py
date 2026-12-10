#!/usr/bin/env python3
"""Classical baselines for the oscillating-cylinder wake that run from the saved Kaggle outputs
(no .mat file needed).

  A) DYNAMICS baseline - forced LINEAR model in the same 32-d CAE latent space:
         z_{k+1} = z_k + W [z_k, ..., z_{k-p+1}, e_k, e_{k+1}, 1],   e_k = [y, dy/dt]
     (ARX / DMD-with-control), ridge least squares.  Lags p and ridge are chosen on the validation
     run A0p20_2 (fit on the 10 training runs), then refit on train + val - the same protocol as the
     LSTM.  Latents are decoded with the SAME CAE, so the only difference to the SciML model is
     linear vs LSTM dynamics.  Also reported: "persistence" (z stays at its last warm-up value).

Same split, warm-up (40 frames), 10-s windows (every 80 frames) and metric
(fluctuation rel-L2 = ||V_pred - V_true|| / ||V_true - V_mean_train||) as lstm_cylinder_rollout.py.

Usage (defaults point at kaggle_outputs/ and results/):
    python part3_cylinder/cylinder_linear_baseline.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from cae_cylinder_fast import find_cae_checkpoint, load_cae, load_normalizer_file  # noqa: E402
from cylinder_pod_baseline import fit_arx, one_step, rollout  # noqa: E402

TRAIN_KEYS = ["A0p05_1", "A0p05_2", "A0p10_1", "A0p10_2", "A0p15_1", "A0p15_2",
              "A0p20_1", "A0p25_2", "A0p30_1", "A0p30_2"]
VAL_KEY, TEST_KEY = "A0p20_2", "A0p25_1"
DT, L, HW, STRIDE = 0.025, 40, 400, 80


def exo(y):
    v = np.gradient(y, DT)
    return np.stack([y, v], axis=1)


class Decoder:
    def __init__(self, cae_dir: Path, device):
        ckpt = find_cae_checkpoint(cae_dir, latent_dim=32)
        self.model, _ = load_cae(ckpt, device)
        self.mean, self.std = load_normalizer_file(cae_dir / "cae_normalizer.npz")
        self.device = device

    @torch.no_grad()
    def __call__(self, z, batch=128):
        out = []
        for s in range(0, len(z), batch):
            zz = torch.from_numpy(np.asarray(z[s:s + batch], dtype=np.float32)).to(self.device)
            out.append(self.model.decode(zz).cpu().numpy())
        return np.concatenate(out) * self.std[None, :, None, None] + self.mean[None]


def fluct_err(pred, truth, mean):
    """per-channel summed squared error and fluctuation energy"""
    return (np.square(pred - truth).sum(axis=(0, 2, 3)),
            np.square(truth.astype(np.float64) - mean).sum(axis=(0, 2, 3)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latent-dir", type=Path, default=HERE / "kaggle_outputs/latent_sequences")
    ap.add_argument("--cae-dir", type=Path, default=HERE / "kaggle_outputs/cae")
    ap.add_argument("--test-field", type=Path, default=HERE / "kaggle_outputs/test_fields/A0p25_1_VxVy.npy")
    ap.add_argument("--lstm-summary", type=Path, default=HERE / "kaggle_outputs/lstm/lstm_rollout_summary.json")
    ap.add_argument("--output-dir", type=Path, default=HERE / "results/baseline_output")
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Z = {k: np.load(args.latent_dir / f"{k}_latent.npy").astype(np.float64) for k in TRAIN_KEYS + [VAL_KEY, TEST_KEY]}
    Y = {k: np.load(args.latent_dir / f"{k}_y.npy").astype(np.float64) for k in Z}
    e_all = np.concatenate([exo(Y[k]) for k in TRAIN_KEYS])
    e_mu, e_sd = e_all.mean(0), e_all.std(0)
    E = {k: (exo(Y[k]) - e_mu) / e_sd for k in Z}
    z_all = np.concatenate([Z[k] for k in TRAIN_KEYS])
    z_mu, z_sd = z_all.mean(0), z_all.std(0)
    Zn = {k: (Z[k] - z_mu) / z_sd for k in Z}
    clip = 5.0 * np.abs(np.concatenate([Zn[k] for k in TRAIN_KEYS])).max()

    # ---- model selection on the validation run
    sel, best = [], None
    Av, Ev = Zn[VAL_KEY], np.vstack([E[VAL_KEY], E[VAL_KEY][-1:]])
    for p in (1, 2, 4, 8, 16):
        for ridge in (1e-8, 1e-6, 1e-4, 1e-2):
            W = fit_arx([(Zn[k], E[k]) for k in TRAIN_KEYS], p, ridge)
            pred = rollout(W, Av, Ev, L, len(Av) - L, p, clip)
            err = float(np.linalg.norm(pred - Av[L:]) / np.linalg.norm(Av[L:]))
            sel.append({"lags": p, "ridge": ridge, "val_rollout_latent_rel_l2_norm": err})
            print(f"  val: lags={p:2d} ridge={ridge:.0e} -> rollout rel-L2 (normalised latent) {err:.4f}", flush=True)
            if np.isfinite(err) and (best is None or err < best[0]):
                best = (err, p, ridge)
    _, p, ridge = best
    print(f"Selected lags={p}, ridge={ridge:.0e}; refit on train + val", flush=True)
    W = fit_arx([(Zn[k], E[k]) for k in TRAIN_KEYS + [VAL_KEY]], p, ridge)

    # ---- test
    At, Et = Zn[TEST_KEY], np.vstack([E[TEST_KEY], E[TEST_KEY][-1:]])
    N = len(At)
    target = Z[TEST_KEY][L:]
    den = lambda a: a * z_sd + z_mu
    lat_rel = lambda a: float(np.linalg.norm(a - target) / np.linalg.norm(target))
    os_lat = den(one_step(W, At, Et[:-1], L, p))
    auto_lat = den(rollout(W, At, Et, L, N - L, p, clip))
    pers_lat = np.repeat(Z[TEST_KEY][L - 1:L], N - L, axis=0)

    dec = Decoder(args.cae_dir, device)
    truth = np.load(args.test_field, mmap_mode="r")
    if truth.ndim != 4 or tuple(truth.shape[1:]) != (2, 61, 105) or len(truth) != N:
        raise ValueError(f"Unexpected full-resolution test field shape: {truth.shape}; expected (N,2,61,105).")
    tgt = np.asarray(truth[L:], dtype=np.float32)
    mean64 = dec.mean.astype(np.float64)[None]

    def field_rel(lat):
        e, f = fluct_err(dec(lat), tgt, mean64)
        return np.sqrt(e / f)

    floor = field_rel(target)
    auto_f = field_rel(auto_lat)
    os_fields = dec(os_lat)
    os_f = field_rel(os_lat)
    pers_f = field_rel(pers_lat)
    auto_fields = dec(auto_lat)
    np.save(out / f"{TEST_KEY}_linear_one_step_fields.npy",
            os_fields.transpose(0, 2, 3, 1).astype(np.float32))
    np.save(out / f"{TEST_KEY}_linear_rollout_fields.npy",
            auto_fields.transpose(0, 2, 3, 1).astype(np.float32))
    per_frame_lin = np.sqrt(np.square(auto_fields - tgt).sum(axis=(2, 3)) / np.square(tgt - mean64).sum(axis=(2, 3)))
    np.save(out / f"{TEST_KEY}_linear_rollout_latent.npy", auto_lat.astype(np.float32))

    origins = np.arange(0, N - L - HW + 1, STRIDE)
    if len(origins) != 20:
        raise ValueError(f"Expected 20 ten-second forecast starts; found {len(origins)}.")
    werr, wflu = np.zeros((HW, 2)), np.zeros((HW, 2))
    for o in origins:
        s = o + L
        pr = dec(den(rollout(W, At, Et, s, HW, p, clip)))
        tr = np.asarray(truth[s:s + HW], dtype=np.float64)
        werr += np.square(pr - tr).sum(axis=(2, 3))
        wflu += np.square(tr - mean64).sum(axis=(2, 3))
    win = np.sqrt(werr.sum(0) / wflu.sum(0))
    lead = np.sqrt(werr / wflu)

    lstm = json.loads(args.lstm_summary.read_text())["test_results"] if args.lstm_summary else None
    summary = {
        "split": {"train": TRAIN_KEYS, "val": VAL_KEY, "test": TEST_KEY},
        "linear_latent_model": {"lags": p, "ridge": ridge, "n_parameters": int(W.size), "selection": sel,
                                "one_step_latent_rel_l2": lat_rel(os_lat),
                                "autonomous_latent_rel_l2": lat_rel(auto_lat),
                                "one_step_fields_fluct_rel_l2": dict(zip(("Vx", "Vy"), os_f.tolist())),
                                "autonomous_fields_fluct_rel_l2": dict(zip(("Vx", "Vy"), auto_f.tolist())),
                                "windowed_10s_fluct_rel_l2": dict(zip(("Vx", "Vy"), win.tolist())),
                                "windowed_by_lead_steps": {str(s): lead[s - 1].tolist() for s in (1, 10, 40, 100, 200, 400)}},
        "persistence": {"autonomous_latent_rel_l2": lat_rel(pers_lat),
                        "autonomous_fields_fluct_rel_l2": dict(zip(("Vx", "Vy"), pers_f.tolist()))},
        "cae_floor_fluct_rel_l2": dict(zip(("Vx", "Vy"), floor.tolist())),
        "windowed_protocol": {"n_starts": int(len(origins)), "horizon_frames": HW,
                              "horizon_seconds": HW * DT, "start_stride_frames": STRIDE},
        "metric_definition": "fluctuation relative L2 = ||prediction-truth|| / ||truth-training_mean_field||",
    }
    (out / "cylinder_baseline_summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(out / "cylinder_baseline_arrays.npz", lead_linear=lead,
                        per_frame_linear=per_frame_lin)

    print(f"\nRESULTS on test run {TEST_KEY} (fluctuation rel-L2, Vx / Vy)")
    print(f"  CAE reconstruction floor        : {floor[0]:.4f} / {floor[1]:.4f}")
    print(f"  Persistence rollout             : {pers_f[0]:.4f} / {pers_f[1]:.4f}")
    print(f"  Linear latent one-step          : {os_f[0]:.4f} / {os_f[1]:.4f}")
    print(f"  Linear latent 49-s rollout      : {auto_f[0]:.4f} / {auto_f[1]:.4f}")
    print(f"  Linear latent 10-s windows      : {win[0]:.4f} / {win[1]:.4f}")
    if lstm:
        a = lstm["autonomous_fields_ensemble_mean"]["fluctuation_relative_l2"]
        w = lstm["windowed"]["fluctuation_relative_l2_over_all_leads"]
        print(f"  LSTM 49-s rollout (Kaggle)      : {a['Vx']:.4f} / {a['Vy']:.4f}")
        print(f"  LSTM 10-s windows (Kaggle)      : {w['Vx']:.4f} / {w['Vy']:.4f}")
    np.savetxt(out / f"{TEST_KEY}_linear_autonomous_error.csv",
               np.column_stack([np.arange(1, len(per_frame_lin) + 1) * DT, per_frame_lin]),
               delimiter=",", header="forecast_time_s,Vx_fluct_rel_l2,Vy_fluct_rel_l2", comments="")
    print(f"Saved {out / 'cylinder_baseline_summary.json'}")


if __name__ == "__main__":
    main()
