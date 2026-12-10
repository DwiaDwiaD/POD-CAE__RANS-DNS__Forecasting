#!/usr/bin/env python3
"""Classical baseline for the oscillating-cylinder wake: POD + forced linear dynamics.

This is the "POD + linear dynamics" baseline from the AE646 project bank (theme 5), built to be
directly comparable with the SciML pipeline (CAE -> forced LSTM in latent space):

  * SAME runs:      train = 10 multisine runs, validation = A0p20_2, test = A0p25_1
                    (identical to cae_cylinder_fast.py / lstm_cylinder_rollout.py)
  * SAME input:     imposed displacement y(t) and its derivatives  e_k = [y, dy/dt, d2y/dt2]
  * SAME protocol:  40 true frames warm-up, then ONE uninterrupted forecast to the end of the
                    test run, plus multi-start 10-s (400-frame) windowed forecasts every 80 frames
  * SAME metric:    fluctuation relative L2 per velocity component,
                        ||V_pred - V_true|| / ||V_true - V_mean_train||

Method
  1. Fluctuations are normalised exactly like the CAE input: subtract the training-run temporal
     mean field, divide by one training std per component (Vx, Vy).
  2. POD basis from the training runs (method of snapshots).  r = 32 modes by default, i.e. the
     same reduced dimension as the CAE latent space.
  3. Forced linear model in POD-coefficient space (ARX / DMD-with-control):
        a_{k+1} = a_k + W [a_k, ..., a_{k-p+1}, e_k, e_{k+1}, 1]
     fitted by ridge least squares.  Lag p and ridge strength are chosen on the validation run
     (autonomous-rollout error), then the model is refit on train + validation (as the LSTM is).

Usage
    python cylinder_pod_baseline.py --mat-file oscillating_cylinder_benchmark_dataset_v4.mat
    (optional) --cae-normalizer <cae_dir>/cae_normalizer.npz   to use the CAE's exact mean/std
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

MULTISINE_KEYS = ("A0p05_1", "A0p05_2", "A0p10_1", "A0p10_2", "A0p15_1", "A0p15_2",
                  "A0p20_1", "A0p20_2", "A0p25_1", "A0p25_2", "A0p30_1", "A0p30_2")
TEST_KEY, VAL_KEY = "A0p25_1", "A0p20_2"
TRAIN_KEYS = [k for k in MULTISINE_KEYS if k not in (TEST_KEY, VAL_KEY)]
NY, NX, NPTS = 61, 105, 6405
DT = 0.025
LOOKBACK, EVAL_HORIZON, EVAL_STRIDE = 40, 400, 80


# ----------------------------------------------------------------------------- data
def grid_order(grid_points: np.ndarray) -> np.ndarray:
    gp = np.squeeze(np.asarray(grid_points, dtype=np.float64))
    x, y = (gp[0], gp[1]) if gp.shape == (2, NPTS) else (gp[:, 0], gp[:, 1])
    ix = np.searchsorted(np.unique(x), x)
    iy = np.searchsorted(np.unique(y), y)
    return np.argsort(iy * NX + ix)          # same image layout as the CAE preprocessing


def read_field(group: h5py.Group, name: str) -> np.ndarray:
    d = group[name]
    a = np.asarray(d[()], dtype=np.float32)
    return a.T if a.shape[0] == NPTS else a   # -> (Nt, 6405)


def load_runs(mat_file: Path) -> dict:
    runs = {}
    with h5py.File(mat_file, "r") as h5:
        ms = h5["data_structure"]["multisines"]
        order = grid_order(ms[MULTISINE_KEYS[0]]["grid_points"][()])
        for key in MULTISINE_KEYS:
            g = ms[key]
            vx, vy = read_field(g, "Vx_grid")[:, order], read_field(g, "Vy_grid")[:, order]
            y = np.squeeze(np.asarray(g["y"][()], dtype=np.float64))
            n = min(len(y), vx.shape[0])
            runs[key] = {"V": np.stack([vx[:n], vy[:n]], axis=1).reshape(n, 2, NY, NX), "y": y[:n]}
            print(f"  loaded {key}: {n} frames", flush=True)
    return runs


def exo(y: np.ndarray) -> np.ndarray:
    v = np.gradient(y, DT)
    return np.stack([y, v, np.gradient(v, DT)], axis=1)


# ----------------------------------------------------------------------------- POD
def fit_pod(runs, mean, std, r, stride):
    X = np.concatenate([((runs[k]["V"][::stride] - mean) / std[:, None, None]).reshape(-1, 2 * NPTS)
                        for k in TRAIN_KEYS]).astype(np.float64)          # (M, D)
    C = X @ X.T                                                           # snapshot method
    lam, V = np.linalg.eigh(C)
    lam, V = lam[::-1], V[:, ::-1]
    lam = np.maximum(lam, 0.0)
    Phi = (X.T @ V[:, :r]) / np.sqrt(lam[:r])[None]                       # (D, r) orthonormal modes
    energy = lam / lam.sum()
    return Phi.astype(np.float32), energy


def project(V, mean, std, Phi):
    return (((V - mean) / std[:, None, None]).reshape(len(V), -1) @ Phi).astype(np.float64)


def lift(a, mean, std, Phi):
    return (a @ Phi.T).reshape(len(a), 2, NY, NX) * std[:, None, None] + mean


def fluct_rel(pred, truth, mean):
    err = np.square(pred - truth).sum(axis=(0, 2, 3))
    flu = np.square(truth - mean).sum(axis=(0, 2, 3))
    return np.sqrt(err / flu)


# ----------------------------------------------------------------------------- ARX model
def features(A, E, k, p):
    lags = [A[k - j] for j in range(p)]
    return np.concatenate(lags + [E[k], E[k + 1], [1.0]])


def fit_arx(seqs, p, ridge):
    rows, targets = [], []
    for A, E in seqs:
        for k in range(p - 1, len(A) - 1):
            rows.append(features(A, E, k, p))
            targets.append(A[k + 1] - A[k])
    F, T = np.asarray(rows), np.asarray(targets)
    scale = np.maximum(F.std(axis=0), 1e-8)
    scale[-1] = 1.0
    Fs = F / scale
    W = np.linalg.solve(Fs.T @ Fs + ridge * len(Fs) * np.eye(Fs.shape[1]), Fs.T @ T)
    return W / scale[:, None]


def rollout(W, A_true, E, start, steps, p, clip):
    A = A_true.copy()
    for k in range(start - 1, start - 1 + steps):
        A[k + 1] = np.clip(A[k] + features(A, E, k, p) @ W, -clip, clip)
    return A[start:start + steps]


def one_step(W, A, E, start, p):
    return np.asarray([A[k] + features(A, E, k, p) @ W for k in range(start - 1, len(A) - 1)])


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat-file", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("cylinder_pod_baseline_output"))
    ap.add_argument("--modes", type=int, default=32, help="POD modes (32 = CAE latent dimension)")
    ap.add_argument("--pod-stride", type=int, default=4, help="frame stride for building the POD basis")
    ap.add_argument("--cae-normalizer", type=Path, default=None)
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    print("Loading multisine runs...", flush=True)
    runs = load_runs(args.mat_file)

    # normalisation identical to CylinderNormalizer (train runs, frame stride 2)
    tr = np.concatenate([runs[k]["V"][::2] for k in TRAIN_KEYS]).astype(np.float64)
    mean = tr.mean(axis=0)
    std = np.sqrt(np.square(tr - mean).mean(axis=(0, 2, 3)))
    del tr
    if args.cae_normalizer is not None and args.cae_normalizer.is_file():
        z = np.load(args.cae_normalizer)
        print(f"CAE normaliser check: max|mean diff| = {np.abs(z['mean_field'] - mean).max():.3e}, "
              f"std CAE {z['std']} vs here {std}", flush=True)
        mean, std = z["mean_field"].astype(np.float64), z["std"].astype(np.float64)

    print(f"Fitting POD on {len(TRAIN_KEYS)} training runs (stride {args.pod_stride})...", flush=True)
    Phi_full, energy = fit_pod(runs, mean, std, max(args.modes, 128), args.pod_stride)
    cum = np.cumsum(energy)
    r = args.modes
    Phi = Phi_full[:, :r]
    print(f"  energy captured by {r} modes: {100 * cum[r - 1]:.3f}%", flush=True)
    req = {f"{int(100 * t)}%": int(np.searchsorted(cum, t) + 1) for t in (0.9, 0.95, 0.99, 0.999)}
    print(f"  modes for 90/95/99/99.9% energy: {req}", flush=True)

    A = {k: project(runs[k]["V"], mean, std, Phi) for k in MULTISINE_KEYS}
    raw_E = {k: exo(runs[k]["y"]) for k in MULTISINE_KEYS}
    e_all = np.concatenate([raw_E[k] for k in TRAIN_KEYS])
    e_mu, e_sd = e_all.mean(0), e_all.std(0)
    E = {k: (raw_E[k] - e_mu) / e_sd for k in MULTISINE_KEYS}
    clip = 5.0 * np.abs(np.concatenate([A[k] for k in TRAIN_KEYS])).max()

    test = runs[TEST_KEY]["V"]
    N = len(test)
    tgt = test[LOOKBACK:]

    # POD projection floor (best a 32-mode linear representation can do), and r-sweep
    floor = fluct_rel(lift(A[TEST_KEY][LOOKBACK:], mean, std, Phi), tgt, mean)
    floor_sweep = {}
    for rr in (2, 4, 8, 16, 32, 64, 128):
        Ar = project(test[LOOKBACK:], mean, std, Phi_full[:, :rr])
        floor_sweep[rr] = fluct_rel(lift(Ar, mean, std, Phi_full[:, :rr]), tgt, mean).tolist()
    print(f"POD-{r} projection floor (test fluct rel-L2): Vx={floor[0]:.4e} Vy={floor[1]:.4e}", flush=True)

    # model selection on the validation run (fit on train runs only)
    Aval, Eval = A[VAL_KEY], E[VAL_KEY]
    best = None
    sel_log = []
    for p in (1, 2, 4, 8):
        for ridge in (1e-8, 1e-6, 1e-4, 1e-2):
            W = fit_arx([(A[k], E[k]) for k in TRAIN_KEYS], p, ridge)
            pred = rollout(W, Aval, Eval, LOOKBACK, len(Aval) - LOOKBACK - 1, p, clip)
            err = float(np.linalg.norm(pred - Aval[LOOKBACK:LOOKBACK + len(pred)]) /
                        np.linalg.norm(Aval[LOOKBACK:LOOKBACK + len(pred)]))
            sel_log.append({"lags": p, "ridge": ridge, "val_rollout_coeff_rel_l2": err})
            print(f"  val: lags={p} ridge={ridge:.0e} -> rollout coeff rel-L2 {err:.4f}", flush=True)
            if np.isfinite(err) and (best is None or err < best[0]):
                best = (err, p, ridge)
    _, p, ridge = best
    print(f"Selected lags={p}, ridge={ridge:.0e}; refitting on train + validation", flush=True)
    W = fit_arx([(A[k], E[k]) for k in TRAIN_KEYS + [VAL_KEY]], p, ridge)

    At, Et = A[TEST_KEY], E[TEST_KEY]
    # 1) teacher-forced one step
    os_pred = one_step(W, At, Et, LOOKBACK, p)
    os_coeff = float(np.linalg.norm(os_pred - At[LOOKBACK:]) / np.linalg.norm(At[LOOKBACK:]))
    os_field = fluct_rel(lift(os_pred, mean, std, Phi), tgt, mean)
    # 2) one uninterrupted autonomous rollout (pad last frame: rollout needs E[k+1])
    Et_pad = np.vstack([Et, Et[-1:]])
    auto = rollout(W, At, Et_pad, LOOKBACK, N - LOOKBACK, p, clip)
    auto_fields = lift(auto, mean, std, Phi)
    auto_field = fluct_rel(auto_fields, tgt, mean)
    auto_coeff = float(np.linalg.norm(auto - At[LOOKBACK:]) / np.linalg.norm(At[LOOKBACK:]))
    # 3) multi-start 10-s windows
    origins = np.arange(0, N - LOOKBACK - EVAL_HORIZON + 1, EVAL_STRIDE)
    werr = np.zeros((EVAL_HORIZON, 2))
    wflu = np.zeros((EVAL_HORIZON, 2))
    for o in origins:
        s = o + LOOKBACK
        pr = lift(rollout(W, At, Et_pad, s, EVAL_HORIZON, p, clip), mean, std, Phi)
        tr_ = test[s:s + EVAL_HORIZON]
        werr += np.square(pr - tr_).sum(axis=(2, 3))
        wflu += np.square(tr_ - mean).sum(axis=(2, 3))
    win_overall = np.sqrt(werr.sum(0) / wflu.sum(0))
    lead = np.sqrt(werr / wflu)

    # per-frame error history for plotting
    per_frame = np.sqrt(np.square(auto_fields - tgt).sum(axis=(2, 3)) /
                        np.square(tgt - mean).sum(axis=(2, 3)))
    floor_frame = np.sqrt(np.square(lift(A[TEST_KEY][LOOKBACK:], mean, std, Phi) - tgt).sum(axis=(2, 3)) /
                          np.square(tgt - mean).sum(axis=(2, 3)))

    summary = {
        "method": "POD (train runs) + forced linear ARX in POD space, ridge least squares",
        "split": {"train": TRAIN_KEYS, "val": VAL_KEY, "test": TEST_KEY},
        "pod_modes": r, "pod_energy_captured": float(cum[r - 1]), "modes_for_energy": req,
        "selected_lags": p, "selected_ridge": ridge, "model_selection": sel_log,
        "n_parameters": int(W.size),
        "pod_projection_floor_fluct_rel_l2": {"Vx": float(floor[0]), "Vy": float(floor[1])},
        "pod_projection_floor_by_modes": {str(k): {"Vx": v[0], "Vy": v[1]} for k, v in floor_sweep.items()},
        "teacher_forced_one_step": {"coeff_rel_l2": os_coeff, "fluct_rel_l2": {"Vx": float(os_field[0]), "Vy": float(os_field[1])}},
        "autonomous_rollout": {"seconds": float((N - LOOKBACK) * DT), "coeff_rel_l2": auto_coeff,
                               "fluct_rel_l2": {"Vx": float(auto_field[0]), "Vy": float(auto_field[1])}},
        "windowed_10s": {"n_starts": int(len(origins)),
                         "fluct_rel_l2_over_all_leads": {"Vx": float(win_overall[0]), "Vy": float(win_overall[1])},
                         "by_lead_steps": {str(s): lead[s - 1].tolist() for s in (1, 10, 40, 100, 200, 400)}},
    }
    (out / "pod_baseline_summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(out / "pod_baseline_arrays.npz", energy=energy, per_frame=per_frame,
                        floor_frame=floor_frame, lead=lead, auto_coeff=auto.astype(np.float32),
                        true_coeff=At[LOOKBACK:].astype(np.float32))
    np.save(out / f"{TEST_KEY}_pod_rollout_fields.npy", auto_fields.astype(np.float32))

    print("\nRESULTS (test run %s)" % TEST_KEY)
    print(f"  POD-{r} projection floor   fluct rel-L2: Vx={floor[0]:.4e} Vy={floor[1]:.4e}")
    print(f"  Teacher-forced one-step    fluct rel-L2: Vx={os_field[0]:.4e} Vy={os_field[1]:.4e} (coeff {os_coeff:.4e})")
    print(f"  Autonomous rollout fields  fluct rel-L2: Vx={auto_field[0]:.4e} Vy={auto_field[1]:.4e} (coeff {auto_coeff:.4e})")
    print(f"  Windowed 10-s forecasts    fluct rel-L2: Vx={win_overall[0]:.4e} Vy={win_overall[1]:.4e}")
    print(f"  Summary: {out / 'pod_baseline_summary.json'}")


if __name__ == "__main__":
    main()
