"""Data preparation only: build the two channel-flow files that main.py expects.

Usage (from part1_pod_vs_cae/):
    python prepare_channel_data.py <folder with dataset_config.json, fields_training_truth.dat, fields_test_truth.dat>

Writes
    dataset/french_fluid_dataset/reconstructed_test_full.npy
        all 4 simulations of the official TEST split, full 128 x 96 x 4 domain (5120 snapshots)  -> training set
    dataset/separated_simulations_full_domain/training/simulation_001.npy
        1st simulation of the official TRAINING split (W+ = 0), full domain (1280 snapshots)      -> test set
The 64 x 32 sub-domains (2 x 3 tiles per slice) are stitched exactly as read_data.reconstruct_full_domain()
of the dataset authors does; the .dat files are read through a memory map so they are never fully loaded.
"""
import json
import sys
from pathlib import Path

import numpy as np


def stitch(dat_file: Path, n_samples: int, fields_shape, n_use: int) -> np.ndarray:
    mm = np.memmap(dat_file, dtype=np.float32, mode="r", shape=(n_samples, *fields_shape), order="F")
    full = np.zeros((n_use // 6, 128, 96, 4), dtype=np.float32)
    for start in range(0, n_use, 6 * 256):                     # chunks of 256 full snapshots
        stop = min(start + 6 * 256, n_use)
        sub = np.asarray(mm[start:stop])
        for k in range(stop - start):
            s = start + k
            ix, iz = divmod(s % 6, 3)
            full[s // 6, ix * 64:(ix + 1) * 64, iz * 32:(iz + 1) * 32] = sub[k]
    return full


def main():
    src = Path(sys.argv[1])
    here = Path(__file__).resolve().parent
    cfg = json.loads((src / "dataset_config.json").read_text())
    per_sim = 2 * cfg["n_phase"] * cfg["n_cycles"] * cfg["subdomains"]          # 7680 sub-domain samples
    train_out = here / "dataset" / "french_fluid_dataset" / "reconstructed_test_full.npy"
    test_out = here / "dataset" / "separated_simulations_full_domain" / "training" / "simulation_001.npy"
    train_out.parent.mkdir(parents=True, exist_ok=True)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    tr = stitch(src / "fields_test_truth.dat", cfg["total_test_size"], cfg["fields_shape"], cfg["total_test_size"])
    np.save(train_out, tr)
    print("saved", train_out, tr.shape)
    del tr
    te = stitch(src / "fields_training_truth.dat", cfg["total_training_size"], cfg["fields_shape"], per_sim)
    np.save(test_out, te)
    print("saved", test_out, te.shape)


if __name__ == "__main__":
    main()
