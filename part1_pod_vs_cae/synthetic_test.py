#!/usr/bin/env python3

"""
Generate a synthetic CFD dataset for the POD / CAE pipeline.

Output array convention
-----------------------
    X.shape = (n_snapshots, nx, ny, n_channels)

For this test case there is one scalar channel, so:

    X.shape = (N_SNAPSHOTS, NX, NY, 1)

The CAE and POD programs infer the grid size and channel count directly
from this array.
"""

import numpy as np


# ============================================================
# USER SETTINGS
# ============================================================

NX = 50
NY = 50
N_SNAPSHOTS = 500
N_CHANNELS = 1

OUTPUT_FILE = "X.npy"
SEED = 42


# ============================================================
# SYNTHETIC DATA
# ============================================================

rng = np.random.default_rng(SEED)
del rng  # Kept here so the seed can be reused for future tests.

sigma = 0.08

X_grid, Y_grid = np.meshgrid(
    np.linspace(0.0, 1.0, NX),
    np.linspace(0.0, 1.0, NY),
    indexing="ij",
)

data = np.empty(
    (N_SNAPSHOTS, NX, NY, N_CHANNELS),
    dtype=np.float32,
)

for i in range(N_SNAPSHOTS):

    t = i / (N_SNAPSHOTS - 1)

    xc = 0.2 + 0.6 * t
    yc = 0.5 + 0.2 * np.sin(2.0 * np.pi * t)

    field = np.exp(
        -(
            (X_grid - xc) ** 2
            + (Y_grid - yc) ** 2
        )
        / (2.0 * sigma**2)
    )

    # Store the scalar field in the single channel.
    data[i, :, :, 0] = field.astype(np.float32)


# ============================================================
# SAVE
# ============================================================

np.save(OUTPUT_FILE, data)

print("=" * 60)
print("Synthetic CFD data generated")
print("=" * 60)
print(f"Grid       : {NX} x {NY}")
print(f"Channels   : {N_CHANNELS}")
print(f"Snapshots  : {N_SNAPSHOTS:,}")
print(f"Shape      : {data.shape}")
print(f"Output     : {OUTPUT_FILE}")
