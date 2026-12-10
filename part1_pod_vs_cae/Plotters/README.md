# EigenFlow Unified Plotting Tool

## Why this replaces the 8 old plotting scripts

The old plotting folder had separate programs for:

- original snapshot generation
- original video generation
- POD snapshot generation
- POD video/comparison generation
- CAE snapshot generation
- CAE video/comparison generation
- CAE/POD/Original comparison

Those programs were tied to the old `test_X` directory layout and manually hard-coded latent dimension/mode values.

This version uses **one plotting program** and takes the current experiment output as input.

The current `Main_Codes` convention is:

```text
dataset .npy
    shape = (n_snapshots, nx, ny, n_channels)
```

POD internally flattens that to

```text
(n_channels * nx * ny, n_snapshots)
```

and writes a reconstructed 4-D array back to the results directory. The current POD code explicitly documents this convention. CAE similarly loads the 4-D `(N,H,W,C)` data, trains on channel-first tensors, and returns the test reconstruction in `(N,H,W,C)` format.

## Current project layout

The plotting code is intended to sit here:

```text
Synthetic_Data/
│
├── run_all.py
├── Main_Codes/
│   ├── main.py
│   ├── POD.py
│   ├── CAE.py
│   ├── ...
│   ├── dataset/
│   │   └── separated_simulations_full_domain/
│   │       └── training/
│   │           └── simulation_001.npy
│   │
│   └── results/
│       └── simulation_001/
│           ├── simulation_001.log
│           ├── simulation_001_CAE_train_test_split.npz
│           ├── simulation_001_POD_modes_<r>.npy
│           ├── simulation_001_CAE_latentdim_<z>.npy
│           └── simulation_001_CAE_latentdim_<z>.pth
│
└── Plotters/
    └── cfd_plotter.py
```

The exact `<r>` and `<z>` are discovered automatically.

## Main command

From the `Plotters` directory:

```bash
python cfd_plotter.py ^
  --input ../Main_Codes/dataset/separated_simulations_full_domain/training/simulation_001.npy ^
  --results ../Main_Codes/results/simulation_001 ^
  --output simulation_001_plots ^
  --fields u v Vmag vorticity ^
  --channel-names u v ^
  --video
```

On Linux/macOS replace `^` with `\` or write the command on one line.

### For a quick test

Use only five frames and skip video:

```bash
python cfd_plotter.py \
  --input ../Main_Codes/dataset/separated_simulations_full_domain/training/simulation_001.npy \
  --results ../Main_Codes/results/simulation_001 \
  --output test_plots \
  --fields u v Vmag vorticity \
  --channel-names u v \
  --max-frames 5
```

## Automatic POD/CAE result selection

If mode/latent dimension is not specified:

```text
--pod-modes      highest available POD mode count
--cae-latent     highest available CAE latent dimension
```

For example, if the result directory contains:

```text
simulation_001_POD_modes_12.npy
simulation_001_POD_modes_20.npy
simulation_001_CAE_latentdim_10.npy
simulation_001_CAE_latentdim_20.npy
simulation_001_CAE_latentdim_30.npy
```

the plotter automatically selects:

```text
POD: r = 20
CAE: z = 30
```

You can override this:

```bash
--pod-modes 12 --cae-latent 20
```

## What gets plotted

For every requested field, the program can create:

### 1. Original

A filled contour plot:

```text
Original CFD field
```

### 2. POD

For every selected snapshot:

```text
Original | POD Reconstruction | Absolute Error
                    +
        Relative L2 error history
```

The original and reconstructed fields use the **same colour scale**, so colour differences have physical meaning.

### 3. CAE

The same layout:

```text
Original | CAE Reconstruction | Absolute Error
                    +
        Relative L2 error history
```

Important: CAE reconstruction is saved only for the **test snapshots**. The plotter reads:

```text
simulation_001_CAE_train_test_split.npz
```

and uses `test_indices` to recover the corresponding global snapshot number. This avoids incorrectly comparing a CAE test reconstruction with the wrong original snapshot.

### 4. CAE vs POD vs Original

On the common CAE test snapshots:

```text
Original | CAE | POD
CAE error | POD error | CAE/POD L2 histories
```

This is the main comparison figure for the project.

## Contour plots

The spatial plots use Matplotlib `contourf`, not just `imshow`.

That means the output is a genuine filled contour representation of the field on the supplied structured grid.

For example:

```text
u
v
Vmag = sqrt(u² + v²)
ω = ∂v/∂x - ∂u/∂y
```

For `vorticity`, the plotter requires `u` and `v`.

## Channels

The plotter is designed around an N-channel dataset.

Examples:

### 1-channel

```bash
--channel-names Field
--fields Field
```

### 2-channel velocity

```bash
--channel-names u v
--fields u v Vmag vorticity
```

### 4-channel flow

```bash
--channel-names u v w p
--fields u v w p Vmag vorticity
```

`Vmag` and `vorticity` are derived automatically when `u` and `v` are available.

## Mesh / grid

For the current synthetic/simulation arrays, the data are already on a structured `(nx, ny)` grid, so a separate mesh file is not required for plotting topology.

If physical coordinates are available, they can be supplied as:

```text
mesh.npz
    x = shape (nx,) or (nx,ny)
    y = shape (ny,) or (nx,ny)
```

and passed using:

```bash
--mesh mesh.npz
```

If no mesh is supplied, the program uses grid indices as coordinates. This is appropriate for visualisation of array data but should **not** be described as the physical CFD geometry.

For raw unstructured CFD data, the actual mesh/node/connectivity format must be handled separately or exported into a supported representation before using this structured plotting path. Do not assume that a raw CFD mesh is the same thing as the interpolated NumPy dataset.

## Output directory

Each run is isolated by `--output`.

Example:

```text
simulation_001_plots/
│
├── plot_run_metadata.json
│
├── Original/
│   ├── u/
│   ├── v/
│   ├── Vmag/
│   └── vorticity/
│
├── POD/
│   ├── u/
│   ├── v/
│   ├── Vmag/
│   └── vorticity/
│
├── CAE/
│   ├── u/
│   ├── v/
│   ├── Vmag/
│   └── vorticity/
│
└── CAE_vs_POD/
    ├── u/
    ├── v/
    ├── Vmag/
    └── vorticity/
```

If `--video` is used, an MP4 is also generated beside each frame directory.

## Why the old individual snapshot generators are no longer needed

The current `main.py` saves:

- the POD reconstruction as one 4-D `.npy`
- the CAE test reconstruction as one 4-D `.npy`

The unified plotter reads those arrays directly.

There is therefore no need to create:

```text
snapshots_x/
snapshots_POD_reconstructed/
snapshots_CAE/
```

just to pass data from one plotting script to another.

This is safer because the global snapshot indices remain controlled by the source data and the CAE test split.

## Dependencies

```text
numpy
matplotlib
imageio
imageio-ffmpeg
```

Install:

```bash
pip install numpy matplotlib imageio imageio-ffmpeg
```

SciPy/PyTorch are **not required by the plotter itself**.

## Important integration note

The plotter assumes the current `main.py` output naming:

```text
<dataset>_POD_modes_<r>.npy
<dataset>_CAE_latentdim_<z>.npy
<dataset>_CAE_train_test_split.npz
```

This matches the current main driver.

The current CAE runner also returns/saves the test reconstruction in `(N_test,H,W,C)` order, while the POD reconstruction is saved in `(N,H,W,C)` order. The unified plotter handles that difference explicitly.

## Suggested team workflow

1. Mohit runs `run_all.py`.
2. `Main_Codes/results/simulation_001/` receives the POD/CAE outputs.
3. Ayush/Tanmay run the single plotter against:
   - original input `.npy`
   - results directory
   - chosen fields
4. Plotter automatically finds the latest POD/CAE result.
5. The same code produces:
   - original contours
   - POD reconstruction/error
   - CAE reconstruction/error
   - CAE vs POD vs Original comparison
   - optional videos
6. The generated figures/videos can then be selected for the report/presentation.

## Recommended first run

Do this before generating all videos:

```bash
python cfd_plotter.py \
  --input ../Main_Codes/dataset/separated_simulations_full_domain/training/simulation_001.npy \
  --results ../Main_Codes/results/simulation_001 \
  --output test_plots \
  --channel-names u v \
  --fields u v Vmag vorticity \
  --max-frames 5
```

If those five-frame figures look correct, remove `--max-frames 5` and add `--video`.

## What this does NOT assume

This plotting tool does not assume:

- a fixed latent dimension of 2
- a fixed POD mode count of 9
- a fixed number of 500 snapshots
- the old `test_X` folder
- manually generated intermediate snapshot files
- that every CFD mesh is a regular square physical domain

Those values were hard-coded in the older plotting scripts and are now supplied/discovered from the current experiment outputs.
