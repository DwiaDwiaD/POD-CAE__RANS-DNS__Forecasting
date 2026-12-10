# Oscillating Cylinder ROM Comparison

This project compares three models for predicting the cylinder wake:

- **CAE + LSTM**
- **POD-32 + LSTM**
- **CAE + Linear (ARX)**

## Dataset

Download the dataset from [4TU.ResearchData](https://data.4tu.nl/datasets/77985fa6-c546-4450-9d84-14b85f2d7e86).

We use only the **multisine-forced oscillating-cylinder cases** at **Re = 100**, not the full dataset. The 12 selected runs are split into 10 training runs, validation run `A0p20_2`, and test run `A0p25_1`.

## Evaluation

All models are evaluated on the same test run using:

- One-step-ahead prediction
- 49-second autonomous rollout
- 20 forecasts of 10 seconds each

Errors are reported as fluctuation-relative L2 error for `Vx` and `Vy`.

## Run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the comparison and generate the figures:

```bash
python main.py --mat-file /path/to/oscillating_cylinder_benchmark_dataset_v4.mat
python plotter.py --root . --mat-file /path/to/oscillating_cylinder_benchmark_dataset_v4.mat
```

The existing CAE, CAE-LSTM, and latent outputs are reused. `main.py` runs the CAE-Linear and POD-32-LSTM stages.
