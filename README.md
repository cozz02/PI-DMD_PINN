# PINN Advection 2D

This repository trains and compares Physics-Informed Neural Networks (PINNs) for the 2D periodic advection equation. The final experiment compares a supervised data-loss baseline against Pi-DMD-regularized variants.

## Repository Contents

- `pinn.py`: Fourier-feature MLP PINN architecture.
- `pinn_advection_2d.py`: single-model PINN training script.
- `compare_advection_data_pidmd.py`: final comparison script for data loss vs Pi-DMD ranks.
- `build_dynabench_ic_pool.py`: builds the mixed initial-condition point pool from Dynabench HDF5 files.
- `dynabench_ic_pool_sim00000_t000.npz`: small IC pool used by the final run.
- `run_pinn_advection_ic_pool_adam.cmd`: Windows launcher for the main Adam run.
- `run_compare_advection_data_pidmd.cmd`: Windows launcher for the final four-model comparison.
- `smoke_test.py`: synthetic end-to-end test that does not require external data.
- `outputs_compare_final_data_dmd_T200_c1over32_periodic_time32_adam8000_no_ssb/`: preserved final comparison output.

## Setup

Use Python 3.11 or newer. A virtual environment is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Smoke Test

Run this first after cloning. It creates a synthetic Dynabench-like dataset, trains a tiny PINN, and runs a tiny Pi-DMD comparison.

```powershell
python smoke_test.py
```

Expected result: the command ends with `Smoke test completed.` and writes temporary files under `_smoke_outputs/`.

## Data Layout

Large Dynabench HDF5 files are not committed. Put them under:

```text
data/advection/grid/high/advection_train_grid_high_0_499.h5
data/advection/cloud/low/advection_train_cloud_low_0_499.h5
```

To build the IC pool from a local Dynabench data tree:

```powershell
python build_dynabench_ic_pool.py --data-root data --output dynabench_ic_pool_sim00000_t000.npz
```

If the Dynabench package is installed and network access is available, `build_dynabench_ic_pool.py --download-missing` can download missing source files.

## Main Runs

Single Adam PINN run:

```powershell
.\run_pinn_advection_ic_pool_adam.cmd
```

Final comparison:

```powershell
.\run_compare_advection_data_pidmd.cmd
```

The final comparison writes metrics, plots, checkpoints, and prediction arrays to:

```text
outputs_compare_final_data_dmd_T200_c1over32_periodic_time32_adam8000_no_ssb/
```

## Reference Solution and Metrics

The reference field is reconstructed along characteristics of the periodic advection equation

```text
u_t + c_x u_x + c_y u_y = 0, with c_x = c_y = 1/32.
```

For an evaluation point `(t, x, y)`, the code computes

```text
x0 = (x - c_x t) mod 1
y0 = (y - c_y t) mod 1
u_true(t, x, y) = u0(x0, y0)
```

where `u0` is evaluated by periodic bilinear interpolation on the initial 30x30 Dynabench grid.

The comparison CSV files include:

- `mse`
- `mae`
- `max_abs_error`
- `rel_l2 = ||u_pred - u_true||_2 / ||u_true||_2`

## Cleanup Decisions

Removed legacy pieces:

- SSBroyden optimizer and vendored self-scaled optimizer backend.
- Physics curriculum and IC-only warmup stages.
- Old diagnostic scripts and wrapper launchers tied to absolute local paths.
- Generated cache files, logs, and non-final output directories.
