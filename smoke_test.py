from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parent
SMOKE_DATA = ROOT / "_smoke_data"
SMOKE_OUTPUTS = ROOT / "_smoke_outputs"
GRID_PATH = SMOKE_DATA / "advection" / "grid" / "high" / "advection_train_grid_high_0_499.h5"
CLOUD_PATH = SMOKE_DATA / "advection" / "cloud" / "low" / "advection_train_cloud_low_0_499.h5"
IC_POOL_PATH = SMOKE_DATA / "dynabench_ic_pool_smoke.npz"


def field(t: float, points: np.ndarray, cx: float = 1.0 / 32.0, cy: float = 1.0 / 32.0) -> np.ndarray:
    x0 = np.mod(points[..., 0] - cx * t, 1.0)
    y0 = np.mod(points[..., 1] - cy * t, 1.0)
    return np.cos(2.0 * np.pi * x0) * np.cos(2.0 * np.pi * y0)


def write_smoke_data() -> None:
    shutil.rmtree(SMOKE_DATA, ignore_errors=True)
    shutil.rmtree(SMOKE_OUTPUTS, ignore_errors=True)

    GRID_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLOUD_PATH.parent.mkdir(parents=True, exist_ok=True)

    grid_axis = np.arange(30, dtype=np.float32) / 30.0
    xx, yy = np.meshgrid(grid_axis, grid_axis, indexing="xy")
    grid_points = np.stack([xx, yy], axis=-1).astype(np.float32)

    cloud_axis = np.arange(15, dtype=np.float32) / 15.0
    cxx, cyy = np.meshgrid(cloud_axis, cloud_axis, indexing="xy")
    cloud_points = np.stack([cxx.ravel(), cyy.ravel()], axis=-1).astype(np.float32)

    times = np.linspace(0.0, 1.0, 5, dtype=np.float32)
    grid_data = np.stack([field(float(t), grid_points) for t in times], axis=0)
    cloud_data = np.stack([field(float(t), cloud_points) for t in times], axis=0)

    with h5py.File(GRID_PATH, "w") as handle:
        handle.create_dataset("data", data=grid_data[None, :, None, :, :].astype(np.float32))
        handle.create_dataset("points", data=grid_points[None, :, :, :].astype(np.float32))

    with h5py.File(CLOUD_PATH, "w") as handle:
        handle.create_dataset("data", data=cloud_data[None, :, :, None].astype(np.float32))
        handle.create_dataset("points", data=cloud_points[None, :, :].astype(np.float32))

    np.savez_compressed(
        IC_POOL_PATH,
        points=grid_points.reshape(-1, 2).astype(np.float32),
        values=grid_data[0].reshape(-1, 1).astype(np.float32),
        source_ids=np.zeros(grid_points.size // 2, dtype=np.int32),
        source_names=np.asarray(["grid_high_30x30"]),
    )


def run(command: list[str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    write_smoke_data()

    run(
        [
            sys.executable,
            "pinn_advection_2d.py",
            "--ic-kind",
            "dynabench",
            "--ic-pool",
            "--ic-pool-path",
            str(IC_POOL_PATH),
            "--dynabench-path",
            str(GRID_PATH),
            "--data-path",
            str(CLOUD_PATH),
            "--t-final",
            "1",
            "--cx",
            "0.03125",
            "--cy",
            "0.03125",
            "--times",
            "0",
            "0.5",
            "1",
            "--periodic-time",
            "--time-feature-scale",
            "0.03125",
            "--width",
            "8",
            "--depth",
            "1",
            "--modes",
            "2",
            "--n-pde",
            "16",
            "--n-ic",
            "16",
            "--n-bc",
            "0",
            "--bc-weight",
            "0",
            "--data-source",
            "trajectory",
            "--n-data",
            "16",
            "--n-data-times",
            "2",
            "--data-skip-initial",
            "--data-weight",
            "1",
            "--epochs",
            "2",
            "--data-warmup-epochs",
            "1",
            "--plot-every",
            "0",
            "--grid",
            "12",
            "--out",
            str(SMOKE_OUTPUTS / "pinn"),
        ]
    )

    run(
        [
            sys.executable,
            "compare_advection_data_pidmd.py",
            "--out",
            str(SMOKE_OUTPUTS / "compare"),
            "--dynabench-path",
            str(GRID_PATH),
            "--data-path",
            str(CLOUD_PATH),
            "--pidmd-path",
            str(GRID_PATH),
            "--ic-pool-path",
            str(IC_POOL_PATH),
            "--t-final",
            "1",
            "--cx",
            "0.03125",
            "--cy",
            "0.03125",
            "--time-feature-scale",
            "0.03125",
            "--times",
            "0.25",
            "0.75",
            "--ranks",
            "2",
            "--width",
            "8",
            "--depth",
            "1",
            "--modes",
            "2",
            "--n-pde",
            "16",
            "--n-ic",
            "16",
            "--n-bc",
            "0",
            "--bc-weight",
            "0",
            "--batch-dmd-times",
            "2",
            "--epochs",
            "1",
            "--data-weight",
            "1",
            "--pidmd-weight",
            "0.1",
            "--plot-every",
            "0",
            "--print-every",
            "1",
            "--grid",
            "12",
        ]
    )

    print("Smoke test completed.", flush=True)


if __name__ == "__main__":
    main()
