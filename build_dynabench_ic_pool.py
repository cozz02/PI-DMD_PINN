import argparse
import glob
import hashlib
import os
import shutil
import time
from pathlib import Path

import h5py
import numpy as np
import requests
from tqdm import tqdm


DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "data"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "dynabench_ic_pool_sim00000_t000.npz"

REQUESTED_SOURCES = (
    ("cloud_low_k225", "cloud", "low", 225),
    ("cloud_medium_k484", "cloud", "medium", 484),
    ("cloud_high_k900", "cloud", "high", 900),
    ("grid_medium_22x22", "grid", "medium", 22 * 22),
    ("grid_high_30x30", "grid", "high", 30 * 30),
)


def train_file(data_root: Path, structure: str, resolution: str, sim_index: int) -> Path:
    block_start = (sim_index // 500) * 500
    block_end = block_start + 499
    name = f"advection_train_{structure}_{resolution}_{block_start}_{block_end}.h5"
    return data_root / "advection" / structure / resolution / name


def ensure_dataset(data_root: Path, structure: str, resolution: str, download_missing: bool) -> None:
    folder = data_root / "advection" / structure / resolution
    if any(folder.glob("*train*.h5")):
        return
    if not download_missing:
        raise FileNotFoundError(
            f"Missing Dynabench data for advection/{structure}/{resolution}: {folder}. "
            "Run this script with --download-missing."
        )

    download_equation_resumable("advection", structure, resolution, data_root=data_root)


def download_raw_resumable(
    equation: str,
    structure: str,
    resolution: str,
    tmp_dir: Path,
    max_retries: int = 100,
) -> Path:
    from dynabench.dataset._download import BASE_URL, DATASETS_WUEDATA

    dataset_key = f"{equation}-{structure}-{resolution}"
    url = BASE_URL % DATASETS_WUEDATA[dataset_key]
    out_path = tmp_dir / f"{dataset_key}.tar"
    attempt = 0
    while True:
        existing_bytes = out_path.stat().st_size if out_path.exists() else 0
        headers = {}
        mode = "wb"
        initial = 0

        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"

        try:
            with requests.get(url, stream=True, headers=headers, timeout=(30, 120)) as response:
                if response.status_code == 416:
                    print(f"{dataset_key}: server reports the requested range is complete.")
                    return out_path

                response.raise_for_status()
                content_length = int(response.headers.get("Content-Length", "0"))

                if response.status_code == 206:
                    mode = "ab"
                    initial = existing_bytes
                    total = existing_bytes + content_length
                    print(f"Resuming {dataset_key}: {existing_bytes} bytes already downloaded.")
                else:
                    total = content_length
                    if existing_bytes > 0:
                        print(f"Server did not resume {dataset_key}; restarting this archive.")

                with out_path.open(mode) as output:
                    progress = tqdm(
                        total=total if total > 0 else None,
                        initial=initial,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=dataset_key,
                    )
                    try:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                output.write(chunk)
                                progress.update(len(chunk))
                    finally:
                        progress.close()

            return out_path
        except (requests.exceptions.RequestException, OSError) as exc:
            attempt += 1
            if attempt > max_retries:
                raise
            wait_seconds = min(60, 5 * attempt)
            current_bytes = out_path.stat().st_size if out_path.exists() else 0
            print(
                f"{dataset_key}: download interrupted after {current_bytes} bytes "
                f"({exc.__class__.__name__}); retry {attempt}/{max_retries} in {wait_seconds}s."
            )
            time.sleep(wait_seconds)


def download_equation_resumable(equation: str, structure: str, resolution: str, data_root: Path) -> None:
    tmp_dir = data_root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading data...")
    tar_path = download_raw_resumable(equation, structure, resolution, tmp_dir)

    print("Unpacking data...")
    dataset_key = f"{equation}-{structure}-{resolution}"
    tmp_target_path = tmp_dir / dataset_key
    if tmp_target_path.exists():
        shutil.rmtree(tmp_target_path)
    shutil.unpack_archive(str(tar_path), str(tmp_target_path))

    print("Checking md5 sums...")
    manifest_template = str(tmp_target_path / "*" / "manifest-md5.txt")
    manifest_matches = glob.glob(manifest_template)
    if not manifest_matches:
        raise FileNotFoundError(f"Cannot find md5 manifest in {tmp_target_path}")

    with open(manifest_matches[0], "r") as handle:
        manifest = handle.read()

    file_template = str(tmp_target_path / "*" / "data" / "dataset" / "*.h5")
    h5_files = glob.glob(file_template)
    if not h5_files:
        raise FileNotFoundError(f"Cannot find extracted h5 files in {tmp_target_path}")

    for file_path in h5_files:
        with open(file_path, "rb") as handle:
            file_hash = hashlib.md5(handle.read()).hexdigest()
        if file_hash not in manifest:
            raise ValueError(f"MD5 sum of {file_path} does not match the manifest.")

    print("Moving data...")
    target_path = data_root / equation / structure / resolution
    target_path.mkdir(parents=True, exist_ok=True)
    for file_path in h5_files:
        target_file = target_path / Path(file_path).name
        if target_file.exists():
            print(f"File {target_file} already exists. Skipping.")
            continue
        shutil.move(file_path, target_path)

    print("Cleaning up extracted files...")
    shutil.rmtree(tmp_target_path)


def load_source(path: Path, sim_index: int, time_index: int, expected_count: int) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as handle:
        data = np.asarray(handle["data"][sim_index % 500, time_index], dtype=np.float32)
        points = np.asarray(handle["points"][sim_index % 500], dtype=np.float32)

    if points.ndim == 3 and points.shape[-1] == 2:
        points_flat = points.reshape(-1, 2)
    elif points.ndim == 2 and points.shape[-1] == 2:
        points_flat = points
    else:
        raise ValueError(f"Unsupported points shape in {path}: {points.shape}")

    if data.ndim == 3 and data.shape[0] == 1:
        values_flat = data[0].reshape(-1, 1)
    elif data.ndim == 2 and data.shape[-1] == 1:
        values_flat = data.reshape(-1, 1)
    elif data.ndim == 2:
        values_flat = data.reshape(-1, 1)
    else:
        raise ValueError(f"Unsupported data shape in {path}: {data.shape}")

    if points_flat.shape[0] != expected_count:
        raise ValueError(f"{path} has {points_flat.shape[0]} points, expected {expected_count}.")
    if values_flat.shape[0] != points_flat.shape[0]:
        raise ValueError(f"Data/points mismatch in {path}: {values_flat.shape} vs {points_flat.shape}.")
    return points_flat.astype(np.float32), values_flat.astype(np.float32)


def build_pool(data_root: Path, output: Path, sim_index: int, time_index: int, download_missing: bool) -> None:
    all_points = []
    all_values = []
    all_source_ids = []
    source_names = []

    for source_id, (name, structure, resolution, expected_count) in enumerate(REQUESTED_SOURCES):
        ensure_dataset(data_root, structure, resolution, download_missing)
        path = train_file(data_root, structure, resolution, sim_index)
        if not path.exists():
            raise FileNotFoundError(f"Expected train file not found: {path}")

        points, values = load_source(path, sim_index, time_index, expected_count)
        all_points.append(points)
        all_values.append(values)
        all_source_ids.append(np.full(points.shape[0], source_id, dtype=np.int32))
        source_names.append(name)
        print(f"{name}: {points.shape[0]} points from {path}")

    points = np.concatenate(all_points, axis=0)
    values = np.concatenate(all_values, axis=0)
    source_ids = np.concatenate(all_source_ids, axis=0)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        points=points,
        values=values,
        source_ids=source_ids,
        source_names=np.asarray(source_names),
        sim_index=np.asarray([sim_index], dtype=np.int32),
        time_index=np.asarray([time_index], dtype=np.int32),
    )
    print(f"Saved {points.shape[0]} IC pool points to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mixed Dynabench IC point pool for PINN advection.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sim-index", type=int, default=0)
    parser.add_argument("--time-index", type=int, default=0)
    parser.add_argument("--download-missing", action="store_true")
    args = parser.parse_args()

    build_pool(
        data_root=args.data_root,
        output=args.output,
        sim_index=args.sim_index,
        time_index=args.time_index,
        download_missing=args.download_missing,
    )


if __name__ == "__main__":
    main()
