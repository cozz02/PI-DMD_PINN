from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import pinn_advection_2d as base


DEFAULT_TIMES = (
    0.1,
    0.25,
    0.5,
    0.75,
    1.3,
    1.8,
    2.3,
    4.5,
    4.9,
    5.0,
    6.4,
    7.3,
    7.8,
    9.9,
    50.5,
    100.75,
    150.8,
    180.2,
    199.9,
    200.0,
)


@dataclass
class DynabenchTrajectory:
    points: torch.Tensor
    times: torch.Tensor
    snapshots: torch.Tensor
    path: Path
    source_kind: str

    @property
    def n_times(self) -> int:
        return int(self.snapshots.shape[0])

    @property
    def n_points(self) -> int:
        return int(self.snapshots.shape[1])


@dataclass
class PiDMDTarget:
    rank: int
    points: torch.Tensor
    eigs: torch.Tensor
    modes: torch.Tensor
    modes_inv: torch.Tensor
    norm_min: float
    norm_max: float
    dt: float
    reconstruction_mse_norm: float
    one_step_mse_norm: float


@dataclass
class Variant:
    name: str
    kind: str
    rank: int | None = None


def variant_display_name(variant: str) -> str:
    if variant == "data":
        return "data loss"
    for prefix in ("pidmd_r", "dmd_r"):
        if variant.startswith(prefix):
            return f"Pi-DMD r={variant.replace(prefix, '')}"
    return variant


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def time_token(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def load_trajectory(path: Path, sim_index: int, t_final: float, device: torch.device) -> DynabenchTrajectory:
    raw = base.load_dynabench_trajectory(path, sim_index=sim_index, t_final=t_final)
    return DynabenchTrajectory(
        points=torch.as_tensor(raw["points"], device=device, dtype=torch.float32),
        times=torch.as_tensor(raw["times"], device=device, dtype=torch.float32),
        snapshots=torch.as_tensor(raw["snapshots"], device=device, dtype=torch.float32),
        path=Path(raw["path"]),
        source_kind=str(raw["source_kind"]),
    )


def normalize_minmax(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    normalized = 2.0 * (values - vmin) / max(vmax - vmin, 1e-8) - 1.0
    return normalized, vmin, vmax


def fit_pidmd_target(
    trajectory: DynabenchTrajectory,
    rank: int,
    cache_dir: Path,
    device: torch.device,
    rebuild: bool = False,
) -> PiDMDTarget:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"pidmd_{trajectory.source_kind.replace(' ', '_')}_r{int(rank)}.npz"

    if cache_path.exists() and not rebuild:
        with np.load(cache_path) as data:
            modes = data["modes_re"] + 1j * data["modes_im"]
            modes_inv = data["modes_inv_re"] + 1j * data["modes_inv_im"]
            eigs = data["eigs_re"] + 1j * data["eigs_im"]
            norm_min = float(data["norm_min"][0])
            norm_max = float(data["norm_max"][0])
            dt = float(data["dt"][0])
            reconstruction_mse_norm = float(data["reconstruction_mse_norm"][0])
            one_step_mse_norm = float(data["one_step_mse_norm"][0])
    else:
        try:
            from pydmd import PiDMD
        except ImportError as exc:
            raise RuntimeError("pydmd is not installed. Install the original project requirements.") from exc

        x_raw = trajectory.snapshots.detach().cpu().numpy().T.astype(np.float64)
        x_norm, norm_min, norm_max = normalize_minmax(x_raw)
        times = trajectory.times.detach().cpu().numpy().astype(np.float64)
        dt = float(np.median(np.diff(times))) if times.size > 1 else 1.0
        if abs(dt) < 1e-12:
            dt = 1.0

        model = PiDMD(manifold="unitary", svd_rank=int(rank), compute_A=False)
        model.fit(x_norm)

        modes = np.asarray(model.modes, dtype=np.complex128)
        eigs = np.asarray(model.eigs, dtype=np.complex128)
        modes_inv = np.linalg.pinv(modes)

        amplitudes = np.asarray(getattr(model, "amplitudes", modes_inv @ x_norm[:, 0]), dtype=np.complex128)
        omega = np.log(eigs) / dt
        dynamics = amplitudes[:, None] * np.exp(np.outer(times - times[0], omega)).T
        reconstruction = (modes @ dynamics).real
        reconstruction_mse_norm = float(np.mean((reconstruction - x_norm) ** 2))

        coeff = x_norm[:, :-1].T @ modes_inv.T
        pred_next = (coeff * eigs.reshape(1, -1)) @ modes.T
        one_step_mse_norm = float(np.mean((pred_next.real.T - x_norm[:, 1:]) ** 2))

        np.savez_compressed(
            cache_path,
            modes_re=modes.real,
            modes_im=modes.imag,
            modes_inv_re=modes_inv.real,
            modes_inv_im=modes_inv.imag,
            eigs_re=eigs.real,
            eigs_im=eigs.imag,
            norm_min=np.array([norm_min], dtype=np.float64),
            norm_max=np.array([norm_max], dtype=np.float64),
            dt=np.array([dt], dtype=np.float64),
            reconstruction_mse_norm=np.array([reconstruction_mse_norm], dtype=np.float64),
            one_step_mse_norm=np.array([one_step_mse_norm], dtype=np.float64),
        )

    return PiDMDTarget(
        rank=int(rank),
        points=trajectory.points,
        eigs=torch.as_tensor(eigs, device=device, dtype=torch.complex64),
        modes=torch.as_tensor(modes, device=device, dtype=torch.complex64),
        modes_inv=torch.as_tensor(modes_inv, device=device, dtype=torch.complex64),
        norm_min=norm_min,
        norm_max=norm_max,
        dt=dt,
        reconstruction_mse_norm=reconstruction_mse_norm,
        one_step_mse_norm=one_step_mse_norm,
    )


def create_model(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    use_separate_time_features = False
    periodic_spatial_dims = 3 if args.periodic_time else 2
    pinn_class = base.load_pinn_class(args.lib_dir)
    model = pinn_class(
        input_dim=3,
        output_dim=1,
        hidden_dim=args.width,
        num_layers=args.depth,
        periodic_layer=True,
        periodic_modes=args.modes,
        periodic_spatial_dims=periodic_spatial_dims,
        trainable_periodic_frequencies=args.trainable_periodic_frequencies and not use_separate_time_features,
        trainable_time_features=False,
        fixed_time_features=False,
        time_poly_degree=0,
        periodic_output_layer=False,
    )
    return model.to(device)


def full_data_batch(
    trajectory: DynabenchTrajectory,
    *,
    skip_initial: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    start = 1 if skip_initial else 0
    times = trajectory.times[start:]
    snapshots = trajectory.snapshots[start:]
    n_times = int(times.shape[0])
    n_points = trajectory.n_points
    xy = trajectory.points.repeat(n_times, 1)
    t = times.reshape(-1, 1).repeat_interleave(n_points, dim=0)
    target = snapshots.reshape(-1, 1)
    return torch.cat((t, xy), dim=1), target


def prediction_on_cloud(
    model: torch.nn.Module,
    points: torch.Tensor,
    times: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    times = times.reshape(-1)
    n_times = int(times.shape[0])
    n_points = int(points.shape[0])
    xy = points.unsqueeze(0).expand(n_times, n_points, 2).reshape(-1, 2)
    t = times.reshape(n_times, 1, 1).expand(n_times, n_points, 1).reshape(-1, 1)
    pred = base.model_u(
        model,
        torch.cat((t, xy), dim=1),
        periodic_time=args.periodic_time,
        periodic_bc=args.periodic_bc,
        hard_ic=args.hard_ic,
        ic_kind="dynabench",
    )
    return pred.reshape(n_times, n_points)


def select_dmd_times(args: argparse.Namespace, target: PiDMDTarget, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    max_time = max(base.T_FINAL - float(args.dmd_delta), 0.0)
    if args.dmd_time_mode == "linspace":
        count = max(1, int(args.batch_dmd_times))
        return torch.linspace(0.0, max_time, count, device=device, dtype=dtype)
    if args.dmd_time_mode == "all_integer":
        count = int(np.floor(max_time)) + 1
        return torch.arange(count, device=device, dtype=dtype)
    count = max(1, int(args.batch_dmd_times))
    return torch.rand(count, device=device, dtype=dtype) * max_time


def pidmd_loss(
    model: torch.nn.Module,
    target: PiDMDTarget,
    args: argparse.Namespace,
    fixed_times: torch.Tensor | None = None,
) -> torch.Tensor:
    dtype = next(model.parameters()).dtype
    device = target.points.device
    times = fixed_times
    if times is None:
        times = select_dmd_times(args, target, device, dtype)
    else:
        times = times.to(device=device, dtype=dtype).reshape(-1)

    u_t = prediction_on_cloud(model, target.points, times, args)
    u_next = prediction_on_cloud(model, target.points, times + float(args.dmd_delta), args)

    denom = max(target.norm_max - target.norm_min, 1e-8)
    u_t_norm = 2.0 * (u_t - target.norm_min) / denom - 1.0
    u_next_norm = 2.0 * (u_next - target.norm_min) / denom - 1.0

    steps = float(args.dmd_delta) / max(float(target.dt), 1e-12)
    lambda_steps = torch.exp(torch.log(target.eigs) * torch.as_tensor(steps, device=device, dtype=target.eigs.dtype))
    coeff = u_t_norm.to(dtype=target.modes.dtype) @ target.modes_inv.T
    pred_next = (coeff * lambda_steps.reshape(1, -1)) @ target.modes.T
    return torch.mean((pred_next.real.to(dtype=dtype) - u_next_norm) ** 2)


def data_loss_from_batch(
    model: torch.nn.Module,
    data_batch: torch.Tensor,
    data_values: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    pred = base.model_u(
        model,
        data_batch,
        periodic_time=args.periodic_time,
        periodic_bc=args.periodic_bc,
        hard_ic=args.hard_ic,
        ic_kind="dynabench",
    )
    return torch.mean((pred - data_values) ** 2)


def base_loss_random(
    model: torch.nn.Module,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    total, loss_pde, loss_ic, loss_bc, _ = base.pinn_loss(
        model,
        args.n_pde,
        args.n_ic,
        args.n_bc,
        device,
        args.ic_weight,
        args.bc_weight,
        0.0,
        0,
        0,
        False,
        "none",
        periodic_time=args.periodic_time,
        periodic_bc=args.periodic_bc,
        hard_ic=args.hard_ic,
        ic_kind="dynabench",
    )
    return total, loss_pde, loss_ic, loss_bc


def variant_loss(
    model: torch.nn.Module,
    variant: Variant,
    args: argparse.Namespace,
    device: torch.device,
    *,
    data_batch: torch.Tensor,
    data_values: torch.Tensor,
    pidmd_target: PiDMDTarget | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    loss_base, loss_pde, loss_ic, loss_bc = base_loss_random(model, args, device)

    zero = torch.zeros((), device=device)
    loss_data = zero
    loss_pidmd = zero
    if variant.kind == "data":
        loss_data = data_loss_from_batch(model, data_batch, data_values, args)
        total = loss_base + args.data_weight * loss_data
    elif variant.kind == "pidmd":
        if pidmd_target is None:
            raise RuntimeError(f"Missing Pi-DMD target for {variant.name}")
        loss_pidmd = pidmd_loss(model, pidmd_target, args)
        total = loss_base + args.pidmd_weight * loss_pidmd
    else:
        raise ValueError(f"Unknown variant kind: {variant.kind}")
    return total, loss_pde, loss_ic, loss_bc, loss_data, loss_pidmd


def plot_history(history: list[dict[str, Any]], out_dir: Path, filename: str) -> Path:
    fig, axis = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    for key, label in (
        ("total", "total"),
        ("pde", "PDE"),
        ("ic", "IC"),
        ("data_loss", "data loss"),
    ):
        values = np.asarray([float(row[key]) for row in history], dtype=np.float64)
        values = np.where(values > 0.0, values, np.nan)
        if np.all(np.isnan(values)):
            continue
        axis.semilogy([int(row["step"]) for row in history], values, label=label)
    axis.set_xlabel("training step")
    axis.set_ylabel("loss")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    path = out_dir / filename
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def evaluate_model(
    model: torch.nn.Module,
    variant: Variant,
    args: argparse.Namespace,
    device: torch.device,
    export_dir: Path | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
    for time_value in args.times:
        xx, yy, pred, exact, diff = base.evaluate_grid(
            model,
            float(time_value),
            args.grid,
            device,
            periodic_time=args.periodic_time,
            periodic_bc=args.periodic_bc,
            hard_ic=args.hard_ic,
            ic_kind="dynabench",
        )
        abs_error = np.abs(diff)
        prediction_npz = ""
        if export_dir is not None:
            prediction_path = export_dir / f"fields_t{time_token(float(time_value))}.npz"
            np.savez_compressed(
                prediction_path,
                x=xx,
                y=yy,
                u_pred=pred,
                u_true=exact,
                diff=diff,
                abs_error=abs_error,
                time=np.array([float(time_value)], dtype=np.float64),
                variant=np.array([variant.name]),
            )
            prediction_npz = str(prediction_path)
        rows.append(
            {
                "variant": variant.name,
                "kind": variant.kind,
                "rank": "" if variant.rank is None else int(variant.rank),
                "time": float(time_value),
                "mse": float(np.mean(diff**2)),
                "mae": float(np.mean(abs_error)),
                "max_abs_error": float(np.max(abs_error)),
                "rel_l2": float(np.linalg.norm(diff.ravel()) / max(np.linalg.norm(exact.ravel()), 1e-12)),
                "u_pred_min": float(np.min(pred)),
                "u_pred_max": float(np.max(pred)),
                "u_true_min": float(np.min(exact)),
                "u_true_max": float(np.max(exact)),
                "prediction_npz": prediction_npz,
            }
        )
    return rows


def record_history(
    history: list[dict[str, Any]],
    *,
    step: int,
    phase: str,
    start_time: float,
    loss: torch.Tensor,
    loss_pde: torch.Tensor,
    loss_ic: torch.Tensor,
    loss_bc: torch.Tensor,
    loss_data: torch.Tensor,
    loss_pidmd: torch.Tensor,
) -> None:
    data_loss = loss_data if float(loss_data.detach().cpu()) > 0.0 else loss_pidmd
    history.append(
        {
            "step": int(step),
            "phase": phase,
            "elapsed_seconds": time.perf_counter() - start_time,
            "total": float(loss.detach().cpu()),
            "pde": float(loss_pde.detach().cpu()),
            "ic": float(loss_ic.detach().cpu()),
            "bc": float(loss_bc.detach().cpu()),
            "data": float(loss_data.detach().cpu()),
            "pidmd": float(loss_pidmd.detach().cpu()),
            "dmd": float(loss_pidmd.detach().cpu()),
            "data_loss": float(data_loss.detach().cpu()),
        }
    )


def print_progress(variant: Variant, row: dict[str, Any], total_steps: int) -> None:
    print(
        f"[{variant.name}] step {int(row['step']):5d}/{total_steps:<5d} "
        f"phase={row['phase']:<9s} "
        f"total={float(row['total']):.3e} "
        f"pde={float(row['pde']):.3e} "
        f"ic={float(row['ic']):.3e} "
        f"data={float(row['data']):.3e} "
        f"pi_dmd={float(row['dmd']):.3e}",
        flush=True,
    )


def save_variant_snapshot(
    model: torch.nn.Module,
    history: list[dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    step: int,
) -> None:
    plot_history(history, out_dir, f"loss_step_{step:06d}.png")
    base.plot_results(
        model,
        out_dir,
        args.grid,
        device,
        periodic_time=args.periodic_time,
        periodic_bc=args.periodic_bc,
        hard_ic=args.hard_ic,
        ic_kind="dynabench",
        times=args.times,
        filename=f"results_step_{step:06d}.png",
    )


def train_variant(
    variant: Variant,
    args: argparse.Namespace,
    device: torch.device,
    data_batch: torch.Tensor,
    data_values: torch.Tensor,
    pidmd_target: PiDMDTarget | None,
) -> tuple[torch.nn.Module, list[dict[str, Any]], float]:
    out_dir = args.out / variant.name
    out_dir.mkdir(parents=True, exist_ok=True)
    model = create_model(args, device)
    optimizer = base.build_first_order_optimizer(model, args)
    history: list[dict[str, Any]] = []
    start = time.perf_counter()
    total_steps = int(args.epochs)

    print(f"\n[{variant.name}] training start", flush=True)
    for step in range(1, int(args.epochs) + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, loss_pde, loss_ic, loss_bc, loss_data, loss_pidmd = variant_loss(
            model,
            variant,
            args,
            device,
            data_batch=data_batch,
            data_values=data_values,
            pidmd_target=pidmd_target,
        )
        loss.backward()
        optimizer.step()
        record_history(
            history,
            step=step,
            phase=str(args.optimizer),
            start_time=start,
            loss=loss,
            loss_pde=loss_pde,
            loss_ic=loss_ic,
            loss_bc=loss_bc,
            loss_data=loss_data,
            loss_pidmd=loss_pidmd,
        )
        if step == 1 or step % int(args.print_every) == 0 or step == int(args.epochs):
            print_progress(variant, history[-1], total_steps)
        if args.plot_every > 0 and (step % int(args.plot_every) == 0 or step == int(args.epochs)):
            save_variant_snapshot(model, history, out_dir, args, device, step)

    elapsed = time.perf_counter() - start
    write_csv(history, out_dir / "history.csv")
    plot_history(history, out_dir, "loss_final.png")
    base.plot_results(
        model,
        out_dir,
        args.grid,
        device,
        periodic_time=args.periodic_time,
        periodic_bc=args.periodic_bc,
        hard_ic=args.hard_ic,
        ic_kind="dynabench",
        times=args.times,
        filename="results_final.png",
    )
    torch.save(
        {
            "variant": variant.name,
            "kind": variant.kind,
            "rank": variant.rank,
            "state_dict": model.state_dict(),
            "args": vars(args),
            "elapsed_seconds": elapsed,
        },
        out_dir / "model_final.pt",
    )
    torch.save(model.state_dict(), out_dir / "weights_final_state_dict.pt")
    torch.save(
        {
            "model_kwargs": {
                "input_dim": 3,
                "output_dim": 1,
                "hidden_dim": args.width,
                "num_layers": args.depth,
                "periodic_layer": True,
                "periodic_modes": args.modes,
                "periodic_spatial_dims": 3 if args.periodic_time else 2,
                "trainable_periodic_frequencies": args.trainable_periodic_frequencies,
                "trainable_time_features": False,
                "fixed_time_features": False,
                "time_poly_degree": 0,
                "periodic_output_layer": False,
            },
            "state_dict": model.state_dict(),
            "variant": variant.name,
            "kind": variant.kind,
            "rank": variant.rank,
        },
        out_dir / "model_rebuildable_final.pt",
    )
    print(f"[{variant.name}] finished in {elapsed:.1f}s", flush=True)
    return model, history, elapsed


def loss_descent(history: list[dict[str, Any]], key: str) -> tuple[float, float, float]:
    values = [float(row[key]) for row in history if float(row[key]) > 0.0]
    if not values:
        return float("nan"), float("nan"), float("nan")
    initial = values[0]
    final = values[-1]
    ratio = final / max(initial, 1e-16)
    return initial, final, ratio


def summarize(
    metric_rows: list[dict[str, Any]],
    histories: dict[str, list[dict[str, Any]]],
    elapsed: dict[str, float],
) -> list[dict[str, Any]]:
    variants = sorted({str(row["variant"]) for row in metric_rows})
    rows: list[dict[str, Any]] = []
    for variant in variants:
        metrics = sorted([row for row in metric_rows if row["variant"] == variant], key=lambda row: float(row["time"]))
        worst_abs = max(metrics, key=lambda row: float(row["max_abs_error"]))
        worst_rel = max(metrics, key=lambda row: float(row["rel_l2"]))
        history = histories[variant]
        total_i, total_f, total_ratio = loss_descent(history, "total")
        data_i, data_f, data_ratio = loss_descent(history, "data_loss")
        rows.append(
            {
                "variant": variant,
                "worst_abs_time": worst_abs["time"],
                "worst_max_abs_error": worst_abs["max_abs_error"],
                "worst_rel_l2_time": worst_rel["time"],
                "worst_rel_l2": worst_rel["rel_l2"],
                "mean_rel_l2": float(np.mean([float(row["rel_l2"]) for row in metrics])),
                "mean_max_abs_error": float(np.mean([float(row["max_abs_error"]) for row in metrics])),
                "final_time": metrics[-1]["time"],
                "final_rel_l2": metrics[-1]["rel_l2"],
                "final_max_abs_error": metrics[-1]["max_abs_error"],
                "elapsed_seconds": elapsed[variant],
                "initial_total_loss": total_i,
                "final_total_loss": total_f,
                "total_loss_ratio": total_ratio,
                "initial_data_loss": data_i,
                "final_data_loss": data_f,
                "data_loss_ratio": data_ratio,
                "recorded_steps": len(history),
            }
        )
    rows.sort(key=lambda row: float(row["worst_max_abs_error"]))
    return rows


def plot_comparison(
    metric_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    histories: dict[str, list[dict[str, Any]]],
    out_dir: Path,
) -> None:
    plots_dir = out_dir / "comparison_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    variants = [str(row["variant"]) for row in summary_rows]

    fig, axis = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    max_abs_values = []
    for variant in variants:
        rows = sorted([row for row in metric_rows if row["variant"] == variant], key=lambda row: float(row["time"]))
        max_abs_values.extend(float(row["max_abs_error"]) for row in rows)
        axis.plot(
            [float(row["time"]) for row in rows],
            [float(row["max_abs_error"]) for row in rows],
            marker="o",
            label=variant_display_name(variant),
        )
    axis.set_xlabel("t")
    axis.set_ylabel("max absolute error")
    if max_abs_values:
        axis.set_ylim(0.0, max(5.0, max(max_abs_values) * 1.35))
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    fig.savefig(plots_dir / "max_abs_error_vs_time.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    rel_l2_values = []
    for variant in variants:
        rows = sorted([row for row in metric_rows if row["variant"] == variant], key=lambda row: float(row["time"]))
        rel_l2_values.extend(float(row["rel_l2"]) for row in rows)
        axis.plot(
            [float(row["time"]) for row in rows],
            [float(row["rel_l2"]) for row in rows],
            marker="o",
            label=variant_display_name(variant),
        )
    axis.set_xlabel("t")
    axis.set_ylabel("relative L2")
    if rel_l2_values:
        axis.set_ylim(0.0, max(1.0, max(rel_l2_values) * 1.35))
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    fig.savefig(plots_dir / "rel_l2_vs_time.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    axis.bar([variant_display_name(str(row["variant"])) for row in summary_rows], [float(row["elapsed_seconds"]) for row in summary_rows])
    axis.set_ylabel("elapsed seconds")
    axis.tick_params(axis="x", labelrotation=20)
    axis.grid(True, axis="y", alpha=0.25)
    fig.savefig(plots_dir / "elapsed_seconds.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    for variant in variants:
        history = histories[variant]
        axis.semilogy(
            [int(row["step"]) for row in history],
            [max(float(row["data_loss"]), 1e-16) for row in history],
            label=variant_display_name(variant),
        )
    axis.set_xlabel("training step")
    axis.set_ylabel("data loss")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    fig.savefig(plots_dir / "data_loss_descent.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    worst_values = [float(row["worst_max_abs_error"]) for row in summary_rows]
    axis.bar([variant_display_name(str(row["variant"])) for row in summary_rows], worst_values)
    axis.set_ylabel("worst max absolute error")
    if worst_values:
        axis.set_ylim(0.0, max(5.0, max(worst_values) * 1.35))
    axis.tick_params(axis="x", labelrotation=20)
    axis.grid(True, axis="y", alpha=0.25)
    fig.savefig(plots_dir / "worst_max_abs_error_bar.png", dpi=180)
    plt.close(fig)


def write_report(args: argparse.Namespace, summary_rows: list[dict[str, Any]], out_dir: Path) -> None:
    lines: list[str] = []
    lines.append("# Final Advection Comparison")
    lines.append("")
    lines.append("Variants: `data loss`, `Pi-DMD r=5`, `Pi-DMD r=7`, `Pi-DMD r=10`.")
    lines.append(
        f"Common setup: T={args.t_final:g}, c=({args.cx:g},{args.cy:g}), "
        f"periodic input in x/y/t with time scale {args.time_feature_scale:g}, "
        f"{args.optimizer}={args.epochs}."
    )
    lines.append(
        f"Data baseline uses trajectory samples from `{args.data_path}` "
        f"(skip_initial={args.data_skip_initial}). Pi-DMD targets are fitted on `{args.pidmd_path}`."
    )
    lines.append(
        "Accuracy is evaluated mostly at non-integer times to avoid the trivial integer-time "
        "periodicity of the advection setup."
    )
    lines.append("")
    lines.append("| rank | variant | worst max abs | worst time | worst rel L2 | final rel L2 | elapsed s | data loss ratio |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for row in summary_rows:
        variant = str(row["variant"])
        rank = ""
        for prefix in ("pidmd_r", "dmd_r"):
            if variant.startswith(prefix):
                rank = variant.replace(prefix, "")
        lines.append(
            f"| {rank} | {variant_display_name(variant)} | {float(row['worst_max_abs_error']):.6e} | "
            f"{float(row['worst_abs_time']):g} | {float(row['worst_rel_l2']):.6e} | "
            f"{float(row['final_rel_l2']):.6e} | {float(row['elapsed_seconds']):.2f} | "
            f"{float(row['data_loss_ratio']):.6e} |"
        )
    if summary_rows:
        best = summary_rows[0]
        lines.append("")
        lines.append(
            f"Best by worst max absolute error: `{variant_display_name(str(best['variant']))}` "
            f"with {float(best['worst_max_abs_error']):.6e} at t={float(best['worst_abs_time']):g}."
        )
    lines.append("")
    lines.append("Artifacts:")
    lines.append("- `comparison_metrics.csv`: accuracy at each evaluation time.")
    lines.append("- `comparison_summary.csv`: aggregate accuracy, runtime, and loss descent.")
    lines.append("- `comparison_plots/`: error, runtime, and loss descent plots.")
    lines.append("- `<variant>/weights_final_state_dict.pt`: final raw PyTorch weights.")
    lines.append("- `<variant>/model_final.pt`: full checkpoint with state dict, args, rank and elapsed time.")
    lines.append("- `<variant>/model_rebuildable_final.pt`: checkpoint with constructor kwargs plus weights.")
    lines.append("- `<variant>/history.csv`: recorded optimization losses and elapsed times.")
    lines.append("- `<variant>/prediction_arrays/fields_t*.npz`: x/y grids, prediction, true field, diff and abs error.")
    lines.append("- `<variant>/loss_*.png` and `<variant>/results_*.png`: presentation-ready plots.")
    (out_dir / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_artifact_manifest(out_dir: Path) -> None:
    rows = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        rows.append(
            {
                "path": str(path),
                "relative_path": str(path.relative_to(out_dir)),
                "suffix": path.suffix,
                "bytes": path.stat().st_size,
            }
        )
    write_csv(rows, out_dir / "artifacts_manifest.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Final comparison: data loss vs Pi-DMD ranks on 2D advection.")
    parser.add_argument("--out", type=Path, default=Path("outputs_compare_final_data_dmd_T200_c1over32_periodic_time32_adam8000_no_ssb"))
    parser.add_argument("--dynabench-path", type=Path, default=base.DEFAULT_DYNABENCH_PATH)
    parser.add_argument("--data-path", type=Path, default=base.DEFAULT_DYNABENCH_DATA_PATH)
    parser.add_argument("--dmd-path", "--pidmd-path", dest="pidmd_path", type=Path, default=base.DEFAULT_DYNABENCH_PATH)
    parser.add_argument("--dynabench-sim-index", type=int, default=0)
    parser.add_argument("--dynabench-time-index", type=int, default=0)
    parser.add_argument("--ic-pool-path", type=Path, default=base.DEFAULT_IC_POOL_PATH)
    parser.add_argument("--t-final", type=float, default=200.0)
    parser.add_argument("--cx", type=float, default=0.03125)
    parser.add_argument("--cy", type=float, default=0.03125)
    parser.add_argument("--time-feature-scale", type=float, default=0.03125)
    parser.add_argument("--times", type=float, nargs="+", default=list(DEFAULT_TIMES))
    parser.add_argument("--ranks", type=int, nargs="+", default=[5, 7, 10])
    parser.add_argument("--rebuild-dmd", "--rebuild-pidmd", dest="rebuild_pidmd", action="store_true")
    parser.add_argument("--periodic-time", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--periodic-bc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trainable-periodic-frequencies", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hard-ic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--modes", type=int, default=8)
    parser.add_argument("--n-pde", type=int, default=16384)
    parser.add_argument("--n-ic", type=int, default=2993)
    parser.add_argument("--n-bc", type=int, default=0)
    parser.add_argument("--data-skip-initial", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-dmd-times", type=int, default=16)
    parser.add_argument("--dmd-time-mode", choices=["random", "linspace", "all_integer"], default="linspace")
    parser.add_argument("--dmd-delta", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=8000)
    parser.add_argument("--optimizer", choices=["adam", "adamw", "nadam", "rmsprop"], default="adam")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--rmsprop-alpha", type=float, default=0.99)
    parser.add_argument("--rmsprop-momentum", type=float, default=0.9)
    parser.add_argument("--ic-weight", type=float, default=10.0)
    parser.add_argument("--bc-weight", type=float, default=0.0)
    parser.add_argument("--data-weight", type=float, default=10.0)
    parser.add_argument("--dmd-weight", "--pidmd-weight", dest="pidmd_weight", type=float, default=0.1)
    parser.add_argument("--grid", type=int, default=120)
    parser.add_argument("--plot-every", type=int, default=250)
    parser.add_argument("--print-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lib-dir", type=Path, default=base.DEFAULT_LIB_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base.T_FINAL = float(args.t_final)
    base.C = (float(args.cx), float(args.cy))
    base.TIME_FEATURE_SCALE = float(args.time_feature_scale)
    base.DYNABENCH_IC = base.load_dynabench_ic(
        args.dynabench_path,
        sim_index=args.dynabench_sim_index,
        time_index=args.dynabench_time_index,
    )
    base.DYNABENCH_IC_POOL = base.load_dynabench_ic_pool(args.ic_pool_path)

    data_trajectory = load_trajectory(args.data_path, args.dynabench_sim_index, args.t_final, device)
    pidmd_trajectory = load_trajectory(args.pidmd_path, args.dynabench_sim_index, args.t_final, device)
    data_batch, data_values = full_data_batch(data_trajectory, skip_initial=args.data_skip_initial)

    print(f"Device: {device}", flush=True)
    print(
        f"T={base.T_FINAL:g}, c=({base.C[0]:g},{base.C[1]:g}), "
        f"periodic_time={args.periodic_time}, time_feature_scale={base.TIME_FEATURE_SCALE:g}",
        flush=True,
    )
    print(f"Data trajectory: {data_trajectory.source_kind}, path={data_trajectory.path}", flush=True)
    print(f"Data loss batch: {data_batch.shape[0]} points", flush=True)
    print(f"Pi-DMD trajectory: {pidmd_trajectory.source_kind}, path={pidmd_trajectory.path}", flush=True)
    print(f"Evaluation times: {', '.join(f'{t:g}' for t in args.times)}", flush=True)

    pidmd_targets: dict[int, PiDMDTarget] = {}
    for rank in args.ranks:
        target = fit_pidmd_target(
            pidmd_trajectory,
            rank=int(rank),
            cache_dir=args.out / "dmd_targets",
            device=device,
            rebuild=args.rebuild_pidmd,
        )
        pidmd_targets[int(rank)] = target
        print(
            f"Pi-DMD r={rank}: reconstruction_mse_norm={target.reconstruction_mse_norm:.3e}, "
            f"one_step_mse_norm={target.one_step_mse_norm:.3e}, dt={target.dt:g}",
            flush=True,
        )

    variants = [Variant("data", "data")]
    variants.extend(Variant(f"dmd_r{int(rank)}", "pidmd", int(rank)) for rank in args.ranks)

    metric_rows: list[dict[str, Any]] = []
    histories: dict[str, list[dict[str, Any]]] = {}
    elapsed_by_variant: dict[str, float] = {}
    for index, variant in enumerate(variants):
        torch.manual_seed(args.seed + index)
        np.random.seed(args.seed + index)
        target = pidmd_targets[variant.rank] if variant.rank is not None else None
        model, history, elapsed = train_variant(
            variant,
            args,
            device,
            data_batch,
            data_values,
            target,
        )
        histories[variant.name] = history
        elapsed_by_variant[variant.name] = elapsed
        rows = evaluate_model(
            model,
            variant,
            args,
            device,
            export_dir=args.out / variant.name / "prediction_arrays",
        )
        metric_rows.extend(rows)
        write_csv(rows, args.out / variant.name / "metrics.csv")

    write_csv(metric_rows, args.out / "comparison_metrics.csv")
    summary_rows = summarize(metric_rows, histories, elapsed_by_variant)
    write_csv(summary_rows, args.out / "comparison_summary.csv")
    plot_comparison(metric_rows, summary_rows, histories, args.out)
    write_report(args, summary_rows, args.out)
    write_artifact_manifest(args.out)

    if summary_rows:
        best = summary_rows[0]
        print(
            "\nBest by worst max absolute error: "
            f"{best['variant']} ({float(best['worst_max_abs_error']):.6e} at t={float(best['worst_abs_time']):g})",
            flush=True,
        )
    print(f"Saved metrics: {args.out / 'comparison_metrics.csv'}", flush=True)
    print(f"Saved summary: {args.out / 'comparison_summary.csv'}", flush=True)
    print(f"Saved report: {args.out / 'comparison_report.md'}", flush=True)
    print(f"Saved plots: {args.out / 'comparison_plots'}", flush=True)
    print(f"Saved artifact manifest: {args.out / 'artifacts_manifest.csv'}", flush=True)


if __name__ == "__main__":
    main()
