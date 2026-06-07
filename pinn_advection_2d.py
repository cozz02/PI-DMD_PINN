import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPT_DIR / "data"
T_FINAL = 1.0
C = (1.0, 1.0)
TIME_FEATURE_SCALE = 1.0
PLOT_X = (0.0, 1.0)
PLOT_Y = (0.0, 1.0)
EXPECTED_DYNABENCH_GRID = 30
DEFAULT_LIB_DIR = SCRIPT_DIR
DEFAULT_DYNABENCH_PATH = (
    DATA_ROOT / "advection" / "grid" / "high" / "advection_train_grid_high_0_499.h5"
)
DEFAULT_DYNABENCH_DATA_PATH = (
    DATA_ROOT / "advection" / "cloud" / "low" / "advection_train_cloud_low_0_499.h5"
)
DEFAULT_IC_POOL_PATH = SCRIPT_DIR / "dynabench_ic_pool_sim00000_t000.npz"
DEFAULT_PHASE_TIMES = [0.0, 0.25, 0.5, 0.75, 0.8]
DYNABENCH_IC = None
DYNABENCH_IC_POOL = None
DYNABENCH_TRAJECTORY = None


def default_plot_times(t_final):
    times = [t for t in DEFAULT_PHASE_TIMES if t <= t_final]
    if not times or times[-1] != t_final:
        times.append(t_final)
    return times


def load_dynabench_ic(path, sim_index=0, time_index=0):
    import h5py

    path = Path(path)
    with h5py.File(path, "r") as f:
        values = np.asarray(f["data"][sim_index, time_index, 0], dtype=np.float32)
        points = np.asarray(f["points"][sim_index], dtype=np.float32)

    if values.ndim != 2:
        raise ValueError(f"Dynabench initial condition must be 2D, got {values.shape}.")
    if points.shape[:2] != values.shape or points.shape[-1] != 2:
        raise ValueError(f"Dynabench points shape {points.shape} is incompatible with data {values.shape}.")
    if values.shape != (EXPECTED_DYNABENCH_GRID, EXPECTED_DYNABENCH_GRID):
        raise ValueError(
            "This experiment must use the dense Dynabench advection grid "
            f"{EXPECTED_DYNABENCH_GRID}x{EXPECTED_DYNABENCH_GRID}; got {values.shape}."
        )

    dx = float(points[0, 1, 0] - points[0, 0, 0]) if values.shape[1] > 1 else 1.0
    dy = float(points[1, 0, 1] - points[0, 0, 1]) if values.shape[0] > 1 else 1.0
    return {
        "values": values,
        "points": points,
        "nx": int(values.shape[1]),
        "ny": int(values.shape[0]),
        "dx": dx,
        "dy": dy,
        "path": path,
        "sim_index": sim_index,
        "time_index": time_index,
    }


def load_dynabench_trajectory(path, sim_index=0, t_final=1.0):
    import h5py

    path = Path(path)
    with h5py.File(path, "r") as f:
        values = np.asarray(f["data"][sim_index], dtype=np.float32)
        points = np.asarray(f["points"][sim_index], dtype=np.float32)

    if values.ndim == 4 and values.shape[1] == 1 and points.ndim == 3 and points.shape[-1] == 2:
        # Grid layout: data=(time, channel, ny, nx), points=(ny, nx, 2).
        snapshots = values[:, 0].reshape(values.shape[0], -1)
        points_flat = points.reshape(-1, 2)
        source_kind = f"grid {points.shape[0]}x{points.shape[1]}"
    elif values.ndim == 3 and values.shape[-1] == 1 and points.ndim == 2 and points.shape[-1] == 2:
        # Cloud layout: data=(time, n_points, channel), points=(n_points, 2).
        snapshots = values[:, :, 0]
        points_flat = points
        source_kind = f"cloud {points.shape[0]} points"
    else:
        raise ValueError(
            "Unsupported Dynabench trajectory layout: "
            f"data={values.shape}, points={points.shape}."
        )

    if snapshots.shape[1] != points_flat.shape[0]:
        raise ValueError(
            "Dynabench trajectory points/data mismatch: "
            f"snapshots={snapshots.shape}, points={points_flat.shape}."
        )
    times = np.linspace(0.0, float(t_final), snapshots.shape[0], dtype=np.float32)
    dt = float(times[1] - times[0]) if times.shape[0] > 1 else 0.0
    return {
        "points": points_flat,
        "times": times,
        "snapshots": snapshots,
        "path": path,
        "sim_index": sim_index,
        "t_final": float(t_final),
        "dt": dt,
        "source_kind": source_kind,
    }


def load_dynabench_ic_pool(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dynabench IC pool not found: {path}. "
            "Build it with build_dynabench_ic_pool.py --download-missing."
        )

    with np.load(path) as data:
        points = np.asarray(data["points"], dtype=np.float32)
        values = np.asarray(data["values"], dtype=np.float32).reshape(-1, 1)
        source_ids = np.asarray(data["source_ids"], dtype=np.int32)
        source_names = [str(name) for name in np.asarray(data["source_names"]).tolist()]

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"IC pool points must have shape (N, 2), got {points.shape}.")
    if values.shape[0] != points.shape[0]:
        raise ValueError(f"IC pool values/points mismatch: {values.shape} vs {points.shape}.")
    if source_ids.shape[0] != points.shape[0]:
        raise ValueError(f"IC pool source_ids/points mismatch: {source_ids.shape} vs {points.shape}.")

    counts = {
        source_names[idx]: int(np.sum(source_ids == idx))
        for idx in range(len(source_names))
    }
    return {
        "points": points,
        "values": values,
        "source_ids": source_ids,
        "source_names": source_names,
        "counts": counts,
        "path": path,
    }


def dynabench_u0(x, y):
    if DYNABENCH_IC is None:
        raise RuntimeError("Dynabench IC requested but it was not loaded.")

    values = torch.as_tensor(DYNABENCH_IC["values"], device=x.device, dtype=x.dtype)
    nx = DYNABENCH_IC["nx"]
    ny = DYNABENCH_IC["ny"]

    xp = torch.remainder(x, 1.0) * nx
    yp = torch.remainder(y, 1.0) * ny
    ix0 = torch.floor(xp).to(torch.long) % nx
    iy0 = torch.floor(yp).to(torch.long) % ny
    ix1 = (ix0 + 1) % nx
    iy1 = (iy0 + 1) % ny
    wx = xp - torch.floor(xp)
    wy = yp - torch.floor(yp)

    v00 = values[iy0, ix0]
    v10 = values[iy0, ix1]
    v01 = values[iy1, ix0]
    v11 = values[iy1, ix1]
    return (
        (1.0 - wx) * (1.0 - wy) * v00
        + wx * (1.0 - wy) * v10
        + (1.0 - wx) * wy * v01
        + wx * wy * v11
    )


def u0(x, y, ic_kind="periodic"):
    if ic_kind == "literal":
        return torch.cos(x) * torch.cos(y)
    if ic_kind == "periodic":
        return torch.cos(2.0 * torch.pi * x) * torch.cos(2.0 * torch.pi * y)
    if ic_kind == "dynabench":
        return dynabench_u0(x, y)
    raise ValueError(f"Unknown initial condition: {ic_kind}")


def u_true(t, x, y, ic_kind="periodic", periodic_bc=True):
    x0 = x - C[0] * t
    y0 = y - C[1] * t
    if periodic_bc:
        x0 = torch.remainder(x0, 1.0)
        y0 = torch.remainder(y0, 1.0)
    return u0(x0, y0, ic_kind=ic_kind)


class ScaledPeriodicInputLayer(nn.Module):
    """Fallback first layer using sin(2*pi*m*x), cos(2*pi*m*x)."""

    def __init__(self, input_dim=3, output_dim=64, spatial_dims=2, modes=4):
        super().__init__()
        feature_dim = 2 * spatial_dims * modes + (input_dim - spatial_dims)
        self.spatial_dims = spatial_dims
        self.modes = modes
        self.linear = nn.Linear(feature_dim, output_dim)
        self.activation = nn.Tanh()

    def forward(self, z):
        spatial = z[:, : self.spatial_dims]
        nonperiodic = z[:, self.spatial_dims :]
        modes = torch.arange(1, self.modes + 1, device=z.device, dtype=z.dtype)
        angles = 2.0 * torch.pi * spatial.unsqueeze(-1) * modes
        periodic = torch.cat(
            [
                torch.sin(angles).reshape(z.shape[0], -1),
                torch.cos(angles).reshape(z.shape[0], -1),
            ],
            dim=1,
        )
        return self.activation(self.linear(torch.cat((periodic, nonperiodic), dim=1)))


class TrainablePeriodicInputLayer(nn.Module):
    """Trainable positive Fourier feature map without an internal linear layer."""

    def __init__(self, input_dim=3, spatial_dims=2, modes=4):
        super().__init__()
        if spatial_dims < 1 or spatial_dims > input_dim:
            raise ValueError("spatial_dims must be between 1 and input_dim.")
        if modes < 1:
            raise ValueError("modes must be at least 1.")

        self.spatial_dims = spatial_dims
        self.modes = modes
        base = torch.arange(1, modes + 1, dtype=torch.float32).reshape(1, 1, modes)
        base = base.expand(1, spatial_dims, modes).clone()
        self.raw_frequencies = nn.Parameter(torch.log(torch.expm1(base)))
        self.output_dim = 2 * spatial_dims * modes + (input_dim - spatial_dims)

    def frequencies(self):
        return F.softplus(self.raw_frequencies) + 1e-6

    def forward(self, z):
        spatial = z[:, : self.spatial_dims]
        nonperiodic = z[:, self.spatial_dims :]
        angles = 2.0 * torch.pi * spatial.unsqueeze(-1) * self.frequencies().to(device=z.device, dtype=z.dtype)
        periodic = torch.cat(
            [
                torch.sin(angles).reshape(z.shape[0], -1),
                torch.cos(angles).reshape(z.shape[0], -1),
            ],
            dim=1,
        )
        return torch.cat((periodic, nonperiodic), dim=1)


class TrainableFrequencyPINN(nn.Module):
    def __init__(
        self,
        input_dim=3,
        output_dim=1,
        hidden_dim=64,
        num_layers=3,
        periodic_modes=4,
        periodic_spatial_dims=2,
        direct_readout=False,
        **_,
    ):
        super().__init__()
        self.periodic_input = TrainablePeriodicInputLayer(
            input_dim=input_dim,
            spatial_dims=periodic_spatial_dims,
            modes=periodic_modes,
        )
        layers = [self.periodic_input]
        in_dim = self.periodic_input.output_dim
        if direct_readout:
            layers += [nn.Linear(in_dim, output_dim)]
        else:
            for _ in range(max(num_layers, 1)):
                layers += [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
                in_dim = hidden_dim
            layers += [nn.Linear(hidden_dim, output_dim)]
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, txy):
        return self.net(txy)


class FallbackPINN(nn.Module):
    def __init__(
        self,
        input_dim=3,
        output_dim=1,
        hidden_dim=64,
        num_layers=3,
        periodic_modes=4,
        periodic_spatial_dims=2,
        **_,
    ):
        super().__init__()
        layers = [
            ScaledPeriodicInputLayer(
                input_dim=input_dim,
                output_dim=hidden_dim,
                spatial_dims=periodic_spatial_dims,
                modes=periodic_modes,
            )
        ]
        for _ in range(max(num_layers - 1, 0)):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, output_dim)]
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, txy):
        return self.net(txy)


def load_pinn_class(lib_dir):
    local_pinn = SCRIPT_DIR / "pinn.py"
    if local_pinn.exists():
        sys.path.insert(0, str(SCRIPT_DIR))
        from pinn import PINN as LocalPINN

        print(f"Using PINN from {local_pinn}")
        return LocalPINN

    lib_dir = Path(lib_dir)
    if (lib_dir / "pinn.py").exists():
        sys.path.insert(0, str(lib_dir))
        from pinn import PINN as ProjectPINN

        print(f"Using PINN from {lib_dir / 'pinn.py'}")
        return ProjectPINN

    print("Project PINN not found; using fallback PINN in this script.")
    return FallbackPINN


def build_first_order_optimizer(model, args):
    optimizer_name = str(args.optimizer).lower()
    weight_decay = float(args.weight_decay)
    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    if optimizer_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    if optimizer_name == "nadam":
        return torch.optim.NAdam(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    if optimizer_name == "rmsprop":
        return torch.optim.RMSprop(
            model.parameters(),
            lr=args.lr,
            alpha=args.rmsprop_alpha,
            momentum=args.rmsprop_momentum,
            weight_decay=weight_decay,
        )
    raise ValueError(f"Unknown optimizer: {args.optimizer}")


def model_features(txy, periodic_time=True, periodic_bc=True):
    # The local periodic layer receives coordinates in (x, y, t) order.
    # With periodic_time=True, t is kept in its period-scaled coordinate.
    # The model decides whether t is a fixed periodic feature or a trainable time feature.
    t = txy[:, 0:1]
    x = txy[:, 1:2]
    y = txy[:, 2:3]
    if not periodic_bc:
        x = x / (2.0 * torch.pi)
        y = y / (2.0 * torch.pi)
    if periodic_time:
        t = t * TIME_FEATURE_SCALE
    else:
        t = 2.0 * t / T_FINAL - 1.0
    return torch.cat((x, y, t), dim=1)


def model_u(model, txy, periodic_time=True, periodic_bc=True, hard_ic=True, ic_kind="periodic"):
    correction = model(model_features(txy, periodic_time=periodic_time, periodic_bc=periodic_bc))
    if not hard_ic:
        return correction
    t = txy[:, 0:1]
    x = txy[:, 1:2]
    y = txy[:, 2:3]
    return u0(x, y, ic_kind=ic_kind) + t * correction


def sample_ic(n, device, ic_kind, periodic_bc):
    if ic_kind == "dynabench":
        if DYNABENCH_IC_POOL is not None:
            pool_points = torch.as_tensor(DYNABENCH_IC_POOL["points"], device=device, dtype=torch.float32)
            pool_values = torch.as_tensor(DYNABENCH_IC_POOL["values"], device=device, dtype=torch.float32)
            total = int(pool_points.shape[0])
            batch = min(max(int(n), 1), total)
            idx = torch.randperm(total, device=device)[:batch]
            points = pool_points[idx]
            values = pool_values[idx]
        else:
            if DYNABENCH_IC is None:
                raise RuntimeError("Dynabench IC requested but it was not loaded.")
            points = torch.as_tensor(DYNABENCH_IC["points"], device=device, dtype=torch.float32).reshape(-1, 2)
            values = torch.as_tensor(DYNABENCH_IC["values"], device=device, dtype=torch.float32).reshape(-1, 1)
        t = torch.zeros(points.shape[0], 1, device=device, dtype=points.dtype)
        return torch.cat((t, points), dim=1), values

    if periodic_bc:
        x = torch.empty(n, 1, device=device).uniform_(*PLOT_X)
        y = torch.empty(n, 1, device=device).uniform_(*PLOT_Y)
    else:
        # Domain of dependence for plotting [0,1]^2 up to T_FINAL with c=(1,1).
        x = torch.empty(n, 1, device=device).uniform_(PLOT_X[0] - C[0] * T_FINAL, PLOT_X[1])
        y = torch.empty(n, 1, device=device).uniform_(PLOT_Y[0] - C[1] * T_FINAL, PLOT_Y[1])
    t = torch.zeros_like(x)
    return torch.cat((t, x, y), dim=1), u0(x, y, ic_kind=ic_kind)


def sample_pde(n, device, periodic_bc):
    """Sample fresh collocation points for one physics-loss evaluation."""
    t = torch.empty(n, 1, device=device).uniform_(0.0, T_FINAL)
    if periodic_bc:
        x = torch.empty(n, 1, device=device).uniform_(*PLOT_X)
        y = torch.empty(n, 1, device=device).uniform_(*PLOT_Y)
    else:
        # Sample the characteristic tube needed to determine the requested plot domain.
        x_low = PLOT_X[0] - C[0] * (T_FINAL - t)
        y_low = PLOT_Y[0] - C[1] * (T_FINAL - t)
        x = x_low + torch.rand(n, 1, device=device) * (PLOT_X[1] - x_low)
        y = y_low + torch.rand(n, 1, device=device) * (PLOT_Y[1] - y_low)
    return torch.cat((t, x, y), dim=1).requires_grad_(True)


def sample_spatial_bc(n, device):
    """Sample pairs on opposite spatial boundaries for periodic BC loss."""
    t_x = torch.empty(n, 1, device=device).uniform_(0.0, T_FINAL)
    y = torch.empty(n, 1, device=device).uniform_(*PLOT_Y)
    x_left = torch.full_like(y, PLOT_X[0])
    x_right = torch.full_like(y, PLOT_X[1])

    t_y = torch.empty(n, 1, device=device).uniform_(0.0, T_FINAL)
    x = torch.empty(n, 1, device=device).uniform_(*PLOT_X)
    y_bottom = torch.full_like(x, PLOT_Y[0])
    y_top = torch.full_like(x, PLOT_Y[1])

    return (
        torch.cat((t_x, x_left, y), dim=1),
        torch.cat((t_x, x_right, y), dim=1),
        torch.cat((t_y, x, y_bottom), dim=1),
        torch.cat((t_y, x, y_top), dim=1),
    )


def spatial_boundary_loss(model, n_bc, device, periodic_time, periodic_bc, hard_ic, ic_kind):
    if n_bc <= 0 or not periodic_bc:
        return torch.zeros((), device=device)

    left, right, bottom, top = sample_spatial_bc(n_bc, device)
    u_left = model_u(
        model,
        left,
        periodic_time=periodic_time,
        periodic_bc=periodic_bc,
        hard_ic=hard_ic,
        ic_kind=ic_kind,
    )
    u_right = model_u(
        model,
        right,
        periodic_time=periodic_time,
        periodic_bc=periodic_bc,
        hard_ic=hard_ic,
        ic_kind=ic_kind,
    )
    u_bottom = model_u(
        model,
        bottom,
        periodic_time=periodic_time,
        periodic_bc=periodic_bc,
        hard_ic=hard_ic,
        ic_kind=ic_kind,
    )
    u_top = model_u(
        model,
        top,
        periodic_time=periodic_time,
        periodic_bc=periodic_bc,
        hard_ic=hard_ic,
        ic_kind=ic_kind,
    )
    return 0.5 * (torch.mean((u_left - u_right) ** 2) + torch.mean((u_bottom - u_top) ** 2))


def pinn_loss(
    model,
    n_pde,
    n_ic,
    n_bc,
    device,
    ic_weight,
    bc_weight,
    data_weight,
    n_data,
    n_data_times,
    data_skip_initial,
    data_source,
    periodic_time,
    periodic_bc,
    hard_ic,
    ic_kind,
):
    txy_f = sample_pde(n_pde, device, periodic_bc=periodic_bc)
    u = model_u(
        model,
        txy_f,
        periodic_time=periodic_time,
        periodic_bc=periodic_bc,
        hard_ic=hard_ic,
        ic_kind=ic_kind,
    )
    grads = torch.autograd.grad(
        u,
        txy_f,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
    )[0]
    residual = grads[:, 0:1] + C[0] * grads[:, 1:2] + C[1] * grads[:, 2:3]
    loss_pde = torch.mean(residual**2)

    loss_ic = initial_condition_loss(
        model,
        n_ic,
        device,
        periodic_time=periodic_time,
        periodic_bc=periodic_bc,
        hard_ic=hard_ic,
        ic_kind=ic_kind,
    )

    loss_bc = spatial_boundary_loss(
        model,
        n_bc,
        device,
        periodic_time=periodic_time,
        periodic_bc=periodic_bc,
        hard_ic=hard_ic,
        ic_kind=ic_kind,
    )

    loss_data = solution_data_loss(
        model,
        n_data,
        n_data_times,
        data_skip_initial,
        device,
        periodic_time=periodic_time,
        periodic_bc=periodic_bc,
        hard_ic=hard_ic,
        ic_kind=ic_kind,
        data_source=data_source,
    )

    total = loss_pde + ic_weight * loss_ic + bc_weight * loss_bc + data_weight * loss_data
    return total, loss_pde.detach(), loss_ic.detach(), loss_bc.detach(), loss_data.detach()


def initial_condition_loss(model, n_ic, device, periodic_time, periodic_bc, hard_ic, ic_kind):
    txy_i, ui = sample_ic(n_ic, device, ic_kind=ic_kind, periodic_bc=periodic_bc)
    return torch.mean(
        (
            model_u(
                model,
                txy_i,
                periodic_time=periodic_time,
                periodic_bc=periodic_bc,
                hard_ic=hard_ic,
                ic_kind=ic_kind,
            )
            - ui
        )
        ** 2
    )


def sample_solution_data(n_data, device, ic_kind, periodic_bc, data_source, n_data_times=0, data_skip_initial=False):
    if n_data <= 0 or data_source == "none":
        return None, None

    if data_source == "analytic":
        x = torch.empty(n_data, 1, device=device).uniform_(*PLOT_X)
        y = torch.empty(n_data, 1, device=device).uniform_(*PLOT_Y)
        t = torch.empty(n_data, 1, device=device).uniform_(0.0, T_FINAL)
        with torch.no_grad():
            target = u_true(t, x, y, ic_kind=ic_kind, periodic_bc=periodic_bc)
        return torch.cat((t, x, y), dim=1), target

    if data_source != "trajectory":
        raise ValueError(f"Unknown data source: {data_source}")
    if DYNABENCH_TRAJECTORY is None:
        raise RuntimeError("Dynabench data loss requested but the trajectory was not loaded.")

    points = torch.as_tensor(DYNABENCH_TRAJECTORY["points"], device=device, dtype=torch.float32)
    times = torch.as_tensor(DYNABENCH_TRAJECTORY["times"], device=device, dtype=torch.float32)
    snapshots = torch.as_tensor(DYNABENCH_TRAJECTORY["snapshots"], device=device, dtype=torch.float32)
    n_times = int(snapshots.shape[0])
    n_points = int(snapshots.shape[1])
    candidate_time_idx = torch.arange(n_times, device=device)
    if data_skip_initial:
        candidate_time_idx = candidate_time_idx[1:]
    n_candidate_times = int(candidate_time_idx.numel())
    if n_candidate_times < 1:
        raise RuntimeError("No trajectory snapshots remain for data loss after skipping the initial time.")
    if n_data_times > 0:
        if int(n_data_times) >= n_candidate_times:
            time_idx = candidate_time_idx
        else:
            local_idx = torch.randint(0, n_candidate_times, (int(n_data_times),), device=device)
            time_idx = candidate_time_idx.index_select(0, local_idx)
        xy = points.repeat(int(time_idx.numel()), 1)
        t = times.index_select(0, time_idx).reshape(-1, 1).repeat_interleave(n_points, dim=0)
        target = snapshots.index_select(0, time_idx).reshape(-1, 1)
        return torch.cat((t, xy), dim=1), target

    local_time_idx = torch.randint(0, n_candidate_times, (n_data,), device=device)
    time_idx = candidate_time_idx.index_select(0, local_time_idx)
    point_idx = torch.randint(0, n_points, (n_data,), device=device)
    xy = points.index_select(0, point_idx)
    t = times.index_select(0, time_idx).reshape(-1, 1)
    target = snapshots[time_idx, point_idx].reshape(-1, 1)
    return torch.cat((t, xy), dim=1), target


def solution_data_loss(
    model,
    n_data,
    n_data_times,
    data_skip_initial,
    device,
    periodic_time,
    periodic_bc,
    hard_ic,
    ic_kind,
    data_source,
):
    txy, target = sample_solution_data(
        n_data,
        device,
        ic_kind=ic_kind,
        periodic_bc=periodic_bc,
        data_source=data_source,
        n_data_times=n_data_times,
        data_skip_initial=data_skip_initial,
    )
    if txy is None or target is None:
        return torch.zeros((), device=device)
    pred = model_u(
        model,
        txy,
        periodic_time=periodic_time,
        periodic_bc=periodic_bc,
        hard_ic=hard_ic,
        ic_kind=ic_kind,
    )
    return torch.mean((pred - target) ** 2)


@torch.no_grad()
def evaluate_grid(model, t_value, n_grid, device, periodic_time, periodic_bc, hard_ic, ic_kind):
    if ic_kind == "dynabench":
        if DYNABENCH_IC is None:
            raise RuntimeError("Dynabench IC requested but it was not loaded.")
        points = torch.as_tensor(DYNABENCH_IC["points"], device=device, dtype=torch.float32)
        xx = points[..., 0]
        yy = points[..., 1]
    else:
        x = torch.linspace(PLOT_X[0], PLOT_X[1], n_grid, device=device)
        y = torch.linspace(PLOT_Y[0], PLOT_Y[1], n_grid, device=device)
        xx, yy = torch.meshgrid(x, y, indexing="xy")

    tt = torch.full_like(xx, t_value)
    txy = torch.stack((tt.reshape(-1), xx.reshape(-1), yy.reshape(-1)), dim=1)
    pred = (
        model_u(
            model,
            txy,
            periodic_time=periodic_time,
            periodic_bc=periodic_bc,
            hard_ic=hard_ic,
            ic_kind=ic_kind,
        )
        .reshape_as(xx)
        .cpu()
        .numpy()
    )
    exact = u_true(tt, xx, yy, ic_kind=ic_kind, periodic_bc=periodic_bc).cpu().numpy()
    xx_np = xx.cpu().numpy()
    yy_np = yy.cpu().numpy()
    return xx_np, yy_np, pred, exact, pred - exact


def plot_results(
    model,
    output_dir,
    n_grid,
    device,
    periodic_time,
    periodic_bc,
    hard_ic,
    ic_kind,
    times,
    filename="pinn_advection_results.png",
):
    fig_width = max(14.0, 2.4 * len(times))
    fig, axes = plt.subplots(3, len(times), figsize=(fig_width, 8), constrained_layout=True)

    all_values = []
    all_errors = []
    grids = []
    for t_value in times:
        grid = evaluate_grid(
            model,
            t_value,
            n_grid,
            device,
            periodic_time=periodic_time,
            periodic_bc=periodic_bc,
            hard_ic=hard_ic,
            ic_kind=ic_kind,
        )
        grids.append(grid)
        all_values.extend([grid[2], grid[3]])
        all_errors.append(np.abs(grid[4]))

    vmin = min(float(np.min(v)) for v in all_values)
    vmax = max(float(np.max(v)) for v in all_values)
    emax = max(float(np.max(e)) for e in all_errors)

    for col, (t_value, (xx, yy, pred, exact, diff)) in enumerate(zip(times, grids)):
        im0 = axes[0, col].contourf(xx, yy, pred, levels=40, cmap="viridis", vmin=vmin, vmax=vmax)
        axes[0, col].set_title(f"PINN, t={t_value:g}")
        im1 = axes[1, col].contourf(xx, yy, exact, levels=40, cmap="viridis", vmin=vmin, vmax=vmax)
        axes[1, col].set_title(f"true, t={t_value:g}")
        im2 = axes[2, col].contourf(xx, yy, np.abs(diff), levels=40, cmap="magma", vmin=0.0, vmax=emax)
        axes[2, col].set_title(f"|PINN-true|, t={t_value:g}")
        for row in range(3):
            axes[row, col].set_xlabel("x")
            axes[row, col].set_ylabel("y")

    fig.colorbar(im0, ax=axes[0, :], shrink=0.85, label="u")
    fig.colorbar(im1, ax=axes[1, :], shrink=0.85, label="u true")
    fig.colorbar(im2, ax=axes[2, :], shrink=0.85, label="absolute error")
    path = output_dir / filename
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_loss(history, output_dir, filename="pinn_advection_loss.png"):
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for key, label in (
        ("total", "total"),
        ("pde", "PDE"),
        ("ic", "IC"),
        ("data", "data"),
    ):
        if key not in history:
            continue
        values = np.asarray(history[key], dtype=np.float64)
        values = np.where(values > 0.0, values, np.nan)
        ax.semilogy(values, label=label)
    ax.set_xlabel("training step")
    ax.set_ylabel("loss")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    path = output_dir / filename
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


@torch.no_grad()
def error_report(model, device, periodic_time, periodic_bc, hard_ic, ic_kind, times):
    report = []
    for t_value in times:
        _, _, pred, exact, diff = evaluate_grid(
            model,
            t_value,
            120,
            device,
            periodic_time=periodic_time,
            periodic_bc=periodic_bc,
            hard_ic=hard_ic,
            ic_kind=ic_kind,
        )
        rel_l2 = np.linalg.norm(diff.ravel()) / np.linalg.norm(exact.ravel())
        linf = np.max(np.abs(diff))
        report.append((t_value, rel_l2, linf))
    return report


def main():
    global C, T_FINAL, TIME_FEATURE_SCALE

    parser = argparse.ArgumentParser(description="Simple MLP PINN for 2D advection.")
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--t-final", type=float, default=T_FINAL)
    parser.add_argument("--cx", type=float, default=C[0])
    parser.add_argument("--cy", type=float, default=C[1])
    parser.add_argument("--n-pde", type=int, default=4096)
    parser.add_argument("--n-ic", type=int, default=2993)
    parser.add_argument("--n-bc", type=int, default=2048)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--modes", type=int, default=8)
    parser.add_argument("--periodic-output-layer", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-modes", type=int, default=None)
    parser.add_argument("--periodic-time", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--periodic-bc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trainable-periodic-frequencies", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--trainable-time-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fixed-time-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--time-modes", type=int, default=None)
    parser.add_argument("--time-poly-degree", type=int, default=0)
    parser.add_argument("--time-feature-scale", type=float, default=None)
    parser.add_argument("--direct-periodic-readout", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hard-ic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ic-kind", choices=["periodic", "literal", "dynabench"], default="dynabench")
    parser.add_argument("--dynabench-path", type=Path, default=DEFAULT_DYNABENCH_PATH)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DYNABENCH_DATA_PATH)
    parser.add_argument("--dynabench-sim-index", type=int, default=0)
    parser.add_argument("--dynabench-time-index", type=int, default=0)
    parser.add_argument("--ic-pool", action=argparse.BooleanOptionalAction, default=DEFAULT_IC_POOL_PATH.exists())
    parser.add_argument("--ic-pool-path", type=Path, default=DEFAULT_IC_POOL_PATH)
    parser.add_argument("--times", type=float, nargs="+", default=None)
    parser.add_argument("--plot-every", type=int, default=250)
    parser.add_argument("--data-warmup-epochs", type=int, default=0)
    parser.add_argument("--optimizer", choices=["adam", "adamw", "nadam", "rmsprop"], default="adam")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--rmsprop-alpha", type=float, default=0.99)
    parser.add_argument("--rmsprop-momentum", type=float, default=0.9)
    parser.add_argument("--ic-weight", type=float, default=10.0)
    parser.add_argument("--bc-weight", type=float, default=1.0)
    parser.add_argument("--data-weight", type=float, default=0.0)
    parser.add_argument("--n-data", type=int, default=4096)
    parser.add_argument("--n-data-times", type=int, default=0)
    parser.add_argument("--data-skip-initial", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--data-source", choices=["none", "analytic", "trajectory"], default="none")
    parser.add_argument("--grid", type=int, default=120)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--lib-dir", type=Path, default=DEFAULT_LIB_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.t_final <= 0.0:
        raise ValueError("--t-final must be positive.")
    T_FINAL = float(args.t_final)
    if args.times is None:
        args.times = default_plot_times(T_FINAL)

    C = (args.cx, args.cy)
    if args.time_feature_scale is not None:
        TIME_FEATURE_SCALE = float(args.time_feature_scale)
    elif args.trainable_time_features:
        TIME_FEATURE_SCALE = 1.0 / T_FINAL
    else:
        TIME_FEATURE_SCALE = 1.0
    print(f"Time horizon: T={T_FINAL:g}")
    if args.periodic_time:
        print(f"Model time feature scale: {TIME_FEATURE_SCALE:g}")
    else:
        print("Model time coordinate: affine map to [-1, 1]")
    if args.ic_kind == "dynabench" and not args.periodic_bc:
        print(
            "WARNING: Dynabench advection is periodic. --no-periodic-bc disables the "
            "periodic domain/features in this script, not just a BC loss; it usually "
            "makes the dynamics much worse. The periodic BC loss itself is already disabled."
        )
    if args.trainable_periodic_frequencies and (args.periodic_bc or args.periodic_time):
        print(
            "WARNING: trainable Fourier frequencies do not enforce exact period-1 "
            "periodicity. Use fixed integer modes for exact periodicity on x, y, or t."
        )
    if args.trainable_time_features and args.trainable_periodic_frequencies:
        print(
            "WARNING: --trainable-time-features keeps spatial Fourier modes fixed; "
            "--trainable-periodic-frequencies is ignored for this model."
        )
    if args.trainable_time_features and args.fixed_time_features:
        print("WARNING: --fixed-time-features overrides --trainable-time-features.")
        args.trainable_time_features = False
    if args.time_modes is not None and args.time_modes < 0:
        raise ValueError("--time-modes must be non-negative.")
    if args.time_poly_degree < 0:
        raise ValueError("--time-poly-degree must be non-negative.")
    active_time_modes = args.time_modes if args.time_modes is not None else args.modes
    if (args.trainable_time_features or args.fixed_time_features) and active_time_modes > 0 and not args.periodic_time:
        print("Time Fourier features use the affine time coordinate; no fixed physical period is imposed.")
    if active_time_modes == 0:
        print("Time Fourier features: disabled")
    if args.time_poly_degree > 0:
        print(
            "Non-periodic time features: "
            f"Chebyshev polynomials up to degree {args.time_poly_degree}"
        )

    if args.data_weight > 0.0 and args.data_source == "none":
        raise ValueError("--data-weight > 0 requires --data-source analytic or trajectory.")

    if args.ic_kind == "dynabench":
        global DYNABENCH_IC, DYNABENCH_IC_POOL, DYNABENCH_TRAJECTORY
        DYNABENCH_IC = load_dynabench_ic(
            args.dynabench_path,
            sim_index=args.dynabench_sim_index,
            time_index=args.dynabench_time_index,
        )
        print(
            "Loaded Dynabench IC "
            f"{DYNABENCH_IC['ny']}x{DYNABENCH_IC['nx']} from {DYNABENCH_IC['path']}"
        )
        print(
            "Dynabench u_true/evaluation grid: "
            f"{DYNABENCH_IC['ny']}x{DYNABENCH_IC['nx']} native grid"
        )
        if args.ic_pool:
            DYNABENCH_IC_POOL = load_dynabench_ic_pool(args.ic_pool_path)
            print(f"Loaded Dynabench mixed IC pool from {DYNABENCH_IC_POOL['path']}")
            for source_name, count in DYNABENCH_IC_POOL["counts"].items():
                print(f"  {source_name}: {count} points")
            print(
                "Dynabench IC loss samples --n-ic random points from the mixed IC pool "
                f"({DYNABENCH_IC_POOL['points'].shape[0]} total)."
            )
        else:
            print("Dynabench IC loss uses the original 30x30 grid nodes; --n-ic is ignored.")
        if args.data_weight > 0.0 and args.data_source == "trajectory":
            DYNABENCH_TRAJECTORY = load_dynabench_trajectory(
                args.data_path,
                sim_index=args.dynabench_sim_index,
                t_final=T_FINAL,
            )
            print(
                "Loaded Dynabench trajectory for data loss: "
                f"{DYNABENCH_TRAJECTORY['source_kind']}, "
                f"times={DYNABENCH_TRAJECTORY['snapshots'].shape[0]}, "
                f"points={DYNABENCH_TRAJECTORY['snapshots'].shape[1]}, "
                f"T={DYNABENCH_TRAJECTORY['t_final']:g}, "
                f"dt={DYNABENCH_TRAJECTORY['dt']:g}, "
                f"path={DYNABENCH_TRAJECTORY['path']}"
            )
    elif args.data_weight > 0.0 and args.data_source == "trajectory":
        raise ValueError("--data-source trajectory currently requires --ic-kind dynabench.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Advection velocity c=({C[0]:.12g}, {C[1]:.12g})")

    args.out.mkdir(parents=True, exist_ok=True)
    use_separate_time_features = args.trainable_time_features or args.fixed_time_features or args.time_poly_degree > 0
    periodic_spatial_dims = 2 if use_separate_time_features else (3 if args.periodic_time else 2)
    pinn_class = load_pinn_class(args.lib_dir)
    model_trainable_periodic_frequencies = (
        args.trainable_periodic_frequencies and not use_separate_time_features
    )
    if args.fixed_time_features:
        print("Using PINN from pinn.py with fixed spatial Fourier modes and fixed multi-scale time features")
    elif args.trainable_time_features:
        print("Using PINN from pinn.py with fixed spatial Fourier modes and trainable time features")
    elif model_trainable_periodic_frequencies:
        if args.direct_periodic_readout:
            print("Using PINN from pinn.py with trainable Fourier features and direct linear readout")
        else:
            print("Using PINN from pinn.py with trainable Fourier features")
    elif args.direct_periodic_readout:
        print("WARNING: --direct-periodic-readout requires --trainable-periodic-frequencies; ignoring.")
    if args.periodic_output_layer:
        output_modes = args.output_modes if args.output_modes is not None else args.modes
        print(f"Using periodic output layer with {output_modes} modes")
    model = pinn_class(
        input_dim=3,
        output_dim=1,
        hidden_dim=args.width,
        num_layers=args.depth,
        periodic_layer=True,
        periodic_modes=args.modes,
        periodic_spatial_dims=periodic_spatial_dims,
        trainable_periodic_frequencies=model_trainable_periodic_frequencies,
        direct_periodic_readout=(
            args.direct_periodic_readout
            and (model_trainable_periodic_frequencies or use_separate_time_features)
        ),
        trainable_time_features=args.trainable_time_features,
        fixed_time_features=args.fixed_time_features,
        time_modes=args.time_modes,
        time_frequency_scale=(1.0 / T_FINAL if args.fixed_time_features else 1.0),
        include_raw_time=not args.fixed_time_features,
        time_poly_degree=args.time_poly_degree,
        periodic_output_layer=args.periodic_output_layer,
        periodic_output_modes=args.output_modes,
    ).to(device)
    feature_map = getattr(model, "feature_map", None)
    if model_trainable_periodic_frequencies and hasattr(feature_map, "frequencies"):
        freqs = feature_map.frequencies().detach().cpu().numpy().reshape(periodic_spatial_dims, args.modes)
        print(f"Initial trainable frequencies per periodic coordinate:\n{freqs}")
    if use_separate_time_features and hasattr(feature_map, "time_frequencies"):
        time_modes = args.time_modes if args.time_modes is not None else args.modes
        if time_modes > 0:
            freqs = feature_map.time_frequencies().detach().cpu().numpy().reshape(-1, time_modes)
            label = "fixed" if args.fixed_time_features else "trainable"
            print(f"Initial {label} time frequencies:\n{freqs}")
    optimizer = build_first_order_optimizer(model, args)
    print(f"First-order optimizer: {args.optimizer}, lr={args.lr:g}, weight_decay={args.weight_decay:g}")
    history = {"total": [], "pde": [], "ic": [], "bc": [], "data": [], "phase": []}

    total_epochs = max(0, int(args.epochs))
    data_warmup_epochs = min(max(0, int(args.data_warmup_epochs)), total_epochs)
    if data_warmup_epochs > 0 and (args.data_weight <= 0.0 or args.data_source == "none"):
        print("WARNING: --data-warmup-epochs ignored because data loss is disabled.")
        data_warmup_epochs = 0
    main_epochs = total_epochs - data_warmup_epochs
    overall_steps = total_epochs
    print(
        "Training schedule: "
        f"warmup data-only={data_warmup_epochs}, "
        f"full physics/data={main_epochs}, "
        f"total={overall_steps}"
    )
    if args.periodic_bc and args.n_bc > 0 and args.bc_weight > 0.0:
        print(
            "Spatial boundary loss: enabled "
            f"(periodic x/y, n_bc={args.n_bc}, weight={args.bc_weight:g})"
        )
    else:
        print("Spatial boundary loss: disabled")
    print(f"Physics loss: resampling {args.n_pde} collocation points at every physics step")
    if args.data_weight > 0.0:
        data_batch_desc = f"n_data={args.n_data}"
        if args.data_source == "trajectory" and args.n_data_times > 0 and DYNABENCH_TRAJECTORY is not None:
            n_times_total = int(DYNABENCH_TRAJECTORY["snapshots"].shape[0])
            n_points_total = int(DYNABENCH_TRAJECTORY["snapshots"].shape[1])
            n_candidate_times = n_times_total - 1 if args.data_skip_initial else n_times_total
            first_time_label = 1 if args.data_skip_initial else 0
            last_time_label = n_times_total - 1
            if int(args.n_data_times) >= n_candidate_times:
                data_batch_desc = (
                    f"all {n_candidate_times} full time slices "
                    f"t={first_time_label}..{last_time_label} "
                    f"({n_candidate_times * n_points_total} points, deterministic)"
                )
            else:
                data_batch_desc = (
                    f"{args.n_data_times} random full time slices "
                    f"({args.n_data_times * n_points_total} points)"
                )
        print(
            "Data loss: enabled "
            f"(source={args.data_source}, {data_batch_desc}, weight={args.data_weight:g})"
        )
    else:
        print("Data loss: disabled")

    def save_snapshot(global_step):
        suffix = f"step_{global_step:06d}"
        loss_snapshot = plot_loss(history, args.out, filename=f"pinn_advection_loss_{suffix}.png")
        result_snapshot = plot_results(
            model,
            args.out,
            args.grid,
            device,
            periodic_time=args.periodic_time,
            periodic_bc=args.periodic_bc,
            hard_ic=args.hard_ic,
            ic_kind=args.ic_kind,
            times=args.times,
            filename=f"pinn_advection_results_{suffix}.png",
        )
        print(f"Saved step {global_step} snapshot: {loss_snapshot}")
        print(f"Saved step {global_step} snapshot: {result_snapshot}")

    def record_step(global_step, phase, loss, loss_pde, loss_ic, loss_bc, loss_data):
        history["total"].append(float(loss.detach().cpu()))
        history["pde"].append(float(loss_pde.detach().cpu()))
        history["ic"].append(float(loss_ic.detach().cpu()))
        history["bc"].append(float(loss_bc.detach().cpu()))
        history["data"].append(float(loss_data.detach().cpu()))
        history["phase"].append(phase)

        should_print = (
            global_step == 1
            or (args.plot_every > 0 and global_step % args.plot_every == 0)
            or global_step == overall_steps
        )
        if should_print:
            print(
                f"step {global_step:5d}/{overall_steps:<5d} phase={phase:<12s} "
                f"| total={history['total'][-1]:.3e} "
                f"pde={history['pde'][-1]:.3e} ic={history['ic'][-1]:.3e} "
                f"data={history['data'][-1]:.3e}"
            )
        if args.plot_every > 0 and (global_step % args.plot_every == 0 or global_step == overall_steps):
            save_snapshot(global_step)

    global_step = 0

    for _ in range(data_warmup_epochs):
        global_step += 1
        optimizer.zero_grad(set_to_none=True)
        loss_data = solution_data_loss(
            model,
            args.n_data,
            args.n_data_times,
            args.data_skip_initial,
            device,
            periodic_time=args.periodic_time,
            periodic_bc=args.periodic_bc,
            hard_ic=args.hard_ic,
            ic_kind=args.ic_kind,
            data_source=args.data_source,
        )
        loss = args.data_weight * loss_data
        loss.backward()
        optimizer.step()
        zero = torch.zeros((), device=device)
        record_step(global_step, "warmup_data", loss, zero, zero, zero, loss_data.detach())

    for _ in range(main_epochs):
        global_step += 1
        optimizer.zero_grad(set_to_none=True)
        loss, loss_pde, loss_ic, loss_bc, loss_data = pinn_loss(
            model,
            args.n_pde,
            args.n_ic,
            args.n_bc,
            device,
            args.ic_weight,
            args.bc_weight,
            args.data_weight,
            args.n_data,
            args.n_data_times,
            args.data_skip_initial,
            args.data_source,
            periodic_time=args.periodic_time,
            periodic_bc=args.periodic_bc,
            hard_ic=args.hard_ic,
            ic_kind=args.ic_kind,
        )
        loss.backward()
        optimizer.step()
        record_step(global_step, "full", loss, loss_pde, loss_ic, loss_bc, loss_data)

    loss_path = plot_loss(history, args.out)
    result_path = plot_results(
        model,
        args.out,
        args.grid,
        device,
        periodic_time=args.periodic_time,
        periodic_bc=args.periodic_bc,
        hard_ic=args.hard_ic,
        ic_kind=args.ic_kind,
        times=args.times,
    )

    print("\nErrors on [0,1]x[0,1]")
    for t_value, rel_l2, linf in error_report(
        model,
        device,
        periodic_time=args.periodic_time,
        periodic_bc=args.periodic_bc,
        hard_ic=args.hard_ic,
        ic_kind=args.ic_kind,
        times=args.times,
    ):
        print(f"t={t_value:g}: relative L2={rel_l2:.3e}, max abs={linf:.3e}")

    print(f"\nSaved: {loss_path}")
    print(f"Saved: {result_path}")


if __name__ == "__main__":
    main()
