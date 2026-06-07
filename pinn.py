from __future__ import annotations

import torch
import torch.nn as nn


class PeriodicInputLayer(nn.Module):
    """Initial C-infinity periodic layer for the leading input coordinates."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        spatial_dims: int = 2,
        modes: int = 4,
        periodic_scales: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        if spatial_dims < 1 or spatial_dims > input_dim:
            raise ValueError("spatial_dims deve essere >=1 e non maggiore di input_dim.")
        if modes < 1:
            raise ValueError("modes deve essere almeno 1.")
        if periodic_scales is None:
            periodic_scales = tuple(1.0 for _ in range(spatial_dims))
        if len(periodic_scales) != spatial_dims:
            raise ValueError("periodic_scales deve avere lunghezza uguale a spatial_dims.")

        self.input_dim = input_dim
        self.spatial_dims = spatial_dims
        self.modes = modes
        self.nonperiodic_dims = input_dim - spatial_dims
        self.register_buffer(
            "periodic_scales",
            torch.as_tensor(periodic_scales, dtype=torch.float64).reshape(1, spatial_dims, 1),
            persistent=False,
        )
        feature_dim = 2 * spatial_dims * modes + self.nonperiodic_dims
        self.linear = nn.Linear(feature_dim, output_dim)
        self.activation = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        periodic = x[:, : self.spatial_dims]
        nonperiodic = x[:, self.spatial_dims :]
        modes = torch.arange(1, self.modes + 1, device=x.device, dtype=x.dtype)
        scales = self.periodic_scales.to(device=x.device, dtype=x.dtype)
        angles = 2.0 * torch.pi * periodic.unsqueeze(-1) * scales * modes
        periodic_features = torch.cat(
            [
                torch.sin(angles).reshape(x.shape[0], -1),
                torch.cos(angles).reshape(x.shape[0], -1),
            ],
            dim=1,
        )
        features = torch.cat([periodic_features, nonperiodic], dim=1)
        return self.activation(self.linear(features))


class FourierFeatureLayer(nn.Module):
    """Periodic Fourier feature map, optionally with trainable positive frequencies."""

    def __init__(
        self,
        input_dim: int,
        *,
        spatial_dims: int = 2,
        modes: int = 4,
        periodic_scales: tuple[float, ...] | None = None,
        trainable_frequencies: bool = False,
    ) -> None:
        super().__init__()
        if spatial_dims < 1 or spatial_dims > input_dim:
            raise ValueError("spatial_dims deve essere >=1 e non maggiore di input_dim.")
        if modes < 1:
            raise ValueError("modes deve essere almeno 1.")
        if periodic_scales is None:
            periodic_scales = tuple(1.0 for _ in range(spatial_dims))
        if len(periodic_scales) != spatial_dims:
            raise ValueError("periodic_scales deve avere lunghezza uguale a spatial_dims.")

        self.input_dim = input_dim
        self.spatial_dims = spatial_dims
        self.modes = modes
        self.nonperiodic_dims = input_dim - spatial_dims
        self.trainable_frequencies = trainable_frequencies
        self.output_dim = 2 * spatial_dims * modes + self.nonperiodic_dims

        scales = torch.as_tensor(periodic_scales, dtype=torch.float64).reshape(1, spatial_dims, 1)
        if trainable_frequencies:
            base = torch.arange(1, modes + 1, dtype=torch.float64).reshape(1, 1, modes)
            base = base.expand(1, spatial_dims, modes) * scales
            self.raw_frequencies = nn.Parameter(torch.log(torch.expm1(base.to(dtype=torch.float32))))
            self.register_buffer("periodic_scales", torch.ones_like(scales), persistent=False)
        else:
            self.register_buffer("periodic_scales", scales, persistent=False)
            self.register_buffer(
                "frequencies_buffer",
                torch.arange(1, modes + 1, dtype=torch.float64).reshape(1, 1, modes),
                persistent=False,
            )

    def frequencies(self) -> torch.Tensor:
        if self.trainable_frequencies:
            return torch.nn.functional.softplus(self.raw_frequencies) + 1e-6
        return self.frequencies_buffer * self.periodic_scales

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        periodic = x[:, : self.spatial_dims]
        nonperiodic = x[:, self.spatial_dims :]
        frequencies = self.frequencies().to(device=x.device, dtype=x.dtype)
        angles = 2.0 * torch.pi * periodic.unsqueeze(-1) * frequencies
        periodic_features = torch.cat(
            [
                torch.sin(angles).reshape(x.shape[0], -1),
                torch.cos(angles).reshape(x.shape[0], -1),
            ],
            dim=1,
        )
        return torch.cat([periodic_features, nonperiodic], dim=1)


class SpatialFourierTrainableTimeLayer(nn.Module):
    """Fixed period-1 spatial Fourier features plus configurable sinusoidal time features."""

    def __init__(
        self,
        input_dim: int,
        *,
        spatial_dims: int = 2,
        modes: int = 4,
        time_modes: int | None = None,
        periodic_scales: tuple[float, ...] | None = None,
        include_raw_time: bool = True,
        trainable_time_frequencies: bool = True,
        time_frequency_scale: float = 1.0,
        time_poly_degree: int = 0,
    ) -> None:
        super().__init__()
        if spatial_dims < 1 or spatial_dims >= input_dim:
            raise ValueError("spatial_dims deve essere >=1 e minore di input_dim.")
        if modes < 1:
            raise ValueError("modes deve essere almeno 1.")
        if time_modes is None:
            time_modes = modes
        if time_modes < 0:
            raise ValueError("time_modes deve essere non negativo.")
        if time_poly_degree < 0:
            raise ValueError("time_poly_degree deve essere non negativo.")
        if periodic_scales is None:
            periodic_scales = tuple(1.0 for _ in range(spatial_dims))
        if len(periodic_scales) != spatial_dims:
            raise ValueError("periodic_scales deve avere lunghezza uguale a spatial_dims.")

        self.input_dim = input_dim
        self.spatial_dims = spatial_dims
        self.time_dims = input_dim - spatial_dims
        self.modes = modes
        self.time_modes = time_modes
        self.include_raw_time = include_raw_time
        self.trainable_time_frequencies = trainable_time_frequencies
        self.time_poly_degree = time_poly_degree
        self.time_poly_start = 2 if include_raw_time else 1
        self.time_poly_feature_count = max(0, time_poly_degree - self.time_poly_start + 1)
        self.register_buffer(
            "periodic_scales",
            torch.as_tensor(periodic_scales, dtype=torch.float64).reshape(1, spatial_dims, 1),
            persistent=False,
        )
        self.register_buffer(
            "spatial_frequencies_buffer",
            torch.arange(1, modes + 1, dtype=torch.float64).reshape(1, 1, modes),
            persistent=False,
        )
        if time_modes > 0:
            base_time = (
                torch.arange(1, time_modes + 1, dtype=torch.float64).reshape(1, 1, time_modes)
                * float(time_frequency_scale)
            )
            base_time = base_time.expand(1, self.time_dims, time_modes).clone()
            if trainable_time_frequencies:
                self.raw_time_frequencies = nn.Parameter(torch.log(torch.expm1(base_time.to(dtype=torch.float32))))
            else:
                self.register_buffer("time_frequencies_buffer", base_time, persistent=False)
        self.output_dim = (
            2 * spatial_dims * modes
            + 2 * self.time_dims * time_modes
            + (self.time_dims if include_raw_time else 0)
            + self.time_dims * self.time_poly_feature_count
        )

    def spatial_frequencies(self) -> torch.Tensor:
        return self.spatial_frequencies_buffer * self.periodic_scales

    def time_frequencies(self) -> torch.Tensor:
        if self.time_modes == 0:
            return torch.empty((1, self.time_dims, 0), device=self.periodic_scales.device)
        if self.trainable_time_frequencies:
            return torch.nn.functional.softplus(self.raw_time_frequencies) + 1e-6
        return self.time_frequencies_buffer

    def time_polynomial_features(self, time_like: torch.Tensor) -> torch.Tensor | None:
        if self.time_poly_feature_count == 0:
            return None

        features = []
        cheb_prev = torch.ones_like(time_like)
        cheb_curr = time_like
        for degree in range(1, self.time_poly_degree + 1):
            if degree == 1:
                poly = cheb_curr
            else:
                cheb_next = 2.0 * time_like * cheb_curr - cheb_prev
                cheb_prev, cheb_curr = cheb_curr, cheb_next
                poly = cheb_curr
            if degree >= self.time_poly_start:
                features.append(poly)

        return torch.cat(features, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial = x[:, : self.spatial_dims]
        time_like = x[:, self.spatial_dims :]

        spatial_freqs = self.spatial_frequencies().to(device=x.device, dtype=x.dtype)
        spatial_angles = 2.0 * torch.pi * spatial.unsqueeze(-1) * spatial_freqs
        spatial_features = torch.cat(
            [
                torch.sin(spatial_angles).reshape(x.shape[0], -1),
                torch.cos(spatial_angles).reshape(x.shape[0], -1),
            ],
            dim=1,
        )

        features = [spatial_features]
        if self.time_modes > 0:
            time_freqs = self.time_frequencies().to(device=x.device, dtype=x.dtype)
            time_angles = 2.0 * torch.pi * time_like.unsqueeze(-1) * time_freqs
            time_features = torch.cat(
                [
                    torch.sin(time_angles).reshape(x.shape[0], -1),
                    torch.cos(time_angles).reshape(x.shape[0], -1),
                ],
                dim=1,
            )
            features.append(time_features)
        if self.include_raw_time:
            features.append(time_like)
        time_polys = self.time_polynomial_features(time_like)
        if time_polys is not None:
            features.append(time_polys)
        return torch.cat(features, dim=1)


class PeriodicOutputLayer(nn.Module):
    """Sin/cos readout applied to the final hidden representation."""

    def __init__(self, input_dim: int, output_dim: int = 1, modes: int = 4) -> None:
        super().__init__()
        if modes < 1:
            raise ValueError("modes deve essere almeno 1.")
        self.modes = modes
        self.linear = nn.Linear(2 * input_dim * modes, output_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        modes = torch.arange(1, self.modes + 1, device=h.device, dtype=h.dtype)
        angles = 2.0 * torch.pi * h.unsqueeze(-1) * modes
        features = torch.cat(
            [
                torch.sin(angles).reshape(h.shape[0], -1),
                torch.cos(angles).reshape(h.shape[0], -1),
            ],
            dim=1,
        )
        return self.linear(features)


class PINN(nn.Module):
    """MLP PINN con sole loss richieste per fisica, dati e piDMD."""

    def __init__(
        self,
        input_dim: int = 3,
        output_dim: int = 1,
        hidden_dim: int = 64,
        last_hidden_dim: int | None = None,
        num_layers: int = 4,
        periodic_layer: bool = True,
        periodic_modes: int = 4,
        periodic_spatial_dims: int = 2,
        periodic_scales: tuple[float, ...] | None = None,
        trainable_periodic_frequencies: bool = False,
        direct_periodic_readout: bool = False,
        trainable_time_features: bool = False,
        fixed_time_features: bool = False,
        time_modes: int | None = None,
        time_frequency_scale: float = 1.0,
        include_raw_time: bool = True,
        time_poly_degree: int = 0,
        periodic_output_layer: bool = False,
        periodic_output_modes: int | None = None,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers deve essere almeno 1.")
        if hidden_dim < 1:
            raise ValueError("hidden_dim deve essere almeno 1.")
        if last_hidden_dim is None or last_hidden_dim <= 0:
            last_hidden_dim = hidden_dim
        if periodic_output_modes is None:
            periodic_output_modes = periodic_modes

        def output_layer(in_dim: int) -> nn.Module:
            if periodic_output_layer:
                return PeriodicOutputLayer(in_dim, output_dim=output_dim, modes=periodic_output_modes)
            return nn.Linear(in_dim, output_dim)

        if periodic_layer and (trainable_time_features or fixed_time_features or time_poly_degree > 0):
            self.feature_map = SpatialFourierTrainableTimeLayer(
                input_dim=input_dim,
                spatial_dims=periodic_spatial_dims,
                modes=periodic_modes,
                time_modes=time_modes,
                periodic_scales=periodic_scales,
                include_raw_time=include_raw_time,
                trainable_time_frequencies=trainable_time_features,
                time_frequency_scale=time_frequency_scale,
                time_poly_degree=time_poly_degree,
            )
            if direct_periodic_readout:
                layers = [self.feature_map, output_layer(self.feature_map.output_dim)]
            else:
                hidden_dims = [hidden_dim] * max(num_layers - 1, 0) + [last_hidden_dim]
                layers = [self.feature_map, nn.Linear(self.feature_map.output_dim, hidden_dims[0]), nn.Tanh()]
                for in_dim, out_dim in zip(hidden_dims[:-1], hidden_dims[1:]):
                    layers.extend([nn.Linear(in_dim, out_dim), nn.Tanh()])
                layers.append(output_layer(hidden_dims[-1]))
        elif periodic_layer and (trainable_periodic_frequencies or direct_periodic_readout):
            self.feature_map = FourierFeatureLayer(
                input_dim=input_dim,
                spatial_dims=periodic_spatial_dims,
                modes=periodic_modes,
                periodic_scales=periodic_scales,
                trainable_frequencies=trainable_periodic_frequencies,
            )
            if direct_periodic_readout:
                layers = [self.feature_map, output_layer(self.feature_map.output_dim)]
            else:
                hidden_dims = [hidden_dim] * max(num_layers - 1, 0) + [last_hidden_dim]
                layers = [self.feature_map, nn.Linear(self.feature_map.output_dim, hidden_dims[0]), nn.Tanh()]
                for in_dim, out_dim in zip(hidden_dims[:-1], hidden_dims[1:]):
                    layers.extend([nn.Linear(in_dim, out_dim), nn.Tanh()])
                layers.append(output_layer(hidden_dims[-1]))
        elif periodic_layer:
            hidden_dims = [hidden_dim] * max(num_layers - 1, 0) + [last_hidden_dim]
            self.feature_map = PeriodicInputLayer(
                input_dim=input_dim,
                output_dim=hidden_dims[0],
                spatial_dims=periodic_spatial_dims,
                modes=periodic_modes,
                periodic_scales=periodic_scales,
            )
            layers = [self.feature_map]
            for in_dim, out_dim in zip(hidden_dims[:-1], hidden_dims[1:]):
                layers.extend([nn.Linear(in_dim, out_dim), nn.Tanh()])
            layers.append(output_layer(hidden_dims[-1]))
        else:
            if direct_periodic_readout:
                raise ValueError("direct_periodic_readout richiede periodic_layer=True.")
            hidden_dims = [hidden_dim] * max(num_layers - 1, 0) + [last_hidden_dim]
            layers = [nn.Linear(input_dim, hidden_dims[0]), nn.Tanh()]
            for in_dim, out_dim in zip(hidden_dims[:-1], hidden_dims[1:]):
                layers.extend([nn.Linear(in_dim, out_dim), nn.Tanh()])
            layers.append(output_layer(hidden_dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @staticmethod
    def _mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.mean((a - b) ** 2)

    @property
    def _device_dtype(self) -> tuple[torch.device, torch.dtype]:
        parametro = next(self.parameters())
        return parametro.device, parametro.dtype

    @staticmethod
    def _complex_dtype(dtype: torch.dtype) -> torch.dtype:
        return torch.complex128 if dtype == torch.float64 else torch.complex64

    @staticmethod
    def normalize_minmax(
        values: torch.Tensor,
        norm_min: torch.Tensor | float | None,
        norm_max: torch.Tensor | float | None,
    ) -> torch.Tensor:
        if norm_min is None and norm_max is None:
            return values
        if norm_min is None or norm_max is None:
            raise ValueError("norm_min e norm_max devono essere forniti insieme.")

        minimo = torch.as_tensor(norm_min, device=values.device, dtype=values.dtype)
        massimo = torch.as_tensor(norm_max, device=values.device, dtype=values.dtype)
        return 2.0 * (values - minimo) / torch.clamp(massimo - minimo, min=1e-8) - 1.0

    def physics_loss(
        self,
        collocation_points: torch.Tensor,
        residual_fn,
    ) -> torch.Tensor:
        """Loss della fisica: residual_fn(pred, points) deve restituire il residuo PDE."""
        if not callable(residual_fn):
            raise TypeError("residual_fn deve essere callable.")

        points = collocation_points.detach().clone().requires_grad_(True)
        pred = self(points)
        residual = residual_fn(pred, points)
        if not isinstance(residual, torch.Tensor):
            residual = torch.as_tensor(residual, device=pred.device, dtype=pred.dtype)
        return torch.mean(residual**2)

    def initial_data_loss(
        self,
        x_initial: torch.Tensor,
        y_initial: torch.Tensor,
    ) -> torch.Tensor:
        return self._mse(self(x_initial), y_initial)

    def periodic_boundary_loss(
        self,
        x_left: torch.Tensor,
        x_right: torch.Tensor,
        y_bottom: torch.Tensor,
        y_top: torch.Tensor,
    ) -> torch.Tensor:
        loss_x = self._mse(self(x_left), self(x_right))
        loss_y = self._mse(self(y_bottom), self(y_top))
        return loss_x + loss_y

    def solution_data_loss(
        self,
        x_data: torch.Tensor,
        y_data: torch.Tensor,
    ) -> torch.Tensor:
        return self._mse(self(x_data), y_data)

    def _features_on_cloud(
        self,
        points: torch.Tensor,
        times: torch.Tensor,
    ) -> torch.Tensor:
        device, dtype = self._device_dtype
        points = points.to(device=device, dtype=dtype)
        times = torch.as_tensor(times, device=device, dtype=dtype).reshape(-1)

        if points.ndim != 2:
            raise ValueError("points deve avere shape (K, spatial_dim).")
        if times.numel() < 1:
            raise ValueError("times deve contenere almeno un tempo.")

        n_times = int(times.shape[0])
        n_points = int(points.shape[0])
        points_batch = points.unsqueeze(0).expand(n_times, n_points, points.shape[1])
        times_batch = times.reshape(n_times, 1, 1).expand(n_times, n_points, 1)
        return torch.cat([points_batch, times_batch], dim=2).reshape(n_times * n_points, -1)

    def _predict_cloud_states(
        self,
        points: torch.Tensor,
        times: torch.Tensor,
    ) -> torch.Tensor:
        device, dtype = self._device_dtype
        times = torch.as_tensor(times, device=device, dtype=dtype).reshape(-1)
        features = self._features_on_cloud(points, times)
        pred = self(features)
        if pred.shape[1] != 1:
            raise ValueError("La DMD loss richiede output_dim=1.")
        return pred.reshape(times.shape[0], -1)

    def dmd_transition_from_eigendecomposition(
        self,
        eigenvalues: torch.Tensor,
        eigenvectors: torch.Tensor,
        steps: torch.Tensor | float = 1.0,
        eigenvectors_inv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Costruisce A = Phi diag(lambda^steps) Phi.H come nel notebook piDMD."""
        device, dtype = self._device_dtype
        complex_dtype = self._complex_dtype(dtype)
        lambdas = eigenvalues.to(device=device, dtype=complex_dtype)
        modes = eigenvectors.to(device=device, dtype=complex_dtype)
        steps_t = torch.as_tensor(steps, device=device, dtype=dtype).to(dtype=complex_dtype)

        if eigenvectors_inv is None:
            modes_inv = modes.conj().T
        else:
            modes_inv = eigenvectors_inv.to(device=device, dtype=complex_dtype)

        lambda_steps = torch.exp(torch.log(lambdas) * steps_t)
        return modes @ torch.diag(lambda_steps) @ modes_inv

    def dmd_loss(
        self,
        points: torch.Tensor,
        times: torch.Tensor,
        eigenvalues: torch.Tensor,
        eigenvectors: torch.Tensor,
        *,
        time_delta: torch.Tensor | float = 1.0,
        dmd_steps: torch.Tensor | float = 1.0,
        eigenvectors_inv: torch.Tensor | None = None,
        norm_min: torch.Tensor | float | None = None,
        norm_max: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Loss DMD opzione A: ||A(Phi,lambda) u_PINN(t) - u_PINN(t+dt)||^2.

        La matrice piDMD viene costruita nello spazio normalizzato, quindi
        anche ogni u_theta che entra in questa loss viene portata in [-1, 1].
        """
        if norm_min is None or norm_max is None:
            raise ValueError("La loss DMD richiede norm_min e norm_max per normalizzare u_theta.")

        device, dtype = self._device_dtype
        times_t = torch.as_tensor(times, device=device, dtype=dtype).reshape(-1)
        delta_t = torch.as_tensor(time_delta, device=device, dtype=dtype)

        u_t = self._predict_cloud_states(points, times_t)
        u_next = self._predict_cloud_states(points, times_t + delta_t)
        # A_DMD opera sui dati normalizzati: normalizziamo sempre gli stati
        # prodotti dalla PINN prima di applicare la transizione Koopman.
        u_t = self.normalize_minmax(u_t, norm_min, norm_max)
        u_next = self.normalize_minmax(u_next, norm_min, norm_max)

        transition = self.dmd_transition_from_eigendecomposition(
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
            steps=dmd_steps,
            eigenvectors_inv=eigenvectors_inv,
        )
        pred_next = (u_t.to(dtype=transition.dtype) @ transition.T).real.to(dtype=dtype)
        return self._mse(pred_next, u_next)
