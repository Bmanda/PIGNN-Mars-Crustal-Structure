from __future__ import annotations

import math
import numpy as np
import tensorflow as tf

from config import Config
from data_utils import GridData


def sphere_features(
    lat2d_deg: np.ndarray,
    lon2d_deg: np.ndarray,
    max_frequency: int,
    include_raw_sphere: bool = True,
) -> np.ndarray:
    """Periodic spherical coordinate features with no longitude seam.

    Longitude harmonics are tapered by cos(latitude), which prevents an
    artificial longitude dependence at the poles and keeps the representation
    continuous on the sphere.
    """
    lat = np.deg2rad(np.asarray(lat2d_deg, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon2d_deg, dtype=np.float64))
    cos_lat = np.cos(lat)

    features: list[np.ndarray] = []
    if include_raw_sphere:
        features.extend(
            [
                cos_lat * np.cos(lon),
                cos_lat * np.sin(lon),
                np.sin(lat),
            ]
        )

    for k in range(1, int(max_frequency) + 1):
        features.extend(
            [
                np.sin(k * lat),
                np.cos(k * lat),
                cos_lat * np.sin(k * lon),
                cos_lat * np.cos(k * lon),
            ]
        )

    if not features:
        raise ValueError("At least one spherical feature must be enabled.")
    return np.stack(features, axis=-1).astype(np.float32)


def build_network_features(data: GridData, cfg: Config) -> tf.Tensor:
    if cfg.use_fourier_features:
        coordinates = sphere_features(
            data.lat2d,
            data.lon2d,
            cfg.fourier_max_frequency,
            cfg.include_raw_sphere_features,
        )
    else:
        coordinates = sphere_features(
            data.lat2d,
            data.lon2d,
            0,
            True,
        )

    arrays = [coordinates]
    if cfg.use_topography_input:
        arrays.append(data.topography_standardized[..., None])
    features = np.concatenate(arrays, axis=-1)
    print(f"Network input features per cell: {features.shape[-1]}")
    return tf.constant(features.reshape(-1, features.shape[-1]), tf.float32)


class ResidualMLP(tf.keras.Model):
    def __init__(self, width: int, blocks: int, name: str):
        super().__init__(name=name)
        self.input_layer = tf.keras.layers.Dense(width, activation="tanh")
        self.blocks = []
        for index in range(blocks):
            self.blocks.append(
                (
                    tf.keras.layers.Dense(width, activation="tanh", name=f"dense_a_{index}"),
                    tf.keras.layers.Dense(width, name=f"dense_b_{index}"),
                    tf.keras.layers.LayerNormalization(name=f"norm_{index}"),
                )
            )
        self.output_layer = tf.keras.layers.Dense(
            1,
            name="output",
            kernel_initializer="zeros",
            bias_initializer="zeros",
        )

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        h = self.input_layer(x)
        for dense_a, dense_b, norm in self.blocks:
            residual = dense_b(dense_a(h))
            h = tf.nn.tanh(norm(h + residual))
        return self.output_layer(h)


class MarsCrustPGNN(tf.keras.Model):
    """PGNN parameterization for crustal thickness and density anomalies.

    The thickness field is not hard-clipped. Physical bounds are imposed by a
    differentiable penalty in the objective, avoiding zero gradients caused by
    clipping at basin minima or very thick volcanic provinces.
    """

    def __init__(self, cfg: Config):
        super().__init__(name="mars_crust_pgnn")
        self.cfg = cfg
        self.thickness_network = ResidualMLP(
            cfg.hidden_width, cfg.residual_blocks, name="thickness_network"
        )
        self.density_network = (
            ResidualMLP(cfg.hidden_width, cfg.residual_blocks, name="density_network")
            if cfg.use_density_anomaly
            else None
        )

        fraction = (
            (cfg.mean_thickness_prior_km - cfg.mean_thickness_min_km)
            / (cfg.mean_thickness_max_km - cfg.mean_thickness_min_km)
        )
        fraction = float(np.clip(fraction, 1.0e-4, 1.0 - 1.0e-4))
        initial_logit = math.log(fraction / (1.0 - fraction))
        self.mean_thickness_logit = self.add_weight(
            name="mean_thickness_logit",
            shape=(),
            initializer=tf.constant_initializer(initial_logit),
            trainable=True,
        )

    @property
    def mean_thickness_km(self) -> tf.Tensor:
        cfg = self.cfg
        span = cfg.mean_thickness_max_km - cfg.mean_thickness_min_km
        return cfg.mean_thickness_min_km + span * tf.sigmoid(
            self.mean_thickness_logit
        )

    @staticmethod
    def _area_mean(field: tf.Tensor, weights: tf.Tensor) -> tf.Tensor:
        return tf.reduce_sum(field * weights) / tf.maximum(
            tf.reduce_sum(weights), 1.0e-12
        )

    def predict_fields(
        self,
        features: tf.Tensor,
        area_weights: tf.Tensor,
        grid_shape: tuple[int, int],
        training: bool = False,
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        raw_t = tf.reshape(
            self.thickness_network(features, training=training)[:, 0], grid_shape
        )
        perturbation = float(self.cfg.max_thickness_perturbation_km) * tf.tanh(raw_t)
        perturbation -= self._area_mean(perturbation, area_weights)
        thickness_unbounded = self.mean_thickness_km + perturbation

        # Smooth physical bounds: unlike hard clipping, this preserves non-zero
        # gradients while guaranteeing positive, finite crustal thickness.
        lo = tf.constant(float(self.cfg.min_total_thickness_km), tf.float32)
        hi = tf.constant(float(self.cfg.max_total_thickness_km), tf.float32)
        beta = tf.constant(2.0, tf.float32)  # transition sharpness in 1/km
        thickness = (
            lo
            + tf.nn.softplus(beta * (thickness_unbounded - lo)) / beta
            - tf.nn.softplus(beta * (thickness_unbounded - hi)) / beta
        )
        perturbation = thickness - self.mean_thickness_km

        if self.density_network is None:
            density_anomaly = tf.zeros(grid_shape, tf.float32)
        else:
            raw_rho = tf.reshape(
                self.density_network(features, training=training)[:, 0], grid_shape
            )
            # Remove the unidentifiable spatially constant component before the
            # bounded transform. The gravity operator also removes degree zero.
            raw_rho -= self._area_mean(raw_rho, area_weights)
            density_anomaly = float(self.cfg.density_anomaly_max_kg_m3) * tf.tanh(
                raw_rho
            )

        return thickness, perturbation, density_anomaly

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        """Build/serialize both heads while keeping a standard Keras call."""
        thickness_raw = self.thickness_network(inputs, training=training)
        if self.density_network is None:
            return thickness_raw
        density_raw = self.density_network(inputs, training=training)
        return tf.concat([thickness_raw, density_raw], axis=-1)
