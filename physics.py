from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from scipy import special

from config import Config
from data_utils import GridData, latitude_cell_weights


def _complex_from_real(x: tf.Tensor) -> tf.Tensor:
    """Convert a real tensor to complex without TensorFlow's complex->real gradient warning."""
    x = tf.cast(x, tf.float32)
    return tf.complex(x, tf.zeros_like(x))


class SphericalHarmonicTransform:
    """Differentiable approximate spherical-harmonic transform.

    Longitude is handled exactly by FFT on a uniformly periodic grid. Latitude
    is integrated using the actual grid centres and exact spherical cell-area
    weights. The transform is intentionally implemented in TensorFlow so that
    gradients propagate from gravity residuals back to crustal thickness and
    density anomaly networks.
    """

    def __init__(
        self,
        lmax: int,
        lat_deg: np.ndarray,
        lon_deg: np.ndarray,
        lat_weights: np.ndarray,
    ) -> None:
        lat = np.asarray(lat_deg, dtype=np.float64)
        lon = np.asarray(lon_deg, dtype=np.float64)
        weights = np.asarray(lat_weights, dtype=np.float64)
        nlat, nlon = lat.size, lon.size

        if lmax < 2 or lmax >= min(nlat // 2, nlon // 2):
            raise ValueError(f"Invalid lmax={lmax} for grid {nlat}x{nlon}.")
        if weights.shape != (nlat,):
            raise ValueError("lat_weights must have shape (nlat,).")

        lon_mod = np.mod(lon, 360.0)
        cyclic_steps = np.concatenate(
            [np.diff(lon_mod), [360.0 - lon_mod[-1] + lon_mod[0]]]
        )
        spacing = float(np.median(cyclic_steps))
        tolerance = max(1.0e-5, 1.0e-4 * abs(spacing))
        if (
            not np.isfinite(spacing)
            or spacing <= 0.0
            or np.max(np.abs(cyclic_steps - spacing)) > tolerance
        ):
            raise ValueError("Longitude grid is not uniformly periodic.")

        self.lmax = int(lmax)
        self.nlat = int(nlat)
        self.nlon = int(nlon)
        self.lat_deg = lat.astype(np.float32)
        self.lon_deg = lon_mod.astype(np.float32)
        self.weights = tf.constant(weights.astype(np.float32))
        self.weights_2d = self.weights[:, None]

        theta = np.deg2rad(90.0 - lat)
        self.p_by_m: list[tf.Tensor] = []
        print(
            f"Initializing differentiable spherical transform: "
            f"lmax={lmax}, grid={nlat}x{nlon}",
            flush=True,
        )
        for m in range(lmax + 1):
            cols = []
            for ell in range(m, lmax + 1):
                if hasattr(special, "sph_harm_y"):
                    ylm = special.sph_harm_y(ell, m, theta, 0.0)
                else:
                    ylm = special.sph_harm(m, ell, 0.0, theta)
                cols.append(np.real(ylm))
            values = np.stack(cols, axis=1)
            if not np.all(np.isfinite(values)):
                raise FloatingPointError(
                    f"Non-finite spherical harmonics for m={m}; lower lmax."
                )
            self.p_by_m.append(tf.constant(values.astype(np.float32)))

        degree = np.arange(lmax + 1, dtype=np.float32)[:, None]
        order = np.arange(lmax + 1, dtype=np.float32)[None, :]
        self.valid_lm = tf.constant(order <= degree)
        self.degree_grid = tf.constant(
            np.broadcast_to(degree, (lmax + 1, lmax + 1)).copy()
        )
        print("Spherical transform initialized.", flush=True)

    def forward(self, field: tf.Tensor) -> tf.Tensor:
        field = tf.ensure_shape(
            tf.cast(field, tf.float32), (self.nlat, self.nlon)
        )
        fft = tf.signal.fft(_complex_from_real(field)) / tf.complex(
            tf.cast(self.nlon, tf.float32), tf.constant(0.0, tf.float32)
        )
        columns = []
        for m in range(self.lmax + 1):
            f_m = fft[:, m]
            p = _complex_from_real(self.p_by_m[m])
            coeff_m = 2.0 * np.pi * tf.linalg.matvec(
                p,
                f_m * _complex_from_real(self.weights),
                transpose_a=True,
            )
            columns.append(tf.pad(coeff_m, [[m, 0]]))
        coeffs = tf.transpose(tf.stack(columns, axis=0))
        return tf.where(self.valid_lm, coeffs, tf.zeros_like(coeffs))

    def inverse(self, coeffs: tf.Tensor) -> tf.Tensor:
        coeffs = tf.ensure_shape(
            tf.cast(coeffs, tf.complex64),
            (self.lmax + 1, self.lmax + 1),
        )
        spectrum = tf.zeros((self.nlat, self.nlon), tf.complex64)
        for m in range(self.lmax + 1):
            p = _complex_from_real(self.p_by_m[m])
            f_lat = tf.linalg.matvec(p, coeffs[m:, m])
            idx = tf.stack(
                [tf.range(self.nlat), tf.fill([self.nlat], m)], axis=1
            )
            spectrum = tf.tensor_scatter_nd_update(spectrum, idx, f_lat)
            if m > 0:
                idx_negative = tf.stack(
                    [
                        tf.range(self.nlat),
                        tf.fill([self.nlat], self.nlon - m),
                    ],
                    axis=1,
                )
                spectrum = tf.tensor_scatter_nd_update(
                    spectrum, idx_negative, tf.math.conj(f_lat)
                )
        return tf.math.real(tf.signal.ifft(spectrum)) * tf.cast(
            self.nlon, tf.float32
        )


@dataclass
class GravityPrediction:
    total_mgal: tf.Tensor
    moho_mgal: tf.Tensor
    density_mgal: tf.Tensor
    moho_datum_depth_km: tf.Tensor
    moho_relief_down_km: tf.Tensor
    mean_moho_datum_depth_km: tf.Tensor


class MarsSpectralPhysics:
    """Spherical forward physics for PGNN. 

    The predicted neural-network field is *crustal thickness measured from the
    local surface*.  Gravity, however, responds to the radius of the crust-mantle
    interface.  Therefore the Moho depth below the reference datum is

        D_moho = T_crust - h_surface,

    and the positive-downward Moho relief relative to its mean sphere is

        r = D_moho - <D_moho>.

    This explicit geometry is important over high topography such as Tharsis.
    """

    def __init__(self, cfg: Config, data: GridData) -> None:
        self.cfg = cfg
        self.data = data
        nlat, nlon = data.gravity_centered.shape
        requested = int(cfg.spectral_degree_cutoff)
        lmax = min(requested, nlat // 2 - 1, nlon // 2 - 1)
        if lmax < 2:
            raise ValueError(
                f"Grid {nlat}x{nlon} cannot support spectral degree >=2."
            )
        if lmax < requested:
            print(
                f"WARNING: requested lmax={requested} reduced to {lmax} by grid sampling."
            )
        self.lmax = int(lmax)
        self.sht = SphericalHarmonicTransform(
            lmax=self.lmax,
            lat_deg=data.lat,
            lon_deg=data.lon,
            lat_weights=latitude_cell_weights(data.lat),
        )
        self.area_weights = tf.constant(data.area_weights, tf.float32)
        self.topography_km = tf.constant(data.topography_km, tf.float32)

        ell = np.arange(self.lmax + 1, dtype=np.float32)
        half = float(cfg.moho_filter_half_degree)
        power = float(cfg.moho_filter_power)
        low = 1.0 / (1.0 + np.power(ell / half, power))
        low[:2] = 0.0
        high = 1.0 - low
        high[:2] = 0.0
        self.moho_lowpass_degree = tf.constant(low, tf.float32)
        self.density_highpass_degree = tf.constant(high, tf.float32)

        degree = np.arange(self.lmax + 1, dtype=np.float32)
        self.degree_vector = tf.constant(degree, tf.float32)

    def _weighted_mean(self, values: tf.Tensor) -> tf.Tensor:
        w = self.area_weights
        return tf.reduce_sum(values * w) / tf.maximum(tf.reduce_sum(w), 1.0e-12)

    def _remove_spatial_mean(self, values: tf.Tensor) -> tf.Tensor:
        return values - self._weighted_mean(values)

    def degree_mask(self, active_degree: int) -> tf.Tensor:
        active = min(int(active_degree), self.lmax)
        keep = (self.degree_vector >= 2.0) & (
            self.degree_vector <= float(active)
        )
        return tf.cast(keep, tf.float32)

    def bandlimit_field(self, field: tf.Tensor, active_degree: int) -> tf.Tensor:
        coeffs = self.sht.forward(field)
        degree_weight = self.degree_mask(active_degree)
        coeffs *= _complex_from_real(degree_weight[:, None])
        result = self.sht.inverse(coeffs)
        return self._remove_spatial_mean(result)

    def bandlimit_numpy(self, field: np.ndarray, active_degree: int) -> np.ndarray:
        result = self.bandlimit_field(
            tf.constant(np.asarray(field, dtype=np.float32)), active_degree
        )
        return result.numpy().astype(np.float32)

    def _finite_amplitude_degree_factor(
        self,
        n: int,
        r_moho_m: tf.Tensor,
        r_obs_m: tf.Tensor,
    ) -> tf.Tensor:
        ell = np.arange(self.lmax + 1, dtype=np.float64)
        # Expansion of the radial integral for an interface relief h:
        # [(R+h)^(l+3)-R^(l+3)]/(l+3).
        # With relief_power = h^n / R^(n-1), the nth-order coefficient is
        # C(l+2, n-1)/n.  In particular, the linear (n=1) coefficient is 1.
        # The previous implementation used C(l+2,n), which incorrectly
        # multiplied the first-order gravity by (l+2) and inflated the
        # predicted gravity by orders of magnitude at moderate/high degree.
        valid = (ell >= 1.0) & (n <= ell + 3.0)
        coeff = np.zeros_like(ell)
        lv = ell[valid]
        coeff[valid] = np.exp(
            special.gammaln(lv + 3.0)
            - special.gammaln(n + 1.0)
            - special.gammaln(lv - n + 4.0)
        )
        ell_tf = tf.constant(ell.astype(np.float32))
        coeff_tf = tf.constant(coeff.astype(np.float32))
        return (
            tf.pow(r_moho_m / r_obs_m, ell_tf + 2.0)
            * coeff_tf
            * (ell_tf + 1.0)
            / (2.0 * ell_tf + 1.0)
        )

    def _moho_gravity(
        self,
        moho_relief_down_km: tf.Tensor,
        mean_moho_datum_depth_km: tf.Tensor,
        active_degree: int,
    ) -> tf.Tensor:
        """Finite-amplitude gravity of Moho relief, positive down = negative g."""
        relief_m = tf.cast(moho_relief_down_km, tf.float32) * 1000.0
        r_planet = tf.constant(self.cfg.mars_radius_m, tf.float32)
        r_moho = r_planet - tf.cast(mean_moho_datum_depth_km, tf.float32) * 1000.0
        r_obs = r_planet + tf.constant(self.cfg.observation_height_m, tf.float32)
        G = tf.constant(6.67430e-11, tf.float32)
        delta_rho = tf.constant(self.cfg.density_contrast_kg_m3, tf.float32)

        coeffs = tf.zeros((self.lmax + 1, self.lmax + 1), tf.complex64)
        relief_power = relief_m
        nmax = max(1, int(self.cfg.finite_amplitude_order))
        for n in range(1, nmax + 1):
            rho_hn_lm = self.sht.forward(delta_rho * relief_power)
            factor = self._finite_amplitude_degree_factor(n, r_moho, r_obs)
            coeffs -= rho_hn_lm * _complex_from_real(
                (4.0 * np.pi * G * factor)[:, None]
            )
            if n < nmax:
                relief_power = relief_power * (relief_m / r_moho)

        degree_weight = (
            self.moho_lowpass_degree * self.degree_mask(active_degree)
        )
        coeffs *= _complex_from_real(degree_weight[:, None])
        gravity = self.sht.inverse(coeffs) * 1.0e5
        return self._remove_spatial_mean(gravity)

    def _density_shell_gravity(
        self,
        density_anomaly_kg_m3: tf.Tensor,
        mean_thickness_km: tf.Tensor,
        active_degree: int,
    ) -> tf.Tensor:
        """Gravity of lateral density anomalies in a reference crustal shell.

        The anomaly is taken as laterally variable but constant with depth from
        the reference surface sphere to the reference Moho sphere. This is a
        deliberate simplified partition: the short-wavelength signal that a
        thickness-only inversion would otherwise force into the Moho can instead
        be represented by plausible crustal density structure.
        """
        density_anomaly = tf.cast(density_anomaly_kg_m3, tf.float32)
        density_anomaly = self._remove_spatial_mean(density_anomaly)
        rho_lm = self.sht.forward(density_anomaly)

        r_planet = tf.constant(self.cfg.mars_radius_m, tf.float32)
        r_obs = r_planet + tf.constant(self.cfg.observation_height_m, tf.float32)
        r_top = r_planet
        r_bottom = r_planet - tf.cast(mean_thickness_km, tf.float32) * 1000.0
        G = tf.constant(6.67430e-11, tf.float32)

        ell = self.degree_vector
        radial_integral_factor = (
            r_obs
            / (ell + 3.0)
            * (
                tf.pow(r_top / r_obs, ell + 3.0)
                - tf.pow(r_bottom / r_obs, ell + 3.0)
            )
        )
        transfer = (
            4.0
            * np.pi
            * G
            * (ell + 1.0)
            / (2.0 * ell + 1.0)
            * radial_integral_factor
        )
        degree_weight = (
            self.density_highpass_degree * self.degree_mask(active_degree)
        )
        coeffs = rho_lm * _complex_from_real(
            (transfer * degree_weight)[:, None]
        )
        gravity = self.sht.inverse(coeffs) * 1.0e5
        return self._remove_spatial_mean(gravity)

    def predict_gravity(
        self,
        crustal_thickness_km: tf.Tensor,
        density_anomaly_kg_m3: tf.Tensor,
        mean_thickness_km: tf.Tensor,
        active_degree: int,
    ) -> GravityPrediction:
        thickness = tf.cast(crustal_thickness_km, tf.float32)

        # Critical geometry correction: crustal thickness is measured from the
        # local surface, whereas Moho relief for gravity is relative to a datum.
        moho_datum_depth = thickness - self.topography_km
        mean_moho_datum_depth = self._weighted_mean(moho_datum_depth)
        moho_relief_down = moho_datum_depth - mean_moho_datum_depth

        moho = self._moho_gravity(
            moho_relief_down,
            mean_moho_datum_depth,
            active_degree,
        )
        if self.cfg.use_density_anomaly:
            density = self._density_shell_gravity(
                density_anomaly_kg_m3,
                mean_thickness_km,
                active_degree,
            )
        else:
            density = tf.zeros_like(moho)
        total = self._remove_spatial_mean(moho + density)
        return GravityPrediction(
            total_mgal=total,
            moho_mgal=moho,
            density_mgal=density,
            moho_datum_depth_km=moho_datum_depth,
            moho_relief_down_km=moho_relief_down,
            mean_moho_datum_depth_km=mean_moho_datum_depth,
        )


# ---------------------------------------------------------------------------
# Losses / regularization
# ---------------------------------------------------------------------------

def weighted_masked_mean(
    values: tf.Tensor,
    mask: tf.Tensor,
    weights: tf.Tensor,
) -> tf.Tensor:
    values = tf.cast(values, tf.float32)
    mask_f = tf.cast(mask, tf.float32)
    weights = tf.cast(weights, tf.float32)
    w = mask_f * weights
    return tf.reduce_sum(values * w) / tf.maximum(tf.reduce_sum(w), 1.0e-12)


def robust_gravity_loss(
    predicted: tf.Tensor,
    observed: tf.Tensor,
    sigma_mgal: float,
    huber_delta_sigma: float,
    mask: tf.Tensor,
    weights: tf.Tensor,
) -> tf.Tensor:
    residual = (tf.cast(predicted, tf.float32) - tf.cast(observed, tf.float32)) / float(
        sigma_mgal
    )
    a = tf.abs(residual)
    delta = tf.constant(float(huber_delta_sigma), tf.float32)
    huber = tf.where(
        a <= delta,
        0.5 * tf.square(residual),
        delta * (a - 0.5 * delta),
    )
    return weighted_masked_mean(huber, mask, weights)


def gaussian_constraint_loss(predicted: tf.Tensor, target: float, sigma: float) -> tf.Tensor:
    return tf.square((tf.cast(predicted, tf.float32) - float(target)) / float(sigma))


def interval_constraint_loss(
    predicted: tf.Tensor,
    lower: float,
    upper: float,
    soft_sigma: float,
) -> tf.Tensor:
    p = tf.cast(predicted, tf.float32)
    low = tf.nn.relu(float(lower) - p)
    high = tf.nn.relu(p - float(upper))
    return tf.square((low + high) / float(soft_sigma))


def bounds_loss(thickness_km: tf.Tensor, cfg: Config) -> tf.Tensor:
    thickness = tf.cast(thickness_km, tf.float32)
    low = tf.nn.relu(float(cfg.min_total_thickness_km) - thickness)
    high = tf.nn.relu(thickness - float(cfg.max_total_thickness_km))
    return tf.reduce_mean(tf.square(low) + tf.square(high))


def density_prior_loss(density_anomaly_kg_m3: tf.Tensor, cfg: Config) -> tf.Tensor:
    if not cfg.use_density_anomaly:
        return tf.constant(0.0, tf.float32)
    return tf.reduce_mean(
        tf.square(
            tf.cast(density_anomaly_kg_m3, tf.float32)
            / float(cfg.density_anomaly_sigma_kg_m3)
        )
    )


def density_smoothness_loss(
    density_anomaly_kg_m3: tf.Tensor,
    area_weights: tf.Tensor,
    cfg: Config,
) -> tf.Tensor:
    if not cfg.use_density_anomaly:
        return tf.constant(0.0, tf.float32)
    density = tf.cast(density_anomaly_kg_m3, tf.float32)
    scale = float(cfg.density_anomaly_sigma_kg_m3)
    dx = (tf.roll(density, -1, axis=1) - density) / scale
    dy = (density[1:, :] - density[:-1, :]) / scale
    wx = tf.cast(area_weights, tf.float32)
    wy = 0.5 * (wx[1:, :] + wx[:-1, :])
    lx = tf.reduce_sum(tf.square(dx) * wx) / tf.maximum(tf.reduce_sum(wx), 1.0e-12)
    ly = tf.reduce_sum(tf.square(dy) * wy) / tf.maximum(tf.reduce_sum(wy), 1.0e-12)
    return lx + ly


def spherical_slope_loss(
    field_km: tf.Tensor,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    area_weights: tf.Tensor,
    cfg: Config,
) -> tf.Tensor:
    field = tf.cast(field_km, tf.float32)
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float32))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float32))
    dphi = float(np.median(np.diff(lat)))
    cyclic = np.concatenate([np.diff(lon), [2.0 * np.pi - lon[-1] + lon[0]]])
    dlam = float(np.median(cyclic))
    radius_km = float(cfg.mars_radius_m) / 1000.0

    cos_lat = tf.constant(np.maximum(np.cos(lat), 1.0e-3)[:, None], tf.float32)
    dfdlam = (tf.roll(field, -1, axis=1) - tf.roll(field, 1, axis=1)) / (2.0 * dlam)
    grad_lon = dfdlam / (radius_km * cos_lat)

    dfdphi = (field[2:, :] - field[:-2, :]) / (2.0 * dphi)
    grad_lat = dfdphi / radius_km

    L = float(cfg.regularization_length_km)
    A = float(cfg.regularization_amplitude_km)
    wx = tf.cast(area_weights, tf.float32)
    wy = wx[1:-1, :]
    lx = tf.reduce_sum(tf.square((L / A) * grad_lon) * wx) / tf.maximum(
        tf.reduce_sum(wx), 1.0e-12
    )
    ly = tf.reduce_sum(tf.square((L / A) * grad_lat) * wy) / tf.maximum(
        tf.reduce_sum(wy), 1.0e-12
    )
    return lx + ly


def spherical_curvature_loss(
    field_km: tf.Tensor,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    area_weights: tf.Tensor,
    cfg: Config,
) -> tf.Tensor:
    """Dimensionless Laplace-Beltrami curvature penalty on the sphere."""
    field = tf.cast(field_km, tf.float32)
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float32))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float32))
    dphi = float(np.median(np.diff(lat)))
    cyclic = np.concatenate([np.diff(lon), [2.0 * np.pi - lon[-1] + lon[0]]])
    dlam = float(np.median(cyclic))
    radius_km = float(cfg.mars_radius_m) / 1000.0

    lat_c = lat[1:-1]
    cos_c = tf.constant(np.maximum(np.cos(lat_c), 1.0e-3)[:, None], tf.float32)
    cos_up = tf.constant(np.cos(0.5 * (lat[1:-1] + lat[2:]))[:, None], tf.float32)
    cos_dn = tf.constant(np.cos(0.5 * (lat[:-2] + lat[1:-1]))[:, None], tf.float32)

    flux_up = cos_up * (field[2:, :] - field[1:-1, :]) / dphi
    flux_dn = cos_dn * (field[1:-1, :] - field[:-2, :]) / dphi
    lat_term = (flux_up - flux_dn) / (dphi * cos_c)

    lon_second = (
        tf.roll(field[1:-1, :], -1, axis=1)
        - 2.0 * field[1:-1, :]
        + tf.roll(field[1:-1, :], 1, axis=1)
    ) / (dlam * dlam * cos_c * cos_c)

    laplacian = (lat_term + lon_second) / (radius_km * radius_km)
    L = float(cfg.regularization_length_km)
    A = float(cfg.regularization_amplitude_km)
    normalized = laplacian * (L * L / A)

    w = tf.cast(area_weights[1:-1, :], tf.float32)
    return tf.reduce_sum(tf.square(normalized) * w) / tf.maximum(
        tf.reduce_sum(w), 1.0e-12
    )
