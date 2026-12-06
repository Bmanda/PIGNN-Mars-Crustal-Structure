from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Optional, Tuple


@dataclass
class Config:
    """Configuration for constrained Mars crustal-thickness PGNN.

    The defaults are intentionally conservative. They use the seismic constraints
    as likelihood terms rather than training labels, and they partition gravity by
    wavelength so that short-wavelength Bouguer anomalies are not forced entirely
    into Moho relief.
    """

    # ------------------------------------------------------------------
    # Input / output
    # ------------------------------------------------------------------
    input_csv: str = "marsGrav.csv"
    outdir: str = "results"
    output_csv_name: str = "mars_moho_pgnn.csv"

    # ------------------------------------------------------------------
    # Mars geometry and observation radius
    # ------------------------------------------------------------------
    mars_radius_m: float = 3_396_000.0
    observation_height_m: float = 50_000.0

    # ------------------------------------------------------------------
    # Crust / mantle reference properties
    # Broquet et al. (2025) nominal Mars model: rho_c ~2900 kg/m3,
    # rho_m ~3382 kg/m3 -> contrast ~482 kg/m3.
    # ------------------------------------------------------------------
    crust_density_reference_kg_m3: float = 2_900.0
    mantle_density_reference_kg_m3: float = 3_382.0
    density_contrast_kg_m3: float = 482.0

    # The network predicts lateral density anomalies in a crustal shell.
    use_density_anomaly: bool = True
    density_anomaly_max_kg_m3: float = 200.0
    density_anomaly_sigma_kg_m3: float = 100.0

    # ------------------------------------------------------------------
    # Crustal-thickness parameterization
    # ------------------------------------------------------------------
    mean_thickness_prior_km: float = 55.0
    mean_thickness_sigma_km: float = 15.0
    mean_thickness_min_km: float = 20.0
    mean_thickness_max_km: float = 90.0
    max_thickness_perturbation_km: float = 70.0
    min_total_thickness_km: float = 5.0
    max_total_thickness_km: float = 140.0

    # ------------------------------------------------------------------
    # Seismic constraints
    # InSight: preferred deeper interface 39 +/- 8 km.
    # Kim et al. (2023): GCP mean 50 km, IQR 44-58 km.
    # The GCP term is optional because the paper does not uniquely specify one
    # single path in machine-readable coordinates in the main text. Supply a
    # CSV with columns lat,lon to enable it.
    # ------------------------------------------------------------------
    disable_insight: bool = False
    insight_lat_deg: float = 4.5
    insight_lon_deg: float = 135.6
    insight_thickness_km: float = 39
    insight_sigma_km: float = 8.0

    gcp_points_csv: Optional[str] = None
    gcp_lower_km: float = 44.0
    gcp_upper_km: float = 58.0
    gcp_soft_sigma_km: float = 4.0

    # ------------------------------------------------------------------
    # Network
    # ------------------------------------------------------------------
    hidden_width: int = 128
    residual_blocks: int = 4
    use_topography_input: bool = True
    use_fourier_features: bool = True
    fourier_max_frequency: int = 16
    include_raw_sphere_features: bool = True

    # ------------------------------------------------------------------
    # Spectral gravity physics
    # Broquet et al. (2025) discuss a Mars low-pass filter with half-degree
    # ~50 for thickness inversions.  We use a smooth Butterworth-like taper:
    # W_l = 1 / (1 + (l/L_half)^p), so W=0.5 at L_half.
    # High-pass complement is assigned to crustal-density variations.
    # ------------------------------------------------------------------
    spectral_degree_cutoff: int = 90
    moho_filter_half_degree: float = 50.0
    moho_filter_power: float = 8.0
    finite_amplitude_order: int = 4

    # Progressive spectral training: establish long wavelengths first.
    spectral_stage_degrees: Tuple[int, int, int] = (40, 60, 90)
    spectral_stage_fractions: Tuple[float, float, float] = (0.25, 0.25, 0.50)

    # ------------------------------------------------------------------
    # Loss weights
    # ------------------------------------------------------------------
    w_gravity: float = 1.0
    w_seismic: float = 3.0
    w_gcp: float = 1.0
    w_mean_prior: float = 0.25
    w_density_prior: float = 0.10
    w_density_smoothness: float = 0.02
    w_slope: float = 0.005
    w_curvature: float = 0.010
    w_bounds: float = 20.0

    # Dimensionless spherical smoothness scaling.  A 10 km change over a
    # 500 km wavelength is order-one in the regularization terms.
    regularization_length_km: float = 500.0
    regularization_amplitude_km: float = 10.0

    # Robust gravity likelihood.
    gravity_sigma_mgal: float = 8.0
    gravity_huber_delta_sigma: float = 1.5

    # ------------------------------------------------------------------
    # Validation / training
    # ------------------------------------------------------------------
    fit_all_gravity: bool = False
    validation_fraction: float = 0.10
    validation_block_deg: float = 15.0
    epochs: int = 5_000
    learning_rate: float = 3.0e-5
    min_learning_rate: float = 3.0e-7
    print_every: int = 50
    patience: int = 800
    min_delta: float = 5.0e-6
    gradient_clip_norm: float = 1.0

    seed: int = 42
    ensemble: int = 1
    gravity_noise_ensemble: bool = True

    # Input safeguards.
    remove_pole_rows: bool = True
    require_topography: bool = True
    topography_constant_tolerance_km: float = 1.0e-6

    def validate(self) -> None:
        if self.spectral_degree_cutoff < 2:
            raise ValueError("spectral_degree_cutoff must be >= 2")
        if self.moho_filter_half_degree <= 0:
            raise ValueError("moho_filter_half_degree must be positive")
        if self.moho_filter_power <= 0:
            raise ValueError("moho_filter_power must be positive")
        if self.finite_amplitude_order < 1:
            raise ValueError("finite_amplitude_order must be >= 1")
        if self.mean_thickness_min_km >= self.mean_thickness_max_km:
            raise ValueError("Invalid mean-thickness bounds")
        if self.min_total_thickness_km >= self.max_total_thickness_km:
            raise ValueError("Invalid total-thickness bounds")
        if self.density_anomaly_max_kg_m3 <= 0:
            raise ValueError("density_anomaly_max_kg_m3 must be positive")
        if self.regularization_length_km <= 0 or self.regularization_amplitude_km <= 0:
            raise ValueError("Regularization length/amplitude scales must be positive")
        if len(self.spectral_stage_degrees) != len(self.spectral_stage_fractions):
            raise ValueError("spectral stage degree/fraction lengths differ")
        if any(x <= 0 for x in self.spectral_stage_fractions):
            raise ValueError("spectral_stage_fractions must be positive")
        if abs(sum(self.spectral_stage_fractions) - 1.0) > 1.0e-6:
            raise ValueError("spectral_stage_fractions must sum to 1")
        if max(self.spectral_stage_degrees) > self.spectral_degree_cutoff:
            raise ValueError("A spectral stage exceeds spectral_degree_cutoff")
        if self.ensemble < 1:
            raise ValueError("ensemble must be >= 1")

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            json.dump(asdict(self), stream, indent=2)

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        with Path(path).open("r", encoding="utf-8") as stream:
            values = json.load(stream)
        # JSON turns tuples into lists; dataclass accepts them, but normalize.
        for key in ("spectral_stage_degrees", "spectral_stage_fractions"):
            if key in values:
                values[key] = tuple(values[key])
        unknown = set(values).difference(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        cfg = cls(**values)
        cfg.validate()
        return cfg
