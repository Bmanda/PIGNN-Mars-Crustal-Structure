from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config import Config


@dataclass
class GridData:
    lat: np.ndarray
    lon: np.ndarray
    lat2d: np.ndarray
    lon2d: np.ndarray
    gravity_obs: np.ndarray
    gravity_centered: np.ndarray
    topography_km: np.ndarray
    topography_standardized: np.ndarray
    area_weights: np.ndarray
    train_mask: np.ndarray
    val_mask: np.ndarray
    gravity_mean_mgal: float
    gravity_column: str
    true_moho_depth_km: Optional[np.ndarray] = None


def normalize_longitudes_360(values: np.ndarray) -> np.ndarray:
    out = np.mod(np.asarray(values, dtype=float), 360.0)
    out[np.isclose(out, 360.0)] = 0.0
    return out


def latitude_cell_weights(lat_deg: np.ndarray) -> np.ndarray:
    """Return exact latitude-band area weights for arbitrary cell centres.

    The longitude factor is constant for a regular global grid and therefore
    cancels in normalized area-weighted averages.
    """
    lat = np.asarray(lat_deg, dtype=float)
    if lat.ndim != 1 or lat.size < 3:
        raise ValueError("Latitude must be a 1-D array with at least three rows.")
    if np.any(np.diff(lat) <= 0.0):
        raise ValueError("Latitude values must be strictly increasing.")

    edges = np.empty(lat.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (lat[:-1] + lat[1:])
    edges[0] = max(-90.0, lat[0] - 0.5 * (lat[1] - lat[0]))
    edges[-1] = min(90.0, lat[-1] + 0.5 * (lat[-1] - lat[-2]))
    w = np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1]))
    if np.any(w <= 0.0) or not np.all(np.isfinite(w)):
        raise ValueError("Could not construct finite positive latitude area weights.")
    return w.astype(np.float32)


def area_weighted_mean(values: np.ndarray, area_weights_2d: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    w = np.asarray(area_weights_2d, dtype=float)
    if values.shape != w.shape:
        raise ValueError(f"values/weights shape mismatch: {values.shape} vs {w.shape}")
    good = np.isfinite(values) & np.isfinite(w)
    if not np.any(good):
        raise ValueError("No finite cells available for area-weighted mean.")
    denominator = float(np.sum(w[good]))
    if denominator <= 0.0:
        raise ValueError("Area-weight denominator is not positive.")
    return float(np.sum(values[good] * w[good]) / denominator)


def robust_standardize(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    values = np.asarray(values, dtype=float)
    center = float(np.nanmedian(values))
    q25, q75 = np.nanpercentile(values, [25.0, 75.0])
    scale = float((q75 - q25) / 1.349)
    if not np.isfinite(scale) or scale < 1.0e-8:
        scale = float(np.nanstd(values))
    if not np.isfinite(scale) or scale < 1.0e-8:
        scale = 1.0
    standardized = ((values - center) / scale).astype(np.float32)
    return standardized, center, scale


def _drop_repeated_pole_rows(df: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    """Drop exact Â±90Â° rows when each pole is repeated at all longitudes.

    A regular latitude/longitude grid cannot represent a single unique pole cell
    while retaining a rectangular tensor.  The safest whole-grid treatment is
    therefore to remove the pole latitude row entirely.  The spectral operator
    integrates the remaining latitude bands using exact spherical cell areas.
    """
    out = df.copy()
    for pole in (-90.0, 90.0):
        mask = np.isclose(out["lat"].to_numpy(float), pole)
        if not np.any(mask):
            continue
        block = out.loc[mask]
        repeated = True
        for col in value_columns:
            if col not in block.columns:
                continue
            vals = block[col].to_numpy(float)
            finite = vals[np.isfinite(vals)]
            if finite.size and (np.nanmax(finite) - np.nanmin(finite)) > 1.0e-6:
                repeated = False
                break
        if repeated:
            out = out.loc[~mask].copy()
            print(f"Removed repeated {pole:+.0f}Â° pole row ({len(block)} cells).")
    return out


def _choose_topography_column(df: pd.DataFrame) -> Optional[str]:
    for name in ("topography_km", "elev", "elevation_km", "topo_km", "topography"):
        if name in df.columns:
            return name
    return None


def _make_validation_mask(lon2d: np.ndarray, cfg: Config) -> np.ndarray:
    """Make deterministic held-out longitude blocks to reduce spatial leakage."""
    lon = np.asarray(lon2d, dtype=float)
    width = max(float(cfg.validation_block_deg), 1.0e-6)
    block_index = np.floor(np.mod(lon, 360.0) / width).astype(int)
    unique_blocks = np.unique(block_index)
    n_val = max(1, int(round(cfg.validation_fraction * unique_blocks.size)))

    # Evenly distribute held-out blocks around the planet instead of choosing a
    # single contiguous sector.  This gives a genuinely spatial validation set.
    picks = np.linspace(0, unique_blocks.size, n_val, endpoint=False, dtype=int)
    val_blocks = set(unique_blocks[picks].tolist())
    mask = np.isin(block_index, list(val_blocks))
    return mask


def load_regular_grid(cfg: Config) -> GridData:
    path = Path(cfg.input_csv)
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    df = pd.read_csv(path)
    required = {"lat", "lon"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    gravity_col = next(
        (name for name in ("gravity_mgal", "bouguer_mgal") if name in df.columns),
        None,
    )
    if gravity_col is None:
        raise ValueError("CSV must contain gravity_mgal or bouguer_mgal.")

    topo_col = _choose_topography_column(df)
    if cfg.require_topography and topo_col is None:
        raise ValueError(
            "This revision requires topography. Add a topography_km column "
            "(or one of the supported aliases: elev, elevation_km, topo_km)."
        )

    df = df.copy()
    df["lat"] = pd.to_numeric(df["lat"], errors="raise")
    df["lon"] = pd.to_numeric(df["lon"], errors="raise")
    df[gravity_col] = pd.to_numeric(df[gravity_col], errors="raise")
    if topo_col is not None:
        df[topo_col] = pd.to_numeric(df[topo_col], errors="raise")

    # A common source of apparent geographic displacement is mixing -180..180
    # and 0..360 arrays before reshape.  Normalize first, then pivot explicitly.
    df["lon_internal"] = normalize_longitudes_360(df["lon"].to_numpy(float))

    value_cols = [gravity_col]
    if topo_col is not None:
        value_cols.append(topo_col)
    if "true_moho_depth_km" in df.columns:
        value_cols.append("true_moho_depth_km")

    if cfg.remove_pole_rows:
        df = _drop_repeated_pole_rows(df, value_cols)

    duplicates = df.duplicated(["lat", "lon_internal"], keep=False)
    if duplicates.any():
        sample = df.loc[duplicates, ["lat", "lon", "lon_internal"]].head(10)
        raise ValueError(
            "Duplicate cells remain after longitude normalization. Remove one "
            "copy of the 0/360 seam. Example duplicates:\n"
            + sample.to_string(index=False)
        )

    lat = np.sort(df["lat"].unique().astype(float))
    lon = np.sort(df["lon_internal"].unique().astype(float))
    nlat, nlon = lat.size, lon.size
    if nlat < 5 or nlon < 8:
        raise ValueError(f"Grid is too small for a global spectral inversion: {nlat}x{nlon}")
    if len(df) != nlat * nlon:
        raise ValueError(
            f"CSV is not a complete regular grid after preprocessing: rows={len(df)}, "
            f"expected={nlat*nlon}."
        )

    cyclic_steps = np.concatenate([np.diff(lon), [360.0 - lon[-1] + lon[0]]])
    spacing = float(np.median(cyclic_steps))
    tolerance = max(1.0e-5, 1.0e-4 * abs(spacing))
    if np.max(np.abs(cyclic_steps - spacing)) > tolerance:
        raise ValueError("Longitude grid must be uniformly periodic over 0..360Â°.")

    def pivot(column: str) -> np.ndarray:
        table = df.pivot(index="lat", columns="lon_internal", values=column)
        table = table.reindex(index=lat, columns=lon)
        arr = table.to_numpy(dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Column {column!r} contains missing or non-finite cells.")
        return arr.astype(np.float32)

    gravity = pivot(gravity_col)
    if topo_col is None:
        topography = np.zeros_like(gravity, dtype=np.float32)
    else:
        topography = pivot(topo_col)

    if np.nanmax(topography) - np.nanmin(topography) <= cfg.topography_constant_tolerance_km:
        raise ValueError("Topography is effectively constant; check input units/column selection.")

    # Heuristic unit guard: Mars topography should be tens of km, not thousands.
    if np.nanmax(np.abs(topography)) > 100.0:
        raise ValueError(
            "Topography magnitude exceeds 100 km. The PGNN expects topography in km, "
            "not metres or radius from the planet centre."
        )

    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    lat_w = latitude_cell_weights(lat)
    area_weights = np.broadcast_to(lat_w[:, None], (nlat, nlon)).astype(np.float32).copy()

    gravity_mean = area_weighted_mean(gravity, area_weights)
    gravity_centered = (gravity - gravity_mean).astype(np.float32)
    topo_std, _, _ = robust_standardize(topography)

    val_mask = _make_validation_mask(lon2d, cfg)
    train_mask = np.ones_like(val_mask, dtype=bool) if cfg.fit_all_gravity else ~val_mask
    if cfg.fit_all_gravity:
        print("ALL-DATA FIT: validation-region metrics are in-sample diagnostics, not held-out validation.")
    if not np.any(train_mask) or not np.any(val_mask):
        raise ValueError("Invalid train/validation masks.")

    true_moho = pivot("true_moho_depth_km") if "true_moho_depth_km" in df.columns else None

    print(
        f"Loaded regular Mars grid {nlat} x {nlon} ({nlat*nlon:,} cells); "
        f"gravity column={gravity_col!r}, topography column={topo_col!r}."
    )
    print(
        f"Longitude spacing={spacing:.6g}Â°, latitude range={lat[0]:.3f}..{lat[-1]:.3f}Â°, "
        f"removed gravity mean={gravity_mean:.6f} mGal."
    )

    return GridData(
        lat=lat.astype(np.float32),
        lon=lon.astype(np.float32),
        lat2d=lat2d.astype(np.float32),
        lon2d=lon2d.astype(np.float32),
        gravity_obs=gravity,
        gravity_centered=gravity_centered,
        topography_km=topography,
        topography_standardized=topo_std,
        area_weights=area_weights,
        train_mask=train_mask,
        val_mask=val_mask,
        gravity_mean_mgal=gravity_mean,
        gravity_column=gravity_col,
        true_moho_depth_km=true_moho,
    )
