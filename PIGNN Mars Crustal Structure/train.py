from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import tensorflow as tf

from config import Config
from data_utils import GridData, area_weighted_mean, load_regular_grid
from network import MarsCrustPGNN, build_network_features
from physics import (
    MarsSpectralPhysics,
    bounds_loss,
    density_prior_loss,
    density_smoothness_loss,
    gaussian_constraint_loss,
    interval_constraint_loss,
    robust_gravity_loss,
    spherical_curvature_loss,
    spherical_slope_loss,
    weighted_masked_mean,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _prepare_bilinear_plan(
    lat_values: np.ndarray,
    lon_values: np.ndarray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Return flat four-corner indices and bilinear weights for many points."""
    lat = np.asarray(lat_values, dtype=float)
    lon = np.asarray(lon_values, dtype=float)
    tlat = np.atleast_1d(np.asarray(target_lat, dtype=float))
    tlon = np.mod(np.atleast_1d(np.asarray(target_lon, dtype=float)), 360.0)
    if tlat.shape != tlon.shape:
        raise ValueError("Target latitude/longitude arrays must have the same shape.")
    if np.any(tlat < lat[0]) or np.any(tlat > lat[-1]):
        raise ValueError("A seismic/path target latitude lies outside the grid.")

    nlon = lon.size
    indices = np.empty((tlat.size, 4), dtype=np.int32)
    weights = np.empty((tlat.size, 4), dtype=np.float32)

    for p, (yy, xx) in enumerate(zip(tlat, tlon)):
        i1 = min(max(int(np.searchsorted(lat, yy, side="right")), 1), lat.size - 1)
        i0 = i1 - 1
        fy = (yy - lat[i0]) / (lat[i1] - lat[i0])

        j1 = int(np.searchsorted(lon, xx, side="right"))
        if j1 == lon.size:
            j0, j1m = lon.size - 1, 0
            lon0, lon1 = lon[j0], lon[0] + 360.0
            tx = xx if xx >= lon0 else xx + 360.0
        elif j1 == 0:
            j0, j1m = lon.size - 1, 0
            lon0, lon1 = lon[j0] - 360.0, lon[0]
            tx = xx
        else:
            j0, j1m = j1 - 1, j1
            lon0, lon1 = lon[j0], lon[j1]
            tx = xx
        fx = (tx - lon0) / (lon1 - lon0)

        indices[p] = [
            i0 * nlon + j0,
            i0 * nlon + j1m,
            i1 * nlon + j0,
            i1 * nlon + j1m,
        ]
        weights[p] = [
            (1.0 - fy) * (1.0 - fx),
            (1.0 - fy) * fx,
            fy * (1.0 - fx),
            fy * fx,
        ]

    return tf.constant(indices, tf.int32), tf.constant(weights, tf.float32)


def _sample_plan(field: tf.Tensor, plan: tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
    indices, weights = plan
    flat = tf.reshape(field, (-1,))
    values = tf.gather(flat, indices)
    return tf.reduce_sum(values * weights, axis=1)


def _great_circle_segment_rad(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1 = np.deg2rad(lat1)
    lon1 = np.deg2rad(lon1)
    lat2 = np.deg2rad(lat2)
    lon2 = np.deg2rad(lon2)
    cosine = (
        np.sin(lat1) * np.sin(lat2)
        + np.cos(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    )
    return np.arccos(np.clip(cosine, -1.0, 1.0))


def load_gcp_plan(
    path: Optional[str],
    data: GridData,
) -> tuple[Optional[tuple[tf.Tensor, tf.Tensor]], Optional[tf.Tensor], Optional[pd.DataFrame]]:
    """Load an optional Kim-et-al.-style great-circle path sampling file.

    The CSV must contain lat and lon. Points are kept in file order. Quadrature
    weights are based on neighboring great-circle segment lengths, so the path
    need not be perfectly uniformly sampled.
    """
    if not path:
        return None, None, None
    gcp_path = Path(path)
    if not gcp_path.exists():
        raise FileNotFoundError(f"GCP points CSV not found: {gcp_path}")
    frame = pd.read_csv(gcp_path)
    if not {"lat", "lon"}.issubset(frame.columns):
        raise ValueError("GCP points CSV must contain columns lat and lon.")
    frame = frame[["lat", "lon"]].copy()
    frame["lat"] = pd.to_numeric(frame["lat"], errors="raise")
    frame["lon"] = pd.to_numeric(frame["lon"], errors="raise")
    if len(frame) < 2:
        raise ValueError("GCP points CSV must contain at least two path points.")

    lat = frame["lat"].to_numpy(float)
    lon = frame["lon"].to_numpy(float)
    plan = _prepare_bilinear_plan(data.lat, data.lon, lat, lon)

    segments = _great_circle_segment_rad(lat[:-1], lon[:-1], lat[1:], lon[1:])
    q = np.empty(len(frame), dtype=np.float64)
    q[0] = 0.5 * segments[0]
    q[-1] = 0.5 * segments[-1]
    if len(frame) > 2:
        q[1:-1] = 0.5 * (segments[:-1] + segments[1:])
    if not np.all(np.isfinite(q)) or float(q.sum()) <= 0.0:
        q[:] = 1.0
    q /= q.sum()
    return plan, tf.constant(q.astype(np.float32)), frame


def _weighted_rmse(
    predicted: tf.Tensor,
    observed: tf.Tensor,
    mask: tf.Tensor,
    weights: tf.Tensor,
) -> tf.Tensor:
    return tf.sqrt(
        weighted_masked_mean(tf.square(predicted - observed), mask, weights)
    )


def _stage_schedule(cfg: Config, lmax_available: int) -> list[tuple[int, int]]:
    raw_counts = [int(round(cfg.epochs * f)) for f in cfg.spectral_stage_fractions]
    raw_counts[-1] += cfg.epochs - sum(raw_counts)
    stages: list[tuple[int, int]] = []
    for degree, count in zip(cfg.spectral_stage_degrees, raw_counts):
        if count <= 0:
            continue
        degree = min(int(degree), int(lmax_available))
        if stages and stages[-1][0] == degree:
            stages[-1] = (degree, stages[-1][1] + count)
        else:
            stages.append((degree, count))
    if not stages:
        stages = [(int(lmax_available), int(cfg.epochs))]
    # Ensure the final stage uses all resolvable degrees.
    if stages[-1][0] != int(lmax_available):
        stages.append((int(lmax_available), max(1, cfg.epochs // 10)))
    return stages


def _copy_model_weights(model: tf.keras.Model) -> list[np.ndarray]:
    return [np.array(variable.numpy(), copy=True) for variable in model.weights]


def _restore_model_weights(model: tf.keras.Model, values: list[np.ndarray]) -> None:
    if len(values) != len(model.weights):
        raise ValueError("Saved weight list does not match model variables.")
    for variable, value in zip(model.weights, values):
        variable.assign(value)


def train_member(
    cfg: Config,
    data: GridData,
    seed: int,
    gravity_target_centered: np.ndarray,
    member_dir: Path,
) -> tuple[MarsCrustPGNN, dict[str, list[float]], dict[str, np.ndarray | float]]:
    set_seed(seed)
    member_dir.mkdir(parents=True, exist_ok=True)

    nlat, nlon = data.gravity_centered.shape
    grid_shape = (nlat, nlon)
    features = build_network_features(data, cfg)
    area_weights_tf = tf.constant(data.area_weights, tf.float32)
    train_mask_tf = tf.constant(data.train_mask)
    val_mask_tf = tf.constant(data.val_mask)

    model = MarsCrustPGNN(cfg)
    # Build both neural heads before tracing any training function.
    _ = model(features[:1], training=False)
    _ = model.predict_fields(features, area_weights_tf, grid_shape, training=False)
    print(f"Model built successfully. Trainable parameters: {model.count_params():,}")

    physics = MarsSpectralPhysics(cfg, data)
    stages = _stage_schedule(cfg, physics.lmax)
    print("Progressive spectral schedule:", " -> ".join(f"lâ‰¤{d} ({n} epochs)" for d, n in stages))

    insight_plan = None
    if not cfg.disable_insight:
        insight_plan = _prepare_bilinear_plan(
            data.lat,
            data.lon,
            np.array([cfg.insight_lat_deg]),
            np.array([cfg.insight_lon_deg]),
        )

    gcp_plan, gcp_q, _ = load_gcp_plan(cfg.gcp_points_csv, data)

    schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=float(cfg.learning_rate),
        decay_steps=max(int(cfg.epochs), 1),
        alpha=float(cfg.min_learning_rate / cfg.learning_rate),
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=schedule)

    history_keys = [
        "epoch",
        "stage_degree",
        "total",
        "validation_objective",
        "gravity_train",
        "gravity_validation",
        "gravity_train_rmse_mgal",
        "gravity_validation_rmse_mgal",
        "insight",
        "gcp",
        "mean_prior",
        "density_prior",
        "density_smoothness",
        "slope",
        "curvature",
        "bounds",
        "mean_thickness_km",
        "insight_thickness_km",
        "gcp_mean_thickness_km",
        "gradient_global_norm",
        "learning_rate",
    ]
    history = {key: [] for key in history_keys}

    best_weights: list[np.ndarray] = []
    best_score = float("inf")
    best_epoch = -1
    wait = 0
    global_epoch = 0

    for stage_index, (active_degree, stage_epochs) in enumerate(stages):
        observed_stage_np = physics.bandlimit_numpy(
            gravity_target_centered, active_degree
        )
        observed_stage = tf.constant(observed_stage_np, tf.float32)
        is_final_stage = stage_index == len(stages) - 1
        print(
            f"\n=== Spectral stage {stage_index + 1}/{len(stages)}: "
            f"degrees 2-{active_degree}, {stage_epochs} epochs ==="
        )

        @tf.function(reduce_retracing=True)
        def step():
            with tf.GradientTape() as tape:
                thickness, _, density_anomaly = model.predict_fields(
                    features, area_weights_tf, grid_shape, training=True
                )
                prediction = physics.predict_gravity(
                    thickness,
                    density_anomaly,
                    model.mean_thickness_km,
                    active_degree,
                )

                lg_train = robust_gravity_loss(
                    prediction.total_mgal,
                    observed_stage,
                    cfg.gravity_sigma_mgal,
                    cfg.gravity_huber_delta_sigma,
                    train_mask_tf,
                    area_weights_tf,
                )
                lg_val = robust_gravity_loss(
                    prediction.total_mgal,
                    observed_stage,
                    cfg.gravity_sigma_mgal,
                    cfg.gravity_huber_delta_sigma,
                    val_mask_tf,
                    area_weights_tf,
                )
                rmse_train = _weighted_rmse(
                    prediction.total_mgal,
                    observed_stage,
                    train_mask_tf,
                    area_weights_tf,
                )
                rmse_val = _weighted_rmse(
                    prediction.total_mgal,
                    observed_stage,
                    val_mask_tf,
                    area_weights_tf,
                )

                if insight_plan is None:
                    insight_value = tf.constant(np.nan, tf.float32)
                    l_insight = tf.constant(0.0, tf.float32)
                else:
                    insight_value = _sample_plan(thickness, insight_plan)[0]
                    l_insight = gaussian_constraint_loss(
                        insight_value,
                        cfg.insight_thickness_km,
                        cfg.insight_sigma_km,
                    )

                if gcp_plan is None:
                    gcp_mean = tf.constant(np.nan, tf.float32)
                    l_gcp = tf.constant(0.0, tf.float32)
                else:
                    gcp_values = _sample_plan(thickness, gcp_plan)
                    gcp_mean = tf.reduce_sum(gcp_values * gcp_q)
                    l_gcp = interval_constraint_loss(
                        gcp_mean,
                        cfg.gcp_lower_km,
                        cfg.gcp_upper_km,
                        cfg.gcp_soft_sigma_km,
                    )

                l_mean = gaussian_constraint_loss(
                    model.mean_thickness_km,
                    cfg.mean_thickness_prior_km,
                    cfg.mean_thickness_sigma_km,
                )
                l_density = density_prior_loss(density_anomaly, cfg)
                l_density_smooth = density_smoothness_loss(
                    density_anomaly, area_weights_tf, cfg
                )
                l_slope = spherical_slope_loss(
                    thickness, data.lat, data.lon, area_weights_tf, cfg
                )
                l_curvature = spherical_curvature_loss(
                    thickness, data.lat, data.lon, area_weights_tf, cfg
                )
                l_bounds = bounds_loss(thickness, cfg)

                non_gravity = (
                    cfg.w_seismic * l_insight
                    + cfg.w_gcp * l_gcp
                    + cfg.w_mean_prior * l_mean
                    + cfg.w_density_prior * l_density
                    + cfg.w_density_smoothness * l_density_smooth
                    + cfg.w_slope * l_slope
                    + cfg.w_curvature * l_curvature
                    + cfg.w_bounds * l_bounds
                )
                total = cfg.w_gravity * lg_train + non_gravity
                validation_objective = cfg.w_gravity * lg_val + non_gravity

            grads = tape.gradient(total, model.trainable_variables)
            valid_pairs = [
                (g, v)
                for g, v in zip(grads, model.trainable_variables)
                if g is not None
            ]
            if not valid_pairs:
                raise RuntimeError("No gradients were produced by the PGNN.")
            grad_values = [g for g, _ in valid_pairs]
            variables = [v for _, v in valid_pairs]
            clipped, global_norm = tf.clip_by_global_norm(
                grad_values, cfg.gradient_clip_norm
            )
            optimizer.apply_gradients(zip(clipped, variables))
            lr = schedule(optimizer.iterations)

            return {
                "total": total,
                "validation_objective": validation_objective,
                "gravity_train": lg_train,
                "gravity_validation": lg_val,
                "gravity_train_rmse_mgal": rmse_train,
                "gravity_validation_rmse_mgal": rmse_val,
                "insight": l_insight,
                "gcp": l_gcp,
                "mean_prior": l_mean,
                "density_prior": l_density,
                "density_smoothness": l_density_smooth,
                "slope": l_slope,
                "curvature": l_curvature,
                "bounds": l_bounds,
                "mean_thickness_km": model.mean_thickness_km,
                "insight_thickness_km": insight_value,
                "gcp_mean_thickness_km": gcp_mean,
                "gradient_global_norm": global_norm,
                "learning_rate": lr,
            }

        for _ in range(stage_epochs):
            global_epoch += 1
            result = step()
            values = {key: float(value.numpy()) for key, value in result.items()}
            bad = {
                key: value
                for key, value in values.items()
                if not np.isfinite(value)
                and key not in ("insight_thickness_km", "gcp_mean_thickness_km")
            }
            if bad:
                raise FloatingPointError(
                    f"Non-finite values at epoch {global_epoch}: {bad}"
                )

            history["epoch"].append(float(global_epoch))
            history["stage_degree"].append(float(active_degree))
            for key in history_keys:
                if key in ("epoch", "stage_degree"):
                    continue
                history[key].append(values[key])

            if is_final_stage:
                score = values["total"] if cfg.fit_all_gravity else values["validation_objective"]
                if score < best_score - cfg.min_delta:
                    best_score = score
                    best_epoch = global_epoch
                    best_weights = _copy_model_weights(model)
                    wait = 0
                else:
                    wait += 1

            if global_epoch == 1 or global_epoch % cfg.print_every == 0:
                print(
                    f"[seed {seed}] epoch {global_epoch}/{sum(n for _, n in stages)} "
                    f"lmax={active_degree} total={values['total']:.5g} "
                    f"gtrain={values['gravity_train_rmse_mgal']:.2f} mGal "
                    f"{'gcheck(in-sample)' if cfg.fit_all_gravity else 'gval'}={values['gravity_validation_rmse_mgal']:.2f} mGal "
                    f"mean={values['mean_thickness_km']:.2f} km "
                    f"InSight={values['insight_thickness_km']:.2f} km "
                    f"GCP={values['gcp_mean_thickness_km']:.2f} km "
                    f"|grad|={values['gradient_global_norm']:.3g}"
                )

            if is_final_stage and wait >= cfg.patience:
                print(
                    f"Early stopping in final spectral stage at epoch {global_epoch}; "
                    f"best epoch={best_epoch}."
                )
                break

        if is_final_stage and wait >= cfg.patience:
            break

    if not best_weights:
        # This only occurs if a zero-length final stage slipped through; retain
        # the trained model rather than discarding a completed run.
        best_weights = _copy_model_weights(model)
        best_epoch = global_epoch
        best_score = float(history["total" if cfg.fit_all_gravity else "validation_objective"][-1])
    _restore_model_weights(model, best_weights)

    pd.DataFrame(history).to_csv(member_dir / "training_history.csv", index=False)
    model.save_weights(str(member_dir / "best_model.weights.h5"))

    prediction = predict_member(cfg, data, model, physics, gcp_plan, gcp_q)
    with (member_dir / "member_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "seed": seed,
                "best_epoch": int(best_epoch),
                ("best_fit_objective" if cfg.fit_all_gravity else "best_validation_objective"): float(best_score),
                "mean_thickness_parameter_km": float(prediction["mean_thickness_km"]),
                "global_area_mean_thickness_km": float(prediction["global_mean_thickness_km"]),
                "insight_predicted_thickness_km": float(prediction["insight_thickness_km"]),
                "gcp_mean_thickness_km": (
                    None
                    if not np.isfinite(prediction["gcp_mean_thickness_km"])
                    else float(prediction["gcp_mean_thickness_km"])
                ),
                "spectral_lmax": int(physics.lmax),
            },
            stream,
            indent=2,
        )

    return model, history, prediction


def predict_member(
    cfg: Config,
    data: GridData,
    model: MarsCrustPGNN,
    physics: MarsSpectralPhysics,
    gcp_plan=None,
    gcp_q=None,
) -> dict[str, np.ndarray | float]:
    grid_shape = data.gravity_centered.shape
    features = build_network_features(data, cfg)
    area_weights_tf = tf.constant(data.area_weights, tf.float32)
    thickness, perturbation, density_anomaly = model.predict_fields(
        features, area_weights_tf, grid_shape, training=False
    )
    gravity = physics.predict_gravity(
        thickness,
        density_anomaly,
        model.mean_thickness_km,
        physics.lmax,
    )
    used_gravity = physics.bandlimit_numpy(data.gravity_centered, physics.lmax)

    insight = np.nan
    if not cfg.disable_insight:
        insight_plan = _prepare_bilinear_plan(
            data.lat,
            data.lon,
            np.array([cfg.insight_lat_deg]),
            np.array([cfg.insight_lon_deg]),
        )
        insight = float(_sample_plan(thickness, insight_plan)[0].numpy())

    gcp_mean = np.nan
    if gcp_plan is not None:
        gcp_values = _sample_plan(thickness, gcp_plan)
        gcp_mean = float(tf.reduce_sum(gcp_values * gcp_q).numpy())

    thickness_np = thickness.numpy().astype(np.float32)
    density_np = density_anomaly.numpy().astype(np.float32)
    total_np = gravity.total_mgal.numpy().astype(np.float32)
    residual_np = used_gravity - total_np

    return {
        "thickness_km": thickness_np,
        "thickness_perturbation_km": perturbation.numpy().astype(np.float32),
        "moho_datum_depth_km": gravity.moho_datum_depth_km.numpy().astype(np.float32),
        "moho_relief_down_km": gravity.moho_relief_down_km.numpy().astype(np.float32),
        "gravity_used_mgal": used_gravity.astype(np.float32),
        "gravity_pred_mgal": total_np,
        "gravity_pred_moho_mgal": gravity.moho_mgal.numpy().astype(np.float32),
        "gravity_pred_density_mgal": gravity.density_mgal.numpy().astype(np.float32),
        "gravity_residual_mgal": residual_np.astype(np.float32),
        "density_anomaly_kg_m3": density_np,
        "density_contrast_kg_m3": (
            cfg.density_contrast_kg_m3 - density_np
        ).astype(np.float32),
        "crust_density_kg_m3": (
            cfg.crust_density_reference_kg_m3 + density_np
        ).astype(np.float32),
        "mean_thickness_km": float(model.mean_thickness_km.numpy()),
        "global_mean_thickness_km": area_weighted_mean(
            thickness_np, data.area_weights
        ),
        "mean_moho_datum_depth_km": float(
            gravity.mean_moho_datum_depth_km.numpy()
        ),
        "insight_thickness_km": float(insight),
        "gcp_mean_thickness_km": float(gcp_mean),
        "gravity_rmse_mgal": float(
            np.sqrt(
                area_weighted_mean(
                    np.square(residual_np).astype(np.float32), data.area_weights
                )
            )
        ),
    }


def _member_target(cfg: Config, data: GridData, seed: int, member: int) -> np.ndarray:
    target = data.gravity_centered.copy().astype(np.float32)
    if cfg.ensemble > 1 and cfg.gravity_noise_ensemble:
        rng = np.random.default_rng(seed + 7919 * (member + 1))
        target += rng.normal(
            0.0, cfg.gravity_sigma_mgal, size=target.shape
        ).astype(np.float32)
        target -= area_weighted_mean(target, data.area_weights)
    return target


def _write_output_csv(
    cfg: Config,
    data: GridData,
    predictions: list[dict[str, np.ndarray | float]],
    output_path: Path,
) -> pd.DataFrame:
    thickness_stack = np.stack([p["thickness_km"] for p in predictions], axis=0)
    thickness_mean = np.mean(thickness_stack, axis=0)
    thickness_std = (
        np.std(thickness_stack, axis=0, ddof=1)
        if len(predictions) > 1
        else np.zeros_like(thickness_mean)
    )

    array_keys = [
        "moho_datum_depth_km",
        "gravity_used_mgal",
        "gravity_pred_mgal",
        "gravity_pred_moho_mgal",
        "gravity_pred_density_mgal",
        "gravity_residual_mgal",
        "density_anomaly_kg_m3",
        "density_contrast_kg_m3",
        "crust_density_kg_m3",
    ]
    averaged = {
        key: np.mean(np.stack([p[key] for p in predictions], axis=0), axis=0)
        for key in array_keys
    }

    frame = pd.DataFrame(
        {
            "lat": data.lat2d.ravel(),
            "lon": data.lon2d.ravel(),
            "gravity_mgal": data.gravity_obs.ravel(),
            "bouguer_mgal": data.gravity_obs.ravel(),
            "gravity_used_mgal": averaged["gravity_used_mgal"].ravel(),
            "topography_km": data.topography_km.ravel(),
            "elev": data.topography_km.ravel(),
            # Compatibility columns used by previous plotting scripts.
            "crustal_thickness_km": thickness_mean.ravel(),
            "moho_final_km": thickness_mean.ravel(),
            "depth_km": thickness_mean.ravel(),
            "crustal_thickness_std_km": thickness_std.ravel(),
            "moho_datum_depth_km": averaged["moho_datum_depth_km"].ravel(),
            "gravity_pred_mgal": averaged["gravity_pred_mgal"].ravel(),
            "gravity_pred_moho_mgal": averaged["gravity_pred_moho_mgal"].ravel(),
            "gravity_pred_density_mgal": averaged["gravity_pred_density_mgal"].ravel(),
            "gravity_residual_mgal": averaged["gravity_residual_mgal"].ravel(),
            "density_anomaly_kg_m3": averaged["density_anomaly_kg_m3"].ravel(),
            "crust_density_kg_m3": averaged["crust_density_kg_m3"].ravel(),
            "density_contrast_kg_m3": averaged["density_contrast_kg_m3"].ravel(),
        }
    )
    if data.true_moho_depth_km is not None:
        frame["true_moho_depth_km"] = data.true_moho_depth_km.ravel()
        frame["moho_error_km"] = (
            thickness_mean - data.true_moho_depth_km
        ).ravel()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Literature-constrained Mars crustal-thickness PGNN with spherical "
            "gravity, InSight likelihood, progressive spectral training, and "
            "short-wavelength crustal-density partitioning."
        )
    )
    parser.add_argument("--config", dest="config_json", default=None)
    parser.add_argument("--input", "--grid", dest="input_csv", default=None)
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lmax", type=int, default=None)
    parser.add_argument("--ensemble", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gcp-points", default=None)
    parser.add_argument("--disable-insight", action="store_true")
    parser.add_argument("--no-density-anomaly", action="store_true")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Accepted for CLI compatibility; ignored because the spectral forward model is global.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config.from_json(args.config_json) if args.config_json else Config()
    if args.input_csv is not None:
        cfg.input_csv = args.input_csv
    if args.outdir is not None:
        cfg.outdir = args.outdir
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.lmax is not None:
        cfg.spectral_degree_cutoff = args.lmax
        # Keep the progressive stages valid for smoke tests such as --lmax 20.
        degrees = [min(int(d), int(args.lmax)) for d in cfg.spectral_stage_degrees]
        degrees[-1] = int(args.lmax)
        cfg.spectral_stage_degrees = tuple(degrees)
    if args.ensemble is not None:
        cfg.ensemble = args.ensemble
    if args.seed is not None:
        cfg.seed = args.seed
    if args.gcp_points is not None:
        cfg.gcp_points_csv = args.gcp_points
    if args.disable_insight:
        cfg.disable_insight = True
    if args.no_density_anomaly:
        cfg.use_density_anomaly = False
    cfg.validate()
    return cfg


def main() -> None:
    args = parse_arguments()
    cfg = build_config(args)
    if args.batch_size is not None:
        print(
            "NOTE: --batch-size is ignored. The differentiable spherical-harmonic "
            "gravity operator is global and trains on the complete grid each epoch."
        )

    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(outdir / "config_used.json")

    data = load_regular_grid(cfg)

    # Validate the optional path once before expensive training.
    _, _, gcp_frame = load_gcp_plan(cfg.gcp_points_csv, data)
    if gcp_frame is None:
        print(
            "S1222a GCP constraint is disabled because no --gcp-points CSV was "
            "provided. The 44-58 km literature interval will be used only as a "
            "post-run benchmark, not invented from unspecified coordinates."
        )
    else:
        print(f"Loaded {len(gcp_frame)} S1222a GCP path points.")

    models: list[MarsCrustPGNN] = []
    histories: list[dict[str, list[float]]] = []
    predictions: list[dict[str, np.ndarray | float]] = []

    for member in range(cfg.ensemble):
        seed = cfg.seed + 1009 * member
        print(f"\n################ Ensemble member {member + 1}/{cfg.ensemble} (seed={seed}) ################")
        target = _member_target(cfg, data, seed, member)
        model, history, prediction = train_member(
            cfg,
            data,
            seed,
            target,
            outdir / f"member_{member:03d}",
        )
        models.append(model)
        histories.append(history)
        predictions.append(prediction)

    output_path = Path(args.output) if args.output else outdir / cfg.output_csv_name
    result_frame = _write_output_csv(cfg, data, predictions, output_path)

    # Preserve the convenient single-file weights workflow for one-member runs.
    if cfg.ensemble == 1:
        weights_path = Path(args.weights) if args.weights else outdir / "mars_moho_pgnn.weights.h5"
        if not str(weights_path).endswith(".weights.h5"):
            weights_path = Path(str(weights_path) + ".weights.h5")
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        models[0].save_weights(str(weights_path))
        print(f"Saved weights: {weights_path}")

    thickness_mean = result_frame["crustal_thickness_km"].to_numpy().reshape(
        data.gravity_centered.shape
    )
    global_mean = area_weighted_mean(thickness_mean, data.area_weights)
    insight_values = [p["insight_thickness_km"] for p in predictions]
    gcp_values = [p["gcp_mean_thickness_km"] for p in predictions]
    gravity_rmse_values = [p["gravity_rmse_mgal"] for p in predictions]

    summary = {
        "ensemble_members": int(cfg.ensemble),
        "fit_all_gravity": bool(cfg.fit_all_gravity),
        "gravity_metric_interpretation": ("All-data fitting error; no held-out validation" if cfg.fit_all_gravity else "Spatial holdout run; global error mixes training and validation regions"),
        "global_area_mean_thickness_km": float(global_mean),
        "minimum_thickness_km": float(np.min(thickness_mean)),
        "maximum_thickness_km": float(np.max(thickness_mean)),
        "insight_mean_thickness_km": (
            None
            if cfg.disable_insight
            else float(np.nanmean(np.asarray(insight_values, dtype=float)))
        ),
        "gcp_mean_thickness_km": (
            None
            if not np.any(np.isfinite(np.asarray(gcp_values, dtype=float)))
            else float(np.nanmean(np.asarray(gcp_values, dtype=float)))
        ),
        "gravity_area_weighted_rmse_mgal": float(
            np.mean(np.asarray(gravity_rmse_values, dtype=float))
        ),
        "kim_global_mean_benchmark_km": [42.0, 56.0],
        "kim_gcp_iqr_benchmark_km": [44.0, 58.0],
        "insight_benchmark_km": {"mean": 39.0, "sigma": 8.0},
        "notes": [
            "Literature maps are validation benchmarks, not training labels.",
            "The GCP constraint is applied only when exact path points are supplied.",
            "Moho gravity uses D_moho = crustal_thickness - topography.",
        ],
    }
    with (outdir / "run_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)

    print(f"\nSaved final CSV: {output_path}")
    print(f"Global area-weighted thickness: {global_mean:.2f} km")
    print(
        f"Thickness range: {summary['minimum_thickness_km']:.2f} to "
        f"{summary['maximum_thickness_km']:.2f} km"
    )
    if summary["insight_mean_thickness_km"] is not None:
        print(
            f"InSight predicted thickness: {summary['insight_mean_thickness_km']:.2f} km "
            "(benchmark 39Â±8 km)"
        )
    if summary["gcp_mean_thickness_km"] is not None:
        print(
            f"S1222a GCP mean thickness: {summary['gcp_mean_thickness_km']:.2f} km "
            "(benchmark IQR 44-58 km)"
        )
    print(
        f"Area-weighted gravity RMSE: {summary['gravity_area_weighted_rmse_mgal']:.2f} mGal"
    )


if __name__ == "__main__":
    main()
