"""Data loading and caching service."""
import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from config import (
    DATA_DIR, RESULTS_DIR, FIGURE_DATA_DIR, PREDICTIONS_DIR, DYNAMICS_DIR,
    STATIONS, CN_TO_ID, VARIABLES, VARIABLE_NAMES,
)


@lru_cache(maxsize=1)
def load_test_data() -> pd.DataFrame:
    """Load test_data.csv with datetime index."""
    path = os.path.join(DATA_DIR, "test_data.csv")
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["time"] = pd.to_datetime(df["time"])
    df.set_index("time", inplace=True)
    return df


@lru_cache(maxsize=1)
def load_fair_results() -> pd.DataFrame:
    """Load fair_final_results.csv."""
    path = os.path.join(RESULTS_DIR, "fair_final_results.csv")
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df


@lru_cache(maxsize=1)
def load_manifest() -> pd.DataFrame:
    """Load figure_data manifest."""
    path = os.path.join(FIGURE_DATA_DIR, "manifest.csv")
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df


def get_station_columns(station_cn: str) -> list[str]:
    """Get all column names for a station."""
    df = load_test_data()
    prefix = f"{station_cn}_"
    return [c for c in df.columns if c.startswith(prefix)]


def get_station_timeseries(station_id: str, variable: str,
                           start: str | None = None, end: str | None = None,
                           resample: str | None = None) -> dict:
    """Get time series for one station and variable."""
    station_cn = STATIONS[station_id]["name_cn"]
    df = load_test_data()

    col = f"{station_cn}_{variable}"
    if col not in df.columns:
        return {"error": f"Column {col} not found"}

    series = df[col]
    if start:
        series = series[series.index >= start]
    if end:
        series = series[series.index <= end]
    if resample:
        series = series.resample(resample).mean()

    return {
        "timestamps": series.index.strftime("%Y-%m-%d %H:%M").tolist(),
        "values": series.where(pd.notna(series), None).tolist(),
        "variable": variable,
        "variable_name": VARIABLE_NAMES.get(variable, variable),
        "station": station_id,
        "station_name": station_cn,
        "count": len(series),
    }


def get_station_quality(station_id: str) -> dict:
    """Compute data quality metrics for a station."""
    station_cn = STATIONS[station_id]["name_cn"]
    df = load_test_data()
    cols = get_station_columns(station_cn)
    if not cols:
        return {"error": "No data"}

    sub = df[cols]
    total = len(sub)

    quality = {}
    for col in cols:
        var_name = col.replace(f"{station_cn}_", "")
        s = sub[col]
        missing = int(s.isna().sum())
        missing_rate = missing / total
        quality[var_name] = {
            "missing_count": missing,
            "missing_rate": round(missing_rate, 4),
            "min": round(float(s.min()), 2) if not s.isna().all() else None,
            "max": round(float(s.max()), 2) if not s.isna().all() else None,
            "mean": round(float(s.mean()), 2) if not s.isna().all() else None,
            "std": round(float(s.std()), 2) if not s.isna().all() else None,
        }

    # Overall metrics
    overall_missing = sub.isna().sum().sum() / (total * len(cols))
    # Consecutive missing detection (on Ta column)
    ta_col = f"{station_cn}_Ta"
    max_consecutive_missing = 0
    if ta_col in sub.columns:
        is_na = sub[ta_col].isna()
        groups = is_na.ne(is_na.shift()).cumsum()
        if is_na.any():
            max_consecutive_missing = int(is_na.groupby(groups).sum().max())

    return {
        "station_id": station_id,
        "station_name": station_cn,
        "total_records": total,
        "overall_missing_rate": round(overall_missing, 4),
        "max_consecutive_missing": max_consecutive_missing,
        "variables": quality,
    }


def get_prediction_results(station_id: str, model: str | None = None,
                           method: str | None = None) -> list[dict]:
    """Get prediction performance from fair_final_results.csv."""
    df = load_fair_results()
    station_cn = STATIONS[station_id]["name_cn"]

    mask = df["station"] == station_cn
    if model:
        mask &= df["model"] == model
    if method:
        mask &= df["method"] == method

    subset = df[mask]
    results = []
    for _, row in subset.iterrows():
        results.append({
            "scenario": row.get("scenario", "A"),
            "model": row["model"],
            "station": station_id,
            "station_name": station_cn,
            "method": row["method"],
            "mse": round(float(row["MSE"]), 6),
            "r2": round(float(row["R2"]), 4),
            "rmse_real": round(float(row["RMSE_real"]), 4),
        })
    return results


def load_prediction_npz(scenario: str, model: str, station_id: str,
                        method: str, sample_idx: int = 0,
                        var_idx: int = 0) -> dict:
    """Load prediction arrays from npz file.

    Returns a single sample's prediction and ground truth for one variable.
    """
    station_cn = STATIONS[station_id]["name_cn"]
    fname = f"{scenario}_{model}_{station_cn}_{method}.npz"
    fpath = os.path.join(PREDICTIONS_DIR, fname)

    if not os.path.exists(fpath):
        return {"error": f"File not found: {fname}"}

    data = np.load(fpath)
    pred = data["pred"]  # (N, 24, 8)
    true = data["true"]  # (N, 24, 8)

    n_samples = pred.shape[0]
    if sample_idx >= n_samples:
        sample_idx = n_samples - 1

    return {
        "pred": pred[sample_idx, :, var_idx].tolist(),
        "true": true[sample_idx, :, var_idx].tolist(),
        "horizon": list(range(1, pred.shape[1] + 1)),
        "n_samples": n_samples,
        "sample_idx": sample_idx,
        "variable": VARIABLES[var_idx] if var_idx < len(VARIABLES) else f"var_{var_idx}",
    }


def load_prediction_comparison(scenario: str, model: str, station_id: str,
                               sample_idx: int = 0, var_idx: int = 0) -> dict:
    """Load predictions from all methods for comparison."""
    from config import METHODS
    station_cn = STATIONS[station_id]["name_cn"]

    comparison = {}
    true_vals = None

    for method in METHODS:
        fname = f"{scenario}_{model}_{station_cn}_{method}.npz"
        fpath = os.path.join(PREDICTIONS_DIR, fname)
        if not os.path.exists(fpath):
            continue
        data = np.load(fpath)
        pred = data["pred"]
        n = pred.shape[0]
        idx = min(sample_idx, n - 1)
        comparison[method] = pred[idx, :, var_idx].tolist()
        if true_vals is None:
            true_vals = data["true"][idx, :, var_idx].tolist()

    return {
        "true": true_vals,
        "methods": comparison,
        "horizon": list(range(1, 25)),
        "variable": VARIABLES[var_idx] if var_idx < len(VARIABLES) else f"var_{var_idx}",
        "variable_name": VARIABLE_NAMES.get(
            VARIABLES[var_idx] if var_idx < len(VARIABLES) else "", ""),
        "model": model,
        "station": station_id,
        "station_name": station_cn,
        "sample_idx": sample_idx,
    }


def load_adaptation_dynamics(scenario: str, model: str,
                             station_id: str, method: str) -> dict | None:
    """Load adaptation dynamics JSON."""
    station_cn = STATIONS[station_id]["name_cn"]
    fname = f"{scenario}_{model}_{station_cn}_{method}.json"
    fpath = os.path.join(DYNAMICS_DIR, fname)
    if not os.path.exists(fpath):
        return None
    with open(fpath) as f:
        return json.load(f)


def get_all_station_performance_summary() -> list[dict]:
    """Get aggregated performance across all stations for overview."""
    df = load_fair_results()
    summaries = []

    for sid, sinfo in STATIONS.items():
        cn = sinfo["name_cn"]
        # Use all scenarios for this station
        mask = df["station"] == cn
        sub = df[mask]
        if sub.empty:
            continue

        # Find best scenario for this station (smallest Base RMSE = main scenario)
        best_row = sub.loc[sub["RMSE_real"].idxmin()]
        main_scenario = sub.groupby("scenario")["RMSE_real"].mean().idxmin()
        main_sub = sub[sub["scenario"] == main_scenario]

        base_rmse = main_sub.loc[main_sub["method"] == "Base", "RMSE_real"]
        base_rmse = float(base_rmse.mean()) if not base_rmse.empty else None
        agritta_rmse = main_sub.loc[main_sub["method"] == "AgriTTA", "RMSE_real"]
        agritta_rmse = float(agritta_rmse.mean()) if not agritta_rmse.empty else None

        improvement = None
        if base_rmse and agritta_rmse:
            improvement = round((base_rmse - agritta_rmse) / base_rmse * 100, 2)

        # Available scenarios for this station
        scenarios = sorted(sub["scenario"].unique().tolist())

        summaries.append({
            "station_id": sid,
            "station_name": cn,
            "lat": sinfo["lat"],
            "lon": sinfo["lon"],
            "crop": sinfo["crop"],
            "warning": sinfo.get("warning", False),
            "best_method": best_row["method"],
            "best_model": best_row["model"],
            "best_rmse": round(float(best_row["RMSE_real"]), 4),
            "best_r2": round(float(best_row["R2"]), 4),
            "base_rmse_avg": round(base_rmse, 4) if base_rmse else None,
            "agritta_rmse_avg": round(agritta_rmse, 4) if agritta_rmse else None,
            "improvement_pct": improvement,
            "main_scenario": main_scenario,
            "scenarios": scenarios,
        })
    return summaries
