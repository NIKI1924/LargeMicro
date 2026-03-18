"""Adaptive Fusion API routes."""
import json
import os
from functools import lru_cache

import pandas as pd
from fastapi import APIRouter

from config import CHAPTER6_RESULTS_DIR

router = APIRouter(prefix="/api/fusion", tags=["fusion"])


@lru_cache(maxsize=1)
def _load_overall():
    path = os.path.join(CHAPTER6_RESULTS_DIR, "b_overall.csv")
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def _load_stations():
    path = os.path.join(CHAPTER6_RESULTS_DIR, "b_by_station.csv")
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def _load_leadtime():
    path = os.path.join(CHAPTER6_RESULTS_DIR, "b_leadtime_curve.csv")
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def _load_config():
    path = os.path.join(CHAPTER6_RESULTS_DIR, "b_fusion_config.json")
    with open(path) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _load_approach_a():
    path = os.path.join(CHAPTER6_RESULTS_DIR, "overall_comparison.csv")
    return pd.read_csv(path)


@router.get("/overview")
def overview():
    """Adaptive Fusion overall results (Approach B)."""
    df = _load_overall()
    config = _load_config()
    results = []
    for _, row in df.iterrows():
        results.append({
            "config": row["config"],
            "rmse": round(float(row["rmse"]), 4),
            "mae": round(float(row["mae"]), 4),
            "r2": round(float(row["r2"]), 6),
        })
    return {
        "approach": "B (Adaptive Fusion)",
        "crossover_h": config["crossover_h"],
        "sharpness": config["sharpness"],
        "best_fusion_rmse": round(config["best_fusion_rmse"], 4),
        "backbone": config["backbone"],
        "results": results,
    }


@router.get("/approach_a")
def approach_a():
    """Approach A results (simple concatenation)."""
    df = _load_approach_a()
    results = []
    for _, row in df.iterrows():
        results.append({
            "config": row["config"],
            "rmse": round(float(row["rmse"]), 4),
            "r2": round(float(row["r2"]), 6),
        })
    return {"approach": "A (Simple Concatenation)", "results": results}


@router.get("/stations")
def station_results():
    """Per-station fusion improvement."""
    df = _load_stations()
    results = []
    for _, row in df.iterrows():
        results.append({
            "station": row["station"],
            "baseline_rmse": round(float(row["baseline_rmse"]), 4),
            "fusion_rmse": round(float(row["fusion_rmse"]), 4),
            "improvement_pct": round(float(row["improvement_pct"]), 2),
        })
    return results


@router.get("/leadtime")
def leadtime_curve():
    """Performance by forecast lead time with SDNet weights."""
    df = _load_leadtime()
    data = []
    for _, row in df.iterrows():
        point = {"lead_hours": int(row["lead_hours"]), "n": int(row["n"])}
        for col in df.columns:
            if col.endswith("_rmse"):
                point[col.replace("_rmse", "")] = round(float(row[col]), 4)
            elif col == "sdnet_weight":
                point["sdnet_weight"] = round(float(row[col]), 4)
        data.append(point)
    return data


@router.get("/config")
def fusion_config():
    """Fusion hyperparameters."""
    return _load_config()
