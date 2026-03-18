"""SDNet downscaling API routes."""
import json
import os
from functools import lru_cache

import pandas as pd
from fastapi import APIRouter

from config import SDNET_RESULTS_DIR

router = APIRouter(prefix="/api/sdnet", tags=["sdnet"])


@lru_cache(maxsize=1)
def _load_model_comparison():
    path = os.path.join(SDNET_RESULTS_DIR, "model_comparison.csv")
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def _load_ablation():
    path = os.path.join(SDNET_RESULTS_DIR, "ablation_results.json")
    with open(path) as f:
        return json.load(f)


@router.get("/comparison")
def model_comparison():
    """8 backbone models comparison for SDNet."""
    df = _load_model_comparison()
    results = []
    for _, row in df.iterrows():
        results.append({
            "model": row["model"],
            "rmse_degC": round(float(row["rmse_degC"]), 2),
            "r2": round(float(row["r2"]), 4),
            "mae_norm": round(float(row["mae_norm"]), 4),
            "params": int(row["params"]) if pd.notna(row.get("params")) else None,
        })
    return {
        "best_model": "convnext",
        "best_rmse": 1.47,
        "best_r2": 0.944,
        "models": results,
    }


@router.get("/ablation")
def ablation():
    """SDNet ablation: embed vs no-embed for CNN and ConvNeXt."""
    data = _load_ablation()
    ta_std = data["ta_std"]
    results = []
    for item in data["results"]:
        results.append({
            "model": item["model"],
            "params": item["params"],
            "rmse_norm": round(item["test"]["rmse"], 4),
            "rmse_degC": round(item["test"]["rmse"] * ta_std, 2),
            "r2": round(item["test"]["r2"], 4),
            "per_station": {
                k: {
                    "rmse_degC": round(v["rmse"] * ta_std, 2),
                    "r2": round(v["r2"], 4),
                }
                for k, v in item["per_station"].items()
            },
        })
    return {"ta_std": round(ta_std, 2), "results": results}


@router.get("/overview")
def overview():
    """SDNet key metrics for dashboard."""
    return {
        "name": "SDNet",
        "description": "基于ConvNeXt的空间降尺度网络",
        "best_backbone": "ConvNeXt",
        "rmse": 1.47,
        "r2": 0.944,
        "input_channels": 53,
        "input_channels_24ch": 24,
        "rmse_24ch": 1.63,
        "r2_24ch": 0.932,
        "spatial_resolution": "0.25° → 站点",
        "baselines_compared": 8,
    }
