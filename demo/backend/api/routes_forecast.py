"""Forecast API - prediction products for user-facing view."""
import json
import os
from functools import lru_cache

import numpy as np
from fastapi import APIRouter, Query

from config import (
    STATIONS, PREDICTIONS_DIR, VARIABLES, VARIABLE_NAMES, VARIABLE_UNITS,
    FIGURE_DATA_DIR, DATA_DIR,
)
from services.data_service import load_test_data


@lru_cache(maxsize=1)
def _load_norm_params():
    """Load normalization parameters for denormalization."""
    path = os.path.join(DATA_DIR, "normalization_params.json")
    with open(path) as f:
        return json.load(f)


def _denorm(value: float, variable: str) -> float:
    """Denormalize a prediction value back to real units."""
    params = _load_norm_params()
    if variable in params:
        return value * params[variable]["std"] + params[variable]["mean"]
    return value

router = APIRouter(prefix="/api/forecast", tags=["forecast"])

# Best model config (our system's engine)
BEST_MODEL = "iTransformer"
BEST_METHOD = "AgriTTA"
BEST_SCENARIO = "A"

# Farming advice rules
def _get_farming_advice(ta: float | None, rh: float | None,
                        ws: float | None, rain_sum: float = 0) -> list[dict]:
    """Generate agricultural advice based on weather conditions."""
    advice = []

    if ta is not None:
        if ta <= 0:
            advice.append({
                "level": "danger",
                "title": "霜冻预警",
                "content": f"预计气温降至{ta:.1f}°C，存在霜冻风险。建议采取防寒措施，覆盖作物或启动防霜设备。",
            })
        elif ta <= 3:
            advice.append({
                "level": "warning",
                "title": "低温提醒",
                "content": f"预计气温{ta:.1f}°C，接近霜冻阈值。请关注温度变化，做好防寒准备。",
            })
        elif ta >= 35:
            advice.append({
                "level": "danger",
                "title": "高温预警",
                "content": f"预计气温{ta:.1f}°C，高温可能影响作物生长。建议增加灌溉频次，必要时遮荫。",
            })
        elif ta >= 30:
            advice.append({
                "level": "warning",
                "title": "高温提醒",
                "content": f"预计气温{ta:.1f}°C，注意作物蒸腾需水量增加。",
            })

    if rh is not None:
        if rh >= 90:
            advice.append({
                "level": "warning",
                "title": "高湿度提醒",
                "content": f"湿度{rh:.0f}%，高湿环境易引发病害。建议加强田间通风，注意防治真菌性病害。",
            })
        elif rh <= 30:
            advice.append({
                "level": "warning",
                "title": "干燥提醒",
                "content": f"湿度{rh:.0f}%，空气干燥。注意灌溉补水，防止作物失水。",
            })

    if ws is not None and ws >= 8:
        advice.append({
            "level": "warning",
            "title": "大风提醒",
            "content": f"预计风速{ws:.1f}m/s，注意作物倒伏风险和设施安全。",
        })

    if rain_sum > 20:
        advice.append({
            "level": "warning",
            "title": "降水提醒",
            "content": f"预计降水量{rain_sum:.1f}mm，注意田间排水，防止渍涝。",
        })

    if not advice:
        advice.append({
            "level": "normal",
            "title": "气象条件正常",
            "content": "未来时段气象条件适宜作物生长，可正常开展农事活动。",
        })

    return advice


@router.get("/{station_id}")
def get_forecast(
    station_id: str,
    hours: int = Query(default=24, ge=1, le=336),
    variable: str = Query(default="Ta"),
):
    """Get forecast for a station (using best model output as the forecast product)."""
    if station_id not in STATIONS:
        return {"error": f"Unknown station: {station_id}"}

    sinfo = STATIONS[station_id]
    cn = sinfo["name_cn"]
    var_idx = VARIABLES.index(variable) if variable in VARIABLES else 0

    # Load prediction from best model
    fname = f"{BEST_SCENARIO}_{BEST_MODEL}_{cn}_{BEST_METHOD}.npz"
    fpath = os.path.join(PREDICTIONS_DIR, fname)

    if not os.path.exists(fpath):
        # Try other scenarios
        for sc in ["B", "C"]:
            fname = f"{sc}_{BEST_MODEL}_{cn}_{BEST_METHOD}.npz"
            fpath = os.path.join(PREDICTIONS_DIR, fname)
            if os.path.exists(fpath):
                break

    if not os.path.exists(fpath):
        return {"error": "No forecast data available"}

    data = np.load(fpath)
    pred = data["pred"]  # (N, 24, 8)
    true = data["true"]  # (N, 24, 8)

    step_per_sample = pred.shape[1]  # 24
    # Concatenate consecutive samples to build longer forecast
    n_samples_needed = (hours + step_per_sample - 1) // step_per_sample
    base_idx = pred.shape[0] - 10 - n_samples_needed

    pred_vals = []
    for si in range(n_samples_needed):
        idx = base_idx + si
        if idx < 0:
            idx = 0
        if idx >= pred.shape[0]:
            idx = pred.shape[0] - 1
        chunk = pred[idx, :, var_idx]
        pred_vals.extend([round(_denorm(float(v), variable), 2) for v in chunk])

    pred_vals = pred_vals[:hours]

    # Build forecast timeline
    forecast_data = []
    for h in range(len(pred_vals)):
        forecast_data.append({
            "hour": h + 1,
            "forecast": pred_vals[h],
        })

    # Denormalize Ta/RH/WS for farming advice (from first 24h)
    adv_idx = max(0, base_idx)
    ta_raw = pred[adv_idx, :, 0]
    rh_raw = pred[adv_idx, :, 1]
    ws_raw = pred[adv_idx, :, 2]
    pred_ta = _denorm(float(ta_raw.mean()), "Ta")
    pred_rh = _denorm(float(rh_raw.mean()), "RH")
    pred_ws = _denorm(float(ws_raw.max()), "WS")

    advice = _get_farming_advice(pred_ta, pred_rh, pred_ws)

    var_info = VARIABLE_NAMES.get(variable, variable)
    unit = VARIABLE_UNITS.get(variable, "")

    return {
        "station_id": station_id,
        "station_name": cn,
        "crop": sinfo["crop"],
        "variable": variable,
        "variable_name": var_info,
        "unit": unit,
        "forecast_hours": len(pred_vals),
        "forecast": forecast_data,
        "summary": {
            "mean": round(float(np.mean(pred_vals)), 2),
            "min": round(float(np.min(pred_vals)), 2),
            "max": round(float(np.max(pred_vals)), 2),
        },
        "advice": advice,
        "model_info": {
            "engine": "AgriTTA + SDNet Fusion",
            "update_frequency": "逐时更新",
        },
    }


@router.get("/{station_id}/hourly")
def hourly_forecast(station_id: str):
    """Get multi-variable hourly forecast table."""
    if station_id not in STATIONS:
        return {"error": f"Unknown station: {station_id}"}

    cn = STATIONS[station_id]["name_cn"]

    fname = f"{BEST_SCENARIO}_{BEST_MODEL}_{cn}_{BEST_METHOD}.npz"
    fpath = os.path.join(PREDICTIONS_DIR, fname)

    for sc in [BEST_SCENARIO, "B", "C"]:
        fp = os.path.join(PREDICTIONS_DIR, f"{sc}_{BEST_MODEL}_{cn}_{BEST_METHOD}.npz")
        if os.path.exists(fp):
            fpath = fp
            break

    if not os.path.exists(fpath):
        return {"error": "No forecast data"}

    data = np.load(fpath)
    pred = data["pred"]
    sample_idx = pred.shape[0] - 10

    hourly = []
    for h in range(pred.shape[1]):
        row = {"hour": h + 1}
        for vi, vname in enumerate(VARIABLES):
            if vi < pred.shape[2]:
                row[vname] = round(_denorm(float(pred[sample_idx, h, vi]), vname), 2)
        hourly.append(row)

    return {
        "station_id": station_id,
        "station_name": cn,
        "variables": [{"id": v, "name": VARIABLE_NAMES.get(v, v), "unit": VARIABLE_UNITS.get(v, "")} for v in VARIABLES],
        "hourly": hourly,
    }
