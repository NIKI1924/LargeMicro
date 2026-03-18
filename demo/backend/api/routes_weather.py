"""Weather API - current conditions & history for user-facing view."""
import os
from fastapi import APIRouter, Query

from config import STATIONS, VARIABLES, VARIABLE_NAMES, VARIABLE_UNITS
from services.data_service import load_test_data

router = APIRouter(prefix="/api/weather", tags=["weather"])

# Variables shown to users (friendly subset)
USER_VARS = ["Ta", "RH", "WS", "WD", "P", "Rain", "Pvapor", "TC_5", "VWC_5"]
USER_VAR_INFO = {
    "Ta":  {"name": "气温", "unit": "°C", "icon": "thermometer"},
    "RH":  {"name": "相对湿度", "unit": "%", "icon": "droplets"},
    "WS":  {"name": "风速", "unit": "m/s", "icon": "wind"},
    "WD":  {"name": "风向", "unit": "°", "icon": "compass"},
    "P":   {"name": "气压", "unit": "hPa", "icon": "gauge"},
    "Rain": {"name": "降水量", "unit": "mm", "icon": "cloud-rain"},
    "Pvapor": {"name": "水汽压", "unit": "kPa", "icon": "cloud"},
    "TC_5": {"name": "5cm土温", "unit": "°C", "icon": "thermometer"},
    "VWC_5": {"name": "5cm土壤含水量", "unit": "%", "icon": "droplet"},
}


@router.get("/current/{station_id}")
def current_weather(station_id: str):
    """Get latest observations for a station (simulated as real-time)."""
    if station_id not in STATIONS:
        return {"error": f"Unknown station: {station_id}"}

    sinfo = STATIONS[station_id]
    cn = sinfo["name_cn"]
    df = load_test_data()

    # Latest row
    last = df.iloc[-1]
    time_str = str(df.index[-1])

    readings = {}
    for var in USER_VARS:
        col = f"{cn}_{var}"
        if col in df.columns:
            val = last[col]
            readings[var] = {
                "value": round(float(val), 2) if not _isnan(val) else None,
                **USER_VAR_INFO.get(var, {}),
            }

    # 24h trend (last 48 points = 24h at 30min intervals)
    trend_points = min(48, len(df))
    trend_df = df.iloc[-trend_points:]
    ta_col = f"{cn}_Ta"
    trend = []
    if ta_col in trend_df.columns:
        for idx, row in trend_df.iterrows():
            trend.append({
                "time": str(idx)[-8:-3],  # HH:MM
                "ta": round(float(row[ta_col]), 1) if not _isnan(row[ta_col]) else None,
            })

    return {
        "station_id": station_id,
        "station_name": cn,
        "lat": sinfo["lat"],
        "lon": sinfo["lon"],
        "crop": sinfo["crop"],
        "observation_time": time_str,
        "readings": readings,
        "trend_24h": trend,
    }


@router.get("/current")
def all_current():
    """Get latest readings for all stations (dashboard overview)."""
    df = load_test_data()
    last = df.iloc[-1]
    time_str = str(df.index[-1])

    stations_data = []
    for sid, sinfo in STATIONS.items():
        cn = sinfo["name_cn"]
        ta_col = f"{cn}_Ta"
        rh_col = f"{cn}_RH"
        ws_col = f"{cn}_WS"
        p_col = f"{cn}_P"

        stations_data.append({
            "station_id": sid,
            "station_name": cn,
            "lat": sinfo["lat"],
            "lon": sinfo["lon"],
            "crop": sinfo["crop"],
            "ta": round(float(last[ta_col]), 1) if ta_col in df.columns and not _isnan(last[ta_col]) else None,
            "rh": round(float(last[rh_col]), 1) if rh_col in df.columns and not _isnan(last[rh_col]) else None,
            "ws": round(float(last[ws_col]), 1) if ws_col in df.columns and not _isnan(last[ws_col]) else None,
            "p": round(float(last[p_col]), 1) if p_col in df.columns and not _isnan(last[p_col]) else None,
        })

    return {
        "observation_time": time_str,
        "stations": stations_data,
    }


@router.get("/history/{station_id}")
def weather_history(
    station_id: str,
    variable: str = Query(default="Ta"),
    days: int = Query(default=7, ge=1, le=365),
    resample: str = Query(default="H", description="H=hourly, D=daily"),
):
    """Get historical observations for charting."""
    if station_id not in STATIONS:
        return {"error": f"Unknown station: {station_id}"}

    cn = STATIONS[station_id]["name_cn"]
    df = load_test_data()
    col = f"{cn}_{variable}"
    if col not in df.columns:
        return {"error": f"Variable {variable} not found"}

    # Take last N days
    n_points = days * 48  # 30min intervals
    subset = df[col].iloc[-n_points:]

    if resample:
        subset = subset.resample(resample).mean()

    var_info = USER_VAR_INFO.get(variable, {})
    return {
        "station_id": station_id,
        "station_name": cn,
        "variable": variable,
        "variable_name": var_info.get("name", variable),
        "unit": var_info.get("unit", ""),
        "timestamps": [str(t)[:16] for t in subset.index],
        "values": [round(float(v), 2) if not _isnan(v) else None for v in subset.values],
        "stats": {
            "mean": round(float(subset.mean()), 2),
            "min": round(float(subset.min()), 2),
            "max": round(float(subset.max()), 2),
            "std": round(float(subset.std()), 2),
        },
    }


def _isnan(v) -> bool:
    try:
        import math
        return math.isnan(float(v))
    except (ValueError, TypeError):
        return True
