"""Data API routes."""
from fastapi import APIRouter, Query

from config import STATIONS, VARIABLES, VARIABLE_NAMES, VARIABLE_UNITS, MODELS, METHODS
from services.data_service import get_station_timeseries, get_station_quality

router = APIRouter(prefix="/api/data", tags=["data"])


@router.get("/stations")
def list_stations():
    """List all stations with metadata."""
    result = []
    for sid, info in STATIONS.items():
        result.append({"id": sid, **info})
    return result


@router.get("/variables")
def list_variables():
    """List available variables."""
    return [
        {"id": v, "name": VARIABLE_NAMES.get(v, v), "unit": VARIABLE_UNITS.get(v, "")}
        for v in VARIABLES
    ]


@router.get("/config")
def get_config():
    """Get system configuration."""
    return {
        "models": MODELS,
        "methods": METHODS,
        "variables": VARIABLES,
        "variable_names": VARIABLE_NAMES,
        "variable_units": VARIABLE_UNITS,
        "stations": {sid: info["name_cn"] for sid, info in STATIONS.items()},
    }


@router.get("/history/{station_id}")
def get_history(
    station_id: str,
    variable: str = Query(default="Ta"),
    start: str | None = Query(default=None),
    end: str | None = Query(default=None),
    resample: str | None = Query(default=None, description="e.g. 'D' for daily, 'H' for hourly"),
):
    """Get historical time series for a station."""
    if station_id not in STATIONS:
        return {"error": f"Unknown station: {station_id}"}
    return get_station_timeseries(station_id, variable, start, end, resample)


@router.get("/quality/{station_id}")
def get_quality(station_id: str):
    """Get data quality metrics for a station."""
    if station_id not in STATIONS:
        return {"error": f"Unknown station: {station_id}"}
    return get_station_quality(station_id)


@router.get("/statistics/{station_id}")
def get_statistics(station_id: str):
    """Get statistical summary for a station."""
    quality = get_station_quality(station_id)
    if "error" in quality:
        return quality
    # Extract key 8-var stats
    key_vars = {}
    for v in VARIABLES:
        if v in quality["variables"]:
            key_vars[v] = {
                "name": VARIABLE_NAMES.get(v, v),
                "unit": VARIABLE_UNITS.get(v, ""),
                **quality["variables"][v],
            }
    return {
        "station_id": station_id,
        "station_name": STATIONS[station_id]["name_cn"],
        "total_records": quality["total_records"],
        "overall_missing_rate": quality["overall_missing_rate"],
        "key_variables": key_vars,
    }
