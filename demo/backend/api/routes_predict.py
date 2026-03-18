"""Prediction API routes."""
from fastapi import APIRouter, Query

from config import STATIONS, MODELS, METHODS, VARIABLES
from services.data_service import (
    get_prediction_results,
    load_prediction_npz,
    load_prediction_comparison,
    load_adaptation_dynamics,
    get_all_station_performance_summary,
)

router = APIRouter(prefix="/api/predict", tags=["predict"])


@router.get("/config")
def predict_config():
    """Available prediction configurations."""
    return {
        "models": MODELS,
        "methods": METHODS,
        "variables": [{"idx": i, "name": v} for i, v in enumerate(VARIABLES)],
        "scenarios": ["A"],
        "stations": [
            {"id": sid, "name": info["name_cn"]}
            for sid, info in STATIONS.items()
        ],
    }


@router.get("/results/{station_id}")
def results(
    station_id: str,
    model: str | None = Query(default=None),
    method: str | None = Query(default=None),
):
    """Get prediction performance metrics."""
    if station_id not in STATIONS:
        return {"error": f"Unknown station: {station_id}"}
    return get_prediction_results(station_id, model, method)


@router.get("/results")
def all_results():
    """Get performance summary for all stations."""
    return get_all_station_performance_summary()


@router.get("/timeseries")
def prediction_timeseries(
    station_id: str = Query(...),
    model: str = Query(default="iTransformer"),
    method: str = Query(default="AgriTTA"),
    scenario: str = Query(default="A"),
    sample_idx: int = Query(default=0),
    var_idx: int = Query(default=0),
):
    """Get prediction time series (single method, single sample)."""
    if station_id not in STATIONS:
        return {"error": f"Unknown station: {station_id}"}
    return load_prediction_npz(scenario, model, station_id, method, sample_idx, var_idx)


@router.get("/comparison")
def prediction_comparison(
    station_id: str = Query(...),
    model: str = Query(default="iTransformer"),
    scenario: str = Query(default="A"),
    sample_idx: int = Query(default=0),
    var_idx: int = Query(default=0),
):
    """Compare all methods for one station/model/sample."""
    if station_id not in STATIONS:
        return {"error": f"Unknown station: {station_id}"}
    return load_prediction_comparison(scenario, model, station_id, sample_idx, var_idx)


@router.get("/dynamics")
def adaptation_dynamics(
    station_id: str = Query(...),
    model: str = Query(default="iTransformer"),
    method: str = Query(default="AgriTTA"),
    scenario: str = Query(default="A"),
):
    """Get adaptation dynamics (loss curves, gate values)."""
    if station_id not in STATIONS:
        return {"error": f"Unknown station: {station_id}"}
    data = load_adaptation_dynamics(scenario, model, station_id, method)
    if data is None:
        return {"error": "No dynamics data available for this configuration"}
    return {
        "station": station_id,
        "station_name": STATIONS[station_id]["name_cn"],
        "model": model,
        "method": method,
        **data,
    }
