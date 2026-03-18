"""Monitoring API routes."""
from fastapi import APIRouter

from config import STATIONS
from services.monitor_service import get_monitor_overview, get_all_alerts
from services.data_service import get_station_quality

router = APIRouter(prefix="/api/monitor", tags=["monitor"])


@router.get("/overview")
def overview():
    """Station monitoring overview with alert levels."""
    return get_monitor_overview()


@router.get("/alerts")
def alerts():
    """Current alert list."""
    return get_all_alerts()


@router.get("/station/{station_id}")
def station_detail(station_id: str):
    """Detailed monitoring info for one station."""
    if station_id not in STATIONS:
        return {"error": f"Unknown station: {station_id}"}

    quality = get_station_quality(station_id)
    info = STATIONS[station_id]

    return {
        "station": {"id": station_id, **info},
        "quality": quality,
    }
