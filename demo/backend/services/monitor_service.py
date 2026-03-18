"""Monitoring and alerting service."""
from config import STATIONS
from services.data_service import (
    get_station_quality,
    get_all_station_performance_summary,
    load_fair_results,
)

# Alert level thresholds
MISSING_RED = 0.20
MISSING_YELLOW = 0.10
CONSECUTIVE_RED = 5


def get_station_alert_level(quality: dict, performance: dict | None = None) -> str:
    """Determine alert level for a station: red/yellow/green."""
    missing_rate = quality.get("overall_missing_rate", 0)
    consecutive = quality.get("max_consecutive_missing", 0)

    if missing_rate > MISSING_RED or consecutive > CONSECUTIVE_RED:
        return "red"

    # Check if prediction performance is poor (warning station)
    station_id = quality.get("station_id", "")
    if STATIONS.get(station_id, {}).get("warning"):
        return "yellow"

    if missing_rate > MISSING_YELLOW:
        return "yellow"

    return "green"


def get_all_alerts() -> list[dict]:
    """Get alert list for all stations."""
    alerts = []
    summaries = get_all_station_performance_summary()
    summary_map = {s["station_id"]: s for s in summaries}

    for sid in STATIONS:
        quality = get_station_quality(sid)
        perf = summary_map.get(sid)
        level = get_station_alert_level(quality, perf)

        if level != "green":
            alert = {
                "station_id": sid,
                "station_name": STATIONS[sid]["name_cn"],
                "level": level,
                "issues": [],
            }

            if quality["overall_missing_rate"] > MISSING_YELLOW:
                alert["issues"].append(
                    f"数据缺失率 {quality['overall_missing_rate']*100:.1f}%"
                )
            if quality["max_consecutive_missing"] > CONSECUTIVE_RED:
                alert["issues"].append(
                    f"最大连续缺失 {quality['max_consecutive_missing']} 条"
                )
            if STATIONS[sid].get("warning"):
                alert["issues"].append("预测RMSE显著偏高（SDNet降尺度误差大）")
                if perf:
                    alert["issues"].append(
                        f"AgriTTA RMSE: {perf['agritta_rmse_avg']:.2f}°C"
                    )

            alerts.append(alert)
    return alerts


def get_monitor_overview() -> dict:
    """Full monitoring overview."""
    station_statuses = []
    summaries = get_all_station_performance_summary()
    summary_map = {s["station_id"]: s for s in summaries}

    total_red = total_yellow = total_green = 0

    for sid, sinfo in STATIONS.items():
        quality = get_station_quality(sid)
        perf = summary_map.get(sid)
        level = get_station_alert_level(quality, perf)

        if level == "red":
            total_red += 1
        elif level == "yellow":
            total_yellow += 1
        else:
            total_green += 1

        station_statuses.append({
            "station_id": sid,
            "station_name": sinfo["name_cn"],
            "lat": sinfo["lat"],
            "lon": sinfo["lon"],
            "crop": sinfo["crop"],
            "level": level,
            "missing_rate": quality["overall_missing_rate"],
            "total_records": quality["total_records"],
            "best_rmse": perf["best_rmse"] if perf else None,
            "improvement_pct": perf["improvement_pct"] if perf else None,
        })

    return {
        "total_stations": len(STATIONS),
        "red": total_red,
        "yellow": total_yellow,
        "green": total_green,
        "stations": station_statuses,
    }
