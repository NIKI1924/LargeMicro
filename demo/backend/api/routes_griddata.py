"""Grid data API - serve NC model data and wqpage-format JSON for map layers."""
import os
import json
import gzip
from functools import lru_cache

import numpy as np
from fastapi import APIRouter, Query
from fastapi.responses import Response

router = APIRouter(prefix="/api/grid", tags=["grid"])

NC_DIR = "/mnt/a/xrx/chapter6/nc"
WQPAGE_DATA = "/home/deploy/weatherxrx/wenqiongpage/leaflet-vector-scalar-js-master/public/data"

MODELS = {
    "pangu": {"name": "Pangu-Weather", "dir": "pangu", "prefix": "quzhou_pangu_"},
    "graphcast": {"name": "GraphCast", "dir": "graphcast", "prefix": "quzhou_graphcast_"},
    "fourcastnet": {"name": "FourCastNet v2", "dir": "fourcastnet_v2", "prefix": "quzhou_fourcastnet_v2_"},
}


@router.get("/models")
def list_models():
    """Available weather foundation models."""
    result = []
    for mid, info in MODELS.items():
        d = os.path.join(NC_DIR, info["dir"])
        count = len(os.listdir(d)) if os.path.isdir(d) else 0
        result.append({"id": mid, "name": info["name"], "file_count": count})
    return result


@router.get("/nc/{model_id}")
def get_nc_grid(
    model_id: str,
    file_idx: int = Query(default=0),
    time_step: int = Query(default=0),
    variable: str = Query(default="t2"),
):
    """Get a single time step from NC file as JSON grid for map rendering."""
    if model_id not in MODELS:
        return {"error": f"Unknown model: {model_id}"}

    info = MODELS[model_id]
    nc_dir = os.path.join(NC_DIR, info["dir"])
    if not os.path.isdir(nc_dir):
        return {"error": "NC directory not found"}

    files = sorted(os.listdir(nc_dir))
    if file_idx >= len(files):
        file_idx = 0

    import xarray as xr
    fpath = os.path.join(nc_dir, files[file_idx])
    ds = xr.open_dataset(fpath)

    if variable not in ds.data_vars:
        return {"error": f"Variable {variable} not in dataset. Available: {list(ds.data_vars)}"}

    var_data = ds[variable]
    n_times = var_data.shape[0]
    if time_step >= n_times:
        time_step = 0

    # Get 2D slice (surface level if 4D)
    if len(var_data.dims) == 4:  # time, level, lat, lon
        grid = var_data.isel(time=time_step, level=0).values
    else:  # time, lat, lon
        grid = var_data.isel(time=time_step).values

    # Convert t2 from Kelvin to Celsius
    if variable == "t2":
        grid = grid - 273.15

    lats = ds.latitude.values.tolist()
    lons = ds.longitude.values.tolist()
    time_val = str(ds.time.values[time_step])[:19]

    ds.close()

    return {
        "model": info["name"],
        "model_id": model_id,
        "file": files[file_idx],
        "variable": variable,
        "time": time_val,
        "time_step": time_step,
        "n_times": n_times,
        "lat": lats,
        "lon": lons,
        "grid": np.round(grid, 2).tolist(),
        "min": round(float(np.nanmin(grid)), 2),
        "max": round(float(np.nanmax(grid)), 2),
    }


@router.get("/nc/{model_id}/files")
def list_nc_files(model_id: str):
    """List available NC files for a model."""
    if model_id not in MODELS:
        return {"error": f"Unknown model: {model_id}"}
    info = MODELS[model_id]
    nc_dir = os.path.join(NC_DIR, info["dir"])
    if not os.path.isdir(nc_dir):
        return []
    files = sorted(os.listdir(nc_dir))
    return [{"idx": i, "name": f} for i, f in enumerate(files)]


@router.get("/global/{layer_type}")
def get_global_layer(
    layer_type: str,
    date_folder: str = Query(default=""),
    filename: str = Query(default=""),
):
    """Proxy wqpage global weather data (json.gz files)."""
    if layer_type not in ("temp", "wind", "precipitation", "sq"):
        return {"error": "Invalid layer type"}

    base = os.path.join(WQPAGE_DATA, layer_type)
    if not os.path.isdir(base):
        return {"error": "Data directory not found"}

    # If no specific file requested, list available dates
    if not date_folder:
        folders = sorted(os.listdir(base))
        return {"layer": layer_type, "dates": folders}

    folder_path = os.path.join(base, date_folder)
    if not os.path.isdir(folder_path):
        return {"error": f"Date folder not found: {date_folder}"}

    if not filename:
        files = sorted(os.listdir(folder_path))
        return {"layer": layer_type, "date": date_folder, "files": files}

    # Serve the gzipped JSON file
    fpath = os.path.join(folder_path, filename)
    if not os.path.exists(fpath):
        return {"error": "File not found"}

    with open(fpath, "rb") as f:
        content = f.read()

    # If it's .gz, decompress and return as JSON
    if filename.endswith(".gz"):
        content = gzip.decompress(content)

    return Response(content=content, media_type="application/json")


@router.get("/global/{layer_type}/latest")
def get_latest_global(layer_type: str):
    """Get the latest available global data file path info."""
    if layer_type not in ("temp", "wind", "precipitation", "sq"):
        return {"error": "Invalid layer type"}

    base = os.path.join(WQPAGE_DATA, layer_type)
    if not os.path.isdir(base):
        return {"error": "Data directory not found"}

    folders = sorted(os.listdir(base))
    if not folders:
        return {"error": "No data available"}

    latest_folder = folders[-1]
    folder_path = os.path.join(base, latest_folder)
    files = sorted(os.listdir(folder_path))

    return {
        "layer": layer_type,
        "date": latest_folder,
        "files": files[:5],  # First 5 files
        "total": len(files),
    }
