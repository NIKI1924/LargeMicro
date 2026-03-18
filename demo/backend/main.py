"""FastAPI main entry point for microclimate demo system."""
import sys
import os

# Add backend dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes_data import router as data_router
from api.routes_monitor import router as monitor_router
from api.routes_predict import router as predict_router
from api.routes_sdnet import router as sdnet_router
from api.routes_fusion import router as fusion_router
from api.routes_weather import router as weather_router
from api.routes_forecast import router as forecast_router
from api.routes_griddata import router as grid_router
from api.routes_proxy import router as proxy_router

app = FastAPI(
    title="田间小气候监测预测系统",
    description="Field Microclimate Monitoring & Prediction System Demo",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(data_router)
app.include_router(monitor_router)
app.include_router(predict_router)
app.include_router(sdnet_router)
app.include_router(fusion_router)
app.include_router(weather_router)
app.include_router(forecast_router)
app.include_router(grid_router)
app.include_router(proxy_router)


@app.get("/health")
def health():
    return {"status": "ok", "service": "microclimate-demo"}


@app.get("/")
def root():
    return {
        "name": "田间小气候监测预测系统",
        "version": "1.0.0",
        "endpoints": {
            "docs": "/docs",
            "data": "/api/data/stations",
            "monitor": "/api/monitor/overview",
            "predict": "/api/predict/config",
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
