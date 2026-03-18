# LargeMicro — Field Microclimate Monitoring and Prediction System

田间小气候监测预测系统：基于深度学习的空间降尺度、时序预测与多源融合框架。

## Architecture

```
Chapter 4 (sdnet/)        — SDNet: ERA5 spatial downscaling (0.25° → station)
Chapter 5 (agri_tta/)     — AgriTTA: Time-series forecasting with test-time adaptation
Chapter 6 (fusion/)       — Dual-stream fusion: SDNet + AgriTTA + weather models
Chapter 7 (demo/)         — Web-based monitoring & prediction demo system
```

## Directory Structure

```
LargeMicro/
├── sdnet/                          # Spatial downscaling network
│   ├── model.py                    # SDNet v1 (CNN, Attention, Multi-target)
│   ├── model_v2.py                 # SDNet v2 (CNN, ConvNeXt, Mamba, KAN, UNet)
│   ├── dataset.py                  # PyTorch dataset (53ch ERA5 5×5 patches)
│   ├── prepare_data.py             # ERA5 data preprocessing pipeline
│   ├── train.py / train_all.py     # Training scripts
│   ├── baselines.py                # Nearest / Bilinear / MLP baselines
│   ├── extract_24ch.py             # 53ch → 24ch for weather model compatibility
│   ├── terrain/                    # SRTM DEM download & processing
│   ├── figures/                    # Paper figure generation
│   └── experiments_static/         # Static feature ablation + Swin Transformer
│
├── agri_tta/                       # Time-series prediction with TTA
│   ├── models.py                   # 6 backbone models (iTransformer, PatchTST, ...)
│   ├── config.py                   # Path configuration
│   ├── tta/                        # TTA method implementations
│   │   ├── agri_tta.py             # AgriTTA (proposed method)
│   │   ├── dynatta.py              # DynaTTA baseline
│   │   ├── tafas.py                # TAFAS baseline
│   │   ├── revin.py                # RevIN baseline
│   │   └── base.py / utils.py      # Base class & utilities
│   ├── configs/tta_config.yaml     # Experiment configuration
│   ├── scripts/                    # Experiment runners & figure generation
│   └── templates/                  # Plotting templates for thesis figures
│
├── fusion/                         # Multi-source fusion framework
│   ├── run_approach_a.py           # SDNet + bias correction pipeline
│   ├── run_approach_b.py           # Dual-stream adaptive fusion
│   └── cross_station_experiment.py # Cross-station validation
│
└── demo/                           # Web demo system
    ├── backend/                    # FastAPI backend (Python)
    │   ├── main.py                 # Entry point (port 8080)
    │   ├── config.py               # Station metadata & paths
    │   ├── api/                    # REST API routes
    │   └── services/               # Business logic
    └── frontend/                   # Next.js frontend (React + Leaflet)
        ├── app/                    # Pages (dashboard, forecast, ops, ...)
        ├── components/             # MapView, Navbar, StationMap
        └── lib/                    # API client
```

## Study Area

Quzhou County, Hebei Province, China (36.5°–37.0°N, 114.7°–115.5°E)
- 10 weather stations across farmland
- Crops: wheat-corn rotation, vegetables, fruits
- ERA5 reanalysis at 0.25° resolution
- Observation period: 2021.05 – 2023.08

## Key Results

### SDNet (Chapter 4)
| Model | RMSE (°C) | R² | Params |
|-------|-----------|------|--------|
| Nearest | 1.97 | 0.901 | — |
| Bilinear | 1.90 | 0.908 | — |
| MLP | 1.51 | 0.942 | — |
| SDNet-CNN | 1.50 | 0.943 | 114K |
| SDNet-Mamba | 1.55 | 0.939 | 61K |
| **SDNet-ConvNeXt** | **1.47** | **0.944** | **389K** |

### AgriTTA (Chapter 5)
Test-time adaptation for agricultural time-series with:
- Period-Aware Adaptation Scheduler (PAAS)
- Composite agricultural loss (Huber + frequency + physics)
- Evaluated on 6 backbones × 4 TTA methods × 10 stations

## Requirements

### Python (backend & models)
```
torch>=2.0
numpy
pandas
scikit-learn
matplotlib
seaborn
xarray
fastapi
uvicorn
```

### Frontend
```
node >= 18
next >= 15
react >= 19
leaflet
recharts
```

## Deployment Notes

- All paths in config files are hardcoded to the research server — update before running elsewhere
- Model weights (.pth) and data files (.npy/.npz/.csv/.nc) are not included
- Demo requires both backend (port 8080) and frontend (port 3002) running
