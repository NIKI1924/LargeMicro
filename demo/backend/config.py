"""Configuration for microclimate demo system."""
import os

BASE_DIR = "/home/deploy/weatherxrx/LargeMicro4090"
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results/8var")
FIGURE_DATA_DIR = os.path.join(RESULTS_DIR, "figure_data")
PREDICTIONS_DIR = os.path.join(FIGURE_DATA_DIR, "predictions")
DYNAMICS_DIR = os.path.join(FIGURE_DATA_DIR, "adaptation_dynamics")

STATIONS = {
    "shiyanshan": {"name": "实验站", "name_cn": "实验站", "lat": 36.8675, "lon": 115.0119, "crop": "玉米-小麦", "elevation": 50},
    "wangzhuang": {"name": "王庄", "name_cn": "王庄", "lat": 36.8633, "lon": 115.0300, "crop": "玉米-小麦", "elevation": 48},
    "yumiaoyuan": {"name": "育苗园", "name_cn": "育苗园", "lat": 36.8089, "lon": 114.9983, "crop": "蔬菜", "elevation": 52},
    "huaiqiao": {"name": "槐桥", "name_cn": "槐桥", "lat": 36.7628, "lon": 115.0000, "crop": "苹果", "elevation": 55},
    "nanliyue": {"name": "南里岳", "name_cn": "南里岳", "lat": 36.7744, "lon": 115.0072, "crop": "—", "elevation": 45},
    "anzhai": {"name": "安寨", "name_cn": "安寨", "lat": 36.6853, "lon": 114.9581, "crop": "葡萄", "elevation": 60},
    "baizhai": {"name": "白寨", "name_cn": "白寨", "lat": 36.7006, "lon": 114.9203, "crop": "—", "elevation": 58, "warning": True},
    "dahedao": {"name": "大河道", "name_cn": "大河道", "lat": 36.6733, "lon": 114.9278, "crop": "玉米-小麦", "elevation": 42},
    "houcun": {"name": "侯村", "name_cn": "侯村", "lat": 36.6492, "lon": 115.1078, "crop": "玉米-小麦", "elevation": 46},
    "yizhuang": {"name": "依庄", "name_cn": "依庄", "lat": 36.6272, "lon": 115.1553, "crop": "棉花", "elevation": 40},
}

# Map Chinese station names to station IDs
CN_TO_ID = {v["name_cn"]: k for k, v in STATIONS.items()}

VARIABLES = ["Ta", "RH", "WS", "P", "Rain", "Pvapor", "TC_5", "VWC_5"]
VARIABLE_NAMES = {
    "Ta": "气温 (°C)", "RH": "相对湿度 (%)", "WS": "风速 (m/s)",
    "P": "气压 (hPa)", "Rain": "降水 (mm)", "Pvapor": "水汽压 (kPa)",
    "TC_5": "5cm土温 (°C)", "VWC_5": "5cm土壤含水量 (%)",
}
VARIABLE_UNITS = {
    "Ta": "°C", "RH": "%", "WS": "m/s", "P": "hPa",
    "Rain": "mm", "Pvapor": "kPa", "TC_5": "°C", "VWC_5": "%",
}

MODELS = ["iTransformer", "PatchTST", "TimeMixer"]
METHODS = ["Base", "RevIN", "TAFAS", "DynaTTA", "AgriTTA"]

# SDNet paths
SDNET_DIR = "/mnt/a/xrx/SDNet"
SDNET_RESULTS_DIR = os.path.join(SDNET_DIR, "results")

# Chapter6 fusion paths
CHAPTER6_DIR = "/mnt/a/xrx/chapter6"
CHAPTER6_RESULTS_DIR = os.path.join(CHAPTER6_DIR, "results")

# Ablation results
ABLATION_FILE = os.path.join(RESULTS_DIR, "ablation_results.csv")

API_PORT = 8080
FRONTEND_PORT = 3002
