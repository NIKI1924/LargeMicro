import os

# 路径配置
BASE_DIR = "/home/deploy/weatherxrx/LargeMicro4090"
DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULT_DIR = os.path.join(BASE_DIR, "results")

# 站点和变量
STATIONS = ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
            '安寨', '白寨', '大河道', '侯村', '依庄']
VARIABLES = ['Ta', 'RH', 'WS', 'P']
TARGET_VAR = 'Ta'

# 实验设置
LOOKBACK = 96          # 回看48小时
HORIZONS = [24, 48, 96, 336]  # 预测12h, 24h, 48h, 7天

# 训练参数
BATCH_SIZE = 512       # 增大batch size，充分利用GPU
EPOCHS = 50
LEARNING_RATE = 1e-3   # 大batch配合稍大lr
EARLY_STOP_PATIENCE = 10

# 模型列表
MODELS = ['iTransformer', 'PatchTST', 'TimesNet', 'DLinear', 'FreTS', 'TimeMixer']

# 可用GPU
AVAILABLE_GPUS = [0, 1]  # 只用GPU 0和1
