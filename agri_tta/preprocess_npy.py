"""
预处理：将CSV按站点拆分为npy文件，加速后续训练加载
输出目录：data/npy/
  - {station}_train.npy  (float32)
  - {station}_test.npy   (float32)
  - meta.json            (列名映射等元信息)
"""

import pandas as pd
import numpy as np
import json
import os
import time

DATA_DIR = "/home/deploy/weatherxrx/LargeMicro4090/data"
NPY_DIR = os.path.join(DATA_DIR, "npy")

STATIONS = ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
            '安寨', '白寨', '大河道', '侯村', '依庄']
VARIABLES = ['Ta', 'RH', 'WS', 'P']

os.makedirs(NPY_DIR, exist_ok=True)

# 加载标准化参数
with open(os.path.join(DATA_DIR, 'normalization_params.json'), 'r', encoding='utf-8') as f:
    norm_params = json.load(f)

for split in ['train', 'test']:
    csv_path = os.path.join(DATA_DIR, f'{split}_data.csv')
    print(f"Reading {split}_data.csv ...")
    t0 = time.time()
    df = pd.read_csv(csv_path)
    print(f"  Read in {time.time()-t0:.1f}s, shape={df.shape}")

    for station in STATIONS:
        cols = [f"{station}_{var}" for var in VARIABLES]
        available = [c for c in cols if c in df.columns]

        if not available:
            print(f"  SKIP {station}: no columns found")
            continue

        data = df[available].values.astype(np.float32)

        # 标准化
        for i, var in enumerate(VARIABLES):
            if var in norm_params:
                mean = norm_params[var]['mean']
                std = norm_params[var]['std']
                if std > 0:
                    data[:, i] = (data[:, i] - mean) / std

        # NaN -> 0
        data = np.nan_to_num(data, nan=0.0)

        out_path = os.path.join(NPY_DIR, f"{station}_{split}.npy")
        np.save(out_path, data)
        print(f"  {station}_{split}.npy -> shape={data.shape}")

# 保存元信息
meta = {
    'stations': STATIONS,
    'variables': VARIABLES,
    'norm_params_applied': True,
    'dtype': 'float32'
}
with open(os.path.join(NPY_DIR, 'meta.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("\nDone! Listing npy files:")
for f in sorted(os.listdir(NPY_DIR)):
    size = os.path.getsize(os.path.join(NPY_DIR, f))
    print(f"  {f}: {size/1024:.1f} KB")
