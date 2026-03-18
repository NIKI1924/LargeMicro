import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
from config import DATA_DIR

NPY_DIR = os.path.join(DATA_DIR, "npy")


class QuZhouDataset(Dataset):
    """曲周气象时序数据集 - npy快速加载版"""

    def __init__(self, npy_path, lookback, horizon):
        self.lookback = lookback
        self.horizon = horizon
        self.data = np.load(npy_path)  # 已标准化，float32
        self.n_samples = max(0, len(self.data) - lookback - horizon + 1)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.lookback]
        y = self.data[idx + self.lookback : idx + self.lookback + self.horizon]
        return torch.from_numpy(x), torch.from_numpy(y)


def get_dataloaders(station, variables, lookback, horizon, batch_size=64):
    """获取数据加载器 - npy版，零开销"""

    train_path = os.path.join(NPY_DIR, f"{station}_train.npy")
    test_path = os.path.join(NPY_DIR, f"{station}_test.npy")

    train_dataset = QuZhouDataset(train_path, lookback, horizon)
    test_dataset = QuZhouDataset(test_path, lookback, horizon)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True
    )

    return train_loader, test_loader
