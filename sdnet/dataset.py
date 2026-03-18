"""SDNet Dataset: loads npz samples for ERA5 downscaling."""

import numpy as np
import torch
from torch.utils.data import Dataset


class SDNetDataset(Dataset):
    """
    Loads pre-built npz samples.
    X: (N, 5, 5, 53) -> converted to (N, 53, 5, 5) for Conv2D
    Y: target variables
    """

    # Map station names to integer IDs
    STATION_NAMES = [
        '实验站', '王庄', '育苗园', '槐桥', '南里岳',
        '安寨', '白寨', '大河道', '侯村', '依庄',
    ]
    STATION_TO_ID = {name: i for i, name in enumerate(STATION_NAMES)}

    def __init__(self, npz_path, targets=None):
        """
        Args:
            npz_path: path to .npz file
            targets: list of target variable names, e.g. ['Ta'] or ['Ta','RH','WS','P']
        """
        if targets is None:
            targets = ['Ta']

        data = np.load(npz_path, allow_pickle=True)

        # X: (N, 5, 5, 53) -> (N, 53, 5, 5) for PyTorch Conv2D (channels first)
        self.X = torch.from_numpy(data['X'].transpose(0, 3, 1, 2)).float()

        # Targets
        self.targets = targets
        self.Y = {}
        for t in targets:
            y = data[f'Y_{t}'].astype(np.float32)
            # Clip safety
            if t == 'RH':
                # Already clipped in normalized space, but do raw clip if needed
                pass
            elif t == 'WS':
                pass
            self.Y[t] = torch.from_numpy(y).float()

        # Station IDs -> integer
        station_ids = data['station_ids']
        self.station_ids = torch.tensor(
            [self.STATION_TO_ID.get(s, 0) for s in station_ids],
            dtype=torch.long
        )

        self.timestamps = data['timestamps']

        print(f"  Loaded {npz_path}: {len(self)} samples, targets={targets}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        item = {
            'X': self.X[idx],            # (53, 5, 5)
            'station_id': self.station_ids[idx],
        }
        for t in self.targets:
            item[f'Y_{t}'] = self.Y[t][idx]
        return item
