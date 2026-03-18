"""
Baseline methods for comparison:
  1. Nearest: ERA5 nearest grid point t2m
  2. Bilinear: bilinear interpolation from 5x5 patch
  3. MLP: flatten 5x5x53 -> FC layers
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import SDNetDataset


def compute_metrics(preds, targets):
    preds, targets = np.array(preds), np.array(targets)
    mse = np.mean((preds - targets) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(preds - targets))
    ss_res = np.sum((targets - preds) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {'mse': float(mse), 'rmse': float(rmse), 'mae': float(mae), 'r2': float(r2)}


# ============================================================
# Baseline 1: Nearest (use center grid point t2m)
# ============================================================
def baseline_nearest(test_ds):
    """
    Use the center pixel of the 5x5 patch, channel 2 (t2m) as prediction.
    Channel order: u10, v10, t2m, d2m, msl, sp, stl1, swvl1, ssrd, strd, tp
    t2m is channel index 2.
    """
    X = test_ds.X.numpy()  # (N, 53, 5, 5)
    # Center pixel = (2, 2), t2m channel = 2
    preds = X[:, 2, 2, 2]  # (N,) - normalized t2m at center
    targets = test_ds.Y['Ta'].numpy()
    return compute_metrics(preds, targets)


# ============================================================
# Baseline 2: Bilinear interpolation
# ============================================================
def baseline_bilinear(test_ds):
    """
    Simple weighted average of 5x5 t2m values based on distance to center.
    Uses Gaussian-like weights.
    """
    X = test_ds.X.numpy()
    t2m_patch = X[:, 2, :, :]  # (N, 5, 5) - channel 2 = t2m

    # Distance-based weights (center=0, corners=sqrt(8))
    weights = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            d = np.sqrt((i - 2) ** 2 + (j - 2) ** 2)
            weights[i, j] = np.exp(-d ** 2 / 2)  # Gaussian sigma=1
    weights /= weights.sum()

    preds = np.sum(t2m_patch * weights[np.newaxis, :, :], axis=(1, 2))
    targets = test_ds.Y['Ta'].numpy()
    return compute_metrics(preds, targets)


# ============================================================
# Baseline 3: MLP
# ============================================================
class MLPBaseline(nn.Module):
    def __init__(self, input_dim=53 * 5 * 5, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x).squeeze(-1)


def baseline_mlp(train_ds, val_ds, test_ds, device, out_dir):
    """Train a simple MLP baseline."""
    model = MLPBaseline().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False,
                            num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False,
                             num_workers=4, pin_memory=True)

    best_val_loss = float('inf')
    patience_counter = 0
    patience = 10

    print("  Training MLP baseline...")
    for epoch in range(1, 51):
        model.train()
        for batch in train_loader:
            X = batch['X'].to(device)
            y = batch['Y_Ta'].to(device)
            optimizer.zero_grad()
            pred = model(X)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

        # Validate
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                X = batch['X'].to(device)
                pred = model(X)
                val_preds.extend(pred.cpu().numpy())
                val_targets.extend(batch['Y_Ta'].numpy())
        val_metrics = compute_metrics(val_preds, val_targets)
        val_loss = val_metrics['mse']

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(out_dir, 'mlp_best.pth'))
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    Early stop at epoch {epoch}")
                break

        if epoch % 10 == 0:
            print(f"    Epoch {epoch}: val RMSE={val_metrics['rmse']:.4f}")

    # Test
    model.load_state_dict(torch.load(os.path.join(out_dir, 'mlp_best.pth'), weights_only=True))
    model.eval()
    test_preds, test_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            X = batch['X'].to(device)
            pred = model(X)
            test_preds.extend(pred.cpu().numpy())
            test_targets.extend(batch['Y_Ta'].numpy())
    return compute_metrics(test_preds, test_targets)


# ============================================================
# Main
# ============================================================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='../samples')
    parser.add_argument('--out_dir', type=str, default='../results/baselines')
    parser.add_argument('--gpu', type=int, default=1)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 60)
    print("Baseline Evaluation (Ta)")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    train_ds = SDNetDataset(os.path.join(args.data_dir, 'train_samples.npz'), targets=['Ta'])
    val_ds = SDNetDataset(os.path.join(args.data_dir, 'val_samples.npz'), targets=['Ta'])
    test_ds = SDNetDataset(os.path.join(args.data_dir, 'test_samples.npz'), targets=['Ta'])

    results = {}

    # Nearest
    print("\n1. Nearest grid point:")
    m = baseline_nearest(test_ds)
    results['nearest'] = m
    print(f"   RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}, R2={m['r2']:.4f}")

    # Bilinear
    print("\n2. Bilinear interpolation:")
    m = baseline_bilinear(test_ds)
    results['bilinear'] = m
    print(f"   RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}, R2={m['r2']:.4f}")

    # MLP
    print("\n3. MLP baseline:")
    m = baseline_mlp(train_ds, val_ds, test_ds, device, args.out_dir)
    results['mlp'] = m
    print(f"   RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}, R2={m['r2']:.4f}")

    # Save
    with open(os.path.join(args.out_dir, 'baseline_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("Summary (normalized scale):")
    print(f"  {'Method':<15} {'RMSE':>8} {'MAE':>8} {'R2':>8}")
    print(f"  {'-'*39}")
    for name, m in results.items():
        print(f"  {name:<15} {m['rmse']:>8.4f} {m['mae']:>8.4f} {m['r2']:>8.4f}")
    print("=" * 60)
    print(f"Saved to {args.out_dir}/baseline_results.json")


if __name__ == '__main__':
    main()
