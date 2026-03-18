"""
Ablation study: with vs without station embedding for CNN and ConvNeXt.
Usage: python train_ablation.py --gpu 0 --data_dir ../samples --out_dir ../results
"""

import os, json, time, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import SDNetDataset
from model_v2 import SDNetCNN, SDNetConvNeXt, count_params


class SDNetCNN_NoEmbed(nn.Module):
    """CNN without station embedding."""
    def __init__(self, in_channels=53):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1),
        )

    def forward(self, x, station_id):
        feat = self.cnn(x).flatten(1)
        return self.head(feat).squeeze(-1)


class SDNetConvNeXt_NoEmbed(nn.Module):
    """ConvNeXt without station embedding."""
    def __init__(self, in_channels=53, dims=(64, 128), depths=(2, 2)):
        super().__init__()
        from model_v2 import ConvNeXtBlock
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], 3, padding=1), nn.BatchNorm2d(dims[0]),
        )
        self.stage1 = nn.Sequential(*[ConvNeXtBlock(dims[0]) for _ in range(depths[0])])
        self.trans = nn.Sequential(nn.Conv2d(dims[0], dims[1], 1), nn.BatchNorm2d(dims[1]))
        self.stage2 = nn.Sequential(*[ConvNeXtBlock(dims[1]) for _ in range(depths[1])])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(dims[1], 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1),
        )

    def forward(self, x, station_id):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans(x)
        x = self.stage2(x)
        feat = self.pool(x).flatten(1)
        return self.head(feat).squeeze(-1)


MODELS = {
    'cnn_embed': SDNetCNN,
    'cnn_no_embed': SDNetCNN_NoEmbed,
    'convnext_embed': SDNetConvNeXt,
    'convnext_no_embed': SDNetConvNeXt_NoEmbed,
}


def metrics(p, t):
    p, t = np.array(p), np.array(t)
    mse = float(np.mean((p - t) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(p - t)))
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - np.mean(t)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {'rmse': rmse, 'mae': mae, 'r2': r2}


def train_epoch(model, loader, opt, crit, device):
    model.train()
    total, n = 0, 0
    for b in loader:
        X, sid, y = b['X'].to(device), b['station_id'].to(device), b['Y_Ta'].to(device)
        opt.zero_grad()
        loss = crit(model(X, sid), y)
        loss.backward()
        opt.step()
        total += loss.item(); n += 1
    return total / n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, targets, sids = [], [], []
    for b in loader:
        X, sid, y = b['X'].to(device), b['station_id'].to(device), b['Y_Ta'].to(device)
        pred = model(X, sid)
        preds.extend(pred.cpu().numpy())
        targets.extend(y.cpu().numpy())
        sids.extend(sid.cpu().numpy())
    return np.array(preds), np.array(targets), np.array(sids)


def run_one(name, model_cls, args, train_loader, val_loader, test_loader, device):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")

    model = model_cls().to(device)
    print(f"  Params: {count_params(model):,}")

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, min_lr=1e-6)
    crit = nn.MSELoss()

    best_val, patience_cnt, best_epoch = float('inf'), 0, 0
    exp_dir = os.path.join(args.out_dir, f'ablation_{name}')
    os.makedirs(exp_dir, exist_ok=True)

    t0 = time.time()
    for epoch in range(1, 51):
        train_loss = train_epoch(model, train_loader, opt, crit, device)
        val_preds, val_targets, _ = evaluate(model, val_loader, device)
        val_loss = float(np.mean((val_preds - val_targets) ** 2))
        sched.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            patience_cnt = 0
            torch.save(model.state_dict(), os.path.join(exp_dir, 'best.pth'))
        else:
            patience_cnt += 1

        if epoch <= 3 or epoch % 10 == 0 or patience_cnt >= 10:
            rmse = float(np.sqrt(val_loss))
            marker = ' *' if patience_cnt == 0 else ''
            print(f"  Epoch {epoch:3d} | train={train_loss:.4f} val_rmse={rmse:.4f}{marker}")

        if patience_cnt >= 10:
            print(f"  Early stop at epoch {epoch}")
            break

    train_time = time.time() - t0

    # Test
    model.load_state_dict(torch.load(os.path.join(exp_dir, 'best.pth'), weights_only=True))
    test_preds, test_targets, test_sids = evaluate(model, test_loader, device)
    test_m = metrics(test_preds, test_targets)

    # Per-station
    station_names = SDNetDataset.STATION_NAMES
    per_station = {}
    for sid, sname in enumerate(station_names):
        mask = test_sids == sid
        if mask.sum() > 0:
            per_station[sname] = metrics(test_preds[mask], test_targets[mask])

    print(f"\n  Best epoch: {best_epoch}")
    print(f"  Test: RMSE={test_m['rmse']:.4f}, MAE={test_m['mae']:.4f}, R2={test_m['r2']:.4f}")

    # Print per-station
    print(f"\n  Per-station RMSE:")
    for sname in station_names:
        if sname in per_station:
            m = per_station[sname]
            print(f"    {sname}: RMSE={m['rmse']:.4f}, R2={m['r2']:.4f}")

    result = {
        'model': name, 'params': count_params(model),
        'best_epoch': best_epoch, 'train_time_s': round(train_time, 1),
        'test': test_m, 'per_station': per_station,
    }
    with open(os.path.join(exp_dir, 'result.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--data_dir', type=str, default='../samples')
    p.add_argument('--out_dir', type=str, default='../results')
    args = p.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 50)
    print("Ablation: Station Embedding")
    print("=" * 50)

    train_ds = SDNetDataset(os.path.join(args.data_dir, 'train_samples.npz'), ['Ta'])
    val_ds = SDNetDataset(os.path.join(args.data_dir, 'val_samples.npz'), ['Ta'])
    test_ds = SDNetDataset(os.path.join(args.data_dir, 'test_samples.npz'), ['Ta'])

    kw = dict(batch_size=256, num_workers=4, pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, shuffle=False, **kw)

    # Load target stats
    stats_path = os.path.join(os.path.dirname(args.data_dir), 'normalization', 'target_stats.json')
    with open(stats_path) as f:
        ta_std = json.load(f)['Ta']['std']

    results = []
    for name, cls in MODELS.items():
        r = run_one(name, cls, args, train_loader, val_loader, test_loader, device)
        results.append(r)

    # Summary
    print("\n" + "=" * 70)
    print("ABLATION SUMMARY")
    print("=" * 70)
    print(f"{'Model':<22} {'RMSE':>8} {'RMSE_C':>8} {'MAE':>8} {'R2':>8}")
    print("-" * 70)
    for r in results:
        m = r['test']
        print(f"{r['model']:<22} {m['rmse']:>8.4f} {m['rmse']*ta_std:>8.2f} "
              f"{m['mae']:>8.4f} {m['r2']:>8.4f}")

    # Per-station comparison for CNN
    print("\n" + "=" * 70)
    print("PER-STATION: CNN embed vs no-embed")
    print("=" * 70)
    cnn_e = next(r for r in results if r['model'] == 'cnn_embed')
    cnn_n = next(r for r in results if r['model'] == 'cnn_no_embed')
    print(f"{'Station':<10} {'Embed RMSE':>12} {'NoEmbed RMSE':>14} {'Delta':>8} {'Embed R2':>10} {'NoEmbed R2':>12}")
    for sname in SDNetDataset.STATION_NAMES:
        if sname in cnn_e['per_station'] and sname in cnn_n['per_station']:
            e = cnn_e['per_station'][sname]
            n = cnn_n['per_station'][sname]
            delta = (n['rmse'] - e['rmse']) / n['rmse'] * 100
            print(f"{sname:<10} {e['rmse']:>12.4f} {n['rmse']:>14.4f} {delta:>+7.1f}% {e['r2']:>10.4f} {n['r2']:>12.4f}")

    # Save all
    with open(os.path.join(args.out_dir, 'ablation_results.json'), 'w', encoding='utf-8') as f:
        json.dump({'ta_std': ta_std, 'results': results}, f, ensure_ascii=False, indent=2)

    print(f"\nSaved to {args.out_dir}/ablation_results.json")
    print("Done!")


if __name__ == '__main__':
    main()
