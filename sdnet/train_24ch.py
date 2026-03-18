"""Train SDNet-ConvNeXt with 24 shared channels (weather model compatible).

Usage: python train_24ch.py --gpu 0 --data_dir ../samples_24ch --out_dir ../results_24ch
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import SDNetDataset
from model_v2 import SDNetConvNeXt, count_params


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--data_dir', type=str, default='../samples_24ch')
    p.add_argument('--out_dir', type=str, default='../results_24ch')
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--in_channels', type=int, default=24)
    return p.parse_args()


def metrics(preds, targets):
    p, t = np.array(preds), np.array(targets)
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    mae = float(np.mean(np.abs(p - t)))
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - np.mean(t)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {'rmse': rmse, 'mae': mae, 'r2': r2}


def train_epoch(model, loader, opt, crit, device):
    model.train()
    total, n = 0, 0
    for batch in loader:
        X = batch['X'].to(device)
        sid = batch['station_id'].to(device)
        y = batch['Y_Ta'].to(device)
        opt.zero_grad()
        loss = crit(model(X, sid), y)
        loss.backward()
        opt.step()
        total += loss.item()
        n += 1
    return total / n


@torch.no_grad()
def evaluate(model, loader, crit, device):
    model.eval()
    total, n = 0, 0
    preds, targets, sids = [], [], []
    for batch in loader:
        X = batch['X'].to(device)
        sid = batch['station_id'].to(device)
        y = batch['Y_Ta'].to(device)
        pred = model(X, sid)
        total += crit(pred, y).item()
        n += 1
        preds.extend(pred.cpu().numpy())
        targets.extend(y.cpu().numpy())
        sids.extend(sid.cpu().numpy())
    return total / n, np.array(preds), np.array(targets), np.array(sids)


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 60)
    print(f"SDNet-ConvNeXt 24ch Training")
    print(f"Device: {device}, in_channels={args.in_channels}")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    train_ds = SDNetDataset(os.path.join(args.data_dir, 'train_samples.npz'), ['Ta'])
    val_ds = SDNetDataset(os.path.join(args.data_dir, 'val_samples.npz'), ['Ta'])
    test_ds = SDNetDataset(os.path.join(args.data_dir, 'test_samples.npz'), ['Ta'])

    # Verify channel count
    sample_x = train_ds[0]['X']
    assert sample_x.shape[0] == args.in_channels, \
        f"Expected {args.in_channels} channels, got {sample_x.shape[0]}"
    print(f"  Input shape: {sample_x.shape}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    # Model
    model = SDNetConvNeXt(in_channels=args.in_channels).to(device)
    n_params = count_params(model)
    print(f"  ConvNeXt params: {n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, min_lr=1e-6)
    crit = nn.MSELoss()

    exp_dir = os.path.join(args.out_dir, 'sdnet_convnext_24ch')
    os.makedirs(exp_dir, exist_ok=True)

    best_val = float('inf')
    patience_cnt = 0
    best_epoch = 0
    history = {'train_loss': [], 'val_loss': [], 'val_rmse': []}

    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, opt, crit, device)
        val_loss, val_preds, val_targets, _ = evaluate(model, val_loader, crit, device)
        val_rmse = float(np.sqrt(np.mean((val_preds - val_targets) ** 2)))

        sched.step(val_loss)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_rmse'].append(val_rmse)

        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            best_epoch = epoch
            patience_cnt = 0
            torch.save(model.state_dict(), os.path.join(exp_dir, 'best.pth'))
        else:
            patience_cnt += 1

        marker = ' *' if improved else ''
        if epoch <= 5 or epoch % 5 == 0 or improved or patience_cnt >= args.patience:
            print(f"  Epoch {epoch:3d} | train={train_loss:.4f} val={val_loss:.4f} "
                  f"RMSE={val_rmse:.4f}{marker}")

        if patience_cnt >= args.patience:
            print(f"  Early stop at epoch {epoch}")
            break

    train_time = time.time() - t_start

    # Load best and test
    model.load_state_dict(torch.load(os.path.join(exp_dir, 'best.pth'), weights_only=True))
    test_loss, test_preds, test_targets, test_sids = evaluate(model, test_loader, crit, device)
    test_m = metrics(test_preds, test_targets)

    # Ta std for denormalization
    ta_std = 10.826
    stats_path = os.path.join(os.path.dirname(args.data_dir), 'normalization', 'target_stats.json')
    if not os.path.exists(stats_path):
        stats_path = os.path.join(os.path.dirname(args.data_dir), 'normalization_24ch', 'target_stats.json')
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            ta_std = json.load(f)['Ta']['std']

    rmse_degC = test_m['rmse'] * ta_std

    # Per-station metrics
    station_names = SDNetDataset.STATION_NAMES
    per_station = {}
    for sid, sname in enumerate(station_names):
        mask = test_sids == sid
        if mask.sum() > 0:
            sm = metrics(test_preds[mask], test_targets[mask])
            sm['rmse_degC'] = round(sm['rmse'] * ta_std, 2)
            per_station[sname] = sm

    print(f"\n{'='*60}")
    print(f"RESULTS: ConvNeXt-24ch")
    print(f"{'='*60}")
    print(f"  Best epoch: {best_epoch}")
    print(f"  Test RMSE: {test_m['rmse']:.4f} (norm) / {rmse_degC:.2f} degC")
    print(f"  Test MAE:  {test_m['mae']:.4f}")
    print(f"  Test R2:   {test_m['r2']:.4f}")
    print(f"  Params:    {n_params:,}")
    print(f"  Train:     {train_time:.0f}s")
    print(f"\n  Per-station RMSE (degC):")
    for sname, sm in per_station.items():
        print(f"    {sname}: {sm['rmse_degC']:.2f}")

    # Compare with 53ch if available
    ref_path = os.path.join(os.path.dirname(args.out_dir), 'results_server',
                            'sdnet_convnext', 'result.json')
    if not os.path.exists(ref_path):
        ref_path = os.path.join(os.path.dirname(args.out_dir), 'results',
                                'sdnet_convnext', 'result.json')
    if os.path.exists(ref_path):
        with open(ref_path, encoding='utf-8') as f:
            ref = json.load(f)
        ref_m = ref['test_metrics']
        print(f"\n  Comparison with 53ch ConvNeXt:")
        print(f"    53ch: RMSE={ref_m['rmse']:.4f} / {ref_m['rmse']*ta_std:.2f}degC, R2={ref_m['r2']:.4f}")
        print(f"    24ch: RMSE={test_m['rmse']:.4f} / {rmse_degC:.2f}degC, R2={test_m['r2']:.4f}")
        delta_rmse = (test_m['rmse'] - ref_m['rmse']) / ref_m['rmse'] * 100
        print(f"    Delta: RMSE {delta_rmse:+.1f}%, R2 {test_m['r2'] - ref_m['r2']:+.4f}")

    # Save
    result = {
        'model': 'convnext_24ch',
        'in_channels': args.in_channels,
        'n_params': n_params,
        'best_epoch': best_epoch,
        'train_time_s': round(train_time, 1),
        'test_metrics': test_m,
        'test_rmse_degC': round(rmse_degC, 2),
        'per_station': per_station,
        'ta_std': ta_std,
    }
    with open(os.path.join(exp_dir, 'result.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.join(exp_dir, 'history.json'), 'w') as f:
        json.dump(history, f)

    # Save test predictions
    np.savez(os.path.join(exp_dir, 'test_predictions.npz'),
             pred=test_preds, true=test_targets,
             station_ids=test_sids, timestamps=test_ds.timestamps)

    print(f"\nSaved results to {exp_dir}")
    print("Done!")


if __name__ == '__main__':
    main()
