"""
SDNet Training Script.

Usage:
    python train.py --version cnn --targets Ta --gpu 1 --exp_name sdnet_ta
    python train.py --version attn --targets Ta --gpu 2 --exp_name sdnet_attn
    python train.py --version multi --targets Ta RH WS P --gpu 3 --exp_name sdnet_multi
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
from model import get_model, count_parameters


def parse_args():
    parser = argparse.ArgumentParser(description='SDNet Training')
    parser.add_argument('--version', type=str, default='cnn',
                        choices=['cnn', 'attn', 'multi'])
    parser.add_argument('--targets', nargs='+', default=['Ta'],
                        help='Target variables')
    parser.add_argument('--gpu', type=int, default=1,
                        help='GPU device ID')
    parser.add_argument('--exp_name', type=str, default='sdnet',
                        help='Experiment name for output directory')

    # Paths
    parser.add_argument('--data_dir', type=str, default='../samples')
    parser.add_argument('--out_dir', type=str, default='../results')

    # Training hyperparameters
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=4)

    return parser.parse_args()


class EarlyStopping:
    def __init__(self, patience=10):
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_score is None or val_loss < self.best_score:
            self.best_score = val_loss
            self.counter = 0
            return True  # improved
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False  # not improved


def compute_metrics(preds, targets):
    """Compute RMSE, MAE, R2."""
    preds = np.array(preds)
    targets = np.array(targets)
    mse = np.mean((preds - targets) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(preds - targets))
    ss_res = np.sum((targets - preds) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2}


def train_one_epoch(model, loader, optimizer, criterion, device, targets, is_multi):
    model.train()
    total_loss = 0
    n_batches = 0

    for batch in loader:
        X = batch['X'].to(device)
        sid = batch['station_id'].to(device)

        optimizer.zero_grad()

        if is_multi:
            outputs = model(X, sid)
            loss = 0
            for t in targets:
                y = batch[f'Y_{t}'].to(device)
                loss = loss + criterion(outputs[t], y)
            loss = loss / len(targets)
        else:
            pred = model(X, sid)
            y = batch[f'Y_{targets[0]}'].to(device)
            loss = criterion(pred, y)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, loader, criterion, device, targets, is_multi):
    model.eval()
    total_loss = 0
    n_batches = 0
    all_preds = {t: [] for t in targets}
    all_targets = {t: [] for t in targets}

    for batch in loader:
        X = batch['X'].to(device)
        sid = batch['station_id'].to(device)

        if is_multi:
            outputs = model(X, sid)
            loss = 0
            for t in targets:
                y = batch[f'Y_{t}'].to(device)
                loss = loss + criterion(outputs[t], y)
                all_preds[t].extend(outputs[t].cpu().numpy())
                all_targets[t].extend(y.cpu().numpy())
            loss = loss / len(targets)
        else:
            pred = model(X, sid)
            y = batch[f'Y_{targets[0]}'].to(device)
            loss = criterion(pred, y)
            all_preds[targets[0]].extend(pred.cpu().numpy())
            all_targets[targets[0]].extend(y.cpu().numpy())

        total_loss += loss.item()
        n_batches += 1

    avg_loss = total_loss / n_batches
    metrics = {}
    for t in targets:
        metrics[t] = compute_metrics(all_preds[t], all_targets[t])

    return avg_loss, metrics, all_preds, all_targets


def main():
    args = parse_args()

    # Setup
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    exp_dir = os.path.join(args.out_dir, args.exp_name)
    ckpt_dir = os.path.join(exp_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)

    print(f"{'='*60}")
    print(f"SDNet Training: {args.exp_name}")
    print(f"{'='*60}")
    print(f"Version: {args.version}")
    print(f"Targets: {args.targets}")
    print(f"Device: {device} (GPU {args.gpu})")
    print(f"Output: {exp_dir}")
    print()

    # Data
    print("Loading data...")
    is_multi = args.version == 'multi'
    train_ds = SDNetDataset(
        os.path.join(args.data_dir, 'train_samples.npz'),
        targets=args.targets
    )
    val_ds = SDNetDataset(
        os.path.join(args.data_dir, 'val_samples.npz'),
        targets=args.targets
    )
    test_ds = SDNetDataset(
        os.path.join(args.data_dir, 'test_samples.npz'),
        targets=args.targets
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # Model
    model_kwargs = {'in_channels': 53, 'n_stations': 10, 'station_embed_dim': 16}
    if is_multi:
        model_kwargs['targets'] = args.targets
    model = get_model(args.version, **model_kwargs).to(device)
    n_params = count_parameters(model)
    print(f"\nModel: {args.version}, Parameters: {n_params:,}")
    print(model)
    print()

    # Training setup
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
    )
    criterion = nn.MSELoss()
    early_stopping = EarlyStopping(patience=args.patience)

    # Training loop
    history = {
        'train_loss': [], 'val_loss': [],
        'val_metrics': [],
        'lr': [],
    }
    best_val_loss = float('inf')

    print("Starting training...")
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t_epoch = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            args.targets, is_multi
        )
        val_loss, val_metrics, _, _ = evaluate(
            model, val_loader, criterion, device, args.targets, is_multi
        )

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_metrics'].append(
            {t: {k: float(v) for k, v in m.items()} for t, m in val_metrics.items()}
        )
        history['lr'].append(current_lr)

        # Metrics string
        metrics_str = ' | '.join(
            f"{t}: RMSE={val_metrics[t]['rmse']:.4f}"
            for t in args.targets
        )

        improved = early_stopping(val_loss)
        marker = ' *' if improved else ''

        if improved:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_metrics': val_metrics,
                'args': vars(args),
            }, os.path.join(ckpt_dir, 'best.pth'))

        dt = time.time() - t_epoch
        print(
            f"  Epoch {epoch:3d}/{args.epochs} | "
            f"train={train_loss:.4f} val={val_loss:.4f} | "
            f"{metrics_str} | "
            f"lr={current_lr:.1e} | {dt:.1f}s{marker}"
        )

        if early_stopping.early_stop:
            print(f"\n  Early stopping at epoch {epoch}")
            break

    total_time = time.time() - t_start
    print(f"\nTraining complete in {total_time:.0f}s")

    # Load best model and evaluate on test set
    print("\n" + "=" * 60)
    print("Test Set Evaluation (best model)")
    print("=" * 60)

    ckpt = torch.load(os.path.join(ckpt_dir, 'best.pth'), weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Loaded best model from epoch {ckpt['epoch']}")

    test_loss, test_metrics, test_preds, test_targets = evaluate(
        model, test_loader, criterion, device, args.targets, is_multi
    )

    print(f"\nTest Loss: {test_loss:.4f}")
    for t in args.targets:
        m = test_metrics[t]
        print(f"  {t}: RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}, R2={m['r2']:.4f}")

    # Per-station metrics
    print("\nPer-station test metrics:")
    station_names = SDNetDataset.STATION_NAMES
    station_ids_test = test_ds.station_ids.numpy()
    per_station = {}

    for t in args.targets:
        per_station[t] = {}
        preds_arr = np.array(test_preds[t])
        targets_arr = np.array(test_targets[t])
        for sid, sname in enumerate(station_names):
            mask = station_ids_test == sid
            if mask.sum() > 0:
                m = compute_metrics(preds_arr[mask], targets_arr[mask])
                per_station[t][sname] = {k: float(v) for k, v in m.items()}
                if t == args.targets[0]:
                    print(f"  {sname}: RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}, R2={m['r2']:.4f}")

    # Save results
    results = {
        'experiment': args.exp_name,
        'version': args.version,
        'targets': args.targets,
        'n_params': n_params,
        'best_epoch': ckpt['epoch'],
        'training_time_s': total_time,
        'test_loss': test_loss,
        'test_metrics': {
            t: {k: float(v) for k, v in m.items()}
            for t, m in test_metrics.items()
        },
        'per_station_metrics': per_station,
        'args': vars(args),
    }

    with open(os.path.join(exp_dir, 'test_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Save history
    with open(os.path.join(exp_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # Save test predictions
    np.savez_compressed(
        os.path.join(exp_dir, 'test_predictions.npz'),
        **{f'pred_{t}': np.array(test_preds[t]) for t in args.targets},
        **{f'true_{t}': np.array(test_targets[t]) for t in args.targets},
        station_ids=station_ids_test,
        timestamps=test_ds.timestamps,
    )

    # Plot training curve
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Loss curve
        ax = axes[0]
        ax.plot(history['train_loss'], label='Train')
        ax.plot(history['val_loss'], label='Val')
        ax.axvline(x=ckpt['epoch'] - 1, color='gray', ls='--', alpha=0.5,
                    label=f"Best (epoch {ckpt['epoch']})")
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (MSE)')
        ax.set_title(f'{args.exp_name} - Training Curve')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # RMSE curve for primary target
        ax2 = axes[1]
        primary = args.targets[0]
        rmse_vals = [h[primary]['rmse'] for h in history['val_metrics']]
        ax2.plot(rmse_vals, label=f'Val {primary} RMSE', color='tab:red')
        ax2.axhline(y=test_metrics[primary]['rmse'], color='tab:green', ls='--',
                     label=f"Test RMSE={test_metrics[primary]['rmse']:.4f}")
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('RMSE (normalized)')
        ax2.set_title(f'{args.exp_name} - Val RMSE')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(exp_dir, 'training_curve.png'), dpi=150)
        plt.close()
        print(f"\nSaved training curve to {exp_dir}/training_curve.png")
    except Exception as e:
        print(f"Warning: could not plot training curve: {e}")

    print(f"\nAll results saved to {exp_dir}/")
    print("Done!")


if __name__ == '__main__':
    main()
