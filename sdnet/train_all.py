"""
Train all SDNet architectures and produce comparison table.
Usage: python train_all.py --gpu 0 --data_dir ../samples --out_dir ../results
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
from model_v2 import get_model, count_params, MODEL_REGISTRY


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--data_dir', type=str, default='../samples')
    p.add_argument('--out_dir', type=str, default='../results')
    p.add_argument('--models', nargs='+', default=list(MODEL_REGISTRY.keys()))
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--num_workers', type=int, default=4)
    return p.parse_args()


def metrics(preds, targets):
    p, t = np.array(preds), np.array(targets)
    mse = float(np.mean((p - t) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(p - t)))
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - np.mean(t)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2}


def train_epoch(model, loader, opt, crit, device):
    model.train()
    total = 0
    n = 0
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
    total = 0
    n = 0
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


@torch.no_grad()
def measure_inference_speed(model, device, n_samples=10000):
    """Measure inference time per sample."""
    model.eval()
    X = torch.randn(n_samples, 53, 5, 5, device=device)
    sid = torch.randint(0, 10, (n_samples,), device=device)
    # Warmup
    _ = model(X[:100], sid[:100])
    torch.cuda.synchronize()
    t0 = time.time()
    _ = model(X, sid)
    torch.cuda.synchronize()
    dt = time.time() - t0
    return dt / n_samples * 1e6  # microseconds per sample


def train_model(model_name, args, train_loader, val_loader, test_loader,
                test_ds, device):
    print(f"\n{'='*60}")
    print(f"  {model_name.upper()}")
    print(f"{'='*60}")

    model = get_model(model_name).to(device)
    n_params = count_params(model)
    print(f"  Parameters: {n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, min_lr=1e-6)
    crit = nn.MSELoss()

    best_val = float('inf')
    patience_cnt = 0
    best_epoch = 0
    history = {'train_loss': [], 'val_loss': [], 'val_rmse': []}

    exp_dir = os.path.join(args.out_dir, f'sdnet_{model_name}')
    os.makedirs(exp_dir, exist_ok=True)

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
    test_loss, test_preds, test_targets, test_sids = evaluate(
        model, test_loader, crit, device
    )
    test_m = metrics(test_preds, test_targets)

    # Inference speed
    inf_speed = measure_inference_speed(model, device)

    # Per-station metrics
    station_names = SDNetDataset.STATION_NAMES
    per_station = {}
    for sid, sname in enumerate(station_names):
        mask = test_sids == sid
        if mask.sum() > 0:
            per_station[sname] = metrics(test_preds[mask], test_targets[mask])

    print(f"\n  Best epoch: {best_epoch}")
    print(f"  Test: RMSE={test_m['rmse']:.4f}, MAE={test_m['mae']:.4f}, R2={test_m['r2']:.4f}")
    print(f"  Params: {n_params:,}, Train: {train_time:.0f}s, Infer: {inf_speed:.1f} us/sample")

    # Save
    result = {
        'model': model_name,
        'n_params': n_params,
        'best_epoch': best_epoch,
        'train_time_s': round(train_time, 1),
        'inference_us': round(inf_speed, 1),
        'test_metrics': test_m,
        'per_station': per_station,
    }
    with open(os.path.join(exp_dir, 'result.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.join(exp_dir, 'history.json'), 'w') as f:
        json.dump(history, f)

    # Plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        a1.plot(history['train_loss'], label='Train')
        a1.plot(history['val_loss'], label='Val')
        a1.axvline(best_epoch - 1, color='gray', ls='--', alpha=0.5)
        a1.set(xlabel='Epoch', ylabel='Loss', title=f'{model_name} Loss')
        a1.legend()
        a1.grid(True, alpha=0.3)
        a2.plot(history['val_rmse'], color='tab:red')
        a2.axhline(test_m['rmse'], color='tab:green', ls='--',
                    label=f"Test={test_m['rmse']:.4f}")
        a2.set(xlabel='Epoch', ylabel='RMSE', title=f'{model_name} Val RMSE')
        a2.legend()
        a2.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(exp_dir, 'curve.png'), dpi=150)
        plt.close()
    except Exception:
        pass

    return result


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 60)
    print("SDNet Architecture Comparison")
    print(f"Device: {device} (GPU {args.gpu})")
    print(f"Models: {args.models}")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    train_ds = SDNetDataset(os.path.join(args.data_dir, 'train_samples.npz'), ['Ta'])
    val_ds = SDNetDataset(os.path.join(args.data_dir, 'val_samples.npz'), ['Ta'])
    test_ds = SDNetDataset(os.path.join(args.data_dir, 'test_samples.npz'), ['Ta'])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    # Train each model
    all_results = []
    for model_name in args.models:
        try:
            r = train_model(model_name, args, train_loader, val_loader,
                           test_loader, test_ds, device)
            all_results.append(r)
        except Exception as e:
            print(f"\n  ERROR in {model_name}: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({'model': model_name, 'error': str(e)})

    # Load previous baseline results
    baselines_path = os.path.join(args.out_dir, 'baselines', 'baseline_results.json')
    if os.path.exists(baselines_path):
        with open(baselines_path) as f:
            baselines = json.load(f)
    else:
        baselines = {}

    # Ta std for denormalization
    stats_path = os.path.join(os.path.dirname(args.data_dir), 'normalization', 'target_stats.json')
    ta_std = 10.826
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            ta_std = json.load(f)['Ta']['std']

    # Print comparison table
    print("\n" + "=" * 80)
    print("FINAL COMPARISON TABLE")
    print("=" * 80)
    header = f"{'Model':<15} {'RMSE':>8} {'RMSE_C':>8} {'MAE':>8} {'R2':>8} {'Params':>10} {'Train(s)':>9} {'Infer(us)':>10}"
    print(header)
    print("-" * 80)

    # Baselines
    for bname in ['nearest', 'bilinear', 'mlp']:
        if bname in baselines:
            m = baselines[bname]
            rmse_c = m['rmse'] * ta_std
            print(f"{bname:<15} {m['rmse']:>8.4f} {rmse_c:>8.2f} {m['mae']:>8.4f} "
                  f"{m['r2']:>8.4f} {'—':>10} {'—':>9} {'—':>10}")

    # Models
    rows = []
    for r in all_results:
        if 'error' in r:
            print(f"{r['model']:<15} FAILED: {r['error'][:40]}")
            continue
        m = r['test_metrics']
        rmse_c = m['rmse'] * ta_std
        row = {
            'model': r['model'],
            'rmse': m['rmse'], 'rmse_degC': round(rmse_c, 2),
            'mae': m['mae'], 'r2': m['r2'],
            'params': r['n_params'],
            'train_s': r['train_time_s'],
            'infer_us': r['inference_us'],
        }
        rows.append(row)
        print(f"{r['model']:<15} {m['rmse']:>8.4f} {rmse_c:>8.2f} {m['mae']:>8.4f} "
              f"{m['r2']:>8.4f} {r['n_params']:>10,} {r['train_time_s']:>9.1f} "
              f"{r['inference_us']:>10.1f}")

    print("=" * 80)

    # Save comparison
    comparison = {
        'baselines': baselines,
        'models': rows,
        'ta_std': ta_std,
    }
    with open(os.path.join(args.out_dir, 'model_comparison.json'), 'w', encoding='utf-8') as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

    # CSV
    import csv
    csv_path = os.path.join(args.out_dir, 'model_comparison.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'rmse_norm', 'rmse_degC', 'mae_norm', 'r2', 'params', 'train_s', 'infer_us'])
        for bname in ['nearest', 'bilinear', 'mlp']:
            if bname in baselines:
                m = baselines[bname]
                w.writerow([bname, f"{m['rmse']:.4f}", f"{m['rmse']*ta_std:.2f}",
                           f"{m['mae']:.4f}", f"{m['r2']:.4f}", '', '', ''])
        for r in rows:
            w.writerow([r['model'], f"{r['rmse']:.4f}", f"{r['rmse_degC']:.2f}",
                       f"{r['mae']:.4f}", f"{r['r2']:.4f}", r['params'],
                       r['train_s'], r['infer_us']])

    print(f"\nSaved: {csv_path}")
    print("Done!")


if __name__ == '__main__':
    main()
