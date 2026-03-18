"""
Full ablation study: static features + Swin Transformer for SDNet.

Experiments:
  A. Static feature ablation (ConvNeXt backbone):
     1. convnext_baseline   (53ch, embed)     - current best
     2. convnext_dem         (54ch, embed)     - + DEM elevation
     3. convnext_coord       (55ch, embed)     - + normalized lat/lon
     4. convnext_static      (56ch, embed)     - + DEM + lat/lon
     5. convnext_static_ne   (56ch, no embed)  - static replaces embed

  B. Swin Transformer:
     6. swin_baseline        (53ch, embed)     - Swin on original data
     7. swin_static          (56ch, embed)     - Swin + all static features

Usage:
  python train_full_ablation.py --gpu 0
  python train_full_ablation.py --gpu 0 --experiments convnext_baseline swin_baseline
"""

import os
import sys
import json
import time
import csv
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import SDNetDataset
from model_v2 import SDNetConvNeXt, ConvNeXtBlock, count_params
from model_swin import SDNetSwin

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# No-embed variants
# ============================================================
class ConvNeXtNoEmbed(nn.Module):
    """ConvNeXt without station embedding."""
    def __init__(self, in_channels=53, dims=(64, 128), depths=(2, 2)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], 3, padding=1),
            nn.BatchNorm2d(dims[0]),
        )
        self.stage1 = nn.Sequential(
            *[ConvNeXtBlock(dims[0]) for _ in range(depths[0])])
        self.trans = nn.Sequential(
            nn.Conv2d(dims[0], dims[1], 1),
            nn.BatchNorm2d(dims[1]),
        )
        self.stage2 = nn.Sequential(
            *[ConvNeXtBlock(dims[1]) for _ in range(depths[1])])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(dims[1], 64), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x, station_id):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans(x)
        x = self.stage2(x)
        feat = self.pool(x).flatten(1)
        return self.head(feat).squeeze(-1)


# ============================================================
# Experiment definitions
# ============================================================
EXPERIMENTS = {
    # A. Static feature ablation (ConvNeXt)
    "convnext_baseline": {
        "model": "convnext", "in_ch": 53, "embed": True,
        "data_dir": os.path.join(BASE_DIR, "..", "samples"),
    },
    "convnext_dem": {
        "model": "convnext", "in_ch": 54, "embed": True,
        "data_dir": os.path.join(BASE_DIR, "data", "samples_dem"),
    },
    "convnext_coord": {
        "model": "convnext", "in_ch": 55, "embed": True,
        "data_dir": os.path.join(BASE_DIR, "data", "samples_coord"),
    },
    "convnext_static": {
        "model": "convnext", "in_ch": 56, "embed": True,
        "data_dir": os.path.join(BASE_DIR, "data", "samples_static"),
    },
    "convnext_static_ne": {
        "model": "convnext_ne", "in_ch": 56, "embed": False,
        "data_dir": os.path.join(BASE_DIR, "data", "samples_static"),
    },
    # B. Swin Transformer
    "swin_baseline": {
        "model": "swin", "in_ch": 53, "embed": True,
        "data_dir": os.path.join(BASE_DIR, "..", "samples"),
    },
    "swin_static": {
        "model": "swin", "in_ch": 56, "embed": True,
        "data_dir": os.path.join(BASE_DIR, "data", "samples_static"),
    },
}


def create_model(name, cfg):
    if cfg["model"] == "convnext":
        return SDNetConvNeXt(in_channels=cfg["in_ch"], n_stations=10, embed_dim=16)
    elif cfg["model"] == "convnext_ne":
        return ConvNeXtNoEmbed(in_channels=cfg["in_ch"])
    elif cfg["model"] == "swin":
        return SDNetSwin(
            in_channels=cfg["in_ch"], n_stations=10, embed_dim=16,
            use_embed=cfg["embed"])
    else:
        raise ValueError(f"Unknown model: {cfg['model']}")


# ============================================================
# Metrics & Training utilities
# ============================================================
def compute_metrics(preds, targets):
    p, t = np.array(preds), np.array(targets)
    mse = float(np.mean((p - t) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(p - t)))
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - np.mean(t)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, n = 0, 0
    for batch in loader:
        X = batch["X"].to(device)
        sid = batch["station_id"].to(device)
        y = batch["Y_Ta"].to(device)
        optimizer.zero_grad()
        loss = criterion(model(X, sid), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, targets, sids = [], [], []
    for batch in loader:
        X = batch["X"].to(device)
        sid = batch["station_id"].to(device)
        pred = model(X, sid)
        preds.extend(pred.cpu().numpy())
        targets.extend(batch["Y_Ta"].numpy())
        sids.extend(sid.cpu().numpy())
    return np.array(preds), np.array(targets), np.array(sids)


@torch.no_grad()
def measure_speed(model, device, in_ch, n=5000):
    model.eval()
    X = torch.randn(n, in_ch, 5, 5, device=device)
    sid = torch.randint(0, 10, (n,), device=device)
    _ = model(X[:100], sid[:100])  # warmup
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    _ = model(X, sid)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t0) / n * 1e6  # us/sample


# ============================================================
# Run single experiment
# ============================================================
def run_experiment(name, cfg, args, device):
    print(f'\n{"=" * 60}')
    print(f"  Experiment: {name}")
    print(f"  Model: {cfg['model']}, in_ch: {cfg['in_ch']}, embed: {cfg['embed']}")
    print(f"  Data: {cfg['data_dir']}")
    print(f'{"=" * 60}')

    # Check data
    train_path = os.path.join(cfg["data_dir"], "train_samples.npz")
    if not os.path.exists(train_path):
        print(f"  ERROR: {train_path} not found!")
        print("  Run prepare_data_static.py first.")
        return None

    # Load data
    train_ds = SDNetDataset(
        os.path.join(cfg["data_dir"], "train_samples.npz"), ["Ta"])
    val_ds = SDNetDataset(
        os.path.join(cfg["data_dir"], "val_samples.npz"), ["Ta"])
    test_ds = SDNetDataset(
        os.path.join(cfg["data_dir"], "test_samples.npz"), ["Ta"])

    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers,
              pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, shuffle=False, **kw)

    # Model
    model = create_model(name, cfg).to(device)
    n_params = count_params(model)
    print(f"  Parameters: {n_params:,}")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=5, min_lr=1e-6)

    criterion = nn.MSELoss()

    # Training loop
    exp_dir = os.path.join(args.out_dir, name)
    os.makedirs(exp_dir, exist_ok=True)

    best_val_loss = float("inf")
    patience_cnt = 0
    best_epoch = 0
    history = {"train_loss": [], "val_loss": [], "val_rmse": [], "lr": []}

    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion,
                                 device)
        val_preds, val_targets, _ = evaluate(model, val_loader, device)
        val_loss = float(np.mean((val_preds - val_targets) ** 2))
        val_rmse = float(np.sqrt(val_loss))

        if args.scheduler == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_loss)

        lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_rmse"].append(val_rmse)
        history["lr"].append(lr)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_cnt = 0
            torch.save(model.state_dict(), os.path.join(exp_dir, "best.pth"))
        else:
            patience_cnt += 1

        marker = " *" if improved else ""
        if epoch <= 5 or epoch % 10 == 0 or improved or \
                patience_cnt >= args.patience:
            print(f"  Epoch {epoch:3d}/{args.epochs} | "
                  f"train={train_loss:.4f} val={val_loss:.4f} "
                  f"RMSE={val_rmse:.4f} lr={lr:.1e}{marker}")

        if patience_cnt >= args.patience:
            print(f"  Early stopping at epoch {epoch}")
            break

    train_time = time.time() - t_start

    # Load best & test
    model.load_state_dict(
        torch.load(os.path.join(exp_dir, "best.pth"), weights_only=True))
    test_preds, test_targets, test_sids = evaluate(
        model, test_loader, device)
    test_m = compute_metrics(test_preds, test_targets)

    # Inference speed
    inf_speed = measure_speed(model, device, cfg["in_ch"])

    # Per-station metrics
    station_names = SDNetDataset.STATION_NAMES
    per_station = {}
    for sid, sname in enumerate(station_names):
        mask = test_sids == sid
        if mask.sum() > 0:
            per_station[sname] = compute_metrics(
                test_preds[mask], test_targets[mask])

    print(f"\n  Best epoch: {best_epoch}")
    print(f"  Test: RMSE={test_m['rmse']:.4f}, "
          f"MAE={test_m['mae']:.4f}, R2={test_m['r2']:.4f}")
    print(f"  Params: {n_params:,}, Train: {train_time:.0f}s, "
          f"Infer: {inf_speed:.1f} us/sample")

    # Save results
    result = {
        "experiment": name,
        "model": cfg["model"],
        "in_channels": cfg["in_ch"],
        "station_embed": cfg["embed"],
        "n_params": n_params,
        "best_epoch": best_epoch,
        "train_time_s": round(train_time, 1),
        "inference_us": round(inf_speed, 1),
        "test_metrics": test_m,
        "per_station": per_station,
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "scheduler": args.scheduler,
            "weight_decay": args.weight_decay,
        },
    }

    with open(os.path.join(exp_dir, "result.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.join(exp_dir, "history.json"), "w") as f:
        json.dump(history, f)

    # Save predictions
    np.savez_compressed(
        os.path.join(exp_dir, "test_predictions.npz"),
        preds=test_preds, targets=test_targets, station_ids=test_sids,
        timestamps=test_ds.timestamps,
    )

    # Training curve
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        a1.plot(history["train_loss"], label="Train")
        a1.plot(history["val_loss"], label="Val")
        a1.axvline(best_epoch - 1, color="gray", ls="--", alpha=0.5)
        a1.set(xlabel="Epoch", ylabel="Loss", title=f"{name} Loss")
        a1.legend()
        a1.grid(True, alpha=0.3)
        a2.plot(history["val_rmse"], color="tab:red")
        a2.axhline(test_m["rmse"], color="tab:green", ls="--",
                    label=f"Test={test_m['rmse']:.4f}")
        a2.set(xlabel="Epoch", ylabel="RMSE", title=f"{name} Val RMSE")
        a2.legend()
        a2.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(exp_dir, "curve.png"), dpi=150)
        plt.close()
    except Exception:
        pass

    return result


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="SDNet Ablation Study")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--experiments", nargs="+", default=None,
                        help="Specific experiments to run (default: all)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--scheduler", type=str, default="cosine",
                        choices=["cosine", "plateau"])
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_names = args.experiments or list(EXPERIMENTS.keys())

    print("=" * 60)
    print("SDNet Static Feature + Swin Ablation Study")
    print(f"Device: {device} (GPU {args.gpu})")
    print(f"Experiments: {exp_names}")
    print(f"Config: epochs={args.epochs}, bs={args.batch_size}, "
          f"lr={args.lr}, scheduler={args.scheduler}")
    print("=" * 60)

    # Target stats for denormalization
    stats_path = os.path.join(BASE_DIR, "..", "normalization",
                              "target_stats.json")
    ta_std = 10.826
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            ta_std = json.load(f)["Ta"]["std"]

    # Run experiments
    all_results = []
    for name in exp_names:
        if name not in EXPERIMENTS:
            print(f'\nWARNING: Unknown experiment "{name}", skipping.')
            continue
        try:
            r = run_experiment(name, EXPERIMENTS[name], args, device)
            if r:
                all_results.append(r)
        except Exception as e:
            import traceback
            print(f"\nERROR in {name}: {e}")
            traceback.print_exc()
            all_results.append({"experiment": name, "error": str(e)})

    # Summary table
    print("\n" + "=" * 95)
    print("RESULTS SUMMARY")
    print("=" * 95)
    header = (f"{'Experiment':<25} {'Model':<12} {'Ch':>3} {'Emb':>4} "
              f"{'RMSE':>7} {'degC':>6} {'MAE':>7} {'R2':>7} "
              f"{'Params':>9} {'Time':>7} {'us/s':>7}")
    print(header)
    print("-" * 95)

    for r in all_results:
        if "error" in r:
            print(f"{r['experiment']:<25} FAILED: {r['error'][:50]}")
            continue
        m = r["test_metrics"]
        rmse_c = m["rmse"] * ta_std
        emb = "Y" if r["station_embed"] else "N"
        print(f"{r['experiment']:<25} {r['model']:<12} "
              f"{r['in_channels']:>3} {emb:>4} "
              f"{m['rmse']:>7.4f} {rmse_c:>6.2f} {m['mae']:>7.4f} "
              f"{m['r2']:>7.4f} {r['n_params']:>9,} "
              f"{r['train_time_s']:>7.1f} {r['inference_us']:>7.1f}")

    print("=" * 95)

    # Save summary JSON
    summary = {
        "ta_std": ta_std,
        "config": vars(args),
        "results": all_results,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "ablation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Save summary CSV
    csv_path = os.path.join(args.out_dir, "ablation_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "model", "in_channels", "embed",
                     "rmse_norm", "rmse_degC", "mae_norm", "r2",
                     "params", "train_time_s", "inference_us"])
        for r in all_results:
            if "error" in r:
                continue
            m = r["test_metrics"]
            w.writerow([
                r["experiment"], r["model"], r["in_channels"],
                r["station_embed"],
                f"{m['rmse']:.4f}", f"{m['rmse'] * ta_std:.2f}",
                f"{m['mae']:.4f}", f"{m['r2']:.4f}",
                r["n_params"], r["train_time_s"], r["inference_us"],
            ])

    print(f"\nSaved: {summary_path}")
    print(f"Saved: {csv_path}")
    print("Done!")


if __name__ == "__main__":
    main()
