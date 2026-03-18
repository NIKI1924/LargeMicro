"""Extract 24 shared channels from 53ch ERA5 samples for weather model compatibility.

Shared channels (available in Pangu/GraphCast/FourCastNet):
  Surface (4): u10, v10, t2m, msl
  Upper-air (20): z/t/u/v x 5 levels (500,700,850,925,1000 hPa)

Usage: python extract_24ch.py --data_dir ../samples --out_dir ../samples_24ch
"""

import os
import json
import argparse
import numpy as np


# Channel indices in the 53ch ERA5 array (from data_info.json)
CHANNEL_24_NAMES = [
    'u10', 'v10', 't2m', 'msl',
    'z_500', 'z_700', 'z_850', 'z_925', 'z_1000',
    't_500', 't_700', 't_850', 't_925', 't_1000',
    'u_500', 'u_700', 'u_850', 'u_925', 'u_1000',
    'v_500', 'v_700', 'v_850', 'v_925', 'v_1000',
]

CHANNEL_24_INDICES = [0, 1, 2, 4, 13, 14, 15, 16, 17, 34, 35, 36, 37, 38,
                      41, 42, 43, 44, 45, 48, 49, 50, 51, 52]


def extract_channels(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for split in ['train', 'val', 'test']:
        src = os.path.join(data_dir, f'{split}_samples.npz')
        if not os.path.exists(src):
            print(f"  SKIP: {src} not found")
            continue

        print(f"  Loading {src}...")
        data = np.load(src, allow_pickle=True)

        # X: (N, 5, 5, 53) -> select channels -> (N, 5, 5, 24)
        X_53 = data['X']
        X_24 = X_53[:, :, :, CHANNEL_24_INDICES]

        # Save with same structure
        save_dict = {
            'X': X_24,
            'Y_Ta': data['Y_Ta'],
            'Y_RH': data['Y_RH'],
            'Y_WS': data['Y_WS'],
            'Y_P': data['Y_P'],
            'timestamps': data['timestamps'],
            'station_ids': data['station_ids'],
        }
        dst = os.path.join(out_dir, f'{split}_samples.npz')
        np.savez_compressed(dst, **save_dict)
        size_mb = os.path.getsize(dst) / 1024 / 1024
        print(f"  Saved {dst}: {X_24.shape} ({size_mb:.1f} MB)")

    # Recompute normalization stats for 24ch (from training set)
    norm_dir = os.path.join(out_dir, '..', 'normalization_24ch')
    os.makedirs(norm_dir, exist_ok=True)

    train_path = os.path.join(out_dir, 'train_samples.npz')
    if os.path.exists(train_path):
        print("\n  Computing normalization stats for 24ch...")
        train_data = np.load(train_path, allow_pickle=True)
        X_train = train_data['X']  # (N, 5, 5, 24) - already normalized from 53ch

        # These samples are ALREADY normalized by 53ch stats.
        # We need to record the original 53ch stats for the selected channels
        # so we can apply them to weather model forecast data.
        stats_53_path = os.path.join(data_dir, '..', 'normalization', 'era5_stats.json')
        with open(stats_53_path, encoding='utf-8') as f:
            stats_53 = json.load(f)

        stats_24 = {
            'channel_names': CHANNEL_24_NAMES,
            'mean': [stats_53['mean'][i] for i in CHANNEL_24_INDICES],
            'std': [stats_53['std'][i] for i in CHANNEL_24_INDICES],
        }
        stats_path = os.path.join(norm_dir, 'era5_stats_24ch.json')
        with open(stats_path, 'w') as f:
            json.dump(stats_24, f, indent=2)
        print(f"  Saved normalization stats: {stats_path}")

        # Also copy target stats (unchanged)
        target_src = os.path.join(data_dir, '..', 'normalization', 'target_stats.json')
        if os.path.exists(target_src):
            import shutil
            shutil.copy2(target_src, os.path.join(norm_dir, 'target_stats.json'))
            print(f"  Copied target_stats.json")

    print("\nDone!")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='../samples')
    p.add_argument('--out_dir', default='../samples_24ch')
    args = p.parse_args()
    extract_channels(args.data_dir, args.out_dir)
