"""SDNet model definitions: CNN, CNN+Attention, Multi-target variants."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SDNetCNN(nn.Module):
    """
    Version 1: CNN + Station Embedding for single-target prediction.
    Input: (batch, 53, 5, 5) ERA5 patch + station_id
    Output: (batch, 1)
    """

    def __init__(self, in_channels=53, n_stations=10, station_embed_dim=16):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # (batch, 128, 1, 1)
        )

        self.station_embed = nn.Embedding(n_stations, station_embed_dim)

        self.head = nn.Sequential(
            nn.Linear(128 + station_embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x, station_id):
        # x: (batch, 53, 5, 5)
        feat = self.cnn(x).squeeze(-1).squeeze(-1)  # (batch, 128)
        s_embed = self.station_embed(station_id)      # (batch, 16)
        combined = torch.cat([feat, s_embed], dim=1)   # (batch, 144)
        return self.head(combined).squeeze(-1)          # (batch,)


class SpatialAttention(nn.Module):
    """Learns attention weights over the 5x5 spatial grid."""

    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        attn = self.conv(x)  # (batch, 1, 5, 5)
        return x * attn


class SDNetAttn(nn.Module):
    """
    Version 2: CNN + Spatial Attention + Station Embedding.
    Learns which grid points in the 5x5 neighborhood matter most.
    """

    def __init__(self, in_channels=53, n_stations=10, station_embed_dim=16):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.attn1 = SpatialAttention(64)

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.attn2 = SpatialAttention(128)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.station_embed = nn.Embedding(n_stations, station_embed_dim)

        self.head = nn.Sequential(
            nn.Linear(128 + station_embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x, station_id):
        x = self.conv1(x)
        x = self.attn1(x)
        x = self.conv2(x)
        x = self.attn2(x)
        feat = self.pool(x).squeeze(-1).squeeze(-1)  # (batch, 128)
        s_embed = self.station_embed(station_id)
        combined = torch.cat([feat, s_embed], dim=1)
        return self.head(combined).squeeze(-1)


class SDNetMulti(nn.Module):
    """
    Version 3: Multi-target CNN + Station Embedding.
    Predicts Ta, RH, WS, P simultaneously with shared backbone + separate heads.
    """

    def __init__(self, in_channels=53, n_stations=10, station_embed_dim=16,
                 targets=None):
        super().__init__()
        if targets is None:
            targets = ['Ta', 'RH', 'WS', 'P']
        self.targets = targets

        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

        self.station_embed = nn.Embedding(n_stations, station_embed_dim)

        shared_dim = 128 + station_embed_dim

        # Separate head for each target
        self.heads = nn.ModuleDict()
        for t in targets:
            self.heads[t] = nn.Sequential(
                nn.Linear(shared_dim, 64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 1),
            )

    def forward(self, x, station_id):
        feat = self.cnn(x).squeeze(-1).squeeze(-1)
        s_embed = self.station_embed(station_id)
        combined = torch.cat([feat, s_embed], dim=1)

        outputs = {}
        for t in self.targets:
            outputs[t] = self.heads[t](combined).squeeze(-1)
        return outputs


def get_model(version, **kwargs):
    """Factory function."""
    models = {
        'cnn': SDNetCNN,
        'attn': SDNetAttn,
        'multi': SDNetMulti,
    }
    return models[version](**kwargs)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
