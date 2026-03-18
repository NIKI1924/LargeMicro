"""
SDNet model architectures v2: CNN, Mamba, KAN, UNet, ConvNeXt.
All models: input (B, 53, 5, 5) + station_id -> output (B,)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================
# 1. SDNet-CNN (baseline, already proven)
# ============================================================
class SDNetCNN(nn.Module):
    def __init__(self, in_channels=53, n_stations=10, embed_dim=16):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.station_embed = nn.Embedding(n_stations, embed_dim)
        self.head = nn.Sequential(
            nn.Linear(128 + embed_dim, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1),
        )

    def forward(self, x, station_id):
        feat = self.cnn(x).flatten(1)
        se = self.station_embed(station_id)
        return self.head(torch.cat([feat, se], 1)).squeeze(-1)


# ============================================================
# 2. SDNet-Mamba (SSM-based, simplified - no external deps)
# ============================================================
class SimpleMambaBlock(nn.Module):
    """Simplified SSM block: Conv1D gating + residual."""
    def __init__(self, d_model, d_conv=4, expand=2):
        super().__init__()
        d_inner = d_model * expand
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv,
                                padding=d_conv - 1, groups=d_inner, bias=True)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x):
        # x: (B, L, D)
        residual = x
        x = self.norm(x)
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        # Conv branch
        x = x.transpose(1, 2)  # (B, D_inner, L)
        x = self.conv1d(x)[:, :, :residual.shape[1]]
        x = x.transpose(1, 2)  # (B, L, D_inner)
        x = self.act(x)

        # Gate
        x = x * self.act(z)
        x = self.out_proj(x)
        return x + residual


class SDNetMamba(nn.Module):
    """5x5 grid -> 25 tokens -> Mamba sequence modeling."""
    def __init__(self, in_channels=53, d_model=64, n_layers=2,
                 n_stations=10, embed_dim=16):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 25, d_model) * 0.02)
        self.layers = nn.ModuleList([SimpleMambaBlock(d_model) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.station_embed = nn.Embedding(n_stations, embed_dim)
        self.head = nn.Sequential(
            nn.Linear(d_model + embed_dim, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1),
        )

    def forward(self, x, station_id):
        B = x.shape[0]
        # (B, 53, 5, 5) -> (B, 25, 53)
        x = x.flatten(2).transpose(1, 2)
        x = self.input_proj(x) + self.pos_embed

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x).mean(dim=1)  # (B, d_model)
        se = self.station_embed(station_id)
        return self.head(torch.cat([x, se], 1)).squeeze(-1)


# ============================================================
# 3. SDNet-KAN (Kolmogorov-Arnold Network, self-contained)
# ============================================================
class KANLinear(nn.Module):
    """B-spline based learnable activation per edge."""
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        # Grid for B-splines
        h = 2.0 / grid_size
        grid = torch.linspace(-1 - h * spline_order, 1 + h * spline_order,
                              grid_size + 2 * spline_order + 1)
        self.register_buffer('grid', grid)

        # Spline weights
        self.spline_weight = nn.Parameter(
            torch.randn(out_features, in_features, grid_size + spline_order) * 0.1
        )
        # Base linear
        self.base_weight = nn.Parameter(
            torch.empty(out_features, in_features).uniform_(-1/math.sqrt(in_features),
                                                             1/math.sqrt(in_features))
        )
        self.base_bias = nn.Parameter(torch.zeros(out_features))

    def b_spline_basis(self, x):
        """Compute B-spline basis values. x: (*, in_features)"""
        x = x.unsqueeze(-1)  # (*, in, 1)
        grid = self.grid  # (G,)
        bases = ((x >= grid[:-1]) & (x < grid[1:])).float()

        for k in range(1, self.spline_order + 1):
            left_num = x - grid[:-(k + 1)]
            left_den = grid[k:-1] - grid[:-(k + 1)]
            right_num = grid[k + 1:] - x
            right_den = grid[k + 1:] - grid[1:-k]

            left = left_num / (left_den + 1e-8) * bases[:, :, :-1]
            right = right_num / (right_den + 1e-8) * bases[:, :, 1:]
            bases = left + right

        return bases  # (*, in_features, grid_size + spline_order)

    def forward(self, x):
        # Base
        base_out = F.linear(F.silu(x), self.base_weight, self.base_bias)
        # Spline
        spline_basis = self.b_spline_basis(x)  # (B, in, n_basis)
        # einsum: (B, in, n_basis), (out, in, n_basis) -> (B, out)
        spline_out = torch.einsum('bik,oik->bo', spline_basis, self.spline_weight)
        return base_out + spline_out


class SDNetKAN(nn.Module):
    """CNN feature extraction + KAN head."""
    def __init__(self, in_channels=53, n_stations=10, embed_dim=16):
        super().__init__()
        # Use a small CNN to reduce dimensionality first
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1), nn.BatchNorm2d(64), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.station_embed = nn.Embedding(n_stations, embed_dim)
        # KAN layers instead of MLP
        feat_dim = 64 + embed_dim  # 80
        self.kan1 = KANLinear(feat_dim, 32, grid_size=5)
        self.kan2 = KANLinear(32, 1, grid_size=5)

    def forward(self, x, station_id):
        feat = self.cnn(x).flatten(1)
        se = self.station_embed(station_id)
        x = torch.cat([feat, se], 1)
        x = self.kan1(x)
        x = self.kan2(x)
        return x.squeeze(-1)


# ============================================================
# 4. SDNet-UNet (Encoder-Decoder with skip connections)
# ============================================================
class SDNetUNet(nn.Module):
    """U-Net style for 5x5 spatial mapping."""
    def __init__(self, in_channels=53, n_stations=10, embed_dim=16):
        super().__init__()
        # Encoder
        self.enc1 = self._block(in_channels, 64)
        self.enc2 = self._block(64, 128)
        # Bottleneck
        self.bottleneck = self._block(128, 256)
        # Decoder
        self.dec1 = self._block(256 + 128, 128)
        self.dec2 = self._block(128 + 64, 64)
        # Output
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.station_embed = nn.Embedding(n_stations, embed_dim)
        self.head = nn.Sequential(
            nn.Linear(64 + embed_dim, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def _block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
        )

    def forward(self, x, station_id):
        e1 = self.enc1(x)      # (B,64,5,5)
        e2 = self.enc2(e1)     # (B,128,5,5)
        b = self.bottleneck(e2)  # (B,256,5,5)
        d1 = self.dec1(torch.cat([b, e2], 1))   # (B,128,5,5)
        d2 = self.dec2(torch.cat([d1, e1], 1))   # (B,64,5,5)
        feat = self.pool(d2).flatten(1)
        se = self.station_embed(station_id)
        return self.head(torch.cat([feat, se], 1)).squeeze(-1)


# ============================================================
# 5. SDNet-ConvNeXt (Modernized CNN)
# ============================================================
class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, expand=4):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)  # 5 for 5x5 input
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, expand * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(expand * dim, dim)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # BCHW -> BHWC
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # BHWC -> BCHW
        return residual + x


class SDNetConvNeXt(nn.Module):
    def __init__(self, in_channels=53, dims=(64, 128), depths=(2, 2),
                 n_stations=10, embed_dim=16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], 3, padding=1),
            nn.BatchNorm2d(dims[0]),
        )
        # Stage 1
        self.stage1 = nn.Sequential(*[ConvNeXtBlock(dims[0]) for _ in range(depths[0])])
        # Transition
        self.trans = nn.Sequential(
            nn.Conv2d(dims[0], dims[1], 1), nn.BatchNorm2d(dims[1]),
        )
        # Stage 2
        self.stage2 = nn.Sequential(*[ConvNeXtBlock(dims[1]) for _ in range(depths[1])])

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.station_embed = nn.Embedding(n_stations, embed_dim)
        self.head = nn.Sequential(
            nn.Linear(dims[1] + embed_dim, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1),
        )

    def forward(self, x, station_id):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans(x)
        x = self.stage2(x)
        feat = self.pool(x).flatten(1)
        se = self.station_embed(station_id)
        return self.head(torch.cat([feat, se], 1)).squeeze(-1)


# ============================================================
# Factory
# ============================================================
MODEL_REGISTRY = {
    'cnn': SDNetCNN,
    'mamba': SDNetMamba,
    'kan': SDNetKAN,
    'unet': SDNetUNet,
    'convnext': SDNetConvNeXt,
}

def get_model(name, **kwargs):
    return MODEL_REGISTRY[name](**kwargs)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
