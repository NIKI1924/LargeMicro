"""
Swin Transformer backbone for SDNet.
Input: (B, C, 5, 5) ERA5 patch + station_id -> (B,) scalar prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """Project each spatial pixel into embedding space (patch_size=1)."""
    def __init__(self, in_channels=53, embed_dim=96):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: (B, C, 5, 5) -> (B, embed_dim, 5, 5) -> (B, 25, embed_dim)
        x = self.proj(x).flatten(2).transpose(1, 2)
        return self.norm(x)


class SwinBlock(nn.Module):
    """Transformer block with full self-attention (no windowing for 5x5)."""
    def __init__(self, dim, num_heads=4, mlp_ratio=4., drop=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.drop1 = nn.Dropout(drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        # Pre-norm self-attention
        x_norm = self.norm1(x)
        x = x + self.drop1(self.attn(x_norm, x_norm, x_norm)[0])
        # Pre-norm MLP
        x = x + self.mlp(self.norm2(x))
        return x


class SDNetSwin(nn.Module):
    """Swin Transformer for spatial downscaling.

    Architecture:
        PatchEmbed(C -> swin_dim) + learnable pos_embed
        -> N x SwinBlock (full attention over 25 tokens)
        -> LayerNorm -> global mean pool
        -> concat station_embed -> MLP head -> scalar

    Args:
        in_channels: input channels (53/54/55/56)
        n_stations: number of weather stations
        embed_dim: station embedding dimension
        swin_dim: transformer hidden dimension
        depth: number of transformer blocks
        num_heads: attention heads
        mlp_ratio: MLP expansion ratio
        drop: dropout rate
        use_embed: whether to use station embedding
    """
    def __init__(self, in_channels=53, n_stations=10, embed_dim=16,
                 swin_dim=96, depth=2, num_heads=4, mlp_ratio=4.,
                 drop=0.1, use_embed=True):
        super().__init__()
        self.use_embed = use_embed

        self.patch_embed = PatchEmbed(in_channels, swin_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, 25, swin_dim))

        self.blocks = nn.ModuleList([
            SwinBlock(swin_dim, num_heads, mlp_ratio, drop)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(swin_dim)

        if use_embed:
            self.station_embed = nn.Embedding(n_stations, embed_dim)

        head_in = swin_dim + (embed_dim if use_embed else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, 64),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, station_id):
        # Patch embed + position
        x = self.patch_embed(x) + self.pos_embed   # (B, 25, swin_dim)

        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)

        # Global average pool
        x = self.norm(x).mean(dim=1)               # (B, swin_dim)

        # Station embedding (optional)
        if self.use_embed:
            se = self.station_embed(station_id)     # (B, embed_dim)
            x = torch.cat([x, se], dim=1)

        return self.head(x).squeeze(-1)             # (B,)
