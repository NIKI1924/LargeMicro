import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class DLinear(nn.Module):
    """DLinear: 简单线性分解模型"""
    def __init__(self, input_dim, seq_len, pred_len):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_dim = input_dim

        self.linear_trend = nn.Linear(seq_len, pred_len)
        self.linear_seasonal = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        # 简单移动平均分解
        mean = x.mean(dim=1, keepdim=True)
        seasonal = x - mean
        trend = mean.expand(-1, self.seq_len, -1)

        # 分别预测
        trend_out = self.linear_trend(trend.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal_out = self.linear_seasonal(seasonal.permute(0, 2, 1)).permute(0, 2, 1)

        return trend_out + seasonal_out


class PatchTST(nn.Module):
    """PatchTST: Patch化时序Transformer"""
    def __init__(self, input_dim, seq_len, pred_len, patch_len=16, stride=8, d_model=128, n_heads=8, n_layers=3, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.patch_len = patch_len
        self.stride = stride

        # 计算patch数量
        self.num_patches = (seq_len - patch_len) // stride + 1

        # Patch embedding
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model*4, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # 输出层
        self.head = nn.Linear(d_model * self.num_patches, pred_len)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        batch_size = x.shape[0]

        outputs = []
        for i in range(self.input_dim):
            xi = x[:, :, i]  # (batch, seq_len)

            # 创建patches
            patches = xi.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (batch, num_patches, patch_len)

            # Embed patches
            patches = self.patch_embed(patches) + self.pos_embed  # (batch, num_patches, d_model)

            # Transformer
            encoded = self.encoder(patches)  # (batch, num_patches, d_model)

            # 预测
            encoded_flat = encoded.reshape(batch_size, -1)  # (batch, num_patches * d_model)
            out = self.head(encoded_flat)  # (batch, pred_len)
            outputs.append(out.unsqueeze(-1))

        return torch.cat(outputs, dim=-1)  # (batch, pred_len, input_dim)


class iTransformer(nn.Module):
    """iTransformer: 变量独立token化"""
    def __init__(self, input_dim, seq_len, pred_len, d_model=128, n_heads=8, n_layers=3, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_dim = input_dim

        # 变量embedding（每个变量的时序作为一个token）
        self.var_embed = nn.Linear(seq_len, d_model)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model*4, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # 输出层
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        x = x.permute(0, 2, 1)  # (batch, input_dim, seq_len)

        # 变量embedding
        var_tokens = self.var_embed(x)  # (batch, input_dim, d_model)

        # Transformer
        encoded = self.encoder(var_tokens)  # (batch, input_dim, d_model)

        # 预测
        out = self.head(encoded)  # (batch, input_dim, pred_len)

        return out.permute(0, 2, 1)  # (batch, pred_len, input_dim)


class TimesNet(nn.Module):
    """TimesNet: 简化版2D时序建模"""
    def __init__(self, input_dim, seq_len, pred_len, d_model=64, n_layers=2, top_k=3):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.d_model = d_model
        self.top_k = top_k

        self.embed = nn.Linear(input_dim, d_model)

        # Inception块
        self.conv_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(d_model, d_model, kernel_size=(3, 3), padding=1),
                nn.BatchNorm2d(d_model),
                nn.ReLU(),
                nn.Conv2d(d_model, d_model, kernel_size=(3, 3), padding=1),
                nn.BatchNorm2d(d_model),
                nn.ReLU(),
            ) for _ in range(n_layers)
        ])

        self.head = nn.Linear(d_model * seq_len, pred_len * input_dim)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        batch_size = x.shape[0]

        # Embedding
        x = self.embed(x)  # (batch, seq_len, d_model)

        # 简化：直接用Conv1D模拟
        x = x.permute(0, 2, 1)  # (batch, d_model, seq_len)
        x = x.unsqueeze(-1)  # (batch, d_model, seq_len, 1)

        for conv in self.conv_layers:
            x = conv(x) + x  # 残差连接

        x = x.squeeze(-1)  # (batch, d_model, seq_len)
        x = x.reshape(batch_size, -1)  # (batch, d_model * seq_len)

        out = self.head(x)  # (batch, pred_len * input_dim)
        out = out.reshape(batch_size, self.pred_len, self.input_dim)

        return out


class FreTS(nn.Module):
    """FreTS: 频域MLP"""
    def __init__(self, input_dim, seq_len, pred_len, embed_dim=128, hidden_dim=256):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_dim = input_dim

        # 频域MLP
        self.freq_mlp = nn.Sequential(
            nn.Linear(seq_len // 2 + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, pred_len // 2 + 1)
        )

        self.out_proj = nn.Linear(input_dim, input_dim)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        batch_size = x.shape[0]

        outputs = []
        for i in range(self.input_dim):
            xi = x[:, :, i]  # (batch, seq_len)

            # FFT
            freq = torch.fft.rfft(xi, dim=1)  # (batch, seq_len//2+1) complex

            # MLP on magnitude
            mag = torch.abs(freq)
            phase = torch.angle(freq)

            # Predict future frequency
            mag_pred = self.freq_mlp(mag)  # (batch, pred_len//2+1)

            # 使用平均phase
            phase_pred = phase.mean(dim=1, keepdim=True).expand(-1, self.pred_len // 2 + 1)

            # IFFT
            freq_pred = mag_pred * torch.exp(1j * phase_pred)
            out = torch.fft.irfft(freq_pred, n=self.pred_len, dim=1)  # (batch, pred_len)

            outputs.append(out.unsqueeze(-1))

        return torch.cat(outputs, dim=-1)  # (batch, pred_len, input_dim)


class TimeMixer(nn.Module):
    """TimeMixer: 简化版多尺度混合"""
    def __init__(self, input_dim, seq_len, pred_len, d_model=64, n_layers=2):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_dim = input_dim

        self.embed = nn.Linear(input_dim, d_model)

        # 多尺度下采样
        self.down_sampling = nn.ModuleList([
            nn.AvgPool1d(kernel_size=2**i, stride=2**i) for i in range(3)
        ])

        # 混合层
        self.mixer = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model)
        )

        self.head = nn.Linear(d_model * seq_len, pred_len * input_dim)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        batch_size = x.shape[0]

        x = self.embed(x)  # (batch, seq_len, d_model)
        x = x.permute(0, 2, 1)  # (batch, d_model, seq_len)

        # 多尺度
        scales = []
        for down in self.down_sampling:
            s = down(x)
            # 上采样回原始长度
            s = F.interpolate(s, size=self.seq_len, mode='linear', align_corners=False)
            scales.append(s)

        # 拼接混合
        multi_scale = torch.cat(scales, dim=1)  # (batch, d_model*3, seq_len)
        multi_scale = multi_scale.permute(0, 2, 1)  # (batch, seq_len, d_model*3)

        mixed = self.mixer(multi_scale)  # (batch, seq_len, d_model)
        mixed = mixed.reshape(batch_size, -1)  # (batch, seq_len * d_model)

        out = self.head(mixed)  # (batch, pred_len * input_dim)
        out = out.reshape(batch_size, self.pred_len, self.input_dim)

        return out


def create_model(model_name, input_dim, seq_len, pred_len):
    """模型工厂"""
    if model_name == 'DLinear':
        return DLinear(input_dim, seq_len, pred_len)
    elif model_name == 'PatchTST':
        return PatchTST(input_dim, seq_len, pred_len, d_model=128, n_heads=8, n_layers=3)
    elif model_name == 'iTransformer':
        return iTransformer(input_dim, seq_len, pred_len, d_model=128, n_heads=8, n_layers=3)
    elif model_name == 'TimesNet':
        return TimesNet(input_dim, seq_len, pred_len, d_model=64, n_layers=2)
    elif model_name == 'FreTS':
        return FreTS(input_dim, seq_len, pred_len, embed_dim=128, hidden_dim=256)
    elif model_name == 'TimeMixer':
        return TimeMixer(input_dim, seq_len, pred_len, d_model=64, n_layers=2)
    else:
        raise ValueError(f"Unknown model: {model_name}")
