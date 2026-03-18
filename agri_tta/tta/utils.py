"""TTA工具函数"""

import torch
import numpy as np
import json
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_predictions(preds, targets, target_var_idx=0):
    """
    计算预测指标
    Args:
        preds: [N, H, D] numpy array
        targets: [N, H, D] numpy array
        target_var_idx: 目标变量索引（默认0=Ta）
    Returns:
        dict with MSE, MAE, RMSE, R2
    """
    p = preds[:, :, target_var_idx].flatten()
    t = targets[:, :, target_var_idx].flatten()

    mask = ~(np.isnan(p) | np.isnan(t))
    p, t = p[mask], t[mask]

    mse = mean_squared_error(t, p)
    mae = mean_absolute_error(t, p)
    rmse = np.sqrt(mse)
    r2 = r2_score(t, p) if len(t) > 1 else 0.0

    return {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'R2': r2}


def evaluate_with_denorm(preds, targets, norm_params, target_var='Ta', target_var_idx=0):
    """
    反标准化后计算真实尺度的指标
    """
    mean = norm_params[target_var]['mean']
    std = norm_params[target_var]['std']

    p = preds[:, :, target_var_idx].flatten() * std + mean
    t = targets[:, :, target_var_idx].flatten() * std + mean

    mask = ~(np.isnan(p) | np.isnan(t))
    p, t = p[mask], t[mask]

    mse = mean_squared_error(t, p)
    mae = mean_absolute_error(t, p)
    rmse = np.sqrt(mse)
    r2 = r2_score(t, p) if len(t) > 1 else 0.0

    return {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'R2': r2}


def load_norm_params(path):
    """加载归一化参数"""
    with open(path, 'r') as f:
        return json.load(f)


def collect_predictions(model, dataloader, device):
    """
    批量收集模型预测（用于Base/RevIN等非在线方法）
    Returns:
        preds: [N, H, D] numpy
        targets: [N, H, D] numpy
    """
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            pred = model(x).cpu().numpy()
            all_preds.append(pred)
            all_targets.append(y.numpy())

    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    return preds, targets


def collect_predictions_online(model, dataloader, device, adapt_every=1):
    """
    在线评估：predict-then-adapt协议

    流程（对每个batch）：
    1. 用当前模型状态预测（eval模式，no_grad）
    2. 记录预测结果
    3. 用该batch的真值更新模型（adapt）

    这样每个batch的预测反映的是"尚未见过该batch真值"的模型状态，
    是公平的在线评估。

    Args:
        model: 带adapt()方法的TTA模型
        dataloader: 测试集DataLoader（不shuffle）
        device: 计算设备
        adapt_every: 每隔几个batch进行一次adapt
    Returns:
        preds: [N, H, D] numpy
        targets: [N, H, D] numpy
    """
    all_preds = []
    all_targets = []

    # 用于累积adapt数据
    adapt_x_buf = []
    adapt_y_buf = []

    for i, (x, y) in enumerate(dataloader):
        x_dev = x.to(device)
        y_dev = y.to(device)

        # Step 1: 用当前模型预测（不更新）
        model.eval()
        with torch.no_grad():
            pred = model(x_dev).cpu().numpy()
        all_preds.append(pred)
        all_targets.append(y.numpy())

        # Step 2: 累积数据
        adapt_x_buf.append(x_dev)
        adapt_y_buf.append(y_dev)

        # Step 3: 周期性adapt
        if (i + 1) % adapt_every == 0 and hasattr(model, 'adapt'):
            # 合并缓冲区数据
            ax = torch.cat(adapt_x_buf, dim=0)
            ay = torch.cat(adapt_y_buf, dim=0)

            # 如果数据太大，随机采样一个子集
            max_adapt_samples = 1024
            if ax.shape[0] > max_adapt_samples:
                idx = torch.randperm(ax.shape[0])[:max_adapt_samples]
                ax = ax[idx]
                ay = ay[idx]

            model.adapt(ax, ay)

            # 清空缓冲区
            adapt_x_buf = []
            adapt_y_buf = []

    # 处理剩余缓冲区
    if adapt_x_buf and hasattr(model, 'adapt'):
        ax = torch.cat(adapt_x_buf, dim=0)
        ay = torch.cat(adapt_y_buf, dim=0)
        model.adapt(ax, ay)

    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    return preds, targets


def format_results_table(results_list):
    """格式化结果为表格字符串"""
    header = f"{'Model':<15} {'Station':<10} {'Horizon':<8} {'Method':<10} {'MSE':<10} {'MAE':<10} {'RMSE':<10} {'R2':<10}"
    lines = [header, '-' * len(header)]
    for r in results_list:
        line = f"{r['model']:<15} {r['station']:<10} {r['horizon']:<8} {r['method']:<10} {r['MSE']:<10.4f} {r['MAE']:<10.4f} {r['RMSE']:<10.4f} {r['R2']:<10.4f}"
        lines.append(line)
    return '\n'.join(lines)
