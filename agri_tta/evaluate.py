import torch
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_model(model, test_loader, device):
    """评估模型"""
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            pred = model(x).cpu().numpy()
            all_preds.append(pred)
            all_targets.append(y.numpy())

    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # 计算指标（针对第一个变量Ta）
    p = preds[:, :, 0].flatten()
    t = targets[:, :, 0].flatten()

    # 过滤NaN
    mask = ~(np.isnan(p) | np.isnan(t))
    p, t = p[mask], t[mask]

    mse = mean_squared_error(t, p)
    mae = mean_absolute_error(t, p)
    rmse = np.sqrt(mse)
    r2 = r2_score(t, p) if len(t) > 1 else 0

    return {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'R2': r2}
