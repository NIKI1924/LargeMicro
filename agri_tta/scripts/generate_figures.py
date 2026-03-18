#!/usr/bin/env python3
"""
论文第四章全部图表生成
每张图: 学术风格(academic) + 彩色风格(color)
输出: PNG(300dpi) + PDF(矢量)
"""

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.ticker as ticker

# 中文支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
DATA_DIR = os.path.join(BASE_DIR, 'results/figure_data')
RESULT_DIR = os.path.join(BASE_DIR, 'results')
FIG_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# 加载数据
manifest = pd.read_csv(os.path.join(DATA_DIR, 'manifest.csv'))
grid = pd.read_csv(os.path.join(DATA_DIR, 'grid_search', 'grid_results.csv'))
baseline = pd.read_csv(os.path.join(RESULT_DIR, 'baseline_summary.csv'))

# 颜色方案
C_ACADEMIC = {
    'Base': '#333333', 'RevIN': '#888888',
    'TAFAS': '#555555', 'DynaTTA': '#AAAAAA', 'AgriTTA': '#000000'
}
C_COLOR = {
    'Base': '#6c757d', 'RevIN': '#fd7e14',
    'TAFAS': '#0d6efd', 'DynaTTA': '#198754', 'AgriTTA': '#dc3545'
}
MODELS = ['iTransformer', 'PatchTST', 'TimeMixer']
SC_NAMES = {'A': '场景A: 跨时段', 'B': '场景B: 跨站点', 'C': '场景C: 极端天气'}


def save_fig(fig, name):
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(FIG_DIR, f'{name}.{ext}'),
                    dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  Saved: {name}', flush=True)


# ============================================================
# 图4-1: Baseline模型性能 (折线+置信区间)
# ============================================================
def plot_fig41():
    print('\n图4-1: Baseline模型性能', flush=True)
    bl_full = pd.read_csv(os.path.join(RESULT_DIR, 'baseline_results.csv'))
    models_plot = ['TimeMixer', 'PatchTST', 'iTransformer', 'DLinear', 'TimesNet']
    horizons = [24, 48, 96, 336]

    for style, colors, suffix in [
        ('academic', ['#000000','#444444','#777777','#AAAAAA','#CCCCCC'], 'academic'),
        ('color', ['#dc3545','#0d6efd','#198754','#fd7e14','#6f42c1'], 'color')
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, model in enumerate(models_plot):
            means, stds = [], []
            for h in horizons:
                rows = bl_full[(bl_full['model']==model) & (bl_full['horizon']==h)]
                means.append(rows['MSE'].mean())
                stds.append(rows['MSE'].std())
            means, stds = np.array(means), np.array(stds)
            ax.plot(horizons, means, 'o-', color=colors[i], label=model, linewidth=2, markersize=6)
            ax.fill_between(horizons, means-stds, means+stds, alpha=0.15, color=colors[i])

        ax.set_xlabel('预测窗口 (步长, 30min/步)', fontsize=12)
        ax.set_ylabel('MSE (标准化空间)', fontsize=12)
        ax.set_xticks(horizons)
        ax.set_xticklabels(['24\n(12h)', '48\n(24h)', '96\n(48h)', '336\n(7d)'])
        ax.legend(fontsize=10, frameon=True)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
        fig.tight_layout()
        save_fig(fig, f'fig4-1_baseline_{suffix}')


# ============================================================
# 图4-2: 超参数网格搜索热力图
# ============================================================
def plot_fig42():
    print('\n图4-2: 超参数热力图', flush=True)
    pivot = grid.groupby(['gate', 'lr'])['MSE'].mean().reset_index()
    gates = sorted(pivot['gate'].unique())
    lrs = sorted(pivot['lr'].unique())

    # 计算改进率 (vs Base MSE=0.4161)
    base_mse = 0.4161
    mat = np.zeros((len(gates), len(lrs)))
    for i, g in enumerate(gates):
        for j, l in enumerate(lrs):
            row = pivot[(pivot['gate']==g) & (pivot['lr']==l)]
            if len(row) > 0:
                mat[i, j] = (base_mse - row['MSE'].values[0]) / base_mse * 100

    for style, cmap, suffix in [
        ('academic', 'Greys', 'academic'),
        ('color', 'RdYlGn', 'color')
    ]:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        im = ax.imshow(mat, cmap=cmap, aspect='auto', vmin=-5, vmax=45)

        ax.set_xticks(range(len(lrs)))
        ax.set_xticklabels([f'{l:.0e}' for l in lrs], fontsize=10)
        ax.set_yticks(range(len(gates)))
        ax.set_yticklabels([f'{g:.2f}' for g in gates], fontsize=10)
        ax.set_xlabel('学习率 (lr)', fontsize=12)
        ax.set_ylabel('门控初始值 (init_gate)', fontsize=12)

        # 标注数值
        for i in range(len(gates)):
            for j in range(len(lrs)):
                val = mat[i, j]
                color = 'white' if val > 25 else 'black'
                ax.text(j, i, f'{val:.1f}%', ha='center', va='center',
                        fontsize=9, fontweight='bold', color=color)

        cbar = fig.colorbar(im, ax=ax, label='改进率 vs Base (%)')
        fig.tight_layout()
        save_fig(fig, f'fig4-2_hparam_{suffix}')


# ============================================================
# 图4-3: 消融瀑布图
# ============================================================
def plot_fig43():
    print('\n图4-3: 消融瀑布图', flush=True)
    ablation = pd.read_csv(os.path.join(RESULT_DIR, 'scenarios', 'ablation_results.csv'))

    abl_names = ['A_Base', 'B_+GCM默认', 'C_+优化参数', 'D_+预适应']
    labels = ['Base\n(无TTA)', '+GCM\n(默认参数)', '+优化参数\n(gate/lr)', '+预适应\n(AgriTTA)']

    for style, model_colors, suffix in [
        ('academic', ['#333333','#666666','#999999'], 'academic'),
        ('color', ['#0d6efd','#198754','#dc3545'], 'color')
    ]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        x = np.arange(len(abl_names))
        width = 0.25

        for mi, model in enumerate(MODELS):
            vals = []
            for abl in abl_names:
                rows = ablation[(ablation['model']==model) & (ablation['ablation']==abl)]
                vals.append(rows['MSE'].mean() if len(rows)>0 else 0)
            ax.bar(x + (mi-1)*width, vals, width, label=model,
                   color=model_colors[mi], edgecolor='white', linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel('MSE (标准化空间)', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, axis='y', alpha=0.3)

        # 标注增量
        avg_vals = []
        for abl in abl_names:
            rows = ablation[ablation['ablation']==abl]
            avg_vals.append(rows['MSE'].mean())

        for i in range(1, len(avg_vals)):
            delta = (avg_vals[i-1] - avg_vals[i]) / avg_vals[0] * 100
            if abs(delta) > 0.5:
                y_pos = max(avg_vals[i-1], avg_vals[i]) + 0.01
                ax.annotate(f'{delta:+.1f}%', xy=(i, y_pos), fontsize=9,
                            ha='center', fontweight='bold',
                            color='#dc3545' if style=='color' else '#333333')

        fig.tight_layout()
        save_fig(fig, f'fig4-3_ablation_{suffix}')


# ============================================================
# 图4-4: 三场景主结果 (柱+逐站散点)
# ============================================================
def plot_fig44():
    print('\n图4-4: 三场景×方法对比', flush=True)
    methods = ['RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']

    # 计算改进率
    # AgriTTA场景C用ablation数据
    ablation = pd.read_csv(os.path.join(RESULT_DIR, 'scenarios', 'ablation_results.csv'))

    for style, colors, suffix in [
        ('academic', ['#999999','#666666','#AAAAAA','#333333'], 'academic'),
        ('color', ['#fd7e14','#0d6efd','#198754','#dc3545'], 'color')
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=False)

        for si, sc_key in enumerate(['A', 'B', 'C']):
            ax = axes[si]
            x = np.arange(len(methods))
            width = 0.6

            means = []
            scatter_data = []
            for method in methods:
                if method == 'AgriTTA' and sc_key == 'C':
                    # Use ablation D
                    base_rows = ablation[ablation['ablation']=='A_Base']
                    agri_rows = ablation[ablation['ablation']=='D_+预适应']
                    station_imps = []
                    for station in ablation['station'].unique():
                        b = base_rows[base_rows['station']==station]['MSE'].values
                        a = agri_rows[agri_rows['station']==station]['MSE'].values
                        if len(b)>0 and len(a)>0:
                            for bm, am in zip(
                                base_rows[(base_rows['station']==station)].groupby(
                                    base_rows['model'])['MSE'].mean(),
                                agri_rows[(agri_rows['station']==station)].groupby(
                                    agri_rows['model'])['MSE'].mean()
                            ):
                                pass
                    # Simpler: per model average
                    imps = []
                    for model in MODELS:
                        b = ablation[(ablation['model']==model)&(ablation['ablation']=='A_Base')]['MSE']
                        a = ablation[(ablation['model']==model)&(ablation['ablation']=='D_+预适应')]['MSE']
                        for bs, as_ in zip(b.values, a.values):
                            imps.append((bs - as_) / bs * 100)
                    means.append(np.mean(imps))
                    scatter_data.append(imps)
                else:
                    imps = []
                    for model in MODELS:
                        sc_data = manifest[manifest['scenario']==sc_key]
                        base_rows = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]
                        method_rows = sc_data[(sc_data['model']==model)&(sc_data['method']==method)]
                        for station in base_rows['station'].unique():
                            b = base_rows[base_rows['station']==station]['MSE'].values
                            m = method_rows[method_rows['station']==station]['MSE'].values
                            if len(b)>0 and len(m)>0:
                                imps.append((b[0]-m[0])/b[0]*100)
                    means.append(np.mean(imps) if imps else 0)
                    scatter_data.append(imps)

            bars = ax.bar(x, means, width, color=colors, edgecolor='white', linewidth=0.5, alpha=0.8)

            # 叠加散点
            for i, pts in enumerate(scatter_data):
                if pts:
                    jitter = np.random.normal(0, 0.08, len(pts))
                    ax.scatter(x[i] + jitter, pts, s=15, color=colors[i],
                              edgecolor='black', linewidth=0.3, alpha=0.6, zorder=3)

            ax.set_xticks(x)
            ax.set_xticklabels(methods, fontsize=9)
            ax.set_title(SC_NAMES[sc_key], fontsize=11, fontweight='bold')
            ax.axhline(y=0, color='black', linewidth=0.8, linestyle='-')
            ax.set_ylabel('改进率 (%)' if si==0 else '', fontsize=11)
            ax.grid(True, axis='y', alpha=0.3)

        fig.tight_layout()
        save_fig(fig, f'fig4-4_scenarios_{suffix}')


# ============================================================
# 图4-5: 逐站×逐方法热力图
# ============================================================
def plot_fig45():
    print('\n图4-5: 逐站热力图', flush=True)
    methods = ['RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']
    ablation = pd.read_csv(os.path.join(RESULT_DIR, 'scenarios', 'ablation_results.csv'))

    for style, cmap, suffix in [
        ('academic', 'RdGy_r', 'academic'),
        ('color', 'RdYlGn', 'color')
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(16, 6))

        for si, sc_key in enumerate(['A', 'B', 'C']):
            ax = axes[si]
            sc_data = manifest[manifest['scenario']==sc_key]
            stations = sorted(sc_data['station'].unique())
            n_stations = len(stations)

            mat = np.full((len(methods), n_stations), np.nan)
            for mi, method in enumerate(methods):
                for sj, station in enumerate(stations):
                    if method == 'AgriTTA' and sc_key == 'C':
                        # Use ablation
                        b_all = ablation[(ablation['station']==station)&(ablation['ablation']=='A_Base')]['MSE'].mean()
                        a_all = ablation[(ablation['station']==station)&(ablation['ablation']=='D_+预适应')]['MSE'].mean()
                        if b_all > 0:
                            mat[mi, sj] = (b_all - a_all) / b_all * 100
                    else:
                        b = sc_data[(sc_data['station']==station)&(sc_data['method']=='Base')]['MSE'].mean()
                        m = sc_data[(sc_data['station']==station)&(sc_data['method']==method)]['MSE'].mean()
                        if b > 0:
                            mat[mi, sj] = (b - m) / b * 100

            vmax = max(abs(np.nanmin(mat)), abs(np.nanmax(mat)))
            vmax = min(vmax, 60)
            im = ax.imshow(mat, cmap=cmap, aspect='auto', vmin=-vmax, vmax=vmax)

            ax.set_xticks(range(n_stations))
            ax.set_xticklabels(stations, fontsize=8, rotation=45, ha='right')
            ax.set_yticks(range(len(methods)))
            ax.set_yticklabels(methods, fontsize=9)
            ax.set_title(SC_NAMES[sc_key], fontsize=10, fontweight='bold')

            # 标注数值
            for mi in range(len(methods)):
                for sj in range(n_stations):
                    v = mat[mi, sj]
                    if not np.isnan(v):
                        color = 'white' if abs(v) > vmax*0.6 else 'black'
                        ax.text(sj, mi, f'{v:.0f}', ha='center', va='center',
                                fontsize=7, color=color)

            fig.colorbar(im, ax=ax, shrink=0.8, label='改进率(%)')

        fig.tight_layout()
        save_fig(fig, f'fig4-5_station_heatmap_{suffix}')


# ============================================================
# 图4-6: 极端天气预测时序案例
# ============================================================
def plot_fig46():
    print('\n图4-6: 预测时序案例', flush=True)
    from tta.utils import load_norm_params
    norm_params = load_norm_params(os.path.join(BASE_DIR, 'data/normalization_params.json'))
    ta_mean, ta_std = norm_params['Ta']['mean'], norm_params['Ta']['std']

    # 选 TimeMixer × 安寨 (改进率最高的站之一)
    station, model = '安寨', 'TimeMixer'
    pred_dir = os.path.join(DATA_DIR, 'predictions')

    base_data = np.load(os.path.join(pred_dir, f'C_{model}_{station}_Base.npz'))
    agri_data = np.load(os.path.join(pred_dir, f'C_{model}_{station}_AgriTTA.npz'))

    true_vals = base_data['true'][:, :, 0] * ta_std + ta_mean  # [N, H] 反标准化
    base_pred = base_data['pred'][:, :, 0] * ta_std + ta_mean
    agri_pred = agri_data['pred'][:, :, 0] * ta_std + ta_mean

    # 选一段连续的极端高温事件 (找温度最高的区域)
    mean_temps = true_vals.mean(axis=1)
    peak_idx = np.argmax(mean_temps)
    # 取 peak 附近20个样本
    start = max(0, peak_idx - 10)
    end = min(len(true_vals), start + 20)

    # 拼接成连续时序 (用第一个预测步)
    t_true = true_vals[start:end, 0]
    t_base = base_pred[start:end, 0]
    t_agri = agri_pred[start:end, 0]
    x_axis = np.arange(len(t_true)) * 0.5  # 小时

    for style, suffix in [('academic', 'academic'), ('color', 'color')]:
        fig, ax = plt.subplots(figsize=(10, 4.5))

        if style == 'color':
            ax.plot(x_axis, t_true, 'k-', linewidth=2, label='观测值', zorder=3)
            ax.plot(x_axis, t_base, '--', color='#6c757d', linewidth=1.5, label='Base', alpha=0.8)
            ax.plot(x_axis, t_agri, '-', color='#dc3545', linewidth=1.5, label='AgriTTA', alpha=0.9)
            # 高温区域标红
            ax.axhspan(35, max(t_true.max(), 42), alpha=0.1, color='red', label='高温阈值(>35°C)')
            ax.axhline(y=35, color='red', linestyle=':', alpha=0.5)
        else:
            ax.plot(x_axis, t_true, 'k-', linewidth=2, label='观测值', zorder=3)
            ax.plot(x_axis, t_base, '--', color='#888888', linewidth=1.5, label='Base')
            ax.plot(x_axis, t_agri, '-', color='#333333', linewidth=1.5, label='AgriTTA')
            ax.axhline(y=35, color='gray', linestyle=':', alpha=0.5)

        ax.set_xlabel('时间 (小时)', fontsize=12)
        ax.set_ylabel('温度 (°C)', fontsize=12)
        ax.legend(fontsize=10, loc='lower right')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        save_fig(fig, f'fig4-6_prediction_case_{suffix}')


# ============================================================
# 图4-7: 预适应收敛曲线
# ============================================================
def plot_fig47():
    print('\n图4-7: 预适应收敛曲线', flush=True)
    dyn_dir = os.path.join(DATA_DIR, 'adaptation_dynamics')

    for style, suffix in [('academic', 'academic'), ('color', 'color')]:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))

        model_colors_a = ['#000000', '#555555', '#AAAAAA']
        model_colors_c = ['#dc3545', '#0d6efd', '#198754']
        mcolors = model_colors_c if style == 'color' else model_colors_a

        for si, sc_key in enumerate(['A', 'B', 'C']):
            ax = axes[si]
            sc = {'A': '跨时段', 'B': '跨站点', 'C': '极端天气'}

            for mi, model in enumerate(MODELS):
                # 收集该场景所有站的AgriTTA dynamics
                all_losses = {}
                stations_list = []
                if sc_key == 'A':
                    stations_list = ['实验站', '王庄', '育苗园', '槐桥', '南里岳']
                elif sc_key == 'B':
                    stations_list = ['槐桥', '南里岳', '安寨']
                elif sc_key == 'C':
                    stations_list = ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
                                     '安寨', '白寨', '大河道', '侯村', '依庄']

                epoch_losses = []
                for station in stations_list:
                    fpath = os.path.join(dyn_dir, f'{sc_key}_{model}_{station}_AgriTTA.json')
                    if os.path.exists(fpath):
                        with open(fpath) as f:
                            dyn = json.load(f)
                        if dyn['pre_adapt_loss']:
                            losses = [d['loss'] for d in dyn['pre_adapt_loss']]
                            epoch_losses.append(losses)

                if epoch_losses:
                    # Pad to same length
                    max_len = max(len(l) for l in epoch_losses)
                    for l in epoch_losses:
                        while len(l) < max_len:
                            l.append(l[-1])
                    arr = np.array(epoch_losses)
                    mean_loss = arr.mean(axis=0)
                    std_loss = arr.std(axis=0)
                    epochs = np.arange(1, len(mean_loss)+1)

                    ax.plot(epochs, mean_loss, 'o-', color=mcolors[mi], label=model,
                            linewidth=1.5, markersize=4)
                    ax.fill_between(epochs, mean_loss-std_loss, mean_loss+std_loss,
                                    alpha=0.15, color=mcolors[mi])

            ax.set_xlabel('预适应轮次', fontsize=11)
            ax.set_ylabel('Loss' if si==0 else '', fontsize=11)
            ax.set_title(f'{SC_NAMES[sc_key]}', fontsize=10, fontweight='bold')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.set_xticks(range(1, 6))

        fig.tight_layout()
        save_fig(fig, f'fig4-7_convergence_{suffix}')


# ============================================================
# 图4-8: 方法排名棒棒糖图
# ============================================================
def plot_fig48():
    print('\n图4-8: 方法排名', flush=True)
    # 最终排名数据
    ranking = {
        'AgriTTA': {'avg': 13.52, 'A': 4.0, 'B': 3.9, 'C': 32.7},
        'DynaTTA': {'avg': 0.36, 'A': 0.2, 'B': 0.8, 'C': 0.1},
        'TAFAS': {'avg': 0.29, 'A': 0.1, 'B': 0.8, 'C': 0.0},
        'RevIN': {'avg': -49.06, 'A': -37.1, 'B': -128.4, 'C': 18.2},
    }

    methods = list(ranking.keys())
    avgs = [ranking[m]['avg'] for m in methods]

    for style, suffix in [('academic', 'academic'), ('color', 'color')]:
        fig, ax = plt.subplots(figsize=(8, 4))
        y_pos = np.arange(len(methods))

        if style == 'color':
            colors = ['#dc3545', '#198754', '#0d6efd', '#fd7e14']
        else:
            colors = ['#333333', '#666666', '#999999', '#BBBBBB']

        # 棒棒糖
        for i, (m, avg) in enumerate(zip(methods, avgs)):
            ax.plot([0, avg], [i, i], color=colors[i], linewidth=2.5, zorder=2)
            ax.plot(avg, i, 'o', color=colors[i], markersize=12, zorder=3)
            # 标注数值
            offset = 1.5 if avg > 0 else -4
            ax.text(avg + offset, i, f'{avg:+.1f}%', va='center', fontsize=10, fontweight='bold')

        ax.set_yticks(y_pos)
        ax.set_yticklabels(methods, fontsize=11)
        ax.axvline(x=0, color='black', linewidth=0.8)
        ax.set_xlabel('平均改进率 vs Base (%)', fontsize=12)
        ax.grid(True, axis='x', alpha=0.3)
        ax.set_xlim(left=min(avgs)-10, right=max(avgs)+5)
        ax.invert_yaxis()
        fig.tight_layout()
        save_fig(fig, f'fig4-8_ranking_{suffix}')


# ============================================================
# Main
# ============================================================
def main():
    print('='*60, flush=True)
    print('论文图表生成', flush=True)
    print(f'输出目录: {FIG_DIR}', flush=True)
    print('='*60, flush=True)

    plot_fig41()
    plot_fig42()
    plot_fig43()
    plot_fig44()
    plot_fig45()
    plot_fig46()
    plot_fig47()
    plot_fig48()

    # 列出所有生成的文件
    print('\n' + '='*60, flush=True)
    print('生成的文件:', flush=True)
    for f in sorted(os.listdir(FIG_DIR)):
        size = os.path.getsize(os.path.join(FIG_DIR, f))
        print(f'  {f} ({size/1024:.0f} KB)', flush=True)
    print('='*60, flush=True)

if __name__ == '__main__':
    main()
