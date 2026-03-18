#!/usr/bin/env python3
"""
论文图表v2: 彩色PNG 300dpi
英文: Liberation Serif (≈Times New Roman)
中文: Noto Serif CJK SC (≈宋体) via FontProperties
"""

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
DATA_DIR = os.path.join(BASE_DIR, 'results/figure_data')
RESULT_DIR = os.path.join(BASE_DIR, 'results')
FIG_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# 字体设置: Liberation Serif + Noto Serif CJK SC
CJK_FONT = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.unicode_minus': False,
    'font.size': 11,
})
# 中文FontProperties (用于所有中文文本)
ZH = FontProperties(fname=CJK_FONT, size=11)
ZH_S = FontProperties(fname=CJK_FONT, size=10)  # small
ZH_T = FontProperties(fname=CJK_FONT, size=12)  # title
ZH_XS = FontProperties(fname=CJK_FONT, size=8)  # extra small

# 数据
manifest = pd.read_csv(os.path.join(DATA_DIR, 'manifest.csv'))
grid = pd.read_csv(os.path.join(DATA_DIR, 'grid_search', 'grid_results.csv'))
baseline_full = pd.read_csv(os.path.join(RESULT_DIR, 'baseline_results.csv'))
ablation = pd.read_csv(os.path.join(RESULT_DIR, 'scenarios', 'ablation_results.csv'))

MODELS = ['iTransformer', 'PatchTST', 'TimeMixer']
COLORS = {'iTransformer': '#0d6efd', 'PatchTST': '#198754', 'TimeMixer': '#dc3545',
           'DLinear': '#fd7e14', 'TimesNet': '#6f42c1'}
METHOD_COLORS = {'RevIN': '#fd7e14', 'TAFAS': '#0d6efd', 'DynaTTA': '#198754', 'AgriTTA': '#dc3545'}
SC_ZH = {'A': '场景A: 跨时段', 'B': '场景B: 跨站点', 'C': '场景C: 极端天气'}


def save(fig, name):
    # 删除旧文件
    for old in [f'{name}.pdf', name.replace('_color','_academic')+'.pdf',
                name.replace('_color','_academic')+'.png']:
        p = os.path.join(FIG_DIR, old)
        if os.path.exists(p): os.remove(p)
    fig.savefig(os.path.join(FIG_DIR, f'{name}.png'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  {name}.png', flush=True)


# ============================================================
# 图4-1: Baseline模型性能
# ============================================================
def fig41():
    print('Fig4-1: Baseline', flush=True)
    models = ['TimeMixer', 'PatchTST', 'iTransformer', 'DLinear', 'TimesNet']
    horizons = [24, 48, 96, 336]
    fig, ax = plt.subplots(figsize=(8, 5))
    for model in models:
        means, stds = [], []
        for h in horizons:
            rows = baseline_full[(baseline_full['model']==model) & (baseline_full['horizon']==h)]
            means.append(rows['MSE'].mean()); stds.append(rows['MSE'].std())
        means, stds = np.array(means), np.array(stds)
        ax.plot(horizons, means, 'o-', color=COLORS[model], label=model, linewidth=2, markersize=6)
        ax.fill_between(horizons, means-stds, means+stds, alpha=0.12, color=COLORS[model])
    ax.set_xlabel('Prediction Horizon (steps, 30min/step)', fontsize=12)
    ax.set_ylabel('MSE', fontsize=12)
    ax.set_xticks(horizons)
    ax.set_xticklabels(['24\n(12h)', '48\n(24h)', '96\n(48h)', '336\n(7d)'])
    ax.legend(fontsize=10, frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3); ax.set_ylim(bottom=0)
    fig.tight_layout()
    save(fig, 'fig4-1_baseline')


# ============================================================
# 图4-2: 超参数热力图
# ============================================================
def fig42():
    print('Fig4-2: Hyperparameter heatmap', flush=True)
    pivot = grid.groupby(['gate', 'lr'])['MSE'].mean().reset_index()
    gates = sorted(pivot['gate'].unique())
    lrs = sorted(pivot['lr'].unique())
    base_mse = 0.4161
    mat = np.zeros((len(gates), len(lrs)))
    for i, g in enumerate(gates):
        for j, l in enumerate(lrs):
            row = pivot[(pivot['gate']==g) & (pivot['lr']==l)]
            if len(row) > 0:
                mat[i, j] = (base_mse - row['MSE'].values[0]) / base_mse * 100

    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(mat, cmap='RdYlGn', aspect='auto', vmin=-5, vmax=45)
    ax.set_xticks(range(len(lrs)))
    ax.set_xticklabels([f'{l:.0e}' for l in lrs], fontsize=10)
    ax.set_yticks(range(len(gates)))
    ax.set_yticklabels([f'{g:.2f}' for g in gates], fontsize=10)
    ax.set_xlabel('Learning Rate', fontsize=12)
    ax.set_ylabel('Init Gate', fontsize=12)
    for i in range(len(gates)):
        for j in range(len(lrs)):
            v = mat[i, j]
            c = 'white' if v > 25 else 'black'
            ax.text(j, i, f'{v:.1f}%', ha='center', va='center', fontsize=9, fontweight='bold', color=c)
    fig.colorbar(im, ax=ax, label='Improvement vs Base (%)')
    fig.tight_layout()
    save(fig, 'fig4-2_hparam')


# ============================================================
# 图4-3: 消融瀑布图
# ============================================================
def fig43():
    print('Fig4-3: Ablation', flush=True)
    abl_names = ['A_Base', 'B_+GCM\u9ed8\u8ba4', 'C_+\u4f18\u5316\u53c2\u6570', 'D_+\u9884\u9002\u5e94']
    labels_en = ['Base\n(No TTA)', '+GCM\n(Default)', '+Optimized\nParams', '+Pre-adapt\n(AgriTTA)']

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(abl_names))
    width = 0.25
    mc = ['#0d6efd', '#198754', '#dc3545']

    for mi, model in enumerate(MODELS):
        vals = []
        for abl in abl_names:
            rows = ablation[(ablation['model']==model) & (ablation['ablation']==abl)]
            vals.append(rows['MSE'].mean() if len(rows)>0 else 0)
        bars = ax.bar(x + (mi-1)*width, vals, width, label=model,
                       color=mc[mi], edgecolor='white', linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_en, fontsize=10)
    ax.set_ylabel('MSE', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)

    # 增量标注
    avg_vals = []
    for abl in abl_names:
        rows = ablation[ablation['ablation']==abl]
        avg_vals.append(rows['MSE'].mean())
    for i in range(1, len(avg_vals)):
        delta = (avg_vals[i-1] - avg_vals[i]) / avg_vals[0] * 100
        if abs(delta) > 0.5:
            y_pos = max(avg_vals[i-1], avg_vals[i]) + 0.012
            ax.annotate(f'{delta:+.1f}%', xy=(i, y_pos), fontsize=10,
                        ha='center', fontweight='bold', color='#dc3545')
    fig.tight_layout()
    save(fig, 'fig4-3_ablation')


# ============================================================
# 图4-4: 三场景×方法对比 (柱+散点)
# ============================================================
def fig44():
    print('Fig4-4: Scenario comparison', flush=True)
    methods = ['RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']
    mc = [METHOD_COLORS[m] for m in methods]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for si, sc_key in enumerate(['A', 'B', 'C']):
        ax = axes[si]
        x = np.arange(len(methods))

        means, scatter_data = [], []
        for method in methods:
            imps = []
            if method == 'AgriTTA' and sc_key == 'C':
                for model in MODELS:
                    b = ablation[(ablation['model']==model)&(ablation['ablation']=='A_Base')]
                    a = ablation[(ablation['model']==model)&(ablation['ablation']=='D_+\u9884\u9002\u5e94')]
                    for bv, av in zip(b['MSE'].values, a['MSE'].values):
                        imps.append((bv-av)/bv*100)
            else:
                sc_data = manifest[manifest['scenario']==sc_key]
                for model in MODELS:
                    base_rows = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]
                    meth_rows = sc_data[(sc_data['model']==model)&(sc_data['method']==method)]
                    for station in base_rows['station'].unique():
                        bv = base_rows[base_rows['station']==station]['MSE'].values
                        mv = meth_rows[meth_rows['station']==station]['MSE'].values
                        if len(bv)>0 and len(mv)>0:
                            imps.append((bv[0]-mv[0])/bv[0]*100)
            means.append(np.mean(imps) if imps else 0)
            scatter_data.append(imps)

        bars = ax.bar(x, means, 0.6, color=mc, edgecolor='white', linewidth=0.5, alpha=0.8)
        for i, pts in enumerate(scatter_data):
            if pts:
                jitter = np.random.normal(0, 0.08, len(pts))
                ax.scatter(x[i]+jitter, pts, s=15, color=mc[i], edgecolor='black', linewidth=0.3, alpha=0.5, zorder=3)

        ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=9)
        ax.set_title(SC_ZH[sc_key], fontproperties=ZH_T)
        ax.axhline(y=0, color='black', linewidth=0.8)
        if si == 0:
            ax.set_ylabel('Improvement (%)', fontsize=11)
        ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    save(fig, 'fig4-4_scenarios')


# ============================================================
# 图4-5: 逐站×方法热力图
# ============================================================
def fig45():
    print('Fig4-5: Station heatmap', flush=True)
    methods = ['RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    for si, sc_key in enumerate(['A', 'B', 'C']):
        ax = axes[si]
        sc_data = manifest[manifest['scenario']==sc_key]
        stations = sorted(sc_data['station'].unique())
        mat = np.full((len(methods), len(stations)), np.nan)

        for mi, method in enumerate(methods):
            for sj, station in enumerate(stations):
                if method == 'AgriTTA' and sc_key == 'C':
                    b = ablation[(ablation['station']==station)&(ablation['ablation']=='A_Base')]['MSE'].mean()
                    a = ablation[(ablation['station']==station)&(ablation['ablation']=='D_+\u9884\u9002\u5e94')]['MSE'].mean()
                    if b > 0: mat[mi, sj] = (b-a)/b*100
                else:
                    b = sc_data[(sc_data['station']==station)&(sc_data['method']=='Base')]['MSE'].mean()
                    m = sc_data[(sc_data['station']==station)&(sc_data['method']==method)]['MSE'].mean()
                    if b > 0: mat[mi, sj] = (b-m)/b*100

        vmax = min(max(abs(np.nanmin(mat)), abs(np.nanmax(mat))), 60)
        im = ax.imshow(mat, cmap='RdYlGn', aspect='auto', vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(stations)))
        stn_labels = [s[:3] for s in stations]  # 缩短站名
        ax.set_xticklabels(stations, fontproperties=ZH_XS, rotation=45, ha='right')
        ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods, fontsize=9)
        ax.set_title(SC_ZH[sc_key], fontproperties=ZH_T)
        for mi in range(len(methods)):
            for sj in range(len(stations)):
                v = mat[mi, sj]
                if not np.isnan(v):
                    c = 'white' if abs(v) > vmax*0.6 else 'black'
                    ax.text(sj, mi, f'{v:.0f}', ha='center', va='center', fontsize=7, color=c)
        fig.colorbar(im, ax=ax, shrink=0.8, label='Improvement (%)')
    fig.tight_layout()
    save(fig, 'fig4-5_station_heatmap')


# ============================================================
# 图4-6: 预测时序案例
# ============================================================
def fig46():
    print('Fig4-6: Prediction case', flush=True)
    norm = json.load(open(os.path.join(BASE_DIR, 'data/normalization_params.json')))
    ta_m, ta_s = norm['Ta']['mean'], norm['Ta']['std']
    pred_dir = os.path.join(DATA_DIR, 'predictions')
    bd = np.load(os.path.join(pred_dir, 'C_TimeMixer_\u5b89\u5be8_Base.npz'))
    ad = np.load(os.path.join(pred_dir, 'C_TimeMixer_\u5b89\u5be8_AgriTTA.npz'))
    tv = bd['true'][:,:,0]*ta_s+ta_m; bp = bd['pred'][:,:,0]*ta_s+ta_m; ap = ad['pred'][:,:,0]*ta_s+ta_m
    pk = np.argmax(tv.mean(axis=1)); s=max(0,pk-10); e=min(len(tv),s+20)
    tt,tb,ta2 = tv[s:e,0], bp[s:e,0], ap[s:e,0]; xa = np.arange(len(tt))*0.5

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(xa, tt, 'k-', linewidth=2.2, label='Observed', zorder=3)
    ax.plot(xa, tb, '--', color='#6c757d', linewidth=1.5, label='Base')
    ax.plot(xa, ta2, '-', color='#dc3545', linewidth=1.5, label='AgriTTA')
    ax.axhline(y=35, color='red', linestyle=':', alpha=0.4)
    ax.axhspan(35, max(tt.max(), ta2.max())+2, alpha=0.06, color='red')
    ht = FontProperties(fname=CJK_FONT, size=9)
    ax.text(xa[-1]*0.02, 35.3, '高温阈值 (35°C)', fontproperties=ht, color='red', alpha=0.7)
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('Temperature (°C)', fontsize=12)
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save(fig, 'fig4-6_prediction_case')


# ============================================================
# 图4-7: 预适应收敛曲线
# ============================================================
def fig47():
    print('Fig4-7: Convergence', flush=True)
    dyn_dir = os.path.join(DATA_DIR, 'adaptation_dynamics')
    STATIONS = {
        'A': ['实验站','王庄','育苗园','槐桥','南里岳'],
        'B': ['槐桥','南里岳','安寨'],
        'C': ['实验站','王庄','育苗园','槐桥','南里岳','安寨','白寨','大河道','侯村','依庄']
    }
    mc = ['#dc3545', '#0d6efd', '#198754']

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for si, sc in enumerate(['A', 'B', 'C']):
        ax = axes[si]
        for mi, model in enumerate(MODELS):
            el = []
            for st in STATIONS[sc]:
                fp = os.path.join(dyn_dir, f'{sc}_{model}_{st}_AgriTTA.json')
                if os.path.exists(fp):
                    d = json.load(open(fp))
                    if d['pre_adapt_loss']:
                        el.append([x['loss'] for x in d['pre_adapt_loss']])
            if el:
                ml = max(len(l) for l in el)
                for l in el:
                    while len(l) < ml: l.append(l[-1])
                arr = np.array(el); m2 = arr.mean(0); s2 = arr.std(0)
                ep = np.arange(1, len(m2)+1)
                ax.plot(ep, m2, 'o-', color=mc[mi], label=model, linewidth=1.5, markersize=5)
                ax.fill_between(ep, m2-s2, m2+s2, alpha=0.12, color=mc[mi])
        ax.set_xlabel('Pre-adaptation Epoch', fontsize=11)
        ax.set_ylabel('Loss' if si==0 else '', fontsize=11)
        ax.set_title(SC_ZH[sc], fontproperties=ZH_T)
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ax.set_xticks(range(1, 6))
    fig.tight_layout()
    save(fig, 'fig4-7_convergence')


# ============================================================
# 图4-8: 方法排名
# ============================================================
def fig48():
    print('Fig4-8: Ranking', flush=True)
    data = [('AgriTTA', 13.52), ('DynaTTA', 0.36), ('TAFAS', 0.29), ('RevIN', -49.06)]
    colors = ['#dc3545', '#198754', '#0d6efd', '#fd7e14']

    fig, ax = plt.subplots(figsize=(8, 3.5))
    for i, (m, a) in enumerate(data):
        ax.plot([0, a], [i, i], color=colors[i], linewidth=3, zorder=2, solid_capstyle='round')
        ax.plot(a, i, 'o', color=colors[i], markersize=13, zorder=3)
        off = 1.5 if a > 0 else -5
        ax.text(a+off, i, f'{a:+.1f}%', va='center', fontsize=11, fontweight='bold')
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels([d[0] for d in data], fontsize=12)
    ax.axvline(x=0, color='black', linewidth=0.8)
    ax.set_xlabel('Average Improvement vs Base (%)', fontsize=12)
    ax.grid(True, axis='x', alpha=0.3)
    ax.set_xlim(left=-55, right=20)
    ax.invert_yaxis()
    fig.tight_layout()
    save(fig, 'fig4-8_ranking')


# ============================================================
def main():
    # 清理旧文件
    for f in os.listdir(FIG_DIR):
        if f.endswith('.pdf') or 'academic' in f:
            os.remove(os.path.join(FIG_DIR, f))
    print('Cleaned old files', flush=True)
    print('='*50, flush=True)

    fig41(); fig42(); fig43(); fig44(); fig45(); fig46(); fig47(); fig48()

    print('\n' + '='*50, flush=True)
    print('All figures:', flush=True)
    for f in sorted(os.listdir(FIG_DIR)):
        sz = os.path.getsize(os.path.join(FIG_DIR, f))
        print(f'  {f} ({sz/1024:.0f} KB)', flush=True)

if __name__ == '__main__':
    main()
