#!/usr/bin/env python3
"""
v2 Fig-A: 主结果大图
9面板(3场景×3模型) 箱线+散点 + 右侧全局热力图
每面板: 4方法 × N站逐站散点
总数据点: ~360+
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.font_manager import FontProperties
import seaborn as sns

BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
R8 = os.path.join(BASE_DIR, 'results/8var')
FIG_DIR = os.path.join(BASE_DIR, 'figures/thesis_8var')
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif'],
    'axes.unicode_minus': False, 'font.size': 9,
    'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
})
CJK = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc', size=8)

fair = pd.read_csv(os.path.join(R8, 'fair_final_results.csv'))
ablation = pd.read_csv(os.path.join(R8, 'ablation_results.csv'))

MODELS = ['iTransformer', 'PatchTST', 'TimeMixer']
METHODS = ['RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']
METHOD_COLORS = {'RevIN': '#fd7e14', 'TAFAS': '#4E79A7', 'DynaTTA': '#59A14F', 'AgriTTA': '#E15759'}
SC_LABELS = {'A': 'Scenario A\nTemporal Shift', 'B': 'Scenario B\nSpatial Shift', 'C': 'Scenario C\nExtreme Weather'}


def get_station_improvements(sc_key, model, method):
    """返回逐站改进率 dict {station: imp%}"""
    result = {}
    sc_data = fair[fair['scenario'] == sc_key]

    if method == 'AgriTTA' and sc_key == 'C':
        for station in ablation['station'].unique():
            b = ablation[(ablation['station']==station) & (ablation['ablation']=='A_Base') & (ablation['model']==model)]['MSE'].values
            a = ablation[(ablation['station']==station) & (ablation['ablation']=='D_+预适应') & (ablation['model']==model)]['MSE'].values
            if len(b)>0 and len(a)>0:
                result[station] = (b[0]-a[0])/b[0]*100
    else:
        base_rows = sc_data[(sc_data['model']==model) & (sc_data['method']=='Base')]
        meth_rows = sc_data[(sc_data['model']==model) & (sc_data['method']==method)]
        for station in base_rows['station'].unique():
            bv = base_rows[base_rows['station']==station]['MSE'].values
            mv = meth_rows[meth_rows['station']==station]['MSE'].values
            if len(bv)>0 and len(mv)>0:
                result[station] = (bv[0]-mv[0])/bv[0]*100
    return result


print('Generating Fig-A: Main Result Composite...', flush=True)

# ============================================================
# 布局: 左侧9面板(3行×3列) + 右侧热力图
# ============================================================
fig = plt.figure(figsize=(20, 14))
gs_main = gridspec.GridSpec(1, 2, width_ratios=[3.5, 1], wspace=0.08,
                             left=0.05, right=0.95, top=0.93, bottom=0.06)

# 左侧: 9面板
gs_left = gridspec.GridSpecFromSubplotSpec(3, 3, subplot_spec=gs_main[0],
                                            hspace=0.35, wspace=0.25)

# 右侧: 热力图
gs_right = gridspec.GridSpecFromSubplotSpec(1, 1, subplot_spec=gs_main[1])

# ============================================================
# 左侧9面板: 箱线+散点
# ============================================================
all_heatmap_data = []  # 收集热力图数据

for row_i, sc_key in enumerate(['A', 'B', 'C']):
    for col_j, model in enumerate(MODELS):
        ax = fig.add_subplot(gs_left[row_i, col_j])

        # 收集4方法的逐站数据
        method_data = {}
        for method in METHODS:
            stn_imps = get_station_improvements(sc_key, model, method)
            method_data[method] = list(stn_imps.values())

            # 收集热力图数据
            for stn, imp in stn_imps.items():
                all_heatmap_data.append({
                    'scenario': sc_key, 'model': model, 'method': method,
                    'station': stn, 'improvement': imp
                })

        # 画箱线+散点
        positions = np.arange(len(METHODS))
        bp_data = [method_data[m] for m in METHODS]

        # 箱线图(细线, 半透明)
        bp = ax.boxplot(bp_data, positions=positions, widths=0.5,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color='black', linewidth=1.2),
                        whiskerprops=dict(linewidth=0.8),
                        capprops=dict(linewidth=0.8))

        for patch, method in zip(bp['boxes'], METHODS):
            color = METHOD_COLORS[method]
            patch.set_facecolor(color)
            patch.set_alpha(0.3)
            patch.set_edgecolor(color)
            patch.set_linewidth(0.8)

        # 散点(每个点=一个站)
        for i, method in enumerate(METHODS):
            vals = method_data[method]
            jitter = np.random.normal(0, 0.08, len(vals))
            ax.scatter(positions[i] + jitter, vals, s=18, alpha=0.7,
                       color=METHOD_COLORS[method], edgecolors='black',
                       linewidths=0.3, zorder=3)

        # 零线
        ax.axhline(y=0, color='black', linewidth=0.6, linestyle='-', alpha=0.4)

        # 标签
        ax.set_xticks(positions)
        ax.set_xticklabels(METHODS, fontsize=8, rotation=30, ha='right')

        # 行/列标题
        if row_i == 0:
            ax.set_title(model, fontsize=11, fontweight='bold', pad=8)
        if col_j == 0:
            ax.set_ylabel(SC_LABELS[sc_key], fontsize=9, fontweight='bold', labelpad=5)

        # 面板编号
        panel_idx = row_i * 3 + col_j
        label = chr(97 + panel_idx) + ')'  # a) b) c) ...
        ax.text(-0.12, 1.05, label, transform=ax.transAxes,
                fontsize=11, fontweight='bold', va='top')

        ax.grid(True, axis='y', alpha=0.2, linewidth=0.5)
        ax.tick_params(labelsize=8)

# ============================================================
# 右侧: 全局热力图 (行=方法, 列=场景×模型, 颜色=改进率)
# ============================================================
ax_heat = fig.add_subplot(gs_right[0])

df_heat = pd.DataFrame(all_heatmap_data)

# 构建矩阵: 行=方法, 列=场景_模型_站 (但太多列, 改为 场景_模型 均值)
heat_matrix = df_heat.groupby(['method', 'scenario', 'model'])['improvement'].mean().reset_index()
heat_pivot = heat_matrix.pivot_table(index='method', columns=['scenario', 'model'], values='improvement')

# 重新排序
heat_pivot = heat_pivot.reindex(METHODS)
col_order = [(sc, m) for sc in ['A', 'B', 'C'] for m in MODELS]
heat_pivot = heat_pivot[[c for c in col_order if c in heat_pivot.columns]]

# 简化列名
col_labels = [f'{sc}\n{m[:5]}' for sc, m in heat_pivot.columns]

sns.heatmap(heat_pivot.values, ax=ax_heat, cmap='RdYlGn', center=0,
            annot=True, fmt='.1f', annot_kws={'size': 7},
            xticklabels=col_labels, yticklabels=METHODS,
            linewidths=0.5, linecolor='white',
            cbar_kws={'label': 'Improvement (%)', 'shrink': 0.6})

ax_heat.set_title('Mean Improvement\n(Scenario × Model)', fontsize=10, fontweight='bold', pad=10)
ax_heat.tick_params(labelsize=7)
ax_heat.set_xlabel('')
ax_heat.set_ylabel('')

# 面板编号
ax_heat.text(-0.1, 1.02, 'j)', transform=ax_heat.transAxes,
             fontsize=11, fontweight='bold', va='top')

# 总标题
fig.suptitle('TTA Method Comparison: 3 Scenarios × 3 Models × 4 Methods\n(8-variable, H=24, per-station improvement rates)',
             fontsize=13, fontweight='bold', y=0.98)

out = os.path.join(FIG_DIR, 'v2_figA_main_result.png')
fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'Saved: {out} ({os.path.getsize(out)//1024}KB)', flush=True)
print('Done!', flush=True)
