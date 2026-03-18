#!/usr/bin/env python3
"""
论文图表 v3: 使用专业模板库
英文: Times New Roman (Liberation Serif fallback)
中文: Noto Serif CJK SC via FontProperties
输出: 10张PNG, 300dpi
"""

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

# 路径
BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
DATA_DIR = os.path.join(BASE_DIR, 'results/figure_data')
RESULT_DIR = os.path.join(BASE_DIR, 'results')
FIG_DIR = os.path.join(BASE_DIR, 'figures')
TPL_DIR = os.path.join(BASE_DIR, 'code/templates')
os.makedirs(FIG_DIR, exist_ok=True)

# 添加模板路径
sys.path.insert(0, TPL_DIR)

# 字体
CJK_FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'
ZH = FontProperties(fname=CJK_FONT_PATH, size=11)
ZH_S = FontProperties(fname=CJK_FONT_PATH, size=9)
ZH_T = FontProperties(fname=CJK_FONT_PATH, size=13)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.unicode_minus': False,
    'font.size': 11,
    'axes.linewidth': 1.2,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
})

# 导入模板
from waterfall import plot_waterfall
from forest_plot import plot_forest
from radar import plot_radar
from bump_chart import plot_bump_chart
from line_comparison import plot_line_comparison
from heatmap import plot_heatmap
from clustermap import plot_clustermap

# 数据
manifest = pd.read_csv(os.path.join(DATA_DIR, 'manifest.csv'))
grid = pd.read_csv(os.path.join(DATA_DIR, 'grid_search', 'grid_results.csv'))
baseline_full = pd.read_csv(os.path.join(RESULT_DIR, 'baseline_results.csv'))
ablation = pd.read_csv(os.path.join(RESULT_DIR, 'scenarios', 'ablation_results.csv'))

MODELS = ['iTransformer', 'PatchTST', 'TimeMixer']
DPI = 300

def save(fig, name):
    for old in os.listdir(FIG_DIR):
        if old.startswith(name.split('.')[0]):
            os.remove(os.path.join(FIG_DIR, old))
    fig.savefig(os.path.join(FIG_DIR, f'{name}.png'), dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  {name}.png', flush=True)

# ============================================================
# 图4-1: Baseline (line_comparison模板)
# ============================================================
def fig41():
    print('Fig 4-1: Baseline', flush=True)
    models = ['TimeMixer', 'PatchTST', 'iTransformer', 'DLinear', 'TimesNet']
    horizons = [24, 48, 96, 336]
    groups = {}
    errors = {}
    for model in models:
        means, stds = [], []
        for h in horizons:
            rows = baseline_full[(baseline_full['model']==model) & (baseline_full['horizon']==h)]
            means.append(rows['MSE'].mean()); stds.append(rows['MSE'].std())
        groups[model] = means
        errors[model] = stds

    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot_line_comparison(ax, x=horizons, groups=groups, errors=errors,
                         title='Baseline Model Performance',
                         xlabel='Prediction Horizon (steps)',
                         ylabel='MSE',
                         palette='cool4', fill_between=True, marker='auto')
    ax.set_xticks(horizons)
    ax.set_xticklabels(['24\n(12h)', '48\n(24h)', '96\n(48h)', '336\n(7d)'])
    fig.tight_layout()
    save(fig, 'fig4-1_baseline')

# ============================================================
# 图4-2: 超参数热力图 (heatmap模板)
# ============================================================
def fig42():
    print('Fig 4-2: Heatmap', flush=True)
    pivot = grid.groupby(['gate', 'lr'])['MSE'].mean().reset_index()
    gates = sorted(pivot['gate'].unique())
    lrs = sorted(pivot['lr'].unique())
    base_mse = 0.4161

    mat_data = {}
    for l in lrs:
        col = f'lr={l:.0e}'
        vals = []
        for g in gates:
            row = pivot[(pivot['gate']==g) & (pivot['lr']==l)]
            vals.append((base_mse - row['MSE'].values[0]) / base_mse * 100 if len(row)>0 else 0)
        mat_data[col] = vals

    df_heat = pd.DataFrame(mat_data, index=[f'gate={g:.2f}' for g in gates])
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_heatmap(ax, df_heat, title='Hyperparameter Grid Search (Improvement %)',
                 cmap='RdYlGn', annot=True, fmt='.1f', cbar_label='Improvement (%)')
    fig.tight_layout()
    save(fig, 'fig4-2_hparam')

# ============================================================
# 图4-3: 消融瀑布图 (waterfall模板)
# ============================================================
def fig43():
    print('Fig 4-3: Ablation Waterfall', flush=True)
    abl_names_raw = ['A_Base', 'B_+GCM\u9ed8\u8ba4', 'C_+\u4f18\u5316\u53c2\u6570', 'D_+\u9884\u9002\u5e94']
    avg_mses = []
    for abl in abl_names_raw:
        rows = ablation[ablation['ablation']==abl]
        avg_mses.append(rows['MSE'].mean())

    # 瀑布图: 第一个值是baseline绝对值, 后续是增量(负=改进)
    steps = ['Base\n(No TTA)', '+GCM\n(Default)', '+Optimized\nParams', '+Pre-adapt\n(AgriTTA)']
    values = [avg_mses[0]]  # base absolute
    for i in range(1, len(avg_mses)):
        values.append(avg_mses[i] - avg_mses[i-1])  # delta

    fig, ax = plt.subplots(figsize=(9, 6))
    plot_waterfall(ax, steps, values, title='Ablation Study: Component Contributions',
                   palette='nature4', show_total=True, total_label='Final\n(AgriTTA)',
                   value_fmt='.4f')
    ax.set_ylabel('MSE', fontsize=12)
    fig.tight_layout()
    save(fig, 'fig4-3_ablation')

# ============================================================
# 图4-4: 三场景分组箱线图 (grouped_boxplot模板)
# ============================================================
def fig44():
    print('Fig 4-4: Scenario Grouped Boxplot', flush=True)
    methods = ['RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']
    rows_list = []

    for sc_key in ['A', 'B', 'C']:
        sc_data = manifest[manifest['scenario']==sc_key]
        for method in methods:
            if method == 'AgriTTA' and sc_key == 'C':
                for model in MODELS:
                    b = ablation[(ablation['model']==model)&(ablation['ablation']=='A_Base')]
                    a = ablation[(ablation['model']==model)&(ablation['ablation']=='D_+\u9884\u9002\u5e94')]
                    for bv, av in zip(b['MSE'].values, a['MSE'].values):
                        rows_list.append({'Scenario': f'Scenario {sc_key}', 'Method': method,
                                          'Improvement': (bv-av)/bv*100})
            else:
                for model in MODELS:
                    base_rows = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]
                    meth_rows = sc_data[(sc_data['model']==model)&(sc_data['method']==method)]
                    for station in base_rows['station'].unique():
                        bv = base_rows[base_rows['station']==station]['MSE'].values
                        mv = meth_rows[meth_rows['station']==station]['MSE'].values
                        if len(bv)>0 and len(mv)>0:
                            rows_list.append({'Scenario': f'Scenario {sc_key}', 'Method': method,
                                              'Improvement': (bv[0]-mv[0])/bv[0]*100})

    df_box = pd.DataFrame(rows_list)
    fig, ax = plt.subplots(figsize=(12, 6))
    from grouped_boxplot import plot_grouped_boxplot
    plot_grouped_boxplot(ax, df_box, x='Scenario', y='Improvement', hue='Method',
                         title='TTA Method Comparison Across Scenarios',
                         palette='cool4')
    ax.axhline(y=0, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.set_ylabel('Improvement vs Base (%)', fontsize=12)
    fig.tight_layout()
    save(fig, 'fig4-4_scenarios_boxplot')

# ============================================================
# 图4-5: 聚类热力图 (clustermap模板)
# ============================================================
def fig45():
    print('Fig 4-5: Clustermap', flush=True)
    methods = ['RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']
    # 构建: 行=站点(每场景), 列=方法
    rows_data = []
    for sc_key in ['A', 'B', 'C']:
        sc_data = manifest[manifest['scenario']==sc_key]
        for station in sorted(sc_data['station'].unique()):
            row = {}
            base_mse = sc_data[(sc_data['station']==station)&(sc_data['method']=='Base')]['MSE'].mean()
            for method in methods:
                if method == 'AgriTTA' and sc_key == 'C':
                    b = ablation[(ablation['station']==station)&(ablation['ablation']=='A_Base')]['MSE'].mean()
                    a = ablation[(ablation['station']==station)&(ablation['ablation']=='D_+\u9884\u9002\u5e94')]['MSE'].mean()
                    row[method] = (b-a)/b*100 if b > 0 else 0
                else:
                    m = sc_data[(sc_data['station']==station)&(sc_data['method']==method)]['MSE'].mean()
                    row[method] = (base_mse-m)/base_mse*100 if base_mse > 0 else 0
            row['_label'] = f'{sc_key}_{station}'
            row['_scenario'] = sc_key
            rows_data.append(row)

    df_cm = pd.DataFrame(rows_data)
    df_cm.index = df_cm['_label']
    scenario_colors = df_cm['_scenario'].map({'A': '#4E79A7', 'B': '#59A14F', 'C': '#E15759'})
    df_cm = df_cm[methods]

    g = plot_clustermap(df_cm, row_colors=scenario_colors,
                        title='Station-Method Improvement Clustering',
                        cmap='RdBu_r', figsize=(10, 12))
    save(g.fig, 'fig4-5_clustermap')

# ============================================================
# 图4-6: 预测时序 (annotated_timeseries模板)
# ============================================================
def fig46():
    print('Fig 4-6: Prediction Timeseries', flush=True)
    norm = json.load(open(os.path.join(BASE_DIR, 'data/normalization_params.json')))
    ta_m, ta_s = norm['Ta']['mean'], norm['Ta']['std']
    pred_dir = os.path.join(DATA_DIR, 'predictions')
    bd = np.load(os.path.join(pred_dir, 'C_TimeMixer_\u5b89\u5be8_Base.npz'))
    ad = np.load(os.path.join(pred_dir, 'C_TimeMixer_\u5b89\u5be8_AgriTTA.npz'))
    tv = bd['true'][:,:,0]*ta_s+ta_m; bp = bd['pred'][:,:,0]*ta_s+ta_m; ap = ad['pred'][:,:,0]*ta_s+ta_m

    # 选极端高温段, 取更多样本
    pk = np.argmax(tv.mean(axis=1)); s=max(0,pk-25); e=min(len(tv),s+50)
    tt,tb,ta2 = tv[s:e,0], bp[s:e,0], ap[s:e,0]
    xa = np.arange(len(tt)) * 0.5

    fig, ax = plt.subplots(figsize=(12, 5))
    from annotated_timeseries import plot_annotated_timeseries
    # 画观测值
    plot_annotated_timeseries(ax, xa, tt, annotations=[], title='Extreme Weather Prediction Case',
                              xlabel='Time (hours)', ylabel='Temperature (\u00b0C)',
                              palette='cool4', fill=False)
    # 叠加Base和AgriTTA
    ax.plot(xa, tb, '--', color='#999999', linewidth=1.2, label='Base', alpha=0.8)
    ax.plot(xa, ta2, '-', color='#E15759', linewidth=1.5, label='AgriTTA', alpha=0.9)
    ax.axhline(y=35, color='red', linestyle=':', alpha=0.3)
    ax.axhspan(35, max(tt.max(), 42), alpha=0.05, color='red')

    # 标注关键点
    peak_local = np.argmax(tt)
    ax.annotate('Peak Temperature', xy=(xa[peak_local], tt[peak_local]),
                xytext=(xa[peak_local]+2, tt[peak_local]+1.5),
                fontsize=9, arrowprops=dict(arrowstyle='->', color='#E15759'),
                color='#E15759')

    # 找Base误差最大的点
    errors = np.abs(tb - tt)
    worst = np.argmax(errors)
    ax.annotate(f'Base Error: {errors[worst]:.1f}\u00b0C', xy=(xa[worst], tb[worst]),
                xytext=(xa[worst]-3, tb[worst]-3),
                fontsize=9, arrowprops=dict(arrowstyle='->', color='#999999'),
                color='#999999')

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(fontsize=10, loc='lower right')
    fig.tight_layout()
    save(fig, 'fig4-6_prediction')

# ============================================================
# 图4-7: 收敛曲线 (line_comparison模板, 3面板)
# ============================================================
def fig47():
    print('Fig 4-7: Convergence', flush=True)
    dyn_dir = os.path.join(DATA_DIR, 'adaptation_dynamics')
    STATIONS = {
        'A': ['实验站','王庄','育苗园','槐桥','南里岳'],
        'B': ['槐桥','南里岳','安寨'],
        'C': ['实验站','王庄','育苗园','槐桥','南里岳','安寨','白寨','大河道','侯村','依庄']
    }
    sc_names = {'A': 'Scenario A: Temporal', 'B': 'Scenario B: Spatial', 'C': 'Scenario C: Extreme'}
    mc = ['#E15759', '#4E79A7', '#59A14F']

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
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
                ax.plot(ep, m2, 'o-', color=mc[mi], label=model, linewidth=1.8, markersize=5)
                ax.fill_between(ep, m2-s2, m2+s2, alpha=0.12, color=mc[mi])
        ax.set_xlabel('Pre-adaptation Epoch', fontsize=11)
        if si == 0: ax.set_ylabel('Loss', fontsize=11)
        ax.set_title(sc_names[sc], fontsize=11, fontweight='bold')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ax.set_xticks(range(1, 6))
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout()
    save(fig, 'fig4-7_convergence')

# ============================================================
# 图4-8: 森林图 (forest_plot模板)
# ============================================================
def fig48():
    print('Fig 4-8: Forest Plot', flush=True)
    # 每个方法在9组实验(3模型x3场景)中的改进率
    methods = ['AgriTTA', 'DynaTTA', 'TAFAS', 'RevIN']
    all_imps = {m: [] for m in methods}

    for sc in ['A', 'B']:
        sc_data = manifest[manifest['scenario']==sc]
        for model in MODELS:
            base_mse = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]['MSE'].mean()
            for method in methods:
                m_mse = sc_data[(sc_data['model']==model)&(sc_data['method']==method)]['MSE'].mean()
                all_imps[method].append((base_mse - m_mse) / base_mse * 100)

    for model in MODELS:
        base_mse = ablation[(ablation['model']==model)&(ablation['ablation']=='A_Base')]['MSE'].mean()
        agri_mse = ablation[(ablation['model']==model)&(ablation['ablation']=='D_+\u9884\u9002\u5e94')]['MSE'].mean()
        all_imps['AgriTTA'].append((base_mse - agri_mse) / base_mse * 100)
        sc_data = manifest[manifest['scenario']=='C']
        for method in ['DynaTTA', 'TAFAS', 'RevIN']:
            m_mse = sc_data[(sc_data['model']==model)&(sc_data['method']==method)]['MSE'].mean()
            base_ff = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]['MSE'].mean()
            all_imps[method].append((base_ff - m_mse) / base_ff * 100)

    names = methods
    values = [np.mean(all_imps[m]) for m in methods]
    ci_low = [np.mean(all_imps[m]) - np.std(all_imps[m]) for m in methods]
    ci_high = [np.mean(all_imps[m]) + np.std(all_imps[m]) for m in methods]

    fig, ax = plt.subplots(figsize=(9, 5))
    plot_forest(ax, names, values, ci_low=ci_low, ci_high=ci_high,
                title='Method Ranking with Confidence Intervals',
                xlabel='Average Improvement vs Base (%)',
                palette='cool4', reference_line=0, sort_by_value=True)
    fig.tight_layout()
    save(fig, 'fig4-8_forest')

# ============================================================
# 图4-9: 雷达图 (radar模板)
# ============================================================
def fig49():
    print('Fig 4-9: Radar', flush=True)
    # 维度: 场景A, 场景B, 场景C, 稳定性(1-std), 计算效率
    methods_data = {}
    for method in ['AgriTTA', 'TAFAS', 'DynaTTA', 'RevIN']:
        imps = []
        for sc in ['A', 'B']:
            sc_data = manifest[manifest['scenario']==sc]
            for model in MODELS:
                base = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]['MSE'].mean()
                m = sc_data[(sc_data['model']==model)&(sc_data['method']==method)]['MSE'].mean()
                imps.append((base - m) / base * 100)
        for model in MODELS:
            if method == 'AgriTTA':
                base = ablation[(ablation['model']==model)&(ablation['ablation']=='A_Base')]['MSE'].mean()
                m = ablation[(ablation['model']==model)&(ablation['ablation']=='D_+\u9884\u9002\u5e94')]['MSE'].mean()
            else:
                sc_data = manifest[manifest['scenario']=='C']
                base = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]['MSE'].mean()
                m = sc_data[(sc_data['model']==model)&(sc_data['method']==method)]['MSE'].mean()
            imps.append((base - m) / base * 100)

        imp_a = np.mean(imps[:3])
        imp_b = np.mean(imps[3:6])
        imp_c = np.mean(imps[6:])
        stability = max(0, 100 - np.std(imps) * 3)  # 越稳定越高
        avg = np.mean(imps)

        # 归一化到0-1范围 (为了雷达图好看)
        methods_data[method] = [
            max(0, imp_a) / 10,  # Scenario A (scale ~0-10%)
            max(0, imp_b) / 10,  # Scenario B
            max(0, imp_c) / 40,  # Scenario C (scale ~0-40%)
            stability / 100,     # Stability
            max(0, avg) / 15,    # Overall
        ]

    categories = ['Scenario A\n(Temporal)', 'Scenario B\n(Spatial)',
                   'Scenario C\n(Extreme)', 'Stability', 'Overall']

    fig, ax = plot_radar(categories, methods_data,
                         title='Multi-Dimensional Method Comparison',
                         palette='cool4', show_values=False, figsize=(8, 8))
    fig.tight_layout()
    save(fig, 'fig4-9_radar')

# ============================================================
# 图4-10: Bump Chart (bump_chart模板)
# ============================================================
def fig410():
    print('Fig 4-10: Bump Chart', flush=True)
    methods = ['AgriTTA', 'TAFAS', 'DynaTTA', 'RevIN']
    scenarios = ['Scenario A', 'Scenario B', 'Scenario C']

    # 计算每个场景每个方法的改进率平均值, 然后排名
    rankings = {m: [] for m in methods}
    for sc_key, sc_label in zip(['A', 'B', 'C'], scenarios):
        imps = {}
        for method in methods:
            method_imps = []
            if method == 'AgriTTA' and sc_key == 'C':
                for model in MODELS:
                    base = ablation[(ablation['model']==model)&(ablation['ablation']=='A_Base')]['MSE'].mean()
                    agri = ablation[(ablation['model']==model)&(ablation['ablation']=='D_+\u9884\u9002\u5e94')]['MSE'].mean()
                    method_imps.append((base-agri)/base*100)
            else:
                sc_data = manifest[manifest['scenario']==sc_key]
                for model in MODELS:
                    base = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]['MSE'].mean()
                    m = sc_data[(sc_data['model']==model)&(sc_data['method']==method)]['MSE'].mean()
                    method_imps.append((base-m)/base*100)
            imps[method] = np.mean(method_imps)

        # 排名 (改进率越高排名越好)
        sorted_methods = sorted(imps.keys(), key=lambda m: imps[m], reverse=True)
        for rank, m in enumerate(sorted_methods, 1):
            rankings[m].append(rank)

    fig, ax = plt.subplots(figsize=(9, 5))
    plot_bump_chart(ax, scenarios, rankings,
                    title='Method Ranking Across Scenarios',
                    palette='cool4')
    fig.tight_layout()
    save(fig, 'fig4-10_bump')


# ============================================================
def main():
    print('='*50, flush=True)
    print('Generating 10 figures with templates', flush=True)
    print('='*50, flush=True)

    fig41()
    fig42()
    fig43()
    fig44()
    fig45()
    fig46()
    fig47()
    fig48()
    fig49()
    fig410()

    print('\n' + '='*50, flush=True)
    for f in sorted(os.listdir(FIG_DIR)):
        if f.endswith('.png'):
            sz = os.path.getsize(os.path.join(FIG_DIR, f))
            print(f'  {f} ({sz/1024:.0f} KB)', flush=True)
    print('='*50, flush=True)

if __name__ == '__main__':
    main()
