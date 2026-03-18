#!/usr/bin/env python3
"""
8变量最终论文图表
输出: F:\LargeMicroDATA\thesis_figures_8var\ (via server figures/)
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import seaborn as sns

sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code/templates')

# 导入模板
from waterfall import plot_waterfall
from forest_plot import plot_forest
from heatmap import plot_heatmap
from slope_chart import plot_slope
from ridgeline import plot_ridgeline
from bland_altman import plot_bland_altman
from lollipop import plot_lollipop
from box_jitter_grid import make_figure

# 覆盖字体
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'axes.unicode_minus': False,
    'font.size': 11, 'axes.linewidth': 1.0,
})

BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
R8 = os.path.join(BASE_DIR, 'results/8var')
FD = os.path.join(R8, 'figure_data')
FIG_DIR = os.path.join(BASE_DIR, 'figures/thesis_8var')
os.makedirs(FIG_DIR, exist_ok=True)

CJK = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc', size=9)
DPI = 300

# 加载数据
baseline = pd.read_csv(os.path.join(R8, 'baseline_results.csv'))
fair = pd.read_csv(os.path.join(R8, 'fair_final_results.csv'))
ablation = pd.read_csv(os.path.join(R8, 'ablation_results.csv'))
grid = pd.read_csv(os.path.join(FD, 'grid_search', 'grid_results.csv'))
norm_params = json.load(open(os.path.join(BASE_DIR, 'data/normalization_params.json')))

MODELS = ['iTransformer', 'PatchTST', 'TimeMixer']
METHODS = ['Base', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']
STATIONS = ['实验站','王庄','育苗园','槐桥','南里岳','安寨','白寨','大河道','侯村','依庄']


def save(fig, name):
    out = os.path.join(FIG_DIR, f'{name}.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    sz = os.path.getsize(out) // 1024
    print(f'  {name}.png ({sz}KB)', flush=True)


def get_improvements(sc_key, method):
    """获取某场景某方法的逐站改进率列表"""
    imps = []
    sc_data = fair[fair['scenario'] == sc_key]
    for model in MODELS:
        base_rows = sc_data[(sc_data['model']==model) & (sc_data['method']=='Base')]
        meth_rows = sc_data[(sc_data['model']==model) & (sc_data['method']==method)]
        if method == 'AgriTTA' and sc_key == 'C':
            for station in ablation['station'].unique():
                b = ablation[(ablation['station']==station) & (ablation['ablation']=='A_Base') & (ablation['model']==model)]['MSE'].values
                a = ablation[(ablation['station']==station) & (ablation['ablation']=='D_+预适应') & (ablation['model']==model)]['MSE'].values
                if len(b)>0 and len(a)>0:
                    imps.append((b[0]-a[0])/b[0]*100)
        else:
            for station in base_rows['station'].unique():
                bv = base_rows[base_rows['station']==station]['MSE'].values
                mv = meth_rows[meth_rows['station']==station]['MSE'].values
                if len(bv)>0 and len(mv)>0:
                    imps.append((bv[0]-mv[0])/bv[0]*100)
    return imps


# ============================================================
# Fig 1: Box-Jitter-Grid (3场景×4方法, 带p值)
# ============================================================
def fig_box_jitter():
    print('Fig: box_jitter_grid (3 scenarios)', flush=True)
    panels = []
    sc_names = {'A': 'Scenario A: Temporal', 'B': 'Scenario B: Spatial', 'C': 'Scenario C: Extreme'}
    for sc_key in ['A', 'B', 'C']:
        group_data = {}
        for method in ['RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']:
            group_data[method] = np.array(get_improvements(sc_key, method))
        panels.append({
            'panel_name': sc_names[sc_key],
            'groups': ['RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA'],
            'data': group_data,
            'y_label': 'Improvement vs Base (%)',
        })
    make_figure(panels, nrows=1, ncols=3,
                out_path=os.path.join(FIG_DIR, 'fig_box_jitter_scenarios.png'),
                palette='pastel4', figsize=(16, 5.5), dpi=DPI, wspace=0.3)
    print('  fig_box_jitter_scenarios.png', flush=True)


# ============================================================
# Fig 2: Slope Chart (Before/After TTA)
# ============================================================
def fig_slope():
    print('Fig: slope_chart', flush=True)
    # 每个模型×场景: Before=Base MSE, After=AgriTTA MSE
    names, lefts, rights = [], [], []
    for sc in ['A', 'B', 'C']:
        for model in MODELS:
            sc_data = fair[fair['scenario'] == sc]
            base_mse = sc_data[(sc_data['model']==model) & (sc_data['method']=='Base')]['MSE'].mean()
            if sc == 'C':
                agri_mse = ablation[(ablation['model']==model) & (ablation['ablation']=='D_+预适应')]['MSE'].mean()
            else:
                agri_mse = sc_data[(sc_data['model']==model) & (sc_data['method']=='AgriTTA')]['MSE'].mean()
            names.append(f'{model}\n(Sc.{sc})')
            lefts.append(base_mse)
            rights.append(agri_mse)

    fig, ax = plt.subplots(figsize=(10, 8))
    plot_slope(ax, names, lefts, rights, left_label='Base (No TTA)', right_label='AgriTTA',
               title='MSE Reduction: Base vs AgriTTA', palette='cool4',
               value_fmt='.4f', linewidth=2.5, marker_size=90)
    save(fig, 'fig_slope_before_after')


# ============================================================
# Fig 3: Waterfall (消融)
# ============================================================
def fig_waterfall():
    print('Fig: waterfall (ablation)', flush=True)
    abl_names = ['A_Base', 'B_+GCM默认', 'C_+优化参数', 'D_+预适应']
    avg_mses = [ablation[ablation['ablation']==a]['MSE'].mean() for a in abl_names]
    steps = ['Base', '+GCM\n(Default)', '+Optimized\nParams', '+Pre-adapt\n(AgriTTA)']
    values = [avg_mses[0]] + [avg_mses[i]-avg_mses[i-1] for i in range(1, len(avg_mses))]

    fig, ax = plt.subplots(figsize=(9, 6))
    plot_waterfall(ax, steps, values, title='Ablation: Component Contributions (Scene C, 8-var)',
                   palette='nature4', show_total=True, total_label='Final\n(AgriTTA)', value_fmt='.4f')
    ax.set_ylabel('MSE', fontsize=12)
    save(fig, 'fig_waterfall_ablation')


# ============================================================
# Fig 4: Ridgeline (Baseline 10站分布)
# ============================================================
def fig_ridgeline():
    print('Fig: ridgeline (baseline distribution)', flush=True)
    models_plot = ['TimeMixer', 'PatchTST', 'iTransformer', 'DLinear', 'TimesNet']
    data = {}
    for model in models_plot:
        rows = baseline[(baseline['model']==model) & (baseline['horizon']==24)]
        if len(rows) > 0:
            data[model] = rows['MSE'].values

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_ridgeline(ax, data, title='Baseline MSE Distribution (H=24, 10 stations)',
                   palette='nature4', overlap=0.5, xlabel='MSE')
    save(fig, 'fig_ridgeline_baseline')


# ============================================================
# Fig 5: Heatmap (超参数网格)
# ============================================================
def fig_hparam_heatmap():
    print('Fig: heatmap (hyperparameter)', flush=True)
    pivot = grid.groupby(['gate', 'lr'])['MSE'].mean().reset_index()
    gates = sorted(pivot['gate'].unique())
    lrs = sorted(pivot['lr'].unique())
    base_mse = ablation[ablation['ablation']=='A_Base']['MSE'].mean()

    mat = {}
    for l in lrs:
        col = f'lr={l:.0e}'
        vals = []
        for g in gates:
            row = pivot[(pivot['gate']==g) & (pivot['lr']==l)]
            vals.append((base_mse - row['MSE'].values[0]) / base_mse * 100 if len(row) > 0 else 0)
        mat[col] = vals

    df_heat = pd.DataFrame(mat, index=[f'gate={g:.2f}' for g in gates])
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_heatmap(ax, df_heat, title='Hyperparameter Grid Search (Improvement %)',
                 cmap='RdYlGn', annot=True, fmt='.1f', cbar_label='Improvement (%)')
    save(fig, 'fig_heatmap_hparam')


# ============================================================
# Fig 6: Bland-Altman (预测一致性)
# ============================================================
def fig_bland_altman():
    print('Fig: bland_altman (prediction agreement)', flush=True)
    ta_m, ta_s = norm_params['Ta']['mean'], norm_params['Ta']['std']
    pred_dir = os.path.join(FD, 'predictions')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for i, (station, ax) in enumerate(zip(['安寨', '实验站'], axes)):
        base_f = os.path.join(pred_dir, f'C_TimeMixer_{station}_Base.npz')
        agri_f = os.path.join(pred_dir, f'C_TimeMixer_{station}_AgriTTA.npz')
        if not os.path.exists(base_f) or not os.path.exists(agri_f): continue

        bd = np.load(base_f); ad = np.load(agri_f)
        true_vals = bd['true'][:, 0, 0] * ta_s + ta_m  # first step, Ta
        base_pred = bd['pred'][:, 0, 0] * ta_s + ta_m
        agri_pred = ad['pred'][:, 0, 0] * ta_s + ta_m

        # Base vs True
        plot_bland_altman(ax, true_vals, agri_pred,
                          title=f'{station}: AgriTTA vs Observed',
                          method_a_name='Observed', method_b_name='AgriTTA',
                          palette='cool4', point_size=8, alpha=0.3)
    fig.tight_layout()
    save(fig, 'fig_bland_altman')


# ============================================================
# Fig 7: Lollipop (方法排名)
# ============================================================
def fig_lollipop():
    print('Fig: lollipop (method ranking)', flush=True)
    methods_rank = ['AgriTTA', 'DynaTTA', 'TAFAS', 'RevIN']
    avg_imps = []
    for method in methods_rank:
        all_imps = []
        for sc in ['A', 'B', 'C']:
            all_imps.extend(get_improvements(sc, method))
        avg_imps.append(np.mean(all_imps))

    fig, ax = plt.subplots(figsize=(8, 4))
    plot_lollipop(ax, methods_rank, avg_imps,
                  title='Average Improvement vs Base (%)',
                  xlabel='Improvement (%)', palette='cool4',
                  sort=False, horizontal=True, color_by_value=True,
                  value_fmt='.2f', baseline=0)
    save(fig, 'fig_lollipop_ranking')


# ============================================================
# Fig 8: 收敛曲线 (3场景)
# ============================================================
def fig_convergence():
    print('Fig: convergence curves', flush=True)
    dyn_dir = os.path.join(FD, 'adaptation_dynamics')
    SC_STATIONS = {
        'A': ['实验站','王庄','育苗园','槐桥','南里岳'],
        'B': ['槐桥','南里岳','安寨'],
        'C': STATIONS,
    }
    mc = ['#E15759', '#4E79A7', '#59A14F']

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for si, sc in enumerate(['A', 'B', 'C']):
        ax = axes[si]
        for mi, model in enumerate(MODELS):
            el = []
            for st in SC_STATIONS[sc]:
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
                ax.plot(ep, m2, 'o-', color=mc[mi], label=model, lw=1.8, ms=5)
                ax.fill_between(ep, m2-s2, m2+s2, alpha=0.12, color=mc[mi])
        ax.set_xlabel('Pre-adaptation Epoch', fontsize=11)
        if si == 0: ax.set_ylabel('Loss', fontsize=11)
        ax.set_title(f'Scenario {sc}', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout()
    save(fig, 'fig_convergence')


# ============================================================
# Fig 9: 预测时序 (composite: 2站对比)
# ============================================================
def fig_prediction_case():
    print('Fig: prediction case', flush=True)
    ta_m, ta_s = norm_params['Ta']['mean'], norm_params['Ta']['std']
    pred_dir = os.path.join(FD, 'predictions')

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)
    for i, station in enumerate(['安寨', '南里岳']):
        ax = axes[i]
        base_f = os.path.join(pred_dir, f'C_TimeMixer_{station}_Base.npz')
        agri_f = os.path.join(pred_dir, f'C_TimeMixer_{station}_AgriTTA.npz')
        if not os.path.exists(base_f): continue

        bd = np.load(base_f); ad = np.load(agri_f)
        tv = bd['true'][:, :, 0] * ta_s + ta_m
        bp = bd['pred'][:, :, 0] * ta_s + ta_m
        ap = ad['pred'][:, :, 0] * ta_s + ta_m

        pk = np.argmax(tv.mean(axis=1)); s = max(0, pk-25); e = min(len(tv), s+50)
        tt, tb, ta2 = tv[s:e, 0], bp[s:e, 0], ap[s:e, 0]
        xa = np.arange(len(tt)) * 0.5

        ax.plot(xa, tt, 'k-', lw=2, label='Observed', zorder=3)
        ax.plot(xa, tb, '--', color='#888888', lw=1.3, label='Base', alpha=0.8)
        ax.plot(xa, ta2, '-', color='#E15759', lw=1.5, label='AgriTTA', alpha=0.9)
        ax.axhline(y=35, color='red', ls=':', alpha=0.3)
        ax.axhspan(35, max(tt.max(), 42), alpha=0.05, color='red')

        # 标注
        errors = np.abs(tb - tt)
        worst = np.argmax(errors)
        ax.annotate(f'Base err: {errors[worst]:.1f}°C', xy=(xa[worst], tb[worst]),
                    xytext=(xa[worst]+2, tb[worst]-3), fontsize=8,
                    arrowprops=dict(arrowstyle='->', color='#888'), color='#888')

        ax.set_ylabel('Temperature (°C)', fontsize=11)
        ax.set_title(f'Station: {station}', fontsize=11, fontweight='bold', fontproperties=CJK)
        ax.legend(fontsize=9, loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    axes[-1].set_xlabel('Time (hours)', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig_prediction_case')


# ============================================================
# Fig 10: Forest Plot (方法排名+CI)
# ============================================================
def fig_forest():
    print('Fig: forest plot', flush=True)
    methods = ['AgriTTA', 'DynaTTA', 'TAFAS', 'RevIN']
    names, vals, ci_lo, ci_hi = [], [], [], []
    for method in methods:
        all_imps = []
        for sc in ['A', 'B', 'C']:
            all_imps.extend(get_improvements(sc, method))
        m, s = np.mean(all_imps), np.std(all_imps)
        names.append(method); vals.append(m)
        ci_lo.append(m - s); ci_hi.append(m + s)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    plot_forest(ax, names, vals, ci_low=ci_lo, ci_high=ci_hi,
                title='Method Ranking with Confidence Intervals',
                xlabel='Average Improvement vs Base (%)',
                palette='cool4', reference_line=0, sort_by_value=True)
    save(fig, 'fig_forest_ranking')


# ============================================================
def main():
    print('=' * 50, flush=True)
    print('8-variable Thesis Figures', flush=True)
    print(f'Output: {FIG_DIR}', flush=True)
    print('=' * 50, flush=True)

    fig_box_jitter()
    fig_slope()
    fig_waterfall()
    fig_ridgeline()
    fig_hparam_heatmap()
    fig_bland_altman()
    fig_lollipop()
    fig_convergence()
    fig_prediction_case()
    fig_forest()

    print('\n' + '=' * 50, flush=True)
    for f in sorted(os.listdir(FIG_DIR)):
        sz = os.path.getsize(os.path.join(FIG_DIR, f))
        print(f'  {f} ({sz//1024}KB)', flush=True)
    print('Done!', flush=True)

if __name__ == '__main__':
    main()
