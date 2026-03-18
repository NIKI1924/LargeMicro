#!/usr/bin/env python3
"""v2 Figures B-E: Baseline/Ablation+Hparam/ExtremeCase/Ranking"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.font_manager import FontProperties
import seaborn as sns

sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code/templates')
from waterfall import plot_waterfall
from forest_plot import plot_forest
from slope_chart import plot_slope

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif'],
    'axes.unicode_minus': False, 'font.size': 9,
    'axes.linewidth': 0.8,
})
CJK = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc', size=8)

BD = '/home/deploy/weatherxrx/LargeMicro4090'
R8 = os.path.join(BD, 'results/8var')
FD = os.path.join(R8, 'figure_data')
FIG = os.path.join(BD, 'figures/thesis_8var')
DPI = 300

baseline = pd.read_csv(os.path.join(R8, 'baseline_results.csv'))
fair = pd.read_csv(os.path.join(R8, 'fair_final_results.csv'))
ablation = pd.read_csv(os.path.join(R8, 'ablation_results.csv'))
grid = pd.read_csv(os.path.join(FD, 'grid_search', 'grid_results.csv'))
norm = json.load(open(os.path.join(BD, 'data/normalization_params.json')))

MODELS3 = ['iTransformer', 'PatchTST', 'TimeMixer']
MODELS5 = ['TimeMixer', 'PatchTST', 'iTransformer', 'DLinear', 'TimesNet']
METHODS = ['RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']
STATIONS = ['实验站','王庄','育苗园','槐桥','南里岳','安寨','白寨','大河道','侯村','依庄']

def save(fig, name):
    out = os.path.join(FIG, f'{name}.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  {name}.png ({os.path.getsize(out)//1024}KB)', flush=True)

def semi_open(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


# ============================================================
# Fig-B: Baseline全景 (热力图 + 折线+std + 逐站箱线)
# ============================================================
def fig_B():
    print('Fig-B: Baseline Panorama', flush=True)
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1], hspace=0.3, wspace=0.25,
                           left=0.06, right=0.96, top=0.94, bottom=0.06)

    # a) 热力图: 5模型×4窗口 (每cell=10站均值MSE)
    ax_a = fig.add_subplot(gs[0, 0])
    horizons = [24, 48, 96, 336]
    heat_data = {}
    for model in MODELS5:
        row = []
        for h in horizons:
            rows = baseline[(baseline['model']==model) & (baseline['horizon']==h)]
            row.append(rows['MSE'].mean() if len(rows)>0 else np.nan)
        heat_data[model] = row
    df_h = pd.DataFrame(heat_data, index=[f'H={h}' for h in horizons]).T
    sns.heatmap(df_h, ax=ax_a, cmap='YlOrRd', annot=True, fmt='.4f',
                annot_kws={'size': 9}, linewidths=0.5, linecolor='white',
                cbar_kws={'label': 'MSE', 'shrink': 0.8})
    ax_a.set_title('Model × Horizon MSE (10-station mean)', fontsize=11, fontweight='bold')
    ax_a.text(-0.08, 1.05, 'a)', transform=ax_a.transAxes, fontsize=12, fontweight='bold')

    # b) 折线+误差带: MSE vs Horizon
    ax_b = fig.add_subplot(gs[0, 1])
    colors = ['#E15759', '#4E79A7', '#59A14F', '#F28E2B', '#B07AA1']
    for i, model in enumerate(MODELS5):
        means, stds = [], []
        for h in horizons:
            rows = baseline[(baseline['model']==model) & (baseline['horizon']==h)]
            means.append(rows['MSE'].mean()); stds.append(rows['MSE'].std())
        means, stds = np.array(means), np.array(stds)
        ax_b.plot(horizons, means, 'o-', color=colors[i], label=model, lw=2, ms=6)
        ax_b.fill_between(horizons, means-stds, means+stds, alpha=0.1, color=colors[i])
    ax_b.set_xlabel('Prediction Horizon (steps)'); ax_b.set_ylabel('MSE')
    ax_b.set_xticks(horizons)
    ax_b.set_xticklabels(['24\n(12h)', '48\n(24h)', '96\n(48h)', '336\n(7d)'])
    ax_b.legend(fontsize=8, ncol=2); ax_b.grid(True, alpha=0.2); semi_open(ax_b)
    ax_b.set_title('MSE vs Prediction Horizon', fontsize=11, fontweight='bold')
    ax_b.text(-0.08, 1.05, 'b)', transform=ax_b.transAxes, fontsize=12, fontweight='bold')

    # c) 逐站箱线(H=24, 3模型)
    ax_c = fig.add_subplot(gs[1, 0])
    box_data = []
    for station in STATIONS:
        for model in MODELS3:
            rows = baseline[(baseline['model']==model) & (baseline['horizon']==24) &
                            (baseline['station']==station)]
            for _, r in rows.iterrows():
                box_data.append({'Station': station, 'Model': model, 'MSE': r['MSE']})
    if box_data:
        df_box = pd.DataFrame(box_data)
        sns.boxplot(data=df_box, x='Station', y='MSE', hue='Model', ax=ax_c,
                    palette=colors[:3], linewidth=0.8, fliersize=3, width=0.7)
        sns.stripplot(data=df_box, x='Station', y='MSE', hue='Model', ax=ax_c,
                      palette=colors[:3], size=3, alpha=0.6, dodge=True, legend=False)
    ax_c.set_xticklabels(STATIONS, fontproperties=CJK, rotation=45, ha='right')
    ax_c.set_title('Per-Station MSE (H=24, Top-3 Models)', fontsize=11, fontweight='bold')
    ax_c.legend(fontsize=8); ax_c.grid(True, axis='y', alpha=0.2); semi_open(ax_c)
    ax_c.text(-0.08, 1.05, 'c)', transform=ax_c.transAxes, fontsize=12, fontweight='bold')

    # d) 大热力图: 5模型×10站 (H=24)
    ax_d = fig.add_subplot(gs[1, 1])
    heat2 = {}
    for model in MODELS5:
        row = []
        for station in STATIONS:
            rows = baseline[(baseline['model']==model) & (baseline['horizon']==24) &
                            (baseline['station']==station)]
            row.append(rows['MSE'].values[0] if len(rows)>0 else np.nan)
        heat2[model] = row
    df_h2 = pd.DataFrame(heat2, index=STATIONS).T
    sns.heatmap(df_h2, ax=ax_d, cmap='YlOrRd', annot=True, fmt='.3f',
                annot_kws={'size': 7}, linewidths=0.3, linecolor='white',
                cbar_kws={'label': 'MSE', 'shrink': 0.8})
    ax_d.set_xticklabels(STATIONS, fontproperties=CJK, rotation=45, ha='right')
    ax_d.set_title('Model × Station MSE (H=24)', fontsize=11, fontweight='bold')
    ax_d.text(-0.08, 1.05, 'd)', transform=ax_d.transAxes, fontsize=12, fontweight='bold')

    fig.suptitle('Baseline Model Performance Overview (8-variable)',
                 fontsize=14, fontweight='bold', y=0.98)
    save(fig, 'v2_figB_baseline_panorama')


# ============================================================
# Fig-C: 消融+超参数+收敛 (4面板)
# ============================================================
def fig_C():
    print('Fig-C: Ablation + Hparam + Convergence', flush=True)
    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.25,
                           left=0.06, right=0.96, top=0.93, bottom=0.07)

    # a) 消融瀑布(3模型分层)
    ax_a = fig.add_subplot(gs[0, 0])
    abl_names = ['A_Base', 'B_+GCM默认', 'C_+优化参数', 'D_+预适应']
    labels = ['Base', '+GCM\n(Default)', '+Optimized\nParams', '+Pre-adapt\n(AgriTTA)']
    mc = ['#4E79A7', '#59A14F', '#E15759']
    x = np.arange(len(abl_names))
    w = 0.25
    for mi, model in enumerate(MODELS3):
        vals = [ablation[(ablation['model']==model) & (ablation['ablation']==a)]['MSE'].mean()
                for a in abl_names]
        ax_a.bar(x + (mi-1)*w, vals, w, label=model, color=mc[mi], edgecolor='white', lw=0.5)
    # 增量标注
    avg_vals = [ablation[ablation['ablation']==a]['MSE'].mean() for a in abl_names]
    for i in range(1, len(avg_vals)):
        d = (avg_vals[i-1]-avg_vals[i])/avg_vals[0]*100
        if abs(d)>0.5:
            ax_a.annotate(f'{d:+.1f}%', xy=(i, max(avg_vals[i-1],avg_vals[i])+0.01),
                          fontsize=9, ha='center', fontweight='bold', color='#E15759')
    ax_a.set_xticks(x); ax_a.set_xticklabels(labels, fontsize=9)
    ax_a.set_ylabel('MSE'); ax_a.legend(fontsize=8); ax_a.grid(True, axis='y', alpha=0.2); semi_open(ax_a)
    ax_a.set_title('Ablation Study (Scene C)', fontsize=11, fontweight='bold')
    ax_a.text(-0.08, 1.05, 'a)', transform=ax_a.transAxes, fontsize=12, fontweight='bold')

    # b) 超参数热力图
    ax_b = fig.add_subplot(gs[0, 1])
    pivot = grid.groupby(['gate', 'lr'])['MSE'].mean().reset_index()
    gates = sorted(pivot['gate'].unique()); lrs = sorted(pivot['lr'].unique())
    base_mse = ablation[ablation['ablation']=='A_Base']['MSE'].mean()
    mat = np.zeros((len(gates), len(lrs)))
    for i, g in enumerate(gates):
        for j, l in enumerate(lrs):
            row = pivot[(pivot['gate']==g) & (pivot['lr']==l)]
            mat[i,j] = (base_mse - row['MSE'].values[0]) / base_mse * 100 if len(row)>0 else 0
    sns.heatmap(mat, ax=ax_b, cmap='RdYlGn', annot=True, fmt='.1f', annot_kws={'size': 8},
                xticklabels=[f'{l:.0e}' for l in lrs],
                yticklabels=[f'{g:.2f}' for g in gates],
                linewidths=0.5, linecolor='white', cbar_kws={'label': 'Improvement (%)'})
    ax_b.set_xlabel('Learning Rate'); ax_b.set_ylabel('Init Gate')
    ax_b.set_title('Hyperparameter Grid Search (5×5)', fontsize=11, fontweight='bold')
    ax_b.text(-0.08, 1.05, 'b)', transform=ax_b.transAxes, fontsize=12, fontweight='bold')

    # c) 收敛曲线(场景A vs C)
    dyn_dir = os.path.join(FD, 'adaptation_dynamics')
    SC_ST = {'A': STATIONS[:5], 'C': STATIONS}
    mc2 = ['#E15759', '#4E79A7', '#59A14F']

    for si, (sc, panel_gs) in enumerate(zip(['A', 'C'], [gs[1, 0], gs[1, 1]])):
        ax = fig.add_subplot(panel_gs)
        for mi, model in enumerate(MODELS3):
            el = []
            for st in SC_ST[sc]:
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
                ax.plot(ep, m2, 'o-', color=mc2[mi], label=model, lw=1.8, ms=5)
                ax.fill_between(ep, m2-s2, m2+s2, alpha=0.12, color=mc2[mi])
                # 个体线(淡色)
                for row in arr:
                    ax.plot(np.arange(1, len(row)+1), row, color=mc2[mi], alpha=0.08, lw=0.5)
        ax.set_xlabel('Pre-adaptation Epoch'); ax.set_ylabel('Loss' if si==0 else '')
        ax.set_title(f'Convergence — Scenario {sc}', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.2); semi_open(ax)
        ax.text(-0.08, 1.05, f'{"cd"[si]})', transform=ax.transAxes, fontsize=12, fontweight='bold')

    fig.suptitle('AgriTTA Design Analysis: Ablation, Hyperparameters, and Convergence',
                 fontsize=14, fontweight='bold', y=0.98)
    save(fig, 'v2_figC_ablation_hparam')


# ============================================================
# Fig-D: 极端天气案例 (地图+4站时序+误差)
# ============================================================
def fig_D():
    print('Fig-D: Extreme Weather Cases', flush=True)
    ta_m, ta_s = norm['Ta']['mean'], norm['Ta']['std']
    pred_dir = os.path.join(FD, 'predictions')

    fig = plt.figure(figsize=(18, 14))
    gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 0.8], hspace=0.3, wspace=0.25,
                           left=0.06, right=0.96, top=0.95, bottom=0.05)

    # a-d) 4站时序预测
    case_stations = ['安寨', '大河道', '南里岳', '育苗园']
    for i, station in enumerate(case_stations):
        row, col = i // 2, i % 2
        ax = fig.add_subplot(gs[row, col])

        base_f = os.path.join(pred_dir, f'C_TimeMixer_{station}_Base.npz')
        agri_f = os.path.join(pred_dir, f'C_TimeMixer_{station}_AgriTTA.npz')
        if not os.path.exists(base_f): continue

        bd = np.load(base_f); ad = np.load(agri_f)
        tv = bd['true'][:,:,0]*ta_s+ta_m; bp = bd['pred'][:,:,0]*ta_s+ta_m; ap = ad['pred'][:,:,0]*ta_s+ta_m
        pk = np.argmax(tv.mean(axis=1)); s=max(0,pk-20); e=min(len(tv),s+40)
        tt, tb, ta2 = tv[s:e,0], bp[s:e,0], ap[s:e,0]
        xa = np.arange(len(tt))*0.5

        ax.plot(xa, tt, 'k-', lw=2, label='Observed', zorder=3)
        ax.plot(xa, tb, '--', color='#888', lw=1.2, label='Base', alpha=0.8)
        ax.plot(xa, ta2, '-', color='#E15759', lw=1.5, label='AgriTTA', alpha=0.9)
        # 误差阴影
        ax.fill_between(xa, tt, tb, alpha=0.08, color='gray', label='Base error')
        ax.fill_between(xa, tt, ta2, alpha=0.08, color='red', label='AgriTTA error')
        ax.axhline(y=35, color='red', ls=':', alpha=0.3)
        ax.axhspan(35, max(tt.max(), 42), alpha=0.04, color='red')

        # RMSE标注
        rmse_base = np.sqrt(np.mean((tb-tt)**2))
        rmse_agri = np.sqrt(np.mean((ta2-tt)**2))
        ax.text(0.02, 0.95, f'Base RMSE: {rmse_base:.2f}°C\nAgriTTA RMSE: {rmse_agri:.2f}°C',
                transform=ax.transAxes, fontsize=8, va='top',
                bbox=dict(boxstyle='round', fc='white', ec='gray', alpha=0.8))

        ax.set_ylabel('Temperature (°C)'); ax.set_xlabel('Time (hours)' if row==1 else '')
        ax.set_title(f'{station}', fontsize=11, fontweight='bold', fontproperties=CJK)
        ax.legend(fontsize=7, ncol=3, loc='lower right'); ax.grid(True, alpha=0.2); semi_open(ax)
        ax.text(-0.06, 1.05, f'{chr(97+i)})', transform=ax.transAxes, fontsize=12, fontweight='bold')

    # e) 误差直方图叠加 (所有站合并)
    ax_e = fig.add_subplot(gs[2, 0])
    all_base_err, all_agri_err = [], []
    for station in STATIONS:
        bf = os.path.join(pred_dir, f'C_TimeMixer_{station}_Base.npz')
        af = os.path.join(pred_dir, f'C_TimeMixer_{station}_AgriTTA.npz')
        if not os.path.exists(bf): continue
        bd = np.load(bf); ad = np.load(af)
        all_base_err.extend(np.abs(bd['pred'][:,0,0] - bd['true'][:,0,0]).tolist())
        all_agri_err.extend(np.abs(ad['pred'][:,0,0] - ad['true'][:,0,0]).tolist())

    ax_e.hist(all_base_err, bins=50, alpha=0.5, color='#888', label=f'Base (mean={np.mean(all_base_err):.3f})', density=True)
    ax_e.hist(all_agri_err, bins=50, alpha=0.5, color='#E15759', label=f'AgriTTA (mean={np.mean(all_agri_err):.3f})', density=True)
    ax_e.axvline(np.mean(all_base_err), color='#555', ls='--', lw=1)
    ax_e.axvline(np.mean(all_agri_err), color='#E15759', ls='--', lw=1)
    ax_e.set_xlabel('Absolute Error (normalized)'); ax_e.set_ylabel('Density')
    ax_e.set_title('Error Distribution (All Stations, Scene C)', fontsize=11, fontweight='bold')
    ax_e.legend(fontsize=8); ax_e.grid(True, alpha=0.2); semi_open(ax_e)
    ax_e.text(-0.06, 1.05, 'e)', transform=ax_e.transAxes, fontsize=12, fontweight='bold')

    # f) 逐站改进率柱状图
    ax_f = fig.add_subplot(gs[2, 1])
    imp_by_station = {}
    for station in STATIONS:
        b = ablation[(ablation['station']==station) & (ablation['ablation']=='A_Base')]['MSE'].mean()
        a = ablation[(ablation['station']==station) & (ablation['ablation']=='D_+预适应')]['MSE'].mean()
        imp_by_station[station] = (b-a)/b*100 if b>0 else 0
    sorted_stations = sorted(imp_by_station.keys(), key=lambda s: imp_by_station[s], reverse=True)
    vals = [imp_by_station[s] for s in sorted_stations]
    colors_bar = ['#59A14F' if v>0 else '#E15759' for v in vals]
    bars = ax_f.barh(range(len(sorted_stations)), vals, color=colors_bar, edgecolor='white', lw=0.5)
    ax_f.set_yticks(range(len(sorted_stations)))
    ax_f.set_yticklabels(sorted_stations, fontproperties=CJK, fontsize=8)
    for i, v in enumerate(vals):
        ax_f.text(v+0.5, i, f'{v:.1f}%', va='center', fontsize=8)
    ax_f.set_xlabel('Improvement (%)'); ax_f.invert_yaxis()
    ax_f.set_title('Per-Station AgriTTA Improvement (Scene C)', fontsize=11, fontweight='bold')
    ax_f.grid(True, axis='x', alpha=0.2); semi_open(ax_f)
    ax_f.text(-0.06, 1.05, 'f)', transform=ax_f.transAxes, fontsize=12, fontweight='bold')

    fig.suptitle('Extreme Weather Prediction: Case Studies and Error Analysis',
                 fontsize=14, fontweight='bold', y=0.98)
    save(fig, 'v2_figD_extreme_cases')


# ============================================================
# Fig-E: 方法综合排名 (森林+斜率+逐场景分组)
# ============================================================
def fig_E():
    print('Fig-E: Method Ranking Composite', flush=True)

    def get_imps(sc, method):
        imps = []
        sc_data = fair[fair['scenario']==sc]
        for model in MODELS3:
            if method=='AgriTTA' and sc=='C':
                for stn in ablation['station'].unique():
                    b = ablation[(ablation['station']==stn)&(ablation['ablation']=='A_Base')&(ablation['model']==model)]['MSE'].values
                    a = ablation[(ablation['station']==stn)&(ablation['ablation']=='D_+预适应')&(ablation['model']==model)]['MSE'].values
                    if len(b)>0 and len(a)>0: imps.append((b[0]-a[0])/b[0]*100)
            else:
                br = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]
                mr = sc_data[(sc_data['model']==model)&(sc_data['method']==method)]
                for stn in br['station'].unique():
                    bv=br[br['station']==stn]['MSE'].values; mv=mr[mr['station']==stn]['MSE'].values
                    if len(bv)>0 and len(mv)>0: imps.append((bv[0]-mv[0])/bv[0]*100)
        return imps

    fig = plt.figure(figsize=(18, 8))
    gs = gridspec.GridSpec(1, 3, wspace=0.25, left=0.05, right=0.96, top=0.90, bottom=0.08)

    # a) 森林图(逐场景分组, 12行)
    ax_a = fig.add_subplot(gs[0])
    names, vals, ci_lo, ci_hi = [], [], [], []
    for sc in ['A', 'B', 'C']:
        for method in METHODS:
            imps = get_imps(sc, method)
            m, s = np.mean(imps), np.std(imps)
            names.append(f'{method} (Sc.{sc})')
            vals.append(m); ci_lo.append(m-s); ci_hi.append(m+s)
    plot_forest(ax_a, names, vals, ci_low=ci_lo, ci_high=ci_hi,
                title='Per-Scenario Method Performance', xlabel='Improvement (%)',
                palette='cool4', reference_line=0, sort_by_value=False)
    ax_a.text(-0.06, 1.03, 'a)', transform=ax_a.transAxes, fontsize=12, fontweight='bold')

    # b) 斜率图
    ax_b = fig.add_subplot(gs[1])
    s_names, s_left, s_right = [], [], []
    for sc in ['A', 'B', 'C']:
        for model in MODELS3:
            sc_data = fair[fair['scenario']==sc]
            base = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]['MSE'].mean()
            if sc=='C':
                agri = ablation[(ablation['model']==model)&(ablation['ablation']=='D_+预适应')]['MSE'].mean()
            else:
                agri = sc_data[(sc_data['model']==model)&(sc_data['method']=='AgriTTA')]['MSE'].mean()
            s_names.append(f'{model[:5]}\n(Sc.{sc})'); s_left.append(base); s_right.append(agri)
    plot_slope(ax_b, s_names, s_left, s_right, left_label='Base', right_label='AgriTTA',
               title='MSE: Base → AgriTTA', value_fmt='.3f', linewidth=2)
    ax_b.text(-0.06, 1.03, 'b)', transform=ax_b.transAxes, fontsize=12, fontweight='bold')

    # c) 分组柱状图(逐模型逐场景)
    ax_c = fig.add_subplot(gs[2])
    x = np.arange(len(MODELS3))
    w = 0.2
    sc_colors = {'A': '#4E79A7', 'B': '#59A14F', 'C': '#E15759'}
    for si, sc in enumerate(['A', 'B', 'C']):
        vals_bar = []
        for model in MODELS3:
            imps = get_imps(sc, 'AgriTTA')
            # 按模型过滤: 前N个属于该模型
            # 简化: 用全部均值
            sc_data = fair[fair['scenario']==sc]
            base = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]['MSE'].mean()
            if sc=='C':
                agri = ablation[(ablation['model']==model)&(ablation['ablation']=='D_+预适应')]['MSE'].mean()
            else:
                agri = sc_data[(sc_data['model']==model)&(sc_data['method']=='AgriTTA')]['MSE'].mean()
            vals_bar.append((base-agri)/base*100 if base>0 else 0)
        ax_c.bar(x + (si-1)*w, vals_bar, w, label=f'Scene {sc}', color=sc_colors[sc],
                 edgecolor='white', lw=0.5)
        for j, v in enumerate(vals_bar):
            ax_c.text(x[j]+(si-1)*w, v+0.5, f'{v:.1f}', ha='center', fontsize=7)
    ax_c.set_xticks(x); ax_c.set_xticklabels(MODELS3, fontsize=10)
    ax_c.set_ylabel('AgriTTA Improvement (%)'); ax_c.legend(fontsize=9)
    ax_c.axhline(y=0, color='black', lw=0.6); ax_c.grid(True, axis='y', alpha=0.2); semi_open(ax_c)
    ax_c.set_title('AgriTTA Improvement by Model × Scenario', fontsize=11, fontweight='bold')
    ax_c.text(-0.06, 1.03, 'c)', transform=ax_c.transAxes, fontsize=12, fontweight='bold')

    fig.suptitle('Method Ranking and AgriTTA Performance Analysis',
                 fontsize=14, fontweight='bold', y=0.96)
    save(fig, 'v2_figE_ranking_composite')


# ============================================================
def main():
    print('='*50, flush=True)
    print('v2 Figures B-E', flush=True)
    print('='*50, flush=True)
    fig_B()
    fig_C()
    fig_D()
    fig_E()
    print('\nAll v2 figures:', flush=True)
    for f in sorted(os.listdir(FIG)):
        if f.startswith('v2_'):
            print(f'  {f} ({os.path.getsize(os.path.join(FIG,f))//1024}KB)', flush=True)
    print('Done!', flush=True)

if __name__ == '__main__':
    main()
