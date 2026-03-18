#!/usr/bin/env python3
"""
v3 全部图表 - Times New Roman + SimSun + 修复所有问题
修复:
1. 字体: TNR英文 + SimSun中文
2. 去掉RevIN(附录), 只比较TAFAS/DynaTTA/AgriTTA
3. Fig-E拆分重做
4. 误差阴影改细线
5. 颜色对比度提高
"""
import os, sys, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.font_manager as fm
import seaborn as sns

# 强制重建字体缓存
fm._load_fontmanager(try_read_cache=False)

# 字体配置: Times New Roman + SimSun
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'SimSun', 'DejaVu Serif'],
    'axes.unicode_minus': False,
    'font.size': 10,
    'axes.linewidth': 0.8,
    'mathtext.fontset': 'stix',
})

# SimSun FontProperties (用于强制中文)
SIMSUN = fm.FontProperties(fname='/home/deploy/.local/share/fonts/simsun.ttc', size=9)
SIMSUN_S = fm.FontProperties(fname='/home/deploy/.local/share/fonts/simsun.ttc', size=8)
SIMSUN_T = fm.FontProperties(fname='/home/deploy/.local/share/fonts/simsun.ttc', size=11)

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
# 只比3个GCM方法(去掉RevIN)
METHODS3 = ['TAFAS', 'DynaTTA', 'AgriTTA']
METHODS4 = ['RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']
MC3 = {'TAFAS': '#4E79A7', 'DynaTTA': '#59A14F', 'AgriTTA': '#E15759'}
STATIONS = ['实验站','王庄','育苗园','槐桥','南里岳','安寨','白寨','大河道','侯村','依庄']
STN_EN = {'实验站':'EXP','王庄':'WZ','育苗园':'YMY','槐桥':'HQ','南里岳':'NLY',
           '安寨':'AZ','白寨':'BZ','大河道':'DHD','侯村':'HC','依庄':'YZ'}

def save(fig, name):
    out = os.path.join(FIG, f'{name}.png')
    fig.savefig(out, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  {name}.png ({os.path.getsize(out)//1024}KB)', flush=True)

def semi(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

def label(ax, t, x=-0.08, y=1.06):
    ax.text(x, y, t, transform=ax.transAxes, fontsize=13, fontweight='bold', va='top')

def get_imps(sc, model, method):
    result = {}
    sc_data = fair[fair['scenario']==sc]
    if method=='AgriTTA' and sc=='C':
        for stn in ablation['station'].unique():
            b = ablation[(ablation['station']==stn)&(ablation['ablation']=='A_Base')&(ablation['model']==model)]['MSE'].values
            a = ablation[(ablation['station']==stn)&(ablation['ablation']=='D_+预适应')&(ablation['model']==model)]['MSE'].values
            if len(b)>0 and len(a)>0: result[stn] = (b[0]-a[0])/b[0]*100
    else:
        br = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]
        mr = sc_data[(sc_data['model']==model)&(sc_data['method']==method)]
        for stn in br['station'].unique():
            bv=br[br['station']==stn]['MSE'].values; mv=mr[mr['station']==stn]['MSE'].values
            if len(bv)>0 and len(mv)>0: result[stn] = (bv[0]-mv[0])/bv[0]*100
    return result


# ============================================================
# Fig-A: 主结果 (3场景×3模型×3方法, 去掉RevIN)
# ============================================================
def figA():
    print('Fig-A: Main Result (no RevIN)', flush=True)
    fig = plt.figure(figsize=(18, 13))
    gs = gridspec.GridSpec(3, 4, width_ratios=[1,1,1,0.8], hspace=0.35, wspace=0.25,
                           left=0.06, right=0.95, top=0.93, bottom=0.06)
    heat_data = []

    for ri, sc in enumerate(['A', 'B', 'C']):
        for ci, model in enumerate(MODELS3):
            ax = fig.add_subplot(gs[ri, ci])
            md = {}
            for method in METHODS3:
                si = get_imps(sc, model, method)
                md[method] = list(si.values())
                for stn, imp in si.items():
                    heat_data.append({'sc': sc, 'model': model, 'method': method, 'stn': stn, 'imp': imp})

            pos = np.arange(len(METHODS3))
            bp = ax.boxplot([md[m] for m in METHODS3], positions=pos, widths=0.5,
                            patch_artist=True, showfliers=False,
                            medianprops=dict(color='black', lw=1.5),
                            whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
            for patch, m in zip(bp['boxes'], METHODS3):
                patch.set_facecolor(MC3[m]); patch.set_alpha(0.35); patch.set_edgecolor(MC3[m])
            for i, m in enumerate(METHODS3):
                vals = md[m]
                jit = np.random.normal(0, 0.07, len(vals))
                ax.scatter(pos[i]+jit, vals, s=22, alpha=0.7, color=MC3[m],
                           edgecolors='#333', linewidths=0.3, zorder=3)

            ax.axhline(0, color='black', lw=0.5, alpha=0.3)
            ax.set_xticks(pos); ax.set_xticklabels(METHODS3, fontsize=9)
            if ri==0: ax.set_title(model, fontsize=12, fontweight='bold')
            sc_labels = {'A': 'Scenario A\n(Temporal)', 'B': 'Scenario B\n(Spatial)', 'C': 'Scenario C\n(Extreme)'}
            if ci==0: ax.set_ylabel(sc_labels[sc], fontsize=10, fontweight='bold')
            label(ax, f'{chr(97+ri*3+ci)})')
            ax.grid(True, axis='y', alpha=0.15); semi(ax)

    # 右侧热力图
    ax_h = fig.add_subplot(gs[:, 3])
    df_h = pd.DataFrame(heat_data)
    piv = df_h.groupby(['method','sc','model'])['imp'].mean().reset_index()
    mat = piv.pivot_table(index='method', columns=['sc','model'], values='imp')
    mat = mat.reindex(METHODS3)
    cols = [(s,m) for s in ['A','B','C'] for m in MODELS3]
    mat = mat[[c for c in cols if c in mat.columns]]
    cl = [f'{s}-{m[:5]}' for s,m in mat.columns]

    sns.heatmap(mat.values, ax=ax_h, cmap='RdYlGn', center=0, annot=True, fmt='.1f',
                annot_kws={'size':8}, xticklabels=cl, yticklabels=METHODS3,
                linewidths=0.5, linecolor='white', cbar_kws={'label':'Improvement (%)', 'shrink':0.4})
    ax_h.set_title('Summary', fontsize=11, fontweight='bold')
    ax_h.tick_params(labelsize=7)
    label(ax_h, 'j)', x=-0.15)

    fig.suptitle('TTA Method Comparison: 3 Scenarios × 3 Models (8-variable, H=24)',
                 fontsize=14, fontweight='bold', y=0.97)
    save(fig, 'v3_figA_main_result')


# ============================================================
# Fig-B: Baseline全景 (同v2但修复字体)
# ============================================================
def figB():
    print('Fig-B: Baseline Panorama', flush=True)
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, hspace=0.3, wspace=0.25, left=0.06, right=0.96, top=0.94, bottom=0.06)
    horizons = [24,48,96,336]
    colors5 = ['#E15759','#4E79A7','#59A14F','#F28E2B','#B07AA1']

    # a) 热力图
    ax_a = fig.add_subplot(gs[0,0])
    hd = {}
    for model in MODELS5:
        hd[model] = [baseline[(baseline['model']==model)&(baseline['horizon']==h)]['MSE'].mean() for h in horizons]
    df_h = pd.DataFrame(hd, index=[f'H={h}' for h in horizons]).T
    sns.heatmap(df_h, ax=ax_a, cmap='YlOrRd', annot=True, fmt='.4f', annot_kws={'size':9},
                linewidths=0.5, linecolor='white', cbar_kws={'label':'MSE'})
    ax_a.set_title('Model × Horizon MSE', fontsize=11, fontweight='bold')
    label(ax_a, 'a)')

    # b) 折线
    ax_b = fig.add_subplot(gs[0,1])
    for i, model in enumerate(MODELS5):
        ms = [baseline[(baseline['model']==model)&(baseline['horizon']==h)]['MSE'].mean() for h in horizons]
        ss = [baseline[(baseline['model']==model)&(baseline['horizon']==h)]['MSE'].std() for h in horizons]
        ms, ss = np.array(ms), np.array(ss)
        ax_b.plot(horizons, ms, 'o-', color=colors5[i], label=model, lw=2, ms=6)
        ax_b.fill_between(horizons, ms-ss, ms+ss, alpha=0.1, color=colors5[i])
    ax_b.set_xlabel('Prediction Horizon'); ax_b.set_ylabel('MSE')
    ax_b.set_xticks(horizons); ax_b.set_xticklabels(['24(12h)','48(24h)','96(48h)','336(7d)'])
    ax_b.legend(fontsize=8, ncol=2); ax_b.grid(True, alpha=0.2); semi(ax_b)
    ax_b.set_title('MSE vs Horizon (±1σ)', fontsize=11, fontweight='bold')
    label(ax_b, 'b)')

    # c) 逐站箱线(中文用SimSun, 英文缩写双标)
    ax_c = fig.add_subplot(gs[1,0])
    bdata = []
    for stn in STATIONS:
        for model in MODELS3:
            rows = baseline[(baseline['model']==model)&(baseline['horizon']==24)&(baseline['station']==stn)]
            for _, r in rows.iterrows():
                bdata.append({'Station': f'{stn}({STN_EN[stn]})', 'Model': model, 'MSE': r['MSE']})
    if bdata:
        df_b = pd.DataFrame(bdata)
        sns.boxplot(data=df_b, x='Station', y='MSE', hue='Model', ax=ax_c,
                    palette=colors5[:3], linewidth=0.8, width=0.7, fliersize=2)
        sns.stripplot(data=df_b, x='Station', y='MSE', hue='Model', ax=ax_c,
                      palette=colors5[:3], size=3, alpha=0.5, dodge=True, legend=False)
    ax_c.tick_params(axis='x', rotation=45, labelsize=7)
    ax_c.set_title('Per-Station MSE (H=24, Top-3)', fontsize=11, fontweight='bold')
    ax_c.legend(fontsize=7); ax_c.grid(True, axis='y', alpha=0.2); semi(ax_c)
    label(ax_c, 'c)')

    # d) 模型×站热力图
    ax_d = fig.add_subplot(gs[1,1])
    h2 = {}
    for model in MODELS5:
        row = []
        for stn in STATIONS:
            rows = baseline[(baseline['model']==model)&(baseline['horizon']==24)&(baseline['station']==stn)]
            row.append(rows['MSE'].values[0] if len(rows)>0 else np.nan)
        h2[model] = row
    df2 = pd.DataFrame(h2, index=[STN_EN[s] for s in STATIONS]).T
    sns.heatmap(df2, ax=ax_d, cmap='YlOrRd', annot=True, fmt='.3f', annot_kws={'size':7},
                linewidths=0.3, linecolor='white', cbar_kws={'label':'MSE'})
    ax_d.set_title('Model × Station MSE (H=24)', fontsize=11, fontweight='bold')
    label(ax_d, 'd)')

    fig.suptitle('Baseline Model Performance (8-variable)', fontsize=14, fontweight='bold', y=0.98)
    save(fig, 'v3_figB_baseline')


# ============================================================
# Fig-C: 消融+超参数+收敛
# ============================================================
def figC():
    print('Fig-C: Ablation + Hparam + Convergence', flush=True)
    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.25, left=0.06, right=0.96, top=0.93, bottom=0.07)
    mc = ['#4E79A7','#59A14F','#E15759']

    # a) 消融
    ax_a = fig.add_subplot(gs[0,0])
    abl_names = ['A_Base','B_+GCM默认','C_+优化参数','D_+预适应']
    labels = ['Base','+GCM','+Params','+Pre-adapt']
    x = np.arange(4); w = 0.25
    for mi, model in enumerate(MODELS3):
        vals = [ablation[(ablation['model']==model)&(ablation['ablation']==a)]['MSE'].mean() for a in abl_names]
        ax_a.bar(x+(mi-1)*w, vals, w, label=model, color=mc[mi], edgecolor='white', lw=0.5)
    avg = [ablation[ablation['ablation']==a]['MSE'].mean() for a in abl_names]
    for i in range(1, len(avg)):
        d = (avg[i-1]-avg[i])/avg[0]*100
        if abs(d)>0.5:
            ax_a.annotate(f'{d:+.1f}%', xy=(i, max(avg[i-1],avg[i])+0.008),
                          fontsize=10, ha='center', fontweight='bold', color='#E15759')
    ax_a.set_xticks(x); ax_a.set_xticklabels(labels, fontsize=9)
    ax_a.set_ylabel('MSE'); ax_a.legend(fontsize=8); ax_a.grid(True, axis='y', alpha=0.2); semi(ax_a)
    ax_a.set_title('Ablation Study (Scene C)', fontsize=11, fontweight='bold')
    label(ax_a, 'a)')

    # b) 超参数
    ax_b = fig.add_subplot(gs[0,1])
    piv = grid.groupby(['gate','lr'])['MSE'].mean().reset_index()
    gates = sorted(piv['gate'].unique()); lrs = sorted(piv['lr'].unique())
    bm = ablation[ablation['ablation']=='A_Base']['MSE'].mean()
    mat = np.zeros((len(gates), len(lrs)))
    for i,g in enumerate(gates):
        for j,l in enumerate(lrs):
            row = piv[(piv['gate']==g)&(piv['lr']==l)]
            mat[i,j] = (bm-row['MSE'].values[0])/bm*100 if len(row)>0 else 0
    sns.heatmap(mat, ax=ax_b, cmap='RdYlGn', annot=True, fmt='.1f', annot_kws={'size':8},
                xticklabels=[f'{l:.0e}' for l in lrs], yticklabels=[f'{g:.2f}' for g in gates],
                linewidths=0.5, linecolor='white', cbar_kws={'label':'Improvement (%)'})
    ax_b.set_xlabel('Learning Rate'); ax_b.set_ylabel('Init Gate')
    ax_b.set_title('Hyperparameter Grid (5×5)', fontsize=11, fontweight='bold')
    label(ax_b, 'b)')

    # c,d) 收敛
    dyn_dir = os.path.join(FD, 'adaptation_dynamics')
    SC_ST = {'A': STATIONS[:5], 'C': STATIONS}
    for si, (sc, pgs) in enumerate(zip(['A','C'], [gs[1,0], gs[1,1]])):
        ax = fig.add_subplot(pgs)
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
                    while len(l)<ml: l.append(l[-1])
                arr = np.array(el); m2=arr.mean(0); s2=arr.std(0)
                ep = np.arange(1, len(m2)+1)
                ax.plot(ep, m2, 'o-', color=mc[mi], label=model, lw=2, ms=5)
                ax.fill_between(ep, m2-s2, m2+s2, alpha=0.1, color=mc[mi])
                # 个体线(更淡)
                for row in arr:
                    ax.plot(np.arange(1,len(row)+1), row, color=mc[mi], alpha=0.06, lw=0.4)
        ax.set_xlabel('Pre-adaptation Epoch'); ax.set_ylabel('Loss' if si==0 else '')
        ax.set_title(f'Convergence — Scene {"A" if si==0 else "C"}', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.2); semi(ax)
        label(ax, f'{"cd"[si]})')

    fig.suptitle('AgriTTA Design Analysis', fontsize=14, fontweight='bold', y=0.97)
    save(fig, 'v3_figC_ablation')


# ============================================================
# Fig-D: 极端天气案例 (4站时序 + 误差 + 逐站柱)
# ============================================================
def figD():
    print('Fig-D: Extreme Weather Cases', flush=True)
    ta_m, ta_s = norm['Ta']['mean'], norm['Ta']['std']
    pred_dir = os.path.join(FD, 'predictions')

    fig = plt.figure(figsize=(18, 14))
    gs = gridspec.GridSpec(3, 2, height_ratios=[1,1,0.8], hspace=0.3, wspace=0.25,
                           left=0.06, right=0.96, top=0.95, bottom=0.05)

    case_stations = ['安寨','大河道','南里岳','育苗园']
    for i, stn in enumerate(case_stations):
        r, c = i//2, i%2
        ax = fig.add_subplot(gs[r, c])
        bf = os.path.join(pred_dir, f'C_TimeMixer_{stn}_Base.npz')
        af = os.path.join(pred_dir, f'C_TimeMixer_{stn}_AgriTTA.npz')
        if not os.path.exists(bf): continue
        bd=np.load(bf); ad=np.load(af)
        tv=bd['true'][:,:,0]*ta_s+ta_m; bp=bd['pred'][:,:,0]*ta_s+ta_m; ap=ad['pred'][:,:,0]*ta_s+ta_m
        pk=np.argmax(tv.mean(1)); s=max(0,pk-20); e=min(len(tv),s+40)
        tt,tb,ta2 = tv[s:e,0], bp[s:e,0], ap[s:e,0]
        xa = np.arange(len(tt))*0.5

        ax.plot(xa, tt, 'k-', lw=2.2, label='Observed', zorder=3)
        ax.plot(xa, tb, '--', color='#888', lw=1.0, label='Base', alpha=0.7)
        ax.plot(xa, ta2, '-', color='#E15759', lw=1.5, label='AgriTTA', alpha=0.9)
        # 细线误差带代替fill
        ax.fill_between(xa, tt, tb, alpha=0.06, color='gray')
        ax.fill_between(xa, tt, ta2, alpha=0.06, color='#E15759')
        ax.axhline(35, color='red', ls=':', alpha=0.3, lw=0.8)

        rmse_b = np.sqrt(np.mean((tb-tt)**2))
        rmse_a = np.sqrt(np.mean((ta2-tt)**2))
        ax.text(0.02, 0.96, f'Base RMSE: {rmse_b:.2f}°C\nAgriTTA RMSE: {rmse_a:.2f}°C\nImproved: {(rmse_b-rmse_a)/rmse_b*100:.1f}%',
                transform=ax.transAxes, fontsize=8, va='top',
                bbox=dict(boxstyle='round', fc='white', ec='gray', alpha=0.85, lw=0.5))

        ax.set_ylabel('Temperature (°C)')
        if r==1: ax.set_xlabel('Time (hours)')
        ax.set_title(f'{stn} ({STN_EN[stn]})', fontsize=11, fontweight='bold', fontproperties=SIMSUN_T)
        ax.legend(fontsize=7, ncol=3, loc='lower right'); ax.grid(True, alpha=0.15); semi(ax)
        label(ax, f'{chr(97+i)})')

    # e) 误差直方图
    ax_e = fig.add_subplot(gs[2,0])
    all_be, all_ae = [], []
    for stn in STATIONS:
        bf = os.path.join(pred_dir, f'C_TimeMixer_{stn}_Base.npz')
        af = os.path.join(pred_dir, f'C_TimeMixer_{stn}_AgriTTA.npz')
        if not os.path.exists(bf): continue
        bd=np.load(bf); ad=np.load(af)
        all_be.extend(np.abs(bd['pred'][:,0,0]-bd['true'][:,0,0]).tolist())
        all_ae.extend(np.abs(ad['pred'][:,0,0]-ad['true'][:,0,0]).tolist())
    ax_e.hist(all_be, bins=60, alpha=0.5, color='#888', label=f'Base (μ={np.mean(all_be):.3f})', density=True)
    ax_e.hist(all_ae, bins=60, alpha=0.5, color='#E15759', label=f'AgriTTA (μ={np.mean(all_ae):.3f})', density=True)
    ax_e.axvline(np.mean(all_be), color='#555', ls='--', lw=1)
    ax_e.axvline(np.mean(all_ae), color='#E15759', ls='--', lw=1)
    ax_e.set_xlabel('Absolute Error (normalized)'); ax_e.set_ylabel('Density')
    ax_e.set_title('Error Distribution (All Stations)', fontsize=11, fontweight='bold')
    ax_e.legend(fontsize=8); ax_e.grid(True, alpha=0.2); semi(ax_e)
    label(ax_e, 'e)')

    # f) 逐站改进率
    ax_f = fig.add_subplot(gs[2,1])
    imp_s = {}
    for stn in STATIONS:
        b=ablation[(ablation['station']==stn)&(ablation['ablation']=='A_Base')]['MSE'].mean()
        a=ablation[(ablation['station']==stn)&(ablation['ablation']=='D_+预适应')]['MSE'].mean()
        imp_s[stn] = (b-a)/b*100 if b>0 else 0
    ss = sorted(imp_s.keys(), key=lambda s: imp_s[s], reverse=True)
    vals = [imp_s[s] for s in ss]
    colors_b = ['#59A14F' if v>0 else '#E15759' for v in vals]
    ax_f.barh(range(len(ss)), vals, color=colors_b, edgecolor='white', lw=0.5, height=0.7)
    ax_f.set_yticks(range(len(ss)))
    labels_f = [f'{s} ({STN_EN[s]})' for s in ss]
    ax_f.set_yticklabels(labels_f, fontproperties=SIMSUN_S, fontsize=8)
    for i,v in enumerate(vals): ax_f.text(v+0.3, i, f'{v:.1f}%', va='center', fontsize=8)
    ax_f.set_xlabel('Improvement (%)'); ax_f.invert_yaxis()
    ax_f.set_title('Per-Station AgriTTA Improvement', fontsize=11, fontweight='bold')
    ax_f.grid(True, axis='x', alpha=0.2); semi(ax_f)
    label(ax_f, 'f)')

    fig.suptitle('Extreme Weather Prediction: Case Studies and Error Analysis', fontsize=14, fontweight='bold', y=0.98)
    save(fig, 'v3_figD_extreme')


# ============================================================
# Fig-E: 重新设计 - 森林图(12行,不含RevIN) + 逐模型×场景柱状图
# ============================================================
def figE():
    print('Fig-E: Ranking (redesigned)', flush=True)
    fig = plt.figure(figsize=(16, 7))
    gs = gridspec.GridSpec(1, 2, wspace=0.3, left=0.08, right=0.95, top=0.90, bottom=0.08)

    # a) 森林图: 3方法×3场景=9行 (去掉RevIN)
    ax_a = fig.add_subplot(gs[0])
    names, vals, ci_lo, ci_hi, colors_f = [], [], [], [], []
    sc_colors = {'A': '#4E79A7', 'B': '#59A14F', 'C': '#E15759'}
    for sc in ['A','B','C']:
        for method in METHODS3:
            imps = []
            for model in MODELS3:
                si = get_imps(sc, model, method)
                imps.extend(si.values())
            m, s = np.mean(imps), np.std(imps)
            names.append(f'{method} (Sc.{sc})')
            vals.append(m); ci_lo.append(m-s); ci_hi.append(m+s)
            colors_f.append(sc_colors[sc])

    y_pos = np.arange(len(names))
    for i in range(len(names)):
        ax_a.errorbar(vals[i], y_pos[i], xerr=[[vals[i]-ci_lo[i]], [ci_hi[i]-vals[i]]],
                      fmt='none', ecolor=colors_f[i], elinewidth=1.2, capsize=4)
        marker = 'D' if 'AgriTTA' in names[i] else 'o'
        ms = 10 if 'AgriTTA' in names[i] else 7
        ax_a.scatter(vals[i], y_pos[i], s=ms**2, marker=marker, color=colors_f[i],
                     edgecolors='white', linewidths=0.5, zorder=5)

    ax_a.axvline(0, color='gray', ls='--', lw=0.8)
    ax_a.set_yticks(y_pos); ax_a.set_yticklabels(names, fontsize=9)
    ax_a.invert_yaxis()
    ax_a.set_xlabel('Improvement vs Base (%)', fontsize=11)
    ax_a.set_title('Method × Scenario Performance', fontsize=12, fontweight='bold')
    ax_a.grid(True, axis='x', alpha=0.2); semi(ax_a)
    label(ax_a, 'a)', x=-0.12)

    # b) 分组柱状图: AgriTTA逐模型逐场景
    ax_b = fig.add_subplot(gs[1])
    x = np.arange(len(MODELS3)); w = 0.25
    for si, sc in enumerate(['A','B','C']):
        vals_b = []
        for model in MODELS3:
            sc_data = fair[fair['scenario']==sc]
            base = sc_data[(sc_data['model']==model)&(sc_data['method']=='Base')]['MSE'].mean()
            if sc=='C':
                agri = ablation[(ablation['model']==model)&(ablation['ablation']=='D_+预适应')]['MSE'].mean()
            else:
                agri = sc_data[(sc_data['model']==model)&(sc_data['method']=='AgriTTA')]['MSE'].mean()
            vals_b.append((base-agri)/base*100 if base>0 else 0)
        bars = ax_b.bar(x+(si-1)*w, vals_b, w, label=f'Scene {sc}', color=sc_colors[sc],
                        edgecolor='white', lw=0.5)
        for j,v in enumerate(vals_b):
            ax_b.text(x[j]+(si-1)*w, v+0.3, f'{v:.1f}', ha='center', fontsize=8, fontweight='bold')

    ax_b.set_xticks(x); ax_b.set_xticklabels(MODELS3, fontsize=11)
    ax_b.set_ylabel('AgriTTA Improvement (%)', fontsize=11)
    ax_b.legend(fontsize=9, ncol=3); ax_b.axhline(0, color='black', lw=0.5)
    ax_b.grid(True, axis='y', alpha=0.2); semi(ax_b)
    ax_b.set_title('AgriTTA by Model × Scenario', fontsize=12, fontweight='bold')
    label(ax_b, 'b)', x=-0.08)

    fig.suptitle('Method Ranking and Performance Analysis', fontsize=14, fontweight='bold', y=0.96)
    save(fig, 'v3_figE_ranking')


# ============================================================
def main():
    print('='*50, flush=True)
    print('v3 Thesis Figures (TNR + SimSun)', flush=True)
    print('='*50, flush=True)
    figA(); figB(); figC(); figD(); figE()
    print('\nAll v3:', flush=True)
    for f in sorted(os.listdir(FIG)):
        if f.startswith('v3_'):
            print(f'  {f} ({os.path.getsize(os.path.join(FIG,f))//1024}KB)', flush=True)
    print('Done!', flush=True)

if __name__ == '__main__':
    main()
