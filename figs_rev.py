"""Generate Figures 1-6 from derived pipeline outputs and the OSF logs.

Usage:
    python figs_rev.py <real_dir> <tables_dir> <numbers.json> <outdir> [--osf <osfdir>]
Figs 1, 4 and 5 reuse the drawing functions of figs.py; Figs 2, 3 and 6 are defined below.
The visual style (font sizes, spines) is set by style_rev.apply_style(); panel_letter()
comes from the same module.
"""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ope_core as oc
import figs
from style_rev import apply_style, panel_letter

W2 = figs.W2
C_IS, C_DR, C_DM = figs.C_IS, figs.C_DR, figs.C_DM
C_M1, C_M2, C_MCKEE = figs.C_M1, figs.C_M2, figs.C_MCKEE
LOGC = {'random': '#7570b3', 'neutral': '#e7298a', 'encouragement': '#66a61e'}
LOGM = {'random': 'o', 'neutral': 's', 'encouragement': '^'}
TRC = {'T1': '#1b9e77', 'T2': '#d95f02', 'T3': '#7570b3', 'T4': '#e7298a', 'T5': '#666666'}
TL = {'static': 'Static', 'maxconn': 'Max. conn.', 'neutral': 'Neutral', 'clustering': 'Clustering',
      'encouragement': 'Encouragement', 'exclusion': 'Exclusion', 'conciliation': 'Conciliation',
      'switch8': 'Switch (s = 8)', 'switch12': 'Switch (s = 12)', 'probation1': 'Probation (m = 1)',
      'cd_a0.50_d0.50': 'C–D coin-flip', 'cd_a0.25_d1.00': 'C–D add .25/cut 1', 'graphnet': 'GraphNet table'}


def load(real_dir, tab_dir, numbers, osf_dir='osf'):
    R = {'P': oc.load_panel(osf_dir)}
    R['au'] = json.load(open(f'{real_dir}/audits.json'))
    R['lopo'] = json.load(open(f'{real_dir}/lopo.json'))
    R['pt'] = json.load(open(f'{real_dir}/planner_values_point.json'))
    R['boot'] = json.load(open(f'{real_dir}/planner_values_boot.json'))
    R['dg'] = pd.read_csv(f'{tab_dir}/wholegame_diagnostics.csv')
    R['os'] = pd.read_csv(f'{tab_dir}/onestep_all.csv')
    R['ss'] = pd.read_csv(f'{tab_dir}/synthetic_onestep_by_target.csv')
    R['rel'] = pd.read_csv(f'{tab_dir}/target_reliability.csv')
    R['cs'] = pd.read_csv(f'{tab_dir}/calibration_null.csv')
    R['ds'] = pd.read_csv(f'{tab_dir}/logging_designs.csv')
    R['N'] = json.load(open(numbers))
    return R


def evaluable(d):
    return d[(d.support_violation == 0) & (d.mean_k_changed > 0) & (d.max_w > 0) & (d.ESS_frac.fillna(0) > 0)]


# ------------------------------------------------------------------ Figure 2
def fig2(R):
    dg, os_ = R['dg'], R['os']
    fig = plt.figure(figsize=(6.45, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 0.96, 1.02], wspace=0.66, left=0.12, right=0.985, bottom=0.33, top=0.9)
    ax = fig.add_subplot(gs[0])
    targets = ['exclusion', 'conciliation', 'switch8', 'switch12', 'probation1', 'cd_a0.25_d1.00', 'cd_a0.50_d0.50',
               'static', 'maxconn', 'neutral', 'graphnet']
    off = {'random': -0.24, 'neutral': 0.0, 'encouragement': 0.24}
    XINF = 700
    for lg in ['random', 'neutral', 'encouragement']:
        for i, t in enumerate(targets):
            r = dg[(dg.target == t) & (dg.logging == lg)]
            if len(r) == 0 or t == lg:
                continue
            r = r.iloc[0]
            y = i + off[lg]
            jm = [r.sm_M1_jensen_log10, r.sm_M2_jensen_log10, r.sm_McKee_jensen_log10]
            if not np.all(np.isfinite(jm)):
                ax.scatter([XINF], [y], marker='>', s=11, color=LOGC[lg], lw=0, zorder=3)
                continue
            ax.plot([min(jm), max(jm)], [y, y], color=LOGC[lg], lw=1.0, alpha=0.6)
            ax.scatter([r.sm_M2_jensen_log10], [y], s=11, color=LOGC[lg], lw=0, zorder=3)
            b = r.design_log10_bound
            if np.isfinite(b) and b > 0:
                ax.scatter([b], [y], s=13, facecolor='white', edgecolor=LOGC[lg], lw=0.8, zorder=4, marker='D')
    for lg in ['random', 'neutral', 'encouragement']:
        ax.scatter([], [], s=11, color=LOGC[lg], label=f'{lg.capitalize()} logs')
    ax.scatter([], [], s=13, facecolor='white', edgecolor='k', lw=0.8, marker='D', label='Design bound')
    ax.legend(loc='upper left', bbox_to_anchor=(-0.55, -0.2), fontsize=5.5, borderaxespad=0.1, handletextpad=0.2,
              labelspacing=0.25, ncol=2, columnspacing=0.8)
    ax.set_yticks(range(len(targets))); ax.set_yticklabels([TL[t] for t in targets])
    ax.set_xlim(-20, 740); ax.invert_yaxis()
    ax.set_xticks([0, 200, 400, 600, XINF]); ax.set_xticklabels(['0', '200', '400', '600', '∞'])
    ax.set_xlabel(r'Lower bound on $\log_{10}E_\mu[W^2]$')
    ax.set_title('Whole-game weights degenerate', loc='left')
    panel_letter(ax, 'a', dx=-0.62)
    # b: realized one-step ESS fractions
    ax = fig.add_subplot(gs[1])
    s = os_[(os_.model == 'M2') & (os_.fit == 'crossfit') & (os_.propensity == 'documented')]
    rel = R['rel'].set_index(['logging', 'target']).reliable
    groups = [('single cell,\nq = 0.5', s.target.str.endswith('->0.5')),
              ('single cell,\nq ∈ {0, 1}', s.target.str.endswith('->0.0') | s.target.str.endswith('->1.0')),
              ('whole\npolicy', s.target.str.startswith('FULL'))]
    for gi, (lab, m) in enumerate(groups):
        for lg in ['random', 'neutral', 'encouragement']:
            v = s[m & (s.logging == lg) & (s.support_violation == 0) & (s.mean_k_changed > 0)]
            vals = v.ESS_frac.fillna(0).values
            ok = np.array([bool(rel.get((a, b), False)) for a, b in zip(v.logging, v.target)])
            x = gi + off[lg] + np.random.default_rng(gi).uniform(-0.05, 0.05, len(vals))
            yv = np.clip(np.where(vals > 0, vals, 1e-5), 1e-5, 1)
            ax.scatter(x[ok], yv[ok], s=9, color=LOGC[lg], lw=0, alpha=0.9)
            ax.scatter(x[~ok], yv[~ok], s=9, facecolor='white', edgecolor=LOGC[lg], lw=0.7)
    ax.set_yscale('log'); ax.set_ylim(5e-6, 1.6)
    ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]); ax.set_yticklabels(['all zero', '10⁻⁴', '10⁻³', '0.01', '0.1', '1'])
    ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel('One-step ESS fraction')
    ax.scatter([], [], s=9, color='k', lw=0, label='reliable in synthetic tests')
    ax.scatter([], [], s=9, facecolor='white', edgecolor='k', lw=0.7, label='unreliable')
    ax.legend(loc='lower left', fontsize=5.5, borderaxespad=0.1, handletextpad=0.1)
    ax.set_title('Local deviations keep overlap', loc='left')
    panel_letter(ax, 'b')
    # c: score-function gradient vs model-implied gradient
    ax = fig.add_subplot(gs[2])
    gt = ['exclusion', 'conciliation', 'switch8', 'probation1', 'maxconn', 'static', 'neutral', 'cd_a0.50_d0.50']
    r = dg[(dg.logging == 'random') & dg.target.isin(gt)].set_index('target').loc[gt]
    y = np.arange(len(gt))
    ax.errorbar(r.grad_score, y + 0.15, xerr=1.96 * r.grad_score_se, fmt='o', ms=3, color=C_IS, elinewidth=0.8,
                capsize=0, label='Score-function (design)')
    ax.scatter(r['grad_DM_lam0.1'], y - 0.15, s=12, color=C_M2, zorder=3, label='Model-implied (M2)')
    ax.axvline(0, color='k', lw=0.5, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels([TL.get(t, t) for t in gt])
    ax.set_ylim(len(gt) - 0.5, -1.95)
    ax.set_xlabel(r'$dV/d\lambda$ at the random planner')
    leg = ax.legend(loc='upper left', fontsize=5.5, borderaxespad=0.02, frameon=True, facecolor='white', edgecolor='none', framealpha=1.0)
    leg.set_zorder(10)
    ax.set_title('Design-based gradients too noisy', loc='left')
    panel_letter(ax, 'c', dx=-0.42)
    return fig


# ------------------------------------------------------------------ Figure 3
def fig3(R):
    os_, ss, cs, N = R['os'], R['ss'], R['cs'], R['N']
    rel = R['rel'].set_index(['logging', 'target'])
    fig = plt.figure(figsize=(W2, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.0], wspace=0.5, left=0.075, right=0.985, bottom=0.18, top=0.88)
    # a: DR vs DM (M2, cross-fitted, documented propensities)
    ax = fig.add_subplot(gs[0])
    d = evaluable(os_[(os_.model == 'M2') & (os_.fit == 'crossfit') & (os_.propensity == 'documented')])
    for lg in ['random', 'neutral', 'encouragement']:
        v = d[d.logging == lg]
        ok = np.array([bool(rel.reliable.get((a, b), False)) for a, b in zip(v.logging, v.target)])
        tcrit = v.tcrit.values
        for k in range(len(v)):
            ax.plot([v.DM_diff.iloc[k]] * 2, [v.DR_diff.iloc[k] - tcrit[k] * v.DR_diff_se2.iloc[k],
                                               v.DR_diff.iloc[k] + tcrit[k] * v.DR_diff_se2.iloc[k]],
                    color=LOGC[lg], lw=0.6, alpha=0.55 if ok[k] else 0.25)
        ax.scatter(v.DM_diff[ok], v.DR_diff[ok], s=11, color=LOGC[lg], marker=LOGM[lg], lw=0, zorder=3,
                   label=f'{lg.capitalize()} logs')
        ax.scatter(v.DM_diff[~ok], v.DR_diff[~ok], s=11, facecolor='white', edgecolor=LOGC[lg], marker=LOGM[lg], lw=0.7, zorder=3)
    lim = (-0.16, 0.26)
    ax.plot(lim, lim, color='k', lw=0.5)
    ax.set_xlim(-0.13, 0.22); ax.set_ylim(-0.18, 0.30)
    ax.set_xlabel('Model (M2) one-step effect'); ax.set_ylabel('Doubly robust estimate')
    leg = ax.legend(loc='upper left', fontsize=5.5, borderaxespad=0.1, handletextpad=0.1, frameon=True, facecolor='white', edgecolor='none', framealpha=0.95)
    leg.set_zorder(10)
    ax.set_title('Design-based vs model-based', loc='left')
    panel_letter(ax, 'a', dx=-0.3)
    # b: DR coverage by target against ESS, five truths
    ax = fig.add_subplot(gs[1])
    real = d.set_index(['logging', 'target']).ESS_frac
    for tr in ['T1', 'T2', 'T3', 'T4', 'T5']:
        s = ss[ss.truth == tr]
        x = np.array([real.get((a, b), np.nan) for a, b in zip(s.logging, s.target)])
        ax.scatter(x, s.M2_DR_diff_cov_t, s=7, color=TRC[tr], lw=0, alpha=0.85, label=tr)
    ax.axhline(0.95, color='k', lw=0.5, ls=':'); ax.axhline(0.85, color='k', lw=0.5, ls='--')
    ax.set_xscale('log'); ax.set_xlim(5e-4, 1.3); ax.set_ylim(0.1, 1.03)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1]); ax.set_xticklabels(['10⁻³', '0.01', '0.1', '1'])
    ax.set_xlabel('One-step ESS fraction (real logs)'); ax.set_ylabel('DR 95% interval coverage')
    ax.legend(loc='lower right', fontsize=5.5, borderaxespad=0.1, handletextpad=0.1, ncol=2, columnspacing=0.6)
    ax.set_title('Coverage fails at low overlap', loc='left')
    panel_letter(ax, 'b', dx=-0.28)
    # c: calibration statistic, bootstrap null vs chi-square
    ax = fig.add_subplot(gs[2])
    bins = np.linspace(0.4, 2.8, 37)
    for m, tr, col in [('M1', 'T0', C_M1), ('M2', 'T1', C_M2)]:
        v = cs[cs.truth == tr][f'Xk_{m}']
        ax.hist(v, bins=bins, histtype='step', color=col, lw=1.0, density=True, label=f'{m} null ({tr})')
        o = N['calib'][f'documented_crossfit_{m}']
        ax.axvline(o['X'] / o['k'], color=col, lw=1.2, ls='--')
        ax.text(o['X'] / o['k'] + (0.03 if m == 'M1' else -0.03), 2.82, f"{m}: P = {N['calib'][f'documented_crossfit_{m}']['p_boot']:.2f}",
                color=col, fontsize=5.5, ha='left' if m == 'M1' else 'right')
    from scipy.stats import chi2
    xx = np.linspace(0.4, 2.8, 200); k = 51
    ax.plot(xx, chi2.pdf(xx * k, k) * k, color='0.5', lw=0.8, label='χ²(51)/51')
    ax.set_xlabel(r'Calibration statistic $\sum z^2/k$'); ax.set_ylabel('Density')
    ax.set_ylim(0, 3.0)
    ax.legend(loc='center right', fontsize=5.5, borderaxespad=0.1)
    ax.set_title('Calibrated joint test', loc='left')
    panel_letter(ax, 'c', dx=-0.3)
    return fig


# ------------------------------------------------------------------ Figure 6
def fig6(R):
    ds = R['ds']
    fig = plt.figure(figsize=(W2, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.9, 1.45], wspace=0.42, left=0.08, right=0.95, bottom=0.27, top=0.88)
    ax = fig.add_subplot(gs[0])
    fam = {'eps': ('Encouragement + coin flips (ε)', '#66a61e', 'o'), 'rand': ('Uniform random (p)', '#7570b3', 's'),
           'focal': ('Focal-player design (ρ)', '#d95f02', 'D')}
    for k, (lab, col, mk) in fam.items():
        d = ds[ds.kind == k].sort_values('par')
        x = np.clip(d.eff_min.values, 1e-6, None)
        ax.plot(x, d.Y_M2, color=col, lw=0.9, marker=mk, ms=3, label=lab)
        for _, r in d.iterrows():
            ax.plot([np.clip(r.eff_min, 1e-6, None)] * 2, [min(r.Y_M1, r.Y_M2), max(r.Y_M1, r.Y_M2)], color=col, lw=0.6, alpha=0.5)
    ax.set_xscale('log'); ax.set_xlim(5e-7, 10)
    ax.set_xticks([1e-6, 1e-4, 1e-2, 1]); ax.set_xticklabels(['≤10⁻⁶', '10⁻⁴', '0.01', '1'])
    ax.set_xlabel('Effective units per game, worst direction')
    ax.set_ylabel('Cooperation while logging (M2)')
    ax.legend(loc='lower right', fontsize=5.5, borderaxespad=0.15)
    ax.set_title('Exploration costs cooperation', loc='left')
    panel_letter(ax, 'a', dx=-0.3)
    ax = fig.add_subplot(gs[1])
    cells = ['CC_absent(add)', 'CC_present(delete)', 'CD_absent(add)', 'CD_present(delete)', 'DD_absent(add)', 'DD_present(delete)']
    clab = ['C–C add', 'C–C cut', 'C–D add', 'C–D cut', 'D–D add', 'D–D cut']
    cols = [f'ess_{c}->{q}' for c in cells for q in ('0', '1')]
    order = ds.sort_values(['kind', 'par'], key=lambda s: s.map({'eps': 0, 'rand': 1, 'focal': 2}) if s.name == 'kind' else s)
    M = order[cols].values.astype(float)
    L = np.log10(np.clip(M, 1e-12, 1))
    im = ax.imshow(L, cmap='viridis', vmin=-12, vmax=0, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            txt = '≤−12' if L[i, j] <= -12 else ('0' if L[i, j] > -0.5 else f'{L[i, j]:.0f}'.replace('-', '−'))
            if v == 0:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor='white', edgecolor='0.6', hatch='////', lw=0.3))
                txt = 'n.s.'
            ax.text(j, i, txt, ha='center', va='center', fontsize=5, color='white' if (v > 0 and L[i, j] < -5) else 'black')
    lab = []
    for c in clab:
        lab += [f'{c}→0', f'{c}→1']
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(lab, rotation=55, ha='right')
    sym = {'eps': 'ε', 'rand': 'p', 'focal': 'ρ'}
    ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{sym[k]} = {p:g}" for k, p in zip(order.kind, order.par)])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label('log₁₀ ESS fraction')
    ax.set_title('Which local deviations each design can evaluate', loc='left')
    panel_letter(ax, 'b', dx=-0.12)
    return fig


def main(real_dir, tab_dir, numbers, outdir, osf_dir='osf'):
    apply_style()
    os.makedirs(outdir, exist_ok=True)
    R = load(real_dir, tab_dir, numbers, osf_dir=osf_dir)
    figs_ = {1: figs.fig1(R, panel_letter), 2: fig2(R), 3: fig3(R), 4: figs.fig4(R, panel_letter),
             5: figs.fig5(R, panel_letter), 6: fig6(R)}
    for n, f in figs_.items():
        f.savefig(f'{outdir}/Fig{n}.pdf', metadata={'Creator': None, 'Producer': None, 'CreationDate': None, 'Title': None})
        f.savefig(f'{outdir}/Fig{n}.png', dpi=300)
        plt.close(f)


if __name__ == '__main__':
    args = sys.argv[1:]
    osf_dir = 'osf'
    if '--osf' in args:
        i = args.index('--osf')
        osf_dir = args[i + 1]
        args = args[:i] + args[i + 2:]
    main(*args[:4], osf_dir=osf_dir)
