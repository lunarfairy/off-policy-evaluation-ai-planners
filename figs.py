"""Figures for the OPE manuscript. Run from the workspace root after results are in ./res."""
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from scipy.stats import chi2
import ope_core as oc

W2 = 6.75  # double-column width (in), keeps tight-exported figures <= 180 mm (NCS max width)
C_MCKEE, C_M1, C_M2 = '#9a9a9a', '#6baed6', '#08519c'
C_IS, C_DR, C_DM = '#bdbdbd', '#d95f02', '#1b9e77'
C_OBS = '#000000'
PLAN_ORDER = ['static', 'random', 'clustering', 'graphnet', 'encouragement', 'neutral', 'maxconn']
PLAN_LABEL = {'static': 'Static', 'random': 'Random', 'clustering': 'Clustering', 'graphnet': 'GraphNet',
              'encouragement': 'Encouragement', 'neutral': 'Neutral', 'maxconn': 'Max. connectivity'}
CELL_ORDER = [(2, 0), (2, 1), (1, 0), (1, 1), (0, 0), (0, 1)]
CELL_LABEL = ['C–C add', 'C–C cut', 'C–D add', 'C–D cut', 'D–D add', 'D–D cut']
CELL_KEY = ['CC_absent(add)', 'CC_present(delete)', 'CD_absent(add)', 'CD_present(delete)', 'DD_absent(add)',
            'DD_present(delete)']


def load():
    R = {}
    R['P'] = oc.load_panel('osf')
    R['au'] = json.load(open('res/audits.json'))
    R['inv'] = json.load(open('res/invariance.json'))
    R['lopo'] = json.load(open('res/lopo.json'))
    R['pt'] = json.load(open('res/planner_values_point.json'))
    R['boot'] = json.load(open('res/planner_values_boot.json'))
    R['os'] = pd.read_csv('res/onestep.csv')
    R['dg'] = pd.read_csv('res/is_diagnostics.csv')
    R['des'] = json.load(open('res/logging_design.json'))
    R['dl'] = json.load(open('res/design_local.json'))
    R['st'] = json.load(open('res/synth_truth.json'))
    R['sr'] = json.load(open('res/synth_reps.json'))
    return R


def verify(fig):
    r = fig.canvas.get_renderer()
    texts = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()]
    bad = []
    for i, (a, ba) in enumerate(texts):
        for b, bb in texts[i + 1:]:
            if ba.overlaps(bb):
                bad.append((a.get_text()[:25], b.get_text()[:25]))
    fb = fig.bbox
    out = [t.get_text()[:25] for t, b in texts if b.x0 < fb.x0 - 1 or b.x1 > fb.x1 + 1 or b.y0 < fb.y0 - 1 or b.y1 > fb.y1 + 1]
    return bad, out


# ------------------------------------------------------------------ Figure 1
def fig1(R, panel_letter):
    P = R['P']
    fig = plt.figure(figsize=(W2, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.55, left=0.13, right=0.98, bottom=0.25, top=0.88)
    # a: mean flip propensity per planner x cell
    ax = fig.add_subplot(gs[0])
    M = np.full((7, 6), np.nan); det = np.zeros((7, 6), bool)
    for pi, c in enumerate(oc.CONDS):
        num = np.zeros((3, 2)); den = np.zeros((3, 2))
        for gg in np.flatnonzero(P['cond'] == c):
            a = np.nan_to_num(P['a_seen'][gg]).astype(int)
            for t in range(oc.T - 1):
                cls = oc.edge_class(a[t]); s = P['S'][gg, t].astype(int); f = P['R'][gg, t] != 0
                np.add.at(num, (cls, s), f); np.add.at(den, (cls, s), 1)
        for j, (k, s) in enumerate(CELL_ORDER):
            M[pi, j] = num[k, s] / max(den[k, s], 1)
    tabs = {'Static network': np.zeros((14, 3, 2)), 'Random rec.': oc.RAND_TABLE, 'Encourag. planner': oc.ENC_TABLE,
            'Neutral planner': oc.NEU_TABLE, 'Max. connectivity': np.stack([np.stack([np.ones(3), np.zeros(3)], -1)] * 14)}
    for pi, c in enumerate(oc.CONDS):
        if c in tabs:
            for j, (k, s) in enumerate(CELL_ORDER):
                col = tabs[c][:, k, s]
                det[pi, j] = np.all((col == 0) | (col == 1))
    im = ax.imshow(M, cmap='Greys', vmin=0, vmax=1, aspect='auto')
    for i in range(7):
        for j in range(6):
            v = M[i, j]
            ax.text(j, i, f'{v:.2f}'.lstrip('0') if v < 1 else '1', ha='center', va='center', fontsize=5.5,
                    color='white' if v > 0.55 else 'black')
    ax.set_xticks(range(6)); ax.set_xticklabels(CELL_LABEL, rotation=45, ha='right')
    ax.set_yticks(range(7)); ax.set_yticklabels([PLAN_LABEL[oc.SHORT[c]] for c in oc.CONDS])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title('Logged recommendation rates', loc='left')
    panel_letter(ax, 'a', dx=-0.62)
    # b: propensity audit
    ax = fig.add_subplot(gs[1])
    au = R['au']['propensity_audit']
    cols = {'random': '#7570b3', 'neutral': '#e7298a', 'encouragement': '#66a61e'}
    tabmap = {'random': oc.RAND_TABLE, 'neutral': oc.NEU_TABLE, 'encouragement': oc.ENC_TABLE}
    for name in ['random', 'neutral', 'encouragement']:
        emp = np.array(au[name]['emp']); den = np.array(au[name]['den']); tab = tabmap[name]
        m = den >= 20
        ax.scatter(tab[m], emp[m], s=np.clip(den[m] / 25, 2, 25), color=cols[name], alpha=0.65, lw=0,
                   label=name.capitalize())
    ax.plot([0, 1], [0, 1], color='k', lw=0.6, zorder=0)
    ax.set_xlabel('Documented propensity'); ax.set_ylabel('Realized rate in logs')
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.04, 1.04)
    ax.legend(loc='upper left', fontsize=5.5, handletextpad=0.1, borderaxespad=0.1, markerscale=0.8)
    ax.set_title('Logging propensities are auditable', loc='left')
    panel_letter(ax, 'b')
    # c: observed final cooperation
    ax = fig.add_subplot(gs[2])
    for i, c in enumerate(oc.CONDS):
        y = P['Y'][P['cond'] == c]
        x = i + np.random.default_rng(i).uniform(-0.18, 0.18, len(y))
        ax.scatter(x, y, s=5, color='#737373', lw=0, alpha=0.8)
        ax.plot([i - 0.3, i + 0.3], [y.mean()] * 2, color='k', lw=1.4)
    ax.set_xticks(range(7)); ax.set_xticklabels([PLAN_LABEL[oc.SHORT[c]] for c in oc.CONDS], rotation=45, ha='right')
    ax.set_ylabel('Final-round cooperation'); ax.set_ylim(-0.03, 1.03)
    ax.set_title('Seven logged planners', loc='left')
    panel_letter(ax, 'c')
    return fig


# ------------------------------------------------------------------ Figure 2
def fig2(R, panel_letter):
    dg, os_ = R['dg'], R['os']
    fig = plt.figure(figsize=(W2, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.1], wspace=0.62, left=0.11, right=0.98, bottom=0.25, top=0.88)
    # a: trajectory-level log10 second moment
    ax = fig.add_subplot(gs[0])
    targets = ['static', 'maxconn', 'neutral', 'clustering', 'encouragement', 'exclusion', 'conciliation', 'switch8',
               'probation1', 'cd_a0.50_d0.50']
    tl = {'static': 'Static', 'maxconn': 'Max. conn.', 'neutral': 'Neutral', 'clustering': 'Clustering',
          'encouragement': 'Encouragement', 'exclusion': 'Exclusion', 'conciliation': 'Conciliation',
          'switch8': 'Switch (s=8)', 'probation1': 'Probation (m=1)', 'cd_a0.50_d0.50': 'C–D coin-flip'}
    cols = {'random': '#7570b3', 'neutral': '#e7298a', 'encouragement': '#66a61e'}
    off = {'random': -0.22, 'neutral': 0, 'encouragement': 0.22}
    for lg in ['random', 'neutral', 'encouragement']:
        ys, xs, inf = [], [], []
        for i, t in enumerate(targets):
            r = dg[(dg.target == t) & (dg.logging == lg)]
            if len(r) == 0 or t == lg:
                continue
            v = r.log10_m2_mean.values[0]
            if np.isfinite(v):
                xs.append(v); ys.append(i + off[lg])
            else:
                inf.append(i + off[lg])
        ax.scatter(xs, ys, s=10, color=cols[lg], label=lg.capitalize(), lw=0, zorder=3)
        ax.scatter([960] * len(inf), inf, marker='>', s=10, color=cols[lg], lw=0, zorder=3)
    ax.set_yticks(range(len(targets))); ax.set_yticklabels([tl[t] for t in targets])
    ax.set_xlim(-30, 1000); ax.invert_yaxis()
    ax.set_xticks([0, 250, 500, 750, 960]); ax.set_xticklabels(['0', '250', '500', '750', '∞'])
    ax.set_xlabel(r'$\log_{10}\,E_\mu[W^2]$ per game (∞ = no support)')
    ax.set_title('Whole-game weights degenerate', loc='left')
    panel_letter(ax, 'a', dx=-0.62)
    # b: realized one-step ESS fractions
    ax = fig.add_subplot(gs[1])
    s = os_[(os_.model == 'M2') & (os_.subset == 'all')]
    groups = [('single cell,\nq = 0.5', s.target.str.endswith('->0.5')),
              ('single cell,\nq ∈ {0, 1}', s.target.str.endswith('->0.0') | s.target.str.endswith('->1.0')),
              ('whole policy', s.target.str.startswith('FULL') & ~s.target.isin(['FULL:random', 'FULL:encouragement']) | (s.target == 'FULL:encouragement'))]
    for gi, (lab, m) in enumerate(groups):
        for lg in ['random', 'neutral', 'encouragement']:
            v = s[m & (s.logging == lg)]
            v = v[~((v.logging == 'encouragement') & (v.target == 'FULL:encouragement'))]
            vals = v.ESS_frac.values.copy()
            zero = np.isnan(vals) & (v.max_w.values == 0)
            viol = v.support_violation.values > 0
            vals = np.where(zero, 1e-5, vals)
            vals = vals[~viol & ~np.isnan(vals)]
            vals = vals[vals < 0.999]
            x = gi + off[lg] + np.random.default_rng(gi).uniform(-0.05, 0.05, len(vals))
            ax.scatter(x, np.clip(vals, 1e-5, 1), s=9, color=cols[lg], lw=0, alpha=0.85)
    ax.set_yscale('log'); ax.set_ylim(5e-6, 1.5)
    ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]); ax.set_yticklabels(['all zero', '10⁻⁴', '10⁻³', '0.01', '0.1', '1'])
    ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups], fontsize=6)
    ax.set_ylabel('One-step ESS fraction')
    for lg in ['random', 'neutral', 'encouragement']:
        ax.scatter([], [], s=9, color=cols[lg], label=f'{lg.capitalize()} logs')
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
    ax.scatter(r.grad_DM, y - 0.15, s=12, color=C_M2, zorder=3, label='Model-implied (M2)')
    ax.axvline(0, color='k', lw=0.5)
    ax.set_yticks(y); ax.set_yticklabels([tl.get(t, t) for t in gt])
    ax.set_ylim(len(gt) - 0.5, -2.1)
    ax.set_xlabel(r'$dV/d\lambda$ at the random planner')
    ax.legend(loc='upper left', fontsize=5.5, borderaxespad=0.1, ncol=1)
    ax.set_title('Design-based gradients too noisy', loc='left')
    panel_letter(ax, 'c', dx=-0.5)
    return fig


# ------------------------------------------------------------------ Figure 3
def onestep_eval(os_):
    a = os_[(os_.subset == 'all')].copy()
    ev = a[a.DR_diff.notna() & (a.ESS_frac < 0.999) & (a.max_w > 0)].copy()
    ev['z'] = (ev.DR_diff - ev.DM_diff) / np.sqrt(ev.DR_diff_se ** 2 + ev.DM_diff_se ** 2)
    return ev


def synth_onestep(R):
    rows = []
    for r in R['sr']:
        for o in r['onestep']:
            rows.append(dict(truth=r['truth'], rep=r['rep'], **o))
    O = pd.DataFrame(rows)
    out = []
    for (tr, lg, tg), d in O.groupby(['truth', 'logging', 'target']):
        row = dict(truth=tr, logging=lg, target=tg, truth_mean=d.truth_diff.mean(), ESS=d.ESS_frac.mean())
        for e in ['IS_diff', 'DR_diff', 'DM_diff']:
            err = d[e] - d.truth_diff
            row[e + '_bias'] = err.mean(); row[e + '_rmse'] = np.sqrt((err ** 2).mean())
            row[e + '_cov'] = (err.abs() <= 1.96 * d[e + '_se']).mean()
        out.append(row)
    return pd.DataFrame(out)


def fig3(R, panel_letter):
    ev = onestep_eval(R['os'])
    OS = synth_onestep(R)
    fig = plt.figure(figsize=(W2, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.5, left=0.1, right=0.98, bottom=0.2, top=0.88)
    ax = fig.add_subplot(gs[0])
    shapes = {'random': 'o', 'neutral': 's', 'encouragement': '^'}
    for m, col, lab in [('M1', C_M1, 'M1 (state only)'), ('M2', C_M2, 'M2 (+ rewiring history)')]:
        e = ev[ev.model == m]
        X2 = (e.z ** 2).sum(); p = chi2.sf(X2, len(e))
        for lg, mk in shapes.items():
            ee = e[e.logging == lg]
            ax.errorbar(ee.DM_diff, ee.DR_diff, yerr=1.96 * ee.DR_diff_se, fmt=mk, ms=2.6, color=col, elinewidth=0.5,
                        alpha=0.85, capsize=0, label=None)
        ax.scatter([], [], color=col, s=8, label=f'{lab}: χ²/df = {X2:.0f}/{len(e)}, P = {p:.2g}')
    lim = (-0.13, 0.2)
    ax.plot(lim, lim, color='k', lw=0.5); ax.set_xlim(lim); ax.set_ylim(-0.17, 0.26)
    ax.set_xlabel('Model (DM) one-step effect'); ax.set_ylabel('Doubly robust estimate')
    ax.legend(loc='upper left', fontsize=5.2, borderaxespad=0.1, handletextpad=0.1)
    ax.set_title('Design-based check of the simulator', loc='left')
    panel_letter(ax, 'a', dx=-0.25)
    # b: coverage in synthetic truths
    ax = fig.add_subplot(gs[1])
    OSe = OS[OS.target != 'FULL:exclusion']
    for ti, tr in enumerate(['T1', 'T2']):
        d = OSe[OSe.truth == tr]
        for ei, (e, col, lab) in enumerate([('IS_diff', C_IS, 'IS'), ('DR_diff', C_DR, 'DR'), ('DM_diff', C_DM, 'DM')]):
            x = ti * 3.6 + ei + np.random.default_rng(ei).uniform(-0.15, 0.15, len(d))
            ax.scatter(x, d[e + '_cov'], s=7, color=col, lw=0, alpha=0.9)
            ax.plot([ti * 3.6 + ei - 0.3, ti * 3.6 + ei + 0.3], [d[e + '_cov'].median()] * 2, color=col, lw=1.4)
    ax.axhline(0.95, color='k', lw=0.5, ls=':')
    ax.set_xticks([0, 1, 2, 3.6, 4.6, 5.6]); ax.set_xticklabels(['IS', 'DR', 'DM'] * 2)
    ax.text(1, -0.24, 'correct model (T1)', ha='center', fontsize=6, transform=ax.get_xaxis_transform())
    ax.text(4.6, -0.24, 'omitted effect (T2)', ha='center', fontsize=6, transform=ax.get_xaxis_transform())
    ax.set_ylabel('95% CI coverage'); ax.set_ylim(-0.03, 1.05)
    ax.set_title('Coverage, synthetic truths', loc='left')
    panel_letter(ax, 'b', dx=-0.25)
    # c: RMSE
    ax = fig.add_subplot(gs[2])
    for ti, tr in enumerate(['T1', 'T2']):
        d = OSe[OSe.truth == tr]
        for ei, (e, col) in enumerate([('IS_diff', C_IS), ('DR_diff', C_DR), ('DM_diff', C_DM)]):
            x = ti * 3.6 + ei + np.random.default_rng(10 + ei).uniform(-0.15, 0.15, len(d))
            ax.scatter(x, d[e + '_rmse'], s=7, color=col, lw=0, alpha=0.9)
            ax.plot([ti * 3.6 + ei - 0.3, ti * 3.6 + ei + 0.3], [d[e + '_rmse'].median()] * 2, color=col, lw=1.4)
    ax.set_yscale('log'); ax.set_yticks([0.001, 0.01, 0.1, 1]); ax.set_yticklabels(['0.001', '0.01', '0.1', '1'])
    ax.set_xticks([0, 1, 2, 3.6, 4.6, 5.6]); ax.set_xticklabels(['IS', 'DR', 'DM'] * 2)
    ax.text(1, -0.24, 'correct model (T1)', ha='center', fontsize=6, transform=ax.get_xaxis_transform())
    ax.text(4.6, -0.24, 'omitted effect (T2)', ha='center', fontsize=6, transform=ax.get_xaxis_transform())
    ax.set_ylabel('RMSE of one-step contrast')
    ax.set_title('Error, synthetic truths', loc='left')
    panel_letter(ax, 'c', dx=-0.25)
    return fig


# ------------------------------------------------------------------ Figure 4
def lopo_table(R):
    P = R['P']; lopo = R['lopo']
    rows = []
    for c in oc.CONDS:
        b0 = [r for r in lopo if r['cond'] == c and r['b'] == 0][0]
        bs = [r for r in lopo if r['cond'] == c and r['b'] > 0]
        y = P['Y'][P['cond'] == c]
        rng = np.random.default_rng(0)
        ob = [rng.choice(y, len(y)).mean() for _ in range(4000)]
        row = dict(cond=oc.SHORT[c], obs=y.mean(), obs_lo=np.percentile(ob, 2.5), obs_hi=np.percentile(ob, 97.5),
                   obs_traj=np.nanmean(P['a_obs'][P['cond'] == c], axis=(0, 2)))
        for m in ['McKee', 'M1', 'M2']:
            row[m] = b0[m]['Y']; row[m + '_traj'] = np.array(b0[m]['coop_t'])
        for m in ['M1', 'M2']:
            v = np.array([r[m]['Y'] for r in bs])
            row[m + '_lo'], row[m + '_hi'] = np.percentile(v, [2.5, 97.5])
            tr = np.array([r[m]['coop_t'] for r in bs]); row[m + '_tlo'], row[m + '_thi'] = np.percentile(tr, [2.5, 97.5], axis=0)
        rows.append(row)
    return pd.DataFrame(rows)


def fig4(R, panel_letter):
    L = lopo_table(R)
    fig = plt.figure(figsize=(W2, 3.3))
    gso = fig.add_gridspec(1, 2, width_ratios=[1.45, 3.0], wspace=0.2, left=0.085, right=0.99, bottom=0.15, top=0.9)
    gs = gso[1].subgridspec(2, 4, wspace=0.12, hspace=0.42)
    ax = fig.add_subplot(gso[0])
    off = {'McKee': -0.012, 'M1': 0, 'M2': 0.012}
    for m, col, lab in [('McKee', C_MCKEE, 'Published bot model'), ('M1', C_M1, 'M1'), ('M2', C_M2, 'M2')]:
        mae = np.abs(L[m] - L.obs).mean()
        ax.scatter(L.obs + off[m], L[m], s=16 if m == 'M2' else 11, color=col, zorder=3, lw=0,
                   label=f'{lab} (MAE {mae:.2f})')
        if m != 'McKee':
            ax.vlines(L.obs + off[m], L[m + '_lo'], L[m + '_hi'], color=col, lw=0.7)
    ax.hlines(L.M2, L.obs_lo, L.obs_hi, color='#d9d9d9', lw=0.7, zorder=0)
    ax.plot([0, 1], [0, 1], color='k', lw=0.5)
    offs = {'static': (-28, 4), 'random': (-34, -2), 'clustering': (6, -3), 'graphnet': (-16, -12),
            'encouragement': (-66, 14), 'neutral': (6, -7), 'maxconn': (4, 16)}
    for _, r in L.iterrows():
        lab = 'Max.\nconnectivity' if r.cond == 'maxconn' else PLAN_LABEL[r.cond]
        ax.annotate(lab, (r.obs, r.M2), xytext=offs[r.cond], textcoords='offset points',
                    fontsize=5.5, color='#252525',
                    arrowprops=dict(arrowstyle='-', color='#aaaaaa', lw=0.4, shrinkA=0, shrinkB=2.5) if r.cond in ('random', 'encouragement') else None)
    ax.set_xlim(0.05, 0.9); ax.set_ylim(0.05, 0.9)
    ax.set_xlabel('Observed final-round cooperation'); ax.set_ylabel('Predicted with planner held out')
    ax.legend(loc='upper left', fontsize=5.5, borderaxespad=0.1)
    ax.set_title('Leave-one-planner-out backtest', loc='left')
    panel_letter(ax, 'a', dx=-0.2)
    axes = []
    for k, c in enumerate(PLAN_ORDER):
        ax = fig.add_subplot(gs[k // 4, k % 4]) if k < 4 else fig.add_subplot(gs[1, k - 4])
        r = L[L.cond == c].iloc[0]
        x = np.arange(1, oc.T + 1)
        ax.fill_between(x, r.M2_tlo, r.M2_thi, color=C_M2, alpha=0.18, lw=0)
        ax.plot(x, r.M2_traj, color=C_M2, lw=1.1)
        ax.plot(x, r.McKee_traj, color=C_MCKEE, lw=0.9, ls='--')
        ax.plot(x, r.obs_traj, color=C_OBS, lw=0, marker='o', ms=1.8)
        ax.set_ylim(0, 1); ax.set_xlim(0.5, 15.5); ax.set_xticks([1, 8, 15])
        if c == 'maxconn':
            ax.text(0.96, 0.88, PLAN_LABEL[c], transform=ax.transAxes, fontsize=6, ha='right', va='top')
        else:
            ax.text(0.04, 0.05, PLAN_LABEL[c], transform=ax.transAxes, fontsize=6)
        if k % 4 != 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel('Cooperation')
        if k >= 3:
            ax.set_xlabel('Round')
        else:
            ax.set_xticklabels([])
        axes.append(ax)
    axes[0].set_title('Trajectories: dots observed, line M2 (held out), dashed bot model', loc='left')
    panel_letter(axes[0], 'b', dx=-0.42)
    return fig


# ------------------------------------------------------------------ Figure 5
def fig5(R, panel_letter):
    pt, boot = R['pt'], R['boot']
    fig = plt.figure(figsize=(W2, 2.75))
    gs = fig.add_gridspec(1, 5, width_ratios=[0.84, 0.58, 0.94, 0.28, 0.86], wspace=0.14, left=0.07, right=0.98, bottom=0.17, top=0.88)
    ax = fig.add_subplot(gs[0])
    grid = [0, .25, .5, .75, 1]
    M = np.array([[pt['M2'][f'cd_a{pa:.2f}_d{pd_:.2f}']['Y'] for pa in grid] for pd_ in grid])
    enc = pt['M2']['encouragement']['Y']
    im = ax.imshow(M, origin='lower', cmap='RdBu_r', norm=TwoSlopeNorm(vcenter=enc, vmin=0.5, vmax=0.76), aspect='auto')
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=5.5,
                    color='white' if abs(M[i, j] - enc) > 0.09 else 'black')
    ax.set_xticks(range(5)); ax.set_xticklabels(['0', '.25', '.5', '.75', '1'])
    ax.set_yticks(range(5)); ax.set_yticklabels(['0', '.25', '.5', '.75', '1'])
    ax.set_xlabel('P(recommend adding a C–D tie)'); ax.set_ylabel('P(recommend cutting a C–D tie)')
    ax.set_title('C–D policy landscape', loc='left')
    panel_letter(ax, 'a', dx=-0.3)
    # b: forest plot vs encouragement
    ax = fig.add_subplot(gs[2])
    names = [('exclusion', 'Exclusion'), ('switch12', 'Switch at s = 12'), ('switch8', 'Switch at s = 8'),
             ('cd_a0.25_d1.00', 'C–D add .25 / cut 1'), ('probation1', 'Probation (m = 1)'),
             ('conciliation', 'Conciliation'), ('enc_budget20', 'Encouragement, ≤20 recs'),
             ('enc_budget10', 'Encouragement, ≤10 recs'), ('neutral', 'Neutral'), ('static', 'Static'),
             ('maxconn', 'Max. connectivity')]
    for i, (n, lab) in enumerate(names):
        for m, col, dy in [('M1', C_M1, 0.18), ('M2', C_M2, 0.0)]:
            v = np.array([b[m][n]['Y'] - b[m]['encouragement']['Y'] for b in boot])
            est = pt[m][n]['Y'] - pt[m]['encouragement']['Y']
            lo, hi = np.percentile(v, [2.5, 97.5])
            ax.plot([lo, hi], [i + dy] * 2, color=col, lw=0.9)
            ax.scatter(est, i + dy, s=10 if m == 'M2' else 7, color=col, zorder=3, lw=0)
        ax.scatter(pt['McKee'][n]['Y'] - pt['McKee']['encouragement']['Y'], i - 0.18, marker='x', s=10, color=C_MCKEE, lw=0.8)
    ax.axvline(0, color='k', lw=0.5)
    ax.set_yticks(range(len(names))); ax.set_yticklabels([l for _, l in names]); ax.invert_yaxis()
    ax.set_xlabel('Δ final cooperation vs encouragement')
    ax.scatter([], [], color=C_M2, s=10, label='M2 (95% CI)'); ax.scatter([], [], color=C_M1, s=7, label='M1 (95% CI)')
    ax.scatter([], [], color=C_MCKEE, marker='x', s=10, label='Published bot model')
    ax.legend(loc='upper left', fontsize=5.5, borderaxespad=0.1)
    ax.set_title('Candidate planners vs encouragement', loc='left', x=-0.16)
    panel_letter(ax, 'b', dx=-0.62)
    # c: switch time curve
    ax = fig.add_subplot(gs[4])
    ss = [0, 2, 4, 6, 8, 10, 12, 13, 14]
    key = lambda s: 'exclusion' if s == 0 else ('conciliation' if s == 14 else f'switch{s}')
    for m, col, lab in [('McKee', C_MCKEE, 'Bot model'), ('M1', C_M1, 'M1'), ('M2', C_M2, 'M2')]:
        y = [pt[m][key(s)]['Y'] for s in ss]
        ax.plot(ss, y, color=col, lw=1.2 if m == 'M2' else 0.9, marker='o', ms=2.5, ls='--' if m == 'McKee' else '-')
        if m != 'McKee':
            lo = [np.percentile([b[m][key(s)]['Y'] for b in boot], 2.5) for s in ss]
            hi = [np.percentile([b[m][key(s)]['Y'] for b in boot], 97.5) for s in ss]
            ax.fill_between(ss, lo, hi, color=col, alpha=0.15, lw=0)
        ax.text(14.4, y[-1] + (0.012 if m == 'M1' else 0), lab, color=col, fontsize=5.5, va='center')
    ax.set_xlim(-0.5, 18.5); ax.set_xticks([0, 4, 8, 12, 14])
    ax.set_xlabel('Last conciliating round s'); ax.set_ylabel('Final cooperation')
    ax.set_title('Conciliate, then exclude', loc='left')
    panel_letter(ax, 'c', dx=-0.26)
    return fig


# ------------------------------------------------------------------ Figure 6
def fig6(R, panel_letter):
    dl = R['dl']; des = {(d['kind'], d['par']): d for d in R['des']}
    fig = plt.figure(figsize=(W2, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.5], wspace=0.28, left=0.1, right=0.93, bottom=0.22, top=0.88)
    ax = fig.add_subplot(gs[0])
    for kind, col, lab in [('eps', '#66a61e', 'Encouragement + ε uniform noise'), ('rand', '#7570b3', 'Random flips, rate p')]:
        d = [x for x in dl if x['kind'] == kind]
        xs = [max(np.median([v['ess_frac'] for v in x['cells'].values()]), 2e-7) for x in d]
        ys = [des[(kind, x['par'])]['value_Y'] for x in d]
        ax.plot(xs, ys, marker='o', ms=3, color=col, lw=1, label=lab)
        for x_, y_, x in zip(xs, ys, d):
            show = (0.1, 0.3, 0.5, 1.0) if kind == 'eps' else (0.1, 0.2, 0.3)
            if x['par'] in show:
                txt = f"{'ε' if kind == 'eps' else 'p'}={x['par']:g}" + (' (<10⁻⁶)' if kind == 'eps' and x['par'] == 0 else '')
                ax.annotate(txt, (x_, y_), xytext=(0, 5) if kind == 'eps' else (4, -3),
                            ha='center' if kind == 'eps' else 'left', textcoords='offset points',
                            fontsize=5.3, color=col)
    ax.set_xscale('log'); ax.set_xlim(1e-7, 1.5)
    ax.set_xticks([1e-6, 1e-4, 1e-2, 1]); ax.set_xticklabels(['10⁻⁶', '10⁻⁴', '0.01', '1'])
    ax.set_xlabel('Median single-cell ESS fraction'); ax.set_ylabel('Cooperation while logging (M2)')
    ax.legend(loc='lower left', fontsize=5.5, borderaxespad=0.1)
    ax.set_title('Exploration costs cooperation', loc='left')
    panel_letter(ax, 'a', dx=-0.28)
    ax = fig.add_subplot(gs[1])
    cols = [f'{k}->{q}' for k in CELL_KEY for q in ('0', '1')]
    rows = [x for x in dl]
    M = np.array([[max(x['cells'][c]['ess_frac'], 1e-12) for c in cols] for x in rows])
    im = ax.imshow(np.log10(M), cmap='viridis', vmin=-12, vmax=0, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = np.log10(M[i, j])
            ax.text(j, i, '≤−12' if v <= -12 else ('0' if round(v) == 0 else f'{v:.0f}'.replace('-', '−')), ha='center', va='center', fontsize=5, color='white' if v < -5 else 'black')
    lab = []
    for c in CELL_LABEL:
        lab += [f'{c}→0', f'{c}→1']
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(lab, rotation=55, ha='right', fontsize=5.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{'ε' if x['kind'] == 'eps' else 'p'} = {x['par']:g}" for x in rows])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label('log₁₀ ESS fraction', fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    ax.set_title('Which local deviations each design can evaluate', loc='left')
    panel_letter(ax, 'b', dx=-0.12)
    return fig
