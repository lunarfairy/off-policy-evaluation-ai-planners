"""Real-data off-policy evaluation pipeline.

Computes data and propensity audits, game-level permutation and within-wave invariance
tests, model-based planner values with 200-refit cluster bootstrap, leave-one-planner-out
backtests, cross-fitted one-step IS/SNIS/DM/DR estimators (CR1/CR2 game-cluster standard
errors and design-based calibration residual CAL = DR_diff - DM_diff) under documented
and empirical propensities, whole-game importance-weight second-moment bounds (design-only
and Jensen bounds), and logging-design evaluations (per-edge mixing, uniform random, and
conflict-free focal-player designs). The budget rule is enforced throughout, and imitation-bot
decisions are excluded from human outcome and acceptance models.

Usage: python3 run_rev.py <osfdir> <outdir> [--quick] [--only part1,part2,...]
Parts: audits, invariance, perm, point, boot, lopo, onestep, diag, design
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.special import logsumexp

import ope_core as oc

OSF, OUT = sys.argv[1], sys.argv[2]
QUICK = '--quick' in sys.argv
ONLY = None
if '--only' in sys.argv:
    ONLY = set(sys.argv[sys.argv.index('--only') + 1].split(','))
NPROC = int(os.environ.get('NPROC', '8'))
B_BOOT = 6 if QUICK else 200
B_LOPO = 3 if QUICK else 200
B_PERM = 4 if QUICK else 200
REPS_POINT = 30 if QUICK else 300
REPS_BOOT = 8 if QUICK else 30
REPS_LOPO = 40 if QUICK else 400
REPS_SM = 40 if QUICK else 400
MC1 = 40 if QUICK else 150
K_CF = 5
SEED = 20261005
os.makedirs(OUT, exist_ok=True)

P = None
FITS = None
CF = None
FOLD = None


def want(part):
    return ONLY is None or part in ONLY


def init():
    global P
    P = oc.load_panel(OSF)


def fit_all(Q, mask=None):
    dc = oc.build_coop_data(Q, mask); da = oc.build_acc_data(Q, mask)
    am = oc.AccModel().fit(da)
    m1 = oc.CoopModel('M1').fit(dc)
    m2 = oc.CoopModel('M2').fit(dc)
    return am, m1, m2


def folds(Pp, seed=SEED):
    """Game folds for cross-fitting, stratified by planner."""
    rng = np.random.default_rng(seed)
    f = np.zeros(Pp['G'], int)
    for c in np.unique(Pp['cond']):
        g = np.flatnonzero(Pp['cond'] == c)
        rng.shuffle(g)
        for k, gg in enumerate(g):
            f[gg] = k % K_CF
    return f


def init_fits():
    global FITS, CF, FOLD
    init()
    FITS = fit_all(P)
    FOLD = folds(P)
    CF = [fit_all(P, FOLD != k) for k in range(K_CF)]


def logged_policies(Pp):
    gn, _, _ = oc.empirical_table(Pp, 'GraphNet planner')
    cl = oc.fit_clone(Pp, 'Coop. clustering')
    return {'Static network': oc.StaticPolicy(), 'Random rec.': oc.TablePolicy(oc.RAND_TABLE, 'random'),
            'Coop. clustering': oc.ClonePolicy(cl, 'clustering_clone'),
            'GraphNet planner': oc.TablePolicy(gn, 'graphnet_table'),
            'Encourag. planner': oc.TablePolicy(oc.ENC_TABLE, 'encouragement'),
            'Neutral planner': oc.TablePolicy(oc.NEU_TABLE, 'neutral'),
            'Max. connectivity': oc.MaxConnPolicy()}, gn, cl


def make_targets(Pp):
    L, gn, cl = logged_policies(Pp)
    tg = {oc.SHORT[k]: v for k, v in L.items()}
    tg['exclusion'] = oc.TablePolicy(oc.class_table(cd=(0, 1)), 'exclusion')
    tg['conciliation'] = oc.TablePolicy(oc.class_table(cd=(1, 0)), 'conciliation')
    for s in [2, 4, 6, 8, 10, 12, 13]:
        tg[f'switch{s}'] = oc.TablePolicy(oc.switch_table(s), f'switch{s}')
    for K in [5, 10, 20]:
        tg[f'enc_budget{K}'] = oc.BudgetPolicy(oc.TablePolicy(oc.ENC_TABLE, 'enc'), K)
    for m in [1, 2, 3]:
        tg[f'probation{m}'] = oc.ProbationPolicy(m)
    for pa in [0, .25, .5, .75, 1]:
        for pd_ in [0, .25, .5, .75, 1]:
            tg[f'cd_a{pa:.2f}_d{pd_:.2f}'] = oc.TablePolicy(oc.class_table(cd=(pa, pd_)), f'cd_a{pa}_d{pd_}')
    return tg


def dm_all(sim, targets, S0, a0, seed, reps):
    out = {}
    for k, (name, pol) in enumerate(targets.items()):
        r = oc.dm_value(sim, pol, S0, a0, np.random.default_rng(seed * 1000 + k), reps=reps)
        out[name] = dict(Y=float(r['Y'].mean()), capital=float(r['capital'].mean()), gini=float(r['gini'].mean()),
                         conn=float(r['conn_t'][-1]), nrec=r['nrec'], coop_t=r['coop_t'].tolist(),
                         infeasible_rate=r['infeasible_rate'])
    return out


# ------------------------------------------------------------------ planner values
def point_task(args):
    mname, tname = args
    am, m1, m2 = FITS
    sim = {'M1': oc.Simulator(m1, am), 'M2': oc.Simulator(m2, am), 'McKee': oc.Simulator(kind='mckee')}[mname]
    targets = make_targets(P)
    S0, a0 = oc.initial_states(P)
    k = list(targets).index(tname)
    return mname, tname, dm_all(sim, {tname: targets[tname]}, S0, a0, 1 + k + 100 * ['M1', 'M2', 'McKee'].index(mname),
                                REPS_POINT)[tname]


def boot_task(b):
    rng = np.random.default_rng(10_000 + b)
    idx = []
    for c in oc.CONDS:
        g = np.flatnonzero(P['cond'] == c)
        idx.extend(rng.choice(g, len(g), replace=True))
    Q = oc.subset_panel(P, np.array(idx))
    am, m1, m2 = fit_all(Q)
    targets = make_targets(P)
    S0, a0 = oc.initial_states(P)
    res = {'M1': dm_all(oc.Simulator(m1, am), targets, S0, a0, 20_000 + b, REPS_BOOT),
           'M2': dm_all(oc.Simulator(m2, am), targets, S0, a0, 30_000 + b, REPS_BOOT)}
    for k in res:
        for t in res[k]:
            res[k][t].pop('coop_t')
    return res


# ------------------------------------------------------------------ LOPO backtests
def lopo_task(args):
    c, b = args
    train = P['cond'] != c
    if b == 0:
        Q, mask = P, train
    else:
        rng = np.random.default_rng(50_000 + 97 * b + oc.CONDS.index(c))
        idx = []
        for cc in oc.CONDS:
            if cc == c:
                continue
            g = np.flatnonzero(P['cond'] == cc)
            idx.extend(rng.choice(g, len(g), replace=True))
        Q, mask = oc.subset_panel(P, np.array(idx)), None
    am, m1, m2 = fit_all(Q, mask)
    # The held-out planner's policy is treated as known (as for any candidate planner); for the
    # two planners without a released policy it is represented by a surrogate built from that
    # planner's recommendation logs only (no outcomes are used).
    L, _, _ = logged_policies(P)
    S0, a0 = oc.initial_states(P, P['cond'] == c)
    reps = REPS_LOPO if b == 0 else max(20, REPS_LOPO // 8)
    out = {'cond': c, 'b': b}
    for name, sim in [('M1', oc.Simulator(m1, am)), ('M2', oc.Simulator(m2, am))]:
        r = oc.dm_value(sim, L[c], S0, a0, np.random.default_rng(60_000 + b), reps=reps)
        out[name] = dict(Y=float(r['Y'].mean()), coop_t=r['coop_t'].tolist(), conn_t=r['conn_t'].tolist(),
                         infeasible_rate=r['infeasible_rate'])
    if b == 0:
        r = oc.dm_value(oc.Simulator(kind='mckee'), L[c], S0, a0, np.random.default_rng(61_000), reps=reps)
        out['McKee'] = dict(Y=float(r['Y'].mean()), coop_t=r['coop_t'].tolist(), conn_t=r['conn_t'].tolist(),
                            infeasible_rate=r['infeasible_rate'])
    return out


# ------------------------------------------------------------------ one-step battery
LOGGERS = {'random': ('Random rec.', oc.RAND_TABLE),
           'neutral': ('Neutral planner', oc.NEU_TABLE),
           'encouragement': ('Encourag. planner', oc.ENC_TABLE)}
CELL_NAMES = {(2, 0): 'CC_absent(add)', (2, 1): 'CC_present(delete)', (1, 0): 'CD_absent(add)',
              (1, 1): 'CD_present(delete)', (0, 0): 'DD_absent(add)', (0, 1): 'DD_present(delete)'}


def logger_policy(logname, prop):
    cond, tab = LOGGERS[logname]
    if prop == 'empirical':
        tab, _, _ = oc.empirical_table(P, cond)
    return oc.TablePolicy(tab, f'{logname}_{prop}')


def onestep_targets(logP):
    out = {}
    for (k, s), nm in CELL_NAMES.items():
        for q in [0.0, 0.5, 1.0]:
            full = oc.TablePolicy(np.full((oc.T - 1, 3, 2), q), 'const')
            out[f'{nm}->{q:.1f}'] = oc.RestrictedPolicy(full, logP, oc.cell_mask(k, s))
    out['FULL:exclusion'] = oc.TablePolicy(oc.class_table(cd=(0, 1)), 'exclusion')
    out['FULL:conciliation'] = oc.TablePolicy(oc.class_table(cd=(1, 0)), 'conciliation')
    out['FULL:encouragement'] = oc.TablePolicy(oc.ENC_TABLE, 'encouragement')
    out['FULL:random'] = oc.TablePolicy(oc.RAND_TABLE, 'random')
    return out


def support_violation(Pp, gidx, target, logP):
    v = n = 0
    for gg in gidx:
        a = np.nan_to_num(Pp['a_seen'][gg]).astype(np.int8)
        for t in range(oc.T - 1):
            S = Pp['S'][gg, t][None]; h = a[None, :t + 1]
            pt = target.pflip(S, a[t][None], t, h)[0]; pm = logP.pflip(S, a[t][None], t, h)[0]
            v += ((pm == 0) & (pt > 0)).sum() + ((pm == 1) & (pt < 1)).sum(); n += len(pm)
    return v / n


def units_cf(gidx, cmi, target, logP, seed):
    """Cross-fitted units: units of games in fold k use models fitted without fold k."""
    parts = []
    for k in range(K_CF):
        gk = gidx[FOLD[gidx] == k]
        if len(gk) == 0:
            continue
        am, m1, m2 = CF[k]
        parts.append(oc.one_step_units(P, gk, [m1, m2][cmi], am, target, logP, mc=MC1,
                                       rng=np.random.default_rng(seed + k)))
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def summarise_units(u, msk=None):
    res = oc.one_step_estimates(u, mask=msk)
    m = np.ones(len(u['y']), bool) if msk is None else msk
    g = u['g'][m]; w = u['w'][m]; t = u['t'][m]
    Tg = np.array([w[g == k].sum() for k in np.unique(g)])
    row = {}
    for k in ['IS_diff', 'DR_diff', 'DM_diff', 'CAL', 'IS', 'SNIS', 'DR', 'DM', 'onpolicy']:
        row[k], row[k + '_se'] = res[k]
        if k in res['CR2']:
            row[k + '_se2'] = res['CR2'][k]
    # game x round clustering (diagnostic) for DR_diff and CAL
    gr = g * 100 + t
    for k, v in [('DR_diff', (u['q_pi'] - u['q_mu'])[m] + (w - 1) * (u['y'][m] - u['q_obs'][m])),
                 ('CAL', (w - 1) * (u['y'][m] - u['q_obs'][m]))]:
        row[k + '_se_gr'] = oc.cluster_mean(v, gr)[1]
    row.update(ESS_frac=res['ESS_frac'], max_w=res['max_w'], n_units=res['n_units'], G=res['G'],
               ess_games=float(Tg.sum() ** 2 / np.sum(Tg ** 2)) if np.sum(Tg ** 2) > 0 else 0.0,
               mean_k_changed=float(u['k_changed'][m].mean()))
    return row


def onestep_task(args):
    logname, prop, tname = args
    cond, _ = LOGGERS[logname]
    logP = logger_policy(logname, prop)
    am, m1, m2 = FITS
    gidx = np.flatnonzero(P['cond'] == cond)
    target = onestep_targets(logP)[tname]
    sv = support_violation(P, gidx, target, logP)
    rows = []
    for cmi, (mname, cm) in enumerate([('M1', m1), ('M2', m2)]):
        variants = [('full', oc.one_step_units(P, gidx, cm, am, target, logP, mc=MC1, rng=np.random.default_rng(7)))]
        variants.append(('crossfit', units_cf(gidx, cmi, target, logP, 70)))
        for fitname, u in variants:
            subsets = [('all', None)]
            if fitname == 'crossfit' and prop == 'documented':
                subsets += [('defectors', u['own'] == 0), ('cooperators', u['own'] == 1)]
            for sub, msk in subsets:
                base = dict(logging=logname, propensity=prop, target=tname, model=mname, fit=fitname, subset=sub,
                            support_violation=sv)
                if sv > 0:
                    m = msk if msk is not None else np.ones(len(u['y']), bool)
                    est, se1, se2 = oc.cluster_mean((u['q_pi'] - u['q_mu'])[m], u['g'][m], kind='both')
                    rows.append(dict(base, DM_diff=est, DM_diff_se=se1, DM_diff_se2=se2))
                else:
                    rows.append(dict(base, **summarise_units(u, msk)))
    return rows


# ------------------------------------------------------------------ whole-game diagnostics
def target_bound(name, target, logtab):
    if isinstance(target, oc.TablePolicy):
        return oc.design_log10_bound(target.P, logtab)
    if name in ('static', 'maxconn') or name.startswith('probation'):
        return oc.design_log10_bound(None, logtab, deterministic_any=True)
    return None


def diag_task(tname):
    am, m1, m2 = FITS
    targets = make_targets(P)
    target = targets[tname]
    rows = []
    sims = {'M1': oc.Simulator(m1, am), 'M2': oc.Simulator(m2, am), 'McKee': oc.Simulator(kind='mckee')}
    for logname, (cond, tab) in LOGGERS.items():
        logP = oc.TablePolicy(tab, logname)
        gidx = np.flatnonzero(P['cond'] == cond)
        row = dict(target=tname, logging=logname, factorised=bool(target.factorised), n_groups=len(gidx))
        if not target.factorised:
            rows.append(row); continue
        row['design_log10_bound'] = target_bound(tname, target, tab)
        pp = oc.log10_second_moment(P, gidx, target, logP)          # logged-path diagnostic (not E[W^2])
        row.update(pathprod_log10_mean=float(np.mean(pp[np.isfinite(pp)])) if np.isfinite(pp).any() else np.inf,
                   pathprod_log10_min=float(np.min(pp)), pathprod_inf=int((~np.isfinite(pp)).sum()))
        lw = oc.log_traj_weights(P, gidx, target, logP)
        if np.isfinite(lw).any():
            w = np.exp(lw - lw[np.isfinite(lw)].max()); w[~np.isfinite(w)] = 0
            ess = w.sum() ** 2 / (w ** 2).sum()
        else:
            ess = 0.0
        row.update(traj_ESS=float(ess), n_zero_weight=int((~np.isfinite(lw)).sum()),
                   max_log10_w=float(np.max(lw) / np.log(10)) if np.isfinite(lw).any() else -np.inf)
        # model-based evaluation of E_mu[W^2] = E_pi[W] by simulating the target from the logger's
        # initial states; mean log10 W is a Jensen lower bound on log10 E_pi[W].
        S0, a0 = oc.initial_states(P, P['cond'] == cond)
        for mname, sim in sims.items():
            r = oc.dm_value(sim, target, S0, a0, np.random.default_rng(77), reps=max(4, REPS_SM // len(gidx)), ref=logP)
            L10 = r['logW'] / np.log(10)
            fin = np.isfinite(L10)
            row[f'sm_{mname}_inf_frac'] = float(1 - fin.mean())
            row[f'sm_{mname}_jensen_log10'] = float(L10[fin].mean()) if fin.all() else np.inf
            row[f'sm_{mname}_plugin_log10'] = float((logsumexp(r['logW'][fin]) - np.log(len(L10))) / np.log(10)) if fin.all() else np.inf
            row[f'sm_{mname}_log10_sd'] = float(L10[fin].std()) if fin.all() else np.nan
        g, gse, viol = oc.score_gradient(P, gidx, target, logP)
        row.update(grad_score=g, grad_score_se=gse, grad_support_violation=viol)
        for lam in (0.1, 0.02):
            mix = oc.MixturePolicy(logP, target, lam)
            v0 = oc.dm_value(sims['M2'], logP, S0, a0, np.random.default_rng(99), reps=REPS_POINT)['Y'].mean()
            v1 = oc.dm_value(sims['M2'], mix, S0, a0, np.random.default_rng(99), reps=REPS_POINT)['Y'].mean()
            row[f'grad_DM_lam{lam}'] = float((v1 - v0) / lam)
        rows.append(row)
    return rows


# ------------------------------------------------------------------ logging designs
CELLS = {'CC_absent(add)': (2, 0), 'CC_present(delete)': (2, 1), 'CD_absent(add)': (1, 0),
         'CD_present(delete)': (1, 1), 'DD_absent(add)': (0, 0), 'DD_present(delete)': (0, 1)}


def unit_m2(units, le):
    """Per-unit second moment prod over incident edges; +inf if any incident edge violates support."""
    inc = oc.INC[units]
    bad = np.isinf(le)
    val = np.exp(inc.astype(float) @ np.where(bad, 0.0, le))
    val[(inc & bad[None, :]).any(1)] = np.inf
    return val


def design_task(spec):
    kind, par = spec
    am, m1, m2 = FITS
    enc = oc.TablePolicy(oc.ENC_TABLE, 'encouragement')
    unif = oc.TablePolicy(np.full((oc.T - 1, 3, 2), 0.5), 'uniform')

    def make():
        if kind == 'eps':
            return oc.MixturePolicy(enc, unif, par, f'eps{par}')
        if kind == 'rand':
            return oc.TablePolicy(np.full((oc.T - 1, 3, 2), par), f'rand{par}')
        return oc.FocalDesign(enc, par, 0.5)
    S0, a0 = oc.initial_states(P)
    vals = {}
    for mname, sim in [('M1', oc.Simulator(m1, am)), ('M2', oc.Simulator(m2, am)), ('McKee', oc.Simulator(kind='mckee'))]:
        r = oc.dm_value(sim, make(), S0, a0, np.random.default_rng(5), reps=REPS_POINT // 2)
        vals[mname] = dict(Y=float(r['Y'].mean()), capital=float(r['capital'].mean()))
    # simulated logs under M2 (2 x 87 games); per-unit second moments for one-step deviations
    sim = oc.Simulator(m2, am)
    pol = make()
    rng = np.random.default_rng(6)
    parts, focs = [], []
    for _ in range(2):
        if kind == 'focal':
            pol.focal_log = []
        parts.append(sim.run(pol, S0, a0, rng, reps=1, log_recs=True)['panel'])
        if kind == 'focal':
            focs.append(np.stack(pol.focal_log, 1))                     # (G, T-1, N)
    Q = {k: np.concatenate([p[k] for p in parts]) for k in ['S', 'a_seen']}
    FO = np.concatenate(focs) if kind == 'focal' else None
    tg = make_targets(P)
    whole = {n: tg[n] for n in ['exclusion', 'conciliation', 'random', 'neutral', 'cd_a0.50_d0.50']}
    cells, wh = {}, {n: [] for n in whole}
    m2s = {f'{c}->{q:.0f}': [] for c in CELLS for q in (0.0, 1.0)}
    for gg in range(Q['S'].shape[0]):
        a = Q['a_seen'][gg].astype(np.int8)
        for t in range(oc.T - 1):
            S = Q['S'][gg, t]
            if kind == 'focal':
                foc = FO[gg, t]
                if not foc.any():
                    continue
                pm = np.where(foc[oc.I_IDX] | foc[oc.J_IDX], 0.5, enc.pflip(S[None], a[t][None], t, a[None, :t + 1])[0])
                units = np.flatnonzero(foc)
            else:
                pm = pol.pflip(S[None], a[t][None], t, a[None, :t + 1])[0]
                units = np.arange(oc.N)
            cls = oc.edge_class(a[t])
            for cname, (k, s) in CELLS.items():
                for q in (0.0, 1.0):
                    pt = np.where((cls == k) & (S == s), q, pm)
                    le = np.log(oc.edge_m2(pt, pm))
                    m2s[f'{cname}->{q:.0f}'].append(unit_m2(units, le))
            for n, p in whole.items():
                pt = p.pflip(S[None], a[t][None], t, a[None, :t + 1])[0]
                le = np.log(oc.edge_m2(pt, pm))
                wh[n].append(unit_m2(units, le))
    nunits_total = Q['S'].shape[0] * (oc.T - 1) * oc.N
    for key, v in m2s.items():
        v = np.concatenate(v)
        cells[key] = dict(ess_frac=float(1 / np.mean(v)), n_units=int(len(v)), support_violation=bool(np.isinf(v).any()),
                          eff_units_per_game=float(len(v) / np.mean(v) / Q['S'].shape[0]))
    whole_ess = {}
    for n, v in wh.items():
        v = np.concatenate(v)
        whole_ess[n] = dict(ess_frac=float(1 / np.mean(v)), support_violation=bool(np.isinf(v).any()), eff_units_per_game=float(len(v) / np.mean(v) / Q['S'].shape[0]))
    return dict(kind=kind, par=par, values=vals, cells=cells, whole=whole_ess, units_share=float(
        sum(len(np.concatenate(m2s[k])) for k in [list(m2s)[0]]) / nunits_total))


# ------------------------------------------------------------------ audits
def audits():
    out = {}
    out['groups'] = {c: int((P['cond'] == c).sum()) for c in oc.CONDS}
    out['study'] = pd.crosstab(P['cond'], P['study']).to_dict()
    out['n_groups'] = int(P['G']); out['n_seats'] = int(P['G'] * oc.N)
    ao = np.isnan(P['a_obs'])
    out['seats_with_any_choice'] = int((~ao).any(1).sum())
    out['seats_all_missing'] = int(ao.all(1).sum())
    mono = sum(1 for g in range(P['G']) for i in range(oc.N)
               if ao[g, :, i].any() and not ao[g, :, i].all() and ao[g, np.argmax(ao[g, :, i]):, i].all())
    out['dropout_seats_monotone'] = int(mono)
    out['missing_by_cond'] = {c: float(ao[P['cond'] == c].mean()) for c in oc.CONDS}
    out['missing_final_by_cond'] = {c: float(ao[P['cond'] == c][:, -1].mean()) for c in oc.CONDS}
    out['missing_choice_share'] = float(ao.mean())
    out['a_seen_missing_share'] = float(np.isnan(P['a_seen']).mean())
    yl = np.where(ao[:, -1], 0, P['a_obs'][:, -1]).mean(1); yh = np.where(ao[:, -1], 1, P['a_obs'][:, -1]).mean(1)
    out['final_coop_bounds'] = {c: [float(yl[P['cond'] == c].mean()), float(yh[P['cond'] == c].mean())] for c in oc.CONDS}
    out['edge_round_records'] = int(P['G'] * oc.T * oc.E)
    R = P['R'][:, :-1]
    out['recommendations'] = {c: int((R[P['cond'] == c] != 0).sum()) for c in oc.CONDS}
    out['final_coop_obs'] = {c: float(P['Y'][P['cond'] == c].mean()) for c in oc.CONDS}
    dcA = oc.build_coop_data(P, drop_infeasible=False)
    out['coop_records'] = int(len(dcA)); out['infeasible_records'] = int((~dcA.feasible).sum())
    out['infeasible_coop'] = int(dcA[~dcA.feasible].y.sum())
    out['coop_players'] = int(dcA[dcA.feasible].unit.nunique())
    out['acc_records_all'] = int(len(oc.build_acc_data(P, humans_only=False)))
    out['acc_records_humans'] = int(len(oc.build_acc_data(P)))
    dec = P['DEC'][:, :-1][P['R'][:, :-1] != 0]
    out['decider_logged_share'] = float(np.mean(~np.isnan(dec))); out['decider_j_share'] = float(np.nanmean(dec))
    # propensity audits, with the round alignment used and the two alternatives
    aud = {}
    for name, cond, tab in [('random', 'Random rec.', oc.RAND_TABLE), ('neutral', 'Neutral planner', oc.NEU_TABLE),
                            ('encouragement', 'Encourag. planner', oc.ENC_TABLE)]:
        emp, num, den = oc.empirical_table(P, cond, prior=0.0 + 1e-9)
        res = {}
        for shift in (0, -1, 1):
            tb = np.roll(tab, shift, axis=0)
            if shift == -1:
                tb[-1] = tab[-1]
            if shift == 1:
                tb[0] = tab[0]
            m = den >= 20
            p = np.clip(tb, 1e-3, 1 - 1e-3)
            z = (num / np.maximum(den, 1) - tb) / np.sqrt(p * (1 - p) / np.maximum(den, 1))
            det = (tb == 0) | (tb == 1)
            res[f'shift{shift}'] = float(np.sqrt(np.mean(z[m & ~det] ** 2))) if (m & ~det).any() else np.nan
        m = den >= 20
        p = np.clip(tab, 1e-3, 1 - 1e-3)
        z = (num / np.maximum(den, 1) - tab) / np.sqrt(p * (1 - p) / np.maximum(den, 1))
        det = (tab == 0) | (tab == 1)
        viol = det & (np.abs(num / np.maximum(den, 1) - tab) > 0) & (den > 0)
        recs = []
        for t, k, s_ in zip(*np.nonzero(viol)):
            for gg in np.flatnonzero(P['cond'] == cond):
                a = P['a_seen'][gg, t].astype(int)
                msk = (oc.edge_class(a) == k) & (P['S'][gg, t] == s_)
                f = P['R'][gg, t] != 0
                bad = msk & (f != bool(tab[t, k, s_]))
                for e in np.flatnonzero(bad):
                    recs.append(dict(group=int(P['groups'][gg]), round=int(t), edge=int(e), cls=int(k), status=int(s_)))
        aud[name] = dict(cells=int(m.sum()), rms_z=float(np.sqrt(np.mean(z[m & ~det] ** 2))),
                         rms_z_alignment=res, n_cells_absz_gt3=int((np.abs(z[m & ~det]) > 3).sum()),
                         deterministic_cells=int((det & (den > 0)).sum()), deterministic_cells_violated=int(viol.sum()),
                         discordant_records=recs, emp=(num / np.maximum(den, 1)).tolist(), den=den.tolist())
    out['propensity_audit'] = aud
    # behavioural fingerprints of the neutral / max-connectivity labels
    fp = []
    for gg in np.flatnonzero(np.isin(P['cond'], ['Neutral planner', 'Max. connectivity'])):
        S = P['S'][gg, :-1]; f = P['R'][gg, :-1] != 0
        fp.append(dict(group=int(P['groups'][gg]), cond=str(P['cond'][gg]),
                       add_rate=float(f[S == 0].mean()), cut_rate=float(f[S == 1].mean()) if (S == 1).any() else np.nan))
    out['label_fingerprints'] = fp
    # GraphNet arm vs encouragement arm (observed), cluster bootstrap
    rng = np.random.default_rng(3)
    yg = P['Y'][P['cond'] == 'GraphNet planner']; ye = P['Y'][P['cond'] == 'Encourag. planner']
    d = [rng.choice(yg, len(yg)).mean() - rng.choice(ye, len(ye)).mean() for _ in range(4000)]
    out['graphnet_minus_enc'] = dict(diff=float(yg.mean() - ye.mean()), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    gn, _, _ = oc.empirical_table(P, 'GraphNet planner', prior=1e-9)
    out['graphnet_table_vs_enc'] = dict(mean_abs=float(np.abs(gn - oc.ENC_TABLE).mean()), max_abs=float(np.abs(gn - oc.ENC_TABLE).max()))
    return out


# ------------------------------------------------------------------ invariance
def lr_tests(dc, da, cond_col='cond', ref=None):
    res = {}
    levels = sorted(dc[cond_col].unique())
    ref = ref or levels[0]
    D = pd.get_dummies(dc[cond_col]).drop(columns=[ref]).astype(float)
    for spec in ['M1', 'M2']:
        base = oc.CoopModel(spec).fit(dc)
        X = base.design(dc)
        xr, oxr = X[:, 2], X[:, 3]
        m_int = oc.CoopModel(spec).fit(dc, extra=D.values)
        m_full = oc.CoopModel(spec).fit(dc, extra=np.column_stack([D.values, D.values * xr[:, None], D.values * oxr[:, None]]))
        res[spec] = dict(base=base, LR_int=2 * (m_int.loglik - base.loglik), df_int=D.shape[1],
                         LR_full=2 * (m_full.loglik - base.loglik), df_full=3 * D.shape[1], m_int=m_int, cols=list(D.columns))
    am = oc.AccModel().fit(da)
    cls = (da.ai + da.aj).values; val = (da.v.values > 0).astype(int)
    Dd = pd.get_dummies(da[cond_col]).drop(columns=[ref]).astype(float).values
    cells = np.stack([(val == vv) & (cls == kk) for vv in (0, 1) for kk in (0, 1, 2)], 1).astype(float)
    extra = (Dd[:, :, None] * cells[:, None, :]).reshape(len(da), -1)
    keep = extra.sum(0) > 0
    am_full = oc.AccModel().fit(da, extra=extra[:, keep])
    res['acc'] = dict(base=am, LR=2 * (am_full.loglik - am.loglik), df=int(keep.sum()))
    return res


def invariance():
    dc = oc.build_coop_data(P); da = oc.build_acc_data(P)
    r = lr_tests(dc, da, ref='Random rec.')
    out = {}
    for spec in ['M1', 'M2']:
        base = r[spec]['base']; se = base.se()
        out[spec] = dict(loglik=base.loglik, k=base.k, nobs=base.nobs, nunits=base.nunits, sigma=base.sigma,
                         beta=dict(zip(base.names + ['sigma_logscale'], np.concatenate([base.beta, [np.log(base.sigma)]]).tolist())),
                         se=dict(zip(base.names + ['sigma_logscale'], se.tolist())),
                         LR_intercepts=r[spec]['LR_int'], df_intercepts=r[spec]['df_int'],
                         LR_full=r[spec]['LR_full'], df_full=r[spec]['df_full'],
                         cond_intercepts=dict(zip(r[spec]['cols'], r[spec]['m_int'].beta_full[len(base.names):].tolist())),
                         int_model_beta=r[spec]['m_int'].beta.tolist(), int_model_sigma=r[spec]['m_int'].sigma,
                         AIC=2 * base.k - 2 * base.loglik, converged=base.converged)
    am = r['acc']['base']
    out['acc'] = dict(beta=dict(zip(oc.ACC_NAMES, am.beta.tolist())), loglik=am.loglik, nobs=am.nobs,
                      LR=r['acc']['LR'], df=r['acc']['df'], probs={n: float(oc.expit(b)) for n, b in zip(oc.ACC_NAMES[:8], am.beta[:8])})
    # isolated-player separation diagnostic
    out['isolated'] = dict(n=int((dc['xs'] == 0).sum()), coop=int(dc[dc['xs'] == 0]['y'].sum()))
    # within-wave tests (same recruitment wave, interface and period)
    out['within_wave'] = {}
    for wave in ['baseline', 'validation']:
        gm = P['study'] == wave
        dcw = oc.build_coop_data(P, gm); daw = oc.build_acc_data(P, gm)
        rw = lr_tests(dcw, daw)
        out['within_wave'][wave] = {spec: dict(LR_int=rw[spec]['LR_int'], df_int=rw[spec]['df_int'],
                                               LR_full=rw[spec]['LR_full'], df_full=rw[spec]['df_full']) for spec in ['M1', 'M2']}
        out['within_wave'][wave]['acc'] = dict(LR=rw['acc']['LR'], df=rw['acc']['df'])
    return out


def perm_task(args):
    scope, b = args
    rng = np.random.default_rng(90_000 + b + (0 if scope == 'all' else 1000 * ['baseline', 'validation'].index(scope) + 1000))
    Q = dict(P)
    gm = np.ones(P['G'], bool) if scope == 'all' else (P['study'] == scope)
    idx = np.flatnonzero(gm)
    cond = P['cond'].copy()
    cond[idx] = rng.permutation(cond[idx])
    Q['cond'] = cond
    dc = oc.build_coop_data(Q, gm); da = oc.build_acc_data(Q, gm)
    r = lr_tests(dc, da)
    return dict(scope=scope, b=b, **{f'{s}_{k}': r[s][k] for s in ['M1', 'M2'] for k in ['LR_int', 'LR_full']},
                acc_LR=r['acc']['LR'])


if __name__ == '__main__':
    t0 = time.time()
    init()
    meta = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), quick=QUICK, B_BOOT=B_BOOT, B_LOPO=B_LOPO, B_PERM=B_PERM,
                REPS_POINT=REPS_POINT, REPS_BOOT=REPS_BOOT, REPS_LOPO=REPS_LOPO, REPS_SM=REPS_SM, MC1=MC1, K_CF=K_CF,
                SEED=SEED, NPROC=NPROC, numpy=np.__version__, pandas=pd.__version__, python=sys.version)
    if want('audits'):
        json.dump(audits(), open(f'{OUT}/audits.json', 'w'), indent=1, default=float)
        print('audits', time.time() - t0, flush=True)
    if want('invariance'):
        json.dump(invariance(), open(f'{OUT}/invariance.json', 'w'), indent=1, default=float)
        print('invariance', time.time() - t0, flush=True)
    if want('perm'):
        with Pool(NPROC, initializer=init) as pool:
            perm = pool.map(perm_task, [(s, b) for s in ['all', 'baseline', 'validation'] for b in range(B_PERM)], chunksize=1)
        json.dump(perm, open(f'{OUT}/perm.json', 'w'), default=float)
        print('perm', time.time() - t0, flush=True)
    targets = make_targets(P)
    with Pool(NPROC, initializer=init_fits) as pool:
        if want('point'):
            rows = pool.map(point_task, [(m, t) for m in ['M1', 'M2', 'McKee'] for t in targets], chunksize=1)
            point = {}
            for m, t, v in rows:
                point.setdefault(m, {})[t] = v
            json.dump(point, open(f'{OUT}/planner_values_point.json', 'w'))
            print('point', time.time() - t0, flush=True)
        if want('onestep'):
            tasks = [(l, pr, t) for l in LOGGERS for pr in ['documented', 'empirical']
                     for t in onestep_targets(logger_policy(l, pr))]
            os_rows = pool.map(onestep_task, tasks, chunksize=1)
            pd.DataFrame([r for rr in os_rows for r in rr]).to_csv(f'{OUT}/onestep.csv', index=False)
            print('onestep', time.time() - t0, flush=True)
        if want('diag'):
            dnames = [n for n in targets if not n.startswith('cd_')] + ['cd_a0.50_d0.50', 'cd_a1.00_d1.00', 'cd_a0.00_d0.00', 'cd_a0.25_d1.00']
            diag = pool.map(diag_task, dnames, chunksize=1)
            pd.DataFrame([r for rr in diag for r in rr]).to_csv(f'{OUT}/is_diagnostics.csv', index=False)
            print('diag', time.time() - t0, flush=True)
        if want('design'):
            specs = [('eps', e) for e in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]] + [('rand', p) for p in [0.1, 0.2, 0.3, 0.5]] + \
                    [('focal', r) for r in [0.05, 0.1, 0.25, 0.5]]
            design = pool.map(design_task, specs, chunksize=1)
            json.dump(design, open(f'{OUT}/logging_design.json', 'w'))
            print('design', time.time() - t0, flush=True)
    if want('lopo'):
        with Pool(NPROC, initializer=init) as pool:
            lopo = pool.map(lopo_task, [(c, b) for c in oc.CONDS for b in range(B_LOPO + 1)], chunksize=1)
        json.dump(lopo, open(f'{OUT}/lopo.json', 'w'))
        print('lopo', time.time() - t0, flush=True)
    if want('boot'):
        with Pool(NPROC, initializer=init) as pool:
            boot = pool.map(boot_task, range(B_BOOT), chunksize=1)
        json.dump(boot, open(f'{OUT}/planner_values_boot.json', 'w'))
        print('boot', time.time() - t0, flush=True)
    meta['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); meta['seconds'] = time.time() - t0
    json.dump(meta, open(f'{OUT}/run_meta_real.json', 'w'), indent=1)
    print('done', time.time() - t0)
