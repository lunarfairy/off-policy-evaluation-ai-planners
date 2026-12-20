"""Extended semi-synthetic validation and parametric-bootstrap calibration tests.

Every replicate regenerates the full 87-group, 7-planner logged design from the real initial
states under a known truth, refits the analyst's models (acceptance, M1, M2) with game-level
cross-fitting (K = 5, stratified by planner), and evaluates ALL one-step targets used in the real
analysis (22 per logger x random / neutral / encouragement logs) with IS, DR and DM, CR1 and CR2
game-cluster standard errors, plus the joint design-based calibration statistic.

Truths
  T0  M1 response model fitted to the real logs (null distribution of the M1 calibration test)
  T1  M2 fitted to the real logs (null of the M2 test; power of the M1 test)
  T2  T1 + recommendation-salience effect (each rejected deletion recommendation incident on a
      player shifts her next cooperation logit by -0.5), omitted by both analyst models
  T3  T1, but the encouragement logs are generated from the ESTIMATED encouragement propensities
      while the analyst uses the documented tables (propensity misspecification of the size
      seen in the audit)
  T4  planner-dependent behaviour: M2 with condition-specific intercept shifts estimated from the
      real logs (the analyst's pooled models omit them)
  T5  the published bot model of McKee et al. (a different model family)

Usage: python3 run_synth2.py <osfdir> <outdir> [--quick]
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from multiprocessing import Pool

import ope_core as oc

OSF, OUT = sys.argv[1], sys.argv[2]
QUICK = '--quick' in sys.argv
NPROC = int(os.environ.get('NPROC', '8'))
RS = {'T0': 150, 'T1': 150, 'T2': 75, 'T3': 75, 'T4': 75, 'T5': 75}
SELECT = None                          # --select "0,1/3": keep task indices i with i % 3 in {0, 1}
if '--select' in sys.argv:
    a_, b_ = sys.argv[sys.argv.index('--select') + 1].split('/')
    SELECT = (set(int(x) for x in a_.split(',')), int(b_))
SERIAL = '--serial' in sys.argv        # run in-process (no multiprocessing), e.g. as one shard
NO_TRUTH = '--no-truth' in sys.argv
TAG = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else ''
if QUICK:
    RS = {k: 1 for k in RS}
MC1 = 30 if QUICK else 100
REPS_DM = 6 if QUICK else 30
REPS_TRUTH = 30 if QUICK else 1000
K_CF = 5
DELTA = -0.5
os.makedirs(OUT, exist_ok=True)

G_ = {}
LOGS = {'random': 'Random rec.', 'neutral': 'Neutral planner', 'encouragement': 'Encourag. planner'}
CELL_NAMES = {(2, 0): 'CC_absent(add)', (2, 1): 'CC_present(delete)', (1, 0): 'CD_absent(add)',
              (1, 1): 'CD_present(delete)', (0, 0): 'DD_absent(add)', (0, 1): 'DD_present(delete)'}


def fit_all(Q, mask=None):
    dc = oc.build_coop_data(Q, mask); da = oc.build_acc_data(Q, mask)
    return oc.AccModel().fit(da), oc.CoopModel('M1').fit(dc), oc.CoopModel('M2').fit(dc)


def folds(Q, seed):
    rng = np.random.default_rng(seed)
    f = np.zeros(Q['G'], int)
    for c in np.unique(Q['cond']):
        g = np.flatnonzero(Q['cond'] == c); rng.shuffle(g)
        for k, gg in enumerate(g):
            f[gg] = k % K_CF
    return f


def init():
    P = oc.load_panel(OSF)
    am, m1, m2 = fit_all(P)
    dc = oc.build_coop_data(P)
    D = pd.get_dummies(dc['cond']).drop(columns=['Random rec.']).astype(float)
    m2i = oc.CoopModel('M2').fit(dc, extra=D.values)
    shifts = dict(zip(D.columns, m2i.beta_full[len(m2i.names):].tolist())); shifts['Random rec.'] = 0.0
    gn, _, _ = oc.empirical_table(P, 'GraphNet planner'); cl = oc.fit_clone(P, 'Coop. clustering')
    enc_emp, _, _ = oc.empirical_table(P, 'Encourag. planner')
    L = {'Static network': oc.StaticPolicy(), 'Random rec.': oc.TablePolicy(oc.RAND_TABLE, 'random'),
         'Coop. clustering': oc.ClonePolicy(cl, 'clustering_clone'),
         'GraphNet planner': oc.TablePolicy(gn, 'graphnet_table'),
         'Encourag. planner': oc.TablePolicy(oc.ENC_TABLE, 'encouragement'),
         'Neutral planner': oc.TablePolicy(oc.NEU_TABLE, 'neutral'), 'Max. connectivity': oc.MaxConnPolicy()}
    S0, a0 = oc.initial_states(P)
    G_.update(P=P, am=am, m1=m1, m2=m2, m2i=m2i, shifts=shifts, L=L, enc_emp=oc.TablePolicy(enc_emp, 'enc_emp'),
              S0=S0, a0=a0)


def truth_sim(tname):
    if tname == 'T0':
        return oc.Simulator(G_['m1'], G_['am'])
    if tname == 'T4':
        return oc.Simulator(G_['m2i'], G_['am'])
    if tname == 'T5':
        return oc.Simulator(kind='mckee')
    return oc.Simulator(G_['m2'], G_['am'], direct_effect=DELTA if tname == 'T2' else 0.0)


def true_logger(tname, cond):
    if tname == 'T3' and cond == 'Encourag. planner':
        return G_['enc_emp']
    return G_['L'][cond]


def wg_targets():
    L = G_['L']
    return {'static': L['Static network'], 'random': L['Random rec.'], 'neutral': L['Neutral planner'],
            'encouragement': L['Encourag. planner'], 'maxconn': L['Max. connectivity'],
            'exclusion': oc.TablePolicy(oc.class_table(cd=(0, 1)), 'exclusion'),
            'conciliation': oc.TablePolicy(oc.class_table(cd=(1, 0)), 'conciliation'),
            'switch8': oc.TablePolicy(oc.switch_table(8), 'switch8'),
            'cd_a0.50_d0.50': oc.TablePolicy(oc.class_table(cd=(.5, .5)), 'cdmid'),
            'probation1': oc.ProbationPolicy(1),
            'enc_budget10': oc.BudgetPolicy(oc.TablePolicy(oc.ENC_TABLE, 'enc'), 10)}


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


def support_violation(Q, gidx, target, logP):
    v = n = 0
    for gg in gidx:
        a = np.nan_to_num(Q['a_seen'][gg]).astype(np.int8)
        for t in range(oc.T - 1):
            S = Q['S'][gg, t][None]; h = a[None, :t + 1]
            pt = target.pflip(S, a[t][None], t, h)[0]; pm = logP.pflip(S, a[t][None], t, h)[0]
            v += ((pm == 0) & (pt > 0)).sum() + ((pm == 1) & (pt < 1)).sum(); n += len(pm)
    return v / n


def gen_logs(tname, rng):
    P = G_['P']; sim = truth_sim(tname)
    parts = []
    for k in range(P['G']):
        c = P['cond'][k]
        off = G_['shifts'][c] if tname == 'T4' else None
        parts.append(sim.run(true_logger(tname, c), G_['S0'][k:k + 1], G_['a0'][k:k + 1], rng, reps=1,
                             log_recs=True, offset=off)['panel'])
    Q = {key: np.concatenate([p[key] for p in parts]) for key in ['S', 'R', 'ACC', 'DEC', 'a_seen', 'a_obs', 'cap', 'Y', 'z']}
    Q.update(G=P['G'], groups=np.arange(P['G']), cond=np.asarray(P['cond']), study=P['study'])
    return Q


def truth_task(args):
    tname, k = args
    sim = truth_sim(tname)
    seed = 11 + list(wg_targets()).index(k) + 500 * ['T1', 'T2', 'T5'].index(tname)
    return tname, k, float(oc.dm_value(sim, wg_targets()[k], G_['S0'], G_['a0'], np.random.default_rng(seed),
                                       reps=REPS_TRUTH)['Y'].mean())


def rep_task(args):
    tname, r = args
    rng = np.random.default_rng(7_000_003 * (1 + list(RS).index(tname)) + r)
    sim = truth_sim(tname)
    Q = gen_logs(tname, rng)
    am, m1, m2 = fit_all(Q)
    fo = folds(Q, 1000 + r)
    CF = [fit_all(Q, fo != k) for k in range(K_CF)]
    out = dict(truth=tname, rep=r, onestep=[], dm={})
    if tname in ('T1', 'T2', 'T5'):
        tg = wg_targets()
        for mname, cm in [('M1', m1), ('M2', m2)]:
            s2 = oc.Simulator(cm, am)
            out['dm'][mname] = {k: float(oc.dm_value(s2, p, G_['S0'], G_['a0'], np.random.default_rng(r * 100 + i),
                                                     reps=REPS_DM)['Y'].mean()) for i, (k, p) in enumerate(tg.items())}
    offd = {int(g): G_['shifts'][Q['cond'][g]] for g in range(Q['G'])} if tname == 'T4' else None
    for logname, cond in LOGS.items():
        gidx = np.flatnonzero(Q['cond'] == cond)
        logP = G_['L'][cond]                                   # analyst's (documented) propensities
        trueP = true_logger(tname, cond)
        tv_mu, _ = oc.one_step_truth(sim, Q, gidx, trueP, mc=MC1, rng=np.random.default_rng(r + 5), offset=offd)
        tg_an = onestep_targets(logP); tg_true = onestep_targets(trueP)
        for tn, p in tg_an.items():
            sv = support_violation(Q, gidx, p, logP)
            if sv > 0:
                continue
            tv_pi, _ = oc.one_step_truth(sim, Q, gidx, tg_true[tn], mc=MC1, rng=np.random.default_rng(r + 6), offset=offd)
            row = dict(logging=logname, target=tn, truth_diff=float(tv_pi.mean() - tv_mu.mean()))
            for cmi, mname in enumerate(['M1', 'M2']):
                parts = []
                for k in range(K_CF):
                    gk = gidx[fo[gidx] == k]
                    if len(gk):
                        amk, m1k, m2k = CF[k]
                        parts.append(oc.one_step_units(Q, gk, [m1k, m2k][cmi], amk, p, logP, mc=MC1,
                                                       rng=np.random.default_rng(r + 7 + k)))
                u = {key: np.concatenate([q[key] for q in parts]) for key in parts[0]}
                res = oc.one_step_estimates(u)
                row[f'{mname}_ESS'] = res['ESS_frac']; row[f'{mname}_maxw'] = res['max_w']; row['G'] = res['G']
                row[f'{mname}_kchg'] = float(u['k_changed'].mean())
                for e in ['IS_diff', 'DR_diff', 'DM_diff', 'CAL']:
                    row[f'{mname}_{e}'], row[f'{mname}_{e}_se'] = res[e]
                    row[f'{mname}_{e}_se2'] = res['CR2'][e]
            out['onestep'].append(row)
    return out


def all_tasks():
    tasks = [(t, r) for t in RS for r in range(RS[t])]
    tasks.sort(key=lambda x: (x[1], list(RS).index(x[0])))       # interleave truths
    if SELECT is not None:
        tasks = [x for i, x in enumerate(tasks) if i % SELECT[1] in SELECT[0]]
    return tasks


if __name__ == '__main__':
    t0 = time.time()
    init()
    meta = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), RS=RS, MC1=MC1, REPS_DM=REPS_DM, REPS_TRUTH=REPS_TRUTH,
                K_CF=K_CF, DELTA=DELTA, shifts=G_['shifts'], NPROC=NPROC, select=str(SELECT), numpy=np.__version__,
                python=sys.version)
    tasks = all_tasks()
    if SERIAL:
        reps = []
        for i, x in enumerate(tasks):
            reps.append(rep_task(x))
            json.dump(reps, open(f'{OUT}/synth2_reps{TAG}.partial.json', 'w'))
            print('rep', i + 1, len(tasks), time.time() - t0, flush=True)
    else:
        with Pool(NPROC, initializer=init) as pool:
            if not NO_TRUTH:
                tv = {}
                for tname, k, v in pool.map(truth_task, [(t, k) for t in ['T1', 'T2', 'T5'] for k in wg_targets()], chunksize=1):
                    tv.setdefault(tname, {})[k] = v
                json.dump(tv, open(f'{OUT}/synth2_truth.json', 'w'), indent=1)
                print('truth', time.time() - t0, flush=True)
            reps = []
            for i, res in enumerate(pool.imap_unordered(rep_task, tasks, chunksize=1)):
                reps.append(res)
                if (i + 1) % 25 == 0:
                    print('reps', i + 1, len(tasks), time.time() - t0, flush=True)
                    json.dump(reps, open(f'{OUT}/synth2_reps{TAG}.partial.json', 'w'))
    json.dump(reps, open(f'{OUT}/synth2_reps{TAG}.json', 'w'))
    meta['seconds'] = time.time() - t0
    json.dump(meta, open(f'{OUT}/run_meta_synth2{TAG}.json', 'w'), indent=1)
    print('done', time.time() - t0)
