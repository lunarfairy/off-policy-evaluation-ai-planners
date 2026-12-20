"""Aggregate reported numbers and summary tables from stored pipeline outputs.

Usage: python make_numbers.py <real_dir> <synth_reps_json[.gz]> [...] --osf <osfdir> --out numbers.json
Inputs: outputs of run_rev.py (audits.json, invariance.json, perm.json, onestep.csv, is_diagnostics.csv,
logging_design.json, lopo.json, planner_values_point.json, planner_values_boot.json) and run_synth2.py
replicate files (.json or .json.gz). Writes numbers.json plus summary tables into a sibling tables/ directory.
"""
import gzip, itertools, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr, t as tdist

import ope_core as oc

args = sys.argv[1:]
OSF = args[args.index('--osf') + 1]; OUT = args[args.index('--out') + 1]
pos = [a for i, a in enumerate(args) if not a.startswith('--') and (i == 0 or not args[i - 1].startswith('--'))]
RD, SYN = pos[0], pos[1:]
TAB = os.path.join(os.path.dirname(os.path.abspath(OUT)), 'tables')
os.makedirs(TAB, exist_ok=True)
J = lambda f: json.load(open(os.path.join(RD, f)))
N = {}
REL_COV, REL_BIAS = 0.85, 0.02            # reliability rule for one-step targets (all of T1-T5)

# ------------------------------------------------------------------ data and audits
P = oc.load_panel(OSF)
au = J('audits.json'); inv = J('invariance.json')
N['audit'] = {k: au[k] for k in ['n_groups', 'n_seats', 'seats_with_any_choice', 'seats_all_missing', 'dropout_seats_monotone',
                                 'missing_choice_share', 'a_seen_missing_share', 'edge_round_records', 'coop_records',
                                 'infeasible_records', 'infeasible_coop', 'coop_players', 'acc_records_all', 'acc_records_humans',
                                 'decider_logged_share', 'decider_j_share', 'graphnet_minus_enc', 'graphnet_table_vs_enc',
                                 'final_coop_bounds', 'missing_final_by_cond', 'missing_by_cond', 'final_coop_obs', 'groups']}
N['audit']['recs_total'] = int(sum(au['recommendations'].values()))
N['audit']['propensity'] = {k: {kk: v[kk] for kk in ['cells', 'rms_z', 'rms_z_alignment', 'n_cells_absz_gt3', 'deterministic_cells',
                                                     'deterministic_cells_violated', 'discordant_records']}
                            for k, v in au['propensity_audit'].items()}
fp = pd.DataFrame(au['label_fingerprints'])
N['audit']['fingerprints'] = fp.groupby('cond').agg(add_min=('add_rate', 'min'), add_max=('add_rate', 'max'), cut_min=('cut_rate', 'min'), cut_max=('cut_rate', 'max'), n=('group', 'size')).round(4).to_dict('index')

# ------------------------------------------------------------------ invariance + permutation
perm = pd.DataFrame(J('perm.json'))
obs = {'all': {'M1_LR_int': inv['M1']['LR_intercepts'], 'M1_LR_full': inv['M1']['LR_full'], 'M2_LR_int': inv['M2']['LR_intercepts'],
               'M2_LR_full': inv['M2']['LR_full'], 'acc_LR': inv['acc']['LR']}}
dfs = {'all': {'M1_LR_int': inv['M1']['df_intercepts'], 'M1_LR_full': inv['M1']['df_full'], 'M2_LR_int': inv['M2']['df_intercepts'],
               'M2_LR_full': inv['M2']['df_full'], 'acc_LR': inv['acc']['df']}}
for w in ['baseline', 'validation']:
    ww = inv['within_wave'][w]
    obs[w] = {'M1_LR_int': ww['M1']['LR_int'], 'M1_LR_full': ww['M1']['LR_full'], 'M2_LR_int': ww['M2']['LR_int'],
              'M2_LR_full': ww['M2']['LR_full'], 'acc_LR': ww['acc']['LR']}
    dfs[w] = {'M1_LR_int': ww['M1']['df_int'], 'M1_LR_full': ww['M1']['df_full'], 'M2_LR_int': ww['M2']['df_int'],
              'M2_LR_full': ww['M2']['df_full'], 'acc_LR': ww['acc']['df']}
N['inv'] = {}
for sc in obs:
    d = perm[perm.scope == sc]
    N['inv'][sc] = {k: dict(LR=v, df=dfs[sc][k], p_chi2=float(chi2.sf(v, dfs[sc][k])),
                            p_perm=float((1 + (d[k] >= v - 1e-9).sum()) / (1 + len(d))), null_mean=float(d[k].mean()), B=int(len(d)))
                    for k, v in obs[sc].items()}
N['models'] = {s: dict(nobs=inv[s]['nobs'], nunits=inv[s]['nunits'], AIC=inv[s]['AIC'], sigma=inv[s]['sigma'], loglik=inv[s]['loglik'],
                       beta=inv[s]['beta'], se=inv[s]['se']) for s in ['M1', 'M2']}
N['acc'] = dict(nobs=inv['acc']['nobs'], probs=inv['acc']['probs'], beta=inv['acc']['beta'])
N['isolated'] = inv['isolated']

# ------------------------------------------------------------------ LOPO backtests
lopo = J('lopo.json')
rng = np.random.default_rng(1)
rows, D = [], {'obs': [], 'M1': [], 'M2': []}
for c in oc.CONDS:
    b0 = [x for x in lopo if x['cond'] == c and x['b'] == 0][0]
    bs = [x for x in lopo if x['cond'] == c and x['b'] > 0]
    y = P['Y'][P['cond'] == c]
    ob = np.array([rng.choice(y, len(y)).mean() for _ in range(len(bs))])
    r = dict(cond=oc.SHORT[c], obs=float(y.mean()), obs_lo=float(np.percentile(ob, 2.5)), obs_hi=float(np.percentile(ob, 97.5)),
             McKee=b0['McKee']['Y'], obs_traj=np.nanmean(P['a_obs'][P['cond'] == c], axis=(0, 2)).tolist(),
             McKee_traj=b0['McKee']['coop_t'])
    D['obs'].append(ob)
    for m in ['M1', 'M2']:
        pb = np.array([x[m]['Y'] for x in bs]); D[m].append(pb)
        r[m] = b0[m]['Y']; r[m + '_lo'], r[m + '_hi'] = map(float, np.percentile(pb, [2.5, 97.5]))
        e = pb - ob; r[m + '_err_lo'], r[m + '_err_hi'] = map(float, np.percentile(e, [2.5, 97.5]))
        r[m + '_covers'] = bool(r[m + '_err_lo'] <= 0 <= r[m + '_err_hi'])
        r[m + '_traj'] = b0[m]['coop_t']
        tr = np.array([x[m]['coop_t'] for x in bs]); r[m + '_tlo'], r[m + '_thi'] = [v.tolist() for v in np.percentile(tr, [2.5, 97.5], axis=0)]
    rows.append(r)
LT = pd.DataFrame(rows)
LT.drop(columns=[c for c in LT if c.endswith('traj') or c.endswith('_tlo') or c.endswith('_thi')]).to_csv(f'{TAB}/lopo_table.csv', index=False)
json.dump(rows, open(f'{TAB}/lopo_rows.json', 'w'))
exact = LT.cond.isin(['static', 'random', 'encouragement', 'neutral', 'maxconn'])
N['lopo'] = {}
for m in ['McKee', 'M1', 'M2']:
    e = LT[m] - LT.obs
    N['lopo'][m] = dict(MAE=float(e.abs().mean()), bias=float(e.mean()), maxabs=float(e.abs().max()),
                        argmax=LT.cond[e.abs().idxmax()], rho=float(spearmanr(LT[m], LT.obs).correlation),
                        MAE_exact=float(e[exact].abs().mean()), MAE_surrogate=float(e[~exact].abs().mean()),
                        n_covers=int(LT[m + '_covers'].sum()) if m != 'McKee' else None)
O = np.array(D['obs']); M1d = np.array(D['M1']); M2d = np.array(D['M2'])
mae1 = np.abs(M1d - O).mean(0); mae2 = np.abs(M2d - O).mean(0); maeK = np.abs(LT.McKee.values[:, None] - O).mean(0)
N['lopo']['diff_M1_M2_ci'] = np.percentile(mae1 - mae2, [2.5, 97.5]).tolist(); N['lopo']['P_M1_worse'] = float((mae1 > mae2).mean())
N['lopo']['diff_McKee_M2_ci'] = np.percentile(maeK - mae2, [2.5, 97.5]).tolist()
N['lopo']['rho_M2_ci'] = np.percentile([spearmanr(M2d[:, b], O[:, b]).correlation for b in range(O.shape[1])], [2.5, 97.5]).tolist()
N['lopo']['rho_M1_ci'] = np.percentile([spearmanr(M1d[:, b], O[:, b]).correlation for b in range(O.shape[1])], [2.5, 97.5]).tolist()
N['lopo']['rho_M2_exactP'] = float(np.mean([spearmanr(p, LT.obs).correlation >= N['lopo']['M2']['rho'] - 1e-12
                                           for p in itertools.permutations(LT.M2.values)]))
N['lopo']['B'] = int(O.shape[1])
N['lopo']['rows'] = LT.drop(columns=[c for c in LT if 'traj' in c or c.endswith('_tlo') or c.endswith('_thi')]).round(4).to_dict('records')

# ------------------------------------------------------------------ planner values
pt = J('planner_values_point.json'); boot = J('planner_values_boot.json')
def ci(m, a, b=None):
    return np.percentile([bb[m][a]['Y'] - (bb[m][b]['Y'] if b else 0) for bb in boot], [2.5, 97.5]).tolist()
vals = []
for n in pt['M2']:
    r = dict(planner=n, McKee=pt['McKee'][n]['Y'])
    for m in ['M1', 'M2']:
        r[m] = pt[m][n]['Y']; r[m + '_ci'] = ci(m, n); r[m + '_d'] = pt[m][n]['Y'] - pt[m]['encouragement']['Y']
        r[m + '_d_ci'] = ci(m, n, 'encouragement'); r[m + '_gini'] = pt[m][n]['gini']; r[m + '_capital'] = pt[m][n]['capital']
        r[m + '_infeasible'] = pt[m][n]['infeasible_rate']
    vals.append(r)
N['values'] = vals
N['contrasts'] = {f'{a}-{b}': {m: [pt[m][a]['Y'] - pt[m][b]['Y']] + ci(m, a, b) for m in ['M1', 'M2']} | {'McKee': pt['McKee'][a]['Y'] - pt['McKee'][b]['Y']}
                  for a, b in [('exclusion', 'conciliation'), ('switch12', 'exclusion'), ('switch12', 'encouragement'),
                               ('enc_budget10', 'encouragement'), ('conciliation', 'encouragement'), ('cd_a0.25_d1.00', 'encouragement'),
                               ('exclusion', 'encouragement')]}
N['B_boot'] = len(boot)

# ------------------------------------------------------------------ one-step battery (real)
os_ = pd.read_csv(os.path.join(RD, 'onestep.csv'))
A = os_[os_.subset == 'all'].copy()
A['tcrit'] = tdist.ppf(0.975, A.G - 1)
def evaluable(d):
    return d[(d.support_violation == 0) & (d.mean_k_changed > 0) & (d.max_w > 0) & (d.ESS_frac.fillna(0) > 0)]
base = A[(A.model == 'M2') & (A.fit == 'crossfit') & (A.propensity == 'documented')]
N['onestep_counts'] = dict(total=int(len(base)), support_violation=int((base.support_violation > 0).sum()),
                           identity=int((base.mean_k_changed == 0).sum()),
                           zero_overlap=int(((base.support_violation == 0) & (base.mean_k_changed > 0) &
                                             ((base.max_w <= 0) | (base.ESS_frac.fillna(0) == 0))).sum()),
                           evaluable=int(len(evaluable(base))),
                           evaluable_empirical=int(len(evaluable(A[(A.model == 'M2') & (A.fit == 'crossfit') & (A.propensity == 'empirical')]))))
E = evaluable(base)
N['onestep_ess'] = dict(single_median=float(E[~E.target.str.startswith('FULL')].ESS_frac.median()),
                        q05_median=float(E[E.target.str.endswith('0.5')].ESS_frac.median()),
                        whole_max=float(E[E.target.str.startswith('FULL')].ESS_frac.max()),
                        se_ratio_DR_IS=float((E.DR_diff_se / E.IS_diff_se).median()),
                        se_gr_ratio=float((E.DR_diff_se_gr / E.DR_diff_se).median()))
EV = set(map(tuple, E[['logging', 'target']].values))
obsX = {}
for prop in ['documented', 'empirical']:
    for fit in ['full', 'crossfit']:
        for m in ['M1', 'M2']:
            d = evaluable(A[(A.model == m) & (A.fit == fit) & (A.propensity == prop)])
            z = d.CAL / d.CAL_se2
            zold = (d.DR_diff - d.DM_diff) / np.sqrt(d.DR_diff_se ** 2 + d.DM_diff_se ** 2)
            obsX[f'{prop}_{fit}_{m}'] = dict(X=float((z ** 2).sum()), k=int(len(z)), X_old=float((zold ** 2).sum()),
                                             by={lg: [float((z[d.logging == lg] ** 2).sum()), int((d.logging == lg).sum())]
                                                 for lg in ['random', 'neutral', 'encouragement']})

# ------------------------------------------------------------------ synthetic replicates
reps = []
for f in SYN:
    with (gzip.open(f, 'rt', encoding='utf-8') if f.endswith('.gz') else open(f, encoding='utf-8')) as fh:
        reps += json.load(fh)
SY = pd.DataFrame([dict(truth=rp['truth'], rep=rp['rep'], **r) for rp in reps for r in rp['onestep']])
SY['tcrit'] = tdist.ppf(0.975, SY.G - 1)
N['synth_R'] = SY.groupby('truth').rep.nunique().to_dict()
SYE = SY[[(a, b) in EV for a, b in zip(SY.logging, SY.target)]]
out = []
for (tr, lg, tg), d in SYE.groupby(['truth', 'logging', 'target']):
    r = dict(truth=tr, logging=lg, target=tg, n=len(d), truth_diff=float(d.truth_diff.mean()), ESS=float(d.M2_ESS.fillna(0).mean()))
    for m in ['M1', 'M2']:
        for e in ['IS_diff', 'DR_diff', 'DM_diff']:
            est = d[f'{m}_{e}']; ok = est.notna(); err = (est - d.truth_diff)[ok]
            r[f'{m}_{e}_bias'] = float(err.mean()); r[f'{m}_{e}_rmse'] = float(np.sqrt((err ** 2).mean()))
            r[f'{m}_{e}_cov_n'] = float((err.abs() <= 1.96 * d[f'{m}_{e}_se'][ok]).mean())
            r[f'{m}_{e}_cov_t'] = float((err.abs() <= d.tcrit[ok] * d[f'{m}_{e}_se2'][ok]).mean())
            r[f'{m}_{e}_width'] = float((2 * d.tcrit[ok] * d[f'{m}_{e}_se2'][ok]).mean())
    out.append(r)
SS = pd.DataFrame(out)
SS.to_csv(f'{TAB}/synthetic_onestep_by_target.csv', index=False)
N['synth'] = {}
for tr in sorted(SS.truth.unique()):
    s = SS[SS.truth == tr]
    N['synth'][tr] = dict(n_targets=int(len(s)), DR_cov_t_med=float(s.M2_DR_diff_cov_t.median()), DR_cov_t_min=float(s.M2_DR_diff_cov_t.min()),
                          DR_cov_n_med=float(s.M2_DR_diff_cov_n.median()), DR_cov_n_min=float(s.M2_DR_diff_cov_n.min()),
                          DR_n_lt85=int((s.M2_DR_diff_cov_t < REL_COV).sum()), DM_cov_med=float(s.M2_DM_diff_cov_n.median()),
                          DM_n_lt50=int((s.M2_DM_diff_cov_n < 0.5).sum()), IS_cov_med=float(s.M2_IS_diff_cov_t.median()),
                          DR_rmse_med=float(s.M2_DR_diff_rmse.median()), DM_rmse_med=float(s.M2_DM_diff_rmse.median()),
                          IS_rmse_med=float(s.M2_IS_diff_rmse.median()), DR_absbias_max=float(s.M2_DR_diff_bias.abs().max()),
                          DR_absbias_med=float(s.M2_DR_diff_bias.abs().median()), DM_absbias_max=float(s.M2_DM_diff_bias.abs().max()),
                          M1_DM_cov_med=float(s.M1_DM_diff_cov_n.median()))
TRS = [t for t in ['T1', 'T2', 'T3', 'T4', 'T5'] if t in SS.truth.unique()]
pv = SS[SS.truth.isin(TRS)].pivot_table(index=['logging', 'target'], columns='truth', values='M2_DR_diff_cov_t')
pb = SS[SS.truth.isin(TRS)].pivot_table(index=['logging', 'target'], columns='truth', values='M2_DR_diff_bias').abs()
cls = pd.DataFrame({'min_cov': pv.min(axis=1), 'worst_truth': pv.idxmin(axis=1), 'max_absbias': pb.max(axis=1)})
cls['reliable'] = (cls.min_cov >= REL_COV) & (cls.max_absbias <= REL_BIAS)
real = E.set_index(['logging', 'target'])
cls['ESS_real'] = real.ESS_frac.reindex(cls.index)
cls.reset_index().to_csv(f'{TAB}/target_reliability.csv', index=False)
N['reliability'] = dict(rule=f'min DR t-coverage >= {REL_COV} and max |bias| <= {REL_BIAS} across {",".join(TRS)}',
                        n_reliable=int(cls.reliable.sum()), n=int(len(cls)),
                        min_ess_reliable=float(cls[cls.reliable].ESS_real.min()),
                        frac_reliable_ess_ge_005=float(cls[cls.ESS_real >= 0.05].reliable.mean()),
                        frac_reliable_ess_lt_002=float(cls[cls.ESS_real < 0.02].reliable.mean()),
                        n_ess_lt_002=int((cls.ESS_real < 0.02).sum()))
# joint calibration statistic: parametric-bootstrap reference distributions
cs = []
for (tr, rp), d in SYE.groupby(['truth', 'rep']):
    r = dict(truth=tr, rep=rp)
    for m in ['M1', 'M2']:
        ok = (d[f'{m}_maxw'] > 0) & (d[f'{m}_ESS'].fillna(0) > 0) & (d[f'{m}_CAL_se2'] > 0)
        z = d[f'{m}_CAL'][ok] / d[f'{m}_CAL_se2'][ok]
        r[f'X_{m}'] = float((z ** 2).sum()); r[f'k_{m}'] = int(ok.sum()); r[f'Xk_{m}'] = r[f'X_{m}'] / max(1, int(ok.sum()))
        for lg in ['random', 'neutral', 'encouragement']:
            zz = z[d.logging[ok] == lg]; r[f'Xk_{m}_{lg}'] = float((zz ** 2).mean()) if len(zz) else np.nan
    cs.append(r)
CS = pd.DataFrame(cs); CS.to_csv(f'{TAB}/calibration_null.csv', index=False)
pboot = lambda null, o: float((1 + (np.asarray(null) >= o - 1e-12).sum()) / (1 + len(null)))
null = {'M1': CS[CS.truth == 'T0'], 'M2': CS[CS.truth == 'T1']}
N['calib'] = {}
for key, o in obsX.items():
    m = key.split('_')[-1]
    nl = null[m]
    N['calib'][key] = dict(X=o['X'], k=o['k'], X_old=o['X_old'], p_chi2=float(chi2.sf(o['X'], o['k'])),
                           p_chi2_old=float(chi2.sf(o['X_old'], o['k'])), p_boot=pboot(nl[f'Xk_{m}'], o['X'] / o['k']),
                           by={lg: dict(X=v[0], k=v[1], p_boot=pboot(nl[f'Xk_{m}_{lg}'].dropna(), v[0] / v[1]) if v[1] else None,
                                        p_chi2=float(chi2.sf(v[0], v[1])) if v[1] else None) for lg, v in o['by'].items()})
c95 = {m: float(np.quantile(null[m][f'Xk_{m}'], 0.95)) for m in ['M1', 'M2']}
N['calib_null'] = dict(B_M1=int(len(null['M1'])), B_M2=int(len(null['M2'])),
                       mean_Xk={m: float(null[m][f'Xk_{m}'].mean()) for m in ['M1', 'M2']}, q95_Xk=c95,
                       naive_size={m: float((chi2.sf(null[m][f'X_{m}'], null[m][f'k_{m}']) < 0.05).mean()) for m in ['M1', 'M2']},
                       power_M1={tr: float((CS[CS.truth == tr].Xk_M1 > c95['M1']).mean()) for tr in CS.truth.unique() if tr != 'T0'},
                       power_M2={tr: float((CS[CS.truth == tr].Xk_M2 > c95['M2']).mean()) for tr in CS.truth.unique() if tr not in ('T0', 'T1')})

# key one-step effects
key = ['CD_absent(add)->0.0', 'CD_absent(add)->1.0', 'CD_present(delete)->0.0', 'CD_present(delete)->1.0', 'FULL:exclusion', 'FULL:conciliation']
K = A[(A.model == 'M2') & (A.fit == 'crossfit') & A.target.isin(key)].copy()
K['lo'] = K.DR_diff - K.tcrit * K.DR_diff_se2; K['hi'] = K.DR_diff + K.tcrit * K.DR_diff_se2
K['reliable'] = [bool(cls.reliable.get((a, b), False)) for a, b in zip(K.logging, K.target)]
N['key_effects'] = K[['logging', 'propensity', 'target', 'support_violation', 'DR_diff', 'DR_diff_se2', 'lo', 'hi', 'DM_diff', 'ESS_frac',
                      'ess_games', 'G', 'reliable']].round(5).to_dict('records')
A.to_csv(f'{TAB}/onestep_all.csv', index=False)

# ------------------------------------------------------------------ whole-game diagnostics
dg = pd.read_csv(os.path.join(RD, 'is_diagnostics.csv'))
f = dg[dg.factorised == True].copy()
f['jensen_min'] = f[['sm_M1_jensen_log10', 'sm_M2_jensen_log10', 'sm_McKee_jensen_log10']].min(axis=1)
logged = {'static', 'random', 'clustering', 'graphnet', 'encouragement', 'neutral', 'maxconn'}
u = f[~f.target.isin(logged)]
N['wholegame'] = dict(n_untested=int(u.target.nunique()),
                      design_min={lg: float(u[u.logging == lg].design_log10_bound.min()) for lg in ['random', 'neutral', 'encouragement']},
                      design_max={lg: float(u[u.logging == lg].design_log10_bound.max()) for lg in ['random', 'neutral', 'encouragement']},
                      jensen_min_untested=float(u.jensen_min[np.isfinite(u.jensen_min)].min()),
                      jensen_min_by_logger={lg: float(u[u.logging == lg].jensen_min.min()) for lg in ['random', 'neutral', 'encouragement']},
                      zero_weight_all=bool((u.n_zero_weight == u.n_groups).all()),
                      ess_max_untested=float(u.traj_ESS.max()),
                      pathprod_range=[float(f.pathprod_log10_mean[np.isfinite(f.pathprod_log10_mean) & (f.pathprod_log10_mean > 0)].min()),
                                      float(f.pathprod_log10_mean[np.isfinite(f.pathprod_log10_mean)].max())],
                      support_violation_pairs=f[~np.isfinite(f.jensen_min)][['target', 'logging']].values.tolist(),
                      static_random=float(f[(f.target == 'static') & (f.logging == 'random')].design_log10_bound.iloc[0]))
gtl = ['exclusion', 'conciliation', 'switch8', 'probation1', 'maxconn', 'static', 'neutral', 'cd_a0.50_d0.50']
g = f[(f.logging == 'random') & f.target.isin(gtl)]
zz = (g.grad_score - g['grad_DM_lam0.1']) / g.grad_score_se
N['grad'] = dict(se_range=[float(g.grad_score_se.min()), float(g.grad_score_se.max())], dm_absmax=float(g['grad_DM_lam0.1'].abs().max()),
                 ratio_range=[float((g.grad_score_se / g['grad_DM_lam0.1'].abs()).min()), float((g.grad_score_se / g['grad_DM_lam0.1'].abs()).median()),
                              float((g.grad_score_se / g['grad_DM_lam0.1'].abs()).max())],
                 X2=float((zz ** 2).sum()), p=float(chi2.sf((zz ** 2).sum(), len(zz))), n_sign_disagree=int((np.sign(g.grad_score) != np.sign(g['grad_DM_lam0.1'])).sum()),
                 max_secant_gap=float((g['grad_DM_lam0.1'] - g['grad_DM_lam0.02']).abs().max()),
                 rows=g[['target', 'grad_score', 'grad_score_se', 'grad_DM_lam0.1', 'grad_DM_lam0.02']].round(3).to_dict('records'))
f.to_csv(f'{TAB}/wholegame_diagnostics.csv', index=False)

# ------------------------------------------------------------------ logging designs
des = J('logging_design.json')
rows = []
for d in des:
    cells = {k: v['ess_frac'] for k, v in d['cells'].items()}
    rows.append(dict(kind=d['kind'], par=d['par'], Y_M2=d['values']['M2']['Y'], Y_M1=d['values']['M1']['Y'], Y_bot=d['values']['McKee']['Y'],
                     median_ess=float(np.median(list(cells.values()))), min_ess=float(min(cells.values())),
                     n_support_violation=int(sum(v['support_violation'] for v in d['cells'].values())),
                     eff_cd_cut1=d['cells']['CD_present(delete)->1']['eff_units_per_game'],
                     eff_cd_add1=d['cells']['CD_absent(add)->1']['eff_units_per_game'],
                     eff_min=float(min(v['eff_units_per_game'] for v in d['cells'].values())),
                     **{f'ess_{k}': v for k, v in cells.items()},
                     **{f'whole_{k}': v['ess_frac'] for k, v in d['whole'].items()}))
DS = pd.DataFrame(rows); DS.to_csv(f'{TAB}/logging_designs.csv', index=False)
N['design'] = DS.round(8).to_dict('records')
json.dump(N, open(OUT, 'w'), indent=1, default=float)
print('wrote', OUT, len(json.dumps(N, default=float)))
