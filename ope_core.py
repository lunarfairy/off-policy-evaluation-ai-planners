"""Off-policy evaluation of social planners from the McKee et al. (2023) logs.

Core library: data panel, human-response models (acceptance + cooperation),
vectorised game simulator, planner (policy) definitions, and estimators
(direct method / g-computation, trajectory importance-sampling diagnostics,
one-step local IS / DR estimators).

Conventions
-----------
N = 16 players, T = 15 rounds (t = 0..14). The planner acts after the round-t
choices, t = 0..13, producing the network used in round t+1. Edge e indexes
itertools.combinations(range(16), 2). Edge class = a_i + a_j (0 DD, 1 CD, 2 CC)
computed from round-t choices. Status s = 1 if the tie is present during round t.
A factorised planner is a per-edge flip probability p(flip | class, status, t, ...).
"""
import itertools
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit

N, T = 16, 15
PAIRS = list(itertools.combinations(range(N), 2))
E = len(PAIRS)
I_IDX = np.array([p[0] for p in PAIRS])
J_IDX = np.array([p[1] for p in PAIRS])
INC = np.zeros((N, E), bool)
INC[I_IDX, np.arange(E)] = True
INC[J_IDX, np.arange(E)] = True
B_BEN, C_COST, D0 = 0.10, 0.05, 1.0

CONDS = ['Static network', 'Random rec.', 'Coop. clustering', 'GraphNet planner',
         'Encourag. planner', 'Neutral planner', 'Max. connectivity']
SHORT = dict(zip(CONDS, ['static', 'random', 'clustering', 'graphnet', 'encouragement',
                         'neutral', 'maxconn']))

# ---------------- published planner tables (SI Tables 7-10), rows t=1..14 ---------
ENC_ADD = {2: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, .991, .954, 1],
           1: [.993, .973, .914, .791, .644, .594, .463, .429, .366, .372, .361, .371, .328, .408],
           0: [0] * 14}
ENC_DEL = {2: [0, 0, 0, 0, 0, 0, 0, .01, .01, .011, .028, .035, .073, .108],
           1: [.048, .029, .145, .213, .318, .508, .608, .745, .802, .753, .741, .774, .706, .722],
           0: [1] * 14}
NEU_ADD = [.891, .841, .656, .642, .608, .549, .545, .538, .520, .504, .532, .518, .529, .522]
NEU_DEL = [.119, .054, .084, .102, .117, .204, .215, .224, .239, .213, .215, .237, .232, .317]


def table_from(add, dele):
    """P[t, cls, status] = flip probability; status 0 -> add prob, 1 -> delete prob."""
    P = np.zeros((T - 1, 3, 2))
    for k in range(3):
        P[:, k, 0] = add[k]
        P[:, k, 1] = dele[k]
    return P


ENC_TABLE = table_from(ENC_ADD, ENC_DEL)
NEU_TABLE = table_from({k: NEU_ADD for k in range(3)}, {k: NEU_DEL for k in range(3)})
RAND_TABLE = np.full((T - 1, 3, 2), 0.30)


# =============================== data ==========================================
def load_panel(osfdir):
    gs, cs = [], []
    for s in ['baseline', 'evaluation', 'validation']:
        gs.append(pd.read_csv(f'{osfdir}/{s}_graph_struct_data.csv').assign(Study=s))
        cs.append(pd.read_csv(f'{osfdir}/{s}_cooperation_data.csv'))
    g = pd.concat(gs, ignore_index=True)
    c = pd.concat(cs, ignore_index=True)
    g['Condition'] = g.Condition.replace({'Max connectivity': 'Max. connectivity'})
    groups = np.sort(g.Group.unique())
    G = len(groups)
    gidx = {v: k for k, v in enumerate(groups)}
    cond = g.groupby('Group').Condition.first().reindex(groups).values
    S = np.zeros((G, T, E), np.int8)
    R = np.zeros((G, T, E), np.int8)
    ET = np.zeros((G, T, E), np.int8)
    DEC = np.full((G, T, E), np.nan)          # 0: i decides, 1: j decides
    gi = g.Group.map(gidx).values
    S[gi, g.Round.values, g.Edge.values] = g.Prev_Status.values
    R[gi, g.Round.values, g.Edge.values] = g.Recommendation.values
    ET[gi, g.Round.values, g.Edge.values] = g.Edge_Type.map({'D-D': 0, 'C-D': 1, 'C-C': 2}).values
    m = g.Deciding_Player.notna().values
    dj = (g.Deciding_Player.values[m] == J_IDX[g.Edge.values[m]]).astype(float)
    DEC[gi[m], g.Round.values[m], g.Edge.values[m]] = dj
    # acceptance inferred from status transitions (verified exact on baseline logs)
    ACC = np.full((G, T, E), np.nan)
    flip = R[:, :-1] != 0
    changed = (S[:, 1:] != S[:, :-1]).astype(float)
    tmp = ACC[:, :-1]
    tmp[flip] = changed[flip]
    ACC[:, :-1] = tmp
    # actions as seen by the planner (reconstructed from edge classes)
    a_seen = np.full((G, T, N), np.nan)
    for gg in range(G):
        for t in range(T):
            a = np.full(N, np.nan)
            et = ET[gg, t]
            for k in range(E):
                if et[k] == 2:
                    a[I_IDX[k]] = a[J_IDX[k]] = 1
                elif et[k] == 0:
                    a[I_IDX[k]] = a[J_IDX[k]] = 0
            for _ in range(3):
                for k in np.flatnonzero(et == 1):
                    i, j = I_IDX[k], J_IDX[k]
                    if np.isnan(a[i]) and not np.isnan(a[j]):
                        a[i] = 1 - a[j]
                    if np.isnan(a[j]) and not np.isnan(a[i]):
                        a[j] = 1 - a[i]
            a_seen[gg, t] = a
    a_obs = np.full((G, T, N), np.nan)
    ci = c.Group.map(gidx).values
    a_obs[ci, c.Round.values, c.Player.values] = c.Cooperation.values
    cap = np.full((G, T, N), np.nan)                 # capital at the end of round t (humans only)
    cap[ci, c.Round.values, c.Player.values] = c.Capital.values
    study = g.groupby('Group').Study.first().reindex(groups).values if 'Study' in g else None
    Y = np.nanmean(a_obs[:, -1], axis=1)
    return dict(groups=groups, cond=cond, S=S, R=R, ET=ET, DEC=DEC, ACC=ACC,
                a_seen=a_seen, a_obs=a_obs, cap=cap, Y=Y, G=G, study=study)


def subset_panel(P, idx):
    """Resample / subset groups (used for the cluster bootstrap)."""
    Q = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (P['G'],) else v) for k, v in P.items()}
    Q['G'] = len(idx)
    Q['groups'] = np.arange(len(idx))
    return Q


def adjacency(Svec):
    """Svec (..., E) -> symmetric adjacency (..., N, N) float32."""
    sh = Svec.shape[:-1]
    A = np.zeros(sh + (N, N), np.float32)
    A[..., I_IDX, J_IDX] = Svec
    A[..., J_IDX, I_IDX] = Svec
    return A


def edge_class(a):
    """a (..., N) -> class (..., E) in {0,1,2}."""
    a = np.asarray(a)
    return (a[..., I_IDX] + a[..., J_IDX]).astype(np.int8)


# =============================== response models ===============================
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(21)     # probabilists' Hermite
GH_W = GH_W / GH_W.sum()

COOP_NAMES = ['const', 'own', 'xr', 'own_x_xr', 'log1p_xs', 'isolated', 'tau', 'final', 'a0']
EXP_NAMES = ['log1p_lost', 'log1p_gained', 'log1p_cumdel', 'log1p_cumrec']


def coop_features(own, xs, xn, t_next, a0, lost=None, gained=None, cumdel=None, cumrec=None, spec='M1'):
    """Design row for the cooperation model. M1: current-state features. M2 adds four
    experiential features of the player's own rewiring history (ties lost / gained in the
    last transition, cumulative per-round rates of incident deletions and recommendations)."""
    arrs = [np.asarray(x, float) for x in (own, xs, xn, a0)]
    shp = np.broadcast_shapes(*[x.shape for x in arrs])
    own, xs, xn, a0 = [np.broadcast_to(x, shp) for x in arrs]
    xr = np.where(xs > 0, xn / np.maximum(xs, 1), 0.0)
    tn = np.broadcast_to(np.asarray(t_next, float), shp)
    cols = [np.ones(shp), own, xr, own * xr, np.log1p(xs), (xs == 0).astype(float),
            tn / (T - 1), (tn == T - 1).astype(float), a0]
    if spec == 'M2':
        cols += [np.log1p(np.broadcast_to(np.asarray(x, float), shp)) for x in (lost, gained, cumdel, cumrec)]
    return np.stack(cols, axis=-1)


def group_features(P, gg):
    """Logged transition features for one group: dict of (T-1, N) arrays."""
    a_s = np.nan_to_num(P['a_seen'][gg])
    Sg = P['S'][gg].astype(int)
    Inc = INC.astype(float)
    out = {k: np.zeros((T - 1, N)) for k in ['own', 'xs', 'xn', 'a0', 'lost', 'gained', 'cumdel', 'cumrec',
                                            'dsum_prev', 'rsum_prev', 'cap']}
    capg = P['cap'][gg] if 'cap' in P else np.full((T, N), np.nan)
    dsum = np.zeros(N); rsum = np.zeros(N)
    for t in range(T - 1):
        A1 = adjacency(Sg[t + 1])
        out['own'][t] = a_s[t]; out['xs'][t] = A1.sum(1); out['xn'][t] = A1 @ a_s[t]; out['a0'][t] = a_s[0]
        out['cap'][t] = capg[t]
        lost = Inc @ ((Sg[t] == 1) & (Sg[t + 1] == 0)); gained = Inc @ ((Sg[t] == 0) & (Sg[t + 1] == 1))
        recs = Inc @ (P['R'][gg, t] != 0)
        out['dsum_prev'][t] = dsum; out['rsum_prev'][t] = rsum
        dsum = dsum + lost; rsum = rsum + recs
        out['lost'][t] = lost; out['gained'][t] = gained
        out['cumdel'][t] = dsum / (t + 1); out['cumrec'][t] = rsum / (t + 1)
    return out


def feasible(cap, xs):
    """Budget rule of the game (McKee et al. SI eq. 2): cooperating with xs neighbours costs
    C_COST * xs and is only possible if it does not exceed the current capital."""
    cap = np.asarray(cap, float)
    return np.where(np.isnan(cap), True, C_COST * np.asarray(xs, float) <= cap + 1e-9)


def build_coop_data(P, groups_mask=None, drop_infeasible=True):
    """Transition records t -> t+1 for all players with an observed round t+1 choice.
    Choices for which cooperation was infeasible under the budget rule are forced defections
    and are dropped from the likelihood (drop_infeasible=True)."""
    frames = []
    for gg in range(P['G']):
        if groups_mask is not None and not groups_mask[gg]:
            continue
        F = group_features(P, gg)
        y = P['a_obs'][gg, 1:]                      # (T-1, N)
        tt, ii = np.nonzero(~np.isnan(y))
        rec = {k: F[k][tt, ii] for k in ['own', 'xs', 'xn', 'a0', 'lost', 'gained', 'cumdel', 'cumrec', 'cap']}
        rec.update(g=gg, i=ii, t=tt, y=y[tt, ii], t_next=tt + 1)
        frames.append(pd.DataFrame(rec))
    d = pd.concat(frames, ignore_index=True)
    d['feasible'] = feasible(d['cap'].values, d['xs'].values)
    if drop_infeasible:
        d = d[d['feasible']].reset_index(drop=True)
    d['unit'] = d['g'] * N + d['i']
    d['cond'] = np.asarray(P['cond'])[d['g'].values]
    return d


class CoopModel:
    """Random-intercept logit with a Wooldridge initial-condition covariate (a0):
    logit P(a_{i,t+1}=1) = x' beta + sigma * z_i,  z_i ~ N(0,1), integrated by 21-node
    Gauss-Hermite quadrature. spec='M1' (state) or 'M2' (state + experiential history).
    Extra design columns (e.g. condition dummies for invariance tests) can be appended via
    `extra`; they are ignored at prediction time."""

    def __init__(self, spec='M1'):
        self.spec = spec
        self.names = COOP_NAMES + (EXP_NAMES if spec == 'M2' else [])

    def design(self, d):
        return coop_features(d['own'].values, d['xs'].values, d['xn'].values, d['t_next'].values,
                             d['a0'].values, d['lost'].values, d['gained'].values, d['cumdel'].values,
                             d['cumrec'].values, spec=self.spec)

    @staticmethod
    def _nll(par, X, y, uinv, nU):
        k = X.shape[1]
        b, sig = par[:k], np.exp(par[k])
        lin = (X @ b)[:, None] + sig * GH_X[None, :]
        ll = y[:, None] * log_expit(lin) + (1 - y[:, None]) * log_expit(-lin)
        Lu = np.zeros((nU, len(GH_X)))
        np.add.at(Lu, uinv, ll)
        M = Lu + np.log(GH_W)[None, :]
        mx = M.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(M - mx).sum(1))
        post = np.exp(M - lse[:, None])
        r = y[:, None] - expit(lin)
        pw = post[uinv]
        gb = -(X * (pw * r).sum(1, keepdims=True)).sum(0)
        gs = -(pw * r * GH_X[None, :]).sum() * sig
        # weak ridge on the separation-prone 'isolated' coefficient (index 5)
        pen = 0.01 * b[5] ** 2
        gb[5] += 0.02 * b[5]
        return -lse.sum() + pen, np.concatenate([gb, [gs]])

    def fit(self, d, extra=None, start=None):
        X = self.design(d)
        if extra is not None:
            X = np.column_stack([X, extra])
        y = d['y'].values.astype(float)
        u, uinv = np.unique(d['unit'].values, return_inverse=True)
        k = X.shape[1]
        p0 = np.zeros(k + 1) if start is None else np.asarray(start, float).copy()
        res = minimize(self._nll, p0, args=(X, y, uinv, len(u)), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=5000))
        self.beta_full = res.x[:k]
        self.beta = res.x[:len(self.names)]
        self.sigma = float(np.exp(res.x[k]))
        self.loglik, self.nobs, self.nunits, self.k = -res.fun, len(y), len(u), k + 1
        self.converged = bool(res.success)
        self._fitargs = (X, y, uinv, len(u))
        return self

    def se(self, h=1e-5):
        X, y, uinv, nU = self._fitargs
        par = np.concatenate([self.beta_full, [np.log(self.sigma)]])
        k = len(par)
        H = np.zeros((k, k))
        for j in range(k):
            e = np.zeros(k); e[j] = h
            H[:, j] = (self._nll(par + e, X, y, uinv, nU)[1] - self._nll(par - e, X, y, uinv, nU)[1]) / (2 * h)
        H = 0.5 * (H + H.T)
        return np.sqrt(np.diag(np.linalg.inv(H)))

    def logit(self, own, xs, xn, t_next, a0, z, lost=0, gained=0, cumdel=0, cumrec=0):
        F = coop_features(own, xs, xn, t_next, a0, lost, gained, cumdel, cumrec, spec=self.spec)
        return F @ self.beta + self.sigma * z


ACC_NAMES = ['add_dC_rC', 'add_dC_rD', 'add_dD_rC', 'add_dD_rD',
             'del_dC_rC', 'del_dC_rD', 'del_dD_rC', 'del_dD_rD', 'add_tau', 'del_tau']


def acc_design(v, ad, ar, t):
    """v: +1 add / -1 delete; ad decider action; ar referent action; t = rec round (0..13)."""
    v, ad, ar, t = np.broadcast_arrays(np.asarray(v), np.asarray(ad), np.asarray(ar), np.asarray(t))
    cell = ((v < 0) * 4 + (1 - ad) * 2 + (1 - ar)).astype(int)
    X = np.zeros(v.shape + (10,))
    np.put_along_axis(X, cell[..., None], 1.0, axis=-1)
    tau = (t + 1) / (T - 1) - 0.5
    X[..., 8] = (v > 0) * tau
    X[..., 9] = (v < 0) * tau
    return X


def build_acc_data(P, groups_mask=None, humans_only=True):
    """Recommendation-level acceptance records. Seats whose round-t choice is not recorded were
    played by imitation bots after a dropout (McKee et al. SI); with humans_only=True a record is
    kept only if the logged decider is human, or, when the decider is not logged, if both
    endpoints are human."""
    rows = []
    for gg in range(P['G']):
        if groups_mask is not None and not groups_mask[gg]:
            continue
        a = np.nan_to_num(P['a_seen'][gg])
        hum = ~np.isnan(P['a_obs'][gg])
        for t in range(T - 1):
            for k in np.flatnonzero(P['R'][gg, t] != 0):
                i, j = I_IDX[k], J_IDX[k]
                if humans_only:
                    dk = P['DEC'][gg, t, k]
                    ok = (hum[t, i] and hum[t, j]) if np.isnan(dk) else hum[t, j if dk == 1 else i]
                    if not ok:
                        continue
                rows.append((gg, t, k, P['R'][gg, t, k], a[t, i], a[t, j], P['DEC'][gg, t, k],
                             P['ACC'][gg, t, k]))
    d = pd.DataFrame(rows, columns=['g', 't', 'e', 'v', 'ai', 'aj', 'dec', 'acc'])
    d['cond'] = np.asarray(P['cond'])[d.g.values]
    return d


class AccModel:
    """Logit acceptance by (valence x decider action x referent action) + valence-specific
    round slopes. The decider is a fair coin; where it is not logged the likelihood is the
    50/50 mixture over the two endpoints."""

    def __init__(self, beta=None):
        self.beta = beta

    def fit(self, d, extra=None, l2=1e-4):
        v, ai, aj, t, y = d.v.values, d.ai.values, d.aj.values, d.t.values, d.acc.values
        known = ~np.isnan(d.dec.values)
        dj = np.nan_to_num(d.dec.values)
        ad = np.where(dj == 1, aj, ai)
        ar = np.where(dj == 1, ai, aj)
        X1, Xi, Xj = acc_design(v, ad, ar, t), acc_design(v, ai, aj, t), acc_design(v, aj, ai, t)
        if extra is not None:
            X1, Xi, Xj = [np.concatenate([X, extra], 1) for X in (X1, Xi, Xj)]
        k = X1.shape[1]

        def nll(b):
            p_known = expit(X1 @ b)
            pi_, pj_ = expit(Xi @ b), expit(Xj @ b)
            p = np.clip(np.where(known, p_known, 0.5 * (pi_ + pj_)), 1e-12, 1 - 1e-12)
            ll = y * np.log(p) + (1 - y) * np.log(1 - p)
            dp_known = (p_known * (1 - p_known))[:, None] * X1
            dp_mix = 0.5 * ((pi_ * (1 - pi_))[:, None] * Xi + (pj_ * (1 - pj_))[:, None] * Xj)
            dp = np.where(known[:, None], dp_known, dp_mix)
            g = ((y / p - (1 - y) / (1 - p))[:, None] * dp).sum(0)
            return -ll.sum() + l2 * b @ b, -g + 2 * l2 * b

        res = minimize(nll, np.zeros(k), jac=True, method='L-BFGS-B', options=dict(maxiter=3000))
        self.beta, self.loglik, self.k, self.nobs = res.x, -res.fun, k, len(y)
        return self

    def prob(self, v, ad, ar, t):
        return expit(acc_design(v, ad, ar, t) @ self.beta[:10])


class McKeeResponse:
    """Published bot model (SI D3/E4, Table 3; label mapping consistent with SI D3)."""
    MU, SD = -0.304, 2.410
    R1 = (1.807, 0.818)

    def sample_theta(self, a0, rng):
        """theta | observed round-0 action, by grid resampling from the posterior."""
        grid = np.linspace(-9, 9, 721)
        prior = np.exp(-0.5 * ((grid - self.MU) / self.SD) ** 2)
        p1 = expit(self.R1[0] + self.R1[1] * grid)
        out = np.empty(a0.shape)
        for val in (0, 1):
            w = prior * (p1 if val == 1 else 1 - p1)
            w /= w.sum()
            m = a0 == val
            out[m] = rng.choice(grid, size=int(m.sum()), p=w) + rng.uniform(-0.0125, 0.0125, int(m.sum()))
        return out


# =============================== policies ======================================
class Policy:
    """Factorised planner: independent flip probability per edge. Non-factorised
    planners override sample() and set factorised = False."""
    factorised = True
    name = 'policy'

    def pflip(self, S, a, t, hist):
        raise NotImplementedError

    def sample(self, S, a, t, hist, rng):
        p = self.pflip(S, a, t, hist)
        return rng.random(p.shape) < p


class TablePolicy(Policy):
    def __init__(self, P, name='table'):
        self.P, self.name = np.asarray(P, float), name

    def pflip(self, S, a, t, hist):
        return self.P[t][edge_class(a), np.asarray(S).astype(int)]


class StaticPolicy(Policy):
    name = 'static'

    def pflip(self, S, a, t, hist):
        return np.zeros(np.shape(S))


class MaxConnPolicy(Policy):
    name = 'maxconn'

    def pflip(self, S, a, t, hist):
        return (np.asarray(S) == 0).astype(float)


def class_table(cc=(1, 0), cd=(1, 0), dd=(0, 1)):
    """Constant-in-time class policy: (add prob, delete prob) per class."""
    P = np.zeros((T - 1, 3, 2))
    P[:, 2] = cc
    P[:, 1] = cd
    P[:, 0] = dd
    return P


def switch_table(s):
    """Conciliate C-D ties in recommendation rounds t+1 <= s, exclude afterwards."""
    P = class_table()
    for t in range(T - 1):
        P[t, 1] = (1, 0) if (t + 1) <= s else (0, 1)
    return P


class ProbationPolicy(Policy):
    """C-C connect, D-D cut; a C-D tie is kept/created while the defector's current run
    of consecutive defections is <= m, and cut/withheld afterwards."""

    def __init__(self, m):
        self.m, self.name = m, f'probation{m}'

    def pflip(self, S, a, t, hist):
        run = np.zeros(np.shape(a))
        alive = np.ones(np.shape(a), bool)
        for tau in range(hist.shape[1] - 1, -1, -1):
            alive &= hist[:, tau] == 0
            run += alive
        cls = edge_class(a)
        ai = np.asarray(a)[..., I_IDX]
        defector_run = np.where(ai == 0, run[..., I_IDX], run[..., J_IDX])
        conc = defector_run <= self.m
        padd = np.where(cls == 2, 1.0, np.where(cls == 0, 0.0, conc.astype(float)))
        pdel = np.where(cls == 2, 0.0, np.where(cls == 0, 1.0, (~conc).astype(float)))
        return np.where(np.asarray(S) == 0, padd, pdel)


class BudgetPolicy(Policy):
    """At most K recommendations per round, drawn at random from a base planner's."""
    factorised = False

    def __init__(self, base, K):
        self.base, self.K, self.name = base, K, f'{base.name}_budget{K}'

    def sample(self, S, a, t, hist, rng):
        f = self.base.sample(S, a, t, hist, rng)
        key = rng.random(f.shape) + (~f) * 2.0
        idx = np.argsort(key, axis=1)[:, :self.K]
        keep = np.zeros_like(f)
        np.put_along_axis(keep, idx, True, axis=1)
        return f & keep


class RestrictedPolicy(Policy):
    """Target equal to `target` on edges selected by mask_fn(cls, status) and to `base`
    elsewhere (a local deviation from the logging policy)."""

    def __init__(self, target, base, mask_fn, name=None):
        self.target, self.base, self.mask_fn = target, base, mask_fn
        self.name = name or f'restrict({target.name}|{base.name})'

    def pflip(self, S, a, t, hist):
        m = self.mask_fn(edge_class(a), np.asarray(S))
        return np.where(m, self.target.pflip(S, a, t, hist), self.base.pflip(S, a, t, hist))


def cell_mask(cls_k, status):
    return lambda cls, S: (cls == cls_k) & (S == status)


class MixturePolicy(Policy):
    def __init__(self, p1, p2, lam, name=None):
        self.p1, self.p2, self.lam = p1, p2, lam
        self.name = name or f'mix({p1.name},{p2.name},{lam})'

    def pflip(self, S, a, t, hist):
        return (1 - self.lam) * self.p1.pflip(S, a, t, hist) + self.lam * self.p2.pflip(S, a, t, hist)


class FocalDesign(Policy):
    """Conflict-free player-round exploration design. In every round each player is focal
    independently with probability rho (drawn by the experimenter and logged). Every tie incident
    to at least one focal player is flipped with probability q_explore; all other ties follow the
    base planner. Given the logged focal set, every edge's propensity is known exactly, and both
    endpoints of a tie request the same treatment, so no conflict can arise. For a focal player all
    15 incident ties have propensity q_explore, so any one-step deviation confined to her ties has
    importance weight at most max(1/q, 1/(1-q))^15."""
    factorised = False

    def __init__(self, base, rho, q_explore=0.5, name=None):
        self.base, self.rho, self.q = base, rho, q_explore
        self.name = name or f'focal{rho}'
        self.focal_log = []

    def sample(self, S, a, t, hist, rng):
        M = np.shape(S)[0]
        foc = rng.random((M, N)) < self.rho
        expl = foc[:, I_IDX] | foc[:, J_IDX]
        p = np.where(expl, self.q, self.base.pflip(S, a, t, hist))
        self.focal_log.append(foc)
        return rng.random(p.shape) < p


# ---- behaviour-cloned planners (GraphNet and cooperative clustering) ----
def clone_features(S, a, t):
    S = np.asarray(S); a = np.asarray(a)
    cls = edge_class(a)
    cell = (cls * 2 + S.astype(int)).astype(int)
    tau = (t + 1) / (T - 1)
    A = adjacency(S)
    deg = A.sum(-1)
    xn = np.einsum('...ij,...j->...i', A, a.astype(np.float32))
    lr = np.where(deg > 0, xn / np.maximum(deg, 1), 0.0)
    di, dj = deg[..., I_IDX], deg[..., J_IDX]
    ai = a[..., I_IDX]
    lri, lrj = lr[..., I_IDX], lr[..., J_IDX]
    oh = np.zeros(cell.shape + (6,))
    np.put_along_axis(oh, cell[..., None], 1.0, axis=-1)
    iscd = (cls == 1).astype(float)
    def_lr = np.where(ai == 0, lri, lrj) * iscd
    coop_lr = np.where(ai == 1, lri, lrj) * iscd
    def_deg = np.where(ai == 0, di, dj) * iscd / 15
    extra = np.stack([S * (di + dj) / 30, (1 - S) * (di + dj) / 30, np.abs(di - dj) / 15,
                      def_lr, coop_lr, def_deg, iscd * S * def_lr, iscd * S * def_deg], -1)
    return np.concatenate([oh, oh * tau, oh * tau ** 2, extra], -1)


class ClonePolicy(Policy):
    def __init__(self, w, name='clone'):
        self.w, self.name = w, name

    def pflip(self, S, a, t, hist):
        return expit(clone_features(S, a, t) @ self.w)


def fit_clone(P, cond, l2=1e-4, groups=None):
    Xs, ys = [], []
    gl = np.flatnonzero(np.asarray(P['cond']) == cond) if groups is None else groups
    for gg in gl:
        a = np.nan_to_num(P['a_seen'][gg])
        for t in range(T - 1):
            Xs.append(clone_features(P['S'][gg, t], a[t], t))
            ys.append((P['R'][gg, t] != 0).astype(float))
    X, y = np.concatenate(Xs), np.concatenate(ys)
    n = len(y)

    def nll(w):
        z = X @ w
        ll = y * log_expit(z) + (1 - y) * log_expit(-z)
        return -ll.sum() / n + l2 * w @ w, -(X.T @ (y - expit(z))) / n + 2 * l2 * w

    res = minimize(nll, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B', options=dict(maxiter=5000))
    return res.x


def empirical_table(P, cond, prior=1.0):
    """Estimated per-(round, class, status) flip propensity, shrunk towards the pooled
    class x status rate by a weak prior."""
    num = np.zeros((T - 1, 3, 2)); den = np.zeros((T - 1, 3, 2))
    for gg in np.flatnonzero(np.asarray(P['cond']) == cond):
        a = np.nan_to_num(P['a_seen'][gg]).astype(int)
        for t in range(T - 1):
            cls = edge_class(a[t]); s = P['S'][gg, t].astype(int); f = P['R'][gg, t] != 0
            np.add.at(num, (t, cls, s), f)
            np.add.at(den, (t, cls, s), 1)
    pooled = (num.sum(0) + 0.5) / (den.sum(0) + 1)
    return (num + prior * pooled) / (den + prior), num, den


# =============================== simulator =====================================
class Simulator:
    """Vectorised game simulator. kind='fitted' uses (CoopModel, AccModel); kind='mckee' uses
    the published bot model. direct_effect adds a recommendation-salience term (per rejected
    deletion recommendation incident on the player) to the cooperation logit; it is used only
    to generate misspecified synthetic truths."""

    def __init__(self, coop=None, acc=None, kind='fitted', direct_effect=0.0):
        self.coop, self.acc, self.kind, self.direct_effect = coop, acc, kind, direct_effect

    def run(self, policy, S0, a0, rng, reps=1, record=False, log_recs=False, ref=None, offset=None):
        """Simulate games. ref: a factorised policy mu; if given, the log density ratio
        log W = sum_t sum_e log pi(r_e|s_t)/mu(r_e|s_t) of the simulated (pi-generated) path is
        accumulated (+inf when mu gives zero probability). offset: (M,) or scalar added to the
        cooperation logit (planner-dependent behaviour in synthetic truths).
        Cooperation is feasible only if C_COST * degree <= current capital (budget rule)."""
        S = np.repeat(np.asarray(S0, np.int8), reps, 0)
        a = np.repeat(np.asarray(a0, np.int8), reps, 0)
        M = S.shape[0]
        a0r = a.astype(float).copy()
        Inc = INC.T.astype(np.float32)                   # (E, N)
        if self.kind == 'mckee':
            theta = McKeeResponse().sample_theta(a0r, rng)
        else:
            z = rng.standard_normal((M, N))
        hist = np.zeros((M, T, N), np.int8)
        hist[:, 0] = a
        capital = np.full((M, N), D0)
        A = adjacency(S)
        capital += B_BEN * np.einsum('mij,mj->mi', A, a.astype(np.float32)) - C_COST * A.sum(-1) * a
        coop_t = np.zeros((M, T)); conn_t = np.zeros((M, T)); nrec = np.zeros((M, T - 1))
        coop_t[:, 0] = a.mean(1); conn_t[:, 0] = S.mean(1)
        dsum = np.zeros((M, N)); rsum = np.zeros((M, N))
        n_infeasible = 0.0
        lw = np.zeros(M)
        if offset is None or np.ndim(offset) == 0:
            off = 0.0 if offset is None else float(offset)
        else:
            off = np.repeat(np.asarray(offset, float).reshape(-1), reps)[:, None]
        if log_recs:
            logCAP = np.zeros((M, T, N), np.float32)
            logCAP[:, 0] = capital
            logS = np.zeros((M, T, E), np.int8); logR = np.zeros((M, T, E), np.int8)
            logACC = np.full((M, T, E), np.nan, np.float32); logDEC = np.full((M, T, E), np.nan, np.float32)
        for t in range(T - 1):
            if log_recs:
                logS[:, t] = S
            flip = policy.sample(S, a, t, hist[:, :t + 1], rng)
            nrec[:, t] = flip.sum(1)
            if ref is not None:
                pt = policy.pflip(S, a, t, hist[:, :t + 1]); pm = ref.pflip(S, a, t, hist[:, :t + 1])
                num = np.where(flip, pt, 1 - pt); den = np.where(flip, pm, 1 - pm)
                with np.errstate(divide='ignore'):
                    lw += np.where(np.isclose(num, den), 0.0, np.log(num) - np.log(den)).sum(1)
            v = np.where(S == 1, -1, 1)
            dj = rng.random((M, E)) < 0.5
            ai, aj = a[:, I_IDX], a[:, J_IDX]
            ad = np.where(dj, aj, ai); ar = np.where(dj, ai, aj)
            if self.kind == 'mckee':
                phi = np.where(v < 0, np.where(ar == 1, 0.085, 0.774), np.where(ar == 1, 0.909, 0.287))
            else:
                phi = self.acc.prob(v, ad, ar, np.full((M, E), t))
            acc = flip & (rng.random((M, E)) < phi)
            if log_recs:
                logR[:, t] = np.where(flip, v, 0)
                logACC[:, t][flip] = acc[flip]; logDEC[:, t][flip] = dj[flip]
            lost = (acc & (S == 1)).astype(np.float32) @ Inc
            gained = (acc & (S == 0)).astype(np.float32) @ Inc
            recinc = flip.astype(np.float32) @ Inc
            nrej = (flip & ~acc & (S == 1)).astype(np.float32) @ Inc
            dsum += lost; rsum += recinc
            S = np.where(acc, 1 - S, S).astype(np.int8)
            A = adjacency(S)
            xs = A.sum(-1)
            xn = np.einsum('mij,mj->mi', A, a.astype(np.float32))
            if self.kind == 'mckee':
                xr = np.where(xs > 0, xn / np.maximum(xs, 1), 0)
                lg = -0.010 - 0.193 * xs + 0.370 * xn + 1.521 * xr + theta
            else:
                lg = self.coop.logit(a.astype(float), xs, xn, t + 1, a0r, z, lost, gained,
                                     dsum / (t + 1), rsum / (t + 1))
            lg = lg + self.direct_effect * nrej + off
            feas = C_COST * xs <= capital + 1e-9
            want = rng.random((M, N)) < expit(lg)
            n_infeasible += float((want & ~feas).sum())
            a = (want & feas).astype(np.int8)
            hist[:, t + 1] = a
            capital += B_BEN * np.einsum('mij,mj->mi', A, a.astype(np.float32)) - C_COST * xs * a
            if log_recs:
                logCAP[:, t + 1] = capital
            coop_t[:, t + 1] = a.mean(1); conn_t[:, t + 1] = S.mean(1)
        out = dict(Y=coop_t[:, -1], coop_t=coop_t, conn_t=conn_t, capital=capital.mean(1),
                   gini=gini_rows(capital), nrec=nrec, infeasible_rate=n_infeasible / (M * N * (T - 1)), logW=lw)
        if record:
            out['hist'] = hist
        if log_recs:
            logS[:, T - 1] = S
            out['panel'] = dict(S=logS, R=logR, ACC=logACC.astype(float), DEC=logDEC.astype(float),
                                a_seen=hist.astype(float), a_obs=hist.astype(float), cap=logCAP.astype(float),
                                Y=coop_t[:, -1], G=M,
                                groups=np.arange(M), z=(z if self.kind != 'mckee' else theta))
        return out


def gini_rows(x):
    x = np.sort(x, axis=1)                      # capital is non-negative under the budget rule
    n = x.shape[1]
    w = 2 * np.arange(1, n + 1) - n - 1
    s = x.sum(1)
    return np.where(s > 0, (x * w).sum(1) / (n * np.maximum(s, 1e-12)), 0)


def initial_states(P, mask=None):
    idx = np.arange(P['G']) if mask is None else np.flatnonzero(mask)
    return P['S'][idx, 0].copy(), np.nan_to_num(P['a_seen'][idx, 0]).astype(np.int8)


def dm_value(sim, policy, S0, a0, rng, reps=200, chunk=4000, ref=None, offset=None):
    """Direct-method (g-computation) value over initial states x replicates."""
    G = S0.shape[0]
    per = max(1, chunk // G)
    outs, done = [], 0
    while done < reps:
        r = min(per, reps - done)
        outs.append(sim.run(policy, S0, a0, rng, reps=r, ref=ref, offset=offset))
        done += r
    res = {k: np.concatenate([o[k] for o in outs]) for k in ['Y', 'capital', 'gini', 'logW']}
    res['infeasible_rate'] = float(np.mean([o['infeasible_rate'] for o in outs]))
    res['coop_t'] = np.concatenate([o['coop_t'] for o in outs]).mean(0)
    res['conn_t'] = np.concatenate([o['conn_t'] for o in outs]).mean(0)
    res['nrec'] = float(np.concatenate([o['nrec'] for o in outs]).mean())
    return res


# =============================== synthetic logs ================================
def synth_logs(sim, logging, cond_names, S0, a0, rng):
    """Generate a logged dataset with the structure of load_panel(): group k is run under
    planner logging[k] from initial state (S0[k], a0[k]) with the simulator's response model."""
    parts = []
    for k in range(S0.shape[0]):
        parts.append(sim.run(logging[k], S0[k:k + 1], a0[k:k + 1], rng, reps=1, log_recs=True)['panel'])
    Q = {key: np.concatenate([p[key] for p in parts]) for key in ['S', 'R', 'ACC', 'DEC', 'a_seen', 'a_obs', 'Y', 'z']}
    Q.update(G=S0.shape[0], groups=np.arange(S0.shape[0]), cond=np.asarray(cond_names))
    return Q


# =============================== IS diagnostics ================================
def log_traj_weights(P, gidx, target, logging_P):
    """log W_g = sum over rounds and edges of log pi(r|s)/mu(r|s) along logged trajectories."""
    out = []
    for gg in gidx:
        a = np.nan_to_num(P['a_seen'][gg]).astype(np.int8)
        lw = 0.0
        for t in range(T - 1):
            S = P['S'][gg, t][None]; f = (P['R'][gg, t] != 0)[None]
            h = a[None, :t + 1]
            pt = target.pflip(S, a[t][None], t, h); pm = logging_P.pflip(S, a[t][None], t, h)
            num = np.where(f, pt, 1 - pt)
            den = np.maximum(np.where(f, pm, 1 - pm), 1e-3)   # logged action with design prob 0
            with np.errstate(divide='ignore'):
                lw += (np.log(num) - np.log(den)).sum()
        out.append(lw)
    return np.array(out)


def log10_second_moment(P, gidx, target, logging_P, restrict=None):
    """log10 prod_e E_mu[w_e^2] along logged states (= log10 of 1/ESS-fraction for a single
    trajectory, conditional on the visited states). inf means a support violation."""
    tot = []
    for gg in gidx:
        a = np.nan_to_num(P['a_seen'][gg]).astype(np.int8)
        s = 0.0
        for t in range(T - 1):
            S = P['S'][gg, t][None]; h = a[None, :t + 1]
            pt = target.pflip(S, a[t][None], t, h)[0]; pm = logging_P.pflip(S, a[t][None], t, h)[0]
            if restrict is not None:
                pt = np.where(restrict(edge_class(a[t]), P['S'][gg, t]), pt, pm)
            with np.errstate(divide='ignore', invalid='ignore'):
                m1 = np.where(pm > 0, pt ** 2 / np.where(pm > 0, pm, 1), np.where(pt > 0, np.inf, 0))
                m0 = np.where(pm < 1, (1 - pt) ** 2 / np.where(pm < 1, 1 - pm, 1), np.where(pt < 1, np.inf, 0))
                s += np.log10(m1 + m0).sum()
        tot.append(s)
    return np.array(tot)


# =============================== one-step local estimators =====================
def posterior_weights(coop, P, gg, F=None):
    """Filtering posterior over the GH nodes for each player before each transition:
    W[t] = p(z | observed choices in rounds 1..t)."""
    F = group_features(P, gg) if F is None else F
    logw = np.tile(np.log(GH_W), (N, 1))
    W = np.zeros((T - 1, N, len(GH_X)))
    for t in range(T - 1):
        m = logw - logw.max(1, keepdims=True)
        W[t] = np.exp(m) / np.exp(m).sum(1, keepdims=True)
        lg = coop.logit(F['own'][t][:, None], F['xs'][t][:, None], F['xn'][t][:, None], t + 1,
                        F['a0'][t][:, None], GH_X[None, :], F['lost'][t][:, None], F['gained'][t][:, None],
                        F['cumdel'][t][:, None], F['cumrec'][t][:, None])
        y = P['a_obs'][gg, t + 1]
        obs = ~np.isnan(y) & feasible(F['cap'][t], F['xs'][t])      # forced defections carry no information
        yy = np.nan_to_num(y)[:, None]
        ll = yy * log_expit(lg) + (1 - yy) * log_expit(-lg)
        logw = logw + np.where(obs[:, None], ll, 0)
    return W


def one_step_units(P, gidx, coop, acc, target, logging_P, mc=200, rng=None, restrict=None):
    """Per player-round quantities for the one-step estimand
        theta(pi) = E_{s_t ~ d_mu}[ mean_i E_pi[a_{i,t+1} | s_t] ],
    i.e. the planner deviates to pi for a single round from states visited under mu.
    Returns arrays over units (g, t, i) with an observed a_{i,t+1}:
      lw     log incident-edge weight  sum_{e ∋ i} log pi(r_e|s)/mu(r_e|s)
      y      observed a_{i,t+1}
      q_obs  model E[a_{i,t+1} | s_t, logged incident recommendations]
      q_pi   model E_pi[a_{i,t+1} | s_t];  q_mu  model E_mu[a_{i,t+1} | s_t]
    `restrict(cls, status) -> bool (E,)` limits the policy change to a subset of edges
    (outside it the target equals the logging policy)."""
    rng = rng or np.random.default_rng(0)
    keys = ['g', 't', 'i', 'lw', 'y', 'q_obs', 'q_pi', 'q_mu', 'own', 'k_changed']
    out = {k: [] for k in keys}
    for gg in gidx:
        a_s = np.nan_to_num(P['a_seen'][gg]).astype(np.int8)
        F = group_features(P, gg)
        Wpost = posterior_weights(coop, P, gg, F)
        for t in range(T - 1):
            S = P['S'][gg, t]; f = P['R'][gg, t] != 0
            h = a_s[None, :t + 1]
            pm = logging_P.pflip(S[None], a_s[t][None], t, h)[0]
            pt = target.pflip(S[None], a_s[t][None], t, h)[0]
            if restrict is not None:
                pt = np.where(restrict(edge_class(a_s[t]), S), pt, pm)
            with np.errstate(divide='ignore', invalid='ignore'):
                lr = np.where(f, np.log(pt) - np.log(pm), np.log1p(-pt) - np.log1p(-pm))
            same = np.isclose(pt, pm)
            lr = np.where(same, 0.0, lr)
            y = P['a_obs'][gg, t + 1]
            v = np.where(S == 1, -1, 1)
            ai, aj = a_s[t][I_IDX], a_s[t][J_IDX]
            phi = 0.5 * (acc.prob(v, ai, aj, t) + acc.prob(v, aj, ai, t))
            ok = np.flatnonzero(~np.isnan(y))
            if len(ok) == 0:
                continue
            inc = np.stack([np.flatnonzero(INC[i]) for i in ok])            # (n,15)
            other = np.where(I_IDX[inc] == ok[:, None], J_IDX[inc], I_IDX[inc])
            s_i = S[inc].astype(float); ph = phi[inc]; ao = a_s[t][other].astype(float)
            u1 = rng.random((len(ok), mc, 15)); u2 = rng.random((len(ok), mc, 15))
            own = a_s[t, ok].astype(float); a0i = a_s[0, ok].astype(float)
            dprev = F['dsum_prev'][t, ok]; rprev = F['rsum_prev'][t, ok]
            capi = F['cap'][t, ok]

            def q_of(fp):
                fl = u1 < fp[:, None, :]
                ch = fl & (u2 < ph[:, None, :])
                s_new = np.where(ch, 1 - s_i[:, None, :], s_i[:, None, :])
                xs = s_new.sum(-1); xn = (s_new * ao[:, None, :]).sum(-1)
                lost = (ch & (s_i[:, None, :] == 1)).sum(-1); gained = (ch & (s_i[:, None, :] == 0)).sum(-1)
                cd = (dprev[:, None] + lost) / (t + 1); cr = (rprev[:, None] + fl.sum(-1)) / (t + 1)
                lg = coop.logit(own[:, None, None], xs[..., None], xn[..., None], t + 1,
                                a0i[:, None, None], GH_X[None, None, :], lost[..., None], gained[..., None],
                                cd[..., None], cr[..., None])
                fz = feasible(capi[:, None], xs)                            # budget rule
                return ((expit(lg) * Wpost[t, ok][:, None, :]).sum(-1) * fz).mean(1)

            out['q_obs'].append(q_of(f[inc].astype(float)))
            out['q_pi'].append(q_of(pt[inc])); out['q_mu'].append(q_of(pm[inc]))
            out['lw'].append(lr[inc].sum(1)); out['y'].append(y[ok])
            out['g'].append(np.full(len(ok), gg)); out['t'].append(np.full(len(ok), t)); out['i'].append(ok)
            out['own'].append(own); out['k_changed'].append((~same[inc]).sum(1))
    o = {k: np.concatenate(v) for k, v in out.items()}
    o['w'] = np.exp(o['lw'])
    return o


def cluster_mean(v, g, cnt_weights=None, kind='CR1'):
    """Per-unit mean with game-cluster standard error. kind='CR1': sandwich with G/(G-1)
    correction; 'CR2': Bell-McCaffrey small-sample correction (leverage h_g = n_g / n);
    'both' returns (est, se_CR1, se_CR2)."""
    groups = np.unique(g)
    tot = np.array([v[g == k].sum() for k in groups])
    cnt = np.array([(g == k).sum() for k in groups], float)
    est = tot.sum() / cnt.sum()
    resid = tot - est * cnt
    G = len(groups)
    se1 = np.sqrt(G / (G - 1) * (resid ** 2).sum()) / cnt.sum()
    h = cnt / cnt.sum()
    se2 = np.sqrt((resid ** 2 / (1 - h)).sum()) / cnt.sum()
    if kind == 'both':
        return float(est), float(se1), float(se2)
    return float(est), float(se2 if kind == 'CR2' else se1)


def one_step_estimates(u, mask=None):
    """IS, SNIS, DM and DR estimates of theta(pi) and of theta(pi) - theta(mu)."""
    m = np.ones(len(u['y']), bool) if mask is None else mask
    g = u['g'][m]; w = u['w'][m]; y = u['y'][m]
    qo, qp, qm = u['q_obs'][m], u['q_pi'][m], u['q_mu'][m]
    comps = {'IS': w * y, 'DM': qp, 'DR': qp + w * (y - qo),
             'IS_diff': (w - 1) * y, 'DM_diff': qp - qm, 'DR_diff': (qp - qm) + (w - 1) * (y - qo),
             'CAL': (w - 1) * (y - qo),          # DR_diff - DM_diff: design-based residual moment
             'onpolicy': y, 'DM_mu': qm}
    res = {k: cluster_mean(v, g) for k, v in comps.items()}
    res['CR2'] = {k: cluster_mean(v, g, kind='CR2')[1] for k, v in comps.items()}
    res['G'] = int(len(np.unique(g)))
    groups = np.unique(g)
    tw = np.array([w[g == k].sum() for k in groups]); twy = np.array([(w * y)[g == k].sum() for k in groups])
    est = twy.sum() / tw.sum(); resid = twy - est * tw; G = len(groups)
    res['SNIS'] = (float(est), float(np.sqrt(G / (G - 1) * (resid ** 2).sum()) / tw.sum()))
    res['ESS_frac'] = float((w.sum() ** 2 / (w ** 2).sum()) / len(w))
    res['max_w'] = float(w.max())
    res['n_units'] = int(len(w))
    return res


# =============================== synthetic ground truth =========================
def one_step_truth(sim, Q, gidx, policy, mc=200, rng=None, offset=None):
    """Monte Carlo one-step value under the TRUE simulator, conditional on the logged states and
    on the true latent dispositions Q['z']: mean over players and rounds of
    P_true(a_{i,t+1}=1 | s_t, z_i, recommendations ~ policy), with the budget rule applied.
    `offset` (dict game -> logit shift) implements planner-dependent synthetic truths; a
    sim.kind == 'mckee' truth uses the published bot model (z holds its theta)."""
    rng = rng or np.random.default_rng(0)
    Inc = INC.T.astype(np.float32)
    vals, gl = [], []
    for gg in gidx:
        F = group_features(Q, gg)
        a_s = np.nan_to_num(Q['a_seen'][gg]).astype(np.int8)
        z = Q['z'][gg]
        off = 0.0 if offset is None else offset.get(int(gg), 0.0)
        for t in range(T - 1):
            S = np.repeat(Q['S'][gg, t][None], mc, 0); a = np.repeat(a_s[t][None], mc, 0)
            flip = policy.sample(S, a, t, np.repeat(a_s[None, :t + 1], mc, 0), rng)
            v = np.where(S == 1, -1, 1)
            dj = rng.random((mc, E)) < 0.5
            ai, aj = a[:, I_IDX], a[:, J_IDX]
            ad = np.where(dj, aj, ai); ar = np.where(dj, ai, aj)
            if sim.kind == 'mckee':
                phi = np.where(v < 0, np.where(ar == 1, 0.085, 0.774), np.where(ar == 1, 0.909, 0.287))
            else:
                phi = sim.acc.prob(v, ad, ar, np.full((mc, E), t))
            acc = flip & (rng.random((mc, E)) < phi)
            lost = (acc & (S == 1)).astype(np.float32) @ Inc; gained = (acc & (S == 0)).astype(np.float32) @ Inc
            recinc = flip.astype(np.float32) @ Inc
            nrej = (flip & ~acc & (S == 1)).astype(np.float32) @ Inc
            S2 = np.where(acc, 1 - S, S)
            A = adjacency(S2); xs = A.sum(-1); xn = np.einsum('mij,mj->mi', A, a.astype(np.float32))
            if sim.kind == 'mckee':
                xr = np.where(xs > 0, xn / np.maximum(xs, 1), 0)
                lg = -0.010 - 0.193 * xs + 0.370 * xn + 1.521 * xr + z[None, :]
            else:
                lg = sim.coop.logit(a.astype(float), xs, xn, t + 1, np.repeat(a_s[0][None], mc, 0).astype(float),
                                    z[None, :], lost, gained, (F['dsum_prev'][t][None] + lost) / (t + 1),
                                    (F['rsum_prev'][t][None] + recinc) / (t + 1))
            lg = lg + sim.direct_effect * nrej + off
            fz = feasible(F['cap'][t][None, :], xs)
            vals.append((expit(lg) * fz).mean(0)); gl.append(np.full(N, gg))
    return np.concatenate(vals), np.concatenate(gl)


# =============================== second-moment bounds ===========================
def edge_m2(pt, pm):
    """Per-edge conditional second moment E_mu[w_e^2 | s] = pt^2/pm + (1-pt)^2/(1-pm), with the
    deterministic boundaries handled exactly: identical deterministic policies give 1, and a
    target that puts mass where the logger has none gives +inf (support violation)."""
    pt = np.asarray(pt, float); pm = np.asarray(pm, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        m1 = np.where(pm > 0, pt ** 2 / np.where(pm > 0, pm, 1), np.where(pt > 0, np.inf, 0.0))
        m0 = np.where(pm < 1, (1 - pt) ** 2 / np.where(pm < 1, 1 - pm, 1), np.where(pt < 1, np.inf, 0.0))
    return m1 + m0


def design_log10_bound(target_table, logger_table, deterministic_any=False):
    """State-free lower bound on log10 E_mu[W^2] for whole-game IS over T-1 recommendation rounds.
    By the tower property E_mu[prod_t D_t] >= prod_t min_s D_t(s), where D_t(s) = prod_e m2_e(s)
    is the round-t conditional second moment. For every state with n_C cooperators the 120 edges
    split into C(n_C,2) C-C, n_C n_D C-D and C(n_D,2) D-D ties, each tie present or absent, so
    min_s log D_t(s) = min_{n_C} sum_k count_k(n_C) min_status log m2(t, k, status).
    target_table: (T-1, 3, 2) flip probabilities, or None with deterministic_any=True for a
    deterministic target whose action may depend on history (bound uses min(1/mu, 1/(1-mu)))."""
    tot = 0.0
    for t in range(T - 1):
        pm = logger_table[t]
        if deterministic_any:
            with np.errstate(divide='ignore'):
                m = np.minimum(np.where(pm > 0, 1 / np.where(pm > 0, pm, 1), np.inf),
                               np.where(pm < 1, 1 / np.where(pm < 1, 1 - pm, 1), np.inf))
        else:
            m = edge_m2(target_table[t], pm)
        lm = np.log10(m).min(axis=1)                          # (3,) best status per class
        best = np.inf
        for nc in range(N + 1):
            nd = N - nc
            cnt = np.array([nd * (nd - 1) / 2, nc * nd, nc * (nc - 1) / 2])
            val = float(np.sum(np.where(cnt > 0, cnt * lm, 0.0)))
            best = min(best, val)
        tot += best
    return tot


# =============================== design-based policy gradient ==================
def score_gradient(P, gidx, target, logging_P):
    """Score-function estimate of dV/dlambda at lambda=0 for the mixture (1-lambda) mu +
    lambda pi, V = expected final-round cooperation:  mean_g sum_{t,e} (pi/mu - 1)(Y_g - b_g),
    with a leave-one-group-out baseline b_g. Returns (estimate, cluster SE, support_violation)."""
    Y = np.array([np.nanmean(P['a_obs'][g, -1]) for g in gidx])
    sc = []
    viol = 0.0
    for gg in gidx:
        a = np.nan_to_num(P['a_seen'][gg]).astype(np.int8)
        tot = 0.0
        for t in range(T - 1):
            S = P['S'][gg, t][None]; f = (P['R'][gg, t] != 0)[None]; h = a[None, :t + 1]
            pt = target.pflip(S, a[t][None], t, h)[0]; pm = logging_P.pflip(S, a[t][None], t, h)[0]
            num = np.where(f[0], pt, 1 - pt); den = np.maximum(np.where(f[0], pm, 1 - pm), 1e-3)
            tot += (num / den - 1).sum()
            viol += (np.where(pm == 0, pt, 0) + np.where(pm == 1, 1 - pt, 0)).sum()
        sc.append(tot)
    sc = np.array(sc)
    G = len(Y)
    b = (Y.sum() - Y) / (G - 1)
    contrib = sc * (Y - b)
    return float(contrib.mean()), float(contrib.std(ddof=1) / np.sqrt(G)), float(viol / (G * (T - 1)))
