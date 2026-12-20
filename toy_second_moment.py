"""Exact two-round example: the product of per-round conditional second moments along logged
paths is not the second moment of the trajectory importance weight when the logging
probabilities depend on the state reached. Run: python toy_second_moment.py"""
import itertools, json
mu1, pi1 = 0.5, 0.9                         # round 1: P(r1 = 1)
mu2 = {0: 0.5, 1: 0.1}                      # round 2 logger depends on the state s1 = r1
pi2 = 0.9                                   # round 2 target, state-independent
def p(x, r): return x if r == 1 else 1 - x
true = sum(p(mu1, r1) * p(mu2[r1], r2) * (p(pi1, r1) / p(mu1, r1) * p(pi2, r2) / p(mu2[r1], r2)) ** 2
           for r1, r2 in itertools.product((0, 1), (0, 1)))
D1 = pi1 ** 2 / mu1 + (1 - pi1) ** 2 / (1 - mu1)
D2 = {s: pi2 ** 2 / mu2[s] + (1 - pi2) ** 2 / (1 - mu2[s]) for s in (0, 1)}
pathprod = sum(p(mu1, r1) * D1 * D2[r1] for r1 in (0, 1))       # E_mu[D1 * D2(s1)]
identity = sum(p(pi1, r1) * p(pi2, r2) * (p(pi1, r1) / p(mu1, r1) * p(pi2, r2) / p(mu2[r1], r2))
               for r1, r2 in itertools.product((0, 1), (0, 1)))  # E_pi[W]
bound = min(D1 * D2[s] for s in (0, 1))                           # state-free tower bound
out = dict(true_E_mu_W2=true, E_pi_W=identity, logged_path_product_mean=pathprod, D1=D1, D2=D2, tower_lower_bound=bound)
print(json.dumps(out, indent=1))
