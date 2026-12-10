# -*- coding: utf-8 -*-
"""Why the released gate is pinned at 1/2.

The released gate is

    g_k = logit^{-1}( alpha * (sigma_bar - sigma_k) ),   alpha = 0.5,

with sigma_k the standard deviation of per-sample residual energy inside
cluster k and sigma_bar the median of the sigma_k.  Whatever the data, g_k
can only leave 1/2 when the argument leaves 0, i.e. when clusters differ in
residual-energy dispersion by an appreciable fraction of that dispersion.
This script measures the actual sigma_k and states the size of the
difference that would be needed for the gate to reach a given level.

Reports, for BLCA d=100 with 5 KMeans clusters:
    sigma_k per cluster, sigma_bar, relative spread of sigma,
    the argument alpha*(sigma_bar - sigma_k),
    the difference needed for g = 0.55 / 0.60 / 0.75,
and, as a check, the fitted gate vector from the same fit.
"""
import json
import os
import sys

import numpy as np
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from dataio import load_matrix                     # noqa: E402
from solvers import run_cagate                     # noqa: E402

sys.path.insert(0, HERE)
from paths import RESULTS                           # noqa: E402
OUT = os.path.join(RESULTS, 'probe_gate_sigma.json')
ALPHA = 0.5


def main():
    X, genes = load_matrix('BLCA', 100)
    cid = KMeans(n_clusters=5, random_state=0, n_init=10).fit_predict(X)

    r = run_cagate(X, cid=cid, l1=0.1, use_gate=True)
    W = np.asarray(r['W'], dtype=float).copy()
    np.fill_diagonal(W, 0.0)

    # per-sample residual energy, exactly as the solver forms it:
    #   res = (R ** 2).mean(axis=1)   -- mean over genes, NOT sum
    # (cagate.py:112).  Using the sum inflates every sigma by d and with it
    # the gate argument, so the normalisation has to match the solver.
    Rres = X - X @ W
    energy = (Rres ** 2).mean(axis=1)

    k = int(cid.max()) + 1
    sigma = np.zeros(k)
    for g in range(k):
        m = cid == g
        if m.sum() > 1:
            sigma[g] = energy[m].std(ddof=1)
    pos = sigma[sigma > 0]
    sbar = float(np.median(pos))

    arg = ALPHA * (sbar - sigma)
    gate = 1.0 / (1.0 + np.exp(-arg))

    def need(level):
        """Difference sigma_bar - sigma_k required to reach a gate level."""
        return float(np.log(level / (1.0 - level)) / ALPHA)

    rec = {
        'n': int(X.shape[0]),
        'd': int(X.shape[1]),
        'alpha': ALPHA,
        'sigma_by_cluster': [round(float(v), 4) for v in sigma],
        'sigma_bar': round(sbar, 4),
        'sigma_rel_spread_pct': round(100.0 * float(sigma.std()) / sbar, 3),
        'arg_by_cluster': [round(float(v), 5) for v in arg],
        'gate_by_cluster': [round(float(v), 5) for v in gate],
        'gate_actual_min': round(float(np.min(r['gates'])), 5),
        'gate_actual_max': round(float(np.max(r['gates'])), 5),
        'energy_mean': round(float(energy.mean()), 4),
        'energy_rel_sd_pct': round(100.0 * float(energy.std()) / float(energy.mean()), 3),
        'need_055': round(need(0.55), 4),
        'need_060': round(need(0.60), 4),
        'need_075': round(need(0.75), 4),
        # Hard bound on the gate, independent of the clustering: since
        # sigma_k >= 0 and sigma_bar is a median, |sigma_bar - sigma_k| <=
        # sigma_bar, so the argument lies in [-alpha*sigma_bar, alpha*sigma_bar].
        'arg_bound': round(ALPHA * sbar, 5),
        'gate_lo_bound': round(1.0 / (1.0 + np.exp(ALPHA * sbar)), 5),
        'gate_hi_bound': round(1.0 / (1.0 + np.exp(-ALPHA * sbar)), 5),
        'edges_0.3': int((np.abs(W) > 0.3).sum()),
    }
    json.dump(rec, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    print('sigma_k       =', rec['sigma_by_cluster'])
    print('sigma_bar     = %.4f   relative sd = %.3f%%'
          % (sbar, rec['sigma_rel_spread_pct']))
    print('argument a*(sbar-sigma) =', rec['arg_by_cluster'])
    print('implied gate  =', rec['gate_by_cluster'])
    print('fitted gate min/max = %.5f / %.5f'
          % (rec['gate_actual_min'], rec['gate_actual_max']))
    print('per-sample energy: mean %.3f, relative sd %.2f%%'
          % (rec['energy_mean'], rec['energy_rel_sd_pct']))
    print('difference in sigma needed for g=0.55 / 0.60 / 0.75 : %.4f / %.4f / %.4f'
          % (rec['need_055'], rec['need_060'], rec['need_075']))
    print('|argument| <= alpha*sigma_bar = %.5f  =>  gate confined to [%.4f, %.4f]'
          % (rec['arg_bound'], rec['gate_lo_bound'], rec['gate_hi_bound']))
    print('saved', OUT)


if __name__ == '__main__':
    main()
