# -*- coding: utf-8 -*-
"""Why does the cluster gate add nothing? Diagnostic on the gate values themselves.

If the gate collapses to a constant (all entries at the same bound), then the
weighted loss is the unweighted loss times that constant: the gate cannot change
the minimiser, it can only rescale the effective l1 penalty. That would be a
mechanism, not a hand-wave, for the null result in eval_gate.py.

Reports, for d in {100, 150, 200} and 5 KMeans clusters:
    min / max / sd of the gate vector, number of distinct values to 3 dp,
    per-cluster mean gate, and the edge count at |W|>0.3 with / without the gate.
"""
import json, os, sys

import numpy as np
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from dataio import load_matrix                     # noqa: E402
from solvers import run_cagate                     # noqa: E402

from paths import RESULTS                            # noqa: E402
OUT = os.path.join(RESULTS, 'probe_gate_diag.json')


def main():
    res = {}
    for d in (100, 150, 200):
        X, genes = load_matrix('BLCA', d)
        cid = KMeans(n_clusters=5, random_state=0, n_init=10).fit_predict(X)
        rec = {'n': int(X.shape[0]), 'd': d}
        for tag, use in [('nogate', False), ('gate', True)]:
            r = run_cagate(X, cid=cid, l1=0.1, use_gate=use)
            W = np.abs(r['W']).copy()
            np.fill_diagonal(W, 0.0)
            g = np.asarray(r['gates'], dtype=float)
            uniq = len(np.unique(np.round(g, 3)))
            rec[tag] = {
                'edges_0.3': int((W > 0.3).sum()),
                'edges_1e-6': int((W > 1e-6).sum()),
                'gate_min': round(float(g.min()), 4),
                'gate_max': round(float(g.max()), 4),
                'gate_mean': round(float(g.mean()), 4),
                'gate_sd': round(float(g.std()), 5),
                'gate_nunique_3dp': int(uniq),
                'gate_by_cluster': [round(float(g[cid == c].mean()), 4)
                                    for c in range(int(cid.max()) + 1)],
            }
            print('d=%-4d %-7s edges@.3=%-5d gate min=%.4f max=%.4f sd=%.5f nuniq=%d  by-cluster=%s'
                  % (d, tag, rec[tag]['edges_0.3'], rec[tag]['gate_min'],
                     rec[tag]['gate_max'], rec[tag]['gate_sd'], uniq,
                     rec[tag]['gate_by_cluster']), flush=True)
        res['BLCA_d%d' % d] = rec
        json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\nsaved', OUT)


if __name__ == '__main__':
    main()
