# -*- coding: utf-8 -*-
"""Cluster count K = 2..8: does anything depend on it?

The previous version of this work fixed K by inspection, and a reviewer was
right to object: if the result moves with K then the choice is load-bearing.
In the present analysis K enters only through the gate, so the question has a
clean empirical answer -- run the gated fit for every K in the range the
earlier version considered and report the gate's level and the edge count.
The canonical-scale arm is equivariant for any estimator, with or without
clustering, so it needs no sweep here.

BLCA, d=100, l1=0.1, 5 -> 2..8 clusters, KMeans(seed 0).
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from dataio import load_matrix                     # noqa: E402
from solvers import run_cagate                     # noqa: E402

sys.path.insert(0, HERE)
from paths import RESULTS                           # noqa: E402
OUT = os.path.join(RESULTS, 'probe_kgrid.json')


def main():
    X, genes = load_matrix('BLCA', 100)
    rec = {'n': int(X.shape[0]), 'd': int(X.shape[1]), 'by_k': {}}
    for k in range(2, 9):
        t0 = time.time()
        cid = KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(X)
        r = run_cagate(X, cid=cid, l1=0.1, use_gate=True)
        W = np.abs(np.asarray(r['W'], dtype=float)).copy()
        np.fill_diagonal(W, 0.0)
        g = np.asarray(r['gates'], dtype=float)
        rec['by_k'][str(k)] = {
            'gate_mean': round(float(g.mean()), 4),
            'gate_min': round(float(g.min()), 5),
            'gate_max': round(float(g.max()), 5),
            'gate_sd': round(float(g.std()), 5),
            'edges_0.3': int((W > 0.3).sum()),
            'edges_1e-6': int((W > 1e-6).sum()),
            'secs': round(time.time() - t0, 1),
        }
        print('K=%-2d gate mean=%.4f sd=%.5f  edges@.3=%-4d @1e-6=%-5d (%.0fs)'
              % (k, rec['by_k'][str(k)]['gate_mean'], rec['by_k'][str(k)]['gate_sd'],
                 rec['by_k'][str(k)]['edges_0.3'], rec['by_k'][str(k)]['edges_1e-6'],
                 rec['by_k'][str(k)]['secs']), flush=True)
        json.dump(rec, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('saved', OUT)


if __name__ == '__main__':
    main()
