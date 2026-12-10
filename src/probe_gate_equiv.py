# -*- coding: utf-8 -*-
"""Is the cluster gate just a rescaling of lambda_1? A falsifiable check.

Measured fact: with five KMeans clusters the sigmoid gate sits at 0.4998 with a
cluster-to-cluster spread of 0.15%, i.e. every sample gets essentially the weight
1/2.  Multiplying the whole data-fitting term by 1/2 is algebraically identical
to solving the ungated problem with the sparsity weight doubled.

So the prediction is concrete: the gated fit should produce the same graph as
NOTEARS at lambda1 = 2 * 0.1.  If it does, the gate is a relabelling of the
penalty, not a mechanism.  If it does not, the gate is doing something else and
the negative result needs a different explanation.

Prints edge counts and the Jaccard overlap between the two supports.
"""
import json, os, sys, time

import numpy as np
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from dataio import load_matrix            # noqa: E402
from solvers import run_notears, run_cagate   # noqa: E402

sys.path.insert(0, HERE)
from paths import RESULTS                           # noqa: E402
OUT = os.path.join(RESULTS, 'probe_gate_equiv.json')
L1 = 0.1


def sup(W, t=0.3):
    A = np.abs(np.asarray(W, dtype=float)).copy()
    np.fill_diagonal(A, 0.0)
    return A > t, A


def jac(a, b):
    u = (a | b).sum()
    return float((a & b).sum()) / float(u) if u else 1.0


def main():
    X, genes = load_matrix('BLCA', 100)
    cid = KMeans(n_clusters=5, random_state=0, n_init=10).fit_predict(X)
    rec = {'n': int(X.shape[0]), 'd': 100}

    t = time.time()
    g = run_cagate(X, cid=cid, l1=L1, use_gate=True)
    Sg, Ag = sup(g['W'])
    rec['cagate_gated'] = {'edges_0.3': int(Sg.sum()),
                           'gate_mean': round(float(np.asarray(g['gates']).mean()), 5)}
    print('cagate gated           edges@0.3 = %-4d (%.0fs)' % (Sg.sum(), time.time() - t),
          flush=True)

    for mult, tag in ((1.0, 'notears_l1'), (2.0, 'notears_l2x')):
        t = time.time()
        W = run_notears(X, l1=L1 * mult, max_iter=100)
        S, A = sup(W)
        rec[tag] = {'lambda1': L1 * mult, 'edges_0.3': int(S.sum()),
                    'jac_vs_gated': round(jac(S, Sg), 4)}
        print('note... lambda1=%-5.2f    edges@0.3 = %-4d  Jaccard vs gated = %.3f (%.0fs)'
              % (L1 * mult, S.sum(), rec[tag]['jac_vs_gated'], time.time() - t), flush=True)
        json.dump(rec, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    print('\nsaved', OUT)


if __name__ == '__main__':
    main()
