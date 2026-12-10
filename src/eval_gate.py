# -*- coding: utf-8 -*-
"""Equal-density edge-level evaluation: does the cluster gate add anything
once scale invariance is enforced?

Arms (all scale-invariant, all identical matrix):
  notears_si       official NOTEARS solved in canonical scale
  cagate_si_nogate same solver, gate disabled
  cagate_si_gate   same solver, cluster gate on

Everything is compared at the SAME number of edges k, so "more edges" cannot
masquerade as "better edges". Two gold standards:
  STRING  (undirected, high coverage)  -> primary
  TRRUST  (directed TF->target, tiny coverage) -> reported as a count only
"""
import json, os, sys, time

import numpy as np
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from dataio import load_matrix                                    # noqa: E402
from si import run_notears_si, run_cagate_si                       # noqa: E402
import gold                                                       # noqa: E402

sys.path.insert(0, HERE)
from paths import RESULTS                           # noqa: E402
OUT = os.path.join(RESULTS, 'eval_gate.json')
K_EDGES = 80


def run_arm(arm, X, cid):
    if arm == 'notears_si':
        return run_notears_si(X, l1=0.1)
    if arm == 'cagate_si_nogate':
        return run_cagate_si(X, cid=cid, l1=0.1, use_gate=False)['W']
    if arm == 'cagate_si_gate':
        return run_cagate_si(X, cid=cid, l1=0.1, use_gate=True)['W']
    raise ValueError(arm)


def main():
    cancers = sys.argv[1:] or ['BLCA', 'BRCA']
    d = 100
    res = json.load(open(OUT, encoding='utf-8')) if os.path.exists(OUT) else {}

    for cancer in cancers:
        X, genes = load_matrix(cancer, d)
        tag = '%s_d%d' % (cancer, d)
        if tag in res:
            print('skip', tag, flush=True)
            continue
        print('\n=== %s  n=%d d=%d ===' % (cancer, X.shape[0], d), flush=True)

        G_str = gold.load_string(genes, score_min=700)
        G_trr = gold.load_trrust(genes)
        print('gold: STRING %d pairs, TRRUST %d pairs' % (len(G_str), len(G_trr)), flush=True)

        cid = KMeans(n_clusters=5, random_state=0, n_init=10).fit_predict(X)

        rec = {'n': int(X.shape[0]), 'd': d, 'k': K_EDGES,
               'gold_string': len(G_str), 'gold_trrust': len(G_trr), 'arms': {}}

        for arm in ['notears_si', 'cagate_si_nogate', 'cagate_si_gate']:
            t = time.time()
            W = run_arm(arm, X, cid)
            S = gold.support(W, k=K_EDGES)
            n_str = gold.hits_undirected(S, G_str)
            n_trr = gold.hits_directed(S, G_trr)
            m, sd = gold.null_undirected(len(S), d, G_str, n_perm=300)
            rec['arms'][arm] = {
                'edges_at_0.3': int((np.abs(W - np.diag(np.diag(W))) > 0.3).sum()),
                'k': len(S), 'string_hits': n_str, 'string_null_mean': round(m, 2),
                'string_null_sd': round(sd, 2), 'string_z': round((n_str - m) / sd, 2),
                'trrust_hits': n_trr, 'secs': round(time.time() - t, 1),
            }
            print('  %-18s k=%-4d STRING %-4d (null %.1f+-%.1f, z=%+.1f)  TRRUST %d  (%.0fs)'
                  % (arm, len(S), n_str, m, sd, (n_str - m) / sd, n_trr, time.time() - t), flush=True)

        res[tag] = rec
        json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    print('\n=== SUMMARY (equal density k=%d) ===' % K_EDGES)
    for tag, r in res.items():
        print('%s   (STRING %d, TRRUST %d)' % (tag, r['gold_string'], r['gold_trrust']))
        for arm, a in r['arms'].items():
            print('   %-18s STRING %-4d z=%+6.2f  TRRUST %d'
                  % (arm, a['string_hits'], a['string_z'], a['trrust_hits']))


if __name__ == '__main__':
    main()
