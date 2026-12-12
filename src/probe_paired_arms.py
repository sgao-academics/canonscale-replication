# -*- coding: utf-8 -*-
"""The four fits behind Tables S18 and S19, one cohort at a time.

Table S18 compares, at matched density (top-80 support) and on the same
standardised panel, three arms that differ only in the penalty and the gate:

    gate_off                    the gated solver with the gate switched off, l1 = 0.1
    gate_off_penalty_doubled    the same, at l1 = 0.2, the penalty the mean gate implies
    gate_on                     the gated solver with cluster labels supplied, l1 = 0.1

Table S19 reads the same three arms at k = 20, the length the main text uses,
and reports the paired differences at that length beside the k = 80 one.

Both tables need the edge count at |W| > 0.3 as well as the reference-pair
count, because the paper's claim about the gate is that it moves the fit in the
direction of the penalty: the edge count falls in every cohort while the
reference count moves by at most a few pairs.

    python src/probe_paired_arms.py                   all 24 cohorts, resumable
    python src/probe_paired_arms.py --cohorts BLCA    one cohort, for a check
    python src/probe_paired_arms.py --shard 0/4       a quarter of the work

Each cohort costs six fits (~10 min at d = 100 on one core).  Results are merged
into results/paired_arms.json after every cohort, so an interrupt loses at most
one cohort's work.

A re-run need not reproduce the committed file cell for cell.  The counts are
read at a hard cut (|W| > 0.3) and at a fixed support size (top 80), so a
coefficient that lands within the solver's tolerance of either boundary can
cross it between runs and move one edge, or one reference pair, by one.  BLCA
was re-fitted from the same matrix as a check: the three k = 20 counts and the
gate-off arm reproduced exactly, the gated arm returned one more reference pair
and the doubled-penalty arm one fewer edge.  The committed file is the run the
manuscript reports; the tables are quoted from it, not from a later re-fit.
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from paths import RESULTS                                   # noqa: E402
import gold                                                 # noqa: E402
from dataio import load_matrix                              # noqa: E402
from si import run_gated_si                                 # noqa: E402

D = 100
K_EDGES = 80
K_MAIN = 20
L1 = 0.1
L1_MATCHED = 0.2
N_CLUSTERS = 5
SEED = 0
OUT = os.path.join(RESULTS, 'paired_arms.json')

META = {
    '_what': 'Per-cohort fits behind Tables S18 and S19: the gated arm, the same '
             'solver with the gate off, the ungated fit at the doubled penalty, and '
             'the k = 20 readout of all three. d = 100, KMeans 5 clusters seed 0, '
             'STRING >= 700, degree-matched null with 300 permutations.',
    '_config': {'d': D, 'k_edges': K_EDGES, 'k_main': K_MAIN, 'l1': L1,
                'l1_matched': L1_MATCHED, 'n_clusters': N_CLUSTERS, 'seed': SEED,
                'string_score_min': 700, 'n_perm': 300},
}

COHORTS = ['BLCA', 'BRCA', 'CHOL', 'COAD', 'DLBC', 'GBM', 'HNSC', 'KICH', 'KIRC',
           'KIRP', 'LGG', 'LIHC', 'LUAD', 'LUSC', 'PAAD', 'PCPG', 'PRAD', 'READ',
           'SARC', 'SKCM', 'STAD', 'TGCT', 'THCA', 'UCS', 'UVM']


def _num(x):
    if x is None:
        return None
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def one_fit(X, G, cid, l1, use_gate):
    """One arm: solve on the canonical scale, read counts at both lengths."""
    t = time.time()
    r = run_gated_si(X, cid=cid, l1=l1, use_gate=use_gate)
    W = r['W'] - __import__('numpy').diag(__import__('numpy').diag(r['W']))
    out = {'edges_at_0.3': int((abs(W) > 0.3).sum()),
           'hits_k80': int(gold.hits_undirected(gold.support(W, k=K_EDGES), G)),
           'hits_k20': int(gold.hits_undirected(gold.support(W, k=K_MAIN), G)),
           'secs': round(time.time() - t, 1)}
    if use_gate and r.get('gates') is not None:
        g = __import__('numpy').asarray(r['gates'], dtype=float)
        out['gate_mean'] = _num(round(float(g.mean()), 5))
        out['gate_min'] = _num(round(float(g.min()), 5))
        out['gate_max'] = _num(round(float(g.max()), 5))
    return out


def one(cancer):
    import numpy as np
    from sklearn.cluster import KMeans

    X, genes = load_matrix(cancer, D)
    G = gold.load_string(genes, score_min=700)
    cid = KMeans(n_clusters=N_CLUSTERS, random_state=SEED, n_init=10).fit_predict(X)

    off = one_fit(X, G, cid, L1, False)
    dbl = one_fit(X, G, cid, L1_MATCHED, False)
    on = one_fit(X, G, cid, L1, True)
    rec = {
        'n': int(X.shape[0]),
        'gold_string': len(G),
        'gate_on': {k: on[k] for k in ('edges_at_0.3', 'hits_k80',
                                       'gate_mean', 'gate_min', 'gate_max')
                    if k in on},
        'gate_off': {'edges_at_0.3': off['edges_at_0.3'],
                     'hits_k80': off['hits_k80']},
        'gate_off_penalty_doubled': {'l1': L1_MATCHED,
                                     'edges_at_0.3': dbl['edges_at_0.3'],
                                     'hits_k80': dbl['hits_k80']},
        'k20': {'gate_off': off['hits_k20'],
                'gate_off_penalty_doubled': dbl['hits_k20'],
                'gate_on': on['hits_k20']},
    }
    print('%-6s n=%-4d edges %3d/%3d/%3d  pairs %3d/%3d/%3d  k20 %3d/%3d/%3d  '
          '(%.0fs)'
          % (cancer, rec['n'],
             rec['gate_on']['edges_at_0.3'], rec['gate_off_penalty_doubled']['edges_at_0.3'],
             rec['gate_off']['edges_at_0.3'],
             rec['gate_on']['hits_k80'], rec['gate_off_penalty_doubled']['hits_k80'],
             rec['gate_off']['hits_k80'],
             rec['k20']['gate_on'], rec['k20']['gate_off_penalty_doubled'],
             rec['k20']['gate_off'],
             off['secs'] + dbl['secs'] + on['secs']), flush=True)
    return rec


def merge(cancer, rec):
    data = dict(META)
    if os.path.exists(OUT):
        old = json.load(open(OUT, encoding='utf-8'))
        data.update(old)
        data.update(META)
    data.setdefault('cohorts', {})[cancer] = rec
    tmp = OUT + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(data, f, indent=1, sort_keys=True, allow_nan=False)
        f.write('\n')
    os.replace(tmp, OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohorts', default='', help='comma separated, default: all')
    ap.add_argument('--shard', default='', help='i/n, for parallel drivers')
    a = ap.parse_args()

    todo = [c.strip().upper() for c in a.cohorts.split(',') if c.strip()] or COHORTS
    if a.shard:
        i, n = (int(x) for x in a.shard.split('/'))
        todo = [c for k, c in enumerate(todo) if k % n == i]

    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(v, '1')

    have = set()
    if os.path.exists(OUT):
        have = set(json.load(open(OUT, encoding='utf-8')).get('cohorts') or {})

    for k, c in enumerate(todo, 1):
        if c in have and not a.cohorts:
            print('%-6s already present' % c, flush=True)
            continue
        try:
            merge(c, one(c))
        except FileNotFoundError:
            print('%-6s no expression matrix in data/' % c, flush=True)
        print('[%d/%d]' % (k, len(todo)), flush=True)
    print('done ->', OUT)


if __name__ == '__main__':
    main()
