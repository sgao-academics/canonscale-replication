# -*- coding: utf-8 -*-
"""Full 33-cancer scale-equivariance sweep.

Question: is the scale sensitivity measured on BLCA a local accident or a
universal property of differentiable causal discovery on transcriptomic panels?

Design (identical matrix, pure unit change only):
    X0 = load_matrix(cancer, d=100)          # log1p -> top-d var -> z-score
    for c in {1, 2, 5, 10}:   X = c * X0     # multiplying every gene by c
        W = solver(X)
A scale-equivariant estimator must return the same support / same ranking.
Four arms:
    notears      official NOTEARS on the raw input
    notears_si   official NOTEARS inside the canonical-scale wrapper
    cagate       CAGate on the raw input
    cagate_si    CAGate inside the canonical-scale wrapper

Metrics per (cancer, arm), all taken against that arm's own c=1 run:
    n@0.3      number of edges at the fixed absolute threshold 0.3
    n@1e-6     the legacy "any non-zero coefficient" count (kept on purpose:
               this is the criterion that produced the retracted +delta table)
    jac@0.3    Jaccard of the 0.3 support
    jac_topk   threshold-free: Jaccard of the top-k |W| edges, k = n@0.3 at c=1
    rho        Spearman rank correlation of all d*(d-1) |W| entries

Checkpoint after every cancer so the sweep resumes after an interruption.
"""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dataio import load_matrix, DATA                        # noqa: E402
from solvers import run_notears, run_cagate                 # noqa: E402
from si import run_notears_si, run_cagate_si                # noqa: E402

sys.path.insert(0, HERE)
from paths import RESULTS                           # noqa: E402
OUT = os.path.join(RESULTS, 'scale_full.json')
SCALES = [1.0, 2.0, 5.0, 10.0]
FIXED = 0.3
D = 100


def cancers():
    names = []
    for f in sorted(os.listdir(DATA)):
        if f.startswith('TCGA_') and f.endswith('_HiSeqV2.tsv'):
            names.append(f[len('TCGA_'):-len('_HiSeqV2.tsv')])
    return names


def offdiag(A):
    m = ~np.eye(A.shape[0], dtype=bool)
    return A[m]


def spearman(a, b):
    """Rank correlation without pulling in scipy."""
    if a.size < 3:
        return 1.0
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den else 1.0


def topk_mask(A, k):
    S = np.zeros(A.shape, dtype=bool)
    if k <= 0:
        return S
    flat = A.ravel()
    idx = np.argpartition(flat, -k)[-k:]
    S.ravel()[idx] = True
    return S


def jac(a, b):
    u = (a | b).sum()
    return float((a & b).sum()) / float(u) if u else 1.0


def main():
    res = json.load(open(OUT, encoding='utf-8')) if os.path.exists(OUT) else {}
    todo = [c for c in cancers() if c not in res]
    print('cancers total=%d  done=%d  todo=%d' % (len(cancers()), len(res), len(todo)), flush=True)

    for ci, cancer in enumerate(todo, 1):
        t0 = time.time()
        try:
            X0, genes = load_matrix(cancer, D)
        except Exception as e:
            print('!! %s load failed: %s' % (cancer, e), flush=True)
            res[cancer] = {'error': str(e)}
            json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            continue

        rec = {'n': int(X0.shape[0]), 'd': D}
        arms = [
            ('notears', lambda X: run_notears(X, l1=0.1, max_iter=100)),
            ('notears_si', lambda X: run_notears_si(X, l1=0.1, max_iter=100)),
            ('cagate', lambda X: run_cagate(X, cid=None, l1=0.1)['W']),
            ('cagate_si', lambda X: run_cagate_si(X, cid=None, l1=0.1)['W']),
        ]
        base_A = {}
        for arm, fn in arms:
            r = {'n03': {}, 'n1e6': {}, 'jac03': {}, 'jac_topk': {}, 'rho': {}}
            for c in SCALES:
                ts = time.time()
                try:
                    W = np.abs(np.asarray(fn(X0 * c), dtype=float))
                    np.fill_diagonal(W, 0.0)
                except Exception as e:
                    r['n03']['%g' % c] = None
                    print('   !! %s %s c=%g: %s' % (cancer, arm, c, e), flush=True)
                    continue
                key = '%g' % c
                S = W > FIXED
                r['n03'][key] = int(S.sum())
                r['n1e6'][key] = int((W > 1e-6).sum())
                if c == 1.0:
                    base_A[arm] = W
                    r['jac03'][key] = 1.0
                    r['jac_topk'][key] = 1.0
                    r['rho'][key] = 1.0
                else:
                    B = base_A[arm]
                    r['jac03'][key] = round(jac(B > FIXED, S), 4)
                    k = int((B > FIXED).sum()) or 50
                    r['jac_topk'][key] = round(jac(topk_mask(B, k), topk_mask(W, k)), 4)
                    r['rho'][key] = round(spearman(offdiag(B), offdiag(W)), 4)
                print('   %-11s %-10s c=%-3g n@.3=%-5d n@1e-6=%-6d rho=%.3f (%.0fs)'
                      % (cancer, arm, c, r['n03'][key], r['n1e6'][key],
                         r['rho'][key], time.time() - ts), flush=True)
            rec[arm] = r
        rec['genes'] = genes
        res[cancer] = rec
        json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print('[%d/%d] %s done in %.0fs  (checkpoint saved)'
              % (ci, len(todo), cancer, time.time() - t0), flush=True)

    summarise(res)


def summarise(res):
    print('\n' + '=' * 78)
    print('SUMMARY  33-cancer scale sweep, d=%d, threshold %.1f' % (D, FIXED))
    print('=' * 78)
    for arm in ['notears', 'notears_si', 'cagate', 'cagate_si']:
        rows = [v[arm] for v in res.values() if isinstance(v, dict) and arm in v]
        if not rows:
            continue
        print('\n-- %s  (n=%d cancers) --' % (arm, len(rows)))
        for c in ['2', '5', '10']:
            j = [r['jac03'][c] for r in rows if r['jac03'].get(c) is not None]
            rho = [r['rho'][c] for r in rows if r['rho'].get(c) is not None]
            n1 = [r['n03']['1'] for r in rows if r['n03'].get('1') is not None]
            nc = [r['n03'][c] for r in rows if r['n03'].get(c) is not None]
            print('   c=%-3s Jaccard(0.3) median=%.3f  rho median=%.3f  '
                  'edges %.0f -> %.0f  (%.1fx)  frac(J<0.5)=%.2f'
                  % (c, float(np.median(j)), float(np.median(rho)),
                     float(np.median(n1)), float(np.median(nc)),
                     float(np.median(nc)) / max(float(np.median(n1)), 1),
                     float(np.mean([x < 0.5 for x in j]))))
    print('\nsaved', OUT)


if __name__ == '__main__':
    main()
