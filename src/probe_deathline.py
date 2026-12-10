# -*- coding: utf-8 -*-
"""Is the "death line" mathematically possible?

NOTEARS objective at W=0 on z-scored data:
    L(W) = 0.5/n * ||X - XW||^2 + lambda1 * ||W||_1
    grad_smooth(0) = -(1/n) X^T X   =  -corr(X)      (columns have unit variance)
So the L1 subproblem at W=0 has an EXACT zero solution for entry (i,j)
if and only if   |corr_ij| <= lambda1.

=> If any off-diagonal |corr_ij| > lambda1, W=0 CANNOT be the optimum, and
   NOTEARS must return at least one edge.  "Edges collapse to zero" is then
   either (a) a solver non-convergence artifact, or (b) a lambda1 > max|corr|.

This script measures, for every cancer at several d:
    max |corr|, #(|corr| > 0.1)  [the hard floor for lambda1=0.1]
and reports the threshold lambda1 below which NOTEARS is forced to be non-empty.
"""
import os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import DATA, RESULTS                          # noqa: E402
CANCERS = ['ACC', 'BLCA', 'BRCA', 'CHOL', 'COAD', 'GBM', 'KIRC', 'LIHC',
           'LUAD', 'LUSC', 'OV', 'PRAD', 'SKCM', 'THCA', 'UCEC']
DS = [100, 150, 200, 300]


def load(cancer, d):
    df = pd.read_csv(os.path.join(DATA, 'TCGA_%s_HiSeqV2.tsv' % cancer), sep='\t', index_col=0)
    data = df.values.astype(np.float64)
    keep = np.isfinite(data).all(axis=1)
    data = data[keep]
    top = np.argsort(data.var(axis=1))[-d:]
    X = data[top, :].T
    X = (X - X.mean(0)) / np.clip(X.std(0), 1e-6, None)
    return X


def main():
    rows = []
    print('%-6s %4s %5s %8s %8s %8s' % ('cancer', 'n', 'd', 'max|r|', '#|r|>0.1', '#|r|>0.3'))
    for cn in CANCERS:
        p = os.path.join(DATA, 'TCGA_%s_HiSeqV2.tsv' % cn)
        if not os.path.exists(p):
            continue
        for d in DS:
            X = load(cn, d)
            n = X.shape[0]
            if n < 20 or X.shape[1] < d:
                continue
            C = np.corrcoef(X, rowvar=False)
            np.fill_diagonal(C, 0.0)
            A = np.abs(C)
            r = {'cancer': cn, 'n': int(n), 'd': d,
                 'max_abs_corr': float(A.max()),
                 'n_gt_010': int((A > 0.10).sum()),
                 'n_gt_030': int((A > 0.30).sum())}
            rows.append(r)
            print('%-6s %4d %5d %8.3f %8d %8d' % (cn, n, d, r['max_abs_corr'],
                                                  r['n_gt_010'], r['n_gt_030']))

    json.dump(rows, open(os.path.join(RESULTS, 'probe_deathline.json'),
                  'w', encoding='utf-8'), indent=1)

    print('\n--- verdict ---')
    for d in DS:
        sub = [r for r in rows if r['d'] == d]
        if not sub:
            continue
        mn = min(sub, key=lambda r: r['n_gt_010'])
        print('d=%3d : min over cancers of #|corr|>0.1 = %d (%s, n=%d), max|corr| >= %.3f'
              % (d, mn['n_gt_010'], mn['cancer'], mn['n'],
                 min(r['max_abs_corr'] for r in sub)))


if __name__ == '__main__':
    main()
