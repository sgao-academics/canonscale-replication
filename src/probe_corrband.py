# -*- coding: utf-8 -*-
"""Does the bivariate prediction account for the observed edge explosion?

For a two-variable problem the lasso solution is
    w(c) = sign(rho) * (|rho| - lambda/c^2)_+
so rescaling by c turns every pair with |rho| in (lambda/c^2, lambda) from zero
into non-zero. If that mechanism really drives the NOTEARS drift, then the
number of pairs inside that band should be commensurate with the number of new
edges at c=10.

Reports, per cohort and d, the pair counts in several |rho| bands next to the
measured edge counts at c=1 and c=10.
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from dataio import load_matrix                                    # noqa: E402

L1 = 0.1
SCALES = [2.0, 5.0, 10.0]
sys.path.insert(0, HERE)
from paths import RESULTS                           # noqa: E402
OUT = os.path.join(RESULTS, 'probe_corrband.json')


def main():
    res = {}
    for cancer in ['BLCA', 'LUAD', 'BRCA']:
        for d in (100, 200):
            X, genes = load_matrix(cancer, d)
            C = np.corrcoef(X, rowvar=False)
            iu = np.triu_indices(d, 1)
            a = np.abs(C[iu])
            rec = {'n': int(X.shape[0]), 'd': d, 'n_pairs': int(a.size),
                   'rho_max': round(float(a.max()), 4),
                   'rho_median': round(float(np.median(a)), 4)}
            for c in SCALES:
                lo = L1 / (c * c)
                rec['band_%g' % c] = int(((a > lo) & (a < L1)).sum())
            rec['n_gt_l1'] = int((a >= L1).sum())
            rec['n_gt_03'] = int((a >= 0.3).sum())
            res['%s_d%d' % (cancer, d)] = rec
            print('%-5s d=%-4d pairs=%-6d |rho| in (0.1/c^2,0.1): '
                  'c=2 %-5d c=5 %-5d c=10 %-5d   |rho|>=0.1 %-5d  |rho|>=0.3 %-5d'
                  % (cancer, d, a.size, rec['band_2'], rec['band_5'], rec['band_10'],
                     rec['n_gt_l1'], rec['n_gt_03']), flush=True)
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\nsaved', OUT)


if __name__ == '__main__':
    main()
