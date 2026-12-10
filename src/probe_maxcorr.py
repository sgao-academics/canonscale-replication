# -*- coding: utf-8 -*-
"""Largest absolute correlation in each d=100 panel, for all 33 cohorts.

The manuscript argues that W=0 cannot be optimal at lambda1=0.1 because the
subgradient condition requires every off-diagonal correlation to be at most
lambda1. The argument is only as good as the measured maximum, so this records
the largest |rho| per cohort and reports the smallest of those maxima.
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from dataio import load_matrix, DATA        # noqa: E402

sys.path.insert(0, HERE)
from paths import RESULTS                           # noqa: E402
OUT = os.path.join(RESULTS, 'probe_maxcorr.json')


def main():
    names = sorted(f[len('TCGA_'):-len('_HiSeqV2.tsv')] for f in os.listdir(DATA)
                   if f.startswith('TCGA_') and f.endswith('_HiSeqV2.tsv'))
    res = {}
    for c in names:
        X, _ = load_matrix(c, 100)
        C = np.corrcoef(X, rowvar=False)
        iu = np.triu_indices(C.shape[0], 1)
        res[c] = round(float(np.abs(C[iu]).max()), 4)
    vals = np.array(list(res.values()))
    print('cohorts %d   min of max|rho| = %.4f   median = %.4f   max = %.4f'
          % (len(res), vals.min(), np.median(vals), vals.max()))
    print('cohorts below 0.94:', [k for k, v in res.items() if v < 0.94])
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('saved', OUT)


if __name__ == '__main__':
    main()
