# -*- coding: utf-8 -*-
"""How exact is the canonical-scale wrapper, numerically?

Proposition 2 says the standardised matrix is invariant to a global rescale. In
exact arithmetic it is. In floating point, (cX - c*mu)/(c*sd) differs from
(X - mu)/sd in the last bits, and L-BFGS-B estimates its gradient by finite
differences, so a machine-epsilon perturbation can move a coefficient that sits
near the threshold.

This measures the size of that perturbation directly: the largest relative
difference between the standardised matrices at c=1 and c in {2,5,10}, for every
cohort available. If it is at the 1e-15 level, then any support difference that
remains is optimiser noise, not a failure of the wrapper -- and that is a
statement the manuscript can make without overclaiming exactness.
"""
import json, glob, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from dataio import load_matrix          # noqa: E402

SCALES = [2.0, 5.0, 10.0]
sys.path.insert(0, HERE)
from paths import RESULTS                           # noqa: E402
OUT = os.path.join(RESULTS, 'probe_numeric_exact.json')


def std(X):
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def main():
    res = {}
    for cancer in sys.argv[1:] or ['CESC', 'BLCA', 'LUAD', 'BRCA']:
        X, _ = load_matrix(cancer, 100)
        Z0 = std(X)
        rec = {'n': int(X.shape[0])}
        for c in SCALES:
            Zc = std(X * c)
            rel = float(np.abs(Zc - Z0).max() / max(np.abs(Z0).max(), 1e-30))
            rec['c%g' % c] = '%.2e' % rel
            print('%-5s c=%-3g  max relative difference in the standardised matrix: %.2e'
                  % (cancer, c, rel), flush=True)
        res[cancer] = rec
        json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\nsaved', OUT)


if __name__ == '__main__':
    main()
