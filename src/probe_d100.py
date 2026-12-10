# -*- coding: utf-8 -*-
"""Edge counts per threshold at d=100, both arms on one shared penalty.

Both arms are solved on the identical matrix at lambda1 = 0.1, so the counts
are comparable at every threshold in solvers.THRs rather than only at the one
the solver happened to report. These are the numbers behind Table 2: at the
scale the data are recorded in, the two arms do not differ, which is part of
why the 1e-6 counting rule was withdrawn.
"""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dataio import load_matrix                              # noqa: E402
from solvers import run_notears, run_cagate, edge_counts     # noqa: E402

sys.path.insert(0, HERE)
from paths import RESULTS                           # noqa: E402
OUT = os.path.join(RESULTS, 'probe_d100.json')


def main():
    res = json.load(open(OUT, encoding='utf-8')) if os.path.exists(OUT) else {}
    for cancer in ['BLCA', 'LUAD', 'BRCA']:
        key = '%s_d100' % cancer
        if key in res:
            print('skip', key, flush=True)
            continue
        X, genes = load_matrix(cancer, 100)
        print('%s d=100 n=%d' % (cancer, X.shape[0]), flush=True)

        t = time.time()
        Wn = run_notears(X, l1=0.1, max_iter=100)
        cn = edge_counts(Wn)
        print('  NOTEARS', cn, '(%.0fs)' % (time.time() - t), flush=True)

        t = time.time()
        rc = run_cagate(X, cid=None, l1=0.1)
        cc = edge_counts(rc['W'])
        print('  CAGate ', cc, 'h=%.1e gate=%.3f (%.0fs)'
              % (rc['h'], rc['gate_mean'], time.time() - t), flush=True)

        res[key] = {'n': int(X.shape[0]), 'notears': cn, 'cagate': cc,
                    'delta_1e-6': cc['1e-06'] - cn['1e-06'],
                    'delta_0.3': cc['0.3'] - cn['0.3'],
                    'h': rc['h'], 'gate_mean': rc['gate_mean']}
        json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    print('\nsaved', OUT)


if __name__ == '__main__':
    main()
