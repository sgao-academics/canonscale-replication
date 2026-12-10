# -*- coding: utf-8 -*-
"""Parallel driver for the 33-cancer scale sweep.

One NOTEARS solve at d=100 takes ~8 min and one CAGate solve ~2.5 min, so the
16 solves per cancer cost ~84 min; serial over 33 cancers is ~46 h. This driver
fans cancers out over N worker processes instead. Each worker writes its own
part file, so there is no shared-writer race and any subset can be resumed.

Windows notes (learned the hard way):
  * the `__main__` guard is mandatory -- spawn re-imports this module;
  * the launcher must use CREATE_NO_WINDOW, never DETACHED_PROCESS, or every
    pool child opens a visible console;
  * BLAS threads are pinned to 1 per worker, otherwise 8 workers each spawn
    16 threads and the box thrashes.
"""
import glob, json, os, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import RESULTS                               # noqa: E402

PARTS = os.path.join(RESULTS, 'scale_parts')     # scratch, not committed
OUT = os.path.join(RESULTS, 'scale_full.json')
N_WORKER = int(os.environ.get('SCALE_WORKERS', '8'))


def one_cancer(cancer):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    sys.path.insert(0, HERE)
    import numpy as np
    import run_scale_full as R
    from dataio import load_matrix
    from solvers import run_notears, run_cagate
    from si import run_notears_si, run_cagate_si

    t0 = time.time()
    part = os.path.join(PARTS, '%s.json' % cancer)
    if os.path.exists(part):
        return cancer, 0.0, 'skip'

    X0, genes = load_matrix(cancer, R.D)
    rec = {'n': int(X0.shape[0]), 'd': R.D}
    arms = [
        ('notears', lambda X: run_notears(X, l1=0.1, max_iter=100)),
        ('notears_si', lambda X: run_notears_si(X, l1=0.1, max_iter=100)),
        ('cagate', lambda X: run_cagate(X, cid=None, l1=0.1)['W']),
        ('cagate_si', lambda X: run_cagate_si(X, cid=None, l1=0.1)['W']),
    ]
    base = {}
    for arm, fn in arms:
        r = {'n03': {}, 'n1e6': {}, 'jac03': {}, 'jac_topk': {}, 'rho': {}}
        for c in R.SCALES:
            key = '%g' % c
            W = np.abs(np.asarray(fn(X0 * c), dtype=float))
            np.fill_diagonal(W, 0.0)
            r['n03'][key] = int((W > R.FIXED).sum())
            r['n1e6'][key] = int((W > 1e-6).sum())
            if c == 1.0:
                base[arm] = W
                r['jac03'][key] = 1.0
                r['jac_topk'][key] = 1.0
                r['rho'][key] = 1.0
            else:
                B = base[arm]
                r['jac03'][key] = round(R.jac(B > R.FIXED, W > R.FIXED), 4)
                k = int((B > R.FIXED).sum()) or 50
                r['jac_topk'][key] = round(R.jac(R.topk_mask(B, k), R.topk_mask(W, k)), 4)
                r['rho'][key] = round(R.spearman(R.offdiag(B), R.offdiag(W)), 4)
        rec[arm] = r
    rec['genes'] = genes
    json.dump(rec, open(part, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return cancer, time.time() - t0, 'ok'


def merge():
    res = {}
    for p in sorted(glob.glob(os.path.join(PARTS, '*.json'))):
        name = os.path.splitext(os.path.basename(p))[0]
        try:
            res[name] = json.load(open(p, encoding='utf-8'))
        except Exception:
            pass
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return res


def main():
    os.makedirs(PARTS, exist_ok=True)
    sys.path.insert(0, HERE)
    import run_scale_full as R
    todo = [c for c in R.cancers()
            if not os.path.exists(os.path.join(PARTS, '%s.json' % c))]
    print('workers=%d  todo=%d / 33' % (N_WORKER, len(todo)), flush=True)

    if todo:
        with Pool(N_WORKER) as pool:
            for cancer, secs, status in pool.imap_unordered(one_cancer, todo):
                done = len(glob.glob(os.path.join(PARTS, '*.json')))
                print('[%2d/33] %-6s %-5s %.0fs' % (done, cancer, status, secs), flush=True)
                merge()
    res = merge()
    print('\nmerged %d cancers -> %s' % (len(res), OUT), flush=True)
    R.summarise(res)


if __name__ == '__main__':
    main()
