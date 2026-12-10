# -*- coding: utf-8 -*-
"""STAGE 1 — Does the NOTEARS "death line" survive an official re-run?

For each (cancer, d): run OFFICIAL NOTEARS and CAGate on the identical matrix,
save W (npz) + edge counts at 8 thresholds + acyclicity residual h.

This decides whether the paper's core motivating phenomenon is real.
Run:  python run_stage1.py [--cancers BRCA LUAD ...] [--ds 150 200 300]
"""
import os, sys, json, time, argparse
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from solvers import run_notears, run_cagate, edge_counts

sys.path.insert(0, HERE)
from paths import DATA, RESULTS                          # noqa: E402

CKPT = os.path.join(RESULTS, 'stage1_ckpt.json')
WDIR = os.path.join(RESULTS, 'W')                # scratch, not committed
LOG = os.path.join(RESULTS, 'stage1.log')
os.makedirs(WDIR, exist_ok=True)


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(s + '\n')


def load(cancer, d):
    p = os.path.join(DATA, 'TCGA_%s_HiSeqV2.tsv' % cancer)
    df = pd.read_csv(p, sep='\t', index_col=0)
    genes = list(df.index)
    data = df.values.astype(np.float64)
    keep = np.isfinite(data).all(axis=1)
    genes = [g for g, k in zip(genes, keep) if k]
    data = data[keep]
    top = np.argsort(data.var(axis=1))[-d:]
    X = data[top, :].T
    X = (X - X.mean(0)) / np.clip(X.std(0), 1e-6, None)
    return X, [genes[i] for i in top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cancers', nargs='*', default=['BLCA', 'LUAD', 'BRCA'])
    ap.add_argument('--ds', nargs='*', type=int, default=[150, 200, 300])
    a = ap.parse_args()
    ck = json.load(open(CKPT, encoding='utf-8')) if os.path.exists(CKPT) else {}
    log('\n=== STAGE1 %s ===' % time.strftime('%Y-%m-%d %H:%M'))

    for cn in a.cancers:
        Xf, genes = None, None
        for d in a.ds:
            key = '%s_d%d' % (cn, d)
            if key in ck:
                continue
            if Xf is None:
                Xf, genes = load(cn, max(a.ds))
            X = Xf[:, :d]
            # keep the SAME top-d genes for every arm
            sub = genes[:max(a.ds)][:d]
            rec = {'cancer': cn, 'd': d, 'n': int(X.shape[0]), 'genes': sub}
            cid = KMeans(n_clusters=min(5, X.shape[0]), random_state=0,
                         n_init=10).fit_predict(X)
            t = time.time()
            Wn = run_notears(X, l1=0.1, max_iter=100)
            rec['notears'] = {'counts': edge_counts(Wn), 'secs': round(time.time() - t, 1)}
            log('  %-5s d=%-3d n=%-4d NOTEARS %s (%.0fs)'
                % (cn, d, X.shape[0], rec['notears']['counts'], time.time() - t))
            np.savez_compressed(os.path.join(WDIR, key + '_notears.npz'), W=Wn.astype(np.float32))
            t = time.time()
            rc = run_cagate(X, cid=cid, l1=0.1)
            rec['cagate'] = {'counts': edge_counts(rc['W']), 'h': rc['h'],
                             'gate_mean': rc['gate_mean'], 'secs': round(time.time() - t, 1)}
            log('  %-5s d=%-3d n=%-4d CAGate  %s h=%.1e gate=%.3f (%.0fs)'
                % (cn, d, X.shape[0], rec['cagate']['counts'], rc['h'],
                   rc['gate_mean'], time.time() - t))
            np.savez_compressed(os.path.join(WDIR, key + '_cagate.npz'), W=rc['W'].astype(np.float32))
            ck[key] = rec
            json.dump(ck, open(CKPT, 'w', encoding='utf-8'), indent=1)
    log('STAGE1 DONE')


if __name__ == '__main__':
    main()
