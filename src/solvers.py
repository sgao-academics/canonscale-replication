# -*- coding: utf-8 -*-
"""Uniform wrappers around the OFFICIAL implementations + gated.

Every solver returns  W (float64 [d,d])  using the SAME residual convention
R = X - X W  (NOTEARS convention), so edge counts and orientations are
comparable.  Nothing here re-implements a baseline.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)          # gated.py, notears_linear.py live here
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

THRS = [1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3]


def edge_counts(W, thrs=THRS):
    A = np.abs(np.asarray(W, dtype=float)).copy()
    np.fill_diagonal(A, 0.0)
    return {('%g' % t): int((A > t).sum()) for t in thrs}


# ── NOTEARS: upstream xunzheng/notears, byte-identical copy ─────────────────
def run_notears(X, l1=0.1, max_iter=100, w_threshold=0.0):
    """Official NOTEARS. w_threshold=0 -> return raw W, we threshold later."""
    sys.path.insert(0, HERE)
    from notears_linear import notears_linear
    W = notears_linear(X, lambda1=l1, loss_type='l2', max_iter=max_iter,
                       h_tol=1e-8, rho_max=1e16, w_threshold=w_threshold)
    return np.asarray(W, dtype=float)


# ── gated: paper's own solver (L-BFGS-B + augmented Lagrangian + gate) ─────
def run_gated(X, cid=None, l1=0.1, gate_alpha=0.5, normalize=False, use_gate=True):
    sys.path.insert(0, HERE)
    from gated import solve_gated_lbfgsb
    r = solve_gated_lbfgsb(X, cid=cid, use_gate=use_gate, l1=l1,
                            gate_alpha=gate_alpha, w_threshold=0.0)
    W = np.asarray(r['W'], dtype=float)
    g = np.asarray(r['gates'], dtype=float)
    return {'W': W, 'h': float(r['h']), 'gates': g,
            'gate_mean': float(g.mean()), 'gate_sum_over_n': float(g.sum() / len(g))}

