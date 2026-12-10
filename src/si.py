# -*- coding: utf-8 -*-
"""Scale-invariant wrappers.

The problem (measured in probe_scale.py): the NOTEARS objective is

    F(W) = 0.5/n * ||X - XW||_F^2 + l1*||W||_1 + acyclicity

If the data matrix is rescaled X -> c*X, the residual term scales by c^2 while
the l1 term does not, so the *effective* penalty becomes l1/c^2. Rescaling the
input therefore changes which edges survive -- the estimator is not scale
invariant. That is exactly the criticism of Kaiser & Sipos (2021), and the one
assumption violation Yi et al. (2025) found DCD fails on.

The fix is to solve in a canonical scale and map the solution back:

    Xs[:,j] = (X[:,j] - mu_j) / sd_j
    solve on Xs -> Ws
    W[i,j] = Ws[i,j] * sd_j / sd_i        (map coefficients back to raw units)

Under a global rescaling sd_j -> c*sd_j the ratio sd_j/sd_i is unchanged, so W
is unchanged: scale invariance holds by construction. Under a *column-specific*
rescale the map still returns the correct coefficients, which is what makes
cross-cancer comparison meaningful (different genes on different scales).
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solvers import run_notears, run_cagate          # noqa: E402


def _stats(X):
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


def _unscale(Ws, sd):
    """W_raw[i,j] = Ws[i,j] * sd_j / sd_i  (coefficients of the raw-variable model)."""
    return Ws * sd[None, :] / sd[:, None]


def run_notears_si(X, l1=0.1, max_iter=100, **kw):
    mu, sd = _stats(X)
    Xs = (X - mu) / sd
    Ws = run_notears(Xs, l1=l1, max_iter=max_iter, **kw)
    return _unscale(Ws, sd)


def run_cagate_si(X, cid=None, l1=0.1, **kw):
    mu, sd = _stats(X)
    Xs = (X - mu) / sd
    r = run_cagate(Xs, cid=cid, l1=l1, **kw)
    out = dict(r)
    out['W'] = _unscale(np.asarray(r['W'], dtype=float), sd)
    out['W_std'] = np.asarray(r['W'], dtype=float)
    return out
