# -*- coding: utf-8 -*-
"""Single source of truth for loading a TCGA expression matrix.

Fixes two problems found in the legacy pipeline:
  1. `np.argsort(var)[-d:]` returns ascending order, so `Xf[:, :d]` silently
     took the LOWEST-variance d columns out of the top-max(d) set.
  2. log1p was applied by some scripts and not others.

Convention here: log1p -> drop non-finite -> top-d by variance (descending
column order) -> z-score each gene. Identical matrix for every arm.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA                                  # noqa: E402


def load_matrix(cancer, d, log1p=True, data_dir=DATA):
    """Return (X, genes) with X of shape (n_samples, d), genes ordered by variance desc."""
    path = os.path.join(data_dir, 'TCGA_%s_HiSeqV2.tsv' % cancer)
    df = pd.read_csv(path, sep='\t', index_col=0)
    genes = list(df.index)
    data = df.values.astype(np.float64)
    keep = np.isfinite(data).all(axis=1)
    genes = [g for g, k in zip(genes, keep) if k]
    data = data[keep]
    if log1p:
        data = np.log1p(np.clip(data, 0, None))
    order = np.argsort(data.var(axis=1))[::-1]          # descending: highest variance first
    top = order[:d]
    X = data[top, :].T
    X = (X - X.mean(0)) / np.clip(X.std(0), 1e-6, None)
    return X, [genes[i] for i in top]
