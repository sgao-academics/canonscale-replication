# -*- coding: utf-8 -*-
"""One place where the directory layout is defined.

    data/        input matrices (not committed; see fetch_tcga.py)
    results/     result files quoted in the paper (committed)
    figures/     figure output (not committed)
"""
import os

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
RESULTS = os.path.join(ROOT, 'results')
DATA = os.environ.get('CAGATE_DATA') or os.path.join(ROOT, 'data')
VALIDATION = os.path.join(DATA, 'validation')
FIGURES = os.path.join(ROOT, 'figures')
PREVIEW = os.path.join(ROOT, '_preview')

for _d in (DATA, RESULTS, FIGURES):
    os.makedirs(_d, exist_ok=True)
