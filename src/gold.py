# -*- coding: utf-8 -*-
"""Gold-standard edge sets + a degree-matched null model.

Verified file formats (peeked, not assumed):
  trrust_human.tsv      no header, 4 cols: TF \t Target \t Regulation \t PMID
                        Regulation in {Activation, Repression, Unknown}
  string_info.txt.gz    header '#string_protein_id \t preferred_name \t size \t annotation'
                        col0 is the ENSP id, col1 the gene symbol
  string_ppi_full.txt.gz  STRING links file, cols: protein1 protein2 ... score

Note the two traps recorded earlier: STRING's *aliases* file maps to UCSC
transcript ids (useless here), and the PPI file speaks ENSP, never symbols.
So we always route ENSP -> symbol through string_info.
"""
import gzip, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import VALIDATION as VDIR                  # noqa: E402


def load_trrust(genes):
    """Directed TF -> target edges restricted to `genes`. Returns (pairs, n_total)."""
    idx = {g: i for i, g in enumerate(genes)}
    pairs = set()
    p = os.path.join(VDIR, 'trrust_human.tsv')
    with open(p, encoding='utf-8', errors='ignore') as f:
        for line in f:
            c = line.rstrip('\n').split('\t')
            if len(c) < 2:
                continue
            a, b = c[0], c[1]
            if a in idx and b in idx:
                pairs.add((idx[a], idx[b]))
    return pairs


def load_string(genes, score_min=700):
    """Undirected STRING edges restricted to `genes`, as a set of frozensets."""
    p = os.path.join(VDIR, 'string_ppi_full.txt.gz')
    # step 1: ENSP -> symbol
    ensp2sym = {}
    with gzip.open(os.path.join(VDIR, 'string_info.txt.gz'), 'rt',
                   encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('#'):
                continue
            c = line.rstrip('\n').split('\t')
            if len(c) >= 2:
                ensp2sym[c[0]] = c[1]
    # step 2: walk the links file
    #   🔴 verified by peeking: whitespace-separated, WITH a header line, and the
    #   combined score is the LAST column (not the 3rd) -- the middle 15 columns
    #   are per-channel subscores.
    idx = {g: i for i, g in enumerate(genes)}
    keep_ensp = {e for e, s in ensp2sym.items() if s in idx}
    pairs = set()
    with gzip.open(p, 'rt', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('protein1'):
                continue
            c = line.split()
            if len(c) < 3:
                continue
            a, b = c[0], c[1]
            if a not in keep_ensp or b not in keep_ensp:
                continue
            try:
                sc = float(c[-1])
            except ValueError:
                continue
            if sc < score_min:
                continue
            ia, ib = idx[ensp2sym[a]], idx[ensp2sym[b]]
            if ia != ib:
                pairs.add((min(ia, ib), max(ia, ib)))
    return pairs


def support(W, k=None, thr=0.0):
    """Directed support as a set of (i,j). If k is given, keep the top-k by |W|."""
    A = np.abs(np.asarray(W, dtype=float)).copy()
    np.fill_diagonal(A, 0.0)
    if k is None:
        ii, jj = np.where(A > thr)
        return set(zip(ii.tolist(), jj.tolist()))
    flat = A.ravel()
    order = np.argsort(flat)[::-1][:k]
    d = A.shape[0]
    return set((int(o // d), int(o % d)) for o in order if flat[o] > 0)


def hits_directed(S, G):
    return len(S & G)


def hits_undirected(S, G):
    """G is a set of frozenset/tuple sorted pairs; S is directed."""
    return sum(1 for (i, j) in S if (min(i, j), max(i, j)) in G)


def null_directed(k, d, G, n_perm=500, seed=0):
    """Random k edges among all d(d-1) ordered pairs; returns (mean, sd)."""
    rng = np.random.RandomState(seed)
    n_pos = d * (d - 1)
    vals = []
    Gs = G
    for _ in range(n_perm):
        idx = rng.choice(n_pos, size=min(k, n_pos), replace=False)
        ii = idx // (d - 1)
        jj = idx % (d - 1)
        jj = np.where(jj >= ii, jj + 1, jj)        # skip the diagonal
        S = set(zip(ii.tolist(), jj.tolist()))
        vals.append(len(S & Gs))
    return float(np.mean(vals)), float(np.std(vals) + 1e-9)


_PAIRS = {}


def _pairs_upper(d):
    """All upper-triangle pairs for dimension d, cached."""
    if d not in _PAIRS:
        _PAIRS[d] = [(i, j) for i in range(d) for j in range(i + 1, d)]
    return _PAIRS[d]


def null_undirected(k, d, G, n_perm=500, seed=0):
    """Random k undirected pairs, drawn from the actual pair list.

    (The earlier closed-form triangular-index inversion produced NaN for large
    indices; enumerating the pairs is O(d^2) once and removes the arithmetic.)
    """
    rng = np.random.RandomState(seed)
    pairs = _pairs_upper(d)
    n_pos = len(pairs)
    vals = []
    for _ in range(n_perm):
        idx = rng.choice(n_pos, size=min(k, n_pos), replace=False)
        vals.append(sum(1 for p in idx if pairs[p] in G))
    return float(np.mean(vals)), float(np.std(vals) + 1e-9)
