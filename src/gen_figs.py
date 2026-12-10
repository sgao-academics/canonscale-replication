# -*- coding: utf-8 -*-
"""Figures 1 and 2 for the Bioinformatics revision, drawn in the house style.

    python gen_figs.py fig1     -> figures/fig1_mechanism.pdf
    python gen_figs.py fig2     -> figures/fig2_pancancer.pdf

Every number comes from a result file; nothing is copied out of the manuscript.
Runs with `--dry` write PNG previews to _preview/ instead of the submission
folder, so a layout can be inspected without touching the deliverable.
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import FIGURES, PREVIEW                     # noqa: E402
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from figstyle import MM, INK, GREY, GRID, card, dots, haloed_text, panel_letters, tidy
from palette import PAL

OUTDIR = FIGURES
PREVDIR = PREVIEW
DRY = '--dry' in sys.argv

W_FULL = 174.0 * MM          # double-column canvas

ARMS = [
    ('notears',    'NOTEARS, as published',      PAL['orchid'], 'o', '-'),
    ('notears_si', 'NOTEARS, canonical scale',   PAL['mist'],   'o', '-'),
    ('cagate',     'CAGate, as published',       PAL['moss'],   's', '-'),
    ('cagate_si',  'CAGate, canonical scale',    PAL['indigo'], 's', '--'),
]
SCALES = ['1', '2', '5', '10']
XSC = np.array([1.0, 2.0, 5.0, 10.0])


def jload(name):
    p = os.path.join(HERE, name)
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def save(fig, stem):
    d = PREVDIR if DRY else OUTDIR
    os.makedirs(d, exist_ok=True)
    if DRY:
        fig.savefig(os.path.join(d, stem + '.png'), dpi=220, bbox_inches='tight',
                    facecolor='white')
        print('preview ->', os.path.join(d, stem + '.png'))
    else:
        fig.savefig(os.path.join(d, stem + '.pdf'), bbox_inches='tight',
                    facecolor='white')
        print('figure  ->', os.path.join(d, stem + '.pdf'))
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
def fig1():
    res = jload('scale_full.json') or {}
    blca = res.get('BLCA')
    if not blca:
        raise SystemExit('BLCA not in scale_full.json yet')

    d100 = (jload('probe_d100.json') or {}).get('BLCA_d100')
    stage = jload('stage1_ckpt.json') or {}

    fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 4.55))
    fig.subplots_adjust(wspace=0.30, hspace=0.52)

    # (a) edge count vs c -----------------------------------------------------
    ax = axes[0, 0]
    for arm, lab, col, mk, ls in ARMS:
        y = [blca[arm]['n03'][s] for s in SCALES]
        ax.plot(XSC, y, marker=mk, ms=4.2, lw=1.3, color=col, ls=ls,
                mfc=col, mec='white', mew=0.7, label=lab, zorder=3)
    ax.set_xscale('log')
    ax.set_xticks(XSC)
    ax.set_xticklabels(SCALES)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('rescaling factor $c$')
    ax.set_ylabel('edges  ($|W|>0.3$)')
    ax.set_ylim(0, max(blca['notears']['n03']['10'], blca['cagate']['n03']['10']) * 1.18)
    ax.set_title('BLCA, $d=100$', fontsize=8, color=INK, pad=4)
    tidy(ax, grid='y')
    ax.annotate('%d$\\to$%d' % (blca['notears']['n03']['1'], blca['notears']['n03']['10']),
                xy=(10, blca['notears']['n03']['10']), xytext=(-4, 3),
                textcoords='offset points', fontsize=7.5, color=PAL['orchid'], ha='right')
    ax.legend(frameon=False, loc='upper left', handlelength=1.6, borderpad=0.2)

    # (b) Jaccard vs c -------------------------------------------------------
    ax = axes[0, 1]
    for arm, lab, col, mk, ls in ARMS:
        y = [blca[arm]['jac03'][s] for s in SCALES]
        ax.plot(XSC, y, marker=mk, ms=4.2, lw=1.3, color=col, ls=ls,
                mfc=col, mec='white', mew=0.7, label=lab, zorder=3)
    ax.axhline(1.0, color=GREY, lw=0.7, ls=':', zorder=1)
    ax.set_xscale('log')
    ax.set_xticks(XSC)
    ax.set_xticklabels(SCALES)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 1.08)
    ax.set_xlabel('rescaling factor $c$')
    ax.set_ylabel('Jaccard overlap with $c=1$')
    tidy(ax, grid='y')
    ax.legend(frameon=True, facecolor='white', edgecolor='none', framealpha=0.92,
              loc='center right', bbox_to_anchor=(1.0, 0.60), fontsize=6.4,
              handlelength=1.5, borderpad=0.25, labelspacing=0.22)

    # (c) correlation band ---------------------------------------------------
    ax = axes[1, 0]
    from dataio import load_matrix
    X, _ = load_matrix('BLCA', 100)
    C = np.corrcoef(X, rowvar=False)
    a = np.abs(C[np.triu_indices(100, 1)])
    ax.hist(a, bins=70, range=(0, 1), color=PAL['lilac'], edgecolor='white', lw=0.3,
            zorder=2)
    lo, hi = 0.1 / 100.0, 0.1
    ax.axvspan(lo, hi, color=PAL['orchid'], alpha=0.22, lw=0, zorder=1)
    ax.axvline(hi, color=PAL['indigo'], lw=1.0, zorder=4)
    ax.axvline(lo, color=PAL['indigo'], lw=1.0, ls='--', zorder=4)
    n_band = int(((a > lo) & (a < hi)).sum())
    ymax = float(np.histogram(a, bins=70, range=(0, 1))[0].max())
    ax.annotate('$\\lambda_1/c^2<|\\rho|<\\lambda_1$\n%d pairs decided by unit' % n_band,
                xy=(0.05, 120), xytext=(0.34, 0.80 * ymax), textcoords='data',
                fontsize=7.2, color=PAL['indigo'], ha='left', va='top',
                arrowprops=dict(arrowstyle='-', lw=0.7, color=PAL['indigo'],
                                shrinkA=3, shrinkB=2))
    ax.set_xlabel('$|\\rho|$ between gene pairs')
    ax.set_ylabel('pairs')
    ax.set_xlim(0, 1)
    tidy(ax, grid='y')

    # (d) edge count vs dimension -------------------------------------------
    ax = axes[1, 1]
    ds = [100, 150, 200, 300]
    series = []
    for d in ds:
        if d == 100:
            r = {'0.3': d100['notears']['0.3'], '1e-6': d100['notears']['1e-06'],
                 'c0.3': d100['cagate']['0.3'], 'c1e-6': d100['cagate']['1e-06']}
        else:
            k = stage.get('BLCA_d%d' % d)
            if not k:
                raise SystemExit('BLCA_d%d missing from stage1_ckpt.json' % d)
            r = {'0.3': k['notears']['counts']['0.3'],
                 '1e-6': k['notears']['counts']['1e-06'],
                 'c0.3': k['cagate']['counts']['0.3'],
                 'c1e-6': k['cagate']['counts']['1e-06']}
        series.append(r)
    ax.plot(ds, [r['1e-6'] for r in series], marker='o', ms=4.2, lw=1.3,
            color=PAL['lilac'], mfc='white', mec=PAL['lilac'], mew=1.1,
            ls='--', label='NOTEARS, $10^{-6}$', zorder=3)
    ax.plot(ds, [r['c1e-6'] for r in series], marker='s', ms=4.0, lw=1.3,
            color=PAL['lilac'], mfc=PAL['lilac'], mec='white', mew=0.7,
            ls='--', label='CAGate, $10^{-6}$', zorder=3)
    ax.plot(ds, [r['0.3'] for r in series], marker='o', ms=4.2, lw=1.5,
            color=PAL['orchid'], mfc=PAL['orchid'], mec='white', mew=0.7,
            label='NOTEARS, $0.3$', zorder=4)
    ax.plot(ds, [r['c0.3'] for r in series], marker='s', ms=4.0, lw=1.3,
            color=PAL['moss'], mfc=PAL['moss'], mec='white', mew=0.7,
            label='CAGate, $0.3$', zorder=4)
    ax.set_yscale('log')
    ax.set_xticks(ds)
    ax.set_xlabel('panel dimension $d$')
    ax.set_ylabel('edges (log scale)')
    tidy(ax, grid='y')
    ax.legend(frameon=False, loc='center right', bbox_to_anchor=(1.0, 0.45),
              handlelength=1.5, borderpad=0.2, labelspacing=0.25, fontsize=7)

    panel_letters(fig, [(axes[0, 0], 'a'), (axes[0, 1], 'b'),
                        (axes[1, 0], 'c'), (axes[1, 1], 'd')])
    save(fig, 'fig1_mechanism')


# ─────────────────────────────────────────────────────────────────────────────
def fig2():
    res = jload('scale_full.json') or {}
    good = {k: v for k, v in res.items() if isinstance(v, dict) and 'notears' in v}
    if len(good) < 33:
        raise SystemExit('only %d/33 cohorts present' % len(good))

    names = sorted(good, key=lambda k: good[k]['notears']['jac03']['10'])
    fig, axes = plt.subplots(1, 3, figsize=(W_FULL, 2.55),
                             gridspec_kw={'width_ratios': [1.55, 0.85, 0.95]})
    fig.subplots_adjust(wspace=0.34)

    # (a) paired dots --------------------------------------------------------
    ax = axes[0]
    x = np.arange(len(names))
    bare = [good[k]['notears']['jac03']['10'] for k in names]
    fix = [good[k]['notears_si']['jac03']['10'] for k in names]
    for xi, b, f in zip(x, bare, fix):
        ax.plot([xi, xi], [b, f], color=GREY, lw=0.6, zorder=2)
    ax.scatter(x, bare, s=11, c=PAL['orchid'], edgecolors='white', linewidths=0.4,
               zorder=4, label='as published')
    ax.scatter(x, fix, s=11, c=PAL['mist'], edgecolors='white', linewidths=0.4,
               zorder=4, label='canonical scale')
    ax.axhline(1.0, color=GREY, lw=0.7, ls=':', zorder=1)
    ax.set_ylim(-0.03, 1.09)
    ax.set_xlim(-1, len(names))
    ax.set_xlabel('TCGA cohort (ordered by published-arm overlap)')
    ax.set_ylabel('Jaccard at $c=10$')
    tidy(ax, grid='y')
    ax.legend(frameon=False, loc='center left', bbox_to_anchor=(0.26, 0.66),
              handletextpad=0.3, borderpad=0.2, fontsize=7)

    # (b) rank correlation distributions ------------------------------------
    ax = axes[1]
    vals = [[good[k][arm]['rho']['10'] for k in names] for arm, *_ in ARMS]
    pos = np.arange(len(ARMS))
    bp = ax.boxplot(vals, positions=pos, widths=0.52, patch_artist=True,
                    showfliers=False, medianprops=dict(color='white', lw=1.1),
                    whiskerprops=dict(color=GREY, lw=0.7),
                    capprops=dict(color=GREY, lw=0.7),
                    boxprops=dict(lw=0))
    for patch, (arm, lab, col, mk, ls) in zip(bp['boxes'], ARMS):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    for i, v in enumerate(vals):
        jit = (np.random.RandomState(0).rand(len(v)) - 0.5) * 0.26
        ax.scatter(i + jit, v, s=5, c='white', alpha=0.75, edgecolors='none', zorder=5)
    ax.set_xticks(pos)
    ax.set_xticklabels(['pub.', 'can.', 'pub.', 'can.'], fontsize=7)
    ax.set_xlabel('')
    ax.set_ylabel('Spearman $\\rho$ of $|W|$ at $c=10$')
    ax.set_ylim(-0.05, 1.06)
    ax.set_xlim(-0.7, 3.7)
    ax.text(0.5, -0.135, 'NOTEARS', transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=7.5, color=INK)
    ax.text(2.5, -0.135, 'CAGate', transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=7.5, color=INK)
    tidy(ax, grid='y')

    # (c) median Jaccard vs c ------------------------------------------------
    ax = axes[2]
    for arm, lab, col, mk, ls in ARMS:
        med, q1, q3 = [], [], []
        for s in SCALES:
            v = np.array([good[k][arm]['jac03'][s] for k in names], dtype=float)
            med.append(np.median(v))
            q1.append(np.percentile(v, 25))
            q3.append(np.percentile(v, 75))
        ax.fill_between(XSC, q1, q3, color=col, alpha=0.13, lw=0, zorder=2)
        ax.plot(XSC, med, marker=mk, ms=3.8, lw=1.3, color=col, ls=ls,
                mfc=col, mec='white', mew=0.6, zorder=3)
    ax.set_xscale('log')
    ax.set_xticks(XSC)
    ax.set_xticklabels(SCALES)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 1.09)
    ax.set_xlabel('rescaling factor $c$')
    ax.set_ylabel('median Jaccard')
    tidy(ax, grid='y')
    ax.annotate('canonical', xy=(3.0, 0.995), xytext=(2.1, 0.86), fontsize=7,
                color=PAL['mist'], ha='left',
                arrowprops=dict(arrowstyle='-', lw=0.6, color=PAL['mist']))
    ax.annotate('as published', xy=(6.5, 0.16), xytext=(3.1, 0.30), fontsize=7,
                color=PAL['orchid'], ha='left',
                arrowprops=dict(arrowstyle='-', lw=0.6, color=PAL['orchid'],
                                shrinkA=2, shrinkB=2))

    panel_letters(fig, [(axes[0], 'a'), (axes[1], 'b'), (axes[2], 'c')])
    save(fig, 'fig2_pancancer')


if __name__ == '__main__':
    which = 'fig1' if 'fig1' in sys.argv else ('fig2' if 'fig2' in sys.argv else None)
    if which == 'fig1':
        fig1()
    elif which == 'fig2':
        fig2()
    else:
        raise SystemExit('usage: gen_figs.py fig1|fig2 [--dry]')
