# -*- coding: utf-8 -*-
"""Entry point for the replication package.

    python run_all.py            verify the numbers against results/ (no data needed)
    python run_all.py probes     re-run the cheap diagnostics (~30 min)
    python run_all.py stage1     re-run the dimension study (~3 h)
    python run_all.py full       re-run the 33-cohort sweep (~6 h on 8 workers)
    python run_all.py paired     re-fit the four paired arms (~4 h)
    python run_all.py figures    redraw Figures 1 and 2

The default is deliberately the light one.  Every number quoted in the paper is
recomputed here from the committed result files and checked against the value
printed in the manuscript, so a reader can confirm the arithmetic in seconds
without downloading 750 MB of expression matrices.
"""
import glob
import json
import os
import statistics as st
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, 'src')
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, SRC)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

PY = sys.executable

# Values as printed in the manuscript.  A failure here is a real inconsistency,
# not a tolerance issue: the same files produce the same medians.
EXPECT = {
    'cohorts': 33,
    'note_jac10_med': 0.080,
    'note_jac10_min': 0.011,
    'note_jac10_max': 0.463,
    'note_fix_med': 0.980,
    'cag_jac10_med': 0.075,
    'cag_fix_med': 1.000,
    'note_rho10_med': -0.011,
    'note_rho_fix_med': 0.968,
    'edges_c1_med': 52,
    'edges_c10_med': 281,
    'edges_c10_max': 1659,
    'ratio_med': 5.0,
    'ratio_max': 40.5,
    'fix_worst': 0.840,
    'drift_best': 0.463,
}


class Checker:
    def __init__(self):
        self.n = 0
        self.bad = 0

    def eq(self, label, got, want):
        """A float is compared as printed: '%.3f' is how the paper rounds it."""
        self.n += 1
        if isinstance(want, float):
            ok = ('%.3f' % got) == ('%.3f' % want)
        else:
            ok = (got == want)
        if not ok:
            self.bad += 1
        print('  %-4s %-30s got %-12s paper %s'
              % ('ok' if ok else 'FAIL', label, _fmt(got), _fmt(want)))
        return ok

    def gt(self, label, a, b):
        self.n += 1
        ok = a > b
        if not ok:
            self.bad += 1
        print('  %-4s %-30s %s > %s' % ('ok' if ok else 'FAIL', label,
                                        _fmt(a), _fmt(b)))
        return ok

    def le(self, label, got, bound):
        self.n += 1
        ok = got <= bound
        if not ok:
            self.bad += 1
        print('  %-4s %-30s %s <= %s' % ('ok' if ok else 'FAIL', label,
                                         _fmt(got), _fmt(bound)))
        return ok


def _fmt(x):
    if isinstance(x, float):
        if x != 0.0 and abs(x) < 1e-3:
            return '%.1e' % x
        return '%.3f' % x
    return str(x)


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        print('  missing %s' % name)
        return None
    return json.load(open(p, encoding='utf-8'))


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else float('nan')


def _split(xs):
    """(wins, losses); ties carry no information in an exact sign test."""
    return sum(1 for x in xs if x > 0), sum(1 for x in xs if x < 0)


def _sign_p(w, l):
    """Two-sided exact binomial p for w wins against l losses."""
    from math import comb
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def _shared(jac, na, nb):
    """Overlap implied by a Jaccard index: J = inter / (na + nb - inter)."""
    inter = jac * (na + nb) / (1.0 + jac)
    return int(round(100.0 * inter / na))


def verify():
    print('=' * 74)
    print('Verifying the numbers quoted in the manuscript')
    print('=' * 74)
    c = Checker()

    # ── the 33-cohort sweep, Table 1 and Figure 1(a,b) ─────────────────────
    res = load('scale_full.json')
    if not res:
        return 1
    good = {k: v for k, v in res.items()
            if isinstance(v, dict) and 'notears' in v}
    print('\n[1] %s  (%d cohorts)' % ('scale_full.json', len(good)))

    def col(arm, field, scale):
        return [v[arm][field].get(scale) for v in good.values() if arm in v]

    c.eq('cohorts', len(good), EXPECT['cohorts'])
    jn10, jnf = col('notears', 'jac03', '10'), col('notears_si', 'jac03', '10')
    jc10, jcf = col('gated', 'jac03', '10'), col('gated_si', 'jac03', '10')
    rn10, rnf = col('notears', 'rho', '10'), col('notears_si', 'rho', '10')
    e1, e10 = col('notears', 'n03', '1'), col('notears', 'n03', '10')
    ratio = [b / a for a, b in zip(e1, e10) if a and b]

    c.eq('median J(c=10), NOTEARS', med(jn10), EXPECT['note_jac10_med'])
    c.eq('min J(c=10), NOTEARS', min(jn10), EXPECT['note_jac10_min'])
    c.eq('max J(c=10), NOTEARS', max(jn10), EXPECT['note_jac10_max'])
    c.eq('median J(c=10), canonical', med(jnf), EXPECT['note_fix_med'])
    c.eq('median J(c=10), gated', med(jc10), EXPECT['cag_jac10_med'])
    c.eq('median J(c=10), gated canon.', med(jcf), EXPECT['cag_fix_med'])
    c.eq('median rho(c=10), NOTEARS', med(rn10), EXPECT['note_rho10_med'])
    c.eq('median rho(c=10), canonical', med(rnf), EXPECT['note_rho_fix_med'])
    c.eq('median edges at c=1', med(e1), EXPECT['edges_c1_med'])
    c.eq('median edges at c=10', med(e10), EXPECT['edges_c10_med'])
    c.eq('max edges at c=10', max(e10), EXPECT['edges_c10_max'])
    c.eq('median edge ratio', round(med(ratio), 1), EXPECT['ratio_med'])
    c.eq('max edge ratio', round(max(ratio), 1), EXPECT['ratio_max'])
    c.eq('worst canonical J', min(jnf), EXPECT['fix_worst'])
    c.eq('best as-published J', max(jn10), EXPECT['drift_best'])
    c.gt('worst canonical > best published', min(jnf), max(jn10))
    c.eq('cohorts drifting (J<0.9)', sum(1 for x in jn10 if x and x < 0.9), 33)
    c.eq('cohorts repaired (J>=0.8)', sum(1 for x in jnf if x and x >= 0.8), 33)

    # ── the gate: bound, cluster count, penalty equivalence ────────────────
    print('\n[2] the cluster gate (negative result)')
    gs = load('probe_gate_sigma.json')
    if gs:
        sig = gs['sigma_by_cluster']
        sbar = gs['sigma_bar']
        alpha = gs['alpha']
        bound = alpha * sbar
        lo = 1.0 / (1.0 + pow(2.718281828459045, bound))
        hi = 1.0 / (1.0 + pow(2.718281828459045, -bound))
        c.eq('median cluster sigma', sbar, 0.0776)
        c.eq('min cluster sigma', min(sig), 0.0735)
        c.eq('max cluster sigma', max(sig), 0.0931)
        c.eq('gate argument bound', bound, 0.0388)
        c.eq('gate lower bound', lo, 0.4903)
        c.eq('gate upper bound', hi, 0.5097)
        c.eq('fitted gate min', gs['gate_actual_min'], 0.4981)

    kg = load('probe_kgrid.json')
    if kg:
        means = [v['gate_mean'] for v in kg['by_k'].values()]
        edges = [v['edges_0.3'] for v in kg['by_k'].values()]
        c.eq('K grid: clusters', len(means), 7)
        c.eq('K grid: lowest mean gate', min(means), 0.4997)
        c.eq('K grid: highest mean gate', max(means), 0.5001)
        c.eq('K grid: fewest edges', min(edges), 41)
        c.eq('K grid: most edges', max(edges), 43)

    ge = load('probe_gate_equiv.json')
    if ge:
        na = ge['gated_gated']['edges_0.3']
        sh2 = _shared(ge['notears_l2x']['jac_vs_gated'], na,
                      ge['notears_l2x']['edges_0.3'])
        sh1 = _shared(ge['notears_l1']['jac_vs_gated'], na,
                      ge['notears_l1']['edges_0.3'])
        c.eq('penalty doublings: gated edges', na, 41)
        c.eq('NOTEARS l1=0.2 edges', ge['notears_l2x']['edges_0.3'], 46)
        c.eq('NOTEARS l1=0.1 edges', ge['notears_l1']['edges_0.3'], 53)
        c.eq('overlap with doubled penalty (%)', sh2, 78)
        c.eq('overlap with published penalty (%)', sh1, 68)

    # ── why W=0 is infeasible, and how exact the fix is ───────────────────
    print('\n[3] threshold retraction and numerical exactness')
    mc = load('probe_maxcorr.json')
    if mc:
        v = sorted(mc.values())
        c.eq('panels measured', len(v), 33)
        c.eq('lowest max|rho|', v[0], 0.916)
        c.eq('highest max|rho|', v[-1], 0.997)

    cb = load('probe_corrband.json')
    if cb:
        b = cb.get('BLCA_d100') or {}
        if b:
            c.eq('pairs in BLCA d=100', b['n_pairs'], 4950)
            c.eq('pairs decided by unit', b['band_10'], 2526)

    ne = load('probe_numeric_exact.json')
    if ne:
        vals = [float(v['c10']) for v in ne.values() if 'c10' in v]
        c.eq('configurations checked', len(vals), 33)
        c.le('worst relative deviation', max(vals), 1e-15)

    # ── edge-level validation at d=100 (Table 2) ───────────────────────────
    print('\n[4] edge-level validation, BLCA d=100 (Table 2)')
    eg = load('eval_gate.json')
    if eg:
        b = eg.get('BLCA_d100') or {}
        if b:
            arms = b['arms']
            c.eq('gold edges, STRING >= 700', b['gold_string'], 97)
            c.eq('gold edges, TRRUST', b['gold_trrust'], 4)
            c.eq('edges, NOTEARS canonical',
                 arms['notears_si']['edges_at_0.3'], 53)
            c.eq('edges, gated canonical, no gate',
                 arms['gated_si_nogate']['edges_at_0.3'], 53)
            c.eq('edges, gated canonical, gate',
                 arms['gated_si_gate']['edges_at_0.3'], 41)
            c.eq('STRING hits, NOTEARS canonical',
                 arms['notears_si']['string_hits'], 21)
            c.eq('STRING hits, gated, no gate',
                 arms['gated_si_nogate']['string_hits'], 21)
            c.eq('STRING hits, gated, gate',
                 arms['gated_si_gate']['string_hits'], 22)
            # the gate returns one more hit out of 97; that is not a gain
            c.le('gate adds at most one hit',
                 arms['gated_si_gate']['string_hits']
                 - arms['gated_si_nogate']['string_hits'], 1)

    # ── Tables S18 and S19: the gate against the penalty, 24 cohorts ────────
    # The main text's claim about the gate is a claim about two paired arms on
    # the same panel, so it needs the per-cohort fits rather than a median of
    # medians.  Section S18 argues that the gate moves the fit in the direction
    # of the penalty -- edge count down in every cohort, reference count up by
    # at most a few pairs -- and Section S19 repeats it at k = 20.
    print('\n[5] paired arms at matched density (Tables S18 and S19)')
    pa = load('paired_arms.json')
    if pa:
        C = (pa.get('cohorts') or {})
        ref = [v['gate_on']['hits_k80'] - v['gate_off']['hits_k80']
               for v in C.values()]
        edg = [v['gate_on']['edges_at_0.3'] - v['gate_off']['edges_at_0.3']
               for v in C.values()]
        k20_off = [v['k20']['gate_off'] for v in C.values()]
        k20_dbl = [v['k20']['gate_off_penalty_doubled'] for v in C.values()]
        k20_on = [v['k20']['gate_on'] for v in C.values()]

        c.eq('cohorts in the paired comparison', len(C), 24)
        c.eq('S18 reference pairs: rises', sum(1 for x in ref if x > 0), 12)
        c.eq('S18 reference pairs: unchanged', sum(1 for x in ref if x == 0), 9)
        c.eq('S18 reference pairs: falls', sum(1 for x in ref if x < 0), 3)
        c.eq('S18 reference pairs: median', med(ref), 0.5)
        c.eq('S18 reference pairs: largest gain', max(ref), 5)
        c.eq('S18 edges: cohorts where they fall', sum(1 for x in edg if x < 0), 24)
        c.eq('S18 edges: median change', round(med(edg)), -9)
        c.eq('S18 edges: largest fall', min(edg), -19)
        c.eq('S18 edges: smallest fall', max(edg), -2)
        c.eq('S18 column median, gate on', med([v['gate_on']['hits_k80']
                                                for v in C.values()]), 15.5)
        c.eq('S18 column median, doubled', med([v['gate_off_penalty_doubled']['hits_k80']
                                                for v in C.values()]), 16.5)
        c.eq('S18 column median, gate off', med([v['gate_off']['hits_k80']
                                                for v in C.values()]), 14.5)
        c.eq('S18 edge median, gate on', med([v['gate_on']['edges_at_0.3']
                                              for v in C.values()]), 43)
        c.eq('S18 edge median, gate off', med([v['gate_off']['edges_at_0.3']
                                               for v in C.values()]), 51)
        # The paper quotes the median of the paired difference, not the
        # difference of the two column medians; the two differ by design.
        c.eq('S18 median paired edge gap', round(med([v['gate_off']['edges_at_0.3']
                                                      - v['gate_on']['edges_at_0.3']
                                                      for v in C.values()])), 9)
        c.eq('S18 column-median gap', 51 - 43, 8)

        d20 = [b - a for a, b in zip(k20_off, k20_dbl)]
        dg = [o - b for b, o in zip(k20_dbl, k20_on)]
        d80 = [v['gate_off_penalty_doubled']['hits_k80'] - v['gate_off']['hits_k80']
               for v in C.values()]
        canon = [o - a for a, o in zip(k20_off, k20_on)]
        c.eq('S19 delta20: gain', sum(1 for x in d20 if x > 0), 9)
        c.eq('S19 delta20: loss', sum(1 for x in d20 if x < 0), 12)
        c.eq('S19 delta20: median', med(d20), -0.5)
        c.eq('S19 delta-g: gain', sum(1 for x in dg if x > 0), 2)
        c.eq('S19 delta-g: loss', sum(1 for x in dg if x < 0), 4)
        c.eq('S19 delta-g: level', sum(1 for x in dg if x == 0), 18)
        c.eq('S19 delta80: gain', sum(1 for x in d80 if x > 0), 12)
        c.eq('S19 delta80: loss', sum(1 for x in d80 if x < 0), 5)
        c.eq('S19 delta80: median', med(d80), 0.5)
        c.eq('S19 gate vs published penalty: gain',
             sum(1 for x in canon if x > 0), 7)
        c.eq('S19 gate vs published penalty: loss',
             sum(1 for x in canon if x < 0), 11)
        c.eq('S19 gate vs published penalty: p', round(_sign_p(*_split(canon)), 2), 0.48)
        c.eq('S19 gate vs doubled penalty: p', round(_sign_p(*_split(dg)), 2), 0.69)

    print('\n' + '-' * 74)
    print('%d checks, %d failed' % (c.n, c.bad))
    if c.bad:
        print('A failure means the committed result files and the manuscript disagree.')
        return 1
    print('Every checked number matches the manuscript.')
    return 0


def run(script, *args):
    cmd = [PY, os.path.join(SRC, script)] + list(args)
    print('\n$ %s' % ' '.join(cmd))
    return subprocess.call(cmd, cwd=ROOT)


def probes():
    if not _has_data():
        return 1
    rc = 0
    for script in ('probe_numeric_exact.py', 'probe_maxcorr.py',
                   'probe_corrband.py', 'probe_gate_sigma.py',
                   'probe_gate_equiv.py', 'probe_kgrid.py', 'eval_gate.py'):
        rc |= run(script)
    return rc


def _has_data():
    d = os.path.join(ROOT, 'data')
    tsv = glob.glob(os.path.join(d, 'TCGA_*_HiSeqV2.tsv'))
    if not tsv:
        print('No expression matrices in data/.  Run:')
        print('    python src/fetch_tcga.py')
        return False
    print('%d cohort file(s) found in data/' % len(tsv))
    return True


def main():
    arg = (sys.argv[1] if len(sys.argv) > 1 else 'verify').lower()
    if arg == 'verify':
        sys.exit(verify())
    if arg == 'probes':
        sys.exit(probes())
    if arg == 'stage1':
        sys.exit(1 if not _has_data() else run('run_stage1.py'))
    if arg == 'full':
        if not _has_data():
            sys.exit(1)
        print('Set SCALE_WORKERS to change the worker count (default 8).')
        sys.exit(run('run_scale_par.py'))
    if arg == 'paired':
        if not _has_data():
            sys.exit(1)
        print('24 cohorts serially (~4 h).  Fan out with:')
        print('    python src/probe_paired_arms.py --shard i/n')
        sys.exit(run('probe_paired_arms.py'))
    if arg == 'figures':
        ok = run('gen_figs.py', 'fig1')
        ok |= run('gen_figs.py', 'fig2')
        print('Figures written to figures/ (not tracked by git).')
        sys.exit(ok)
    print(__doc__)


if __name__ == '__main__':
    main()
