# -*- coding: utf-8 -*-
"""Download the 33 TCGA expression matrices used in the paper.

Source: UCSC Xena TCGA hub (https://xenabrowser.net), gene-level RNA-seq
(HiSeqV2), already normalised upstream.  One file per cohort, saved as
data/TCGA_<COHORT>_HiSeqV2.tsv, which is the layout dataio.load_matrix expects.

    python fetch_tcga.py            # all 33 cohorts (~750 MB total)
    python fetch_tcga.py BLCA LUAD  # a subset

The cohort list below is exactly the set that completed the sweep; the paper
reports all of them (results/scale_full.json holds one entry per cohort).
"""
import gzip
import os
import shutil
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA                                   # noqa: E402

COHORTS = [
    'ACC', 'BLCA', 'BRCA', 'CESC', 'CHOL', 'COAD', 'DLBC', 'ESCA', 'GBM',
    'HNSC', 'KICH', 'KIRC', 'KIRP', 'LAML', 'LGG', 'LIHC', 'LUAD', 'LUSC',
    'MESO', 'OV', 'PAAD', 'PCPG', 'PRAD', 'READ', 'SARC', 'SKCM', 'STAD',
    'TGCT', 'THCA', 'THYM', 'UCEC', 'UCS', 'UVM',
]

URL = 'https://tcga.xenahubs.net/download/TCGA.{cohort}.sampleMap/HiSeqV2.gz'


def fetch(cohort, force=False):
    tsv = os.path.join(DATA, 'TCGA_%s_HiSeqV2.tsv' % cohort)
    if os.path.exists(tsv) and not force:
        print('  %-6s present, skipped' % cohort, flush=True)
        return tsv
    url = URL.format(cohort=cohort)
    gz = tsv + '.gz'
    print('  %-6s %s' % (cohort, url), flush=True)
    with urllib.request.urlopen(url, timeout=300) as r, open(gz, 'wb') as f:
        shutil.copyfileobj(r, f)
    with gzip.open(gz, 'rb') as src, open(tsv, 'wb') as dst:
        shutil.copyfileobj(src, dst)
    os.remove(gz)
    print('  %-6s wrote %s (%.1f MB)'
          % (cohort, os.path.basename(tsv), os.path.getsize(tsv) / 1e6), flush=True)
    return tsv


def main():
    want = [a for a in sys.argv[1:] if not a.startswith('-')] or COHORTS
    force = '--force' in sys.argv
    print('fetching %d cohort(s) into %s' % (len(want), DATA))
    for c in want:
        if c not in COHORTS:
            print('  %-6s not in the cohort list, skipped' % c)
            continue
        try:
            fetch(c, force=force)
        except Exception as e:
            print('  %-6s FAILED %s: %s' % (c, type(e).__name__, e))
    print('done')


if __name__ == '__main__':
    main()
