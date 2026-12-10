# -*- coding: utf-8 -*-
"""Download the two external resources used for edge-level validation.

STRING v12.0 (human):
    protein.links.full  -> data/validation/string_ppi_full.txt.gz
    protein.info        -> data/validation/string_info.txt.gz
TRRUST v2 (human):
    trrust_rawdata.human.tsv -> data/validation/trrust_human.tsv

Filenames must match what gold.py opens.  Note the two traps recorded there:
STRING's *aliases* file maps to UCSC transcript ids and is useless here, and
the links file speaks ENSP, so edges must be routed through protein.info
before they can be compared with gene symbols.

The paper validates edges against STRING at combined score >= 700 and reports
TRRUST coverage for completeness only; TRRUST covers too few of the selected
panels to support a claim of its own.

    python fetch_validation.py
"""
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import VALIDATION                             # noqa: E402

FILES = [
    ('string_ppi_full.txt.gz',
     'https://stringdb-downloads.org/download/protein.links.full.v12.0/'
     '9606.protein.links.full.v12.0.txt.gz'),
    ('string_info.txt.gz',
     'https://stringdb-downloads.org/download/protein.info.v12.0/'
     '9606.protein.info.v12.0.txt.gz'),
    ('trrust_human.tsv',
     'https://www.grnpedia.org/trrust/data/trrust_rawdata.human.tsv'),
]


def main():
    print('validation files -> %s' % VALIDATION)
    for name, url in FILES:
        dst = os.path.join(VALIDATION, name)
        if os.path.exists(dst) and '--force' not in sys.argv:
            print('  %-24s present, skipped' % name)
            continue
        print('  %-24s %s' % (name, url), flush=True)
        with urllib.request.urlopen(url, timeout=600) as r, open(dst, 'wb') as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        print('  %-24s %.1f MB' % (name, os.path.getsize(dst) / 1e6), flush=True)
    print('done')


if __name__ == '__main__':
    main()
