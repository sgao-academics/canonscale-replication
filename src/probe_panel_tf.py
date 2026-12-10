# -*- coding: utf-8 -*-
"""Panel composition: how many transcription factors a variance-selected panel
contains.

Section 3.7 argues that edge-level benchmarking on variance-selected panels is
capped by the reference network, because the highest-variance genes are
cancer--testis antigens and differentiation markers rather than transcription
factors. That claim needs a number, and the number needs a script: this is it.

A gene counts as a transcription factor if it appears as a regulator in
TRRUST v2, which is the directed reference the paper already uses, so the
count and the benchmark ceiling are measured against the same resource.

Writes probe_panel_tf.json.
"""
import io
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import RESULTS                            # noqa: E402
OUT = os.path.join(RESULTS, "probe_panel_tf.json")

# The panel sizes the paper mentions: d=100 is the default arm, d=200 is where
# the "11 of 200" figure comes from.
SIZES = [100, 200]
CANCERS = ["BRCA", "BLCA"]


def load_tf_symbols():
    """TRRUST v2 regulators. Column 0 is the TF, column 1 its target."""
    import gold
    p = os.path.join(gold.VDIR, "trrust_human.tsv")
    tfs = set()
    with io.open(p, encoding="utf-8", errors="ignore") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 2 and c[0] and c[0] != "TF":
                tfs.add(c[0])
    return tfs


def main():
    import dataio
    tfs = load_tf_symbols()
    print("TRRUST regulators: %d" % len(tfs), flush=True)

    rec = {"trrust_tf_total": len(tfs), "panels": {}}
    for cancer in CANCERS:
        rec["panels"][cancer] = {}
        for d in SIZES:
            X, genes = dataio.load_matrix(cancer, d)
            hit = [g for g in genes if g in tfs]
            rec["panels"][cancer][str(d)] = {
                "n_genes": len(genes),
                "n_samples": int(X.shape[0]),
                "n_tf": len(hit),
                "tf_fraction_pct": round(100.0 * len(hit) / len(genes), 2),
                "tf_symbols": sorted(hit),
            }
            print("  %-5s d=%-4d  n=%-5d  TF=%-3d  %.2f%%"
                  % (cancer, d, X.shape[0], len(hit),
                     100.0 * len(hit) / len(genes)), flush=True)

    with io.open(OUT, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)
    print("\nwrote %s" % OUT)


if __name__ == "__main__":
    main()
