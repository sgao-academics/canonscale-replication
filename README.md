# Differentiable causal discovery in cancer transcriptomes is not scale equivariant

Replication package for the manuscript submitted to *Bioinformatics*.

Shuaidong Gao — Chongqing Institute of Foreign Studies, Qijiang District,
Chongqing 401420, China. ORCID
[0009-0004-5641-3581](https://orcid.org/0009-0004-5641-3581).
Correspondence: gaoshuaidong@stu.cqifs.edu.cn

---

## What this package supports

1. **The estimator is not scale equivariant.** Multiplying every gene of a
   panel by a constant — a change of unit carrying no biological information —
   changes the recovered graph in all 33 TCGA cohorts. The median Jaccard
   agreement between the graph at the recorded scale and at ten times that scale
   is 0.080 (NOTEARS) and 0.075 (the gated arm); the median number of edges goes from
   52 to 281, a factor of 5.0, reaching 40.5 in the worst cohort.

2. **The cause is algebraic, and the repair is two lines.** The squared-residual
   term of the objective scales with c² while the ℓ1 term does not, so a c-fold
   rescale divides the effective penalty by c². Solving in a canonical scale and
   mapping coefficients back to raw units makes the estimator equivariant by
   construction: the median agreement then becomes 0.980 (NOTEARS) and 1.000
   (the gated arm), and the worst repaired cohort (0.840) is still better than the best
   unrepaired one (0.463) — the two groups separate in 33 of 33 cohorts. The map
   is exact to 4.9 × 10⁻¹⁶ across all 33 cohorts in double precision.

3. **The cluster gate is a negative result, with a mechanism.** A cluster-aware
   gate added to stabilise the solver produced no edge-level gain. It cannot:
   with α = 0.5 the gate argument is bounded by α times the median cluster
   dispersion, so the gate is confined to [0.4903, 0.5097] for *any* clustering
   of *any* standardised panel. The fitted weights sit at 0.4998 on average, a
   standard deviation of 0.00076, and the cluster count makes no difference
   (K = 2…8 moves the mean only within 0.4997–0.5001).

4. **The 10⁻⁶ edge criterion is withdrawn.** Panels reach a maximum absolute
   correlation of 0.916–0.997, so W = 0 cannot be optimal at λ₁ = 0.1 and
   *W = 0 is never reached*. Counting edges above 10⁻⁶ therefore counts
   numerical residue. Edge counts in this package are reported at |W| > 0.3.

5. **What the gate does is the penalty, measured cohort by cohort.** Against the
   same solver with the gate switched off, the gate lowers the |W| > 0.3 count
   in 24 of 24 cohorts, by a median of 9 edges, while the reference-pair count
   at matched density rises in 12, is unchanged in 9 and falls in 3, by a median
   of half a pair and by as many as 5. That is the signature of a sparser fit,
   not of a better one. The ungated fit at the penalty the mean gate implies,
   λ₁/ḡ ≈ 2λ₁, is the arm it reproduces: at k = 20 the gate is ahead in 7
   cohorts, behind in 11 and level in 6 (p = 0.48). Tables S18 and S19,
   `results/paired_arms.json`.

---

## Quick check: no data required

```bash
pip install -r requirements.txt
python run_all.py
```

This recomputes every number quoted above from the committed files in
`results/` and compares each one against the value printed in the manuscript,
ending with `N checks, 0 failed`. It does not need the expression matrices and
takes a few seconds.

## Integrity check

`SHA256SUMS.txt` holds the SHA-256 of every file in the repository except itself.
The list is computed over the bytes git stores, and `.gitattributes` pins text
files to LF so a checkout reproduces those bytes on any platform:

    sha256sum -c SHA256SUMS.txt      # coreutils
    shasum -a 256 -c SHA256SUMS.txt  # macOS

## Layout

```
run_all.py              entry point (verify / probes / stage1 / full / figures)
src/
  paths.py              the only place the directory layout is defined
  dataio.py             loads one cohort: log1p, finite filter, top-d by variance, z-score
  solvers.py            NOTEARS and the gated arm behind one residual convention R = X - XW
  si.py                 the scale-invariant wrappers (Proposition 2)
  gold.py               STRING and TRRUST edge sets, plus a degree-matched null
  run_scale_full.py     constants, and the serial version of the sweep
  run_scale_par.py      the swept driver, one part file per cohort
  run_stage1.py         the dimension study (d = 150, 200, 300)
  probe_*.py            one question each; each writes one file in results/
  probe_paired_arms.py  Tables S18 and S19: gate on, gate off, doubled penalty
  eval_gate.py          edge-level validation against STRING
  gen_figs.py           Figures 1 and 2
  gen_pan_stats.py      emits generated/pan_stats.tex: every macro the paper uses
  fetch_tcga.py         downloads the 33 TCGA matrices
  fetch_validation.py   downloads STRING v12.0 and TRRUST
  gated.py, notears_linear.py, notears_utils.py
                        the solvers themselves, unmodified
results/                one JSON per script; these are the numbers in the paper
  paired_arms.json      the four paired fits, keyed by cohort (Tables S18, S19)
```

## Data

Input matrices are not committed. They are large, third-party, and trivially
re-derivable:

```bash
python src/fetch_tcga.py            # 33 cohorts, UCSC Xena, ~750 MB total
python src/fetch_validation.py      # STRING v12.0 and TRRUST, ~164 MB
```

`fetch_tcga.py` pulls `HiSeqV2` from the UCSC Xena TCGA hub
(`https://tcga.xenahubs.net/download/TCGA.<COHORT>.sampleMap/HiSeqV2.gz`) and
writes `data/TCGA_<COHORT>_HiSeqV2.tsv`. Set `GATED_DATA` to read the
matrices from somewhere else.

Two facts about the STRING files are worth stating because both are easy to get
wrong: the *aliases* file maps to UCSC transcript identifiers and is useless
here, and the links file speaks ENSP, so identifiers must be routed through
`protein.info` before edges can be compared with gene symbols. `gold.py` does
this. The paper validates against STRING at combined score ≥ 700 and reports
TRRUST coverage only for completeness — it covers far too few of these panels
to support a claim of its own (4 of the BLCA gold edges, 0 of BRCA).

## Reproducing

| Command | What it does | Cost |
|:--|:--|:--|
| `python run_all.py` | recompute the paper's numbers from `results/` | seconds |
| `python run_all.py probes` | re-run the seven diagnostics | ~30 min |
| `python run_all.py stage1` | dimension study, BLCA and LUAD at d = 150–300 | ~3 h |
| `python run_all.py full` | the 33-cohort sweep, 8 worker processes | ~6 h |
| `python run_all.py paired` | Tables S18/S19 arms, 24 cohorts × 6 fits | ~4 h |
| `python run_all.py figures` | redraw Figures 1 and 2 | seconds |
| `python src/gen_pan_stats.py` | rebuild every macro the manuscript uses | seconds |

The full sweep is 33 cohorts × 4 arms × 4 scales = 528 solves; one NOTEARS fit
at d = 100 takes several minutes and one gated-arm fit about a third of that, so
serial execution is roughly two days. `run_scale_par.py` fans cohorts out over
worker processes, each pinned to a single BLAS thread (`SCALE_WORKERS`, default
8), and writes one part file per cohort so an interrupted run resumes where it
stopped.

Every solver in `solvers.py` returns W under the same convention R = X − XW, and
every arm receives the identical matrix from `dataio.load_matrix`. Two silent
failures that the earlier version of this code contained, and that `dataio.py`
now prevents, are worth naming: `np.argsort(var)[-d:]` returns ascending order,
so slicing the first d columns of that result takes the *lowest*-variance genes
of the selected set; and log1p was applied by some scripts and not others.

## Where each number comes from

| Reported as | Produced by |
|:--|:--|
| Table 1, Figure 1(a,b) | `run_scale_par.py` → `results/scale_full.json` |
| Figure 1(c) | `probe_maxcorr.py`, `probe_d100.py` |
| Figure 1(d) | `run_stage1.py` → `results/stage1_ckpt.json` |
| Table 2 | `eval_gate.py` → `results/eval_gate.json` |
| Gate bound, Eq. 4 | `probe_gate_sigma.py` |
| Penalty equivalence (78% vs 68%) | `probe_gate_equiv.py` |
| Table S5, cluster count | `probe_kgrid.py` |
| Tables S18, S19, gate against the penalty | `probe_paired_arms.py` → `results/paired_arms.json` |
| Canonical-scale wrapper | `si.py` |
| Exactness, 4.9 × 10⁻¹⁶ | `probe_numeric_exact.py` |
| Pairs the ℓ1 unit decides | `probe_corrband.py` |
| Why W = 0 is infeasible | `probe_deathline.py` |
| Gate value distribution, Section 3.6 | `probe_gate_diag.py` |
| Transcription factors per panel, Section 3.7 | `probe_panel_tf.py` |
| Every numeric macro in the manuscript | `gen_pan_stats.py` → `generated/pan_stats.tex` |

## What is deliberately not here

- **No figures.** `gen_figs.py` draws them from `results/`; the PDFs and PNGs
  are not tracked.
- **No manuscript files.** The paper is submitted separately, as the journal
  expects.
- **No GOLEM, DAGMA or GES wrappers.** They belonged to an earlier version of
  this work and are not reported here; leaving the code in would advertise
  comparisons the paper does not make.
- **No legacy result files.** The previous package described a gate that
  improved edge precision. That claim does not survive at matched density and is
  not reproduced anywhere in this repository.

## Environment

Python 3.12, numpy ≥ 2.0, pandas ≥ 2.2, scikit-learn ≥ 1.5, matplotlib ≥ 3.9.
No GPU and no deep-learning framework are required.

## Licence and citation

MIT, see `LICENSE`. If you use this code or the derived results, please cite the
article; an archived snapshot of this repository is deposited on Zenodo under
the DOI recorded in the manuscript.
