# Paper: Is a World Model's Surprise Learned?

Submission draft for ICWM 2027, the International Conference on World Models (single-blind; at most 9 pages
of main text including figures and tables; references and appendices do not count).

Every figure and table is computed from the stored results of this repository. To rebuild the PDF from the
repository root:

```bash
python paper/make_figures.py      # paper/figures/*.pdf and figure_data.csv
python paper/make_tables.py       # paper/tables/*.tex
python paper/source_stats.py      # per-source intervals: tables/tab_cluster.tex, tab_sources_{M,U}.tex
python paper/make_wm.py           # controls, rollouts, sweep: tables/tab_controls.tex, tab_family_r.tex,
                                  #   figures/sweep.pdf, horizon.pdf (needs results/tsb_wm/metrics)
python paper/make_wm_small.py     # the controls on the small benchmarks (needs results/ts_wm)
cd paper && tectonic main.tex     # main.pdf (any LaTeX with bibtex works as well)
```

The revision's runs: `benchmarks/run_tsb_wm.sh` (TSB-AD, `benchmarks/bench_tsb_wm.py`, then
`benchmarks/eval_tsb.py` on `results/tsb_wm`) and `benchmarks/bench_ts_wm_small.py` (small benchmarks). The plan
of their tests is `revision_plan.md` (family R, 38 tests, and its addendum R+, 4 tests on 100-epoch controls).

`refs.bib` was built from the arXiv records of the cited preprints and from Crossref for the published papers.
