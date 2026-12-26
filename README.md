# CysFragBench

**Does cysteine sequence help prioritize covalent fragments at previously engaged sites?**

Suppose you can test five fragments at a cysteine that has responded to another compound. How often does the list contain at least one observed hit? In the strict retrospective benchmark, random selection succeeded in about 25 of 1,000 groups. A chemistry and assay model succeeded in 52 and adding local sequence and ESM-2 raised this to 55. The paired gain was about 2.5 per 1,000. Most came from one screen.

The models evaluated new scaffolds at familiar sites. Site identity explained part of their behavior. The independent Biggs comparison had only seven hit-containing groups and did not confirm a gain. The scores do not estimate the chance of success for an arbitrary new target.

## Manuscript version 7

[Reproduce the current analyses](v7/README.md) or inspect the [aggregate results](v7/Tables/Additional_files/). The follow-up compares the strict and all-measured panels, ten reassignments of sequence features, within-class ranking, scaffold exclusions and all four training/evaluation cutoff combinations. These analyses use the same previously engaged sites criterion across training thresholds.

For the 58,574 groups in the all-measured panel, training at CR ≥ 4 gave 5.31% Success@5 with sequence when evaluated at CR ≥ 4. Training at CR ≥ 2 gave 4.34% at that same endpoint. The comparison holds the candidate lists and eligibility fixed.

## Check the manuscript without fitting models

Run these commands at the repository root with Python 3.11 or later.

```bash
python -m pip install -r requirements-results.txt
python v7/check_v7.py
python v7/CysV7/test_threshold_cache.py
python v7/Figures/plot_v7.py
python v7/Figures/plot_scaffold_sensitivity.py
python v7/Figures/plot_external_v7.py
python results/check_tables.py
python benchmark/plot_paper.py
python benchmark/check_results.py
python benchmark/test_threshold.py
python benchmark/plot_threshold_sensitivity.py results/v5/threshold_matched_groups.csv
```

The [original tables](results/Additional_files/) cover screening, ranking and external validation. The [additional tables](results/v5/) cover the controls and sensitivity analyses for manuscript version 5. The [analysis guide](benchmark/README.md) explains the table names, model codes, inputs, and rebuild order. The earlier plots and the current Figure 1 are written to work/figures_v5. Figures 2–5 are written to v7/Figures. The detailed threshold plot is written beside its input.

## Reconstruct the analysis

1. Obtain the [source studies and protein references](docs/DATA.md). Full CysLENS Tables 2 and 3 are required. Confirm their availability and terms with the original authors where needed.
2. Follow the [original pipeline](docs/REPRODUCE.md) for preparation, features, rankings and Biggs validation. The [results guide](docs/RESULTS.md) maps the original release to scripts.
3. Run the [additional analyses](benchmark/README.md). The same chemistry partitions are used for both competition thresholds. The earlier matched-group comparison allowed eligibility to vary.
4. Use the [v7 analysis guide](v7/CysV7/README.md) for the fixed-panel analyses and controls.

The MIT license covers the original software. Cite the study authors and the exact commit you use. Raw data, reconstructed observations, weights, embeddings and individual predictions stay local. The original release is preserved at [v1.0.0](https://github.com/bbgao/CysFragBench/tree/v1.0.0).
