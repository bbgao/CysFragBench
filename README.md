# CysFragBench

**Benchmarking molecular and protein representations for ranking covalent fragments at ligandable cysteines**

If a cysteine has already been engaged by a fragment, does information about the site help a chemist choose five more fragments to test?

![Matched comparisons of fragment rankings in development and external screening](results/Figures/Graphical_abstract.svg)

In five scaffold folds, adding the local sequence window and ESM-2 to the PhysChem16 control raised top-five success from **5.241% to 5.495%** across 47,032 eligible groups. This amounts to about 2.54 additional successful groups per 1,000. The gain did not carry over to the primary Biggs evaluation. The site-aware model recovered a hit in 4 of 1,917 groups and the control in 5. Only 7 groups contained a strict hit.

Success@5 counts groups with a hit among five selections. Global average precision and the fraction of individual selections that are hits answer different questions. These results describe retrospective rankings under the measured conditions.

## Inspect the paper results

The [14 supplementary tables](results/Additional_files/), [data dictionary](results/Data_dictionary.txt), [analysis record](results/Analysis_record.json) and [figures](results/Figures/) can be read without downloading any study data. To check the reported totals and regenerate the figures, run from the repository root in a Python environment.

```bash
python -m pip install -r requirements-results.txt
python results/check_tables.py
python results/plot_figures.py
```

## Rebuild the benchmark

1. Follow the [input guide](docs/DATA.md) for study supplements, protein references, access conditions and file names.
2. Follow the [reproduction guide](docs/REPRODUCE.md) to reconstruct observations and fold assignments, fit LightGBM, evaluate site-specific rankings, freeze models and score the external screen.
3. Use the [results index](docs/RESULTS.md) to trace a figure or table to its script and compare a new run with the archived values.

The [preparation code](prepare/) and [analysis code](scripts/) cover the manuscript analyses. Raw screens, reconstructed observation tables, structure files, embeddings, trained weights and row-level predictions stay local. The [fold audit](results/fold_audit.csv) provides counts. The [split script](scripts/reference.py) reconstructs the compound assignments and checks a combined fingerprint of folds, observations and features.

## Scope and reuse

The primary analysis ranks measured candidates for sites with a training hit. It does not estimate whether an arbitrary cysteine is ligandable. A held-out scaffold can be tested against a protein seen in training. The Biggs analysis excludes previously measured site–structure pairs, with stricter overlap checks reported separately.

The [MIT license](LICENSE) covers original software here. Each external input retains its own terms. See [data sources and permissions](docs/DATA.md) before redistribution. To cite this version, record the full Git commit ID alongside the manuscript title. The source studies should also be cited individually.
