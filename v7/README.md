# CysFragBench manuscript version 7

The main comparison ranks new scaffolds at cysteines with at least one training hit at CR ≥ 4. The strict panel includes high and low competition measurements. The all-measured panel includes intermediate measurements as candidates. For both panels eligibility requires at least 25 candidates.

## Check reported results without model fitting

Install the dependencies in the root requirements-results.txt with Python 3.11 or later. From the repository root run

```bash
python v7/check_v7.py
python v7/CysV7/test_threshold_cache.py
python v7/CysV7/repair_threshold_v7.py --selftest
python benchmark/plot_paper.py
python v7/Figures/plot_v7.py
python v7/Figures/plot_scaffold_sensitivity.py
python v7/Figures/plot_external_v7.py
```

The first script checks the aggregate results, denominator consistency, estimates by fold, assignment counts, source checksums and threshold contrasts. The second compares 160 synthetic group outcomes against exhaustive enumeration of tied choices. The older plotting script writes Figure 1 and a historical matched-group plot to work/figures_v5. The three v7 plotting scripts write Figures 2 and 4, Figure 3 and Figure 5 to v7/Figures.

## Result files

Table_1_source.csv and Table_2_source.csv contain unrounded values. The [extended methods](Extended_Methods.md) follow the manuscript reference numbering. See [source references](Reference_links.csv). The numbered [CSV files](Tables/Additional_files/) match supplementary tables 38–48.

| Tables | Analysis |
| --- | --- |
| 38–40 | Paired success, panel coverage and fold contributions |
| 41–43 | Reassigned sequence comparisons, unchanged features and between-seed variation |
| 44 | Rankings within the two warhead classes |
| 45–46 | Single and cumulative test scaffold exclusions |
| 47–48 | Coverage and all 80 fixed-panel threshold contrasts |

The letters A, B, C and D identify training/evaluation cutoffs of 4/4, 4/2, 2/4 and 2/2. The D suffix indicates the chemistry and assay control. DWE adds the local window and projected ESM-2 representation. Table 48 includes the verified 2/4 cell and all associated comparisons. The original reporting script reused temporary names and duplicated 4/2 estimates in 2/4. Recomputing from saved predictions restored 32 rows and left 48 rows unchanged. See Run_metadata/threshold_repair.txt for both checksums. The original run metadata references the pre-correction code and report. The published code uses the same verified threshold calculation for fresh fits and repairs.

## Rebuild from study inputs

Use the [data guide](../docs/DATA.md), [preparation guide](../docs/REPRODUCE.md) and [follow-up instructions](CysV7/README.md). CysV7/folds.csv records scaffold assignments. The original run used 16 threads, 300 trees, five folds, ten mappings and 1,000 bootstrap samples. Source file checks require the original versions. Aggregate checks are independent of the source studies and do not validate the original extraction or refit the models. Model weights, raw study files and individual predictions are excluded.
