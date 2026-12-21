# Results and provenance

The [supporting tables](../results/Additional_files/) retain their manuscript numbering. See the [data dictionary](../results/Data_dictionary.txt) for labels and units. Each row in a table is a result of the analysis. No original screen matrices, development observations, external peptide intensities or per-observation scores are included.

| Additional file | Content | Reconstruction source |
|---|---|---|
| 1 | Warhead indicators and SMARTS | [cys_core.py](../scripts/cys_core.py) |
| 2 | Ten fragment representations and random ranking | [molfeat_benchmark.py](../scripts/molfeat_benchmark.py) |
| 3 | Site-feature model metrics by fold and study | [site_specificity.py](../scripts/site_specificity.py) |
| 4 | Paired top-five comparisons by fold | [site_specificity.py](../scripts/site_specificity.py) |
| 5 | Global AP, within-group AP, Success@5 and reversal accuracy | [export_results.py](../scripts/export_results.py) from site-specificity outputs |
| 6 | Rankings at different budgets in the fixed panel | [site_specificity.py](../scripts/site_specificity.py) |
| 7 | Paired changes by study and amount of training evidence | [site_specificity.py](../scripts/site_specificity.py) |
| 8 | Seven ECFP4 comparisons and random ranking | [reference.py](../scripts/reference.py) and [known_site_all_models.py](../scripts/known_site_all_models.py) |
| 9 | Reversal discrimination and stability intervals | [preference.py](../scripts/preference.py) |
| 10 | Stereoisomer comparisons and uncertainty | [preference.py](../scripts/preference.py) |
| 11 | Frozen and expanded external analyses | [external_audit.py](../scripts/external_audit.py) |
| 12 | Paired external Success@5 changes | [biggs.py](../scripts/biggs.py) |
| 13 | First strict hit rank by site and cell line in the measured panel | [external_audit.py](../scripts/external_audit.py) |
| 14 | External coverage at different overlap exclusions | [biggs.py](../scripts/biggs.py) |

[plot_figures.py](../results/plot_figures.py) draws [Figure 1](../results/Figures/Figure_1.svg) from file 7, [Figure 2](../results/Figures/Figure_2.svg) from files 9–10 and [Figure 3](../results/Figures/Figure_3.svg) from file 13. The [graphical abstract](../results/Figures/Graphical_abstract.svg) uses files 5 and 11. The script also exports PNG and PDF versions of the main figures.

## Interpreting the record

[Analysis_record.json](../results/Analysis_record.json) preserves the original versions, settings, source hashes and links among archived runs. The code hashes refer to the programs used for those runs. The repository consolidates shared functions, unifies reference scoring, adds a fold check, removes pilot and unused model branches and changes paths. Those edits change source hashes. Recompressed gzip files can also differ at the byte level. The combined alignment digest is a separate check of the ordered features, labels and splits.

[fold_audit.csv](../results/fold_audit.csv) records the original agreement between the refitted chiral ECFP4 window model and its reference scores. The maximum absolute difference was zero in all five folds. [cohort_counts.csv](../results/cohort_counts.csv) records attrition from input rows through label filtering and sequence validation. The `ALL` rows pool observations or ranking groups as indicated in the dictionary. Study-specific rows evaluate subsets of the same fitted models.

## Release checks and limits

The code was exercised on a reduced 18,487-observation, three-fold test with precomputed example embeddings and a mock structure cache. The repeated ECFP4 scores agreed across all three folds. The six frozen models were exercised with synthetic external measurements. Separate tests cover a discordant stereoisomer example and tie handling. These are software checks only.

The 14 tables were reconstructed and compared with the article files from the original archived summaries, using the reported reference AP values for file 8 and the archived external group audit for files 11 and 13. Figure generation and aggregate checks also ran independently of the raw screens. The full data preparation, embedding and five-fold fits were not repeated for this release. Full replication still depends on the exact inputs described in the [input guide](DATA.md).
