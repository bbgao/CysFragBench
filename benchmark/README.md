# Reproducing the additional analyses

Use the repository root as the working directory and the original [analysis environment](../requirements.txt). Finish [the original workflow](../docs/REPRODUCE.md) first. Use separate Python processes, especially when switching between old Spyder projects. These scripts verify original input hashes. A new UniProt snapshot, file reserialization or a changed embedding cache can fail those checks. Preserve the original files. Full fitting needs the complete local screens and substantial RAM. No original observations are included here.

## What to read

In [results/v5](../results/v5/), open controls.csv for the strict primary comparison. Select study ALL, baseline D, candidate DWE. Rows with an individual study use pooled training. Gygi2021, Gygi2024 and CysLENS_2026 denote Kuljanin, Yang and Singh. Success@5 is mean probability of including at least one hit when selecting five, averaged over score ties. Columns ending in pct are percentages, pp are percentage points. Confidence intervals are pointwise and conditional on fitted scores.

D uses PhysChem16, warhead indicators and assay context. F replaces PhysChem16 with chiral ECFP4. W adds a ±10-residue window, E adds projected ESM-2 and A adds structural features. CAT encodes site identity as a categorical variable. SHUFFLE reassigns the window and embedding together within training strata. ALT changes the projection seed. The earlier one-hot ID and global permutations are separate controls.

| Files | Contents |
|---|---|
| Additional files 15, 16, 19–23 and 34 | Study standardization, fold influence, training history, one-hot IDs, global permutations, ambiguous panels, reversal and repeats |
| similarity.csv, butina.csv, butina_membership.csv | Filtered rankings, cluster-based refits and compound assignments |
| grid12.csv | Four partitions crossed with three learner seeds, six prior runs and six additional runs |
| linear.csv, rank.csv, paired_objectives.csv | Additive logistic, LambdaRank and paired comparisons with binary LightGBM |
| tuned.csv, tuning_choices.csv | Two configurations per outer fold and model. Inner scores are fractions |
| threshold_audit.csv, cr2_verified.csv, threshold_matched_groups.csv | Verified counts, broad cohort, paired change on shared groups and new groups |
| performance.csv | Exploratory Vinogradova KB02/KB05 pair test. Use high 4 and scope unique_sites. Accuracy and interval columns are fractions |

## Site controls and similarity

```bash
python -m unittest discover -s benchmark -p "test_*.py"
python benchmark/run_revision.py --task all --merged work/prepare/03_merged --fasta inputs/human.fasta --esm work/sites_esm650.npz --previous work/molfeat_window_v1 --archive work/site_specificity_v1 --out work/revision_runs_v1 --jobs 8
python benchmark/tanimoto.py --task all --runs work/revision_runs_v1 --merged work/prepare/03_merged --out work/similarity_v5
```

The first model run writes the reference and repeat panels. The second reuses scores and calculates maximum chiral Morgan similarity to training chemistry. Similarity exclusions change the available candidates. Butina clustering below uses distance 0.40 and can still leave close neighbors in different clusters.

## Matched experiments

```bash
python benchmark/run.py --task controls --jobs 8
python benchmark/run.py --task grid --jobs 8
python benchmark/run.py --task butina --jobs 8
python benchmark/run.py --task rank --jobs 8
python benchmark/run.py --task linear --jobs 8
python benchmark/run.py --task tuned --jobs 8
python benchmark/run.py --task cr2 --jobs 8
python benchmark/compare_objectives.py --root work/v5
python benchmark/compare_cr_thresholds.py
```

Each task writes under work/v5 and checks previously saved scores before reuse. Keep the same job count when resuming a task. The compact folds.csv preserves all four compound mappings with numeric scaffold group IDs. The grid combines six new fits per arm and fold with the six archived contrasts in repeats.csv. To verify those six independently compare with work/revision_runs_v1/repeats/paired.csv. The tuned run chooses between two configurations using one inner validation fold, independently per arm. The linear model removes constant terms at scoring.

The CR2 task verifies 240,515 added positives, 261,972 total hits and the original strict endpoint before fitting. The paired script checks both archived study summaries and nested panel counts. It writes work/threshold_comparison_v1/threshold_matched_groups.csv. A matched group fixes study, condition, site and scaffold fold. Unchanged candidate membership is inferred from equal counts under nested rules. The expanded subgroup includes a hit by definition. Neither subgroup is a prospective test. The code cannot recover a missing measurement.

## Exploratory external pair test

Obtain [Vinogradova et al., Cell 2020](https://doi.org/10.1016/j.cell.2020.07.001), supplement mmc4.xlsx containing Table S6, under inputs/Vinogradova2020. Preserve the sheet order. The two structures in the validator were transcribed from Figure 2B. Check them against the publication before reuse. Use the frozen models created by scripts/biggs.py in this checkout.

```bash
python scripts/Vinogradova_audit.py --xlsx inputs/Vinogradova2020/mmc4.xlsx
python scripts/Vinogradova_validate.py
```

The validator rechecks workbook rows and excludes prior site–connectivity pairs. The output is work/KB_validation_v1/performance.csv. This comparison has one fragment pair and cannot measure top-five selection. Follow the source publisher's terms for all inputs.
