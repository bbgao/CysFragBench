# CysFragBench v7 follow-up analyses

**Version 7 correction.** The manuscript uses all four combinations after verification against the cached scores. The supplied report7.py keeps both training score sets separate. If you have the older cache, run `python repair_threshold_v7.py --run D:/cysteine/CysInteraction_AF/review_v7` to regenerate the threshold table without training. No repair is needed for fresh runs with this code. The example commands below apply to new runs. Use a new --out folder if review_v7 already exists. The archived run used 16 threads.

This folder extends the version 6 benchmark at previously engaged cysteines. Keep your existing scripts, reference files and run directories. The new code writes to a separate review_v7 directory. It uses the archived scaffold folds. No AlphaFold extraction, ESM-2 inference, Molfeat installation, GPU or Biggs refit is required.

## Run in Spyder on Windows

Extract the entire CysV7 folder into D:/cysteine/CysInteraction_AF/. Make sure run_v7.py sits directly inside CysV7 with its siblings. Use your existing benchmark interpreter. requirements.txt records the manuscript versions. To install dependencies in a separate compatible environment if needed, use %pip install -r requirements.txt from CysV7 and restart that kernel. Use Python 3.11 or newer with compatible wheels.

Run one line at a time in the IPython console. Spyder_commands.txt contains the same commands.

    %cd D:/cysteine/CysInteraction_AF/CysV7
    %run run_v7.py --task selftest
    %run run_v7.py --task status
    %run run_v7.py --task check --jobs 8
    %run run_v7.py --task pilot --jobs 8
    %run run_v7.py --task all --jobs 8 --repeats 10
    %run read_results.py

1. selftest uses synthetic data in a temporary directory and fits small LightGBM models. Look for PASS. The resulting numbers have no scientific meaning.
2. status lists paths. Only revision_runs_v1 is optional.
3. check reads the entire raw ratio table, verifies hashes, reconstructs both panels and checks the availability of older scores. Expect 33,084,458 validated measurements, 28,613,318 strict labels with 21,457 positives and 28,853,833 broader labels with 261,972 positives. Proceed after "Check passed".
4. pilot runs the five baseline and control arms on fold 0 with the full training set for that fold. It verifies the original strict D and DWE results. Proceed after "Completed pilot". The pilot can take considerable time.
5. all uses completed checkpoints and updates review_v7/v7_summary.zip after each completed analysis. Read tasks.txt in that archive to check completeness. The five required tasks are measured, threshold, warhead, series and shuffle. The pilot alone is insufficient. read_results.py displays selected results from the archive.
6. For sharing, use v7_summary.zip. It includes aggregates, run settings and checkpoint metadata. Keep the large local and cache directories on your computer for resumption. The input and fitted data are excluded from the summary.

## Inputs and restarting

The default root is D:/cysteine. Supply --root to change it. The following paths are relative to that root. Flags override individual paths.

- --merged ML_merged_v1/03_merged contains compounds.csv, site_annotations.csv.gz and ml_condition_training.csv.gz
- --fasta reference/uniprotkb_proteome_UP000005640_AND_revi_2026_11_23_with_isoforms.fasta
- --esm CysInteraction_AF/sites_esm650.npz
- --runs CysInteraction_AF/revision_runs_v1 may contain earlier measured predictions under fits/reference
- --out CysInteraction_AF/review_v7 holds all new run files. For a custom output, use %run read_results.py --zip "D:/path/to/v7_summary.zip"

This is a replication extension for the original five input files. It checks byte-level hashes in expected.json. A re-exported table or recompressed archive may fail even with equivalent contents. Restore the original file if a hash differs. A missing legacy folder is fine. Verified older measured arrays can supply D, DW and DWE where available. Otherwise these arms are fitted. --no-reuse disables older runs only. V7 also checks archived group counts, hit counts and reference success rates. Investigate mismatches before interpreting results.

Run one task at a time. Keep the PC awake and allow ample RAM and disk. Eight jobs means eight CPU threads per fit. The default full run requests up to 85 fold fits before reuse. It may take many hours. The script prints progress every 25 trees and checkpoints each arm after scoring. Repeating the same command resumes completed arms. An interrupted fit restarts from tree 1. Keep the same jobs, inputs, software and code. To change these, choose a fresh --out. Leave earlier work intact. For a partial archive use --task summarize. This bundles completed reports without training. The --repeats flag sets the number of shuffle seeds. Increase it to extend the existing series. The separate --reps flag sets protein bootstrap replicates, default 1000.

## Scientific design

Each group is a study, assay condition, held-out fold and cysteine site. Every site must have at least one distinct hit compound at CR >= 4 in the training folds. This criterion stays fixed even for broader training. No test hit is required. Each group has equal weight. Success@5 is the probability that at least one of the five selected compounds meets the evaluation threshold. The code integrates uniformly over exact ties at the boundary. Random selection uses the hypergeometric probability without replacement.

- Panel I uses at least 25 labeled compounds, with CR <= 1.2 or CR >= 4. It reproduces the strict benchmark with 47,032 groups.
- Panel III uses at least 25 measured compounds regardless of their CR, giving 58,574 groups. It avoids selecting candidates by their measured CR. Measurement availability itself can still be selective. A measurement below the specified endpoint does not count as a recovered hit. Training negatives always require CR <= 1.2.
- D uses PhysChem16, warhead flags and assay context. DW adds the 21-residue validated local window. DE adds only the fixed 64-column projection of ESM-2 to D. DWE adds both. CAT adds a categorical site identifier to D. All use LightGBM with the same fixed settings.
- In paired.csv the contrast is candidate minus baseline. Rates ending in _pct use percent. Differences and intervals ending in _pp use percentage points. The paired percentile bootstrap samples proteins with replacement and retains their groups. Results are conditional on the trained models, split and sampled permutations. These are exploratory sensitivity analyses. They do not establish transfer to unseen sites.
- Study identifiers CysLENS_2026, Gygi2021 and Gygi2024 correspond to Singh, Kuljanin and Yang in the manuscript.

## Reports by task

1. measured compares the five arms on each panel by study. Start with reports/measured/paired.csv. DW to DWE isolates the incremental ESM-2 contribution. DE to DWE isolates the local window. CAT to DWE compares site identity with true features. folds.csv gives fold-specific net expected successes. coverage.csv reports denominators.
2. threshold keeps the exact same Panel III rows, groups and training-derived prior eligibility. In reports/threshold/paired.csv the first letter identifies the analysis cell. A trains at 4 and evaluates at 4. B trains at 4 and evaluates at 2. C trains at 2 and evaluates at 4. D trains at 2 and evaluates at 2. The suffix D denotes the chemistry control and DWE the sequence model. For example, A_DWE to C_DWE measures refitting at fixed CR4 evaluation. A_DWE to B_DWE changes the endpoint with predictions fixed. A_gain to C_gain measures the refitting effect on the DWE minus D advantage. The last interaction contrast subtracts the refitting effect at CR4 from that at CR2. Compare coverage.csv across endpoints.
3. warhead reranks separately within chloroacetamide and acrylamide-family SMARTS matches with at least 25 candidates per class. Classes can overlap. These are within-class comparisons under the original training regime.
4. series removes each scaffold in turn from test candidates and reranks. A scaffold is a proxy for a series. In deletions.csv compare same_groups_before_pp with after_pp for groups retaining at least 25 candidates. Positive loss_pp indicates attenuation. cumulative.csv removes the top 1, 3 or 5 individually influential scaffolds together when that many have positive losses. These are outcome-selected descriptions. Training is unchanged. Join local/chemistry.csv to chemical_audit.csv by compound_id to identify the scaffold corresponding to each numerical series.
5. shuffle reassigns the window and ESM-2 jointly, using the same mapping in training and testing. Blocks use training study membership and distinct training hit counts of 0, 1, 2–4 or >=5. Only singleton blocks keep the original assignment. Identical feature vectors are checked directly. The first seed is 1701 plus fold number. Each new repeat adds 100. The learner seed remains 314. In retention.csv, both_same counts unchanged feature pairs. Use fold=pooled to avoid double counting. sites_ever_affected counts unique sites meeting the criterion in at least one fold. affected_site_folds counts assignments at the site-by-fold level. In paired.csv, changed requires a real change to at least one feature block for that seed. changed_every_seed uses a common subset across all seeds. shuffle_mean is each group's mean success across repeated fits. The shuffle_mean to DWE comparison estimates the advantage of assigning correct features. spread.csv shows between-seed variability for all eligible groups.

## Existing version 6 evidence

The four CSVs in archive_summary were computed from the version 6 supplementary ZIP and are separate from the new runs. panels_v6.csv gives the three existing panels by study. Panel II retains the strict eligible groups and expands their candidate lists. biggs_strict_pairs.csv, biggs_recovery.csv and butina_overlap.csv summarize the archived paired outcomes, endpoints and overlap. A registry match alone does not demonstrate that a compound contributed a training measurement. To regenerate these four files only, supply the actual location of your version 6 supplement.

    %run archive_checks.py --zip "D:/cysteine/Cysteine_fragment_support_v6.zip"

The source code adapts CysFragBench's revision and v4 routines. The included fold mapping and reference checks derive from the archived study. The source screens, FASTA and ESM vectors are separate inputs.
