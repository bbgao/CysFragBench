# Reproducing the analysis

Run the commands from the repository root. They are ordinary Python commands, each on one line. A Windows user can run them in PowerShell. For Spyder, set the working directory to the repository root, select the same Python environment and replace the leading `python` on script commands with `%run`.

## 1. Choose an environment

For the tables and figures alone, use [the short procedure](../README.md#inspect-the-paper-results). To rebuild the full benchmark, the recorded development platform was Windows x64 with Python 3.14.7. The [requirements](../requirements.txt) pin the principal numerical and modeling dependencies. Auxiliary reader and plotting versions are ranges where the historical version was unavailable. The [analysis record](../results/Analysis_record.json) contains the environment and original file hashes. This is a selection of direct dependencies, not an exact operating-system image.

Example for Windows PowerShell with Python 3.14 installed

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tests/run.py
```

Use that interpreter in place of `python` below or activate the environment first. For CUDA, install the matching PyTorch 2.11.0 build in the environment before installing requirements. The study GPU build was cu128. The [PyTorch installation selector](https://pytorch.org/get-started/locally/) describes platform choices. Check the interpreter with

```bash
python -c "import sys,torch; print(sys.executable,torch.__version__,torch.cuda.is_available())"
```

The full run processes 28.6 million observations and needs substantial RAM and local disk. For scale, a single original ECFP4 plus window split allocated about 10.9 GiB for sparse entries before model and dataframe overhead. Dense ESM projections add up to 64 nonzero values per row. Run one script at a time. The training programs use CPU threads. CUDA is optional for embedding extraction.

## 2. Obtain the sources and prepare development observations

Follow [DATA.md](DATA.md). The PRIDE download can run separately. If the two CSVs are already in place, the downloader checks their sizes. Input verification checks the human FASTA and four Biggs files against the archived SHA-256 values. The old run did not preserve every raw development workbook digest in its summaries. Newly generated source hashes appear in the local preparation reports.

```bash
python scripts/biggs.py --task download
python scripts/verify_reproduction.py --inputs
python prepare/pipeline.py all --config prepare/config.json
```

The preparation stages are `2021`, `2024` and `merge`. The last stage imports CysLENS and writes `work/prepare/03_merged/`. If running separately, replace `all` with each stage in that order. Use a fresh output directory after a failed extraction. Inspect the stage reports and duplicate audit before training. Preserve original file names and row order. The main files are

| Local file | Contents |
|---|---|
| `compounds.csv` and `compound_aliases.csv` | Isomeric compound identifiers, source aliases and reciprocal pairs |
| `sites.csv.gz` and `site_annotations.csv.gz` | Site identifiers and assay-specific sequence annotations |
| `ml_condition_training.csv.gz` | Eligible measurements before the benchmark's strict labels and final reference validation |

Keep conditions separate. Intermediate competition ratios remain available for overlap checks. The binary benchmark uses CR ≥ 4 for a hit or CR ≤ 1.2 for low competition. It excludes intermediate and missing measurements. The FASTA check requires the reported one-based coordinate to be a cysteine in the correct accession or isoform, with compatible sequence, motif and peptide evidence.

## 3. Check the fold allocation before fitting

```bash
python scripts/reference.py --folds-only --out work/fold_check
```

This writes `compound_folds.csv`, `fold_counts.csv`, `cohort_counts.csv` and `alignment.sha256`. Use the compound ID to assign each retained observation to its test fold. Training uses the other four folds. The original compact compound-to-fold file was unavailable in the summary archives. This script regenerates the assignments using the original allocation routine. It computes a nonchiral Murcko scaffold, pools acyclic compounds, randomizes ties with seed 314, sorts by decreasing observation count and assigns each scaffold to the smallest fold.

The default run checks the archived counts and the combined digest of the fold vector, ordered observations and sparse fragment, warhead and sequence features. The digest covers more than fold membership. A mismatch can reflect row order, versions, sequence changes or differences in chemical featurization. Inspect these before declaring a replication. The `--other-cohort` switch permits software tests with other inputs only. Such runs do not establish reproduction of the paper. The reference training command repeats the allocation and checks in its own folder.

Expected totals are 28,613,318 observations, 21,457 hits and zero shared scaffolds per train/test split. See [fold counts](../results/fold_audit.csv) and [cohort counts](../results/cohort_counts.csv).

## 4. Generate the protein features

```bash
python scripts/embed.py --merged work/prepare/03_merged --fasta inputs/human.fasta --checkpoint-file inputs/esm2_t33_650M_UR50D.pt --device cuda --out work/sites_esm650.npz
python scripts/af_features.py --merged work/prepare/03_merged --fasta inputs/human.fasta --structures inputs/alphafold --release 6 --out work/af_cache_v2
```

Use `--device cpu` if needed. The 21-residue window is encoded during feature construction as 462 binary columns. ESM-2 produces 1,280 values per cysteine at layer 33 with up to 1,022 residues per segment. A Gaussian projection with seed 314 gives 64 columns. AlphaFold features include a mapping indicator, solvent accessibility, secondary structure and local geometry. In the archived benchmark, 54,619 of 60,632 validated sites mapped to structures. Unmapped sites remain in the analysis. The coverage-only comparison uses just the mapping indicator.

## 5. Fit the scaffold benchmark and evaluate rankings

```bash
python scripts/reference.py --jobs 2
python scripts/known_site_all_models.py
python scripts/molfeat_benchmark.py --task run --jobs 8 --reps 1000
python scripts/site_specificity.py --task run --jobs 8 --reps 1000
python scripts/preference.py --task run --extra work/reference --reps 1000
```

The reference script produces all seven ECFP4 arms in a common set of prediction files. The original runs used two directories. The release combines the shared model once. Every fit uses 300 LightGBM iterations, learning rate 0.05, 31 leaves, minimum 30 observations per leaf, L2 coefficient 1 and seed 314. Assay features encode cell line, assay system, log-transformed dose and time. The categorical encoder is fitted in the training fold.

The fragment comparison fits ten representations with the same warhead, window and assay variables. The site comparison reuses two window models and fits the other six combinations of PhysChem16 or ECFP4 plus PhysChem16 with the site representations. The preference analysis evaluates 21 sets of scores. It gives opposing preference directions equal weight and checks reciprocal stereoisomer assignments. There is no separate site-ligandability model.

The primary group is one site, study, condition and held-out fold. Require at least one distinct positive compound in training for that site and at least 25 labeled candidates in the test group. Training evidence can come from a different study or condition. This is a retrospective split without a time ordering. Keep eligible groups with no test hits in the denominator. Success@5 averages the probability of retrieving at least one hit over uniform tie orderings. Paired intervals resample proteins with their groups. Preference challenges additionally report scaffold and crossed resampling.

The reference, known-site and extraction stages need fresh output directories. The Molfeat and site-specificity stages validate their checkpoints against settings and inputs. Leave completed files in place. Do not mix directories from different runs or copy the archived manifests into a new analysis.

## 6. Freeze and score the external screen

```bash
python scripts/biggs.py --task fit --jobs 8 --reps 1000
python scripts/biggs.py --task extract
```

Confirm that `work/frozen_known_v1/FROZEN.json` exists. Extraction uses the two Excel workbooks and both complete PRIDE tables. Check `work/biggs_measured_v2/extraction_manifest.json` before continuing. Create `inputs/biggs/structures.csv` from the template and Supplementary Table 1 as explained in [DATA.md](DATA.md#independent-biggs-screen). Then run

```bash
python scripts/compound_map.py inputs/biggs/structures.csv
python scripts/biggs.py --task score --jobs 8 --reps 1000
```

The six models are fitted on development data only. The primary comparison was fixed before scoring. The external assay uses HEK293T and Jurkat lysates at 50 µM for 60 min. The measured candidate pool comes from peptides that pass quality checks. The strict hit rule requires CR ≥ 4 and −log₁₀(p) ≥ 1.3. The published-threshold sensitivity analysis uses CR ≥ 2 with the same significance rule. Low competition requires CR ≤ 1.2 and exclusion from the reported hit list. Other outcomes remain unlabeled.

Primary validation excludes site–isomeric structure pairs already present in the development input before final label filtering. The frozen analysis requires at least 25 labeled candidates per site and cell line. The broader measured-candidate analyses were performed after scoring and should be described as sensitivity analyses. The original extraction yielded 1,811,519 measurements, of which 162,225 received scores at known sites.

## 7. Rebuild and check the supplementary tables

```bash
python scripts/export_results.py
python scripts/verify_reproduction.py --tables work/rebuilt_tables
python results/check_tables.py
python results/plot_figures.py
```

The exporter reads the completed run directories and writes to a new `work/rebuilt_tables/`. The verifier compares all columns and rows with the archived tables, using relative tolerance 1e-8 and absolute tolerance 1e-10. It exits with an error on disagreement. The last two commands operate on the archived tables so a rerun cannot silently replace the article values. To plot recomputed tables, copy the results directory to a separate location, replace its Additional_files contents with the rebuilt tables and run the plotting script there. Review fixed article labels and denominators if the cohort changes.
