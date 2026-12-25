# Data sources and permissions

Download the original files to `inputs/` under the repository root. Keep the original row order, headers, missing values and compound identifiers. Avoid opening and re-saving the large CSV files in Excel. Paths for the development screens are in [config.json](../prepare/config.json) and are resolved from the repository root.

## Development screens

| Source | Download location | Local files and checks |
|---|---|---|
| Kuljanin et al. (2021), internally `Gygi2021` | [Nature Biotechnology](https://doi.org/10.1038/s41587-020-00778-3) · [PMC supplementary materials](https://pmc.ncbi.nlm.nih.gov/articles/PMC8316984/#supplementary-materials1) | Save Supplementary Tables 5, 6, 7 and 8 in `inputs/2021/`. Table 5 is the structure registry. Tables 6–8 contain HCT116, HEK293T and PaTu-8988T live-cell ratios and CV sheets. |
| Yang et al. (2024), internally `Gygi2024` | [Cell Chemical Biology](https://doi.org/10.1016/j.chembiol.2023.11.015) · [PMC supplementary materials](https://pmc.ncbi.nlm.nih.gov/articles/PMC10960705/) | Save Table S2 in `inputs/2024/mmc3.xlsx`. Check for the compound registry and `192library_CRs` worksheet for the HEK293T lysate screen. |
| Singh et al. (2026), internally `CysLENS_2026` | [CysLENS preprint, version 1](https://www.biorxiv.org/content/10.64898/2026.08.26.747357v1) · [DOI](https://doi.org/10.64898/2026.08.26.747357) | Obtain the complete Tables 2 and 3 from the preprint's supplementary materials or authors. Set `inputs/cyslens/Table2.xlsx` and `inputs/cyslens/Table3.csv` or edit the paths and sheet names in the configuration. |

The expected 2021 workbook names, in table order, are

```text
41587_2020_778_MOESM7_ESM.xlsx
41587_2020_778_MOESM8_ESM.xlsx
41587_2020_778_MOESM9_ESM.xlsx
41587_2020_778_MOESM10_ESM.xlsx
```

For CysLENS, Table 2 needs 940 compounds with `Well_rnm_ent`, `Smiles` and the reciprocal library identifiers used for stereoisomer checks. Table 3 needs 45,056 site records, `Uniprot`, `Uniprot_sequence`, `Cysteine` and the 940 compound ratio columns. The extractor accepts CSV and Excel. The source is the A375 lysate screen. A header preview or a file of predicted ligandability scores cannot replace these measurements. A stable public download of both full tables has not been independently confirmed. A full reconstruction requires those tables.

## Protein references

| Resource | Exact selection and local destination |
|---|---|
| [UniProt human proteome UP000005640](https://www.uniprot.org/proteomes/UP000005640) | [Download reviewed FASTA with isoforms](https://rest.uniprot.org/uniprotkb/stream?format=fasta&includeIsoform=true&query=%28proteome%3AUP000005640%29%20AND%20%28reviewed%3Atrue%29) to `inputs/human.fasta`. Preserve isoform suffixes. |
| [AlphaFold DB bulk downloads](https://alphafold.ebi.ac.uk/download) | Select the human proteome, model release **6**, monomer PDB format. Extract the tar archive beneath `inputs/alphafold/`. Keep the original `AF-<accession>-F<n>-model_v6.pdb.gz` or `.pdb` names. The reader searches recursively. |
| [Meta ESM-2](https://github.com/facebookresearch/esm#available-models) | Save the original [650M, 33-layer fair-esm checkpoint](https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt) as `inputs/esm2_t33_650M_UR50D.pt`. The loader expects the original PyTorch format. Load only a trusted checkpoint. |

The study FASTA was saved on 23 November 2026. Its SHA-256 is `d0100c8da86ebcb4d0d05417c34c14d835f87ea87bdf1eaf18003af366ef9b33`. The live UniProt endpoint changes. Check [previous releases](https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/) if it differs. The original file name and digest are recorded, but a date alone cannot identify an exact UniProt release. Use the same FASTA for feature extraction, training and validation. A newer proteome or model version can change the cohort and therefore the split.

## Independent Biggs screen

Use the [Biggs et al. (2025) article](https://doi.org/10.1038/s41467-024-55057-5) or its [open full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11697256/). Under Supplementary information, obtain the PDF containing Supplementary Table 1 and the two Excel workbooks below. Keep the 2024 identifiers in the file names.

| Destination under `inputs/biggs/` | Role |
|---|---|
| `41467_2024_55057_MOESM3_ESM.xlsx` | Reported engagement calls |
| `41467_2024_55057_MOESM6_ESM.xlsx` | Sample design and screen conditions |
| [PRIDE/ELB00105_peptide_intensities.csv](https://ftp.pride.ebi.ac.uk/pride/data/archive/2024/11/PXD054127/ELB00105_peptide_intensities.csv) | HEK293T peptide measurements |
| [PRIDE/ELB00106_peptide_intensities.csv](https://ftp.pride.ebi.ac.uk/pride/data/archive/2024/11/PXD054127/ELB00106_peptide_intensities.csv) | Jurkat peptide measurements |

The two CSVs come from [PRIDE PXD054127](https://www.ebi.ac.uk/pride/archive/projects/PXD054127) ([ProteomeXchange record](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD054127)). The download command in the [run guide](REPRODUCE.md) retrieves them automatically. The reported hits alone do not define the candidate pool. Download the complete intensity tables.

After extraction, copy `work/biggs_measured_v2/compound_map_template.csv` to `inputs/biggs/structures.csv`. Match the 80 PP identifiers to the **original SMILES strings** in Supplementary Table 1. Keep each identifier in `compound_number` and enter its string in `smiles`. Remove PDF line wraps and leave unspecified stereochemistry unspecified. Do not re-canonicalize the strings before verification. The [map verifier](../scripts/compound_map.py) compares a single SHA-256 for the sorted identifier–SMILES pairs with the study transcription. It also counts unspecified stereochemical elements. This is a manual transcription step. An equivalent structure with different SMILES spelling will fail the exact transcription check.

## Access and reuse status

| Input | What the source establishes | Remaining limitation |
|---|---|---|
| Kuljanin and Yang supplementary workbooks | Article and supplementary-material records are linked above. | A separate open redistribution license for these exact files has not been verified. Obtain them from the providers and consult their terms. |
| Singh Tables 2–3 | The preprint states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). | Availability and separate rights for both complete files remain unconfirmed. |
| Biggs article and supplements | The article states CC BY 4.0, subject to exceptions in credit lines. | Check any third-party credit lines in the supplement before reuse. |
| PRIDE PXD054127 | The accession and study are publicly indexed. | The deposit-specific license was not confirmed. Check its metadata before redistribution. |
| UniProtKB and AlphaFold DB human models | [UniProt terms](https://www.uniprot.org/help/license) and [AlphaFold terms](https://alphafold.ebi.ac.uk/download) specify attribution under CC BY 4.0 for these resources. | Preserve attribution, source identifiers and versions. |
| ESM-2 | The [fair-esm code](https://github.com/facebookresearch/esm/blob/main/LICENSE) uses MIT. Meta's [650M model card](https://huggingface.co/facebook/esm2_t33_650M_UR50D) lists MIT. | The code uses the original fair-esm checkpoint. No weights are distributed here. |

This repository contains original code and benchmark summaries. An accessible article or download does not automatically grant permission to redistribute every file it references.

## T-cell pair comparison

Use the original Table S6 workbook and the [pair-test instructions](../benchmark/README.md#exploratory-external-pair-test).
