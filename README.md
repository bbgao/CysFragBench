# CysFragBench

CysFragBench benchmarks how well computational models rank covalent fragments for a cysteine with prior experimental evidence of ligandability.

The central question is practical. If a chemist can test only five fragments at a given cysteine, how often does information about the site help recover a hit?

## Benchmark design

- **Fragment representations** include chiral Morgan fingerprints, physicochemical descriptors and warhead indicators.
- **Site representations** include a validated cysteine-centered sequence window, ESM-2 residue embeddings and AlphaFold-derived structural features.
- **Matched controls** use the same fragment features and assay context without protein features.
- **Evaluation** measures top-five hit recovery within each site, changes in fragment preference across sites and stereoisomer discrimination. Scaffold-separated cross-validation and an independent chemoproteomic screen address different aspects of generalization.

## Data sources

The development screens are from [Kuljanin et al.](https://doi.org/10.1038/s41587-020-00778-3), [Yang et al.](https://doi.org/10.1016/j.chembiol.2023.11.015) and [Singh et al. (CysLENS preprint)](https://doi.org/10.64898/2026.08.26.747357). The external screen is from [Biggs et al.](https://doi.org/10.1038/s41467-024-55057-5).

## Release status

The benchmark is in preparation. Code, data preparation instructions and reproducibility materials are pending.

## License

The [MIT License](LICENSE) applies to original software in this repository. Third-party datasets, model weights and other external resources remain subject to their respective terms.
