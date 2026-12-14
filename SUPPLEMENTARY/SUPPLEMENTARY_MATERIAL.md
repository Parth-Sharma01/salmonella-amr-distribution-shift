# Supplementary Material (v5)

**Title:** *Evaluating the Transferability of Genomic Antimicrobial-Resistance Prediction Across Evolutionary and Geographic Shifts in Salmonella enterica*

## Supplementary Tables Index (`research_final_v5/tables/`)
- **Table S1:** `dataset_integrity_final.csv` & `selection_bias_final.csv` (972 kept vs. 510 excluded with Fisher exact ORs & Wilson 95% CIs).
- **Table S2:** `paired_model_comparisons_v5.csv` (MLST-cluster paired bootstrap for CV splits; Paired DeLong for USA holdout; BH-FDR).
- **Table S3:** `partial_spearman_corrected_v5.csv` (Rank-based partial Spearman across cosine, Euclidean, and Manhattan distances with 15-clade bootstrap & permutation tests).
- **Table S4:** `blacarb_duplication_audit_v5.csv` & `determinants_dedup_v5.csv` (31-mer overlap audit & deduplicated gene-family associations).
- **Table S5:** `kmer_contig_localisation_v5.csv` (Contig-level *tet*-contig vs. background-contig enrichment across 423 resistant assemblies).
- **Table S6:** `ablation_fair_v5.csv` (5-way determinant-plus-5-mer ablation including `RegTuned` and `PCA20`).
- **Table S7:** `loco_forensic_v5.csv` (Forensic confusion matrix & predicted-probability distributions for LOCO Australia, UK, and USA).
