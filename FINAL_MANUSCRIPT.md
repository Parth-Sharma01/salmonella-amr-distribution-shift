# Evaluating Genomic Antimicrobial-Resistance Prediction Under Lineage and Geographic Shifts in *Salmonella enterica*

**Authors:** Parth Sharma¹, Vandana Guleria²*  
**Affiliation:** ¹School of Bioengineering and Food Technology, Shoolini University, Solan, Himachal Pradesh, India  
**Corresponding author:** Dr. Vandana Guleria (vandanaguleria22@gmail.com)

---

## Abstract

**Background:** Whole-genome k-mer machine-learning (ML) models are widely explored for antimicrobial resistance (AMR) prediction, yet random cross-validation may place clonally related isolates across partitions, overstating generalisability.

**Objective:** To evaluate genomic AMR prediction under lineage, genomic-similarity, and geographic shifts in *Salmonella enterica*.

**Methods:** Laboratory-measured BV-BRC records were curated for tetracycline (n = 972; 423 resistant, 549 susceptible), ampicillin (n = 551), and chloramphenicol (n = 544); ciprofloxacin (10 resistant) was excluded as underpowered. Normalised 5-mer profiles (1,024 features) were evaluated across six balanced models and a custom 31-mer resistance-determinant comparator using random, MLST-lineage, cosine-similarity, leave-one-country-out (LOCO), and internal geographic holdout splits, with MLST-cluster paired bootstraps and paired DeLong tests.

**Results:** Included tetracycline genomes were USA- and *S. Typhimurium*-enriched relative to excluded records (52.26% vs. 0.59% USA origin; OR = 185.03). For tetracycline, LR_L2 AUC decreased from 0.9564 under random cross-validation to 0.9012 under MLST-lineage validation and 0.9071 in the internal USA holdout (n = 508), where Random Forest achieved 0.8086 (difference = 0.0985; FDR-adjusted p = 3.60 × 10⁻⁶). The custom 31-mer comparator achieved MCC = 0.99 for tetracycline in this holdout. On chloramphenicol MLST-lineage validation, the LR_L2 versus Random Forest difference (0.7895 vs. 0.7008) was non-significant (FDR-adjusted p = 0.348). Under Australia LOCO evaluation (n = 197; 12 resistant), Random Forest AUC was 0.1245 versus 0.7414 for LR_L2.

**Conclusion:** Random cross-validation alone may overstate genomic AMR model generalisability. Geographic and lineage-aware validation should accompany genomic AMR prediction claims, and results should be read in light of the USA-enriched dataset.

**Keywords:** antimicrobial resistance; *Salmonella enterica*; genomic machine learning; population-structure confounding; probability calibration; k-mer stability

---

## 1. Introduction

Antimicrobial resistance (AMR) is a major threat to global public health, clinical therapeutics, and food-safety surveillance (Zhang et al. 2022; European Food Safety Authority 2018). Rising resistance among zoonotic and foodborne bacteria erodes empirical treatment options, increases hospitalization duration and healthcare costs, and complicates outbreak containment across interconnected human, animal, and environmental reservoirs (Zhang et al. 2022; European Food Safety Authority 2018). *Salmonella enterica* is among the most consequential foodborne pathogens worldwide, encompassing more than 2,600 recognized serovars that occupy diverse animal, agricultural, and clinical niches and exhibit markedly different population structures, host ranges, and transmission dynamics (Andino and Hanning 2015; Alikhan et al. 2018). While non-typhoidal *S. enterica* infections are often self-limiting, invasive or severe cases—particularly in immunocompromised patients, infants, and the elderly—require prompt antimicrobial therapy, making accurate resistance surveillance essential for both clinical management and public health policy (Zhang et al. 2022; European Food Safety Authority 2018; Andino and Hanning 2015).

Resistance to front-line and agricultural antimicrobials in *S. enterica*—including tetracyclines, beta-lactams, and phenicols—is frequently mediated by acquired resistance determinants carried on plasmids, transposons, integrons, and other mobile genetic elements (Johansson et al. 2020; Baker et al. 2024; Krawczyk et al. 2018). Horizontal gene transfer enables these determinants to disseminate across distinct bacterial lineages and geographic regions, although their local prevalence is often shaped by regional antimicrobial usage, agricultural practices, and clonal expansion of successful serovars such as *S. Typhimurium* (Andino and Hanning 2015; Alikhan et al. 2018; Krawczyk et al. 2018). By contrast, reduced susceptibility to fluoroquinolones commonly arises through chromosomal point mutations in quinolone resistance-determining regions (Zankari et al. 2017), illustrating that distinct drug classes can exhibit fundamentally different evolutionary and genomic signatures.

Although conventional phenotypic antimicrobial susceptibility testing (AST) remains the clinical reference standard, whole-genome sequencing (WGS) has become central to national and international AMR surveillance because it enables simultaneous characterization of serovar, multilocus sequence type (MLST), outbreak relatedness, and resistance determinants from a single assay (Jolley et al. 2018; Achtman et al. 2012; Davis et al. 2019; Olson et al. 2022). As public repositories such as BV-BRC (formerly PATRIC) accumulate tens of thousands of paired bacterial genomes and AST records, machine learning (ML) models trained directly on genomic sequences have been increasingly proposed to predict AMR phenotypes at scale (Hu et al. 2024; Lüftinger et al. 2021; Nguyen et al. 2020; Ren et al. 2022; Li et al. 2026; Khaledi et al. 2020; Pataki et al. 2020; Yasir et al. 2022; Babirye et al. 2024). However, deploying such models across heterogeneous surveillance settings requires rigorous evidence that their predictive accuracy reflects transferable resistance biology rather than dataset-specific artifacts (Hu et al. 2024; Lüftinger et al. 2021; Elseifi et al. 2026).

### 1.1 Literature Review

Computational prediction of AMR phenotypes from WGS data generally follows two complementary paradigms. The first relies on deterministic matching against curated databases of known resistance genes and point mutations, exemplified by ResFinder, PointFinder, AMRFinderPlus, and the Comprehensive Antibiotic Resistance Database (CARD) (Alcock et al. 2023; Florensa et al. 2022; Zankari et al. 2017; Feldgarden et al. 2021; Feldgarden et al. 2019). These rule-based pipelines offer high interpretability and strong concordance with known resistance mechanisms, but they depend on database completeness and curated breakpoint rules. The second paradigm uses supervised machine learning (ML) trained on alignment-free *k*-mer profiles, pangenome gene-presence matrices, or variant features to predict resistance phenotypes directly from sequence data (Hu et al. 2024; Lüftinger et al. 2021; Nguyen et al. 2020; Ren et al. 2022; Li et al. 2026; Khaledi et al. 2020; Pataki et al. 2020; Yasir et al. 2022; Babirye et al. 2024). Alignment-free *k*-mer representations are particularly attractive because they require neither reference-genome alignment nor prior gene annotation, allowing models to capture both known resistance loci and potential flanking or accessory genomic signals (Nguyen et al. 2020; Khaledi et al. 2020; Pataki et al. 2020; Yasir et al. 2022; Babirye et al. 2024).

Despite widespread reports of high cross-validation area under the receiver operating characteristic curve (ROC AUC) for *k*-mer-based AMR models across diverse bacterial pathogens (Nguyen et al. 2020; Khaledi et al. 2020; Pataki et al. 2020; Yasir et al. 2022; Babirye et al. 2024), a growing body of methodological literature cautions that standard random cross-validation can substantially overstate real-world generalization (Hu et al. 2024; Lüftinger et al. 2021; Elseifi et al. 2026; Cabitza et al. 2021; Alikhan et al. 2018; Didelot and Wilson 2015; Ladner and Sahl 2023; Forsberg et al. 2014). Bacterial populations are strongly structured by clonal reproduction, homologous recombination limits, and ecological host restriction. When isolates are randomly partitioned into training and test sets, closely related strains from the same multilocus sequence typing (MLST) clonal complex or outbreak cluster appear in both partitions (Hu et al. 2024; Lüftinger et al. 2021; Didelot and Wilson 2015). Under these conditions, high-dimensional *k*-mer models can achieve impressive discrimination by memorizing lineage-specific genomic backgrounds—core-genome polymorphisms, prophages, or plasmid backbones—that correlate with resistance prevalence in a given sampling frame rather than learning transferable causal resistance determinants (Hu et al. 2024; Elseifi et al. 2026; Ladner and Sahl 2023; Forsberg et al. 2014).

This vulnerability becomes especially acute under geographic and temporal distribution shifts. Public genomic repositories such as BV-BRC (formerly PATRIC) aggregate isolates contributed by heterogeneous surveillance programs, research studies, and clinical laboratories (Jolley et al. 2018; Achtman et al. 2012; Davis et al. 2019; Olson et al. 2022). Consequently, geographic regions differ not only in the prevalence of resistant isolates, but also in serovar composition, dominant MLST lineages, mobile genetic element backbones (such as *tet(A)* versus *tet(G)* or *blaCARB* versus *blaCMY*), and AST testing standards (Johansson et al. 2020; Baker et al. 2024; Alikhan et al. 2018; Krawczyk et al. 2018). Furthermore, evaluating models solely with rank-based metrics such as ROC AUC can mask severe threshold-dependent classification failures—captured by the Matthews correlation coefficient (MCC)—as well as probability miscalibration when target prevalence or lineage composition shifts between training and deployment populations (Elseifi et al. 2026; Chicco and Jurman 2023; Chicco et al. 2021).

**Research Gap:** Although prior studies have demonstrated that population structure confounds bacterial genome-wide association and ML-based AMR prediction (Hu et al. 2024; Lüftinger et al. 2021; Elseifi et al. 2026), few systematic evaluations have jointly quantified how repository accession selection bias, MLST-lineage turnover, genomic-similarity clustering, regional resistance-determinant partitioning, and target-prevalence shifts interact across multiple antibiotics and distinct model families in *S. enterica*. In particular, it remains unclear to what extent linear regularized models and nonlinear tree ensembles differ in their susceptibility to lineage memorization, probability miscalibration, and minority-class collapse when evaluated across leave-one-country-out (LOCO) and leave-one-serovar-out (LOSO) shifts.

This study addresses a central question: Do generic genomic sequence features provide transferable resistance signal beyond known resistance determinants when tested across evolutionary and geographic shifts in *S. enterica*? Specifically, we evaluate (1) how conventional random cross-validation compares with MLST-lineage, cosine-similarity, leave-one-serovar-out (LOSO), leave-one-country-out (LOCO), and internal USA holdout splits across tetracycline, ampicillin, and chloramphenicol; (2) whether L2-regularized logistic regression and random forest models differ in discrimination, MCC, and probability calibration under distribution shift; and (3) whether regional turnover of specific resistance determinants and repository selection bias explain *k*-mer model instability.

---

## 2. Materials and Methods

### 2.1 Study design and provenance

The study architecture is shown in **Figure 1**. All analyses used fixed random seed 20261122 and SHA-256 verification. Geographic holdout analyses excluded isolates with missing country metadata, and grouped cross-validation used StratifiedGroupKFold with shuffling enabled (random state 20261122). Because no dated protocol was preregistered, all analyses are exploratory.

**Fig. 1** Study architecture for evaluating genomic AMR prediction under lineage and geographic shifts

### 2.2 Dataset curation, FASTA checks, and selection-bias audit

BV-BRC `genome_amr` records (evidence = "Laboratory Method", 25,000-row API cap; 4,135 unique genome IDs) were curated without MIC conversion (Davis et al. 2019; Olson et al. 2022). All 972 retrieved NCBI Datasets v2 FASTA assemblies passed computational file-presence and basic sequence-property checks (median size 4,886,544 bp, median 84 contigs, median GC 52.12%), with 0 duplicate FASTA SHA-256 hashes and 0 duplicate accessions, alongside 8,514 near-identical 5-mer pairs (cosine distance < 10⁻⁴) reflecting clonal relatedness. Cohort counts:
- **Tetracycline:** n = 972 (423 resistant [43.52%, 95% CI 40.43%–46.65%], 549 susceptible; 0 conflicting duplicates; 2 Intermediate excluded). Comparing the 972 included vs. 510 excluded records (**Figure 2B**) revealed substantial accession selection bias: USA origin 52.26% vs. 0.59% (OR = 185.03, Fisher p = 1.19 × 10⁻¹¹⁵), resistance 43.52% vs. 30.20% (OR = 1.78, p = 5.73 × 10⁻⁷), *S. Typhimurium* 37.76% vs. 9.61% (OR = 5.71, p = 8.54 × 10⁻³⁴), and missing serovar 4.84% vs. 54.31% (OR = 0.04, p = 2.40 × 10⁻¹⁰⁵).
- **Ampicillin:** n = 551 (213 resistant [38.66%], 338 susceptible; 14 Intermediate excluded).
- **Chloramphenicol:** n = 544 (112 resistant [20.59%], 432 susceptible; 8 Intermediate excluded).
- **Ciprofloxacin (excluded):** n = 522 binary (10 resistant [1.92%], 512 susceptible; 1 conflicting genome ID, 133 Intermediate raw rows)—excluded as underpowered.

**Fig. 2** 5-mer population structure and tetracycline accession selection bias (n = 972 included vs. n = 510 excluded)

### 2.3 Models, nested CV, and statistical inference

Normalised 5-mer frequencies (1,024 features) were evaluated across six balanced models (`LR_L2`, `LR_ElasticNet`, `LinearSVM`, `RandomForest`, `ExtraTrees`, `HistGB`), unweighted `LR_L2` and `RandomForest` controls, `DummyClassifier`, `GaussianNB`, `LR_L1`, 5×5 repeated stratified CV, and 5×3 inner `GridSearchCV` nested CV. Four primary splits were evaluated across all five folds: random (5-fold StratifiedKFold), lineage-aware (5-fold StratifiedGroupKFold by MLST), similarity-aware (5-fold StratifiedGroupKFold on cosine agglomerative clusters at quantile 0.20 (Lees et al. 2019)), and internal geographic holdout (non-USA n_train = 462 to internal USA holdout n_test = 508 for tetracycline; not an independent external validation cohort), plus 15-clade cosine CV, LOSO, and LOCO. MLST and k-mer cosine distance are population-structure proxies, not phylogenetic distances.

For paired model comparisons, we used exact two-sided DeLong tests and McNemar's exact test on the internal USA holdout, and 1,000-replicate MLST-cluster paired bootstraps on CV splits, with Benjamini–Hochberg FDR correction (FDR-adjusted p). For distance–error correlation under 15-clade CV, we implemented rank-based partial Spearman (rank-transforming both distance and |y − p̂| before partialling out serovar and country covariates across cosine, Euclidean, and Manhattan distances) with 1,000-replicate 15-clade bootstrap 95% CIs and 1,000-replicate clade-level permutation p-values. Calibration compared uncalibrated, Platt (sigmoid), and isotonic (3-fold training-only) probabilities using training-prevalence (BSS_train) and test-prevalence (BSS_test) Brier Skill Scores. False-susceptible (VME%) and false-resistant (ME%) rates are reported strictly as descriptive error categories, not regulatory AST acceptance criteria.

### 2.4 Custom 31-mer comparator, `blaCARB` deduplication, contig localisation, and fair ablation

We implemented a custom 31-mer sequence-matching comparator (≥90% allele k-mer coverage) against ResFinder reference FASTAs (Florensa et al. 2022), explicitly distinguished from validated clinical ResFinder software. To verify that clonal redundancy did not inflate comparator accuracy, we also evaluated a one-genome-per-MLST deduplicated subset (`One_per_MLST_dedup`: n = 99 tetracycline, 76 ampicillin, 75 chloramphenicol). Because `blaCARB-1`, `blaCARB-3`, and `blaCARB-11` share 96.30% of their 31-mers (806/837, Jaccard 0.9286) with `blaCARB-2` (and `blaCARB-50` shares 93.07%), all hits were collapsed to canonical gene families. To test contig-level localisation, we scanned all 423 tetracycline-resistant assemblies and computed each top-15 5-mer's density (hits/Mb) on *tet*-carrying contigs versus background contigs. Finally, we ran a 5-way ablation: custom 31-mer comparator only, tuned 5-mer only, comparator plus raw 5-mers (C = 1), comparator plus regularisation-tuned 5-mers, and comparator plus training-only 20-component PCA (`PCA20`).

---

## 3. Results

### 3.1 Canonical model performance, nested CV, and cluster-aware comparisons

Linear models consistently matched or outperformed tree ensembles across splits (**Table 1**, **Figures 3–4**). On tetracycline, `LR_L2` ROC AUC decreased from 0.9564 [0.9113, 0.9682] (MCC 0.8082) under random CV to 0.9012 [0.8261, 0.9360] (MCC 0.6491) under MLST-lineage CV and 0.9071 [0.8090, 0.9613] (MCC 0.6659) in the internal USA holdout (n = 508), where `RandomForest` achieved 0.8086 (MCC 0.4557; Paired DeLong difference = +0.0985 [0.0608, 0.1362], z = 5.123, FDR-adjusted p = 3.60 × 10⁻⁶; McNemar exact p = 4.17 × 10⁻⁶). Cluster-aware paired bootstrap on CV splits showed that while `LR_L2` significantly outperformed `RandomForest` on tetracycline random (FDR-adjusted p = 0.008) and similarity (FDR-adjusted p = 0.048) CV, the chloramphenicol MLST-lineage gap (0.7895 vs. 0.7008, difference = +0.0887) was non-significant once MLST clustering was respected (95% CI [−0.0263, +0.1494], FDR-adjusted p = 0.348). Nested CV matched fixed hyperparameters (`LR_L2` tetracycline random 0.9569, MLST 0.9162), providing no evidence of tuning leakage.

**Table 1.** Out-of-fold 5-mer model performance across all five cross-validation folds (5-fold CV) and the internal USA holdout.

| Drug (n) | Split | Model | ROC AUC [95% CI] | PR AUC | Bal. acc. | MCC | VME% | ME% | BSS (train) | ECE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tet (972) | Random | LR_L2 | 0.9564 [0.9113, 0.9682] | 0.9244 | 0.9051 | 0.8082 | 9.69% | 9.29% | 0.6990 | 0.0515 |
| Tet (972) | Random | RandomForest | 0.9282 [0.8212, 0.9470] | 0.9005 | 0.8651 | 0.7264 | 12.77% | 14.21% | 0.5334 | 0.1082 |
| Tet (972) | MLST | LR_L2 | 0.9012 [0.8261, 0.9360] | 0.8462 | 0.8224 | 0.6491 | 22.22% | 13.30% | 0.4539 | 0.1042 |
| Tet (972) | MLST | RandomForest | 0.8967 [0.7680, 0.9338] | 0.8477 | 0.8164 | 0.6366 | 22.70% | 14.03% | 0.4126 | 0.1270 |
| Tet (508) | USA holdout | LR_L2 | 0.9071 [0.8090, 0.9613] | 0.9076 | 0.8333 | 0.6659 | 15.29% | 18.05% | 0.4567 | 0.1238 |
| Tet (508) | USA holdout | RandomForest | 0.8086 [0.6587, 0.8729] | 0.7979 | 0.7279 | 0.4557 | 23.97% | 30.45% | 0.2278 | 0.1180 |
| Amp (551) | Random | LR_L2 | 0.9295 [0.8521, 0.9489] | 0.8771 | 0.8787 | 0.7530 | 13.62% | 10.65% | 0.5630 | 0.0849 |
| Amp (551) | MLST | LR_L2 | 0.8646 [0.7891, 0.9152] | 0.7159 | 0.7470 | 0.5062 | 35.21% | 15.38% | 0.2279 | 0.1708 |
| Amp (291) | USA holdout | LR_L2 | 0.8366 [0.7461, 0.8928] | 0.7414 | 0.7938 | 0.5777 | 22.02% | 19.23% | 0.2377 | 0.1691 |
| Chl (544) | Random | LR_L2 | 0.9363 [0.8206, 0.9589] | 0.8036 | 0.8771 | 0.7334 | 17.86% | 6.71% | 0.5275 | 0.0676 |
| Chl (544) | MLST | LR_L2 | 0.7895 [0.7132, 0.9442] | 0.4217 | 0.5908 | 0.2106 | 71.43% | 10.42% | -0.2094 | 0.1889 |
| Chl (544) | MLST | RandomForest | 0.7008 [0.6164, 0.9167] | 0.2777 | 0.5013 | 0.0034 | 88.39% | 11.34% | -0.0379 | 0.1324 |
| Chl (288) | USA holdout | LR_L2 | 0.7938 [0.5677, 0.9633] | 0.2198 | 0.7891 | 0.3864 | 15.62% | 26.56% | -0.7736 | 0.2540 |

**Fig. 3** Tetracycline ROC and Precision-Recall curves across validation splits
**Fig. 4** Six-model generalisation across four validation strategies with 95% cluster-bootstrap CIs

### 3.2 Calibration under prevalence shift

Platt scaling (sigmoid) outperformed isotonic regression on the internal USA tetracycline holdout (**Figure 5A**; `LR_L2` ECE 0.0664 vs. 0.0894, BSS_train 0.5100 vs. 0.4782). However, on the internal USA chloramphenicol holdout—where prevalence shifts from 31.25% (non-USA) to 11.11% (USA)—both BSS_train and BSS_test remained strongly negative across both `LR_L2` (BSS_train: −0.7736 uncalibrated, −0.5776 Platt, −0.6954 isotonic; **Figure 5B**) and `RandomForest` (−0.2696 uncalibrated, −0.0246 Platt, −0.0508 isotonic), showing that source-fold calibration cannot rescue target-prevalence shift.

**Fig. 5** Uncalibrated versus Platt and isotonic calibration and Brier Skill Score failure under prevalence shift

### 3.3 Corrected distance–error analysis and LOCO/LOSO forensic audit

Under 15-clade cosine-grouped CV (**Figure 6**), rank-based partial Spearman correlation provided suggestive evidence of positive distance–error association in `RandomForest` across all three distance metrics (rho = 0.1981 cosine, 0.1983 Euclidean, 0.1828 Manhattan; clade-permutation p = 0.004–0.015), though 15-clade bootstrap 95% CIs spanned zero ([−0.0519, 0.3701] cosine), reflecting substantial uncertainty across 15 coarse clades. `LR_L2` showed no positive distance decay (rho = −0.1726, 95% CI [−0.3346, 0.0182]).

Under LOSO and LOCO (**Figure 10**), `RandomForest` roughly matched `LR_L2` across most serovars and countries and outperformed `LR_L2` in *S. Saintpaul* (0.8956 vs. 0.5055). However, forensic LOCO auditing (**Figure 11**) confirmed an observed prediction inversion for `RandomForest` in Australia (n = 197; 12 resistant, 185 susceptible): `RandomForest` achieved AUC = 0.1245 (1,000-replicate bootstrap 95% CI [0.0801, 0.1721]; 0 TP, 12 FN, 10 FP; median probability 0.2433 for resistant vs. 0.3967 for susceptible), whereas `LR_L2` on identical labels achieved AUC = 0.7414 (0.1675 vs. 0.0099). On the United Kingdom (n = 162, 82.1% resistant), `RandomForest` produced 26/29 (89.66%) false-resistant errors.

**Fig. 6** Quartile distance decay and corrected rank-based partial Spearman correlation across distance metrics

### 3.4 Deduplicated determinant biology, 5-mer localisation, and fair ablation

After deduplicating redundant `blaCARB` alleles, the custom 31-mer comparator—which showed no evidence of leakage (`One_per_MLST_dedup` MCC 1.0000 tetracycline, 1.0000 ampicillin, 0.9285 chloramphenicol)—revealed sharp geographic-lineage partitioning (**Figure 7**): `tet(G)` (n = 153, 145 R / 8 S, FDR-adjusted p = 2.13 × 10⁻⁴⁸) was restricted to 2 MLSTs and 129/153 UK isolates, whereas `tet(A)` (n = 193, 193 R / 0 S, 26 MLSTs, 158 USA) and `tet(B)` (n = 75, 74 R / 1 S, 20 MLSTs, 70 USA) dominated the USA. Ampicillin showed parallel partitioning (`blaCARB`: 93 carriers, 1 MLST, 81 UK vs. `blaCMY`: 60 carriers, 11 MLSTs, 59 USA).

Top-20 5-mer Jaccard overlap collapsed from 0.6667 (random vs. MLST) to 0.0256 (random vs. USA; **Figure 8A**), and contig localisation across 423 resistant genomes (**Figure 8B**) showed 13/15 top `LR_L2` 5-mers occurred at near-background density (0.55×–1.33× on *tet* contigs vs. background contigs). In the fair 5-way ablation (**Figure 9**), adding raw 5-mers—even with inner-CV regularisation tuning—degraded internal USA-holdout MCC relative to the custom 31-mer comparator (0.9921 to 0.7744 tetracycline; 0.9854 to 0.6524 ampicillin; 0.9467 to 0.4174 chloramphenicol), whereas compressing 5-mers to 20 training-only principal components (`PCA20`) preserved high transportability (0.9842 tetracycline, 0.9486 ampicillin, 0.7313 chloramphenicol) without exceeding the determinant-only baseline.

**Fig. 7** Deduplicated resistance-gene families across geography and MLST breadth
**Fig. 8** Top-20 5-mer Jaccard stability collapse and contig-level localisation
**Fig. 9** Fair determinant-plus-5-mer ablation on the internal USA holdout
**Fig. 10** Leave-one-serovar-out (LOSO) and leave-one-country-out (LOCO) ROC AUC
**Fig. 11** Forensic probability distributions and confusion matrix for Australia LOCO (n = 197)

---

## 4. Discussion and Limitations

### 4.1 Principal findings and comparison with prior literature

Across three antibiotics, six balanced ML families, and multiple relatedness-aware validation designs, random cross-validation consistently yielded higher point estimates than MLST-lineage and internal geographic holdouts, supporting prior warnings that clonal relatedness inflates apparent genomic ML performance (Hu et al. 2024; Lüftinger et al. 2021; Elseifi et al. 2026). Consistent with Nguyen et al. (Nguyen et al. 2020) and Hu et al. (Hu et al. 2024), regularised linear models (`LR_L2`) proved more stable than tree ensembles under distribution shift, particularly in the internal USA tetracycline holdout (0.9071 vs. 0.8086, FDR-adjusted p = 3.60 × 10⁻⁶). However, our cluster-aware bootstrap analysis also demonstrates why pooled CV significance tests can mislead: on chloramphenicol MLST-lineage CV, the +0.0887 AUC difference between `LR_L2` and `RandomForest` was non-significant once 75 MLST clusters were resampled jointly (FDR-adjusted p = 0.348).

### 4.2 Biological and computational interpretation of distribution shifts

The observed performance differences may indicate that tree-based models rely more strongly on lineage-associated or geographically structured genomic patterns, which is consistent with reliance on regional lineage structure. In our cohort, UK *S. Typhimurium* resistance was concentrated in `tet(G)` and `blaCARB` within 1–2 MLSTs, whereas USA resistance spanned `tet(A)`, `tet(B)`, and `blaCMY` across 11–26 MLSTs. This regional determinant turnover is consistent with the 95% turnover in top-20 5-mers (Jaccard 0.6667 to 0.0256) and the background contig density (0.55×–1.33×) of 13/15 top `LR_L2` 5-mers. Notably, `RandomForest` roughly matched `LR_L2` across most serovars and countries in LOSO/LOCO (and outperformed it in *S. Saintpaul*), so its inversion in Australia (AUC = 0.1245, 95% CI [0.0801, 0.1721]) represents a single-country observation with a very small positive class (n = 12 resistant) rather than universal tree failure. Similarly, adding raw 5-mers to the custom 31-mer comparator degraded USA-holdout MCC, whereas training-only `PCA20` compression mitigated high-dimensional noise without outperforming the determinant-only comparator—underscoring that generic k-mer composition adds limited transferable signal for acquired-gene-mediated resistance (Forsberg et al. 2014; Chicco and Jurman 2023; Chicco et al. 2021; Krawczyk et al. 2018; Lees et al. 2019).

### 4.3 Limitations
- **FASTA availability & geographic selection bias:** The 25,000-row BV-BRC cap and FASTA availability (972/1,482) strongly enriched for USA (52.26% vs. 0.59%, OR = 185.03) and *S. Typhimurium* (37.76% vs. 9.61%, OR = 5.71) isolates; results are not representative of global *Salmonella*, and statistical significance does not remove sampling bias.
- **No independent external validation:** The internal USA holdout is a BV-BRC geographic partition confounded by serovar, prevalence, and AST methodology.
- **Population-structure & determinant proxies:** Used MLST, 15-clade cosine clustering, and a custom 31-mer comparator rather than core-genome SNP phylogenies or validated clinical ResFinder/AMRFinderPlus/PointFinder software.
- **Underpowered ciprofloxacin:** Excluded (10 resistant / 512 susceptible).

Future validation should evaluate locked models against an independent external surveillance cohort outside BV-BRC—such as prospective clinical or food-safety isolates from EnteroBase or national reference laboratories—with harmonized broth microdilution or disk-diffusion AST breakpoints, balanced non-USA geographic representation, and diverse non-Typhimurium serovars.

---

## 5. Conclusions

Random cross-validation alone may overstate genomic AMR model generalisability. Geographic and lineage-aware validation, cluster-aware statistical inference, determinant comparators, and dimensionality-controlled ablations should accompany genomic AMR prediction claims, and results should be read in light of the USA-enriched dataset.

---

## Data, Code, and Declarations

- **Data & Code Availability:** BV-BRC `genome_amr` and NCBI Datasets v2 assemblies are publicly available. The final analysis scripts, accession manifest, verified tables, figures, and supplementary files are archived in the accompanying reproducibility package (https://github.com/Parth-Sharma01/salmonella-amr-distribution-shift).
- **Funding:** None. **Competing interests:** None. **Ethics:** Not applicable.
- **Author contributions:** Parth Sharma: Conceptualisation, Methodology, Software, Formal analysis, Data curation, Writing – original draft, Visualisation. Vandana Guleria: Supervision, Conceptualisation, Writing – review & editing.
- **AI-use disclosure:** The authors used Google Antigravity to assist with code auditing, statistical verification, and manuscript editing under author supervision.

---

## References

Achtman M, Wain J, Weill FX, Nair S, Zhou Z, Sangal V, et al. Multilocus sequence typing as a replacement for serotyping in *Salmonella enterica*. *PLoS Pathog*. 2012. https://doi.org/10.1371/journal.ppat.1002776

Alcock BP, Huynh W, Chalil R, Smith KW, Raphenya AR, Wlodarski MA, et al. CARD 2023: expanded curation, support for machine learning, and resistome prediction. *Nucleic Acids Res*. 2022. https://doi.org/10.1093/nar/gkac920

Alikhan NF, Zhou Z, Sergeant MJ, Achtman M. A genomic overview of the population structure of *Salmonella*. *PLoS Genet*. 2018;14(4):e1007261. https://doi.org/10.1371/journal.pgen.1007261

Andino A, Hanning I. *Salmonella enterica*: survival, colonization, and virulence differences among serovars. *Sci World J*. 2015. https://doi.org/10.1155/2015/520179

Babirye SR, Nsubuga M, Mboowa G, Batte C, Galiwango RM, Kateete DP. Machine learning-based prediction of antibiotic resistance in *Mycobacterium tuberculosis* from Uganda. *BMC Infect Dis*. 2024. https://doi.org/10.1186/s12879-024-10282-7

Baker M, Zhang X, Maciel-Guerra A, Babaarslan K, Dong Y, Wang W, et al. Convergence of resistance and evolutionary responses in *Escherichia coli* and *Salmonella enterica* co-inhabiting chicken farms in China. *Nat Commun*. 2024. https://doi.org/10.1038/s41467-023-44272-1

Cabitza F, Campagner A, Soares F, García de Guadiana-Romualdo L, Challa F, Sulejmani A, et al. The importance of being external. *Comput Methods Programs Biomed*. 2021. https://doi.org/10.1016/j.cmpb.2021.106288

Chicco D, Warrens MJ, Jurman G. The Matthews correlation coefficient (MCC) is more informative than Cohen's kappa and Brier score. *IEEE Access*. 2021. https://doi.org/10.1109/access.2021.3084050

Chicco D, Jurman G. The Matthews correlation coefficient (MCC) should replace the ROC AUC as the standard metric for assessing binary classification. *BioData Min*. 2023. https://doi.org/10.1186/s13040-023-00322-4

Davis JJ, Wattam AR, Aziz RK, Brettin TS, Butler RM, Butler R, et al. The PATRIC Bioinformatics Resource Center. *Nucleic Acids Res*. 2019. https://doi.org/10.1093/nar/gkz943

Didelot X, Wilson DJ. ClonalFrameML: efficient inference of recombination in whole bacterial genomes. *PLoS Comput Biol*. 2015. https://doi.org/10.1371/journal.pcbi.1004041

Elseifi N, Rogers H, Ferraro M, Boucher C. Bridging generalizability and reproducibility in machine learning-based antimicrobial resistance prediction. *mSphere*. 2026;11(11). https://doi.org/10.1128/msphere.00647-26

European Food Safety Authority. The European Union summary report on antimicrobial resistance in zoonotic and indicator bacteria from humans, animals and food in 2018/2019. *EFSA J*. 2021. https://doi.org/10.2903/j.efsa.2021.6490

Feldgarden M, Brover V, Haft DH, Prasad AB, Slotta DJ, Tolstoy I, et al. Validating the AMRFinder tool and resistance gene database. *Antimicrob Agents Chemother*. 2019. https://doi.org/10.1128/aac.00483-19

Feldgarden M, Brover V, Gonzalez-Escalona N, Frye JG, Haendiges J, Haft DH, et al. AMRFinderPlus and the Reference Gene Catalog. *Sci Rep*. 2021. https://doi.org/10.1038/s41598-021-91456-0

Florensa AF, Kaas RS, Clausen PTLC, Aytan-Aktug D, Aarestrup FM. ResFinder – an open online resource for identification of antimicrobial resistance genes. *Microb Genom*. 2022. https://doi.org/10.1099/mgen.0.000748

Forsberg KJ, Patel S, Gibson MK, Lauber CL, Knight R, Fierer N, et al. Bacterial phylogeny structures soil resistomes across habitats. *Nature*. 2014. https://doi.org/10.1038/nature13377

Hu K, Meyer F, Deng ZL, Asgari E, Kuo TH, Münch PC, et al. Assessing computational predictions of antimicrobial resistance phenotypes from microbial genomes. *Brief Bioinform*. 2024. https://doi.org/10.1093/bib/bbae206

Johansson MHK, Bortolaia V, Tansirichaiya S, Aarestrup FM, Roberts AP, Petersen TN. Detection of mobile genetic elements associated with antibiotic resistance in *Salmonella enterica* using MobileElementFinder. *J Antimicrob Chemother*. 2020. https://doi.org/10.1093/jac/dkaa390

Jolley KA, Bray JE, Maiden MCJ. Open-access bacterial population genomics: BIGSdb software, the PubMLST.org website and their applications. *Wellcome Open Res*. 2018. https://doi.org/10.12688/wellcomeopenres.14826.1

Khaledi A, Weimann A, Schniederjans M, Asgari E, Kuo TH, Oliver A, et al. Predicting antimicrobial resistance in *Pseudomonas aeruginosa* with machine learning. *EMBO Mol Med*. 2020. https://doi.org/10.15252/emmm.201910264

Krawczyk PS, Lipinski L, Dziembowski A. PlasFlow: predicting plasmid sequences in metagenomic data using genome signatures. *Nucleic Acids Res*. 2018. https://doi.org/10.1093/nar/gkx1321

Ladner JT, Sahl JW. Towards a post-pandemic future for global pathogen genome sequencing. *PLoS Biol*. 2023. https://doi.org/10.1371/journal.pbio.3002225

Lees JA, Harris SR, Tonkin-Hill G, Gladstone RA, Lo SW, Weiser JN, et al. Fast and flexible bacterial genomic epidemiology with PopPUNK. *Genome Res*. 2019. https://doi.org/10.1101/gr.241455.118

Li J, Xue S, Hou L, Zhang Z, Yuan K, Chen X, et al. Construction and validation of a phenotypic prediction model for bacterial gentamicin resistance using deep learning. *Microbiol Spectr*. 2026;14(8). https://doi.org/10.1128/spectrum.01906-25

Lüftinger L, Májek P, Beisken S, Rattei T, Posch AE. Learning from limited data: towards best practice techniques for AMR prediction from WGS data. *Front Cell Infect Microbiol*. 2021. https://doi.org/10.3389/fcimb.2021.610348

Nguyen M, Olson R, Shukla MP, VanOeffelen M, Davis JJ. Predicting antimicrobial resistance using conserved genes. *PLoS Comput Biol*. 2020. https://doi.org/10.1371/journal.pcbi.1008319

Olson R, Assaf R, Brettin TS, Conrad NR, Cucinell CA, Davis JJ, et al. Introducing the Bacterial and Viral Bioinformatics Resource Center (BV-BRC). *Nucleic Acids Res*. 2022. https://doi.org/10.1093/nar/gkac1003

Pataki BÁ, Matamoros S, van der Putten BCL, Remondini D, Giampieri E, Aytan-Aktug D, et al. Understanding and predicting ciprofloxacin MIC in *Escherichia coli* with machine learning. *Sci Rep*. 2020. https://doi.org/10.1038/s41598-020-71693-5

Ren Y, Chakraborty T, Doijad SP, Falgenhauer L, Falgenhauer JC, Goesmann A, et al. Deep transfer learning enables robust prediction of AMR for novel antibiotics. *Antibiotics*. 2022. https://doi.org/10.3390/antibiotics11111611

Yasir M, Karim AM, Malik SK, Bajaffer AA, Azhar EI. Prediction of antimicrobial MICs for *Neisseria gonorrhoeae* using machine learning models. *Saudi J Biol Sci*. 2022. https://doi.org/10.1016/j.sjbs.2022.02.047

Zankari E, Allesøe RL, Joensen KG, Cavaco LM, Lund O, Aarestrup FM. PointFinder: a novel web tool for WGS-based detection of chromosomal point mutations. *J Antimicrob Chemother*. 2017. https://doi.org/10.1093/jac/dkx217

Zhang Z, Zhang Q, Wang T, Xu N, Lu T, Hong W, et al. Assessment of global health risk of antibiotic resistance genes. *Nat Commun*. 2022. https://doi.org/10.1038/s41467-022-29283-8
