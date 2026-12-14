# Manuscript Depth & Completeness Audit

## 1. Current Word Count & Asset Inventory (`FINAL_MASTER/FINAL_MANUSCRIPT.md`)
- **Total word count (including References):** `3,355` words
- **Main-text word count (Introduction through Conclusions):** **`2,062` words**
- **Number of main figures:** `11` (`Figure_01`–`Figure_11`)
- **Number of main tables:** `1` (`Table 1`)
- **Number of supplementary tables:** `7` (`Tables S1–S7` in `SUPPLEMENTARY_MATERIAL.md`)

| Section | Word Count | Assessment |
|---|---:|---|
| Title & Header | 42 | Adequate |
| Abstract | 263 (248 prose words) | Complete (`<= 250` words) |
| **1. Introduction** | **131** | **Critically underdeveloped** (standard: 500–750 words) |
| **2. Materials and Methods** | **613** | **Moderately underdeveloped** (missing software versions, hyperparameter grids, 5×5 repeated CV & McNemar details) |
| **3. Results** | **1,084** | **Adequate**, but omits 5×5 repeated CV, `Dummy`/`GaussianNB`/`LR_L1` baselines, and McNemar's test (`p = 4.17e-6`) |
| **4. Discussion and Limitations** | **181** | **Critically underdeveloped** (standard: 900–1,300 words; currently 1 paragraph + 4 bullets) |
| **5. Conclusions** | **53** | **Slightly brief** (can be 100–130 words) |
| Data, Code, Declarations | 97 | Complete |
| References (33 entries) | 891 | Complete |

---

## 2. Underdeveloped Sections & Missing Scientific Explanations
1. **Introduction (131 words):** Lacks biological context on *S. enterica* serovar/MLST population structure (Alikhan et al., 2018), why mobile genetic elements (*tet*, *bla*) vs. chromosomal backgrounds create confounding, and explicit research hypotheses.
2. **Methods (613 words):** Should document Python/scikit-learn versions, `GridSearchCV` hyperparameter grids, 5×5 repeated stratified CV, `Dummy`/`GaussianNB`/`LR_L1` baselines, and McNemar's exact test.
3. **Results (1,084 words):** Should integrate the already-verified `PRE_SUBMISSION_VALIDATION/` results (`exp1_repeated_cv_v7.csv`, `exp2_baselines_usa_v7.csv`, `exp3_australia_boot_v7.csv`, `exp6_mcnemar_usa_v7.csv`).
4. **Discussion (181 words):** Needs structured interpretation of: (a) why linear L2 models resist geographic/lineage shifts better than tree ensembles, (b) why `RF` inverted in Australia (`0.1245`, `CI [0.0801, 0.1721]`), (c) why `tet(G)`/`blaCARB` (UK) vs. `tet(A)`/`blaCMY` (USA) turnover collapses 5-mer stability (`Jaccard 0.0256`), (d) why `PCA20` preserves MCC (`0.9842`) while raw 5-mers degrade `ResFinder_only` (`0.7744`), (e) comparison with Nguyen et al. (2020), Lüftinger et al. (2021), Hu et al. (2024), and Elseifi et al. (2026), and (f) implications of the `OR = 185.03` USA selection bias.

---

## 3. Missing Experiments Classification
- **Necessary analyses:** **None**—all core statistical, calibration, ablation, and robustness experiments are already completed and verified in `FINAL_MASTER/TABLES/` and `PRE_SUBMISSION_VALIDATION/`.
- **Valuable additional analyses (already run, just need to be written into Results):** 5×5 repeated CV (`exp1`), `Dummy`/`GaussianNB`/`LR_L1` baselines (`exp2`), Australia bootstrap CI (`exp3`), McNemar's test (`exp6`).
- **Optional future research (requires external data/tools):** Independent external validation outside BV-BRC, core-genome SNP phylogeny (Snippy/IQ-TREE), and sufficiently powered ciprofloxacin point-mutation modeling (`gyrA`/`parC`).

---

## 4. Suggested Final Manuscript Structure (~3,800–4,200 main-text words)
1. **Title & Abstract** (248 words, unchanged)
2. **1. Introduction** (~550–650 words)
3. **2. Materials and Methods** (~850–950 words)
4. **3. Results** (~1,300–1,450 words)
5. **4. Discussion & Limitations** (~1,000–1,200 words)
6. **5. Conclusions** (~100–130 words)
