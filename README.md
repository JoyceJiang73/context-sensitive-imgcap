# Experiment Materials and Analysis Overview

This directory contains experimental design materials, anonymized participant data, and computational analyses supporting the paper:

***Informational Cues Mitigate Heuristic Bias in Evaluating Context-Sensitive AI Image Captions***  

Yanru Jiang, Rick Dale, and Hongjing Lu (2026)

The materials document two human-subject experiments examining how informational context shapes audience evaluations of AI-generated image captions.

## Directory Structure

Computational_Analysis/

Exp1_Design/

Exp2_Design/

Exp1_Analysis/

Exp2_Analysis/

---

## Experimental Design

### Exp1_Design
Metadata for selected **images, captions, and associated news articles** used in **Experiment 1**. The stimuli are drawn from **Voice of America (VOA)** news content and curated based on the dataset introduced by:

> Li, M., et al. (2020). *Cross-media structured common space for multimedia event extraction*.  
> In **Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020)**,  
> eds. D. Jurafsky, J. Chai, N. Schluter, J. Tetreault, pp. 2557–2568.

**Experiment 1 Design**
- **136 trials**
- Conditions:
  - *Full Article*
  - *No Context*

**Note:**  
The `image/` folder is intentionally left blank. Original images can be retrieved using the `index` field provided in the Li et al. (2020) dataset; only metadata are included in this repository.

---

### Exp2_Design
Metadata for selected **images, captions, and articles** used in Experiment 2, following the same source material as Experiment 1.

**Experiment 2 Design**
- **111 trials**
- Conditions:
  - *Full Article*
  - *Selected Context*
  - *Shuffled Context*


## Experimental Analysis

### Exp1_Analysis
Contains:
- `participant_responses/`:  
  De-identified and anonymized participant responses for Experiment 1. All key identifying information has been removed.
- Statistical analysis notebooks used for reporting results and reproducing **Figure 3**.

---

### Exp2_Analysis
Contains:
- `participant_responses/`:  
  De-identified and anonymized participant responses for Experiment 2.
- Statistical analysis notebooks used for reporting results and reproducing **Figure 5**.

---

## Computational_Analysis
This directory contains supporting scripts and notebooks used for aggregated analyses across experiments, including statistical modeling and figure generation.

### Data and Feature Extraction
- `Data/feature_extraction/`  
  Scripts for extracting linguistic and informational features from captions used in **Experiment 1** and **Experiment 2**, including both **VOA (journalist-written)** captions and **AI-generated** captions.

### Statistical Modeling
- `Exp1_logit.R`  
  Logistic regression analysis of human responses and caption ground-truth features for **Experiment 1**, used to replicate **Figure 4**, reporting coefficients of linguistic and informational features.
- `Exp2_logit.R`  
  Logistic regression analysis comparing caption features generated under three different conditions in **Experiment 2**, used to replicate **Figure 6**, reporting coefficients of linguistic and informational features.

These scripts implement the full preprocessing, model fitting, and coefficient extraction pipeline reported in the manuscript.

---

## Data Ethics and Privacy
All participant data included in this repository have been fully anonymized. No personally identifying information is retained.

---

## Reproducibility
Analysis notebooks are provided to replicate reported statistics and figures. Results corresponding to the main manuscript figures can be regenerated directly from the included notebooks and R scripts.
