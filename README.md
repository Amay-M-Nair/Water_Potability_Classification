# Water Quality Classification for Concrete Mixing

A machine learning pipeline that predicts whether water is suitable for use in concrete mixing, based on chemical and physical measurements. Built with scikit-learn on the Water Potability dataset.

---

## Problem Statement

Water quality directly affects the strength and durability of concrete. Inaccurate quality assessment can lead to structural failures and costly repairs. This project develops a binary classifier that predicts water suitability based on real-world measurable parameters, enabling faster and more reliable on-site decisions.

---

## Dataset

**Source:** derived from [Water Potability — Kaggle](https://www.kaggle.com/datasets/adityakadiwal/water-potability)

| Feature | Description (original units) |
|---|---|
| `ph` | pH level of water |
| `Hardness` | Capacity of water to precipitate soap |
| `Solids` | Total dissolved solids (ppm) |
| `Chloramines` | Chloramines concentration (ppm) |
| `Sulfate` | Sulfate concentration (mg/L) |
| `Conductivity` | Electrical conductivity (μS/cm) |
| `Organic_carbon` | Organic carbon content (ppm) |
| `Trihalomethanes` | Trihalomethanes concentration (μg/L) |
| `Turbidity` | Cloudiness of water (NTU) |
| `Potability` | Target — 1 = potable (good), 0 = not potable (bad) |

**Note:** `water_potability.csv` in this repo is **not** the raw Kaggle file. It is a pre-processed
derivative — rows with missing values have already been dropped (3,276 → 2,011) and every feature has
been min-max scaled to `[0, 1]`. The units in the table above describe the original measurements, not
the values in this file.

- 2,011 samples, 9 features
- Class balance: 59.7% not potable / 40.3% potable
- No missing values remain, so the imputation step in the pipeline is a no-op on this file — it is
  kept so the pipeline still works if the raw Kaggle CSV is swapped in

---

## Pipeline

```
CSV → EDA → Train/Test Split → [ Impute → Scale → Model ] Pipeline → Evaluate → Infer
```

**1. EDA** — distribution plots, class balance check, correlation heatmap  
**2. Preprocessing** — 80/20 stratified split *first*, then imputation and `StandardScaler` inside a
`Pipeline` so both are fit on training data only, with no test statistics leaking in  
**3. Modelling** — five classifiers trained and compared  
**4. Evaluation** — Accuracy, Precision, Recall, F1, Sensitivity, Specificity, Confusion Matrix  

---

## Models

| Model | Accuracy | Precision | Recall | F1-Score | Specificity |
|---|---|---|---|---|---|
| Logistic Regression | 59.6% | 50.0% | 0.6% | 1.2% | 99.6% |
| Decision Tree | 60.3% | 50.8% | 57.7% | **54.0%** | 62.1% |
| Random Forest | **70.2%** | 72.2% | 42.9% | 53.8% | 88.8% |
| SVM | 69.2% | 78.3% | 33.1% | 46.6% | 93.8% |
| KNN | 62.5% | 54.6% | 43.6% | 48.5% | 75.4% |

*Baseline for comparison: always predicting "not potable" scores 59.7% accuracy.*

**There is no outright winner.** Random Forest has the best accuracy (70.2%), the Decision Tree the best F1 (54.0%). Which one to prefer depends on whether you optimise for overall correctness or for catching potable samples.

---

## Key Findings

- **Logistic Regression fails on this dataset.** At 0.6% recall it predicts "not potable" for almost every sample, scoring 59.6% accuracy purely by matching the majority class. The potability boundary is not linearly separable in these 9 features — ensembles do meaningfully better.
- **Accuracy alone is misleading.** The majority-class baseline is already 59.7%, so Random Forest's 70.2% is a real ~10-point gain while Logistic Regression's 59.6% is worth nothing.
- **Recall remains the unsolved problem.** False negatives — passing bad water as suitable — are what weaken concrete, yet the best model catches only 42.9% of potable samples. Every model here leans toward rejecting water rather than toward the error that actually matters. Threshold tuning or `class_weight='balanced'` is the obvious next step.
- **Top features by importance:** Sulfate and pH lead under both impurity-based and permutation importance; prioritise them during on-site testing.
- Overall performance is moderate, reflecting the genuine chemical complexity of water potability with a 9-feature dataset.

---

## Setup

```bash
# Clone the repo
git clone https://github.com/Amay-M-Nair/water-quality-classification.git
cd water-quality-classification

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# Launch the notebook
jupyter notebook water_quality_classification.ipynb
```

Place `water_potability.csv` in the same directory before running.

---

## Project Structure

```
water-quality-classification/
├── water_quality_classification.ipynb   # Full pipeline notebook
├── water_potability.csv                 # Dataset
└── README.md
```

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-yellow)

- Python 3.10
- pandas, numpy
- matplotlib, seaborn
- scikit-learn

---

## Author

**Amay M Nair**  
B.Tech CSE — VIT Amaravati  
[GitHub](https://github.com/Amay-M-Nair)
