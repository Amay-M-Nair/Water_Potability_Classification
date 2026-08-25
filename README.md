# Water Quality Classification for Concrete Mixing

A machine learning pipeline that predicts whether water is suitable for use in concrete mixing, based on chemical and physical measurements. Built with scikit-learn on the Water Potability dataset.

---

## Problem Statement

Water quality directly affects the strength and durability of concrete. Inaccurate quality assessment can lead to structural failures and costly repairs. This project develops a binary classifier that predicts water suitability based on real-world measurable parameters, enabling faster and more reliable on-site decisions.

---

## Dataset

**Source:** [Water Potability — Kaggle](https://www.kaggle.com/datasets/adityakadiwal/water-potability)

| Feature | Description |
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

- 3,276 samples
- Mild class imbalance: 61% not potable / 39% potable
- Missing values in `ph`, `Sulfate`, and `Trihalomethanes` — handled via mean imputation

---

## Pipeline

```
Raw CSV → EDA → Impute Nulls → Train/Test Split → StandardScaler → Train Models → Evaluate → Infer
```

**1. EDA** — distribution plots, class balance check, correlation heatmap  
**2. Preprocessing** — mean imputation, 80/20 stratified split, StandardScaler (fit on train only)  
**3. Modelling** — five classifiers trained and compared  
**4. Evaluation** — Accuracy, Precision, Recall, F1, Sensitivity, Specificity, Confusion Matrix  

---

## Models

| Model | Accuracy | Precision | Recall | F1-Score | Specificity |
|---|---|---|---|---|---|
| Logistic Regression | 60.1% | 53.4% | 43.1% | 47.7% | 72.1% |
| Decision Tree | 62.1% | 55.8% | 54.9% | 55.3% | 66.5% |
| **Random Forest** | **66.7%** | **61.3%** | **57.4%** | **59.3%** | **73.0%** |
| SVM | 64.8% | 59.2% | 52.3% | 55.6% | 73.0% |
| KNN | 63.8% | 57.4% | 53.9% | 55.6% | 70.5% |

**Best model: Random Forest** — highest accuracy and F1-score across all classifiers.

---

## Key Findings

- **Random Forest** outperforms all models because the potability boundary is non-linear — ensemble methods handle this better than linear classifiers.
- **False Negatives are the critical failure mode** — predicting bad water as good leads directly to weaker concrete. Recall/Sensitivity is the most important operational metric.
- **Top features by importance:** Sulfate, pH, Solids — these should be prioritised during on-site testing.
- Overall accuracy is moderate (~65–67%), reflecting the genuine chemical complexity of water potability with a 9-feature dataset.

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
