# Water Quality Classification for Concrete Mixing

A machine learning pipeline that predicts whether water is suitable for use in concrete mixing, based on chemical and physical measurements. Five classical models in scikit-learn, plus a PyTorch neural network, on the Water Potability dataset.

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

The deep-learning notebook uses the same 80/20 split and the same `random_state=42`, so its numbers
are directly comparable to the table below. It carves an extra 15% validation set out of train for
early stopping and threshold selection.

---

## Models

Evaluated on the same held-out test split (403 samples).

| Model | Accuracy | Precision | Recall | F1-Score | Specificity |
|---|---|---|---|---|---|
| Logistic Regression | 59.6% | 50.0% | 0.6% | 1.2% | 99.6% |
| Decision Tree | 60.3% | 50.8% | 57.7% | 54.0% | 62.1% |
| Random Forest | **70.2%** | 72.2% | 42.9% | 53.8% | 88.8% |
| SVM | 69.2% | 78.3% | 33.1% | 46.6% | 93.8% |
| KNN | 62.5% | 54.6% | 43.6% | 48.5% | 75.4% |
| Neural Network (PyTorch) | 67.7% | 60.7% | 57.7% | **59.1%** | 74.6% |

*Baseline for comparison: always predicting "not potable" scores 59.7% accuracy.*

**There is no outright winner on accuracy.** Random Forest leads at 70.2%; the neural network gives
that back to buy recall, and takes the best F1 (59.1%) as a result. Which to prefer depends on
whether you optimise for overall correctness or for catching potable samples.

---

## Neural Network

`water_quality_deep_learning.ipynb` — a small PyTorch classifier, `9 → 64 → 32 → 2`, 2,978 parameters.

| Choice | Why |
|---|---|
| Linear → BatchNorm1d → LeakyReLU → Dropout(0.3) | On ~1,360 training rows the constraint is regularisation, not capacity |
| Kaiming He normal init | Matched to the LeakyReLU slope so activation variance holds across layers |
| Adam, `lr=1e-3`, `weight_decay=1e-4` | Weight decay is the third regulariser alongside BatchNorm and dropout |
| Class-weighted `CrossEntropyLoss` | Weights from the training split only; targets recall at a cost in accuracy |
| Early stopping on **validation loss** | Validation F1 moves ~1% when a single sample of 242 flips — stopping on that noise picks late, overfitted epochs by luck |
| torchmetrics | Accuracy, Precision, Recall, F1, Specificity, Confusion Matrix |

Training stopped at epoch 80 and restored the weights from epoch 55, where validation loss bottomed.

### Threshold is a dial, not a model

Any probabilistic model can be moved along the precision/recall curve after training. The threshold
is chosen on the **validation** set and only then reported on test — picking it on test would be
tuning the model against its own answer key.

| Objective | Threshold | Accuracy | Recall | Precision |
|---|---|---|---|---|
| default | 0.50 | 67.7% | 57.7% | 60.7% |
| max accuracy | 0.65 | 68.5% | 29.5% | 80.0% |
| recall ≥ 0.60 | 0.47 | 66.5% | **68.7%** | 57.1% |

---

## Key Findings

- **Logistic Regression fails on this dataset.** At 0.6% recall it predicts "not potable" for almost every sample, scoring 59.6% accuracy purely by matching the majority class. The potability boundary is not linearly separable in these 9 features — ensembles do meaningfully better.
- **Accuracy alone is misleading.** The majority-class baseline is already 59.7%, so Random Forest's 70.2% is a real ~10-point gain while Logistic Regression's 59.6% is worth nothing.
- **Recall is a decision, not a limitation.** The unweighted classical models catch only 33–44% of potable samples. A class-weighted loss plus a validation-chosen threshold takes the network to 68.7% recall for 3.5 points of accuracy. The lever is the loss weighting and the threshold, not the model family.
- **~70% accuracy is the ceiling on this data, not a tuning failure.** Random Forest, ExtraTrees, gradient boosting, SVC, stacking, and the neural network all land between 66% and 70% under 10-fold CV — within noise of each other. A shuffled-label control drops Random Forest to 56%, so the signal is real; there just isn't much of it in 9 features.
- **Depth does not buy accuracy here.** The network matches the classical models rather than beating them. What it adds is a smooth probability output and a loss you can weight — which is where the recall gain actually comes from.
- **Top features by importance:** Sulfate and pH lead under both impurity-based and permutation importance; prioritise them during on-site testing.

---

## Setup

```bash
# Clone the repo
git clone https://github.com/Amay-M-Nair/Water_Potability_Classification.git
cd Water_Potability_Classification

# Classical models
pip install pandas numpy matplotlib seaborn scikit-learn

# Deep-learning notebook additionally needs
pip install torch torchmetrics

jupyter notebook water_quality_classification.ipynb
jupyter notebook water_quality_deep_learning.ipynb
```

Place `water_potability.csv` in the same directory before running. The network trains on CPU in
under a minute; it uses CUDA automatically if a GPU is available.

---

## Project Structure

```
Water_Potability_Classification/
├── water_quality_classification.ipynb   # Five classical models
├── water_quality_deep_learning.ipynb    # PyTorch neural network
├── water_potability.csv                 # Dataset
└── README.md
```

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-yellow)

- Python 3.11
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- PyTorch 2.5, torchmetrics 1.9

---

## Author

**Amay M Nair**  
B.Tech CSE — VIT Amaravati  
[GitHub](https://github.com/Amay-M-Nair)
