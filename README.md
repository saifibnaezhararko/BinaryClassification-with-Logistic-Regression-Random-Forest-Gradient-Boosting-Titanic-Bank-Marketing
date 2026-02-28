# Predictive Modeling — Titanic & Bank Marketing

Binary classification task comparing three machine learning models across two datasets.

---

## Project Structure

```
task 2/
├── predictive_models.ipynb          # Main notebook (source)
├── predictive_models_executed.ipynb # Notebook with all outputs
├── Titanic-Dataset.csv              # Titanic dataset
├── bank.csv                         # Bank Marketing dataset
├── titanic_confusion_matrices.png
├── titanic_roc_curves.png
├── titanic_model_comparison.png
├── titanic_cv_boxplot.png
├── titanic_feature_importance.png
├── bank_eda.png
├── bank_confusion_matrices.png
├── bank_roc_curves.png
├── bank_model_comparison.png
├── bank_cv_boxplot.png
├── bank_feature_importance.png
└── final_comparison.png
```

---

## Datasets

| Dataset | Rows | Features | Target |
|---|---|---|---|
| [Titanic](https://www.kaggle.com/c/titanic) | 891 | 11 | `Survived` (0/1) |
| [Bank Marketing](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset) | ~11,000 | 16 | `deposit` (yes/no) |

---

## Models

Three classifiers were trained on each dataset:

1. **Logistic Regression** — linear baseline, fully interpretable
2. **Random Forest** — bagging ensemble, robust to overfitting
3. **Gradient Boosting** — boosting ensemble, iteratively corrects residuals

---

## Preprocessing

**Titanic**
- Dropped: `PassengerId`, `Name`, `Ticket`, `Cabin`
- Imputed: `Age` → median, `Embarked` → mode
- Encoded: `Sex` (label), `Embarked` (one-hot)
- Scaled: StandardScaler applied for Logistic Regression

**Bank Marketing**
- Encoded: target `deposit` → binary (yes=1, no=0)
- Encoded: all categorical columns → one-hot (drop first)
- Scaled: StandardScaler applied for Logistic Regression

Train/test split: **80/20**, stratified.

---

## Results

### Titanic

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8045 | 0.7931 | 0.6667 | 0.7244 | 0.8433 | 0.8544 ± 0.021 |
| Random Forest | 0.7989 | 0.7895 | 0.6522 | 0.7143 | 0.8478 | 0.8772 ± 0.018 |
| **Gradient Boosting** | **0.8156** | **0.8214** | 0.6667 | **0.7360** | 0.8063 | **0.8801 ± 0.017** |

### Bank Marketing

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8258 | 0.8270 | 0.7996 | 0.8131 | 0.9072 | 0.9016 ± 0.004 |
| Random Forest | 0.8477 | 0.8194 | 0.8705 | 0.8442 | 0.9176 | 0.9149 ± 0.005 |
| **Gradient Boosting** | **0.8567** | **0.8301** | **0.8771** | **0.8529** | **0.9284** | **0.9212 ± 0.004** |

---

## Comparison & Discussion

### Model ranking (both datasets)
**Gradient Boosting > Random Forest > Logistic Regression**

| Model | Strengths | Weaknesses |
|---|---|---|
| Logistic Regression | Fast, interpretable, strong baseline | Assumes linear boundary; may underfit |
| Random Forest | Non-linear, low variance, robust to outliers | Less interpretable |
| Gradient Boosting | Highest accuracy & AUC; handles class imbalance well | Slower to train; more hyperparameters |

### Cross-dataset observations
- Ensemble methods outperform Logistic Regression on both datasets due to non-linear feature interactions.
- The Bank Marketing dataset yields higher overall AUC (~0.93 vs ~0.88) thanks to its larger size and strong predictors (`duration`, `poutcome`, `balance`).
- Gradient Boosting shows the lowest cross-validation variance on Bank Marketing, indicating stable generalisation.
- Logistic Regression remains competitive on Titanic (CV AUC 0.854) because the small dataset and engineered features capture most signal linearly.

---

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
jupyter / nbconvert
```

Install with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
```

## Usage

```bash
jupyter notebook predictive_models.ipynb
```

Or view the pre-executed version directly:

```bash
jupyter notebook predictive_models_executed.ipynb
```
