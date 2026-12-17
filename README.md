# Predicting Red Wine Quality from Physicochemical Measurements

An end-to-end machine learning classification project on the UCI red wine
quality dataset: 1,599 Portuguese *Vinho Verde* red wines, each with 11
laboratory measurements and a sensory quality score from 0 to 10.

The task: **can the measured chemistry predict whether a wine is rated good?**

---

## Results

A wine counts as **good** when its sensory score is 7 or above. Only 13.6% of
the wines qualify, so the data is imbalanced and accuracy alone is misleading
— a model that always says "not good" already scores 86%.

All figures below are produced by the code in this repository.

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| **Logistic Regression** | 0.798 | **0.865** | **0.886** |
| Random Forest | 0.838 | 0.541 | 0.870 |
| XGBoost | 0.857 | 0.568 | 0.871 |
| *Majority-class baseline* | *0.864* | *0.000* | *0.500* |

Scores are on a held-out 20% of the de-duplicated data (272 wines).

**Logistic regression wins.** It has the highest ROC-AUC and finds 32 of the 37
good wines in the test set, where the tree models find about 20. It pays for
that with more false alarms, which is the right trade for a screening task.

---

## The finding: duplicate rows inflate the tree models

The dataset holds **240 exactly identical rows**. A random train/test split can
put copies of the same wine on both sides, so a tree that memorises a row is
rewarded for it.

| Model | ROC-AUC, duplicates kept | ROC-AUC, duplicates removed | Change |
|---|---|---|---|
| Logistic Regression | 0.878 | 0.886 | +0.008 |
| Random Forest | 0.934 | 0.870 | **−0.064** |
| XGBoost | 0.932 | 0.871 | **−0.061** |

Random forest recall falls from 0.721 to 0.541 once the duplicates are gone.
The linear model is barely affected, because it cannot memorise individual
rows. **The headline numbers in this README are the de-duplicated ones.**

![Model comparison](figures/fig2_model_comparison.png)

*ROC curves on the clean data, and the effect of the duplicate rows.*

---

## What drives quality

![Data overview](figures/fig1_data_overview.png)

*Most wines score 5 or 6; only 217 of 1,599 score 7 or above. Alcohol has the
strongest positive correlation with quality (+0.48), volatile acidity the
strongest negative one (−0.39).*

![Best model](figures/fig3_best_model.png)

*Confusion matrix for logistic regression, and random forest feature
importance. Alcohol, sulphates and volatile acidity account for over half the
total importance.*

Volatile acidity is mostly acetic acid — the compound that makes wine taste of
vinegar — so a negative correlation with quality is what the chemistry
predicts. Sulphates act as an antimicrobial and antioxidant preservative.

---

## Method

1. **Target** — the 0-10 sensory score becomes binary: good (≥ 7) or not.
2. **Split** — stratified 80/20, so both sides keep the same 13.6% positive rate.
3. **Imbalance** — SMOTE, placed *inside* the pipeline. Resampling before the
   split would copy test wines into the training set and inflate every score.
4. **Models** — Logistic Regression (on standardised features), Random Forest
   and XGBoost, 400 trees each.
5. **Validation** — 5-fold stratified cross-validation on the training set,
   then a single evaluation on the held-out test set.
6. **Leakage check** — the whole pipeline is re-run on the de-duplicated data.

---

## Running it

```bash
git clone https://github.com/utkarshagrawal1604-cmyk/wine-quality-ml.git
cd wine-quality-ml
pip install -r requirements.txt
python src/pipeline.py      # trains and prints every metric
python src/figures.py       # regenerates the three figures
```

The dataset downloads itself on the first run. Everything uses a fixed random
seed (42), so the numbers above reproduce exactly.

`notebook.ipynb` walks through the same steps cell by cell and opens in Google
Colab.

---

## Repository layout

```
.
├── src/
│   ├── pipeline.py        training, evaluation, the duplicates check
│   └── figures.py         the three figures
├── results/
│   ├── model_results.csv
│   ├── feature_importance.csv
│   └── duplicates_check.csv
├── figures/
├── notebook.ipynb
└── requirements.txt
```

---

## Limitations

- **One wine style.** These are red *Vinho Verde* wines from one region, so
  the model should not be expected to carry over to other wines.
- **Subjective target.** Quality is a median of at least three tasters' scores,
  not a physical measurement.
- **Few positives.** Only 217 good wines, and 37 in the test set, so the recall
  estimate carries a wide uncertainty.
- **No hyperparameter search.** The settings are sensible defaults, not tuned.
  A nested cross-validated search would be the next step.

## Data

P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis (2009),
*Modeling wine preferences by data mining from physicochemical properties*,
Decision Support Systems 47(4), 547-553. UCI Machine Learning Repository.
