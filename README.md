# Predicting Player Reception of Steam Games from Store-Page Information

Course project for Introduction to Machine Learning (UNC Charlotte, Fall 2026).

**Task:** binary classification. Predict whether a Steam game will be *well-received*
(at least 80% positive user reviews, Steam's "Very Positive" threshold) using only
information on its store page at launch: price, release date, genres, Steam
categories, community tags, platforms, achievements and developer/publisher history.

**Data:** [Steam Store Games (Clean Dataset)](https://www.kaggle.com/datasets/nikdavis/steam-store-games)
by Nik Davis: 27,075 games, 18 columns. Games with at least 20 reviews are kept
(16,807 games), and 97 features are engineered. Review counts, owners and playtime
are excluded to avoid target leakage.

**Models:** Logistic Regression, Random Forest, Histogram-based Gradient Boosting,
each tuned with 5-fold stratified cross-validation (grid search on ROC-AUC).

## Results (held-out 20% test set, 3,362 games)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline | 0.559 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.665 | 0.642 | 0.545 | 0.590 | 0.718 |
| Random Forest | 0.688 | 0.670 | 0.575 | 0.619 | 0.755 |
| Gradient Boosting | **0.693** | **0.670** | **0.599** | **0.633** | **0.760** |

## Repository layout

```
steam_reception.py   full pipeline: EDA, preprocessing, training, evaluation, figures
data/steam.csv       dataset
figures/             all plots used in the report
results/             metrics (CSV/JSON), feature importances, coefficients
report/              LaTeX source and PDF of the report
```

## How to run

```bash
pip install -r requirements.txt
python steam_reception.py
```

The full run takes about 6 minutes on a 2-core machine (most of it is the Random
Forest grid search). All figures and result files are regenerated; random seed 42.
