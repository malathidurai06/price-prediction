# Price Prediction with Regression Models

A machine learning project that predicts the median house price of a California district and explains **which factors drive the price**. It compares a dummy baseline with Linear Regression, Random Forest and Gradient Boosting.

## Contents
1. [Problem](#1-problem)
2. [Dataset](#2-dataset)
3. [Project workflow](#3-project-workflow)
4. [Data preparation and feature engineering](#4-data-preparation-and-feature-engineering)
5. [Models used and how they work](#5-models-used-and-how-they-work)
6. [How the models are evaluated](#6-how-the-models-are-evaluated)
7. [Explaining the model (feature importance)](#7-explaining-the-model-feature-importance)
8. [Results](#8-results)
9. [How to run](#9-how-to-run)
10. [Project structure](#10-project-structure)
11. [Limitations](#11-limitations)
12. [Future work](#12-future-work)

---

## 1. Problem
Predict the median house value of a district (a **number in dollars**) from its location, house age, rooms, population, median income and distance to the ocean.

Because the target is a number and not a yes/no label, this is a **regression** task. The key question is: *how far off is the prediction, on average?*

## 2. Dataset
California Housing (`housing.csv`): 20,640 districts, 9 input columns and the target `median_house_value`.

| Column | Meaning |
|---|---|
| longitude, latitude | Location of the district |
| housing_median_age | Median age of houses |
| total_rooms, total_bedrooms | Totals across the district |
| population, households | People and households in the district |
| median_income | Median income (in tens of thousands of dollars) |
| ocean_proximity | Category: <1H OCEAN, INLAND, NEAR OCEAN, NEAR BAY, ISLAND |
| **median_house_value** | **Target: price in dollars** |

Data issues found:
- `total_bedrooms` has **207 missing values**.
- **992 districts** have prices capped at $500,000, so the true price of very expensive areas is hidden.
- `ocean_proximity` is text, so it must be converted to numbers.

## 3. Project workflow
```
Load data
   |
Explore (target distribution, missing values, capped prices)
   |
Feature engineering (3 ratio features)
   |
Split: 80% train (16,512) / 20% test (4,128)
   |
Preprocessing pipeline:
   numbers  -> median imputation -> scaling
   category -> one-hot encoding
   |
Train 4 models: Dummy, Linear Regression, Random Forest, Gradient Boosting
   |
5-fold cross-validation on training data
   |
Final test: MAE, RMSE, R-squared
   |
Plots: actual vs predicted, residuals, feature importance
```

## 4. Data preparation and feature engineering

**Ratio features.** Raw totals mostly reflect how big a district is, not how expensive its houses are. Ratios describe the houses better:

| New feature | Formula | Why it helps |
|---|---|---|
| rooms_per_household | total_rooms / households | Average house size |
| bedrooms_per_room | total_bedrooms / total_rooms | Layout of the house |
| population_per_household | population / households | Crowding |

**Preprocessing pipeline.** Everything is inside one pipeline, so each step learns only from training data and the test set never leaks in.
- **Median imputation** fills missing numbers. The median is not affected by extreme values.
- **Scaling** (StandardScaler) puts numbers on the same scale. Linear regression needs this. Tree models do not, but it does no harm.
- **One-hot encoding** turns `ocean_proximity` into separate 0/1 columns.

## 5. Models used and how they work

### Model 0: Dummy regressor (baseline)
Always predicts the average price. It has no intelligence, so it sets the **floor**. Any real model must beat it clearly, otherwise the features carry no signal.

### Model 1: Linear Regression
Fits one straight-line formula:

`price = w1 x income + w2 x rooms + ... + intercept`

The weights are chosen to minimise squared error. It is fast and easy to explain, but it can only learn **straight-line** relationships. House prices depend on location in a non-linear way (for example, coastal areas), so it underfits.

### Model 2: Random Forest Regressor (200 trees)
Builds many decision trees, each on a random sample of districts and a random subset of features at each split. For a regression task, every tree predicts a price and the forest **averages** them.
- `n_estimators=200`: number of trees.
- `min_samples_leaf=2`: a leaf must contain at least 2 districts, which reduces overfitting.
- **Strength:** captures non-linear patterns and interactions without scaling.
- **Weakness:** each tree is built independently, so mistakes are not corrected.

### Model 3: Gradient Boosting (HistGradientBoostingRegressor)
Builds trees **one after another**. Each new tree focuses on the errors the previous trees made, and adds a small correction. After many rounds the combined model is very accurate.
- **Strength:** usually the most accurate on tabular data, and the histogram version is fast on 20,000 rows.
- **Weakness:** more settings to tune, and can overfit if pushed too far.

### Random Forest vs Gradient Boosting in one line
Forest = many independent trees **averaged**. Boosting = trees **built in sequence, each fixing the last one's mistakes**.

## 6. How the models are evaluated

| Metric | Meaning | How to read it |
|---|---|---|
| **MAE** | Average absolute error in dollars | "On average the prediction is off by $X" |
| **RMSE** | Square root of the average squared error | Like MAE but punishes big mistakes more |
| **R-squared** | Share of price variation explained | 1.0 is perfect, 0 is as bad as the dummy |

**Cross-validation (5 folds):** the training data is split into 5 parts. A model trains on 4 and is checked on the 5th, rotating five times. This gives a more reliable estimate than one split.

**Residual plot:** residual = actual price - predicted price. A good model has errors centred on zero with no strong pattern.

## 7. Explaining the model (feature importance)
**Permutation importance** shuffles one column in the test set and measures how much the error grows. A big increase means the model relied on that feature. The top drivers were latitude, median income, longitude, population per household and ocean proximity. So **where the district is** and **how much people earn there** matter most.

## 8. Results

| Model | CV RMSE ($) | Test MAE ($) | Test RMSE ($) | Test R-squared |
|---|---|---|---|---|
| Dummy (mean price) | 115,617 | 90,607 | 114,486 | 0.00 |
| Linear Regression | 67,859 | 49,645 | 69,127 | 0.64 |
| Random Forest | 50,120 | 31,758 | 49,447 | 0.81 |
| **Gradient Boosting** | **47,016** | **30,579** | **46,260** | **0.84** |

**Reading the table**
- Every real model beats the dummy by a large margin, so the features are useful.
- Linear Regression is far behind the tree models, so the relationships are **non-linear**.
- Gradient Boosting is the best: its average error is about **$30,600** and it explains **84%** of price variation.
- CV and test errors are close, so the model is not badly overfitted.

Numbers can shift slightly with different library versions.

## 9. How to run
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook price-prediction.ipynb
```
Select the `.venv` kernel and run all cells. `housing.csv` must be in the same folder as the notebook. Running all cells takes about 1 to 2 minutes because of the cross-validation.

## 10. Project structure
```
price-prediction/
├── price-prediction.ipynb   # full project: code, plots, explanations
├── housing.csv              # dataset
├── requirements.txt         # Python libraries
├── plots/                   # saved figures
├── .gitignore
└── README.md
```

## 11. Limitations
- Data is from the **1990 census** and describes districts, not individual houses.
- Prices above **$500,000 are capped**, so very expensive areas are predicted poorly.
- Errors are large for high-priced districts, because there are fewer examples and the cap hides the real prices.
- No hyperparameter tuning and no external validation.
- Educational project only, not a valuation tool.

## 12. Future work
- Tune Random Forest and Gradient Boosting with `GridSearchCV` or `RandomizedSearchCV`.
- Try XGBoost or LightGBM.
- Predict the log of the price to reduce the effect of expensive districts.
- Remove or model the capped prices separately.
- Add a map plot of predicted vs actual prices.
- Build a small Streamlit app where a user enters district details and gets a price estimate.
