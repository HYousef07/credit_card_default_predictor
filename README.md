# 💳 Credit Card Default Predictor

Predicting whether a credit card customer will **miss next month's payment**, using 30,000 real bank customers' records. The project covers the full pipeline, from data cleaning and feature selection to four tuned models, statistical testing and a fairness check.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

> Group project (team of two) for TU Dublin's *AI: Theory to Practice* module, Sept–Dec 2026.
> **CA1:** data understanding, cleaning, PCA and feature selection. **CA2:** feature engineering, modelling, hyperparameter tuning and evaluation.

---

## 🏆 Results at a glance

Tested once on 5,993 held-out customers (1,326 defaulters):

| Model | F1 | Recall | Precision | ROC-AUC |
|---|---|---|---|---|
| Always "no default" (baseline) | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.517 | 0.618 | 0.444 | 0.752 |
| k-NN (with SMOTE) | 0.512 | 0.653 | 0.421 | 0.762 |
| Decision tree | 0.511 | 0.614 | 0.438 | 0.757 |
| **DNN (Keras)** | **0.528** | 0.627 | **0.457** | **0.776** |

- The **DNN** gave the best balance: it caught 831 of 1,326 defaulters with 1.19 false alarms per defaulter caught.
- The baseline is 77.9% accurate but catches **no** defaulters, so accuracy isn't used to judge the models.
- Every model scored about 0.01 lower on the test set than in cross-validation, within normal fold-to-fold variation, so tuning didn't overfit.

## 🧠 The problem

Binary classification: will a customer **default** (1) or **not** (0) next month? Only about **22%** default, so a model that always says "no default" looks good on accuracy while being useless. Missing a real defaulter costs a bank more than a false alarm, so **F1** is the main metric, with recall, precision and ROC-AUC alongside it.

## 📊 Data

**Default of Credit Card Clients** from the UCI Machine Learning Repository (Yeh, 2009), [doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H), licensed CC BY 4.0.

- 30,000 customers of a Taiwanese bank, April–September 2005
- Credit limit, profile (sex, education, marriage, age), 6 months of repayment status, bill amounts and payments
- No missing values; 35 duplicate rows removed

## 🔧 CA1: Preparing the data

1. **EDA:** distributions, box plots, scatter plots and a correlation heatmap
2. **Stratified 80/20 split** *before* any fitting (23,972 train / 5,993 test, both 22.1% default)
3. **Outliers:** detected with IQR and **kept**, because they're real high-balance customers and many of them default
4. **Encoding, log transforms** (payment skew cut from 10.7–32 to about -1) **and scaling**
5. **PCA** on the six bill amounts: PC1 explains **90.6%** of their variance
6. **Feature selection** with a correlation filter and backward elimination with **VIF < 5**
7. **Leakage checks** to confirm no feature reveals the target

## ⚙️ CA2: Modelling and evaluation

**Feature engineering:** two new features from repayment history. `MONTHS_LATE` counts late months out of six, and `EVER_LATE` flags anyone late at least once. Default risk rises from 11.6% for never-late customers to 69.8% for those late every month.

**Leakage-safe validation:** 5-fold stratified cross-validation on the training set only, with scaling and SMOTE inside a `Pipeline` so they're fitted on training folds only. The test set was used exactly once.

**Class imbalance:** class weights for logistic regression, the decision tree and the DNN, and SMOTE (imbalanced-learn) for k-NN. Recall roughly doubled, for example from 0.35 to 0.62 for the DNN.

**Overfitting control:** depth and leaf-size limits on the tree, a large *k* for k-NN, and dropout (0.3) plus early stopping for the DNN.

**DNN:** Keras with two hidden layers and ReLU, dropout 0.3, a sigmoid output, the Adam optimiser (learning rate 0.001), binary cross-entropy and class weights.

**Hyperparameter tuning:** `GridSearchCV` for the traditional models and a manual CV loop for the DNN, picking settings by mean validation F1. k-NN gained the most (F1 0.483 → 0.522).

**Statistical significance:** 1,000-sample bootstrap confidence intervals and **McNemar's test** with a Bonferroni correction. The DNN is significantly better than the decision tree and k-NN. Against logistic regression it ranks customers better (ROC-AUC) but its final yes/no decisions aren't significantly better.

## ⚖️ Fairness check

Credit scoring is classed as high-risk AI under the EU AI Act, so we compared men and women:

- **Recall** was similar for both groups in every model (within 3.3 points).
- The **DNN flagged men as risky 6.8 points more often** than women (34.5% vs 27.7%), a bigger gap than the real difference in default rates (24.4% vs 20.7%).
- The next checks we planned were age bands, education, marital status and combined groups such as young men, with a significance check for small groups.

## ▶️ Run it yourself

```bash
git clone https://github.com/HYousef07/credit_card_default_predictor.git
cd credit_card_default_predictor
pip install -r requirements.txt
```

1. Download `default of credit card clients.xlsx` from the [UCI page](https://doi.org/10.24432/C55S3H).
2. Make a folder called `Data` in the project's main folder and put the file inside it.
3. Open `Notebooks/notebook.ipynb` and run all the cells.

## 📁 What's in the repo

| Path | What it is |
|---|---|
| `Notebooks/notebook.ipynb` | The full analysis and modelling |
| `Notebooks/models/` | Saved models |
| `docs/` | CA1 and CA2 reports and presentations, planning documents and the bias analysis |

## 👥 Team

- **Hady Yousef:** k-NN, decision tree and DNN
- **Youssef Sakkaf:** logistic regression, decision tree and DNN
