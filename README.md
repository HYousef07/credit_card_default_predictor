# 💳 Credit Card Default Predictor

Getting 30,000 real bank customers' records ready to answer one question: **will this customer miss next month's credit card payment?**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/stage-data%20prep%20done%2C%20modelling%20next-yellow)

> Group project for TU Dublin's ML module. **Part 1 (this stage)** is data understanding, cleaning, PCA and feature selection. **Part 2** builds and evaluates the models.

---

## 🧠 The problem

Binary classification: predict whether a customer will **default** (1) or **not** (0) next month. Defaulters are the minority (about **22%**), so the data has to be handled carefully to avoid a model that just predicts "no default" every time.

## 📊 Data

**Default of Credit Card Clients** from the UCI Machine Learning Repository (Yeh, 2009), [doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H), licensed under CC BY 4.0.

- 30,000 customers of a Taiwanese bank, April–September 2005
- 25 columns: profile (age, sex, education, marriage), credit limit, 6 months of repayment status, bill amounts and payments
- No missing values

## 🔧 What we did

1. **EDA:** summary statistics, distributions, box plots, scatter plots and a correlation heatmap
2. **Data-quality checks:** IDs, duplicates, data types, undocumented categories and impossible values
3. **Stratified train/test split** *before* any fitting, so the test set never influences a decision
4. **Outliers:** detected with IQR on the training set only, then **kept**. They're real high-balance customers, and removing them would throw away thousands of rows, including defaulters
5. **Encoding, log transforms and scaling**
6. **PCA** on the six highly correlated monthly bill amounts: PC1 alone explains **90.6%** of their variance
7. **Feature selection:** filter checks, avoiding the dummy-variable trap, and backward elimination with **VIF**
8. **Leakage checks** to confirm no feature reveals the target

## 📦 Output of this stage

- **20 final features:** 4 repayment-status, 9 amount and 7 profile features
- **23,972 training rows and 5,993 test rows**, both with the same 22.13% default rate thanks to the stratified split
- Ready to hand over to the modelling stage

## 🔍 A few findings

- Last month's repayment status (`PAY_1`) is the strongest single signal of default (correlation 0.325)
- Bill amounts barely relate to default on their own (correlation close to 0), which is why 4 of the 6 were dropped
- Customers in one education group (`EDUCATION_4`) default far less (7.4% vs about 22%), so that column was kept even though it's rare

## ▶️ Run it yourself

```bash
git clone https://github.com/HYousef07/credit_card_default_predictor.git
cd credit_card_default_predictor
pip install pandas numpy scikit-learn matplotlib seaborn statsmodels openpyxl
```

1. Download `default of credit card clients.xlsx` from the [UCI page](https://doi.org/10.24432/C55S3H).
2. Make a folder called `Data` in the project's main folder and put the file inside it.
3. Open `Notebooks/notebook.ipynb` and run all the cells.

## 📁 What's in the repo

| Path | What it is |
|---|---|
| `Notebooks/notebook.ipynb` | The full analysis |
| `docs/` | Planning documents, report and presentation |

## 🗺️ Next

Train and compare classification models, pick metrics that suit the class imbalance (recall, F1, ROC-AUC rather than plain accuracy), and keep all preprocessing inside a pipeline to prevent leakage.
