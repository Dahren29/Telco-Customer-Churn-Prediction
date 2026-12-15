# Telco Customer Churn Prediction & Revenue Loss Analysis

## 1. Project Overview

This project analyses customer churn for a telecommunications provider and compares two classification models for identifying customers at risk of leaving. It also measures the monthly recurring revenue (MRR) associated with churn, so retention efforts can be prioritised by both churn risk and customer charges.

The analysis is implemented in a Jupyter notebook using the supplied customer dataset. It includes data profiling, feature engineering, leakage checks, model tuning and test-set evaluation, along with churn and revenue-focused visualisations and segment analysis.

## 2. Problem Statement

The company earns recurring revenue from phone and internet subscriptions but loses customers. Acquiring new customers can be more expensive than retaining existing ones, so the business needs to identify customers at risk and understand which customer groups are associated with churn and lost monthly revenue.

## 3. Project Objectives

- Profile and prepare the Telco customer dataset for analysis.
- Explore customer churn rates and monthly recurring revenue by customer segment.
- Engineer useful customer features and identify target leakage in the supplied text.
- Train and compare Logistic Regression and Random Forest churn classifiers.
- Evaluate the models on a stratified holdout test set using classification and revenue-capture metrics.
- Translate the analysis into retention recommendations.

## 4. Dataset Description

The input file, [`telco_churn_with_all_feedback.csv`](./telco_churn_with_all_feedback.csv), contains **7,043 customers and 23 columns**. Its fields cover:

- Customer attributes: gender, senior-citizen status, partner and dependents.
- Account and service details: tenure, phone and internet services, add-ons, contract, billing and payment method.
- Charges: `MonthlyCharges` and `TotalCharges`.
- Outcome: `Churn` (`Yes`/`No`).
- Text: `PromptInput` and `CustomerFeedback`.

The notebook treats `Churn` as the binary target. The two text columns are present in the dataset but are excluded from the final model features because the prompt contains the churn label and the feedback derived from it introduces leakage.

## 5. Technologies and Libraries Used

- Python in Jupyter Notebook
- pandas and NumPy for data manipulation
- scikit-learn for preprocessing, splitting, classification and metrics
- Matplotlib for plots
- TextBlob for the exploratory feedback-sentiment calculation

The notebook metadata identifies a Python 3.14.0 kernel. The project does not include a dependency lockfile or pinned package versions.

## 6. Data Cleaning and Preprocessing

- The initial dataset inspection found no pandas null values, duplicate rows or duplicate customer IDs.
- `TotalCharges` is loaded as text. Converting it to numeric reveals **11 non-numeric/blank values**; these correspond to customers with zero tenure. The notebook fills those values with `0`.
- `Churn` is mapped to a numeric target (`No = 0`, `Yes = 1`).
- `customerID` is removed because it is an identifier, not a predictive input.
- Categorical inputs are one-hot encoded with the first category dropped, producing **33 model input features**.
- The data is split into training and test sets using an 80/20 stratified split with `random_state=42`. The training set contains 5,634 customers and the test set 1,409; both retain a 26.54% churn rate.
- Logistic Regression inputs are standardized. The scaler is fitted on training data and then applied to validation/test data. Random Forest is trained on unscaled features.
- Both classifiers use `class_weight="balanced"` to account for the minority churn class.

## 7. Exploratory Data Analysis

The notebook profiles numeric features and examines churn by contract, internet service and payment method. It also calculates Pearson and Spearman correlations between numeric features and churn.

The notebook generates a model-metric comparison chart, confusion matrices and a Random Forest feature-importance chart in the notebook. These are inline outputs; no separate image files are included in the project folder.

## 8. Feature Engineering and Selection

Three engineered customer features are included in the final model inputs:

- `num_services`: count of “Yes” values across OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV and StreamingMovies.
- `has_family`: 1 if the customer has a partner or dependents, otherwise 0.
- `is_new_customer`: 1 if tenure is 12 months or less, otherwise 0.

The notebook also calculates `feedback_sentiment` with TextBlob and tests its relationship with churn. Its Pearson correlation with churn is -0.538, and adding it increases the Random Forest ROC-AUC from 0.852 to 0.932. However, `PromptInput` contains the churn label in 100% of rows and the generated feedback reflects that prompt. This is target leakage, so `PromptInput`, `CustomerFeedback` and `feedback_sentiment` are excluded from the final models.

No separate feature-selection algorithm is used. The final feature set consists of the retained engineered features, numeric customer attributes and one-hot-encoded categorical attributes.

## 9. Machine Learning Algorithms Implemented

### Logistic Regression

An interpretable linear classifier. The notebook tests `C` values of 0.01, 0.1, 1 and 10 using validation F1-score. The selected value is **`C=0.1`**. The final model uses `max_iter=1000` and balanced class weights.

### Random Forest

A tree-ensemble classifier for non-linear relationships. The notebook tests `max_depth` values of 3, 5, 8 and 12 and `min_samples_leaf` values of 1, 5 and 10, using 100 trees and validation F1-score. The selected settings are **`max_depth=12`** and **`min_samples_leaf=5`**. The final model uses `random_state=42` and balanced class weights.

## 10. Model Training and Testing

The holdout test set is kept separate while tuning. The training data is split again, stratified, into a 75% fit subset (4,225 customers) and a 25% validation subset (1,409 customers). The best settings are selected by validation F1-score, after which each final model is fitted on the full 5,634-customer training set and evaluated on the test set.

The saved notebook evaluates its final models on the 1,409 test customers. `predict()` supplies class predictions and `predict_proba()` supplies churn-risk probabilities for ROC-AUC.

## 11. Model Evaluation Metrics and Actual Results

The following are the notebook’s saved **test-set** results:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.750 | 0.768 |
| Precision | 0.519 | 0.543 |
| Recall | 0.824 | 0.789 |
| F1-score | 0.636 | 0.643 |
| ROC-AUC | 0.849 | 0.852 |
| Churners identified (of 374) | 308 | 295 |
| Churned monthly revenue captured | 86.2% ($24,114.90 of $27,975.75) | 81.3% ($22,753.00 of $27,975.75) |

Accuracy alone can be misleading because 73.46% of the dataset did not churn. Recall is important when the objective is to identify as many churners as possible; precision matters because false-positive retention alerts can consume campaign resources. In this test, Logistic Regression has higher recall and captures more churned monthly charges, while Random Forest has slightly higher accuracy, precision, F1-score and ROC-AUC.

## 12. Customer Churn Prediction

The notebook uses the final Logistic Regression and Random Forest models to predict churn for the held-out test customers. Their predicted probabilities can rank customers by estimated churn risk; the reported class predictions use each estimator’s default prediction threshold. The notebook does not save a reusable model artifact, generate a separate scored-customer file or provide a deployed prediction service.

## 13. Revenue Loss Calculation Methodology

The analysis uses `MonthlyCharges` as the monthly recurring revenue associated with each customer. It maps churn to 1/0 and calculates:

```text
Churned monthly revenue = sum(Churn indicator × MonthlyCharges)
Total monthly revenue   = sum(MonthlyCharges)
MRR Churn Rate          = Churned monthly revenue / Total monthly revenue × 100
```

Across the full dataset, churned monthly charges total **$139,130.85** out of **$456,116.60**, giving an **MRR Churn Rate of 30.50%**. The customer-count churn rate is **26.54%**.

For model revenue capture, the notebook looks only at test-set customers who actually churned. For each model, it sums the `MonthlyCharges` for actual churners that the model also predicted as churners, then divides by the total monthly charges of all actual test-set churners. This measures the share of observed churned monthly charges identified by the model; it is not a forecast of future revenue, lifetime value or campaign return.

For customer segments, lost monthly revenue is calculated as `Churn indicator × MonthlyCharges`. The segment’s share of lost revenue is its lost monthly revenue divided by the total lost monthly revenue. The segment MRR churn rate is its lost monthly revenue divided by all monthly charges within that segment.

## 14. Key Findings and Insights

- MRR Churn Rate (30.50%) exceeds the customer-count churn rate (26.54%). Customers who churn have higher average monthly charges than those who stay: **$74.44 vs. $61.27**.
- Churn rates differ substantially by contract: **42.71%** month-to-month, **11.27%** one-year and **2.83%** two-year. Month-to-month customers account for **86.9%** of lost monthly revenue.
- Customers with tenure of 12 months or less account for **49.6%** of lost monthly revenue; this segment’s MRR churn rate is **56.2%**.
- Fiber-optic customers have a **41.89%** churn rate and account for **82.2%** of lost monthly revenue. Their average monthly charge is **$91.50**, compared with $58.10 for DSL and $21.08 for customers with no internet service.
- Electronic-check customers have a **45.29%** churn rate and account for **60.6%** of lost monthly revenue.
- Internet customers without either online security or tech support have an MRR churn rate of **50.2%**, compared with **17.8%** among internet customers with at least one of those services.
- The combined month-to-month, fiber-optic and electronic-check segment contains **1,307 customers** and accounts for **49.1%** of lost monthly revenue; its segment MRR churn rate is **59.9%**.
- Tenure, contract type, online security and tech support are among the strongest churn-reducing Logistic Regression coefficients. Fiber-optic service, new-customer status and paperless billing are among the strongest churn-increasing coefficients. These are associations in this dataset, not evidence of causation.

## 15. Business Recommendations

- Encourage month-to-month customers to consider one- or two-year contracts, using relevant discounts or service add-ons.
- Focus onboarding and retention support on customers in their first 12 months.
- Review fiber-optic pricing and service quality in light of its high churn rate and monthly charges.
- Encourage customers to use automatic payment methods and investigate friction associated with electronic checks.
- Consider packaging online security or technical support for internet customers who do not currently have either service.
- Prioritise outreach by combining estimated churn risk with monthly charges. The Logistic Regression model is the stronger choice in this evaluation when recall and captured churned revenue matter most; the Random Forest produces fewer false positives in the reported comparison and may suit more capacity-constrained outreach.

These recommendations are based on observed associations and model results. The notebook does not test the effect or cost-effectiveness of retention campaigns.

## 16. Project Structure

```text
.
├── README.md
├── M01092975_CST4215.ipynb          # Analysis, preprocessing, modeling and results
├── telco_churn_with_all_feedback.csv # Customer dataset used by the notebook
├── CST4215_Portfolio_Report.docx     # Portfolio report
├── M01092975_CST4215.pdf             # PDF portfolio document
├── Detailed Instructions of Portfolio.pdf
├── Grading Criteria.pdf
└── Assessment_1 Marking Criteria.pdf
```

## 17. Installation and Setup Instructions

Use Python with Jupyter Notebook. From the project directory, create and activate a virtual environment if desired:

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the libraries imported by the notebook:

```bash
python -m pip install pandas numpy scikit-learn matplotlib textblob jupyter
```

The notebook also contains a `%pip install textblob` cell. Package versions are not pinned in the project.

## 18. How to Run the Project

1. Keep `telco_churn_with_all_feedback.csv` in the same directory as the notebook.
2. From the project directory, start Jupyter:

   ```bash
   jupyter notebook M01092975_CST4215.ipynb
   ```

3. Select the Python environment where the dependencies are installed.
4. Run the notebook cells from top to bottom. The notebook loads the CSV by its relative filename and displays tables and plots inline.

## 19. Conclusion

The notebook shows that churn is associated with a disproportionate share of monthly recurring revenue loss. Both evaluated classifiers distinguish churners from non-churners, with Logistic Regression identifying more churners and capturing a larger share of churned monthly charges on the held-out test set. Contract length, early tenure, internet service, payment method and support add-ons provide useful directions for further investigation and targeted retention testing.