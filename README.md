# Intelligent Loan Approval System — SecureTrust Bank

An end-to-end Machine Learning classification pipeline built for **SecureTrust Bank** to automate loan eligibility pre-screening, reduce manual underwriting bias, and minimize credit default risks across urban and rural India[cite: 1].

---

## Business Problem
SecureTrust Bank processes hundreds of personal, home, car, education, and business loan applications daily across urban, semi-urban, and rural regions of India[cite: 1]. Their legacy manual verification workflow suffered from slow turnaround times, subjective inconsistency, and two costly errors:
1. **False Rejections:** Creditworthy customers getting rejected, resulting in lost business.
2. **False Approvals:** High-risk applicants getting approved, leading to potential financial defaults.

**Objective:** Build an accurate, fast, and unbiased ML classification system to pre-screen applications (`Approved` vs. `Rejected`) prior to final human verification.

---

## Dataset Overview
The dataset (`loan_approval_data.csv`) contains **1,000 applicant records** and **20 features**:

| Category | Features |
| :--- | :--- |
| **Identifier** | `Applicant_ID` (dropped prior to modeling) |
| **Demographics** | `Age`, `Gender`, `Marital_Status`, `Dependents`, `Education_Level`, `Property_Area` |
| **Employment & Income** | `Employment_Status`, `Employer_Category`, `Applicant_Income`, `Coapplicant_Income` |
| **Financial & Credit Health** | `Credit_Score`, `Existing_Loans`, `DTI_Ratio`, `Savings`, `Collateral_Value` |
| **Loan Details** | `Loan_Amount`, `Loan_Term`, `Loan_Purpose` |
| **Target Variable** | `Loan_Approved` (`Yes` / `No` → encoded as `1` / `0`) |

---

## Project Workflow
1. **Data Cleaning & Imputation:**
   - Handled missing values (50 missing entries per column) using `SimpleImputer(strategy='mean')` for numerical features and `SimpleImputer(strategy='most_frequent')` for categorical features[cite: 1].
2. **Exploratory Data Analysis (EDA):**
   - Analyzed target class distribution: **62.1% Rejected** (`621`) vs. **37.9% Approved** (`379`)[cite: 1].
   - Visualized distributions and outliers across `Applicant_Income`, `Coapplicant_Income`, `Credit_Score`, `DTI_Ratio`, `Savings`, `Age`, and `Existing_Loans` segmented by approval status[cite: 1].
   - Observed strong separation between approved and rejected applicants along `Credit_Score` and `DTI_Ratio`[cite: 1].
3. **Feature Encoding & Scaling:**
   - Dropped `Applicant_ID` and encoded `Education_Level` and `Loan_Approved` via `LabelEncoder`[cite: 1].
   - Applied `OneHotEncoder` to nominal categorical variables (`Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Gender`, `Employer_Category`)[cite: 1].
   - Applied feature scaling (`StandardScaler`) on training and test splits (`80/20` split, 200 test samples).
4. **Model Training & Evaluation:**
   - Trained and evaluated **Logistic Regression**, **K-Nearest Neighbors (KNN)**, and **Gaussian Naive Bayes** across Accuracy, Precision, Recall, F1-Score, and Confusion Matrices.

---

## Model Comparison & Results (Test Set: 200 Samples)

| Model | Accuracy | Precision | Recall | F1-Score | Confusion Matrix (`[[TN, FP], [FN, TP]]`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **87.5%** | **0.7903** | **0.8033** | **0.7967** | `[[126, 13], [12, 49]]` |
| **Gaussian Naive Bayes** | 86.5% | 0.7833 | 0.7705 | 0.7769 | `[[126, 13], [14, 47]]` |
| **K-Nearest Neighbors (KNN)** | 75.5% | 0.6200 | 0.5082 | 0.5586 | `[[120, 19], [30, 31]]` |

### Key Takeaways
* **Best Model — Logistic Regression:** Outperformed both Naive Bayes and KNN across every metric (`87.5%` accuracy, `0.7967` F1-score). Out of 200 test applications, it correctly classified **175 cases** (`126` True Negatives and `49` True Positives), limiting false approvals to **13** and false rejections to **12**.
* **Strong Runner-Up — Gaussian Naive Bayes:** Achieved `86.5%` accuracy and `0.7769` F1-score, matching Logistic Regression's false approval count (`13`) with only `2` additional false rejections (`14`).
* **KNN Limitations:** Struggled with the higher-dimensional one-hot encoded feature space (`75.5%` accuracy, `0.5082` recall), missing `30` creditworthy applicants.

---

## Tech Stack
* **Language:** Python 3.x
* **Data Manipulation:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn`

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Rupayan24/securetrust-loan-approval-prediction.git](https://github.com/Rupayan24/securetrust-loan-approval-prediction.git)
   cd securetrust-loan-approval-prediction
