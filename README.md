# Intelligent Loan Approval System — SecureTrust Bank

An end-to-end Machine Learning solution designed to automate and standardize loan eligibility screening for **SecureTrust Bank**. By analyzing applicant demographics, income, savings, collateral, and credit bureau metrics, the system predicts whether a loan application should be **Approved** or **Rejected** prior to final human verification.

---

## Business Problem
SecureTrust Bank processes hundreds of personal, home, car, education, and business loan applications daily across urban, semi-urban, and rural regions of India. Their legacy manual verification workflow suffered from delays, inconsistency, and two major financial risks:
1. **False Rejections:** Creditworthy customers getting rejected, resulting in lost business.
2. **False Approvals:** High-risk applicants getting approved, leading to potential loan defaults.

**Objective:** Build an accurate, fast, and unbiased ML classification model to pre-screen applications and support loan officers with data-driven decisions.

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
   - Resolved missing values (~5% across columns) using `SimpleImputer(strategy='mean')` for numerical features and `SimpleImputer(strategy='most_frequent')` for categorical features.
2. **Exploratory Data Analysis (EDA):**
   - Analyzed target class balance (~62.1% Rejected vs. ~37.9% Approved).
   - Visualized distributions and outlier behavior across `Applicant_Income`, `Coapplicant_Income`, `Credit_Score`, `DTI_Ratio`, `Savings`, `Age`, and `Existing_Loans` segmented by approval status.
   - Identified `Credit_Score` and `DTI_Ratio` as primary separators between approved and rejected applicants.
3. **Feature Encoding & Scaling:**
   - Encoded binary variables (`Education_Level`, `Loan_Approved`) with `LabelEncoder` and multi-class nominal features with `OneHotEncoder`.
   - Scaled numerical features for distance- and gradient-based classifiers.
4. **Model Training & Evaluation:**
   - Trained and compared classification algorithms *(e.g., Logistic Regression, K-Nearest Neighbors, Naive Bayes, Decision Tree, Random Forest)* using Accuracy, Precision, Recall, F1-Score, and Confusion Matrices.

---

## Key Results
*(Update this table with your final notebook metrics)*

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | `XX.X%` | `0.XX` | `0.XX` | `0.XX` |
| K-Nearest Neighbors (KNN) | `XX.X%` | `0.XX` | `0.XX` | `0.XX` |
| Gaussian Naive Bayes | `XX.X%` | `0.XX` | `0.XX` | `0.XX` |
| Random Forest | `XX.X%` | `0.XX` | `0.XX` | `0.XX` |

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
   git clone [https://github.com/](https://github.com/)<your-username>/securetrust-loan-approval-prediction.git
   cd securetrust-loan-approval-prediction
