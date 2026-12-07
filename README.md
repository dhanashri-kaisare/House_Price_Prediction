# Bengaluru Real Estate Valuation & SQL Market Intelligence

An end-to-end supervised machine learning and DuckDB SQL analytics application built on **13,320 Bengaluru real estate listings**, featuring domain-aware data cleaning, 5-fold cross-validation model benchmarking, tree-ensemble uncertainty intervals (10th–90th percentile), and automated CI data contracts.

**Live Demo:** [housepriceprediction-qmspzn8naktbtpnjtytfsq.streamlit.app](https://housepriceprediction-qmspzn8naktbtpnjtytfsq.streamlit.app/)

---

## Key Engineering Highlights
- **Domain-Aware Cleaning & Outlier Filtering:** Parsed range-based square footage (`2100 - 2850`), consolidated low-frequency localities (`< 10` listings $\rightarrow$ `other`), removed impossible BHK-to-area ratios (`< 300 sq ft/BHK`), and filtered locality-level price-per-sq-ft outliers ($\mu \pm 1\sigma$), retaining **7,286 clean mid-market listings**.
- **Honest 5-Fold Cross-Validation & Benchmarking:** Evaluated Dummy Baseline, Linear Regression, Random Forest, and Gradient Boosting across 5-fold CV before selecting Linear Regression (**0.832 CV R²**, **0.855 Holdout R²**, **₹17.4 L MAE** vs. **₹52.4 L** baseline).
- **10th–90th Percentile Uncertainty Ranges:** Pairs point valuation estimates with empirical 10th–90th percentile intervals computed across Random Forest decision trees alongside comparable locality transactions.
- **Live DuckDB SQL Market Analytics:** Executes locality and BHK price-per-sq-ft benchmark queries directly against the cleaned dataset inside the Streamlit app.
- **Automated CI Data Contracts:** Verified schema integrity, artifact loading, and prediction bounds via `pytest` in GitHub Actions (`.github/workflows/ci.yml`).

---

## Repository Structure
```text
├── .github/workflows/ci.yml           # Automated pytest CI pipeline
├── app.py                             # Streamlit valuation & DuckDB SQL dashboard
├── train_and_evaluate.py              # End-to-end cleaning, 5-fold CV, and model bundling
├── data/cleaned_bengaluru_housing.csv # Cleaned dataset (7,286 rows)
├── artifacts/model_bundle.joblib      # Serialized preprocessor, Linear + RF models, metrics
├── tests/test_pipeline.py             # Automated data, model, and prediction tests
├── EDA_updated.ipynb                  # Exploratory analysis and outlier diagnostics
└── requirements.txt                   # Pinned Python dependencies



Run Locally

git clone [https://github.com/dhanashri-kaisare/House_Price_Prediction.git](https://github.com/dhanashri-kaisare/House_Price_Prediction.git)
cd House_Price_Prediction
pip install -r requirements.txt
python train_and_evaluate.py
streamlit run app.py
