# Hybrid ML Model Selection & Evaluation Simulator

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy free with Streamlit Community Cloud
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and this README.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Select the repository, branch, and `app.py` as the main file.
4. Deploy, then open the public URL and test it in a private browser window.

## What it does
- 30 electrical-engineering ML case-study profiles.
- CSV upload or synthetic demo datasets for motor bearing faults, transformer faults, and feeder load.
- Real fitting and held-out test evaluation for six algorithm families.
- Classification metrics (accuracy, macro precision/recall/F1, confusion matrix).
- Regression metrics (MAE, RMSE, R²).
- Five controlled diagnosis scenarios: underfitting, overfitting, imbalance, unscaled features, and leakage.
- Correct diagnosis/fix scoring, hand calculations, three-case analysis, and viva prompts.

## Important algorithm note
The assignment lists Linear Regression, Naive Bayes, Decision Tree, Random Forest, KNN, and SVM. Naive Bayes is a classification family, not a standard regression estimator. For a classification target, the simulator uses Logistic Regression as the classification counterpart for the assignment's linear-model slot and labels this in the interface. For regression, Naive Bayes is marked not applicable; the other five models are trained with their regression estimators.

## Academic and data limitations
- The three demo datasets are synthetic and are labelled as such. They demonstrate actual estimator fitting, not field-validated performance.
- Case-bank record counts and profiles are scenario specifications, not actual uploaded data.
- The injected diagnosis module is a controlled teaching exercise. For the unscaled scenario, compare scaled and unscaled versions on the same split before drawing conclusions.
- Before using a real CSV, ensure one row represents one independent observation, the target is correctly selected, and features do not contain future/target-derived information.
- For robust model selection, use cross-validation and a final untouched test set. Never use the test set to tune hyperparameters.
- This is an educational simulator, not a safety-critical engineering decision tool.

## AI assistance disclosure
Edit to reflect actual use: "An AI coding assistant was used to help draft and debug parts of the application. I reviewed and tested the implementation and can explain the implemented algorithms, preprocessing, metrics, and diagnostic rules."
