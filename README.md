# ML Lab — Model Selection & Evaluation Simulator

An interactive Streamlit learning simulator for Assignment-2. It uses practical real-world cases from healthcare, finance, retail, transport, cybersecurity, manufacturing and electrical/energy systems.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Upload `app.py`, `requirements.txt`, and `README.md` to the root of your GitHub repository.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Create an app using your repository, branch `main`, and main file `app.py`.
4. Deploy and test the public URL.

## Modules

- **Explore cases:** 36 practical case studies with task type, record count, feature count and type, class balance, relationship shape, interpretability need, prediction-time constraint and noise profile. The case bank includes general real-world examples and retains electrical/energy cases to align with the course domain.
- **Choose a model:** the learner selects classification/regression and one of six algorithms. The simulator checks task compatibility, algorithm capability, data size/speed, feature type/scale, relationship shape, interpretability, and noise/class balance. It returns a pass/fail table and expert recommendation.
- **Train & compare:** fit real scikit-learn estimators on a generated demo dataset or an uploaded CSV. Displays held-out classification/regression metrics and confusion matrix; optional 5-fold cross-validation is available.
- **Inject & diagnose:** controlled demonstrations for underfitting, overfitting, class imbalance, unscaled features and data leakage. Learners identify the issue and select a corrective action.
- **Progress & metrics:** practice score, classification and regression hand calculations, three-case comparison and references.

## Important notes

- Generated datasets are synthetic teaching data. Upload representative labelled data for genuine empirical conclusions.
- The Linear Regression option is represented by Logistic Regression when the selected task is classification, because ordinary Linear Regression is not a classifier. Naive Bayes is not applicable to continuous-target regression.
- The model-selection rules are transparent educational heuristics, not universal guarantees. Real selection requires validation, cross-validation, leakage-safe preprocessing and domain-specific error costs.
- The simulator does not replace engineering, medical, financial or safety validation.

## AI tool disclosure

Edit the disclosure in your submission to accurately describe how AI assistance was used. Do not claim independent authorship of code you did not write or review.
