
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score,
    classification_report
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.base import clone
import random, io, json, time

st.set_page_config(page_title="Hybrid ML Simulator", page_icon="⚡", layout="wide")

st.markdown("""
<style>
.main {background:#f6f8fc}
.hero {padding:1.2rem 1.4rem;border-radius:16px;background:linear-gradient(115deg,#10243a,#1769aa);color:white;margin-bottom:1rem}
.hero h1 {color:white;margin:0}.hero p {color:#e4eff9;margin:.35rem 0 0}
.small-muted {color:#64748b;font-size:.9rem}
div[data-testid="stMetric"] {background:white;padding:12px;border:1px solid #e5eaf1;border-radius:12px}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>Hybrid ML Model Selection & Evaluation Simulator</h1><p>Real model training • Practical case studies • Injected faults • Diagnosis • Corrective actions • Scoring</p></div>', unsafe_allow_html=True)

ALGORITHMS = ["Linear Regression", "Naive Bayes", "Decision Tree", "Random Forest", "KNN", "SVM"]
PROBLEMS = {
    "underfitting": ("Underfitting (high bias)", "Training and testing performance are both weak. The model is too simple to capture the pattern.", "Increase model capacity, add meaningful features, or reduce excessive regularization."),
    "overfitting": ("Overfitting (high variance)", "Training performance is much better than testing performance. The model memorizes training examples.", "Limit depth, regularize, use cross-validation, or collect more representative data."),
    "imbalance": ("Class imbalance", "Overall accuracy can look strong while minority-class recall is poor. Inspect class counts and recall/F1.", "Use class weights or resampling on training data only; evaluate recall, F1 and PR-AUC."),
    "unscaled": ("Unscaled features", "Distance- and margin-based models can be dominated by features with large numeric ranges.", "Fit a scaler on training data only and apply the same transformation to validation/test data."),
    "leakage": ("Data leakage", "A feature contains information unavailable at prediction time or is derived from the target. Test performance becomes unrealistically high.", "Remove the leaking feature and split before fitting preprocessing or feature selection.")
}

# Thirty distinct assignment case studies. These are teaching scenarios, not measured field datasets.
CASE_BANK = [
("Transformer winding fault", "Classification", 8200, 18, "Numeric + categorical", "Imbalanced (8% fault)", "Non-linear", "High", "Near real-time", "Random Forest"),
("Feeder daily peak load", "Regression", 12000, 14, "Numeric + calendar", "N/A", "Seasonal/non-linear", "Medium", "Under 1 second", "Random Forest"),
("Motor bearing fault", "Classification", 5600, 12, "Numeric vibration features", "Moderate imbalance", "Non-linear", "Medium", "Real-time", "SVM"),
("Building energy demand", "Regression", 9500, 10, "Numeric + categorical", "N/A", "Mostly linear", "High", "Under 2 seconds", "Linear Regression"),
("Cable insulation failure", "Classification", 3100, 9, "Numeric + categorical", "Rare failures", "Non-linear", "High", "Fast", "Decision Tree"),
("Power quality event type", "Classification", 15000, 24, "Numeric waveform features", "Balanced", "Non-linear", "Medium", "Fast", "Random Forest"),
("Solar PV output", "Regression", 22000, 11, "Numeric + weather", "N/A", "Non-linear", "Medium", "Fast", "Random Forest"),
("Electricity theft screening", "Classification", 40000, 30, "Numeric + categorical", "Highly imbalanced", "Non-linear", "High", "Batch", "Random Forest"),
("Battery state-of-health", "Regression", 4800, 16, "Numeric", "N/A", "Mostly linear", "High", "Fast", "Linear Regression"),
("Transformer oil condition", "Classification", 2400, 8, "Numeric", "Balanced", "Mostly linear", "High", "Fast", "Naive Bayes"),
("Relay trip prediction", "Classification", 6200, 15, "Numeric + categorical", "Moderate imbalance", "Non-linear", "High", "Real-time", "Decision Tree"),
("EV charging duration", "Regression", 7600, 9, "Numeric + categorical", "N/A", "Non-linear", "Medium", "Fast", "KNN"),
("Wind turbine power", "Regression", 18000, 13, "Numeric + weather", "N/A", "Non-linear", "Low", "Fast", "SVR"),
("Insulator defect detection", "Classification", 5100, 20, "Numeric image descriptors", "Imbalanced", "Non-linear", "Medium", "Fast", "SVM"),
("Smart meter customer segment", "Classification", 9000, 17, "Numeric + categorical", "Balanced", "Non-linear", "Medium", "Batch", "KNN"),
("Generator fuel consumption", "Regression", 4200, 7, "Numeric", "N/A", "Mostly linear", "High", "Fast", "Linear Regression"),
("PCB solder defect", "Classification", 7000, 22, "Numeric image descriptors", "Imbalanced", "Non-linear", "Medium", "Fast", "Random Forest"),
("Power transformer temperature", "Regression", 11500, 12, "Numeric + weather", "N/A", "Non-linear", "Medium", "Fast", "Decision Tree"),
("Capacitor bank failure", "Classification", 1900, 7, "Numeric", "Rare failures", "Non-linear", "High", "Fast", "Naive Bayes"),
("Electrical demand response", "Regression", 14000, 18, "Numeric + calendar", "N/A", "Non-linear", "Medium", "Batch", "Random Forest"),
("HVAC fault diagnosis", "Classification", 8300, 16, "Numeric + categorical", "Balanced", "Non-linear", "Medium", "Fast", "Decision Tree"),
("Power factor estimation", "Regression", 5200, 6, "Numeric", "N/A", "Mostly linear", "High", "Fast", "Linear Regression"),
("Arc fault detection", "Classification", 11000, 25, "Numeric waveform features", "Imbalanced", "Non-linear", "High", "Real-time", "SVM"),
("Microgrid frequency deviation", "Regression", 6400, 8, "Numeric", "N/A", "Non-linear", "High", "Fast", "KNN"),
("Motor remaining useful life", "Regression", 12500, 14, "Numeric sensor data", "N/A", "Non-linear", "Medium", "Batch", "Random Forest"),
("Substation intrusion alert", "Classification", 26000, 21, "Numeric + categorical", "Highly imbalanced", "Non-linear", "High", "Real-time", "Random Forest"),
("LED lifetime estimation", "Regression", 3600, 5, "Numeric", "N/A", "Mostly linear", "High", "Fast", "Linear Regression"),
("Switchgear partial discharge", "Classification", 4700, 13, "Numeric signal features", "Imbalanced", "Non-linear", "Medium", "Fast", "SVM"),
("Power cable temperature", "Regression", 8900, 9, "Numeric + weather", "N/A", "Mostly linear", "High", "Fast", "Linear Regression"),
("Electrical equipment warranty claim", "Classification", 15000, 19, "Numeric + categorical", "Imbalanced", "Non-linear", "High", "Batch", "Random Forest")
]

def make_demo_data(kind, n=1600, seed=7):
    rng = np.random.default_rng(seed)
    if kind == "Motor bearing fault":
        temp = rng.normal(62, 12, n).clip(25, 110)
        vib = rng.gamma(2.0, 1.4, n)
        current = rng.normal(7.0, 1.6, n).clip(1, 14)
        load = rng.uniform(0.2, 1.0, n)
        score = 0.045*(temp-60) + 0.9*(vib-2.2) + 0.28*(current-7) + 1.4*(load-.6) + rng.normal(0,1,n)
        y = np.where(score > 1.35, "Fault", "Healthy")
        return pd.DataFrame({"temperature_c":temp,"vibration_mm_s":vib,"current_a":current,"load_fraction":load,"condition":y}), "condition"
    if kind == "Transformer fault":
        temp = rng.normal(68, 14, n).clip(20, 125)
        oil = rng.normal(42, 12, n).clip(5, 100)
        moisture = rng.gamma(2, 8, n)
        age = rng.uniform(1, 35, n)
        score = .055*(temp-65)+.035*(oil-40)+.045*(moisture-15)+.06*(age-15)+rng.normal(0,1,n)
        y = np.where(score > 2.3, "Fault", "Healthy")
        return pd.DataFrame({"top_oil_temp_c":temp,"dga_gas_ppm":oil,"moisture_ppm":moisture,"age_years":age,"status":y}), "status"
    if kind == "Feeder load":
        hour = rng.integers(0,24,n)
        temp = rng.normal(28,8,n)
        day = rng.integers(0,7,n)
        load = 120 + 28*np.sin((hour-7)*np.pi/12) + 1.8*np.maximum(temp-20,0) + 9*(day<5) + rng.normal(0,8,n)
        return pd.DataFrame({"hour":hour,"ambient_temp_c":temp,"day_of_week":day,"previous_load_mw":load+rng.normal(0,12,n),"load_mw":load}), "load_mw"
    # Default: balanced classification demo
    x1=rng.normal(size=n); x2=rng.normal(size=n); x3=rng.uniform(0,10,n)
    y=np.where(x1*x2 + .25*x3 + rng.normal(0,.5,n)>1.2,"Class_B","Class_A")
    return pd.DataFrame({"sensor_1":x1,"sensor_2":x2,"sensor_3":x3,"target":y}), "target"

def infer_task(y):
    return "Classification" if (y.dtype == "object" or y.nunique() <= 15) else "Regression"

def make_preprocessor(X, scale_numeric=True):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers=[]
    if numeric:
        num_steps=[("imputer",SimpleImputer(strategy="median"))]
        if scale_numeric: num_steps.append(("scaler",StandardScaler()))
        transformers.append(("num",Pipeline(num_steps),numeric))
    if categorical:
        transformers.append(("cat",Pipeline([
            ("imputer",SimpleImputer(strategy="most_frequent")),
            ("onehot",OneHotEncoder(handle_unknown="ignore"))
        ]),categorical))
    return ColumnTransformer(transformers, remainder="drop")

def build_estimator(name, task, seed=42):
    if task == "Classification":
        return {
            "Linear Regression": LogisticRegression(max_iter=1500),
            "Naive Bayes": GaussianNB(),
            "Decision Tree": DecisionTreeClassifier(random_state=seed, max_depth=5),
            "Random Forest": RandomForestClassifier(n_estimators=180, random_state=seed, class_weight="balanced"),
            "KNN": KNeighborsClassifier(n_neighbors=7),
            "SVM": SVC(C=1.0, kernel="rbf", class_weight="balanced")
        }[name]
    return {
        "Linear Regression": LinearRegression(),
        "Naive Bayes": None,
        "Decision Tree": DecisionTreeRegressor(random_state=seed, max_depth=5),
        "Random Forest": RandomForestRegressor(n_estimators=180, random_state=seed),
        "KNN": KNeighborsRegressor(n_neighbors=7),
        "SVM": SVR(C=10, kernel="rbf")
    }[name]

def fit_one(name, task, X_train, X_test, y_train, y_test, scale=True):
    if name == "Naive Bayes" and task == "Regression":
        return {"Algorithm":name,"Status":"Not applicable","Reason":"Naive Bayes is a classification algorithm; no standard regression estimator is provided."}
    prep = make_preprocessor(X_train, scale_numeric=(scale or name in ["KNN","SVM"]))
    estimator = build_estimator(name, task)
    pipe = Pipeline([("preprocess",prep),("model",estimator)])
    start=time.time()
    pipe.fit(X_train,y_train)
    train_pred=pipe.predict(X_train); test_pred=pipe.predict(X_test)
    elapsed=time.time()-start
    result={"Algorithm":name,"Status":"Trained","Model":pipe,"Train time (s)":round(elapsed,3)}
    if task=="Classification":
        labels=sorted(pd.Series(y_train).astype(str).unique())
        result.update({
            "Train accuracy":accuracy_score(y_train,train_pred),
            "Test accuracy":accuracy_score(y_test,test_pred),
            "Precision (macro)":precision_score(y_test,test_pred,average="macro",zero_division=0),
            "Recall (macro)":recall_score(y_test,test_pred,average="macro",zero_division=0),
            "F1 (macro)":f1_score(y_test,test_pred,average="macro",zero_division=0),
            "Confusion matrix":confusion_matrix(y_test,test_pred,labels=labels),
            "Labels":labels, "Predictions":test_pred
        })
    else:
        result.update({
            "Train R2":r2_score(y_train,train_pred),
            "Test R2":r2_score(y_test,test_pred),
            "MAE":mean_absolute_error(y_test,test_pred),
            "RMSE":mean_squared_error(y_test,test_pred)**0.5,
            "Predictions":test_pred
        })
    return result

def inject_problem(df, target, task, problem):
    data=df.copy()
    y=data[target]
    X=data.drop(columns=[target]).copy()
    if problem=="leakage":
        if task=="Classification":
            data["leakage_target_copy"] = y.astype(str).map({v:i for i,v in enumerate(sorted(y.astype(str).unique()))})
        else:
            data["leakage_target_copy"] = y
        return data, target, "A deliberately target-derived feature was added. It is not legitimate input at prediction time."
    if problem=="imbalance" and task=="Classification":
        counts=y.value_counts()
        majority=counts.idxmax()
        minority=counts.idxmin()
        keep_idx = data.index[(y==majority) | ((y==minority) & (np.arange(len(y))%5==0))]
        data=data.loc[keep_idx].reset_index(drop=True)
        return data,target,"Minority-class examples were downsampled to create an imbalanced training scenario."
    return data,target,"Use the fault-specific controls below to compare a deliberately constrained or unconstrained model."

def evaluate_problem(problem, task, train_score, test_score, y_train=None):
    if problem=="underfitting":
        return "Underfitting (high bias)", "Both training and testing scores are weak; the model is too simple."
    if problem=="overfitting":
        return "Overfitting (high variance)", "Training score is much stronger than testing score."
    if problem=="imbalance":
        return "Class imbalance", "Check class counts and minority-class recall; accuracy alone can hide missed faults."
    if problem=="unscaled":
        return "Unscaled features", "KNN/SVM distance or margin calculations can be dominated by large-scale variables."
    return "Data leakage", "A target-derived or future-information feature makes evaluation unrealistically optimistic."

# Sidebar and navigation
with st.sidebar:
    st.header("Simulator controls")
    st.caption("Assignment-2 • Hybrid real-training mode")
    page=st.radio("Module",["Case-study bank","Train & compare models","Inject & diagnose","Score & viva"],index=0)
    st.divider()
    st.markdown("**Training mode**")
    st.caption("All fitted metrics below are calculated from the uploaded or generated dataset. Fault-injection examples are controlled demonstrations.")

if "score" not in st.session_state: st.session_state.score=0
if "completed" not in st.session_state: st.session_state.completed=set()
if "active_case" not in st.session_state: st.session_state.active_case=0
if "last_results" not in st.session_state: st.session_state.last_results=None
if "injected" not in st.session_state: st.session_state.injected=None

if page=="Case-study bank":
    st.subheader("Scenario 1 — Case-study bank")
    st.write("Browse 30 electrical-engineering and energy-system ML scenarios. Profiles are assignment design scenarios; they are not claimed to be measured datasets.")
    idx=st.selectbox("Select case",range(30),format_func=lambda i:f"{i+1}. {CASE_BANK[i][0]}",index=st.session_state.active_case)
    st.session_state.active_case=idx
    c=CASE_BANK[idx]
    a,b=st.columns([2,1])
    with a:
        st.markdown(f"### {c[0]}")
        st.write(f"**Practical story:** Predict or estimate **{c[0].lower()}** from operational measurements so maintenance or system operators can make better decisions.")
        st.write(f"**Recommended teaching baseline:** {c[9]}. The best model must still be confirmed using validation data.")
        st.info("The simulator's case-bank profile is a problem specification. Upload a real CSV or use a generated demo dataset in the training module to perform actual fitting.")
    with b:
        st.metric("Task type",c[1]); st.metric("Records (scenario)",f"{c[2]:,}"); st.metric("Features",c[3])
    profile=pd.DataFrame({"Profile item":["Feature types","Class balance","Relationship","Interpretability","Prediction constraint"],"Case profile":[c[4],c[5],c[6],c[7],c[8]]})
    st.dataframe(profile,use_container_width=True,hide_index=True)
    x,y=st.columns(2)
    with x:
        if st.button("← Previous case",use_container_width=True): st.session_state.active_case=(idx-1)%30; st.rerun()
    with y:
        if st.button("Next case →",use_container_width=True): st.session_state.active_case=(idx+1)%30; st.rerun()
    if st.button("Random case",use_container_width=True): st.session_state.active_case=random.randrange(30); st.rerun()

elif page=="Train & compare models":
    st.subheader("Scenario 2 — Real model training and comparison")
    source=st.radio("Choose dataset source",["Generated electrical demo dataset","Upload your CSV"],horizontal=True)
    if source=="Generated electrical demo dataset":
        demo=st.selectbox("Demo dataset",["Motor bearing fault","Transformer fault","Feeder load"])
        df,target=make_demo_data(demo)
        st.caption("Generated synthetic data for demonstrating the training workflow; not field measurements.")
    else:
        file=st.file_uploader("Upload CSV dataset",type=["csv"])
        if file is None:
            st.info("Upload a CSV to continue. The last column can be selected as the target.")
            st.stop()
        df=pd.read_csv(file)
        target=st.selectbox("Select target column",df.columns,index=len(df.columns)-1)
    st.write("Dataset preview")
    st.dataframe(df.head(10),use_container_width=True)
    target=st.selectbox("Target variable",df.columns,index=list(df.columns).index(target))
    task=infer_task(df[target])
    st.success(f"Detected task: **{task}**. Confirm that the target column is correctly selected and encoded.")
    test_size=st.slider("Test-set fraction",0.15,0.40,0.20,0.05)
    chosen=st.multiselect("Algorithms to train",ALGORITHMS,default=ALGORITHMS)
    if st.button("Train selected models",type="primary"):
        if len(chosen)==0: st.error("Select at least one algorithm.")
        elif df[target].isna().any(): st.error("Target contains missing values. Clean target rows before training.")
        else:
            X=df.drop(columns=[target]); y=df[target]
            strat=y if task=="Classification" and y.value_counts().min()>=2 else None
            Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=42,stratify=strat)
            results=[]
            for name in chosen:
                try: results.append(fit_one(name,task,Xtr,Xte,ytr,yte))
                except Exception as e: results.append({"Algorithm":name,"Status":"Error","Reason":str(e)[:300]})
            st.session_state.last_results={"results":results,"task":task,"target":target,"test_size":test_size,"rows":len(df),"columns":list(df.columns),"X_train":Xtr,"X_test":Xte,"y_train":ytr,"y_test":yte,"data":df,"source":source}
            st.session_state.injected=None
    res=st.session_state.last_results
    if res:
        st.markdown("### Training results")
        summary=[]
        for r in res["results"]:
            summary.append({k:v for k,v in r.items() if k not in ["Model","Confusion matrix","Labels","Predictions"]})
        st.dataframe(pd.DataFrame(summary),use_container_width=True,hide_index=True)
        valid=[r for r in res["results"] if r.get("Status")=="Trained"]
        if valid:
            score_key="F1 (macro)" if task=="Classification" else "Test R2"
            best=max(valid,key=lambda r:r.get(score_key,-1)) if task=="Classification" else min(valid,key=lambda r:r.get("RMSE",float("inf")))
            st.success(f"Best on this hold-out test set by {score_key if task=='Classification' else 'RMSE'}: **{best['Algorithm']}**. This is provisional; use cross-validation before final selection.")
            if task=="Classification":
                r=best
                st.write("Confusion matrix for the selected model")
                cm=pd.DataFrame(r["Confusion matrix"],index=[f"Actual {x}" for x in r["Labels"]],columns=[f"Predicted {x}" for x in r["Labels"]])
                st.dataframe(cm)
                st.caption("Macro averages weight each class equally. For rare faults, inspect minority-class recall and PR-AUC as well.")
            else:
                st.write("Regression metrics: MAE and RMSE are in target units; R² measures explained variance.")
    st.markdown("**Algorithm compatibility note:** Naive Bayes is a classification method and is correctly marked not applicable for regression. For the assignment's Linear Regression option, Logistic Regression is used as its classification counterpart; this is explicitly labelled in the code and viva explanation.")

elif page=="Inject & diagnose":
    st.subheader("Scenario 3 — Inject a training problem and diagnose it")
    st.write("This module deliberately creates controlled faults so the student can identify the evidence and choose a correction. Do not use injected results as real operational findings.")
    inj=st.selectbox("Choose injected problem",list(PROBLEMS),format_func=lambda k:PROBLEMS[k][0])
    demo_kind=st.selectbox("Base dataset",["Motor bearing fault","Transformer fault","Feeder load"])
    df,target=make_demo_data(demo_kind, n=1800, seed=11)
    task=infer_task(df[target])
    if inj=="leakage":
        df,target,note=inject_problem(df,target,task,inj)
    elif inj=="imbalance" and task=="Classification":
        df,target,note=inject_problem(df,target,task,inj)
    else:
        note=PROBLEMS[inj][1]
    st.info(note)
    if inj=="underfitting":
        st.caption("Demonstration: compare a deliberately shallow decision tree with a more flexible tree.")
    elif inj=="overfitting":
        st.caption("Demonstration: compare an unconstrained tree with a pruned tree.")
    elif inj=="unscaled":
        st.caption("Demonstration: compare raw numeric scaling with a training-fitted StandardScaler. KNN/SVM pipelines in the main training module already scale numeric features.")
    elif inj=="imbalance":
        st.caption("Demonstration: inspect target counts and compare accuracy with macro-F1/recall.")
    else:
        st.caption("Demonstration: compare performance with the target-derived leakage column against a clean feature set.")
    with st.expander("Show dataset profile"):
        st.write("Rows:",len(df),"Target:",target,"Task:",task)
        st.dataframe(df.head())
        if task=="Classification": st.write("Class distribution"); st.bar_chart(df[target].value_counts())
    # Run a real, controlled experiment to expose evidence for the selected fault.
    st.markdown("### Injected evidence from a real estimator")
    try:
        if inj == "imbalance" and task == "Classification":
            counts = df[target].value_counts()
            st.write("Class counts after injection")
            st.dataframe(counts.rename("records").to_frame())
            Xev=df.drop(columns=[target]); yev=df[target]
            Xtr,Xte,ytr,yte=train_test_split(Xev,yev,test_size=.25,random_state=19,stratify=yev)
            model=Pipeline([("prep",make_preprocessor(Xtr,True)),("model",RandomForestClassifier(n_estimators=120,random_state=19))])
            model.fit(Xtr,ytr); pred=model.predict(Xte)
            st.write({"Accuracy":round(accuracy_score(yte,pred),3),"Macro recall":round(recall_score(yte,pred,average="macro",zero_division=0),3),"Macro F1":round(f1_score(yte,pred,average="macro",zero_division=0),3)})
        elif inj in ["underfitting","overfitting"] and task == "Classification":
            Xev=df.drop(columns=[target]); yev=df[target]
            Xtr,Xte,ytr,yte=train_test_split(Xev,yev,test_size=.25,random_state=19,stratify=yev)
            depth=1 if inj=="underfitting" else None
            tree=Pipeline([("prep",make_preprocessor(Xtr,False)),("model",DecisionTreeClassifier(max_depth=depth,min_samples_leaf=1,random_state=19))])
            tree.fit(Xtr,ytr); trp=tree.predict(Xtr); tep=tree.predict(Xte)
            tracc=accuracy_score(ytr,trp); teacc=accuracy_score(yte,tep)
            st.write({"Training accuracy":round(tracc,3),"Testing accuracy":round(teacc,3),"Train-test gap":round(tracc-teacc,3),"Tree max_depth":str(depth)})
        elif inj == "leakage":
            Xev=df.drop(columns=[target]); yev=df[target]
            Xtr,Xte,ytr,yte=train_test_split(Xev,yev,test_size=.25,random_state=19,stratify=yev)
            leak=Pipeline([("prep",make_preprocessor(Xtr,True)),("model",RandomForestClassifier(n_estimators=100,random_state=19))])
            leak.fit(Xtr,ytr); pred=leak.predict(Xte)
            cleanX=Xev.drop(columns=["leakage_target_copy"])
            Xtr2,Xte2,ytr2,yte2=train_test_split(cleanX,yev,test_size=.25,random_state=19,stratify=yev)
            clean=Pipeline([("prep",make_preprocessor(Xtr2,True)),("model",RandomForestClassifier(n_estimators=100,random_state=19))])
            clean.fit(Xtr2,ytr2); pred2=clean.predict(Xte2)
            st.write({"Accuracy with leakage feature":round(accuracy_score(yte,pred),3),"Accuracy after removing leakage":round(accuracy_score(yte2,pred2),3)})
        elif inj == "unscaled":
            st.warning("KNN/SVM can be dominated by feature magnitude. The main training module scales them by default; this controlled comparison deliberately toggles scaling.")
            if task == "Classification":
                Xev=df.drop(columns=[target]); yev=df[target]
                Xtr,Xte,ytr,yte=train_test_split(Xev,yev,test_size=.25,random_state=19,stratify=yev)
                for scale_flag in [False,True]:
                    pipe=Pipeline([("prep",make_preprocessor(Xtr,scale_flag)),("model",KNeighborsClassifier(n_neighbors=7))])
                    pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
                    st.write(("Scaled" if scale_flag else "Unscaled")+" KNN — accuracy: "+str(round(accuracy_score(yte,pred),3))+", macro-F1: "+str(round(f1_score(yte,pred,average="macro",zero_division=0),3)))
            else:
                st.info("Select a classification demo dataset (motor or transformer) to see the KNN scaling comparison.")
    except Exception as ex:
        st.warning("Evidence experiment could not run for this combination: "+str(ex)[:250])

    st.markdown("### Your diagnosis")
    diagnosis=st.selectbox("What problem was injected?",["Select diagnosis"]+[v[0] for v in PROBLEMS.values()])
    fixes=[v[2] for v in PROBLEMS.values()]
    fix=st.selectbox("Choose a corrective action",["Select fix"]+fixes)
    if st.button("Check diagnosis and fix",type="primary"):
        correct_problem=PROBLEMS[inj][0]
        correct_fix=PROBLEMS[inj][2]
        ok=(diagnosis==correct_problem and fix==correct_fix)
        if ok:
            key=f"{inj}:{demo_kind}"
            if key not in st.session_state.completed:
                st.session_state.completed.add(key); st.session_state.score+=1
            st.success("Correct diagnosis and corrective action. +1 point (once for this problem and dataset).")
        else:
            st.error("Not fully correct. Review the evidence and expert explanation below.")
        st.markdown(f"**Expert diagnosis:** {correct_problem}")
        st.write(PROBLEMS[inj][1])
        st.markdown(f"**Recommended fix:** {correct_fix}")
        st.write("Engineering caution: apply corrective steps using training data only; never tune on the final test set.")

elif page=="Score & viva":
    st.subheader("Scenario 4 — Score, verification and viva")
    st.metric("Diagnosis score",f"{st.session_state.score} / 15")
    st.progress(min(st.session_state.score/15,1.0))
    st.write("Each distinct correctly diagnosed problem/dataset combination earns one point. This is a practice score, not an official assignment mark.")
    st.markdown("### Hand calculation: classification metrics")
    tp,tn,fp,fn=40,50,10,5
    total=tp+tn+fp+fn
    acc=(tp+tn)/total; prec=tp/(tp+fp); rec=tp/(tp+fn); f1=2*prec*rec/(prec+rec)
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Accuracy",f"{acc:.3f}"); c2.metric("Precision",f"{prec:.3f}"); c3.metric("Recall",f"{rec:.3f}"); c4.metric("F1-score",f"{f1:.3f}")
    st.latex(r"Accuracy=\\frac{TP+TN}{TP+TN+FP+FN}")
    st.latex(r"Precision=\\frac{TP}{TP+FP},\\quad Recall=\\frac{TP}{TP+FN}")
    st.latex(r"F1=2\\times\\frac{Precision\\times Recall}{Precision+Recall}")
    st.markdown("### Regression hand calculation")
    st.write("For actual values [3, 5, 7] and predictions [2, 5, 9], errors are [-1, 0, 2].")
    st.write("MAE = (1+0+2)/3 = 1.00; RMSE = sqrt((1+0+4)/3) = 1.291.")
    st.markdown("### Three-case engineering analysis")
    st.dataframe(pd.DataFrame([
        ["Transformer fault prediction","Classification","Random Forest / SVM","Recall, F1, PR-AUC","False negatives may miss a developing fault."],
        ["Feeder load forecasting","Regression","Linear Regression baseline; compare tree ensemble","MAE, RMSE, R²","Large RMSE can lead to reserve/capacity planning errors."],
        ["Motor bearing fault","Classification","SVM / Random Forest","Macro-F1, per-class recall","Scaling is important for SVM; missed faults increase downtime."]
    ],columns=["Case","Task","Candidate models","Metrics","Engineering implication"]),use_container_width=True,hide_index=True)
    st.markdown("### Viva questions")
    qa=[
    ("Why split data before preprocessing?","To prevent information from the test set influencing imputation, scaling, feature selection or encoding."),
    ("Why is scaling important for KNN and SVM?","Their distance or margin calculations depend on feature magnitudes; a large-range feature can dominate."),
    ("Why can accuracy mislead on imbalanced data?","A model can predict the majority class most of the time while missing rare but important faults."),
    ("Why is Naive Bayes unavailable for regression here?","The standard Gaussian/Multinomial/Bernoulli Naive Bayes estimators are classifiers; they do not provide a standard continuous-target regressor."),
    ("What is data leakage?","Using target-derived or future information that would not legitimately be available at prediction time."),
    ("Why compare cross-validation scores?","A single train/test split can be lucky or unrepresentative; cross-validation estimates stability across multiple splits.")
    ]
    for q,a in qa:
        with st.expander(q): st.write(a)
    st.markdown("### References")
    st.markdown("- Assignment-2, Artificial Intelligence, Department of Electrical Engineering, The Superior University Lahore, Fall 2026.\n- Scikit-learn User Guide: https://scikit-learn.org/stable/user_guide.html\n- Scikit-learn Model Evaluation: https://scikit-learn.org/stable/modules/model_evaluation.html\n- Scikit-learn Pipelines and preprocessing: https://scikit-learn.org/stable/modules/compose.html")

st.divider()
st.caption("Academic integrity: generated datasets are synthetic demonstrations. Upload measured, correctly labelled data for genuine domain-specific conclusions. This simulator is educational and must not be used as a protection, safety or maintenance decision system without engineering validation.")
