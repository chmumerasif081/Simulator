import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import time, random
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score,
    balanced_accuracy_score, average_precision_score)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

st.set_page_config(page_title="ML Lab | Model Selection & Evaluation", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root { --ink:#172554; --muted:#64748b; --line:#dce5f3; --brand:#4f46e5; --cyan:#06b6d4; --violet:#7c3aed; }
.stApp {background:radial-gradient(circle at 85% 0%,rgba(6,182,212,.10),transparent 28%),linear-gradient(145deg,#f7f8ff 0%,#eef4ff 55%,#f5f3ff 100%); color:var(--ink)}
.block-container {padding-top:1.1rem; padding-bottom:3rem; max-width:1440px}
.hero {background:linear-gradient(115deg,#111b3d 0%,#3730a3 42%,#2563eb 75%,#0891b2 100%);padding:1.45rem 1.7rem;border-radius:20px;color:white;margin-bottom:1.15rem;box-shadow:0 12px 30px rgba(25,48,105,.16)}
.hero h1 {color:white;font-size:2rem;margin:0 0 .35rem 0}.hero p {color:#dce7ff;margin:0;font-size:1rem}
.kicker {font-size:.75rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase;color:#6378b7;margin-bottom:.35rem}
.panel {background:white;border:1px solid #dbeafe;border-radius:16px;padding:1rem 1.1rem;box-shadow:0 4px 16px rgba(28,44,80,.045)}
.pill {display:inline-block;padding:.25rem .6rem;border-radius:999px;background:linear-gradient(90deg,#e0e7ff,#cffafe);color:#3730a3;font-size:.78rem;font-weight:700;margin-right:.3rem}
.good {background:#e9f8f0;color:#087443;border:1px solid #bce8d0;padding:.8rem 1rem;border-radius:12px;font-weight:700}
.bad {background:#fff1f1;color:#a52727;border:1px solid #f3caca;padding:.8rem 1rem;border-radius:12px;font-weight:700}
div[data-testid="stMetric"] {background:#fff;border:1px solid #e6ebf3;border-radius:14px;padding:12px 14px;box-shadow:0 3px 12px rgba(28,44,80,.035)}
div.stButton>button[kind="primary"] {background:linear-gradient(90deg,#4f46e5,#2563eb,#0891b2);border:0;border-radius:10px;font-weight:700}
div.stButton>button {border-radius:10px}
section[data-testid="stSidebar"] {background:#101b35}
section[data-testid="stSidebar"] * {color:#eef3ff}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {background:rgba(255,255,255,.06);padding:.45rem .6rem;border-radius:8px;margin:.12rem 0}
[data-testid="stDataFrame"] {border:1px solid #e5eaf2;border-radius:10px;overflow:hidden}
h2,h3 {color:#172554}
[data-testid="stTabs"] button[aria-selected="true"] {color:#4338ca;border-bottom-color:#06b6d4}
[data-testid="stProgress"] > div > div {background:linear-gradient(90deg,#4f46e5,#06b6d4)}
[data-testid="stAlert"] {border-radius:14px}
[data-testid="stPlotlyChart"] {background:rgba(255,255,255,.72);border:1px solid #e0e7ff;border-radius:16px;padding:8px}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><div class="kicker" style="color:#b9ccff">Interactive machine-learning practice environment</div><h1>ML Lab — Model Selection & Evaluation Simulator</h1><p>Explore real-world problems  •  choose algorithms  •  compare model evidence  •  diagnose ML issues  •  track progress</p></div>', unsafe_allow_html=True)

ALGORITHMS = ["Linear Regression", "Naive Bayes", "Decision Tree", "Random Forest", "KNN", "SVM"]
ALGO_INFO = {
 "Linear Regression":("Regression baseline; simple and fast","Numeric targets, approximately linear relationships, strong interpretability"),
 "Naive Bayes":("Fast probabilistic classifier","Classification, high-dimensional or sparse features; independence assumption"),
 "Decision Tree":("Rule-based and interpretable","Non-linear patterns, mixed feature types after encoding, explainable decisions"),
 "Random Forest":("Ensemble of decision trees","Non-linear interactions, mixed features, robust general-purpose prediction"),
 "KNN":("Instance-based, distance-driven model","Small/medium datasets, local patterns; scaling is essential"),
 "SVM":("Margin-based classifier/regressor","Medium-sized feature sets, complex boundaries; scaling is essential")}
PROBLEMS = {
 "underfitting": {"label":"Underfitting (high bias)","why":"Training and test performance are both poor. The model is too simple to learn the underlying pattern.","fix":"Increase model capacity, add useful features, or reduce excessive regularization.","metric":"Compare training and test performance; both are weak and close together."},
 "overfitting": {"label":"Overfitting (high variance)","why":"Training performance is much stronger than test performance. The model has learned training-specific detail/noise.","fix":"Limit tree depth, regularize, use cross-validation, or collect more representative training data.","metric":"A large positive train–test performance gap is the main clue."},
 "imbalance": {"label":"Class imbalance", "why":"The majority class dominates. Accuracy can look high while the rare class is missed.","fix":"Use class weights or resampling on training data only; inspect minority-class recall, macro-F1 and PR-AUC.","metric":"Compare class counts, per-class recall, macro-F1 and PR-AUC—not accuracy alone."},
 "unscaled": {"label":"Unscaled features", "why":"Features with large numeric ranges dominate distance or margin calculations in KNN/SVM.","fix":"Fit StandardScaler on training data only and apply that fitted transform to validation/test data.","metric":"Compare KNN/SVM results before and after scaling using the same split."},
 "leakage": {"label":"Data leakage", "why":"A predictor contains target-derived or future information unavailable when a real prediction is made. Scores become misleadingly strong.","fix":"Remove the leaking feature; split first; fit imputation, scaling and feature selection on training data only.","metric":"Compare suspiciously high performance with a clean, leakage-safe pipeline."}
}

# 36 varied cases. 12 electrical/energy examples are retained to align with the course domain;
# the remaining cases span healthcare, finance, retail, transport, cybersecurity and industry.
RAW_CASES = [
# Six primary recommendations repeated six times each (balanced expert-answer distribution)
("Building electricity demand","Estimate a building's next-hour electricity use from weather, occupancy and calendar data.","Regression",18500,12,"Numeric + calendar","N/A","Mostly linear","High","Under 1 second","Low","Linear Regression",["Decision Tree"]),
("Monthly household energy bill","Estimate a household's monthly bill from usage, floor area and household size.","Regression",9200,8,"Numeric + categorical","N/A","Mostly linear","High","Fast","Low","Linear Regression",["Random Forest"]),
("EV battery resale value","Estimate an electric-vehicle battery resale value from age, cycle count and measured capacity.","Regression",24000,16,"Numeric + categorical","N/A","Mostly linear","Medium","Under 1 second","Medium","Linear Regression",["Random Forest"]),
("Insurance claim amount","Estimate claim cost from policy, vehicle and incident attributes.","Regression",14500,14,"Numeric + categorical","N/A","Mostly linear","High","Fast","Medium","Linear Regression",["Decision Tree"]),
("Student exam score","Estimate final score from attendance, study time and prior assessments.","Regression",3600,9,"Numeric + categorical","N/A","Mostly linear","High","Fast","Low","Linear Regression",["KNN"]),
("Battery degradation estimate","Estimate battery capacity fade from charge cycles, temperature and operating history.","Regression",7800,11,"Numeric + categorical","N/A","Mostly linear","Medium","Fast","Medium","Linear Regression",["Random Forest"]),
("News topic classification","Classify a news article into a topic using word-frequency features.","Classification",52000,1800,"Text / sparse numeric","Balanced","High-dimensional, near-linear","Low","Fast","Low","Naive Bayes",["SVM"]),
("Email spam filtering","Classify incoming emails as spam or legitimate using token features.","Classification",36000,1200,"Text / sparse numeric","Moderate imbalance","High-dimensional","Medium","Real-time","Medium","Naive Bayes",["SVM"]),
("Product review sentiment","Classify short reviews as positive or negative from token counts.","Classification",28000,950,"Text / sparse numeric","Balanced","High-dimensional","Medium","Fast","Medium","Naive Bayes",["SVM"]),
("Utility outage report classification","Classify short utility outage reports by fault category using word-frequency features.","Classification",17500,700,"Text / sparse numeric","Moderate imbalance","High-dimensional","High","Fast","Medium","Naive Bayes",["SVM"]),
("Language identification","Identify the language of a short text sample from character n-grams.","Classification",42000,1500,"Text / sparse numeric","Balanced","High-dimensional","Low","Real-time","Low","Naive Bayes",["SVM"]),
("Fraud message detection","Flag suspicious SMS messages using word and phrase indicators.","Classification",11000,420,"Text / sparse numeric","Moderate imbalance","High-dimensional","High","Real-time","Medium","Naive Bayes",["SVM"]),
("Protection relay trip explanation","Classify relay trip events using interpretable rules from current, voltage and event flags.","Classification",6800,13,"Numeric + categorical","Moderate imbalance","Non-linear","Very high","Under 1 second","Medium","Decision Tree",["Naive Bayes"]),
("HVAC fault diagnosis","Classify heating and cooling equipment faults from temperature, pressure and operating states.","Classification",4900,15,"Numeric + categorical","Imbalanced","Non-linear","Very high","Fast","Medium","Decision Tree",["Random Forest"]),
("Warranty claim decision","Classify warranty claims using product age, fault type and purchase details.","Classification",8300,12,"Numeric + categorical","Moderate imbalance","Non-linear","High","Fast","Medium","Decision Tree",["Random Forest"]),
("Employee attrition screening","Identify employees at risk of leaving using interpretable HR factors.","Classification",3200,10,"Numeric + categorical","Moderate imbalance","Non-linear","Very high","Batch","Medium","Decision Tree",["Naive Bayes"]),
("Farm crop disease rules","Classify crop disease categories from visible symptoms and field measurements.","Classification",4100,11,"Numeric + categorical","Balanced","Non-linear","High","Fast","Medium","Decision Tree",["Random Forest"]),
("Substation maintenance work orders","Classify maintenance work orders into actionable equipment categories with auditable rules.","Classification",12500,14,"Numeric + categorical","Moderate imbalance","Non-linear","Very high","Fast","Low","Decision Tree",["Random Forest"]),
("Credit card fraud detection","Detect rare fraudulent transactions from anonymized transaction features.","Classification",180000,28,"Numeric","Highly imbalanced","Non-linear","Medium","Batch / fast scoring","High","Random Forest",["SVM"]),
("Customer churn prediction","Predict which subscription customers are likely to cancel.","Classification",65000,24,"Numeric + categorical","Moderate imbalance","Non-linear","Medium","Batch","Medium","Random Forest",["Decision Tree"]),
("Transformer fault warning","Classify transformer condition using oil, temperature and gas indicators.","Classification",8200,18,"Numeric + categorical","Rare faults","Non-linear","High","Near real-time","High","Random Forest",["Decision Tree"]),
("Retail demand forecasting","Forecast product demand using promotions, price and seasonal history.","Regression",44000,20,"Numeric + calendar + categorical","N/A","Non-linear / seasonal","Medium","Batch","Medium","Random Forest",["Linear Regression"]),
("Telecom network fault","Classify network fault types from counters and equipment telemetry.","Classification",38000,31,"Numeric + categorical","Moderate imbalance","Non-linear","Medium","Real-time","High","Random Forest",["SVM"]),
("Solar generation forecast","Predict solar generation from irradiance, temperature and cloud indicators.","Regression",22000,11,"Numeric + weather","N/A","Non-linear","Medium","Fast","Medium","Random Forest",["SVR"]),
("Customer purchase prediction","Predict whether a customer will purchase based on browsing/session behaviour.","Classification",12500,17,"Numeric + categorical","Moderate imbalance","Non-linear","Medium","Fast","Medium","KNN",["SVM"]),
("Movie recommendation similarity","Classify user-item preference groups using similarity features.","Classification",9800,22,"Numeric + categorical","Balanced","Local / non-linear","Low","Medium","Medium","KNN",["SVM"]),
("Clinic patient similarity","Group a new patient with similar historical profiles for a decision-support label.","Classification",2800,12,"Numeric","Balanced","Local / non-linear","Medium","Fast","Medium","KNN",["Decision Tree"]),
("House price by neighbourhood","Estimate property value from nearby comparable properties and size features.","Regression",6500,10,"Numeric + location category","N/A","Local / non-linear","Medium","Fast","Medium","KNN",["Random Forest"]),
("EV charging session duration","Estimate charging time from battery level, charger rating and temperature.","Regression",7600,9,"Numeric","N/A","Local / non-linear","Medium","Fast","Low","KNN",["SVR"]),
("Public transport arrival delay","Estimate arrival delay using route, time, traffic and recent observations.","Regression",11500,13,"Numeric + categorical","N/A","Local / non-linear","Medium","Fast","High","KNN",["Random Forest"]),
("Handwritten digit recognition","Classify numeric image descriptors into digit labels.","Classification",12000,64,"Numeric pixel features","Balanced","Non-linear boundary","Low","Fast","Medium","SVM",["Random Forest"]),
("Network intrusion detection","Classify network flows as benign or malicious using scaled traffic features.","Classification",55000,34,"Numeric","Imbalanced","Non-linear boundary","Medium","Fast","High","SVM",["Random Forest"]),
("Motor bearing condition","Classify bearing condition using vibration and temperature sensor features.","Classification",5600,12,"Numeric sensor features","Moderate imbalance","Non-linear boundary","Medium","Real-time","High","SVM",["Random Forest"]),
("Cancer cell screening support","Classify cell samples from normalized numeric measurements for research support.","Classification",3400,26,"Numeric","Moderate imbalance","Non-linear boundary","High","Fast","Medium","SVM",["Random Forest"]),
("Wind turbine output estimate","Estimate turbine output from wind speed and environmental features.","Regression",18000,13,"Numeric + weather","N/A","Non-linear","Medium","Fast","Medium","SVM",["Random Forest"]),
("Hand gesture recognition","Classify gestures from normalized sensor coordinates and movement features.","Classification",7400,21,"Numeric","Balanced","Non-linear boundary","Medium","Real-time","Medium","SVM",["KNN"]),
]
CASE_BANK=[]
for i,r in enumerate(RAW_CASES,1):
    CASE_BANK.append({"id":i,"name":r[0],"story":r[1],"task":r[2],"records":r[3],"features":r[4],"types":r[5],"balance":r[6],"shape":r[7],"interpret":r[8],"latency":r[9],"noise":r[10],"best":r[11],"acceptable":r[12],"domain":"Electrical / Energy" if i in [1,2,3,6,10,13,14,18,21,24,29,33,35] else "General real-world"})


def make_demo_data(kind, n=1800, seed=17):
    rng=np.random.default_rng(seed)
    if kind=="Customer churn":
        tenure=rng.integers(1,73,n); monthly=rng.normal(72,22,n).clip(15,180); support=rng.poisson(1.2,n); contract=rng.choice(["Monthly","Annual","Two-year"],n,p=[.58,.27,.15]); noise=rng.normal(0,1,n)
        logit=-2.0+.035*(72-tenure)+.018*(monthly-65)+.75*(contract=="Monthly")+.55*support+noise
        y=np.where(logit>-.1,"Churn","Stay")
        return pd.DataFrame({"tenure_months":tenure,"monthly_fee":monthly,"support_calls":support,"contract":contract,"churn":y}),"churn"
    if kind=="House prices":
        area=rng.normal(1450,420,n).clip(400,4000); beds=rng.integers(1,6,n); age=rng.integers(0,70,n); distance=rng.uniform(1,30,n); area_type=rng.choice(["Urban","Suburban","Rural"],n)
        price=45000+area*145+beds*8500-age*950-distance*1800+(area_type=="Urban")*26000+rng.normal(0,26000,n)
        return pd.DataFrame({"area_sqft":area,"bedrooms":beds,"age_years":age,"city_distance_km":distance,"area_type":area_type,"price_usd":price}),"price_usd"
    if kind=="Credit fraud":
        amount=rng.lognormal(3.6,1.0,n); hour=rng.integers(0,24,n); distance=rng.exponential(12,n); international=rng.binomial(1,.12,n); merchant=rng.choice(["Grocery","Travel","Online","Fuel"],n)
        risk=-5.4+.0009*amount+.09*distance+1.0*international+1.2*(hour<5)+rng.normal(0,.8,n)
        y=np.where(risk> -1.1,"Fraud","Legitimate")
        return pd.DataFrame({"amount":amount,"hour":hour,"distance_from_home_km":distance,"international":international,"merchant":merchant,"transaction":y}),"transaction"
    if kind=="Email spam":
        length=rng.integers(5,220,n); links=rng.poisson(1.0,n); caps=rng.uniform(0,1,n); urgent=rng.binomial(1,.2,n); score=.018*length+.9*links+1.4*caps+1.1*urgent+rng.normal(0,.8,n)
        y=np.where(score>4.1,"Spam","Legitimate")
        words=rng.choice(["offer","meeting","invoice","prize","project","winner","update"],n)
        return pd.DataFrame({"message_length":length,"link_count":links,"capital_ratio":caps,"urgent_word":urgent,"keyword":words,"label":y}),"label"
    if kind=="Motor fault":
        temp=rng.normal(62,12,n).clip(25,110); vib=rng.gamma(2,1.4,n); current=rng.normal(7,1.6,n).clip(1,14); load=rng.uniform(.2,1,n)
        score=.045*(temp-60)+.9*(vib-2.2)+.28*(current-7)+1.4*(load-.6)+rng.normal(0,1,n)
        y=np.where(score>1.35,"Fault","Healthy")
        return pd.DataFrame({"temperature_c":temp,"vibration_mm_s":vib,"current_a":current,"load_fraction":load,"condition":y}),"condition"
    if kind=="Feeder demand":
        hour=rng.integers(0,24,n); temp=rng.normal(28,8,n); weekday=rng.integers(0,7,n); prior=100+28*np.sin((hour-7)*np.pi/12)+1.8*np.maximum(temp-20,0)+9*(weekday<5)+rng.normal(0,8,n)
        target=prior+rng.normal(0,6,n)
        return pd.DataFrame({"hour":hour,"ambient_temp_c":temp,"weekday":weekday,"previous_load_mw":prior,"load_mw":target}),"load_mw"
    # A second generic binary classification dataset for the scaling exercise.
    a=rng.normal(0,1,n); b=rng.normal(0,1,n); huge=rng.normal(0,15000,n); c=rng.uniform(0,1,n)
    y=np.where(a*b+c+rng.normal(0,.35,n)>.55,"Positive","Negative")
    return pd.DataFrame({"feature_a":a,"feature_b":b,"large_scale_feature":huge,"feature_c":c,"class":y}),"class"


def infer_task(y):
    return "Classification" if y.dtype=="object" or y.nunique()<=15 else "Regression"

def make_preprocessor(X, scale=True):
    numeric=X.select_dtypes(include=np.number).columns.tolist(); categorical=[c for c in X.columns if c not in numeric]; transformers=[]
    if numeric:
        steps=[("imputer",SimpleImputer(strategy="median"))]
        if scale: steps.append(("scaler",StandardScaler()))
        transformers.append(("num",Pipeline(steps),numeric))
    if categorical:
        transformers.append(("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),categorical))
    return ColumnTransformer(transformers,remainder="drop")

def build_estimator(name,task):
    if task=="Classification":
        return {"Linear Regression":LogisticRegression(max_iter=1200),"Naive Bayes":GaussianNB(),"Decision Tree":DecisionTreeClassifier(max_depth=6,random_state=42),"Random Forest":RandomForestClassifier(n_estimators=120,max_depth=10,class_weight="balanced",random_state=42),"KNN":KNeighborsClassifier(n_neighbors=7),"SVM":SVC(C=1.0,kernel="rbf",class_weight="balanced")}[name]
    return {"Linear Regression":LinearRegression(),"Naive Bayes":None,"Decision Tree":DecisionTreeRegressor(max_depth=6,random_state=42),"Random Forest":RandomForestRegressor(n_estimators=120,max_depth=10,random_state=42),"KNN":KNeighborsRegressor(n_neighbors=7),"SVM":SVR(C=10)}[name]

def fit_model(name,task,Xtr,Xte,ytr,yte,scale=True):
    if name=="Naive Bayes" and task=="Regression": return {"Algorithm":name,"Status":"Not applicable","Reason":"Naive Bayes is a classifier; it is not a standard continuous-target regressor."}
    prep=make_preprocessor(Xtr,scale=(scale or name in ["KNN","SVM"]))
    pipe=Pipeline([("preprocess",prep),("model",build_estimator(name,task))])
    start=time.time(); pipe.fit(Xtr,ytr); train_pred=pipe.predict(Xtr); test_pred=pipe.predict(Xte); elapsed=time.time()-start
    out={"Algorithm":name,"Status":"Trained","Train time (s)":round(elapsed,3),"Model":pipe}
    if task=="Classification":
        labels=sorted(pd.Series(ytr).astype(str).unique()); cm=confusion_matrix(yte,test_pred,labels=labels)
        out.update({"Train accuracy":accuracy_score(ytr,train_pred),"Test accuracy":accuracy_score(yte,test_pred),"Precision (macro)":precision_score(yte,test_pred,average="macro",zero_division=0),"Recall (macro)":recall_score(yte,test_pred,average="macro",zero_division=0),"F1 (macro)":f1_score(yte,test_pred,average="macro",zero_division=0),"Confusion matrix":cm,"Labels":labels,"Predictions":test_pred})
    else:
        out.update({"Train R2":r2_score(ytr,train_pred),"Test R2":r2_score(yte,test_pred),"MAE":mean_absolute_error(yte,test_pred),"RMSE":mean_squared_error(yte,test_pred)**.5,"Predictions":test_pred})
    return out

def suitability_checks(case,task_choice,algorithm):
    checks=[]
    checks.append(("Task compatibility",case["task"],task_choice,task_choice==case["task"],"The task must match the target: class labels require classification; continuous values require regression."))
    valid=not (task_choice=="Regression" and algorithm=="Naive Bayes")
    checks.append(("Algorithm capability", "Supports selected task", algorithm, valid,"Naive Bayes is a classifier; the Linear Regression slot uses Logistic Regression for classification."))
    size_ok=not (algorithm=="KNN" and case["records"]>30000)
    checks.append(("Data size / prediction speed", "Large datasets favour fast inference", algorithm, size_ok,"KNN stores training examples and prediction cost grows with the reference set."))
    feature_ok=not (algorithm in ["KNN","SVM"] and ("Text" in case["types"] or case["records"]>50000))
    checks.append(("Feature type / scale",case["types"],algorithm,feature_ok,"KNN/SVM need numeric encoding and scaling; Naive Bayes is a natural baseline for sparse text counts."))
    linear_ok=not (algorithm=="Linear Regression" and "Non-linear" in case["shape"])
    checks.append(("Relationship shape",case["shape"],algorithm,linear_ok,"A simple linear model can miss strong non-linear interactions."))
    explain_ok=not (algorithm=="Random Forest" and case["interpret"]=="Very high")
    checks.append(("Interpretability",case["interpret"],algorithm,explain_ok,"A shallow decision tree is easier to explain than a large ensemble."))
    imbalance_ok=not (algorithm=="Naive Bayes" and "Highly imbalanced" in case["balance"] and case["noise"]=="High")
    checks.append(("Noise / class balance",case["balance"]+"; noise: "+case["noise"],algorithm,imbalance_ok,"For rare classes, class-weighted ensembles and recall-focused evaluation are often safer baselines."))
    return checks

def donut_chart(labels, values, title, colors=None):
    palette = colors or ["#4f46e5", "#06b6d4", "#8b5cf6", "#f59e0b"]
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.68, sort=False,
        marker=dict(colors=palette, line=dict(color="#ffffff", width=3)),
        textinfo="percent", textposition="inside", hovertemplate="%{label}: %{value}<extra></extra>")])
    fig.update_layout(title=dict(text=title, x=.04, font=dict(size=15, color="#172554")),
        height=255, margin=dict(l=8,r=8,t=48,b=8), showlegend=True,
        legend=dict(orientation="h", y=-.12, x=.02, font=dict(size=10)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        annotations=[dict(text=str(sum(values)), x=.5, y=.5, font_size=22, font_color="#172554", showarrow=False)])
    return fig

# Persistent state
for key,default in [("active_case",0),("score_model",set()),("score_diagnosis",set()),("last_training",None),("last_injection",None)]:
    if key not in st.session_state: st.session_state[key]=default

with st.sidebar:
    st.markdown("## 🧠 ML Lab")
    st.caption("Model selection • evaluation • diagnosis")
    page=st.radio("WORKSPACE",["Explore cases","Choose a model","Train & compare","Inject & diagnose","Progress & metrics"],index=0)
    st.divider()
    st.markdown("**Assignment coverage**")
    st.caption("36 practical cases · 6 algorithms · 5 injected ML problems · classification + regression")
    st.caption("Includes general real-life cases and electrical/energy examples.")

# PAGE 1: CASE BANK
if page=="Explore cases":
    st.markdown('<div class="kicker">YOUR ML WORKSPACE · DASHBOARD</div>',unsafe_allow_html=True)
    st.markdown("### At a glance")
    total_cases=len(CASE_BANK); class_cases=sum(c["task"]=="Classification" for c in CASE_BANK); reg_cases=total_cases-class_cases
    energy_cases=sum(c["domain"]=="Electrical / Energy" for c in CASE_BANK); general_cases=total_cases-energy_cases
    k1,k2,k3,k4=st.columns(4)
    k1.metric("Real-life case studies", total_cases, "Across multiple domains")
    k2.metric("ML algorithms", len(ALGORITHMS), "Classification + regression")
    k3.metric("Injected ML problems", len(PROBLEMS), "Diagnosis practice")
    k4.metric("Task types", 2, "Classification and regression")
    chart1,chart2,chart3=st.columns([1,1,1])
    with chart1: st.plotly_chart(donut_chart(["Classification","Regression"],[class_cases,reg_cases],"Task distribution",["#4f46e5","#06b6d4"]),use_container_width=True,config={"displayModeBar":False})
    with chart2: st.plotly_chart(donut_chart(["General real-world","Electrical / Energy"],[general_cases,energy_cases],"Case domains",["#7c3aed","#f59e0b"]),use_container_width=True,config={"displayModeBar":False})
    with chart3: st.plotly_chart(donut_chart(["Available","Included"],[len(ALGORITHMS),len(ALGORITHMS)],"Algorithm library",["#0f766e","#99f6e4"]),use_container_width=True,config={"displayModeBar":False})
    st.markdown('<div class="kicker">SCENARIO 1 · CASE-STUDY BANK</div>',unsafe_allow_html=True)
    st.header("Explore the case-study bank")
    st.write("Choose a practical problem. Each profile explains what the data looks like and what the model must do.")
    f1,f2,f3=st.columns([1.3,1,1])
    with f1: search=st.text_input("Search cases",placeholder="e.g. fraud, demand, spam, health")
    with f2: task_filter=st.selectbox("Task type",["All","Classification","Regression"])
    with f3: domain_filter=st.selectbox("Case group",["All","General real-world","Electrical / Energy"])
    filtered=[c for c in CASE_BANK if (task_filter=="All" or c["task"]==task_filter) and (domain_filter=="All" or c["domain"]==domain_filter) and (search.lower() in (c["name"]+c["story"]).lower())]
    st.caption(f"Showing {len(filtered)} of {len(CASE_BANK)} case studies")
    if filtered:
        labels=[f"{c['id']:02d} · {c['name']} · {c['task']}" for c in filtered]
        chosen_label=st.selectbox("Select a case",labels)
        case=filtered[labels.index(chosen_label)]
        st.session_state.active_case=case["id"]-1
        left,right=st.columns([1.7,1])
        with left:
            st.markdown(f"### {case['name']}")
            st.write(case["story"])
            st.markdown(f"<span class='pill'>{case['task']}</span><span class='pill'>{case['domain']}</span><span class='pill'>{case['records']:,} records</span>",unsafe_allow_html=True)
            st.markdown("**Data profile**")
            prof=pd.DataFrame({"Profile dimension":["Task type","Records","Features","Feature types","Class balance","Relationship","Interpretability need","Prediction time","Noise level"],"Case details":[case["task"],f"{case['records']:,}",case["features"],case["types"],case["balance"],case["shape"],case["interpret"],case["latency"],case["noise"]]})
            st.dataframe(prof,use_container_width=True,hide_index=True)
        with right:
            st.markdown("<div class='panel'><b>ML workflow</b><br><br>① Understand the problem<br><br>② Inspect and prepare data<br><br>③ Select an algorithm<br><br>④ Train and validate<br><br>⑤ Evaluate and improve</div>",unsafe_allow_html=True)
            st.info("The expert recommendation is revealed in the Model Selection activity, not on this browsing screen.")
        p1,p2,p3=st.columns(3)
        with p1:
            if st.button("← Previous",use_container_width=True): st.session_state.active_case=(case["id"]-2)%len(CASE_BANK); st.rerun()
        with p2:
            if st.button("Random case",use_container_width=True): st.session_state.active_case=random.randrange(len(CASE_BANK)); st.rerun()
        with p3:
            if st.button("Next →",use_container_width=True): st.session_state.active_case=case["id"]%len(CASE_BANK); st.rerun()
    else: st.warning("No matching case. Try another search or filter.")

# PAGE 2: MODEL SELECTION
elif page=="Choose a model":
    st.markdown('<div class="kicker">Scenario 2 · Stage 1 · 4 marks</div>',unsafe_allow_html=True)
    st.header("Choose the most suitable ML model")
    st.write("Select the task type and one algorithm. The simulator checks your choice against the case requirements and explains every pass/fail result.")
    case=CASE_BANK[st.session_state.active_case]
    case_labels=[f"{c['id']:02d} · {c['name']}" for c in CASE_BANK]
    selected=st.selectbox("Current case study",case_labels,index=st.session_state.active_case)
    case=CASE_BANK[case_labels.index(selected)]; st.session_state.active_case=case["id"]-1
    with st.container(border=True):
        st.markdown(f"**{case['name']}** — {case['story']}")
        st.caption(f"Expected task from case profile: {case['task']} · {case['records']:,} records · {case['features']} features · {case['shape']} relationship")
    task_choice=st.radio("Step 1 — Choose task type",["Classification","Regression"],horizontal=True,index=0 if case["task"]=="Classification" else 1)
    st.markdown("#### Step 2 — Choose an algorithm")
    cols=st.columns(3)
    for i,name in enumerate(ALGORITHMS):
        with cols[i%3]:
            st.markdown(f"<div class='panel' style='min-height:112px'><b>{name}</b><br><span style='color:#64748b;font-size:.86rem'>{ALGO_INFO[name][0]}</span><br><span style='font-size:.8rem'>{ALGO_INFO[name][1]}</span></div>",unsafe_allow_html=True)
    algorithm=st.selectbox("Your algorithm choice",ALGORITHMS)
    if st.button("Check my model choice",type="primary"):
        checks=suitability_checks(case,task_choice,algorithm)
        acceptable=[case["best"]]+case["acceptable"]
        pass_count=sum(x[3] for x in checks)
        correct=(task_choice==case["task"] and algorithm in acceptable and pass_count>=5)
        st.session_state.last_model_check={"case":case["id"],"task":task_choice,"algorithm":algorithm,"checks":checks,"correct":correct}
        if correct:
            key=case["id"]
            if key not in st.session_state.score_model: st.session_state.score_model.add(key)
            st.markdown("<div class='good'>✓ RIGHT MODEL — your selection is suitable for this case.</div>",unsafe_allow_html=True)
        else:
            st.markdown("<div class='bad'>✕ NOT THE BEST FIT — review the failed checks and compare with the expert answer.</div>",unsafe_allow_html=True)
        rows=[{"Aspect":a,"What the case needs":b,"Your choice":c,"Result":"PASS" if d else "FAIL","Reason":e} for a,b,c,d,e in checks]
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        st.caption(f"Suitability checks passed: {pass_count}/{len(checks)}. A correct result also requires the selected algorithm to be among the case's expert-accepted choices.")
        with st.expander("Show expert answer and other acceptable models"):
            st.success(f"Expert recommendation: {case['best']}")
            st.write("Other acceptable option(s): "+(", ".join(case["acceptable"]) if case["acceptable"] else "None listed"))
            st.write("Why: the recommendation is based on the case's target type, data size, feature structure, relationship shape, interpretability, latency and noise/class balance requirements.")
    elif "last_model_check" in st.session_state and st.session_state.last_model_check["case"]==case["id"]:
        old=st.session_state.last_model_check
        st.info("Previous check: "+("Right model" if old["correct"] else "Not the best fit")+f" — {old['algorithm']} / {old['task']}")

# PAGE 3: REAL TRAINING
elif page=="Train & compare":
    st.markdown('<div class="kicker">Practical lab · real estimator fitting</div>',unsafe_allow_html=True)
    st.header("Train and compare algorithms")
    st.write("Upload your own labelled CSV or use a generated demonstration dataset. Models are fitted with scikit-learn; metrics are calculated from held-out predictions.")
    source=st.radio("Dataset source",["Generated demo dataset","Upload your CSV"],horizontal=True)
    if source=="Generated demo dataset":
        demo=st.selectbox("Choose a real-life example",["Customer churn","House prices","Credit fraud","Email spam","Motor fault","Feeder demand","Feature scaling demo"])
        df,target=make_demo_data(demo)
        st.caption("Synthetic teaching data generated for this simulator; it is not a measured production dataset.")
    else:
        uploaded=st.file_uploader("Upload CSV",type=["csv"])
        if uploaded is None: st.info("Upload a CSV file to begin."); st.stop()
        df=pd.read_csv(uploaded)
        target=st.selectbox("Target column",df.columns,index=len(df.columns)-1)
    st.markdown("#### Dataset preview")
    st.dataframe(df.head(8),use_container_width=True)
    target=st.selectbox("Confirm target variable",df.columns,index=list(df.columns).index(target),key="train_target")
    task=infer_task(df[target]); st.success(f"Detected task: {task}")
    if df[target].nunique()<2 and task=="Classification": st.error("The target needs at least two classes."); st.stop()
    test_size=st.slider("Test-set fraction",0.15,0.40,0.25,0.05)
    chosen=st.multiselect("Algorithms to train",ALGORITHMS,default=ALGORITHMS)
    if st.button("Train selected models",type="primary"):
        clean=df.dropna(subset=[target]).copy(); X=clean.drop(columns=[target]); y=clean[target]
        strat=y if task=="Classification" and y.value_counts().min()>=2 else None
        try:
            Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=42,stratify=strat)
            results=[]
            for name in chosen:
                try: results.append(fit_model(name,task,Xtr,Xte,ytr,yte))
                except Exception as e: results.append({"Algorithm":name,"Status":"Error","Reason":str(e)[:220]})
            st.session_state.last_training={"results":results,"task":task,"target":target,"data_name":demo if source=="Generated demo dataset" else uploaded.name,"rows":len(clean),"X_train":Xtr,"X_test":Xte,"y_train":ytr,"y_test":yte,"test_size":test_size}
        except Exception as e: st.error(f"Training could not start: {e}")
    result=st.session_state.last_training
    if result:
        st.markdown("### Model comparison")
        summary=[{k:v for k,v in r.items() if k not in ["Model","Confusion matrix","Labels","Predictions"]} for r in result["results"]]
        st.dataframe(pd.DataFrame(summary),use_container_width=True,hide_index=True)
        trained=[r for r in result["results"] if r.get("Status")=="Trained"]
        if trained:
            if task=="Classification": best=max(trained,key=lambda x:x["F1 (macro)"]); st.success(f"Best hold-out result by macro-F1: {best['Algorithm']} ({best['F1 (macro)']:.3f}). Confirm stability with cross-validation before final selection.")
            else: best=min(trained,key=lambda x:x["RMSE"]); st.success(f"Lowest hold-out RMSE: {best['Algorithm']} ({best['RMSE']:.3f}). Compare CV results and error units before selecting.")
            if task=="Classification":
                st.markdown("#### Confusion matrix")
                cm=pd.DataFrame(best["Confusion matrix"],index=[f"Actual {x}" for x in best["Labels"]],columns=[f"Predicted {x}" for x in best["Labels"]]); st.dataframe(cm)
                st.caption("Macro precision/recall/F1 weight each class equally. For rare events, inspect minority-class recall and PR-AUC.")
            else: st.info("Regression metrics are reported in target units (MAE/RMSE); R² measures explained variance.")
            if st.button("Run 5-fold cross-validation for selected best model"):
                Xall=pd.concat([result["X_train"],result["X_test"]]); yall=pd.concat([result["y_train"],result["y_test"]])
                cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42) if task=="Classification" else KFold(n_splits=5,shuffle=True,random_state=42)
                scoring="f1_macro" if task=="Classification" else "neg_root_mean_squared_error"
                estimator=Pipeline([("prep",make_preprocessor(Xall,True)),("model",build_estimator(best["Algorithm"],task))])
                try:
                    scores=cross_val_score(estimator,Xall,yall,cv=cv,scoring=scoring)
                    vals=-scores if task=="Regression" else scores
                    st.metric("Mean 5-fold CV "+("RMSE" if task=="Regression" else "macro-F1"),f"{vals.mean():.3f}",f"Std dev {vals.std():.3f}")
                    st.caption("Cross-validation is performed on the training dataset pool; keep a final untouched test set for the final report.")
                except Exception as e: st.warning(f"Cross-validation could not run: {e}")

# PAGE 4: DIAGNOSIS
elif page=="Inject & diagnose":
    st.markdown('<div class="kicker">Scenario 3 · Stage 2 · 4 marks</div>',unsafe_allow_html=True)
    st.header("Inject a model problem and diagnose it")
    st.write("Each experiment creates controlled evidence. Inspect the displayed numbers, identify the issue, and select the corrective action.")
    problem=st.selectbox("Injected problem",list(PROBLEMS),format_func=lambda k:PROBLEMS[k]["label"])
    dataset=st.selectbox("Example dataset",["Motor fault","Credit fraud","Email spam","Feature scaling demo","House prices"])
    df,target=make_demo_data(dataset,n=2200,seed=23); task=infer_task(df[target]); X=df.drop(columns=[target]); y=df[target]
    note="The experiment is controlled and educational. It does not represent a production system."
    st.info(note)
    try:
        if problem=="imbalance":
            if task!="Classification": st.warning("Choose a classification dataset for class-imbalance diagnosis.")
            else:
                counts=y.value_counts(); major=counts.idxmax(); minor=counts.idxmin()
                idx_major=df.index[y==major]; idx_minor=df.index[y==minor]
                keep=np.concatenate([idx_major,idx_minor[::8]])
                d=df.loc[keep].sample(frac=1,random_state=4); X=d.drop(columns=[target]); y=d[target]
                Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
                model=Pipeline([("prep",make_preprocessor(Xtr,True)),("model",DummyClassifier(strategy="most_frequent"))]); model.fit(Xtr,ytr); pred=model.predict(Xte)
                cm=confusion_matrix(yte,pred,labels=sorted(y.unique()))
                st.markdown("#### Evidence: class distribution and metrics")
                st.bar_chart(y.value_counts())
                a,b,c=st.columns(3); a.metric("Accuracy",f"{accuracy_score(yte,pred):.3f}"); b.metric("Macro recall",f"{recall_score(yte,pred,average='macro',zero_division=0):.3f}"); c.metric("Macro F1",f"{f1_score(yte,pred,average='macro',zero_division=0):.3f}")
                st.write("Confusion matrix (rows = actual classes, columns = predicted classes)"); st.dataframe(pd.DataFrame(cm,index=sorted(y.unique()),columns=sorted(y.unique())))
        elif problem in ["underfitting","overfitting"]:
            if task!="Classification":
                st.warning("For this injected evidence, choose a classification example dataset.")
            else:
                Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
                depth=1 if problem=="underfitting" else None
                model=Pipeline([("prep",make_preprocessor(Xtr,True)),("model",DecisionTreeClassifier(max_depth=depth,random_state=42))]); model.fit(Xtr,ytr)
                tr=accuracy_score(ytr,model.predict(Xtr)); te=accuracy_score(yte,model.predict(Xte))
                a,b,c=st.columns(3); a.metric("Training accuracy",f"{tr:.3f}"); b.metric("Testing accuracy",f"{te:.3f}"); c.metric("Train–test gap",f"{tr-te:+.3f}")
                st.write("A very shallow tree is used for underfitting. An unrestricted tree is used for the overfitting demonstration; observed gap depends on the dataset.")
        elif problem=="leakage":
            if task!="Classification": st.warning("Choose a classification dataset for this leakage demonstration.")
            else:
                leakX=X.copy(); leakX["target_copy_leak"]=(y==sorted(y.unique())[-1]).astype(int)
                Xtr,Xte,ytr,yte=train_test_split(leakX,y,test_size=.25,random_state=42,stratify=y)
                model=Pipeline([("prep",make_preprocessor(Xtr,True)),("model",RandomForestClassifier(n_estimators=100,random_state=42))]); model.fit(Xtr,ytr); leak_score=accuracy_score(yte,model.predict(Xte))
                cleanX=Xtr.drop(columns=["target_copy_leak"]); Xtr2,Xte2,ytr2,yte2=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
                clean=Pipeline([("prep",make_preprocessor(Xtr2,True)),("model",RandomForestClassifier(n_estimators=100,random_state=42))]); clean.fit(Xtr2,ytr2); clean_score=accuracy_score(yte2,clean.predict(Xte2))
                a,b=st.columns(2); a.metric("Accuracy with leakage feature",f"{leak_score:.3f}"); b.metric("Accuracy after removing leakage",f"{clean_score:.3f}")
                st.caption("The added feature is a direct copy of target information and is unavailable legitimately at prediction time.")
        else:
            if task!="Classification": st.warning("Choose a classification dataset for the KNN scaling demonstration.")
            else:
                Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
                values=[]
                for scale in [False,True]:
                    model=Pipeline([("prep",make_preprocessor(Xtr,scale)),("model",KNeighborsClassifier(n_neighbors=7))]); model.fit(Xtr,ytr); pred=model.predict(Xte)
                    values.append({"Feature scaling":"Applied" if scale else "Not applied","Accuracy":accuracy_score(yte,pred),"Macro-F1":f1_score(yte,pred,average="macro",zero_division=0)})
                st.dataframe(pd.DataFrame(values),use_container_width=True,hide_index=True)
                st.caption("Compare the two rows using the same train/test split. Scaling is fitted only on training data inside the pipeline.")
    except Exception as e: st.error(f"Could not create this evidence: {e}")
    st.divider(); st.markdown("#### Your diagnosis")
    diagnosis=st.selectbox("1. What problem was injected?",["Select diagnosis"]+[v["label"] for v in PROBLEMS.values()])
    fix_lookup={v["fix"]:k for k,v in PROBLEMS.items()}
    fix=st.selectbox("2. Choose the corrective action",["Select corrective action"]+[v["fix"] for v in PROBLEMS.values()])
    if st.button("Check diagnosis and corrective action",type="primary"):
        correct=PROBLEMS[problem]; ok=diagnosis==correct["label"] and fix==correct["fix"]
        if ok:
            key=(problem,dataset)
            if key not in st.session_state.score_diagnosis: st.session_state.score_diagnosis.add(key)
            st.markdown("<div class='good'>✓ Correct diagnosis and corrective action.</div>",unsafe_allow_html=True)
        else: st.markdown("<div class='bad'>✕ Not fully correct. Review the expert explanation below.</div>",unsafe_allow_html=True)
        with st.expander("Expert explanation",expanded=True):
            st.markdown(f"**Expert diagnosis:** {correct['label']}")
            st.write(correct["why"])
            st.markdown(f"**Recommended corrective action:** {correct['fix']}")
            st.markdown(f"**Evidence to inspect:** {correct['metric']}")
        st.caption("Corrective actions must be fitted/tuned using training data. Do not tune the final test set.")

# PAGE 5: SUMMARY / METRICS
elif page=="Progress & metrics":
    st.markdown('<div class="kicker">Scenario 4 · Verification and reflection</div>',unsafe_allow_html=True)
    st.header("Your learning progress & metric reference")
    m=len(st.session_state.score_model); d=len(st.session_state.score_diagnosis)
    a,b,c=st.columns(3); a.metric("Model selections passed",f"{m}/36"); b.metric("Diagnosis exercises passed",f"{d}/25"); c.metric("Total practice points",m+d)
    st.progress(min((m+d)/61,1.0),text="Practice progress across 36 case selections and 25 problem/dataset combinations")
    st.caption("This is a learning tracker, not the official assignment mark. A point is counted once for each unique case or problem/dataset pair.")
    g1,g2,g3=st.columns(3)
    with g1: st.plotly_chart(donut_chart(["Completed","Remaining"],[m,max(36-m,0)],"Model selection progress",["#4f46e5","#e2e8f0"]),use_container_width=True,config={"displayModeBar":False})
    with g2: st.plotly_chart(donut_chart(["Completed","Remaining"],[d,max(25-d,0)],"Diagnosis progress",["#06b6d4","#e2e8f0"]),use_container_width=True,config={"displayModeBar":False})
    with g3: st.plotly_chart(donut_chart(["Earned","Available"],[m+d,max(61-m-d,0)],"Overall practice points",["#7c3aed","#e2e8f0"]),use_container_width=True,config={"displayModeBar":False})
    st.markdown("### Classification metrics — hand calculation")
    tp,tn,fp,fn=40,50,10,5; total=tp+tn+fp+fn
    acc=(tp+tn)/total; prec=tp/(tp+fp); rec=tp/(tp+fn); f1=2*prec*rec/(prec+rec)
    x1,x2,x3,x4=st.columns(4); x1.metric("Accuracy",f"{acc:.3f}"); x2.metric("Precision",f"{prec:.3f}"); x3.metric("Recall",f"{rec:.3f}"); x4.metric("F1-score",f"{f1:.3f}")
    st.latex(r"Accuracy=\frac{TP+TN}{TP+TN+FP+FN}")
    st.latex(r"Precision=\frac{TP}{TP+FP}\qquad Recall=\frac{TP}{TP+FN}")
    st.latex(r"F1=2\times\frac{Precision\times Recall}{Precision+Recall}")
    st.markdown("### Regression metrics — hand calculation")
    actual=np.array([3.,5.,7.]); pred=np.array([2.,5.,9.]); errors=pred-actual
    mae=np.mean(np.abs(errors)); rmse=np.sqrt(np.mean(errors**2)); r2=r2_score(actual,pred)
    x1,x2,x3=st.columns(3); x1.metric("MAE",f"{mae:.3f}"); x2.metric("RMSE",f"{rmse:.3f}"); x3.metric("R²",f"{r2:.3f}")
    st.latex(r"MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|")
    st.latex(r"RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}")
    st.latex(r"R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}")
    st.markdown("### Three practical case comparisons")
    st.dataframe(pd.DataFrame([
      ["Email spam filtering","Classification","Naive Bayes / SVM","Macro-F1, precision, recall","False negatives allow spam/phishing through; false positives hide legitimate email."],
      ["Credit card fraud detection","Classification","Random Forest / SVM","Minority recall, PR-AUC, F1","A high accuracy can hide missed fraudulent transactions."],
      ["House price estimation","Regression","Linear Regression / Random Forest","MAE, RMSE, R²","Large RMSE means estimates may be far from actual sale prices."],
      ["Transformer fault warning","Classification","Random Forest / Decision Tree","Recall, F1, confusion matrix","False negatives can delay inspection of a developing fault."],
      ["Retail demand forecasting","Regression","Random Forest / Linear Regression","MAE, RMSE, R²","Forecast error can create overstock or stockout decisions."],
    ],columns=["Real-life case","Task","Candidate models","Useful metrics","Why the metric matters"]),use_container_width=True,hide_index=True)
    st.markdown("### References and method notes")
    st.markdown("- Assignment-2, Artificial Intelligence, Department of Electrical Engineering, The Superior University Lahore, Fall 2026.\n- Scikit-learn User Guide: https://scikit-learn.org/stable/user_guide.html\n- Model evaluation: https://scikit-learn.org/stable/modules/model_evaluation.html\n- Preprocessing and pipelines: https://scikit-learn.org/stable/modules/compose.html")

st.divider()
st.caption("Educational simulator only. Generated examples are synthetic teaching data, not production measurements. Validate models on representative data and consider the real cost of false positives and false negatives before any operational use.")
