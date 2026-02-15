import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

# -------------------------------
# 1. Đọc dữ liệu
# -------------------------------
cols = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root","num_file_creations",
    "num_shells","num_access_files","num_outbound_cmds","is_host_login",
    "is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
    "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
    "dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate",
    "dst_host_srv_rerror_rate","label", 'level'
]

# Đọc file
data = pd.read_csv("KDDTrain+.txt", names=cols)

# -------------------------------
# 2. Map nhãn thành 5 loại
# -------------------------------
attack_map = {
    "back":"DoS","land":"DoS","neptune":"DoS","pod":"DoS","smurf":"DoS","teardrop":"DoS",
    "ipsweep":"Probe","nmap":"Probe","portsweep":"Probe","satan":"Probe",
    "ftp_write":"R2L","guess_passwd":"R2L","imap":"R2L","multihop":"R2L",
    "phf":"R2L","spy":"R2L","warezclient":"R2L","warezmaster":"R2L",
    "buffer_overflow":"U2R","loadmodule":"U2R","perl":"U2R","rootkit":"U2R"
}


data['label'] = data['label'].apply(lambda x: 0 if x=="normal" else 1)


y = data['label'].astype(int)
X = data.drop(columns=['label','level'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

cat_cols = ['protocol_type','service','flag']
num_cols = [c for c in X_train.columns if c not in cat_cols]
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols]  = scaler.transform(X_test[num_cols])

X_train = pd.get_dummies(X_train, columns=cat_cols)
X_test  = pd.get_dummies(X_test, columns=cat_cols)
X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)
print(X_train.head(5))


import matplotlib.pyplot as plt
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def get_feature_importance(model, feature_names, top_n=15):
    fi = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    }).sort_values(by="importance", ascending=False)

    return fi.head(top_n)
    
nb = GaussianNB()

svm = SVC(
    kernel='rbf',
    probability=True,
    random_state=42
)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


models = {
    "Naive Bayes": nb,
    "SVM": svm,
    "Random Forest": rf,
    
}


def evaluate_model(name,model, X_train, y_train, X_test, y_test):
    
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    joblib.dump(model, f"{name}_model.pkl")
    print(f"Model {name} đã được lưu thành công!")
    # Prediction time
    start_test = time.time()
    y_pred = model.predict(X_test)
    test_time = time.time() - start_test
    # Metrics
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    return acc, prec, rec, f1, train_time, test_time, tp, fp, tn, fn

results = []

for name, model in models.items():
    acc, prec, rec, f1, train_t, test_t, tp, fp, tn, fn = evaluate_model(
        name,model, X_train, y_train, X_test, y_test
    )

    print(f"\n=== {name} ===")
    print(f"TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")


    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "Train_time(s)": train_t,
        "Test_time(s)": test_t
    })
importances = model.feature_importances_
feature_names = X_train.columns
fi = get_feature_importance(rf, feature_names)

print("\nTop Feature Importance:")
print(fi)

results_df = pd.DataFrame(results)
print(results_df)

