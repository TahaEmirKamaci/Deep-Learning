import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split, cross_val_score,
    GridSearchCV, StratifiedKFold,
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    classification_report,
)
import warnings
warnings.filterwarnings("ignore")

data = load_breast_cancer()
X = data.data       
y = data.target     

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "SVM"                : SVC(probability=True, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN"                : KNeighborsClassifier(),
    "Gradient Boosting"  : GradientBoostingClassifier(random_state=42),
}

for name, clf in models.items():
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)

    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(f"  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"  F1-Score  : {f1_score(y_test, y_pred):.4f}")

param_grid = {
    "C"     : [0.1, 1, 10, 100],
    "kernel": ["rbf", "linear", "poly"],
    "gamma" : ["scale", "auto"],
}

svm_gs = GridSearchCV(
    SVC(probability=True, random_state=42),
    param_grid,
    cv=StratifiedKFold(n_splits=5),
    scoring="accuracy",
    n_jobs=-1,
)
svm_gs.fit(X_train_s, y_train)

print(f"\n{'='*40}")
print(f"  SVM — GridSearchCV Sonucu")
print(f"{'='*40}")
print(f"  En iyi parametreler : {svm_gs.best_params_}")
print(f"  En iyi CV skoru     : {svm_gs.best_score_:.4f}")

best_svm   = svm_gs.best_estimator_
y_pred_svm = best_svm.predict(X_test_s)

print("\nDetayli Siniflandirma Raporu:")
print(classification_report(y_test, y_pred_svm, target_names=data.target_names))
