import pandas as pd
from data_prep import X, y
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix
)



#train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


#building_models

def create_logistic_regression():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )


def create_knn(k=5):
    return make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k),
    )


def create_decision_tree(max_depth=None):
    return DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=42,
    )


#evaluation
def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)

    print(f"\n--- {model_name} ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))



logistic_model = create_logistic_regression()
knn_model = create_knn(k=5)
tree_model = create_decision_tree(max_depth=None)

logistic_model.fit(X_train, y_train)
evaluate_model(logistic_model, X_test, y_test, "Logistic Regression")

knn_model.fit(X_train, y_train)
evaluate_model(knn_model, X_test, y_test, "KNN")

tree_model.fit(X_train, y_train)
evaluate_model(tree_model, X_test, y_test, "Decision Tree")


#cross_validation
def cross_validate_models(X, y, models):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    results = []

    for model_name, model in models.items():
        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )

        results.append({
            "Model": model_name,
            "Mean Precision": scores["test_precision"].mean(),
            "Mean Recall": scores["test_recall"].mean(),
            "Mean F1": scores["test_f1"].mean(),
        })

    return pd.DataFrame(results)


models = {
    "Logistic Regression": create_logistic_regression(),
    "KNN": create_knn(k=5),
    "Decision Tree": create_decision_tree(),
}

results = cross_validate_models(X, y, models)

print(results.to_markdown(index=False, floatfmt=".4f"))



#experiment 1 : effect of scaling 

knn_unscaled = KNeighborsClassifier(n_neighbors=5)
knn_unscaled.fit(X_train, y_train)

y_pred_unscaled = knn_unscaled.predict(X_test)

print("--- KNN Without Scaling ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_unscaled):.4f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred_unscaled, zero_division=0))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred_unscaled, labels=[0, 1]))


#Experiment 2 

for k in [1, 5, 20]:
    model = create_knn(k=k)
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    print(f"\n--- KNN, k={k} ---")
    print(f"Train F1: {f1_score(y_train, train_pred):.4f}")
    print(f"Test Precision: {precision_score(y_test, test_pred):.4f}")
    print(f"Test Recall: {recall_score(y_test, test_pred):.4f}")
    print(f"Test F1: {f1_score(y_test, test_pred):.4f}")


#Experiment 3 :

def evaluate_thresholds(model, X_train, y_train, X_test, y_test, model_name):
    model.fit(X_train, y_train)

    
    fraud_index = list(model.classes_).index(1)
    fraud_probabilities = model.predict_proba(X_test)[:, fraud_index]

    print(f"\n--- {model_name} ---")
    print("| Threshold | Precision | Recall | F1 |")
    print("|----------:|----------:|-------:|---:|")

    for threshold in [0.3, 0.5, 0.7]:
        y_pred = (fraud_probabilities >= threshold).astype(int)

        precision = precision_score(
            y_test, y_pred, pos_label=1, zero_division=0
        )
        recall = recall_score(
            y_test, y_pred, pos_label=1, zero_division=0
        )
        f1 = f1_score(
            y_test, y_pred, pos_label=1, zero_division=0
        )

        print(
            f"| {threshold:.1f} | {precision:.4f} "
            f"| {recall:.4f} | {f1:.4f} |"
        )

evaluate_thresholds(
    create_logistic_regression(),
    X_train, y_train, X_test, y_test,
    "Logistic Regression",
)

evaluate_thresholds(
    create_knn(k=5),
    X_train, y_train, X_test, y_test,
    "KNN (k=5)",
)

evaluate_thresholds(
    create_decision_tree(max_depth=None),
    X_train, y_train, X_test, y_test,
    "Decision Tree",
)


#ّFinal Model

import joblib
from pathlib import Path

final_model = create_knn(k=5)
final_model.fit(X_train, y_train)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "model": final_model,
        "threshold": 0.3,
        "features": list(X_train.columns),
    },
    MODELS_DIR / "model.pkl",
)