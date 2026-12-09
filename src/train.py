import pandas as pd
import joblib
from pathlib import Path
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

results = cross_validate_models(X_train, y_train, models)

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
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train,
)

k_results = []

for k in [1, 5, 20]:
    model = create_knn(k=k)
    model.fit(X_fit, y_fit)

    train_pred = model.predict(X_fit)
    val_pred = model.predict(X_val)

    train_f1 = f1_score(y_fit, train_pred, zero_division=0)
    val_f1 = f1_score(y_val, val_pred, zero_division=0)

    k_results.append({
        "k": k,
        "Train F1": train_f1,
        "Validation F1": val_f1,
        "F1 Gap": train_f1 - val_f1,
        "Precision": precision_score(y_val, val_pred, zero_division=0),
        "Recall": recall_score(y_val, val_pred, zero_division=0),
    })

print("\nResults for different k values:")
k_results_df = pd.DataFrame(k_results)
print(k_results_df.to_markdown(index=False, floatfmt=".4f"))

"""# cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# k_results = []

# for k in [1, 5, 20]:
#     print(f"Calculating for k={k} ...", flush=True)

#     model = create_knn(k=k)

#     scores = cross_validate(
#         model,
#         X_train,
#         y_train,
#         cv=cv,
#         scoring={
#             "precision": "precision",
#             "recall": "recall",
#             "f1": "f1",
#         },
#         n_jobs=-1,
#         return_train_score=True,
#     )

#     k_results.append({
#         "k": int(k),
#         "Train F1": scores["train_f1"].mean(),
#         "Validation F1": scores["test_f1"].mean(),
#         "F1 Gap": scores["train_f1"].mean() - scores["test_f1"].mean(),
#         "Precision": scores["test_precision"].mean(),
#         "Recall": scores["test_recall"].mean(),
#     })

# print("\nFor different k:\n")
# k_results_df = pd.DataFrame(k_results)
# print(k_results_df.to_markdown(index=False, floatfmt=".4f"))
"""


#Experiment 3 :

def evaluate_thresholds(model, X_train, y_train, X_test, y_test, model_name):
    
    model.fit(X_train, y_train)

    fraud_index = list(model.classes_).index(1)
    fraud_probabilities = model.predict_proba(X_test)[:, fraud_index]

    print(f"\n--- {model_name} ---")
    print("| Threshold | Precision | Recall | F1 |")
    print("|----------:|----------:|-------:|---:|")

    results = []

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

        results.append({
            "Model": model_name,
            "Threshold": threshold,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
        })

        print(
            f"| {threshold:.1f} | {precision:.4f} "
            f"| {recall:.4f} | {f1:.4f} |"
        )

    return results


threshold_results = []

threshold_results += evaluate_thresholds(
    create_logistic_regression(),
    X_fit, y_fit, X_val, y_val,
    "Logistic Regression",
)

threshold_results += evaluate_thresholds(
    create_knn(k=5),  
    X_fit, y_fit, X_val, y_val,
    "KNN",
)

threshold_results += evaluate_thresholds(
    create_decision_tree(max_depth=None),
    X_fit, y_fit, X_val, y_val,
    "Decision Tree",
)

#ّFinal Model

threshold_results_df = pd.DataFrame(threshold_results)
print("\nAll threshold results:")
print(threshold_results_df.to_markdown(index=False, floatfmt=".4f"))

best_row = threshold_results_df.sort_values(
    ["Recall", "F1"],
    ascending=[False, False],
).iloc[0]

best_model_name = best_row["Model"]
best_threshold = float(best_row["Threshold"])

print("\nSelected model:", best_model_name)
print("Selected threshold:", best_threshold)
print("Validation Recall:", f"{best_row['Recall']:.4f}")


if best_model_name == "Logistic Regression":
    final_model = create_logistic_regression()
elif best_model_name == "KNN":
    final_model = create_knn(k=5)
elif best_model_name == "Decision Tree":
    final_model = create_decision_tree(max_depth=None)
else:
    raise ValueError(f"Unknown model: {best_model_name}")

final_model.fit(X_train, y_train)

fraud_index = list(final_model.classes_).index(1)
test_probabilities = final_model.predict_proba(X_test)[:, fraud_index]
y_test_pred = (test_probabilities >= best_threshold).astype(int)

print("\n--- Final model on test set ---")
print(classification_report(y_test, y_test_pred, zero_division=0))
print(confusion_matrix(y_test, y_test_pred, labels=[0, 1]))

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "model": final_model,
        "threshold": best_threshold,
        "features": list(X_train.columns),
    },
    MODELS_DIR / "model.pkl",
)