
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

os.makedirs("reports", exist_ok=True)

MODEL_PATHS = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Random Forest": "models/random_forest.pkl",
    "XGBoost": "models/xgboost.pkl",
    "Tuned Logistic Regression": "models/best_logistic_regression.pkl"
}


# ==========================================
# 2. LOAD TEST DATA
# ==========================================

print("\n========== LOADING TEST DATA ==========")

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv(
    "data/processed/y_test.csv"
).squeeze()

print("Test samples:", len(X_test))
print("Features:", len(X_test.columns))


# ==========================================
# 3. EVALUATE MODELS
# ==========================================

results = []
predictions = {}
probabilities = {}
loaded_models = {}

for model_name, model_path in MODEL_PATHS.items():

    print(f"\nEvaluating {model_name}...")

    model = joblib.load(model_path)
    loaded_models[model_name] = model

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    predictions[model_name] = y_pred
    probabilities[model_name] = y_prob

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(auc, 4))

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Team 2 Won", "Team 1 Won"]
    )

    print("\nClassification Report:")
    print(report)

    with open(
        f"reports/{model_name.lower().replace(' ', '_')}_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)


# ==========================================
# 4. SAVE METRICS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))


# ==========================================
# 5. CONFUSION MATRICES
# ==========================================

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes = axes.flatten()

for index, model_name in enumerate(MODEL_PATHS):

    cm = confusion_matrix(
        y_test,
        predictions[model_name]
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Team 2 Won", "Team 1 Won"],
        yticklabels=["Team 2 Won", "Team 1 Won"],
        ax=axes[index]
    )

    axes[index].set_title(model_name)
    axes[index].set_xlabel("Predicted Result")
    axes[index].set_ylabel("Actual Result")

plt.tight_layout()

plt.savefig(
    "reports/confusion_matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 6. ROC CURVES
# ==========================================

plt.figure(figsize=(10, 7))

for model_name in MODEL_PATHS:

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities[model_name]
    )

    auc = roc_auc_score(
        y_test,
        probabilities[model_name]
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    "reports/roc_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 7. MODEL ACCURACY COMPARISON
# ==========================================

plt.figure(figsize=(11, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)

plt.xticks(rotation=20)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/model_accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 8. FEATURE IMPORTANCE
# ==========================================

feature_names = X_test.columns

importance_data = []

for model_name, model in loaded_models.items():

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_

    elif hasattr(model, "coef_"):
        importance = np.abs(model.coef_[0])

    else:
        continue

    for feature, value in zip(feature_names, importance):

        importance_data.append({
            "Model": model_name,
            "Feature": feature,
            "Importance": value
        })


importance_df = pd.DataFrame(importance_data)

importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

fig, axes = plt.subplots(2, 2, figsize=(15, 11))

axes = axes.flatten()

for index, model_name in enumerate(MODEL_PATHS):

    model_importance = importance_df[
        importance_df["Model"] == model_name
    ].sort_values(
        by="Importance",
        ascending=False
    )

    sns.barplot(
        data=model_importance,
        x="Importance",
        y="Feature",
        ax=axes[index]
    )

    axes[index].set_title(model_name)
    axes[index].set_xlabel(
        "Absolute Coefficient / Feature Importance"
    )
    axes[index].set_ylabel("Feature")

plt.tight_layout()

plt.savefig(
    "reports/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 9. FINAL SUMMARY
# ==========================================

best_model = results_df.iloc[0]

print("\n========== FINAL RESULT ==========")

print("Best model:", best_model["Model"])
print(
    "Test Accuracy:",
    round(best_model["Accuracy"] * 100, 2),
    "%"
)

print("\nReports generated successfully!")

print("\nFiles saved inside reports/:")
print("- model_comparison.csv")
print("- confusion_matrices.png")
print("- roc_curves.png")
print("- model_accuracy_comparison.png")
print("- feature_importance.csv")
print("- feature_importance.png")
print("- Individual classification reports")
