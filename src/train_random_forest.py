
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load datasets
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Initialize Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    class_weight="balanced"
)

# Mirror training data for team-order consistency
X_train_mirrored = -X_train
y_train_mirrored = 1 - y_train

X_train_augmented = pd.concat(
    [X_train, X_train_mirrored],
    ignore_index=True
)

y_train_augmented = pd.concat(
    [y_train, y_train_mirrored],
    ignore_index=True
)

# Train
print("\n========== RANDOM FOREST TRAINING ==========")

model.fit(X_train_augmented, y_train_augmented)

print("Random Forest trained successfully!")

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Feature importance
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance.to_string(index=False))

# Save model
joblib.dump(model, "models/random_forest.pkl")

print("\nModel saved successfully!")
print("Location: models/random_forest.pkl")
