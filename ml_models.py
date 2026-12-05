
# ============================================================
# Part 2 - Machine Learning Model Development
# Network Intrusion Detection System
# ============================================================

# Import required libraries
import pandas as pd
import joblib
from pathlib import Path

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. Load training and testing datasets
# ============================================================

train_data = pd.read_csv("data/Train.csv")
test_data = pd.read_csv("data/Test.csv")

# Verify that the datasets have loaded
print("Training dataset:", train_data.shape)
print("Testing dataset:", test_data.shape)


# ============================================================
# 2. Data quality assessment
# ============================================================

# Check missing values
print("\nTraining dataset missing values:")
print(train_data.isnull().sum())

print("\nTesting dataset missing values:")
print(test_data.isnull().sum())


# Check data types
print("\nTraining dataset data types:")
print(train_data.dtypes)

print("\nTesting dataset data types:")
print(test_data.dtypes)


# Check duplicate records
print("\nTraining duplicate records:")
print(train_data.duplicated().sum())

print("\nTesting duplicate records:")
print(test_data.duplicated().sum())


# Check unique target labels
print("\nTraining labels:")
print(train_data["label"].unique())

print("\nTesting labels:")
print(test_data["label"].unique())


# ============================================================
# 3. Separate features and target variables
# ============================================================

# Exclude label and attack_type to prevent data leakage
X_train = train_data.drop(
    columns=["label", "attack_type"]
)

y_train = train_data["label"]

X_test = test_data.drop(
    columns=["label", "attack_type"]
)

y_test = test_data["label"]


# Verify feature and target dimensions
print("\nTraining features:", X_train.shape)
print("Training target:", y_train.shape)

print("\nTesting features:", X_test.shape)
print("Testing target:", y_test.shape)


# Check that feature names and ordering match
# Check that feature names and ordering match
assert X_train.columns.equals(X_test.columns), (
    "Training and testing feature columns do not match."
)

print("\nTraining and testing feature columns match.")


# ============================================================
# 4. Feature preprocessing
# ============================================================

# Verify total missing feature values
print("\nTraining missing feature values:")
print(X_train.isnull().sum().sum())

print("\nTesting missing feature values:")
print(X_test.isnull().sum().sum())


# Identify constant features using training data only
constant_features = X_train.columns[
    X_train.nunique() == 1
].tolist()

print("\nConstant features:")
print(constant_features)


# Remove constant features from both datasets
X_train = X_train.drop(columns=constant_features)
X_test = X_test.drop(columns=constant_features)

print("\nUpdated training features:", X_train.shape)
print("Updated testing features:", X_test.shape)


# Identify categorical features
categorical_features = [
    "protocol_type",
    "service",
    "flag"
]

# Display the number of categories
print("\nCategorical feature counts:")
print(X_train[categorical_features].nunique())


# Create categorical feature preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# ============================================================
# 5. Decision Tree model development
# ============================================================

# Create Decision Tree pipeline
decision_tree = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", DecisionTreeClassifier(
            random_state=42
        ))
    ]
)


# Train Decision Tree model
print("\nTraining Decision Tree model...")

decision_tree.fit(X_train, y_train)

print("Decision Tree training completed.")


# Generate Decision Tree predictions
dt_predictions = decision_tree.predict(X_test)

print("\nFirst 10 Decision Tree predictions:")
print(dt_predictions[:10])

print("\nFirst 10 actual labels:")
print(y_test.head(10).to_numpy())

print("\nTotal Decision Tree predictions:")
print(len(dt_predictions))


# Confirm the number of encoded features
print("\nNumber of encoded features:")
print(len(
    decision_tree.named_steps["preprocessor"]
    .get_feature_names_out()
))


# ============================================================
# 6. Random Forest model development
# ============================================================

# Create Random Forest pipeline
random_forest = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ]
)


# Train Random Forest model
print("\nTraining Random Forest model...")

random_forest.fit(X_train, y_train)

print("Random Forest training completed.")


# Generate Random Forest predictions
rf_predictions = random_forest.predict(X_test)

print("\nFirst 10 Random Forest predictions:")
print(rf_predictions[:10])

print("\nFirst 10 actual labels:")
print(y_test.head(10).to_numpy())

print("\nTotal Random Forest predictions:")
print(len(rf_predictions))


# ============================================================
# 7. Model performance evaluation
# ============================================================

# Create a reusable model evaluation function
def evaluate_model(model_name, actual, predicted):

    accuracy = accuracy_score(
        actual, predicted
    )

    precision = precision_score(
        actual,
        predicted,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        pos_label=1,
        zero_division=0
    )

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }


# Evaluate Decision Tree
dt_results = evaluate_model(
    "Decision Tree",
    y_test,
    dt_predictions
)


# Evaluate Random Forest
rf_results = evaluate_model(
    "Random Forest",
    y_test,
    rf_predictions
)


# ============================================================
# 8. Model comparison
# ============================================================

# Create model comparison table
results = pd.DataFrame([
    dt_results,
    rf_results
])

print("\nMachine Learning Model Comparison:")
print(results.round(4).to_string(index=False))


# Create results directory if it does not exist
Path("results").mkdir(
    parents=True,
    exist_ok=True
)


# Save evaluation results
results.to_csv(
    "results/ml_model_comparison.csv",
    index=False
)

print("\nModel comparison results saved.")


# ============================================================
# 9. Classification reports
# ============================================================

# Decision Tree classification report
print("\nDecision Tree Classification Report:")

print(classification_report(
    y_test,
    dt_predictions,
    labels=[0, 1],
    target_names=["Normal", "Attack"],
    zero_division=0
))


# Random Forest classification report
print("\nRandom Forest Classification Report:")

print(classification_report(
    y_test,
    rf_predictions,
    labels=[0, 1],
    target_names=["Normal", "Attack"],
    zero_division=0
))


# ============================================================
# 10. Confusion matrices
# ============================================================

# Generate Decision Tree confusion matrix
dt_cm = confusion_matrix(
    y_test,
    dt_predictions,
    labels=[0, 1]
)

# Generate Random Forest confusion matrix
rf_cm = confusion_matrix(
    y_test,
    rf_predictions,
    labels=[0, 1]
)


# Display confusion matrices
print("\nDecision Tree Confusion Matrix:")
print(dt_cm)

print("\nRandom Forest Confusion Matrix:")
print(rf_cm)


# ============================================================
# 11. Save trained models
# ============================================================

# Create models directory if it does not exist
Path("models").mkdir(
    parents=True,
    exist_ok=True
)


# Save trained Decision Tree pipeline
joblib.dump(
    decision_tree,
    "models/decision_tree.pkl"
)


# Save trained Random Forest pipeline
joblib.dump(
    random_forest,
    "models/random_forest.pkl"
)

print("\nBoth trained models saved successfully.")

