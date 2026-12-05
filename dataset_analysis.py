import pandas as pd
import matplotlib.pyplot as plt


# Load the training and testing datasets
train_data = pd.read_csv("data/train.csv")
test_data = pd.read_csv("data/test.csv")

# Count rows and columns in both datasets
train_rows, train_columns = train_data.shape
test_rows, test_columns = test_data.shape


# Display the training dataset size
print("Training dataset")
print("Rows:", train_rows)
print("Columns:", train_columns)


# Display the testing dataset size
print("\nTesting dataset")
print("Rows:", test_rows)
print("Columns:", test_columns)



# Generate descriptive statistics for the training dataset
print("\nTraining dataset statistics:")
print(train_data.describe())


# Display column names and the first five training records
print("\nColumn names:")
print(train_data.columns.tolist())

print("\nFirst five training records:")
print(train_data.head())


# Count normal (0) and attack (1) records in the training dataset
train_counts = (
    train_data["label"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)


# Calculate their percentages in the training dataset
train_percentages = (
    train_data["label"]
    .value_counts(normalize=True)
    .reindex([0, 1], fill_value=0)
    * 100
)


# Display training counts and percentages
print("\nTraining traffic counts:")
print("Normal:", train_counts.loc[0])
print("Attack:", train_counts.loc[1])

print("\nTraining traffic percentages:")
print(f"Normal: {train_percentages.loc[0]:.2f}%")
print(f"Attack: {train_percentages.loc[1]:.2f}%")


# Count normal and attack records in the testing dataset
test_counts = (
    test_data["label"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)


# Create two charts beside each other
fig, axes = plt.subplots(1, 2, figsize=(10, 4))


# Draw the training dataset chart
axes[0].bar(["Normal", "Attack"], train_counts.values)
axes[0].set_title("Training dataset")
axes[0].set_ylabel("Number of records")


# Draw the testing dataset chart
axes[1].bar(["Normal", "Attack"], test_counts.values)
axes[1].set_title("Testing dataset")
axes[1].set_ylabel("Number of records")


# Adjust chart spacing and display both charts
plt.tight_layout()
plt.show()

import seaborn as sns
# Select numerical input features and remove the target label
numeric_features = train_data.drop(
    columns=["label", "attack_type"]
).select_dtypes(include="number")

# Calculate correlations between the features
correlation_matrix = numeric_features.corr()

# Create a figure large enough for the feature names
plt.figure(figsize=(16, 12))

# Draw the correlation heatmap
sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    annot=False
)

# Add a title and adjust the layout
plt.title("Correlation between training dataset features")
plt.tight_layout()

# Display the chart
plt.show()

# Select attack records from the training dataset
attack_records = train_data[train_data["label"] == 1]

# Calculate the percentage of each attack type
attack_percentages = (
    attack_records["attack_type"]
    .value_counts(normalize=True)
    * 100
)

# Display the percentages
print("\nAttack type percentages among attack records:")
print(attack_percentages.round(2))

# Create a horizontal bar chart
plt.figure(figsize=(10, 8))

attack_percentages.sort_values().plot(
    kind="barh",
    color="steelblue"
)

plt.title("Attack type distribution in the training dataset")
plt.xlabel("Percentage of attack records (%)")
plt.ylabel("Attack type")
plt.tight_layout()

# Save and display the chart
plt.savefig(
    "training_attack_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()