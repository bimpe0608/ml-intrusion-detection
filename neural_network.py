# 1. Import required libraries
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
 )
import joblib
from pathlib import Path


#2. Set device (CPU/GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

#3. Load and prepare the datasets
train_data = pd.read_csv("data/Train.csv")
test_data = pd.read_csv("data/Test.csv")

#print("Training dataset:", train_data.shape)
#print("Testing dataset:", test_data.shape)

# Separate input features from the target labels
X_train = train_data.drop(columns=["label", "attack_type"])
y_train = train_data["label"]

X_test = test_data.drop(columns=["label", "attack_type"])
y_test = test_data["label"]

#Temporary checks
#print("Training inputs:", X_train.shape)
#print("Training answers:", y_train.shape)

# Find constant features using the training data
constant_features = X_train.columns[
    X_train.nunique() == 1
].tolist()

# Remove the same columns from both datasets
X_train = X_train.drop(columns=constant_features)
X_test = X_test.drop(columns=constant_features)

#Temporary checks
# print("Constant features removed:", constant_features)
# print("Remaining training inputs:", X_train.shape)

# Identify categorical features
categorical_features = ["protocol_type", "service", "flag"]

# Identify the remaining numerical features
numeric_features = X_train.columns.drop(categorical_features).tolist()

#Temporary checks
# print("Categorical features:", categorical_features)
# print("Number of numerical features:", len(numeric_features))

# Prepare categorical and numerical features
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        ),
        (
            "numeric",
            StandardScaler(),
            numeric_features
        )
    ]
)

# Learn preprocessing from the training data and apply it
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the same preparation to the testing data
X_test_processed = preprocessor.transform(X_test)

#Temporary checks
# print("Prepared training inputs:", X_train_processed.shape)
# print("Prepared testing inputs:", X_test_processed.shape)

# Convert prepared inputs into floating-point tensors
X_train_tensor = torch.tensor(
    X_train_processed, dtype=torch.float32
)
X_test_tensor = torch.tensor(
    X_test_processed, dtype=torch.float32
)

# Convert target labels into integer tensors
y_train_tensor = torch.tensor(
    y_train.to_numpy(), dtype=torch.long
)
y_test_tensor = torch.tensor(
    y_test.to_numpy(), dtype=torch.long
)

print("\nPrepared data summary")
print("Training inputs:", X_train_tensor.shape)
print("Training labels:", y_train_tensor.shape)
print("Testing inputs:", X_test_tensor.shape)
print("Testing labels:", y_test_tensor.shape)
print("Input type:", X_train_tensor.dtype)
print("Label type:", y_train_tensor.dtype)

# 4. Create DataLoaders for training and testing

# Pair each input record with its correct label
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

# Organise the records into batches
train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=64,
    shuffle=False
)

#Temporary checks
# print("Training batches:", len(train_loader))
# print("Testing batches:", len(test_loader))

# 5. Define the neural network model
class IntrusionDetectionModel(nn.Module):
    def __init__(self, input_size):
        super(IntrusionDetectionModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


# Create the model using the number of prepared features
input_size = X_train_tensor.shape[1]
model = IntrusionDetectionModel(input_size).to(device)

print(model)

# 6. Set loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 7. Train the model
num_epochs = 10
training_losses = []

model.train()

for epoch in range(num_epochs):
    total_loss = 0.0

    for features, labels in train_loader:
        features = features.to(device)
        labels = labels.to(device)

        # Forward pass: calculate predictions and error
        outputs = model(features)
        loss = criterion(outputs, labels)

        # Backward pass: calculate and apply weight updates
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Accumulate loss across the training records
        total_loss += loss.item() * labels.size(0)

    average_loss = total_loss / len(train_dataset)
    training_losses.append(average_loss)

    print(
        f"Epoch [{epoch + 1}/{num_epochs}], "
        f"Loss: {average_loss:.4f}"
    )


# 8. Evaluate the model on the test set
model.eval()

actual_labels = []
predicted_labels = []

with torch.no_grad():
    for features, labels in test_loader:
        features = features.to(device)

        outputs = model(features)
        _, predicted = torch.max(outputs, 1)

        actual_labels.extend(labels.tolist())
        predicted_labels.extend(predicted.cpu().tolist())

# Calculate the four required metrics
accuracy = accuracy_score(actual_labels, predicted_labels)

precision = precision_score(
    actual_labels, predicted_labels,
    pos_label=1, zero_division=0
)

recall = recall_score(
    actual_labels, predicted_labels,
    pos_label=1, zero_division=0
)

f1 = f1_score(
    actual_labels, predicted_labels,
    pos_label=1, zero_division=0
)

print("\nNeural Network Test Results")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")

# 9. Save the trained model and results
Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

# Save the learned network weights
torch.save(
    model.state_dict(),
    "models/neural_network.pth"
)

# Save the fitted encoder and scaler
joblib.dump(
    preprocessor,
    "models/neural_network_preprocessor.pkl"
)

# Save the test metrics using the same columns as Part 2
results = pd.DataFrame([{
    "Model": "Neural Network",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1
}])

results.to_csv(
    "results/neural_network_results.csv",
    index=False
)

# Save training losses for the report graph
loss_history = pd.DataFrame({
    "Epoch": range(1, num_epochs + 1),
    "Training loss": training_losses
})

loss_history.to_csv(
    "results/neural_network_training_loss.csv",
    index=False
)

print("\nModel, preprocessor and results saved successfully.")