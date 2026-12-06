import pandas as pd
import joblib
import torch
import torch.nn as nn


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


# Load saved preprocessing
preprocessor = joblib.load(
    "models/neural_network_preprocessor.pkl"
)

# Prepare five test records
test_data = pd.read_csv("data/Test.csv")
sample_data = test_data.head(5)

features = sample_data[preprocessor.feature_names_in_]
prepared_features = preprocessor.transform(features)

input_tensor = torch.tensor(
    prepared_features,
    dtype=torch.float32
)

# Load the saved network weights
model = IntrusionDetectionModel(input_tensor.shape[1])

model.load_state_dict(
    torch.load(
        "models/neural_network.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Generate predictions
with torch.no_grad():
    outputs = model(input_tensor)
    predictions = outputs.argmax(dim=1)

print("Saved model loaded successfully")
print("Predicted labels:", predictions.tolist())
print("Actual labels:", sample_data["label"].tolist())

