# Import required libraries
from socket import *
import json
import pandas as pd

# Use the same address as the server
HOST = "localhost"
PORT = 6000
ADDRESS = (HOST, PORT)

# Load the test records
test_data = pd.read_csv("data/Test.csv")

# Separate the measurements from the correct answers
test_features = test_data.drop(
    columns=["label", "attack_type"]
)

print("Test records available:", len(test_features))

# Select the first test record
try:
    record_index = int(input("Enter a test record index (0–22543): "))
except ValueError:
    print("Please enter a whole number.")
    raise SystemExit
if record_index < 0 or record_index >= len(test_features):
    print("Invalid index. Please choose a record from 0 to", len(test_features) - 1)
    raise SystemExit
record = test_features.iloc[record_index].to_dict()

# Package the measurements as JSON text
message = json.dumps(record) + "\n"

# Connect, send the record and read the reply
with socket(AF_INET, SOCK_STREAM) as s:
    s.connect(ADDRESS)
    s.sendall(message.encode("utf-8"))

    with s.makefile("r", encoding="utf-8") as incoming:
        reply = incoming.readline()

# Unpack the server's response
response = json.loads(reply)

# Get the actual answer for comparison
actual_label = int(test_data.iloc[record_index]["label"])
label_names = {0: "Normal", 1: "Attack"}

print("Record index:", record_index)
print("Server prediction:", response["prediction"])
print("Actual class:", label_names[actual_label])