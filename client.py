# Import required libraries
from socket import *
import json
import pandas as pd
import random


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

# Randomly select five different test record indices
record_indices = random.sample(range(len(test_features)), 5)

label_names = {0: "Normal", 1: "Attack"}

# Run five random checks, then one separate check of record 4
for position, record_index in enumerate(record_indices + [4]):
    if position < 5:
        print("\n--- Random record", position + 1, "---")
    else:
        print("\n--- Additional check: record 4 ---")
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
    predicted_label = int(response["label"])

    print("\nRecord index:", record_index)
    print("Server prediction:", response["prediction"])
    print("Actual class:", label_names[actual_label])

    if predicted_label == actual_label:
        print("Result: Correct")
    else:
        print("Result: Incorrect")