# Import required libraries
from socket import *
import json
import pandas as pd
import joblib

# Load the trained Decision Tree pipeline
model = joblib.load("models/decision_tree.pkl")

print("Decision Tree model loaded successfully")

# Define the server address
HOST = "localhost"
PORT = 6000
ADDRESS = (HOST, PORT)
BUFSIZE = 4096

# Create the TCP socket
s = socket(AF_INET, SOCK_STREAM)
s.setsockopt(SOL_SOCKET, SO_REUSEADDR, 1)

# Bind the socket and start listening
s.bind(ADDRESS)
s.listen(5)

print(f"Server listening on {HOST}:{PORT}")

# Wait for clients
# Wait for clients and receive a record
while True:
    client, address = s.accept()
    print(f"Connection from: {address}")

    with client:
        # Read one complete line sent by the client
        with client.makefile("r", encoding="utf-8") as incoming:
            message = incoming.readline()

        # Convert the JSON text back into a dictionary
        record = json.loads(message)

        # Create a one-row table with the expected feature columns
        features = pd.DataFrame([record])
        features = features[model.feature_names_in_]

        print("Received record:", features.shape)

        # Classify the received record
        prediction = int(model.predict(features)[0])

        if prediction == 0:
            result = "Normal"
        else:
            result = "Attack"

        print("Prediction:", result)

        # Send the result back to the client
        reply = json.dumps({
            "label": prediction,
            "prediction": result
        })

        client.sendall((reply + "\n").encode("utf-8"))

