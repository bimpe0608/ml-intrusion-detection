# Import required libraries
from socket import *
import json
import pandas as pd
import joblib

# Load the trained Decision Tree pipeline
# Load the trained Decision Tree pipeline
model = joblib.load("models/decision_tree.pkl")

print("Decision Tree model loaded successfully")