import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Read the losses from the saved training run
loss_history = pd.read_csv(
    "results/neural_network_training_loss.csv"
)

# Plot average training loss against epoch
plt.plot(
    loss_history["Epoch"],
    loss_history["Training loss"],
    marker="o"
)

plt.title("Neural Network Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Average training loss")
plt.xticks(loss_history["Epoch"])
plt.grid(True)
plt.tight_layout()

# Save the graph for the report
Path("results/figures").mkdir(parents=True, exist_ok=True)

plt.savefig(
    "results/figures/neural_network_training_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()