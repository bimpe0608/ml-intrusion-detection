import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load the saved evaluation results
ml_results = pd.read_csv(
    "results/ml_model_comparison.csv"
)

nn_results = pd.read_csv(
    "results/neural_network_results.csv"
)

# Combine the results into one table
comparison = pd.concat(
    [ml_results, nn_results],
    ignore_index=True
)

print("\nComparison of all three models")
print(comparison.round(4).to_string(index=False))

# Save the combined table
comparison.to_csv(
    "results/all_model_comparison.csv",
    index=False
)

# Plot the four metrics for each model
comparison.set_index("Model").plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0, 1)
)

plt.title("Intrusion Detection Model Comparison")
plt.xlabel("Model")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.legend(
    title="Metric",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)
plt.tight_layout()

# Save the graph for the report
Path("results/figures").mkdir(parents=True, exist_ok=True)

plt.savefig(
    "results/figures/model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()