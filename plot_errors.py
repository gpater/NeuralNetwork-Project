import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("best_test_results.csv")

correct = df[df["correct"] == 1]
wrong   = df[df["correct"] == 0]

plt.figure(figsize=(8, 8))

# Σωστές ταξινομήσεις με '+'
plt.scatter(correct["x1"], correct["x2"], marker='+', color='green', s=20, alpha=0.5, label=f'Σωστά (+) : {len(correct)}')

# Λάθος ταξινομήσεις με '-' (πιο έντονα για να ξεχωρίζουν πάνω από τα πράσινα)
plt.scatter(wrong["x1"], wrong["x2"], marker='_', color='red', s=60, linewidths=2, label=f'Λάθος (-) : {len(wrong)}')

plt.title("Αποτελέσματα Συνόλου Ελέγχου — PT3 (32×32×32, tanh)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig("best_model_plot.png", dpi=300, bbox_inches='tight')
plt.show()