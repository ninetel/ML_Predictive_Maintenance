import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv("AI4I2020.csv")

os.makedirs("plots", exist_ok=True)

# Correlation Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("plots/correlation_heatmap.png")
plt.close()

# Failure Class Balance
failure_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]
failure_counts = df[failure_cols].sum()

plt.figure(figsize=(8, 6))
sns.barplot(x=failure_counts.index, y=failure_counts.values, palette="viridis")
plt.title("Failure Class Distribution")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("plots/failure_class_balance.png")
plt.close()

# Product Quality Distribution
plt.figure(figsize=(6, 5))
sns.countplot(x="Product ID", data=df, palette="Set2")
plt.title("Product Quality Distribution")
plt.tight_layout()
plt.savefig("plots/product_quality.png")
plt.close()

print("EDA plots saved in 'plots/' folder.")
