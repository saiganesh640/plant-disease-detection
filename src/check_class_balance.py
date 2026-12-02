
import pandas as pd

# Load training dataset
df = pd.read_csv("data/processed/train.csv")

# Count images in each class
counts = df["label"].value_counts().sort_values()

print("\nTRAINING DATA CLASS DISTRIBUTION")
print("--------------------------------")

print(counts.to_string())

print("\nSUMMARY")
print("--------------------------------")
print("Total training images:", len(df))
print("Total classes:", counts.size)
print("Smallest class:", counts.min())
print("Largest class:", counts.max())
print("Imbalance ratio:", round(counts.max() / counts.min(), 2))
