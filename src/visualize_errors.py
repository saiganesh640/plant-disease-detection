
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import math

df = pd.read_csv("models/incorrect_predictions.csv")

if df.empty:
    print("No incorrect predictions to display.")
    raise SystemExit

# Display up to 15 incorrect images
df = df.head(15)

columns = 3
rows = math.ceil(len(df) / columns)

fig, axes = plt.subplots(rows, columns, figsize=(15, rows * 5))
axes = axes.flatten()

for i, (_, row) in enumerate(df.iterrows()):
    image = Image.open(row["image_path"]).convert("RGB")

    axes[i].imshow(image)
    axes[i].set_title(
        f"Actual: {row['actual']}\n"
        f"Predicted: {row['predicted']}\n"
        f"Confidence: {row['confidence']}%",
        fontsize=8
    )
    axes[i].axis("off")

# Hide unused plots
for i in range(len(df), len(axes)):
    axes[i].axis("off")

plt.tight_layout()

output = Path("models/misclassified_samples.png")
plt.savefig(output, dpi=150, bbox_inches="tight")

print("Visual report saved:", output)

plt.show()
