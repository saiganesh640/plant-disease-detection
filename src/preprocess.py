
from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd

DATA_DIR = Path("data")
OUTPUT_DIR = Path("data/processed")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

records = []

for plant_folder in sorted(DATA_DIR.iterdir()):
    if not plant_folder.is_dir() or plant_folder.name == "processed":
        continue

    for disease_folder in sorted(plant_folder.iterdir()):
        if not disease_folder.is_dir():
            continue

        label = f"{plant_folder.name}___{disease_folder.name}"

        for image_path in disease_folder.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append({
                    "image_path": str(image_path),
                    "label": label
                })

df = pd.DataFrame(records)

if df.empty:
    raise ValueError("No images found in data folder.")

print("Total images:", len(df))
print("Total classes:", df["label"].nunique())

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=42
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

print("\nPREPROCESSING COMPLETE")
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))
print("Classes:", df["label"].nunique())
print("Saved to:", OUTPUT_DIR)
