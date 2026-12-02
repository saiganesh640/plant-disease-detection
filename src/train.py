
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import timm

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")

TRAIN_CSV = DATA_DIR / "train.csv"
VAL_CSV = DATA_DIR / "validation.csv"

MODEL_PATH = MODEL_DIR / "best_model_weighted.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. LOAD DATA
# ==========================================

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

# Keep class ordering consistent
classes = sorted(train_df["label"].unique().tolist())
class_to_idx = {name: idx for idx, name in enumerate(classes)}

# Check validation labels
unknown_classes = set(val_df["label"]) - set(classes)

if unknown_classes:
    raise ValueError(f"Unknown validation classes: {unknown_classes}")

print("\nTotal training images:", len(train_df))
print("Total validation images:", len(val_df))
print("Total classes:", len(classes))


# ==========================================
# 3. IMAGE TRANSFORMS
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 4. DATASET CLASS
# ==========================================

class PlantDataset(Dataset):

    def __init__(self, dataframe, transform):
        self.data = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = row["image_path"]
        label = class_to_idx[row["label"]]

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        return image, label


train_dataset = PlantDataset(train_df, train_transform)
val_dataset = PlantDataset(val_df, val_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)


# ==========================================
# 5. CALCULATE CLASS WEIGHTS
# ==========================================

class_counts = (
    train_df["label"]
    .value_counts()
    .reindex(classes)
)

# Moderate inverse-square-root weighting
counts_tensor = torch.tensor(
    class_counts.values,
    dtype=torch.float32
)

class_weights = torch.sqrt(
    len(train_df) / (len(classes) * counts_tensor)
)

# Normalize weights to mean 1
class_weights = class_weights / class_weights.mean()

class_weights = class_weights.to(DEVICE)

print("\nCLASS WEIGHT SUMMARY")
print("--------------------")
print("Minimum weight:", round(class_weights.min().item(), 3))
print("Maximum weight:", round(class_weights.max().item(), 3))


# ==========================================
# 6. LOAD EFFICIENTNET-B0
# ==========================================

model = timm.create_model(
    "efficientnet_b0",
    pretrained=True,
    num_classes=len(classes)
)

model = model.to(DEVICE)


# ==========================================
# 7. LOSS AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)


# ==========================================
# 8. TRAINING AND VALIDATION
# ==========================================

best_val_accuracy = 0.0

for epoch in range(EPOCHS):

    # ---------- TRAINING ----------
    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    train_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS} - Training"
    )

    for images, labels in train_bar:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        train_correct += (predictions == labels).sum().item()
        train_total += labels.size(0)

    train_loss /= train_total
    train_accuracy = train_correct / train_total


    # ---------- VALIDATION ----------
    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in tqdm(
            val_loader,
            desc="Validation"
        ):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_loss /= val_total
    val_accuracy = val_correct / val_total

    scheduler.step(val_accuracy)

    print("\n" + "=" * 45)
    print(f"Epoch: {epoch + 1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print("=" * 45)

    # Save best weighted model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("Best weighted model saved!")


# ==========================================
# 9. SAVE CLASS NAMES
# ==========================================

with open(MODEL_DIR / "class_names_weighted.json", "w") as f:
    json.dump(classes, f, indent=4)


# ==========================================
# 10. TRAINING SUMMARY
# ==========================================

print("\nTRAINING COMPLETED")
print("----------------------------")
print(f"Best validation accuracy: {best_val_accuracy * 100:.2f}%")
print("Model saved at:", MODEL_PATH)
print("Class names saved successfully.")
