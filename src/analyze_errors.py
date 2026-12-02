
from pathlib import Path
import json
import pandas as pd
import torch
import timm

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")

# Load class names
with open(MODEL_DIR / "class_names.json") as f:
    classes = json.load(f)

class_to_idx = {name: idx for idx, name in enumerate(classes)}

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Test dataset
class PlantDataset(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image = Image.open(row["image_path"]).convert("RGB")
        return transform(image), class_to_idx[row["label"]], row["image_path"]


dataset = PlantDataset(DATA_DIR / "validation.csv")
loader = DataLoader(dataset, batch_size=16, shuffle=False)

# Load trained model
model = timm.create_model(
    "efficientnet_b0",
    pretrained=False,
    num_classes=len(classes)
)

model.load_state_dict(
    torch.load(
        MODEL_DIR / "best_model.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.to(DEVICE)
model.eval()

errors = []

# Find incorrect predictions
with torch.no_grad():
    for images, labels, paths in tqdm(loader):
        images = images.to(DEVICE)

        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)

        confidences, predictions = probabilities.max(dim=1)

        for i in range(len(labels)):
            if predictions[i].item() != labels[i].item():
                errors.append({
                    "image_path": paths[i],
                    "actual": classes[labels[i].item()],
                    "predicted": classes[predictions[i].item()],
                    "confidence": round(confidences[i].item() * 100, 2)
                })

# Save results
error_df = pd.DataFrame(errors)
output_file = MODEL_DIR / "validation_errors.csv"
error_df.to_csv(output_file, index=False)

print("\nERROR ANALYSIS")
print("----------------------")
print("Incorrect predictions:", len(errors))
print("Saved to:", output_file)

if not error_df.empty:
    print("\nIncorrect predictions by actual class:")
    print(error_df["actual"].value_counts().to_string())

    print("\nDetailed incorrect predictions:")
    print(error_df.to_string(index=False))
else:
    print("No incorrect predictions found!")
