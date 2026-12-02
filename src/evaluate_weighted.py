
import json
import torch
import timm
import pandas as pd

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load class names
with open("models/class_names_weighted.json") as f:
    classes = json.load(f)

class_to_idx = {name: idx for idx, name in enumerate(classes)}

# Test dataset
test_df = pd.read_csv("data/processed/test.csv")

class PlantDataset(Dataset):
    def __init__(self, dataframe):
        self.data = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image = Image.open(row["image_path"]).convert("RGB")

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        image = transform(image)
        label = class_to_idx[row["label"]]

        return image, label


dataset = PlantDataset(test_df)

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

# Load weighted model
model = timm.create_model(
    "efficientnet_b0",
    pretrained=False,
    num_classes=len(classes)
)

model.load_state_dict(
    torch.load(
        "models/best_model_weighted.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.to(DEVICE)
model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in tqdm(loader):
        images = images.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1).cpu()

        y_true.extend(labels.tolist())
        y_pred.extend(predictions.tolist())

accuracy = accuracy_score(y_true, y_pred)

print("\nWEIGHTED MODEL TEST RESULTS")
print("---------------------------")
print("Test images:", len(y_true))
print(f"Test accuracy: {accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_true,
    y_pred,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0
))
